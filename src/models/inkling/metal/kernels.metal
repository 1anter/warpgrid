#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

#if __METAL_VERSION__ >= 400
constant half kE2M1Half[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};
#endif

constant half2 kE2M1PairHalf[256] = {
    half2(0.0h,0.0h),half2(0.5h,0.0h),half2(1.0h,0.0h),half2(1.5h,0.0h),half2(2.0h,0.0h),half2(3.0h,0.0h),half2(4.0h,0.0h),half2(6.0h,0.0h),half2(-0.0h,0.0h),half2(-0.5h,0.0h),half2(-1.0h,0.0h),half2(-1.5h,0.0h),half2(-2.0h,0.0h),half2(-3.0h,0.0h),half2(-4.0h,0.0h),half2(-6.0h,0.0h),
    half2(0.0h,0.5h),half2(0.5h,0.5h),half2(1.0h,0.5h),half2(1.5h,0.5h),half2(2.0h,0.5h),half2(3.0h,0.5h),half2(4.0h,0.5h),half2(6.0h,0.5h),half2(-0.0h,0.5h),half2(-0.5h,0.5h),half2(-1.0h,0.5h),half2(-1.5h,0.5h),half2(-2.0h,0.5h),half2(-3.0h,0.5h),half2(-4.0h,0.5h),half2(-6.0h,0.5h),
    half2(0.0h,1.0h),half2(0.5h,1.0h),half2(1.0h,1.0h),half2(1.5h,1.0h),half2(2.0h,1.0h),half2(3.0h,1.0h),half2(4.0h,1.0h),half2(6.0h,1.0h),half2(-0.0h,1.0h),half2(-0.5h,1.0h),half2(-1.0h,1.0h),half2(-1.5h,1.0h),half2(-2.0h,1.0h),half2(-3.0h,1.0h),half2(-4.0h,1.0h),half2(-6.0h,1.0h),
    half2(0.0h,1.5h),half2(0.5h,1.5h),half2(1.0h,1.5h),half2(1.5h,1.5h),half2(2.0h,1.5h),half2(3.0h,1.5h),half2(4.0h,1.5h),half2(6.0h,1.5h),half2(-0.0h,1.5h),half2(-0.5h,1.5h),half2(-1.0h,1.5h),half2(-1.5h,1.5h),half2(-2.0h,1.5h),half2(-3.0h,1.5h),half2(-4.0h,1.5h),half2(-6.0h,1.5h),
    half2(0.0h,2.0h),half2(0.5h,2.0h),half2(1.0h,2.0h),half2(1.5h,2.0h),half2(2.0h,2.0h),half2(3.0h,2.0h),half2(4.0h,2.0h),half2(6.0h,2.0h),half2(-0.0h,2.0h),half2(-0.5h,2.0h),half2(-1.0h,2.0h),half2(-1.5h,2.0h),half2(-2.0h,2.0h),half2(-3.0h,2.0h),half2(-4.0h,2.0h),half2(-6.0h,2.0h),
    half2(0.0h,3.0h),half2(0.5h,3.0h),half2(1.0h,3.0h),half2(1.5h,3.0h),half2(2.0h,3.0h),half2(3.0h,3.0h),half2(4.0h,3.0h),half2(6.0h,3.0h),half2(-0.0h,3.0h),half2(-0.5h,3.0h),half2(-1.0h,3.0h),half2(-1.5h,3.0h),half2(-2.0h,3.0h),half2(-3.0h,3.0h),half2(-4.0h,3.0h),half2(-6.0h,3.0h),
    half2(0.0h,4.0h),half2(0.5h,4.0h),half2(1.0h,4.0h),half2(1.5h,4.0h),half2(2.0h,4.0h),half2(3.0h,4.0h),half2(4.0h,4.0h),half2(6.0h,4.0h),half2(-0.0h,4.0h),half2(-0.5h,4.0h),half2(-1.0h,4.0h),half2(-1.5h,4.0h),half2(-2.0h,4.0h),half2(-3.0h,4.0h),half2(-4.0h,4.0h),half2(-6.0h,4.0h),
    half2(0.0h,6.0h),half2(0.5h,6.0h),half2(1.0h,6.0h),half2(1.5h,6.0h),half2(2.0h,6.0h),half2(3.0h,6.0h),half2(4.0h,6.0h),half2(6.0h,6.0h),half2(-0.0h,6.0h),half2(-0.5h,6.0h),half2(-1.0h,6.0h),half2(-1.5h,6.0h),half2(-2.0h,6.0h),half2(-3.0h,6.0h),half2(-4.0h,6.0h),half2(-6.0h,6.0h),
    half2(0.0h,-0.0h),half2(0.5h,-0.0h),half2(1.0h,-0.0h),half2(1.5h,-0.0h),half2(2.0h,-0.0h),half2(3.0h,-0.0h),half2(4.0h,-0.0h),half2(6.0h,-0.0h),half2(-0.0h,-0.0h),half2(-0.5h,-0.0h),half2(-1.0h,-0.0h),half2(-1.5h,-0.0h),half2(-2.0h,-0.0h),half2(-3.0h,-0.0h),half2(-4.0h,-0.0h),half2(-6.0h,-0.0h),
    half2(0.0h,-0.5h),half2(0.5h,-0.5h),half2(1.0h,-0.5h),half2(1.5h,-0.5h),half2(2.0h,-0.5h),half2(3.0h,-0.5h),half2(4.0h,-0.5h),half2(6.0h,-0.5h),half2(-0.0h,-0.5h),half2(-0.5h,-0.5h),half2(-1.0h,-0.5h),half2(-1.5h,-0.5h),half2(-2.0h,-0.5h),half2(-3.0h,-0.5h),half2(-4.0h,-0.5h),half2(-6.0h,-0.5h),
    half2(0.0h,-1.0h),half2(0.5h,-1.0h),half2(1.0h,-1.0h),half2(1.5h,-1.0h),half2(2.0h,-1.0h),half2(3.0h,-1.0h),half2(4.0h,-1.0h),half2(6.0h,-1.0h),half2(-0.0h,-1.0h),half2(-0.5h,-1.0h),half2(-1.0h,-1.0h),half2(-1.5h,-1.0h),half2(-2.0h,-1.0h),half2(-3.0h,-1.0h),half2(-4.0h,-1.0h),half2(-6.0h,-1.0h),
    half2(0.0h,-1.5h),half2(0.5h,-1.5h),half2(1.0h,-1.5h),half2(1.5h,-1.5h),half2(2.0h,-1.5h),half2(3.0h,-1.5h),half2(4.0h,-1.5h),half2(6.0h,-1.5h),half2(-0.0h,-1.5h),half2(-0.5h,-1.5h),half2(-1.0h,-1.5h),half2(-1.5h,-1.5h),half2(-2.0h,-1.5h),half2(-3.0h,-1.5h),half2(-4.0h,-1.5h),half2(-6.0h,-1.5h),
    half2(0.0h,-2.0h),half2(0.5h,-2.0h),half2(1.0h,-2.0h),half2(1.5h,-2.0h),half2(2.0h,-2.0h),half2(3.0h,-2.0h),half2(4.0h,-2.0h),half2(6.0h,-2.0h),half2(-0.0h,-2.0h),half2(-0.5h,-2.0h),half2(-1.0h,-2.0h),half2(-1.5h,-2.0h),half2(-2.0h,-2.0h),half2(-3.0h,-2.0h),half2(-4.0h,-2.0h),half2(-6.0h,-2.0h),
    half2(0.0h,-3.0h),half2(0.5h,-3.0h),half2(1.0h,-3.0h),half2(1.5h,-3.0h),half2(2.0h,-3.0h),half2(3.0h,-3.0h),half2(4.0h,-3.0h),half2(6.0h,-3.0h),half2(-0.0h,-3.0h),half2(-0.5h,-3.0h),half2(-1.0h,-3.0h),half2(-1.5h,-3.0h),half2(-2.0h,-3.0h),half2(-3.0h,-3.0h),half2(-4.0h,-3.0h),half2(-6.0h,-3.0h),
    half2(0.0h,-4.0h),half2(0.5h,-4.0h),half2(1.0h,-4.0h),half2(1.5h,-4.0h),half2(2.0h,-4.0h),half2(3.0h,-4.0h),half2(4.0h,-4.0h),half2(6.0h,-4.0h),half2(-0.0h,-4.0h),half2(-0.5h,-4.0h),half2(-1.0h,-4.0h),half2(-1.5h,-4.0h),half2(-2.0h,-4.0h),half2(-3.0h,-4.0h),half2(-4.0h,-4.0h),half2(-6.0h,-4.0h),
    half2(0.0h,-6.0h),half2(0.5h,-6.0h),half2(1.0h,-6.0h),half2(1.5h,-6.0h),half2(2.0h,-6.0h),half2(3.0h,-6.0h),half2(4.0h,-6.0h),half2(6.0h,-6.0h),half2(-0.0h,-6.0h),half2(-0.5h,-6.0h),half2(-1.0h,-6.0h),half2(-1.5h,-6.0h),half2(-2.0h,-6.0h),half2(-3.0h,-6.0h),half2(-4.0h,-6.0h),half2(-6.0h,-6.0h)
};

#if __METAL_VERSION__ >= 400
constant half kE4M3Half[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h
};
#endif

inline float safe_tanh(float x) {
    return fast::tanh(clamp(x, -20.0f, 20.0f));
}

constant float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

inline float e4m3_to_f32(uchar b) {
    return kE4M3Lut[b];
}

inline uchar f32_to_e4m3(float v) {
    uint sign = (v < 0.0f) ? 0x80u : 0u;
    float av = fabs(v);
    if (!(av > 0.0f)) return uchar(sign);
    if (av >= 448.0f) return uchar(sign | 0x7Eu);
    if (av < 0.015625f) {
        uint m = uint(rint(av * 512.0f));
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | m);
    }
    uint bits = as_type<uint>(av);
    int fexp = int((bits >> 23) & 0xFFu) - 127;
    uint fmant = bits & 0x7FFFFFu;
    int e4 = fexp + 7;
    uint m3 = (fmant + (1u << 19)) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 >= 15 && m3 >= 7u) return uchar(sign | 0x7Eu);
    if (e4 <= 0) return uchar(sign);
    return uchar(sign | (uint(e4) << 3) | (m3 & 0x7u));
}

inline float tg_reduce_max(float v, uint tid, uint tg_size, threadgroup float* sm) {
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    v = simd_max(v);
    if (lane == 0u) sm[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5;
    float acc = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) acc = simd_max(acc);
    if (tid == 0u) sm[0] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float ue8m0_to_f32(uchar e) {
    if (e == 0u) return 5.877471754111438e-39f;
    uint bits = uint(e) << 23;
    return as_type<float>(bits);
}

inline float tg_reduce_sum(float v, uint tid, uint tg_size, threadgroup float* sm) {
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    v = simd_sum(v);
    if (lane == 0u) sm[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5;
    float acc = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) acc = simd_sum(acc);
    if (tid == 0u) sm[0] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float2 tg_reduce_sum2(float2 v, uint tid, uint tg_size, threadgroup float2* sm) {
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    v = float2(simd_sum(v.x), simd_sum(v.y));
    if (lane == 0u) sm[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5;
    float2 acc = (tid < nw) ? sm[lane] : float2(0.0f);
    if (wid == 0u) acc = float2(simd_sum(acc.x), simd_sum(acc.y));
    return acc;
}

struct RmsParams {
    uint T;
    uint D;
    float eps;
};

kernel void embed_norm_kernel(
    device const int* token_ids   [[buffer(0)]],
    device const bfloat* embed_w  [[buffer(1)]],
    device const bfloat* norm_w   [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant RmsParams& p         [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    long tok = long(token_ids[tgid]);
    device const bfloat* row = embed_w + tok * long(p.D);
    device bfloat* dst = out + long(tgid) * long(p.D);

    threadgroup float sm[32];
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = bfloat(float(row[d]) * rstd * float(norm_w[d]));
    }
}

kernel void rmsnorm_kernel(
    device const bfloat* x  [[buffer(0)]],
    device const bfloat* w  [[buffer(1)]],
    device bfloat* out      [[buffer(2)]],
    constant RmsParams& p   [[buffer(3)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    device const bfloat* xr = x + long(tgid) * long(p.D);
    device bfloat* yr = out + long(tgid) * long(p.D);

    threadgroup float sm[32];
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(xr[d]);
        sum_sq += v * v;
    }
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        yr[d] = bfloat(float(xr[d]) * rstd * float(w[d]));
    }
}

kernel void add_bf16_kernel(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant uint& N       [[buffer(3)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid < N) {
        out[gid] = bfloat(float(a[gid]) + float(b[gid]));
    }
}

kernel void copy_bf16_kernel(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst       [[buffer(1)]],
    constant uint& N         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid < N) {
        dst[gid] = src[gid];
    }
}

struct SplitQrgsParams {
    uint T;
    uint q_dim;
    uint r_dim;
    uint n_heads;
};

kernel void split_qrgs_kernel(
    device const bfloat* qrgs [[buffer(0)]],
    device bfloat* Q          [[buffer(1)]],
    device bfloat* R          [[buffer(2)]],
    device bfloat* gate       [[buffer(3)]],
    device bfloat* sinks      [[buffer(4)]],
    constant SplitQrgsParams& p [[buffer(5)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    uint stride = 2u * p.q_dim + p.r_dim + p.n_heads;
    uint c = gid.x;
    uint t = gid.y;
    if (t >= p.T || c >= stride) return;
    bfloat v = qrgs[long(t) * long(stride) + long(c)];
    if (c < p.q_dim) {
        Q[long(t) * long(p.q_dim) + long(c)] = v;
    } else if (c < p.q_dim + p.r_dim) {
        R[long(t) * long(p.r_dim) + long(c - p.q_dim)] = v;
    } else if (c < 2u * p.q_dim + p.r_dim) {
        gate[long(t) * long(p.q_dim) + long(c - p.q_dim - p.r_dim)] = v;
    } else {
        sinks[long(t) * long(p.n_heads) + long(c - 2u * p.q_dim - p.r_dim)] = v;
    }
}

struct SplitKvParams {
    uint T;
    uint kv_dim;
};

kernel void split_kv_kernel(
    device const bfloat* kv [[buffer(0)]],
    device bfloat* K        [[buffer(1)]],
    device bfloat* V        [[buffer(2)]],
    constant SplitKvParams& p [[buffer(3)]],
    uint2 gid               [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (t >= p.T || c >= 2u * p.kv_dim) return;
    bfloat v = kv[long(t) * long(2u * p.kv_dim) + long(c)];
    if (c < p.kv_dim) {
        K[long(t) * long(p.kv_dim) + long(c)] = v;
    } else {
        V[long(t) * long(p.kv_dim) + long(c - p.kv_dim)] = v;
    }
}

kernel void split_qrgs_vec4_kernel(
    device const bfloat* qrgs [[buffer(0)]],
    device bfloat* Q          [[buffer(1)]],
    device bfloat* R          [[buffer(2)]],
    device bfloat* gate       [[buffer(3)]],
    device bfloat* sinks      [[buffer(4)]],
    constant SplitQrgsParams& p [[buffer(5)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    uint q4 = p.q_dim >> 2;
    uint r4 = p.r_dim >> 2;
    uint h4 = p.n_heads >> 2;
    uint stride4 = 2u * q4 + r4 + h4;
    uint c4 = gid.x;
    uint t = gid.y;
    if (t >= p.T || c4 >= stride4) return;
    bfloat4 v = reinterpret_cast<device const bfloat4*>(qrgs)[long(t) * long(stride4) + long(c4)];
    if (c4 < q4) {
        reinterpret_cast<device bfloat4*>(Q)[long(t) * long(q4) + long(c4)] = v;
    } else if (c4 < q4 + r4) {
        reinterpret_cast<device bfloat4*>(R)[long(t) * long(r4) + long(c4 - q4)] = v;
    } else if (c4 < 2u * q4 + r4) {
        reinterpret_cast<device bfloat4*>(gate)[long(t) * long(q4) + long(c4 - q4 - r4)] = v;
    } else {
        reinterpret_cast<device bfloat4*>(sinks)[long(t) * long(h4) + long(c4 - 2u * q4 - r4)] = v;
    }
}

kernel void split_kv_vec4_kernel(
    device const bfloat* kv [[buffer(0)]],
    device bfloat* K        [[buffer(1)]],
    device bfloat* V        [[buffer(2)]],
    constant SplitKvParams& p [[buffer(3)]],
    uint2 gid               [[thread_position_in_grid]])
{
    uint kv4 = p.kv_dim >> 2;
    uint c4 = gid.x;
    uint t = gid.y;
    if (t >= p.T || c4 >= 2u * kv4) return;
    bfloat4 v = reinterpret_cast<device const bfloat4*>(kv)[long(t) * long(2u * kv4) + long(c4)];
    if (c4 < kv4) {
        reinterpret_cast<device bfloat4*>(K)[long(t) * long(kv4) + long(c4)] = v;
    } else {
        reinterpret_cast<device bfloat4*>(V)[long(t) * long(kv4) + long(c4 - kv4)] = v;
    }
}

struct AttnResParams {
    uint num_stack;
    uint stack_stride;
    uint has_addend;
    uint has_norm_w;
    uint T;
    uint D;
    float eps;
};

inline float4 tg_reduce_sum4(float4 val, uint tid, uint tg_size, threadgroup float4* sm) {
    val = simd_sum(val);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sm[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint num_sg = tg_size >> 5;
    float4 tot = (tid < num_sg) ? sm[tid] : float4(0.0f);
    tot = simd_sum(tot);
    if (tid == 0u) sm[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

kernel void attn_res_nq3_kernel(
    device const bfloat* stack   [[buffer(0)]],
    device const bfloat* last    [[buffer(1)]],
    device const bfloat* addend  [[buffer(2)]],
    device const float* queries  [[buffer(3)]],
    device const bfloat* norm_w  [[buffer(4)]],
    device bfloat* out_bf16      [[buffer(5)]],
    device float* out_fp32       [[buffer(6)]],
    constant AttnResParams& p    [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tg_size                 [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;

    device const float4* q0 = reinterpret_cast<device const float4*>(queries);
    device const float4* q1 = reinterpret_cast<device const float4*>(queries + long(p.D));
    device const float4* q2 = reinterpret_cast<device const float4*>(queries + 2L * long(p.D));
    long row_off = long(t) * long(p.D);
    uint N = p.num_stack + 1u;
    uint d4 = p.D >> 2;

    threadgroup float4 sm4[32];
    threadgroup float s_inv_rms[16];
    threadgroup float s_l0[16];
    threadgroup float s_l1[16];
    threadgroup float s_l2[16];
    threadgroup float s_w0[16];
    threadgroup float s_w1[16];
    threadgroup float s_w2[16];

    for (uint n = 0u; n < N; ++n) {
        float4 acc = float4(0.0f);
        for (uint i = tid; i < d4; i += tg_size) {
            float4 x4;
            if (n < p.num_stack) {
                x4 = float4(reinterpret_cast<device const bfloat4*>(stack + long(n) * long(p.stack_stride) + row_off)[i]);
            } else {
                x4 = float4(reinterpret_cast<device const bfloat4*>(last + row_off)[i]);
                if (p.has_addend != 0u) {
                    x4 += float4(reinterpret_cast<device const bfloat4*>(addend + row_off)[i]);
                }
            }
            acc.x += metal::dot(x4, x4);
            acc.y += metal::dot(q0[i], x4);
            acc.z += metal::dot(q1[i], x4);
            acc.w += metal::dot(q2[i], x4);
        }
        float4 red = tg_reduce_sum4(acc, tid, tg_size, sm4);
        if (tid == 0u) {
            float rstd = rsqrt(red.x / float(p.D) + 1e-6f);
            s_inv_rms[n] = rstd;
            s_l0[n] = red.y * rstd;
            s_l1[n] = red.z * rstd;
            s_l2[n] = red.w * rstd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float m0 = s_l0[0], m1 = s_l1[0], m2 = s_l2[0];
        for (uint n = 1u; n < N; ++n) {
            m0 = max(m0, s_l0[n]);
            m1 = max(m1, s_l1[n]);
            m2 = max(m2, s_l2[n]);
        }
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f;
        for (uint n = 0u; n < N; ++n) {
            float e0 = exp(s_l0[n] - m0); s_w0[n] = e0; se0 += e0;
            float e1 = exp(s_l1[n] - m1); s_w1[n] = e1; se1 += e1;
            float e2 = exp(s_l2[n] - m2); s_w2[n] = e2; se2 += e2;
        }
        float is0 = 1.0f / se0, is1 = 1.0f / se1, is2 = 1.0f / se2;
        for (uint n = 0u; n < N; ++n) {
            float ir = s_inv_rms[n];
            s_w0[n] = s_w0[n] * is0 * ir;
            s_w1[n] = s_w1[n] * is1 * ir;
            s_w2[n] = s_w2[n] * is2 * ir;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i0 = tid;
    uint i1 = tid + tg_size;
    uint i2 = tid + 2u * tg_size;
    bool v0 = (i0 < d4);
    bool v1 = (i1 < d4);
    bool v2 = (i2 < d4);

    float4 a00 = float4(0.0f), a01 = float4(0.0f), a02 = float4(0.0f);
    float4 a10 = float4(0.0f), a11 = float4(0.0f), a12 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f), a22 = float4(0.0f);
    for (uint n = 0u; n < N; ++n) {
        float w0 = s_w0[n], w1 = s_w1[n], w2 = s_w2[n];
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f);
        if (n < p.num_stack) {
            device const bfloat4* sp = reinterpret_cast<device const bfloat4*>(stack + long(n) * long(p.stack_stride) + row_off);
            if (v0) x0 = float4(sp[i0]);
            if (v1) x1 = float4(sp[i1]);
            if (v2) x2 = float4(sp[i2]);
        } else {
            device const bfloat4* lp = reinterpret_cast<device const bfloat4*>(last + row_off);
            if (p.has_addend != 0u) {
                device const bfloat4* ap = reinterpret_cast<device const bfloat4*>(addend + row_off);
                if (v0) x0 = float4(lp[i0]) + float4(ap[i0]);
                if (v1) x1 = float4(lp[i1]) + float4(ap[i1]);
                if (v2) x2 = float4(lp[i2]) + float4(ap[i2]);
            } else {
                if (v0) x0 = float4(lp[i0]);
                if (v1) x1 = float4(lp[i1]);
                if (v2) x2 = float4(lp[i2]);
            }
        }
        a00 = fma(w0, x0, a00); a01 = fma(w0, x1, a01); a02 = fma(w0, x2, a02);
        a10 = fma(w1, x0, a10); a11 = fma(w1, x1, a11); a12 = fma(w1, x2, a12);
        a20 = fma(w2, x0, a20); a21 = fma(w2, x1, a21); a22 = fma(w2, x2, a22);
    }

    if (p.has_norm_w != 0u) {
        float4 ssq = float4(0.0f);
        if (v0) { ssq.x += metal::dot(a00, a00); ssq.y += metal::dot(a10, a10); ssq.z += metal::dot(a20, a20); }
        if (v1) { ssq.x += metal::dot(a01, a01); ssq.y += metal::dot(a11, a11); ssq.z += metal::dot(a21, a21); }
        if (v2) { ssq.x += metal::dot(a02, a02); ssq.y += metal::dot(a12, a12); ssq.z += metal::dot(a22, a22); }
        float4 rsq = tg_reduce_sum4(ssq, tid, tg_size, sm4);
        float r0 = rsqrt(rsq.x / float(p.D) + p.eps);
        float r1 = rsqrt(rsq.y / float(p.D) + p.eps);
        float r2 = rsqrt(rsq.z / float(p.D) + p.eps);

        device const bfloat4* nw0 = reinterpret_cast<device const bfloat4*>(norm_w);
        device const bfloat4* nw1 = reinterpret_cast<device const bfloat4*>(norm_w + long(p.D));
        device const bfloat4* nw2 = reinterpret_cast<device const bfloat4*>(norm_w + 2L * long(p.D));
        device bfloat4* dst0 = reinterpret_cast<device bfloat4*>(out_bf16 + long(t) * long(p.D));
        device bfloat4* dst1 = reinterpret_cast<device bfloat4*>(out_bf16 + (long(p.T) + long(t)) * long(p.D));
        device bfloat4* dst2 = reinterpret_cast<device bfloat4*>(out_bf16 + (2L * long(p.T) + long(t)) * long(p.D));
        if (v0) {
            dst0[i0] = bfloat4(a00 * r0 * float4(nw0[i0]));
            dst1[i0] = bfloat4(a10 * r1 * float4(nw1[i0]));
            dst2[i0] = bfloat4(a20 * r2 * float4(nw2[i0]));
        }
        if (v1) {
            dst0[i1] = bfloat4(a01 * r0 * float4(nw0[i1]));
            dst1[i1] = bfloat4(a11 * r1 * float4(nw1[i1]));
            dst2[i1] = bfloat4(a21 * r2 * float4(nw2[i1]));
        }
        if (v2) {
            dst0[i2] = bfloat4(a02 * r0 * float4(nw0[i2]));
            dst1[i2] = bfloat4(a12 * r1 * float4(nw1[i2]));
            dst2[i2] = bfloat4(a22 * r2 * float4(nw2[i2]));
        }
    } else {
        device float4* dst0 = reinterpret_cast<device float4*>(out_fp32 + long(t) * long(p.D));
        device float4* dst1 = reinterpret_cast<device float4*>(out_fp32 + (long(p.T) + long(t)) * long(p.D));
        device float4* dst2 = reinterpret_cast<device float4*>(out_fp32 + (2L * long(p.T) + long(t)) * long(p.D));
        if (v0) { dst0[i0] = a00; dst1[i0] = a10; dst2[i0] = a20; }
        if (v1) { dst0[i1] = a01; dst1[i1] = a11; dst2[i1] = a21; }
        if (v2) { dst0[i2] = a02; dst1[i2] = a12; dst2[i2] = a22; }
    }
}

kernel void attn_res_kernel(
    device const bfloat* stack   [[buffer(0)]],
    device const bfloat* last    [[buffer(1)]],
    device const bfloat* addend  [[buffer(2)]],
    device const float* queries  [[buffer(3)]],
    device const bfloat* norm_w  [[buffer(4)]],
    device bfloat* out_bf16      [[buffer(5)]],
    device float* out_fp32       [[buffer(6)]],
    constant AttnResParams& p    [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint2 tg_size2               [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint q_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;

    device const float* q_ptr = queries + long(q_idx) * long(p.D);
    long row_off = long(t) * long(p.D);
    uint N = p.num_stack + 1u;

    threadgroup float sm[32];
    threadgroup float2 sm2[32];
    threadgroup float s_logits[16];
    threadgroup float s_inv_rms[16];
    threadgroup float s_weights[16];

    for (uint n = 0; n < N; ++n) {
        float sum_sq = 0.0f;
        float dot = 0.0f;
        uint d4 = p.D >> 2;
        if ((p.D & 3u) == 0u) {
            device const float4* q4 = reinterpret_cast<device const float4*>(q_ptr);
            for (uint i = tid; i < d4; i += tg_size) {
                float4 x4;
                if (n < p.num_stack) {
                    x4 = float4(reinterpret_cast<device const bfloat4*>(stack + long(n) * long(p.stack_stride) + row_off)[i]);
                } else {
                    x4 = float4(reinterpret_cast<device const bfloat4*>(last + row_off)[i]);
                    if (p.has_addend != 0u) {
                        x4 += float4(reinterpret_cast<device const bfloat4*>(addend + row_off)[i]);
                    }
                }
                sum_sq += metal::dot(x4, x4);
                dot += metal::dot(q4[i], x4);
            }
        } else {
            for (uint d = tid; d < p.D; d += tg_size) {
                float x;
                if (n < p.num_stack) {
                    x = float(stack[long(n) * long(p.stack_stride) + row_off + long(d)]);
                } else {
                    x = float(last[row_off + long(d)]);
                    if (p.has_addend != 0u) x += float(addend[row_off + long(d)]);
                }
                sum_sq += x * x;
                dot += q_ptr[d] * x;
            }
        }
        float2 red = tg_reduce_sum2(float2(sum_sq, dot), tid, tg_size, sm2);
        if (tid == 0u) {
            float rstd = rsqrt(red.x / float(p.D) + 1e-6f);
            s_inv_rms[n] = rstd;
            s_logits[n] = red.y * rstd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float max_l = s_logits[0];
        for (uint n = 1; n < N; ++n) max_l = max(max_l, s_logits[n]);
        float sum_e = 0.0f;
        for (uint n = 0; n < N; ++n) {
            float e = exp(s_logits[n] - max_l);
            s_weights[n] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint n = 0; n < N; ++n) {
            s_weights[n] = s_weights[n] * inv_sum * s_inv_rms[n];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_sum_sq = 0.0f;
    uint d4_2 = p.D >> 2;
    if ((p.D & 3u) == 0u && d4_2 <= tg_size * 3u) {
        float4 a0 = float4(0.0f);
        float4 a1 = float4(0.0f);
        float4 a2 = float4(0.0f);
        uint i0 = tid;
        uint i1 = tid + tg_size;
        uint i2 = tid + 2u * tg_size;
        bool v0 = (i0 < d4_2);
        bool v1 = (i1 < d4_2);
        bool v2 = (i2 < d4_2);
        for (uint n = 0u; n < N; ++n) {
            float wn = s_weights[n];
            if (n < p.num_stack) {
                device const bfloat4* sp = reinterpret_cast<device const bfloat4*>(stack + long(n) * long(p.stack_stride) + row_off);
                if (v0) a0 = fma(wn, float4(sp[i0]), a0);
                if (v1) a1 = fma(wn, float4(sp[i1]), a1);
                if (v2) a2 = fma(wn, float4(sp[i2]), a2);
            } else {
                device const bfloat4* lp = reinterpret_cast<device const bfloat4*>(last + row_off);
                if (p.has_addend != 0u) {
                    device const bfloat4* ap = reinterpret_cast<device const bfloat4*>(addend + row_off);
                    if (v0) a0 = fma(wn, float4(lp[i0]) + float4(ap[i0]), a0);
                    if (v1) a1 = fma(wn, float4(lp[i1]) + float4(ap[i1]), a1);
                    if (v2) a2 = fma(wn, float4(lp[i2]) + float4(ap[i2]), a2);
                } else {
                    if (v0) a0 = fma(wn, float4(lp[i0]), a0);
                    if (v1) a1 = fma(wn, float4(lp[i1]), a1);
                    if (v2) a2 = fma(wn, float4(lp[i2]), a2);
                }
            }
        }
        if (p.has_norm_w != 0u) {
            if (v0) out_sum_sq += metal::dot(a0, a0);
            if (v1) out_sum_sq += metal::dot(a1, a1);
            if (v2) out_sum_sq += metal::dot(a2, a2);
            out_sum_sq = tg_reduce_sum(out_sum_sq, tid, tg_size, sm);
            float rstd = rsqrt(out_sum_sq / float(p.D) + p.eps);
            device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(norm_w + long(q_idx) * long(p.D));
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out_bf16 + (long(q_idx) * long(p.T) + long(t)) * long(p.D));
            if (v0) dst4[i0] = bfloat4(a0 * rstd * float4(nw4[i0]));
            if (v1) dst4[i1] = bfloat4(a1 * rstd * float4(nw4[i1]));
            if (v2) dst4[i2] = bfloat4(a2 * rstd * float4(nw4[i2]));
        } else {
            device float4* dst4 = reinterpret_cast<device float4*>(out_fp32 + (long(q_idx) * long(p.T) + long(t)) * long(p.D));
            if (v0) dst4[i0] = a0;
            if (v1) dst4[i1] = a1;
            if (v2) dst4[i2] = a2;
        }
        return;
    }

    float acc_reg[12];
    uint k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        float acc = 0.0f;
        for (uint n = 0; n < N; ++n) {
            float x;
            if (n < p.num_stack) {
                x = float(stack[long(n) * long(p.stack_stride) + row_off + long(d)]);
            } else {
                x = float(last[row_off + long(d)]);
                if (p.has_addend != 0u) x += float(addend[row_off + long(d)]);
            }
            acc = fma(s_weights[n], x, acc);
        }
        acc_reg[k++] = acc;
        out_sum_sq += acc * acc;
    }

    if (p.has_norm_w != 0u) {
        out_sum_sq = tg_reduce_sum(out_sum_sq, tid, tg_size, sm);
        float rstd = rsqrt(out_sum_sq / float(p.D) + p.eps);
        device const bfloat* nw = norm_w + long(q_idx) * long(p.D);
        device bfloat* dst = out_bf16 + (long(q_idx) * long(p.T) + long(t)) * long(p.D);
        k = 0u;
        for (uint d = tid; d < p.D; d += tg_size) {
            dst[d] = bfloat(acc_reg[k++] * rstd * float(nw[d]));
        }
    } else {
        device float* dst = out_fp32 + (long(q_idx) * long(p.T) + long(t)) * long(p.D);
        k = 0u;
        for (uint d = tid; d < p.D; d += tg_size) {
            dst[d] = acc_reg[k++];
        }
    }
}

kernel void pair_rms_norm_kernel(
    device const float* dest    [[buffer(0)]],
    device const float* message [[buffer(1)]],
    device bfloat* pair_out     [[buffer(2)]],
    constant RmsParams& p       [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    device const float* dp = dest + long(tgid) * long(p.D);
    device const float* mp = message + long(tgid) * long(p.D);
    device bfloat* op = pair_out + long(tgid) * long(2u * p.D);

    threadgroup float sm[32];
    float sd = 0.0f, sm_v = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float vd = dp[d], vm = mp[d];
        sd += vd * vd;
        sm_v += vm * vm;
    }
    sd = tg_reduce_sum(sd, tid, tg_size, sm);
    sm_v = tg_reduce_sum(sm_v, tid, tg_size, sm);
    float inv_d = rsqrt(sd / float(p.D) + p.eps);
    float inv_m = rsqrt(sm_v / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        op[d] = bfloat(dp[d] * inv_d);
        op[p.D + d] = bfloat(mp[d] * inv_m);
    }
}

struct PairRmsCtrlDownParams {
    uint T;
    uint D;
    uint rank;
    float eps;
};

kernel void pair_rms_ctrl_down_t1_kernel(
    device const float* dest        [[buffer(0)]],
    device const float* message     [[buffer(1)]],
    device const bfloat* ctrl_down  [[buffer(2)]],
    device bfloat* ctrl_h           [[buffer(3)]],
    constant PairRmsCtrlDownParams& p [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint r = tgid;
    if (r >= p.rank) return;
    uint d4 = p.D >> 2;
    long row_stride = long(2u * p.D);
    device const bfloat4* wd4 = reinterpret_cast<device const bfloat4*>(ctrl_down + long(r) * row_stride);
    device const bfloat4* wm4 = reinterpret_cast<device const bfloat4*>(ctrl_down + long(r) * row_stride + long(p.D));
    device const float4* d0 = reinterpret_cast<device const float4*>(dest);
    device const float4* m0 = reinterpret_cast<device const float4*>(message);
    float ad0 = 0.0f, am0 = 0.0f, sd0 = 0.0f, sm0 = 0.0f;
    for (uint i = tid; i < d4; i += tg_size) {
        float4 wd = float4(wd4[i]);
        float4 wm = float4(wm4[i]);
        float4 vd = d0[i];
        float4 vm = m0[i];
        sd0 += dot(vd, vd);
        sm0 += dot(vm, vm);
        ad0 += dot(vd, wd);
        am0 += dot(vm, wm);
    }
    threadgroup float sm[32];
    sd0 = tg_reduce_sum(sd0, tid, tg_size, sm);
    sm0 = tg_reduce_sum(sm0, tid, tg_size, sm);
    ad0 = tg_reduce_sum(ad0, tid, tg_size, sm);
    am0 = tg_reduce_sum(am0, tid, tg_size, sm);
    if (tid == 0u) {
        float inv_D = 1.0f / float(p.D);
        ctrl_h[r] = bfloat(ad0 * rsqrt(sd0 * inv_D + p.eps) + am0 * rsqrt(sm0 * inv_D + p.eps));
    }
}

struct CtrlParams {
    uint T;
    uint D;
    uint rank;
    float eps;
};

kernel void fused_ctrl_blend_rmsnorm_kernel(
    device const bfloat* ctrl_h   [[buffer(0)]],
    device const bfloat* gain_w   [[buffer(1)]],
    device const bfloat* forget_w [[buffer(2)]],
    device const float* dest      [[buffer(3)]],
    device const float* message   [[buffer(4)]],
    device const bfloat* norm_w   [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    constant CtrlParams& p        [[buffer(7)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    threadgroup float s_h[64];
    threadgroup float sm[32];
    if (tid < p.rank) {
        s_h[tid] = float(ctrl_h[long(tgid) * long(p.rank) + long(tid)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long off = long(tgid) * long(p.D);
    float reg[12];
    float sum_sq = 0.0f;
    uint k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        device const bfloat* gw = gain_w + long(d) * long(p.rank);
        device const bfloat* fw = forget_w + long(d) * long(p.rank);
        float g = 0.0f, f = 0.0f;
        for (uint r = 0; r < p.rank; ++r) {
            float hr = s_h[r];
            g = fma(float(gw[r]), hr, g);
            f = fma(float(fw[r]), hr, f);
        }
        float v = (1.0f - safe_tanh(f)) * dest[off + long(d)] + safe_tanh(g) * message[off + long(d)];
        reg[k++] = v;
        sum_sq += v * v;
    }
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        out[off + long(d)] = bfloat(reg[k++] * rstd * float(norm_w[d]));
    }
}

kernel void ctrl_gf_blend_small_t_kernel(
    device const bfloat* ctrl_h   [[buffer(0)]],
    device const bfloat* gain_w   [[buffer(1)]],
    device const bfloat* forget_w [[buffer(2)]],
    device const float* dest      [[buffer(3)]],
    device const float* message   [[buffer(4)]],
    device float* out_fp32        [[buffer(5)]],
    constant CtrlParams& p        [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint d = tgid * 4u + sg_id;
    threadgroup float s_h[8][64];
    uint total_h = p.T * 64u;
    for (uint idx = tid; idx < total_h; idx += 128u) {
        s_h[idx >> 6][idx & 63u] = float(ctrl_h[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= p.D) return;

    device const bfloat2* gw2 = reinterpret_cast<device const bfloat2*>(gain_w + long(d) * 64);
    device const bfloat2* fw2 = reinterpret_cast<device const bfloat2*>(forget_w + long(d) * 64);
    float2 gf = float2(gw2[lane]);
    float2 ff = float2(fw2[lane]);
    uint r0 = lane * 2u;

    for (uint t = 0; t < p.T; ++t) {
        float h0 = s_h[t][r0];
        float h1 = s_h[t][r0 + 1u];
        float g = simd_sum(fma(gf.x, h0, gf.y * h1));
        float f = simd_sum(fma(ff.x, h0, ff.y * h1));
        if (lane == 0u) {
            long off = long(t) * long(p.D) + long(d);
            out_fp32[off] = (1.0f - safe_tanh(f)) * dest[off] + safe_tanh(g) * message[off];
        }
    }
}

kernel void fp32_rmsnorm_to_bf16_kernel(
    device const float* x   [[buffer(0)]],
    device const bfloat* w  [[buffer(1)]],
    device bfloat* out      [[buffer(2)]],
    constant RmsParams& p   [[buffer(3)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    device const float* xr = x + long(tgid) * long(p.D);
    device bfloat* yr = out + long(tgid) * long(p.D);
    threadgroup float sm[32];
    uint d4 = p.D >> 2;
    device const float4* xr4 = reinterpret_cast<device const float4*>(xr);
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* yr4 = reinterpret_cast<device bfloat4*>(yr);
    float sum_sq = 0.0f;
    for (uint i = tid; i < d4; i += tg_size) {
        float4 v = xr4[i];
        sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq))));
    }
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    for (uint i = tid; i < d4; i += tg_size) {
        float4 v = xr4[i] * rstd * float4(w4[i]);
        yr4[i] = bfloat4(v);
    }
}

kernel void ctrl_gf_blend_prefill_kernel(
    device const bfloat* ctrl_h   [[buffer(0)]],
    device const bfloat* gain_w   [[buffer(1)]],
    device const bfloat* forget_w [[buffer(2)]],
    device const float* dest      [[buffer(3)]],
    device const float* message   [[buffer(4)]],
    device float* out_fp32        [[buffer(5)]],
    constant CtrlParams& p        [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint d0 = tgid.x * 64u;
    if (m0 >= p.T || d0 >= p.D) return;
#if __METAL_VERSION__ >= 400
    auto tH = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(ctrl_h), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.T)));
    auto tG = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(gain_w), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.D)));
    auto tF = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(forget_w), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.D)));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH = tH.slice(0, int32_t(m0));
    auto mG = tG.slice(0, int32_t(d0));
    auto mF = tF.slice(0, int32_t(d0));
    auto cG = op.get_destination_cooperative_tensor<decltype(mH), decltype(mG), float>();
    auto cF = op.get_destination_cooperative_tensor<decltype(mH), decltype(mF), float>();
    op.run(mH, mG, cG);
    op.run(mH, mF, cF);
    for (uint i = 0u; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gd = d0 + uint(idx[0]);
            if (gm < p.T && gd < p.D) {
                long off = long(gm) * long(p.D) + long(gd);
                out_fp32[off] = (1.0f - safe_tanh(cF[i])) * dest[off] + safe_tanh(cG[i]) * message[off];
            }
        }
    }
#else
    uint n_tok = min(32u, p.T - m0);
    uint n_col = min(64u, p.D - d0);

    threadgroup bfloat smH[32 * 36];
    threadgroup bfloat smG[64 * 36];
    threadgroup bfloat smF[64 * 36];
    threadgroup float smOutG[4 * 64];
    threadgroup float smOutF[4 * 64];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> accG[2][4];
    simdgroup_matrix<float, 8, 8> accF[2][4];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            accG[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accF[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.rank; k0 += 32u) {
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint idx = pass * 128u + tid;
            uint r = idx >> 3;
            uint c = (idx & 7u) * 4u;
            if (r < n_tok) {
                device const bfloat4* hp = reinterpret_cast<device const bfloat4*>(ctrl_h + long(m0 + r) * long(p.rank) + long(k0 + c));
                bfloat4 v = hp[0];
                smH[r * 36u + c + 0u] = v.x;
                smH[r * 36u + c + 1u] = v.y;
                smH[r * 36u + c + 2u] = v.z;
                smH[r * 36u + c + 3u] = v.w;
            } else {
                smH[r * 36u + c + 0u] = bfloat(0.0f);
                smH[r * 36u + c + 1u] = bfloat(0.0f);
                smH[r * 36u + c + 2u] = bfloat(0.0f);
                smH[r * 36u + c + 3u] = bfloat(0.0f);
            }
        }
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint idx = pass * 128u + tid;
            uint r = idx >> 3;
            uint c = (idx & 7u) * 4u;
            if (r < n_col) {
                long woff = long(d0 + r) * long(p.rank) + long(k0 + c);
                bfloat4 gv = reinterpret_cast<device const bfloat4*>(gain_w + woff)[0];
                bfloat4 fv = reinterpret_cast<device const bfloat4*>(forget_w + woff)[0];
                smG[r * 36u + c + 0u] = gv.x;
                smG[r * 36u + c + 1u] = gv.y;
                smG[r * 36u + c + 2u] = gv.z;
                smG[r * 36u + c + 3u] = gv.w;
                smF[r * 36u + c + 0u] = fv.x;
                smF[r * 36u + c + 1u] = fv.y;
                smF[r * 36u + c + 2u] = fv.z;
                smF[r * 36u + c + 3u] = fv.w;
            } else {
                smG[r * 36u + c + 0u] = bfloat(0.0f);
                smG[r * 36u + c + 1u] = bfloat(0.0f);
                smG[r * 36u + c + 2u] = bfloat(0.0f);
                smG[r * 36u + c + 3u] = bfloat(0.0f);
                smF[r * 36u + c + 0u] = bfloat(0.0f);
                smF[r * 36u + c + 1u] = bfloat(0.0f);
                smF[r * 36u + c + 2u] = bfloat(0.0f);
                smF[r * 36u + c + 3u] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1;
            simdgroup_load(ma0, smH + (sg_r + 0u) * 36u + kk, 36u);
            simdgroup_load(ma1, smH + (sg_r + 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_matrix<bfloat, 8, 8> mg, mf;
                simdgroup_load(mg, smG + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                simdgroup_load(mf, smF + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(accG[0][j], ma0, mg, accG[0][j]);
                simdgroup_multiply_accumulate(accG[1][j], ma1, mg, accG[1][j]);
                simdgroup_multiply_accumulate(accF[0][j], ma0, mf, accF[0][j]);
                simdgroup_multiply_accumulate(accF[1][j], ma1, mf, accF[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgG = smOutG + sg_id * 64u;
    threadgroup float* sgF = smOutF + sg_id * 64u;
    uint r0 = lane >> 3;
    uint c0 = lane & 7u;
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(accG[i][j], sgG, 8u);
            simdgroup_store(accF[i][j], sgF, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint gd = d0 + sg_c + j * 8u + c0;
            if (gd < p.D) {
                uint gm0 = m0 + sg_r + i * 8u + r0;
                if (gm0 < p.T) {
                    long off = long(gm0) * long(p.D) + long(gd);
                    float g = sgG[r0 * 8u + c0];
                    float f = sgF[r0 * 8u + c0];
                    out_fp32[off] = (1.0f - safe_tanh(f)) * dest[off] + safe_tanh(g) * message[off];
                }
                uint gm1 = m0 + sg_r + i * 8u + r0 + 4u;
                if (gm1 < p.T) {
                    long off = long(gm1) * long(p.D) + long(gd);
                    float g = sgG[(r0 + 4u) * 8u + c0];
                    float f = sgF[(r0 + 4u) * 8u + c0];
                    out_fp32[off] = (1.0f - safe_tanh(f)) * dest[off] + safe_tanh(g) * message[off];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

#if __METAL_VERSION__ >= 400
kernel void ctrl_gf_blend_prefill64_kernel(
    device const bfloat* ctrl_h   [[buffer(0)]],
    device const bfloat* gain_w   [[buffer(1)]],
    device const bfloat* forget_w [[buffer(2)]],
    device const float* dest      [[buffer(3)]],
    device const float* message   [[buffer(4)]],
    device float* out_fp32        [[buffer(5)]],
    constant CtrlParams& p        [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 64u;
    uint d0 = tgid.x * 64u;
    if (m0 >= p.T || d0 >= p.D) return;
    uint n_tok = min(64u, p.T - m0);

    threadgroup float smG[64 * 64];
    threadgroup float smF[64 * 64];

    auto tH = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(ctrl_h), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.T)));
    auto tG = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(gain_w), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.D)));
    auto tF = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(forget_w), dextents<int32_t, 2>(int32_t(p.rank), int32_t(p.D)));
    auto tOutG = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smG, extents<int32_t, 64, 64>());
    auto tOutF = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smF, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mH = tH.slice(0, int32_t(m0));
    auto mG = tG.slice(0, int32_t(d0));
    auto mF = tF.slice(0, int32_t(d0));
    op.run(mH, mG, tOutG);
    op.run(mH, mF, tOutF);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r0 = tid >> 4;
    uint c0 = (tid & 15u) * 4u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint r = pass * 8u + r0;
        if (r < n_tok) {
            uint gm = m0 + r;
            uint gd = d0 + c0;
            if (gd + 3u < p.D) {
                long off = long(gm) * long(p.D) + long(gd);
                float4 gv = reinterpret_cast<threadgroup float4*>(smG + r * 64u + c0)[0];
                float4 fv = reinterpret_cast<threadgroup float4*>(smF + r * 64u + c0)[0];
                float4 dv = reinterpret_cast<device const float4*>(dest + off)[0];
                float4 mv = reinterpret_cast<device const float4*>(message + off)[0];
                float4 tf = float4(safe_tanh(fv.x), safe_tanh(fv.y), safe_tanh(fv.z), safe_tanh(fv.w));
                float4 tg = float4(safe_tanh(gv.x), safe_tanh(gv.y), safe_tanh(gv.z), safe_tanh(gv.w));
                reinterpret_cast<device float4*>(out_fp32 + off)[0] = (1.0f - tf) * dv + tg * mv;
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    if (gd + k < p.D) {
                        long off = long(gm) * long(p.D) + long(gd + k);
                        out_fp32[off] = (1.0f - safe_tanh(smF[r * 64u + c0 + k])) * dest[off] +
                                        safe_tanh(smG[r * 64u + c0 + k]) * message[off];
                    }
                }
            }
        }
    }
}
#endif

struct SconvStaticParams {
    uint T;
    uint C;
    uint has_snap;
};

kernel void sconv_static_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* state        [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    device bfloat* snap         [[buffer(4)]],
    constant SconvStaticParams& p [[buffer(5)]],
    uint c                      [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float w0 = float(weight[long(c) * 4 + 0]);
    float w1 = float(weight[long(c) * 4 + 1]);
    float w2 = float(weight[long(c) * 4 + 2]);
    float w3 = float(weight[long(c) * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = float(state[0 * long(p.C) + long(c)]);
    float s1 = float(state[1 * long(p.C) + long(c)]);
    float s2 = float(state[2 * long(p.C) + long(c)]);

    for (uint t = 0; t < p.T; ++t) {
        float xt = float(x[long(t) * long(p.C) + long(c)]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        out[long(t) * long(p.C) + long(c)] = bfloat(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (p.has_snap != 0u) {
            device bfloat* sp = snap + long(t) * 3 * long(p.C);
            sp[0 * long(p.C) + long(c)] = bfloat(s0);
            sp[1 * long(p.C) + long(c)] = bfloat(s1);
            sp[2 * long(p.C) + long(c)] = bfloat(s2);
        }
    }
    state[0 * long(p.C) + long(c)] = bfloat(s0);
    state[1 * long(p.C) + long(c)] = bfloat(s1);
    state[2 * long(p.C) + long(c)] = bfloat(s2);
}

struct SconvStaticBatchedT1Params {
    uint n_seq;
    uint C;
    uint slots[64];
};

kernel void sconv_static_batched_t1_kernel(
    device const bfloat* x                  [[buffer(0)]],
    device const bfloat* weight             [[buffer(1)]],
    device bfloat* state                    [[buffer(2)]],
    device bfloat* out                      [[buffer(3)]],
    constant SconvStaticBatchedT1Params& p  [[buffer(4)]],
    uint2 gid                               [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint b = gid.y;
    if (c >= p.C || b >= p.n_seq) return;
    long C = long(p.C);
    long s_base = long(p.slots[b]) * 3L * C + long(c);
    float w0 = float(weight[long(c) * 4L + 0L]);
    float w1 = float(weight[long(c) * 4L + 1L]);
    float w2 = float(weight[long(c) * 4L + 2L]);
    float w3 = float(weight[long(c) * 4L + 3L]);
    float s0 = float(state[s_base]);
    float s1 = float(state[s_base + C]);
    float s2 = float(state[s_base + 2L * C]);
    float xt = float(x[long(b) * C + long(c)]);
    float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * 0.44721359549995793f;
    out[long(b) * C + long(c)] = bfloat(y);
    state[s_base] = bfloat(s1);
    state[s_base + C] = bfloat(s2);
    state[s_base + 2L * C] = bfloat(xt);
}

struct SconvDynamicParams {
    uint T;
    uint num_kv_heads;
    uint head_dim;
    uint has_snap;
};

kernel void sconv_dynamic_kernel(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* static_w [[buffer(1)]],
    device const bfloat* dyn_w    [[buffer(2)]],
    device bfloat* state          [[buffer(3)]],
    device bfloat* out            [[buffer(4)]],
    device bfloat* snap           [[buffer(5)]],
    constant SconvDynamicParams& p [[buffer(6)]],
    uint c                        [[thread_position_in_grid]])
{
    uint C = p.num_kv_heads * p.head_dim;
    if (c >= C) return;
    uint h = c / p.head_dim;

    float sw0 = float(static_w[0 * long(C) + long(c)]);
    float sw1 = float(static_w[1 * long(C) + long(c)]);
    float sw2 = float(static_w[2 * long(C) + long(c)]);
    float sw3 = float(static_w[3 * long(C) + long(c)]);
    const float inv_3 = 1.0f / 3.0f;

    float s0 = float(state[0 * long(C) + long(c)]);
    float s1 = float(state[1 * long(C) + long(c)]);
    float s2 = float(state[2 * long(C) + long(c)]);

    uint dyn_stride = p.num_kv_heads * 4u;
    for (uint t = 0; t < p.T; ++t) {
        float xt = float(x[long(t) * long(C) + long(c)]);
        device const bfloat* dw = dyn_w + long(t) * long(dyn_stride) + long(h) * 4;
        float tap0 = sw0 + float(dw[0]);
        float tap1 = sw1 + float(dw[1]);
        float tap2 = sw2 + float(dw[2]);
        float tap3 = sw3 + float(dw[3]);
        float y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
        out[long(t) * long(C) + long(c)] = bfloat(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (p.has_snap != 0u) {
            device bfloat* sp = snap + long(t) * 3 * long(C);
            sp[0 * long(C) + long(c)] = bfloat(s0);
            sp[1 * long(C) + long(c)] = bfloat(s1);
            sp[2 * long(C) + long(c)] = bfloat(s2);
        }
    }
    state[0 * long(C) + long(c)] = bfloat(s0);
    state[1 * long(C) + long(c)] = bfloat(s1);
    state[2 * long(C) + long(c)] = bfloat(s2);
}

kernel void sconv_static_prefill_kernel(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* weight   [[buffer(1)]],
    device const bfloat* state    [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant SconvStaticParams& p [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.C || t >= p.T) return;
    float w0 = float(weight[long(c) * 4 + 0]);
    float w1 = float(weight[long(c) * 4 + 1]);
    float w2 = float(weight[long(c) * 4 + 2]);
    float w3 = float(weight[long(c) * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = (t >= 3u) ? float(x[long(t - 3u) * long(p.C) + long(c)]) : float(state[long(t) * long(p.C) + long(c)]);
    float s1 = (t >= 2u) ? float(x[long(t - 2u) * long(p.C) + long(c)]) : float(state[long(t + 1u) * long(p.C) + long(c)]);
    float s2 = (t >= 1u) ? float(x[long(t - 1u) * long(p.C) + long(c)]) : float(state[long(t + 2u) * long(p.C) + long(c)]);
    float xt = float(x[long(t) * long(p.C) + long(c)]);
    float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
    out[long(t) * long(p.C) + long(c)] = bfloat(y);
}

kernel void sconv_dynamic_prefill_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* static_w  [[buffer(1)]],
    device const bfloat* dyn_w     [[buffer(2)]],
    device const bfloat* state     [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant SconvDynamicParams& p [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint C = p.num_kv_heads * p.head_dim;
    uint c = gid.x;
    uint t = gid.y;
    if (c >= C || t >= p.T) return;
    uint h = c / p.head_dim;
    float sw0 = float(static_w[0 * long(C) + long(c)]);
    float sw1 = float(static_w[1 * long(C) + long(c)]);
    float sw2 = float(static_w[2 * long(C) + long(c)]);
    float sw3 = float(static_w[3 * long(C) + long(c)]);
    const float inv_3 = 1.0f / 3.0f;
    float s0 = (t >= 3u) ? float(x[long(t - 3u) * long(C) + long(c)]) : float(state[long(t) * long(C) + long(c)]);
    float s1 = (t >= 2u) ? float(x[long(t - 2u) * long(C) + long(c)]) : float(state[long(t + 1u) * long(C) + long(c)]);
    float s2 = (t >= 1u) ? float(x[long(t - 1u) * long(C) + long(c)]) : float(state[long(t + 2u) * long(C) + long(c)]);
    float xt = float(x[long(t) * long(C) + long(c)]);
    uint dyn_stride = p.num_kv_heads * 4u;
    device const bfloat* dw = dyn_w + long(t) * long(dyn_stride) + long(h) * 4;
    float tap0 = sw0 + float(dw[0]);
    float tap1 = sw1 + float(dw[1]);
    float tap2 = sw2 + float(dw[2]);
    float tap3 = sw3 + float(dw[3]);
    float y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
    out[long(t) * long(C) + long(c)] = bfloat(y);
}

kernel void sconv_static_prefill_vec4_kernel(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* weight   [[buffer(1)]],
    device const bfloat* state    [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant SconvStaticParams& p [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint t0 = gid.y * 16u;
    uint C4 = p.C >> 2;
    if (c4 >= C4 || t0 >= p.T) return;
    uint c0 = c4 << 2;
    bfloat4 wb0 = reinterpret_cast<device const bfloat4*>(weight + long(c0 + 0u) * 4)[0];
    bfloat4 wb1 = reinterpret_cast<device const bfloat4*>(weight + long(c0 + 1u) * 4)[0];
    bfloat4 wb2 = reinterpret_cast<device const bfloat4*>(weight + long(c0 + 2u) * 4)[0];
    bfloat4 wb3 = reinterpret_cast<device const bfloat4*>(weight + long(c0 + 3u) * 4)[0];
    float4 w0 = float4(wb0.x, wb1.x, wb2.x, wb3.x);
    float4 w1 = float4(wb0.y, wb1.y, wb2.y, wb3.y);
    float4 w2 = float4(wb0.z, wb1.z, wb2.z, wb3.z);
    float4 w3 = float4(wb0.w, wb1.w, wb2.w, wb3.w);
    const float inv_sqrt5 = 0.44721359549995793f;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    device const bfloat4* st4 = reinterpret_cast<device const bfloat4*>(state);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

    float4 s0 = (t0 >= 3u) ? float4(x4[long(t0 - 3u) * long(C4) + long(c4)]) : float4(st4[long(t0) * long(C4) + long(c4)]);
    float4 s1 = (t0 >= 2u) ? float4(x4[long(t0 - 2u) * long(C4) + long(c4)]) : float4(st4[long(t0 + 1u) * long(C4) + long(c4)]);
    float4 s2 = (t0 >= 1u) ? float4(x4[long(t0 - 1u) * long(C4) + long(c4)]) : float4(st4[long(t0 + 2u) * long(C4) + long(c4)]);

    uint t1 = min(p.T, t0 + 16u);
    for (uint t = t0; t < t1; ++t) {
        float4 xt = float4(x4[long(t) * long(C4) + long(c4)]);
        float4 y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        out4[long(t) * long(C4) + long(c4)] = bfloat4(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

kernel void sconv_dynamic_prefill_vec4_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* static_w  [[buffer(1)]],
    device const bfloat* dyn_w     [[buffer(2)]],
    device const bfloat* state     [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant SconvDynamicParams& p [[buffer(5)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint C = p.num_kv_heads * p.head_dim;
    uint C4 = C >> 2;
    uint c4 = gid.x;
    uint t0 = gid.y * 16u;
    if (c4 >= C4 || t0 >= p.T) return;
    uint h = (c4 << 2) / p.head_dim;
    device const bfloat4* sw4 = reinterpret_cast<device const bfloat4*>(static_w);
    float4 sw0 = float4(sw4[0L * long(C4) + long(c4)]);
    float4 sw1 = float4(sw4[1L * long(C4) + long(c4)]);
    float4 sw2 = float4(sw4[2L * long(C4) + long(c4)]);
    float4 sw3 = float4(sw4[3L * long(C4) + long(c4)]);
    const float inv_3 = 1.0f / 3.0f;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    device const bfloat4* st4 = reinterpret_cast<device const bfloat4*>(state);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
    device const bfloat4* dw4 = reinterpret_cast<device const bfloat4*>(dyn_w);

    float4 s0 = (t0 >= 3u) ? float4(x4[long(t0 - 3u) * long(C4) + long(c4)]) : float4(st4[long(t0) * long(C4) + long(c4)]);
    float4 s1 = (t0 >= 2u) ? float4(x4[long(t0 - 2u) * long(C4) + long(c4)]) : float4(st4[long(t0 + 1u) * long(C4) + long(c4)]);
    float4 s2 = (t0 >= 1u) ? float4(x4[long(t0 - 1u) * long(C4) + long(c4)]) : float4(st4[long(t0 + 2u) * long(C4) + long(c4)]);

    uint t1 = min(p.T, t0 + 16u);
    for (uint t = t0; t < t1; ++t) {
        float4 xt = float4(x4[long(t) * long(C4) + long(c4)]);
        float4 dw = float4(dw4[long(t) * long(p.num_kv_heads) + long(h)]);
        float4 tap0 = sw0 + dw.x;
        float4 tap1 = sw1 + dw.y;
        float4 tap2 = sw2 + dw.z;
        float4 tap3 = sw3 + dw.w;
        float4 y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
        out4[long(t) * long(C4) + long(c4)] = bfloat4(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
    }
}

kernel void sconv_update_state_kernel(
    device const bfloat* x        [[buffer(0)]],
    device bfloat* state          [[buffer(1)]],
    constant SconvStaticParams& p [[buffer(2)]],
    uint c                        [[thread_position_in_grid]])
{
    if (c >= p.C || p.T == 0u) return;
    bfloat n0 = (p.T >= 3u) ? x[long(p.T - 3u) * long(p.C) + long(c)] : state[long(p.T) * long(p.C) + long(c)];
    bfloat n1 = (p.T >= 2u) ? x[long(p.T - 2u) * long(p.C) + long(c)] : state[long(p.T + 1u) * long(p.C) + long(c)];
    bfloat n2 = x[long(p.T - 1u) * long(p.C) + long(c)];
    state[0 * long(p.C) + long(c)] = n0;
    state[1 * long(p.C) + long(c)] = n1;
    state[2 * long(p.C) + long(c)] = n2;
}

struct AttnPrepQRParams {
    uint start_pos;
    uint T;
    uint is_local;
    uint n_heads;
    uint head_dim;
    uint d_rel;
    float qk_clip;
    float rel_clip;
    float log_n_floor;
    float log_alpha;
};

kernel void attn_prep_q_r_kernel(
    device bfloat* Q            [[buffer(0)]],
    device bfloat* R            [[buffer(1)]],
    device const bfloat* q_sc   [[buffer(2)]],
    device const bfloat* r_sc   [[buffer(3)]],
    constant AttnPrepQRParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    uint pos = p.start_pos + t;
    float tau = 1.0f;
    if (p.is_local == 0u) {
        float ratio = max(1.0f, float(pos + 1u) / p.log_n_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    device bfloat* q_ptr = Q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const bfloat* qs_ptr = q_sc + long(h) * long(p.head_dim);
    float qv[4];
    float sum_sq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        float v = float(q_ptr[d]) * float(qs_ptr[d]);
        qv[i] = v;
        sum_sq += v * v;
    }
    float norm = sqrt(simd_sum(sum_sq));
    float scale = min(1.0f, p.qk_clip / (norm + 1e-6f)) * tau;
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        q_ptr[d] = bfloat(qv[i] * scale);
    }

    device bfloat* r_ptr = R + (long(t) * long(p.n_heads) + long(h)) * long(p.d_rel);
    device const bfloat* rs_ptr = r_sc + long(h) * long(p.d_rel);
    float rv = (lane < p.d_rel) ? (float(r_ptr[lane]) * float(rs_ptr[lane])) : 0.0f;
    float r_norm = sqrt(simd_sum(rv * rv));
    float r_s = min(1.0f, p.rel_clip / (r_norm + 1e-6f)) * tau;
    if (lane < p.d_rel) {
        r_ptr[lane] = bfloat(rv * r_s);
    }
}

kernel void attn_prep_q_r_transpose_half_kernel(
    device const bfloat* Q      [[buffer(0)]],
    device bfloat* R            [[buffer(1)]],
    device const bfloat* q_sc   [[buffer(2)]],
    device const bfloat* r_sc   [[buffer(3)]],
    device half* Q_half         [[buffer(4)]],
    constant AttnPrepQRParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y * 4u + sg_id;
    if (h >= p.n_heads || t >= p.T) return;

    uint pos = p.start_pos + t;
    float tau = 1.0f;
    if (p.is_local == 0u) {
        float ratio = max(1.0f, float(pos + 1u) / p.log_n_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    device const bfloat4* q_ptr = reinterpret_cast<device const bfloat4*>(Q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim));
    device const bfloat4* qs_ptr = reinterpret_cast<device const bfloat4*>(q_sc + long(h) * long(p.head_dim));
    float4 qv = float4(q_ptr[lane]) * float4(qs_ptr[lane]);
    float norm = sqrt(simd_sum(metal::dot(qv, qv)));
    float scale = min(1.0f, p.qk_clip / (norm + 1e-6f)) * tau;
    device half4* qh_dst = reinterpret_cast<device half4*>(Q_half + (long(h) * long(p.T) + long(t)) * long(p.head_dim));
    qh_dst[lane] = half4(bfloat4(qv * scale));

    device bfloat* r_ptr = R + (long(t) * long(p.n_heads) + long(h)) * long(p.d_rel);
    device const bfloat* rs_ptr = r_sc + long(h) * long(p.d_rel);
    float rv = (lane < p.d_rel) ? (float(r_ptr[lane]) * float(rs_ptr[lane])) : 0.0f;
    float r_norm = sqrt(simd_sum(rv * rv));
    float r_s = min(1.0f, p.rel_clip / (r_norm + 1e-6f)) * tau;
    if (lane < p.d_rel) {
        r_ptr[lane] = bfloat(rv * r_s);
    }
}

struct AttnPrepKVParams {
    uint start_pos;
    uint T;
    uint cache_cap;
    uint is_local;
    uint n_kv_heads;
    uint head_dim;
    float qk_clip;
    float eps;
};

kernel void attn_prep_kv_kernel(
    device const bfloat* K_in [[buffer(0)]],
    device const bfloat* V_in [[buffer(1)]],
    device bfloat* k_cache    [[buffer(2)]],
    device bfloat* v_cache    [[buffer(3)]],
    constant AttnPrepKVParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.T) return;

    uint pos = p.start_pos + t;
    uint slot = (p.is_local != 0u) ? (pos % p.cache_cap) : pos;

    device const bfloat* kin = K_in + (long(t) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);
    device const bfloat* vin = V_in + (long(t) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        kv[i] = float(kin[d]);
        vv[i] = float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    float k_norm = sqrt(simd_sum(k_sq));
    float k_sc = min(1.0f, p.qk_clip / (k_norm + 1e-6f));
    float v_rstd = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.eps);

    device bfloat* kdst = k_cache + (long(slot) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);
    device bfloat* vdst = v_cache + (long(slot) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        kdst[d] = bfloat(kv[i] * k_sc);
        vdst[d] = bfloat(vv[i] * v_rstd);
    }
}

struct SconvKvAttnPrepParams {
    uint start_pos;
    uint T;
    uint cache_cap;
    uint n_kv_heads;
    uint head_dim;
    uint has_snap;
    float qk_clip;
    float eps;
};

kernel void sconv_static_kv_attn_prep_kernel(
    device const bfloat* K_in      [[buffer(0)]],
    device const bfloat* V_in      [[buffer(1)]],
    device const bfloat* k_w       [[buffer(2)]],
    device const bfloat* v_w       [[buffer(3)]],
    device bfloat* k_state         [[buffer(4)]],
    device bfloat* v_state         [[buffer(5)]],
    device bfloat* k_cache         [[buffer(6)]],
    device bfloat* v_cache         [[buffer(7)]],
    device bfloat* k_snap          [[buffer(8)]],
    device bfloat* v_snap          [[buffer(9)]],
    constant SconvKvAttnPrepParams& p [[buffer(10)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    uint h = tgid;
    if (h >= p.n_kv_heads) return;
    uint C = p.n_kv_heads * p.head_dim;
    uint d = tid;
    uint c = h * p.head_dim + d;
    const float inv_sqrt5 = 0.44721359549995793f;

    float kw0 = float(k_w[long(c) * 4 + 0]);
    float kw1 = float(k_w[long(c) * 4 + 1]);
    float kw2 = float(k_w[long(c) * 4 + 2]);
    float kw3 = float(k_w[long(c) * 4 + 3]);

    float vw0 = float(v_w[long(c) * 4 + 0]);
    float vw1 = float(v_w[long(c) * 4 + 1]);
    float vw2 = float(v_w[long(c) * 4 + 2]);
    float vw3 = float(v_w[long(c) * 4 + 3]);

    float ks0 = float(k_state[0 * long(C) + long(c)]);
    float ks1 = float(k_state[1 * long(C) + long(c)]);
    float ks2 = float(k_state[2 * long(C) + long(c)]);

    float vs0 = float(v_state[0 * long(C) + long(c)]);
    float vs1 = float(v_state[1 * long(C) + long(c)]);
    float vs2 = float(v_state[2 * long(C) + long(c)]);

    threadgroup float sm[32];

    for (uint t = 0u; t < p.T; ++t) {
        long in_off = long(t) * long(C) + long(c);
        float kxt = float(K_in[in_off]);
        float vxt = float(V_in[in_off]);
        float ky = float(bfloat((kw0 * ks0 + kw1 * ks1 + kw2 * ks2 + kw3 * kxt + kxt) * inv_sqrt5));
        float vy = float(bfloat((vw0 * vs0 + vw1 * vs1 + vw2 * vs2 + vw3 * vxt + vxt) * inv_sqrt5));

        ks0 = ks1; ks1 = ks2; ks2 = kxt;
        vs0 = vs1; vs1 = vs2; vs2 = vxt;

        if (p.has_snap != 0u) {
            long sp_off = long(t) * 3 * long(C) + long(c);
            k_snap[sp_off + 0 * long(C)] = bfloat(ks0);
            k_snap[sp_off + 1 * long(C)] = bfloat(ks1);
            k_snap[sp_off + 2 * long(C)] = bfloat(ks2);
            v_snap[sp_off + 0 * long(C)] = bfloat(vs0);
            v_snap[sp_off + 1 * long(C)] = bfloat(vs1);
            v_snap[sp_off + 2 * long(C)] = bfloat(vs2);
        }

        float k_sq = tg_reduce_sum(ky * ky, tid, tg_size, sm);
        float v_sq = tg_reduce_sum(vy * vy, tid, tg_size, sm);
        float k_sc = min(1.0f, p.qk_clip / (sqrt(k_sq) + 1e-6f));
        float v_rstd = rsqrt(v_sq / float(p.head_dim) + p.eps);

        uint slot = (p.start_pos + t) % p.cache_cap;
        long dst_off = (long(slot) * long(p.n_kv_heads) + long(h)) * long(p.head_dim) + long(d);
        k_cache[dst_off] = bfloat(ky * k_sc);
        v_cache[dst_off] = bfloat(vy * v_rstd);
    }

    k_state[0 * long(C) + long(c)] = bfloat(ks0);
    k_state[1 * long(C) + long(c)] = bfloat(ks1);
    k_state[2 * long(C) + long(c)] = bfloat(ks2);
    v_state[0 * long(C) + long(c)] = bfloat(vs0);
    v_state[1 * long(C) + long(c)] = bfloat(vs1);
    v_state[2 * long(C) + long(c)] = bfloat(vs2);
}

kernel void attn_prep_kv_fp8_kernel(
    device const bfloat* K_in  [[buffer(0)]],
    device const bfloat* V_in  [[buffer(1)]],
    device uchar* k_cache_fp8  [[buffer(2)]],
    device uchar* v_cache_fp8  [[buffer(3)]],
    device float* k_scale_fp8  [[buffer(4)]],
    device float* v_scale_fp8  [[buffer(5)]],
    constant AttnPrepKVParams& p [[buffer(6)]],
    device const int* block_table [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.T) return;

    uint pos = p.start_pos + t;
    long phys = (p.is_local != 0u) ? long(pos % p.cache_cap) : (long(block_table[pos >> 6]) * 64L + long(pos & 63u));

    device const bfloat* kin = K_in + (long(t) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);
    device const bfloat* vin = V_in + (long(t) * long(p.n_kv_heads) + long(h)) * long(p.head_dim);

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        kv[i] = float(kin[d]);
        vv[i] = float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    float k_norm = sqrt(simd_sum(k_sq));
    float k_sc = min(1.0f, p.qk_clip / (k_norm + 1e-6f));
    float v_rstd = rsqrt(simd_sum(v_sq) / float(p.head_dim) + p.eps);

    float km = 0.0f, vm = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        kv[i] *= k_sc;
        vv[i] *= v_rstd;
        km = max(km, fabs(kv[i]));
        vm = max(vm, fabs(vv[i]));
    }
    float k_amax = simd_max(km);
    float v_amax = simd_max(vm);
    float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
    float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
    float inv_ks = 1.0f / ks;
    float inv_vs = 1.0f / vs;

    long sc_idx = phys * long(p.n_kv_heads) + long(h);
    if (lane == 0u) {
        k_scale_fp8[sc_idx] = ks;
        v_scale_fp8[sc_idx] = vs;
    }
    device uchar* kdst = k_cache_fp8 + sc_idx * long(p.head_dim);
    device uchar* vdst = v_cache_fp8 + sc_idx * long(p.head_dim);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        kdst[d] = f32_to_e4m3(kv[i] * inv_ks);
        vdst[d] = f32_to_e4m3(vv[i] * inv_vs);
    }
}

struct RelMatmulParams {
    uint M;
    uint d_rel;
    uint rel_extent;
};

kernel void rel_logits_matmul_kernel(
    device const bfloat* R        [[buffer(0)]],
    device const bfloat* rel_proj [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant RelMatmulParams& p   [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint m = gid.y;
    if (m >= p.M || col >= p.rel_extent) return;
    device const bfloat* r_row = R + long(m) * long(p.d_rel);
    float acc = 0.0f;
    for (uint k = 0; k < p.d_rel; ++k) {
        acc = fma(float(r_row[k]), float(rel_proj[long(k) * long(p.rel_extent) + long(col)]), acc);
    }
    out[long(m) * long(p.rel_extent) + long(col)] = bfloat(acc);
}

#if __METAL_VERSION__ >= 400
kernel void rel_logits_matmul_tiled128x64_kernel(
    device const bfloat* R        [[buffer(0)]],
    device const bfloat* rel_proj [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant RelMatmulParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 128u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.rel_extent) return;
    auto tR = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(R), dextents<int32_t, 2>(int32_t(p.d_rel), int32_t(p.M)));
    auto tP = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(rel_proj), dextents<int32_t, 2>(int32_t(p.rel_extent), int32_t(p.d_rel)));
    auto tO = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(out, dextents<int32_t, 2>(int32_t(p.rel_extent), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mR = tR.slice(0, int32_t(m0));
    auto mP = tP.slice(int32_t(n0), 0);
    auto mO = tO.slice(int32_t(n0), int32_t(m0));
    op.run(mR, mP, mO);
}
#endif

kernel void rel_logits_matmul_tiled_kernel(
    device const bfloat* R        [[buffer(0)]],
    device const bfloat* rel_proj [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant RelMatmulParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tid                      [[thread_index_in_threadgroup]])
{
#if __METAL_VERSION__ >= 400
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.rel_extent) return;
    auto tR = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(R), dextents<int32_t, 2>(int32_t(p.d_rel), int32_t(p.M)));
    auto tP = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(rel_proj), dextents<int32_t, 2>(int32_t(p.rel_extent), int32_t(p.d_rel)));
    auto tO = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(out, dextents<int32_t, 2>(int32_t(p.rel_extent), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mR = tR.slice(0, int32_t(m0));
    auto mP = tP.slice(int32_t(n0), 0);
    auto mO = tO.slice(int32_t(n0), int32_t(m0));
    op.run(mR, mP, mO);
#else
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.rel_extent) return;
    threadgroup bfloat smR[32 * 36];
    threadgroup bfloat smP[32 * 36];
    threadgroup float smOut[4 * 64];

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint idx = pass * 128u + tid;
        uint r = idx >> 3;
        uint c = (idx & 7u) * 4u;
        uint gm = m0 + r;
        if (gm < p.M && c < p.d_rel) {
            bfloat4 v = reinterpret_cast<device const bfloat4*>(R + long(gm) * long(p.d_rel) + long(c))[0];
            smR[r * 36u + c + 0u] = v.x;
            smR[r * 36u + c + 1u] = v.y;
            smR[r * 36u + c + 2u] = v.z;
            smR[r * 36u + c + 3u] = v.w;
        } else {
            smR[r * 36u + c + 0u] = bfloat(0.0f);
            smR[r * 36u + c + 1u] = bfloat(0.0f);
            smR[r * 36u + c + 2u] = bfloat(0.0f);
            smR[r * 36u + c + 3u] = bfloat(0.0f);
        }
        uint gn = n0 + c;
        if (r < p.d_rel && gn + 3u < p.rel_extent) {
            bfloat4 v = reinterpret_cast<device const bfloat4*>(rel_proj + long(r) * long(p.rel_extent) + long(gn))[0];
            smP[r * 36u + c + 0u] = v.x;
            smP[r * 36u + c + 1u] = v.y;
            smP[r * 36u + c + 2u] = v.z;
            smP[r * 36u + c + 3u] = v.w;
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                smP[r * 36u + c + j] = (r < p.d_rel && gn + j < p.rel_extent)
                    ? rel_proj[long(r) * long(p.rel_extent) + long(gn + j)]
                    : bfloat(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 16u;
    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
        simdgroup_load(ma0, smR + (sg_r + 0u) * 36u + kk, 36u);
        simdgroup_load(ma1, smR + (sg_r + 8u) * 36u + kk, 36u);
        simdgroup_load(mb0, smP + kk * 36u + (sg_c + 0u), 36u);
        simdgroup_load(mb1, smP + kk * 36u + (sg_c + 8u), 36u);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }

    threadgroup float* sgOut = smOut + sg_id * 64u;
    uint r0 = lane >> 3;
    uint c0 = lane & 7u;
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            simdgroup_store(acc[i][j], sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint gn = n0 + sg_c + j * 8u + c0;
            if (gn < p.rel_extent) {
                uint gm0 = m0 + sg_r + i * 8u + r0;
                if (gm0 < p.M) out[long(gm0) * long(p.rel_extent) + long(gn)] = bfloat(sgOut[r0 * 8u + c0]);
                uint gm1 = gm0 + 4u;
                if (gm1 < p.M) out[long(gm1) * long(p.rel_extent) + long(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

struct AttnParams {
    uint start_pos;
    uint T;
    uint cache_cap;
    uint is_local;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rel_extent;
};

kernel void attention_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos + t;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    device const bfloat* q_ptr = Q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const bfloat* r_ptr = rel_logits + (long(t) * long(p.n_heads) + long(h)) * long(p.rel_extent);
    float qv[4];
    for (uint i = 0; i < 4; ++i) {
        qv[i] = float(q_ptr[lane + i * 32u]);
    }
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float sink_logit = float(sinks[long(t) * long(p.n_heads) + long(h)]);
    float m_val = sink_logit;
    float l_val = 1.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);
    for (uint kp = k_start; kp < k_end; ++kp) {
        uint slot = (p.is_local != 0u) ? (kp % p.cache_cap) : kp;
        device const bfloat* k_ptr = k_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* v_ptr = v_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            dot = fma(qv[i], float(k_ptr[lane + i * 32u]), dot);
        }
        dot = simd_sum(dot) * inv_sqrt_d;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            dot += float(r_ptr[dist]);
        }
        float m_new = max(m_val, dot);
        float alpha = exp(m_val - m_new);
        float pr = exp(dot - m_new);
        l_val = l_val * alpha + pr;
        for (uint i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + pr * float(v_ptr[lane + i * 32u]);
        }
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device const bfloat* g_ptr = gate + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device bfloat* o_ptr = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        float gv = float(g_ptr[d]);
        float sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[d] = bfloat(acc[i] * inv_l * sig);
    }
}

kernel void attention_fp8_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos + t;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    device const bfloat* q_ptr = Q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const bfloat* r_ptr = rel_logits + (long(t) * long(p.n_heads) + long(h)) * long(p.rel_extent);
    float qv[4];
    for (uint i = 0; i < 4; ++i) {
        qv[i] = float(q_ptr[lane + i * 32u]);
    }
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float sink_logit = float(sinks[long(t) * long(p.n_heads) + long(h)]);
    float m_val = sink_logit;
    float l_val = 1.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint kp = k_start; kp < k_end; ++kp) {
        long phys = (p.is_local != 0u) ? long(kp % p.cache_cap) : (long(block_table[kp >> 6]) * 64L + long(kp & 63u));
        long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
        float ks = k_scale_fp8[sc_idx];
        float vs = v_scale_fp8[sc_idx];
        device const uchar* k_ptr = k_cache_fp8 + sc_idx * long(p.head_dim);
        device const uchar* v_ptr = v_cache_fp8 + sc_idx * long(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            dot = fma(qv[i], e4m3_to_f32(k_ptr[lane + i * 32u]), dot);
        }
        dot = simd_sum(dot) * inv_sqrt_d * ks;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            dot += float(r_ptr[dist]);
        }
        float m_new = max(m_val, dot);
        float alpha = exp(m_val - m_new);
        float pr = exp(dot - m_new);
        float pvs = pr * vs;
        l_val = l_val * alpha + pr;
        for (uint i = 0; i < 4; ++i) {
            acc[i] = acc[i] * alpha + pvs * e4m3_to_f32(v_ptr[lane + i * 32u]);
        }
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device const bfloat* g_ptr = gate + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device bfloat* o_ptr = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    for (uint i = 0; i < 4; ++i) {
        uint d = lane + i * 32u;
        float gv = float(g_ptr[d]);
        float sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[d] = bfloat(acc[i] * inv_l * sig);
    }
}

struct AttnSplitKParams {
    uint start_pos;
    uint T;
    uint cache_cap;
    uint is_local;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rel_extent;
    uint num_splits;
};

kernel void attention_fp8_splitk_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device float2* part_ml          [[buffer(6)]],
    device float* part_acc          [[buffer(7)]],
    constant AttnSplitKParams& p    [[buffer(8)]],
    device const int* block_table   [[buffer(9)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.T || sp >= p.num_splits) return;

    uint q_pos = p.start_pos + t;
    uint k_end = q_pos + 1u;
    uint chunk = (k_end + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = sp * chunk;
    uint ke_pos = min(k_end, ks_pos + chunk);

    long base_sp = (long(t) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
    if (ks_pos >= ke_pos) {
        if (lane == 0u) {
            part_ml[base_sp] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    device const bfloat* q_ptr = Q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const bfloat* r_ptr = rel_logits + (long(t) * long(p.n_heads) + long(h)) * long(p.rel_extent);
    float qv0 = float(q_ptr[lane]);
    float qv1 = float(q_ptr[lane + 32u]);
    float qv2 = float(q_ptr[lane + 64u]);
    float qv3 = float(q_ptr[lane + 96u]);
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kp = ks_pos; kp < ke_pos; ++kp) {
        long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
        long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
        float ks = k_scale_fp8[sc_idx];
        float vs = v_scale_fp8[sc_idx];
        device const uchar* k_ptr = k_cache_fp8 + sc_idx * long(p.head_dim);
        device const uchar* v_ptr = v_cache_fp8 + sc_idx * long(p.head_dim);
        float dot = fma(qv0, e4m3_to_f32(k_ptr[lane]), 0.0f);
        dot = fma(qv1, e4m3_to_f32(k_ptr[lane + 32u]), dot);
        dot = fma(qv2, e4m3_to_f32(k_ptr[lane + 64u]), dot);
        dot = fma(qv3, e4m3_to_f32(k_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d * ks;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            dot += float(r_ptr[dist]);
        }
        float m_new = max(m_val, dot);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        float pvs = pr * vs;
        l_val = l_val * alpha + pr;
        a0 = a0 * alpha + pvs * e4m3_to_f32(v_ptr[lane]);
        a1 = a1 * alpha + pvs * e4m3_to_f32(v_ptr[lane + 32u]);
        a2 = a2 * alpha + pvs * e4m3_to_f32(v_ptr[lane + 64u]);
        a3 = a3 * alpha + pvs * e4m3_to_f32(v_ptr[lane + 96u]);
        m_val = m_new;
    }

    if (lane == 0u) {
        part_ml[base_sp] = float2(m_val, l_val);
    }
    device float* pa = part_acc + base_sp * long(p.head_dim);
    pa[lane] = a0;
    pa[lane + 32u] = a1;
    pa[lane + 64u] = a2;
    pa[lane + 96u] = a3;
}

kernel void attention_fp8_reduce_kernel(
    device const float2* part_ml    [[buffer(0)]],
    device const float* part_acc    [[buffer(1)]],
    device const bfloat* gate       [[buffer(2)]],
    device const bfloat* sinks      [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant AttnSplitKParams& p    [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    float m_val = float(sinks[long(t) * long(p.n_heads) + long(h)]);
    float l_val = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    long base = (long(t) * long(p.n_heads) + long(h)) * long(p.num_splits);
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[base + long(sp)];
        if (ml.y <= 0.0f) continue;
        float m_new = max(m_val, ml.x);
        float c1 = exp(m_val - m_new);
        float c2 = exp(ml.x - m_new);
        device const float* pa = part_acc + (base + long(sp)) * long(p.head_dim);
        l_val = l_val * c1 + ml.y * c2;
        a0 = a0 * c1 + pa[lane] * c2;
        a1 = a1 * c1 + pa[lane + 32u] * c2;
        a2 = a2 * c1 + pa[lane + 64u] * c2;
        a3 = a3 * c1 + pa[lane + 96u] * c2;
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device const bfloat* g_ptr = gate + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device bfloat* o_ptr = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    o_ptr[lane]       = bfloat(a0 * inv_l / (1.0f + exp(-float(g_ptr[lane]))));
    o_ptr[lane + 32u] = bfloat(a1 * inv_l / (1.0f + exp(-float(g_ptr[lane + 32u]))));
    o_ptr[lane + 64u] = bfloat(a2 * inv_l / (1.0f + exp(-float(g_ptr[lane + 64u]))));
    o_ptr[lane + 96u] = bfloat(a3 * inv_l / (1.0f + exp(-float(g_ptr[lane + 96u]))));
}

kernel void attention_local_prefill_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 16u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(16u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint q_pos_min = p.start_pos + tg_t_base;
    uint k_start_min = (p.is_local != 0u && q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    uint k_end_max = q_pos_min + nt;

#if __METAL_VERSION__ >= 400
    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = half(float(v.x) * inv_sqrt_d);
            sQ[base + 1u] = half(float(v.y) * inv_sqrt_d);
            sQ[base + 2u] = half(float(v.z) * inv_sqrt_d);
            sQ[base + 3u] = half(float(v.w) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(sQ, extents<int32_t, 128, 16>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline>(sS, extents<int32_t, 32, 16>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(sP, extents<int32_t, 32, 16>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(16, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = k_start_min; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                bfloat4 v = kp4[i];
                uint dst = kv_r * 128u + kv_c + i * 4u;
                sKV[dst + 0u] = half(v.x);
                sKV[dst + 1u] = half(v.y);
                sKV[dst + 2u] = half(v.z);
                sKV[dst + 3u] = half(v.w);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            uint q_k_start = (p.is_local != 0u && qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp >= q_k_start && kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp >= q_k_start && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = half(pr);
                } else {
                    sP[tid * 32u + j] = 0.0h;
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) sP[tid * 32u + j] = 0.0h;
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                bfloat4 v = vp4[i];
                uint dst = kv_r * 128u + kv_c + i * 4u;
                sKV[dst + 0u] = half(v.x);
                sKV[dst + 1u] = half(v.y);
                sKV[dst + 2u] = half(v.z);
                sKV[dst + 3u] = half(v.w);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sL[r] * (1.0f + exp(-gv))));
            }
        }
    }
#else
    threadgroup bfloat sQ[16 * 128];
    threadgroup bfloat sKV[32 * 132];
    threadgroup float sS[16 * 32];
    threadgroup bfloat sP[16 * 32];
    threadgroup float sO[16 * 128];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = bfloat(float(v.x) * inv_sqrt_d);
            sQ[base + 1u] = bfloat(float(v.y) * inv_sqrt_d);
            sQ[base + 2u] = bfloat(float(v.z) * inv_sqrt_d);
            sQ[base + 3u] = bfloat(float(v.w) * inv_sqrt_d);
            sO[base + 0u] = 0.0f;
            sO[base + 1u] = 0.0f;
            sO[base + 2u] = 0.0f;
            sO[base + 3u] = 0.0f;
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            sQ[r_load * 128u + c_load + i] = bfloat(0.0f);
            sO[r_load * 128u + c_load + i] = 0.0f;
        }
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = (sg_id >> 1) * 8u;
    uint sg_c_s = (sg_id & 1u) * 16u;
    uint sg_c_o = (sg_id & 1u) * 64u;
    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = k_start_min; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                bfloat4 v = kp4[i];
                uint dst = kv_r * 132u + kv_c + i * 4u;
                sKV[dst + 0u] = v.x;
                sKV[dst + 1u] = v.y;
                sKV[dst + 2u] = v.z;
                sKV[dst + 3u] = v.w;
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> accS0(0.0f);
        simdgroup_matrix<float, 8, 8> accS1(0.0f);
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma, sQ + sg_r * 128u + dd, 128u);
            simdgroup_load(mb0, sKV + (sg_c_s + 0u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_load(mb1, sKV + (sg_c_s + 8u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(accS0, ma, mb0, accS0);
            simdgroup_multiply_accumulate(accS1, ma, mb1, accS1);
        }
        simdgroup_store(accS0, sS + sg_r * 32u + sg_c_s, 32u);
        simdgroup_store(accS1, sS + sg_r * 32u + sg_c_s + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            uint q_k_start = (p.is_local != 0u && qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp >= q_k_start && kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp >= q_k_start && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = bfloat(pr);
                } else {
                    sP[tid * 32u + j] = bfloat(0.0f);
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) {
                sP[tid * 32u + j] = bfloat(0.0f);
            }
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                bfloat4 v = vp4[i];
                uint dst = kv_r * 132u + kv_c + i * 4u;
                sKV[dst + 0u] = v.x;
                sKV[dst + 1u] = v.y;
                sKV[dst + 2u] = v.z;
                sKV[dst + 3u] = v.w;
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al_r = sAlpha[r_load];
        for (uint i = 0u; i < 16u; ++i) {
            sO[r_load * 128u + c_load + i] *= al_r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint cc = 0u; cc < 64u; cc += 8u) {
            simdgroup_matrix<float, 8, 8> accO;
            simdgroup_load(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
            for (uint jj = 0u; jj < 32u; jj += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mp, mv;
                simdgroup_load(mp, sP + sg_r * 32u + jj, 32u);
                simdgroup_load(mv, sKV + jj * 132u + sg_c_o + cc, 132u);
                simdgroup_multiply_accumulate(accO, mp, mv, accO);
            }
            simdgroup_store(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_load < nt) {
        uint tt = tg_t_base + r_load;
        float inv_l = 1.0f / sL[r_load];
        device const bfloat* gp = gate + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        device bfloat* op = out + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        for (uint i = 0u; i < 16u; ++i) {
            float gv = float(gp[i]);
            op[i] = bfloat(sO[r_load * 128u + c_load + i] * inv_l / (1.0f + exp(-gv)));
        }
    }
#endif
}

kernel void attention_fp8_prefill4_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 16u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(16u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint k_end_max = p.start_pos + tg_t_base + nt;

#if __METAL_VERSION__ >= 400
    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = half(v.x);
            sQ[base + 1u] = half(v.y);
            sQ[base + 2u] = half(v.z);
            sQ[base + 3u] = half(v.w);
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(sQ, extents<int32_t, 128, 16>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline>(sS, extents<int32_t, 32, 16>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(sP, extents<int32_t, 32, 16>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(16, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half ks = half(k_scale_fp8[sc_idx] * inv_sqrt_d);
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = kp4[i];
                uint dst = kv_r * 128u + kv_c + i * 4u;
                sKV[dst + 0u] = kE4M3Half[b4.x] * ks;
                sKV[dst + 1u] = kE4M3Half[b4.y] * ks;
                sKV[dst + 2u] = kE4M3Half[b4.z] * ks;
                sKV[dst + 3u] = kE4M3Half[b4.w] * ks;
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = half(pr);
                } else {
                    sP[tid * 32u + j] = 0.0h;
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) sP[tid * 32u + j] = 0.0h;
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half vs = half(v_scale_fp8[sc_idx]);
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = vp4[i];
                uint dst = kv_r * 128u + kv_c + i * 4u;
                sKV[dst + 0u] = kE4M3Half[b4.x] * vs;
                sKV[dst + 1u] = kE4M3Half[b4.y] * vs;
                sKV[dst + 2u] = kE4M3Half[b4.z] * vs;
                sKV[dst + 3u] = kE4M3Half[b4.w] * vs;
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sL[r] * (1.0f + exp(-gv))));
            }
        }
    }
#else
    threadgroup bfloat sQ[16 * 128];
    threadgroup bfloat sKV[32 * 132];
    threadgroup float sS[16 * 32];
    threadgroup bfloat sP[16 * 32];
    threadgroup float sO[16 * 128];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = v.x;
            sQ[base + 1u] = v.y;
            sQ[base + 2u] = v.z;
            sQ[base + 3u] = v.w;
            sO[base + 0u] = 0.0f;
            sO[base + 1u] = 0.0f;
            sO[base + 2u] = 0.0f;
            sO[base + 3u] = 0.0f;
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            sQ[r_load * 128u + c_load + i] = bfloat(0.0f);
            sO[r_load * 128u + c_load + i] = 0.0f;
        }
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = (sg_id >> 1) * 8u;
    uint sg_c_s = (sg_id & 1u) * 16u;
    uint sg_c_o = (sg_id & 1u) * 64u;
    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            float ks = k_scale_fp8[sc_idx] * inv_sqrt_d;
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = kp4[i];
                uint dst = kv_r * 132u + kv_c + i * 4u;
                sKV[dst + 0u] = bfloat(e4m3_to_f32(b4.x) * ks);
                sKV[dst + 1u] = bfloat(e4m3_to_f32(b4.y) * ks);
                sKV[dst + 2u] = bfloat(e4m3_to_f32(b4.z) * ks);
                sKV[dst + 3u] = bfloat(e4m3_to_f32(b4.w) * ks);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> accS0(0.0f);
        simdgroup_matrix<float, 8, 8> accS1(0.0f);
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma, sQ + sg_r * 128u + dd, 128u);
            simdgroup_load(mb0, sKV + (sg_c_s + 0u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_load(mb1, sKV + (sg_c_s + 8u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(accS0, ma, mb0, accS0);
            simdgroup_multiply_accumulate(accS1, ma, mb1, accS1);
        }
        simdgroup_store(accS0, sS + sg_r * 32u + sg_c_s, 32u);
        simdgroup_store(accS1, sS + sg_r * 32u + sg_c_s + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = bfloat(pr);
                } else {
                    sP[tid * 32u + j] = bfloat(0.0f);
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) {
                sP[tid * 32u + j] = bfloat(0.0f);
            }
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            float vs = v_scale_fp8[sc_idx];
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = vp4[i];
                uint dst = kv_r * 132u + kv_c + i * 4u;
                sKV[dst + 0u] = bfloat(e4m3_to_f32(b4.x) * vs);
                sKV[dst + 1u] = bfloat(e4m3_to_f32(b4.y) * vs);
                sKV[dst + 2u] = bfloat(e4m3_to_f32(b4.z) * vs);
                sKV[dst + 3u] = bfloat(e4m3_to_f32(b4.w) * vs);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) {
                sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al_r = sAlpha[r_load];
        for (uint i = 0u; i < 16u; ++i) {
            sO[r_load * 128u + c_load + i] *= al_r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint cc = 0u; cc < 64u; cc += 8u) {
            simdgroup_matrix<float, 8, 8> accO;
            simdgroup_load(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
            for (uint jj = 0u; jj < 32u; jj += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mp, mv;
                simdgroup_load(mp, sP + sg_r * 32u + jj, 32u);
                simdgroup_load(mv, sKV + jj * 132u + sg_c_o + cc, 132u);
                simdgroup_multiply_accumulate(accO, mp, mv, accO);
            }
            simdgroup_store(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_load < nt) {
        uint tt = tg_t_base + r_load;
        float inv_l = 1.0f / sL[r_load];
        device const bfloat* gp = gate + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        device bfloat* op = out + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        for (uint i = 0u; i < 16u; ++i) {
            float gv = float(gp[i]);
            op[i] = bfloat(sO[r_load * 128u + c_load + i] * inv_l / (1.0f + exp(-gv)));
        }
    }
#endif
}

#if __METAL_VERSION__ >= 400
kernel void attention_local_prefill32_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 32u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(32u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint q_pos_min = p.start_pos + tg_t_base;
    uint k_start_min = (p.is_local != 0u && q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    uint k_end_max = q_pos_min + nt;

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = half(float(v.x) * inv_sqrt_d);
            sQ[base + 1u] = half(float(v.y) * inv_sqrt_d);
            sQ[base + 2u] = half(float(v.z) * inv_sqrt_d);
            sQ[base + 3u] = half(float(v.w) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 32u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 32u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = k_start_min; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(c_load);
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                bfloat4 v = kp4[i];
                uint dst = r_load * 128u + c_load + i * 4u;
                sKV[dst + 0u] = half(v.x);
                sKV[dst + 1u] = half(v.y);
                sKV[dst + 2u] = half(v.z);
                sKV[dst + 3u] = half(v.w);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < nt) {
                uint qp = p.start_pos + tg_t_base + q_row;
                uint q_k_start = (p.is_local != 0u && qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
                device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[8];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]);
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = exp(m_old - m_new);
                float l_loc = 0.0f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float pr = exp(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 32u + j] = half(pr);
                    } else {
                        sP[q_row * 32u + j] = 0.0h;
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(c_load);
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + base_kv);
            for (uint i = 0u; i < 8u; ++i) {
                reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(vp4[i]);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sL[r] * (1.0f + exp(-gv))));
            }
        }
    }
}

kernel void attention_fp8_prefill32_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 32u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(32u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint k_end_max = p.start_pos + tg_t_base + nt;

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = half(v.x);
            sQ[base + 1u] = half(v.y);
            sQ[base + 2u] = half(v.z);
            sQ[base + 3u] = half(v.w);
        }
    } else {
        for (uint i = 0u; i < 32u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 32u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half ks = half(k_scale_fp8[sc_idx] * inv_sqrt_d);
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim) + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = kp4[i];
                uint dst = r_load * 128u + c_load + i * 4u;
                sKV[dst + 0u] = kE4M3Half[b4.x] * ks;
                sKV[dst + 1u] = kE4M3Half[b4.y] * ks;
                sKV[dst + 2u] = kE4M3Half[b4.z] * ks;
                sKV[dst + 3u] = kE4M3Half[b4.w] * ks;
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < nt) {
                uint qp = p.start_pos + tg_t_base + q_row;
                device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[8];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]);
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float m_new = max(m_old, m_loc);
                float al = exp(m_old - m_new);
                float l_loc = 0.0f;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float pr = exp(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 32u + j] = half(pr);
                    } else {
                        sP[q_row * 32u + j] = 0.0h;
                    }
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                if (sub_c == 0u) {
                    sAlpha[q_row] = al;
                    sM[q_row] = m_new;
                    sL[q_row] = sL[q_row] * al + l_loc;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half vs = half(v_scale_fp8[sc_idx]);
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim) + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = vp4[i];
                reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] =
                    half4(kE4M3Half[b4.x], kE4M3Half[b4.y], kE4M3Half[b4.z], kE4M3Half[b4.w]) * vs;
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sL[r] * (1.0f + exp(-gv))));
            }
        }
    }
}
kernel void attention_local_prefill64_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 64u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(64u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint q_pos_min = p.start_pos + tg_t_base;
    uint k_start_min = (p.is_local != 0u && q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    uint k_end_max = q_pos_min + nt;

    threadgroup half sQ[64 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[64 * 32];
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);
    threadgroup float* sAlpha = sS + 1024u;

    uint q_r = tid >> 2;
    uint q_c = (tid & 3u) * 32u;
    if (q_r < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + q_r) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(q_c));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            reinterpret_cast<threadgroup half4*>(sQ + q_r * 128u + q_c)[i] = half4(float4(v) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sQ + q_r * 128u + q_c)[i] = half4(0.0h);
    }

    uint q_row = tid >> 2;
    uint sub_c = tid & 3u;
    uint j0_s = sub_c * 8u;
    float m_cur = (q_row < nt) ? float(sinks[long(tg_t_base + q_row) * long(p.n_heads) + long(h)]) : -1e30f;
    float l_cur = 1.0f;

    uint kv_r = tid >> 3;
    uint kv_c = (tid & 7u) * 16u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sQ, extents<int32_t, 128, 64>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(sS, extents<int32_t, 32, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(sP, extents<int32_t, 32, 64>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(64, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = k_start_min; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + base_kv);
            for (uint i = 0u; i < 4u; ++i) {
                reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(kp4[i]);
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vals[8];
        half p_out[8];
        float al = 1.0f;
        if (q_row < nt) {
            uint qp = p.start_pos + tg_t_base + q_row;
            uint q_k_start = (p.is_local != 0u && qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
            device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_loc = -1e30f;
            for (uint jj = 0u; jj < 8u; ++jj) {
                uint j = j0_s + jj;
                uint kp = kp0 + j;
                if (j < n_kv && kp >= q_k_start && kp <= qp) {
                    float val = sS[q_row * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    vals[jj] = val;
                    m_loc = max(m_loc, val);
                } else {
                    vals[jj] = -1e30f;
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            float m_new = max(m_cur, m_loc);
            al = exp(m_cur - m_new);
            float l_loc = 0.0f;
            for (uint jj = 0u; jj < 8u; ++jj) {
                uint j = j0_s + jj;
                uint kp = kp0 + j;
                if (j < n_kv && kp >= q_k_start && kp <= qp) {
                    float pr = exp(vals[jj] - m_new);
                    l_loc += pr;
                    p_out[jj] = half(pr);
                } else {
                    p_out[jj] = 0.0h;
                }
            }
            l_loc += simd_shuffle_xor(l_loc, 1u);
            l_loc += simd_shuffle_xor(l_loc, 2u);
            m_cur = m_new;
            l_cur = l_cur * al + l_loc;
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) p_out[jj] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = p_out[jj];
        if (sub_c == 0u) sAlpha[q_row] = al;

        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(kp % p.cache_cap);
            long base_kv = (phys * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c);
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + base_kv);
            for (uint i = 0u; i < 4u; ++i) {
                reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(vp4[i]);
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_c == 0u) sAlpha[q_row] = l_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sAlpha[r] * (1.0f + exp(-gv))));
            }
        }
    }
}

kernel void attention_fp8_prefill64_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 64u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(64u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint k_end_max = p.start_pos + tg_t_base + nt;

    threadgroup half sQ[64 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[64 * 32];
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);
    threadgroup float* sAlpha = sS + 1024u;

    uint q_r = tid >> 2;
    uint q_c = (tid & 3u) * 32u;
    if (q_r < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + q_r) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(q_c));
        for (uint i = 0u; i < 8u; ++i) {
            reinterpret_cast<threadgroup half4*>(sQ + q_r * 128u + q_c)[i] = half4(qp[i]);
        }
    } else {
        for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sQ + q_r * 128u + q_c)[i] = half4(0.0h);
    }

    uint q_row = tid >> 2;
    uint sub_c = tid & 3u;
    uint j0_s = sub_c * 8u;
    float m_cur = (q_row < nt) ? float(sinks[long(tg_t_base + q_row) * long(p.n_heads) + long(h)]) : -1e30f;
    float l_cur = 1.0f;

    uint kv_r = tid >> 3;
    uint kv_c = (tid & 7u) * 16u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sQ, extents<int32_t, 128, 64>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(sS, extents<int32_t, 32, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(sP, extents<int32_t, 32, 64>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(64, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half ks = half(k_scale_fp8[sc_idx] * inv_sqrt_d);
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 4u; ++i) {
                uchar4 b4 = kp4[i];
                reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] =
                    half4(kE4M3Half[b4.x], kE4M3Half[b4.y], kE4M3Half[b4.z], kE4M3Half[b4.w]) * ks;
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vals[8];
        half p_out[8];
        float al = 1.0f;
        if (q_row < nt) {
            uint qp = p.start_pos + tg_t_base + q_row;
            device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_loc = -1e30f;
            for (uint jj = 0u; jj < 8u; ++jj) {
                uint j = j0_s + jj;
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float val = sS[q_row * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    vals[jj] = val;
                    m_loc = max(m_loc, val);
                } else {
                    vals[jj] = -1e30f;
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            float m_new = max(m_cur, m_loc);
            al = exp(m_cur - m_new);
            float l_loc = 0.0f;
            for (uint jj = 0u; jj < 8u; ++jj) {
                uint j = j0_s + jj;
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float pr = exp(vals[jj] - m_new);
                    l_loc += pr;
                    p_out[jj] = half(pr);
                } else {
                    p_out[jj] = 0.0h;
                }
            }
            l_loc += simd_shuffle_xor(l_loc, 1u);
            l_loc += simd_shuffle_xor(l_loc, 2u);
            m_cur = m_new;
            l_cur = l_cur * al + l_loc;
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) p_out[jj] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = p_out[jj];
        if (sub_c == 0u) sAlpha[q_row] = al;

        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            half vs = half(v_scale_fp8[sc_idx]);
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            for (uint i = 0u; i < 4u; ++i) {
                uchar4 b4 = vp4[i];
                reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] =
                    half4(kE4M3Half[b4.x], kE4M3Half[b4.y], kE4M3Half[b4.z], kE4M3Half[b4.w]) * vs;
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_c == 0u) sAlpha[q_row] = l_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sAlpha[r] * (1.0f + exp(-gv))));
            }
        }
    }
}

struct QTransposeParams {
    uint T;
    uint n_heads;
    uint head_dim;
};

kernel void q_transpose_half_kernel(
    device const bfloat* Q_in    [[buffer(0)]],
    device half* Q_out           [[buffer(1)]],
    constant QTransposeParams& p [[buffer(2)]],
    uint3 gid                    [[thread_position_in_grid]])
{
    uint d4 = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (t >= p.T || h >= p.n_heads || d4 * 4u >= p.head_dim) return;
    long in_off = (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d4 * 4u);
    long out_off = (long(h) * long(p.T) + long(t)) * long(p.head_dim) + long(d4 * 4u);
    bfloat4 v = reinterpret_cast<device const bfloat4*>(Q_in + in_off)[0];
    reinterpret_cast<device half4*>(Q_out + out_off)[0] = half4(v);
}

kernel void attention_local_prefill64_bk64_kernel(
    device const half* Q_half       [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 64u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(64u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    constexpr float kLog2E = 1.4426950408889634f;
    half inv_sqrt_d_log2e = half(rsqrt(float(p.head_dim)) * kLog2E);

    uint k_start = (p.start_pos + tg_t_base >= p.window_size) ? (p.start_pos + tg_t_base + 1u - p.window_size) : 0u;
    uint k_end_max = p.start_pos + tg_t_base + nt;

    threadgroup half sKV[64 * 128];
    threadgroup float sS[64 * 64];
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);
    threadgroup float* sAlpha = sS + 2048u;
    threadgroup uint* sNeed = reinterpret_cast<threadgroup uint*>(sS + 2112u);

    uint q_row = tid >> 2;
    uint sub_c = tid & 3u;
    uint j0_s = sub_c * 16u;
    float m_cur = (q_row < nt) ? (float(sinks[long(tg_t_base + q_row) * long(p.n_heads) + long(h)]) * kLog2E) : -1e30f;
    float l_cur = 1.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    device half* q_head = const_cast<device half*>(Q_half) + long(h) * long(p.T) * 128L;
    auto tQ_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_head, dextents<int32_t, 2>(128, int32_t(p.T)));
    auto tQ = tQ_full.slice(0, int32_t(tg_t_base));
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tS = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(sS, extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sP, extents<int32_t, 64, 64>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = k_start; kp0 < k_end_max; kp0 += 64u) {
        uint n_kv = min(64u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint k_slot = (kp0 + kv_r) % p.cache_cap;
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + (long(k_slot) * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(kp4[i]) * inv_sqrt_d_log2e;
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 p_out[4];
        float al = 1.0f;
        bool row_rescaled = false;
        if (q_row < nt) {
            uint qp = p.start_pos + tg_t_base + q_row;
            uint row_k0 = (qp >= p.window_size) ? (qp + 1u - p.window_size) : 0u;
            device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float vals[16];
            float m_loc = -1e30f;
            if (kp0 >= row_k0 && kp0 + 64u <= qp + 1u && n_kv == 64u && (qp - kp0) < p.rel_extent) {
                threadgroup const float4* s4 = reinterpret_cast<threadgroup const float4*>(sS + q_row * 64u + j0_s);
                for (uint q4 = 0u; q4 < 4u; ++q4) {
                    float4 sv = s4[q4];
                    uint j_base = j0_s + q4 * 4u;
                    uint d0 = qp - (kp0 + j_base);
                    float v0 = sv.x + float(rp[d0]) * kLog2E;
                    float v1 = sv.y + float(rp[d0 - 1u]) * kLog2E;
                    float v2 = sv.z + float(rp[d0 - 2u]) * kLog2E;
                    float v3 = sv.w + float(rp[d0 - 3u]) * kLog2E;
                    vals[q4 * 4u + 0u] = v0;
                    vals[q4 * 4u + 1u] = v1;
                    vals[q4 * 4u + 2u] = v2;
                    vals[q4 * 4u + 3u] = v3;
                    m_loc = max(m_loc, max(max(v0, v1), max(v2, v3)));
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float l_loc = 0.0f;
                for (uint q4 = 0u; q4 < 4u; ++q4) {
                    float pr0 = exp2(vals[q4 * 4u + 0u] - m_new);
                    float pr1 = exp2(vals[q4 * 4u + 1u] - m_new);
                    float pr2 = exp2(vals[q4 * 4u + 2u] - m_new);
                    float pr3 = exp2(vals[q4 * 4u + 3u] - m_new);
                    l_loc += (pr0 + pr1) + (pr2 + pr3);
                    p_out[q4] = half4(half(pr0), half(pr1), half(pr2), half(pr3));
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            } else {
                for (uint jj = 0u; jj < 16u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= row_k0 && kp <= qp) {
                        float val = sS[q_row * 64u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]) * kLog2E;
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float l_loc = 0.0f;
                for (uint q4 = 0u; q4 < 4u; ++q4) {
                    half4 ph = half4(0.0h);
                    for (uint c = 0u; c < 4u; ++c) {
                        uint jj = q4 * 4u + c;
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= row_k0 && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            ph[c] = half(pr);
                        }
                    }
                    p_out[q4] = ph;
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            }
        } else {
            for (uint q4 = 0u; q4 < 4u; ++q4) p_out[q4] = half4(0.0h);
        }
        uint sg_need = simd_any(row_rescaled) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4* sp4 = reinterpret_cast<threadgroup half4*>(sP + q_row * 64u + j0_s);
        for (uint q4 = 0u; q4 < 4u; ++q4) sp4[q4] = p_out[q4];
        if (sub_c == 0u) sAlpha[q_row] = al;
        if (lane == 0u) sNeed[sg_id] = sg_need;

        if (kv_r < n_kv) {
            uint k_slot = (kp0 + kv_r) % p.cache_cap;
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + (long(k_slot) * long(p.n_kv_heads) + long(kv_h)) * long(p.head_dim) + long(kv_c));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(vp4[i]);
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sNeed[0] | sNeed[1] | sNeed[2] | sNeed[3] | sNeed[4] | sNeed[5] | sNeed[6] | sNeed[7]) != 0u) {
            for (uint i = 0u; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sAlpha[uint(idx[1])];
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_c == 0u) sAlpha[q_row] = l_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sAlpha[r] * (1.0f + exp(-gv))));
            }
        }
    }
}

kernel void attention_fp8_prefill64_bk64_kernel(
    device const half* Q_half       [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 64u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(64u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    constexpr float kLog2E = 1.4426950408889634f;
    float inv_sqrt_d_log2e = rsqrt(float(p.head_dim)) * kLog2E;
    uint qp_min = p.start_pos + tg_t_base;
    uint k_end_max = qp_min + nt;

    threadgroup half sKV[64 * 128];
    threadgroup float sS[64 * 64];
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);
    threadgroup float* sAlpha = sS + 2048u;
    threadgroup uint* sNeed = reinterpret_cast<threadgroup uint*>(sS + 2112u);

    uint q_row = tid >> 2;
    uint sub_c = tid & 3u;
    uint j0_s = sub_c * 16u;
    float m_cur = (q_row < nt) ? (float(sinks[long(tg_t_base + q_row) * long(p.n_heads) + long(h)]) * kLog2E) : -1e30f;
    float l_cur = 1.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    device half* q_head = const_cast<device half*>(Q_half) + long(h) * long(p.T) * 128L;
    auto tQ_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_head, dextents<int32_t, 2>(128, int32_t(p.T)));
    auto tQ = tQ_full.slice(0, int32_t(tg_t_base));
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tS = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(sS, extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sP, extents<int32_t, 64, 64>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 64u) {
        uint n_kv = min(64u, k_end_max - kp0);
        long phys_base = long(block_table[kp0 >> 6]) * 64L;
        if (kv_r < n_kv) {
            long sc_idx = (phys_base + long(kv_r)) * long(p.n_kv_heads) + long(kv_h);
            half ks = half(k_scale_fp8[sc_idx] * inv_sqrt_d_log2e);
            device const uchar4* kp4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = kp4[i];
                dst4[i] = half4(kE4M3Half[b4.x], kE4M3Half[b4.y], kE4M3Half[b4.z], kE4M3Half[b4.w]) * ks;
            }
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 p_out[4];
        float al = 1.0f;
        bool row_rescaled = false;
        bool is_bulk = (n_kv == 64u) && (kp0 + 64u <= qp_min) && ((qp_min - (kp0 + 64u)) >= p.rel_extent);
        if (q_row < nt) {
            if (is_bulk) {
                threadgroup const float4* s4 = reinterpret_cast<threadgroup const float4*>(sS + q_row * 64u + j0_s);
                float4 v0 = s4[0];
                float4 v1 = s4[1];
                float4 v2 = s4[2];
                float4 v3 = s4[3];
                float4 vmax = max(max(v0, v1), max(v2, v3));
                float m_loc = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float4 e0 = exp2(v0 - m_new);
                float4 e1 = exp2(v1 - m_new);
                float4 e2 = exp2(v2 - m_new);
                float4 e3 = exp2(v3 - m_new);
                float4 esum = (e0 + e1) + (e2 + e3);
                float l_loc = (esum.x + esum.y) + (esum.z + esum.w);
                p_out[0] = half4(e0);
                p_out[1] = half4(e1);
                p_out[2] = half4(e2);
                p_out[3] = half4(e3);
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            } else {
                uint qp = qp_min + q_row;
                device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[16];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 16u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 64u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]) * kLog2E;
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float l_loc = 0.0f;
                for (uint q4 = 0u; q4 < 4u; ++q4) {
                    half4 ph = half4(0.0h);
                    for (uint c = 0u; c < 4u; ++c) {
                        uint jj = q4 * 4u + c;
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            ph[c] = half(pr);
                        }
                    }
                    p_out[q4] = ph;
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            }
        } else {
            for (uint q4 = 0u; q4 < 4u; ++q4) p_out[q4] = half4(0.0h);
        }
        uint sg_need = simd_any(row_rescaled) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4* sp4 = reinterpret_cast<threadgroup half4*>(sP + q_row * 64u + j0_s);
        for (uint q4 = 0u; q4 < 4u; ++q4) sp4[q4] = p_out[q4];
        if (sub_c == 0u) sAlpha[q_row] = al;
        if (lane == 0u) sNeed[sg_id] = sg_need;

        if (kv_r < n_kv) {
            long sc_idx = (phys_base + long(kv_r)) * long(p.n_kv_heads) + long(kv_h);
            half vs = half(v_scale_fp8[sc_idx]);
            device const uchar4* vp4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim) + long(kv_c));
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 b4 = vp4[i];
                dst4[i] = half4(kE4M3Half[b4.x], kE4M3Half[b4.y], kE4M3Half[b4.z], kE4M3Half[b4.w]) * vs;
            }
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sNeed[0] | sNeed[1] | sNeed[2] | sNeed[3] | sNeed[4] | sNeed[5] | sNeed[6] | sNeed[7]) != 0u) {
            for (uint i = 0u; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sAlpha[uint(idx[1])];
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_c == 0u) sAlpha[q_row] = l_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sAlpha[r] * (1.0f + exp(-gv))));
            }
        }
    }
}

#endif

struct RouterParams {
    uint T;
    uint D;
    uint E;
    uint K;
    float route_scale;
};

kernel void moe_router_logits_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* logits        [[buffer(2)]],
    constant RouterParams& p    [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint e = tgid.x;
    if (e >= p.E || t >= p.T) return;

    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));
    device const bfloat4* wr4 = reinterpret_cast<device const bfloat4*>(weight + long(e) * long(p.D));
    uint d4 = p.D >> 2;
    float acc = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 xv = float4(xr4[i]);
        float4 wv = float4(wr4[i]);
        acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        logits[long(t) * long(p.E) + long(e)] = acc;
    }
}

#if __METAL_VERSION__ >= 400
kernel void moe_router_logits_mpp_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device float* logits        [[buffer(2)]],
    constant RouterParams& p    [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.T || n0 >= p.E) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.D), int32_t(p.T)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(weight), dextents<int32_t, 2>(int32_t(p.D), int32_t(p.E)));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(logits, dextents<int32_t, 2>(int32_t(p.E), int32_t(p.T)));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}
#endif

kernel void moe_router_topk_kernel(
    device const float* logits [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device int* topk_ids       [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant RouterParams& p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;

    float scores[4];
    float sel[4];
    for (uint j = 0; j < 4u; ++j) {
        uint e = lane + j * 32u;
        if (e < p.E) {
            float sig = 1.0f / (1.0f + exp(-logits[long(t) * long(p.E) + long(e)]));
            scores[j] = sig;
            sel[j] = sig + bias[e];
        } else {
            scores[j] = 0.0f;
            sel[j] = -1e30f;
        }
    }

    int ids[8];
    float wts[8];
    float wsum = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        float lv = sel[0];
        uint le = lane;
        for (uint j = 1u; j < 4u; ++j) {
            if (sel[j] > lv) {
                lv = sel[j];
                le = lane + j * 32u;
            }
        }
        float gv = simd_max(lv);
        uint cand = (lv == gv) ? le : 0xFFFFFFFFu;
        uint best_e = simd_min(cand);
        float best_sig = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            if (lane + j * 32u == best_e) {
                best_sig = scores[j];
                sel[j] = -1e30f;
            }
        }
        best_sig = simd_sum(best_sig);
        ids[k] = int(best_e);
        wts[k] = best_sig;
        wsum += best_sig;
    }
    if (lane == 0u) {
        float inv_sum = p.route_scale / (wsum + 1e-20f);
        for (uint k = 0; k < p.K; ++k) {
            topk_ids[long(t) * long(p.K) + long(k)] = ids[k];
            topk_weights[long(t) * long(p.K) + long(k)] = wts[k] * inv_sum;
        }
    }
}

struct RouterPruneParams {
    uint T;
    uint D;
    uint E;
    uint K;
    float route_scale;
    uint prune_k;
    uint prune_limit;
};

// Dynamic top-K prefill router for Inkling: for t < prune_limit, selects top-prune_k experts with
// norm-preserving renormalization and marks pruned slots k >= prune_k as id=-1, weight=0.
kernel void moe_router_topk_prune_kernel(
    device const float* logits        [[buffer(0)]],
    device const float* bias          [[buffer(1)]],
    device int* topk_ids              [[buffer(2)]],
    device float* topk_weights        [[buffer(3)]],
    constant RouterPruneParams& p     [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;

    float scores[4];
    float sel[4];
    for (uint j = 0; j < 4u; ++j) {
        uint e = lane + j * 32u;
        if (e < p.E) {
            float sig = 1.0f / (1.0f + exp(-logits[long(t) * long(p.E) + long(e)]));
            scores[j] = sig;
            sel[j] = sig + bias[e];
        } else {
            scores[j] = 0.0f;
            sel[j] = -1e30f;
        }
    }

    const bool do_prune = (t < p.prune_limit && p.prune_k > 0u && p.prune_k < p.K);
    const uint k_active = do_prune ? p.prune_k : p.K;

    int ids[8];
    float wts[8];
    float wsum = 0.0f;
    for (uint k = 0; k < k_active; ++k) {
        float lv = sel[0];
        uint le = lane;
        for (uint j = 1u; j < 4u; ++j) {
            if (sel[j] > lv) {
                lv = sel[j];
                le = lane + j * 32u;
            }
        }
        float gv = simd_max(lv);
        uint cand = (lv == gv) ? le : 0xFFFFFFFFu;
        uint best_e = simd_min(cand);
        float best_sig = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            if (lane + j * 32u == best_e) {
                best_sig = scores[j];
                sel[j] = -1e30f;
            }
        }
        best_sig = simd_sum(best_sig);
        ids[k] = int(best_e);
        wts[k] = best_sig;
        wsum += best_sig;
    }
    if (lane == 0u) {
        float inv_sum = p.route_scale / (wsum + 1e-20f);
        for (uint k = 0; k < k_active; ++k) {
            topk_ids[long(t) * long(p.K) + long(k)] = ids[k];
            topk_weights[long(t) * long(p.K) + long(k)] = wts[k] * inv_sum;
        }
        for (uint k = k_active; k < p.K; ++k) {
            topk_ids[long(t) * long(p.K) + long(k)] = -1;
            topk_weights[long(t) * long(p.K) + long(k)] = 0.0f;
        }
    }
}

struct MoeParams {
    uint T;
    uint D;
    uint inter;
    uint K;
    float gate_cap;
    float up_cap;
};

kernel void moe_nvfp4_w13_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const float* topk_wts   [[buffer(2)]],
    device const uchar* w13_u8     [[buffer(3)]],
    device const uchar* w13_scale  [[buffer(4)]],
    device const float* w13_amax   [[buffer(5)]],
    device const float* w13_denom  [[buffer(6)]],
    device float* act_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint tk = tgid.y;
    uint t = tk / p.K;
    int expert = topk_ids[tk];
    if (expert < 0) return;
    float gamma = topk_wts[tk];

    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uchar* wg = w13_u8 + (exp_base + row_g) * half_D;
    device const uchar* wu = w13_u8 + (exp_base + row_u) * half_D;
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;
    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));
    device const uint2* wg2 = reinterpret_cast<device const uint2*>(wg);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(wu);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
        float bsg = kE4M3Lut[sg[blk]];
        float bsu = kE4M3Lut[su[blk]];
        uint2 bg = wg2[blk];
        uint2 bu = wu2[blk];
        float4 x0 = float4(xr4[blk * 4u + 0u]);
        float4 x1 = float4(xr4[blk * 4u + 1u]);
        float4 x2 = float4(xr4[blk * 4u + 2u]);
        float4 x3 = float4(xr4[blk * 4u + 3u]);
        uint gx = bg.x, gy = bg.y;
        uint ux = bu.x, uy = bu.y;
        float lg = 0.0f, lu = 0.0f;
        lg = fma(kE2M1Lut[gx & 0xFu], x0.x, fma(kE2M1Lut[(gx >> 4) & 0xFu], x0.y, fma(kE2M1Lut[(gx >> 8) & 0xFu], x0.z, fma(kE2M1Lut[(gx >> 12) & 0xFu], x0.w, lg))));
        lg = fma(kE2M1Lut[(gx >> 16) & 0xFu], x1.x, fma(kE2M1Lut[(gx >> 20) & 0xFu], x1.y, fma(kE2M1Lut[(gx >> 24) & 0xFu], x1.z, fma(kE2M1Lut[(gx >> 28) & 0xFu], x1.w, lg))));
        lg = fma(kE2M1Lut[gy & 0xFu], x2.x, fma(kE2M1Lut[(gy >> 4) & 0xFu], x2.y, fma(kE2M1Lut[(gy >> 8) & 0xFu], x2.z, fma(kE2M1Lut[(gy >> 12) & 0xFu], x2.w, lg))));
        lg = fma(kE2M1Lut[(gy >> 16) & 0xFu], x3.x, fma(kE2M1Lut[(gy >> 20) & 0xFu], x3.y, fma(kE2M1Lut[(gy >> 24) & 0xFu], x3.z, fma(kE2M1Lut[(gy >> 28) & 0xFu], x3.w, lg))));
        lu = fma(kE2M1Lut[ux & 0xFu], x0.x, fma(kE2M1Lut[(ux >> 4) & 0xFu], x0.y, fma(kE2M1Lut[(ux >> 8) & 0xFu], x0.z, fma(kE2M1Lut[(ux >> 12) & 0xFu], x0.w, lu))));
        lu = fma(kE2M1Lut[(ux >> 16) & 0xFu], x1.x, fma(kE2M1Lut[(ux >> 20) & 0xFu], x1.y, fma(kE2M1Lut[(ux >> 24) & 0xFu], x1.z, fma(kE2M1Lut[(ux >> 28) & 0xFu], x1.w, lu))));
        lu = fma(kE2M1Lut[uy & 0xFu], x2.x, fma(kE2M1Lut[(uy >> 4) & 0xFu], x2.y, fma(kE2M1Lut[(uy >> 8) & 0xFu], x2.z, fma(kE2M1Lut[(uy >> 12) & 0xFu], x2.w, lu))));
        lu = fma(kE2M1Lut[(uy >> 16) & 0xFu], x3.x, fma(kE2M1Lut[(uy >> 20) & 0xFu], x3.y, fma(kE2M1Lut[(uy >> 24) & 0xFu], x3.z, fma(kE2M1Lut[(uy >> 28) & 0xFu], x3.w, lu))));
        acc_g = fma(lg, bsg, acc_g);
        acc_u = fma(lu, bsu, acc_u);
    }
    acc_g = simd_sum(acc_g) * gscale;
    acc_u = simd_sum(acc_u) * gscale;

    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-acc_g));
        float g_cap = safe_tanh(acc_g / p.gate_cap) * p.gate_cap;
        float u_cap = safe_tanh(acc_u / p.up_cap) * p.up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[long(tk) * long(p.inter) + long(j)] = float(bfloat(y));
    }
}

kernel void moe_nvfp4_w2_kernel(
    device const float* act_in     [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const uchar* w2_u8      [[buffer(2)]],
    device const uchar* w2_scale   [[buffer(3)]],
    device const float* w2_amax    [[buffer(4)]],
    device const float* w2_denom   [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;

    float inv_denom = 1.0f / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);

    float total = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int expert = topk_ids[tk];
        if (expert < 0) continue;
        float gscale = w2_amax[expert] * inv_denom;
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
        device const uchar* s2r = w2_scale + row_idx * scale_I;
        device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(tk) * long(p.inter));

        float acc = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = w2_2[blk];
            float4 a0 = ar4[blk * 4u + 0u];
            float4 a1 = ar4[blk * 4u + 1u];
            float4 a2 = ar4[blk * 4u + 2u];
            float4 a3 = ar4[blk * 4u + 3u];
            uint bx = bw.x, by = bw.y;
            float loc = 0.0f;
            loc = fma(kE2M1Lut[bx & 0xFu], a0.x, fma(kE2M1Lut[(bx >> 4) & 0xFu], a0.y, fma(kE2M1Lut[(bx >> 8) & 0xFu], a0.z, fma(kE2M1Lut[(bx >> 12) & 0xFu], a0.w, loc))));
            loc = fma(kE2M1Lut[(bx >> 16) & 0xFu], a1.x, fma(kE2M1Lut[(bx >> 20) & 0xFu], a1.y, fma(kE2M1Lut[(bx >> 24) & 0xFu], a1.z, fma(kE2M1Lut[(bx >> 28) & 0xFu], a1.w, loc))));
            loc = fma(kE2M1Lut[by & 0xFu], a2.x, fma(kE2M1Lut[(by >> 4) & 0xFu], a2.y, fma(kE2M1Lut[(by >> 8) & 0xFu], a2.z, fma(kE2M1Lut[(by >> 12) & 0xFu], a2.w, loc))));
            loc = fma(kE2M1Lut[(by >> 16) & 0xFu], a3.x, fma(kE2M1Lut[(by >> 20) & 0xFu], a3.y, fma(kE2M1Lut[(by >> 24) & 0xFu], a3.z, fma(kE2M1Lut[(by >> 28) & 0xFu], a3.w, loc))));
            acc = fma(loc, bs, acc);
        }
        acc = simd_sum(acc) * gscale;
        if (lane == 0u) total += acc;
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

struct MoeGroupParams {
    uint total_tk;
    uint E;
};

struct MoeGroupPartParams {
    uint total_tk;
    uint E;
    uint n_parts;
};

kernel void moe_group_hist_kernel(
    device const int* topk_ids     [[buffer(0)]],
    device uint* part_counts       [[buffer(1)]],
    constant MoeGroupPartParams& p [[buffer(2)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_cnt[128];
    if (tid < 128u) atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint part_sz = (p.total_tk + p.n_parts - 1u) / p.n_parts;
    uint p_start = tgid * part_sz;
    uint p_end = min(p.total_tk, p_start + part_sz);
    for (uint i = p_start + tid; i < p_end; i += 128u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            atomic_fetch_add_explicit(&tg_cnt[uint(e)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.E) {
        part_counts[tgid * p.E + tid] = atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed);
    }
}

kernel void moe_group_scan_kernel(
    device uint* part_counts       [[buffer(0)]],
    device uint* offsets           [[buffer(1)]],
    constant MoeGroupPartParams& p [[buffer(2)]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup uint exp_totals[128];
    if (tid < p.E) {
        uint sum = 0u;
        for (uint pt = 0u; pt < p.n_parts; ++pt) {
            uint idx = pt * p.E + tid;
            uint c = part_counts[idx];
            part_counts[idx] = sum;
            sum += c;
        }
        exp_totals[tid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            offsets[e] = acc;
            uint c = exp_totals[e];
            exp_totals[e] = acc;
            acc += c;
        }
        offsets[p.E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.E) {
        uint base = exp_totals[tid];
        for (uint pt = 0u; pt < p.n_parts; ++pt) {
            part_counts[pt * p.E + tid] += base;
        }
    }
}

kernel void moe_group_scatter_kernel(
    device const int* topk_ids     [[buffer(0)]],
    device const uint* part_offs   [[buffer(1)]],
    device uint* sorted_tk         [[buffer(2)]],
    constant MoeGroupPartParams& p [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup int sm_tk[1024];
    uint part_sz = (p.total_tk + p.n_parts - 1u) / p.n_parts;
    uint p_start = tgid * part_sz;
    uint p_end = min(p.total_tk, p_start + part_sz);
    uint pos = (tid < p.E) ? part_offs[tgid * p.E + tid] : 0u;

    for (uint blk = p_start; blk < p_end; blk += 1024u) {
        uint blen = min(1024u, p_end - blk);
        for (uint k = tid; k < blen; k += 128u) {
            sm_tk[k] = topk_ids[blk + k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < p.E) {
            int my_e = int(tid);
            for (uint k = 0u; k < blen; ++k) {
                if (sm_tk[k] == my_e) {
                    sorted_tk[pos++] = blk + k;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_group_tokens_kernel(
    device const int* topk_ids [[buffer(0)]],
    device uint* offsets       [[buffer(1)]],
    device uint* sorted_tk     [[buffer(2)]],
    constant MoeGroupParams& p [[buffer(3)]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[128];
    threadgroup uint starts[128];
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint i = 0u; i < p.total_tk; ++i) {
            if (topk_ids[i] == int(tid)) cnt += 1u;
        }
        counts[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            starts[e] = acc;
            offsets[e] = acc;
            acc += counts[e];
        }
        offsets[p.E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.E) {
        uint pos = starts[tid];
        for (uint i = 0u; i < p.total_tk; ++i) {
            if (topk_ids[i] == int(tid)) {
                sorted_tk[pos++] = i;
            }
        }
    }
}

kernel void moe_group_tokens_active_kernel(
    device const int* topk_ids [[buffer(0)]],
    device uint* offsets       [[buffer(1)]],
    device uint* sorted_tk     [[buffer(2)]],
    device uint* active_exp    [[buffer(3)]],
    device uint* active_cnt    [[buffer(4)]],
    constant MoeGroupParams& p [[buffer(5)]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[128];
    threadgroup uint starts[128];
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint i = 0u; i < p.total_tk; ++i) {
            if (topk_ids[i] == int(tid)) cnt += 1u;
        }
        counts[tid] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        uint na = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            starts[e] = acc;
            offsets[e] = acc;
            if (counts[e] > 0u) active_exp[na++] = e;
            acc += counts[e];
        }
        offsets[p.E] = acc;
        active_cnt[0] = na;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.E) {
        uint pos = starts[tid];
        for (uint i = 0u; i < p.total_tk; ++i) {
            if (topk_ids[i] == int(tid)) {
                sorted_tk[pos++] = i;
            }
        }
    }
}

struct MoeGroupIndirectParams {
    uint total_tk;
    uint E;
    uint w13_x;
    uint w2_x;
};

// Parallel SIMD prefix-sum active-expert grouper + indirect dispatch args for dedup_active
// Grid: (1, 1), TG: 128 (supports E <= 128)
kernel void moe_group_tokens_active_indirect_kernel(
    device const int* topk_ids           [[buffer(0)]],
    device uint* offsets                 [[buffer(1)]],
    device uint* sorted_tk               [[buffer(2)]],
    device uint* active_exp              [[buffer(3)]],
    device uint* active_cnt              [[buffer(4)]],
    device uint* indirect_w13            [[buffer(5)]],
    device uint* indirect_w2             [[buffer(6)]],
    constant MoeGroupIndirectParams& p   [[buffer(7)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint s_cnt[128];
    threadgroup uint s_sg_tot[4];
    threadgroup uint s_sg_act[4];
    threadgroup atomic_uint s_cur[128];

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_tk; i += 128u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.E) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0u;
    uint is_act = (c > 0u) ? 1u : 0u;
    uint sg_pref = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    uint act_pref = simd_prefix_exclusive_sum(is_act);
    uint act_sum = simd_sum(is_act);
    if (lane == 0u) {
        s_sg_tot[sg_id] = sg_sum;
        s_sg_act[sg_id] = act_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v = (lane < 4u) ? s_sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        if (lane < 4u) s_sg_tot[lane] = pv;

        uint a = (lane < 4u) ? s_sg_act[lane] : 0u;
        uint pa = simd_prefix_exclusive_sum(a);
        uint tot_a = simd_sum(a);
        if (lane < 4u) s_sg_act[lane] = pa;
        if (lane == 0u) {
            active_cnt[0] = tot_a;
            indirect_w13[0] = p.w13_x;
            indirect_w13[1] = tot_a;
            indirect_w13[2] = 1u;
            indirect_w2[0] = p.w2_x;
            indirect_w2[1] = tot_a;
            indirect_w2[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = s_sg_tot[sg_id] + sg_pref;
    if (tid < p.E) {
        offsets[tid] = off;
        atomic_store_explicit(&s_cur[tid], off, memory_order_relaxed);
        if (is_act != 0u) {
            active_exp[s_sg_act[sg_id] + act_pref] = tid;
        }
    }
    if (tid == p.E - 1u) {
        offsets[p.E] = off + c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_tk; i += 128u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
            sorted_tk[pos] = i;
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void moe_build_tiles64_kernel(
    device const uint* offsets [[buffer(0)]],
    device uint2* tiles        [[buffer(1)]],
    device uint* tile_count    [[buffer(2)]],
    constant MoeGroupParams& p [[buffer(3)]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint nt = 0u;
    for (uint e = 0u; e < p.E; ++e) {
        uint s0 = offsets[e];
        uint s1 = offsets[e + 1u];
        for (uint pos = s0; pos < s1; pos += 64u) {
            tiles[nt++] = uint2(e, pos);
        }
    }
    tile_count[0] = nt;
}

kernel void moe_nvfp4_w13_tiled64_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device const float* w13_amax   [[buffer(6)]],
    device const float* w13_denom  [[buffer(7)]],
    device half* act_out           [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    device const uint2* tiles      [[buffer(10)]],
    device const uint* tile_count  [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    float gscale = w13_amax[expert] / w13_denom[0];
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

    threadgroup half smBuf[2 * 64 * 64];
    threadgroup half* smA = smBuf;
    threadgroup half* smW = smBuf + 4096u;

    uint tok_row[8];
    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint am = pass * 8u + am0;
        tok_row[pass] = (am < n) ? (sorted_tk[idx + am] / p.K) : 0u;
    }

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smA, extents<int32_t, 64, 64>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint am = pass * 8u + am0;
            if (am < n && (k0 + ak0) < p.D) {
                bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(tok_row[pass]) * long(p.D) + long(k0 + ak0))[0];
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(v);
            } else {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(0.0h);
            }
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint b_off = sub * 2u + wb;
            uint dst_w = wr * 64u + b_off * 16u;
            uint k_pos = k0 + b_off * 16u;
            if (wr < n_rows && k_pos < p.D) {
                uint blk = k_pos >> 4;
                half bs = kE4M3Half[w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]];
                uint2 w64 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + long(wr)) * half_D)[blk];
                uint lo = w64.x;
                uint hi = w64.y;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(kE2M1Half[lo & 15u], kE2M1Half[(lo >> 4) & 15u], kE2M1Half[(lo >> 8) & 15u], kE2M1Half[(lo >> 12) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(kE2M1Half[(lo >> 16) & 15u], kE2M1Half[(lo >> 20) & 15u], kE2M1Half[(lo >> 24) & 15u], kE2M1Half[(lo >> 28) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(kE2M1Half[hi & 15u], kE2M1Half[(hi >> 4) & 15u], kE2M1Half[(hi >> 8) & 15u], kE2M1Half[(hi >> 12) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(kE2M1Half[(hi >> 16) & 15u], kE2M1Half[(hi >> 20) & 15u], kE2M1Half[(hi >> 24) & 15u], kE2M1Half[(hi >> 28) & 15u]) * bs;
            } else {
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smBuf);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = tid; o < 2048u; o += 128u) {
        uint m = o >> 5;
        uint jl = o & 31u;
        if (m < n && (j0 + jl) < p.inter) {
            uint tk = sorted_tk[idx + m];
            float g = smOut[m * 64u + 2u * jl] * gscale;
            float u = smOut[m * 64u + 2u * jl + 1u] * gscale;
            float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
            float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
            float uc = safe_tanh(u / p.up_cap) * p.up_cap;
            float y = (gc * sig * uc) * topk_wts[tk];
            act_out[long(idx + m) * long(p.inter) + long(j0 + jl)] = half(bfloat(y));
        }
    }
}

kernel void moe_nvfp4_w2_tiled64_kernel(
    device const half* act_in      [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device const float* w2_amax    [[buffer(5)]],
    device const float* w2_denom   [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    device const uint2* tiles      [[buffer(9)]],
    device const uint* tile_count  [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    float gscale = w2_amax[expert] / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

    threadgroup half smBuf[2 * 64 * 64];
    threadgroup half* smA = smBuf;
    threadgroup half* smW = smBuf + 4096u;

    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smA, extents<int32_t, 64, 64>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint am = pass * 8u + am0;
            if (am < n && (k0 + ak0) < p.inter) {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] =
                    reinterpret_cast<device const half4*>(act_in + long(idx + am) * long(p.inter) + long(k0 + ak0))[0];
            } else {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(0.0h);
            }
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint b_off = sub * 2u + wb;
            uint dst_w = wr * 64u + b_off * 16u;
            uint k_pos = k0 + b_off * 16u;
            if (wr < n_rows && k_pos < p.inter) {
                uint blk = k_pos >> 4;
                half bs = kE4M3Half[w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]];
                uint2 w64 = reinterpret_cast<device const uint2*>(w2_u8 + (exp_base + long(wr)) * half_I)[blk];
                uint lo = w64.x;
                uint hi = w64.y;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(kE2M1Half[lo & 15u], kE2M1Half[(lo >> 4) & 15u], kE2M1Half[(lo >> 8) & 15u], kE2M1Half[(lo >> 12) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(kE2M1Half[(lo >> 16) & 15u], kE2M1Half[(lo >> 20) & 15u], kE2M1Half[(lo >> 24) & 15u], kE2M1Half[(lo >> 28) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(kE2M1Half[hi & 15u], kE2M1Half[(hi >> 4) & 15u], kE2M1Half[(hi >> 8) & 15u], kE2M1Half[(hi >> 12) & 15u]) * bs;
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(kE2M1Half[(hi >> 16) & 15u], kE2M1Half[(hi >> 20) & 15u], kE2M1Half[(hi >> 24) & 15u], kE2M1Half[(hi >> 28) & 15u]) * bs;
            } else {
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smBuf);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; ++pass) {
        uint m = pass * 8u + am0;
        if (m < n && (d0 + ak0 + 3u) < p.D) {
            uint tk = sorted_tk[idx + m];
            float4 v = reinterpret_cast<threadgroup float4*>(smOut + m * 64u + ak0)[0] * gscale;
            reinterpret_cast<device bfloat4*>(w2_out + long(tk) * long(p.D) + long(d0 + ak0))[0] = bfloat4(v);
        } else if (m < n) {
            uint tk = sorted_tk[idx + m];
            for (uint c = 0u; c < 4u; ++c) {
                if (d0 + ak0 + c < p.D) {
                    w2_out[long(tk) * long(p.D) + long(d0 + ak0 + c)] = bfloat(smOut[m * 64u + ak0 + c] * gscale);
                }
            }
        }
    }
}

kernel void moe_mxfp8_w13_tiled64_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_e4m3   [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device half* act_out           [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    device const uint2* tiles      [[buffer(8)]],
    device const uint* tile_count  [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

    threadgroup half smBuf[2 * 64 * 64];
    threadgroup half* smA = smBuf;
    threadgroup half* smW = smBuf + 4096u;

    uint tok_row[8];
    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint am = pass * 8u + am0;
        tok_row[pass] = (am < n) ? (sorted_tk[idx + am] / p.K) : 0u;
    }

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smA, extents<int32_t, 64, 64>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint am = pass * 8u + am0;
            if (am < n && (k0 + ak0) < p.D) {
                bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(tok_row[pass]) * long(p.D) + long(k0 + ak0))[0];
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(v);
            } else {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(0.0h);
            }
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint b_off = sub * 2u + wb;
            uint dst_w = wr * 64u + b_off * 16u;
            uint k_pos = k0 + b_off * 16u;
            if (wr < n_rows && k_pos < p.D) {
                uint blk = k_pos >> 5;
                half bs = half(ue8m0_to_f32(w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]));
                device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + long(wr)) * long(p.D) + long(k_pos));
                for (uint b = 0u; b < 4u; ++b) {
                    uchar4 q = wp4[b];
                    reinterpret_cast<threadgroup half4*>(smW + dst_w)[b] = half4(kE4M3Half[q.x], kE4M3Half[q.y], kE4M3Half[q.z], kE4M3Half[q.w]) * bs;
                }
            } else {
                for (uint b = 0u; b < 4u; ++b) reinterpret_cast<threadgroup half4*>(smW + dst_w)[b] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smBuf);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = tid; o < 2048u; o += 128u) {
        uint m = o >> 5;
        uint jl = o & 31u;
        if (m < n && (j0 + jl) < p.inter) {
            uint tk = sorted_tk[idx + m];
            float g = smOut[m * 64u + 2u * jl];
            float u = smOut[m * 64u + 2u * jl + 1u];
            float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
            float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
            float uc = safe_tanh(u / p.up_cap) * p.up_cap;
            float y = (gc * sig * uc) * topk_wts[tk];
            act_out[long(idx + m) * long(p.inter) + long(j0 + jl)] = half(bfloat(y));
        }
    }
}

kernel void moe_mxfp8_w2_tiled64_kernel(
    device const half* act_in      [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_e4m3    [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device bfloat* w2_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    device const uint2* tiles      [[buffer(7)]],
    device const uint* tile_count  [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    long scale_I = long(p.inter / 32u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

    threadgroup half smBuf[2 * 64 * 64];
    threadgroup half* smA = smBuf;
    threadgroup half* smW = smBuf + 4096u;

    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smA, extents<int32_t, 64, 64>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint am = pass * 8u + am0;
            if (am < n && (k0 + ak0) < p.inter) {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] =
                    reinterpret_cast<device const half4*>(act_in + long(idx + am) * long(p.inter) + long(k0 + ak0))[0];
            } else {
                reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak0)[0] = half4(0.0h);
            }
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint b_off = sub * 2u + wb;
            uint dst_w = wr * 64u + b_off * 16u;
            uint k_pos = k0 + b_off * 16u;
            if (wr < n_rows && k_pos < p.inter) {
                uint blk = k_pos >> 5;
                half bs = half(ue8m0_to_f32(w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]));
                device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w2_e4m3 + (exp_base + long(wr)) * long(p.inter) + long(k_pos));
                for (uint b = 0u; b < 4u; ++b) {
                    uchar4 q = wp4[b];
                    reinterpret_cast<threadgroup half4*>(smW + dst_w)[b] = half4(kE4M3Half[q.x], kE4M3Half[q.y], kE4M3Half[q.z], kE4M3Half[q.w]) * bs;
                }
            } else {
                for (uint b = 0u; b < 4u; ++b) reinterpret_cast<threadgroup half4*>(smW + dst_w)[b] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smBuf);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 8u; ++pass) {
        uint m = pass * 8u + am0;
        if (m < n && (d0 + ak0 + 3u) < p.D) {
            uint tk = sorted_tk[idx + m];
            float4 v = reinterpret_cast<threadgroup float4*>(smOut + m * 64u + ak0)[0];
            reinterpret_cast<device bfloat4*>(w2_out + long(tk) * long(p.D) + long(d0 + ak0))[0] = bfloat4(v);
        } else if (m < n) {
            uint tk = sorted_tk[idx + m];
            for (uint c = 0u; c < 4u; ++c) {
                if (d0 + ak0 + c < p.D) {
                    w2_out[long(tk) * long(p.D) + long(d0 + ak0 + c)] = bfloat(smOut[m * 64u + ak0 + c]);
                }
            }
        }
    }
}

kernel void moe_gather_half_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const uint* sorted_tk   [[buffer(1)]],
    device half* x_sorted          [[buffer(2)]],
    constant MoeParams& p          [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]])
{
    uint d4 = gid.x;
    uint idx = gid.y;
    uint total_tk = p.T * p.K;
    if (idx >= total_tk || d4 * 4u >= p.D) return;
    uint tok = sorted_tk[idx] / p.K;
    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(tok) * long(p.D))[d4];
    reinterpret_cast<device half4*>(x_sorted + long(idx) * long(p.D))[d4] = half4(v);
}

kernel void moe_nvfp4_w13_t64k128_kernel(
    device const half* x_sorted    [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device const float* w13_amax   [[buffer(6)]],
    device const float* w13_denom  [[buffer(7)]],
    device half* act_out           [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    device const uint2* tiles      [[buffer(10)]],
    device const uint* tile_count  [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    float gscale = w13_amax[expert] / w13_denom[0];
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

    threadgroup half smW[64 * 128];

    uint total_tk = p.T * p.K;
    auto tA_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_sorted), dextents<int32_t, 2>(int32_t(p.D), int32_t(total_tk)));
    auto tB = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA_full.slice(0, int32_t(idx));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;
    long row_idx = exp_base + long(wr);
    bool valid_row = (wr < n_rows);
    uint dst_base = wr * 128u + wb * 64u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(smW + dst_base);

    uint sc4 = 0u;
    uint4 w01 = uint4(0u);
    uint4 w23 = uint4(0u);
    if (valid_row && (wb * 64u) < p.D) {
        uint k_half0 = wb * 64u;
        uint blk0 = k_half0 >> 4;
        sc4 = reinterpret_cast<device const uint*>(w13_scale + row_idx * scale_D)[blk0 >> 2];
        device const uint4* wp = reinterpret_cast<device const uint4*>(w13_u8 + row_idx * half_D + long(k_half0 >> 1));
        w01 = wp[0];
        w23 = wp[1];
    }

    for (uint k0 = 0u; k0 < p.D; k0 += 128u) {
        uint k_half = k0 + wb * 64u;
        if (valid_row && k_half < p.D) {
            half bs0 = kE4M3Half[sc4 & 255u];
            half bs1 = kE4M3Half[(sc4 >> 8) & 255u];
            half bs2 = kE4M3Half[(sc4 >> 16) & 255u];
            half bs3 = kE4M3Half[(sc4 >> 24) & 255u];

            dst4[0]  = half4(kE2M1PairHalf[w01.x & 255u], kE2M1PairHalf[(w01.x >> 8) & 255u]) * bs0;
            dst4[1]  = half4(kE2M1PairHalf[(w01.x >> 16) & 255u], kE2M1PairHalf[(w01.x >> 24) & 255u]) * bs0;
            dst4[2]  = half4(kE2M1PairHalf[w01.y & 255u], kE2M1PairHalf[(w01.y >> 8) & 255u]) * bs0;
            dst4[3]  = half4(kE2M1PairHalf[(w01.y >> 16) & 255u], kE2M1PairHalf[(w01.y >> 24) & 255u]) * bs0;

            dst4[4]  = half4(kE2M1PairHalf[w01.z & 255u], kE2M1PairHalf[(w01.z >> 8) & 255u]) * bs1;
            dst4[5]  = half4(kE2M1PairHalf[(w01.z >> 16) & 255u], kE2M1PairHalf[(w01.z >> 24) & 255u]) * bs1;
            dst4[6]  = half4(kE2M1PairHalf[w01.w & 255u], kE2M1PairHalf[(w01.w >> 8) & 255u]) * bs1;
            dst4[7]  = half4(kE2M1PairHalf[(w01.w >> 16) & 255u], kE2M1PairHalf[(w01.w >> 24) & 255u]) * bs1;

            dst4[8]  = half4(kE2M1PairHalf[w23.x & 255u], kE2M1PairHalf[(w23.x >> 8) & 255u]) * bs2;
            dst4[9]  = half4(kE2M1PairHalf[(w23.x >> 16) & 255u], kE2M1PairHalf[(w23.x >> 24) & 255u]) * bs2;
            dst4[10] = half4(kE2M1PairHalf[w23.y & 255u], kE2M1PairHalf[(w23.y >> 8) & 255u]) * bs2;
            dst4[11] = half4(kE2M1PairHalf[(w23.y >> 16) & 255u], kE2M1PairHalf[(w23.y >> 24) & 255u]) * bs2;

            dst4[12] = half4(kE2M1PairHalf[w23.z & 255u], kE2M1PairHalf[(w23.z >> 8) & 255u]) * bs3;
            dst4[13] = half4(kE2M1PairHalf[(w23.z >> 16) & 255u], kE2M1PairHalf[(w23.z >> 24) & 255u]) * bs3;
            dst4[14] = half4(kE2M1PairHalf[w23.w & 255u], kE2M1PairHalf[(w23.w >> 8) & 255u]) * bs3;
            dst4[15] = half4(kE2M1PairHalf[(w23.w >> 16) & 255u], kE2M1PairHalf[(w23.w >> 24) & 255u]) * bs3;
        } else {
            for (uint i = 0u; i < 16u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_k_half = k0 + 128u + wb * 64u;
        if (valid_row && next_k_half < p.D) {
            uint blk_n = next_k_half >> 4;
            sc4 = reinterpret_cast<device const uint*>(w13_scale + row_idx * scale_D)[blk_n >> 2];
            device const uint4* wp = reinterpret_cast<device const uint4*>(w13_u8 + row_idx * half_D + long(next_k_half >> 1));
            w01 = wp[0];
            w23 = wp[1];
        }

        auto mA = tA_full.slice(int32_t(k0), int32_t(idx));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = tid; o < 2048u; o += 128u) {
        uint m = o >> 5;
        uint jl = o & 31u;
        if (m < n && (j0 + jl) < p.inter) {
            uint tk = sorted_tk[idx + m];
            float g = smOut[m * 64u + 2u * jl] * gscale;
            float u = smOut[m * 64u + 2u * jl + 1u] * gscale;
            float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
            float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
            float uc = safe_tanh(u / p.up_cap) * p.up_cap;
            float y = (gc * sig * uc) * topk_wts[tk];
            act_out[long(idx + m) * long(p.inter) + long(j0 + jl)] = half(bfloat(y));
        }
    }
}

kernel void moe_nvfp4_w2_t64k128_kernel(
    device const half* act_in      [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device const float* w2_amax    [[buffer(5)]],
    device const float* w2_denom   [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    device const uint2* tiles      [[buffer(9)]],
    device const uint* tile_count  [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    float gscale = w2_amax[expert] / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

    threadgroup half smW[64 * 128];

    uint total_tk = p.T * p.K;
    auto tA_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(act_in), dextents<int32_t, 2>(int32_t(p.inter), int32_t(total_tk)));
    auto tB = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA_full.slice(0, int32_t(idx));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;
    long row_idx = exp_base + long(wr);
    bool valid_row = (wr < n_rows);
    uint dst_base = wr * 128u + wb * 64u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(smW + dst_base);

    uint sc4 = 0u;
    uint4 w01 = uint4(0u);
    uint4 w23 = uint4(0u);
    if (valid_row && (wb * 64u) < p.inter) {
        uint k_half0 = wb * 64u;
        uint blk0 = k_half0 >> 4;
        sc4 = reinterpret_cast<device const uint*>(w2_scale + row_idx * scale_I)[blk0 >> 2];
        device const uint4* wp = reinterpret_cast<device const uint4*>(w2_u8 + row_idx * half_I + long(k_half0 >> 1));
        w01 = wp[0];
        w23 = wp[1];
    }

    for (uint k0 = 0u; k0 < p.inter; k0 += 128u) {
        uint k_half = k0 + wb * 64u;
        if (valid_row && k_half < p.inter) {
            half bs0 = kE4M3Half[sc4 & 255u];
            half bs1 = kE4M3Half[(sc4 >> 8) & 255u];
            half bs2 = kE4M3Half[(sc4 >> 16) & 255u];
            half bs3 = kE4M3Half[(sc4 >> 24) & 255u];

            dst4[0]  = half4(kE2M1PairHalf[w01.x & 255u], kE2M1PairHalf[(w01.x >> 8) & 255u]) * bs0;
            dst4[1]  = half4(kE2M1PairHalf[(w01.x >> 16) & 255u], kE2M1PairHalf[(w01.x >> 24) & 255u]) * bs0;
            dst4[2]  = half4(kE2M1PairHalf[w01.y & 255u], kE2M1PairHalf[(w01.y >> 8) & 255u]) * bs0;
            dst4[3]  = half4(kE2M1PairHalf[(w01.y >> 16) & 255u], kE2M1PairHalf[(w01.y >> 24) & 255u]) * bs0;

            dst4[4]  = half4(kE2M1PairHalf[w01.z & 255u], kE2M1PairHalf[(w01.z >> 8) & 255u]) * bs1;
            dst4[5]  = half4(kE2M1PairHalf[(w01.z >> 16) & 255u], kE2M1PairHalf[(w01.z >> 24) & 255u]) * bs1;
            dst4[6]  = half4(kE2M1PairHalf[w01.w & 255u], kE2M1PairHalf[(w01.w >> 8) & 255u]) * bs1;
            dst4[7]  = half4(kE2M1PairHalf[(w01.w >> 16) & 255u], kE2M1PairHalf[(w01.w >> 24) & 255u]) * bs1;

            dst4[8]  = half4(kE2M1PairHalf[w23.x & 255u], kE2M1PairHalf[(w23.x >> 8) & 255u]) * bs2;
            dst4[9]  = half4(kE2M1PairHalf[(w23.x >> 16) & 255u], kE2M1PairHalf[(w23.x >> 24) & 255u]) * bs2;
            dst4[10] = half4(kE2M1PairHalf[w23.y & 255u], kE2M1PairHalf[(w23.y >> 8) & 255u]) * bs2;
            dst4[11] = half4(kE2M1PairHalf[(w23.y >> 16) & 255u], kE2M1PairHalf[(w23.y >> 24) & 255u]) * bs2;

            dst4[12] = half4(kE2M1PairHalf[w23.z & 255u], kE2M1PairHalf[(w23.z >> 8) & 255u]) * bs3;
            dst4[13] = half4(kE2M1PairHalf[(w23.z >> 16) & 255u], kE2M1PairHalf[(w23.z >> 24) & 255u]) * bs3;
            dst4[14] = half4(kE2M1PairHalf[w23.w & 255u], kE2M1PairHalf[(w23.w >> 8) & 255u]) * bs3;
            dst4[15] = half4(kE2M1PairHalf[(w23.w >> 16) & 255u], kE2M1PairHalf[(w23.w >> 24) & 255u]) * bs3;
        } else {
            for (uint i = 0u; i < 16u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_k_half = k0 + 128u + wb * 64u;
        if (valid_row && next_k_half < p.inter) {
            uint blk_n = next_k_half >> 4;
            sc4 = reinterpret_cast<device const uint*>(w2_scale + row_idx * scale_I)[blk_n >> 2];
            device const uint4* wp = reinterpret_cast<device const uint4*>(w2_u8 + row_idx * half_I + long(next_k_half >> 1));
            w01 = wp[0];
            w23 = wp[1];
        }

        auto mA = tA_full.slice(int32_t(k0), int32_t(idx));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint m = pass * 8u + am0;
        if (m < n && (d0 + ak0 + 3u) < p.D) {
            uint tk = sorted_tk[idx + m];
            float4 v = reinterpret_cast<threadgroup float4*>(smOut + m * 64u + ak0)[0] * gscale;
            reinterpret_cast<device bfloat4*>(w2_out + long(tk) * long(p.D) + long(d0 + ak0))[0] = bfloat4(v);
        } else if (m < n) {
            uint tk = sorted_tk[idx + m];
            for (uint c = 0u; c < 4u; ++c) {
                if (d0 + ak0 + c < p.D) {
                    w2_out[long(tk) * long(p.D) + long(d0 + ak0 + c)] = bfloat(smOut[m * 64u + ak0 + c] * gscale);
                }
            }
        }
    }
}

kernel void moe_mxfp8_w13_t64k128_kernel(
    device const half* x_sorted    [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_e4m3   [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device half* act_out           [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    device const uint2* tiles      [[buffer(8)]],
    device const uint* tile_count  [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

    threadgroup half smW[64 * 128];

    uint total_tk = p.T * p.K;
    auto tA_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(x_sorted), dextents<int32_t, 2>(int32_t(p.D), int32_t(total_tk)));
    auto tB = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA_full.slice(0, int32_t(idx));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;
    long row_idx = exp_base + long(wr);
    bool valid_row = (wr < n_rows);
    uint dst_base = wr * 128u + wb * 64u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(smW + dst_base);

    half bs0 = 0.0h, bs1 = 0.0h;
    uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
    if (valid_row && (wb * 64u) < p.D) {
        uint k_half0 = wb * 64u;
        uint blk0 = k_half0 >> 5;
        bs0 = half(ue8m0_to_f32(w13_scale[row_idx * scale_D + long(blk0)]));
        bs1 = half(ue8m0_to_f32(w13_scale[row_idx * scale_D + long(blk0 + 1u)]));
        device const uint4* wp = reinterpret_cast<device const uint4*>(w13_e4m3 + row_idx * long(p.D) + long(k_half0));
        w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
    }

    for (uint k0 = 0u; k0 < p.D; k0 += 128u) {
        uint k_half = k0 + wb * 64u;
        if (valid_row && k_half < p.D) {
            dst4[0]  = half4(kE4M3Half[w0.x & 255u], kE4M3Half[(w0.x >> 8) & 255u], kE4M3Half[(w0.x >> 16) & 255u], kE4M3Half[(w0.x >> 24) & 255u]) * bs0;
            dst4[1]  = half4(kE4M3Half[w0.y & 255u], kE4M3Half[(w0.y >> 8) & 255u], kE4M3Half[(w0.y >> 16) & 255u], kE4M3Half[(w0.y >> 24) & 255u]) * bs0;
            dst4[2]  = half4(kE4M3Half[w0.z & 255u], kE4M3Half[(w0.z >> 8) & 255u], kE4M3Half[(w0.z >> 16) & 255u], kE4M3Half[(w0.z >> 24) & 255u]) * bs0;
            dst4[3]  = half4(kE4M3Half[w0.w & 255u], kE4M3Half[(w0.w >> 8) & 255u], kE4M3Half[(w0.w >> 16) & 255u], kE4M3Half[(w0.w >> 24) & 255u]) * bs0;
            dst4[4]  = half4(kE4M3Half[w1.x & 255u], kE4M3Half[(w1.x >> 8) & 255u], kE4M3Half[(w1.x >> 16) & 255u], kE4M3Half[(w1.x >> 24) & 255u]) * bs0;
            dst4[5]  = half4(kE4M3Half[w1.y & 255u], kE4M3Half[(w1.y >> 8) & 255u], kE4M3Half[(w1.y >> 16) & 255u], kE4M3Half[(w1.y >> 24) & 255u]) * bs0;
            dst4[6]  = half4(kE4M3Half[w1.z & 255u], kE4M3Half[(w1.z >> 8) & 255u], kE4M3Half[(w1.z >> 16) & 255u], kE4M3Half[(w1.z >> 24) & 255u]) * bs0;
            dst4[7]  = half4(kE4M3Half[w1.w & 255u], kE4M3Half[(w1.w >> 8) & 255u], kE4M3Half[(w1.w >> 16) & 255u], kE4M3Half[(w1.w >> 24) & 255u]) * bs0;
            dst4[8]  = half4(kE4M3Half[w2.x & 255u], kE4M3Half[(w2.x >> 8) & 255u], kE4M3Half[(w2.x >> 16) & 255u], kE4M3Half[(w2.x >> 24) & 255u]) * bs1;
            dst4[9]  = half4(kE4M3Half[w2.y & 255u], kE4M3Half[(w2.y >> 8) & 255u], kE4M3Half[(w2.y >> 16) & 255u], kE4M3Half[(w2.y >> 24) & 255u]) * bs1;
            dst4[10] = half4(kE4M3Half[w2.z & 255u], kE4M3Half[(w2.z >> 8) & 255u], kE4M3Half[(w2.z >> 16) & 255u], kE4M3Half[(w2.z >> 24) & 255u]) * bs1;
            dst4[11] = half4(kE4M3Half[w2.w & 255u], kE4M3Half[(w2.w >> 8) & 255u], kE4M3Half[(w2.w >> 16) & 255u], kE4M3Half[(w2.w >> 24) & 255u]) * bs1;
            dst4[12] = half4(kE4M3Half[w3.x & 255u], kE4M3Half[(w3.x >> 8) & 255u], kE4M3Half[(w3.x >> 16) & 255u], kE4M3Half[(w3.x >> 24) & 255u]) * bs1;
            dst4[13] = half4(kE4M3Half[w3.y & 255u], kE4M3Half[(w3.y >> 8) & 255u], kE4M3Half[(w3.y >> 16) & 255u], kE4M3Half[(w3.y >> 24) & 255u]) * bs1;
            dst4[14] = half4(kE4M3Half[w3.z & 255u], kE4M3Half[(w3.z >> 8) & 255u], kE4M3Half[(w3.z >> 16) & 255u], kE4M3Half[(w3.z >> 24) & 255u]) * bs1;
            dst4[15] = half4(kE4M3Half[w3.w & 255u], kE4M3Half[(w3.w >> 8) & 255u], kE4M3Half[(w3.w >> 16) & 255u], kE4M3Half[(w3.w >> 24) & 255u]) * bs1;
        } else {
            for (uint i = 0u; i < 16u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_k_half = k0 + 128u + wb * 64u;
        if (valid_row && next_k_half < p.D) {
            uint blk_n = next_k_half >> 5;
            bs0 = half(ue8m0_to_f32(w13_scale[row_idx * scale_D + long(blk_n)]));
            bs1 = half(ue8m0_to_f32(w13_scale[row_idx * scale_D + long(blk_n + 1u)]));
            device const uint4* wp = reinterpret_cast<device const uint4*>(w13_e4m3 + row_idx * long(p.D) + long(next_k_half));
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
        }

        auto mA = tA_full.slice(int32_t(k0), int32_t(idx));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = tid; o < 2048u; o += 128u) {
        uint m = o >> 5;
        uint jl = o & 31u;
        if (m < n && (j0 + jl) < p.inter) {
            uint tk = sorted_tk[idx + m];
            float g = smOut[m * 64u + 2u * jl];
            float u = smOut[m * 64u + 2u * jl + 1u];
            float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
            float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
            float uc = safe_tanh(u / p.up_cap) * p.up_cap;
            float y = (gc * sig * uc) * topk_wts[tk];
            act_out[long(idx + m) * long(p.inter) + long(j0 + jl)] = half(bfloat(y));
        }
    }
}

kernel void moe_mxfp8_w2_t64k128_kernel(
    device const half* act_in      [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_e4m3    [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device bfloat* w2_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    device const uint2* tiles      [[buffer(7)]],
    device const uint* tile_count  [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tile_id = tgid.y;
    if (tile_id >= tile_count[0]) return;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;

    uint2 td = tiles[tile_id];
    uint expert = td.x;
    uint idx = td.y;
    uint s1 = offsets[expert + 1u];
    uint n = min(64u, s1 - idx);

    long scale_I = long(p.inter / 32u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

    threadgroup half smW[64 * 128];

    uint total_tk = p.T * p.K;
    auto tA_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(act_in), dextents<int32_t, 2>(int32_t(p.inter), int32_t(total_tk)));
    auto tB = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA0 = tA_full.slice(0, int32_t(idx));
    auto cT = op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();
    for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint wr = tid >> 1;
    uint wb = tid & 1u;
    long row_idx = exp_base + long(wr);
    bool valid_row = (wr < n_rows);
    uint dst_base = wr * 128u + wb * 64u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(smW + dst_base);

    half bs0 = 0.0h, bs1 = 0.0h;
    uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u), w3 = uint4(0u);
    if (valid_row && (wb * 64u) < p.inter) {
        uint k_half0 = wb * 64u;
        uint blk0 = k_half0 >> 5;
        bs0 = half(ue8m0_to_f32(w2_scale[row_idx * scale_I + long(blk0)]));
        bs1 = half(ue8m0_to_f32(w2_scale[row_idx * scale_I + long(blk0 + 1u)]));
        device const uint4* wp = reinterpret_cast<device const uint4*>(w2_e4m3 + row_idx * long(p.inter) + long(k_half0));
        w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
    }

    for (uint k0 = 0u; k0 < p.inter; k0 += 128u) {
        uint k_half = k0 + wb * 64u;
        if (valid_row && k_half < p.inter) {
            dst4[0]  = half4(kE4M3Half[w0.x & 255u], kE4M3Half[(w0.x >> 8) & 255u], kE4M3Half[(w0.x >> 16) & 255u], kE4M3Half[(w0.x >> 24) & 255u]) * bs0;
            dst4[1]  = half4(kE4M3Half[w0.y & 255u], kE4M3Half[(w0.y >> 8) & 255u], kE4M3Half[(w0.y >> 16) & 255u], kE4M3Half[(w0.y >> 24) & 255u]) * bs0;
            dst4[2]  = half4(kE4M3Half[w0.z & 255u], kE4M3Half[(w0.z >> 8) & 255u], kE4M3Half[(w0.z >> 16) & 255u], kE4M3Half[(w0.z >> 24) & 255u]) * bs0;
            dst4[3]  = half4(kE4M3Half[w0.w & 255u], kE4M3Half[(w0.w >> 8) & 255u], kE4M3Half[(w0.w >> 16) & 255u], kE4M3Half[(w0.w >> 24) & 255u]) * bs0;
            dst4[4]  = half4(kE4M3Half[w1.x & 255u], kE4M3Half[(w1.x >> 8) & 255u], kE4M3Half[(w1.x >> 16) & 255u], kE4M3Half[(w1.x >> 24) & 255u]) * bs0;
            dst4[5]  = half4(kE4M3Half[w1.y & 255u], kE4M3Half[(w1.y >> 8) & 255u], kE4M3Half[(w1.y >> 16) & 255u], kE4M3Half[(w1.y >> 24) & 255u]) * bs0;
            dst4[6]  = half4(kE4M3Half[w1.z & 255u], kE4M3Half[(w1.z >> 8) & 255u], kE4M3Half[(w1.z >> 16) & 255u], kE4M3Half[(w1.z >> 24) & 255u]) * bs0;
            dst4[7]  = half4(kE4M3Half[w1.w & 255u], kE4M3Half[(w1.w >> 8) & 255u], kE4M3Half[(w1.w >> 16) & 255u], kE4M3Half[(w1.w >> 24) & 255u]) * bs0;
            dst4[8]  = half4(kE4M3Half[w2.x & 255u], kE4M3Half[(w2.x >> 8) & 255u], kE4M3Half[(w2.x >> 16) & 255u], kE4M3Half[(w2.x >> 24) & 255u]) * bs1;
            dst4[9]  = half4(kE4M3Half[w2.y & 255u], kE4M3Half[(w2.y >> 8) & 255u], kE4M3Half[(w2.y >> 16) & 255u], kE4M3Half[(w2.y >> 24) & 255u]) * bs1;
            dst4[10] = half4(kE4M3Half[w2.z & 255u], kE4M3Half[(w2.z >> 8) & 255u], kE4M3Half[(w2.z >> 16) & 255u], kE4M3Half[(w2.z >> 24) & 255u]) * bs1;
            dst4[11] = half4(kE4M3Half[w2.w & 255u], kE4M3Half[(w2.w >> 8) & 255u], kE4M3Half[(w2.w >> 16) & 255u], kE4M3Half[(w2.w >> 24) & 255u]) * bs1;
            dst4[12] = half4(kE4M3Half[w3.x & 255u], kE4M3Half[(w3.x >> 8) & 255u], kE4M3Half[(w3.x >> 16) & 255u], kE4M3Half[(w3.x >> 24) & 255u]) * bs1;
            dst4[13] = half4(kE4M3Half[w3.y & 255u], kE4M3Half[(w3.y >> 8) & 255u], kE4M3Half[(w3.y >> 16) & 255u], kE4M3Half[(w3.y >> 24) & 255u]) * bs1;
            dst4[14] = half4(kE4M3Half[w3.z & 255u], kE4M3Half[(w3.z >> 8) & 255u], kE4M3Half[(w3.z >> 16) & 255u], kE4M3Half[(w3.z >> 24) & 255u]) * bs1;
            dst4[15] = half4(kE4M3Half[w3.w & 255u], kE4M3Half[(w3.w >> 8) & 255u], kE4M3Half[(w3.w >> 16) & 255u], kE4M3Half[(w3.w >> 24) & 255u]) * bs1;
        } else {
            for (uint i = 0u; i < 16u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_k_half = k0 + 128u + wb * 64u;
        if (valid_row && next_k_half < p.inter) {
            uint blk_n = next_k_half >> 5;
            bs0 = half(ue8m0_to_f32(w2_scale[row_idx * scale_I + long(blk_n)]));
            bs1 = half(ue8m0_to_f32(w2_scale[row_idx * scale_I + long(blk_n + 1u)]));
            device const uint4* wp = reinterpret_cast<device const uint4*>(w2_e4m3 + row_idx * long(p.inter) + long(next_k_half));
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
        }

        auto mA = tA_full.slice(int32_t(k0), int32_t(idx));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
    auto tOut = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(smOut, extents<int32_t, 64, 64>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint am0 = tid >> 4;
    uint ak0 = (tid & 15u) * 4u;
    for (uint pass = 0u; pass < 8u; ++pass) {
        uint m = pass * 8u + am0;
        if (m < n && (d0 + ak0 + 3u) < p.D) {
            uint tk = sorted_tk[idx + m];
            float4 v = reinterpret_cast<threadgroup float4*>(smOut + m * 64u + ak0)[0];
            reinterpret_cast<device bfloat4*>(w2_out + long(tk) * long(p.D) + long(d0 + ak0))[0] = bfloat4(v);
        } else if (m < n) {
            uint tk = sorted_tk[idx + m];
            for (uint c = 0u; c < 4u; ++c) {
                if (d0 + ak0 + c < p.D) {
                    w2_out[long(tk) * long(p.D) + long(d0 + ak0 + c)] = bfloat(smOut[m * 64u + ak0 + c]);
                }
            }
        }
    }
}

#endif

kernel void moe_nvfp4_w13_grouped_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device const float* w13_amax   [[buffer(6)]],
    device const float* w13_denom  [[buffer(7)]],
    device float* act_out          [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.D) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    smA[am * 64u + ak + 0u] = half(v.x);
                    smA[am * 64u + ak + 1u] = half(v.y);
                    smA[am * 64u + ak + 2u] = half(v.z);
                    smA[am * 64u + ak + 3u] = half(v.w);
                } else {
                    smA[am * 64u + ak + 0u] = 0.0h;
                    smA[am * 64u + ak + 1u] = 0.0h;
                    smA[am * 64u + ak + 2u] = 0.0h;
                    smA[am * 64u + ak + 3u] = 0.0h;
                }
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint b_off = sub * 2u + wb;
                uint dst_w = wr * 64u + b_off * 16u;
                uint k_pos = k0 + b_off * 16u;
                if (wr < n_rows && k_pos < p.D) {
                    uint blk = k_pos >> 4;
                    half bs = kE4M3Half[w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]];
                    uint2 w64 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + long(wr)) * half_D)[blk];
                    uint lo = w64.x;
                    uint hi = w64.y;
                    for (uint b = 0u; b < 8u; ++b) {
                        smW[dst_w + b] = kE2M1Half[(lo >> (b * 4u)) & 0xFu] * bs;
                        smW[dst_w + 8u + b] = kE2M1Half[(hi >> (b * 4u)) & 0xFu] * bs;
                    }
                } else {
                    for (uint b = 0u; b < 16u; ++b) smW[dst_w + b] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
        auto tOut = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(smOut, extents<int32_t, 64, 32>());
        cT.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint o = tid; o < 1024u; o += 128u) {
            uint m = o >> 5;
            uint jl = o & 31u;
            if (m < n && (j0 + jl) < p.inter) {
                uint tk = smTk[m];
                float g = smOut[m * 64u + 2u * jl] * gscale;
                float u = smOut[m * 64u + 2u * jl + 1u] * gscale;
                float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                float y = (gc * sig * uc) * topk_wts[tk];
                act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup bfloat smA[32 * 36];
    threadgroup bfloat smW[64 * 36];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    smA[am * 36u + ak + 0u] = v.x;
                    smA[am * 36u + ak + 1u] = v.y;
                    smA[am * 36u + ak + 2u] = v.z;
                    smA[am * 36u + ak + 3u] = v.w;
                } else {
                    smA[am * 36u + ak + 0u] = bfloat(0.0f);
                    smA[am * 36u + ak + 1u] = bfloat(0.0f);
                    smA[am * 36u + ak + 2u] = bfloat(0.0f);
                    smA[am * 36u + ak + 3u] = bfloat(0.0f);
                }
            }

            uint dst_w = wr * 36u + wb * 16u;
            if (wr < n_rows) {
                uint blk = (k0 >> 4) + wb;
                float bs = e4m3_to_f32(w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]);
                device const uint2* wp = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + long(wr)) * half_D);
                uint2 w64 = wp[blk];
                uint lo = w64.x;
                uint hi = w64.y;
                for (uint b = 0u; b < 8u; ++b) {
                    smW[dst_w + b] = bfloat(kE2M1Lut[(lo >> (b * 4u)) & 0xFu] * bs);
                    smW[dst_w + 8u + b] = bfloat(kE2M1Lut[(hi >> (b * 4u)) & 0xFu] * bs);
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    smW[dst_w + b] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 36u + kk, 36u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint m_loc = lane >> 2;
        uint pair = lane & 3u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m = sg_r + i * 8u + m_loc;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint jl = (sg_c + j * 8u) / 2u + pair;
                if (m < n && (j0 + jl) < p.inter) {
                    uint tk = smTk[m];
                    float g = sgOut[m_loc * 8u + pair * 2u] * gscale;
                    float u = sgOut[m_loc * 8u + pair * 2u + 1u] * gscale;
                    float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                    float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                    float y = (gc * sig * uc) * topk_wts[tk];
                    act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void moe_nvfp4_w2_grouped_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device const float* w2_amax    [[buffer(5)]],
    device const float* w2_denom   [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w2_amax[expert] / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.inter) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    smA[am * 64u + ak + 0u] = half(v.x);
                    smA[am * 64u + ak + 1u] = half(v.y);
                    smA[am * 64u + ak + 2u] = half(v.z);
                    smA[am * 64u + ak + 3u] = half(v.w);
                } else {
                    smA[am * 64u + ak + 0u] = 0.0h;
                    smA[am * 64u + ak + 1u] = 0.0h;
                    smA[am * 64u + ak + 2u] = 0.0h;
                    smA[am * 64u + ak + 3u] = 0.0h;
                }
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint b_off = sub * 2u + wb;
                uint dst_w = wr * 64u + b_off * 16u;
                uint k_pos = k0 + b_off * 16u;
                if (wr < n_rows && k_pos < p.inter) {
                    uint blk = k_pos >> 4;
                    half bs = kE4M3Half[w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]];
                    uint2 w64 = reinterpret_cast<device const uint2*>(w2_u8 + (exp_base + long(wr)) * half_I)[blk];
                    uint lo = w64.x;
                    uint hi = w64.y;
                    for (uint b = 0u; b < 8u; ++b) {
                        smW[dst_w + b] = kE2M1Half[(lo >> (b * 4u)) & 0xFu] * bs;
                        smW[dst_w + 8u + b] = kE2M1Half[(hi >> (b * 4u)) & 0xFu] * bs;
                    }
                } else {
                    for (uint b = 0u; b < 16u; ++b) smW[dst_w + b] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto cidx = cT.get_multidimensional_index(i);
                uint m = uint(cidx[1]);
                uint dl = uint(cidx[0]);
                if (m < n && (d0 + dl) < p.D) {
                    w2_out[long(smTk[m]) * long(p.D) + long(d0 + dl)] = bfloat(cT[i] * gscale);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup bfloat smA[32 * 36];
    threadgroup bfloat smW[64 * 36];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.inter; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    smA[am * 36u + ak + 0u] = bfloat(v.x);
                    smA[am * 36u + ak + 1u] = bfloat(v.y);
                    smA[am * 36u + ak + 2u] = bfloat(v.z);
                    smA[am * 36u + ak + 3u] = bfloat(v.w);
                } else {
                    smA[am * 36u + ak + 0u] = bfloat(0.0f);
                    smA[am * 36u + ak + 1u] = bfloat(0.0f);
                    smA[am * 36u + ak + 2u] = bfloat(0.0f);
                    smA[am * 36u + ak + 3u] = bfloat(0.0f);
                }
            }

            uint dst_w = wr * 36u + wb * 16u;
            if (wr < n_rows) {
                uint blk = (k0 >> 4) + wb;
                float bs = e4m3_to_f32(w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]);
                device const uint2* wp = reinterpret_cast<device const uint2*>(w2_u8 + (exp_base + long(wr)) * half_I);
                uint2 w64 = wp[blk];
                uint lo = w64.x;
                uint hi = w64.y;
                for (uint b = 0u; b < 8u; ++b) {
                    smW[dst_w + b] = bfloat(kE2M1Lut[(lo >> (b * 4u)) & 0xFu] * bs);
                    smW[dst_w + 8u + b] = bfloat(kE2M1Lut[(hi >> (b * 4u)) & 0xFu] * bs);
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    smW[dst_w + b] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 36u + kk, 36u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint r0 = lane >> 3;
        uint c0 = lane & 7u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m0_l = sg_r + i * 8u + r0;
            uint m1_l = m0_l + 4u;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint gd = d0 + sg_c + j * 8u + c0;
                if (gd < p.D) {
                    if (m0_l < n) w2_out[long(smTk[m0_l]) * long(p.D) + long(gd)] = bfloat(sgOut[r0 * 8u + c0] * gscale);
                    if (m1_l < n) w2_out[long(smTk[m1_l]) * long(p.D) + long(gd)] = bfloat(sgOut[(r0 + 4u) * 8u + c0] * gscale);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void moe_reduce_k_kernel(
    device const bfloat* w2_out [[buffer(0)]],
    device bfloat* out          [[buffer(1)]],
    constant MoeParams& p       [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    float sum = 0.0f;
    long base = long(t) * long(p.K);
    for (uint k = 0u; k < p.K; ++k) {
        sum += float(w2_out[(base + long(k)) * long(p.D) + long(d)]);
    }
    out[long(t) * long(p.D) + long(d)] = bfloat(sum);
}

kernel void moe_reduce_k_vec4_kernel(
    device const bfloat* w2_out [[buffer(0)]],
    device bfloat* out          [[buffer(1)]],
    constant MoeParams& p       [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint d4 = gid.x;
    uint t = gid.y;
    if (d4 * 4u >= p.D || t >= p.T) return;
    uint d4_stride = p.D >> 2;
    long base = long(t) * long(p.K);
    device const bfloat4* in4 = reinterpret_cast<device const bfloat4*>(w2_out);
    float4 sum = float4(0.0f);
    for (uint k = 0u; k < p.K; ++k) {
        sum += float4(in4[(base + long(k)) * long(d4_stride) + long(d4)]);
    }
    reinterpret_cast<device bfloat4*>(out)[long(t) * long(d4_stride) + long(d4)] = bfloat4(sum);
}

kernel void moe_reduce_k_masked_kernel(
    device const bfloat* w2_out [[buffer(0)]],
    device const int* topk_ids  [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant MoeParams& p       [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    float sum = 0.0f;
    long base = long(t) * long(p.K);
    for (uint k = 0u; k < p.K; ++k) {
        if (topk_ids[base + long(k)] >= 0) {
            sum += float(w2_out[(base + long(k)) * long(p.D) + long(d)]);
        }
    }
    out[long(t) * long(p.D) + long(d)] = bfloat(sum);
}

kernel void moe_mxfp8_w13_grouped_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_e4m3   [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device float* act_out          [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.D) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    smA[am * 64u + ak + 0u] = half(v.x);
                    smA[am * 64u + ak + 1u] = half(v.y);
                    smA[am * 64u + ak + 2u] = half(v.z);
                    smA[am * 64u + ak + 3u] = half(v.w);
                } else {
                    smA[am * 64u + ak + 0u] = 0.0h;
                    smA[am * 64u + ak + 1u] = 0.0h;
                    smA[am * 64u + ak + 2u] = 0.0h;
                    smA[am * 64u + ak + 3u] = 0.0h;
                }
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint b_off = sub * 2u + wb;
                uint dst_w = wr * 64u + b_off * 16u;
                uint k_pos = k0 + b_off * 16u;
                if (wr < n_rows && k_pos < p.D) {
                    uint blk = k_pos >> 5;
                    half bs = half(ue8m0_to_f32(w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]));
                    device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + long(wr)) * long(p.D) + long(k_pos));
                    for (uint b = 0u; b < 4u; ++b) {
                        uchar4 q = wp4[b];
                        smW[dst_w + b * 4u + 0u] = kE4M3Half[q.x] * bs;
                        smW[dst_w + b * 4u + 1u] = kE4M3Half[q.y] * bs;
                        smW[dst_w + b * 4u + 2u] = kE4M3Half[q.z] * bs;
                        smW[dst_w + b * 4u + 3u] = kE4M3Half[q.w] * bs;
                    }
                } else {
                    for (uint b = 0u; b < 16u; ++b) smW[dst_w + b] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
        auto tOut = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(smOut, extents<int32_t, 64, 32>());
        cT.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint o = tid; o < 1024u; o += 128u) {
            uint m = o >> 5;
            uint jl = o & 31u;
            if (m < n && (j0 + jl) < p.inter) {
                uint tk = smTk[m];
                float g = smOut[m * 64u + 2u * jl];
                float u = smOut[m * 64u + 2u * jl + 1u];
                float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                float y = (gc * sig * uc) * topk_wts[tk];
                act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup bfloat smA[32 * 36];
    threadgroup bfloat smW[64 * 36];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    smA[am * 36u + ak + 0u] = v.x;
                    smA[am * 36u + ak + 1u] = v.y;
                    smA[am * 36u + ak + 2u] = v.z;
                    smA[am * 36u + ak + 3u] = v.w;
                } else {
                    smA[am * 36u + ak + 0u] = bfloat(0.0f);
                    smA[am * 36u + ak + 1u] = bfloat(0.0f);
                    smA[am * 36u + ak + 2u] = bfloat(0.0f);
                    smA[am * 36u + ak + 3u] = bfloat(0.0f);
                }
            }

            uint dst_w = wr * 36u + wb * 16u;
            if (wr < n_rows) {
                uint blk = k0 >> 5;
                float bs = ue8m0_to_f32(w13_scale[(exp_base + long(wr)) * scale_D + long(blk)]);
                device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + long(wr)) * long(p.D) + long(k0 + wb * 16u));
                for (uint b = 0u; b < 4u; ++b) {
                    uchar4 q = wp4[b];
                    smW[dst_w + b * 4u + 0u] = bfloat(e4m3_to_f32(q.x) * bs);
                    smW[dst_w + b * 4u + 1u] = bfloat(e4m3_to_f32(q.y) * bs);
                    smW[dst_w + b * 4u + 2u] = bfloat(e4m3_to_f32(q.z) * bs);
                    smW[dst_w + b * 4u + 3u] = bfloat(e4m3_to_f32(q.w) * bs);
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    smW[dst_w + b] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 36u + kk, 36u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint m_loc = lane >> 2;
        uint pair = lane & 3u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m = sg_r + i * 8u + m_loc;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint jl = (sg_c + j * 8u) / 2u + pair;
                if (m < n && (j0 + jl) < p.inter) {
                    uint tk = smTk[m];
                    float g = sgOut[m_loc * 8u + pair * 2u];
                    float u = sgOut[m_loc * 8u + pair * 2u + 1u];
                    float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                    float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                    float y = (gc * sig * uc) * topk_wts[tk];
                    act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void moe_mxfp8_w2_grouped_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_e4m3    [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device bfloat* w2_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long scale_I = long(p.inter / 32u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.inter) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    smA[am * 64u + ak + 0u] = half(v.x);
                    smA[am * 64u + ak + 1u] = half(v.y);
                    smA[am * 64u + ak + 2u] = half(v.z);
                    smA[am * 64u + ak + 3u] = half(v.w);
                } else {
                    smA[am * 64u + ak + 0u] = 0.0h;
                    smA[am * 64u + ak + 1u] = 0.0h;
                    smA[am * 64u + ak + 2u] = 0.0h;
                    smA[am * 64u + ak + 3u] = 0.0h;
                }
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint b_off = sub * 2u + wb;
                uint dst_w = wr * 64u + b_off * 16u;
                uint k_pos = k0 + b_off * 16u;
                if (wr < n_rows && k_pos < p.inter) {
                    uint blk = k_pos >> 5;
                    half bs = half(ue8m0_to_f32(w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]));
                    device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w2_e4m3 + (exp_base + long(wr)) * long(p.inter) + long(k_pos));
                    for (uint b = 0u; b < 4u; ++b) {
                        uchar4 q = wp4[b];
                        smW[dst_w + b * 4u + 0u] = kE4M3Half[q.x] * bs;
                        smW[dst_w + b * 4u + 1u] = kE4M3Half[q.y] * bs;
                        smW[dst_w + b * 4u + 2u] = kE4M3Half[q.z] * bs;
                        smW[dst_w + b * 4u + 3u] = kE4M3Half[q.w] * bs;
                    }
                } else {
                    for (uint b = 0u; b < 16u; ++b) smW[dst_w + b] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto cidx = cT.get_multidimensional_index(i);
                uint m = uint(cidx[1]);
                uint dl = uint(cidx[0]);
                if (m < n && (d0 + dl) < p.D) {
                    w2_out[long(smTk[m]) * long(p.D) + long(d0 + dl)] = bfloat(cT[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup bfloat smA[32 * 36];
    threadgroup bfloat smW[64 * 36];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.inter; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    smA[am * 36u + ak + 0u] = bfloat(v.x);
                    smA[am * 36u + ak + 1u] = bfloat(v.y);
                    smA[am * 36u + ak + 2u] = bfloat(v.z);
                    smA[am * 36u + ak + 3u] = bfloat(v.w);
                } else {
                    smA[am * 36u + ak + 0u] = bfloat(0.0f);
                    smA[am * 36u + ak + 1u] = bfloat(0.0f);
                    smA[am * 36u + ak + 2u] = bfloat(0.0f);
                    smA[am * 36u + ak + 3u] = bfloat(0.0f);
                }
            }

            uint dst_w = wr * 36u + wb * 16u;
            if (wr < n_rows) {
                uint blk = k0 >> 5;
                float bs = ue8m0_to_f32(w2_scale[(exp_base + long(wr)) * scale_I + long(blk)]);
                device const uchar4* wp4 = reinterpret_cast<device const uchar4*>(w2_e4m3 + (exp_base + long(wr)) * long(p.inter) + long(k0 + wb * 16u));
                for (uint b = 0u; b < 4u; ++b) {
                    uchar4 q = wp4[b];
                    smW[dst_w + b * 4u + 0u] = bfloat(e4m3_to_f32(q.x) * bs);
                    smW[dst_w + b * 4u + 1u] = bfloat(e4m3_to_f32(q.y) * bs);
                    smW[dst_w + b * 4u + 2u] = bfloat(e4m3_to_f32(q.z) * bs);
                    smW[dst_w + b * 4u + 3u] = bfloat(e4m3_to_f32(q.w) * bs);
                }
            } else {
                for (uint b = 0u; b < 16u; ++b) {
                    smW[dst_w + b] = bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 36u + kk, 36u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<bfloat, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 36u + kk, 36u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint r0 = lane >> 3;
        uint c0 = lane & 7u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m0_l = sg_r + i * 8u + r0;
            uint m1_l = m0_l + 4u;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint gd = d0 + sg_c + j * 8u + c0;
                if (gd < p.D) {
                    if (m0_l < n) w2_out[long(smTk[m0_l]) * long(p.D) + long(gd)] = bfloat(sgOut[r0 * 8u + c0]);
                    if (m1_l < n) w2_out[long(smTk[m1_l]) * long(p.D) + long(gd)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void moe_mxfp8_w13_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const float* topk_wts   [[buffer(2)]],
    device const uchar* w13_e4m3   [[buffer(3)]],
    device const uchar* w13_scale  [[buffer(4)]],
    device float* act_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint tk = tgid.y;
    uint t = tk / p.K;
    int expert = topk_ids[tk];
    if (expert < 0) return;
    float gamma = topk_wts[tk];

    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;

    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uchar* wg = w13_e4m3 + (exp_base + row_g) * long(p.D);
    device const uchar* wu = w13_e4m3 + (exp_base + row_u) * long(p.D);
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;
    device const bfloat* xr = x + long(t) * long(p.D);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
        float bsg = ue8m0_to_f32(sg[blk]);
        float bsu = ue8m0_to_f32(su[blk]);
        device const uint2* wgb = reinterpret_cast<device const uint2*>(wg + long(blk) * 32);
        device const uint2* wub = reinterpret_cast<device const uint2*>(wu + long(blk) * 32);
        device const bfloat4* xblk = reinterpret_cast<device const bfloat4*>(xr + long(blk) * 32);
        float lg = 0.0f, lu = 0.0f;
        for (uint n = 0; n < 4u; ++n) {
            float4 xa = float4(xblk[n * 2u]);
            float4 xb = float4(xblk[n * 2u + 1u]);
            uint2 gq = wgb[n];
            uint2 uq = wub[n];
            lg = fma(kE4M3Lut[gq.x & 0xFFu], xa.x, fma(kE4M3Lut[(gq.x >> 8) & 0xFFu], xa.y, fma(kE4M3Lut[(gq.x >> 16) & 0xFFu], xa.z, fma(kE4M3Lut[(gq.x >> 24) & 0xFFu], xa.w, lg))));
            lg = fma(kE4M3Lut[gq.y & 0xFFu], xb.x, fma(kE4M3Lut[(gq.y >> 8) & 0xFFu], xb.y, fma(kE4M3Lut[(gq.y >> 16) & 0xFFu], xb.z, fma(kE4M3Lut[(gq.y >> 24) & 0xFFu], xb.w, lg))));
            lu = fma(kE4M3Lut[uq.x & 0xFFu], xa.x, fma(kE4M3Lut[(uq.x >> 8) & 0xFFu], xa.y, fma(kE4M3Lut[(uq.x >> 16) & 0xFFu], xa.z, fma(kE4M3Lut[(uq.x >> 24) & 0xFFu], xa.w, lu))));
            lu = fma(kE4M3Lut[uq.y & 0xFFu], xb.x, fma(kE4M3Lut[(uq.y >> 8) & 0xFFu], xb.y, fma(kE4M3Lut[(uq.y >> 16) & 0xFFu], xb.z, fma(kE4M3Lut[(uq.y >> 24) & 0xFFu], xb.w, lu))));
        }
        acc_g = fma(lg, bsg, acc_g);
        acc_u = fma(lu, bsu, acc_u);
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-acc_g));
        float g_cap = safe_tanh(acc_g / p.gate_cap) * p.gate_cap;
        float u_cap = safe_tanh(acc_u / p.up_cap) * p.up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[long(tk) * long(p.inter) + long(j)] = float(bfloat(y));
    }
}

kernel void moe_mxfp8_w2_kernel(
    device const float* act_in     [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const uchar* w2_e4m3    [[buffer(2)]],
    device const uchar* w2_scale   [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant MoeParams& p          [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;

    long scale_I = long(p.inter / 32u);
    float total = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int expert = topk_ids[tk];
        if (expert < 0) continue;
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uchar* w2r = w2_e4m3 + row_idx * long(p.inter);
        device const uchar* s2r = w2_scale + row_idx * scale_I;
        device const float* ar = act_in + long(tk) * long(p.inter);

        float acc = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bs = ue8m0_to_f32(s2r[blk]);
            device const uint2* wb = reinterpret_cast<device const uint2*>(w2r + long(blk) * 32);
            device const float4* ab = reinterpret_cast<device const float4*>(ar + long(blk) * 32);
            float loc = 0.0f;
            for (uint n = 0; n < 4u; ++n) {
                float4 aa = ab[n * 2u];
                float4 bb = ab[n * 2u + 1u];
                uint2 wq = wb[n];
                loc = fma(kE4M3Lut[wq.x & 0xFFu], aa.x, fma(kE4M3Lut[(wq.x >> 8) & 0xFFu], aa.y, fma(kE4M3Lut[(wq.x >> 16) & 0xFFu], aa.z, fma(kE4M3Lut[(wq.x >> 24) & 0xFFu], aa.w, loc))));
                loc = fma(kE4M3Lut[wq.y & 0xFFu], bb.x, fma(kE4M3Lut[(wq.y >> 8) & 0xFFu], bb.y, fma(kE4M3Lut[(wq.y >> 16) & 0xFFu], bb.z, fma(kE4M3Lut[(wq.y >> 24) & 0xFFu], bb.w, loc))));
            }
            acc = fma(loc, bs, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) total += acc;
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

struct GemvParams {
    uint M;
    uint N;
    uint K;
    uint out_fp32;
};

kernel void bf16_gemv_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y_bf16    [[buffer(2)]],
    device float* Y_fp32     [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 4u + sg_id;
    if (m >= p.M || n >= p.N) return;

    device const bfloat* xr = X + long(m) * long(p.K);
    device const bfloat* wr = W + long(n) * long(p.K);
    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(xr);
    device const bfloat4* wr4 = reinterpret_cast<device const bfloat4*>(wr);
    float acc = 0.0f;
    uint k4 = p.K >> 2;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(xr4[i]);
        float4 wv = float4(wr4[i]);
        acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
    }
    for (uint k = (k4 << 2) + lane; k < p.K; k += 32u) {
        acc = fma(float(wr[k]), float(xr[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        long idx = long(m) * long(p.N) + long(n);
        if (p.out_fp32 != 0u) Y_fp32[idx] = acc;
        else Y_bf16[idx] = bfloat(acc);
    }
}

kernel void bf16_gemv_1sg_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y_bf16    [[buffer(2)]],
    device float* Y_fp32     [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x;
    if (m >= p.M || n >= p.N) return;

    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));
    device const bfloat4* wr4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    float acc = 0.0f;
    uint k4 = p.K >> 2;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(xr4[i]);
        float4 wv = float4(wr4[i]);
        acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        long idx = long(m) * long(p.N) + long(n);
        if (p.out_fp32 != 0u) Y_fp32[idx] = acc;
        else Y_bf16[idx] = bfloat(acc);
    }
}

struct QuantParams {
    uint N;
    uint K;
};

kernel void quantize_bf16_to_fp8_rowwise_kernel(
    device const bfloat* W_bf16 [[buffer(0)]],
    device uchar* W_fp8         [[buffer(1)]],
    device float* W_scale       [[buffer(2)]],
    constant QuantParams& p     [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    uint n = tgid;
    if (n >= p.N) return;
    device const bfloat* src = W_bf16 + long(n) * long(p.K);
    device uchar* dst = W_fp8 + long(n) * long(p.K);

    threadgroup float sm[32];
    float amax = 0.0f;
    for (uint k = tid; k < p.K; k += tg_size) {
        amax = max(amax, fabs(float(src[k])));
    }
    amax = tg_reduce_max(amax, tid, tg_size, sm);
    float sc = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    if (tid == 0u) W_scale[n] = sc;
    for (uint k = tid; k < p.K; k += tg_size) {
        dst[k] = f32_to_e4m3(float(src[k]) * inv_sc);
    }
}

kernel void fp8_gemv_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W8   [[buffer(1)]],
    device const float* Wsc  [[buffer(2)]],
    device bfloat* Y_bf16    [[buffer(3)]],
    device float* Y_fp32     [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint m = tgid.y;
    uint n = tgid.x * 4u + sg_id;
    if (m >= p.M || n >= p.N) return;

    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));
    device const uchar4* wr4 = reinterpret_cast<device const uchar4*>(W8 + long(n) * long(p.K));
    float acc = 0.0f;
    uint k4 = p.K >> 2;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(xr4[i]);
        uchar4 wv = wr4[i];
        acc = fma(e4m3_to_f32(wv.x), xv.x,
              fma(e4m3_to_f32(wv.y), xv.y,
              fma(e4m3_to_f32(wv.z), xv.z,
              fma(e4m3_to_f32(wv.w), xv.w, acc))));
    }
    acc = simd_sum(acc) * Wsc[n];
    if (lane == 0u) {
        long idx = long(m) * long(p.N) + long(n);
        if (p.out_fp32 != 0u) Y_fp32[idx] = acc;
        else Y_bf16[idx] = bfloat(acc);
    }
}

kernel void bf16_gemm_tiled_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device bfloat* Y        [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg_id              [[simdgroup_index_in_threadgroup]],
    uint tid                [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smX[32 * 32];
    threadgroup bfloat smW[32 * 32];
    threadgroup float smOut[32 * 32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            smX[idx] = (gm < p.M && gk < p.K) ? X[long(gm) * long(p.K) + long(gk)] : bfloat(0.0f);
            smW[c * 32u + r] = (gn < p.N && gk < p.K) ? W[long(gn) * long(p.K) + long(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smX + (sg_r + 0u) * 32u + kk, 32u);
            simdgroup_load(ma1, smX + (sg_r + 8u) * 32u + kk, 32u);
            simdgroup_load(mb0, smW + kk * 32u + (sg_c + 0u), 32u);
            simdgroup_load(mb1, smW + kk * 32u + (sg_c + 8u), 32u);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            simdgroup_store(acc[i][j], smOut + (sg_r + i * 8u) * 32u + (sg_c + j * 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            Y[long(gm) * long(p.N) + long(gn)] = bfloat(smOut[idx]);
        }
    }
}

kernel void bf16_gemm_tiled_f32_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg_id              [[simdgroup_index_in_threadgroup]],
    uint tid                [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smX[32 * 32];
    threadgroup bfloat smW[32 * 32];
    threadgroup float smOut[32 * 32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            smX[idx] = (gm < p.M && gk < p.K) ? X[long(gm) * long(p.K) + long(gk)] : bfloat(0.0f);
            smW[c * 32u + r] = (gn < p.N && gk < p.K) ? W[long(gn) * long(p.K) + long(gk)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smX + (sg_r + 0u) * 32u + kk, 32u);
            simdgroup_load(ma1, smX + (sg_r + 8u) * 32u + kk, 32u);
            simdgroup_load(mb0, smW + kk * 32u + (sg_c + 0u), 32u);
            simdgroup_load(mb1, smW + kk * 32u + (sg_c + 8u), 32u);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            simdgroup_store(acc[i][j], smOut + (sg_r + i * 8u) * 32u + (sg_c + j * 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            Y[long(gm) * long(p.N) + long(gn)] = smOut[idx];
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void bf16_gemm_tiled32x64_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device bfloat* Y        [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(W), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void bf16_gemm_tiled32x64_f32_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device float* Y         [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(W), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void bf16_gemm_tiled128x64_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device bfloat* Y        [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]])
{
    uint m0 = tgid.y * 128u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(W), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}
#endif

kernel void bf16_gemm_tiled64_kernel(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* W  [[buffer(1)]],
    device bfloat* Y        [[buffer(2)]],
    constant GemvParams& p  [[buffer(3)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg_id              [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]],
    uint tid                [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
#if __METAL_VERSION__ >= 400
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(W), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
#else

    threadgroup bfloat smX[64 * 36];
    threadgroup bfloat smW[64 * 36];
    threadgroup float smOut[4 * 64];

    uint sg_r = (sg_id >> 1) * 32u;
    uint sg_c = (sg_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool full_m = (m0 + 64u <= p.M);
    bool full_n = (n0 + 64u <= p.N);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (full_m && full_n) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint idx = pass * 128u + tid;
                uint r = idx >> 3;
                uint c = (idx & 7u) * 4u;
                bfloat4 vx = reinterpret_cast<device const bfloat4*>(X + long(m0 + r) * long(p.K) + long(k0 + c))[0];
                bfloat4 vw = reinterpret_cast<device const bfloat4*>(W + long(n0 + r) * long(p.K) + long(k0 + c))[0];
                smX[r * 36u + c + 0u] = vx.x;
                smX[r * 36u + c + 1u] = vx.y;
                smX[r * 36u + c + 2u] = vx.z;
                smX[r * 36u + c + 3u] = vx.w;
                smW[r * 36u + c + 0u] = vw.x;
                smW[r * 36u + c + 1u] = vw.y;
                smW[r * 36u + c + 2u] = vw.z;
                smW[r * 36u + c + 3u] = vw.w;
            }
        } else {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint idx = pass * 128u + tid;
                uint r = idx >> 3;
                uint c = (idx & 7u) * 4u;
                uint gm = m0 + r;
                uint gn = n0 + r;
                if (gm < p.M) {
                    bfloat4 vx = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(k0 + c))[0];
                    smX[r * 36u + c + 0u] = vx.x;
                    smX[r * 36u + c + 1u] = vx.y;
                    smX[r * 36u + c + 2u] = vx.z;
                    smX[r * 36u + c + 3u] = vx.w;
                } else {
                    smX[r * 36u + c + 0u] = bfloat(0.0f);
                    smX[r * 36u + c + 1u] = bfloat(0.0f);
                    smX[r * 36u + c + 2u] = bfloat(0.0f);
                    smX[r * 36u + c + 3u] = bfloat(0.0f);
                }
                if (gn < p.N) {
                    bfloat4 vw = reinterpret_cast<device const bfloat4*>(W + long(gn) * long(p.K) + long(k0 + c))[0];
                    smW[r * 36u + c + 0u] = vw.x;
                    smW[r * 36u + c + 1u] = vw.y;
                    smW[r * 36u + c + 2u] = vw.z;
                    smW[r * 36u + c + 3u] = vw.w;
                } else {
                    smW[r * 36u + c + 0u] = bfloat(0.0f);
                    smW[r * 36u + c + 1u] = bfloat(0.0f);
                    smW[r * 36u + c + 2u] = bfloat(0.0f);
                    smW[r * 36u + c + 3u] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma[4];
            simdgroup_matrix<bfloat, 8, 8> mb[4];
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(ma[i], smX + (sg_r + i * 8u) * 36u + kk, 36u);
                simdgroup_load(mb[i], smW + (sg_c + i * 8u) * 36u + kk, 36u, ulong2(0), true);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sgOut = smOut + sg_id * 64u;
    uint r0 = lane >> 3;
    uint c0 = lane & 7u;
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(acc[i][j], sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint gn = n0 + sg_c + j * 8u + c0;
            if (gn < p.N) {
                uint gm0 = m0 + sg_r + i * 8u + r0;
                if (gm0 < p.M) Y[long(gm0) * long(p.N) + long(gn)] = bfloat(sgOut[r0 * 8u + c0]);
                uint gm1 = gm0 + 4u;
                if (gm1 < p.M) Y[long(gm1) * long(p.N) + long(gn)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

kernel void fp8_gemm_tiled_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W8   [[buffer(1)]],
    device const float* Wsc  [[buffer(2)]],
    device bfloat* Y_bf16    [[buffer(3)]],
    device float* Y_fp32     [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup bfloat smX[32 * 32];
    threadgroup bfloat smW[32 * 32];
    threadgroup float smOut[32 * 32];
    threadgroup float smSc[32];

    if (tid < 32u) {
        uint gn = n0 + tid;
        smSc[tid] = (gn < p.N) ? Wsc[gn] : 0.0f;
    }

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 16u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            smX[idx] = (gm < p.M && gk < p.K) ? X[long(gm) * long(p.K) + long(gk)] : bfloat(0.0f);
            smW[c * 32u + r] = (gn < p.N && gk < p.K)
                ? bfloat(e4m3_to_f32(W8[long(gn) * long(p.K) + long(gk)]))
                : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smX + (sg_r + 0u) * 32u + kk, 32u);
            simdgroup_load(ma1, smX + (sg_r + 8u) * 32u + kk, 32u);
            simdgroup_load(mb0, smW + kk * 32u + (sg_c + 0u), 32u);
            simdgroup_load(mb1, smW + kk * 32u + (sg_c + 8u), 32u);
            simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            simdgroup_store(acc[i][j], smOut + (sg_r + i * 8u) * 32u + (sg_c + j * 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            float val = smOut[idx] * smSc[c];
            long out_idx = long(gm) * long(p.N) + long(gn);
            if (p.out_fp32 != 0u) Y_fp32[out_idx] = val;
            else Y_bf16[out_idx] = bfloat(val);
        }
    }
}

struct ArgmaxParams {
    uint vocab_size;
    float softcap;
};

kernel void softcap_argmax_kernel(
    device float* logits      [[buffer(0)]],
    device int* out_token     [[buffer(1)]],
    constant ArgmaxParams& p  [[buffer(2)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]])
{
    float best_v = -1e30f;
    int best_i = 0;
    float inv_cap = 1.0f / p.softcap;
    for (uint i = tid; i < p.vocab_size; i += tg_size) {
        float v = safe_tanh(logits[i] * inv_cap) * p.softcap;
        logits[i] = v;
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) out_token[0] = best_i;
    }
}

kernel void bf16_small_gemm_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y_bf16    [[buffer(2)]],
    device float* Y_fp32     [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    if (n >= p.N) return;
    uint M = p.M;
    uint k4 = p.K >> 2;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* x1 = (M > 1u) ? reinterpret_cast<device const bfloat4*>(X + long(1u) * long(p.K)) : x0;
    device const bfloat4* x2 = (M > 2u) ? reinterpret_cast<device const bfloat4*>(X + long(2u) * long(p.K)) : x0;
    device const bfloat4* x3 = (M > 3u) ? reinterpret_cast<device const bfloat4*>(X + long(3u) * long(p.K)) : x0;
    device const bfloat4* x4 = (M > 4u) ? reinterpret_cast<device const bfloat4*>(X + long(4u) * long(p.K)) : x0;
    device const bfloat4* x5 = (M > 5u) ? reinterpret_cast<device const bfloat4*>(X + long(5u) * long(p.K)) : x0;
    device const bfloat4* x6 = (M > 6u) ? reinterpret_cast<device const bfloat4*>(X + long(6u) * long(p.K)) : x0;
    device const bfloat4* x7 = (M > 7u) ? reinterpret_cast<device const bfloat4*>(X + long(7u) * long(p.K)) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        a0 += dot(wv, float4(x0[i]));
        a1 += dot(wv, float4(x1[i]));
        if (M > 2u) a2 += dot(wv, float4(x2[i]));
        if (M > 3u) a3 += dot(wv, float4(x3[i]));
        if (M > 4u) a4 += dot(wv, float4(x4[i]));
        if (M > 5u) a5 += dot(wv, float4(x5[i]));
        if (M > 6u) a6 += dot(wv, float4(x6[i]));
        if (M > 7u) a7 += dot(wv, float4(x7[i]));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (M > 2u) a2 = simd_sum(a2);
    if (M > 3u) a3 = simd_sum(a3);
    if (M > 4u) a4 = simd_sum(a4);
    if (M > 5u) a5 = simd_sum(a5);
    if (M > 6u) a6 = simd_sum(a6);
    if (M > 7u) a7 = simd_sum(a7);

    if (lane == 0u) {
        float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        for (uint m = 0u; m < M; ++m) {
            long idx = long(m) * long(p.N) + long(n);
            if (p.out_fp32 != 0u) Y_fp32[idx] = vals[m];
            else Y_bf16[idx] = bfloat(vals[m]);
        }
    }
}

kernel void fp8_small_gemm_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W8   [[buffer(1)]],
    device const float* Wsc  [[buffer(2)]],
    device bfloat* Y_bf16    [[buffer(3)]],
    device float* Y_fp32     [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 8u + sg_id * 2u;
    if (n0 >= p.N) return;
    uint n1 = n0 + 1u;
    bool has_n1 = (n1 < p.N);

    device const uchar4* wrA = reinterpret_cast<device const uchar4*>(W8 + long(n0) * long(p.K));
    device const uchar4* wrB = has_n1 ? reinterpret_cast<device const uchar4*>(W8 + long(n1) * long(p.K)) : wrA;
    uint k4 = p.K >> 2;
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(X + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(X + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(X + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(X + 7L * long(p.K));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    uint M = p.M;

    if (M == 8u) {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wva = wrA[i];
            uchar4 wvb = wrB[i];
            float4 fa = float4(kE4M3Lut[wva.x], kE4M3Lut[wva.y], kE4M3Lut[wva.z], kE4M3Lut[wva.w]);
            float4 fb = float4(kE4M3Lut[wvb.x], kE4M3Lut[wvb.y], kE4M3Lut[wvb.z], kE4M3Lut[wvb.w]);
            float4 v0 = float4(x0[i]); a0 += dot(fa, v0); b0 += dot(fb, v0);
            float4 v1 = float4(x1[i]); a1 += dot(fa, v1); b1 += dot(fb, v1);
            float4 v2 = float4(x2[i]); a2 += dot(fa, v2); b2 += dot(fb, v2);
            float4 v3 = float4(x3[i]); a3 += dot(fa, v3); b3 += dot(fb, v3);
            float4 v4 = float4(x4[i]); a4 += dot(fa, v4); b4 += dot(fb, v4);
            float4 v5 = float4(x5[i]); a5 += dot(fa, v5); b5 += dot(fb, v5);
            float4 v6 = float4(x6[i]); a6 += dot(fa, v6); b6 += dot(fb, v6);
            float4 v7 = float4(x7[i]); a7 += dot(fa, v7); b7 += dot(fb, v7);
        }
    } else if (M == 7u) {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wva = wrA[i];
            uchar4 wvb = wrB[i];
            float4 fa = float4(kE4M3Lut[wva.x], kE4M3Lut[wva.y], kE4M3Lut[wva.z], kE4M3Lut[wva.w]);
            float4 fb = float4(kE4M3Lut[wvb.x], kE4M3Lut[wvb.y], kE4M3Lut[wvb.z], kE4M3Lut[wvb.w]);
            float4 v0 = float4(x0[i]); a0 += dot(fa, v0); b0 += dot(fb, v0);
            float4 v1 = float4(x1[i]); a1 += dot(fa, v1); b1 += dot(fb, v1);
            float4 v2 = float4(x2[i]); a2 += dot(fa, v2); b2 += dot(fb, v2);
            float4 v3 = float4(x3[i]); a3 += dot(fa, v3); b3 += dot(fb, v3);
            float4 v4 = float4(x4[i]); a4 += dot(fa, v4); b4 += dot(fb, v4);
            float4 v5 = float4(x5[i]); a5 += dot(fa, v5); b5 += dot(fb, v5);
            float4 v6 = float4(x6[i]); a6 += dot(fa, v6); b6 += dot(fb, v6);
        }
    } else if (M == 6u) {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wva = wrA[i];
            uchar4 wvb = wrB[i];
            float4 fa = float4(kE4M3Lut[wva.x], kE4M3Lut[wva.y], kE4M3Lut[wva.z], kE4M3Lut[wva.w]);
            float4 fb = float4(kE4M3Lut[wvb.x], kE4M3Lut[wvb.y], kE4M3Lut[wvb.z], kE4M3Lut[wvb.w]);
            float4 v0 = float4(x0[i]); a0 += dot(fa, v0); b0 += dot(fb, v0);
            float4 v1 = float4(x1[i]); a1 += dot(fa, v1); b1 += dot(fb, v1);
            float4 v2 = float4(x2[i]); a2 += dot(fa, v2); b2 += dot(fb, v2);
            float4 v3 = float4(x3[i]); a3 += dot(fa, v3); b3 += dot(fb, v3);
            float4 v4 = float4(x4[i]); a4 += dot(fa, v4); b4 += dot(fb, v4);
            float4 v5 = float4(x5[i]); a5 += dot(fa, v5); b5 += dot(fb, v5);
        }
    } else {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wva = wrA[i];
            uchar4 wvb = wrB[i];
            float4 fa = float4(kE4M3Lut[wva.x], kE4M3Lut[wva.y], kE4M3Lut[wva.z], kE4M3Lut[wva.w]);
            float4 fb = float4(kE4M3Lut[wvb.x], kE4M3Lut[wvb.y], kE4M3Lut[wvb.z], kE4M3Lut[wvb.w]);
            { float4 v0 = float4(x0[i]); a0 += dot(fa, v0); b0 += dot(fb, v0); }
            if (M > 1u) { float4 v1 = float4(x1[i]); a1 += dot(fa, v1); b1 += dot(fb, v1); }
            if (M > 2u) { float4 v2 = float4(x2[i]); a2 += dot(fa, v2); b2 += dot(fb, v2); }
            if (M > 3u) { float4 v3 = float4(x3[i]); a3 += dot(fa, v3); b3 += dot(fb, v3); }
            if (M > 4u) { float4 v4 = float4(x4[i]); a4 += dot(fa, v4); b4 += dot(fb, v4); }
            if (M > 5u) { float4 v5 = float4(x5[i]); a5 += dot(fa, v5); b5 += dot(fb, v5); }
            if (M > 6u) { float4 v6 = float4(x6[i]); a6 += dot(fa, v6); b6 += dot(fb, v6); }
            if (M > 7u) { float4 v7 = float4(x7[i]); a7 += dot(fa, v7); b7 += dot(fb, v7); }
        }
    }

    float scA = Wsc[n0];
    float va0 = simd_sum(a0) * scA;
    float va1 = (M > 1u) ? (simd_sum(a1) * scA) : 0.0f;
    float va2 = (M > 2u) ? (simd_sum(a2) * scA) : 0.0f;
    float va3 = (M > 3u) ? (simd_sum(a3) * scA) : 0.0f;
    float va4 = (M > 4u) ? (simd_sum(a4) * scA) : 0.0f;
    float va5 = (M > 5u) ? (simd_sum(a5) * scA) : 0.0f;
    float va6 = (M > 6u) ? (simd_sum(a6) * scA) : 0.0f;
    float va7 = (M > 7u) ? (simd_sum(a7) * scA) : 0.0f;

    float scB = has_n1 ? Wsc[n1] : 0.0f;
    float vb0 = has_n1 ? (simd_sum(b0) * scB) : 0.0f;
    float vb1 = (has_n1 && M > 1u) ? (simd_sum(b1) * scB) : 0.0f;
    float vb2 = (has_n1 && M > 2u) ? (simd_sum(b2) * scB) : 0.0f;
    float vb3 = (has_n1 && M > 3u) ? (simd_sum(b3) * scB) : 0.0f;
    float vb4 = (has_n1 && M > 4u) ? (simd_sum(b4) * scB) : 0.0f;
    float vb5 = (has_n1 && M > 5u) ? (simd_sum(b5) * scB) : 0.0f;
    float vb6 = (has_n1 && M > 6u) ? (simd_sum(b6) * scB) : 0.0f;
    float vb7 = (has_n1 && M > 7u) ? (simd_sum(b7) * scB) : 0.0f;

    if (lane == 0u) {
        if (p.out_fp32 != 0u) {
            Y_fp32[0L * long(p.N) + long(n0)] = va0;
            if (M > 1u) Y_fp32[1L * long(p.N) + long(n0)] = va1;
            if (M > 2u) Y_fp32[2L * long(p.N) + long(n0)] = va2;
            if (M > 3u) Y_fp32[3L * long(p.N) + long(n0)] = va3;
            if (M > 4u) Y_fp32[4L * long(p.N) + long(n0)] = va4;
            if (M > 5u) Y_fp32[5L * long(p.N) + long(n0)] = va5;
            if (M > 6u) Y_fp32[6L * long(p.N) + long(n0)] = va6;
            if (M > 7u) Y_fp32[7L * long(p.N) + long(n0)] = va7;
            if (has_n1) {
                Y_fp32[0L * long(p.N) + long(n1)] = vb0;
                if (M > 1u) Y_fp32[1L * long(p.N) + long(n1)] = vb1;
                if (M > 2u) Y_fp32[2L * long(p.N) + long(n1)] = vb2;
                if (M > 3u) Y_fp32[3L * long(p.N) + long(n1)] = vb3;
                if (M > 4u) Y_fp32[4L * long(p.N) + long(n1)] = vb4;
                if (M > 5u) Y_fp32[5L * long(p.N) + long(n1)] = vb5;
                if (M > 6u) Y_fp32[6L * long(p.N) + long(n1)] = vb6;
                if (M > 7u) Y_fp32[7L * long(p.N) + long(n1)] = vb7;
            }
        } else {
            Y_bf16[0L * long(p.N) + long(n0)] = bfloat(va0);
            if (M > 1u) Y_bf16[1L * long(p.N) + long(n0)] = bfloat(va1);
            if (M > 2u) Y_bf16[2L * long(p.N) + long(n0)] = bfloat(va2);
            if (M > 3u) Y_bf16[3L * long(p.N) + long(n0)] = bfloat(va3);
            if (M > 4u) Y_bf16[4L * long(p.N) + long(n0)] = bfloat(va4);
            if (M > 5u) Y_bf16[5L * long(p.N) + long(n0)] = bfloat(va5);
            if (M > 6u) Y_bf16[6L * long(p.N) + long(n0)] = bfloat(va6);
            if (M > 7u) Y_bf16[7L * long(p.N) + long(n0)] = bfloat(va7);
            if (has_n1) {
                Y_bf16[0L * long(p.N) + long(n1)] = bfloat(vb0);
                if (M > 1u) Y_bf16[1L * long(p.N) + long(n1)] = bfloat(vb1);
                if (M > 2u) Y_bf16[2L * long(p.N) + long(n1)] = bfloat(vb2);
                if (M > 3u) Y_bf16[3L * long(p.N) + long(n1)] = bfloat(vb3);
                if (M > 4u) Y_bf16[4L * long(p.N) + long(n1)] = bfloat(vb4);
                if (M > 5u) Y_bf16[5L * long(p.N) + long(n1)] = bfloat(vb5);
                if (M > 6u) Y_bf16[6L * long(p.N) + long(n1)] = bfloat(vb6);
                if (M > 7u) Y_bf16[7L * long(p.N) + long(n1)] = bfloat(vb7);
            }
        }
    }
}

struct BatchArgParams {
    uint M;
    uint vocab_size;
};

kernel void batched_argmax_kernel(
    device const float* logits [[buffer(0)]],
    device int* out_tokens     [[buffer(1)]],
    constant BatchArgParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    device const float* row = logits + long(m) * long(p.vocab_size);
    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = tid; i < p.vocab_size; i += tg_size) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) out_tokens[m] = best_i;
    }
}

struct SampledRowSummaryMetal {
    float local_max;
    float local_sum;
    float u_bound;
    int count;
};

struct SampledCandMetal {
    float weight;
    int id;
};

struct SparseDryEntryMetal {
    int token_id;
    float penalty;
};

struct SampledVerifyMetalParams {
    uint M;
    uint vocab_local;
    uint vocab_offset;
    uint vocab_full;
    float softcap;
    uint row_base;
    uint has_dry;
    uint pad1;
    float inv_temps[64];
    float top_ps[64];
    int top_ks[64];
    int bias_toks[64];
    float bias_vals[64];
};

kernel void sampled_verify_extract_kernel(
    device const float* logits               [[buffer(0)]],
    device SampledRowSummaryMetal* summaries [[buffer(1)]],
    device SampledCandMetal* cands           [[buffer(2)]],
    constant SampledVerifyMetalParams& p     [[buffer(3)]],
    device const SparseDryEntryMetal* dry_entries [[buffer(4)]],
    device const int* dry_offsets            [[buffer(5)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint tg_size                             [[threads_per_threadgroup]])
{
    uint m = tgid;
    uint gm = p.row_base + m;
    if (m >= p.M || gm >= 64u) return;
    device SampledCandMetal* out_row = cands + long(gm) * 512L;
    if (p.vocab_local == 0u) {
        if (tid == 0u) {
            summaries[gm] = {-1e38f, 0.0f, 0.0f, 0};
        }
        return;
    }

    threadgroup int sm_dry_tok[64];
    threadgroup float sm_dry_pen[64];
    threadgroup int sm_dry_meta[4];
    if (tid == 0u) {
        int n_local = 0;
        int dmin = int(p.vocab_local);
        int dmax = -1;
        int row_has_dry = 0;
        if (p.has_dry != 0u) {
            int d_beg = dry_offsets[gm];
            int d_end = dry_offsets[gm + 1u];
            if (d_end > d_beg) row_has_dry = 1;
            for (int k = d_beg; k < d_end && n_local < 64; ++k) {
                int loc = dry_entries[k].token_id - int(p.vocab_offset);
                if (loc >= 0 && loc < int(p.vocab_local)) {
                    sm_dry_tok[n_local] = loc;
                    sm_dry_pen[n_local] = dry_entries[k].penalty;
                    if (loc < dmin) dmin = loc;
                    if (loc > dmax) dmax = loc;
                    ++n_local;
                }
            }
        }
        sm_dry_meta[0] = n_local;
        sm_dry_meta[1] = dmin;
        sm_dry_meta[2] = dmax;
        sm_dry_meta[3] = row_has_dry;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_dry = sm_dry_meta[0];
    const int dry_min = sm_dry_meta[1];
    const int dry_max = sm_dry_meta[2];
    const bool row_has_dry = (sm_dry_meta[3] != 0);
    device const float* row = logits + long(m) * long(p.vocab_local);
    const float inv_temp = p.inv_temps[gm];
    const float top_p = p.top_ps[gm];
    const int top_k = p.top_ks[gm];
    const int bias_tok = p.bias_toks[gm];
    const float bias_val = p.bias_vals[gm];
    const int local_bias_idx =
        (bias_val != 0.0f && bias_tok >= int(p.vocab_offset) && bias_tok < int(p.vocab_offset + p.vocab_local))
            ? (bias_tok - int(p.vocab_offset))
            : -1;
    const bool apply_softcap = (p.softcap > 0.0f) && (inv_temp > 0.0f || bias_val != 0.0f || row_has_dry);
    const float inv_cap = apply_softcap ? (1.0f / p.softcap) : 0.0f;

    float best_v = -1e38f;
    int best_i = 0;
    for (uint i = tid; i < p.vocab_local; i += tg_size) {
        float v = apply_softcap ? (tanh(row[i] * inv_cap) * p.softcap) : row[i];
        if (int(i) == local_bias_idx) v += bias_val;
        if (n_dry > 0 && int(i) >= dry_min && int(i) <= dry_max) {
            for (int dk = 0; dk < n_dry; ++dk) {
                if (sm_dry_tok[dk] == int(i)) {
                    v -= sm_dry_pen[dk];
                    break;
                }
            }
        }
        if (v > best_v || (v == best_v && int(i) < best_i)) {
            best_v = v;
            best_i = int(i);
        }
    }

    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    threadgroup float sm_sum[32];
    threadgroup atomic_int sm_count;
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e38f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_v[0] = best_v;
            sm_i[0] = best_i;
            atomic_store_explicit(&sm_count, 0, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float local_max = sm_v[0];
    if (inv_temp <= 0.0f) {
        if (tid == 0u) {
            out_row[0] = {1.0f, sm_i[0] + int(p.vocab_offset)};
            summaries[gm] = {local_max, 1.0f, 0.0f, 1};
        }
        return;
    }

    const bool has_filter = (top_p < 1.0f) || (top_k > 0);
    float tau = (top_k > 0) ? 1e-8f : ((top_p < 1.0f) ? 1e-5f : ((p.vocab_full > 1024u) ? 1e-9f : 0.0f));
    float tsum = 0.0f;
    float tcomp = 0.0f;
    for (uint i = tid; i < p.vocab_local; i += tg_size) {
        float v = (p.softcap > 0.0f) ? (tanh(row[i] * inv_cap) * p.softcap) : row[i];
        if (int(i) == local_bias_idx) v += bias_val;
        if (n_dry > 0 && int(i) >= dry_min && int(i) <= dry_max) {
            for (int dk = 0; dk < n_dry; ++dk) {
                if (sm_dry_tok[dk] == int(i)) {
                    v -= sm_dry_pen[dk];
                    break;
                }
            }
        }
        float w = exp((v - local_max) * inv_temp);
        float y = w - tcomp;
        float t = tsum + y;
        tcomp = (t - tsum) - y;
        tsum = t;
        if (w > tau) {
            int pos = atomic_fetch_add_explicit(&sm_count, 1, memory_order_relaxed);
            if (pos < 512) {
                out_row[pos] = {w, int(i) + int(p.vocab_offset)};
            }
        }
    }
    float wsum = simd_sum(tsum);
    if (lane == 0u) sm_sum[wid] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        float s = (lane < nw) ? sm_sum[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) sm_sum[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float local_sum = sm_sum[0];
    int total_cands = atomic_load_explicit(&sm_count, memory_order_relaxed);

    if (total_cands > 512 && has_filter) {
        const float retry_taus[3] = {1e-3f, 1e-2f, 5e-2f};
        for (int r = 0; r < 3 && total_cands > 512; ++r) {
            tau = retry_taus[r];
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (tid == 0u) atomic_store_explicit(&sm_count, 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < p.vocab_local; i += tg_size) {
                float v = (p.softcap > 0.0f) ? (tanh(row[i] * inv_cap) * p.softcap) : row[i];
                if (int(i) == local_bias_idx) v += bias_val;
                if (n_dry > 0 && int(i) >= dry_min && int(i) <= dry_max) {
                    for (int dk = 0; dk < n_dry; ++dk) {
                        if (sm_dry_tok[dk] == int(i)) {
                            v -= sm_dry_pen[dk];
                            break;
                        }
                    }
                }
                float w = exp((v - local_max) * inv_temp);
                if (w > tau) {
                    int pos = atomic_fetch_add_explicit(&sm_count, 1, memory_order_relaxed);
                    if (pos < 512) {
                        out_row[pos] = {w, int(i) + int(p.vocab_offset)};
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            total_cands = atomic_load_explicit(&sm_count, memory_order_relaxed);
        }
    }

    if (tid == 0u) {
        if (total_cands <= 512) {
            summaries[gm] = {local_max, local_sum, tau, total_cands};
        } else {
            summaries[gm] = {local_max, local_sum, 1.0f, 0};
        }
    }
}

struct DflareMixParams {
    uint aux_stride;
    uint T;
    uint D;
    float eps;
};

kernel void dflare_mix_rmsnorm_kernel(
    device const bfloat* aux   [[buffer(0)]],
    device const float* alpha  [[buffer(1)]],
    device const bfloat* w     [[buffer(2)]],
    device bfloat* out         [[buffer(3)]],
    constant DflareMixParams& p [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    float reg[12];
    float sum_sq = 0.0f;
    uint k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        long off = long(t) * long(p.D) + long(d);
        float v = a0 * float(aux[0L * long(p.aux_stride) + off])
                + a1 * float(aux[1L * long(p.aux_stride) + off])
                + a2 * float(aux[2L * long(p.aux_stride) + off])
                + a3 * float(aux[3L * long(p.aux_stride) + off]);
        reg[k++] = v;
        sum_sq += v * v;
    }
    threadgroup float sm[32];
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        out[long(t) * long(p.D) + long(d)] = bfloat(reg[k++] * rstd * float(w[d]));
    }
}

struct QkRopeParams {
    uint start_pos;
    uint T;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    float eps;
};

kernel void qk_norm_rope_kernel(
    device bfloat* x           [[buffer(0)]],
    device const bfloat* nw    [[buffer(1)]],
    constant QkRopeParams& p   [[buffer(2)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;
    uint half_d = p.head_dim >> 1;
    uint i = tid;
    if (i >= half_d) return;

    device bfloat* row = x + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float x1 = float(row[i]);
    float x2 = float(row[half_d + i]);

    threadgroup float sm[32];
    float sq = tg_reduce_sum(x1 * x1 + x2 * x2, tid, half_d, sm);
    float inv = rsqrt(sq / float(p.head_dim) + p.eps);
    x1 = float(bfloat(x1 * inv * float(nw[i])));
    x2 = float(bfloat(x2 * inv * float(nw[half_d + i])));

    float pos = float(p.start_pos + t);
    float inv_freq = pow(p.rope_theta, -2.0f * float(i) / float(p.head_dim));
    float ang = pos * inv_freq;
    float c = cos(ang), s = sin(ang);
    row[i] = bfloat(x1 * c - x2 * s);
    row[half_d + i] = bfloat(x2 * c + x1 * s);
}

struct DraftWriteKvParams {
    uint start_pos;
    uint T;
    uint cap;
    uint is_local;
    uint kv_dim;
};

kernel void draft_write_kv_kernel(
    device const bfloat* k_in  [[buffer(0)]],
    device const bfloat* v_in  [[buffer(1)]],
    device bfloat* k_cache     [[buffer(2)]],
    device bfloat* v_cache     [[buffer(3)]],
    constant DraftWriteKvParams& p [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (t >= p.T || d >= p.kv_dim) return;
    uint pos = p.start_pos + t;
    uint slot = (p.is_local != 0u) ? (pos % p.cap) : pos;
    k_cache[long(slot) * long(p.kv_dim) + long(d)] = k_in[long(t) * long(p.kv_dim) + long(d)];
    v_cache[long(slot) * long(p.kv_dim) + long(d)] = v_in[long(t) * long(p.kv_dim) + long(d)];
}

struct DraftAttnParams {
    uint anchor_pos;
    uint B;
    uint cap;
    uint is_local;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
};

kernel void draft_block_attn_kernel(
    device const bfloat* Q       [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant DraftAttnParams& p  [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint kv_h = h / (p.n_heads / p.n_kv_heads);

    uint k_end = p.anchor_pos + p.B;
    uint k_start = (p.is_local != 0u && p.anchor_pos > p.window_size) ? (p.anchor_pos - p.window_size) : 0u;

    device const bfloat* q_ptr = Q + (long(b) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float qv[4];
    for (uint i = 0; i < 4u; ++i) qv[i] = float(q_ptr[lane + i * 32u]);
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);

    for (uint kp = k_start + sg_id; kp < k_end; kp += 4u) {
        uint slot = (p.is_local != 0u) ? (kp % p.cap) : kp;
        device const bfloat* k_ptr = k_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* v_ptr = v_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < 4u; ++i) dot = fma(qv[i], float(k_ptr[lane + i * 32u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float alpha = exp(m_val - m_new);
        float pr = exp(dot - m_new);
        l_val = l_val * alpha + pr;
        for (uint i = 0; i < 4u; ++i) acc[i] = acc[i] * alpha + pr * float(v_ptr[lane + i * 32u]);
        m_val = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_acc[4][128];
    if (lane == 0u) { sm_m[sg_id] = m_val; sm_l[sg_id] = l_val; }
    for (uint i = 0; i < 4u; ++i) sm_acc[sg_id][lane + i * 32u] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float gm = -1e30f;
        for (uint w = 0; w < 4u; ++w) if (sm_l[w] > 0.0f) gm = max(gm, sm_m[w]);
        float gl = 0.0f;
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint w = 0; w < 4u; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = exp(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                for (uint i = 0; i < 4u; ++i) gacc[i] += sm_acc[w][lane + i * 32u] * sc;
            }
        }
        float inv_l = 1.0f / gl;
        device bfloat* o_ptr = out + (long(b) * long(p.n_heads) + long(h)) * long(p.head_dim);
        for (uint i = 0; i < 4u; ++i) o_ptr[lane + i * 32u] = bfloat(gacc[i] * inv_l);
    }
}

kernel void add_rmsnorm_kernel(
    device const bfloat* x [[buffer(0)]],
    device bfloat* res     [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* out     [[buffer(3)]],
    constant RmsParams& p  [[buffer(4)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint tg_size           [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    long off = long(t) * long(p.D);
    float reg[12];
    float sum_sq = 0.0f;
    uint k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(res[off + long(d)]) + float(x[off + long(d)]);
        res[off + long(d)] = bfloat(v);
        reg[k++] = v;
        sum_sq += v * v;
    }
    threadgroup float sm[32];
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    k = 0u;
    for (uint d = tid; d < p.D; d += tg_size) {
        out[off + long(d)] = bfloat(reg[k++] * rstd * float(w[d]));
    }
}

kernel void silu_mul_kernel(
    device bfloat* g       [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    constant uint& N       [[buffer(2)]],
    uint gid               [[thread_position_in_grid]])
{
    if (gid < N) {
        float gv = float(g[gid]);
        float uv = float(u[gid]);
        g[gid] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
}

kernel void embed_draft_block_kernel(
    device const int* anchor_tok  [[buffer(0)]],
    device const bfloat* embed_w  [[buffer(1)]],
    device const bfloat* norm_w   [[buffer(2)]],
    device const bfloat* mask_emb [[buffer(3)]],
    device bfloat* out            [[buffer(4)]],
    constant RmsParams& p         [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    uint b = tgid;
    if (b >= p.T) return;
    device bfloat* dst = out + long(b) * long(p.D);
    if (b > 0u) {
        for (uint d = tid; d < p.D; d += tg_size) dst[d] = mask_emb[d];
        return;
    }
    long tok = long(anchor_tok[0]);
    device const bfloat* row = embed_w + tok * long(p.D);
    threadgroup float sm[32];
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = tg_reduce_sum(sum_sq, tid, tg_size, sm);
    float rstd = rsqrt(sum_sq / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = bfloat(float(row[d]) * rstd * float(norm_w[d]));
    }
}

struct MarkovInParams {
    uint rank;
    uint D;
};

kernel void assemble_markov_in_dev_kernel(
    device const bfloat* state     [[buffer(0)]],
    device const bfloat* markov_w1 [[buffer(1)]],
    device const int* prev_tok_ptr [[buffer(2)]],
    device const bfloat* draft_h   [[buffer(3)]],
    device const bfloat* f_rnn     [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant MarkovInParams& p     [[buffer(6)]],
    uint i                         [[thread_position_in_grid]])
{
    uint total = 2u * p.rank + 2u * p.D;
    if (i >= total) return;
    long prev_tok = long(prev_tok_ptr[0]);
    if (i < p.rank) out[i] = state[i];
    else if (i < 2u * p.rank) out[i] = markov_w1[prev_tok * long(p.rank) + long(i - p.rank)];
    else if (i < 2u * p.rank + p.D) out[i] = draft_h[i - 2u * p.rank];
    else out[i] = f_rnn[i - 2u * p.rank - p.D];
}

kernel void markov_gate_kernel(
    device const float* raw  [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device bfloat* state     [[buffer(2)]],
    device bfloat* latent    [[buffer(3)]],
    constant uint& rank      [[buffer(4)]],
    uint c                   [[thread_position_in_grid]])
{
    if (c >= rank) return;
    float g = float(bfloat(raw[c] + bias[c]));
    float cand = float(bfloat(raw[rank + c] + bias[rank + c]));
    float o = float(bfloat(raw[2u * rank + c] + bias[2u * rank + c]));
    float st = float(state[c]);
    g = 1.0f / (1.0f + exp(-g));
    cand = safe_tanh(cand);
    state[c] = bfloat(g * st + (1.0f - g) * cand);
    latent[c] = bfloat(safe_tanh(o));
}

struct MarkovArgParams {
    uint V;
    uint has_map;
};

kernel void markov_argmax_kernel(
    device const bfloat* base_logits [[buffer(0)]],
    device const float* fold_b       [[buffer(1)]],
    device const float* markov_bias  [[buffer(2)]],
    device const int* draft_to_tgt   [[buffer(3)]],
    device int* out_tok              [[buffer(4)]],
    constant MarkovArgParams& p      [[buffer(5)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = tid; i < p.V; i += tg_size) {
        float v = float(base_logits[i]) + fold_b[i] + markov_bias[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) out_tok[0] = (p.has_map != 0u) ? draft_to_tgt[best_i] : best_i;
    }
}

struct GatherParams {
    uint M;
    uint D;
};

kernel void gather_bf16_rows_kernel(
    device const bfloat* src [[buffer(0)]],
    device const int* idx    [[buffer(1)]],
    device bfloat* dst       [[buffer(2)]],
    constant GatherParams& p [[buffer(3)]],
    uint2 gid                [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (m >= p.M || d >= p.D) return;
    long row = long(idx[m]);
    dst[long(m) * long(p.D) + long(d)] = src[row * long(p.D) + long(d)];
}

struct FoldParams {
    uint V;
    uint D;
    uint rank;
};

kernel void fold_unembed_ho_kernel(
    device const bfloat* unembed [[buffer(0)]],
    device const bfloat* ho_w    [[buffer(1)]],
    device bfloat* fold_w        [[buffer(2)]],
    constant FoldParams& p       [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint r = gid.x;
    uint v = gid.y;
    if (v >= p.V || r >= p.rank) return;
    device const bfloat* urow = unembed + long(v) * long(p.D);
    float acc = 0.0f;
    for (uint d = 0; d < p.D; ++d) {
        acc = fma(float(urow[d]), float(ho_w[long(d) * long(p.rank) + long(r)]), acc);
    }
    fold_w[long(v) * long(p.rank) + long(r)] = bfloat(acc);
}

kernel void zero_bf16_kernel(
    device bfloat* dst [[buffer(0)]],
    constant uint& N   [[buffer(1)]],
    uint gid           [[thread_position_in_grid]])
{
    if (gid < N) dst[gid] = bfloat(0.0f);
}

struct Df2ConcatParams {
    uint T;
    uint D;
    uint stack_stride;
};

kernel void dflash2_concat_taps_kernel(
    device const bfloat* aux_states [[buffer(0)]],
    device bfloat* out              [[buffer(1)]],
    constant Df2ConcatParams& p     [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint t = gid.y;
    if (t >= p.T || col >= 4u * p.D) return;
    uint tap = col / p.D;
    uint d = col - tap * p.D;
    out[long(t) * long(4u * p.D) + long(col)] = aux_states[long(tap) * long(p.stack_stride) + long(t) * long(p.D) + long(d)];
}

struct Df2ConvParams {
    uint T;
    uint D;
    uint group_size;
    uint half_idx;
};

kernel void dflash2_grouped_dyn_conv_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* base_k [[buffer(1)]],
    device const bfloat* dyn_k  [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    constant Df2ConvParams& p   [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (t >= p.T || d >= p.D) return;
    uint nG = p.D / p.group_size;
    uint g = d / p.group_size;
    long d_base = long(t) * long(4u * nG) + long(p.half_idx * 2u * nG) + long(g);
    float w0 = float(base_k[long(d)]) + float(dyn_k[d_base]);
    float w1 = float(base_k[long(p.D) + long(d)]) + float(dyn_k[d_base + long(nG)]);
    float x0 = float(x[long(t) * long(p.D) + long(d)]);
    float x1 = (t > 0u) ? float(x[long(t - 1u) * long(p.D) + long(d)]) : 0.0f;
    out[long(t) * long(p.D) + long(d)] = bfloat(fma(w0, x0, w1 * x1));
}

kernel void dflash2_block_attn_kernel(
    device const bfloat* q_blk   [[buffer(0)]],
    device const bfloat* k_blk   [[buffer(1)]],
    device const bfloat* v_blk   [[buffer(2)]],
    device const bfloat* k_cache [[buffer(3)]],
    device const bfloat* v_cache [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DraftAttnParams& p  [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.B) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.anchor_pos + t;
    uint c_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint c_end = p.anchor_pos;
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    device const bfloat* qp = q_blk + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float q0 = float(qp[lane]);
    float q1 = float(qp[lane + 32u]);
    float q2 = float(qp[lane + 64u]);
    float q3 = float(qp[lane + 96u]);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);

    for (uint kp = c_start; kp < c_end; ++kp) {
        uint slot = kp % p.cap;
        device const bfloat* kp_ptr = k_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* vp_ptr = v_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = fma(q0, float(kp_ptr[lane]), 0.0f);
        dot = fma(q1, float(kp_ptr[lane + 32u]), dot);
        dot = fma(q2, float(kp_ptr[lane + 64u]), dot);
        dot = fma(q3, float(kp_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float al = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * al + pr;
        a0 = a0 * al + pr * float(vp_ptr[lane]);
        a1 = a1 * al + pr * float(vp_ptr[lane + 32u]);
        a2 = a2 * al + pr * float(vp_ptr[lane + 64u]);
        a3 = a3 * al + pr * float(vp_ptr[lane + 96u]);
        m_val = m_new;
    }

    for (uint j = 0u; j < p.B; ++j) {
        device const bfloat* kp_ptr = k_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* vp_ptr = v_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = fma(q0, float(kp_ptr[lane]), 0.0f);
        dot = fma(q1, float(kp_ptr[lane + 32u]), dot);
        dot = fma(q2, float(kp_ptr[lane + 64u]), dot);
        dot = fma(q3, float(kp_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float al = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * al + pr;
        a0 = a0 * al + pr * float(vp_ptr[lane]);
        a1 = a1 * al + pr * float(vp_ptr[lane + 32u]);
        a2 = a2 * al + pr * float(vp_ptr[lane + 64u]);
        a3 = a3 * al + pr * float(vp_ptr[lane + 96u]);
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device bfloat* op = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    op[lane]       = bfloat(a0 * inv_l);
    op[lane + 32u] = bfloat(a1 * inv_l);
    op[lane + 64u] = bfloat(a2 * inv_l);
    op[lane + 96u] = bfloat(a3 * inv_l);
}

struct Df2TopKParams {
    uint M;
    uint V;
};

kernel void dflash2_topk16_kernel(
    device float* logits       [[buffer(0)]],
    device float* top_vals     [[buffer(1)]],
    device int* top_ids        [[buffer(2)]],
    constant Df2TopKParams& p  [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    device float* row = logits + long(m) * long(p.V);
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    uint nw = (tg_size + 31u) >> 5;

    for (uint k = 0u; k < 16u; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        for (uint i = tid; i < p.V; i += tg_size) {
            float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
            best_i = (lane < nw) ? sm_i[lane] : 0;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(best_v, off);
                int oi = simd_shuffle_down(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                top_vals[long(m) * 16L + long(k)] = best_v;
                top_ids[long(m) * 16L + long(k)] = best_i;
                row[best_i] = -1e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

struct Df2TopKSplitParams {
    uint M;
    uint V;
    uint num_splits;
};

kernel void dflash2_topk16_split_kernel(
    device float* logits             [[buffer(0)]],
    device float* part_vals          [[buffer(1)]],
    device int* part_ids             [[buffer(2)]],
    constant Df2TopKSplitParams& p   [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint2 tg_dim                     [[threads_per_threadgroup]])
{
    uint tg_size = tg_dim.x;
    uint s = tgid.x;
    uint m = tgid.y;
    if (s >= p.num_splits || m >= p.M) return;

    uint chunk = (p.V + p.num_splits - 1u) / p.num_splits;
    uint v0 = s * chunk;
    uint v1 = min(p.V, v0 + chunk);
    device float* row = logits + long(m) * long(p.V);

    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    uint nw = (tg_size + 31u) >> 5;

    for (uint k = 0u; k < 16u; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        for (uint i = v0 + tid; i < v1; i += tg_size) {
            float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
            best_i = (lane < nw) ? sm_i[lane] : 0;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(best_v, off);
                int oi = simd_shuffle_down(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                long out_off = (long(m) * long(p.num_splits) + long(s)) * 16L + long(k);
                part_vals[out_off] = best_v;
                part_ids[out_off] = best_i;
                if (uint(best_i) >= v0 && uint(best_i) < v1) {
                    row[best_i] = -1e30f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void dflash2_topk16_merge_kernel(
    device const float* part_vals    [[buffer(0)]],
    device const int* part_ids       [[buffer(1)]],
    device float* top_vals           [[buffer(2)]],
    device int* top_ids              [[buffer(3)]],
    constant Df2TopKSplitParams& p   [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    uint m = tgid;
    if (m >= p.M) return;
    uint N = p.num_splits * 16u;
    device const float* pv = part_vals + long(m) * long(N);
    device const int* pi = part_ids + long(m) * long(N);

    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    threadgroup int sm_pos[32];
    threadgroup int picked_pos[16];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    uint nw = (tg_size + 31u) >> 5;

    for (uint k = 0u; k < 16u; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        int best_p = 0;
        for (uint idx = tid; idx < N; idx += tg_size) {
            bool skip = false;
            for (uint pk = 0u; pk < k; ++pk) {
                if (int(idx) == picked_pos[pk]) { skip = true; break; }
            }
            if (skip) continue;
            float v = pv[idx];
            int id = pi[idx];
            if (v > best_v || (v == best_v && id < best_i)) {
                best_v = v;
                best_i = id;
                best_p = int(idx);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            int op = simd_shuffle_down(best_p, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_p = op;
            }
        }
        if (lane == 0u) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
            sm_pos[wid] = best_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
            best_i = (lane < nw) ? sm_i[lane] : 0;
            best_p = (lane < nw) ? sm_pos[lane] : 0;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(best_v, off);
                int oi = simd_shuffle_down(best_i, off);
                int op = simd_shuffle_down(best_p, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                    best_p = op;
                }
            }
            if (lane == 0u) {
                picked_pos[k] = best_p;
                top_vals[long(m) * 16L + long(k)] = best_v;
                top_ids[long(m) * 16L + long(k)] = best_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_nvfp4_w13_dedup_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device const float* w13_amax   [[buffer(6)]],
    device const float* w13_denom  [[buffer(7)]],
    device float* act_out          [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_g) * half_D);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_u) * half_D);
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        if (rem == 1u) {
            uint tk0 = sorted_tk[idx];
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
            float ag0 = 0.0f, au0 = 0.0f;
            for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
                float bsg = kE4M3Lut[sg[blk]];
                float bsu = kE4M3Lut[su[blk]];
                uint2 bg = wg2[blk];
                uint2 bu = wu2[blk];
                float lg0 = 0.0f, lu0 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint bw_g = (h == 0u) ? bg.x : bg.y;
                    uint bw_u = (h == 0u) ? bu.x : bu.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                        uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                        uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                        uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                        float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                        float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                        float4 v0 = float4(x0[blk * 4u + h * 2u + q]);
                        lg0 += dot(fg, v0);
                        lu0 += dot(fu, v0);
                    }
                }
                ag0 = fma(lg0, bsg, ag0);
                au0 = fma(lu0, bsu, au0);
            }
            ag0 = simd_sum(ag0) * gscale;
            au0 = simd_sum(au0) * gscale;
            if (lane == 0u) {
                float sig = 1.0f / (1.0f + exp(-ag0));
                float gc = safe_tanh(ag0 / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(au0 / p.up_cap) * p.up_cap;
                act_out[long(tk0) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tk0]));
            }
            idx += 1u;
            continue;
        }
        if (rem >= 5u) {
            uint n = min(8u, rem);
            uint tk0 = sorted_tk[idx + 0u];
            uint tk1 = sorted_tk[idx + 1u];
            uint tk2 = sorted_tk[idx + 2u];
            uint tk3 = sorted_tk[idx + 3u];
            uint tk4 = sorted_tk[idx + 4u];
            uint tk5 = (n > 5u) ? sorted_tk[idx + 5u] : tk0;
            uint tk6 = (n > 6u) ? sorted_tk[idx + 6u] : tk0;
            uint tk7 = (n > 7u) ? sorted_tk[idx + 7u] : tk0;

            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
            device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
            device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
            device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(tk4 / p.K) * long(p.D));
            device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + long(tk5 / p.K) * long(p.D));
            device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + long(tk6 / p.K) * long(p.D));
            device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + long(tk7 / p.K) * long(p.D));

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

            for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
                float bsg = kE4M3Lut[sg[blk]];
                float bsu = kE4M3Lut[su[blk]];
                uint2 bg = wg2[blk];
                uint2 bu = wu2[blk];
                float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f, lg4 = 0.0f, lg5 = 0.0f, lg6 = 0.0f, lg7 = 0.0f;
                float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f, lu4 = 0.0f, lu5 = 0.0f, lu6 = 0.0f, lu7 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint bw_g = (h == 0u) ? bg.x : bg.y;
                    uint bw_u = (h == 0u) ? bu.x : bu.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                        uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                        uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                        uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                        float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                        float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                        uint off = blk * 4u + h * 2u + q;
                        float4 v0 = float4(x0[off]); lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                        float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1);
                        float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2);
                        float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3);
                        float4 v4 = float4(x4[off]); lg4 += dot(fg, v4); lu4 += dot(fu, v4);
                        if (n > 5u) { float4 v5 = float4(x5[off]); lg5 += dot(fg, v5); lu5 += dot(fu, v5); }
                        if (n > 6u) { float4 v6 = float4(x6[off]); lg6 += dot(fg, v6); lu6 += dot(fu, v6); }
                        if (n > 7u) { float4 v7 = float4(x7[off]); lg7 += dot(fg, v7); lu7 += dot(fu, v7); }
                    }
                }
                ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
                ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1);
                ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2);
                ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3);
                ag4 = fma(lg4, bsg, ag4); au4 = fma(lu4, bsu, au4);
                if (n > 5u) { ag5 = fma(lg5, bsg, ag5); au5 = fma(lu5, bsu, au5); }
                if (n > 6u) { ag6 = fma(lg6, bsg, ag6); au6 = fma(lu6, bsu, au6); }
                if (n > 7u) { ag7 = fma(lg7, bsg, ag7); au7 = fma(lu7, bsu, au7); }
            }
            ag0 = simd_sum(ag0) * gscale; au0 = simd_sum(au0) * gscale;
            ag1 = simd_sum(ag1) * gscale; au1 = simd_sum(au1) * gscale;
            ag2 = simd_sum(ag2) * gscale; au2 = simd_sum(au2) * gscale;
            ag3 = simd_sum(ag3) * gscale; au3 = simd_sum(au3) * gscale;
            ag4 = simd_sum(ag4) * gscale; au4 = simd_sum(au4) * gscale;
            if (n > 5u) { ag5 = simd_sum(ag5) * gscale; au5 = simd_sum(au5) * gscale; }
            if (n > 6u) { ag6 = simd_sum(ag6) * gscale; au6 = simd_sum(au6) * gscale; }
            if (n > 7u) { ag7 = simd_sum(ag7) * gscale; au7 = simd_sum(au7) * gscale; }
            if (lane == 0u) {
                uint tks[8] = {tk0, tk1, tk2, tk3, tk4, tk5, tk6, tk7};
                float gs[8] = {ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7};
                float us[8] = {au0, au1, au2, au3, au4, au5, au6, au7};
                for (uint qi = 0u; qi < n; ++qi) {
                    float sig = 1.0f / (1.0f + exp(-gs[qi]));
                    float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                    float y = (gc * sig * uc) * topk_wts[tks[qi]];
                    act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat(y));
                }
            }
            idx += n;
            continue;
        }
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        uint tk1 = sorted_tk[idx + 1u];
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;

        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 bg = wg2[blk];
            uint2 bu = wu2[blk];
            float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f;
            float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint bw_g = (h == 0u) ? bg.x : bg.y;
                uint bw_u = (h == 0u) ? bu.x : bu.y;
                for (uint q = 0u; q < 2u; ++q) {
                    uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                    uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                    uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                    uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                    float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                    float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                    uint off = blk * 4u + h * 2u + q;
                    float4 v0 = float4(x0[off]);
                    lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                    float4 v1 = float4(x1[off]);
                    lg1 += dot(fg, v1); lu1 += dot(fu, v1);
                    if (n > 2u) { float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2); }
                    if (n > 3u) { float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3); }
                }
            }
            ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
            ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1);
            if (n > 2u) { ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2); }
            if (n > 3u) { ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3); }
        }

        ag0 = simd_sum(ag0) * gscale; au0 = simd_sum(au0) * gscale;
        ag1 = simd_sum(ag1) * gscale; au1 = simd_sum(au1) * gscale;
        if (n > 2u) { ag2 = simd_sum(ag2) * gscale; au2 = simd_sum(au2) * gscale; }
        if (n > 3u) { ag3 = simd_sum(ag3) * gscale; au3 = simd_sum(au3) * gscale; }

        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                float y = (gc * sig * uc) * topk_wts[tks[qi]];
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat(y));
            }
        }
        idx += n;
    }
}

kernel void moe_nvfp4_w13_dedup_active_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device const float* w13_amax   [[buffer(6)]],
    device const float* w13_denom  [[buffer(7)]],
    device float* act_out          [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    device const uint* active_exp  [[buffer(10)]],
    device const uint* active_cnt  [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    if (tgid.y >= active_cnt[0]) return;
    uint expert = active_exp[tgid.y];
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_g) * half_D);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_u) * half_D);
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        if (rem == 1u) {
            uint tk0 = sorted_tk[idx];
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
            float ag0 = 0.0f, au0 = 0.0f;
            for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
                float bsg = kE4M3Lut[sg[blk]];
                float bsu = kE4M3Lut[su[blk]];
                uint2 bg = wg2[blk];
                uint2 bu = wu2[blk];
                float lg0 = 0.0f, lu0 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint bw_g = (h == 0u) ? bg.x : bg.y;
                    uint bw_u = (h == 0u) ? bu.x : bu.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                        uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                        uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                        uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                        float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                        float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                        float4 v0 = float4(x0[blk * 4u + h * 2u + q]);
                        lg0 += dot(fg, v0);
                        lu0 += dot(fu, v0);
                    }
                }
                ag0 = fma(lg0, bsg, ag0);
                au0 = fma(lu0, bsu, au0);
            }
            ag0 = simd_sum(ag0) * gscale;
            au0 = simd_sum(au0) * gscale;
            if (lane == 0u) {
                float sig = 1.0f / (1.0f + exp(-ag0));
                float gc = safe_tanh(ag0 / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(au0 / p.up_cap) * p.up_cap;
                act_out[long(tk0) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tk0]));
            }
            idx += 1u;
            continue;
        }
        if (rem >= 5u) {
            uint n = min(8u, rem);
            uint tk0 = sorted_tk[idx + 0u];
            uint tk1 = sorted_tk[idx + 1u];
            uint tk2 = sorted_tk[idx + 2u];
            uint tk3 = sorted_tk[idx + 3u];
            uint tk4 = sorted_tk[idx + 4u];
            uint tk5 = (n > 5u) ? sorted_tk[idx + 5u] : tk0;
            uint tk6 = (n > 6u) ? sorted_tk[idx + 6u] : tk0;
            uint tk7 = (n > 7u) ? sorted_tk[idx + 7u] : tk0;

            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
            device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
            device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
            device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(tk4 / p.K) * long(p.D));
            device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + long(tk5 / p.K) * long(p.D));
            device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + long(tk6 / p.K) * long(p.D));
            device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + long(tk7 / p.K) * long(p.D));

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

            for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
                float bsg = kE4M3Lut[sg[blk]];
                float bsu = kE4M3Lut[su[blk]];
                uint2 bg = wg2[blk];
                uint2 bu = wu2[blk];
                float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f, lg4 = 0.0f, lg5 = 0.0f, lg6 = 0.0f, lg7 = 0.0f;
                float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f, lu4 = 0.0f, lu5 = 0.0f, lu6 = 0.0f, lu7 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint bw_g = (h == 0u) ? bg.x : bg.y;
                    uint bw_u = (h == 0u) ? bu.x : bu.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                        uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                        uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                        uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                        float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                        float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                        uint off = blk * 4u + h * 2u + q;
                        float4 v0 = float4(x0[off]); lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                        float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1);
                        float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2);
                        float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3);
                        float4 v4 = float4(x4[off]); lg4 += dot(fg, v4); lu4 += dot(fu, v4);
                        if (n > 5u) { float4 v5 = float4(x5[off]); lg5 += dot(fg, v5); lu5 += dot(fu, v5); }
                        if (n > 6u) { float4 v6 = float4(x6[off]); lg6 += dot(fg, v6); lu6 += dot(fu, v6); }
                        if (n > 7u) { float4 v7 = float4(x7[off]); lg7 += dot(fg, v7); lu7 += dot(fu, v7); }
                    }
                }
                ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
                ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1);
                ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2);
                ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3);
                ag4 = fma(lg4, bsg, ag4); au4 = fma(lu4, bsu, au4);
                if (n > 5u) { ag5 = fma(lg5, bsg, ag5); au5 = fma(lu5, bsu, au5); }
                if (n > 6u) { ag6 = fma(lg6, bsg, ag6); au6 = fma(lu6, bsu, au6); }
                if (n > 7u) { ag7 = fma(lg7, bsg, ag7); au7 = fma(lu7, bsu, au7); }
            }
            ag0 = simd_sum(ag0) * gscale; au0 = simd_sum(au0) * gscale;
            ag1 = simd_sum(ag1) * gscale; au1 = simd_sum(au1) * gscale;
            ag2 = simd_sum(ag2) * gscale; au2 = simd_sum(au2) * gscale;
            ag3 = simd_sum(ag3) * gscale; au3 = simd_sum(au3) * gscale;
            ag4 = simd_sum(ag4) * gscale; au4 = simd_sum(au4) * gscale;
            if (n > 5u) { ag5 = simd_sum(ag5) * gscale; au5 = simd_sum(au5) * gscale; }
            if (n > 6u) { ag6 = simd_sum(ag6) * gscale; au6 = simd_sum(au6) * gscale; }
            if (n > 7u) { ag7 = simd_sum(ag7) * gscale; au7 = simd_sum(au7) * gscale; }
            if (lane == 0u) {
                uint tks[8] = {tk0, tk1, tk2, tk3, tk4, tk5, tk6, tk7};
                float gs[8] = {ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7};
                float us[8] = {au0, au1, au2, au3, au4, au5, au6, au7};
                for (uint qi = 0u; qi < n; ++qi) {
                    float sig = 1.0f / (1.0f + exp(-gs[qi]));
                    float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                    float y = (gc * sig * uc) * topk_wts[tks[qi]];
                    act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat(y));
                }
            }
            idx += n;
            continue;
        }
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        uint tk1 = sorted_tk[idx + 1u];
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;

        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

        for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
            float bsg = kE4M3Lut[sg[blk]];
            float bsu = kE4M3Lut[su[blk]];
            uint2 bg = wg2[blk];
            uint2 bu = wu2[blk];
            float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f;
            float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint bw_g = (h == 0u) ? bg.x : bg.y;
                uint bw_u = (h == 0u) ? bu.x : bu.y;
                for (uint q = 0u; q < 2u; ++q) {
                    uint bg0 = (bw_g >> (q * 16u)) & 0xFFu;
                    uint bg1 = (bw_g >> (q * 16u + 8u)) & 0xFFu;
                    uint bu0 = (bw_u >> (q * 16u)) & 0xFFu;
                    uint bu1 = (bw_u >> (q * 16u + 8u)) & 0xFFu;
                    float4 fg = float4(half4(kE2M1PairHalf[bg0], kE2M1PairHalf[bg1]));
                    float4 fu = float4(half4(kE2M1PairHalf[bu0], kE2M1PairHalf[bu1]));
                    uint off = blk * 4u + h * 2u + q;
                    float4 v0 = float4(x0[off]); lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                    float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1);
                    if (n > 2u) { float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2); }
                    if (n > 3u) { float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3); }
                }
            }
            ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
            ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1);
            if (n > 2u) { ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2); }
            if (n > 3u) { ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3); }
        }
        ag0 = simd_sum(ag0) * gscale; au0 = simd_sum(au0) * gscale;
        ag1 = simd_sum(ag1) * gscale; au1 = simd_sum(au1) * gscale;
        if (n > 2u) { ag2 = simd_sum(ag2) * gscale; au2 = simd_sum(au2) * gscale; }
        if (n > 3u) { ag3 = simd_sum(ag3) * gscale; au3 = simd_sum(au3) * gscale; }
        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                float y = (gc * sig * uc) * topk_wts[tks[qi]];
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat(y));
            }
        }
        idx += n;
    }
}

kernel void moe_nvfp4_w2_dedup_active_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device const float* w2_amax    [[buffer(5)]],
    device const float* w2_denom   [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    device const uint* active_exp  [[buffer(9)]],
    device const uint* active_cnt  [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    if (tgid.y >= active_cnt[0]) return;
    uint expert = active_exp[tgid.y];
    uint d0 = (tgid.x * 4u + sg_id) * 2u;
    if (d0 >= p.D) return;
    bool has_d1 = (d0 + 1u < p.D);
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w2_amax[expert] / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);
    long row0 = long(expert) * long(p.D) + long(d0);
    long row1 = has_d1 ? (row0 + 1L) : row0;
    device const uint2* w2_a = reinterpret_cast<device const uint2*>(w2_u8 + row0 * half_I);
    device const uchar* s2_a = w2_scale + row0 * scale_I;
    device const uint2* w2_b = reinterpret_cast<device const uint2*>(w2_u8 + row1 * half_I);
    device const uchar* s2_b = w2_scale + row1 * scale_I;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        if (rem == 1u) {
            uint tk0 = sorted_tk[idx];
            device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
            float ra0 = 0.0f, rb0 = 0.0f;
            for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
                float bsa = kE4M3Lut[s2_a[blk]];
                float bsb = kE4M3Lut[s2_b[blk]];
                uint2 bwa = w2_a[blk];
                uint2 bwb = w2_b[blk];
                float la0 = 0.0f, lb0 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint wa = (h == 0u) ? bwa.x : bwa.y;
                    uint wb = (h == 0u) ? bwb.x : bwb.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint a0b = (wa >> (q * 16u)) & 0xFFu;
                        uint a1b = (wa >> (q * 16u + 8u)) & 0xFFu;
                        uint b0b = (wb >> (q * 16u)) & 0xFFu;
                        uint b1b = (wb >> (q * 16u + 8u)) & 0xFFu;
                        float4 fa = float4(half4(kE2M1PairHalf[a0b], kE2M1PairHalf[a1b]));
                        float4 fb = float4(half4(kE2M1PairHalf[b0b], kE2M1PairHalf[b1b]));
                        float4 av = a0[blk * 4u + h * 2u + q];
                        la0 += dot(fa, av);
                        lb0 += dot(fb, av);
                    }
                }
                ra0 = fma(la0, bsa, ra0);
                rb0 = fma(lb0, bsb, rb0);
            }
            ra0 = simd_sum(ra0) * gscale;
            rb0 = simd_sum(rb0) * gscale;
            if (lane == 0u) {
                w2_out[long(tk0) * long(p.D) + long(d0)] = bfloat(ra0);
                if (has_d1) w2_out[long(tk0) * long(p.D) + long(d0 + 1u)] = bfloat(rb0);
            }
            idx += 1u;
            continue;
        }
        if (rem >= 5u) {
            uint n = min(8u, rem);
            uint tk0 = sorted_tk[idx + 0u];
            uint tk1 = sorted_tk[idx + 1u];
            uint tk2 = sorted_tk[idx + 2u];
            uint tk3 = sorted_tk[idx + 3u];
            uint tk4 = sorted_tk[idx + 4u];
            uint tk5 = (n > 5u) ? sorted_tk[idx + 5u] : tk0;
            uint tk6 = (n > 6u) ? sorted_tk[idx + 6u] : tk0;
            uint tk7 = (n > 7u) ? sorted_tk[idx + 7u] : tk0;
            device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
            device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
            device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
            device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));
            device const float4* a4 = reinterpret_cast<device const float4*>(act_in + long(tk4) * long(p.inter));
            device const float4* a5 = reinterpret_cast<device const float4*>(act_in + long(tk5) * long(p.inter));
            device const float4* a6 = reinterpret_cast<device const float4*>(act_in + long(tk6) * long(p.inter));
            device const float4* a7 = reinterpret_cast<device const float4*>(act_in + long(tk7) * long(p.inter));

            float ra0 = 0.0f, ra1 = 0.0f, ra2 = 0.0f, ra3 = 0.0f, ra4 = 0.0f, ra5 = 0.0f, ra6 = 0.0f, ra7 = 0.0f;
            float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f, rb3 = 0.0f, rb4 = 0.0f, rb5 = 0.0f, rb6 = 0.0f, rb7 = 0.0f;
            for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
                float bsa = kE4M3Lut[s2_a[blk]];
                float bsb = kE4M3Lut[s2_b[blk]];
                uint2 bwa = w2_a[blk];
                uint2 bwb = w2_b[blk];
                float la0 = 0.0f, la1 = 0.0f, la2 = 0.0f, la3 = 0.0f, la4 = 0.0f, la5 = 0.0f, la6 = 0.0f, la7 = 0.0f;
                float lb0 = 0.0f, lb1 = 0.0f, lb2 = 0.0f, lb3 = 0.0f, lb4 = 0.0f, lb5 = 0.0f, lb6 = 0.0f, lb7 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint wa = (h == 0u) ? bwa.x : bwa.y;
                    uint wb = (h == 0u) ? bwb.x : bwb.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint a0b = (wa >> (q * 16u)) & 0xFFu;
                        uint a1b = (wa >> (q * 16u + 8u)) & 0xFFu;
                        uint b0b = (wb >> (q * 16u)) & 0xFFu;
                        uint b1b = (wb >> (q * 16u + 8u)) & 0xFFu;
                        float4 fa = float4(half4(kE2M1PairHalf[a0b], kE2M1PairHalf[a1b]));
                        float4 fb = float4(half4(kE2M1PairHalf[b0b], kE2M1PairHalf[b1b]));
                        uint off = blk * 4u + h * 2u + q;
                        float4 v0 = a0[off]; la0 += dot(fa, v0); lb0 += dot(fb, v0);
                        float4 v1 = a1[off]; la1 += dot(fa, v1); lb1 += dot(fb, v1);
                        float4 v2 = a2[off]; la2 += dot(fa, v2); lb2 += dot(fb, v2);
                        float4 v3 = a3[off]; la3 += dot(fa, v3); lb3 += dot(fb, v3);
                        float4 v4 = a4[off]; la4 += dot(fa, v4); lb4 += dot(fb, v4);
                        if (n > 5u) { float4 v5 = a5[off]; la5 += dot(fa, v5); lb5 += dot(fb, v5); }
                        if (n > 6u) { float4 v6 = a6[off]; la6 += dot(fa, v6); lb6 += dot(fb, v6); }
                        if (n > 7u) { float4 v7 = a7[off]; la7 += dot(fa, v7); lb7 += dot(fb, v7); }
                    }
                }
                ra0 = fma(la0, bsa, ra0); rb0 = fma(lb0, bsb, rb0);
                ra1 = fma(la1, bsa, ra1); rb1 = fma(lb1, bsb, rb1);
                ra2 = fma(la2, bsa, ra2); rb2 = fma(lb2, bsb, rb2);
                ra3 = fma(la3, bsa, ra3); rb3 = fma(lb3, bsb, rb3);
                ra4 = fma(la4, bsa, ra4); rb4 = fma(lb4, bsb, rb4);
                if (n > 5u) { ra5 = fma(la5, bsa, ra5); rb5 = fma(lb5, bsb, rb5); }
                if (n > 6u) { ra6 = fma(la6, bsa, ra6); rb6 = fma(lb6, bsb, rb6); }
                if (n > 7u) { ra7 = fma(la7, bsa, ra7); rb7 = fma(lb7, bsb, rb7); }
            }
            ra0 = simd_sum(ra0) * gscale; rb0 = simd_sum(rb0) * gscale;
            ra1 = simd_sum(ra1) * gscale; rb1 = simd_sum(rb1) * gscale;
            ra2 = simd_sum(ra2) * gscale; rb2 = simd_sum(rb2) * gscale;
            ra3 = simd_sum(ra3) * gscale; rb3 = simd_sum(rb3) * gscale;
            ra4 = simd_sum(ra4) * gscale; rb4 = simd_sum(rb4) * gscale;
            if (n > 5u) { ra5 = simd_sum(ra5) * gscale; rb5 = simd_sum(rb5) * gscale; }
            if (n > 6u) { ra6 = simd_sum(ra6) * gscale; rb6 = simd_sum(rb6) * gscale; }
            if (n > 7u) { ra7 = simd_sum(ra7) * gscale; rb7 = simd_sum(rb7) * gscale; }
            if (lane == 0u) {
                w2_out[long(tk0) * long(p.D) + long(d0)] = bfloat(ra0);
                w2_out[long(tk1) * long(p.D) + long(d0)] = bfloat(ra1);
                w2_out[long(tk2) * long(p.D) + long(d0)] = bfloat(ra2);
                w2_out[long(tk3) * long(p.D) + long(d0)] = bfloat(ra3);
                w2_out[long(tk4) * long(p.D) + long(d0)] = bfloat(ra4);
                if (n > 5u) w2_out[long(tk5) * long(p.D) + long(d0)] = bfloat(ra5);
                if (n > 6u) w2_out[long(tk6) * long(p.D) + long(d0)] = bfloat(ra6);
                if (n > 7u) w2_out[long(tk7) * long(p.D) + long(d0)] = bfloat(ra7);
                if (has_d1) {
                    w2_out[long(tk0) * long(p.D) + long(d0 + 1u)] = bfloat(rb0);
                    w2_out[long(tk1) * long(p.D) + long(d0 + 1u)] = bfloat(rb1);
                    w2_out[long(tk2) * long(p.D) + long(d0 + 1u)] = bfloat(rb2);
                    w2_out[long(tk3) * long(p.D) + long(d0 + 1u)] = bfloat(rb3);
                    w2_out[long(tk4) * long(p.D) + long(d0 + 1u)] = bfloat(rb4);
                    if (n > 5u) w2_out[long(tk5) * long(p.D) + long(d0 + 1u)] = bfloat(rb5);
                    if (n > 6u) w2_out[long(tk6) * long(p.D) + long(d0 + 1u)] = bfloat(rb6);
                    if (n > 7u) w2_out[long(tk7) * long(p.D) + long(d0 + 1u)] = bfloat(rb7);
                }
            }
            idx += n;
            continue;
        }
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        uint tk1 = sorted_tk[idx + 1u];
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float ra0 = 0.0f, ra1 = 0.0f, ra2 = 0.0f, ra3 = 0.0f;
        float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f, rb3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bsa = kE4M3Lut[s2_a[blk]];
            float bsb = kE4M3Lut[s2_b[blk]];
            uint2 bwa = w2_a[blk];
            uint2 bwb = w2_b[blk];
            float la0 = 0.0f, la1 = 0.0f, la2 = 0.0f, la3 = 0.0f;
            float lb0 = 0.0f, lb1 = 0.0f, lb2 = 0.0f, lb3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint wa = (h == 0u) ? bwa.x : bwa.y;
                uint wb = (h == 0u) ? bwb.x : bwb.y;
                for (uint q = 0u; q < 2u; ++q) {
                    uint a0b = (wa >> (q * 16u)) & 0xFFu;
                    uint a1b = (wa >> (q * 16u + 8u)) & 0xFFu;
                    uint b0b = (wb >> (q * 16u)) & 0xFFu;
                    uint b1b = (wb >> (q * 16u + 8u)) & 0xFFu;
                    float4 fa = float4(half4(kE2M1PairHalf[a0b], kE2M1PairHalf[a1b]));
                    float4 fb = float4(half4(kE2M1PairHalf[b0b], kE2M1PairHalf[b1b]));
                    uint off = blk * 4u + h * 2u + q;
                    float4 v0 = a0[off]; la0 += dot(fa, v0); lb0 += dot(fb, v0);
                    float4 v1 = a1[off]; la1 += dot(fa, v1); lb1 += dot(fb, v1);
                    if (n > 2u) { float4 v2 = a2[off]; la2 += dot(fa, v2); lb2 += dot(fb, v2); }
                    if (n > 3u) { float4 v3 = a3[off]; la3 += dot(fa, v3); lb3 += dot(fb, v3); }
                }
            }
            ra0 = fma(la0, bsa, ra0); rb0 = fma(lb0, bsb, rb0);
            ra1 = fma(la1, bsa, ra1); rb1 = fma(lb1, bsb, rb1);
            if (n > 2u) { ra2 = fma(la2, bsa, ra2); rb2 = fma(lb2, bsb, rb2); }
            if (n > 3u) { ra3 = fma(la3, bsa, ra3); rb3 = fma(lb3, bsb, rb3); }
        }
        ra0 = simd_sum(ra0) * gscale; rb0 = simd_sum(rb0) * gscale;
        ra1 = simd_sum(ra1) * gscale; rb1 = simd_sum(rb1) * gscale;
        if (n > 2u) { ra2 = simd_sum(ra2) * gscale; rb2 = simd_sum(rb2) * gscale; }
        if (n > 3u) { ra3 = simd_sum(ra3) * gscale; rb3 = simd_sum(rb3) * gscale; }
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d0)] = bfloat(ra0);
            w2_out[long(tk1) * long(p.D) + long(d0)] = bfloat(ra1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d0)] = bfloat(ra2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d0)] = bfloat(ra3);
            if (has_d1) {
                w2_out[long(tk0) * long(p.D) + long(d0 + 1u)] = bfloat(rb0);
                w2_out[long(tk1) * long(p.D) + long(d0 + 1u)] = bfloat(rb1);
                if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d0 + 1u)] = bfloat(rb2);
                if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d0 + 1u)] = bfloat(rb3);
            }
        }
        idx += n;
    }
}

kernel void moe_nvfp4_w2_dedup_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device const float* w2_amax    [[buffer(5)]],
    device const float* w2_denom   [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    float gscale = w2_amax[expert] / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);
    long row_idx = long(expert) * long(p.D) + long(d);
    device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
    device const uchar* s2r = w2_scale + row_idx * scale_I;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        if (rem == 1u) {
            uint tk0 = sorted_tk[idx];
            device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
            float r0 = 0.0f;
            for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
                float bs = kE4M3Lut[s2r[blk]];
                uint2 bw = w2_2[blk];
                float l0 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint w32 = (h == 0u) ? bw.x : bw.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint b0 = (w32 >> (q * 16u)) & 0xFFu;
                        uint b1 = (w32 >> (q * 16u + 8u)) & 0xFFu;
                        float4 fw = float4(kE2M1Lut[b0 & 0xFu], kE2M1Lut[b0 >> 4], kE2M1Lut[b1 & 0xFu], kE2M1Lut[b1 >> 4]);
                        l0 += dot(fw, a0[blk * 4u + h * 2u + q]);
                    }
                }
                r0 = fma(l0, bs, r0);
            }
            r0 = simd_sum(r0) * gscale;
            if (lane == 0u) w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
            idx += 1u;
            continue;
        }
        if (rem >= 5u) {
            uint n = min(8u, rem);
            uint tk0 = sorted_tk[idx + 0u];
            uint tk1 = sorted_tk[idx + 1u];
            uint tk2 = sorted_tk[idx + 2u];
            uint tk3 = sorted_tk[idx + 3u];
            uint tk4 = sorted_tk[idx + 4u];
            uint tk5 = (n > 5u) ? sorted_tk[idx + 5u] : tk0;
            uint tk6 = (n > 6u) ? sorted_tk[idx + 6u] : tk0;
            uint tk7 = (n > 7u) ? sorted_tk[idx + 7u] : tk0;

            device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
            device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
            device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
            device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));
            device const float4* a4 = reinterpret_cast<device const float4*>(act_in + long(tk4) * long(p.inter));
            device const float4* a5 = reinterpret_cast<device const float4*>(act_in + long(tk5) * long(p.inter));
            device const float4* a6 = reinterpret_cast<device const float4*>(act_in + long(tk6) * long(p.inter));
            device const float4* a7 = reinterpret_cast<device const float4*>(act_in + long(tk7) * long(p.inter));

            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
            for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
                float bs = kE4M3Lut[s2r[blk]];
                uint2 bw = w2_2[blk];
                float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;
                for (uint h = 0u; h < 2u; ++h) {
                    uint w32 = (h == 0u) ? bw.x : bw.y;
                    for (uint q = 0u; q < 2u; ++q) {
                        uint b0 = (w32 >> (q * 16u)) & 0xFFu;
                        uint b1 = (w32 >> (q * 16u + 8u)) & 0xFFu;
                        float4 fw = float4(kE2M1Lut[b0 & 0xFu], kE2M1Lut[b0 >> 4], kE2M1Lut[b1 & 0xFu], kE2M1Lut[b1 >> 4]);
                        uint off = blk * 4u + h * 2u + q;
                        l0 += dot(fw, a0[off]);
                        l1 += dot(fw, a1[off]);
                        l2 += dot(fw, a2[off]);
                        l3 += dot(fw, a3[off]);
                        l4 += dot(fw, a4[off]);
                        if (n > 5u) l5 += dot(fw, a5[off]);
                        if (n > 6u) l6 += dot(fw, a6[off]);
                        if (n > 7u) l7 += dot(fw, a7[off]);
                    }
                }
                r0 = fma(l0, bs, r0);
                r1 = fma(l1, bs, r1);
                r2 = fma(l2, bs, r2);
                r3 = fma(l3, bs, r3);
                r4 = fma(l4, bs, r4);
                if (n > 5u) r5 = fma(l5, bs, r5);
                if (n > 6u) r6 = fma(l6, bs, r6);
                if (n > 7u) r7 = fma(l7, bs, r7);
            }
            r0 = simd_sum(r0) * gscale;
            r1 = simd_sum(r1) * gscale;
            r2 = simd_sum(r2) * gscale;
            r3 = simd_sum(r3) * gscale;
            r4 = simd_sum(r4) * gscale;
            if (n > 5u) r5 = simd_sum(r5) * gscale;
            if (n > 6u) r6 = simd_sum(r6) * gscale;
            if (n > 7u) r7 = simd_sum(r7) * gscale;
            if (lane == 0u) {
                w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
                w2_out[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
                w2_out[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
                w2_out[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
                w2_out[long(tk4) * long(p.D) + long(d)] = bfloat(r4);
                if (n > 5u) w2_out[long(tk5) * long(p.D) + long(d)] = bfloat(r5);
                if (n > 6u) w2_out[long(tk6) * long(p.D) + long(d)] = bfloat(r6);
                if (n > 7u) w2_out[long(tk7) * long(p.D) + long(d)] = bfloat(r7);
            }
            idx += n;
            continue;
        }
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        uint tk1 = sorted_tk[idx + 1u];
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;

        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 bw = w2_2[blk];
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint w32 = (h == 0u) ? bw.x : bw.y;
                for (uint q = 0u; q < 2u; ++q) {
                    uint b0 = (w32 >> (q * 16u)) & 0xFFu;
                    uint b1 = (w32 >> (q * 16u + 8u)) & 0xFFu;
                    float4 fw = float4(kE2M1Lut[b0 & 0xFu], kE2M1Lut[b0 >> 4], kE2M1Lut[b1 & 0xFu], kE2M1Lut[b1 >> 4]);
                    uint off = blk * 4u + h * 2u + q;
                    l0 += dot(fw, a0[off]);
                    l1 += dot(fw, a1[off]);
                    if (n > 2u) l2 += dot(fw, a2[off]);
                    if (n > 3u) l3 += dot(fw, a3[off]);
                }
            }
            r0 = fma(l0, bs, r0);
            r1 = fma(l1, bs, r1);
            if (n > 2u) r2 = fma(l2, bs, r2);
            if (n > 3u) r3 = fma(l3, bs, r3);
        }
        r0 = simd_sum(r0) * gscale;
        r1 = simd_sum(r1) * gscale;
        if (n > 2u) r2 = simd_sum(r2) * gscale;
        if (n > 3u) r3 = simd_sum(r3) * gscale;
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
            w2_out[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
        }
        idx += n;
    }
}

kernel void moe_mxfp8_w13_dedup_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_e4m3   [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device float* act_out          [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uchar4* wg4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + row_g) * long(p.D));
    device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + row_u) * long(p.D));
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
            float bsg = ue8m0_to_f32(sg[blk]);
            float bsu = ue8m0_to_f32(su[blk]);
            float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f;
            float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f;
            for (uint q = 0u; q < 8u; ++q) {
                uint off = blk * 8u + q;
                uchar4 bg = wg4[off];
                uchar4 bu = wu4[off];
                float4 fg = float4(kE4M3Lut[bg.x], kE4M3Lut[bg.y], kE4M3Lut[bg.z], kE4M3Lut[bg.w]);
                float4 fu = float4(kE4M3Lut[bu.x], kE4M3Lut[bu.y], kE4M3Lut[bu.z], kE4M3Lut[bu.w]);
                float4 v0 = float4(x0[off]);
                lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                if (n > 1u) { float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1); }
                if (n > 2u) { float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2); }
                if (n > 3u) { float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3); }
            }
            ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
            if (n > 1u) { ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1); }
            if (n > 2u) { ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2); }
            if (n > 3u) { ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3); }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (n > 1u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (n > 2u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (n > 3u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tks[qi]]));
            }
        }
    }
}

kernel void moe_mxfp8_w2_dedup_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_e4m3    [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device bfloat* w2_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long scale_I = long(p.inter / 32u);
    long row_idx = long(expert) * long(p.D) + long(d);
    device const uchar4* w2_4 = reinterpret_cast<device const uchar4*>(w2_e4m3 + row_idx * long(p.inter));
    device const uchar* s2r = w2_scale + row_idx * scale_I;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bs = ue8m0_to_f32(s2r[blk]);
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            for (uint q = 0u; q < 8u; ++q) {
                uint off = blk * 8u + q;
                uchar4 bw = w2_4[off];
                float4 fw = float4(kE4M3Lut[bw.x], kE4M3Lut[bw.y], kE4M3Lut[bw.z], kE4M3Lut[bw.w]);
                l0 += dot(fw, a0[off]);
                if (n > 1u) l1 += dot(fw, a1[off]);
                if (n > 2u) l2 += dot(fw, a2[off]);
                if (n > 3u) l3 += dot(fw, a3[off]);
            }
            r0 = fma(l0, bs, r0);
            if (n > 1u) r1 = fma(l1, bs, r1);
            if (n > 2u) r2 = fma(l2, bs, r2);
            if (n > 3u) r3 = fma(l3, bs, r3);
        }
        r0 = simd_sum(r0);
        if (n > 1u) r1 = simd_sum(r1);
        if (n > 2u) r2 = simd_sum(r2);
        if (n > 3u) r3 = simd_sum(r3);
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
            if (n > 1u) w2_out[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
        }
    }
}

kernel void moe_mxfp8_w13_dedup_active_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_e4m3   [[buffer(4)]],
    device const uchar* w13_scale  [[buffer(5)]],
    device float* act_out          [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    device const uint* active_exp  [[buffer(8)]],
    device const uint* active_cnt  [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    if (tgid.y >= active_cnt[0]) return;
    uint expert = active_exp[tgid.y];
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long scale_D = long(p.D / 32u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uchar4* wg4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + row_g) * long(p.D));
    device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w13_e4m3 + (exp_base + row_u) * long(p.D));
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        if (rem >= 5u) {
            uint n = min(8u, rem);
            uint tk0 = sorted_tk[idx + 0u];
            uint tk1 = sorted_tk[idx + 1u];
            uint tk2 = sorted_tk[idx + 2u];
            uint tk3 = sorted_tk[idx + 3u];
            uint tk4 = sorted_tk[idx + 4u];
            uint tk5 = (n > 5u) ? sorted_tk[idx + 5u] : tk0;
            uint tk6 = (n > 6u) ? sorted_tk[idx + 6u] : tk0;
            uint tk7 = (n > 7u) ? sorted_tk[idx + 7u] : tk0;
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
            device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
            device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
            device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(tk4 / p.K) * long(p.D));
            device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + long(tk5 / p.K) * long(p.D));
            device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + long(tk6 / p.K) * long(p.D));
            device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + long(tk7 / p.K) * long(p.D));

            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
            for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
                float bsg = ue8m0_to_f32(sg[blk]);
                float bsu = ue8m0_to_f32(su[blk]);
                float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f, lg4 = 0.0f, lg5 = 0.0f, lg6 = 0.0f, lg7 = 0.0f;
                float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f, lu4 = 0.0f, lu5 = 0.0f, lu6 = 0.0f, lu7 = 0.0f;
                for (uint q = 0u; q < 8u; ++q) {
                    uint off = blk * 8u + q;
                    uchar4 bg = wg4[off];
                    uchar4 bu = wu4[off];
                    float4 fg = float4(kE4M3Lut[bg.x], kE4M3Lut[bg.y], kE4M3Lut[bg.z], kE4M3Lut[bg.w]);
                    float4 fu = float4(kE4M3Lut[bu.x], kE4M3Lut[bu.y], kE4M3Lut[bu.z], kE4M3Lut[bu.w]);
                    float4 v0 = float4(x0[off]); lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                    float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1);
                    float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2);
                    float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3);
                    float4 v4 = float4(x4[off]); lg4 += dot(fg, v4); lu4 += dot(fu, v4);
                    if (n > 5u) { float4 v5 = float4(x5[off]); lg5 += dot(fg, v5); lu5 += dot(fu, v5); }
                    if (n > 6u) { float4 v6 = float4(x6[off]); lg6 += dot(fg, v6); lu6 += dot(fu, v6); }
                    if (n > 7u) { float4 v7 = float4(x7[off]); lg7 += dot(fg, v7); lu7 += dot(fu, v7); }
                }
                ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
                ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1);
                ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2);
                ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3);
                ag4 = fma(lg4, bsg, ag4); au4 = fma(lu4, bsu, au4);
                if (n > 5u) { ag5 = fma(lg5, bsg, ag5); au5 = fma(lu5, bsu, au5); }
                if (n > 6u) { ag6 = fma(lg6, bsg, ag6); au6 = fma(lu6, bsu, au6); }
                if (n > 7u) { ag7 = fma(lg7, bsg, ag7); au7 = fma(lu7, bsu, au7); }
            }
            ag0 = simd_sum(ag0); au0 = simd_sum(au0);
            ag1 = simd_sum(ag1); au1 = simd_sum(au1);
            ag2 = simd_sum(ag2); au2 = simd_sum(au2);
            ag3 = simd_sum(ag3); au3 = simd_sum(au3);
            ag4 = simd_sum(ag4); au4 = simd_sum(au4);
            if (n > 5u) { ag5 = simd_sum(ag5); au5 = simd_sum(au5); }
            if (n > 6u) { ag6 = simd_sum(ag6); au6 = simd_sum(au6); }
            if (n > 7u) { ag7 = simd_sum(ag7); au7 = simd_sum(au7); }
            if (lane == 0u) {
                uint tks[8] = {tk0, tk1, tk2, tk3, tk4, tk5, tk6, tk7};
                float gs[8] = {ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7};
                float us[8] = {au0, au1, au2, au3, au4, au5, au6, au7};
                for (uint qi = 0u; qi < n; ++qi) {
                    float sig = 1.0f / (1.0f + exp(-gs[qi]));
                    float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                    act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tks[qi]]));
                }
            }
            idx += n;
            continue;
        }
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_D); blk += 32u) {
            float bsg = ue8m0_to_f32(sg[blk]);
            float bsu = ue8m0_to_f32(su[blk]);
            float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f;
            float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f;
            for (uint q = 0u; q < 8u; ++q) {
                uint off = blk * 8u + q;
                uchar4 bg = wg4[off];
                uchar4 bu = wu4[off];
                float4 fg = float4(kE4M3Lut[bg.x], kE4M3Lut[bg.y], kE4M3Lut[bg.z], kE4M3Lut[bg.w]);
                float4 fu = float4(kE4M3Lut[bu.x], kE4M3Lut[bu.y], kE4M3Lut[bu.z], kE4M3Lut[bu.w]);
                float4 v0 = float4(x0[off]); lg0 += dot(fg, v0); lu0 += dot(fu, v0);
                if (n > 1u) { float4 v1 = float4(x1[off]); lg1 += dot(fg, v1); lu1 += dot(fu, v1); }
                if (n > 2u) { float4 v2 = float4(x2[off]); lg2 += dot(fg, v2); lu2 += dot(fu, v2); }
                if (n > 3u) { float4 v3 = float4(x3[off]); lg3 += dot(fg, v3); lu3 += dot(fu, v3); }
            }
            ag0 = fma(lg0, bsg, ag0); au0 = fma(lu0, bsu, au0);
            if (n > 1u) { ag1 = fma(lg1, bsg, ag1); au1 = fma(lu1, bsu, au1); }
            if (n > 2u) { ag2 = fma(lg2, bsg, ag2); au2 = fma(lu2, bsu, au2); }
            if (n > 3u) { ag3 = fma(lg3, bsg, ag3); au3 = fma(lu3, bsu, au3); }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (n > 1u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (n > 2u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (n > 3u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tks[qi]]));
            }
        }
        idx += n;
    }
}

kernel void moe_mxfp8_w2_dedup_active_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_e4m3    [[buffer(3)]],
    device const uchar* w2_scale   [[buffer(4)]],
    device bfloat* w2_out          [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    device const uint* active_exp  [[buffer(7)]],
    device const uint* active_cnt  [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    if (tgid.y >= active_cnt[0]) return;
    uint expert = active_exp[tgid.y];
    uint d0 = (tgid.x * 4u + sg_id) * 2u;
    if (d0 >= p.D) return;
    bool has_d1 = (d0 + 1u < p.D);
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long scale_I = long(p.inter / 32u);
    long row0 = long(expert) * long(p.D) + long(d0);
    long row1 = has_d1 ? (row0 + 1L) : row0;
    device const uchar4* w2_a = reinterpret_cast<device const uchar4*>(w2_e4m3 + row0 * long(p.inter));
    device const uchar* s2_a = w2_scale + row0 * scale_I;
    device const uchar4* w2_b = reinterpret_cast<device const uchar4*>(w2_e4m3 + row1 * long(p.inter));
    device const uchar* s2_b = w2_scale + row1 * scale_I;

    for (uint idx = s0; idx < s1; ) {
        uint rem = s1 - idx;
        uint n = min(4u, rem);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float ra0 = 0.0f, ra1 = 0.0f, ra2 = 0.0f, ra3 = 0.0f;
        float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f, rb3 = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bsa = ue8m0_to_f32(s2_a[blk]);
            float bsb = ue8m0_to_f32(s2_b[blk]);
            float la0 = 0.0f, la1 = 0.0f, la2 = 0.0f, la3 = 0.0f;
            float lb0 = 0.0f, lb1 = 0.0f, lb2 = 0.0f, lb3 = 0.0f;
            for (uint q = 0u; q < 8u; ++q) {
                uint off = blk * 8u + q;
                uchar4 bwa = w2_a[off];
                uchar4 bwb = w2_b[off];
                float4 fa = float4(kE4M3Lut[bwa.x], kE4M3Lut[bwa.y], kE4M3Lut[bwa.z], kE4M3Lut[bwa.w]);
                float4 fb = float4(kE4M3Lut[bwb.x], kE4M3Lut[bwb.y], kE4M3Lut[bwb.z], kE4M3Lut[bwb.w]);
                float4 v0 = a0[off]; la0 += dot(fa, v0); lb0 += dot(fb, v0);
                if (n > 1u) { float4 v1 = a1[off]; la1 += dot(fa, v1); lb1 += dot(fb, v1); }
                if (n > 2u) { float4 v2 = a2[off]; la2 += dot(fa, v2); lb2 += dot(fb, v2); }
                if (n > 3u) { float4 v3 = a3[off]; la3 += dot(fa, v3); lb3 += dot(fb, v3); }
            }
            ra0 = fma(la0, bsa, ra0); rb0 = fma(lb0, bsb, rb0);
            if (n > 1u) { ra1 = fma(la1, bsa, ra1); rb1 = fma(lb1, bsb, rb1); }
            if (n > 2u) { ra2 = fma(la2, bsa, ra2); rb2 = fma(lb2, bsb, rb2); }
            if (n > 3u) { ra3 = fma(la3, bsa, ra3); rb3 = fma(lb3, bsb, rb3); }
        }
        ra0 = simd_sum(ra0); rb0 = simd_sum(rb0);
        if (n > 1u) { ra1 = simd_sum(ra1); rb1 = simd_sum(rb1); }
        if (n > 2u) { ra2 = simd_sum(ra2); rb2 = simd_sum(rb2); }
        if (n > 3u) { ra3 = simd_sum(ra3); rb3 = simd_sum(rb3); }
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d0)] = bfloat(ra0);
            if (n > 1u) w2_out[long(tk1) * long(p.D) + long(d0)] = bfloat(ra1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d0)] = bfloat(ra2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d0)] = bfloat(ra3);
            if (has_d1) {
                w2_out[long(tk0) * long(p.D) + long(d0 + 1u)] = bfloat(rb0);
                if (n > 1u) w2_out[long(tk1) * long(p.D) + long(d0 + 1u)] = bfloat(rb1);
                if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d0 + 1u)] = bfloat(rb2);
                if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d0 + 1u)] = bfloat(rb3);
            }
        }
        idx += n;
    }
}

kernel void moe_q2_w13_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const float* topk_wts   [[buffer(2)]],
    device const uchar* w13_u8     [[buffer(3)]],
    device const half* w13_scale   [[buffer(4)]],
    device const half* w13_min     [[buffer(5)]],
    device float* act_out          [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint tk = tgid.y;
    uint t = tk / p.K;
    int expert = topk_ids[tk];
    if (expert < 0) return;
    float gamma = topk_wts[tk];

    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;

    long q_D = long(p.D / 4u);
    long g_D = long(p.D / 64u);
    uint n_hg = p.D / 32u;
    long exp_base = long(expert) * long(2u * p.inter);
    long row_g = exp_base + long(2u * j);
    long row_u = row_g + 1L;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w13_u8 + row_g * q_D);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w13_u8 + row_u * q_D);
    device const half* sg = w13_scale + row_g * g_D;
    device const half* mg = w13_min + row_g * g_D;
    device const half* su = w13_scale + row_u * g_D;
    device const half* mu = w13_min + row_u * g_D;
    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint hg = lane; hg < n_hg; hg += 32u) {
        uint grp = hg >> 1;
        float scg = float(sg[grp]), mng = float(mg[grp]);
        float scu = float(su[grp]), mnu = float(mu[grp]);
        uint2 bg = wg2[hg];
        uint2 bu = wu2[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        for (uint h = 0u; h < 2u; ++h) {
            uint pg = (h == 0u) ? bg.x : bg.y;
            uint pu = (h == 0u) ? bu.x : bu.y;
            for (uint q = 0u; q < 4u; ++q) {
                float4 xv = float4(xr4[hg * 8u + h * 4u + q]);
                uint bgb = (pg >> (q * 8u)) & 0xFFu;
                uint bub = (pu >> (q * 8u)) & 0xFFu;
                float4 fg = float4(float(bgb & 3u), float((bgb >> 2) & 3u), float((bgb >> 4) & 3u), float((bgb >> 6) & 3u));
                float4 fu = float4(float(bub & 3u), float((bub >> 2) & 3u), float((bub >> 4) & 3u), float((bub >> 6) & 3u));
                qg_x += dot(fg, xv);
                qu_x += dot(fu, xv);
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fma(qg_x, scg, fma(sx, mng, acc_g));
        acc_u = fma(qu_x, scu, fma(sx, mnu, acc_u));
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-acc_g));
        float gc = safe_tanh(acc_g / p.gate_cap) * p.gate_cap;
        float uc = safe_tanh(acc_u / p.up_cap) * p.up_cap;
        act_out[long(tk) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * gamma));
    }
}

kernel void moe_q2_w2_kernel(
    device const float* act_in     [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const uchar* w2_u8      [[buffer(2)]],
    device const half* w2_scale    [[buffer(3)]],
    device const half* w2_min      [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant MoeParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;

    long q_I = long(p.inter / 4u);
    long g_I = long(p.inter / 64u);
    uint n_hg = p.inter / 32u;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int expert = topk_ids[tk];
        if (expert < 0) continue;
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * q_I);
        device const half* s2r = w2_scale + row_idx * g_I;
        device const half* m2r = w2_min + row_idx * g_I;
        device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(tk) * long(p.inter));

        float acc = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float sc = float(s2r[grp]), mn = float(m2r[grp]);
            uint2 bw = w2_2[hg];
            float qa = 0.0f, sa = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pw = (h == 0u) ? bw.x : bw.y;
                for (uint q = 0u; q < 4u; ++q) {
                    float4 av = ar4[hg * 8u + h * 4u + q];
                    uint b = (pw >> (q * 8u)) & 0xFFu;
                    float4 fw = float4(float(b & 3u), float((b >> 2) & 3u), float((b >> 4) & 3u), float((b >> 6) & 3u));
                    qa += dot(fw, av);
                    sa += (av.x + av.y + av.z + av.w);
                }
            }
            acc = fma(qa, sc, fma(sa, mn, acc));
        }
        acc = simd_sum(acc);
        if (lane == 0u) total += acc;
    }
    if (lane == 0u) out[long(t) * long(p.D) + long(d)] = bfloat(total);
}

kernel void moe_q2_w13_dedup_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_u8     [[buffer(4)]],
    device const half* w13_scale   [[buffer(5)]],
    device const half* w13_min     [[buffer(6)]],
    device float* act_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long q_D = long(p.D / 4u);
    long g_D = long(p.D / 64u);
    uint n_hg = p.D / 32u;
    long exp_base = long(expert) * long(2u * p.inter);
    long row_g = exp_base + long(2u * j);
    long row_u = row_g + 1L;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w13_u8 + row_g * q_D);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w13_u8 + row_u * q_D);
    device const half* sg = w13_scale + row_g * g_D;
    device const half* mg = w13_min + row_g * g_D;
    device const half* su = w13_scale + row_u * g_D;
    device const half* mu = w13_min + row_u * g_D;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float scg = float(sg[grp]), mng = float(mg[grp]);
            float scu = float(su[grp]), mnu = float(mu[grp]);
            uint2 bg = wg2[hg];
            uint2 bu = wu2[hg];
            float qg0 = 0.0f, qg1 = 0.0f, qg2 = 0.0f, qg3 = 0.0f;
            float qu0 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, qu3 = 0.0f;
            float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pg = (h == 0u) ? bg.x : bg.y;
                uint pu = (h == 0u) ? bu.x : bu.y;
                for (uint q = 0u; q < 4u; ++q) {
                    uint off = hg * 8u + h * 4u + q;
                    uint bgb = (pg >> (q * 8u)) & 0xFFu;
                    uint bub = (pu >> (q * 8u)) & 0xFFu;
                    float4 fg = float4(float(bgb & 3u), float((bgb >> 2) & 3u), float((bgb >> 4) & 3u), float((bgb >> 6) & 3u));
                    float4 fu = float4(float(bub & 3u), float((bub >> 2) & 3u), float((bub >> 4) & 3u), float((bub >> 6) & 3u));
                    float4 v0 = float4(x0[off]);
                    qg0 += dot(fg, v0); qu0 += dot(fu, v0); sx0 += (v0.x + v0.y + v0.z + v0.w);
                    if (n > 1u) { float4 v1 = float4(x1[off]); qg1 += dot(fg, v1); qu1 += dot(fu, v1); sx1 += (v1.x + v1.y + v1.z + v1.w); }
                    if (n > 2u) { float4 v2 = float4(x2[off]); qg2 += dot(fg, v2); qu2 += dot(fu, v2); sx2 += (v2.x + v2.y + v2.z + v2.w); }
                    if (n > 3u) { float4 v3 = float4(x3[off]); qg3 += dot(fg, v3); qu3 += dot(fu, v3); sx3 += (v3.x + v3.y + v3.z + v3.w); }
                }
            }
            ag0 = fma(qg0, scg, fma(sx0, mng, ag0)); au0 = fma(qu0, scu, fma(sx0, mnu, au0));
            if (n > 1u) { ag1 = fma(qg1, scg, fma(sx1, mng, ag1)); au1 = fma(qu1, scu, fma(sx1, mnu, au1)); }
            if (n > 2u) { ag2 = fma(qg2, scg, fma(sx2, mng, ag2)); au2 = fma(qu2, scu, fma(sx2, mnu, au2)); }
            if (n > 3u) { ag3 = fma(qg3, scg, fma(sx3, mng, ag3)); au3 = fma(qu3, scu, fma(sx3, mnu, au3)); }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (n > 1u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (n > 2u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (n > 3u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tks[qi]]));
            }
        }
    }
}

kernel void moe_q2_w2_dedup_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_u8      [[buffer(3)]],
    device const half* w2_scale    [[buffer(4)]],
    device const half* w2_min      [[buffer(5)]],
    device bfloat* w2_out          [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long q_I = long(p.inter / 4u);
    long g_I = long(p.inter / 64u);
    uint n_hg = p.inter / 32u;
    long row_idx = long(expert) * long(p.D) + long(d);
    device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * q_I);
    device const half* s2r = w2_scale + row_idx * g_I;
    device const half* m2r = w2_min + row_idx * g_I;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float sc = float(s2r[grp]), mn = float(m2r[grp]);
            uint2 bw = w2_2[hg];
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float s0v = 0.0f, s1v = 0.0f, s2v = 0.0f, s3v = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pw = (h == 0u) ? bw.x : bw.y;
                for (uint q = 0u; q < 4u; ++q) {
                    uint off = hg * 8u + h * 4u + q;
                    uint b = (pw >> (q * 8u)) & 0xFFu;
                    float4 fw = float4(float(b & 3u), float((b >> 2) & 3u), float((b >> 4) & 3u), float((b >> 6) & 3u));
                    float4 v0 = a0[off]; q0 += dot(fw, v0); s0v += (v0.x + v0.y + v0.z + v0.w);
                    if (n > 1u) { float4 v1 = a1[off]; q1 += dot(fw, v1); s1v += (v1.x + v1.y + v1.z + v1.w); }
                    if (n > 2u) { float4 v2 = a2[off]; q2 += dot(fw, v2); s2v += (v2.x + v2.y + v2.z + v2.w); }
                    if (n > 3u) { float4 v3 = a3[off]; q3 += dot(fw, v3); s3v += (v3.x + v3.y + v3.z + v3.w); }
                }
            }
            r0 = fma(q0, sc, fma(s0v, mn, r0));
            if (n > 1u) r1 = fma(q1, sc, fma(s1v, mn, r1));
            if (n > 2u) r2 = fma(q2, sc, fma(s2v, mn, r2));
            if (n > 3u) r3 = fma(q3, sc, fma(s3v, mn, r3));
        }
        r0 = simd_sum(r0);
        if (n > 1u) r1 = simd_sum(r1);
        if (n > 2u) r2 = simd_sum(r2);
        if (n > 3u) r3 = simd_sum(r3);
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
            if (n > 1u) w2_out[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
        }
    }
}

kernel void moe_q3_w13_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const float* topk_wts   [[buffer(2)]],
    device const uchar* w13_lo     [[buffer(3)]],
    device const uchar* w13_hi     [[buffer(4)]],
    device const half* w13_scale   [[buffer(5)]],
    device const half* w13_min     [[buffer(6)]],
    device float* act_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint tk = tgid.y;
    uint t = tk / p.K;
    int expert = topk_ids[tk];
    if (expert < 0) return;
    float gamma = topk_wts[tk];

    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;

    long lo_D = long(p.D / 4u);
    long hi_D = long(p.D / 8u);
    long g_D = long(p.D / 64u);
    uint n_hg = p.D / 32u;
    long exp_base = long(expert) * long(2u * p.inter);
    long row_g = exp_base + long(2u * j);
    long row_u = row_g + 1L;

    device const uint2* wg_lo = reinterpret_cast<device const uint2*>(w13_lo + row_g * lo_D);
    device const uint2* wu_lo = reinterpret_cast<device const uint2*>(w13_lo + row_u * lo_D);
    device const uint* wg_hi = reinterpret_cast<device const uint*>(w13_hi + row_g * hi_D);
    device const uint* wu_hi = reinterpret_cast<device const uint*>(w13_hi + row_u * hi_D);
    device const half* sg = w13_scale + row_g * g_D;
    device const half* mg = w13_min + row_g * g_D;
    device const half* su = w13_scale + row_u * g_D;
    device const half* mu = w13_min + row_u * g_D;
    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint hg = lane; hg < n_hg; hg += 32u) {
        uint grp = hg >> 1;
        float scg = float(sg[grp]), mng = float(mg[grp]);
        float scu = float(su[grp]), mnu = float(mu[grp]);
        uint2 bg = wg_lo[hg];
        uint2 bu = wu_lo[hg];
        uint hg_bits = wg_hi[hg];
        uint hu_bits = wu_hi[hg];
        float qg_x = 0.0f, qu_x = 0.0f, sx = 0.0f;
        for (uint h = 0u; h < 2u; ++h) {
            uint pg = (h == 0u) ? bg.x : bg.y;
            uint pu = (h == 0u) ? bu.x : bu.y;
            for (uint q = 0u; q < 4u; ++q) {
                float4 xv = float4(xr4[hg * 8u + h * 4u + q]);
                uint bgb = (pg >> (q * 8u)) & 0xFFu;
                uint bub = (pu >> (q * 8u)) & 0xFFu;
                uint hgb = (hg_bits >> (h * 16u + q * 4u)) & 0xFu;
                uint hub = (hu_bits >> (h * 16u + q * 4u)) & 0xFu;
                float4 fg = float4(
                    float((bgb & 3u) | ((hgb & 1u) << 2)),
                    float(((bgb >> 2) & 3u) | ((hgb & 2u) << 1)),
                    float(((bgb >> 4) & 3u) | (hgb & 4u)),
                    float(((bgb >> 6) & 3u) | ((hgb & 8u) >> 1)));
                float4 fu = float4(
                    float((bub & 3u) | ((hub & 1u) << 2)),
                    float(((bub >> 2) & 3u) | ((hub & 2u) << 1)),
                    float(((bub >> 4) & 3u) | (hub & 4u)),
                    float(((bub >> 6) & 3u) | ((hub & 8u) >> 1)));
                qg_x += dot(fg, xv);
                qu_x += dot(fu, xv);
                sx += (xv.x + xv.y + xv.z + xv.w);
            }
        }
        acc_g = fma(qg_x, scg, fma(sx, mng, acc_g));
        acc_u = fma(qu_x, scu, fma(sx, mnu, acc_u));
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        float sig = 1.0f / (1.0f + exp(-acc_g));
        float gc = safe_tanh(acc_g / p.gate_cap) * p.gate_cap;
        float uc = safe_tanh(acc_u / p.up_cap) * p.up_cap;
        act_out[long(tk) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * gamma));
    }
}

kernel void moe_q3_w2_kernel(
    device const float* act_in     [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const uchar* w2_lo      [[buffer(2)]],
    device const uchar* w2_hi      [[buffer(3)]],
    device const half* w2_scale    [[buffer(4)]],
    device const half* w2_min      [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;

    long lo_I = long(p.inter / 4u);
    long hi_I = long(p.inter / 8u);
    long g_I = long(p.inter / 64u);
    uint n_hg = p.inter / 32u;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int expert = topk_ids[tk];
        if (expert < 0) continue;
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uint2* w2_l = reinterpret_cast<device const uint2*>(w2_lo + row_idx * lo_I);
        device const uint* w2_h = reinterpret_cast<device const uint*>(w2_hi + row_idx * hi_I);
        device const half* s2r = w2_scale + row_idx * g_I;
        device const half* m2r = w2_min + row_idx * g_I;
        device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(tk) * long(p.inter));

        float acc = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float sc = float(s2r[grp]), mn = float(m2r[grp]);
            uint2 bw = w2_l[hg];
            uint hw = w2_h[hg];
            float qa = 0.0f, sa = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pw = (h == 0u) ? bw.x : bw.y;
                for (uint q = 0u; q < 4u; ++q) {
                    float4 av = ar4[hg * 8u + h * 4u + q];
                    uint b = (pw >> (q * 8u)) & 0xFFu;
                    uint hb = (hw >> (h * 16u + q * 4u)) & 0xFu;
                    float4 fw = float4(
                        float((b & 3u) | ((hb & 1u) << 2)),
                        float(((b >> 2) & 3u) | ((hb & 2u) << 1)),
                        float(((b >> 4) & 3u) | (hb & 4u)),
                        float(((b >> 6) & 3u) | ((hb & 8u) >> 1)));
                    qa += dot(fw, av);
                    sa += (av.x + av.y + av.z + av.w);
                }
            }
            acc = fma(qa, sc, fma(sa, mn, acc));
        }
        acc = simd_sum(acc);
        if (lane == 0u) total += acc;
    }
    if (lane == 0u) out[long(t) * long(p.D) + long(d)] = bfloat(total);
}

kernel void moe_q3_w13_dedup_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_lo     [[buffer(4)]],
    device const uchar* w13_hi     [[buffer(5)]],
    device const half* w13_scale   [[buffer(6)]],
    device const half* w13_min     [[buffer(7)]],
    device float* act_out          [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j = tgid.x * 4u + sg_id;
    if (j >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long lo_D = long(p.D / 4u);
    long hi_D = long(p.D / 8u);
    long g_D = long(p.D / 64u);
    uint n_hg = p.D / 32u;
    long exp_base = long(expert) * long(2u * p.inter);
    long row_g = exp_base + long(2u * j);
    long row_u = row_g + 1L;

    device const uint2* wg_lo = reinterpret_cast<device const uint2*>(w13_lo + row_g * lo_D);
    device const uint2* wu_lo = reinterpret_cast<device const uint2*>(w13_lo + row_u * lo_D);
    device const uint* wg_hi = reinterpret_cast<device const uint*>(w13_hi + row_g * hi_D);
    device const uint* wu_hi = reinterpret_cast<device const uint*>(w13_hi + row_u * hi_D);
    device const half* sg = w13_scale + row_g * g_D;
    device const half* mg = w13_min + row_g * g_D;
    device const half* su = w13_scale + row_u * g_D;
    device const half* mu = w13_min + row_u * g_D;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float scg = float(sg[grp]), mng = float(mg[grp]);
            float scu = float(su[grp]), mnu = float(mu[grp]);
            uint2 bg = wg_lo[hg];
            uint2 bu = wu_lo[hg];
            uint hg_bits = wg_hi[hg];
            uint hu_bits = wu_hi[hg];
            float qg0 = 0.0f, qg1 = 0.0f, qg2 = 0.0f, qg3 = 0.0f;
            float qu0 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, qu3 = 0.0f;
            float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pg = (h == 0u) ? bg.x : bg.y;
                uint pu = (h == 0u) ? bu.x : bu.y;
                for (uint q = 0u; q < 4u; ++q) {
                    uint off = hg * 8u + h * 4u + q;
                    uint bgb = (pg >> (q * 8u)) & 0xFFu;
                    uint bub = (pu >> (q * 8u)) & 0xFFu;
                    uint hgb = (hg_bits >> (h * 16u + q * 4u)) & 0xFu;
                    uint hub = (hu_bits >> (h * 16u + q * 4u)) & 0xFu;
                    float4 fg = float4(
                        float((bgb & 3u) | ((hgb & 1u) << 2)),
                        float(((bgb >> 2) & 3u) | ((hgb & 2u) << 1)),
                        float(((bgb >> 4) & 3u) | (hgb & 4u)),
                        float(((bgb >> 6) & 3u) | ((hgb & 8u) >> 1)));
                    float4 fu = float4(
                        float((bub & 3u) | ((hub & 1u) << 2)),
                        float(((bub >> 2) & 3u) | ((hub & 2u) << 1)),
                        float(((bub >> 4) & 3u) | (hub & 4u)),
                        float(((bub >> 6) & 3u) | ((hub & 8u) >> 1)));
                    float4 v0 = float4(x0[off]);
                    qg0 += dot(fg, v0); qu0 += dot(fu, v0); sx0 += (v0.x + v0.y + v0.z + v0.w);
                    if (n > 1u) { float4 v1 = float4(x1[off]); qg1 += dot(fg, v1); qu1 += dot(fu, v1); sx1 += (v1.x + v1.y + v1.z + v1.w); }
                    if (n > 2u) { float4 v2 = float4(x2[off]); qg2 += dot(fg, v2); qu2 += dot(fu, v2); sx2 += (v2.x + v2.y + v2.z + v2.w); }
                    if (n > 3u) { float4 v3 = float4(x3[off]); qg3 += dot(fg, v3); qu3 += dot(fu, v3); sx3 += (v3.x + v3.y + v3.z + v3.w); }
                }
            }
            ag0 = fma(qg0, scg, fma(sx0, mng, ag0)); au0 = fma(qu0, scu, fma(sx0, mnu, au0));
            if (n > 1u) { ag1 = fma(qg1, scg, fma(sx1, mng, ag1)); au1 = fma(qu1, scu, fma(sx1, mnu, au1)); }
            if (n > 2u) { ag2 = fma(qg2, scg, fma(sx2, mng, ag2)); au2 = fma(qu2, scu, fma(sx2, mnu, au2)); }
            if (n > 3u) { ag3 = fma(qg3, scg, fma(sx3, mng, ag3)); au3 = fma(qu3, scu, fma(sx3, mnu, au3)); }
        }
        ag0 = simd_sum(ag0); au0 = simd_sum(au0);
        if (n > 1u) { ag1 = simd_sum(ag1); au1 = simd_sum(au1); }
        if (n > 2u) { ag2 = simd_sum(ag2); au2 = simd_sum(au2); }
        if (n > 3u) { ag3 = simd_sum(ag3); au3 = simd_sum(au3); }
        if (lane == 0u) {
            uint tks[4] = {tk0, tk1, tk2, tk3};
            float gs[4] = {ag0, ag1, ag2, ag3};
            float us[4] = {au0, au1, au2, au3};
            for (uint qi = 0u; qi < n; ++qi) {
                float sig = 1.0f / (1.0f + exp(-gs[qi]));
                float gc = safe_tanh(gs[qi] / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(us[qi] / p.up_cap) * p.up_cap;
                act_out[long(tks[qi]) * long(p.inter) + long(j)] = float(bfloat((gc * sig * uc) * topk_wts[tks[qi]]));
            }
        }
    }
}

kernel void moe_q3_w2_dedup_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_lo      [[buffer(3)]],
    device const uchar* w2_hi      [[buffer(4)]],
    device const half* w2_scale    [[buffer(5)]],
    device const half* w2_min      [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d = tgid.x * 4u + sg_id;
    if (d >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long lo_I = long(p.inter / 4u);
    long hi_I = long(p.inter / 8u);
    long g_I = long(p.inter / 64u);
    uint n_hg = p.inter / 32u;
    long row_idx = long(expert) * long(p.D) + long(d);
    device const uint2* w2_l = reinterpret_cast<device const uint2*>(w2_lo + row_idx * lo_I);
    device const uint* w2_h = reinterpret_cast<device const uint*>(w2_hi + row_idx * hi_I);
    device const half* s2r = w2_scale + row_idx * g_I;
    device const half* m2r = w2_min + row_idx * g_I;

    for (uint idx = s0; idx < s1; idx += 4u) {
        uint n = min(4u, s1 - idx);
        uint tk0 = sorted_tk[idx];
        uint tk1 = (n > 1u) ? sorted_tk[idx + 1u] : tk0;
        uint tk2 = (n > 2u) ? sorted_tk[idx + 2u] : tk0;
        uint tk3 = (n > 3u) ? sorted_tk[idx + 3u] : tk0;
        device const float4* a0 = reinterpret_cast<device const float4*>(act_in + long(tk0) * long(p.inter));
        device const float4* a1 = reinterpret_cast<device const float4*>(act_in + long(tk1) * long(p.inter));
        device const float4* a2 = reinterpret_cast<device const float4*>(act_in + long(tk2) * long(p.inter));
        device const float4* a3 = reinterpret_cast<device const float4*>(act_in + long(tk3) * long(p.inter));

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint hg = lane; hg < n_hg; hg += 32u) {
            uint grp = hg >> 1;
            float sc = float(s2r[grp]), mn = float(m2r[grp]);
            uint2 bw = w2_l[hg];
            uint hw = w2_h[hg];
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float s0v = 0.0f, s1v = 0.0f, s2v = 0.0f, s3v = 0.0f;
            for (uint h = 0u; h < 2u; ++h) {
                uint pw = (h == 0u) ? bw.x : bw.y;
                for (uint q = 0u; q < 4u; ++q) {
                    uint off = hg * 8u + h * 4u + q;
                    uint b = (pw >> (q * 8u)) & 0xFFu;
                    uint hb = (hw >> (h * 16u + q * 4u)) & 0xFu;
                    float4 fw = float4(
                        float((b & 3u) | ((hb & 1u) << 2)),
                        float(((b >> 2) & 3u) | ((hb & 2u) << 1)),
                        float(((b >> 4) & 3u) | (hb & 4u)),
                        float(((b >> 6) & 3u) | ((hb & 8u) >> 1)));
                    float4 v0 = a0[off]; q0 += dot(fw, v0); s0v += (v0.x + v0.y + v0.z + v0.w);
                    if (n > 1u) { float4 v1 = a1[off]; q1 += dot(fw, v1); s1v += (v1.x + v1.y + v1.z + v1.w); }
                    if (n > 2u) { float4 v2 = a2[off]; q2 += dot(fw, v2); s2v += (v2.x + v2.y + v2.z + v2.w); }
                    if (n > 3u) { float4 v3 = a3[off]; q3 += dot(fw, v3); s3v += (v3.x + v3.y + v3.z + v3.w); }
                }
            }
            r0 = fma(q0, sc, fma(s0v, mn, r0));
            if (n > 1u) r1 = fma(q1, sc, fma(s1v, mn, r1));
            if (n > 2u) r2 = fma(q2, sc, fma(s2v, mn, r2));
            if (n > 3u) r3 = fma(q3, sc, fma(s3v, mn, r3));
        }
        r0 = simd_sum(r0);
        if (n > 1u) r1 = simd_sum(r1);
        if (n > 2u) r2 = simd_sum(r2);
        if (n > 3u) r3 = simd_sum(r3);
        if (lane == 0u) {
            w2_out[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
            if (n > 1u) w2_out[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
            if (n > 2u) w2_out[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
            if (n > 3u) w2_out[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
        }
    }
}

kernel void moe_q3_w13_grouped_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const float* topk_wts   [[buffer(1)]],
    device const uint* offsets     [[buffer(2)]],
    device const uint* sorted_tk   [[buffer(3)]],
    device const uchar* w13_lo     [[buffer(4)]],
    device const uchar* w13_hi     [[buffer(5)]],
    device const half* w13_scale   [[buffer(6)]],
    device const half* w13_min     [[buffer(7)]],
    device float* act_out          [[buffer(8)]],
    constant MoeParams& p          [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long lo_D = long(p.D / 4u);
    long hi_D = long(p.D / 8u);
    long g_D = long(p.D / 64u);
    long exp_base = long(expert) * long(2u * p.inter) + long(2u * j0);
    uint n_rows = min(64u, 2u * (p.inter - j0));

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.D) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak)[0] = half4(v);
                } else {
                    reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak)[0] = half4(0.0h);
                }
            }
            uint grp = k0 >> 6;
            long row = exp_base + long(wr);
            uint dst_w = wr * 64u + wb * 32u;
            uint k_pos = k0 + wb * 32u;
            if (wr < n_rows && k_pos < p.D) {
                half sc = w13_scale[row * g_D + long(grp)];
                half mn = w13_min[row * g_D + long(grp)];
                half4 vsc = half4(sc), vmn = half4(mn);
                uint hg = k_pos >> 5;
                uint2 lo2 = reinterpret_cast<device const uint2*>(w13_lo + row * lo_D)[hg];
                uint hi32 = reinterpret_cast<device const uint*>(w13_hi + row * hi_D)[hg];
                uint lo = lo2.x;
                uint hi = hi32 & 0xFFFFu;
                half4 q0 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q1 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                uint lob = lo >> 16;
                uint hib = hi >> 8;
                half4 q2 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q3 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = fma(q0, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = fma(q1, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = fma(q2, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = fma(q3, vsc, vmn);
                lo = lo2.y;
                hi = hi32 >> 16;
                half4 q4 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q5 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                lob = lo >> 16;
                hib = hi >> 8;
                half4 q6 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q7 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[4] = fma(q4, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[5] = fma(q5, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[6] = fma(q6, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[7] = fma(q7, vsc, vmn);
            } else {
                for (uint q = 0u; q < 8u; ++q) reinterpret_cast<threadgroup half4*>(smW + dst_w)[q] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
        auto tOut = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(smOut, extents<int32_t, 64, 32>());
        cT.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint o = tid; o < 1024u; o += 128u) {
            uint m = o >> 5;
            uint jl = o & 31u;
            if (m < n && (j0 + jl) < p.inter) {
                uint tk = smTk[m];
                float g = smOut[m * 64u + 2u * jl];
                float u = smOut[m * 64u + 2u * jl + 1u];
                float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                float y = (gc * sig * uc) * topk_wts[tk];
                act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup half smA[32 * 40];
    threadgroup half smW[64 * 40];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];
    threadgroup uint smTok[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            uint tk = (tid < n) ? sorted_tk[idx + tid] : 0u;
            smTk[tid] = tk;
            smTok[tid] = tk / p.K;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.D; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n && (k0 + ak) < p.D) {
                    bfloat4 v = reinterpret_cast<device const bfloat4*>(x + long(smTok[am]) * long(p.D) + long(k0 + ak))[0];
                    reinterpret_cast<threadgroup half4*>(smA + am * 40u + ak)[0] = half4(v);
                } else {
                    reinterpret_cast<threadgroup half4*>(smA + am * 40u + ak)[0] = half4(0.0h);
                }
            }

            uint dst_w = wr * 40u + wb * 16u;
            uint k_pos = k0 + wb * 16u;
            if (wr < n_rows && k_pos < p.D) {
                long row = exp_base + long(wr);
                uint grp = k0 >> 6;
                uint blk = k_pos >> 4;
                half sc = w13_scale[row * g_D + long(grp)];
                half mn = w13_min[row * g_D + long(grp)];
                half4 vsc = half4(sc), vmn = half4(mn);
                uint lo = reinterpret_cast<device const uint*>(w13_lo + row * lo_D)[blk];
                uint hi = uint(reinterpret_cast<device const ushort*>(w13_hi + row * hi_D)[blk]);
                half4 q0 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q1 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                uint lob = lo >> 16;
                uint hib = hi >> 8;
                half4 q2 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q3 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = fma(q0, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = fma(q1, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = fma(q2, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = fma(q3, vsc, vmn);
            } else {
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 40u + kk, 40u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 40u + kk, 40u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 40u + kk, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint m_loc = lane >> 2;
        uint pair = lane & 3u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m = sg_r + i * 8u + m_loc;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint jl = (sg_c + j * 8u) / 2u + pair;
                if (m < n && (j0 + jl) < p.inter) {
                    uint tk = smTk[m];
                    float g = sgOut[m_loc * 8u + pair * 2u];
                    float u = sgOut[m_loc * 8u + pair * 2u + 1u];
                    float sig = 1.0f / (1.0f + fast::exp(clamp(-g, -80.0f, 80.0f)));
                    float gc = safe_tanh(g / p.gate_cap) * p.gate_cap;
                    float uc = safe_tanh(u / p.up_cap) * p.up_cap;
                    float y = (gc * sig * uc) * topk_wts[tk];
                    act_out[long(tk) * long(p.inter) + long(j0 + jl)] = float(bfloat(y));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

kernel void moe_q3_w2_grouped_kernel(
    device const float* act_in     [[buffer(0)]],
    device const uint* offsets     [[buffer(1)]],
    device const uint* sorted_tk   [[buffer(2)]],
    device const uchar* w2_lo      [[buffer(3)]],
    device const uchar* w2_hi      [[buffer(4)]],
    device const half* w2_scale    [[buffer(5)]],
    device const half* w2_min      [[buffer(6)]],
    device bfloat* w2_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint expert = tgid.y;
    uint d0 = tgid.x * 64u;
    if (d0 >= p.D) return;
    uint s0 = offsets[expert];
    uint s1 = offsets[expert + 1u];
    if (s0 >= s1) return;

    long lo_I = long(p.inter / 4u);
    long hi_I = long(p.inter / 8u);
    long g_I = long(p.inter / 64u);
    long exp_base = long(expert) * long(p.D) + long(d0);
    uint n_rows = min(64u, p.D - d0);

#if __METAL_VERSION__ >= 400
    threadgroup half smA[32 * 64];
    threadgroup half smW[64 * 64];
    threadgroup uint smTk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(smA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 4;
                uint ak = (a_idx & 15u) * 4u;
                if (am < n && (k0 + ak) < p.inter) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak)[0] = half4(v);
                } else {
                    reinterpret_cast<threadgroup half4*>(smA + am * 64u + ak)[0] = half4(0.0h);
                }
            }
            uint grp = k0 >> 6;
            long row = exp_base + long(wr);
            uint dst_w = wr * 64u + wb * 32u;
            uint k_pos = k0 + wb * 32u;
            if (wr < n_rows && k_pos < p.inter) {
                half sc = w2_scale[row * g_I + long(grp)];
                half mn = w2_min[row * g_I + long(grp)];
                half4 vsc = half4(sc), vmn = half4(mn);
                uint hg = k_pos >> 5;
                uint2 lo2 = reinterpret_cast<device const uint2*>(w2_lo + row * lo_I)[hg];
                uint hi32 = reinterpret_cast<device const uint*>(w2_hi + row * hi_I)[hg];
                uint lo = lo2.x;
                uint hi = hi32 & 0xFFFFu;
                half4 q0 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q1 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                uint lob = lo >> 16;
                uint hib = hi >> 8;
                half4 q2 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q3 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = fma(q0, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = fma(q1, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = fma(q2, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = fma(q3, vsc, vmn);
                lo = lo2.y;
                hi = hi32 >> 16;
                half4 q4 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q5 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                lob = lo >> 16;
                hib = hi >> 8;
                half4 q6 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q7 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[4] = fma(q4, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[5] = fma(q5, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[6] = fma(q6, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[7] = fma(q7, vsc, vmn);
            } else {
                for (uint q = 0u; q < 8u; ++q) reinterpret_cast<threadgroup half4*>(smW + dst_w)[q] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* smOut = reinterpret_cast<threadgroup float*>(smW);
        auto tOut = tensor<threadgroup float, extents<int32_t, 64, 32>, tensor_inline>(smOut, extents<int32_t, 64, 32>());
        cT.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 4u; ++pass) {
            uint o_idx = pass * 128u + tid;
            uint m = o_idx >> 4;
            uint dl = (o_idx & 15u) * 4u;
            if (m < n && (d0 + dl + 3u) < p.D) {
                float4 v = reinterpret_cast<threadgroup float4*>(smOut + m * 64u + dl)[0];
                reinterpret_cast<device bfloat4*>(w2_out + long(smTk[m]) * long(p.D) + long(d0 + dl))[0] = bfloat4(v);
            } else if (m < n) {
                for (uint c = 0u; c < 4u; ++c) {
                    if (d0 + dl + c < p.D) {
                        w2_out[long(smTk[m]) * long(p.D) + long(d0 + dl + c)] = bfloat(smOut[m * 64u + dl + c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    threadgroup half smA[32 * 40];
    threadgroup half smW[64 * 40];
    threadgroup float smOut[4 * 64];
    threadgroup uint smTk[32];

    uint sg_r = (sg_id >> 1) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    uint wr = tid >> 1;
    uint wb = tid & 1u;

    for (uint idx = s0; idx < s1; idx += 32u) {
        uint n = min(32u, s1 - idx);
        if (tid < 32u) {
            smTk[tid] = (tid < n) ? sorted_tk[idx + tid] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.inter; k0 += 32u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint a_idx = pass * 128u + tid;
                uint am = a_idx >> 3;
                uint ak = (a_idx & 7u) * 4u;
                if (am < n && (k0 + ak) < p.inter) {
                    float4 v = reinterpret_cast<device const float4*>(act_in + long(smTk[am]) * long(p.inter) + long(k0 + ak))[0];
                    reinterpret_cast<threadgroup half4*>(smA + am * 40u + ak)[0] = half4(v);
                } else {
                    reinterpret_cast<threadgroup half4*>(smA + am * 40u + ak)[0] = half4(0.0h);
                }
            }

            uint dst_w = wr * 40u + wb * 16u;
            uint k_pos = k0 + wb * 16u;
            if (wr < n_rows && k_pos < p.inter) {
                long row = exp_base + long(wr);
                uint grp = k0 >> 6;
                uint blk = k_pos >> 4;
                half sc = w2_scale[row * g_I + long(grp)];
                half mn = w2_min[row * g_I + long(grp)];
                half4 vsc = half4(sc), vmn = half4(mn);
                uint lo = reinterpret_cast<device const uint*>(w2_lo + row * lo_I)[blk];
                uint hi = uint(reinterpret_cast<device const ushort*>(w2_hi + row * hi_I)[blk]);
                half4 q0 = half4(half((lo & 3u) | ((hi & 1u) << 2)), half(((lo >> 2) & 3u) | ((hi & 2u) << 1)), half(((lo >> 4) & 3u) | (hi & 4u)), half(((lo >> 6) & 3u) | ((hi & 8u) >> 1)));
                half4 q1 = half4(half(((lo >> 8) & 3u) | ((hi & 16u) >> 2)), half(((lo >> 10) & 3u) | ((hi & 32u) >> 3)), half(((lo >> 12) & 3u) | ((hi & 64u) >> 4)), half(((lo >> 14) & 3u) | ((hi & 128u) >> 5)));
                uint lob = lo >> 16;
                uint hib = hi >> 8;
                half4 q2 = half4(half((lob & 3u) | ((hib & 1u) << 2)), half(((lob >> 2) & 3u) | ((hib & 2u) << 1)), half(((lob >> 4) & 3u) | (hib & 4u)), half(((lob >> 6) & 3u) | ((hib & 8u) >> 1)));
                half4 q3 = half4(half(((lob >> 8) & 3u) | ((hib & 16u) >> 2)), half(((lob >> 10) & 3u) | ((hib & 32u) >> 3)), half(((lob >> 12) & 3u) | ((hib & 64u) >> 4)), half(((lob >> 14) & 3u) | ((hib & 128u) >> 5)));
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = fma(q0, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = fma(q1, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = fma(q2, vsc, vmn);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = fma(q3, vsc, vmn);
            } else {
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[0] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[1] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[2] = half4(0.0h);
                reinterpret_cast<threadgroup half4*>(smW + dst_w)[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma0, ma1;
                simdgroup_load(ma0, smA + (sg_r + 0u) * 40u + kk, 40u);
                simdgroup_load(ma1, smA + (sg_r + 8u) * 40u + kk, 40u);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> mb;
                    simdgroup_load(mb, smW + (sg_c + j * 8u) * 40u + kk, 40u, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc[0][j], ma0, mb, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], ma1, mb, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = smOut + sg_id * 64u;
        uint r0 = lane >> 3;
        uint c0 = lane & 7u;
        for (uint i = 0u; i < 2u; ++i) {
            uint m0_l = sg_r + i * 8u + r0;
            uint m1_l = m0_l + 4u;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(acc[i][j], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint gd = d0 + sg_c + j * 8u + c0;
                if (gd < p.D) {
                    if (m0_l < n) w2_out[long(smTk[m0_l]) * long(p.D) + long(gd)] = bfloat(sgOut[r0 * 8u + c0]);
                    if (m1_l < n) w2_out[long(smTk[m1_l]) * long(p.D) + long(gd)] = bfloat(sgOut[(r0 + 4u) * 8u + c0]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}


struct VisionEmbedPosParams {
    uint gh;
    uint gw;
    uint pg;
    uint D;
};

struct VisionLnParams {
    uint S;
    uint D;
    float eps;
};

struct VisionRopeParams {
    uint S;
    uint n_heads;
    uint head_dim;
    uint gw;
    float theta;
};

struct VisionBiasParams {
    uint S;
    uint D;
    uint has_bias;
};

struct VisionAttnParams {
    uint S;
    uint n_heads;
    uint head_dim;
};

struct VisionMergeParams {
    uint gh;
    uint gw;
    uint D;
};

struct VisionScatterParams {
    uint n_img_toks;
    int start_pos;
    uint T;
    uint D;
};

inline float metal_erf(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return s * y;
}

kernel void vision_embed_pos_kernel(
    device const bfloat* patch_proj [[buffer(0)]],
    device const bfloat* pos_emb    [[buffer(1)]],
    device const bfloat* cls_emb    [[buffer(2)]],
    device const bfloat* cls_pos    [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant VisionEmbedPosParams& p [[buffer(5)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    uint S = 1u + p.gh * p.gw;
    if (d >= p.D || s >= S) return;

    if (s == 0u) {
        out[d] = bfloat(float(cls_emb[d]) + float(cls_pos[d]));
        return;
    }

    uint patch_idx = s - 1u;
    uint py = patch_idx / p.gw;
    uint px = patch_idx % p.gw;

    float fy = (float(py) + 0.5f) * float(p.pg) / float(p.gh) - 0.5f;
    float fx = (float(px) + 0.5f) * float(p.pg) / float(p.gw) - 0.5f;
    fy = clamp(fy, 0.0f, float(p.pg - 1u));
    fx = clamp(fx, 0.0f, float(p.pg - 1u));

    uint y0 = uint(floor(fy));
    uint x0 = uint(floor(fx));
    uint y1 = min(y0 + 1u, p.pg - 1u);
    uint x1 = min(x0 + 1u, p.pg - 1u);
    float wy = fy - float(y0);
    float wx = fx - float(x0);

    float p00 = float(pos_emb[(long(y0) * long(p.pg) + long(x0)) * long(p.D) + long(d)]);
    float p01 = float(pos_emb[(long(y0) * long(p.pg) + long(x1)) * long(p.D) + long(d)]);
    float p10 = float(pos_emb[(long(y1) * long(p.pg) + long(x0)) * long(p.D) + long(d)]);
    float p11 = float(pos_emb[(long(y1) * long(p.pg) + long(x1)) * long(p.D) + long(d)]);
    float pe = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);

    out[long(s) * long(p.D) + long(d)] = bfloat(float(patch_proj[long(patch_idx) * long(p.D) + long(d)]) + pe);
}

kernel void vision_layernorm_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device const bfloat* b       [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant VisionLnParams& p   [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    uint s = tgid;
    if (s >= p.S) return;
    threadgroup float sm[256];
    device const bfloat* xr = x + long(s) * long(p.D);
    device bfloat* orow = out + long(s) * long(p.D);

    float sum = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) sum += float(xr[d]);
    sm[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) sm[tid] += sm[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sm[0] / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) {
        float diff = float(xr[d]) - mean;
        vsum += diff * diff;
    }
    sm[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) sm[tid] += sm[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(sm[0] / float(p.D) + p.eps);

    for (uint d = tid; d < p.D; d += tpg) {
        float y = (float(xr[d]) - mean) * inv_std * float(w[d]) + float(b[d]);
        orow[d] = bfloat(y);
    }
}

kernel void vision_add_bias_rope_kernel(
    device bfloat* qk            [[buffer(0)]],
    device const bfloat* bias    [[buffer(1)]],
    constant VisionRopeParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint half_hd = p.head_dim >> 1;
    uint total_pairs = p.n_heads * half_hd;
    uint p_idx = gid.x;
    uint s = gid.y;
    if (p_idx >= total_pairs || s >= p.S) return;

    uint h = p_idx / half_hd;
    uint pair = p_idx % half_hd;
    uint D = p.n_heads * p.head_dim;
    uint d0 = h * p.head_dim + 2u * pair;
    uint d1 = d0 + 1u;

    float x0 = float(qk[long(s) * long(D) + long(d0)]) + float(bias[d0]);
    float x1 = float(qk[long(s) * long(D) + long(d1)]) + float(bias[d1]);

    if (s > 0u) {
        uint patch_idx = s - 1u;
        uint py = patch_idx / p.gw;
        uint px = patch_idx % p.gw;
        uint quarter = p.head_dim >> 2;
        uint fidx = (pair < quarter) ? pair : (pair - quarter);
        float pos = (pair < quarter) ? float(px + 1u) : float(py + 1u);
        float inv_freq = pow(p.theta, -2.0f * float(fidx) / float(half_hd));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float sn = sin(angle);
        float r0 = x0 * c - x1 * sn;
        float r1 = x0 * sn + x1 * c;
        x0 = r0;
        x1 = r1;
    }

    qk[long(s) * long(D) + long(d0)] = bfloat(x0);
    qk[long(s) * long(D) + long(d1)] = bfloat(x1);
}

kernel void vision_add_bias_kernel(
    device bfloat* x             [[buffer(0)]],
    device const bfloat* bias    [[buffer(1)]],
    constant VisionBiasParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    long idx = long(s) * long(p.D) + long(d);
    x[idx] = bfloat(float(x[idx]) + float(bias[d]));
}

kernel void vision_bidir_attn_kernel(
    device const bfloat* Q       [[buffer(0)]],
    device const bfloat* K       [[buffer(1)]],
    device const bfloat* V       [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant VisionAttnParams& p [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint q_idx = tgid.y;
    if (h >= p.n_heads || q_idx >= p.S) return;

    uint D = p.n_heads * p.head_dim;
    device const bfloat* q_ptr = Q + long(q_idx) * long(D) + long(h * p.head_dim);
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_vec = (p.head_dim + 31u) >> 5;
    for (uint i = 0u; i < n_vec && i < 4u; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) q_reg[i] = float(q_ptr[d]);
    }
    float scale = rsqrt(float(p.head_dim));

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint k_idx = 0u; k_idx < p.S; ++k_idx) {
        device const bfloat* k_ptr = K + long(k_idx) * long(D) + long(h * p.head_dim);
        device const bfloat* v_ptr = V + long(k_idx) * long(D) + long(h * p.head_dim);
        float dot = 0.0f;
        for (uint i = 0u; i < n_vec && i < 4u; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) dot = fma(q_reg[i], float(k_ptr[d]), dot);
        }
        dot = simd_sum(dot) * scale;
        float m_new = max(m_val, dot);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * alpha + pr;
        for (uint i = 0u; i < n_vec && i < 4u; ++i) {
            uint d = lane + i * 32u;
            float vv = (d < p.head_dim) ? float(v_ptr[d]) : 0.0f;
            a_reg[i] = a_reg[i] * alpha + pr * vv;
        }
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device bfloat* o_ptr = out + long(q_idx) * long(D) + long(h * p.head_dim);
    for (uint i = 0u; i < n_vec && i < 4u; ++i) {
        uint d = lane + i * 32u;
        if (d < p.head_dim) o_ptr[d] = bfloat(a_reg[i] * inv_l);
    }
}

kernel void vision_bias_ls_residual_kernel(
    device bfloat* resid         [[buffer(0)]],
    device const bfloat* proj    [[buffer(1)]],
    device const bfloat* bias    [[buffer(2)]],
    device const bfloat* ls_g    [[buffer(3)]],
    constant VisionBiasParams& p [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    long idx = long(s) * long(p.D) + long(d);
    float val = (float(proj[idx]) + float(bias[d])) * float(ls_g[d]);
    resid[idx] = bfloat(float(resid[idx]) + val);
}

kernel void vision_bias_gelu_kernel(
    device bfloat* x             [[buffer(0)]],
    device const bfloat* bias    [[buffer(1)]],
    constant VisionBiasParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    long idx = long(s) * long(p.D) + long(d);
    float v = float(x[idx]) + ((p.has_bias != 0u) ? float(bias[d]) : 0.0f);
    float g = 0.5f * v * (1.0f + metal_erf(v * 0.7071067811865475244f));
    x[idx] = bfloat(g);
}

kernel void vision_spatial_merge_kernel(
    device const bfloat* hidden  [[buffer(0)]],
    device bfloat* merged        [[buffer(1)]],
    constant VisionMergeParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint out_d = gid.x;
    uint m_idx = gid.y;
    uint M = p.gh * p.gw;
    if (out_d >= 4u * p.D || m_idx >= M) return;

    uint gy = m_idx / p.gw;
    uint gx = m_idx % p.gw;
    uint sub = out_d / p.D;
    uint d = out_d % p.D;
    uint dy = sub >> 1;
    uint dx = sub & 1u;
    uint src_tok = 1u + (gy * 2u + dy) * (p.gw * 2u) + (gx * 2u + dx);
    merged[long(m_idx) * long(4u * p.D) + long(out_d)] = hidden[long(src_tok) * long(p.D) + long(d)];
}

kernel void vision_scatter_embeds_kernel(
    device bfloat* stack             [[buffer(0)]],
    device const bfloat* img_embeds  [[buffer(1)]],
    device const int* img_positions  [[buffer(2)]],
    constant VisionScatterParams& p  [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint idx = gid.y;
    if (d >= p.D || idx >= p.n_img_toks) return;
    int pos = img_positions[idx];
    int rel = pos - p.start_pos;
    if (rel < 0 || rel >= int(p.T)) return;
    stack[long(rel) * long(p.D) + long(d)] = img_embeds[long(idx) * long(p.D) + long(d)];
}

struct RelMatmulT1Params {
    uint M;
    uint d_rel;
    uint active_extent;
    uint out_stride;
};

kernel void rel_logits_matmul_t1_kernel(
    device const bfloat* R        [[buffer(0)]],
    device const bfloat* rel_proj [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant RelMatmulT1Params& p [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint m = gid.y;
    if (m >= p.M || col >= p.active_extent) return;
    device const bfloat* r_row = R + long(m) * long(p.d_rel);
    float acc = 0.0f;
    if (p.d_rel == 16u) {
        device const bfloat4* r4 = reinterpret_cast<device const bfloat4*>(r_row);
        float4 rv0 = float4(r4[0]);
        float4 rv1 = float4(r4[1]);
        float4 rv2 = float4(r4[2]);
        float4 rv3 = float4(r4[3]);
        long s = long(p.out_stride);
        device const bfloat* pc = rel_proj + long(col);
        acc = fma(rv0.x, float(pc[0 * s]), fma(rv0.y, float(pc[1 * s]), fma(rv0.z, float(pc[2 * s]), fma(rv0.w, float(pc[3 * s]), acc))));
        acc = fma(rv1.x, float(pc[4 * s]), fma(rv1.y, float(pc[5 * s]), fma(rv1.z, float(pc[6 * s]), fma(rv1.w, float(pc[7 * s]), acc))));
        acc = fma(rv2.x, float(pc[8 * s]), fma(rv2.y, float(pc[9 * s]), fma(rv2.z, float(pc[10 * s]), fma(rv2.w, float(pc[11 * s]), acc))));
        acc = fma(rv3.x, float(pc[12 * s]), fma(rv3.y, float(pc[13 * s]), fma(rv3.z, float(pc[14 * s]), fma(rv3.w, float(pc[15 * s]), acc))));
    } else {
        for (uint k = 0; k < p.d_rel; ++k) {
            acc = fma(float(r_row[k]), float(rel_proj[long(k) * long(p.out_stride) + long(col)]), acc);
        }
    }
    out[long(m) * long(p.out_stride) + long(col)] = bfloat(acc);
}

kernel void attention_t1_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device const bfloat* gate       [[buffer(4)]],
    device const bfloat* sinks      [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant AttnParams& p          [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    if (h >= p.n_heads) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    device const bfloat4* q_ptr = reinterpret_cast<device const bfloat4*>(Q + long(h) * long(p.head_dim));
    device const bfloat* r_ptr = rel_logits + long(h) * long(p.rel_extent);
    float4 qv = float4(q_ptr[lane]);
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float m_val = (sg_id == 0u) ? float(sinks[h]) : -1e30f;
    float l_val = (sg_id == 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);
    long kv_h_off = long(kv_h) * long(p.head_dim);
    for (uint kp = k_start + sg_id; kp < k_end; kp += 4u) {
        uint slot = (p.is_local != 0u) ? (kp % p.cache_cap) : kp;
        long base = long(slot) * kv_stride + kv_h_off;
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(k_cache + base)[lane]);
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(v_cache + base)[lane]);
        float d = simd_sum(metal::dot(qv, kv)) * inv_sqrt_d;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            d += float(r_ptr[dist]);
        }
        float m_new = max(m_val, d);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(d - m_new);
        l_val = l_val * alpha + pr;
        acc = acc * alpha + pr * vv;
        m_val = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_acc[4][32];
    if (lane == 0u) {
        s_m[sg_id] = m_val;
        s_l[sg_id] = l_val;
    }
    s_acc[sg_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = s_m[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 o_acc = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = 1.0f / l_tot;
        device const bfloat4* g_ptr = reinterpret_cast<device const bfloat4*>(gate + long(h) * long(p.head_dim));
        device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(out + long(h) * long(p.head_dim));
        float4 gv = float4(g_ptr[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[lane] = bfloat4(o_acc * inv_l * sig);
    }
}

kernel void attention_fp8_t1_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device const bfloat* gate       [[buffer(6)]],
    device const bfloat* sinks      [[buffer(7)]],
    device bfloat* out              [[buffer(8)]],
    constant AttnParams& p          [[buffer(9)]],
    device const int* block_table   [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    if (h >= p.n_heads) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    device const bfloat4* q_ptr = reinterpret_cast<device const bfloat4*>(Q + long(h) * long(p.head_dim));
    device const bfloat* r_ptr = rel_logits + long(h) * long(p.rel_extent);
    float4 qv = float4(q_ptr[lane]);
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    float m_val = (sg_id == 0u) ? float(sinks[h]) : -1e30f;
    float l_val = (sg_id == 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    for (uint kp = k_start + sg_id; kp < k_end; kp += 4u) {
        long phys = (p.is_local != 0u) ? long(kp % p.cache_cap) : (long(block_table[kp >> 6]) * 64L + long(kp & 63u));
        long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
        float ks = k_scale_fp8[sc_idx];
        float vs = v_scale_fp8[sc_idx];
        uchar4 k4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim))[lane];
        uchar4 v4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim))[lane];
        float4 kf = float4(kE4M3Lut[k4.x], kE4M3Lut[k4.y], kE4M3Lut[k4.z], kE4M3Lut[k4.w]);
        float4 vf = float4(kE4M3Lut[v4.x], kE4M3Lut[v4.y], kE4M3Lut[v4.z], kE4M3Lut[v4.w]);
        float d = simd_sum(metal::dot(qv, kf)) * inv_sqrt_d * ks;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            d += float(r_ptr[dist]);
        }
        float m_new = max(m_val, d);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(d - m_new);
        float pvs = pr * vs;
        l_val = l_val * alpha + pr;
        acc = acc * alpha + pvs * vf;
        m_val = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_acc[4][32];
    if (lane == 0u) {
        s_m[sg_id] = m_val;
        s_l[sg_id] = l_val;
    }
    s_acc[sg_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = s_m[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 o_acc = float4(0.0f);
        for (uint s = 0u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = 1.0f / l_tot;
        device const bfloat4* g_ptr = reinterpret_cast<device const bfloat4*>(gate + long(h) * long(p.head_dim));
        device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(out + long(h) * long(p.head_dim));
        float4 gv = float4(g_ptr[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[lane] = bfloat4(o_acc * inv_l * sig);
    }
}

struct SconvAddStackParams {
    uint C;
    uint add_prev;
};

kernel void sconv_static_add_stack_kernel(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* weight      [[buffer(1)]],
    device bfloat* state             [[buffer(2)]],
    device const bfloat* attn_out    [[buffer(3)]],
    device bfloat* stack_slot        [[buffer(4)]],
    constant SconvAddStackParams& p  [[buffer(5)]],
    uint c                           [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float w0 = float(weight[long(c) * 4 + 0]);
    float w1 = float(weight[long(c) * 4 + 1]);
    float w2 = float(weight[long(c) * 4 + 2]);
    float w3 = float(weight[long(c) * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = float(state[0 * long(p.C) + long(c)]);
    float s1 = float(state[1 * long(p.C) + long(c)]);
    float s2 = float(state[2 * long(p.C) + long(c)]);
    float xt = float(x[c]);

    bfloat y = bfloat((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
    state[0 * long(p.C) + long(c)] = bfloat(s1);
    state[1 * long(p.C) + long(c)] = bfloat(s2);
    state[2 * long(p.C) + long(c)] = bfloat(xt);

    if (p.add_prev == 0u) {
        stack_slot[c] = bfloat(float(attn_out[c]) + float(y));
    } else {
        bfloat tmp = bfloat(float(stack_slot[c]) + float(attn_out[c]));
        stack_slot[c] = bfloat(float(tmp) + float(y));
    }
}

kernel void moe_nvfp4_w13_t1_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const float* topk_wts   [[buffer(2)]],
    device const uchar* w13_u8     [[buffer(3)]],
    device const uchar* w13_scale  [[buffer(4)]],
    device const float* w13_amax   [[buffer(5)]],
    device const float* w13_denom  [[buffer(6)]],
    device float* act_out          [[buffer(7)]],
    constant MoeParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint tk = tgid.y;
    int expert = topk_ids[tk];
    float gamma = topk_wts[tk];

    uint sub_id = tid >> 4;
    uint sub_lane = tid & 15u;
    uint j = tgid.x * 8u + sub_id;
    if (j >= p.inter) return;

    float gscale = w13_amax[expert] / w13_denom[0];
    long row_g = long(2u * j);
    long row_u = long(2u * j + 1u);
    long half_D = long(p.D / 2u);
    long scale_D = long(p.D / 16u);
    long exp_base = long(expert) * long(2u * p.inter);

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_g) * half_D);
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w13_u8 + (exp_base + row_u) * half_D);
    device const uchar* sg = w13_scale + (exp_base + row_g) * scale_D;
    device const uchar* su = w13_scale + (exp_base + row_u) * scale_D;
    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint blk = sub_lane; blk < uint(scale_D); blk += 16u) {
        float bsg = kE4M3Lut[sg[blk]];
        float bsu = kE4M3Lut[su[blk]];
        uint2 bg = wg2[blk];
        uint2 bu = wu2[blk];
        float4 x0 = float4(xr4[blk * 4u + 0u]);
        float4 x1 = float4(xr4[blk * 4u + 1u]);
        float4 x2 = float4(xr4[blk * 4u + 2u]);
        float4 x3 = float4(xr4[blk * 4u + 3u]);

        uint gx = bg.x, gy = bg.y;
        uint ux = bu.x, uy = bu.y;
        float lg = 0.0f, lu = 0.0f;
        lg = fma(kE2M1Lut[gx & 0xFu], x0.x, fma(kE2M1Lut[(gx >> 4) & 0xFu], x0.y, fma(kE2M1Lut[(gx >> 8) & 0xFu], x0.z, fma(kE2M1Lut[(gx >> 12) & 0xFu], x0.w, lg))));
        lg = fma(kE2M1Lut[(gx >> 16) & 0xFu], x1.x, fma(kE2M1Lut[(gx >> 20) & 0xFu], x1.y, fma(kE2M1Lut[(gx >> 24) & 0xFu], x1.z, fma(kE2M1Lut[(gx >> 28) & 0xFu], x1.w, lg))));
        lg = fma(kE2M1Lut[gy & 0xFu], x2.x, fma(kE2M1Lut[(gy >> 4) & 0xFu], x2.y, fma(kE2M1Lut[(gy >> 8) & 0xFu], x2.z, fma(kE2M1Lut[(gy >> 12) & 0xFu], x2.w, lg))));
        lg = fma(kE2M1Lut[(gy >> 16) & 0xFu], x3.x, fma(kE2M1Lut[(gy >> 20) & 0xFu], x3.y, fma(kE2M1Lut[(gy >> 24) & 0xFu], x3.z, fma(kE2M1Lut[(gy >> 28) & 0xFu], x3.w, lg))));

        lu = fma(kE2M1Lut[ux & 0xFu], x0.x, fma(kE2M1Lut[(ux >> 4) & 0xFu], x0.y, fma(kE2M1Lut[(ux >> 8) & 0xFu], x0.z, fma(kE2M1Lut[(ux >> 12) & 0xFu], x0.w, lu))));
        lu = fma(kE2M1Lut[(ux >> 16) & 0xFu], x1.x, fma(kE2M1Lut[(ux >> 20) & 0xFu], x1.y, fma(kE2M1Lut[(ux >> 24) & 0xFu], x1.z, fma(kE2M1Lut[(ux >> 28) & 0xFu], x1.w, lu))));
        lu = fma(kE2M1Lut[uy & 0xFu], x2.x, fma(kE2M1Lut[(uy >> 4) & 0xFu], x2.y, fma(kE2M1Lut[(uy >> 8) & 0xFu], x2.z, fma(kE2M1Lut[(uy >> 12) & 0xFu], x2.w, lu))));
        lu = fma(kE2M1Lut[(uy >> 16) & 0xFu], x3.x, fma(kE2M1Lut[(uy >> 20) & 0xFu], x3.y, fma(kE2M1Lut[(uy >> 24) & 0xFu], x3.z, fma(kE2M1Lut[(uy >> 28) & 0xFu], x3.w, lu))));

        acc_g = fma(lg, bsg, acc_g);
        acc_u = fma(lu, bsu, acc_u);
    }
    acc_g += simd_shuffle_xor(acc_g, 8u);
    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 8u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);

    if (sub_lane == 0u) {
        acc_g *= gscale;
        acc_u *= gscale;
        float sig = 1.0f / (1.0f + exp(-acc_g));
        float g_cap = safe_tanh(acc_g / p.gate_cap) * p.gate_cap;
        float u_cap = safe_tanh(acc_u / p.up_cap) * p.up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[long(tk) * long(p.inter) + long(j)] = float(bfloat(y));
    }
}

kernel void moe_nvfp4_w2_t1_kernel(
    device const float* act_in     [[buffer(0)]],
    device const int* topk_ids     [[buffer(1)]],
    device const uchar* w2_u8      [[buffer(2)]],
    device const uchar* w2_scale   [[buffer(3)]],
    device const float* w2_amax    [[buffer(4)]],
    device const float* w2_denom   [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant MoeParams& p          [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint sub_id = tid >> 3;
    uint sub_lane = tid & 7u;
    uint d = tgid.x * 16u + sub_id;
    if (d >= p.D) return;

    float inv_denom = 1.0f / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);

    float total = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        int expert = topk_ids[k];
        float gscale = w2_amax[expert] * inv_denom;
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
        device const uchar* s2r = w2_scale + row_idx * scale_I;
        device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(k) * long(p.inter));

        float acc = 0.0f;
        for (uint blk = sub_lane; blk < uint(scale_I); blk += 8u) {
            float bs = kE4M3Lut[s2r[blk]];
            uint2 bw = w2_2[blk];
            float4 a0 = ar4[blk * 4u + 0u];
            float4 a1 = ar4[blk * 4u + 1u];
            float4 a2 = ar4[blk * 4u + 2u];
            float4 a3 = ar4[blk * 4u + 3u];
            uint bx = bw.x, by = bw.y;
            float loc = 0.0f;
            loc = fma(kE2M1Lut[bx & 0xFu], a0.x, fma(kE2M1Lut[(bx >> 4) & 0xFu], a0.y, fma(kE2M1Lut[(bx >> 8) & 0xFu], a0.z, fma(kE2M1Lut[(bx >> 12) & 0xFu], a0.w, loc))));
            loc = fma(kE2M1Lut[(bx >> 16) & 0xFu], a1.x, fma(kE2M1Lut[(bx >> 20) & 0xFu], a1.y, fma(kE2M1Lut[(bx >> 24) & 0xFu], a1.z, fma(kE2M1Lut[(bx >> 28) & 0xFu], a1.w, loc))));
            loc = fma(kE2M1Lut[by & 0xFu], a2.x, fma(kE2M1Lut[(by >> 4) & 0xFu], a2.y, fma(kE2M1Lut[(by >> 8) & 0xFu], a2.z, fma(kE2M1Lut[(by >> 12) & 0xFu], a2.w, loc))));
            loc = fma(kE2M1Lut[(by >> 16) & 0xFu], a3.x, fma(kE2M1Lut[(by >> 20) & 0xFu], a3.y, fma(kE2M1Lut[(by >> 24) & 0xFu], a3.z, fma(kE2M1Lut[(by >> 28) & 0xFu], a3.w, loc))));
            acc = fma(loc, bs, acc);
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub_lane == 0u) total += acc * gscale;
    }
    if (sub_lane == 0u) {
        out[d] = bfloat(total);
    }
}

kernel void fp8_gemv_t1_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W8   [[buffer(1)]],
    device const float* Wsc  [[buffer(2)]],
    device bfloat* Y_bf16    [[buffer(3)]],
    device float* Y_fp32     [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg_id               [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 8u + sg_id * 2u;
    uint n1 = n0 + 1u;
    if (n0 >= p.N) return;
    bool has1 = (n1 < p.N);

    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(X);
    device const uchar4* w0 = reinterpret_cast<device const uchar4*>(W8 + long(n0) * long(p.K));
    device const uchar4* w1 = has1 ? reinterpret_cast<device const uchar4*>(W8 + long(n1) * long(p.K)) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint k4 = p.K >> 2;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(xr4[i]);
        uchar4 p0 = w0[i];
        acc0 = fma(kE4M3Lut[p0.x], xv.x,
               fma(kE4M3Lut[p0.y], xv.y,
               fma(kE4M3Lut[p0.z], xv.z,
               fma(kE4M3Lut[p0.w], xv.w, acc0))));
        if (has1) {
            uchar4 p1 = w1[i];
            acc1 = fma(kE4M3Lut[p1.x], xv.x,
                   fma(kE4M3Lut[p1.y], xv.y,
                   fma(kE4M3Lut[p1.z], xv.z,
                   fma(kE4M3Lut[p1.w], xv.w, acc1))));
        }
    }
    acc0 = simd_sum(acc0) * Wsc[n0];
    if (has1) acc1 = simd_sum(acc1) * Wsc[n1];
    if (lane == 0u) {
        if (p.out_fp32 != 0u) {
            Y_fp32[n0] = acc0;
            if (has1) Y_fp32[n1] = acc1;
        } else {
            Y_bf16[n0] = bfloat(acc0);
            if (has1) Y_bf16[n1] = bfloat(acc1);
        }
    }
}

struct Fp8SoftcapParams {
    uint N;
    uint K;
    float softcap;
};

kernel void fp8_gemv_softcap_argmax_stage1_kernel(
    device const bfloat* X         [[buffer(0)]],
    device const uchar* W8         [[buffer(1)]],
    device const float* Wsc        [[buffer(2)]],
    device float* Y_fp32           [[buffer(3)]],
    device float* part_vals        [[buffer(4)]],
    device int* part_ids           [[buffer(5)]],
    constant Fp8SoftcapParams& p   [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n0 = tgid * 8u + sg_id * 2u;
    uint n1 = n0 + 1u;
    bool has0 = (n0 < p.N);
    bool has1 = (n1 < p.N);

    float acc0 = -1e30f;
    float acc1 = -1e30f;
    if (has0) {
        device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(X);
        device const uchar4* w0 = reinterpret_cast<device const uchar4*>(W8 + long(n0) * long(p.K));
        device const uchar4* w1 = has1 ? reinterpret_cast<device const uchar4*>(W8 + long(n1) * long(p.K)) : w0;
        float s0 = 0.0f;
        float s1 = 0.0f;
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = float4(xr4[i]);
            uchar4 p0 = w0[i];
            s0 = fma(kE4M3Lut[p0.x], xv.x,
                 fma(kE4M3Lut[p0.y], xv.y,
                 fma(kE4M3Lut[p0.z], xv.z,
                 fma(kE4M3Lut[p0.w], xv.w, s0))));
            if (has1) {
                uchar4 p1 = w1[i];
                s1 = fma(kE4M3Lut[p1.x], xv.x,
                     fma(kE4M3Lut[p1.y], xv.y,
                     fma(kE4M3Lut[p1.z], xv.z,
                     fma(kE4M3Lut[p1.w], xv.w, s1))));
            }
        }
        float inv_cap = 1.0f / p.softcap;
        s0 = simd_sum(s0) * Wsc[n0];
        acc0 = safe_tanh(s0 * inv_cap) * p.softcap;
        if (lane == 0u) Y_fp32[n0] = acc0;
        if (has1) {
            s1 = simd_sum(s1) * Wsc[n1];
            acc1 = safe_tanh(s1 * inv_cap) * p.softcap;
            if (lane == 0u) Y_fp32[n1] = acc1;
        }
    }

    threadgroup float sm_v[4];
    threadgroup int sm_i[4];
    if (lane == 0u) {
        float bv = acc0;
        int bi = has0 ? int(n0) : 0;
        if (has1 && (acc1 > bv || (acc1 == bv && int(n1) < bi))) {
            bv = acc1;
            bi = int(n1);
        }
        sm_v[sg_id] = bv;
        sm_i[sg_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        float bv = sm_v[0];
        int bi = sm_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sm_v[s] > bv || (sm_v[s] == bv && sm_i[s] < bi)) {
                bv = sm_v[s];
                bi = sm_i[s];
            }
        }
        part_vals[tgid] = bv;
        part_ids[tgid] = bi;
    }
}

kernel void argmax_stage2_kernel(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids    [[buffer(1)]],
    device int* out_token         [[buffer(2)]],
    constant uint& n_groups       [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = tid; i < n_groups; i += tg_size) {
        float v = part_vals[i];
        int idx = part_ids[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        uint nw = (tg_size + 31u) >> 5;
        best_v = (lane < nw) ? sm_v[lane] : -1e30f;
        best_i = (lane < nw) ? sm_i[lane] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) out_token[0] = best_i;
    }
}

struct AttnFusedT1Params {
    uint start_pos;
    uint cache_cap;
    uint is_local;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    float qk_clip;
    float rel_clip;
    float log_n_floor;
    float log_alpha;
};

kernel void attention_t1_fused_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* R          [[buffer(1)]],
    device const bfloat* q_sc       [[buffer(2)]],
    device const bfloat* r_sc       [[buffer(3)]],
    device const bfloat* rel_proj_t [[buffer(4)]],
    device const bfloat* k_cache    [[buffer(5)]],
    device const bfloat* v_cache    [[buffer(6)]],
    device const bfloat* gate       [[buffer(7)]],
    device const bfloat* sinks      [[buffer(8)]],
    device bfloat* out              [[buffer(9)]],
    constant AttnFusedT1Params& p   [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    float tau = 1.0f;
    if (p.is_local == 0u) {
        float ratio = max(1.0f, float(q_pos + 1u) / p.log_n_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    device const bfloat4* q_ptr = reinterpret_cast<device const bfloat4*>(Q + long(h) * long(p.head_dim));
    device const bfloat4* qs_ptr = reinterpret_cast<device const bfloat4*>(q_sc + long(h) * long(p.head_dim));
    float4 qv = float4(q_ptr[lane]) * float4(qs_ptr[lane]);
    float q_norm = sqrt(simd_sum(metal::dot(qv, qv)));
    float q_scale = min(1.0f, p.qk_clip / (q_norm + 1e-6f)) * tau;
    qv = float4(bfloat4(qv * q_scale));

    device const bfloat* r_raw = R + long(h) * long(p.d_rel);
    device const bfloat* rs_ptr = r_sc + long(h) * long(p.d_rel);
    float rv_lane = (lane < p.d_rel) ? (float(r_raw[lane]) * float(rs_ptr[lane])) : 0.0f;
    float r_norm = sqrt(simd_sum(rv_lane * rv_lane));
    float r_s = min(1.0f, p.rel_clip / (r_norm + 1e-6f)) * tau;
    float r_prepped = float(bfloat(rv_lane * r_s));

    float4 rv0 = float4(simd_shuffle(r_prepped, 0u), simd_shuffle(r_prepped, 1u), simd_shuffle(r_prepped, 2u), simd_shuffle(r_prepped, 3u));
    float4 rv1 = float4(simd_shuffle(r_prepped, 4u), simd_shuffle(r_prepped, 5u), simd_shuffle(r_prepped, 6u), simd_shuffle(r_prepped, 7u));
    float4 rv2 = float4(simd_shuffle(r_prepped, 8u), simd_shuffle(r_prepped, 9u), simd_shuffle(r_prepped, 10u), simd_shuffle(r_prepped, 11u));
    float4 rv3 = float4(simd_shuffle(r_prepped, 12u), simd_shuffle(r_prepped, 13u), simd_shuffle(r_prepped, 14u), simd_shuffle(r_prepped, 15u));

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    float m_val = (sg_id == 0u) ? float(sinks[h]) : -1e30f;
    float l_val = (sg_id == 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);
    long kv_h_off = long(kv_h) * long(p.head_dim);
    for (uint kp = k_start + sg_id; kp < k_end; kp += 8u) {
        uint slot = (p.is_local != 0u) ? (kp % p.cache_cap) : kp;
        long base = long(slot) * kv_stride + kv_h_off;
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(k_cache + base)[lane]);
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(v_cache + base)[lane]);
        float d = simd_sum(metal::dot(qv, kv)) * inv_sqrt_d;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            device const bfloat4* rp4 = reinterpret_cast<device const bfloat4*>(rel_proj_t + long(dist) * 16L);
            float rd = metal::dot(rv0, float4(rp4[0])) + metal::dot(rv1, float4(rp4[1])) +
                       metal::dot(rv2, float4(rp4[2])) + metal::dot(rv3, float4(rp4[3]));
            d += float(bfloat(rd));
        }
        float m_new = max(m_val, d);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(d - m_new);
        l_val = l_val * alpha + pr;
        acc = acc * alpha + pr * vv;
        m_val = m_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float4 s_acc[8][32];
    if (lane == 0u) {
        s_m[sg_id] = m_val;
        s_l[sg_id] = l_val;
    }
    s_acc[sg_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = s_m[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 o_acc = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = 1.0f / l_tot;
        device const bfloat4* g_ptr = reinterpret_cast<device const bfloat4*>(gate + long(h) * long(p.head_dim));
        device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(out + long(h) * long(p.head_dim));
        float4 gv = float4(g_ptr[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[lane] = bfloat4(o_acc * inv_l * sig);
    }
}

kernel void attention_fp8_t1_fused_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* R          [[buffer(1)]],
    device const bfloat* q_sc       [[buffer(2)]],
    device const bfloat* r_sc       [[buffer(3)]],
    device const bfloat* rel_proj_t [[buffer(4)]],
    device const uchar* k_cache_fp8 [[buffer(5)]],
    device const uchar* v_cache_fp8 [[buffer(6)]],
    device const float* k_scale_fp8 [[buffer(7)]],
    device const float* v_scale_fp8 [[buffer(8)]],
    device const bfloat* gate       [[buffer(9)]],
    device const bfloat* sinks      [[buffer(10)]],
    device bfloat* out              [[buffer(11)]],
    constant AttnFusedT1Params& p   [[buffer(12)]],
    device const int* block_table   [[buffer(13)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid;
    if (h >= p.n_heads) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.start_pos;
    uint k_start = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint k_end = q_pos + 1u;

    float tau = 1.0f;
    if (p.is_local == 0u) {
        float ratio = max(1.0f, float(q_pos + 1u) / p.log_n_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }

    device const bfloat4* q_ptr = reinterpret_cast<device const bfloat4*>(Q + long(h) * long(p.head_dim));
    device const bfloat4* qs_ptr = reinterpret_cast<device const bfloat4*>(q_sc + long(h) * long(p.head_dim));
    float4 qv = float4(q_ptr[lane]) * float4(qs_ptr[lane]);
    float q_norm = sqrt(simd_sum(metal::dot(qv, qv)));
    float q_scale = min(1.0f, p.qk_clip / (q_norm + 1e-6f)) * tau;
    qv = float4(bfloat4(qv * q_scale));

    device const bfloat* r_raw = R + long(h) * long(p.d_rel);
    device const bfloat* rs_ptr = r_sc + long(h) * long(p.d_rel);
    float rv_lane = (lane < p.d_rel) ? (float(r_raw[lane]) * float(rs_ptr[lane])) : 0.0f;
    float r_norm = sqrt(simd_sum(rv_lane * rv_lane));
    float r_s = min(1.0f, p.rel_clip / (r_norm + 1e-6f)) * tau;
    float r_prepped = float(bfloat(rv_lane * r_s));

    float4 rv0 = float4(simd_shuffle(r_prepped, 0u), simd_shuffle(r_prepped, 1u), simd_shuffle(r_prepped, 2u), simd_shuffle(r_prepped, 3u));
    float4 rv1 = float4(simd_shuffle(r_prepped, 4u), simd_shuffle(r_prepped, 5u), simd_shuffle(r_prepped, 6u), simd_shuffle(r_prepped, 7u));
    float4 rv2 = float4(simd_shuffle(r_prepped, 8u), simd_shuffle(r_prepped, 9u), simd_shuffle(r_prepped, 10u), simd_shuffle(r_prepped, 11u));
    float4 rv3 = float4(simd_shuffle(r_prepped, 12u), simd_shuffle(r_prepped, 13u), simd_shuffle(r_prepped, 14u), simd_shuffle(r_prepped, 15u));

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    float m_val = (sg_id == 0u) ? float(sinks[h]) : -1e30f;
    float l_val = (sg_id == 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    for (uint kp = k_start + sg_id; kp < k_end; kp += 8u) {
        long phys = (p.is_local != 0u) ? long(kp % p.cache_cap) : (long(block_table[kp >> 6]) * 64L + long(kp & 63u));
        long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
        float ks = k_scale_fp8[sc_idx];
        float vs = v_scale_fp8[sc_idx];
        uchar4 k4 = reinterpret_cast<device const uchar4*>(k_cache_fp8 + sc_idx * long(p.head_dim))[lane];
        uchar4 v4 = reinterpret_cast<device const uchar4*>(v_cache_fp8 + sc_idx * long(p.head_dim))[lane];
        float4 kf = float4(kE4M3Lut[k4.x], kE4M3Lut[k4.y], kE4M3Lut[k4.z], kE4M3Lut[k4.w]);
        float4 vf = float4(kE4M3Lut[v4.x], kE4M3Lut[v4.y], kE4M3Lut[v4.z], kE4M3Lut[v4.w]);
        float d = simd_sum(metal::dot(qv, kf)) * inv_sqrt_d * ks;
        uint dist = q_pos - kp;
        if (dist < p.rel_extent) {
            device const bfloat4* rp4 = reinterpret_cast<device const bfloat4*>(rel_proj_t + long(dist) * 16L);
            float rd = metal::dot(rv0, float4(rp4[0])) + metal::dot(rv1, float4(rp4[1])) +
                       metal::dot(rv2, float4(rp4[2])) + metal::dot(rv3, float4(rp4[3]));
            d += float(bfloat(rd));
        }
        float m_new = max(m_val, d);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(d - m_new);
        float pvs = pr * vs;
        l_val = l_val * alpha + pr;
        acc = acc * alpha + pvs * vf;
        m_val = m_new;
    }

    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float4 s_acc[8][32];
    if (lane == 0u) {
        s_m[sg_id] = m_val;
        s_l[sg_id] = l_val;
    }
    s_acc[sg_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = s_m[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 o_acc = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_tot);
                l_tot += s_l[s] * w;
                o_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = 1.0f / l_tot;
        device const bfloat4* g_ptr = reinterpret_cast<device const bfloat4*>(gate + long(h) * long(p.head_dim));
        device bfloat4* o_ptr = reinterpret_cast<device bfloat4*>(out + long(h) * long(p.head_dim));
        float4 gv = float4(g_ptr[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        o_ptr[lane] = bfloat4(o_acc * inv_l * sig);
    }
}

kernel void fp8_gemv_sconv_t1_kernel(
    device const bfloat* X       [[buffer(0)]],
    device const uchar* W8       [[buffer(1)]],
    device const float* Wsc      [[buffer(2)]],
    device const bfloat* sconv_w [[buffer(3)]],
    device bfloat* state         [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant GemvParams& p       [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid * 4u + sg_id;
    if (n >= p.N) return;

    device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(X);
    device const uchar4* wr4 = reinterpret_cast<device const uchar4*>(W8 + long(n) * long(p.K));
    float acc = 0.0f;
    uint k4 = p.K >> 2;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(xr4[i]);
        uchar4 wv = wr4[i];
        acc = fma(kE4M3Lut[wv.x], xv.x,
              fma(kE4M3Lut[wv.y], xv.y,
              fma(kE4M3Lut[wv.z], xv.z,
              fma(kE4M3Lut[wv.w], xv.w, acc))));
    }
    acc = simd_sum(acc) * Wsc[n];
    if (lane == 0u) {
        float xt = float(bfloat(acc));
        float w0 = float(sconv_w[long(n) * 4 + 0]);
        float w1 = float(sconv_w[long(n) * 4 + 1]);
        float w2 = float(sconv_w[long(n) * 4 + 2]);
        float w3 = float(sconv_w[long(n) * 4 + 3]);
        const float inv_sqrt5 = 0.44721359549995793f;
        float s0 = float(state[0 * long(p.N) + long(n)]);
        float s1 = float(state[1 * long(p.N) + long(n)]);
        float s2 = float(state[2 * long(p.N) + long(n)]);
        out[n] = bfloat((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        state[0 * long(p.N) + long(n)] = bfloat(s1);
        state[1 * long(p.N) + long(n)] = bfloat(s2);
        state[2 * long(p.N) + long(n)] = bfloat(xt);
    }
}

struct MoeW2SconvParams {
    uint D;
    uint inter;
    uint K;
    uint add_prev;
};

kernel void moe_nvfp4_w2_sconv_stack_t1_kernel(
    device const float* act_in      [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w2_u8       [[buffer(2)]],
    device const uchar* w2_scale    [[buffer(3)]],
    device const float* w2_amax     [[buffer(4)]],
    device const float* w2_denom    [[buffer(5)]],
    device const bfloat* sconv_w    [[buffer(6)]],
    device bfloat* state            [[buffer(7)]],
    device const bfloat* attn_out   [[buffer(8)]],
    device bfloat* stack_slot       [[buffer(9)]],
    constant MoeW2SconvParams& p    [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint d = tgid * 4u + sg_id;
    if (d >= p.D) return;

    float inv_denom = 1.0f / w2_denom[0];
    long half_I = long(p.inter / 2u);
    long scale_I = long(p.inter / 16u);

    float total_lane = 0.0f;
    if (scale_I == 72L && p.K == 8u) {
        for (uint k = 0; k < 8u; ++k) {
            int expert = topk_ids[k];
            float gscale = w2_amax[expert] * inv_denom;
            long row_idx = long(expert) * long(p.D) + long(d);
            device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
            device const uchar* s2r = w2_scale + row_idx * scale_I;
            device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(k) * long(p.inter));

            for (uint base = 0u; base < 64u; base += 32u) {
                uint blk = base + lane;
                float bs = kE4M3Lut[s2r[blk]] * gscale;
                uint2 bw = w2_2[blk];
                float4 a0 = ar4[blk * 4u + 0u];
                float4 a1 = ar4[blk * 4u + 1u];
                float4 a2 = ar4[blk * 4u + 2u];
                float4 a3 = ar4[blk * 4u + 3u];
                uint bx = bw.x, by = bw.y;
                float loc = 0.0f;
                loc = fma(kE2M1Lut[bx & 0xFu], a0.x, fma(kE2M1Lut[(bx >> 4) & 0xFu], a0.y, fma(kE2M1Lut[(bx >> 8) & 0xFu], a0.z, fma(kE2M1Lut[(bx >> 12) & 0xFu], a0.w, loc))));
                loc = fma(kE2M1Lut[(bx >> 16) & 0xFu], a1.x, fma(kE2M1Lut[(bx >> 20) & 0xFu], a1.y, fma(kE2M1Lut[(bx >> 24) & 0xFu], a1.z, fma(kE2M1Lut[(bx >> 28) & 0xFu], a1.w, loc))));
                loc = fma(kE2M1Lut[by & 0xFu], a2.x, fma(kE2M1Lut[(by >> 4) & 0xFu], a2.y, fma(kE2M1Lut[(by >> 8) & 0xFu], a2.z, fma(kE2M1Lut[(by >> 12) & 0xFu], a2.w, loc))));
                loc = fma(kE2M1Lut[(by >> 16) & 0xFu], a3.x, fma(kE2M1Lut[(by >> 20) & 0xFu], a3.y, fma(kE2M1Lut[(by >> 24) & 0xFu], a3.z, fma(kE2M1Lut[(by >> 28) & 0xFu], a3.w, loc))));
                total_lane = fma(loc, bs, total_lane);
            }
        }
        uint sub_k = lane >> 3;
        uint blk_t = 64u + (lane & 7u);
        for (uint kg = 0u; kg < 8u; kg += 4u) {
            uint k = kg + sub_k;
            int expert = topk_ids[k];
            float gscale = w2_amax[expert] * inv_denom;
            long row_idx = long(expert) * long(p.D) + long(d);
            device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
            device const uchar* s2r = w2_scale + row_idx * scale_I;
            device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(k) * long(p.inter));
            float bs = kE4M3Lut[s2r[blk_t]] * gscale;
            uint2 bw = w2_2[blk_t];
            float4 a0 = ar4[blk_t * 4u + 0u];
            float4 a1 = ar4[blk_t * 4u + 1u];
            float4 a2 = ar4[blk_t * 4u + 2u];
            float4 a3 = ar4[blk_t * 4u + 3u];
            uint bx = bw.x, by = bw.y;
            float loc = 0.0f;
            loc = fma(kE2M1Lut[bx & 0xFu], a0.x, fma(kE2M1Lut[(bx >> 4) & 0xFu], a0.y, fma(kE2M1Lut[(bx >> 8) & 0xFu], a0.z, fma(kE2M1Lut[(bx >> 12) & 0xFu], a0.w, loc))));
            loc = fma(kE2M1Lut[(bx >> 16) & 0xFu], a1.x, fma(kE2M1Lut[(bx >> 20) & 0xFu], a1.y, fma(kE2M1Lut[(bx >> 24) & 0xFu], a1.z, fma(kE2M1Lut[(bx >> 28) & 0xFu], a1.w, loc))));
            loc = fma(kE2M1Lut[by & 0xFu], a2.x, fma(kE2M1Lut[(by >> 4) & 0xFu], a2.y, fma(kE2M1Lut[(by >> 8) & 0xFu], a2.z, fma(kE2M1Lut[(by >> 12) & 0xFu], a2.w, loc))));
            loc = fma(kE2M1Lut[(by >> 16) & 0xFu], a3.x, fma(kE2M1Lut[(by >> 20) & 0xFu], a3.y, fma(kE2M1Lut[(by >> 24) & 0xFu], a3.z, fma(kE2M1Lut[(by >> 28) & 0xFu], a3.w, loc))));
            total_lane = fma(loc, bs, total_lane);
        }
    } else {
        for (uint k = 0; k < p.K; ++k) {
            int expert = topk_ids[k];
            float gscale = w2_amax[expert] * inv_denom;
            long row_idx = long(expert) * long(p.D) + long(d);
            device const uint2* w2_2 = reinterpret_cast<device const uint2*>(w2_u8 + row_idx * half_I);
            device const uchar* s2r = w2_scale + row_idx * scale_I;
            device const float4* ar4 = reinterpret_cast<device const float4*>(act_in + long(k) * long(p.inter));

            for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
                float bs = kE4M3Lut[s2r[blk]] * gscale;
                uint2 bw = w2_2[blk];
                float4 a0 = ar4[blk * 4u + 0u];
                float4 a1 = ar4[blk * 4u + 1u];
                float4 a2 = ar4[blk * 4u + 2u];
                float4 a3 = ar4[blk * 4u + 3u];
                uint bx = bw.x, by = bw.y;
                float loc = 0.0f;
                loc = fma(kE2M1Lut[bx & 0xFu], a0.x, fma(kE2M1Lut[(bx >> 4) & 0xFu], a0.y, fma(kE2M1Lut[(bx >> 8) & 0xFu], a0.z, fma(kE2M1Lut[(bx >> 12) & 0xFu], a0.w, loc))));
                loc = fma(kE2M1Lut[(bx >> 16) & 0xFu], a1.x, fma(kE2M1Lut[(bx >> 20) & 0xFu], a1.y, fma(kE2M1Lut[(bx >> 24) & 0xFu], a1.z, fma(kE2M1Lut[(bx >> 28) & 0xFu], a1.w, loc))));
                loc = fma(kE2M1Lut[by & 0xFu], a2.x, fma(kE2M1Lut[(by >> 4) & 0xFu], a2.y, fma(kE2M1Lut[(by >> 8) & 0xFu], a2.z, fma(kE2M1Lut[(by >> 12) & 0xFu], a2.w, loc))));
                loc = fma(kE2M1Lut[(by >> 16) & 0xFu], a3.x, fma(kE2M1Lut[(by >> 20) & 0xFu], a3.y, fma(kE2M1Lut[(by >> 24) & 0xFu], a3.z, fma(kE2M1Lut[(by >> 28) & 0xFu], a3.w, loc))));
                total_lane = fma(loc, bs, total_lane);
            }
        }
    }
    float total = simd_sum(total_lane);
    if (lane == 0u) {
        float xt = float(bfloat(total));
        float w0 = float(sconv_w[long(d) * 4 + 0]);
        float w1 = float(sconv_w[long(d) * 4 + 1]);
        float w2 = float(sconv_w[long(d) * 4 + 2]);
        float w3 = float(sconv_w[long(d) * 4 + 3]);
        const float inv_sqrt5 = 0.44721359549995793f;
        float s0 = float(state[0 * long(p.D) + long(d)]);
        float s1 = float(state[1 * long(p.D) + long(d)]);
        float s2 = float(state[2 * long(p.D) + long(d)]);
        bfloat y = bfloat((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        state[0 * long(p.D) + long(d)] = bfloat(s1);
        state[1 * long(p.D) + long(d)] = bfloat(s2);
        state[2 * long(p.D) + long(d)] = bfloat(xt);
        if (p.add_prev == 0u) {
            stack_slot[d] = bfloat(float(attn_out[d]) + float(y));
        } else {
            bfloat tmp = bfloat(float(stack_slot[d]) + float(attn_out[d]));
            stack_slot[d] = bfloat(float(tmp) + float(y));
        }
    }
}

kernel void moe_mxfp8_w2_sconv_stack_t1_kernel(
    device const float* act_in      [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w2_e4m3     [[buffer(2)]],
    device const uchar* w2_scale    [[buffer(3)]],
    device const bfloat* sconv_w    [[buffer(4)]],
    device bfloat* state            [[buffer(5)]],
    device const bfloat* attn_out   [[buffer(6)]],
    device bfloat* stack_slot       [[buffer(7)]],
    constant MoeW2SconvParams& p    [[buffer(8)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint d = tgid * 4u + sg_id;
    if (d >= p.D) return;

    long scale_I = long(p.inter / 32u);
    float total = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        int expert = topk_ids[k];
        long row_idx = long(expert) * long(p.D) + long(d);
        device const uchar* w2r = w2_e4m3 + row_idx * long(p.inter);
        device const uchar* s2r = w2_scale + row_idx * scale_I;
        device const float* ar = act_in + long(k) * long(p.inter);

        float acc = 0.0f;
        for (uint blk = lane; blk < uint(scale_I); blk += 32u) {
            float bs = ue8m0_to_f32(s2r[blk]);
            device const uint2* wb = reinterpret_cast<device const uint2*>(w2r + long(blk) * 32);
            device const float4* ab = reinterpret_cast<device const float4*>(ar + long(blk) * 32);
            float loc = 0.0f;
            for (uint n = 0; n < 4u; ++n) {
                float4 aa = ab[n * 2u];
                float4 bb = ab[n * 2u + 1u];
                uint2 wq = wb[n];
                loc = fma(kE4M3Lut[wq.x & 0xFFu], aa.x, fma(kE4M3Lut[(wq.x >> 8) & 0xFFu], aa.y, fma(kE4M3Lut[(wq.x >> 16) & 0xFFu], aa.z, fma(kE4M3Lut[(wq.x >> 24) & 0xFFu], aa.w, loc))));
                loc = fma(kE4M3Lut[wq.y & 0xFFu], bb.x, fma(kE4M3Lut[(wq.y >> 8) & 0xFFu], bb.y, fma(kE4M3Lut[(wq.y >> 16) & 0xFFu], bb.z, fma(kE4M3Lut[(wq.y >> 24) & 0xFFu], bb.w, loc))));
            }
            acc = fma(loc, bs, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) total += acc;
    }
    if (lane == 0u) {
        float xt = float(bfloat(total));
        float w0 = float(sconv_w[long(d) * 4 + 0]);
        float w1 = float(sconv_w[long(d) * 4 + 1]);
        float w2 = float(sconv_w[long(d) * 4 + 2]);
        float w3 = float(sconv_w[long(d) * 4 + 3]);
        const float inv_sqrt5 = 0.44721359549995793f;
        float s0 = float(state[0 * long(p.D) + long(d)]);
        float s1 = float(state[1 * long(p.D) + long(d)]);
        float s2 = float(state[2 * long(p.D) + long(d)]);
        bfloat y = bfloat((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        state[0 * long(p.D) + long(d)] = bfloat(s1);
        state[1 * long(p.D) + long(d)] = bfloat(s2);
        state[2 * long(p.D) + long(d)] = bfloat(xt);
        if (p.add_prev == 0u) {
            stack_slot[d] = bfloat(float(attn_out[d]) + float(y));
        } else {
            bfloat tmp = bfloat(float(stack_slot[d]) + float(attn_out[d]));
            stack_slot[d] = bfloat(float(tmp) + float(y));
        }
    }
}

kernel void attention_fp8_verify_shared_splitk_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_fp8 [[buffer(1)]],
    device const uchar* v_cache_fp8 [[buffer(2)]],
    device const float* k_scale_fp8 [[buffer(3)]],
    device const float* v_scale_fp8 [[buffer(4)]],
    device const bfloat* rel_logits [[buffer(5)]],
    device float2* part_ml          [[buffer(6)]],
    device float* part_acc          [[buffer(7)]],
    constant AttnSplitKParams& p    [[buffer(8)]],
    device const int* block_table   [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa == 0u || gqa > 4u || p.T == 0u || p.T > 8u) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    uint k_end_max = p.start_pos + p.T;
    uint chunk = (k_end_max + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    if (ks_pos >= ke_pos) {
        if (sg < p.T && lane == 0u) {
            for (uint g = 0u; g < gqa; ++g) {
                uint h = kv_h * gqa + g;
                long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_ml[base_sp] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    float qv[4][4];
    float acc[4][4];
    float m_val[4];
    float l_val[4];
    device const bfloat* r_ptr[4];
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            device const bfloat* q_ptr = Q + (long(sg) * long(p.n_heads) + long(h)) * 128L;
            qv[g][0] = float(q_ptr[lane]);
            qv[g][1] = float(q_ptr[lane + 32u]);
            qv[g][2] = float(q_ptr[lane + 64u]);
            qv[g][3] = float(q_ptr[lane + 96u]);
            acc[g][0] = 0.0f;
            acc[g][1] = 0.0f;
            acc[g][2] = 0.0f;
            acc[g][3] = 0.0f;
            m_val[g] = -INFINITY;
            l_val[g] = 0.0f;
            r_ptr[g] = rel_logits + (long(sg) * long(p.n_heads) + long(h)) * long(p.rel_extent);
        }
    }

    threadgroup half k_tg[16][128];
    threadgroup half v_tg[16][128];
    threadgroup float ks_tg[16];
    threadgroup float vs_tg[16];

    uint r = tid >> 4;
    uint c0 = (tid & 15u) << 3;
    uint q_pos = p.start_pos + sg;

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 16u) {
        uint tile_len = min(16u, ke_pos - kp0);
        if (r < tile_len) {
            uint kp = kp0 + r;
            long phys = long(block_table[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            if (c0 == 0u) {
                ks_tg[r] = k_scale_fp8[sc_idx];
                vs_tg[r] = v_scale_fp8[sc_idx];
            }
            device const uchar* kp_ptr = k_cache_fp8 + sc_idx * 128L + long(c0);
            device const uchar* vp_ptr = v_cache_fp8 + sc_idx * 128L + long(c0);
            for (uint c = 0u; c < 8u; ++c) {
                k_tg[r][c0 + c] = half(e4m3_to_f32(kp_ptr[c]));
                v_tg[r][c0 + c] = half(e4m3_to_f32(vp_ptr[c]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < p.T) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kp = kp0 + j;
                if (kp > q_pos) break;
                float k0 = float(k_tg[j][lane]);
                float k1 = float(k_tg[j][lane + 32u]);
                float k2 = float(k_tg[j][lane + 64u]);
                float k3 = float(k_tg[j][lane + 96u]);
                float v0 = float(v_tg[j][lane]);
                float v1 = float(v_tg[j][lane + 32u]);
                float v2 = float(v_tg[j][lane + 64u]);
                float v3 = float(v_tg[j][lane + 96u]);
                float ks_j = ks_tg[j] * inv_sqrt_d;
                float vs_j = vs_tg[j];
                uint dist = q_pos - kp;
                for (uint g = 0u; g < gqa; ++g) {
                    float dot = fma(qv[g][0], k0, 0.0f);
                    dot = fma(qv[g][1], k1, dot);
                    dot = fma(qv[g][2], k2, dot);
                    dot = fma(qv[g][3], k3, dot);
                    dot = simd_sum(dot) * ks_j;
                    if (dist < p.rel_extent) {
                        dot += float(r_ptr[g][dist]);
                    }
                    float m_new = max(m_val[g], dot);
                    float alpha = (l_val[g] > 0.0f) ? exp(m_val[g] - m_new) : 0.0f;
                    float pr = exp(dot - m_new);
                    float pvs = pr * vs_j;
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pvs * v0;
                    acc[g][1] = acc[g][1] * alpha + pvs * v1;
                    acc[g][2] = acc[g][2] * alpha + pvs * v2;
                    acc[g][3] = acc[g][3] * alpha + pvs * v3;
                    m_val[g] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            if (lane == 0u) {
                part_ml[base_sp] = float2(m_val[g], l_val[g]);
            }
            device float* pa = part_acc + base_sp * 128L;
            pa[lane] = acc[g][0];
            pa[lane + 32u] = acc[g][1];
            pa[lane + 64u] = acc[g][2];
            pa[lane + 96u] = acc[g][3];
        }
    }
}

kernel void attention_local_verify_shared_splitk_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* rel_logits [[buffer(3)]],
    device float2* part_ml          [[buffer(4)]],
    device float* part_acc          [[buffer(5)]],
    constant AttnSplitKParams& p    [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa == 0u || gqa > 4u || p.T == 0u || p.T > 8u) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    uint k_start_min = (p.start_pos + 1u > p.window_size) ? (p.start_pos + 1u - p.window_size) : 0u;
    uint k_end_max = p.start_pos + p.T;
    uint total_k = (k_end_max > k_start_min) ? (k_end_max - k_start_min) : 0u;
    uint chunk = (total_k + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = k_start_min + sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    if (ks_pos >= ke_pos) {
        if (sg < p.T && lane == 0u) {
            for (uint g = 0u; g < gqa; ++g) {
                uint h = kv_h * gqa + g;
                long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_ml[base_sp] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    float qv[4][4];
    float acc[4][4];
    float m_val[4];
    float l_val[4];
    device const bfloat* r_ptr[4];
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            device const bfloat* q_ptr = Q + (long(sg) * long(p.n_heads) + long(h)) * 128L;
            qv[g][0] = float(q_ptr[lane]);
            qv[g][1] = float(q_ptr[lane + 32u]);
            qv[g][2] = float(q_ptr[lane + 64u]);
            qv[g][3] = float(q_ptr[lane + 96u]);
            acc[g][0] = 0.0f;
            acc[g][1] = 0.0f;
            acc[g][2] = 0.0f;
            acc[g][3] = 0.0f;
            m_val[g] = -INFINITY;
            l_val[g] = 0.0f;
            r_ptr[g] = rel_logits + (long(sg) * long(p.n_heads) + long(h)) * long(p.rel_extent);
        }
    }

    threadgroup bfloat k_tg[16][128];
    threadgroup bfloat v_tg[16][128];

    uint r = tid >> 4;
    uint c0 = (tid & 15u) << 3;
    uint q_pos = p.start_pos + sg;
    uint q_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    long kv_stride = long(p.n_kv_heads) * 128L;

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 16u) {
        uint tile_len = min(16u, ke_pos - kp0);
        if (r < tile_len) {
            uint kp = kp0 + r;
            uint slot = kp % p.cache_cap;
            device const bfloat* kp_ptr = k_cache + long(slot) * kv_stride + long(kv_h) * 128L + long(c0);
            device const bfloat* vp_ptr = v_cache + long(slot) * kv_stride + long(kv_h) * 128L + long(c0);
            for (uint c = 0u; c < 8u; ++c) {
                k_tg[r][c0 + c] = kp_ptr[c];
                v_tg[r][c0 + c] = vp_ptr[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < p.T) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kp = kp0 + j;
                if (kp < q_start) continue;
                if (kp > q_pos) break;
                float k0 = float(k_tg[j][lane]);
                float k1 = float(k_tg[j][lane + 32u]);
                float k2 = float(k_tg[j][lane + 64u]);
                float k3 = float(k_tg[j][lane + 96u]);
                float v0 = float(v_tg[j][lane]);
                float v1 = float(v_tg[j][lane + 32u]);
                float v2 = float(v_tg[j][lane + 64u]);
                float v3 = float(v_tg[j][lane + 96u]);
                uint dist = q_pos - kp;
                for (uint g = 0u; g < gqa; ++g) {
                    float dot = fma(qv[g][0], k0, 0.0f);
                    dot = fma(qv[g][1], k1, dot);
                    dot = fma(qv[g][2], k2, dot);
                    dot = fma(qv[g][3], k3, dot);
                    dot = simd_sum(dot) * inv_sqrt_d;
                    if (dist < p.rel_extent) {
                        dot += float(r_ptr[g][dist]);
                    }
                    float m_new = max(m_val[g], dot);
                    float alpha = (l_val[g] > 0.0f) ? exp(m_val[g] - m_new) : 0.0f;
                    float pr = exp(dot - m_new);
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pr * v0;
                    acc[g][1] = acc[g][1] * alpha + pr * v1;
                    acc[g][2] = acc[g][2] * alpha + pr * v2;
                    acc[g][3] = acc[g][3] * alpha + pr * v3;
                    m_val[g] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            if (lane == 0u) {
                part_ml[base_sp] = float2(m_val[g], l_val[g]);
            }
            device float* pa = part_acc + base_sp * 128L;
            pa[lane] = acc[g][0];
            pa[lane + 32u] = acc[g][1];
            pa[lane + 64u] = acc[g][2];
            pa[lane + 96u] = acc[g][3];
        }
    }
}


struct AttnBatchSplitKParams {
    uint T;
    uint cache_cap;
    uint is_local;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint rel_extent;
    uint num_splits;
    uint n_seq;
    uint max_blocks_per_seq;
    uint _pad;
    uint slots[64];
    uint positions[64];
};

kernel void attention_fp8_reduce_batched_kernel(
    device const float2* part_ml       [[buffer(0)]],
    device const float* part_acc       [[buffer(1)]],
    device const bfloat* gate          [[buffer(2)]],
    device const bfloat* sinks         [[buffer(3)]],
    device bfloat* out                 [[buffer(4)]],
    constant AttnBatchSplitKParams& p  [[buffer(5)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint b = tgid.z;
    if (h >= p.n_heads || t >= p.T || b >= p.n_seq) return;

    long tok_idx = long(b) * long(p.T) + long(t);
    float m_val = float(sinks[tok_idx * long(p.n_heads) + long(h)]);
    float l_val = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    long base = (tok_idx * long(p.n_heads) + long(h)) * long(p.num_splits);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[base + long(sp)];
        if (ml.y <= 0.0f) continue;
        float m_new = max(m_val, ml.x);
        float c1 = exp(m_val - m_new);
        float c2 = exp(ml.x - m_new);
        device const float* pa = part_acc + (base + long(sp)) * long(p.head_dim);
        l_val = l_val * c1 + ml.y * c2;
        a0 = a0 * c1 + pa[lane] * c2;
        a1 = a1 * c1 + pa[lane + 32u] * c2;
        a2 = a2 * c1 + pa[lane + 64u] * c2;
        a3 = a3 * c1 + pa[lane + 96u] * c2;
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    long h_off = (tok_idx * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const bfloat* g_ptr = gate + h_off;
    device bfloat* o_ptr = out + h_off;
    o_ptr[lane]       = bfloat(a0 * inv_l / (1.0f + exp(-float(g_ptr[lane]))));
    o_ptr[lane + 32u] = bfloat(a1 * inv_l / (1.0f + exp(-float(g_ptr[lane + 32u]))));
    o_ptr[lane + 64u] = bfloat(a2 * inv_l / (1.0f + exp(-float(g_ptr[lane + 64u]))));
    o_ptr[lane + 96u] = bfloat(a3 * inv_l / (1.0f + exp(-float(g_ptr[lane + 96u]))));
}

#if __METAL_VERSION__ >= 400
kernel void attention_fp8_verify_mpp_splitk_kernel(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache_fp8    [[buffer(1)]],
    device const uchar* v_cache_fp8    [[buffer(2)]],
    device const float* k_scale_fp8    [[buffer(3)]],
    device const float* v_scale_fp8    [[buffer(4)]],
    device const bfloat* rel_logits    [[buffer(5)]],
    device float2* part_ml             [[buffer(6)]],
    device float* part_acc             [[buffer(7)]],
    constant AttnBatchSplitKParams& p  [[buffer(8)]],
    device const int* block_tables     [[buffer(9)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    uint b = tgid.z;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || b >= p.n_seq) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    uint n_rows = p.T * gqa;
    if (gqa == 0u || n_rows == 0u || n_rows > 32u) return;

    uint start_pos = p.positions[b];
    uint s_id = p.slots[b];
    uint k_end_max = start_pos + p.T;
    uint chunk = (k_end_max + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    long tok_base = long(b) * long(p.T);

    if (ks_pos >= ke_pos) {
        if (tid < n_rows) {
            uint t = tid / gqa;
            uint g = tid % gqa;
            uint h = kv_h * gqa + g;
            long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            part_ml[base_sp] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];
    threadgroup float sKS[32];

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < n_rows) {
        uint t = r_load / gqa;
        uint g = r_load % gqa;
        uint h = kv_h * gqa + g;
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(
            Q + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * 128L + long(c_load));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            uint dst = r_load * 128u + c_load + i * 4u;
            sQ[dst + 0u] = half(float(v.x) * inv_sqrt_d);
            sQ[dst + 1u] = half(float(v.y) * inv_sqrt_d);
            sQ[dst + 2u] = half(float(v.z) * inv_sqrt_d);
            sQ[dst + 3u] = half(float(v.w) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 32u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 32u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    device const int* bt = block_tables + long(s_id) * long(p.max_blocks_per_seq);

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 32u) {
        uint n_kv = min(32u, ke_pos - kp0);
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(bt[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            if (c_load == 0u) sKS[r_load] = k_scale_fp8[sc_idx];
            device const uchar* kp_ptr = k_cache_fp8 + sc_idx * 128L + long(c_load);
            for (uint i = 0u; i < 32u; ++i) {
                sKV[r_load * 128u + c_load + i] = half(e4m3_to_f32(kp_ptr[i]));
            }
        } else {
            if (c_load == 0u) sKS[r_load] = 0.0f;
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < n_rows) {
                uint t = q_row / gqa;
                uint g = q_row % gqa;
                uint h = kv_h * gqa + g;
                uint qp = start_pos + t;
                device const bfloat* rp = rel_logits + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[8];
                float m_loc = -INFINITY;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 32u + j] * sKS[j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]);
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -INFINITY;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float l_old = sL[q_row];
                if (m_loc > -1e30f) {
                    float m_new = (l_old > 0.0f) ? max(m_old, m_loc) : m_loc;
                    float al = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                    float l_loc = 0.0f;
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp <= qp) {
                            float pr = exp(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * 32u + j] = half(pr);
                        } else {
                            sP[q_row * 32u + j] = 0.0h;
                        }
                    }
                    l_loc += simd_shuffle_xor(l_loc, 1u);
                    l_loc += simd_shuffle_xor(l_loc, 2u);
                    if (sub_c == 0u) {
                        sAlpha[q_row] = al;
                        sM[q_row] = m_new;
                        sL[q_row] = l_old * al + l_loc;
                    }
                } else {
                    for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                    if (sub_c == 0u) sAlpha[q_row] = 1.0f;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }

        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(bt[kp >> 6]) * 64L + long(kp & 63u);
            long sc_idx = phys * long(p.n_kv_heads) + long(kv_h);
            float vs = v_scale_fp8[sc_idx];
            device const uchar* vp_ptr = v_cache_fp8 + sc_idx * 128L + long(c_load);
            for (uint i = 0u; i < 32u; ++i) {
                sKV[r_load * 128u + c_load + i] = half(e4m3_to_f32(vp_ptr[i]) * vs);
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_rows) {
        uint t = tid / gqa;
        uint g = tid % gqa;
        uint h = kv_h * gqa + g;
        long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
        part_ml[base_sp] = float2(sM[tid], sL[tid]);
    }
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < n_rows) {
                uint t = r / gqa;
                uint g = r % gqa;
                uint h = kv_h * gqa + g;
                long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_acc[base_sp * 128L + long(d)] = cO[i];
            }
        }
    }
}

kernel void attention_local_verify_mpp_splitk_kernel(
    device const bfloat* Q             [[buffer(0)]],
    device const bfloat* k_cache       [[buffer(1)]],
    device const bfloat* v_cache       [[buffer(2)]],
    device const bfloat* rel_logits    [[buffer(3)]],
    device float2* part_ml             [[buffer(4)]],
    device float* part_acc             [[buffer(5)]],
    constant AttnBatchSplitKParams& p  [[buffer(6)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    uint b = tgid.z;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || b >= p.n_seq) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    uint n_rows = p.T * gqa;
    if (gqa == 0u || n_rows == 0u || n_rows > 32u) return;

    uint start_pos = p.positions[b];
    uint s_id = p.slots[b];
    uint k_start_min = (start_pos + 1u > p.window_size) ? (start_pos + 1u - p.window_size) : 0u;
    uint k_end_max = start_pos + p.T;
    uint total_k = (k_end_max > k_start_min) ? (k_end_max - k_start_min) : 0u;
    uint chunk = (total_k + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = k_start_min + sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    long tok_base = long(b) * long(p.T);

    if (ks_pos >= ke_pos) {
        if (tid < n_rows) {
            uint t = tid / gqa;
            uint g = tid % gqa;
            uint h = kv_h * gqa + g;
            long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            part_ml[base_sp] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < n_rows) {
        uint t = r_load / gqa;
        uint g = r_load % gqa;
        uint h = kv_h * gqa + g;
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(
            Q + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * 128L + long(c_load));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            uint dst = r_load * 128u + c_load + i * 4u;
            sQ[dst + 0u] = half(float(v.x) * inv_sqrt_d);
            sQ[dst + 1u] = half(float(v.y) * inv_sqrt_d);
            sQ[dst + 2u] = half(float(v.z) * inv_sqrt_d);
            sQ[dst + 3u] = half(float(v.w) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 32u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 32u) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    long kv_stride = long(p.n_kv_heads) * 128L;
    long slot_base = long(s_id) * long(p.cache_cap) * kv_stride;
    device const bfloat* k_slot = k_cache + slot_base;
    device const bfloat* v_slot = v_cache + slot_base;

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 32u) {
        uint n_kv = min(32u, ke_pos - kp0);
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(kp % p.cache_cap);
            device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(
                k_slot + phys * kv_stride + long(kv_h) * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(kp4[i]);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < n_rows) {
                uint t = q_row / gqa;
                uint g = q_row % gqa;
                uint h = kv_h * gqa + g;
                uint qp = start_pos + t;
                uint q_start = (qp + 1u > p.window_size) ? (qp + 1u - p.window_size) : 0u;
                device const bfloat* rp = rel_logits + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[8];
                float m_loc = -INFINITY;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_start && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]);
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -INFINITY;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float l_old = sL[q_row];
                if (m_loc > -1e30f) {
                    float m_new = (l_old > 0.0f) ? max(m_old, m_loc) : m_loc;
                    float al = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                    float l_loc = 0.0f;
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp >= q_start && kp <= qp) {
                            float pr = exp(vals[jj] - m_new);
                            l_loc += pr;
                            sP[q_row * 32u + j] = half(pr);
                        } else {
                            sP[q_row * 32u + j] = 0.0h;
                        }
                    }
                    l_loc += simd_shuffle_xor(l_loc, 1u);
                    l_loc += simd_shuffle_xor(l_loc, 2u);
                    if (sub_c == 0u) {
                        sAlpha[q_row] = al;
                        sM[q_row] = m_new;
                        sL[q_row] = l_old * al + l_loc;
                    }
                } else {
                    for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                    if (sub_c == 0u) sAlpha[q_row] = 1.0f;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }

        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys = long(kp % p.cache_cap);
            device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(
                v_slot + phys * kv_stride + long(kv_h) * 128L + long(c_load));
            for (uint i = 0u; i < 8u; ++i) {
                reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(vp4[i]);
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) reinterpret_cast<threadgroup half4*>(sKV + r_load * 128u + c_load)[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_rows) {
        uint t = tid / gqa;
        uint g = tid % gqa;
        uint h = kv_h * gqa + g;
        long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
        part_ml[base_sp] = float2(sM[tid], sL[tid]);
    }
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < n_rows) {
                uint t = r / gqa;
                uint g = r % gqa;
                uint h = kv_h * gqa + g;
                long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_acc[base_sp * 128L + long(d)] = cO[i];
            }
        }
    }
}

kernel void fp8_gemm_mpp64_kernel(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W8   [[buffer(1)]],
    device const float* Wsc  [[buffer(2)]],
    device bfloat* Y_bf      [[buffer(3)]],
    device float* Y_f32      [[buffer(4)]],
    constant GemvParams& p   [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_c = (tid & 3u) * 16u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + a_r;
        if (gm < p.M) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(k0 + a_c));
            for (uint i = 0u; i < 4u; ++i) {
                reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c)[i] = half4(xp[i]);
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c)[i] = half4(0.0h);
        }

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            if (gn < p.N) {
                device const uchar* wp = W8 + long(gn) * long(p.K) + long(k0 + b_c);
                for (uint i = 0u; i < 16u; ++i) {
                    sB[br * 64u + b_c + i] = half(kE4M3Lut[wp[i]]);
                }
            } else {
                for (uint i = 0u; i < 16u; ++i) sB[br * 64u + b_c + i] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gn = n0 + uint(idx[0]);
            uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                float val = cOut[i] * Wsc[gn];
                long off = long(gm) * long(p.N) + long(gn);
                if (p.out_fp32 != 0u) {
                    Y_f32[off] = val;
                } else {
                    Y_bf[off] = bfloat(val);
                }
            }
        }
    }
}
#endif


struct AttnPrepKVInt4SealParams {
    uint start_pos;
    uint first_sb_tok;
    uint num_sb;
    uint n_kv_heads;
    uint head_dim;
    float qk_clip;
    float eps;
};

kernel void attn_prep_kv_int4_seal16_kernel(
    device const bfloat* K_in           [[buffer(0)]],
    device const bfloat* V_in           [[buffer(1)]],
    device uchar* k_cache_int4          [[buffer(2)]],
    device uchar* v_cache_int4          [[buffer(3)]],
    device half* k_scale_int4           [[buffer(4)]],
    device half* v_scale_int4           [[buffer(5)]],
    device uchar* k_mu_int4             [[buffer(6)]],
    device uchar* v_mu_int4             [[buffer(7)]],
    device half* k_mu_scale             [[buffer(8)]],
    device half* v_mu_scale             [[buffer(9)]],
    constant AttnPrepKVInt4SealParams& p [[buffer(10)]],
    device const int* block_table       [[buffer(11)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint sb = tgid.y;
    if (h >= p.n_kv_heads || sb >= p.num_sb || tid >= 128u) return;

    uint t0 = p.first_sb_tok + sb * 16u;
    uint pos0 = p.start_pos + t0;
    long phys_blk = long(block_table[pos0 >> 6]);
    uint sub_in_blk = (pos0 >> 4) & 3u;
    long phys_sb = phys_blk * 4L + long(sub_in_blk);
    long phys_tok0 = phys_blk * 64L + long(pos0 & 63u);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    threadgroup float red_k[4];
    threadgroup float red_v[4];
    threadgroup uchar pack_k[128];
    threadgroup uchar pack_v[128];

    float k16[16];
    float v16[16];
    float sum_k = 0.0f;
    float sum_v = 0.0f;

    for (uint j = 0u; j < 16u; ++j) {
        long in_off = (long(t0 + j) * long(p.n_kv_heads) + long(h)) * 128L + long(tid);
        float kv = float(K_in[in_off]);
        float vv = float(V_in[in_off]);

        float ks_part = simd_sum(kv * kv);
        float vs_part = simd_sum(vv * vv);
        if (lane == 0u) {
            red_k[sg] = ks_part;
            red_v[sg] = vs_part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_sq = red_k[0] + red_k[1] + red_k[2] + red_k[3];
        float v_sq = red_v[0] + red_v[1] + red_v[2] + red_v[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_sc = min(1.0f, p.qk_clip / (sqrt(k_sq) + 1e-6f));
        float v_rstd = rsqrt(v_sq / 128.0f + p.eps);

        kv *= k_sc;
        vv *= v_rstd;
        k16[j] = kv;
        v16[j] = vv;
        sum_k += kv;
        sum_v += vv;
    }

    float mu_k = sum_k * 0.0625f;
    float mu_v = sum_v * 0.0625f;

    float mk_part = simd_max(fabs(mu_k));
    float mv_part = simd_max(fabs(mu_v));
    if (lane == 0u) {
        red_k[sg] = mk_part;
        red_v[sg] = mv_part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax_mk = max(max(red_k[0], red_k[1]), max(red_k[2], red_k[3]));
    float amax_mv = max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3]));
    half sc_mk_h = (amax_mk > 1e-8f) ? half(amax_mk / 7.0f) : half(0.0h);
    half sc_mv_h = (amax_mv > 1e-8f) ? half(amax_mv / 7.0f) : half(0.0h);
    float sc_mk = float(sc_mk_h);
    float sc_mv = float(sc_mv_h);
    int q_mk = (sc_mk > 0.0f) ? clamp(int(rint(mu_k / sc_mk)) + 8, 0, 15) : 8;
    int q_mv = (sc_mv > 0.0f) ? clamp(int(rint(mu_v / sc_mv)) + 8, 0, 15) : 8;
    float mu_hat_k = float(q_mk - 8) * sc_mk;
    float mu_hat_v = float(q_mv - 8) * sc_mv;

    pack_k[tid] = uchar(q_mk);
    pack_v[tid] = uchar(q_mv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long mu_idx = phys_sb * long(p.n_kv_heads) + long(h);
    if (tid == 0u) {
        k_mu_scale[mu_idx] = sc_mk_h;
        v_mu_scale[mu_idx] = sc_mv_h;
    }
    if (tid < 64u) {
        k_mu_int4[mu_idx * 64L + long(tid)] = pack_k[tid * 2u] | (pack_k[tid * 2u + 1u] << 4);
        v_mu_int4[mu_idx * 64L + long(tid)] = pack_v[tid * 2u] | (pack_v[tid * 2u + 1u] << 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 16u; ++j) {
        float ek = k16[j] - mu_hat_k;
        float ev = v16[j] - mu_hat_v;

        float ek_part = simd_max(fabs(ek));
        float ev_part = simd_max(fabs(ev));
        if (lane == 0u) {
            red_k[sg] = ek_part;
            red_v[sg] = ev_part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float amax_ek = max(max(red_k[0], red_k[1]), max(red_k[2], red_k[3]));
        float amax_ev = max(max(red_v[0], red_v[1]), max(red_v[2], red_v[3]));
        half sc_ek_h = (amax_ek > 1e-8f) ? half(amax_ek / 7.0f) : half(0.0h);
        half sc_ev_h = (amax_ev > 1e-8f) ? half(amax_ev / 7.0f) : half(0.0h);
        float sc_ek = float(sc_ek_h);
        float sc_ev = float(sc_ev_h);
        int q_ek = (sc_ek > 0.0f) ? clamp(int(rint(ek / sc_ek)) + 8, 0, 15) : 8;
        int q_ev = (sc_ev > 0.0f) ? clamp(int(rint(ev / sc_ev)) + 8, 0, 15) : 8;

        pack_k[tid] = uchar(q_ek);
        pack_v[tid] = uchar(q_ev);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        long tok_idx = (phys_tok0 + long(j)) * long(p.n_kv_heads) + long(h);
        if (tid == 0u) {
            k_scale_int4[tok_idx] = sc_ek_h;
            v_scale_int4[tok_idx] = sc_ev_h;
        }
        if (tid < 64u) {
            k_cache_int4[tok_idx * 64L + long(tid)] = pack_k[tid * 2u] | (pack_k[tid * 2u + 1u] << 4);
            v_cache_int4[tok_idx * 64L + long(tid)] = pack_v[tid * 2u] | (pack_v[tid * 2u + 1u] << 4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_prep_kv_int4_tok_kernel(
    device const bfloat* K_in     [[buffer(0)]],
    device const bfloat* V_in     [[buffer(1)]],
    device uchar* k_cache_int4    [[buffer(2)]],
    device uchar* v_cache_int4    [[buffer(3)]],
    device half* k_scale_int4     [[buffer(4)]],
    device half* v_scale_int4     [[buffer(5)]],
    device uchar* k_mu_int4       [[buffer(6)]],
    device uchar* v_mu_int4       [[buffer(7)]],
    device half* k_mu_scale       [[buffer(8)]],
    device half* v_mu_scale       [[buffer(9)]],
    constant AttnPrepKVParams& p  [[buffer(10)]],
    device const int* block_table [[buffer(11)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_kv_heads || t >= p.T) return;

    uint pos = p.start_pos + t;
    long phys_blk = long(block_table[pos >> 6]);
    long phys_tok = phys_blk * 64L + long(pos & 63u);
    long phys_sb = phys_blk * 4L + long((pos >> 4) & 3u);
    long mu_idx = phys_sb * long(p.n_kv_heads) + long(h);

    if ((pos & 15u) == 0u) {
        if (lane == 0u) {
            k_mu_scale[mu_idx] = half(0.0h);
            v_mu_scale[mu_idx] = half(0.0h);
        }
        k_mu_int4[mu_idx * 64L + long(lane)] = 0x88u;
        k_mu_int4[mu_idx * 64L + long(lane + 32u)] = 0x88u;
        v_mu_int4[mu_idx * 64L + long(lane)] = 0x88u;
        v_mu_int4[mu_idx * 64L + long(lane + 32u)] = 0x88u;
    }

    device const bfloat* kin = K_in + (long(t) * long(p.n_kv_heads) + long(h)) * 128L;
    device const bfloat* vin = V_in + (long(t) * long(p.n_kv_heads) + long(h)) * 128L;

    float kv[4], vv[4];
    float k_sq = 0.0f, v_sq = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        uint d = lane * 4u + i;
        kv[i] = float(kin[d]);
        vv[i] = float(vin[d]);
        k_sq += kv[i] * kv[i];
        v_sq += vv[i] * vv[i];
    }
    float k_sc = min(1.0f, p.qk_clip / (sqrt(simd_sum(k_sq)) + 1e-6f));
    float v_rstd = rsqrt(simd_sum(v_sq) / 128.0f + p.eps);

    float km = 0.0f, vm = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        kv[i] *= k_sc;
        vv[i] *= v_rstd;
        km = max(km, fabs(kv[i]));
        vm = max(vm, fabs(vv[i]));
    }
    float k_amax = simd_max(km);
    float v_amax = simd_max(vm);
    half ks_h = (k_amax > 1e-8f) ? half(k_amax / 7.0f) : half(0.0h);
    half vs_h = (v_amax > 1e-8f) ? half(v_amax / 7.0f) : half(0.0h);
    float ks = float(ks_h);
    float vs = float(vs_h);

    long tok_idx = phys_tok * long(p.n_kv_heads) + long(h);
    if (lane == 0u) {
        k_scale_int4[tok_idx] = ks_h;
        v_scale_int4[tok_idx] = vs_h;
    }
    int qk0 = (ks > 0.0f) ? clamp(int(rint(kv[0] / ks)) + 8, 0, 15) : 8;
    int qk1 = (ks > 0.0f) ? clamp(int(rint(kv[1] / ks)) + 8, 0, 15) : 8;
    int qk2 = (ks > 0.0f) ? clamp(int(rint(kv[2] / ks)) + 8, 0, 15) : 8;
    int qk3 = (ks > 0.0f) ? clamp(int(rint(kv[3] / ks)) + 8, 0, 15) : 8;
    int qv0 = (vs > 0.0f) ? clamp(int(rint(vv[0] / vs)) + 8, 0, 15) : 8;
    int qv1 = (vs > 0.0f) ? clamp(int(rint(vv[1] / vs)) + 8, 0, 15) : 8;
    int qv2 = (vs > 0.0f) ? clamp(int(rint(vv[2] / vs)) + 8, 0, 15) : 8;
    int qv3 = (vs > 0.0f) ? clamp(int(rint(vv[3] / vs)) + 8, 0, 15) : 8;

    k_cache_int4[tok_idx * 64L + long(lane * 2u)]      = uchar(qk0 | (qk1 << 4));
    k_cache_int4[tok_idx * 64L + long(lane * 2u + 1u)] = uchar(qk2 | (qk3 << 4));
    v_cache_int4[tok_idx * 64L + long(lane * 2u)]      = uchar(qv0 | (qv1 << 4));
    v_cache_int4[tok_idx * 64L + long(lane * 2u + 1u)] = uchar(qv2 | (qv3 << 4));
}

kernel void attention_int4_bms_prefill_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_i4  [[buffer(1)]],
    device const uchar* v_cache_i4  [[buffer(2)]],
    device const half* k_scale_i4   [[buffer(3)]],
    device const half* v_scale_i4   [[buffer(4)]],
    device const uchar* k_mu_i4     [[buffer(5)]],
    device const uchar* v_mu_i4     [[buffer(6)]],
    device const half* k_mu_sc      [[buffer(7)]],
    device const half* v_mu_sc      [[buffer(8)]],
    device const bfloat* rel_logits [[buffer(9)]],
    device const bfloat* gate       [[buffer(10)]],
    device const bfloat* sinks      [[buffer(11)]],
    device bfloat* out              [[buffer(12)]],
    constant AttnParams& p          [[buffer(13)]],
    device const int* block_table   [[buffer(14)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint t_base = tgid.y * 8u;
    if (kv_h >= p.n_kv_heads || t_base >= p.T) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa == 0u || gqa > 4u) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint t = t_base + sg;
    bool active = (t < p.T);
    uint q_pos = p.start_pos + t;
    uint k_end_max = p.start_pos + min(p.T, t_base + 8u);

    float qv[4][4];
    float acc[4][4];
    float m_val[4];
    float l_val[4];
    device const bfloat* r_ptr[4];
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    if (active) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            device const bfloat* q_ptr = Q + (long(t) * long(p.n_heads) + long(h)) * 128L;
            qv[g][0] = float(q_ptr[lane]);
            qv[g][1] = float(q_ptr[lane + 32u]);
            qv[g][2] = float(q_ptr[lane + 64u]);
            qv[g][3] = float(q_ptr[lane + 96u]);
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_val[g] = float(sinks[long(t) * long(p.n_heads) + long(h)]);
            l_val[g] = 1.0f;
            r_ptr[g] = rel_logits + (long(t) * long(p.n_heads) + long(h)) * long(p.rel_extent);
        }
    }

    threadgroup half k_tg[16][128];
    threadgroup half v_tg[16][128];

    uint r = tid >> 4;
    uint c0 = (tid & 15u) << 3;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 16u) {
        uint tile_len = min(16u, k_end_max - kp0);
        if (r < tile_len) {
            uint kp = kp0 + r;
            long phys_blk = long(block_table[kp >> 6]);
            long phys_tok = phys_blk * 64L + long(kp & 63u);
            long phys_sb = phys_blk * 4L + long((kp >> 4) & 3u);
            long tok_idx = phys_tok * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = phys_sb * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]);
            float vs = float(v_scale_i4[tok_idx]);
            float mks = float(k_mu_sc[mu_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(c0 >> 1);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(c0 >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(c0 >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(c0 >> 1);
            for (uint i = 0u; i < 4u; ++i) {
                uchar pk = kp_ptr[i], pv = vp_ptr[i], mk = kmp[i], mv = vmp[i];
                k_tg[r][c0 + i * 2u + 0u] = half(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                k_tg[r][c0 + i * 2u + 1u] = half(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
                v_tg[r][c0 + i * 2u + 0u] = half(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                v_tg[r][c0 + i * 2u + 1u] = half(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kp = kp0 + j;
                if (kp > q_pos) break;
                float k0 = float(k_tg[j][lane]), k1 = float(k_tg[j][lane + 32u]);
                float k2 = float(k_tg[j][lane + 64u]), k3 = float(k_tg[j][lane + 96u]);
                float v0 = float(v_tg[j][lane]), v1 = float(v_tg[j][lane + 32u]);
                float v2 = float(v_tg[j][lane + 64u]), v3 = float(v_tg[j][lane + 96u]);
                uint dist = q_pos - kp;
                for (uint g = 0u; g < gqa; ++g) {
                    float dot = fma(qv[g][0], k0, fma(qv[g][1], k1, fma(qv[g][2], k2, qv[g][3] * k3)));
                    dot = simd_sum(dot) * inv_sqrt_d;
                    if (dist < p.rel_extent) dot += float(r_ptr[g][dist]);
                    float m_new = max(m_val[g], dot);
                    float alpha = exp(m_val[g] - m_new);
                    float pr = exp(dot - m_new);
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pr * v0;
                    acc[g][1] = acc[g][1] * alpha + pr * v1;
                    acc[g][2] = acc[g][2] * alpha + pr * v2;
                    acc[g][3] = acc[g][3] * alpha + pr * v3;
                    m_val[g] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            float inv_l = 1.0f / l_val[g];
            long off = (long(t) * long(p.n_heads) + long(h)) * 128L;
            device const bfloat* gp = gate + off;
            device bfloat* op = out + off;
            op[lane]       = bfloat(acc[g][0] * inv_l / (1.0f + exp(-float(gp[lane]))));
            op[lane + 32u] = bfloat(acc[g][1] * inv_l / (1.0f + exp(-float(gp[lane + 32u]))));
            op[lane + 64u] = bfloat(acc[g][2] * inv_l / (1.0f + exp(-float(gp[lane + 64u]))));
            op[lane + 96u] = bfloat(acc[g][3] * inv_l / (1.0f + exp(-float(gp[lane + 96u]))));
        }
    }
}

kernel void attention_int4_bms_verify_shared_splitk_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_i4  [[buffer(1)]],
    device const uchar* v_cache_i4  [[buffer(2)]],
    device const half* k_scale_i4   [[buffer(3)]],
    device const half* v_scale_i4   [[buffer(4)]],
    device const uchar* k_mu_i4     [[buffer(5)]],
    device const uchar* v_mu_i4     [[buffer(6)]],
    device const half* k_mu_sc      [[buffer(7)]],
    device const half* v_mu_sc      [[buffer(8)]],
    device const bfloat* rel_logits [[buffer(9)]],
    device float2* part_ml          [[buffer(10)]],
    device float* part_acc          [[buffer(11)]],
    constant AttnSplitKParams& p    [[buffer(12)]],
    device const int* block_table   [[buffer(13)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    if (gqa == 0u || gqa > 4u || p.T == 0u || p.T > 8u) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    uint k_end_max = p.start_pos + p.T;
    uint chunk = (k_end_max + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    if (ks_pos >= ke_pos) {
        if (sg < p.T && lane == 0u) {
            for (uint g = 0u; g < gqa; ++g) {
                uint h = kv_h * gqa + g;
                long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_ml[base_sp] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    float qv[4][4], acc[4][4], m_val[4], l_val[4];
    device const bfloat* r_ptr[4];
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            device const bfloat* q_ptr = Q + (long(sg) * long(p.n_heads) + long(h)) * 128L;
            qv[g][0] = float(q_ptr[lane]);
            qv[g][1] = float(q_ptr[lane + 32u]);
            qv[g][2] = float(q_ptr[lane + 64u]);
            qv[g][3] = float(q_ptr[lane + 96u]);
            acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f;
            m_val[g] = -INFINITY;
            l_val[g] = 0.0f;
            r_ptr[g] = rel_logits + (long(sg) * long(p.n_heads) + long(h)) * long(p.rel_extent);
        }
    }

    threadgroup half k_tg[16][128];
    threadgroup half v_tg[16][128];

    uint r = tid >> 4;
    uint c0 = (tid & 15u) << 3;
    uint q_pos = p.start_pos + sg;

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 16u) {
        uint tile_len = min(16u, ke_pos - kp0);
        if (r < tile_len) {
            uint kp = kp0 + r;
            long phys_blk = long(block_table[kp >> 6]);
            long phys_tok = phys_blk * 64L + long(kp & 63u);
            long phys_sb = phys_blk * 4L + long((kp >> 4) & 3u);
            long tok_idx = phys_tok * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = phys_sb * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]);
            float vs = float(v_scale_i4[tok_idx]);
            float mks = float(k_mu_sc[mu_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(c0 >> 1);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(c0 >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(c0 >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(c0 >> 1);
            for (uint i = 0u; i < 4u; ++i) {
                uchar pk = kp_ptr[i], pv = vp_ptr[i], mk = kmp[i], mv = vmp[i];
                k_tg[r][c0 + i * 2u + 0u] = half(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                k_tg[r][c0 + i * 2u + 1u] = half(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
                v_tg[r][c0 + i * 2u + 0u] = half(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                v_tg[r][c0 + i * 2u + 1u] = half(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < p.T) {
            for (uint j = 0u; j < tile_len; ++j) {
                uint kp = kp0 + j;
                if (kp > q_pos) break;
                float k0 = float(k_tg[j][lane]), k1 = float(k_tg[j][lane + 32u]);
                float k2 = float(k_tg[j][lane + 64u]), k3 = float(k_tg[j][lane + 96u]);
                float v0 = float(v_tg[j][lane]), v1 = float(v_tg[j][lane + 32u]);
                float v2 = float(v_tg[j][lane + 64u]), v3 = float(v_tg[j][lane + 96u]);
                uint dist = q_pos - kp;
                for (uint g = 0u; g < gqa; ++g) {
                    float dot = fma(qv[g][0], k0, fma(qv[g][1], k1, fma(qv[g][2], k2, qv[g][3] * k3)));
                    dot = simd_sum(dot) * inv_sqrt_d;
                    if (dist < p.rel_extent) dot += float(r_ptr[g][dist]);
                    float m_new = max(m_val[g], dot);
                    float alpha = (l_val[g] > 0.0f) ? exp(m_val[g] - m_new) : 0.0f;
                    float pr = exp(dot - m_new);
                    l_val[g] = l_val[g] * alpha + pr;
                    acc[g][0] = acc[g][0] * alpha + pr * v0;
                    acc[g][1] = acc[g][1] * alpha + pr * v1;
                    acc[g][2] = acc[g][2] * alpha + pr * v2;
                    acc[g][3] = acc[g][3] * alpha + pr * v3;
                    m_val[g] = m_new;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg < p.T) {
        for (uint g = 0u; g < gqa; ++g) {
            uint h = kv_h * gqa + g;
            long base_sp = (long(sg) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            if (lane == 0u) part_ml[base_sp] = float2(m_val[g], l_val[g]);
            device float* pa = part_acc + base_sp * 128L;
            pa[lane] = acc[g][0]; pa[lane + 32u] = acc[g][1];
            pa[lane + 64u] = acc[g][2]; pa[lane + 96u] = acc[g][3];
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void attention_int4_bms_verify_mpp_splitk_kernel(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache_i4     [[buffer(1)]],
    device const uchar* v_cache_i4     [[buffer(2)]],
    device const half* k_scale_i4      [[buffer(3)]],
    device const half* v_scale_i4      [[buffer(4)]],
    device const uchar* k_mu_i4        [[buffer(5)]],
    device const uchar* v_mu_i4        [[buffer(6)]],
    device const half* k_mu_sc         [[buffer(7)]],
    device const half* v_mu_sc         [[buffer(8)]],
    device const bfloat* rel_logits    [[buffer(9)]],
    device float2* part_ml             [[buffer(10)]],
    device float* part_acc             [[buffer(11)]],
    constant AttnBatchSplitKParams& p  [[buffer(12)]],
    device const int* block_tables     [[buffer(13)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]])
{
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    uint b = tgid.z;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || b >= p.n_seq) return;

    uint gqa = p.n_heads / p.n_kv_heads;
    uint n_rows = p.T * gqa;
    if (gqa == 0u || n_rows == 0u || n_rows > 32u) return;

    uint start_pos = p.positions[b];
    uint s_id = p.slots[b];
    uint k_end_max = start_pos + p.T;
    uint chunk = (k_end_max + p.num_splits - 1u) / p.num_splits;
    uint ks_pos = sp * chunk;
    uint ke_pos = min(k_end_max, ks_pos + chunk);

    long tok_base = long(b) * long(p.T);

    if (ks_pos >= ke_pos) {
        if (tid < n_rows) {
            uint t = tid / gqa;
            uint g = tid % gqa;
            uint h = kv_h * gqa + g;
            long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
            part_ml[base_sp] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32], sL[32], sAlpha[32];

    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) * 32u;

    if (r_load < n_rows) {
        uint t = r_load / gqa;
        uint g = r_load % gqa;
        uint h = kv_h * gqa + g;
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(
            Q + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * 128L + long(c_load));
        for (uint i = 0u; i < 8u; ++i) {
            bfloat4 v = qp[i];
            uint dst = r_load * 128u + c_load + i * 4u;
            sQ[dst + 0u] = half(float(v.x) * inv_sqrt_d);
            sQ[dst + 1u] = half(float(v.y) * inv_sqrt_d);
            sQ[dst + 2u] = half(float(v.z) * inv_sqrt_d);
            sQ[dst + 3u] = half(float(v.w) * inv_sqrt_d);
        }
    } else {
        for (uint i = 0u; i < 32u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 32u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; sAlpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    device const int* bt = block_tables + long(s_id) * long(p.max_blocks_per_seq);

    for (uint kp0 = ks_pos; kp0 < ke_pos; kp0 += 32u) {
        uint n_kv = min(32u, ke_pos - kp0);
        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys_blk = long(bt[kp >> 6]);
            long phys_tok = phys_blk * 64L + long(kp & 63u);
            long phys_sb = phys_blk * 4L + long((kp >> 4) & 3u);
            long tok_idx = phys_tok * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = phys_sb * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]);
            float mks = float(k_mu_sc[mu_idx]);
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(c_load >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(c_load >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pk = kp_ptr[i], mk = kmp[i];
                sKV[r_load * 128u + c_load + i * 2u + 0u] = half(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                sKV[r_load * 128u + c_load + i * 2u + 1u] = half(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint q_row = tid >> 2;
            uint sub_c = tid & 3u;
            uint j0_s = sub_c * 8u;
            if (q_row < n_rows) {
                uint t = q_row / gqa;
                uint g = q_row % gqa;
                uint h = kv_h * gqa + g;
                uint qp = start_pos + t;
                device const bfloat* rp = rel_logits + ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[8];
                float m_loc = -INFINITY;
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 32u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]);
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -INFINITY;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_old = sM[q_row];
                float l_old = sL[q_row];
                if (m_loc > -1e30f) {
                    float m_new = (l_old > 0.0f) ? max(m_old, m_loc) : m_loc;
                    float al = (l_old > 0.0f) ? exp2((m_old - m_new) * 1.44269504f) : 0.0f;
                    float l_loc = 0.0f;
                    for (uint jj = 0u; jj < 8u; ++jj) {
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp <= qp) {
                            float pr = exp2((vals[jj] - m_new) * 1.44269504f);
                            l_loc += pr;
                            sP[q_row * 32u + j] = half(pr);
                        } else {
                            sP[q_row * 32u + j] = 0.0h;
                        }
                    }
                    l_loc += simd_shuffle_xor(l_loc, 1u);
                    l_loc += simd_shuffle_xor(l_loc, 2u);
                    if (sub_c == 0u) {
                        sAlpha[q_row] = al;
                        sM[q_row] = m_new;
                        sL[q_row] = l_old * al + l_loc;
                    }
                } else {
                    for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                    if (sub_c == 0u) sAlpha[q_row] = 1.0f;
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 32u + j0_s + jj] = 0.0h;
                if (sub_c == 0u) sAlpha[q_row] = 1.0f;
            }
        }

        if (r_load < n_kv) {
            uint kp = kp0 + r_load;
            long phys_blk = long(bt[kp >> 6]);
            long phys_tok = phys_blk * 64L + long(kp & 63u);
            long phys_sb = phys_blk * 4L + long((kp >> 4) & 3u);
            long tok_idx = phys_tok * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = phys_sb * long(p.n_kv_heads) + long(kv_h);
            float vs = float(v_scale_i4[tok_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(c_load >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(c_load >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pv = vp_ptr[i], mv = vmp[i];
                sKV[r_load * 128u + c_load + i * 2u + 0u] = half(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                sKV[r_load * 128u + c_load + i * 2u + 1u] = half(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[r_load * 128u + c_load + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < n_rows) {
        uint t = tid / gqa;
        uint g = tid % gqa;
        uint h = kv_h * gqa + g;
        long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
        part_ml[base_sp] = float2(sM[tid], sL[tid]);
    }
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < n_rows) {
                uint t = r / gqa;
                uint g = r % gqa;
                uint h = kv_h * gqa + g;
                long base_sp = ((tok_base + long(t)) * long(p.n_heads) + long(h)) * long(p.num_splits) + long(sp);
                part_acc[base_sp * 128L + long(d)] = cO[i];
            }
        }
    }
}
#endif

#if __METAL_VERSION__ >= 400
kernel void attention_int4_bms_prefill64_bk64_kernel(
    device const half* Q_half       [[buffer(0)]],
    device const uchar* k_cache_i4  [[buffer(1)]],
    device const uchar* v_cache_i4  [[buffer(2)]],
    device const half* k_scale_i4   [[buffer(3)]],
    device const half* v_scale_i4   [[buffer(4)]],
    device const uchar* k_mu_i4     [[buffer(5)]],
    device const uchar* v_mu_i4     [[buffer(6)]],
    device const half* k_mu_sc      [[buffer(7)]],
    device const half* v_mu_sc      [[buffer(8)]],
    device const bfloat* rel_logits [[buffer(9)]],
    device const bfloat* gate       [[buffer(10)]],
    device const bfloat* sinks      [[buffer(11)]],
    device bfloat* out              [[buffer(12)]],
    constant AttnParams& p          [[buffer(13)]],
    device const int* block_table   [[buffer(14)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 64u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(64u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    constexpr float kLog2E = 1.4426950408889634f;
    float inv_sqrt_d_log2e = rsqrt(float(p.head_dim)) * kLog2E;
    uint qp_min = p.start_pos + tg_t_base;
    uint k_end_max = qp_min + nt;

    threadgroup half sKV[64 * 128];
    threadgroup float sS[64 * 64];
    threadgroup half* sP = reinterpret_cast<threadgroup half*>(sS);
    threadgroup float* sAlpha = sS + 2048u;
    threadgroup uint* sNeed = reinterpret_cast<threadgroup uint*>(sS + 2112u);

    uint q_row = tid >> 2;
    uint sub_c = tid & 3u;
    uint j0_s = sub_c * 16u;
    float m_cur = (q_row < nt) ? (float(sinks[long(tg_t_base + q_row) * long(p.n_heads) + long(h)]) * kLog2E) : -1e30f;
    float l_cur = 1.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    device half* q_head = const_cast<device half*>(Q_half) + long(h) * long(p.T) * 128L;
    auto tQ_full = tensor<device half, dextents<int32_t, 2>, tensor_inline>(q_head, dextents<int32_t, 2>(128, int32_t(p.T)));
    auto tQ = tQ_full.slice(0, int32_t(tg_t_base));
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tS = tensor<threadgroup float, extents<int32_t, 64, 64>, tensor_inline>(sS, extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sP, extents<int32_t, 64, 64>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 64u) {
        uint n_kv = min(64u, k_end_max - kp0);
        long phys_blk = long(block_table[kp0 >> 6]);
        if (kv_r < n_kv) {
            long tok_idx = (phys_blk * 64L + long(kv_r)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long(kv_r >> 4)) * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]) * inv_sqrt_d_log2e;
            float mks = float(k_mu_sc[mu_idx]) * inv_sqrt_d_log2e;
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pk = kp_ptr[i], mk = kmp[i];
                sKV[kv_r * 128u + kv_c + i * 2u + 0u] = half(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                sKV[kv_r * 128u + kv_c + i * 2u + 1u] = half(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
            }
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half4 p_out[4];
        float al = 1.0f;
        bool row_rescaled = false;
        bool is_bulk = (n_kv == 64u) && (kp0 + 64u <= qp_min) && ((qp_min - (kp0 + 64u)) >= p.rel_extent);
        if (q_row < nt) {
            if (is_bulk) {
                threadgroup const float4* s4 = reinterpret_cast<threadgroup const float4*>(sS + q_row * 64u + j0_s);
                float4 v0 = s4[0], v1 = s4[1], v2 = s4[2], v3 = s4[3];
                float4 vmax = max(max(v0, v1), max(v2, v3));
                float m_loc = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float4 e0 = exp2(v0 - m_new);
                float4 e1 = exp2(v1 - m_new);
                float4 e2 = exp2(v2 - m_new);
                float4 e3 = exp2(v3 - m_new);
                float4 esum = (e0 + e1) + (e2 + e3);
                float l_loc = (esum.x + esum.y) + (esum.z + esum.w);
                p_out[0] = half4(e0); p_out[1] = half4(e1);
                p_out[2] = half4(e2); p_out[3] = half4(e3);
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            } else {
                uint qp = qp_min + q_row;
                device const bfloat* rp = rel_logits + (long(tg_t_base + q_row) * long(p.n_heads) + long(h)) * long(p.rel_extent);
                float vals[16];
                float m_loc = -1e30f;
                for (uint jj = 0u; jj < 16u; ++jj) {
                    uint j = j0_s + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp <= qp) {
                        float val = sS[q_row * 64u + j];
                        uint dist = qp - kp;
                        if (dist < p.rel_extent) val += float(rp[dist]) * kLog2E;
                        vals[jj] = val;
                        m_loc = max(m_loc, val);
                    } else {
                        vals[jj] = -1e30f;
                    }
                }
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
                m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
                float m_new = max(m_cur, m_loc);
                if (m_new > m_cur) {
                    al = exp2(m_cur - m_new);
                    row_rescaled = true;
                }
                float l_loc = 0.0f;
                for (uint q4 = 0u; q4 < 4u; ++q4) {
                    half4 ph = half4(0.0h);
                    for (uint c = 0u; c < 4u; ++c) {
                        uint jj = q4 * 4u + c;
                        uint j = j0_s + jj;
                        uint kp = kp0 + j;
                        if (j < n_kv && kp <= qp) {
                            float pr = exp2(vals[jj] - m_new);
                            l_loc += pr;
                            ph[c] = half(pr);
                        }
                    }
                    p_out[q4] = ph;
                }
                l_loc += simd_shuffle_xor(l_loc, 1u);
                l_loc += simd_shuffle_xor(l_loc, 2u);
                m_cur = m_new;
                l_cur = l_cur * al + l_loc;
            }
        } else {
            for (uint q4 = 0u; q4 < 4u; ++q4) p_out[q4] = half4(0.0h);
        }
        uint sg_need = simd_any(row_rescaled) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half4* sp4 = reinterpret_cast<threadgroup half4*>(sP + q_row * 64u + j0_s);
        for (uint q4 = 0u; q4 < 4u; ++q4) sp4[q4] = p_out[q4];
        if (sub_c == 0u) sAlpha[q_row] = al;
        if (lane == 0u) sNeed[sg_id] = sg_need;

        if (kv_r < n_kv) {
            long tok_idx = (phys_blk * 64L + long(kv_r)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long(kv_r >> 4)) * long(p.n_kv_heads) + long(kv_h);
            float vs = float(v_scale_i4[tok_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pv = vp_ptr[i], mv = vmp[i];
                sKV[kv_r * 128u + kv_c + i * 2u + 0u] = half(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                sKV[kv_r * 128u + kv_c + i * 2u + 1u] = half(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        } else {
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sKV + kv_r * 128u + kv_c);
            for (uint i = 0u; i < 8u; ++i) dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sNeed[0] | sNeed[1] | sNeed[2] | sNeed[3] | sNeed[4] | sNeed[5] | sNeed[6] | sNeed[7]) != 0u) {
            for (uint i = 0u; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sAlpha[uint(idx[1])];
                }
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sub_c == 0u) sAlpha[q_row] = l_cur;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sAlpha[r] * (1.0f + exp(-gv))));
            }
        }
    }
}
#endif

kernel void attention_int4_bms_prefill4_kernel(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache_i4  [[buffer(1)]],
    device const uchar* v_cache_i4  [[buffer(2)]],
    device const half* k_scale_i4   [[buffer(3)]],
    device const half* v_scale_i4   [[buffer(4)]],
    device const uchar* k_mu_i4     [[buffer(5)]],
    device const uchar* v_mu_i4     [[buffer(6)]],
    device const half* k_mu_sc      [[buffer(7)]],
    device const half* v_mu_sc      [[buffer(8)]],
    device const bfloat* rel_logits [[buffer(9)]],
    device const bfloat* gate       [[buffer(10)]],
    device const bfloat* sinks      [[buffer(11)]],
    device bfloat* out              [[buffer(12)]],
    constant AttnParams& p          [[buffer(13)]],
    device const int* block_table   [[buffer(14)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint tg_t_base = tgid.y * 16u;
    if (h >= p.n_heads || tg_t_base >= p.T) return;
    uint nt = min(16u, p.T - tg_t_base);
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    float inv_sqrt_d = rsqrt(float(p.head_dim));
    uint k_end_max = p.start_pos + tg_t_base + nt;

#if __METAL_VERSION__ >= 400
    threadgroup half sQ[16 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[16 * 32];
    threadgroup half sP[16 * 32];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = half(v.x);
            sQ[base + 1u] = half(v.y);
            sQ[base + 2u] = half(v.z);
            sQ[base + 3u] = half(v.w);
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) sQ[r_load * 128u + c_load + i] = 0.0h;
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, 128, 16>, tensor_inline>(sQ, extents<int32_t, 128, 16>());
    auto tK = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());
    auto tS = tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline>(sS, extents<int32_t, 32, 16>());
    auto tP = tensor<threadgroup half, extents<int32_t, 32, 16>, tensor_inline>(sP, extents<int32_t, 32, 16>());
    auto tV = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sKV, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(16, 32, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(16, 128, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys_blk = long(block_table[kp >> 6]);
            long tok_idx = (phys_blk * 64L + long(kp & 63u)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long((kp >> 4) & 3u)) * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]) * inv_sqrt_d;
            float mks = float(k_mu_sc[mu_idx]) * inv_sqrt_d;
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pk = kp_ptr[i], mk = kmp[i];
                sKV[kv_r * 128u + kv_c + i * 2u + 0u] = half(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                sKV[kv_r * 128u + kv_c + i * 2u + 1u] = half(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = half(pr);
                } else {
                    sP[tid * 32u + j] = 0.0h;
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) sP[tid * 32u + j] = 0.0h;
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys_blk = long(block_table[kp >> 6]);
            long tok_idx = (phys_blk * 64L + long(kp & 63u)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long((kp >> 4) & 3u)) * long(p.n_kv_heads) + long(kv_h);
            float vs = float(v_scale_i4[tok_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pv = vp_ptr[i], mv = vmp[i];
                sKV[kv_r * 128u + kv_c + i * 2u + 0u] = half(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                sKV[kv_r * 128u + kv_c + i * 2u + 1u] = half(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 128u + kv_c + i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint d = uint(idx[0]);
            if (r < nt) {
                uint tt = tg_t_base + r;
                long off = (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(d);
                float gv = float(gate[off]);
                out[off] = bfloat(cO[i] / (sL[r] * (1.0f + exp(-gv))));
            }
        }
    }
#else
    threadgroup bfloat sQ[16 * 128];
    threadgroup bfloat sKV[32 * 132];
    threadgroup float sS[16 * 32];
    threadgroup bfloat sP[16 * 32];
    threadgroup float sO[16 * 128];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sAlpha[16];

    uint r_load = tid >> 3;
    uint c_load = (tid & 7u) * 16u;

    if (r_load < nt) {
        device const bfloat4* qp = reinterpret_cast<device const bfloat4*>(Q + (long(tg_t_base + r_load) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load));
        for (uint i = 0u; i < 4u; ++i) {
            bfloat4 v = qp[i];
            uint base = r_load * 128u + c_load + i * 4u;
            sQ[base + 0u] = v.x;
            sQ[base + 1u] = v.y;
            sQ[base + 2u] = v.z;
            sQ[base + 3u] = v.w;
            sO[base + 0u] = 0.0f;
            sO[base + 1u] = 0.0f;
            sO[base + 2u] = 0.0f;
            sO[base + 3u] = 0.0f;
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            sQ[r_load * 128u + c_load + i] = bfloat(0.0f);
            sO[r_load * 128u + c_load + i] = 0.0f;
        }
    }
    if (tid < 16u) {
        sM[tid] = (tid < nt) ? float(sinks[long(tg_t_base + tid) * long(p.n_heads) + long(h)]) : -1e30f;
        sL[tid] = 1.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_r = (sg_id >> 1) * 8u;
    uint sg_c_s = (sg_id & 1u) * 16u;
    uint sg_c_o = (sg_id & 1u) * 64u;
    uint kv_r = tid >> 2;
    uint kv_c = (tid & 3u) * 32u;

    for (uint kp0 = 0u; kp0 < k_end_max; kp0 += 32u) {
        uint n_kv = min(32u, k_end_max - kp0);
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys_blk = long(block_table[kp >> 6]);
            long tok_idx = (phys_blk * 64L + long(kp & 63u)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long((kp >> 4) & 3u)) * long(p.n_kv_heads) + long(kv_h);
            float ks = float(k_scale_i4[tok_idx]) * inv_sqrt_d;
            float mks = float(k_mu_sc[mu_idx]) * inv_sqrt_d;
            device const uchar* kp_ptr = k_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* kmp = k_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pk = kp_ptr[i], mk = kmp[i];
                sKV[kv_r * 132u + kv_c + i * 2u + 0u] = bfloat(fma(float(int(pk & 0xFu) - 8), ks, float(int(mk & 0xFu) - 8) * mks));
                sKV[kv_r * 132u + kv_c + i * 2u + 1u] = bfloat(fma(float(int(pk >> 4) - 8), ks, float(int(mk >> 4) - 8) * mks));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> accS0(0.0f);
        simdgroup_matrix<float, 8, 8> accS1(0.0f);
        for (uint dd = 0u; dd < 128u; dd += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ma, mb0, mb1;
            simdgroup_load(ma, sQ + sg_r * 128u + dd, 128u);
            simdgroup_load(mb0, sKV + (sg_c_s + 0u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_load(mb1, sKV + (sg_c_s + 8u) * 132u + dd, 132u, ulong2(0), true);
            simdgroup_multiply_accumulate(accS0, ma, mb0, accS0);
            simdgroup_multiply_accumulate(accS1, ma, mb1, accS1);
        }
        simdgroup_store(accS0, sS + sg_r * 32u + sg_c_s, 32u);
        simdgroup_store(accS1, sS + sg_r * 32u + sg_c_s + 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < nt) {
            uint qp = p.start_pos + tg_t_base + tid;
            device const bfloat* rp = rel_logits + (long(tg_t_base + tid) * long(p.n_heads) + long(h)) * long(p.rel_extent);
            float m_old = sM[tid];
            float m_new = m_old;
            for (uint j = 0u; j < n_kv; ++j) {
                uint kp = kp0 + j;
                if (kp <= qp) {
                    float val = sS[tid * 32u + j];
                    uint dist = qp - kp;
                    if (dist < p.rel_extent) val += float(rp[dist]);
                    sS[tid * 32u + j] = val;
                    m_new = max(m_new, val);
                }
            }
            float al = exp(m_old - m_new);
            sAlpha[tid] = al;
            sM[tid] = m_new;
            float l_new = sL[tid] * al;
            for (uint j = 0u; j < 32u; ++j) {
                uint kp = kp0 + j;
                if (j < n_kv && kp <= qp) {
                    float pr = exp(sS[tid * 32u + j] - m_new);
                    l_new += pr;
                    sP[tid * 32u + j] = bfloat(pr);
                } else {
                    sP[tid * 32u + j] = bfloat(0.0f);
                }
            }
            sL[tid] = l_new;
        } else if (tid < 16u) {
            sAlpha[tid] = 1.0f;
            for (uint j = 0u; j < 32u; ++j) sP[tid * 32u + j] = bfloat(0.0f);
        }
        if (kv_r < n_kv) {
            uint kp = kp0 + kv_r;
            long phys_blk = long(block_table[kp >> 6]);
            long tok_idx = (phys_blk * 64L + long(kp & 63u)) * long(p.n_kv_heads) + long(kv_h);
            long mu_idx = (phys_blk * 4L + long((kp >> 4) & 3u)) * long(p.n_kv_heads) + long(kv_h);
            float vs = float(v_scale_i4[tok_idx]);
            float mvs = float(v_mu_sc[mu_idx]);
            device const uchar* vp_ptr = v_cache_i4 + tok_idx * 64L + long(kv_c >> 1);
            device const uchar* vmp = v_mu_i4 + mu_idx * 64L + long(kv_c >> 1);
            for (uint i = 0u; i < 16u; ++i) {
                uchar pv = vp_ptr[i], mv = vmp[i];
                sKV[kv_r * 132u + kv_c + i * 2u + 0u] = bfloat(fma(float(int(pv & 0xFu) - 8), vs, float(int(mv & 0xFu) - 8) * mvs));
                sKV[kv_r * 132u + kv_c + i * 2u + 1u] = bfloat(fma(float(int(pv >> 4) - 8), vs, float(int(mv >> 4) - 8) * mvs));
            }
        } else {
            for (uint i = 0u; i < 32u; ++i) sKV[kv_r * 132u + kv_c + i] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float al_r = sAlpha[r_load];
        for (uint i = 0u; i < 16u; ++i) {
            sO[r_load * 128u + c_load + i] *= al_r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint cc = 0u; cc < 64u; cc += 8u) {
            simdgroup_matrix<float, 8, 8> accO;
            simdgroup_load(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
            for (uint jj = 0u; jj < 32u; jj += 8u) {
                simdgroup_matrix<bfloat, 8, 8> mp, mv;
                simdgroup_load(mp, sP + sg_r * 32u + jj, 32u);
                simdgroup_load(mv, sKV + jj * 132u + sg_c_o + cc, 132u);
                simdgroup_multiply_accumulate(accO, mp, mv, accO);
            }
            simdgroup_store(accO, sO + sg_r * 128u + sg_c_o + cc, 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_load < nt) {
        uint tt = tg_t_base + r_load;
        float inv_l = 1.0f / sL[r_load];
        device const bfloat* gp = gate + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        device bfloat* op = out + (long(tt) * long(p.n_heads) + long(h)) * long(p.head_dim) + long(c_load);
        for (uint i = 0u; i < 16u; ++i) {
            float gv = float(gp[i]);
            op[i] = bfloat(sO[r_load * 128u + c_load + i] * inv_l / (1.0f + exp(-gv)));
        }
    }
#endif
}
