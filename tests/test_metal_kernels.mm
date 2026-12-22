#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>
#include "../src/safetensors.hpp"
#include "models/qwen4/loop_sidecar.hpp"
#include "../src/sampling.hpp"
#include "../src/exl3_format.hpp"
#include "metal/metal_smallbox.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/mtp_shortlist.hpp"
#include <random>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float e4m3_ref(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0) ? (mant / 8.0f) * std::ldexp(1.0f, -6)
                         : (1.0f + mant / 8.0f) * std::ldexp(1.0f, exp - 7);
    return sign ? -v : v;
}

static float ue8m0_ref(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    uint32_t bits = (uint32_t)e << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

struct MetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;

    bool init() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
        q = [dev newCommandQueue];
        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = dispatch_data_create(
            kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        lib = [dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                 length:kMetalSourceLen
                                               encoding:NSUTF8StringEncoding];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
#endif
        if (!lib) {
            fprintf(stderr, "Metal library error: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return false;
        }
        return true;
    }

    id<MTLComputePipelineState> pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "Missing Metal kernel: %s\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "PSO error (%s): %s\n", name, err ? err.localizedDescription.UTF8String : "unknown");
        }
        return p;
    }

    id<MTLComputePipelineState> pso_const_u32(const char* name, uint32_t const0) {
        MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&const0 type:MTLDataTypeUInt atIndex:0];
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
        if (!fn) {
            fprintf(stderr, "Missing Metal kernel (%s, const0=%u): %s\n",
                    name, const0, err ? err.localizedDescription.UTF8String : "unknown");
            return nil;
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "PSO error (%s, const0=%u): %s\n",
                    name, const0, err ? err.localizedDescription.UTF8String : "unknown");
        }
        return p;
    }

    id<MTLBuffer> buf(size_t nbytes, const void* init_data = nullptr) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(16, nbytes) options:MTLResourceStorageModeShared];
        if (init_data && nbytes > 0) memcpy(b.contents, init_data, nbytes);
        else memset(b.contents, 0, std::max<size_t>(16, nbytes));
        return b;
    }

    bool run_cb(id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted && cb.error == nil;
    }
};

static MetalCtx g_ctx;

static void run_test(const char* name, void (*fn)()) {
    int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s\n", name);
    }
}

static void test_rmsnorm_and_add() {
    auto p_rms = g_ctx.pso("rmsnorm_kernel");
    auto p_add = g_ctx.pso("add_bf16_kernel");
    EXPECT_TRUE(p_rms != nil && p_add != nil);

    const uint32_t T = 2, D = 256;
    const float eps = 1e-6f;
    std::vector<uint16_t> x(T * D), w(D);
    for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(std::sin((float)i * 0.13f));
    for (uint32_t d = 0; d < D; ++d) w[d] = f32_to_bf16(0.5f + 0.5f * std::cos((float)d * 0.07f));

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bw = g_ctx.buf(w.size() * 2, w.data());
    auto by = g_ctx.buf(x.size() * 2);
    auto bsum = g_ctx.buf(x.size() * 2);

    struct RmsParams { uint32_t T; uint32_t D; float eps; } rp{T, D, eps};
    uint32_t N = T * D;

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_rms];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p_add];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:by offset:0 atIndex:1];
    [enc setBuffer:bsum offset:0 atIndex:2];
    [enc setBytes:&N length:sizeof(N) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* gy = (const uint16_t*)by.contents;
    const uint16_t* gs = (const uint16_t*)bsum.contents;
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        double ss = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            float v = bf16_to_f32(x[t * D + d]);
            ss += (double)v * v;
        }
        float rstd = 1.0f / std::sqrt((float)(ss / D) + eps);
        for (uint32_t d = 0; d < D; ++d) {
            float gv = bf16_to_f32(gy[t * D + d]);
            float sv = bf16_to_f32(gs[t * D + d]);
            EXPECT_TRUE(std::isfinite(gv) && std::isfinite(sv));
            float ref = bf16_to_f32(x[t * D + d]) * rstd * bf16_to_f32(w[d]);
            max_err = std::max(max_err, std::abs(gv - ref));
            float sref = bf16_to_f32(x[t * D + d]) + gv;
            max_err = std::max(max_err, std::abs(sv - sref));
        }
    }
    EXPECT_TRUE(max_err < 2e-2f);
}

static void test_sconv_static_and_dynamic() {
    auto p_st = g_ctx.pso("sconv_static_kernel");
    auto p_dy = g_ctx.pso("sconv_dynamic_kernel");
    EXPECT_TRUE(p_st != nil && p_dy != nil);

    const uint32_t T = 3, C = 128;
    std::vector<uint16_t> x(T * C), w(C * 4), st(3 * C, 0);
    for (uint32_t i = 0; i < T * C; ++i) x[i] = f32_to_bf16(std::sin((float)i * 0.11f));
    for (uint32_t i = 0; i < C * 4; ++i) w[i] = f32_to_bf16(0.25f * std::cos((float)i * 0.17f));

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bw = g_ctx.buf(w.size() * 2, w.data());
    auto bst = g_ctx.buf(st.size() * 2, st.data());
    auto bout = g_ctx.buf(x.size() * 2);
    auto bsnap = g_ctx.buf(T * 3 * C * 2);

    struct StaticParams { uint32_t T; uint32_t C; uint32_t has_snap; } sp{T, C, 1};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_st];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:bst offset:0 atIndex:2];
    [enc setBuffer:bout offset:0 atIndex:3];
    [enc setBuffer:bsnap offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const float inv_sqrt5 = 0.44721359549995793f;
    const uint16_t* go = (const uint16_t*)bout.contents;
    float max_err = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {
        float w0 = bf16_to_f32(w[c * 4 + 0]);
        float w1 = bf16_to_f32(w[c * 4 + 1]);
        float w2 = bf16_to_f32(w[c * 4 + 2]);
        float w3 = bf16_to_f32(w[c * 4 + 3]);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            float xt = bf16_to_f32(x[t * C + c]);
            float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
            float gv = bf16_to_f32(go[t * C + c]);
            EXPECT_TRUE(std::isfinite(gv));
            max_err = std::max(max_err, std::abs(gv - y));
            s0 = s1; s1 = s2; s2 = xt;
        }
    }
    EXPECT_TRUE(max_err < 2e-2f);
}

static void test_moe_nvfp4_and_mxfp8() {
    auto p_nv13 = g_ctx.pso("moe_nvfp4_w13_kernel");
    auto p_nv2  = g_ctx.pso("moe_nvfp4_w2_kernel");
    auto p_mx13 = g_ctx.pso("moe_mxfp8_w13_kernel");
    auto p_mx2  = g_ctx.pso("moe_mxfp8_w2_kernel");
    EXPECT_TRUE(p_nv13 != nil && p_nv2 != nil && p_mx13 != nil && p_mx2 != nil);

    const uint32_t T = 1, D = 64, inter = 32, E = 2, K = 1;
    std::vector<uint16_t> x(D);
    for (uint32_t d = 0; d < D; ++d) x[d] = f32_to_bf16(0.5f * std::sin((float)d * 0.2f));
    std::vector<int32_t> topk_ids = {1};
    std::vector<float> topk_wts = {1.0f};

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2), 0x22);
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16), 0x38);
    std::vector<float> w13_amax = {1.0f, 1.0f}, w13_denom = {1.0f};
    std::vector<uint8_t> w2_u8(E * D * (inter / 2), 0x22);
    std::vector<uint8_t> w2_sc(E * D * (inter / 16), 0x38);
    std::vector<float> w2_amax = {1.0f, 1.0f}, w2_denom = {1.0f};

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
    auto bwts = g_ctx.buf(topk_wts.size() * 4, topk_wts.data());
    auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
    auto bs13 = g_ctx.buf(w13_sc.size(), w13_sc.data());
    auto ba13 = g_ctx.buf(w13_amax.size() * 4, w13_amax.data());
    auto bd13 = g_ctx.buf(4, w13_denom.data());
    auto bw2  = g_ctx.buf(w2_u8.size(), w2_u8.data());
    auto bs2  = g_ctx.buf(w2_sc.size(), w2_sc.data());
    auto ba2  = g_ctx.buf(w2_amax.size() * 4, w2_amax.data());
    auto bd2  = g_ctx.buf(4, w2_denom.data());
    auto bact = g_ctx.buf(T * K * inter * 4);
    auto bout = g_ctx.buf(T * D * 2);

    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; } mp{T, D, inter, K, 4.0f, 25.0f};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_nv13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bwts offset:0 atIndex:2];
    [enc setBuffer:bw13 offset:0 atIndex:3];
    [enc setBuffer:bs13 offset:0 atIndex:4];
    [enc setBuffer:ba13 offset:0 atIndex:5];
    [enc setBuffer:bd13 offset:0 atIndex:6];
    [enc setBuffer:bact offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_nv2];
    [enc setBuffer:bact offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bw2 offset:0 atIndex:2];
    [enc setBuffer:bs2 offset:0 atIndex:3];
    [enc setBuffer:ba2 offset:0 atIndex:4];
    [enc setBuffer:bd2 offset:0 atIndex:5];
    [enc setBuffer:bout offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    float sum_x = 0.0f;
    for (uint32_t d = 0; d < D; ++d) sum_x += bf16_to_f32(x[d]);
    float g = sum_x;
    float sig = 1.0f / (1.0f + std::exp(-g));
    float act_ref = bf16_to_f32(f32_to_bf16(std::tanh(g / 4.0f) * 4.0f * sig * std::tanh(g / 25.0f) * 25.0f));
    float out_ref = act_ref * (float)inter;

    const uint16_t* go = (const uint16_t*)bout.contents;
    float max_err = 0.0f;
    for (uint32_t d = 0; d < D; ++d) {
        float gv = bf16_to_f32(go[d]);
        EXPECT_TRUE(std::isfinite(gv));
        max_err = std::max(max_err, std::abs(gv - out_ref));
    }
    EXPECT_TRUE(max_err < 5e-2f);
}

static void test_bf16_gemv_and_softcap_argmax() {
    auto p_gemv = g_ctx.pso("bf16_gemv_kernel");
    auto p_arg  = g_ctx.pso("softcap_argmax_kernel");
    EXPECT_TRUE(p_gemv != nil && p_arg != nil);

    const uint32_t M = 1, N = 64, K = 128;
    std::vector<uint16_t> x(K), W(N * K);
    for (uint32_t k = 0; k < K; ++k) x[k] = f32_to_bf16(0.1f * std::cos((float)k));
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            float v = (n == 37) ? 1.0f : -0.1f;
            W[n * K + k] = f32_to_bf16(v * bf16_to_f32(x[k]));
        }
    }

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bW = g_ctx.buf(W.size() * 2, W.data());
    auto bY_bf = g_ctx.buf(N * 2);
    auto bY_f32 = g_ctx.buf(N * 4);
    auto bout_tok = g_ctx.buf(4);

    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; } gp{M, N, K, 1};
    struct ArgParams { uint32_t vocab; float softcap; } ap{N, 30.0f};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_gemv];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bY_bf offset:0 atIndex:2];
    [enc setBuffer:bY_f32 offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_arg];
    [enc setBuffer:bY_f32 offset:0 atIndex:0];
    [enc setBuffer:bout_tok offset:0 atIndex:1];
    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    int32_t best = *(const int32_t*)bout_tok.contents;
    EXPECT_TRUE(best == 37);

    std::vector<float> big_logits(N, 5000.0f);
    big_logits[51] = 9000.0f;
    auto bBig = g_ctx.buf(N * 4, big_logits.data());
    id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
    [enc2 setComputePipelineState:p_arg];
    [enc2 setBuffer:bBig offset:0 atIndex:0];
    [enc2 setBuffer:bout_tok offset:0 atIndex:1];
    [enc2 setBytes:&ap length:sizeof(ap) atIndex:2];
    [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc2 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb2));
    const float* big_out = (const float*)bBig.contents;
    EXPECT_TRUE(std::isfinite(big_out[51]) && std::abs(big_out[51] - 30.0f) < 1e-3f);
}

static void test_w8a16_fp8_quant_and_gemv() {
    auto p_q = g_ctx.pso("quantize_bf16_to_fp8_rowwise_kernel");
    auto p_g = g_ctx.pso("fp8_gemv_kernel");
    EXPECT_TRUE(p_q != nil && p_g != nil);

    const uint32_t M = 2, N = 64, K = 128;
    std::vector<uint16_t> X(M * K), W(N * K);
    for (uint32_t i = 0; i < M * K; ++i) X[i] = f32_to_bf16(0.3f * std::sin((float)i * 0.17f));
    for (uint32_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(0.5f * std::cos((float)i * 0.09f));

    auto bX = g_ctx.buf(X.size() * 2, X.data());
    auto bW = g_ctx.buf(W.size() * 2, W.data());
    auto bW8 = g_ctx.buf(N * K);
    auto bSc = g_ctx.buf(N * 4);
    auto bY_bf = g_ctx.buf(M * N * 2);
    auto bY_f32 = g_ctx.buf(M * N * 4);

    struct QuantParams { uint32_t N; uint32_t K; } qp{N, K};
    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; } gp{M, N, K, 1};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_q];
    [enc setBuffer:bW offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p_g];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBuffer:bY_bf offset:0 atIndex:3];
    [enc setBuffer:bY_f32 offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const float* gy = (const float*)bY_f32.contents;
    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) ref += bf16_to_f32(X[m * K + k]) * bf16_to_f32(W[n * K + k]);
            float gv = gy[m * N + n];
            EXPECT_TRUE(std::isfinite(gv));
            max_err = std::max(max_err, std::abs(gv - ref));
        }
    }
    EXPECT_TRUE(max_err < 0.25f);
}

static void test_bf16_gemm_tiled() {
    auto p_mm = g_ctx.pso("bf16_gemm_tiled_kernel");
    EXPECT_TRUE(p_mm != nil);

    const uint32_t M = 32, N = 64, K = 128;
    std::vector<uint16_t> X(M * K), W(N * K);
    for (uint32_t i = 0; i < M * K; ++i) X[i] = f32_to_bf16(0.25f * std::sin((float)i * 0.13f));
    for (uint32_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(0.25f * std::cos((float)i * 0.11f));

    auto bX = g_ctx.buf(X.size() * 2, X.data());
    auto bW = g_ctx.buf(W.size() * 2, W.data());
    auto bY = g_ctx.buf(M * N * 2);

    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; } gp{M, N, K, 0};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_mm];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW offset:0 atIndex:1];
    [enc setBuffer:bY offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* gy = (const uint16_t*)bY.contents;
    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) ref += bf16_to_f32(X[m * K + k]) * bf16_to_f32(W[n * K + k]);
            float gv = bf16_to_f32(gy[m * N + n]);
            EXPECT_TRUE(std::isfinite(gv));
            max_err = std::max(max_err, std::abs(gv - ref));
        }
    }
    EXPECT_TRUE(max_err < 5e-2f);
}

static void test_dspark_and_verify_kernels() {
    auto p_sg = g_ctx.pso("fp8_small_gemm_kernel");
    auto p_ba = g_ctx.pso("batched_argmax_kernel");
    auto p_mg = g_ctx.pso("markov_gate_kernel");
    EXPECT_TRUE(p_sg != nil && p_ba != nil && p_mg != nil);

    const uint32_t M = 8, N = 64, K = 128;
    std::vector<uint16_t> X(M * K);
    std::vector<uint8_t> W8(N * K, 0x38);
    std::vector<float> Wsc(N, 1.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            X[m * K + k] = f32_to_bf16(0.1f * float(m + 1));
        }
    }
    for (uint32_t n = 0; n < N; ++n) Wsc[n] = (n == 19) ? 2.0f : 0.5f;

    auto bX = g_ctx.buf(X.size() * 2, X.data());
    auto bW8 = g_ctx.buf(W8.size(), W8.data());
    auto bWsc = g_ctx.buf(Wsc.size() * 4, Wsc.data());
    auto bY_bf = g_ctx.buf(M * N * 2);
    auto bY_f32 = g_ctx.buf(M * N * 4);
    auto bOut = g_ctx.buf(M * 4);

    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; } gp{M, N, K, 1};
    struct BatchArgParams { uint32_t M; uint32_t vocab; } bap{M, N};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_sg];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bWsc offset:0 atIndex:2];
    [enc setBuffer:bY_bf offset:0 atIndex:3];
    [enc setBuffer:bY_f32 offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_ba];
    [enc setBuffer:bY_f32 offset:0 atIndex:0];
    [enc setBuffer:bOut offset:0 atIndex:1];
    [enc setBytes:&bap length:sizeof(bap) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const int32_t* gout = (const int32_t*)bOut.contents;
    for (uint32_t m = 0; m < M; ++m) {
        EXPECT_TRUE(gout[m] == 19);
    }
}

static void test_attention_fp8_splitk() {
    struct AttnPrepKVParams {
        uint32_t start_pos, T, cache_cap, is_local, n_kv_heads, head_dim;
        float clip_thresh, eps;
    };
    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };
    struct AttnSplitKParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent, num_splits;
    };

    const uint32_t S = 1024;
    const uint32_t T = 2;
    const uint32_t n_heads = 6;
    const uint32_t n_kv_heads = 2;
    const uint32_t head_dim = 128;
    const uint32_t rel_extent = 16;
    const uint32_t num_splits = 8;

    id<MTLBuffer> bKraw = g_ctx.buf(S * n_kv_heads * head_dim * 2);
    id<MTLBuffer> bVraw = g_ctx.buf(S * n_kv_heads * head_dim * 2);
    id<MTLBuffer> bKfp8 = g_ctx.buf(S * n_kv_heads * head_dim);
    id<MTLBuffer> bVfp8 = g_ctx.buf(S * n_kv_heads * head_dim);
    id<MTLBuffer> bKsc = g_ctx.buf(S * n_kv_heads * 4);
    id<MTLBuffer> bVsc = g_ctx.buf(S * n_kv_heads * 4);
    id<MTLBuffer> bQ = g_ctx.buf(T * n_heads * head_dim * 2);
    id<MTLBuffer> bRel = g_ctx.buf(T * n_heads * rel_extent * 2);
    id<MTLBuffer> bGate = g_ctx.buf(T * n_heads * head_dim * 2);
    id<MTLBuffer> bSinks = g_ctx.buf(T * n_heads * 2);
    id<MTLBuffer> bOutRef = g_ctx.buf(T * n_heads * head_dim * 2);
    id<MTLBuffer> bOutSplit = g_ctx.buf(T * n_heads * head_dim * 2);
    id<MTLBuffer> bPartML = g_ctx.buf(T * n_heads * num_splits * 2 * 4);
    id<MTLBuffer> bPartAcc = g_ctx.buf(T * n_heads * num_splits * head_dim * 4);
    const uint32_t num_blks = (S + 63u) / 64u;
    id<MTLBuffer> bBlockTable = g_ctx.buf(num_blks * sizeof(int32_t));
    // Reversed block table to verify paged global KV indirection across all 4 Metal FP8 kernels!
    int32_t* bt_ptr = (int32_t*)bBlockTable.contents;
    for (uint32_t b = 0; b < num_blks; ++b) bt_ptr[b] = (int32_t)(num_blks - 1u - b);

    uint16_t* kr = (uint16_t*)bKraw.contents;
    uint16_t* vr = (uint16_t*)bVraw.contents;
    for (uint32_t i = 0; i < S * n_kv_heads * head_dim; ++i) {
        kr[i] = f32_to_bf16(0.5f * sinf(0.013f * (float)i));
        vr[i] = f32_to_bf16(0.4f * cosf(0.017f * (float)i));
    }
    uint16_t* qp = (uint16_t*)bQ.contents;
    uint16_t* gp = (uint16_t*)bGate.contents;
    for (uint32_t i = 0; i < T * n_heads * head_dim; ++i) {
        qp[i] = f32_to_bf16(0.6f * sinf(0.029f * (float)i + 0.3f));
        gp[i] = f32_to_bf16(0.3f * cosf(0.011f * (float)i));
    }
    uint16_t* rp = (uint16_t*)bRel.contents;
    for (uint32_t i = 0; i < T * n_heads * rel_extent; ++i) {
        rp[i] = f32_to_bf16(0.1f * sinf(0.1f * (float)i));
    }
    uint16_t* sp = (uint16_t*)bSinks.contents;
    for (uint32_t i = 0; i < T * n_heads; ++i) {
        sp[i] = f32_to_bf16(-0.5f + 0.1f * (float)i);
    }

    id<MTLComputePipelineState> p_prep = g_ctx.pso("attn_prep_kv_fp8_kernel");
    id<MTLComputePipelineState> p_ref = g_ctx.pso("attention_fp8_kernel");
    id<MTLComputePipelineState> p_sk = g_ctx.pso("attention_fp8_splitk_kernel");
    id<MTLComputePipelineState> p_red = g_ctx.pso("attention_fp8_reduce_kernel");
    id<MTLComputePipelineState> p_fl = g_ctx.pso("attention_fp8_prefill4_kernel");
    EXPECT_TRUE(p_prep != nil && p_ref != nil && p_sk != nil && p_red != nil && p_fl != nil);

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    AttnPrepKVParams kvp{0u, S, S, 0u, n_kv_heads, head_dim, 100.0f, 1e-6f};
    [enc setComputePipelineState:p_prep];
    [enc setBuffer:bKraw offset:0 atIndex:0];
    [enc setBuffer:bVraw offset:0 atIndex:1];
    [enc setBuffer:bKfp8 offset:0 atIndex:2];
    [enc setBuffer:bVfp8 offset:0 atIndex:3];
    [enc setBuffer:bKsc offset:0 atIndex:4];
    [enc setBuffer:bVsc offset:0 atIndex:5];
    [enc setBytes:&kvp length:sizeof(kvp) atIndex:6];
    [enc setBuffer:bBlockTable offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    uint32_t start_pos = S - T;
    AttnParams ap{start_pos, T, S, 0u, 128u, n_heads, n_kv_heads, head_dim, rel_extent};
    [enc setComputePipelineState:p_ref];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bKfp8 offset:0 atIndex:1];
    [enc setBuffer:bVfp8 offset:0 atIndex:2];
    [enc setBuffer:bKsc offset:0 atIndex:3];
    [enc setBuffer:bVsc offset:0 atIndex:4];
    [enc setBuffer:bRel offset:0 atIndex:5];
    [enc setBuffer:bGate offset:0 atIndex:6];
    [enc setBuffer:bSinks offset:0 atIndex:7];
    [enc setBuffer:bOutRef offset:0 atIndex:8];
    [enc setBytes:&ap length:sizeof(ap) atIndex:9];
    [enc setBuffer:bBlockTable offset:0 atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AttnSplitKParams skp{start_pos, T, S, 0u, 128u, n_heads, n_kv_heads, head_dim, rel_extent, num_splits};
    [enc setComputePipelineState:p_sk];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bKfp8 offset:0 atIndex:1];
    [enc setBuffer:bVfp8 offset:0 atIndex:2];
    [enc setBuffer:bKsc offset:0 atIndex:3];
    [enc setBuffer:bVsc offset:0 atIndex:4];
    [enc setBuffer:bRel offset:0 atIndex:5];
    [enc setBuffer:bPartML offset:0 atIndex:6];
    [enc setBuffer:bPartAcc offset:0 atIndex:7];
    [enc setBytes:&skp length:sizeof(skp) atIndex:8];
    [enc setBuffer:bBlockTable offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, num_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:bPartML offset:0 atIndex:0];
    [enc setBuffer:bPartAcc offset:0 atIndex:1];
    [enc setBuffer:bGate offset:0 atIndex:2];
    [enc setBuffer:bSinks offset:0 atIndex:3];
    [enc setBuffer:bOutSplit offset:0 atIndex:4];
    [enc setBytes:&skp length:sizeof(skp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* o_ref = (const uint16_t*)bOutRef.contents;
    const uint16_t* o_spl = (const uint16_t*)bOutSplit.contents;
    float max_err = 0.0f;
    for (uint32_t i = 0; i < T * n_heads * head_dim; ++i) {
        float vr0 = bf16_to_f32(o_ref[i]);
        float vs0 = bf16_to_f32(o_spl[i]);
        EXPECT_TRUE(std::isfinite(vr0) && std::isfinite(vs0));
        max_err = std::max(max_err, std::fabs(vr0 - vs0));
    }
    EXPECT_TRUE(max_err < 1e-2f);

    id<MTLBuffer> bOutFlash = g_ctx.buf(T * n_heads * head_dim * 2);
    id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
    [enc2 setComputePipelineState:p_fl];
    [enc2 setBuffer:bQ offset:0 atIndex:0];
    [enc2 setBuffer:bKfp8 offset:0 atIndex:1];
    [enc2 setBuffer:bVfp8 offset:0 atIndex:2];
    [enc2 setBuffer:bKsc offset:0 atIndex:3];
    [enc2 setBuffer:bVsc offset:0 atIndex:4];
    [enc2 setBuffer:bRel offset:0 atIndex:5];
    [enc2 setBuffer:bGate offset:0 atIndex:6];
    [enc2 setBuffer:bSinks offset:0 atIndex:7];
    [enc2 setBuffer:bOutFlash offset:0 atIndex:8];
    [enc2 setBytes:&ap length:sizeof(ap) atIndex:9];
    [enc2 setBuffer:bBlockTable offset:0 atIndex:10];
    [enc2 dispatchThreadgroups:MTLSizeMake(n_heads, (T + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc2 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb2));

    const uint16_t* o_fl = (const uint16_t*)bOutFlash.contents;
    float max_err_fl = 0.0f;
    for (uint32_t i = 0; i < T * n_heads * head_dim; ++i) {
        float vr0 = bf16_to_f32(o_ref[i]);
        float vf0 = bf16_to_f32(o_fl[i]);
        EXPECT_TRUE(std::isfinite(vr0) && std::isfinite(vf0));
        max_err_fl = std::max(max_err_fl, std::fabs(vr0 - vf0));
    }
    EXPECT_TRUE(max_err_fl < 2e-2f);
}

static void test_moe_router_and_grouped_parity() {
    auto p_rlog = g_ctx.pso("moe_router_logits_kernel");
    auto p_rtop = g_ctx.pso("moe_router_topk_kernel");
    auto p_grp  = g_ctx.pso("moe_group_tokens_kernel");
    auto p_nv13 = g_ctx.pso("moe_nvfp4_w13_kernel");
    auto p_nv2  = g_ctx.pso("moe_nvfp4_w2_kernel");
    auto p_g13  = g_ctx.pso("moe_nvfp4_w13_grouped_kernel");
    auto p_g2   = g_ctx.pso("moe_nvfp4_w2_grouped_kernel");
    auto p_red  = g_ctx.pso("moe_reduce_k_kernel");
    EXPECT_TRUE(p_rlog && p_rtop && p_grp && p_nv13 && p_nv2 && p_g13 && p_g2 && p_red);

    const uint32_t T = 16, D = 64, inter = 32, E = 16, K = 4;
    const float route_scale = 2.0f;
    std::vector<uint16_t> x(T * D), gw(E * D);
    std::vector<float> gb(E);
    for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.3f * sinf(0.13f * (float)i));
    for (uint32_t i = 0; i < E * D; ++i) gw[i] = f32_to_bf16(0.25f * cosf(0.07f * (float)i));
    for (uint32_t e = 0; e < E; ++e) gb[e] = 0.05f * (float)((int)e - 8);

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16), 0x38);
    std::vector<float> w13_amax(E), w13_denom = {1.0f};
    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16), 0x38);
    std::vector<float> w2_amax(E), w2_denom = {1.0f};
    for (uint32_t e = 0; e < E; ++e) {
        w13_amax[e] = 0.5f + 0.1f * (float)e;
        w2_amax[e] = 0.4f + 0.08f * (float)((e * 5u + 3u) % E);
    }
    size_t w13_e_stride = 2 * inter * (D / 2);
    size_t w2_e_stride = D * (inter / 2);
    for (size_t i = 0; i < w13_u8.size(); ++i) {
        size_t e = i / w13_e_stride;
        w13_u8[i] = (uint8_t)((((i * 3u + e * 5u + 1u) & 15u)) | ((((i * 5u + e * 3u + 2u) & 15u)) << 4));
    }
    for (size_t i = 0; i < w2_u8.size(); ++i) {
        size_t e = i / w2_e_stride;
        w2_u8[i] = (uint8_t)((((i * 7u + e * 3u + 1u) & 15u)) | ((((i * 3u + e * 7u + 2u) & 15u)) << 4));
    }

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bgw = g_ctx.buf(gw.size() * 2, gw.data());
    auto bgb = g_ctx.buf(gb.size() * 4, gb.data());
    auto brlog = g_ctx.buf(T * E * 4);
    auto bids = g_ctx.buf(T * K * 4);
    auto bwts = g_ctx.buf(T * K * 4);
    auto boffs = g_ctx.buf((E + 1) * 4);
    auto bsort = g_ctx.buf(T * K * 4);
    auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
    auto bs13 = g_ctx.buf(w13_sc.size(), w13_sc.data());
    auto ba13 = g_ctx.buf(w13_amax.size() * 4, w13_amax.data());
    auto bd13 = g_ctx.buf(4, w13_denom.data());
    auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
    auto bs2 = g_ctx.buf(w2_sc.size(), w2_sc.data());
    auto ba2 = g_ctx.buf(w2_amax.size() * 4, w2_amax.data());
    auto bd2 = g_ctx.buf(4, w2_denom.data());
    auto bact_ref = g_ctx.buf(T * K * inter * 4);
    auto bout_ref = g_ctx.buf(T * D * 2);
    auto bact_grp = g_ctx.buf(T * K * inter * 4);
    auto bw2_grp = g_ctx.buf(T * K * D * 2);
    auto bout_grp = g_ctx.buf(T * D * 2);

    struct RouterParams { uint32_t T; uint32_t D; uint32_t E; uint32_t K; float route_scale; } rp{T, D, E, K, route_scale};
    struct MoeGroupParams { uint32_t total_tk; uint32_t E; } gp{T * K, E};
    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; } mp{T, D, inter, K, 4.0f, 25.0f};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:p_rlog];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bgw offset:0 atIndex:1];
    [enc setBuffer:brlog offset:0 atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(E, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_rtop];
    [enc setBuffer:brlog offset:0 atIndex:0];
    [enc setBuffer:bgb offset:0 atIndex:1];
    [enc setBuffer:bids offset:0 atIndex:2];
    [enc setBuffer:bwts offset:0 atIndex:3];
    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:p_nv13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bwts offset:0 atIndex:2];
    [enc setBuffer:bw13 offset:0 atIndex:3];
    [enc setBuffer:bs13 offset:0 atIndex:4];
    [enc setBuffer:ba13 offset:0 atIndex:5];
    [enc setBuffer:bd13 offset:0 atIndex:6];
    [enc setBuffer:bact_ref offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_nv2];
    [enc setBuffer:bact_ref offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bw2 offset:0 atIndex:2];
    [enc setBuffer:bs2 offset:0 atIndex:3];
    [enc setBuffer:ba2 offset:0 atIndex:4];
    [enc setBuffer:bd2 offset:0 atIndex:5];
    [enc setBuffer:bout_ref offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_grp];
    [enc setBuffer:bids offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_g13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bwts offset:0 atIndex:1];
    [enc setBuffer:boffs offset:0 atIndex:2];
    [enc setBuffer:bsort offset:0 atIndex:3];
    [enc setBuffer:bw13 offset:0 atIndex:4];
    [enc setBuffer:bs13 offset:0 atIndex:5];
    [enc setBuffer:ba13 offset:0 atIndex:6];
    [enc setBuffer:bd13 offset:0 atIndex:7];
    [enc setBuffer:bact_grp offset:0 atIndex:8];
    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 31u) / 32u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_g2];
    [enc setBuffer:bact_grp offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBuffer:bw2 offset:0 atIndex:3];
    [enc setBuffer:bs2 offset:0 atIndex:4];
    [enc setBuffer:ba2 offset:0 atIndex:5];
    [enc setBuffer:bd2 offset:0 atIndex:6];
    [enc setBuffer:bw2_grp offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:bw2_grp offset:0 atIndex:0];
    [enc setBuffer:bout_grp offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const int32_t* gids = (const int32_t*)bids.contents;
    const float* gwts = (const float*)bwts.contents;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> sigs(E), sels(E);
        for (uint32_t e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                acc += bf16_to_f32(x[t * D + d]) * bf16_to_f32(gw[e * D + d]);
            }
            float s = 1.0f / (1.0f + std::exp(-acc));
            sigs[e] = s;
            sels[e] = s + gb[e];
        }
        std::vector<int32_t> ref_ids(K);
        std::vector<float> ref_wts(K);
        float ref_sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t best = 0;
            float bv = -1e30f;
            for (uint32_t e = 0; e < E; ++e) {
                if (sels[e] > bv) {
                    bv = sels[e];
                    best = e;
                }
            }
            ref_ids[k] = (int32_t)best;
            ref_wts[k] = sigs[best];
            ref_sum += sigs[best];
            sels[best] = -1e30f;
        }
        for (uint32_t k = 0; k < K; ++k) {
            float exp_w = ref_wts[k] * (route_scale / (ref_sum + 1e-20f));
            EXPECT_TRUE(gids[t * K + k] == ref_ids[k]);
            EXPECT_TRUE(std::fabs(gwts[t * K + k] - exp_w) < 2e-3f);
        }
    }

    const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
    const uint16_t* o_grp = (const uint16_t*)bout_grp.contents;
    float max_rel = 0.0f;
    for (uint32_t i = 0; i < T * D; ++i) {
        float vr = bf16_to_f32(o_ref[i]);
        float vg = bf16_to_f32(o_grp[i]);
        EXPECT_TRUE(std::isfinite(vr) && std::isfinite(vg));
        float rel = std::fabs(vr - vg) / std::max(1.0f, std::fabs(vr));
        max_rel = std::max(max_rel, rel);
    }
    EXPECT_TRUE(max_rel < 2e-2f);
}

static void test_dflash2_kernels() {
    auto p_cat = g_ctx.pso("dflash2_concat_taps_kernel");
    auto p_cnv = g_ctx.pso("dflash2_grouped_dyn_conv_kernel");
    auto p_top = g_ctx.pso("dflash2_topk16_kernel");
    EXPECT_TRUE(p_cat != nil && p_cnv != nil && p_top != nil);

    const uint32_t T = 4, D = 64, stack_stride = 8 * D, G = 16, nG = D / G;
    std::vector<uint16_t> aux(4 * stack_stride, 0);
    for (uint32_t tap = 0; tap < 4; ++tap) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                aux[tap * stack_stride + t * D + d] = f32_to_bf16(0.1f * (float)(tap + 1) + 0.01f * (float)(t * D + d));
            }
        }
    }
    auto bAux = g_ctx.buf(aux.size() * 2, aux.data());
    auto bCat = g_ctx.buf(T * 4 * D * 2);

    std::vector<uint16_t> h_in(T * D), base_k(2 * D), dyn_k(T * 2 * 2 * nG);
    for (uint32_t i = 0; i < T * D; ++i) h_in[i] = f32_to_bf16(0.4f * sinf(0.17f * (float)i));
    for (uint32_t i = 0; i < 2 * D; ++i) base_k[i] = f32_to_bf16(0.25f * cosf(0.11f * (float)i));
    for (uint32_t i = 0; i < T * 4 * nG; ++i) dyn_k[i] = f32_to_bf16(0.15f * sinf(0.23f * (float)i));
    auto bHin = g_ctx.buf(h_in.size() * 2, h_in.data());
    auto bBase = g_ctx.buf(base_k.size() * 2, base_k.data());
    auto bDyn = g_ctx.buf(dyn_k.size() * 2, dyn_k.data());
    auto bCout = g_ctx.buf(T * D * 2);

    const uint32_t M_top = 3, V_top = 1024;
    std::vector<float> logits(M_top * V_top);
    for (uint32_t m = 0; m < M_top; ++m) {
        for (uint32_t v = 0; v < V_top; ++v) {
            logits[m * V_top + v] = -5.0f + 0.001f * (float)((v * 37u + m * 13u) % V_top);
        }
        logits[m * V_top + (100u + m * 17u)] = 12.5f;
        logits[m * V_top + (500u + m * 11u)] = 9.25f;
    }
    auto bLogits = g_ctx.buf(logits.size() * 4, logits.data());
    auto bTopV = g_ctx.buf(M_top * 16 * 4);
    auto bTopI = g_ctx.buf(M_top * 16 * 4);

    struct Df2ConcatParams { uint32_t T; uint32_t D; uint32_t stack_stride; } cp{T, D, stack_stride};
    struct Df2ConvParams { uint32_t T; uint32_t D; uint32_t group_size; uint32_t half_idx; } cvp{T, D, G, 0u};
    struct Df2TopKParams { uint32_t M; uint32_t V; } tkp{M_top, V_top};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:p_cat];
    [enc setBuffer:bAux offset:0 atIndex:0];
    [enc setBuffer:bCat offset:0 atIndex:1];
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(4 * D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:p_cnv];
    [enc setBuffer:bHin offset:0 atIndex:0];
    [enc setBuffer:bBase offset:0 atIndex:1];
    [enc setBuffer:bDyn offset:0 atIndex:2];
    [enc setBuffer:bCout offset:0 atIndex:3];
    [enc setBytes:&cvp length:sizeof(cvp) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:p_top];
    [enc setBuffer:bLogits offset:0 atIndex:0];
    [enc setBuffer:bTopV offset:0 atIndex:1];
    [enc setBuffer:bTopI offset:0 atIndex:2];
    [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M_top, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* gcat = (const uint16_t*)bCat.contents;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t tap = 0; tap < 4; ++tap) {
            for (uint32_t d = 0; d < D; ++d) {
                EXPECT_TRUE(gcat[(t * 4 + tap) * D + d] == aux[tap * stack_stride + t * D + d]);
            }
        }
    }

    const uint16_t* gcout = (const uint16_t*)bCout.contents;
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            uint32_t g = d / G;
            float w0 = bf16_to_f32(base_k[0 * D + d]) + bf16_to_f32(dyn_k[(t * 4 + 0) * nG + g]);
            float w1 = bf16_to_f32(base_k[1 * D + d]) + bf16_to_f32(dyn_k[(t * 4 + 1) * nG + g]);
            float x0 = bf16_to_f32(h_in[t * D + d]);
            float x1 = (t > 0) ? bf16_to_f32(h_in[(t - 1) * D + d]) : 0.0f;
            float ref = w0 * x0 + w1 * x1;
            float got = bf16_to_f32(gcout[t * D + d]);
            EXPECT_TRUE(std::isfinite(got));
            max_err = std::max(max_err, std::fabs(got - ref));
        }
    }
    EXPECT_TRUE(max_err < 2e-2f);

    const float* tv = (const float*)bTopV.contents;
    const int32_t* ti = (const int32_t*)bTopI.contents;
    for (uint32_t m = 0; m < M_top; ++m) {
        EXPECT_TRUE(ti[m * 16 + 0] == (int32_t)(100u + m * 17u));
        EXPECT_TRUE(std::fabs(tv[m * 16 + 0] - 12.5f) < 1e-4f);
        EXPECT_TRUE(ti[m * 16 + 1] == (int32_t)(500u + m * 11u));
        EXPECT_TRUE(std::fabs(tv[m * 16 + 1] - 9.25f) < 1e-4f);
    }
}

static void test_moe_q2_parity() {
    auto p_w13 = g_ctx.pso("moe_q2_w13_kernel");
    auto p_w2 = g_ctx.pso("moe_q2_w2_kernel");
    auto p_grp = g_ctx.pso("moe_group_tokens_kernel");
    auto p_d13 = g_ctx.pso("moe_q2_w13_dedup_kernel");
    auto p_d2 = g_ctx.pso("moe_q2_w2_dedup_kernel");
    auto p_red = g_ctx.pso("moe_reduce_k_kernel");
    EXPECT_TRUE(p_w13 && p_w2 && p_grp && p_d13 && p_d2 && p_red);

    const uint32_t T = 5, D = 128, inter = 64, E = 8, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;
    std::vector<uint16_t> x(T * D);
    for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.25f * sinf(0.09f * (float)i + 0.3f));

    std::vector<int32_t> topk_ids = {0, 3, 3, 1, 0, 5, 3, 0, 1, 5};
    std::vector<float> topk_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.5f, 0.5f, 0.65f, 0.35f};

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 4));
    std::vector<uint16_t> w13_sc(E * 2 * inter * (D / 64));
    std::vector<uint16_t> w13_mn(E * 2 * inter * (D / 64));
    std::vector<uint8_t> w2_u8(E * D * (inter / 4));
    std::vector<uint16_t> w2_sc(E * D * (inter / 64));
    std::vector<uint16_t> w2_mn(E * D * (inter / 64));

    auto f32_to_f16 = [](float v) -> uint16_t {
        __fp16 h = (__fp16)v;
        uint16_t bits;
        memcpy(&bits, &h, 2);
        return bits;
    };
    auto f16_to_f32 = [](uint16_t bits) -> float {
        __fp16 h;
        memcpy(&h, &bits, 2);
        return (float)h;
    };

    for (size_t i = 0; i < w13_u8.size(); ++i) w13_u8[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    for (size_t i = 0; i < w13_sc.size(); ++i) {
        w13_sc[i] = f32_to_f16(0.08f + 0.02f * (float)(i % 5));
        w13_mn[i] = f32_to_f16(-0.12f - 0.01f * (float)(i % 7));
    }
    for (size_t i = 0; i < w2_u8.size(); ++i) w2_u8[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
    for (size_t i = 0; i < w2_sc.size(); ++i) {
        w2_sc[i] = f32_to_f16(0.09f + 0.015f * (float)(i % 4));
        w2_mn[i] = f32_to_f16(-0.13f - 0.01f * (float)(i % 5));
    }

    std::vector<float> ref_out(T * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t tk = t * K + k;
            int32_t e = topk_ids[tk];
            float gamma = topk_wts[tk];
            std::vector<float> act(inter, 0.0f);
            for (uint32_t j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                size_t rg = (size_t)e * 2 * inter + 2 * j;
                size_t ru = rg + 1;
                for (uint32_t d = 0; d < D; ++d) {
                    float xv = bf16_to_f32(x[t * D + d]);
                    uint32_t blk = d / 64;
                    uint8_t bg = (w13_u8[rg * (D / 4) + (d / 4)] >> ((d & 3) * 2)) & 3u;
                    uint8_t bu = (w13_u8[ru * (D / 4) + (d / 4)] >> ((d & 3) * 2)) & 3u;
                    float wg = (float)bg * f16_to_f32(w13_sc[rg * (D / 64) + blk]) + f16_to_f32(w13_mn[rg * (D / 64) + blk]);
                    float wu = (float)bu * f16_to_f32(w13_sc[ru * (D / 64) + blk]) + f16_to_f32(w13_mn[ru * (D / 64) + blk]);
                    ag += xv * wg;
                    au += xv * wu;
                }
                float sig = 1.0f / (1.0f + expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                act[j] = bf16_to_f32(f32_to_bf16((gc * sig * uc) * gamma));
            }
            for (uint32_t d = 0; d < D; ++d) {
                size_t r2 = (size_t)e * D + d;
                float acc = 0.0f;
                for (uint32_t j = 0; j < inter; ++j) {
                    uint32_t blk = j / 64;
                    uint8_t b2 = (w2_u8[r2 * (inter / 4) + (j / 4)] >> ((j & 3) * 2)) & 3u;
                    float w2v = (float)b2 * f16_to_f32(w2_sc[r2 * (inter / 64) + blk]) + f16_to_f32(w2_mn[r2 * (inter / 64) + blk]);
                    acc += act[j] * w2v;
                }
                ref_out[t * D + d] += acc;
            }
        }
    }

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
    auto bwts = g_ctx.buf(topk_wts.size() * 4, topk_wts.data());
    auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
    auto bs13 = g_ctx.buf(w13_sc.size() * 2, w13_sc.data());
    auto bm13 = g_ctx.buf(w13_mn.size() * 2, w13_mn.data());
    auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
    auto bs2 = g_ctx.buf(w2_sc.size() * 2, w2_sc.data());
    auto bm2 = g_ctx.buf(w2_mn.size() * 2, w2_mn.data());
    auto bact1 = g_ctx.buf(T * K * inter * 4);
    auto bout1 = g_ctx.buf(T * D * 2);
    auto boffs = g_ctx.buf((E + 1) * 4);
    auto bsort = g_ctx.buf(T * K * 4);
    auto bact2 = g_ctx.buf(T * K * inter * 4);
    auto bw2_tmp = g_ctx.buf(T * K * D * 2);
    auto bout2 = g_ctx.buf(T * D * 2);

    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; } mp{T, D, inter, K, gate_cap, up_cap};
    struct MoeGroupParams { uint32_t total_tk; uint32_t E; } gp{T * K, E};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:p_w13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bwts offset:0 atIndex:2];
    [enc setBuffer:bw13 offset:0 atIndex:3];
    [enc setBuffer:bs13 offset:0 atIndex:4];
    [enc setBuffer:bm13 offset:0 atIndex:5];
    [enc setBuffer:bact1 offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_w2];
    [enc setBuffer:bact1 offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bw2 offset:0 atIndex:2];
    [enc setBuffer:bs2 offset:0 atIndex:3];
    [enc setBuffer:bm2 offset:0 atIndex:4];
    [enc setBuffer:bout1 offset:0 atIndex:5];
    [enc setBytes:&mp length:sizeof(mp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_grp];
    [enc setBuffer:bids offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_d13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bwts offset:0 atIndex:1];
    [enc setBuffer:boffs offset:0 atIndex:2];
    [enc setBuffer:bsort offset:0 atIndex:3];
    [enc setBuffer:bw13 offset:0 atIndex:4];
    [enc setBuffer:bs13 offset:0 atIndex:5];
    [enc setBuffer:bm13 offset:0 atIndex:6];
    [enc setBuffer:bact2 offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_d2];
    [enc setBuffer:bact2 offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBuffer:bw2 offset:0 atIndex:3];
    [enc setBuffer:bs2 offset:0 atIndex:4];
    [enc setBuffer:bm2 offset:0 atIndex:5];
    [enc setBuffer:bw2_tmp offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:bw2_tmp offset:0 atIndex:0];
    [enc setBuffer:bout2 offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint16_t* o1 = (const uint16_t*)bout1.contents;
    const uint16_t* o2 = (const uint16_t*)bout2.contents;
    float max_e1 = 0.0f, max_e2 = 0.0f;
    for (uint32_t i = 0; i < T * D; ++i) {
        float v1 = bf16_to_f32(o1[i]);
        float v2 = bf16_to_f32(o2[i]);
        EXPECT_TRUE(std::isfinite(v1) && std::isfinite(v2));
        max_e1 = std::max(max_e1, std::fabs(v1 - ref_out[i]));
        max_e2 = std::max(max_e2, std::fabs(v2 - ref_out[i]));
    }
    EXPECT_TRUE(max_e1 < 2e-2f);
    EXPECT_TRUE(max_e2 < 2e-2f);
}

static void test_moe_q3_parity() {
    auto p_w13 = g_ctx.pso("moe_q3_w13_kernel");
    auto p_w2 = g_ctx.pso("moe_q3_w2_kernel");
    auto p_grp = g_ctx.pso("moe_group_tokens_kernel");
    auto p_d13 = g_ctx.pso("moe_q3_w13_dedup_kernel");
    auto p_d2 = g_ctx.pso("moe_q3_w2_dedup_kernel");
    auto p_red = g_ctx.pso("moe_reduce_k_kernel");
    EXPECT_TRUE(p_w13 && p_w2 && p_grp && p_d13 && p_d2 && p_red);

    const uint32_t T = 5, D = 128, inter = 64, E = 8, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;
    std::vector<uint16_t> x(T * D);
    for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.25f * sinf(0.09f * (float)i + 0.3f));

    std::vector<int32_t> topk_ids = {0, 3, 3, 1, 0, 5, 3, 0, 1, 5};
    std::vector<float> topk_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.5f, 0.5f, 0.65f, 0.35f};

    std::vector<uint8_t> w13_lo(E * 2 * inter * (D / 4));
    std::vector<uint8_t> w13_hi(E * 2 * inter * (D / 8));
    std::vector<uint16_t> w13_sc(E * 2 * inter * (D / 64));
    std::vector<uint16_t> w13_mn(E * 2 * inter * (D / 64));
    std::vector<uint8_t> w2_lo(E * D * (inter / 4));
    std::vector<uint8_t> w2_hi(E * D * (inter / 8));
    std::vector<uint16_t> w2_sc(E * D * (inter / 64));
    std::vector<uint16_t> w2_mn(E * D * (inter / 64));

    auto f32_to_f16 = [](float v) -> uint16_t {
        __fp16 h = (__fp16)v;
        uint16_t bits;
        memcpy(&bits, &h, 2);
        return bits;
    };
    auto f16_to_f32 = [](uint16_t bits) -> float {
        __fp16 h;
        memcpy(&h, &bits, 2);
        return (float)h;
    };

    for (size_t i = 0; i < w13_lo.size(); ++i) w13_lo[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
    for (size_t i = 0; i < w13_hi.size(); ++i) w13_hi[i] = (uint8_t)((i * 71u + 5u) & 0xFFu);
    for (size_t i = 0; i < w13_sc.size(); ++i) {
        w13_sc[i] = f32_to_f16(0.04f + 0.01f * (float)(i % 5));
        w13_mn[i] = f32_to_f16(-0.14f - 0.01f * (float)(i % 7));
    }
    for (size_t i = 0; i < w2_lo.size(); ++i) w2_lo[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
    for (size_t i = 0; i < w2_hi.size(); ++i) w2_hi[i] = (uint8_t)((i * 29u + 11u) & 0xFFu);
    for (size_t i = 0; i < w2_sc.size(); ++i) {
        w2_sc[i] = f32_to_f16(0.045f + 0.008f * (float)(i % 4));
        w2_mn[i] = f32_to_f16(-0.15f - 0.01f * (float)(i % 5));
    }

    std::vector<float> ref_out(T * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t tk = t * K + k;
            int32_t e = topk_ids[tk];
            float gamma = topk_wts[tk];
            std::vector<float> act(inter, 0.0f);
            for (uint32_t j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                size_t rg = (size_t)e * 2 * inter + 2 * j;
                size_t ru = rg + 1;
                for (uint32_t d = 0; d < D; ++d) {
                    float xv = bf16_to_f32(x[t * D + d]);
                    uint32_t blk = d / 64;
                    uint8_t bg = ((w13_lo[rg * (D / 4) + (d / 4)] >> ((d & 3) * 2)) & 3u)
                               | (((w13_hi[rg * (D / 8) + (d / 8)] >> (d & 7)) & 1u) << 2);
                    uint8_t bu = ((w13_lo[ru * (D / 4) + (d / 4)] >> ((d & 3) * 2)) & 3u)
                               | (((w13_hi[ru * (D / 8) + (d / 8)] >> (d & 7)) & 1u) << 2);
                    float wg = (float)bg * f16_to_f32(w13_sc[rg * (D / 64) + blk]) + f16_to_f32(w13_mn[rg * (D / 64) + blk]);
                    float wu = (float)bu * f16_to_f32(w13_sc[ru * (D / 64) + blk]) + f16_to_f32(w13_mn[ru * (D / 64) + blk]);
                    ag += xv * wg;
                    au += xv * wu;
                }
                float sig = 1.0f / (1.0f + expf(-ag));
                float gc = tanhf(ag / gate_cap) * gate_cap;
                float uc = tanhf(au / up_cap) * up_cap;
                act[j] = bf16_to_f32(f32_to_bf16((gc * sig * uc) * gamma));
            }
            for (uint32_t d = 0; d < D; ++d) {
                size_t r2 = (size_t)e * D + d;
                float acc = 0.0f;
                for (uint32_t j = 0; j < inter; ++j) {
                    uint32_t blk = j / 64;
                    uint8_t b2 = ((w2_lo[r2 * (inter / 4) + (j / 4)] >> ((j & 3) * 2)) & 3u)
                               | (((w2_hi[r2 * (inter / 8) + (j / 8)] >> (j & 7)) & 1u) << 2);
                    float w2v = (float)b2 * f16_to_f32(w2_sc[r2 * (inter / 64) + blk]) + f16_to_f32(w2_mn[r2 * (inter / 64) + blk]);
                    acc += act[j] * w2v;
                }
                ref_out[t * D + d] += acc;
            }
        }
    }

    auto bx = g_ctx.buf(x.size() * 2, x.data());
    auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
    auto bwts = g_ctx.buf(topk_wts.size() * 4, topk_wts.data());
    auto bw13l = g_ctx.buf(w13_lo.size(), w13_lo.data());
    auto bw13h = g_ctx.buf(w13_hi.size(), w13_hi.data());
    auto bs13 = g_ctx.buf(w13_sc.size() * 2, w13_sc.data());
    auto bm13 = g_ctx.buf(w13_mn.size() * 2, w13_mn.data());
    auto bw2l = g_ctx.buf(w2_lo.size(), w2_lo.data());
    auto bw2h = g_ctx.buf(w2_hi.size(), w2_hi.data());
    auto bs2 = g_ctx.buf(w2_sc.size() * 2, w2_sc.data());
    auto bm2 = g_ctx.buf(w2_mn.size() * 2, w2_mn.data());
    auto bact1 = g_ctx.buf(T * K * inter * 4);
    auto bout1 = g_ctx.buf(T * D * 2);
    auto boffs = g_ctx.buf((E + 1) * 4);
    auto bsort = g_ctx.buf(T * K * 4);
    auto bact2 = g_ctx.buf(T * K * inter * 4);
    auto bw2_tmp = g_ctx.buf(T * K * D * 2);
    auto bout2 = g_ctx.buf(T * D * 2);

    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; } mp{T, D, inter, K, gate_cap, up_cap};
    struct MoeGroupParams { uint32_t total_tk; uint32_t E; } gp{T * K, E};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:p_w13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bwts offset:0 atIndex:2];
    [enc setBuffer:bw13l offset:0 atIndex:3];
    [enc setBuffer:bw13h offset:0 atIndex:4];
    [enc setBuffer:bs13 offset:0 atIndex:5];
    [enc setBuffer:bm13 offset:0 atIndex:6];
    [enc setBuffer:bact1 offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_w2];
    [enc setBuffer:bact1 offset:0 atIndex:0];
    [enc setBuffer:bids offset:0 atIndex:1];
    [enc setBuffer:bw2l offset:0 atIndex:2];
    [enc setBuffer:bw2h offset:0 atIndex:3];
    [enc setBuffer:bs2 offset:0 atIndex:4];
    [enc setBuffer:bm2 offset:0 atIndex:5];
    [enc setBuffer:bout1 offset:0 atIndex:6];
    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_grp];
    [enc setBuffer:bids offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_d13];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bwts offset:0 atIndex:1];
    [enc setBuffer:boffs offset:0 atIndex:2];
    [enc setBuffer:bsort offset:0 atIndex:3];
    [enc setBuffer:bw13l offset:0 atIndex:4];
    [enc setBuffer:bw13h offset:0 atIndex:5];
    [enc setBuffer:bs13 offset:0 atIndex:6];
    [enc setBuffer:bm13 offset:0 atIndex:7];
    [enc setBuffer:bact2 offset:0 atIndex:8];
    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_d2];
    [enc setBuffer:bact2 offset:0 atIndex:0];
    [enc setBuffer:boffs offset:0 atIndex:1];
    [enc setBuffer:bsort offset:0 atIndex:2];
    [enc setBuffer:bw2l offset:0 atIndex:3];
    [enc setBuffer:bw2h offset:0 atIndex:4];
    [enc setBuffer:bs2 offset:0 atIndex:5];
    [enc setBuffer:bm2 offset:0 atIndex:6];
    [enc setBuffer:bw2_tmp offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:bw2_tmp offset:0 atIndex:0];
    [enc setBuffer:bout2 offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    const uint16_t* o1 = (const uint16_t*)bout1.contents;
    const uint16_t* o2 = (const uint16_t*)bout2.contents;
    float max_e1 = 0.0f, max_e2 = 0.0f;
    for (uint32_t i = 0; i < T * D; ++i) {
        float v1 = bf16_to_f32(o1[i]);
        float v2 = bf16_to_f32(o2[i]);
        EXPECT_TRUE(std::isfinite(v1) && std::isfinite(v2));
        max_e1 = std::max(max_e1, std::fabs(v1 - ref_out[i]));
        max_e2 = std::max(max_e2, std::fabs(v2 - ref_out[i]));
    }
    EXPECT_TRUE(max_e1 < 2e-2f);
    EXPECT_TRUE(max_e2 < 2e-2f);
}

static void test_fp8_gemm_tiled() {
    auto p_quant = g_ctx.pso("quantize_bf16_to_fp8_rowwise_kernel");
    auto p_gemv = g_ctx.pso("fp8_gemv_kernel");
    auto p_tiled = g_ctx.pso("fp8_gemm_tiled_kernel");
    EXPECT_TRUE(p_quant != nil && p_gemv != nil && p_tiled != nil);

    const uint32_t M = 45, N = 50, K = 128;
    std::vector<uint16_t> X(M * K), W(N * K);
    for (uint32_t i = 0; i < M * K; ++i) X[i] = f32_to_bf16(0.3f * std::sin((float)i * 0.13f));
    for (uint32_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(0.4f * std::cos((float)i * 0.11f));

    auto bX = g_ctx.buf(X.size() * 2, X.data());
    auto bW = g_ctx.buf(W.size() * 2, W.data());
    auto bW8 = g_ctx.buf(N * K);
    auto bSc = g_ctx.buf(N * 4);
    auto bRefBf = g_ctx.buf(M * N * 2);
    auto bRefF32 = g_ctx.buf(M * N * 4);
    auto bOutBf = g_ctx.buf(M * N * 2);
    auto bOutF32 = g_ctx.buf(M * N * 4);

    struct QuantParams { uint32_t N; uint32_t K; } qp{N, K};
    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
    GemvParams gp_bf{M, N, K, 0u};
    GemvParams gp_f32{M, N, K, 1u};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:p_quant];
    [enc setBuffer:bW offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p_gemv];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBuffer:bRefBf offset:0 atIndex:3];
    [enc setBuffer:bRefF32 offset:0 atIndex:4];
    [enc setBytes:&gp_bf length:sizeof(gp_bf) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_tiled];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBuffer:bOutBf offset:0 atIndex:3];
    [enc setBuffer:bOutF32 offset:0 atIndex:4];
    [enc setBytes:&gp_bf length:sizeof(gp_bf) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_gemv];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBuffer:bRefBf offset:0 atIndex:3];
    [enc setBuffer:bRefF32 offset:0 atIndex:4];
    [enc setBytes:&gp_f32 length:sizeof(gp_f32) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_tiled];
    [enc setBuffer:bX offset:0 atIndex:0];
    [enc setBuffer:bW8 offset:0 atIndex:1];
    [enc setBuffer:bSc offset:0 atIndex:2];
    [enc setBuffer:bOutBf offset:0 atIndex:3];
    [enc setBuffer:bOutF32 offset:0 atIndex:4];
    [enc setBytes:&gp_f32 length:sizeof(gp_f32) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* r_bf = (const uint16_t*)bRefBf.contents;
    const uint16_t* o_bf = (const uint16_t*)bOutBf.contents;
    const float* r_f32 = (const float*)bRefF32.contents;
    const float* o_f32 = (const float*)bOutF32.contents;
    float max_bf = 0.0f, max_f32 = 0.0f;
    for (uint32_t i = 0; i < M * N; ++i) {
        float vb = bf16_to_f32(o_bf[i]);
        float vr = bf16_to_f32(r_bf[i]);
        EXPECT_TRUE(std::isfinite(vb) && std::isfinite(o_f32[i]));
        max_bf = std::max(max_bf, std::fabs(vb - vr));
        max_f32 = std::max(max_f32, std::fabs(o_f32[i] - r_f32[i]));
    }
    EXPECT_TRUE(max_bf < 2e-2f);
    EXPECT_TRUE(max_f32 < 1e-4f);
}

static void test_prefill_kernels_parity() {
    auto p_bf64 = g_ctx.pso("bf16_gemm_tiled64_kernel");
    auto p_bfgv = g_ctx.pso("bf16_gemv_kernel");
    auto p_ctrl_p = g_ctx.pso("ctrl_gf_blend_prefill_kernel");
    auto p_sconv_st_p = g_ctx.pso("sconv_static_prefill_kernel");
    auto p_sconv_st_r = g_ctx.pso("sconv_static_kernel");
    auto p_sconv_dy_p = g_ctx.pso("sconv_dynamic_prefill_kernel");
    auto p_sconv_dy_r = g_ctx.pso("sconv_dynamic_kernel");
    auto p_rel_t = g_ctx.pso("rel_logits_matmul_tiled_kernel");
    auto p_rel_r = g_ctx.pso("rel_logits_matmul_kernel");
    auto p_loc_p = g_ctx.pso("attention_local_prefill_kernel");
    auto p_loc_r = g_ctx.pso("attention_kernel");
    EXPECT_TRUE(p_bf64 && p_bfgv && p_ctrl_p && p_sconv_st_p && p_sconv_st_r &&
                p_sconv_dy_p && p_sconv_dy_r && p_rel_t && p_rel_r && p_loc_p && p_loc_r);
    if (!p_bf64 || !p_ctrl_p || !p_sconv_st_p || !p_sconv_dy_p || !p_rel_t || !p_loc_p) return;

    {
        const uint32_t M = 97, N = 193, K = 128;
        std::vector<uint16_t> X(M * K), W(N * K);
        for (uint32_t i = 0; i < M * K; ++i) X[i] = f32_to_bf16(0.25f * sinf(0.07f * (float)i));
        for (uint32_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(0.25f * cosf(0.11f * (float)i));
        auto bX = g_ctx.buf(X.size() * 2, X.data());
        auto bW = g_ctx.buf(W.size() * 2, W.data());
        auto bRef = g_ctx.buf(M * N * 2);
        auto bOut = g_ctx.buf(M * N * 2);
        auto bDum = g_ctx.buf(16);
        struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; } gp{M, N, K, 0u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_bfgv];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bRef offset:0 atIndex:2];
        [enc setBuffer:bDum offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_bf64];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* r = (const uint16_t*)bRef.contents;
        const uint16_t* o = (const uint16_t*)bOut.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o[i]) - bf16_to_f32(r[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        const uint32_t T = 67, D = 192, rank = 64;
        std::vector<uint16_t> h(T * rank), gw(D * rank), fw(D * rank);
        std::vector<float> dst(T * D), msg(T * D);
        for (uint32_t i = 0; i < T * rank; ++i) h[i] = f32_to_bf16(0.2f * sinf(0.13f * (float)i));
        for (uint32_t i = 0; i < D * rank; ++i) {
            gw[i] = f32_to_bf16(0.15f * cosf(0.09f * (float)i));
            fw[i] = f32_to_bf16(0.15f * sinf(0.05f * (float)i));
        }
        for (uint32_t i = 0; i < T * D; ++i) {
            dst[i] = 0.5f * cosf(0.03f * (float)i);
            msg[i] = 0.5f * sinf(0.04f * (float)i);
        }
        auto bh = g_ctx.buf(h.size() * 2, h.data());
        auto bgw = g_ctx.buf(gw.size() * 2, gw.data());
        auto bfw = g_ctx.buf(fw.size() * 2, fw.data());
        auto bdst = g_ctx.buf(dst.size() * 4, dst.data());
        auto bmsg = g_ctx.buf(msg.size() * 4, msg.data());
        auto bout = g_ctx.buf(T * D * 4);
        struct CtrlParams { uint32_t T; uint32_t D; uint32_t rank; float eps; } cp{T, D, rank, 1e-6f};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ctrl_p];
        [enc setBuffer:bh offset:0 atIndex:0];
        [enc setBuffer:bgw offset:0 atIndex:1];
        [enc setBuffer:bfw offset:0 atIndex:2];
        [enc setBuffer:bdst offset:0 atIndex:3];
        [enc setBuffer:bmsg offset:0 atIndex:4];
        [enc setBuffer:bout offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const float* o = (const float*)bout.contents;
        float max_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float g = 0.0f, f = 0.0f;
                for (uint32_t r = 0; r < rank; ++r) {
                    float hv = bf16_to_f32(h[t * rank + r]);
                    g += bf16_to_f32(gw[d * rank + r]) * hv;
                    f += bf16_to_f32(fw[d * rank + r]) * hv;
                }
                float ref = (1.0f - tanhf(std::max(-20.0f, std::min(20.0f, f)))) * dst[t * D + d] +
                            tanhf(std::max(-20.0f, std::min(20.0f, g))) * msg[t * D + d];
                max_err = std::max(max_err, std::fabs(o[t * D + d] - ref));
            }
        }
        EXPECT_TRUE(max_err < 1e-3f);
    }

    {
        const uint32_t T = 73, C = 128;
        std::vector<uint16_t> x(T * C), w(C * 4), st0(3 * C);
        for (uint32_t i = 0; i < T * C; ++i) x[i] = f32_to_bf16(sinf((float)i * 0.07f));
        for (uint32_t i = 0; i < C * 4; ++i) w[i] = f32_to_bf16(0.25f * cosf((float)i * 0.13f));
        for (uint32_t i = 0; i < 3 * C; ++i) st0[i] = f32_to_bf16(0.3f * sinf((float)i * 0.19f));
        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bw = g_ctx.buf(w.size() * 2, w.data());
        auto bst_r = g_ctx.buf(st0.size() * 2, st0.data());
        auto bst_p = g_ctx.buf(st0.size() * 2, st0.data());
        auto bout_r = g_ctx.buf(T * C * 2);
        auto bout_p = g_ctx.buf(T * C * 2);
        auto bsnap = g_ctx.buf(16);
        struct StaticParams { uint32_t T; uint32_t C; uint32_t has_snap; } sp{T, C, 0u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sconv_st_r];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bst_r offset:0 atIndex:2];
        [enc setBuffer:bout_r offset:0 atIndex:3];
        [enc setBuffer:bsnap offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_sconv_st_p];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bst_p offset:0 atIndex:2];
        [enc setBuffer:bout_p offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(C, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* rr = (const uint16_t*)bout_r.contents;
        const uint16_t* pp = (const uint16_t*)bout_p.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < T * C; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(pp[i]) - bf16_to_f32(rr[i])));
        EXPECT_TRUE(max_err < 1e-4f);
    }

    {
        const uint32_t T = 73, nkv = 4, hd = 32, C = nkv * hd;
        std::vector<uint16_t> x(T * C), sw(4 * C), dw(T * nkv * 4), st0(3 * C);
        for (uint32_t i = 0; i < T * C; ++i) x[i] = f32_to_bf16(sinf((float)i * 0.07f));
        for (uint32_t i = 0; i < 4 * C; ++i) sw[i] = f32_to_bf16(0.2f * cosf((float)i * 0.11f));
        for (uint32_t i = 0; i < T * nkv * 4; ++i) dw[i] = f32_to_bf16(0.15f * sinf((float)i * 0.17f));
        for (uint32_t i = 0; i < 3 * C; ++i) st0[i] = f32_to_bf16(0.3f * cosf((float)i * 0.19f));
        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bsw = g_ctx.buf(sw.size() * 2, sw.data());
        auto bdw = g_ctx.buf(dw.size() * 2, dw.data());
        auto bst_r = g_ctx.buf(st0.size() * 2, st0.data());
        auto bst_p = g_ctx.buf(st0.size() * 2, st0.data());
        auto bout_r = g_ctx.buf(T * C * 2);
        auto bout_p = g_ctx.buf(T * C * 2);
        auto bsnap = g_ctx.buf(16);
        struct DynParams { uint32_t T; uint32_t nkv; uint32_t hd; uint32_t has_snap; } dp{T, nkv, hd, 0u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sconv_dy_r];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bsw offset:0 atIndex:1];
        [enc setBuffer:bdw offset:0 atIndex:2];
        [enc setBuffer:bst_r offset:0 atIndex:3];
        [enc setBuffer:bout_r offset:0 atIndex:4];
        [enc setBuffer:bsnap offset:0 atIndex:5];
        [enc setBytes:&dp length:sizeof(dp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_sconv_dy_p];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bsw offset:0 atIndex:1];
        [enc setBuffer:bdw offset:0 atIndex:2];
        [enc setBuffer:bst_p offset:0 atIndex:3];
        [enc setBuffer:bout_p offset:0 atIndex:4];
        [enc setBytes:&dp length:sizeof(dp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* rr = (const uint16_t*)bout_r.contents;
        const uint16_t* pp = (const uint16_t*)bout_p.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < T * C; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(pp[i]) - bf16_to_f32(rr[i])));
        EXPECT_TRUE(max_err < 1e-4f);
    }

    {
        const uint32_t M = 75, d_rel = 32, rel_ext = 128;
        std::vector<uint16_t> R(M * d_rel), P(d_rel * rel_ext);
        for (uint32_t i = 0; i < M * d_rel; ++i) R[i] = f32_to_bf16(0.3f * sinf(0.11f * (float)i));
        for (uint32_t i = 0; i < d_rel * rel_ext; ++i) P[i] = f32_to_bf16(0.25f * cosf(0.07f * (float)i));
        auto bR = g_ctx.buf(R.size() * 2, R.data());
        auto bP = g_ctx.buf(P.size() * 2, P.data());
        auto bRef = g_ctx.buf(M * rel_ext * 2);
        auto bOut = g_ctx.buf(M * rel_ext * 2);
        struct RelMatmulParams { uint32_t M; uint32_t d_rel; uint32_t rel_extent; } rmp{M, d_rel, rel_ext};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_rel_r];
        [enc setBuffer:bR offset:0 atIndex:0];
        [enc setBuffer:bP offset:0 atIndex:1];
        [enc setBuffer:bRef offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rel_ext, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc setComputePipelineState:p_rel_t];
        [enc setBuffer:bR offset:0 atIndex:0];
        [enc setBuffer:bP offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((rel_ext + 31) / 32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* rr = (const uint16_t*)bRef.contents;
        const uint16_t* oo = (const uint16_t*)bOut.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < M * rel_ext; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(oo[i]) - bf16_to_f32(rr[i])));
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        const uint32_t start_pos = 50, T = 73, cap = 128, win = 64, nh = 4, nkv = 2, hd = 128, rext = 64;
        std::vector<uint16_t> Q(T * nh * hd), K(cap * nkv * hd), V(cap * nkv * hd);
        std::vector<uint16_t> rel(T * nh * rext), gate(T * nh * hd), sinks(T * nh);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = f32_to_bf16(0.25f * sinf(0.05f * (float)i));
        for (size_t i = 0; i < K.size(); ++i) K[i] = f32_to_bf16(0.25f * cosf(0.07f * (float)i));
        for (size_t i = 0; i < V.size(); ++i) V[i] = f32_to_bf16(0.3f * sinf(0.09f * (float)i));
        for (size_t i = 0; i < rel.size(); ++i) rel[i] = f32_to_bf16(0.1f * cosf(0.13f * (float)i));
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = f32_to_bf16(0.4f * sinf(0.03f * (float)i));
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.5f + 0.1f * (float)(i & 7u));
        auto bQ = g_ctx.buf(Q.size() * 2, Q.data());
        auto bK = g_ctx.buf(K.size() * 2, K.data());
        auto bV = g_ctx.buf(V.size() * 2, V.data());
        auto bRel = g_ctx.buf(rel.size() * 2, rel.data());
        auto bGate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bSinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bRef = g_ctx.buf(Q.size() * 2);
        auto bOut = g_ctx.buf(Q.size() * 2);
        struct AttnParams { uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent; };
        AttnParams ap{start_pos, T, cap, 1u, win, nh, nkv, hd, rext};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_loc_r];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bRel offset:0 atIndex:3];
        [enc setBuffer:bGate offset:0 atIndex:4];
        [enc setBuffer:bSinks offset:0 atIndex:5];
        [enc setBuffer:bRef offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:p_loc_p];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bRel offset:0 atIndex:3];
        [enc setBuffer:bGate offset:0 atIndex:4];
        [enc setBuffer:bSinks offset:0 atIndex:5];
        [enc setBuffer:bOut offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (T + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* rr = (const uint16_t*)bRef.contents;
        const uint16_t* oo = (const uint16_t*)bOut.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < Q.size(); ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(oo[i]) - bf16_to_f32(rr[i])));
        EXPECT_TRUE(max_err < 2e-2f);

        auto p_loc32 = [g_ctx.lib newFunctionWithName:@"attention_local_prefill32_kernel"];
        if (p_loc32) {
            NSError* err = nil;
            id<MTLComputePipelineState> pso32 = [g_ctx.dev newComputePipelineStateWithFunction:p_loc32 error:&err];
            EXPECT_TRUE(pso32 != nil);
            auto bOut32 = g_ctx.buf(Q.size() * 2);
            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:pso32];
            [enc2 setBuffer:bQ offset:0 atIndex:0];
            [enc2 setBuffer:bK offset:0 atIndex:1];
            [enc2 setBuffer:bV offset:0 atIndex:2];
            [enc2 setBuffer:bRel offset:0 atIndex:3];
            [enc2 setBuffer:bGate offset:0 atIndex:4];
            [enc2 setBuffer:bSinks offset:0 atIndex:5];
            [enc2 setBuffer:bOut32 offset:0 atIndex:6];
            [enc2 setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc2 dispatchThreadgroups:MTLSizeMake(nh, (T + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));
            const uint16_t* o32 = (const uint16_t*)bOut32.contents;
            float max_err32 = 0.0f;
            for (size_t i = 0; i < Q.size(); ++i) max_err32 = std::max(max_err32, std::fabs(bf16_to_f32(o32[i]) - bf16_to_f32(rr[i])));
            EXPECT_TRUE(max_err32 < 2e-2f);
        }
    }

    {
        id<MTLFunction> f_rmpp = [g_ctx.lib newFunctionWithName:@"moe_router_logits_mpp_kernel"];
        id<MTLFunction> f_bt64 = [g_ctx.lib newFunctionWithName:@"moe_build_tiles64_kernel"];
        id<MTLFunction> f_w13 = [g_ctx.lib newFunctionWithName:@"moe_nvfp4_w13_tiled64_kernel"];
        id<MTLFunction> f_w2 = [g_ctx.lib newFunctionWithName:@"moe_nvfp4_w2_tiled64_kernel"];
        if (f_rmpp && f_bt64 && f_w13 && f_w2) {
            NSError* err = nil;
            id<MTLComputePipelineState> p_rmpp = [g_ctx.dev newComputePipelineStateWithFunction:f_rmpp error:&err];
            id<MTLComputePipelineState> p_bt64 = [g_ctx.dev newComputePipelineStateWithFunction:f_bt64 error:&err];
            id<MTLComputePipelineState> p_t13 = [g_ctx.dev newComputePipelineStateWithFunction:f_w13 error:&err];
            id<MTLComputePipelineState> p_t2 = [g_ctx.dev newComputePipelineStateWithFunction:f_w2 error:&err];
            auto p_rlog = g_ctx.pso("moe_router_logits_kernel");
            auto p_rtop = g_ctx.pso("moe_router_topk_kernel");
            auto p_grp = g_ctx.pso("moe_group_tokens_kernel");
            auto p_g13 = g_ctx.pso("moe_nvfp4_w13_grouped_kernel");
            auto p_g2 = g_ctx.pso("moe_nvfp4_w2_grouped_kernel");
            auto p_red = g_ctx.pso("moe_reduce_k_kernel");
            EXPECT_TRUE(p_rmpp && p_bt64 && p_t13 && p_t2);

            const uint32_t T = 73, D = 128, inter = 64, E = 16, K = 4;
            std::vector<uint16_t> x(T * D), gw(E * D);
            std::vector<float> gb(E);
            for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.25f * sinf(0.09f * (float)i));
            for (uint32_t i = 0; i < E * D; ++i) gw[i] = f32_to_bf16(0.2f * cosf(0.05f * (float)i));
            for (uint32_t e = 0; e < E; ++e) gb[e] = 0.04f * (float)((int)e - 8);
            std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2)), w13_sc(E * 2 * inter * (D / 16), 0x38);
            std::vector<uint8_t> w2_u8(E * D * (inter / 2)), w2_sc(E * D * (inter / 16), 0x38);
            std::vector<float> w13_amax(E, 0.8f), w2_amax(E, 0.7f), denom = {1.0f};
            for (size_t i = 0; i < w13_u8.size(); ++i) w13_u8[i] = (uint8_t)((((i * 3u + 1u) & 15u)) | ((((i * 5u + 2u) & 15u)) << 4));
            for (size_t i = 0; i < w2_u8.size(); ++i) w2_u8[i] = (uint8_t)((((i * 7u + 1u) & 15u)) | ((((i * 3u + 2u) & 15u)) << 4));

            auto bx = g_ctx.buf(x.size() * 2, x.data());
            auto bgw = g_ctx.buf(gw.size() * 2, gw.data());
            auto bgb = g_ctx.buf(gb.size() * 4, gb.data());
            auto br_ref = g_ctx.buf(T * E * 4);
            auto br_mpp = g_ctx.buf(T * E * 4);
            auto bids = g_ctx.buf(T * K * 4);
            auto bwts = g_ctx.buf(T * K * 4);
            auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
            auto bs13 = g_ctx.buf(w13_sc.size(), w13_sc.data());
            auto ba13 = g_ctx.buf(w13_amax.size() * 4, w13_amax.data());
            auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
            auto bs2 = g_ctx.buf(w2_sc.size(), w2_sc.data());
            auto ba2 = g_ctx.buf(w2_amax.size() * 4, w2_amax.data());
            auto bden = g_ctx.buf(4, denom.data());
            auto boffs = g_ctx.buf((E + 1) * 4);
            auto bsort = g_ctx.buf(T * K * 4);
            uint32_t max_tiles = (T * K + 63u) / 64u + E;
            auto btiles = g_ctx.buf(max_tiles * 8);
            auto btcnt = g_ctx.buf(4);
            auto bact_ref = g_ctx.buf(T * K * inter * 4);
            auto bact_t64 = g_ctx.buf(T * K * inter * 4);
            auto bw2_ref = g_ctx.buf(T * K * D * 2);
            auto bw2_t64 = g_ctx.buf(T * K * D * 2);
            auto bout_ref = g_ctx.buf(T * D * 2);
            auto bout_t64 = g_ctx.buf(T * D * 2);

            struct RouterParams { uint32_t T, D, E, K; float route_scale; } rp{T, D, E, K, 2.0f};
            struct MoeGroupParams { uint32_t total_tk, E; } gp{T * K, E};
            struct MoeParams { uint32_t T, D, inter, K; float gate_cap, up_cap; } mp{T, D, inter, K, 4.0f, 25.0f};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rlog];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bgw offset:0 atIndex:1];
            [enc setBuffer:br_ref offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(E, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_rmpp];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bgw offset:0 atIndex:1];
            [enc setBuffer:br_mpp offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((E + 63) / 64, (T + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_rtop];
            [enc setBuffer:br_ref offset:0 atIndex:0];
            [enc setBuffer:bgb offset:0 atIndex:1];
            [enc setBuffer:bids offset:0 atIndex:2];
            [enc setBuffer:bwts offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_grp];
            [enc setBuffer:bids offset:0 atIndex:0];
            [enc setBuffer:boffs offset:0 atIndex:1];
            [enc setBuffer:bsort offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_g13];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bwts offset:0 atIndex:1];
            [enc setBuffer:boffs offset:0 atIndex:2];
            [enc setBuffer:bsort offset:0 atIndex:3];
            [enc setBuffer:bw13 offset:0 atIndex:4];
            [enc setBuffer:bs13 offset:0 atIndex:5];
            [enc setBuffer:ba13 offset:0 atIndex:6];
            [enc setBuffer:bden offset:0 atIndex:7];
            [enc setBuffer:bact_ref offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 31) / 32, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_g2];
            [enc setBuffer:bact_ref offset:0 atIndex:0];
            [enc setBuffer:boffs offset:0 atIndex:1];
            [enc setBuffer:bsort offset:0 atIndex:2];
            [enc setBuffer:bw2 offset:0 atIndex:3];
            [enc setBuffer:bs2 offset:0 atIndex:4];
            [enc setBuffer:ba2 offset:0 atIndex:5];
            [enc setBuffer:bden offset:0 atIndex:6];
            [enc setBuffer:bw2_ref offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_red];
            [enc setBuffer:bw2_ref offset:0 atIndex:0];
            [enc setBuffer:bout_ref offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_bt64];
            [enc setBuffer:boffs offset:0 atIndex:0];
            [enc setBuffer:btiles offset:0 atIndex:1];
            [enc setBuffer:btcnt offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:p_t13];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bwts offset:0 atIndex:1];
            [enc setBuffer:boffs offset:0 atIndex:2];
            [enc setBuffer:bsort offset:0 atIndex:3];
            [enc setBuffer:bw13 offset:0 atIndex:4];
            [enc setBuffer:bs13 offset:0 atIndex:5];
            [enc setBuffer:ba13 offset:0 atIndex:6];
            [enc setBuffer:bden offset:0 atIndex:7];
            [enc setBuffer:bact_t64 offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc setBuffer:btiles offset:0 atIndex:10];
            [enc setBuffer:btcnt offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 31) / 32, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_t2];
            [enc setBuffer:bact_t64 offset:0 atIndex:0];
            [enc setBuffer:boffs offset:0 atIndex:1];
            [enc setBuffer:bsort offset:0 atIndex:2];
            [enc setBuffer:bw2 offset:0 atIndex:3];
            [enc setBuffer:bs2 offset:0 atIndex:4];
            [enc setBuffer:ba2 offset:0 atIndex:5];
            [enc setBuffer:bden offset:0 atIndex:6];
            [enc setBuffer:bw2_t64 offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc setBuffer:btiles offset:0 atIndex:9];
            [enc setBuffer:btcnt offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63) / 64, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_red];
            [enc setBuffer:bw2_t64 offset:0 atIndex:0];
            [enc setBuffer:bout_t64 offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const float* rr_log = (const float*)br_ref.contents;
            const float* mm_log = (const float*)br_mpp.contents;
            float max_rerr = 0.0f;
            for (uint32_t i = 0; i < T * E; ++i) max_rerr = std::max(max_rerr, std::fabs(mm_log[i] - rr_log[i]));
            EXPECT_TRUE(max_rerr < 2e-2f);

            const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
            const uint16_t* o_t64 = (const uint16_t*)bout_t64.contents;
            float max_merr = 0.0f;
            for (uint32_t i = 0; i < T * D; ++i) max_merr = std::max(max_merr, std::fabs(bf16_to_f32(o_t64[i]) - bf16_to_f32(o_ref[i])));
            EXPECT_TRUE(max_merr < 5e-2f);
        }
    }
}

static void test_decode_ceiling_kernels() {
    auto p_bsg = g_ctx.pso("bf16_small_gemm_kernel");
    auto p_bgv = g_ctx.pso("bf16_gemv_kernel");
    auto p_gact = g_ctx.pso("moe_group_tokens_active_kernel");
    EXPECT_TRUE(p_bsg && p_bgv && p_gact);
    if (!p_bsg || !p_bgv || !p_gact) return;

    for (uint32_t M : {2u, 7u, 8u}) {
        const uint32_t N = 64, K = 256;
        std::vector<uint16_t> X(M * K), W(N * K);
        for (uint32_t i = 0; i < M * K; ++i) X[i] = f32_to_bf16(0.25f * sinf(0.11f * (float)i));
        for (uint32_t i = 0; i < N * K; ++i) W[i] = f32_to_bf16(0.25f * cosf(0.07f * (float)i));
        auto bX = g_ctx.buf(X.size() * 2, X.data());
        auto bW = g_ctx.buf(W.size() * 2, W.data());
        auto bRef = g_ctx.buf(M * N * 2);
        auto bOut = g_ctx.buf(M * N * 2);
        auto bDum = g_ctx.buf(16);
        struct GemvParams { uint32_t M, N, K, out_fp32; } gp{M, N, K, 0u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_bgv];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bRef offset:0 atIndex:2];
        [enc setBuffer:bDum offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_bsg];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBuffer:bDum offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* r = (const uint16_t*)bRef.contents;
        const uint16_t* o = (const uint16_t*)bOut.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < M * N; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(o[i]) - bf16_to_f32(r[i])));
        EXPECT_TRUE(max_err < 1e-2f);
    }

    {
        auto p_nv13 = g_ctx.pso("moe_nvfp4_w13_kernel");
        auto p_nv2 = g_ctx.pso("moe_nvfp4_w2_kernel");
        auto p_d13 = g_ctx.pso("moe_nvfp4_w13_dedup_active_kernel");
        auto p_d2 = g_ctx.pso("moe_nvfp4_w2_dedup_active_kernel");
        auto p_red = g_ctx.pso("moe_reduce_k_kernel");
        EXPECT_TRUE(p_nv13 && p_nv2 && p_d13 && p_d2 && p_red);

        const uint32_t T = 8, D = 64, inter = 32, E = 16, K = 4;
        std::vector<uint16_t> x(T * D);
        std::vector<int32_t> tids(T * K);
        std::vector<float> twts(T * K);
        for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.3f * sinf(0.13f * (float)i));
        for (uint32_t t = 0; t < T; ++t) {
            tids[t * K + 0] = (t < 7u) ? 3 : 5;
            tids[t * K + 1] = 1;
            tids[t * K + 2] = (int32_t)((t + 6u) % E);
            tids[t * K + 3] = (int32_t)((t + 10u) % E);
            for (uint32_t k = 0; k < K; ++k) twts[t * K + k] = 0.25f;
        }
        std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2)), w13_sc(E * 2 * inter * (D / 16), 0x38);
        std::vector<uint8_t> w2_u8(E * D * (inter / 2)), w2_sc(E * D * (inter / 16), 0x38);
        std::vector<float> w13_amax(E, 0.8f), w2_amax(E, 0.7f), denom = {1.0f};
        for (size_t i = 0; i < w13_u8.size(); ++i) w13_u8[i] = (uint8_t)((((i * 3u + 1u) & 15u)) | ((((i * 5u + 2u) & 15u)) << 4));
        for (size_t i = 0; i < w2_u8.size(); ++i) w2_u8[i] = (uint8_t)((((i * 7u + 1u) & 15u)) | ((((i * 3u + 2u) & 15u)) << 4));

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bids = g_ctx.buf(tids.size() * 4, tids.data());
        auto bwts = g_ctx.buf(twts.size() * 4, twts.data());
        auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
        auto bs13 = g_ctx.buf(w13_sc.size(), w13_sc.data());
        auto ba13 = g_ctx.buf(w13_amax.size() * 4, w13_amax.data());
        auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
        auto bs2 = g_ctx.buf(w2_sc.size(), w2_sc.data());
        auto ba2 = g_ctx.buf(w2_amax.size() * 4, w2_amax.data());
        auto bden = g_ctx.buf(4, denom.data());
        auto boffs = g_ctx.buf((E + 1) * 4);
        auto bsort = g_ctx.buf(T * K * 4);
        auto bact_exp = g_ctx.buf(E * 4);
        auto bact_cnt = g_ctx.buf(4);
        auto bact_ref = g_ctx.buf(T * K * inter * 4);
        auto bact_ded = g_ctx.buf(T * K * inter * 4);
        auto bw2_ded = g_ctx.buf(T * K * D * 2);
        auto bout_ref = g_ctx.buf(T * D * 2);
        auto bout_ded = g_ctx.buf(T * D * 2);

        struct MoeGroupParams { uint32_t total_tk, E; } gp{T * K, E};
        struct MoeParams { uint32_t T, D, inter, K; float gate_cap, up_cap; } mp{T, D, inter, K, 4.0f, 25.0f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_nv13];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bwts offset:0 atIndex:2];
        [enc setBuffer:bw13 offset:0 atIndex:3];
        [enc setBuffer:bs13 offset:0 atIndex:4];
        [enc setBuffer:ba13 offset:0 atIndex:5];
        [enc setBuffer:bden offset:0 atIndex:6];
        [enc setBuffer:bact_ref offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_nv2];
        [enc setBuffer:bact_ref offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bs2 offset:0 atIndex:3];
        [enc setBuffer:ba2 offset:0 atIndex:4];
        [enc setBuffer:bden offset:0 atIndex:5];
        [enc setBuffer:bout_ref offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_gact];
        [enc setBuffer:bids offset:0 atIndex:0];
        [enc setBuffer:boffs offset:0 atIndex:1];
        [enc setBuffer:bsort offset:0 atIndex:2];
        [enc setBuffer:bact_exp offset:0 atIndex:3];
        [enc setBuffer:bact_cnt offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_d13];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bwts offset:0 atIndex:1];
        [enc setBuffer:boffs offset:0 atIndex:2];
        [enc setBuffer:bsort offset:0 atIndex:3];
        [enc setBuffer:bw13 offset:0 atIndex:4];
        [enc setBuffer:bs13 offset:0 atIndex:5];
        [enc setBuffer:ba13 offset:0 atIndex:6];
        [enc setBuffer:bden offset:0 atIndex:7];
        [enc setBuffer:bact_ded offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc setBuffer:bact_exp offset:0 atIndex:10];
        [enc setBuffer:bact_cnt offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_d2];
        [enc setBuffer:bact_ded offset:0 atIndex:0];
        [enc setBuffer:boffs offset:0 atIndex:1];
        [enc setBuffer:bsort offset:0 atIndex:2];
        [enc setBuffer:bw2 offset:0 atIndex:3];
        [enc setBuffer:bs2 offset:0 atIndex:4];
        [enc setBuffer:ba2 offset:0 atIndex:5];
        [enc setBuffer:bden offset:0 atIndex:6];
        [enc setBuffer:bw2_ded offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc setBuffer:bact_exp offset:0 atIndex:9];
        [enc setBuffer:bact_cnt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:bw2_ded offset:0 atIndex:0];
        [enc setBuffer:bout_ded offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint32_t* cnt = (const uint32_t*)bact_cnt.contents;
        EXPECT_TRUE(cnt[0] > 0u && cnt[0] <= E);

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_ded = (const uint16_t*)bout_ded.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < T * D; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ded[i]) - bf16_to_f32(o_ref[i])));
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        auto p_mx13 = g_ctx.pso("moe_mxfp8_w13_kernel");
        auto p_mx2 = g_ctx.pso("moe_mxfp8_w2_kernel");
        auto p_dm13 = g_ctx.pso("moe_mxfp8_w13_dedup_active_kernel");
        auto p_dm2 = g_ctx.pso("moe_mxfp8_w2_dedup_active_kernel");
        auto p_red = g_ctx.pso("moe_reduce_k_kernel");
        EXPECT_TRUE(p_mx13 && p_mx2 && p_dm13 && p_dm2 && p_red);

        const uint32_t T = 8, D = 64, inter = 32, E = 16, K = 4;
        std::vector<uint16_t> x(T * D);
        std::vector<int32_t> tids(T * K);
        std::vector<float> twts(T * K);
        for (uint32_t i = 0; i < T * D; ++i) x[i] = f32_to_bf16(0.25f * sinf(0.11f * (float)i));
        for (uint32_t t = 0; t < T; ++t) {
            tids[t * K + 0] = (t < 7u) ? 2 : 4;
            tids[t * K + 1] = 0;
            tids[t * K + 2] = (int32_t)((t + 5u) % E);
            tids[t * K + 3] = (int32_t)((t + 9u) % E);
            for (uint32_t k = 0; k < K; ++k) twts[t * K + k] = 0.25f;
        }
        std::vector<uint8_t> w13_u8(E * 2 * inter * D), w13_sc(E * 2 * inter * (D / 32), 127);
        std::vector<uint8_t> w2_u8(E * D * inter), w2_sc(E * D * (inter / 32), 127);
        for (size_t i = 0; i < w13_u8.size(); ++i) w13_u8[i] = (uint8_t)(((i & 1u) ? 0xB0u : 0x30u) + (i % 15u));
        for (size_t i = 0; i < w2_u8.size(); ++i) w2_u8[i] = (uint8_t)(((i & 1u) ? 0xB0u : 0x30u) + ((i * 3u) % 15u));

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bids = g_ctx.buf(tids.size() * 4, tids.data());
        auto bwts = g_ctx.buf(twts.size() * 4, twts.data());
        auto bw13 = g_ctx.buf(w13_u8.size(), w13_u8.data());
        auto bs13 = g_ctx.buf(w13_sc.size(), w13_sc.data());
        auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
        auto bs2 = g_ctx.buf(w2_sc.size(), w2_sc.data());
        auto boffs = g_ctx.buf((E + 1) * 4);
        auto bsort = g_ctx.buf(T * K * 4);
        auto bact_exp = g_ctx.buf(E * 4);
        auto bact_cnt = g_ctx.buf(4);
        auto bact_ref = g_ctx.buf(T * K * inter * 4);
        auto bact_ded = g_ctx.buf(T * K * inter * 4);
        auto bw2_ded = g_ctx.buf(T * K * D * 2);
        auto bout_ref = g_ctx.buf(T * D * 2);
        auto bout_ded = g_ctx.buf(T * D * 2);

        struct MoeGroupParams { uint32_t total_tk, E; } gp{T * K, E};
        struct MoeParams { uint32_t T, D, inter, K; float gate_cap, up_cap; } mp{T, D, inter, K, 4.0f, 25.0f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_mx13];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bwts offset:0 atIndex:2];
        [enc setBuffer:bw13 offset:0 atIndex:3];
        [enc setBuffer:bs13 offset:0 atIndex:4];
        [enc setBuffer:bact_ref offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_mx2];
        [enc setBuffer:bact_ref offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bs2 offset:0 atIndex:3];
        [enc setBuffer:bout_ref offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3) / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_gact];
        [enc setBuffer:bids offset:0 atIndex:0];
        [enc setBuffer:boffs offset:0 atIndex:1];
        [enc setBuffer:bsort offset:0 atIndex:2];
        [enc setBuffer:bact_exp offset:0 atIndex:3];
        [enc setBuffer:bact_cnt offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_dm13];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bwts offset:0 atIndex:1];
        [enc setBuffer:boffs offset:0 atIndex:2];
        [enc setBuffer:bsort offset:0 atIndex:3];
        [enc setBuffer:bw13 offset:0 atIndex:4];
        [enc setBuffer:bs13 offset:0 atIndex:5];
        [enc setBuffer:bact_ded offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc setBuffer:bact_exp offset:0 atIndex:8];
        [enc setBuffer:bact_cnt offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3) / 4, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_dm2];
        [enc setBuffer:bact_ded offset:0 atIndex:0];
        [enc setBuffer:boffs offset:0 atIndex:1];
        [enc setBuffer:bsort offset:0 atIndex:2];
        [enc setBuffer:bw2 offset:0 atIndex:3];
        [enc setBuffer:bs2 offset:0 atIndex:4];
        [enc setBuffer:bw2_ded offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc setBuffer:bact_exp offset:0 atIndex:7];
        [enc setBuffer:bact_cnt offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((D + 7) / 8, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_red];
        [enc setBuffer:bw2_ded offset:0 atIndex:0];
        [enc setBuffer:bout_ded offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_ded = (const uint16_t*)bout_ded.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < T * D; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ded[i]) - bf16_to_f32(o_ref[i])));
        EXPECT_TRUE(max_err < 2e-2f);
    }
}

static void test_vision_metal_kernels() {
    auto p_ln = g_ctx.pso("vision_layernorm_kernel");
    auto p_rope = g_ctx.pso("vision_add_bias_rope_kernel");
    auto p_attn = g_ctx.pso("vision_bidir_attn_kernel");
    auto p_merge = g_ctx.pso("vision_spatial_merge_kernel");
    auto p_scat = g_ctx.pso("vision_scatter_embeds_kernel");
    EXPECT_TRUE(p_ln != nil && p_rope != nil && p_attn != nil && p_merge != nil && p_scat != nil);
    if (!p_ln || !p_rope || !p_attn || !p_merge || !p_scat) return;

    struct VisionLnParams { uint32_t S; uint32_t D; float eps; };
    struct VisionRopeParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; uint32_t gw; float theta; };
    struct VisionAttnParams { uint32_t S; uint32_t n_heads; uint32_t head_dim; };
    struct VisionMergeParams { uint32_t gh; uint32_t gw; uint32_t D; };
    struct VisionScatterParams { uint32_t n_img_toks; int32_t start_pos; uint32_t T; uint32_t D; };

    {
        const uint32_t S = 5, D = 64;
        const float eps = 1e-5f;
        std::vector<uint16_t> hx(S * D), hw(D), hb(D);
        for (uint32_t i = 0; i < S * D; ++i) hx[i] = f32_to_bf16(0.5f * sinf(0.13f * (float)i) + 0.25f);
        for (uint32_t d = 0; d < D; ++d) {
            hw[d] = f32_to_bf16(1.0f + 0.05f * cosf(0.2f * (float)d));
            hb[d] = f32_to_bf16(-0.1f + 0.02f * sinf(0.3f * (float)d));
        }
        auto bx = g_ctx.buf(hx.size() * 2, hx.data());
        auto bw = g_ctx.buf(hw.size() * 2, hw.data());
        auto bb = g_ctx.buf(hb.size() * 2, hb.data());
        auto bo = g_ctx.buf(S * D * 2);
        VisionLnParams p{S, D, eps};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ln];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* go = (const uint16_t*)bo.contents;
        float max_err = 0.0f;
        for (uint32_t s = 0; s < S; ++s) {
            float mean = 0.0f;
            for (uint32_t d = 0; d < D; ++d) mean += bf16_to_f32(hx[s * D + d]);
            mean /= (float)D;
            float var = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                float diff = bf16_to_f32(hx[s * D + d]) - mean;
                var += diff * diff;
            }
            float inv = 1.0f / sqrtf(var / (float)D + eps);
            for (uint32_t d = 0; d < D; ++d) {
                float ref = (bf16_to_f32(hx[s * D + d]) - mean) * inv * bf16_to_f32(hw[d]) + bf16_to_f32(hb[d]);
                max_err = std::max(max_err, std::fabs(bf16_to_f32(go[s * D + d]) - ref));
            }
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        const uint32_t gh = 2, gw = 2, S = 1 + gh * gw, n_heads = 2, hd = 64, D = n_heads * hd;
        std::vector<uint16_t> hq(S * D), hb(D);
        for (uint32_t i = 0; i < S * D; ++i) hq[i] = f32_to_bf16(0.4f * cosf(0.11f * (float)i));
        for (uint32_t d = 0; d < D; ++d) hb[d] = f32_to_bf16(0.05f * sinf(0.07f * (float)d));
        auto bq = g_ctx.buf(hq.size() * 2, hq.data());
        auto bb = g_ctx.buf(hb.size() * 2, hb.data());
        VisionRopeParams p{S, n_heads, hd, gw, 10000.0f};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_rope];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_heads * (hd / 2), S, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* gq = (const uint16_t*)bq.contents;
        for (uint32_t d = 0; d < D; ++d) {
            float ref_cls = bf16_to_f32(hq[d]) + bf16_to_f32(hb[d]);
            EXPECT_TRUE(std::fabs(bf16_to_f32(gq[d]) - ref_cls) < 2e-2f);
        }
        uint32_t half_hd = hd / 2;
        uint32_t quarter = hd / 4;
        float max_err = 0.0f;
        for (uint32_t s = 1; s < S; ++s) {
            uint32_t py = (s - 1) / gw;
            uint32_t px = (s - 1) % gw;
            for (uint32_t h = 0; h < n_heads; ++h) {
                for (uint32_t pair = 0; pair < half_hd; ++pair) {
                    uint32_t d0 = h * hd + 2 * pair;
                    uint32_t d1 = d0 + 1;
                    float x0 = bf16_to_f32(hq[s * D + d0]) + bf16_to_f32(hb[d0]);
                    float x1 = bf16_to_f32(hq[s * D + d1]) + bf16_to_f32(hb[d1]);
                    uint32_t fidx = (pair < quarter) ? pair : (pair - quarter);
                    float pos = (pair < quarter) ? (float)(px + 1) : (float)(py + 1);
                    float ang = pos * powf(10000.0f, -2.0f * (float)fidx / (float)half_hd);
                    float c = cosf(ang), sn = sinf(ang);
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(gq[s * D + d0]) - (x0 * c - x1 * sn)));
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(gq[s * D + d1]) - (x0 * sn + x1 * c)));
                }
            }
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        const uint32_t S = 6, n_heads = 2, hd = 64, D = n_heads * hd;
        std::vector<uint16_t> hq(S * D), hk(S * D), hv(S * D);
        for (uint32_t i = 0; i < S * D; ++i) {
            hq[i] = f32_to_bf16(0.3f * sinf(0.17f * (float)i));
            hk[i] = f32_to_bf16(0.3f * cosf(0.19f * (float)i));
            hv[i] = f32_to_bf16(0.4f * sinf(0.23f * (float)i + 0.5f));
        }
        auto bq = g_ctx.buf(hq.size() * 2, hq.data());
        auto bk = g_ctx.buf(hk.size() * 2, hk.data());
        auto bv = g_ctx.buf(hv.size() * 2, hv.data());
        auto bo = g_ctx.buf(S * D * 2);
        VisionAttnParams p{S, n_heads, hd};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_attn];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* go = (const uint16_t*)bo.contents;
        float inv_sqrt = 1.0f / sqrtf((float)hd);
        float max_err = 0.0f;
        for (uint32_t q = 0; q < S; ++q) {
            for (uint32_t h = 0; h < n_heads; ++h) {
                std::vector<float> scores(S);
                float mx = -1e30f;
                for (uint32_t k = 0; k < S; ++k) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) {
                        dot += bf16_to_f32(hq[(q * n_heads + h) * hd + d]) *
                               bf16_to_f32(hk[(k * n_heads + h) * hd + d]);
                    }
                    scores[k] = dot * inv_sqrt;
                    mx = std::max(mx, scores[k]);
                }
                float denom = 0.0f;
                for (uint32_t k = 0; k < S; ++k) {
                    scores[k] = expf(scores[k] - mx);
                    denom += scores[k];
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    float ref = 0.0f;
                    for (uint32_t k = 0; k < S; ++k) {
                        ref += (scores[k] / denom) * bf16_to_f32(hv[(k * n_heads + h) * hd + d]);
                    }
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(go[(q * n_heads + h) * hd + d]) - ref));
                }
            }
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        const uint32_t gh = 2, gw = 2, D = 8;
        const uint32_t S = 1 + (2 * gh) * (2 * gw);
        std::vector<uint16_t> hh(S * D);
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t d = 0; d < D; ++d) hh[s * D + d] = f32_to_bf16((float)(s * 10 + d));
        }
        auto bh = g_ctx.buf(hh.size() * 2, hh.data());
        auto bm = g_ctx.buf(gh * gw * 4 * D * 2);
        VisionMergeParams mp{gh, gw, D};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_merge];
        [enc setBuffer:bh offset:0 atIndex:0];
        [enc setBuffer:bm offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(4 * D, gh * gw, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* gm = (const uint16_t*)bm.contents;
        for (uint32_t gy = 0; gy < gh; ++gy) {
            for (uint32_t gx = 0; gx < gw; ++gx) {
                uint32_t m_idx = gy * gw + gx;
                for (uint32_t dy = 0; dy < 2; ++dy) {
                    for (uint32_t dx = 0; dx < 2; ++dx) {
                        uint32_t src_tok = 1 + (gy * 2 + dy) * (gw * 2) + (gx * 2 + dx);
                        uint32_t sub = dy * 2 + dx;
                        for (uint32_t d = 0; d < D; ++d) {
                            EXPECT_TRUE(gm[m_idx * 4 * D + sub * D + d] == hh[src_tok * D + d]);
                        }
                    }
                }
            }
        }
    }

    {
        const uint32_t T = 6, D = 16;
        std::vector<uint16_t> hstack(T * D, f32_to_bf16(1.0f));
        std::vector<uint16_t> himg(3 * D);
        for (uint32_t i = 0; i < 3 * D; ++i) himg[i] = f32_to_bf16(2.0f + 0.1f * (float)i);
        std::vector<int32_t> hpos = {2, 5, 9};
        auto bs = g_ctx.buf(hstack.size() * 2, hstack.data());
        auto bi = g_ctx.buf(himg.size() * 2, himg.data());
        auto bp = g_ctx.buf(hpos.size() * 4, hpos.data());
        VisionScatterParams sp{3u, 4, T, D};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_scat];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bi offset:0 atIndex:1];
        [enc setBuffer:bp offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, 3, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* gs = (const uint16_t*)bs.contents;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                if (t == 1) EXPECT_TRUE(gs[t * D + d] == himg[1 * D + d]);
                else if (t == 5) EXPECT_TRUE(gs[t * D + d] == himg[2 * D + d]);
                else EXPECT_TRUE(gs[t * D + d] == f32_to_bf16(1.0f));
            }
        }
    }
}

static void test_m5_opt_kernels_parity() {
    {
        struct PairRmsCtrlDownParams { uint32_t T; uint32_t D; uint32_t rank; float eps; };
        const uint32_t D = 128, rank = 64;
        std::vector<float> h_dest(D), h_msg(D);
        std::vector<uint16_t> h_w(rank * 2 * D);
        for (uint32_t i = 0; i < D; ++i) {
            h_dest[i] = std::sin(0.13f * (float)i + 0.5f);
            h_msg[i] = std::cos(0.17f * (float)i - 0.3f);
        }
        for (uint32_t i = 0; i < rank * 2 * D; ++i) {
            h_w[i] = f32_to_bf16(0.25f * std::sin(0.07f * (float)i));
        }
        auto b_dest = g_ctx.buf(D * 4, h_dest.data());
        auto b_msg = g_ctx.buf(D * 4, h_msg.data());
        auto b_w = g_ctx.buf(h_w.size() * 2, h_w.data());
        auto b_out = g_ctx.buf(rank * 2);

        auto p_fused = g_ctx.pso("pair_rms_ctrl_down_t1_kernel");
        PairRmsCtrlDownParams prp{1u, D, rank, 1e-6f};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_fused];
        [enc setBuffer:b_dest offset:0 atIndex:0];
        [enc setBuffer:b_msg offset:0 atIndex:1];
        [enc setBuffer:b_w offset:0 atIndex:2];
        [enc setBuffer:b_out offset:0 atIndex:3];
        [enc setBytes:&prp length:sizeof(prp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rank, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        float sd = 0.0f, sm = 0.0f;
        for (uint32_t d = 0; d < D; ++d) {
            sd += h_dest[d] * h_dest[d];
            sm += h_msg[d] * h_msg[d];
        }
        float inv_d = 1.0f / std::sqrt(sd / (float)D + 1e-6f);
        float inv_m = 1.0f / std::sqrt(sm / (float)D + 1e-6f);
        const uint16_t* got = (const uint16_t*)b_out.contents;
        for (uint32_t r = 0; r < rank; ++r) {
            float ref = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                ref += (h_dest[d] * inv_d) * bf16_to_f32(h_w[r * 2 * D + d]);
                ref += (h_msg[d] * inv_m) * bf16_to_f32(h_w[r * 2 * D + D + d]);
            }
            EXPECT_TRUE(std::fabs(bf16_to_f32(got[r]) - ref) <= 0.05f);
        }
    }

    {
        struct SconvStaticParams { uint32_t T; uint32_t C; uint32_t has_snap; };
        struct AttnPrepKVParams {
            uint32_t start_pos; uint32_t T; uint32_t cache_cap; uint32_t is_local;
            uint32_t n_kv_heads; uint32_t head_dim; float qk_clip; float eps;
        };
        struct SconvKvAttnPrepParams {
            uint32_t start_pos; uint32_t T; uint32_t cache_cap;
            uint32_t n_kv_heads; uint32_t head_dim; uint32_t has_snap;
            float qk_clip; float eps;
        };
        const uint32_t T = 6, n_kv = 2, hd = 128, C = n_kv * hd, cap = 32, start_pos = 5;
        std::vector<uint16_t> h_k(T * C), h_v(T * C), h_kw(C * 4), h_vw(C * 4), h_ks(3 * C), h_vs(3 * C);
        for (uint32_t i = 0; i < T * C; ++i) {
            h_k[i] = f32_to_bf16(std::sin(0.11f * (float)i));
            h_v[i] = f32_to_bf16(std::cos(0.09f * (float)i));
        }
        for (uint32_t i = 0; i < C * 4; ++i) {
            h_kw[i] = f32_to_bf16(0.2f * std::sin(0.05f * (float)i));
            h_vw[i] = f32_to_bf16(0.2f * std::cos(0.07f * (float)i));
        }
        for (uint32_t i = 0; i < 3 * C; ++i) {
            h_ks[i] = f32_to_bf16(0.3f * std::sin(0.19f * (float)i));
            h_vs[i] = f32_to_bf16(0.3f * std::cos(0.23f * (float)i));
        }
        auto bk = g_ctx.buf(h_k.size() * 2, h_k.data());
        auto bv = g_ctx.buf(h_v.size() * 2, h_v.data());
        auto bkw = g_ctx.buf(h_kw.size() * 2, h_kw.data());
        auto bvw = g_ctx.buf(h_vw.size() * 2, h_vw.data());
        auto bks_ref = g_ctx.buf(h_ks.size() * 2, h_ks.data());
        auto bvs_ref = g_ctx.buf(h_vs.size() * 2, h_vs.data());
        auto bks_fus = g_ctx.buf(h_ks.size() * 2, h_ks.data());
        auto bvs_fus = g_ctx.buf(h_vs.size() * 2, h_vs.data());
        auto bk_conv = g_ctx.buf(T * C * 2);
        auto bv_conv = g_ctx.buf(T * C * 2);
        auto bkc_ref = g_ctx.buf(cap * C * 2);
        auto bvc_ref = g_ctx.buf(cap * C * 2);
        auto bkc_fus = g_ctx.buf(cap * C * 2);
        auto bvc_fus = g_ctx.buf(cap * C * 2);
        auto bksn_ref = g_ctx.buf(T * 3 * C * 2);
        auto bvsn_ref = g_ctx.buf(T * 3 * C * 2);
        auto bksn_fus = g_ctx.buf(T * 3 * C * 2);
        auto bvsn_fus = g_ctx.buf(T * 3 * C * 2);

        auto p_sc = g_ctx.pso("sconv_static_kernel");
        auto p_kv = g_ctx.pso("attn_prep_kv_kernel");
        auto p_fus = g_ctx.pso("sconv_static_kv_attn_prep_kernel");

        SconvStaticParams sp{T, C, 1u};
        AttnPrepKVParams kvp{start_pos, T, cap, 1u, n_kv, hd, 22.6274f, 1e-6f};
        SconvKvAttnPrepParams skp{start_pos, T, cap, n_kv, hd, 1u, 22.6274f, 1e-6f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sc];
        [enc setBuffer:bk offset:0 atIndex:0];
        [enc setBuffer:bkw offset:0 atIndex:1];
        [enc setBuffer:bks_ref offset:0 atIndex:2];
        [enc setBuffer:bk_conv offset:0 atIndex:3];
        [enc setBuffer:bksn_ref offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setBuffer:bv offset:0 atIndex:0];
        [enc setBuffer:bvw offset:0 atIndex:1];
        [enc setBuffer:bvs_ref offset:0 atIndex:2];
        [enc setBuffer:bv_conv offset:0 atIndex:3];
        [enc setBuffer:bvsn_ref offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_kv];
        [enc setBuffer:bk_conv offset:0 atIndex:0];
        [enc setBuffer:bv_conv offset:0 atIndex:1];
        [enc setBuffer:bkc_ref offset:0 atIndex:2];
        [enc setBuffer:bvc_ref offset:0 atIndex:3];
        [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_fus];
        [enc setBuffer:bk offset:0 atIndex:0];
        [enc setBuffer:bv offset:0 atIndex:1];
        [enc setBuffer:bkw offset:0 atIndex:2];
        [enc setBuffer:bvw offset:0 atIndex:3];
        [enc setBuffer:bks_fus offset:0 atIndex:4];
        [enc setBuffer:bvs_fus offset:0 atIndex:5];
        [enc setBuffer:bkc_fus offset:0 atIndex:6];
        [enc setBuffer:bvc_fus offset:0 atIndex:7];
        [enc setBuffer:bksn_fus offset:0 atIndex:8];
        [enc setBuffer:bvsn_fus offset:0 atIndex:9];
        [enc setBytes:&skp length:sizeof(skp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* kc_r = (const uint16_t*)bkc_ref.contents;
        const uint16_t* kc_f = (const uint16_t*)bkc_fus.contents;
        const uint16_t* vc_r = (const uint16_t*)bvc_ref.contents;
        const uint16_t* vc_f = (const uint16_t*)bvc_fus.contents;
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t sl = (start_pos + t) % cap;
            for (uint32_t c = 0; c < C; ++c) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(kc_f[sl * C + c]) - bf16_to_f32(kc_r[sl * C + c])) <= 0.02f);
                EXPECT_TRUE(std::fabs(bf16_to_f32(vc_f[sl * C + c]) - bf16_to_f32(vc_r[sl * C + c])) <= 0.02f);
            }
        }
        const uint16_t* ks_r = (const uint16_t*)bks_ref.contents;
        const uint16_t* ks_f = (const uint16_t*)bks_fus.contents;
        for (uint32_t i = 0; i < 3 * C; ++i) EXPECT_TRUE(ks_r[i] == ks_f[i]);
        const uint16_t* ksn_r = (const uint16_t*)bksn_ref.contents;
        const uint16_t* ksn_f = (const uint16_t*)bksn_fus.contents;
        for (uint32_t i = 0; i < T * 3 * C; ++i) EXPECT_TRUE(ksn_r[i] == ksn_f[i]);
    }

    {
        struct Df2TopKParams { uint32_t M; uint32_t V; };
        struct Df2TopKSplitParams { uint32_t M; uint32_t V; uint32_t num_splits; };
        const uint32_t M = 4, V = 16384, num_splits = 32;
        std::vector<float> h_log(M * V);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t v = 0; v < V; ++v) {
                h_log[m * V + v] = std::sin(0.013f * (float)(m * 997 + v)) * 10.0f + ((v % 977 == m * 13) ? 25.0f : 0.0f);
            }
        }
        auto blog1 = g_ctx.buf(M * V * 4, h_log.data());
        auto blog2 = g_ctx.buf(M * V * 4, h_log.data());
        auto bv_ref = g_ctx.buf(M * 16 * 4);
        auto bi_ref = g_ctx.buf(M * 16 * 4);
        auto bpv = g_ctx.buf(M * num_splits * 16 * 4);
        auto bpi = g_ctx.buf(M * num_splits * 16 * 4);
        auto bv_sp = g_ctx.buf(M * 16 * 4);
        auto bi_sp = g_ctx.buf(M * 16 * 4);

        auto p_ref = g_ctx.pso("dflash2_topk16_kernel");
        auto p_spl = g_ctx.pso("dflash2_topk16_split_kernel");
        auto p_mrg = g_ctx.pso("dflash2_topk16_merge_kernel");

        Df2TopKParams tkp{M, V};
        Df2TopKSplitParams tksp{M, V, num_splits};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:blog1 offset:0 atIndex:0];
        [enc setBuffer:bv_ref offset:0 atIndex:1];
        [enc setBuffer:bi_ref offset:0 atIndex:2];
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_spl];
        [enc setBuffer:blog2 offset:0 atIndex:0];
        [enc setBuffer:bpv offset:0 atIndex:1];
        [enc setBuffer:bpi offset:0 atIndex:2];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_splits, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_mrg];
        [enc setBuffer:bpv offset:0 atIndex:0];
        [enc setBuffer:bpi offset:0 atIndex:1];
        [enc setBuffer:bv_sp offset:0 atIndex:2];
        [enc setBuffer:bi_sp offset:0 atIndex:3];
        [enc setBytes:&tksp length:sizeof(tksp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const float* vr = (const float*)bv_ref.contents;
        const float* vs = (const float*)bv_sp.contents;
        const int32_t* ir = (const int32_t*)bi_ref.contents;
        const int32_t* is = (const int32_t*)bi_sp.contents;
        for (uint32_t i = 0; i < M * 16; ++i) {
            EXPECT_TRUE(ir[i] == is[i]);
            EXPECT_TRUE(std::fabs(vs[i] - vr[i]) <= 1e-6f);
        }
    }

    {
        struct MoeGroupParams { uint32_t total_tk; uint32_t E; };
        struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; };
        id<MTLFunction> f_g = [g_ctx.lib newFunctionWithName:@"moe_gather_half_kernel"];
        id<MTLFunction> f_w13 = [g_ctx.lib newFunctionWithName:@"moe_nvfp4_w13_t64k128_kernel"];
        id<MTLFunction> f_w2 = [g_ctx.lib newFunctionWithName:@"moe_nvfp4_w2_t64k128_kernel"];
        if (f_g && f_w13 && f_w2) {
            auto p_g = g_ctx.pso("moe_gather_half_kernel");
            auto p_w13_128 = g_ctx.pso("moe_nvfp4_w13_t64k128_kernel");
            auto p_w2_128 = g_ctx.pso("moe_nvfp4_w2_t64k128_kernel");
            auto p_w13_64 = g_ctx.pso("moe_nvfp4_w13_tiled64_kernel");
            auto p_w2_64 = g_ctx.pso("moe_nvfp4_w2_tiled64_kernel");
            auto p_grp = g_ctx.pso("moe_group_tokens_kernel");
            auto p_bt = g_ctx.pso("moe_build_tiles64_kernel");

            const uint32_t T = 40, D = 256, inter = 128, E = 4, K = 2, total_tk = T * K;
            std::vector<uint16_t> hx(T * D);
            for (uint32_t i = 0; i < T * D; ++i) hx[i] = f32_to_bf16(0.25f * std::sin(0.07f * (float)i));
            std::vector<int32_t> h_ids(total_tk);
            std::vector<float> h_wts(total_tk);
            for (uint32_t t = 0; t < T; ++t) {
                h_ids[t * K + 0] = (int32_t)(t % E);
                h_ids[t * K + 1] = (int32_t)((t + 1) % E);
                h_wts[t * K + 0] = 0.6f;
                h_wts[t * K + 1] = 0.4f;
            }
            std::vector<uint8_t> hw13(E * 2 * inter * (D / 2)), hw13s(E * 2 * inter * (D / 16));
            std::vector<uint8_t> hw2(E * D * (inter / 2)), hw2s(E * D * (inter / 16));
            for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = (uint8_t)(((i * 7 + 3) & 15) | ((((i * 11 + 5) & 15) << 4)));
            for (size_t i = 0; i < hw13s.size(); ++i) hw13s[i] = 0x38;
            for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = (uint8_t)(((i * 5 + 1) & 15) | ((((i * 13 + 7) & 15) << 4)));
            for (size_t i = 0; i < hw2s.size(); ++i) hw2s[i] = 0x38;
            std::vector<float> hamax(E, 1.0f), hdenom(1, 6.0f);

            auto bx = g_ctx.buf(hx.size() * 2, hx.data());
            auto bids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
            auto bwts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
            auto bw13 = g_ctx.buf(hw13.size(), hw13.data());
            auto bw13s = g_ctx.buf(hw13s.size(), hw13s.data());
            auto bw2 = g_ctx.buf(hw2.size(), hw2.data());
            auto bw2s = g_ctx.buf(hw2s.size(), hw2s.data());
            auto bamax = g_ctx.buf(hamax.size() * 4, hamax.data());
            auto bdenom = g_ctx.buf(4, hdenom.data());
            auto boff = g_ctx.buf((E + 1) * 4);
            auto bstk = g_ctx.buf(total_tk * 4);
            uint32_t max_tiles = (total_tk + 63u) / 64u + E;
            auto btiles = g_ctx.buf(max_tiles * 8);
            auto btcnt = g_ctx.buf(4);
            auto bxsort = g_ctx.buf(total_tk * D * 2);
            auto bact64 = g_ctx.buf(total_tk * inter * 2);
            auto bact128 = g_ctx.buf(total_tk * inter * 2);
            auto bout64 = g_ctx.buf(total_tk * D * 2);
            auto bout128 = g_ctx.buf(total_tk * D * 2);

            MoeGroupParams gp{total_tk, E};
            MoeParams mp{T, D, inter, K, 12.0f, 12.0f};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_grp];
            [enc setBuffer:bids offset:0 atIndex:0];
            [enc setBuffer:boff offset:0 atIndex:1];
            [enc setBuffer:bstk offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_bt];
            [enc setBuffer:boff offset:0 atIndex:0];
            [enc setBuffer:btiles offset:0 atIndex:1];
            [enc setBuffer:btcnt offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:p_w13_64];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bwts offset:0 atIndex:1];
            [enc setBuffer:boff offset:0 atIndex:2];
            [enc setBuffer:bstk offset:0 atIndex:3];
            [enc setBuffer:bw13 offset:0 atIndex:4];
            [enc setBuffer:bw13s offset:0 atIndex:5];
            [enc setBuffer:bamax offset:0 atIndex:6];
            [enc setBuffer:bdenom offset:0 atIndex:7];
            [enc setBuffer:bact64 offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc setBuffer:btiles offset:0 atIndex:10];
            [enc setBuffer:btcnt offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 31u) / 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2_64];
            [enc setBuffer:bact64 offset:0 atIndex:0];
            [enc setBuffer:boff offset:0 atIndex:1];
            [enc setBuffer:bstk offset:0 atIndex:2];
            [enc setBuffer:bw2 offset:0 atIndex:3];
            [enc setBuffer:bw2s offset:0 atIndex:4];
            [enc setBuffer:bamax offset:0 atIndex:5];
            [enc setBuffer:bdenom offset:0 atIndex:6];
            [enc setBuffer:bout64 offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc setBuffer:btiles offset:0 atIndex:9];
            [enc setBuffer:btcnt offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_g];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bstk offset:0 atIndex:1];
            [enc setBuffer:bxsort offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(D / 4u, total_tk, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

            [enc setComputePipelineState:p_w13_128];
            [enc setBuffer:bxsort offset:0 atIndex:0];
            [enc setBuffer:bwts offset:0 atIndex:1];
            [enc setBuffer:boff offset:0 atIndex:2];
            [enc setBuffer:bstk offset:0 atIndex:3];
            [enc setBuffer:bw13 offset:0 atIndex:4];
            [enc setBuffer:bw13s offset:0 atIndex:5];
            [enc setBuffer:bamax offset:0 atIndex:6];
            [enc setBuffer:bdenom offset:0 atIndex:7];
            [enc setBuffer:bact128 offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc setBuffer:btiles offset:0 atIndex:10];
            [enc setBuffer:btcnt offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 31u) / 32u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2_128];
            [enc setBuffer:bact128 offset:0 atIndex:0];
            [enc setBuffer:boff offset:0 atIndex:1];
            [enc setBuffer:bstk offset:0 atIndex:2];
            [enc setBuffer:bw2 offset:0 atIndex:3];
            [enc setBuffer:bw2s offset:0 atIndex:4];
            [enc setBuffer:bamax offset:0 atIndex:5];
            [enc setBuffer:bdenom offset:0 atIndex:6];
            [enc setBuffer:bout128 offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc setBuffer:btiles offset:0 atIndex:9];
            [enc setBuffer:btcnt offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, max_tiles, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* o64 = (const uint16_t*)bout64.contents;
            const uint16_t* o128 = (const uint16_t*)bout128.contents;
            for (uint32_t i = 0; i < total_tk * D; ++i) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(o128[i]) - bf16_to_f32(o64[i])) <= 0.05f);
            }
        }
    }

    {
        struct AttnParams {
            uint32_t start_pos; uint32_t T; uint32_t cache_cap; uint32_t is_local;
            uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads;
            uint32_t head_dim; uint32_t rel_extent;
        };
        id<MTLFunction> f_a64 = [g_ctx.lib newFunctionWithName:@"attention_local_prefill64_kernel"];
        id<MTLFunction> f_a32 = [g_ctx.lib newFunctionWithName:@"attention_local_prefill32_kernel"];
        if (f_a64 && f_a32) {
            auto p_a64 = g_ctx.pso("attention_local_prefill64_kernel");
            auto p_a32 = g_ctx.pso("attention_local_prefill32_kernel");
            const uint32_t T = 72, n_h = 2, n_kv = 1, hd = 128, cap = 128, rel_ext = 64, win = 64;
            std::vector<uint16_t> hq(T * n_h * hd), hk(cap * n_kv * hd), hv(cap * n_kv * hd);
            std::vector<uint16_t> hrel(T * n_h * rel_ext), hgate(T * n_h * hd), hsink(T * n_h);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(0.2f * std::sin(0.05f * (float)i));
            for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16(0.2f * std::cos(0.07f * (float)i));
            for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(0.2f * std::sin(0.09f * (float)i));
            for (size_t i = 0; i < hrel.size(); ++i) hrel[i] = f32_to_bf16(0.1f * std::sin(0.11f * (float)i));
            for (size_t i = 0; i < hgate.size(); ++i) hgate[i] = f32_to_bf16(0.5f);
            for (size_t i = 0; i < hsink.size(); ++i) hsink[i] = f32_to_bf16(-2.0f);

            auto bq = g_ctx.buf(hq.size() * 2, hq.data());
            auto bk = g_ctx.buf(hk.size() * 2, hk.data());
            auto bv = g_ctx.buf(hv.size() * 2, hv.data());
            auto brel = g_ctx.buf(hrel.size() * 2, hrel.data());
            auto bgate = g_ctx.buf(hgate.size() * 2, hgate.data());
            auto bsink = g_ctx.buf(hsink.size() * 2, hsink.data());
            auto bo32 = g_ctx.buf(hq.size() * 2);
            auto bo64 = g_ctx.buf(hq.size() * 2);

            AttnParams ap{0u, T, cap, 1u, win, n_h, n_kv, hd, rel_ext};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_a32];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:brel offset:0 atIndex:3];
            [enc setBuffer:bgate offset:0 atIndex:4];
            [enc setBuffer:bsink offset:0 atIndex:5];
            [enc setBuffer:bo32 offset:0 atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_h, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_a64];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:brel offset:0 atIndex:3];
            [enc setBuffer:bgate offset:0 atIndex:4];
            [enc setBuffer:bsink offset:0 atIndex:5];
            [enc setBuffer:bo64 offset:0 atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_h, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* o32 = (const uint16_t*)bo32.contents;
            const uint16_t* o64 = (const uint16_t*)bo64.contents;
            for (size_t i = 0; i < hq.size(); ++i) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(o64[i]) - bf16_to_f32(o32[i])) <= 0.02f);
            }
        }
    }

    {
        struct RelMatmulParams { uint32_t M; uint32_t d_rel; uint32_t rel_extent; };
        const uint32_t M = 96, d_rel = 16, rel_ext = 128;
        std::vector<uint16_t> hR(M * d_rel), hP(d_rel * rel_ext);
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = f32_to_bf16(0.25f * std::sin(0.07f * (float)i));
        for (size_t i = 0; i < hP.size(); ++i) hP[i] = f32_to_bf16(0.25f * std::cos(0.11f * (float)i));
        auto bR = g_ctx.buf(hR.size() * 2, hR.data());
        auto bP = g_ctx.buf(hP.size() * 2, hP.data());
        auto bO1 = g_ctx.buf(M * rel_ext * 2);
        auto bO2 = g_ctx.buf(M * rel_ext * 2);

        auto p_ref = g_ctx.pso("rel_logits_matmul_kernel");
        auto p_t = g_ctx.pso("rel_logits_matmul_tiled_kernel");
        id<MTLFunction> f_m4 = [g_ctx.lib newFunctionWithName:@"attention_local_prefill32_kernel"];
        if (f_m4) {
            RelMatmulParams rmp{M, d_rel, rel_ext};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_ref];
            [enc setBuffer:bR offset:0 atIndex:0];
            [enc setBuffer:bP offset:0 atIndex:1];
            [enc setBuffer:bO1 offset:0 atIndex:2];
            [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(rel_ext, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

            [enc setComputePipelineState:p_t];
            [enc setBuffer:bR offset:0 atIndex:0];
            [enc setBuffer:bP offset:0 atIndex:1];
            [enc setBuffer:bO2 offset:0 atIndex:2];
            [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rel_ext + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* o1 = (const uint16_t*)bO1.contents;
            const uint16_t* o2 = (const uint16_t*)bO2.contents;
            for (size_t i = 0; i < M * rel_ext; ++i) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(o2[i]) - bf16_to_f32(o1[i])) <= 0.03f);
            }
        }
    }
}

static void test_sampled_verify_extract_and_parity() {
    struct SampledVerifyMetalParams {
        uint32_t M;
        uint32_t vocab_local;
        uint32_t vocab_offset;
        uint32_t vocab_full;
        float softcap;
        uint32_t row_base;
        uint32_t pad0;
        uint32_t pad1;
        float inv_temps[64];
        float top_ps[64];
        int32_t top_ks[64];
        int32_t bias_toks[64];
        float bias_vals[64];
    };

    auto p_sv = g_ctx.pso("sampled_verify_extract_kernel");
    const int T = 8;
    const int num_draft = T - 1;
    const int V = 200058;
    const float softcap = 30.0f;
    const float temp = 0.6f;
    const float top_p = 0.95f;

    std::vector<float> h_logits((size_t)T * (size_t)V, -6.0f);
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> noise(-2.5f, 0.5f);
    int32_t drafts[7] = {10, 200, 100050, 101, 50000, 150000, 77};
    for (int m = 0; m < T; ++m) {
        float* row = h_logits.data() + (size_t)m * (size_t)V;
        for (int i = 0; i < V; ++i) {
            row[i] = -8.0f + 0.5f * std::sin(0.013f * (float)(i + m * 17));
        }
        int base_tok = (m < num_draft) ? drafts[m] : 42;
        for (int k = 0; k < 24; ++k) {
            int idx = (base_tok + k * 7919) % V;
            row[idx] = 10.0f - 0.35f * (float)k + noise(gen) * 0.2f;
        }
        row[101] = 8.2f;
    }

    ink::ThinkingBudgetTracker tracker;
    tracker.budget = 10;
    tracker.thinking_id = 100;
    tracker.end_message_id = 101;
    tracker.in_thinking = true;
    tracker.thinking_tokens = 12;

    ink::SampledVerifyExtractArgs args{};
    ink::fill_verify_row_args(args, 0, num_draft, drafts, temp, top_p, &tracker);

    auto b_logits = g_ctx.buf(h_logits.size() * sizeof(float), h_logits.data());
    auto b_sums = g_ctx.buf(16 * sizeof(ink::SampledRowSummary));
    auto b_cands = g_ctx.buf(16 * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand));
    auto b_dry_ent = g_ctx.buf(sizeof(ink::SparseDryEntry));
    auto b_dry_off = g_ctx.buf(16 * sizeof(int32_t));

    SampledVerifyMetalParams svp{};
    svp.M = (uint32_t)T;
    svp.vocab_local = (uint32_t)V;
    svp.vocab_offset = 0u;
    svp.vocab_full = (uint32_t)V;
    svp.softcap = softcap;
    svp.row_base = 0u;
    memcpy(svp.inv_temps, args.inv_temps, sizeof(svp.inv_temps));
    memcpy(svp.top_ps, args.top_ps, sizeof(svp.top_ps));
    memcpy(svp.top_ks, args.top_ks, sizeof(svp.top_ks));
    memcpy(svp.bias_toks, args.bias_toks, sizeof(svp.bias_toks));
    memcpy(svp.bias_vals, args.bias_vals, sizeof(svp.bias_vals));

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_sv];
    [enc setBuffer:b_logits offset:0 atIndex:0];
    [enc setBuffer:b_sums offset:0 atIndex:1];
    [enc setBuffer:b_cands offset:0 atIndex:2];
    [enc setBytes:&svp length:sizeof(svp) atIndex:3];
    [enc setBuffer:b_dry_ent offset:0 atIndex:4];
    [enc setBuffer:b_dry_off offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const auto* sums = (const ink::SampledRowSummary*)b_sums.contents;
    const auto* cands = (const ink::SampledCand*)b_cands.contents;

    for (int m = 0; m < T; ++m) {
        const ink::SampledCand* row_cands[1] = {cands + (size_t)m * ink::kSampledVerifyMaxCand};
        std::vector<std::pair<double, int32_t>> gpu_dist;
        EXPECT_TRUE(ink::build_filtered_distribution_from_shards(
            &sums[m], row_cands, 1, V, temp, top_p, gpu_dist));
        auto cpu_dist = ink::build_filtered_distribution(
            h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap,
            args.bias_toks[m], args.bias_vals[m]);
        EXPECT_TRUE(gpu_dist.size() == cpu_dist.size());
        for (size_t k = 0; k < cpu_dist.size(); ++k) {
            EXPECT_TRUE(gpu_dist[k].second == cpu_dist[k].second);
            EXPECT_TRUE(std::fabs(gpu_dist[k].first - cpu_dist[k].first) < 1e-4);
        }
    }

    for (uint32_t seed = 1; seed <= 20; ++seed) {
        std::mt19937 rng_cpu(seed);
        std::mt19937 rng_gpu(seed);
        auto cpu_res = ink::speculative_verify_sequence(
            h_logits.data(), num_draft, V, drafts, temp, top_p, rng_cpu, softcap, nullptr, &tracker);
        ink::SpecVerifyResult gpu_res{};
        EXPECT_TRUE(ink::speculative_verify_from_shards(
            sums, cands, 1, T, 0, num_draft, V, drafts, temp, top_p, rng_gpu, gpu_res));
        EXPECT_TRUE(gpu_res.accepted == cpu_res.accepted);
        EXPECT_TRUE(gpu_res.next_token == cpu_res.next_token);
    }

    {
        const int V0 = (V + 1) / 2;
        const int V1 = V - V0;
        std::vector<float> flat_logits((size_t)T * (size_t)V, 0.0f);
        auto b_flat = g_ctx.buf(flat_logits.size() * sizeof(float), flat_logits.data());
        ink::SampledVerifyExtractArgs fargs{};
        ink::fill_verify_row_args(fargs, 0, num_draft, drafts, 5.0f, 0.95f, nullptr);
        SampledVerifyMetalParams fsvp{};
        fsvp.M = (uint32_t)T;
        fsvp.vocab_local = (uint32_t)V;
        fsvp.vocab_offset = 0u;
        fsvp.vocab_full = (uint32_t)V;
        fsvp.softcap = softcap;
        fsvp.row_base = 0u;
        memcpy(fsvp.inv_temps, fargs.inv_temps, sizeof(fsvp.inv_temps));
        memcpy(fsvp.top_ps, fargs.top_ps, sizeof(fsvp.top_ps));
        memcpy(fsvp.top_ks, fargs.top_ks, sizeof(fsvp.top_ks));
        memcpy(fsvp.bias_toks, fargs.bias_toks, sizeof(fsvp.bias_toks));
        memcpy(fsvp.bias_vals, fargs.bias_vals, sizeof(fsvp.bias_vals));
        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:p_sv];
        [enc2 setBuffer:b_flat offset:0 atIndex:0];
        [enc2 setBuffer:b_sums offset:0 atIndex:1];
        [enc2 setBuffer:b_cands offset:0 atIndex:2];
        [enc2 setBytes:&fsvp length:sizeof(fsvp) atIndex:3];
        [enc2 setBuffer:b_dry_ent offset:0 atIndex:4];
        [enc2 setBuffer:b_dry_off offset:0 atIndex:5];
        [enc2 dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        std::mt19937 rng_fb(999);
        std::mt19937 rng_before = rng_fb;
        ink::SpecVerifyResult fb_res{};
        EXPECT_TRUE(!ink::speculative_verify_from_shards(
            (const ink::SampledRowSummary*)b_sums.contents,
            (const ink::SampledCand*)b_cands.contents,
            1, T, 0, num_draft, V, drafts, 5.0f, 0.95f, rng_fb, fb_res));
        EXPECT_TRUE(rng_fb == rng_before);
        (void)V0;
        (void)V1;
    }
}

static void test_m5_next_wave_kernels_parity() {
    id<MTLFunction> f_qtr = [g_ctx.lib newFunctionWithName:@"q_transpose_half_kernel"];
    id<MTLFunction> f_fp8_bk64 = [g_ctx.lib newFunctionWithName:@"attention_fp8_prefill64_bk64_kernel"];
    id<MTLFunction> f_loc_bk64 = [g_ctx.lib newFunctionWithName:@"attention_local_prefill64_bk64_kernel"];
    id<MTLFunction> f_ctrl = [g_ctx.lib newFunctionWithName:@"ctrl_gf_blend_prefill64_kernel"];
    auto p_fp8_ref = g_ctx.pso("attention_fp8_kernel");
    auto p_loc_ref = g_ctx.pso("attention_kernel");
    auto p_ar = g_ctx.pso("attn_res_kernel");
    EXPECT_TRUE(p_fp8_ref != nil && p_loc_ref != nil && p_ar != nil);
    if (!p_fp8_ref || !p_loc_ref || !p_ar) return;

    struct QTransposeParams {
        uint32_t T;
        uint32_t n_heads;
        uint32_t head_dim;
    };
    struct AttnParams {
        uint32_t start_pos;
        uint32_t T;
        uint32_t kv_cap;
        uint32_t is_local;
        uint32_t window;
        uint32_t n_heads;
        uint32_t n_kv_heads;
        uint32_t head_dim;
        uint32_t rel_extent;
    };

    if (f_qtr && f_fp8_bk64) {
        auto p_qtr = g_ctx.pso("q_transpose_half_kernel");
        auto p_fp8_bk64 = g_ctx.pso("attention_fp8_prefill64_bk64_kernel");
        EXPECT_TRUE(p_qtr != nil && p_fp8_bk64 != nil);
        const uint32_t T = 73, start_pos = 1280, kv_len = start_pos + T;
        const uint32_t n_blocks = (kv_len + 63u) / 64u;
        const uint32_t kv_cap = n_blocks * 64u;
        const uint32_t nh = 6, nkv = 2, hd = 128, rel_ext = 128;

        std::vector<uint16_t> Q(T * nh * hd), rel(T * nh * rel_ext), gate(T * nh * hd), sinks(T * nh);
        std::vector<uint8_t> K8(kv_cap * nkv * hd), V8(kv_cap * nkv * hd);
        std::vector<float> Ksc(kv_cap * nkv), Vsc(kv_cap * nkv);
        std::vector<int32_t> bt(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = (int32_t)(n_blocks - 1u - b);

        for (size_t i = 0; i < Q.size(); ++i) Q[i] = f32_to_bf16(0.25f * sinf(0.017f * (float)i));
        for (size_t i = 0; i < rel.size(); ++i) rel[i] = f32_to_bf16(0.15f * cosf(0.013f * (float)i));
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = f32_to_bf16(0.4f * sinf(0.011f * (float)i));
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.5f + 0.1f * (float)(i % 7));
        for (size_t i = 0; i < K8.size(); ++i) {
            uint8_t code = (uint8_t)((i * 37u + 13u) & 0x7Fu);
            if (code >= 0x7Eu) code = 0x38u;
            K8[i] = code | (uint8_t)((i & 1u) << 7);
            uint8_t vcode = (uint8_t)((i * 53u + 7u) & 0x7Fu);
            if (vcode >= 0x7Eu) vcode = 0x38u;
            V8[i] = vcode | (uint8_t)(((i >> 1) & 1u) << 7);
        }
        for (size_t i = 0; i < Ksc.size(); ++i) {
            Ksc[i] = 0.015f + 0.005f * sinf(0.03f * (float)i);
            Vsc[i] = 0.012f + 0.004f * cosf(0.05f * (float)i);
        }

        auto bQ = g_ctx.buf(Q.size() * 2, Q.data());
        auto bQhalf = g_ctx.buf(Q.size() * 2);
        auto bK8 = g_ctx.buf(K8.size(), K8.data());
        auto bV8 = g_ctx.buf(V8.size(), V8.data());
        auto bKsc = g_ctx.buf(Ksc.size() * 4, Ksc.data());
        auto bVsc = g_ctx.buf(Vsc.size() * 4, Vsc.data());
        auto bRel = g_ctx.buf(rel.size() * 2, rel.data());
        auto bGate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bSinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bBt = g_ctx.buf(bt.size() * 4, bt.data());
        auto bOutRef = g_ctx.buf(Q.size() * 2);
        auto bOutNew = g_ctx.buf(Q.size() * 2);

        QTransposeParams qtp{T, nh, hd};
        AttnParams ap{start_pos, T, kv_cap, 0u, 0u, nh, nkv, hd, rel_ext};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_fp8_ref];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK8 offset:0 atIndex:1];
        [enc setBuffer:bV8 offset:0 atIndex:2];
        [enc setBuffer:bKsc offset:0 atIndex:3];
        [enc setBuffer:bVsc offset:0 atIndex:4];
        [enc setBuffer:bRel offset:0 atIndex:5];
        [enc setBuffer:bGate offset:0 atIndex:6];
        [enc setBuffer:bSinks offset:0 atIndex:7];
        [enc setBuffer:bOutRef offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc setBuffer:bBt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_qtr];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bQhalf offset:0 atIndex:1];
        [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(hd / 4u, nh, T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:p_fp8_bk64];
        [enc setBuffer:bQhalf offset:0 atIndex:0];
        [enc setBuffer:bK8 offset:0 atIndex:1];
        [enc setBuffer:bV8 offset:0 atIndex:2];
        [enc setBuffer:bKsc offset:0 atIndex:3];
        [enc setBuffer:bVsc offset:0 atIndex:4];
        [enc setBuffer:bRel offset:0 atIndex:5];
        [enc setBuffer:bGate offset:0 atIndex:6];
        [enc setBuffer:bSinks offset:0 atIndex:7];
        [enc setBuffer:bOutNew offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc setBuffer:bBt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* r = (const uint16_t*)bOutRef.contents;
        const uint16_t* o = (const uint16_t*)bOutNew.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < Q.size(); ++i) {
            float vr = bf16_to_f32(r[i]);
            float vo = bf16_to_f32(o[i]);
            EXPECT_TRUE(std::isfinite(vo));
            max_err = std::max(max_err, std::fabs(vo - vr));
        }
        EXPECT_TRUE(max_err < 3e-2f);
    }

    if (f_qtr && f_loc_bk64) {
        auto p_qtr = g_ctx.pso("q_transpose_half_kernel");
        auto p_loc_bk64 = g_ctx.pso("attention_local_prefill64_bk64_kernel");
        EXPECT_TRUE(p_qtr != nil && p_loc_bk64 != nil);
        const uint32_t T = 73, start_pos = 160, kv_cap = 256, win = 128;
        const uint32_t nh = 6, nkv = 2, hd = 128, rel_ext = 128;

        std::vector<uint16_t> Q(T * nh * hd), K(kv_cap * nkv * hd), V(kv_cap * nkv * hd);
        std::vector<uint16_t> rel(T * nh * rel_ext), gate(T * nh * hd), sinks(T * nh);
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = f32_to_bf16(0.25f * sinf(0.019f * (float)i));
        for (size_t i = 0; i < K.size(); ++i) {
            K[i] = f32_to_bf16(0.2f * cosf(0.023f * (float)i));
            V[i] = f32_to_bf16(0.2f * sinf(0.029f * (float)i));
        }
        for (size_t i = 0; i < rel.size(); ++i) rel[i] = f32_to_bf16(0.15f * sinf(0.011f * (float)i));
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = f32_to_bf16(0.35f * cosf(0.013f * (float)i));
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.3f + 0.08f * (float)(i % 5));

        auto bQ = g_ctx.buf(Q.size() * 2, Q.data());
        auto bQhalf = g_ctx.buf(Q.size() * 2);
        auto bK = g_ctx.buf(K.size() * 2, K.data());
        auto bV = g_ctx.buf(V.size() * 2, V.data());
        auto bRel = g_ctx.buf(rel.size() * 2, rel.data());
        auto bGate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bSinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bOutRef = g_ctx.buf(Q.size() * 2);
        auto bOutNew = g_ctx.buf(Q.size() * 2);

        QTransposeParams qtp{T, nh, hd};
        AttnParams ap{start_pos, T, kv_cap, 1u, win, nh, nkv, hd, rel_ext};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:p_loc_ref];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bRel offset:0 atIndex:3];
        [enc setBuffer:bGate offset:0 atIndex:4];
        [enc setBuffer:bSinks offset:0 atIndex:5];
        [enc setBuffer:bOutRef offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_qtr];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bQhalf offset:0 atIndex:1];
        [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(hd / 4u, nh, T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:p_loc_bk64];
        [enc setBuffer:bQhalf offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bRel offset:0 atIndex:3];
        [enc setBuffer:bGate offset:0 atIndex:4];
        [enc setBuffer:bSinks offset:0 atIndex:5];
        [enc setBuffer:bOutNew offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nh, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* r = (const uint16_t*)bOutRef.contents;
        const uint16_t* o = (const uint16_t*)bOutNew.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < Q.size(); ++i) {
            float vr = bf16_to_f32(r[i]);
            float vo = bf16_to_f32(o[i]);
            EXPECT_TRUE(std::isfinite(vo));
            max_err = std::max(max_err, std::fabs(vo - vr));
        }
        EXPECT_TRUE(max_err < 3e-2f);
    }

    {
        struct AttnResParams {
            uint32_t num_stack;
            uint32_t stack_stride;
            uint32_t has_addend;
            uint32_t has_norm_w;
            uint32_t T;
            uint32_t D;
            float eps;
        };
        const uint32_t T = 5, D = 2304, num_stack = 3, stack_stride = T * D;
        std::vector<uint16_t> stk(num_stack * stack_stride), lst(T * D), add(T * D), nw(D);
        std::vector<float> q(D);
        for (size_t i = 0; i < stk.size(); ++i) stk[i] = f32_to_bf16(0.3f * sinf(0.011f * (float)i));
        for (size_t i = 0; i < lst.size(); ++i) lst[i] = f32_to_bf16(0.25f * cosf(0.013f * (float)i));
        for (size_t i = 0; i < add.size(); ++i) add[i] = f32_to_bf16(0.15f * sinf(0.017f * (float)i));
        for (size_t i = 0; i < D; ++i) {
            q[i] = 0.2f * cosf(0.019f * (float)i);
            nw[i] = f32_to_bf16(0.9f + 0.1f * sinf(0.023f * (float)i));
        }
        auto bStk = g_ctx.buf(stk.size() * 2, stk.data());
        auto bLst = g_ctx.buf(lst.size() * 2, lst.data());
        auto bAdd = g_ctx.buf(add.size() * 2, add.data());
        auto bQ = g_ctx.buf(q.size() * 4, q.data());
        auto bNw = g_ctx.buf(nw.size() * 2, nw.data());
        auto bOutBf = g_ctx.buf(T * D * 2);
        auto bOutF32 = g_ctx.buf(T * D * 4);
        AttnResParams p_bf{num_stack, stack_stride, 1u, 1u, T, D, 1e-6f};
        AttnResParams p_f32{num_stack, stack_stride, 1u, 0u, T, D, 1e-6f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ar];
        [enc setBuffer:bStk offset:0 atIndex:0];
        [enc setBuffer:bLst offset:0 atIndex:1];
        [enc setBuffer:bAdd offset:0 atIndex:2];
        [enc setBuffer:bQ offset:0 atIndex:3];
        [enc setBuffer:bNw offset:0 atIndex:4];
        [enc setBuffer:bOutBf offset:0 atIndex:5];
        [enc setBuffer:bOutF32 offset:0 atIndex:6];
        [enc setBytes:&p_bf length:sizeof(p_bf) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setBytes:&p_f32 length:sizeof(p_f32) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* obf = (const uint16_t*)bOutBf.contents;
        const float* of32 = (const float*)bOutF32.contents;
        float max_bf = 0.0f, max_f32 = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t N = num_stack + 1u;
            std::vector<float> logits(N), inv_rms(N), wts(N);
            for (uint32_t n = 0; n < N; ++n) {
                float ss = 0.0f, dt = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float x = (n < num_stack) ? bf16_to_f32(stk[n * stack_stride + t * D + d])
                                              : (bf16_to_f32(lst[t * D + d]) + bf16_to_f32(add[t * D + d]));
                    ss += x * x;
                    dt += q[d] * x;
                }
                inv_rms[n] = 1.0f / sqrtf(ss / (float)D + 1e-6f);
                logits[n] = dt * inv_rms[n];
            }
            float ml = logits[0];
            for (uint32_t n = 1; n < N; ++n) ml = std::max(ml, logits[n]);
            float se = 0.0f;
            for (uint32_t n = 0; n < N; ++n) { wts[n] = expf(logits[n] - ml); se += wts[n]; }
            for (uint32_t n = 0; n < N; ++n) wts[n] = (wts[n] / se) * inv_rms[n];
            std::vector<float> acc(D, 0.0f);
            float oss = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                float a = 0.0f;
                for (uint32_t n = 0; n < N; ++n) {
                    float x = (n < num_stack) ? bf16_to_f32(stk[n * stack_stride + t * D + d])
                                              : (bf16_to_f32(lst[t * D + d]) + bf16_to_f32(add[t * D + d]));
                    a += wts[n] * x;
                }
                acc[d] = a;
                oss += a * a;
                max_f32 = std::max(max_f32, std::fabs(of32[t * D + d] - a));
            }
            float orstd = 1.0f / sqrtf(oss / (float)D + 1e-6f);
            for (uint32_t d = 0; d < D; ++d) {
                float ref_bf = acc[d] * orstd * bf16_to_f32(nw[d]);
                max_bf = std::max(max_bf, std::fabs(bf16_to_f32(obf[t * D + d]) - ref_bf));
            }
        }
        EXPECT_TRUE(max_f32 < 1e-4f);
        EXPECT_TRUE(max_bf < 2e-2f);
    }

    if (f_ctrl) {
        auto p_ctrl = g_ctx.pso("ctrl_gf_blend_prefill64_kernel");
        EXPECT_TRUE(p_ctrl != nil);
        const uint32_t T = 133, D = 256, rank = 64;
        std::vector<uint16_t> h(T * rank), gw(D * rank), fw(D * rank);
        std::vector<float> dst(T * D), msg(T * D);
        for (uint32_t i = 0; i < T * rank; ++i) h[i] = f32_to_bf16(0.2f * sinf(0.13f * (float)i));
        for (uint32_t i = 0; i < D * rank; ++i) {
            gw[i] = f32_to_bf16(0.15f * cosf(0.09f * (float)i));
            fw[i] = f32_to_bf16(0.15f * sinf(0.05f * (float)i));
        }
        for (uint32_t i = 0; i < T * D; ++i) {
            dst[i] = 0.5f * cosf(0.03f * (float)i);
            msg[i] = 0.5f * sinf(0.04f * (float)i);
        }
        auto bh = g_ctx.buf(h.size() * 2, h.data());
        auto bgw = g_ctx.buf(gw.size() * 2, gw.data());
        auto bfw = g_ctx.buf(fw.size() * 2, fw.data());
        auto bdst = g_ctx.buf(dst.size() * 4, dst.data());
        auto bmsg = g_ctx.buf(msg.size() * 4, msg.data());
        auto bout = g_ctx.buf(T * D * 4);
        struct CtrlParams { uint32_t T; uint32_t D; uint32_t rank; float eps; } cp{T, D, rank, 1e-6f};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_ctrl];
        [enc setBuffer:bh offset:0 atIndex:0];
        [enc setBuffer:bgw offset:0 atIndex:1];
        [enc setBuffer:bfw offset:0 atIndex:2];
        [enc setBuffer:bdst offset:0 atIndex:3];
        [enc setBuffer:bmsg offset:0 atIndex:4];
        [enc setBuffer:bout offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, (T + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const float* o = (const float*)bout.contents;
        float max_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float g = 0.0f, f = 0.0f;
                for (uint32_t r = 0; r < rank; ++r) {
                    float hv = bf16_to_f32(h[t * rank + r]);
                    g += bf16_to_f32(gw[d * rank + r]) * hv;
                    f += bf16_to_f32(fw[d * rank + r]) * hv;
                }
                float ref = (1.0f - tanhf(std::max(-20.0f, std::min(20.0f, f)))) * dst[t * D + d] +
                            tanhf(std::max(-20.0f, std::min(20.0f, g))) * msg[t * D + d];
                max_err = std::max(max_err, std::fabs(o[t * D + d] - ref));
            }
        }
        EXPECT_TRUE(max_err < 1e-3f);
    }
}

static void test_m5_raw_decode_kernels_parity() {
    id<MTLComputePipelineState> p_attn_ref = g_ctx.pso("attention_kernel");
    id<MTLComputePipelineState> p_attn_t1 = g_ctx.pso("attention_t1_kernel");
    id<MTLComputePipelineState> p_attn_fp8_ref = g_ctx.pso("attention_fp8_kernel");
    id<MTLComputePipelineState> p_attn_fp8_t1 = g_ctx.pso("attention_fp8_t1_kernel");
    id<MTLComputePipelineState> p_rel_ref = g_ctx.pso("rel_logits_matmul_kernel");
    id<MTLComputePipelineState> p_rel_t1 = g_ctx.pso("rel_logits_matmul_t1_kernel");
    id<MTLComputePipelineState> p_sconv_ref = g_ctx.pso("sconv_static_kernel");
    id<MTLComputePipelineState> p_add_ref = g_ctx.pso("add_bf16_kernel");
    id<MTLComputePipelineState> p_sconv_add = g_ctx.pso("sconv_static_add_stack_kernel");
    id<MTLComputePipelineState> p_nv_w13_ref = g_ctx.pso("moe_nvfp4_w13_kernel");
    id<MTLComputePipelineState> p_nv_w13_t1 = g_ctx.pso("moe_nvfp4_w13_t1_kernel");
    id<MTLComputePipelineState> p_nv_w2_ref = g_ctx.pso("moe_nvfp4_w2_kernel");
    id<MTLComputePipelineState> p_nv_w2_t1 = g_ctx.pso("moe_nvfp4_w2_t1_kernel");
    id<MTLComputePipelineState> p_fp8_ref = g_ctx.pso("fp8_gemv_kernel");
    id<MTLComputePipelineState> p_fp8_t1 = g_ctx.pso("fp8_gemv_t1_kernel");
    id<MTLComputePipelineState> p_softcap_ref = g_ctx.pso("softcap_argmax_kernel");
    id<MTLComputePipelineState> p_fp8_am1 = g_ctx.pso("fp8_gemv_softcap_argmax_stage1_kernel");
    id<MTLComputePipelineState> p_am2 = g_ctx.pso("argmax_stage2_kernel");

    EXPECT_TRUE(p_attn_t1 != nil);
    EXPECT_TRUE(p_attn_fp8_t1 != nil);
    EXPECT_TRUE(p_rel_t1 != nil);
    EXPECT_TRUE(p_sconv_add != nil);
    EXPECT_TRUE(p_nv_w13_t1 != nil);
    EXPECT_TRUE(p_nv_w2_t1 != nil);
    EXPECT_TRUE(p_fp8_t1 != nil);
    EXPECT_TRUE(p_fp8_am1 != nil);
    EXPECT_TRUE(p_am2 != nil);
    if (!p_attn_t1 || !p_attn_fp8_t1 || !p_rel_t1 || !p_sconv_add ||
        !p_nv_w13_t1 || !p_nv_w2_t1 || !p_fp8_t1 || !p_fp8_am1 || !p_am2) return;

    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };

    for (uint32_t pos : {127u, 1080u}) {
        uint32_t n_heads = 24, n_kv_heads = 8, head_dim = 128, rel_extent = 1024, cap = 1024;
        std::vector<uint16_t> q(n_heads * head_dim), gate(n_heads * head_dim), sinks(n_heads);
        std::vector<uint16_t> kc(cap * n_kv_heads * head_dim), vc(cap * n_kv_heads * head_dim);
        std::vector<uint16_t> rel(n_heads * rel_extent);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = f32_to_bf16(0.4f * sinf(0.07f * (float)i));
            gate[i] = f32_to_bf16(0.5f * cosf(0.05f * (float)i));
        }
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.3f + 0.05f * (float)i);
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_bf16(0.3f * sinf(0.013f * (float)i));
            vc[i] = f32_to_bf16(0.3f * cosf(0.017f * (float)i));
        }
        for (size_t i = 0; i < rel.size(); ++i) rel[i] = f32_to_bf16(0.1f * sinf(0.011f * (float)i));

        auto bq = g_ctx.buf(q.size() * 2, q.data());
        auto bkc = g_ctx.buf(kc.size() * 2, kc.data());
        auto bvc = g_ctx.buf(vc.size() * 2, vc.data());
        auto brel = g_ctx.buf(rel.size() * 2, rel.data());
        auto bgate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bsinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bout_ref = g_ctx.buf(q.size() * 2);
        auto bout_t1 = g_ctx.buf(q.size() * 2);
        AttnParams ap{pos, 1u, cap, 1u, 1024u, n_heads, n_kv_heads, head_dim, rel_extent};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_attn_ref];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bkc offset:0 atIndex:1];
        [enc setBuffer:bvc offset:0 atIndex:2];
        [enc setBuffer:brel offset:0 atIndex:3];
        [enc setBuffer:bgate offset:0 atIndex:4];
        [enc setBuffer:bsinks offset:0 atIndex:5];
        [enc setBuffer:bout_ref offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_attn_t1];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bkc offset:0 atIndex:1];
        [enc setBuffer:bvc offset:0 atIndex:2];
        [enc setBuffer:brel offset:0 atIndex:3];
        [enc setBuffer:bgate offset:0 atIndex:4];
        [enc setBuffer:bsinks offset:0 atIndex:5];
        [enc setBuffer:bout_t1 offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_t1 = (const uint16_t*)bout_t1.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < q.size(); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_t1[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        uint32_t pos = 315, n_heads = 24, n_kv_heads = 8, head_dim = 128, rel_extent = 1024;
        uint32_t n_blocks = 8, cap = n_blocks * 64;
        std::vector<int32_t> bt(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = (int32_t)(n_blocks - 1 - b);
        std::vector<uint16_t> q(n_heads * head_dim), gate(n_heads * head_dim), sinks(n_heads), rel(n_heads * rel_extent);
        std::vector<uint8_t> k8(cap * n_kv_heads * head_dim), v8(cap * n_kv_heads * head_dim);
        std::vector<float> ksc(cap * n_kv_heads), vsc(cap * n_kv_heads);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = f32_to_bf16(0.4f * sinf(0.06f * (float)i));
            gate[i] = f32_to_bf16(0.4f * cosf(0.04f * (float)i));
        }
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.2f);
        for (size_t i = 0; i < rel.size(); ++i) rel[i] = f32_to_bf16(0.08f * cosf(0.01f * (float)i));
        for (size_t i = 0; i < ksc.size(); ++i) {
            ksc[i] = 0.01f + 0.005f * sinf(0.1f * (float)i);
            vsc[i] = 0.01f + 0.005f * cosf(0.1f * (float)i);
        }
        for (size_t i = 0; i < k8.size(); ++i) {
            k8[i] = (uint8_t)((i * 37 + 11) & 0x7Fu);
            v8[i] = (uint8_t)((i * 53 + 7) & 0x7Fu);
        }

        auto bq = g_ctx.buf(q.size() * 2, q.data());
        auto bk8 = g_ctx.buf(k8.size(), k8.data());
        auto bv8 = g_ctx.buf(v8.size(), v8.data());
        auto bksc = g_ctx.buf(ksc.size() * 4, ksc.data());
        auto bvsc = g_ctx.buf(vsc.size() * 4, vsc.data());
        auto brel = g_ctx.buf(rel.size() * 2, rel.data());
        auto bgate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bsinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bbt = g_ctx.buf(bt.size() * 4, bt.data());
        auto bout_ref = g_ctx.buf(q.size() * 2);
        auto bout_t1 = g_ctx.buf(q.size() * 2);
        AttnParams ap{pos, 1u, cap, 0u, 1024u, n_heads, n_kv_heads, head_dim, rel_extent};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_attn_fp8_ref];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk8 offset:0 atIndex:1];
        [enc setBuffer:bv8 offset:0 atIndex:2];
        [enc setBuffer:bksc offset:0 atIndex:3];
        [enc setBuffer:bvsc offset:0 atIndex:4];
        [enc setBuffer:brel offset:0 atIndex:5];
        [enc setBuffer:bgate offset:0 atIndex:6];
        [enc setBuffer:bsinks offset:0 atIndex:7];
        [enc setBuffer:bout_ref offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc setBuffer:bbt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_attn_fp8_t1];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk8 offset:0 atIndex:1];
        [enc setBuffer:bv8 offset:0 atIndex:2];
        [enc setBuffer:bksc offset:0 atIndex:3];
        [enc setBuffer:bvsc offset:0 atIndex:4];
        [enc setBuffer:brel offset:0 atIndex:5];
        [enc setBuffer:bgate offset:0 atIndex:6];
        [enc setBuffer:bsinks offset:0 atIndex:7];
        [enc setBuffer:bout_t1 offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc setBuffer:bbt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_t1 = (const uint16_t*)bout_t1.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < q.size(); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_t1[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        uint32_t M = 24, d_rel = 16, rel_extent = 1024, active = 137;
        std::vector<uint16_t> R(M * d_rel), P(d_rel * rel_extent);
        for (size_t i = 0; i < R.size(); ++i) R[i] = f32_to_bf16(0.3f * sinf(0.11f * (float)i));
        for (size_t i = 0; i < P.size(); ++i) P[i] = f32_to_bf16(0.25f * cosf(0.03f * (float)i));
        auto bR = g_ctx.buf(R.size() * 2, R.data());
        auto bP = g_ctx.buf(P.size() * 2, P.data());
        auto bout_ref = g_ctx.buf(M * rel_extent * 2);
        auto bout_t1 = g_ctx.buf(M * rel_extent * 2);
        struct RelMatmulParams { uint32_t M, d_rel, rel_extent; } rmp{M, d_rel, rel_extent};
        struct RelMatmulT1Params { uint32_t M, d_rel, active_extent, out_stride; } rtp{M, d_rel, active, rel_extent};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_rel_ref];
        [enc setBuffer:bR offset:0 atIndex:0];
        [enc setBuffer:bP offset:0 atIndex:1];
        [enc setBuffer:bout_ref offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rel_extent, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        [enc setComputePipelineState:p_rel_t1];
        [enc setBuffer:bR offset:0 atIndex:0];
        [enc setBuffer:bP offset:0 atIndex:1];
        [enc setBuffer:bout_t1 offset:0 atIndex:2];
        [enc setBytes:&rtp length:sizeof(rtp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(active, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_t1 = (const uint16_t*)bout_t1.contents;
        float max_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t c = 0; c < active; ++c) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[m * rel_extent + c]) - bf16_to_f32(o_t1[m * rel_extent + c])));
            }
        }
        EXPECT_TRUE(max_err < 1e-2f);
    }

    for (uint32_t add_prev : {0u, 1u}) {
        uint32_t C = 2304;
        std::vector<uint16_t> x(C), w(C * 4), st(3 * C), attn(C), prev(C);
        for (uint32_t i = 0; i < C; ++i) {
            x[i] = f32_to_bf16(0.5f * sinf(0.03f * (float)i));
            attn[i] = f32_to_bf16(0.4f * cosf(0.05f * (float)i));
            prev[i] = f32_to_bf16(0.6f * sinf(0.07f * (float)i));
        }
        for (size_t i = 0; i < w.size(); ++i) w[i] = f32_to_bf16(0.2f * cosf(0.02f * (float)i));
        for (size_t i = 0; i < st.size(); ++i) st[i] = f32_to_bf16(0.3f * sinf(0.04f * (float)i));

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bw = g_ctx.buf(w.size() * 2, w.data());
        auto bst_ref = g_ctx.buf(st.size() * 2, st.data());
        auto bst_f = g_ctx.buf(st.size() * 2, st.data());
        auto battn = g_ctx.buf(attn.size() * 2, attn.data());
        auto bprev_ref = g_ctx.buf(prev.size() * 2, prev.data());
        auto bprev_f = g_ctx.buf(prev.size() * 2, prev.data());
        auto bmlp_ref = g_ctx.buf(C * 2);
        auto btmp_ref = g_ctx.buf(C * 2);
        auto bdummy = g_ctx.buf(16);

        struct SconvStaticParams { uint32_t T, C, has_snap; } sp{1u, C, 0u};
        struct SconvAddStackParams { uint32_t C, add_prev; } sap{C, add_prev};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sconv_ref];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bst_ref offset:0 atIndex:2];
        [enc setBuffer:bmlp_ref offset:0 atIndex:3];
        [enc setBuffer:bdummy offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_add_ref];
        if (add_prev == 0u) {
            [enc setBuffer:battn offset:0 atIndex:0];
            [enc setBuffer:bmlp_ref offset:0 atIndex:1];
            [enc setBuffer:bprev_ref offset:0 atIndex:2];
            [enc setBytes:&C length:sizeof(C) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setBuffer:bprev_ref offset:0 atIndex:0];
            [enc setBuffer:battn offset:0 atIndex:1];
            [enc setBuffer:btmp_ref offset:0 atIndex:2];
            [enc setBytes:&C length:sizeof(C) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:btmp_ref offset:0 atIndex:0];
            [enc setBuffer:bmlp_ref offset:0 atIndex:1];
            [enc setBuffer:bprev_ref offset:0 atIndex:2];
            [enc setBytes:&C length:sizeof(C) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc setComputePipelineState:p_sconv_add];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:bst_f offset:0 atIndex:2];
        [enc setBuffer:battn offset:0 atIndex:3];
        [enc setBuffer:bprev_f offset:0 atIndex:4];
        [enc setBytes:&sap length:sizeof(sap) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bprev_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bprev_f.contents;
        for (uint32_t i = 0; i < C; ++i) {
            EXPECT_TRUE(o_ref[i] == o_f[i]);
        }
        const uint16_t* s_ref = (const uint16_t*)bst_ref.contents;
        const uint16_t* s_f = (const uint16_t*)bst_f.contents;
        for (uint32_t i = 0; i < 3 * C; ++i) {
            EXPECT_TRUE(s_ref[i] == s_f[i]);
        }
    }

    {
        uint32_t D = 2304, inter = 1152, K = 8, E = 16;
        std::vector<uint16_t> x(D);
        for (uint32_t i = 0; i < D; ++i) x[i] = f32_to_bf16(0.4f * sinf(0.03f * (float)i));
        std::vector<int32_t> topk_ids = {0, 3, 5, 7, 9, 11, 13, 15};
        std::vector<float> topk_wts(K);
        for (uint32_t k = 0; k < K; ++k) topk_wts[k] = 0.5f + 0.1f * (float)k;

        size_t w13_bytes = (size_t)E * (2 * inter) * (D / 2);
        size_t w13_sc_bytes = (size_t)E * (2 * inter) * (D / 16);
        size_t w2_bytes = (size_t)E * D * (inter / 2);
        size_t w2_sc_bytes = (size_t)E * D * (inter / 16);
        std::vector<uint8_t> w13_u8(w13_bytes), w13_sc(w13_sc_bytes), w2_u8(w2_bytes), w2_sc(w2_sc_bytes);
        for (size_t i = 0; i < w13_bytes; ++i) w13_u8[i] = (uint8_t)((i * 29 + 3) & 0xFFu);
        for (size_t i = 0; i < w13_sc_bytes; ++i) w13_sc[i] = 0x38u;
        for (size_t i = 0; i < w2_bytes; ++i) w2_u8[i] = (uint8_t)((i * 43 + 5) & 0xFFu);
        for (size_t i = 0; i < w2_sc_bytes; ++i) w2_sc[i] = 0x38u;
        std::vector<float> amax(E, 0.25f);
        float denom = 1.0f;

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
        auto bwts = g_ctx.buf(topk_wts.size() * 4, topk_wts.data());
        auto bw13 = g_ctx.buf(w13_bytes, w13_u8.data());
        auto bw13s = g_ctx.buf(w13_sc_bytes, w13_sc.data());
        auto bw2 = g_ctx.buf(w2_bytes, w2_u8.data());
        auto bw2s = g_ctx.buf(w2_sc_bytes, w2_sc.data());
        auto bamax = g_ctx.buf(amax.size() * 4, amax.data());
        auto bdenom = g_ctx.buf(4, &denom);
        auto bact_ref = g_ctx.buf((size_t)K * inter * 4);
        auto bact_t1 = g_ctx.buf((size_t)K * inter * 4);
        auto bout_ref = g_ctx.buf(D * 2);
        auto bout_t1 = g_ctx.buf(D * 2);

        struct MoeParams { uint32_t T, D, inter, K; float gate_cap, up_cap; } mp{1u, D, inter, K, 4.0f, 25.0f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_nv_w13_ref];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bwts offset:0 atIndex:2];
        [enc setBuffer:bw13 offset:0 atIndex:3];
        [enc setBuffer:bw13s offset:0 atIndex:4];
        [enc setBuffer:bamax offset:0 atIndex:5];
        [enc setBuffer:bdenom offset:0 atIndex:6];
        [enc setBuffer:bact_ref offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_nv_w13_t1];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bwts offset:0 atIndex:2];
        [enc setBuffer:bw13 offset:0 atIndex:3];
        [enc setBuffer:bw13s offset:0 atIndex:4];
        [enc setBuffer:bamax offset:0 atIndex:5];
        [enc setBuffer:bdenom offset:0 atIndex:6];
        [enc setBuffer:bact_t1 offset:0 atIndex:7];
        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((inter + 7u) / 8u, K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_nv_w2_ref];
        [enc setBuffer:bact_ref offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bamax offset:0 atIndex:4];
        [enc setBuffer:bdenom offset:0 atIndex:5];
        [enc setBuffer:bout_ref offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_nv_w2_t1];
        [enc setBuffer:bact_t1 offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bamax offset:0 atIndex:4];
        [enc setBuffer:bdenom offset:0 atIndex:5];
        [enc setBuffer:bout_t1 offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((D + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const float* ar = (const float*)bact_ref.contents;
        const float* at = (const float*)bact_t1.contents;
        float max_act_err = 0.0f;
        for (size_t i = 0; i < (size_t)K * inter; ++i) {
            max_act_err = std::max(max_act_err, std::fabs(ar[i] - at[i]));
        }
        EXPECT_TRUE(max_act_err < 5e-2f);

        const uint16_t* orf = (const uint16_t*)bout_ref.contents;
        const uint16_t* ot1 = (const uint16_t*)bout_t1.contents;
        float max_w2_err = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            max_w2_err = std::max(max_w2_err, std::fabs(bf16_to_f32(orf[i]) - bf16_to_f32(ot1[i])));
        }
        EXPECT_TRUE(max_w2_err < 2e-1f);
    }

    {
        uint32_t N = 4099, K = 2304;
        std::vector<uint16_t> x(K);
        std::vector<uint8_t> w8((size_t)N * K);
        std::vector<float> wsc(N);
        for (uint32_t i = 0; i < K; ++i) x[i] = f32_to_bf16(0.35f * sinf(0.02f * (float)i));
        for (size_t i = 0; i < w8.size(); ++i) w8[i] = (uint8_t)((i * 19 + 7) & 0x7Eu);
        for (uint32_t n = 0; n < N; ++n) wsc[n] = 0.002f + 0.001f * cosf(0.05f * (float)n);

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bw8 = g_ctx.buf(w8.size(), w8.data());
        auto bwsc = g_ctx.buf(wsc.size() * 4, wsc.data());
        auto by_ref = g_ctx.buf(N * 4);
        auto by_t1 = g_ctx.buf(N * 4);
        auto bbf_ref = g_ctx.buf(N * 2);
        auto bbf_t1 = g_ctx.buf(N * 2);
        auto bdummy = g_ctx.buf(16);

        struct GemvParams { uint32_t M, N, K, out_fp32; };
        GemvParams gp_bf{1u, N, K, 0u};
        GemvParams gp_f32{1u, N, K, 1u};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_fp8_ref];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:bbf_ref offset:0 atIndex:3];
        [enc setBuffer:bdummy offset:0 atIndex:4];
        [enc setBytes:&gp_bf length:sizeof(gp_bf) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_fp8_t1];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:bbf_t1 offset:0 atIndex:3];
        [enc setBuffer:bdummy offset:0 atIndex:4];
        [enc setBytes:&gp_bf length:sizeof(gp_bf) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_fp8_ref];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:bdummy offset:0 atIndex:3];
        [enc setBuffer:by_ref offset:0 atIndex:4];
        [enc setBytes:&gp_f32 length:sizeof(gp_f32) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        struct ArgmaxParams { uint32_t vocab_size; float softcap; } amp{N, 30.0f};
        auto btok_ref = g_ctx.buf(4);
        [enc setComputePipelineState:p_softcap_ref];
        [enc setBuffer:by_ref offset:0 atIndex:0];
        [enc setBuffer:btok_ref offset:0 atIndex:1];
        [enc setBytes:&amp length:sizeof(amp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t n_groups = (N + 7u) / 8u;
        auto bp_vals = g_ctx.buf(n_groups * 4);
        auto bp_ids = g_ctx.buf(n_groups * 4);
        auto btok_t1 = g_ctx.buf(4);
        struct Fp8SoftcapParams { uint32_t N, K; float softcap; } fsp{N, K, 30.0f};
        [enc setComputePipelineState:p_fp8_am1];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:by_t1 offset:0 atIndex:3];
        [enc setBuffer:bp_vals offset:0 atIndex:4];
        [enc setBuffer:bp_ids offset:0 atIndex:5];
        [enc setBytes:&fsp length:sizeof(fsp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_am2];
        [enc setBuffer:bp_vals offset:0 atIndex:0];
        [enc setBuffer:bp_ids offset:0 atIndex:1];
        [enc setBuffer:btok_t1 offset:0 atIndex:2];
        [enc setBytes:&n_groups length:sizeof(n_groups) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* bfr = (const uint16_t*)bbf_ref.contents;
        const uint16_t* bft = (const uint16_t*)bbf_t1.contents;
        float max_bf_err = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            max_bf_err = std::max(max_bf_err, std::fabs(bf16_to_f32(bfr[i]) - bf16_to_f32(bft[i])));
        }
        EXPECT_TRUE(max_bf_err < 2e-2f);

        const float* yr = (const float*)by_ref.contents;
        const float* yt = (const float*)by_t1.contents;
        float max_f32_err = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            max_f32_err = std::max(max_f32_err, std::fabs(yr[i] - yt[i]));
        }
        EXPECT_TRUE(max_f32_err < 1e-3f);
        EXPECT_TRUE(((const int32_t*)btok_ref.contents)[0] == ((const int32_t*)btok_t1.contents)[0]);
    }
}

static void test_m5_raw_decode_fused_kernels_parity() {
    id<MTLComputePipelineState> p_prep_qr = g_ctx.pso("attn_prep_q_r_kernel");
    id<MTLComputePipelineState> p_rel = g_ctx.pso("rel_logits_matmul_kernel");
    id<MTLComputePipelineState> p_attn_ref = g_ctx.pso("attention_kernel");
    id<MTLComputePipelineState> p_attn_fused = g_ctx.pso("attention_t1_fused_kernel");
    id<MTLComputePipelineState> p_attn_fp8_ref = g_ctx.pso("attention_fp8_kernel");
    id<MTLComputePipelineState> p_attn_fp8_fused = g_ctx.pso("attention_fp8_t1_fused_kernel");
    id<MTLComputePipelineState> p_fp8_ref = g_ctx.pso("fp8_gemv_kernel");
    id<MTLComputePipelineState> p_sconv_ref = g_ctx.pso("sconv_static_kernel");
    id<MTLComputePipelineState> p_fp8_sconv = g_ctx.pso("fp8_gemv_sconv_t1_kernel");
    id<MTLComputePipelineState> p_nv_w2_ref = g_ctx.pso("moe_nvfp4_w2_kernel");
    id<MTLComputePipelineState> p_nv_w2_fused = g_ctx.pso("moe_nvfp4_w2_sconv_stack_t1_kernel");
    id<MTLComputePipelineState> p_mx_w2_ref = g_ctx.pso("moe_mxfp8_w2_kernel");
    id<MTLComputePipelineState> p_mx_w2_fused = g_ctx.pso("moe_mxfp8_w2_sconv_stack_t1_kernel");
    id<MTLComputePipelineState> p_sconv_add = g_ctx.pso("sconv_static_add_stack_kernel");

    EXPECT_TRUE(p_attn_fused != nil);
    EXPECT_TRUE(p_attn_fp8_fused != nil);
    EXPECT_TRUE(p_fp8_sconv != nil);
    EXPECT_TRUE(p_nv_w2_fused != nil);
    EXPECT_TRUE(p_mx_w2_fused != nil);
    if (!p_attn_fused || !p_attn_fp8_fused || !p_fp8_sconv || !p_nv_w2_fused || !p_mx_w2_fused) return;

    struct AttnPrepQRParams {
        uint32_t start_pos, T, is_local, n_heads, head_dim, d_rel;
        float qk_clip, rel_clip, log_n_floor, log_alpha;
    };
    struct RelMatmulParams { uint32_t M, d_rel, rel_extent; };
    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };
    struct AttnFusedT1Params {
        uint32_t start_pos, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, d_rel, rel_extent;
        float qk_clip, rel_clip, log_n_floor, log_alpha;
    };

    for (uint32_t pos : {127u, 1080u}) {
        uint32_t n_heads = 24, n_kv_heads = 8, head_dim = 128, d_rel = 16, rel_extent = 1024, cap = 1024;
        std::vector<uint16_t> q(n_heads * head_dim), r(n_heads * d_rel), qs(n_heads * head_dim), rs(n_heads * d_rel);
        std::vector<uint16_t> rp(d_rel * rel_extent), rpt(rel_extent * d_rel);
        std::vector<uint16_t> kc(cap * n_kv_heads * head_dim), vc(cap * n_kv_heads * head_dim);
        std::vector<uint16_t> gate(n_heads * head_dim), sinks(n_heads);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = f32_to_bf16(2.5f * sinf(0.07f * (float)i));
            qs[i] = f32_to_bf16(0.9f + 0.1f * cosf(0.03f * (float)i));
            gate[i] = f32_to_bf16(0.5f * cosf(0.05f * (float)i));
        }
        for (size_t i = 0; i < r.size(); ++i) {
            r[i] = f32_to_bf16(1.8f * cosf(0.11f * (float)i));
            rs[i] = f32_to_bf16(0.85f + 0.15f * sinf(0.09f * (float)i));
        }
        for (uint32_t rr = 0; rr < d_rel; ++rr) {
            for (uint32_t cc = 0; cc < rel_extent; ++cc) {
                uint16_t v = f32_to_bf16(0.15f * sinf(0.017f * (float)(rr * rel_extent + cc)));
                rp[rr * rel_extent + cc] = v;
                rpt[cc * d_rel + rr] = v;
            }
        }
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_bf16(0.3f * sinf(0.013f * (float)i));
            vc[i] = f32_to_bf16(0.3f * cosf(0.019f * (float)i));
        }
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.25f + 0.04f * (float)i);

        auto bq_ref = g_ctx.buf(q.size() * 2, q.data());
        auto br_ref = g_ctx.buf(r.size() * 2, r.data());
        auto bq_f = g_ctx.buf(q.size() * 2, q.data());
        auto br_f = g_ctx.buf(r.size() * 2, r.data());
        auto bqs = g_ctx.buf(qs.size() * 2, qs.data());
        auto brs = g_ctx.buf(rs.size() * 2, rs.data());
        auto brp = g_ctx.buf(rp.size() * 2, rp.data());
        auto brpt = g_ctx.buf(rpt.size() * 2, rpt.data());
        auto brel = g_ctx.buf(n_heads * rel_extent * 2);
        auto bkc = g_ctx.buf(kc.size() * 2, kc.data());
        auto bvc = g_ctx.buf(vc.size() * 2, vc.data());
        auto bgate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bsinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bout_ref = g_ctx.buf(q.size() * 2);
        auto bout_f = g_ctx.buf(q.size() * 2);

        AttnPrepQRParams qrp{pos, 1u, 1u, n_heads, head_dim, d_rel, 22.627417f, 8.0f, 8192.0f, 0.1f};
        RelMatmulParams rmp{n_heads, d_rel, rel_extent};
        AttnParams ap{pos, 1u, cap, 1u, 1024u, n_heads, n_kv_heads, head_dim, rel_extent};
        AttnFusedT1Params fp{pos, cap, 1u, 1024u, n_heads, n_kv_heads, head_dim, d_rel, rel_extent, 22.627417f, 8.0f, 8192.0f, 0.1f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_prep_qr];
        [enc setBuffer:bq_ref offset:0 atIndex:0];
        [enc setBuffer:br_ref offset:0 atIndex:1];
        [enc setBuffer:bqs offset:0 atIndex:2];
        [enc setBuffer:brs offset:0 atIndex:3];
        [enc setBytes:&qrp length:sizeof(qrp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_rel];
        [enc setBuffer:br_ref offset:0 atIndex:0];
        [enc setBuffer:brp offset:0 atIndex:1];
        [enc setBuffer:brel offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rel_extent, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        [enc setComputePipelineState:p_attn_ref];
        [enc setBuffer:bq_ref offset:0 atIndex:0];
        [enc setBuffer:bkc offset:0 atIndex:1];
        [enc setBuffer:bvc offset:0 atIndex:2];
        [enc setBuffer:brel offset:0 atIndex:3];
        [enc setBuffer:bgate offset:0 atIndex:4];
        [enc setBuffer:bsinks offset:0 atIndex:5];
        [enc setBuffer:bout_ref offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_attn_fused];
        [enc setBuffer:bq_f offset:0 atIndex:0];
        [enc setBuffer:br_f offset:0 atIndex:1];
        [enc setBuffer:bqs offset:0 atIndex:2];
        [enc setBuffer:brs offset:0 atIndex:3];
        [enc setBuffer:brpt offset:0 atIndex:4];
        [enc setBuffer:bkc offset:0 atIndex:5];
        [enc setBuffer:bvc offset:0 atIndex:6];
        [enc setBuffer:bgate offset:0 atIndex:7];
        [enc setBuffer:bsinks offset:0 atIndex:8];
        [enc setBuffer:bout_f offset:0 atIndex:9];
        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bout_f.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < q.size(); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_f[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        uint32_t pos = 315, n_heads = 24, n_kv_heads = 8, head_dim = 128, d_rel = 16, rel_extent = 1024;
        uint32_t n_blocks = 8, cap = n_blocks * 64;
        std::vector<int32_t> bt(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) bt[b] = (int32_t)(n_blocks - 1 - b);
        std::vector<uint16_t> q(n_heads * head_dim), r(n_heads * d_rel), qs(n_heads * head_dim), rs(n_heads * d_rel);
        std::vector<uint16_t> rp(d_rel * rel_extent), rpt(rel_extent * d_rel), gate(n_heads * head_dim), sinks(n_heads);
        std::vector<uint8_t> k8(cap * n_kv_heads * head_dim), v8(cap * n_kv_heads * head_dim);
        std::vector<float> ksc(cap * n_kv_heads), vsc(cap * n_kv_heads);
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] = f32_to_bf16(2.0f * sinf(0.06f * (float)i));
            qs[i] = f32_to_bf16(0.95f);
            gate[i] = f32_to_bf16(0.4f * cosf(0.04f * (float)i));
        }
        for (size_t i = 0; i < r.size(); ++i) {
            r[i] = f32_to_bf16(1.5f * cosf(0.08f * (float)i));
            rs[i] = f32_to_bf16(0.9f);
        }
        for (uint32_t rr = 0; rr < d_rel; ++rr) {
            for (uint32_t cc = 0; cc < rel_extent; ++cc) {
                uint16_t v = f32_to_bf16(0.12f * cosf(0.011f * (float)(rr * rel_extent + cc)));
                rp[rr * rel_extent + cc] = v;
                rpt[cc * d_rel + rr] = v;
            }
        }
        for (size_t i = 0; i < sinks.size(); ++i) sinks[i] = f32_to_bf16(-0.15f);
        for (size_t i = 0; i < ksc.size(); ++i) {
            ksc[i] = 0.01f + 0.004f * sinf(0.1f * (float)i);
            vsc[i] = 0.01f + 0.004f * cosf(0.1f * (float)i);
        }
        for (size_t i = 0; i < k8.size(); ++i) {
            k8[i] = (uint8_t)((i * 37 + 11) & 0x7Eu);
            v8[i] = (uint8_t)((i * 53 + 7) & 0x7Eu);
        }

        auto bq_ref = g_ctx.buf(q.size() * 2, q.data());
        auto br_ref = g_ctx.buf(r.size() * 2, r.data());
        auto bq_f = g_ctx.buf(q.size() * 2, q.data());
        auto br_f = g_ctx.buf(r.size() * 2, r.data());
        auto bqs = g_ctx.buf(qs.size() * 2, qs.data());
        auto brs = g_ctx.buf(rs.size() * 2, rs.data());
        auto brp = g_ctx.buf(rp.size() * 2, rp.data());
        auto brpt = g_ctx.buf(rpt.size() * 2, rpt.data());
        auto brel = g_ctx.buf(n_heads * rel_extent * 2);
        auto bk8 = g_ctx.buf(k8.size(), k8.data());
        auto bv8 = g_ctx.buf(v8.size(), v8.data());
        auto bksc = g_ctx.buf(ksc.size() * 4, ksc.data());
        auto bvsc = g_ctx.buf(vsc.size() * 4, vsc.data());
        auto bgate = g_ctx.buf(gate.size() * 2, gate.data());
        auto bsinks = g_ctx.buf(sinks.size() * 2, sinks.data());
        auto bbt = g_ctx.buf(bt.size() * 4, bt.data());
        auto bout_ref = g_ctx.buf(q.size() * 2);
        auto bout_f = g_ctx.buf(q.size() * 2);

        AttnPrepQRParams qrp{pos, 1u, 0u, n_heads, head_dim, d_rel, 22.627417f, 8.0f, 8192.0f, 0.1f};
        RelMatmulParams rmp{n_heads, d_rel, rel_extent};
        AttnParams ap{pos, 1u, cap, 0u, 1024u, n_heads, n_kv_heads, head_dim, rel_extent};
        AttnFusedT1Params fp{pos, cap, 0u, 1024u, n_heads, n_kv_heads, head_dim, d_rel, rel_extent, 22.627417f, 8.0f, 8192.0f, 0.1f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_prep_qr];
        [enc setBuffer:bq_ref offset:0 atIndex:0];
        [enc setBuffer:br_ref offset:0 atIndex:1];
        [enc setBuffer:bqs offset:0 atIndex:2];
        [enc setBuffer:brs offset:0 atIndex:3];
        [enc setBytes:&qrp length:sizeof(qrp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_rel];
        [enc setBuffer:br_ref offset:0 atIndex:0];
        [enc setBuffer:brp offset:0 atIndex:1];
        [enc setBuffer:brel offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rel_extent, n_heads, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        [enc setComputePipelineState:p_attn_fp8_ref];
        [enc setBuffer:bq_ref offset:0 atIndex:0];
        [enc setBuffer:bk8 offset:0 atIndex:1];
        [enc setBuffer:bv8 offset:0 atIndex:2];
        [enc setBuffer:bksc offset:0 atIndex:3];
        [enc setBuffer:bvsc offset:0 atIndex:4];
        [enc setBuffer:brel offset:0 atIndex:5];
        [enc setBuffer:bgate offset:0 atIndex:6];
        [enc setBuffer:bsinks offset:0 atIndex:7];
        [enc setBuffer:bout_ref offset:0 atIndex:8];
        [enc setBytes:&ap length:sizeof(ap) atIndex:9];
        [enc setBuffer:bbt offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:p_attn_fp8_fused];
        [enc setBuffer:bq_f offset:0 atIndex:0];
        [enc setBuffer:br_f offset:0 atIndex:1];
        [enc setBuffer:bqs offset:0 atIndex:2];
        [enc setBuffer:brs offset:0 atIndex:3];
        [enc setBuffer:brpt offset:0 atIndex:4];
        [enc setBuffer:bk8 offset:0 atIndex:5];
        [enc setBuffer:bv8 offset:0 atIndex:6];
        [enc setBuffer:bksc offset:0 atIndex:7];
        [enc setBuffer:bvsc offset:0 atIndex:8];
        [enc setBuffer:bgate offset:0 atIndex:9];
        [enc setBuffer:bsinks offset:0 atIndex:10];
        [enc setBuffer:bout_f offset:0 atIndex:11];
        [enc setBytes:&fp length:sizeof(fp) atIndex:12];
        [enc setBuffer:bbt offset:0 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bout_f.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < q.size(); ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_f[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    {
        uint32_t N = 2304, K = 3072;
        std::vector<uint16_t> x(K), sw(N * 4), st(3 * N);
        std::vector<uint8_t> w8((size_t)N * K);
        std::vector<float> wsc(N);
        for (uint32_t i = 0; i < K; ++i) x[i] = f32_to_bf16(0.3f * sinf(0.02f * (float)i));
        for (size_t i = 0; i < w8.size(); ++i) w8[i] = (uint8_t)((i * 23 + 5) & 0x7Eu);
        for (uint32_t i = 0; i < N; ++i) wsc[i] = 0.002f + 0.001f * cosf(0.03f * (float)i);
        for (size_t i = 0; i < sw.size(); ++i) sw[i] = f32_to_bf16(0.2f * sinf(0.05f * (float)i));
        for (size_t i = 0; i < st.size(); ++i) st[i] = f32_to_bf16(0.25f * cosf(0.04f * (float)i));

        auto bx = g_ctx.buf(x.size() * 2, x.data());
        auto bw8 = g_ctx.buf(w8.size(), w8.data());
        auto bwsc = g_ctx.buf(wsc.size() * 4, wsc.data());
        auto bsw = g_ctx.buf(sw.size() * 2, sw.data());
        auto bst_ref = g_ctx.buf(st.size() * 2, st.data());
        auto bst_f = g_ctx.buf(st.size() * 2, st.data());
        auto bmid = g_ctx.buf(N * 2);
        auto bout_ref = g_ctx.buf(N * 2);
        auto bout_f = g_ctx.buf(N * 2);
        auto bdummy = g_ctx.buf(16);

        struct GemvParams { uint32_t M, N, K, out_fp32; } gp{1u, N, K, 0u};
        struct SconvStaticParams { uint32_t T, C, has_snap; } sp{1u, N, 0u};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_fp8_ref];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:bmid offset:0 atIndex:3];
        [enc setBuffer:bdummy offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_sconv_ref];
        [enc setBuffer:bmid offset:0 atIndex:0];
        [enc setBuffer:bsw offset:0 atIndex:1];
        [enc setBuffer:bst_ref offset:0 atIndex:2];
        [enc setBuffer:bout_ref offset:0 atIndex:3];
        [enc setBuffer:bdummy offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_fp8_sconv];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bw8 offset:0 atIndex:1];
        [enc setBuffer:bwsc offset:0 atIndex:2];
        [enc setBuffer:bsw offset:0 atIndex:3];
        [enc setBuffer:bst_f offset:0 atIndex:4];
        [enc setBuffer:bout_f offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bout_f.contents;
        for (uint32_t i = 0; i < N; ++i) EXPECT_TRUE(o_ref[i] == o_f[i]);
        const uint16_t* s_ref = (const uint16_t*)bst_ref.contents;
        const uint16_t* s_f = (const uint16_t*)bst_f.contents;
        for (uint32_t i = 0; i < 3 * N; ++i) EXPECT_TRUE(s_ref[i] == s_f[i]);
    }

    struct MoeParams { uint32_t T, D, inter, K; float gate_cap, up_cap; };
    struct SconvAddStackParams { uint32_t C, add_prev; };
    struct MoeW2SconvParams { uint32_t D, inter, K, add_prev; };

    for (uint32_t add_prev : {0u, 1u}) {
        uint32_t D = 2304, inter = 1152, K = 8, E = 16;
        std::vector<float> act((size_t)K * inter);
        for (size_t i = 0; i < act.size(); ++i) act[i] = 0.25f * sinf(0.03f * (float)i);
        std::vector<int32_t> topk_ids = {0, 2, 4, 6, 8, 10, 12, 14};
        std::vector<uint8_t> w2_u8((size_t)E * D * (inter / 2)), w2_sc((size_t)E * D * (inter / 16));
        for (size_t i = 0; i < w2_u8.size(); ++i) w2_u8[i] = (uint8_t)((i * 41 + 9) & 0xFFu);
        for (size_t i = 0; i < w2_sc.size(); ++i) w2_sc[i] = 0x38u;
        std::vector<float> amax(E, 0.2f);
        float denom = 1.0f;
        std::vector<uint16_t> sw(D * 4), st(3 * D), attn(D), prev(D);
        for (size_t i = 0; i < sw.size(); ++i) sw[i] = f32_to_bf16(0.2f * cosf(0.02f * (float)i));
        for (size_t i = 0; i < st.size(); ++i) st[i] = f32_to_bf16(0.3f * sinf(0.04f * (float)i));
        for (uint32_t i = 0; i < D; ++i) {
            attn[i] = f32_to_bf16(0.4f * cosf(0.05f * (float)i));
            prev[i] = f32_to_bf16(0.5f * sinf(0.06f * (float)i));
        }

        auto bact = g_ctx.buf(act.size() * 4, act.data());
        auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
        auto bw2 = g_ctx.buf(w2_u8.size(), w2_u8.data());
        auto bw2s = g_ctx.buf(w2_sc.size(), w2_sc.data());
        auto bamax = g_ctx.buf(amax.size() * 4, amax.data());
        auto bdenom = g_ctx.buf(4, &denom);
        auto bsw = g_ctx.buf(sw.size() * 2, sw.data());
        auto bst_ref = g_ctx.buf(st.size() * 2, st.data());
        auto bst_f = g_ctx.buf(st.size() * 2, st.data());
        auto battn = g_ctx.buf(attn.size() * 2, attn.data());
        auto bstack_ref = g_ctx.buf(prev.size() * 2, prev.data());
        auto bstack_f = g_ctx.buf(prev.size() * 2, prev.data());
        auto bmid = g_ctx.buf(D * 2);

        MoeParams mp{1u, D, inter, K, 4.0f, 25.0f};
        SconvAddStackParams sap{D, add_prev};
        MoeW2SconvParams wsp{D, inter, K, add_prev};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_nv_w2_ref];
        [enc setBuffer:bact offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bamax offset:0 atIndex:4];
        [enc setBuffer:bdenom offset:0 atIndex:5];
        [enc setBuffer:bmid offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_sconv_add];
        [enc setBuffer:bmid offset:0 atIndex:0];
        [enc setBuffer:bsw offset:0 atIndex:1];
        [enc setBuffer:bst_ref offset:0 atIndex:2];
        [enc setBuffer:battn offset:0 atIndex:3];
        [enc setBuffer:bstack_ref offset:0 atIndex:4];
        [enc setBytes:&sap length:sizeof(sap) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_nv_w2_fused];
        [enc setBuffer:bact offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bamax offset:0 atIndex:4];
        [enc setBuffer:bdenom offset:0 atIndex:5];
        [enc setBuffer:bsw offset:0 atIndex:6];
        [enc setBuffer:bst_f offset:0 atIndex:7];
        [enc setBuffer:battn offset:0 atIndex:8];
        [enc setBuffer:bstack_f offset:0 atIndex:9];
        [enc setBytes:&wsp length:sizeof(wsp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bstack_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bstack_f.contents;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_f[i])));
        }
        EXPECT_TRUE(max_err < 2e-2f);
    }

    for (uint32_t add_prev : {0u, 1u}) {
        uint32_t D = 512, inter = 512, K = 4, E = 8;
        std::vector<float> act((size_t)K * inter);
        for (size_t i = 0; i < act.size(); ++i) act[i] = 0.2f * sinf(0.05f * (float)i);
        std::vector<int32_t> topk_ids = {1, 3, 5, 7};
        std::vector<uint8_t> w2_e4m3((size_t)E * D * inter), w2_sc((size_t)E * D * (inter / 32));
        for (size_t i = 0; i < w2_e4m3.size(); ++i) w2_e4m3[i] = (uint8_t)((i * 31 + 7) & 0x7Eu);
        for (size_t i = 0; i < w2_sc.size(); ++i) w2_sc[i] = 120u;
        std::vector<uint16_t> sw(D * 4), st(3 * D), attn(D), prev(D);
        for (size_t i = 0; i < sw.size(); ++i) sw[i] = f32_to_bf16(0.2f * cosf(0.02f * (float)i));
        for (size_t i = 0; i < st.size(); ++i) st[i] = f32_to_bf16(0.3f * sinf(0.04f * (float)i));
        for (uint32_t i = 0; i < D; ++i) {
            attn[i] = f32_to_bf16(0.4f * cosf(0.05f * (float)i));
            prev[i] = f32_to_bf16(0.5f * sinf(0.06f * (float)i));
        }

        auto bact = g_ctx.buf(act.size() * 4, act.data());
        auto bids = g_ctx.buf(topk_ids.size() * 4, topk_ids.data());
        auto bw2 = g_ctx.buf(w2_e4m3.size(), w2_e4m3.data());
        auto bw2s = g_ctx.buf(w2_sc.size(), w2_sc.data());
        auto bsw = g_ctx.buf(sw.size() * 2, sw.data());
        auto bst_ref = g_ctx.buf(st.size() * 2, st.data());
        auto bst_f = g_ctx.buf(st.size() * 2, st.data());
        auto battn = g_ctx.buf(attn.size() * 2, attn.data());
        auto bstack_ref = g_ctx.buf(prev.size() * 2, prev.data());
        auto bstack_f = g_ctx.buf(prev.size() * 2, prev.data());
        auto bmid = g_ctx.buf(D * 2);

        MoeParams mp{1u, D, inter, K, 4.0f, 25.0f};
        SconvAddStackParams sap{D, add_prev};
        MoeW2SconvParams wsp{D, inter, K, add_prev};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_mx_w2_ref];
        [enc setBuffer:bact offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bmid offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_sconv_add];
        [enc setBuffer:bmid offset:0 atIndex:0];
        [enc setBuffer:bsw offset:0 atIndex:1];
        [enc setBuffer:bst_ref offset:0 atIndex:2];
        [enc setBuffer:battn offset:0 atIndex:3];
        [enc setBuffer:bstack_ref offset:0 atIndex:4];
        [enc setBytes:&sap length:sizeof(sap) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_mx_w2_fused];
        [enc setBuffer:bact offset:0 atIndex:0];
        [enc setBuffer:bids offset:0 atIndex:1];
        [enc setBuffer:bw2 offset:0 atIndex:2];
        [enc setBuffer:bw2s offset:0 atIndex:3];
        [enc setBuffer:bsw offset:0 atIndex:4];
        [enc setBuffer:bst_f offset:0 atIndex:5];
        [enc setBuffer:battn offset:0 atIndex:6];
        [enc setBuffer:bstack_f offset:0 atIndex:7];
        [enc setBytes:&wsp length:sizeof(wsp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_ref = (const uint16_t*)bstack_ref.contents;
        const uint16_t* o_f = (const uint16_t*)bstack_f.contents;
        for (uint32_t i = 0; i < D; ++i) EXPECT_TRUE(o_ref[i] == o_f[i]);
        const uint16_t* s_ref = (const uint16_t*)bst_ref.contents;
        const uint16_t* s_f = (const uint16_t*)bst_f.contents;
        for (uint32_t i = 0; i < 3 * D; ++i) EXPECT_TRUE(s_ref[i] == s_f[i]);
    }
}

static void test_m5_4k_prefill_kernels_parity() {
    auto p_grp_ref = g_ctx.pso("moe_group_tokens_kernel");
    auto p_hist = g_ctx.pso("moe_group_hist_kernel");
    auto p_scan = g_ctx.pso("moe_group_scan_kernel");
    auto p_scat = g_ctx.pso("moe_group_scatter_kernel");
    auto p_red_ref = g_ctx.pso("moe_reduce_k_kernel");
    auto p_red_v4 = g_ctx.pso("moe_reduce_k_vec4_kernel");
    EXPECT_TRUE(p_grp_ref != nil && p_hist != nil && p_scan != nil && p_scat != nil);
    EXPECT_TRUE(p_red_ref != nil && p_red_v4 != nil);
    if (!p_grp_ref || !p_hist || !p_scan || !p_scat || !p_red_ref || !p_red_v4) return;

    struct MoeGroupParams { uint32_t total_tk; uint32_t E; };
    struct MoeGroupPartParams { uint32_t total_tk; uint32_t E; uint32_t n_parts; };
    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; };

    {
        const uint32_t total_tk = 4096u, E = 128u, n_parts = 32u;
        std::vector<int32_t> topk(total_tk);
        for (uint32_t i = 0; i < total_tk; ++i) topk[i] = (int32_t)((i * 37u + (i >> 4) * 13u) % E);
        auto bt = g_ctx.buf(total_tk * 4, topk.data());
        auto bo_ref = g_ctx.buf((E + 1) * 4);
        auto bs_ref = g_ctx.buf(total_tk * 4);
        auto bpart = g_ctx.buf(n_parts * E * 4);
        auto bo_par = g_ctx.buf((E + 1) * 4);
        auto bs_par = g_ctx.buf(total_tk * 4);
        MoeGroupParams gp{total_tk, E};
        MoeGroupPartParams pp{total_tk, E, n_parts};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_grp_ref];
        [enc setBuffer:bt offset:0 atIndex:0];
        [enc setBuffer:bo_ref offset:0 atIndex:1];
        [enc setBuffer:bs_ref offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_hist];
        [enc setBuffer:bt offset:0 atIndex:0];
        [enc setBuffer:bpart offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_scan];
        [enc setBuffer:bpart offset:0 atIndex:0];
        [enc setBuffer:bo_par offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_scat];
        [enc setBuffer:bt offset:0 atIndex:0];
        [enc setBuffer:bpart offset:0 atIndex:1];
        [enc setBuffer:bs_par offset:0 atIndex:2];
        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint32_t* o_ref = (const uint32_t*)bo_ref.contents;
        const uint32_t* o_par = (const uint32_t*)bo_par.contents;
        for (uint32_t e = 0; e <= E; ++e) EXPECT_TRUE(o_ref[e] == o_par[e]);
        const uint32_t* s_ref = (const uint32_t*)bs_ref.contents;
        const uint32_t* s_par = (const uint32_t*)bs_par.contents;
        for (uint32_t i = 0; i < total_tk; ++i) EXPECT_TRUE(s_ref[i] == s_par[i]);
    }

    {
        const uint32_t T = 64u, D = 256u, K = 8u;
        std::vector<uint16_t> w2(T * K * D);
        for (size_t i = 0; i < w2.size(); ++i) w2[i] = f32_to_bf16(0.25f * sinf(0.03f * (float)i));
        auto bw2 = g_ctx.buf(w2.size() * 2, w2.data());
        auto bo_ref = g_ctx.buf(T * D * 2);
        auto bo_v4 = g_ctx.buf(T * D * 2);
        MoeParams mp{T, D, 256u, K, 4.0f, 25.0f};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_red_ref];
        [enc setBuffer:bw2 offset:0 atIndex:0];
        [enc setBuffer:bo_ref offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_red_v4];
        [enc setBuffer:bw2 offset:0 atIndex:0];
        [enc setBuffer:bo_v4 offset:0 atIndex:1];
        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* r0 = (const uint16_t*)bo_ref.contents;
        const uint16_t* r1 = (const uint16_t*)bo_v4.contents;
        for (uint32_t i = 0; i < T * D; ++i) EXPECT_TRUE(r0[i] == r1[i]);
    }

    {
        struct SplitQrgsParams { uint32_t T; uint32_t q_dim; uint32_t r_dim; uint32_t n_heads; };
        struct SplitKvParams { uint32_t T; uint32_t kv_dim; };
        auto p_sq_ref = g_ctx.pso("split_qrgs_kernel");
        auto p_sq_v4 = g_ctx.pso("split_qrgs_vec4_kernel");
        auto p_sk_ref = g_ctx.pso("split_kv_kernel");
        auto p_sk_v4 = g_ctx.pso("split_kv_vec4_kernel");
        EXPECT_TRUE(p_sq_ref != nil && p_sq_v4 != nil && p_sk_ref != nil && p_sk_v4 != nil);
        if (p_sq_ref && p_sq_v4 && p_sk_ref && p_sk_v4) {
            const uint32_t T = 37u, q_dim = 64u, r_dim = 16u, n_heads = 8u, kv_dim = 32u;
            const uint32_t stride = 2u * q_dim + r_dim + n_heads;
            std::vector<uint16_t> hq(T * stride), hkv(T * 2u * kv_dim);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(0.4f * sinf(0.07f * (float)i));
            for (size_t i = 0; i < hkv.size(); ++i) hkv[i] = f32_to_bf16(0.4f * cosf(0.09f * (float)i));
            auto bq = g_ctx.buf(hq.size() * 2, hq.data());
            auto bQ0 = g_ctx.buf(T * q_dim * 2), bR0 = g_ctx.buf(T * r_dim * 2), bG0 = g_ctx.buf(T * q_dim * 2), bS0 = g_ctx.buf(T * n_heads * 2);
            auto bQ1 = g_ctx.buf(T * q_dim * 2), bR1 = g_ctx.buf(T * r_dim * 2), bG1 = g_ctx.buf(T * q_dim * 2), bS1 = g_ctx.buf(T * n_heads * 2);
            auto bkv = g_ctx.buf(hkv.size() * 2, hkv.data());
            auto bK0 = g_ctx.buf(T * kv_dim * 2), bV0 = g_ctx.buf(T * kv_dim * 2);
            auto bK1 = g_ctx.buf(T * kv_dim * 2), bV1 = g_ctx.buf(T * kv_dim * 2);
            SplitQrgsParams sqp{T, q_dim, r_dim, n_heads};
            SplitKvParams skp{T, kv_dim};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_sq_ref];
            [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bQ0 offset:0 atIndex:1]; [enc setBuffer:bR0 offset:0 atIndex:2];
            [enc setBuffer:bG0 offset:0 atIndex:3]; [enc setBuffer:bS0 offset:0 atIndex:4]; [enc setBytes:&sqp length:sizeof(sqp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(stride, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:p_sq_v4];
            [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bQ1 offset:0 atIndex:1]; [enc setBuffer:bR1 offset:0 atIndex:2];
            [enc setBuffer:bG1 offset:0 atIndex:3]; [enc setBuffer:bS1 offset:0 atIndex:4]; [enc setBytes:&sqp length:sizeof(sqp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(stride / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:p_sk_ref];
            [enc setBuffer:bkv offset:0 atIndex:0]; [enc setBuffer:bK0 offset:0 atIndex:1]; [enc setBuffer:bV0 offset:0 atIndex:2];
            [enc setBytes:&skp length:sizeof(skp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(2u * kv_dim, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:p_sk_v4];
            [enc setBuffer:bkv offset:0 atIndex:0]; [enc setBuffer:bK1 offset:0 atIndex:1]; [enc setBuffer:bV1 offset:0 atIndex:2];
            [enc setBytes:&skp length:sizeof(skp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake((2u * kv_dim) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            EXPECT_TRUE(memcmp(bQ0.contents, bQ1.contents, T * q_dim * 2) == 0);
            EXPECT_TRUE(memcmp(bR0.contents, bR1.contents, T * r_dim * 2) == 0);
            EXPECT_TRUE(memcmp(bG0.contents, bG1.contents, T * q_dim * 2) == 0);
            EXPECT_TRUE(memcmp(bS0.contents, bS1.contents, T * n_heads * 2) == 0);
            EXPECT_TRUE(memcmp(bK0.contents, bK1.contents, T * kv_dim * 2) == 0);
            EXPECT_TRUE(memcmp(bV0.contents, bV1.contents, T * kv_dim * 2) == 0);
        }
    }

    {
        struct SconvStaticParams { uint32_t T; uint32_t C; uint32_t save_snap; };
        struct SconvDynamicParams { uint32_t T; uint32_t num_kv_heads; uint32_t head_dim; uint32_t save_snap; };
        auto p_ss_ref = g_ctx.pso("sconv_static_prefill_kernel");
        auto p_ss_v4 = g_ctx.pso("sconv_static_prefill_vec4_kernel");
        auto p_sd_ref = g_ctx.pso("sconv_dynamic_prefill_kernel");
        auto p_sd_v4 = g_ctx.pso("sconv_dynamic_prefill_vec4_kernel");
        EXPECT_TRUE(p_ss_ref != nil && p_ss_v4 != nil && p_sd_ref != nil && p_sd_v4 != nil);
        if (p_ss_ref && p_ss_v4 && p_sd_ref && p_sd_v4) {
            const uint32_t T = 45u, n_kv = 4u, hd = 32u, C = n_kv * hd;
            std::vector<uint16_t> hx(T * C), hw(C * 4u), hst(3u * C), hdw(T * n_kv * 4u);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(0.5f * sinf(0.05f * (float)i));
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.25f * cosf(0.03f * (float)i));
            for (size_t i = 0; i < hst.size(); ++i) hst[i] = f32_to_bf16(0.3f * sinf(0.11f * (float)i));
            for (size_t i = 0; i < hdw.size(); ++i) hdw[i] = f32_to_bf16(0.15f * cosf(0.08f * (float)i));
            auto bx = g_ctx.buf(hx.size() * 2, hx.data());
            auto bw = g_ctx.buf(hw.size() * 2, hw.data());
            auto bst = g_ctx.buf(hst.size() * 2, hst.data());
            auto bdw = g_ctx.buf(hdw.size() * 2, hdw.data());
            auto bo_s0 = g_ctx.buf(T * C * 2), bo_s1 = g_ctx.buf(T * C * 2);
            auto bo_d0 = g_ctx.buf(T * C * 2), bo_d1 = g_ctx.buf(T * C * 2);
            SconvStaticParams sp{T, C, 0u};
            SconvDynamicParams dp{T, n_kv, hd, 0u};
            uint32_t tg_t = (T + 15u) / 16u;
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_ss_ref];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bst offset:0 atIndex:2]; [enc setBuffer:bo_s0 offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(C, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc setComputePipelineState:p_ss_v4];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bst offset:0 atIndex:2]; [enc setBuffer:bo_s1 offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(C / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:p_sd_ref];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bdw offset:0 atIndex:2]; [enc setBuffer:bst offset:0 atIndex:3];
            [enc setBuffer:bo_d0 offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(C, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc setComputePipelineState:p_sd_v4];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
            [enc setBuffer:bdw offset:0 atIndex:2]; [enc setBuffer:bst offset:0 atIndex:3];
            [enc setBuffer:bo_d1 offset:0 atIndex:4]; [enc setBytes:&dp length:sizeof(dp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(C / 4u, tg_t, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            EXPECT_TRUE(memcmp(bo_s0.contents, bo_s1.contents, T * C * 2) == 0);
            EXPECT_TRUE(memcmp(bo_d0.contents, bo_d1.contents, T * C * 2) == 0);
        }
    }

    {
        struct AttnResParams { uint32_t num_stack; uint32_t stack_stride; uint32_t has_addend; uint32_t has_norm_w; uint32_t T; uint32_t D; float eps; };
        auto p_ar_ref = g_ctx.pso("attn_res_kernel");
        auto p_ar_nq3 = g_ctx.pso("attn_res_nq3_kernel");
        EXPECT_TRUE(p_ar_ref != nil && p_ar_nq3 != nil);
        if (p_ar_ref && p_ar_nq3) {
            const uint32_t T = 36u, D = 256u, num_stack = 4u, stride = T * D;
            std::vector<uint16_t> hstack(num_stack * stride), hlast(stride), hadd(stride), hnw(3u * D);
            std::vector<float> hq(3u * D);
            for (size_t i = 0; i < hstack.size(); ++i) hstack[i] = f32_to_bf16(0.4f * sinf(0.013f * (float)i));
            for (size_t i = 0; i < hlast.size(); ++i) hlast[i] = f32_to_bf16(0.3f * cosf(0.019f * (float)i));
            for (size_t i = 0; i < hadd.size(); ++i) hadd[i] = f32_to_bf16(0.2f * sinf(0.023f * (float)i));
            for (size_t i = 0; i < hnw.size(); ++i) hnw[i] = f32_to_bf16(1.0f + 0.1f * cosf(0.03f * (float)i));
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.2f * sinf(0.041f * (float)i);
            auto bstack = g_ctx.buf(hstack.size() * 2, hstack.data());
            auto blast = g_ctx.buf(hlast.size() * 2, hlast.data());
            auto badd = g_ctx.buf(hadd.size() * 2, hadd.data());
            auto bq = g_ctx.buf(hq.size() * 4, hq.data());
            auto bnw = g_ctx.buf(hnw.size() * 2, hnw.data());
            auto bd = g_ctx.buf(16);
            auto bo_ref = g_ctx.buf(3u * stride * 2), bo_nq3 = g_ctx.buf(3u * stride * 2);
            AttnResParams ap{num_stack, stride, 1u, 1u, T, D, 1e-6f};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_ar_ref];
            [enc setBuffer:bstack offset:0 atIndex:0]; [enc setBuffer:blast offset:0 atIndex:1];
            [enc setBuffer:badd offset:0 atIndex:2]; [enc setBuffer:bq offset:0 atIndex:3];
            [enc setBuffer:bnw offset:0 atIndex:4]; [enc setBuffer:bo_ref offset:0 atIndex:5];
            [enc setBuffer:bd offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(3u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_ar_nq3];
            [enc setBuffer:bstack offset:0 atIndex:0]; [enc setBuffer:blast offset:0 atIndex:1];
            [enc setBuffer:badd offset:0 atIndex:2]; [enc setBuffer:bq offset:0 atIndex:3];
            [enc setBuffer:bnw offset:0 atIndex:4]; [enc setBuffer:bo_nq3 offset:0 atIndex:5];
            [enc setBuffer:bd offset:0 atIndex:6]; [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const uint16_t* r0 = (const uint16_t*)bo_ref.contents;
            const uint16_t* r1 = (const uint16_t*)bo_nq3.contents;
            float max_err = 0.0f;
            for (uint32_t i = 0; i < 3u * stride; ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(r1[i]) - bf16_to_f32(r0[i])));
            EXPECT_TRUE(max_err < 1e-2f);
        }
    }

    {
        struct AttnPrepQRParams { uint32_t start_pos; uint32_t T; uint32_t is_local; uint32_t n_heads; uint32_t head_dim; uint32_t d_rel; float qk_clip; float rel_clip; float log_n_floor; float log_alpha; };
        struct QTransposeParams { uint32_t T; uint32_t n_heads; uint32_t head_dim; };
        auto p_qr_ref = g_ctx.pso("attn_prep_q_r_kernel");
        auto p_qt_ref = g_ctx.pso("q_transpose_half_kernel");
        auto p_qr_fus = g_ctx.pso("attn_prep_q_r_transpose_half_kernel");
        EXPECT_TRUE(p_qr_ref != nil && p_qr_fus != nil);
        if (p_qr_ref && p_qt_ref && p_qr_fus) {
            const uint32_t T = 35u, nh = 8u, hd = 128u, dr = 16u;
            std::vector<uint16_t> hQ(T * nh * hd), hR(T * nh * dr), hqs(nh * hd), hrs(nh * dr);
            for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = f32_to_bf16(2.5f * sinf(0.03f * (float)i));
            for (size_t i = 0; i < hR.size(); ++i) hR[i] = f32_to_bf16(2.0f * cosf(0.07f * (float)i));
            for (size_t i = 0; i < hqs.size(); ++i) hqs[i] = f32_to_bf16(0.8f + 0.1f * sinf(0.05f * (float)i));
            for (size_t i = 0; i < hrs.size(); ++i) hrs[i] = f32_to_bf16(0.9f + 0.1f * cosf(0.09f * (float)i));
            auto bQ0 = g_ctx.buf(hQ.size() * 2, hQ.data()), bR0 = g_ctx.buf(hR.size() * 2, hR.data());
            auto bQ1 = g_ctx.buf(hQ.size() * 2, hQ.data()), bR1 = g_ctx.buf(hR.size() * 2, hR.data());
            auto bqs = g_ctx.buf(hqs.size() * 2, hqs.data()), brs = g_ctx.buf(hrs.size() * 2, hrs.data());
            auto bQH0 = g_ctx.buf(hQ.size() * 2), bQH1 = g_ctx.buf(hQ.size() * 2);
            AttnPrepQRParams qrp{100u, T, 0u, nh, hd, dr, 22.6f, 8.0f, 8192.0f, 0.1f};
            QTransposeParams qtp{T, nh, hd};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_qr_ref];
            [enc setBuffer:bQ0 offset:0 atIndex:0]; [enc setBuffer:bR0 offset:0 atIndex:1];
            [enc setBuffer:bqs offset:0 atIndex:2]; [enc setBuffer:brs offset:0 atIndex:3];
            [enc setBytes:&qrp length:sizeof(qrp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(nh, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:p_qt_ref];
            [enc setBuffer:bQ0 offset:0 atIndex:0]; [enc setBuffer:bQH0 offset:0 atIndex:1];
            [enc setBytes:&qtp length:sizeof(qtp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(hd / 4u, nh, T) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            [enc setComputePipelineState:p_qr_fus];
            [enc setBuffer:bQ1 offset:0 atIndex:0]; [enc setBuffer:bR1 offset:0 atIndex:1];
            [enc setBuffer:bqs offset:0 atIndex:2]; [enc setBuffer:brs offset:0 atIndex:3];
            [enc setBuffer:bQH1 offset:0 atIndex:4]; [enc setBytes:&qrp length:sizeof(qrp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nh, (T + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            EXPECT_TRUE(memcmp(bQH0.contents, bQH1.contents, hQ.size() * 2) == 0);
            EXPECT_TRUE(memcmp(bR0.contents, bR1.contents, hR.size() * 2) == 0);
        }
    }

    auto p_gemm128 = g_ctx.pso("bf16_gemm_tiled128x64_kernel");
    auto p_rel128 = g_ctx.pso("rel_logits_matmul_tiled128x64_kernel");
    if (p_gemm128 && p_rel128) {
        struct GemvParams { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; };
        struct RelMatmulParams { uint32_t M; uint32_t d_rel; uint32_t rel_extent; };
        auto p_gemm64 = g_ctx.pso("bf16_gemm_tiled64_kernel");
        auto p_rel64 = g_ctx.pso("rel_logits_matmul_tiled_kernel");
        EXPECT_TRUE(p_gemm64 != nil && p_rel64 != nil);
        if (p_gemm64 && p_rel64) {
            const uint32_t M = 192u, N = 128u, K = 128u;
            std::vector<uint16_t> hX(M * K), hW(N * K);
            for (size_t i = 0; i < hX.size(); ++i) hX[i] = f32_to_bf16(0.3f * sinf(0.02f * (float)i));
            for (size_t i = 0; i < hW.size(); ++i) hW[i] = f32_to_bf16(0.3f * cosf(0.03f * (float)i));
            auto bX = g_ctx.buf(hX.size() * 2, hX.data()), bW = g_ctx.buf(hW.size() * 2, hW.data());
            auto bY0 = g_ctx.buf(M * N * 2), bY1 = g_ctx.buf(M * N * 2);
            GemvParams gp{M, N, K, 0u};

            const uint32_t RM = 192u, dr = 16u, re = 128u;
            std::vector<uint16_t> hR(RM * dr), hP(dr * re);
            for (size_t i = 0; i < hR.size(); ++i) hR[i] = f32_to_bf16(0.4f * sinf(0.05f * (float)i));
            for (size_t i = 0; i < hP.size(); ++i) hP[i] = f32_to_bf16(0.4f * cosf(0.07f * (float)i));
            auto bR = g_ctx.buf(hR.size() * 2, hR.data()), bP = g_ctx.buf(hP.size() * 2, hP.data());
            auto bO0 = g_ctx.buf(RM * re * 2), bO1 = g_ctx.buf(RM * re * 2);
            RelMatmulParams rmp{RM, dr, re};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_gemm64];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bY0 offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_gemm128];
            [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bY1 offset:0 atIndex:2]; [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_rel64];
            [enc setBuffer:bR offset:0 atIndex:0]; [enc setBuffer:bP offset:0 atIndex:1];
            [enc setBuffer:bO0 offset:0 atIndex:2]; [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((re + 63u) / 64u, (RM + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:p_rel128];
            [enc setBuffer:bR offset:0 atIndex:0]; [enc setBuffer:bP offset:0 atIndex:1];
            [enc setBuffer:bO1 offset:0 atIndex:2]; [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((re + 63u) / 64u, (RM + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const uint16_t* y0 = (const uint16_t*)bY0.contents;
            const uint16_t* y1 = (const uint16_t*)bY1.contents;
            float max_g = 0.0f;
            for (uint32_t i = 0; i < M * N; ++i) max_g = std::max(max_g, std::fabs(bf16_to_f32(y1[i]) - bf16_to_f32(y0[i])));
            EXPECT_TRUE(max_g < 2e-2f);
            const uint16_t* o0 = (const uint16_t*)bO0.contents;
            const uint16_t* o1 = (const uint16_t*)bO1.contents;
            float max_r = 0.0f;
            for (uint32_t i = 0; i < RM * re; ++i) max_r = std::max(max_r, std::fabs(bf16_to_f32(o1[i]) - bf16_to_f32(o0[i])));
            EXPECT_TRUE(max_r < 2e-2f);
        }
    }
}

static void test_sampled_verify_extract_sparse_dry_parity() {
    struct SampledVerifyMetalParams {
        uint32_t M;
        uint32_t vocab_local;
        uint32_t vocab_offset;
        uint32_t vocab_full;
        float softcap;
        uint32_t row_base;
        uint32_t has_dry;
        uint32_t pad1;
        float inv_temps[64];
        float top_ps[64];
        int32_t top_ks[64];
        int32_t bias_toks[64];
        float bias_vals[64];
    };

    auto p_sv = g_ctx.pso("sampled_verify_extract_kernel");
    const int T = 4;
    const int num_draft = T - 1;
    const int V = 16384;
    const float softcap = 30.0f;

    ink::DryRepetitionTracker tr;
    tr.multiplier = 4.5f;
    tr.base = 1.75f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;
    std::vector<int32_t> hist = {10, 20, 9000, 40, 10, 20, 9000, 40, 10, 20};
    for (int32_t tok : hist) tr.on_token(tok);

    int32_t drafts[3] = {9000, 40, 10};
    std::vector<int32_t> h_dry_off(T + 1, 0);
    std::vector<ink::SparseDryEntry> h_dry_ent;
    EXPECT_TRUE(ink::pack_sparse_dry_block(&tr, drafts, num_draft, 0, h_dry_off.data(), h_dry_ent));
    EXPECT_TRUE(!h_dry_ent.empty());

    std::vector<float> h_logits((size_t)T * (size_t)V, -5.0f);
    for (int m = 0; m < T; ++m) {
        float* row = h_logits.data() + (size_t)m * (size_t)V;
        for (int i = 0; i < V; ++i) {
            row[i] = -6.0f + 0.25f * std::sin(0.017f * (float)(i + m * 31));
        }
        row[9000] = 28.0f;
        row[40] = 26.0f;
        row[10] = 25.0f;
        row[777] = 24.5f;
        row[12000] = 24.0f;
    }

    auto b_logits = g_ctx.buf(h_logits.size() * sizeof(float), h_logits.data());
    auto b_sums = g_ctx.buf(16 * sizeof(ink::SampledRowSummary));
    auto b_cands = g_ctx.buf(16 * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand));
    auto b_dry_ent = g_ctx.buf(h_dry_ent.size() * sizeof(ink::SparseDryEntry), h_dry_ent.data());
    auto b_dry_off = g_ctx.buf(h_dry_off.size() * sizeof(int32_t), h_dry_off.data());

    const float test_temps[2] = {0.0f, 0.8f};
    for (float temp : test_temps) {
        const float top_p = 0.95f;
        ink::SampledVerifyExtractArgs args{};
        ink::fill_verify_row_args(args, 0, num_draft, drafts, temp, top_p, nullptr);

        SampledVerifyMetalParams svp{};
        svp.M = (uint32_t)T;
        svp.vocab_local = (uint32_t)V;
        svp.vocab_offset = 0u;
        svp.vocab_full = (uint32_t)V;
        svp.softcap = softcap;
        svp.row_base = 0u;
        svp.has_dry = 1u;
        memcpy(svp.inv_temps, args.inv_temps, sizeof(svp.inv_temps));
        memcpy(svp.top_ps, args.top_ps, sizeof(svp.top_ps));
        memcpy(svp.top_ks, args.top_ks, sizeof(svp.top_ks));
        memcpy(svp.bias_toks, args.bias_toks, sizeof(svp.bias_toks));
        memcpy(svp.bias_vals, args.bias_vals, sizeof(svp.bias_vals));

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_sv];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_sums offset:0 atIndex:1];
        [enc setBuffer:b_cands offset:0 atIndex:2];
        [enc setBytes:&svp length:sizeof(svp) atIndex:3];
        [enc setBuffer:b_dry_ent offset:0 atIndex:4];
        [enc setBuffer:b_dry_off offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const auto* h_sums = (const ink::SampledRowSummary*)b_sums.contents;
        const auto* h_cands = (const ink::SampledCand*)b_cands.contents;
        for (int m = 0; m < T; ++m) {
            std::vector<std::pair<int32_t, float>> dry_pens;
            tr.compute_penalties(drafts, m, dry_pens, true);
            auto cpu_dist = ink::build_filtered_distribution(
                h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap, -1, 0.0f, 0, 0.0f, &dry_pens);
            const ink::SampledCand* rc[1] = {h_cands + (size_t)m * ink::kSampledVerifyMaxCand};
            std::vector<std::pair<double, int32_t>> gpu_dist;
            EXPECT_TRUE(ink::build_filtered_distribution_from_shards(&h_sums[m], rc, 1, V, temp, top_p, gpu_dist));
            EXPECT_TRUE((int)gpu_dist.size() == (int)cpu_dist.size());
            for (size_t k = 0; k < cpu_dist.size(); ++k) {
                EXPECT_TRUE(gpu_dist[k].second == cpu_dist[k].second);
                EXPECT_TRUE(std::fabs(gpu_dist[k].first - cpu_dist[k].first) < 1e-4);
            }
        }
    }
}

static void test_metal_cold_moe_q3_tiered_parity() {
    id<MTLComputePipelineState> p_w13 = g_ctx.pso("moe_q3_w13_kernel");
    id<MTLComputePipelineState> p_w2 = g_ctx.pso("moe_q3_w2_kernel");
    id<MTLComputePipelineState> p_grp = g_ctx.pso("moe_group_tokens_kernel");
    id<MTLComputePipelineState> p_w13_d = g_ctx.pso("moe_q3_w13_dedup_kernel");
    id<MTLComputePipelineState> p_w2_d = g_ctx.pso("moe_q3_w2_dedup_kernel");
    id<MTLComputePipelineState> p_red = g_ctx.pso("moe_reduce_k_vec4_kernel");
    EXPECT_TRUE(p_w13 && p_w2 && p_grp && p_w13_d && p_w2_d && p_red);

    const uint32_t E = 12, K = 2, D = 128, inter = 64, S = 4;
    const size_t pe_w13_lo = (size_t)(2 * inter) * (D / 4);
    const size_t pe_w13_hi = (size_t)(2 * inter) * (D / 8);
    const size_t pe_w13_sc = (size_t)(2 * inter) * (D / 64) * 2;
    const size_t pe_w2_lo = (size_t)D * (inter / 4);
    const size_t pe_w2_hi = (size_t)D * (inter / 8);
    const size_t pe_w2_sc = (size_t)D * (inter / 64) * 2;

    id<MTLBuffer> b_w13_lo = g_ctx.buf(E * pe_w13_lo);
    id<MTLBuffer> b_w13_hi = g_ctx.buf(E * pe_w13_hi);
    id<MTLBuffer> b_w13_sc = g_ctx.buf(E * pe_w13_sc);
    id<MTLBuffer> b_w13_mn = g_ctx.buf(E * pe_w13_sc);
    id<MTLBuffer> b_w2_lo = g_ctx.buf(E * pe_w2_lo);
    id<MTLBuffer> b_w2_hi = g_ctx.buf(E * pe_w2_hi);
    id<MTLBuffer> b_w2_sc = g_ctx.buf(E * pe_w2_sc);
    id<MTLBuffer> b_w2_mn = g_ctx.buf(E * pe_w2_sc);

    uint32_t seed = 0x13579BDFu;
    auto next_u32 = [&]() -> uint32_t {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    auto fill_bytes = [&](id<MTLBuffer> buf) {
        uint8_t* p = (uint8_t*)buf.contents;
        for (size_t i = 0; i < buf.length; ++i) p[i] = (uint8_t)(next_u32() >> 24);
    };
    auto fill_half = [&](id<MTLBuffer> buf, float lo, float hi) {
        __fp16* p = (__fp16*)buf.contents;
        size_t n = buf.length / 2;
        for (size_t i = 0; i < n; ++i) {
            float u = (float)(next_u32() & 0xFFFFu) / 65535.0f;
            p[i] = (__fp16)(lo + (hi - lo) * u);
        }
    };
    fill_bytes(b_w13_lo); fill_bytes(b_w13_hi);
    fill_half(b_w13_sc, 0.01f, 0.08f); fill_half(b_w13_mn, -0.2f, 0.05f);
    fill_bytes(b_w2_lo); fill_bytes(b_w2_hi);
    fill_half(b_w2_sc, 0.01f, 0.08f); fill_half(b_w2_mn, -0.2f, 0.05f);

    id<MTLBuffer> p_w13_lo = g_ctx.buf(S * pe_w13_lo);
    id<MTLBuffer> p_w13_hi = g_ctx.buf(S * pe_w13_hi);
    id<MTLBuffer> p_w13_sc = g_ctx.buf(S * pe_w13_sc);
    id<MTLBuffer> p_w13_mn = g_ctx.buf(S * pe_w13_sc);
    id<MTLBuffer> p_w2_lo = g_ctx.buf(S * pe_w2_lo);
    id<MTLBuffer> p_w2_hi = g_ctx.buf(S * pe_w2_hi);
    id<MTLBuffer> p_w2_sc = g_ctx.buf(S * pe_w2_sc);
    id<MTLBuffer> p_w2_mn = g_ctx.buf(S * pe_w2_sc);

    auto load_slot = [&](int exp_id, int slot_id) {
        auto cp = [&](id<MTLBuffer> src, id<MTLBuffer> dst, size_t pe) {
            memcpy((uint8_t*)dst.contents + (size_t)slot_id * pe,
                   (const uint8_t*)src.contents + (size_t)exp_id * pe, pe);
        };
        cp(b_w13_lo, p_w13_lo, pe_w13_lo);
        cp(b_w13_hi, p_w13_hi, pe_w13_hi);
        cp(b_w13_sc, p_w13_sc, pe_w13_sc);
        cp(b_w13_mn, p_w13_mn, pe_w13_sc);
        cp(b_w2_lo, p_w2_lo, pe_w2_lo);
        cp(b_w2_hi, p_w2_hi, pe_w2_hi);
        cp(b_w2_sc, p_w2_sc, pe_w2_sc);
        cp(b_w2_mn, p_w2_mn, pe_w2_sc);
    };

    ink::MetalColdExpertLru lru;
    lru.init((int)S);

    for (uint32_t T : {1u, 4u}) {
        id<MTLBuffer> b_x = g_ctx.buf(T * D * 2);
        uint16_t* hx = (uint16_t*)b_x.contents;
        for (uint32_t i = 0; i < T * D; ++i) {
            float v = ((float)(int)(next_u32() % 2001) - 1000.0f) * 0.001f;
            hx[i] = f32_to_bf16(v);
        }
        id<MTLBuffer> b_ids = g_ctx.buf(T * K * 4);
        id<MTLBuffer> b_wts = g_ctx.buf(T * K * 4);
        int32_t* h_ids = (int32_t*)b_ids.contents;
        float* h_wts = (float*)b_wts.contents;
        int32_t fixed_ids[8] = {11, 2, 7, 0, 5, 9, 2, 3};
        for (uint32_t tk = 0; tk < T * K; ++tk) {
            h_ids[tk] = fixed_ids[tk % 8];
            h_wts[tk] = 0.35f + 0.1f * (float)(tk % 3);
        }

        struct MoeP { uint32_t T, D, inter, K; float gcap, ucap; };
        struct GrpP { uint32_t total_tk, E; };
        MoeP mp{T, D, inter, K, 4.0f, 25.0f};
        id<MTLBuffer> b_act_ref = g_ctx.buf(T * K * inter * 4);
        id<MTLBuffer> b_w2_ref = g_ctx.buf(T * K * D * 2);
        id<MTLBuffer> b_out_ref = g_ctx.buf(T * D * 2);
        id<MTLBuffer> b_offs_ref = g_ctx.buf((E + 1) * 4);
        id<MTLBuffer> b_sort_ref = g_ctx.buf(T * K * 4);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (T == 1u) {
            [enc setComputePipelineState:p_w13];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wts offset:0 atIndex:2];
            [enc setBuffer:b_w13_lo offset:0 atIndex:3];
            [enc setBuffer:b_w13_hi offset:0 atIndex:4];
            [enc setBuffer:b_w13_sc offset:0 atIndex:5];
            [enc setBuffer:b_w13_mn offset:0 atIndex:6];
            [enc setBuffer:b_act_ref offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2];
            [enc setBuffer:b_act_ref offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_w2_lo offset:0 atIndex:2];
            [enc setBuffer:b_w2_hi offset:0 atIndex:3];
            [enc setBuffer:b_w2_sc offset:0 atIndex:4];
            [enc setBuffer:b_w2_mn offset:0 atIndex:5];
            [enc setBuffer:b_out_ref offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            GrpP gp{T * K, E};
            [enc setComputePipelineState:p_grp];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_offs_ref offset:0 atIndex:1];
            [enc setBuffer:b_sort_ref offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w13_d];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_wts offset:0 atIndex:1];
            [enc setBuffer:b_offs_ref offset:0 atIndex:2];
            [enc setBuffer:b_sort_ref offset:0 atIndex:3];
            [enc setBuffer:b_w13_lo offset:0 atIndex:4];
            [enc setBuffer:b_w13_hi offset:0 atIndex:5];
            [enc setBuffer:b_w13_sc offset:0 atIndex:6];
            [enc setBuffer:b_w13_mn offset:0 atIndex:7];
            [enc setBuffer:b_act_ref offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2_d];
            [enc setBuffer:b_act_ref offset:0 atIndex:0];
            [enc setBuffer:b_offs_ref offset:0 atIndex:1];
            [enc setBuffer:b_sort_ref offset:0 atIndex:2];
            [enc setBuffer:b_w2_lo offset:0 atIndex:3];
            [enc setBuffer:b_w2_hi offset:0 atIndex:4];
            [enc setBuffer:b_w2_sc offset:0 atIndex:5];
            [enc setBuffer:b_w2_mn offset:0 atIndex:6];
            [enc setBuffer:b_w2_ref offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_w2_ref offset:0 atIndex:0];
            [enc setBuffer:b_out_ref offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        id<MTLBuffer> b_act_cold = g_ctx.buf(T * K * inter * 4);
        id<MTLBuffer> b_w2_cold = g_ctx.buf(T * K * D * 2);
        id<MTLBuffer> b_out_cold = g_ctx.buf(T * D * 2);
        id<MTLBuffer> b_cids = g_ctx.buf(T * K * 4);
        id<MTLBuffer> b_coffs = g_ctx.buf((S + 1) * 4);
        id<MTLBuffer> b_csort = g_ctx.buf(T * K * 4);

        std::vector<int32_t> uniq;
        std::vector<uint8_t> seen(E, 0);
        for (uint32_t tk = 0; tk < T * K; ++tk) {
            int32_t e = h_ids[tk];
            if (!seen[(size_t)e]) { seen[(size_t)e] = 1; uniq.push_back(e); }
        }
        std::vector<int> w_slots;
        std::vector<std::pair<int, int>> misses;
        std::vector<int> e2s(E, -1);

        for (size_t w = 0; w < uniq.size(); w += S) {
            int cnt = (int)std::min<size_t>(S, uniq.size() - w);
            lru.prepare_batch(0, uniq.data() + w, cnt, w_slots, misses);
            for (const auto& m : misses) load_slot(m.first, m.second);
            std::fill(e2s.begin(), e2s.end(), -1);
            int max_s = 0;
            for (int i = 0; i < cnt; ++i) {
                e2s[(size_t)uniq[w + (size_t)i]] = w_slots[(size_t)i];
                if (w_slots[(size_t)i] > max_s) max_s = w_slots[(size_t)i];
            }

            id<MTLCommandBuffer> ccb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [ccb computeCommandEncoder];
            if (T == 1u) {
                int32_t* d_ids = (int32_t*)b_cids.contents;
                for (uint32_t tk = 0; tk < T * K; ++tk) d_ids[tk] = e2s[(size_t)h_ids[tk]];
                [cenc setComputePipelineState:p_w13];
                [cenc setBuffer:b_x offset:0 atIndex:0];
                [cenc setBuffer:b_cids offset:0 atIndex:1];
                [cenc setBuffer:b_wts offset:0 atIndex:2];
                [cenc setBuffer:p_w13_lo offset:0 atIndex:3];
                [cenc setBuffer:p_w13_hi offset:0 atIndex:4];
                [cenc setBuffer:p_w13_sc offset:0 atIndex:5];
                [cenc setBuffer:p_w13_mn offset:0 atIndex:6];
                [cenc setBuffer:b_act_cold offset:0 atIndex:7];
                [cenc setBytes:&mp length:sizeof(mp) atIndex:8];
                [cenc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, T * K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [cenc setComputePipelineState:p_w2];
                [cenc setBuffer:b_act_cold offset:0 atIndex:0];
                [cenc setBuffer:b_cids offset:0 atIndex:1];
                [cenc setBuffer:p_w2_lo offset:0 atIndex:2];
                [cenc setBuffer:p_w2_hi offset:0 atIndex:3];
                [cenc setBuffer:p_w2_sc offset:0 atIndex:4];
                [cenc setBuffer:p_w2_mn offset:0 atIndex:5];
                [cenc setBuffer:b_out_cold offset:0 atIndex:6];
                [cenc setBytes:&mp length:sizeof(mp) atIndex:7];
                [cenc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t n_grid = (uint32_t)(max_s + 1);
                uint32_t* ho = (uint32_t*)b_coffs.contents;
                uint32_t* hs = (uint32_t*)b_csort.contents;
                std::vector<uint32_t> cnts(n_grid, 0u);
                for (uint32_t tk = 0; tk < T * K; ++tk) {
                    int s = e2s[(size_t)h_ids[tk]];
                    if (s >= 0) cnts[(size_t)s] += 1u;
                }
                uint32_t acc = 0u;
                for (uint32_t s = 0u; s < n_grid; ++s) { ho[s] = acc; acc += cnts[s]; cnts[s] = ho[s]; }
                ho[n_grid] = acc;
                for (uint32_t tk = 0; tk < T * K; ++tk) {
                    int s = e2s[(size_t)h_ids[tk]];
                    if (s >= 0) hs[cnts[(size_t)s]++] = tk;
                }

                [cenc setComputePipelineState:p_w13_d];
                [cenc setBuffer:b_x offset:0 atIndex:0];
                [cenc setBuffer:b_wts offset:0 atIndex:1];
                [cenc setBuffer:b_coffs offset:0 atIndex:2];
                [cenc setBuffer:b_csort offset:0 atIndex:3];
                [cenc setBuffer:p_w13_lo offset:0 atIndex:4];
                [cenc setBuffer:p_w13_hi offset:0 atIndex:5];
                [cenc setBuffer:p_w13_sc offset:0 atIndex:6];
                [cenc setBuffer:p_w13_mn offset:0 atIndex:7];
                [cenc setBuffer:b_act_cold offset:0 atIndex:8];
                [cenc setBytes:&mp length:sizeof(mp) atIndex:9];
                [cenc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, n_grid, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [cenc setComputePipelineState:p_w2_d];
                [cenc setBuffer:b_act_cold offset:0 atIndex:0];
                [cenc setBuffer:b_coffs offset:0 atIndex:1];
                [cenc setBuffer:b_csort offset:0 atIndex:2];
                [cenc setBuffer:p_w2_lo offset:0 atIndex:3];
                [cenc setBuffer:p_w2_hi offset:0 atIndex:4];
                [cenc setBuffer:p_w2_sc offset:0 atIndex:5];
                [cenc setBuffer:p_w2_mn offset:0 atIndex:6];
                [cenc setBuffer:b_w2_cold offset:0 atIndex:7];
                [cenc setBytes:&mp length:sizeof(mp) atIndex:8];
                [cenc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, n_grid, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [cenc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(ccb));
        }

        if (T >= 2u) {
            id<MTLCommandBuffer> rcb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
            [renc setComputePipelineState:p_red];
            [renc setBuffer:b_w2_cold offset:0 atIndex:0];
            [renc setBuffer:b_out_cold offset:0 atIndex:1];
            [renc setBytes:&mp length:sizeof(mp) atIndex:2];
            [renc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            [renc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(rcb));
        }

        const uint16_t* ref_u16 = (const uint16_t*)b_out_ref.contents;
        const uint16_t* cold_u16 = (const uint16_t*)b_out_cold.contents;
        for (uint32_t i = 0; i < T * D; ++i) {
            EXPECT_TRUE(ref_u16[i] == cold_u16[i]);
        }
    }
}

static void test_moe_q3_grouped_parity() {
    id<MTLComputePipelineState> p_grp = g_ctx.pso("moe_group_tokens_kernel");
    id<MTLComputePipelineState> p_w13_dedup = g_ctx.pso("moe_q3_w13_dedup_kernel");
    id<MTLComputePipelineState> p_w2_dedup = g_ctx.pso("moe_q3_w2_dedup_kernel");
    id<MTLComputePipelineState> p_w13_grp = g_ctx.pso("moe_q3_w13_grouped_kernel");
    id<MTLComputePipelineState> p_w2_grp = g_ctx.pso("moe_q3_w2_grouped_kernel");
    id<MTLComputePipelineState> p_red = g_ctx.pso("moe_reduce_k_vec4_kernel");
    EXPECT_TRUE(p_grp && p_w13_dedup && p_w2_dedup && p_w13_grp && p_w2_grp && p_red);

    const uint32_t T = 64, D = 128, inter = 64, E = 4, K = 2;
    const uint32_t total_tk = T * K;
    const size_t pe_w13_lo = (size_t)(2 * inter) * (D / 4);
    const size_t pe_w13_hi = (size_t)(2 * inter) * (D / 8);
    const size_t pe_w13_sc = (size_t)(2 * inter) * (D / 64) * sizeof(uint16_t);
    const size_t pe_w2_lo = (size_t)D * (inter / 4);
    const size_t pe_w2_hi = (size_t)D * (inter / 8);
    const size_t pe_w2_sc = (size_t)D * (inter / 64) * sizeof(uint16_t);

    id<MTLBuffer> b_x = g_ctx.buf(T * D * 2);
    id<MTLBuffer> b_topk_ids = g_ctx.buf(total_tk * 4);
    id<MTLBuffer> b_topk_wts = g_ctx.buf(total_tk * 4);
    id<MTLBuffer> b_offsets = g_ctx.buf((E + 1) * 4);
    id<MTLBuffer> b_sorted = g_ctx.buf(total_tk * 4);
    id<MTLBuffer> b_w13_lo = g_ctx.buf(2 * E * pe_w13_lo);
    id<MTLBuffer> b_w13_hi = g_ctx.buf(2 * E * pe_w13_hi);
    id<MTLBuffer> b_w13_sc = g_ctx.buf(2 * E * pe_w13_sc);
    id<MTLBuffer> b_w13_mn = g_ctx.buf(2 * E * pe_w13_sc);
    id<MTLBuffer> b_w2_lo = g_ctx.buf(2 * E * pe_w2_lo);
    id<MTLBuffer> b_w2_hi = g_ctx.buf(2 * E * pe_w2_hi);
    id<MTLBuffer> b_w2_sc = g_ctx.buf(2 * E * pe_w2_sc);
    id<MTLBuffer> b_w2_mn = g_ctx.buf(2 * E * pe_w2_sc);
    id<MTLBuffer> b_act_ref = g_ctx.buf(total_tk * inter * 4);
    id<MTLBuffer> b_w2_ref = g_ctx.buf(total_tk * D * 2);
    id<MTLBuffer> b_out_ref = g_ctx.buf(T * D * 2);
    id<MTLBuffer> b_act_grp = g_ctx.buf(total_tk * inter * 4);
    id<MTLBuffer> b_w2_grp = g_ctx.buf(total_tk * D * 2);
    id<MTLBuffer> b_out_grp = g_ctx.buf(T * D * 2);

    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    uint16_t* x_bf = (uint16_t*)b_x.contents;
    for (uint32_t i = 0; i < T * D; ++i) x_bf[i] = f32_to_bf16(dist(rng));
    int32_t* ids = (int32_t*)b_topk_ids.contents;
    float* wts = (float*)b_topk_wts.contents;
    for (uint32_t t = 0; t < T; ++t) {
        ids[t * K + 0] = (int32_t)(t % E);
        ids[t * K + 1] = (int32_t)((t + 1) % E);
        wts[t * K + 0] = 0.6f;
        wts[t * K + 1] = 0.4f;
    }

    auto fill_bytes = [&](id<MTLBuffer> buf, size_t nbytes) {
        uint8_t* p = (uint8_t*)buf.contents;
        for (size_t i = 0; i < nbytes; ++i) p[i] = (uint8_t)(rng() & 0xFFu);
    };
    auto fill_f16 = [&](id<MTLBuffer> buf, size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        __fp16* p = (__fp16*)buf.contents;
        for (size_t i = 0; i < n; ++i) p[i] = (__fp16)d(rng);
    };
    fill_bytes(b_w13_lo, E * pe_w13_lo);
    fill_bytes(b_w13_hi, E * pe_w13_hi);
    fill_f16(b_w13_sc, (E * pe_w13_sc) / 2, 0.01f, 0.05f);
    fill_f16(b_w13_mn, (E * pe_w13_sc) / 2, -0.15f, -0.02f);
    fill_bytes(b_w2_lo, E * pe_w2_lo);
    fill_bytes(b_w2_hi, E * pe_w2_hi);
    fill_f16(b_w2_sc, (E * pe_w2_sc) / 2, 0.01f, 0.05f);
    fill_f16(b_w2_mn, (E * pe_w2_sc) / 2, -0.15f, -0.02f);

    memcpy((uint8_t*)b_w13_lo.contents + E * pe_w13_lo, b_w13_lo.contents, E * pe_w13_lo);
    memcpy((uint8_t*)b_w13_hi.contents + E * pe_w13_hi, b_w13_hi.contents, E * pe_w13_hi);
    memcpy((uint8_t*)b_w13_sc.contents + E * pe_w13_sc, b_w13_sc.contents, E * pe_w13_sc);
    memcpy((uint8_t*)b_w13_mn.contents + E * pe_w13_sc, b_w13_mn.contents, E * pe_w13_sc);
    memcpy((uint8_t*)b_w2_lo.contents + E * pe_w2_lo, b_w2_lo.contents, E * pe_w2_lo);
    memcpy((uint8_t*)b_w2_hi.contents + E * pe_w2_hi, b_w2_hi.contents, E * pe_w2_hi);
    memcpy((uint8_t*)b_w2_sc.contents + E * pe_w2_sc, b_w2_sc.contents, E * pe_w2_sc);
    memcpy((uint8_t*)b_w2_mn.contents + E * pe_w2_sc, b_w2_mn.contents, E * pe_w2_sc);

    struct MoeGroupParams { uint32_t total_tk; uint32_t E; };
    struct MoeParams { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gate_cap; float up_cap; };
    MoeGroupParams gp{total_tk, E};
    MoeParams mp{T, D, inter, K, 4.0f, 25.0f};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p_grp];
    [enc setBuffer:b_topk_ids offset:0 atIndex:0];
    [enc setBuffer:b_offsets offset:0 atIndex:1];
    [enc setBuffer:b_sorted offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_w13_dedup];
    [enc setBuffer:b_x offset:0 atIndex:0];
    [enc setBuffer:b_topk_wts offset:0 atIndex:1];
    [enc setBuffer:b_offsets offset:0 atIndex:2];
    [enc setBuffer:b_sorted offset:0 atIndex:3];
    [enc setBuffer:b_w13_lo offset:0 atIndex:4];
    [enc setBuffer:b_w13_hi offset:0 atIndex:5];
    [enc setBuffer:b_w13_sc offset:0 atIndex:6];
    [enc setBuffer:b_w13_mn offset:0 atIndex:7];
    [enc setBuffer:b_act_ref offset:0 atIndex:8];
    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_w2_dedup];
    [enc setBuffer:b_act_ref offset:0 atIndex:0];
    [enc setBuffer:b_offsets offset:0 atIndex:1];
    [enc setBuffer:b_sorted offset:0 atIndex:2];
    [enc setBuffer:b_w2_lo offset:0 atIndex:3];
    [enc setBuffer:b_w2_hi offset:0 atIndex:4];
    [enc setBuffer:b_w2_sc offset:0 atIndex:5];
    [enc setBuffer:b_w2_mn offset:0 atIndex:6];
    [enc setBuffer:b_w2_ref offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:b_w2_ref offset:0 atIndex:0];
    [enc setBuffer:b_out_ref offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

    [enc setComputePipelineState:p_w13_grp];
    [enc setBuffer:b_x offset:0 atIndex:0];
    [enc setBuffer:b_topk_wts offset:0 atIndex:1];
    [enc setBuffer:b_offsets offset:0 atIndex:2];
    [enc setBuffer:b_sorted offset:0 atIndex:3];
    [enc setBuffer:b_w13_lo offset:E * pe_w13_lo atIndex:4];
    [enc setBuffer:b_w13_hi offset:E * pe_w13_hi atIndex:5];
    [enc setBuffer:b_w13_sc offset:E * pe_w13_sc atIndex:6];
    [enc setBuffer:b_w13_mn offset:E * pe_w13_sc atIndex:7];
    [enc setBuffer:b_act_grp offset:0 atIndex:8];
    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((inter + 31u) / 32u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_w2_grp];
    [enc setBuffer:b_act_grp offset:0 atIndex:0];
    [enc setBuffer:b_offsets offset:0 atIndex:1];
    [enc setBuffer:b_sorted offset:0 atIndex:2];
    [enc setBuffer:b_w2_lo offset:E * pe_w2_lo atIndex:3];
    [enc setBuffer:b_w2_hi offset:E * pe_w2_hi atIndex:4];
    [enc setBuffer:b_w2_sc offset:E * pe_w2_sc atIndex:5];
    [enc setBuffer:b_w2_mn offset:E * pe_w2_sc atIndex:6];
    [enc setBuffer:b_w2_grp offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_red];
    [enc setBuffer:b_w2_grp offset:0 atIndex:0];
    [enc setBuffer:b_out_grp offset:0 atIndex:1];
    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(D / 4u, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* ref_u16 = (const uint16_t*)b_out_ref.contents;
    const uint16_t* grp_u16 = (const uint16_t*)b_out_grp.contents;
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < T * D; ++i) {
        float diff = std::fabs(bf16_to_f32(ref_u16[i]) - bf16_to_f32(grp_u16[i]));
        if (diff > max_diff) max_diff = diff;
    }
    EXPECT_TRUE(max_diff < 5e-2f);
}

static void test_shared_tile_verify_attention_parity() {
    auto p_fp8_ref = g_ctx.pso("attention_fp8_splitk_kernel");
    auto p_fp8_sh = g_ctx.pso("attention_fp8_verify_shared_splitk_kernel");
    auto p_loc_ref = g_ctx.pso("attention_kernel");
    auto p_loc_sh = g_ctx.pso("attention_local_verify_shared_splitk_kernel");
    auto p_red = g_ctx.pso("attention_fp8_reduce_kernel");
    EXPECT_TRUE(p_fp8_ref != nil && p_fp8_sh != nil && p_loc_ref != nil && p_loc_sh != nil && p_red != nil);
    if (!p_fp8_ref || !p_fp8_sh || !p_loc_ref || !p_loc_sh || !p_red) return;

    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };
    struct AttnSplitKParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent, num_splits;
    };

    const uint32_t n_heads = 24, n_kv_heads = 8, head_dim = 128, rel_extent = 128;
    const uint32_t start_pos = 540, max_T = 8, total_pos = start_pos + max_T;
    const uint32_t n_blocks = (total_pos + 63u) / 64u;
    const uint32_t num_splits = 8;

    std::mt19937 rng(7741);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_int_distribution<int> byte_dist(0, 120);

    std::vector<uint16_t> h_Q((size_t)max_T * n_heads * head_dim);
    std::vector<uint16_t> h_rel((size_t)max_T * n_heads * rel_extent);
    std::vector<uint16_t> h_gate((size_t)max_T * n_heads * head_dim);
    std::vector<uint16_t> h_sinks((size_t)max_T * n_heads);
    for (auto& v : h_Q) v = f32_to_bf16(dist(rng));
    for (auto& v : h_rel) v = f32_to_bf16(dist(rng) * 0.25f);
    for (auto& v : h_gate) v = f32_to_bf16(dist(rng));
    for (auto& v : h_sinks) v = f32_to_bf16(dist(rng) * 0.5f);

    std::vector<int32_t> h_bt(n_blocks);
    for (uint32_t b = 0; b < n_blocks; ++b) h_bt[b] = (int32_t)(n_blocks - 1u - b);

    const size_t n_slots_fp8 = (size_t)n_blocks * 64u * n_kv_heads;
    std::vector<uint8_t> h_k_fp8(n_slots_fp8 * head_dim);
    std::vector<uint8_t> h_v_fp8(n_slots_fp8 * head_dim);
    std::vector<float> h_ks(n_slots_fp8);
    std::vector<float> h_vs(n_slots_fp8);
    for (size_t i = 0; i < h_k_fp8.size(); ++i) {
        h_k_fp8[i] = (uint8_t)(byte_dist(rng) | ((rng() & 1u) ? 0x80u : 0x00u));
        h_v_fp8[i] = (uint8_t)(byte_dist(rng) | ((rng() & 1u) ? 0x80u : 0x00u));
    }
    for (size_t i = 0; i < n_slots_fp8; ++i) {
        h_ks[i] = 0.02f + 0.01f * (float)(i % 7u);
        h_vs[i] = 0.03f + 0.01f * (float)(i % 5u);
    }

    auto b_Q = g_ctx.buf(h_Q.size() * sizeof(uint16_t), h_Q.data());
    auto b_rel = g_ctx.buf(h_rel.size() * sizeof(uint16_t), h_rel.data());
    auto b_gate = g_ctx.buf(h_gate.size() * sizeof(uint16_t), h_gate.data());
    auto b_sinks = g_ctx.buf(h_sinks.size() * sizeof(uint16_t), h_sinks.data());
    auto b_bt = g_ctx.buf(h_bt.size() * sizeof(int32_t), h_bt.data());
    auto b_k_fp8 = g_ctx.buf(h_k_fp8.size(), h_k_fp8.data());
    auto b_v_fp8 = g_ctx.buf(h_v_fp8.size(), h_v_fp8.data());
    auto b_ks = g_ctx.buf(h_ks.size() * sizeof(float), h_ks.data());
    auto b_vs = g_ctx.buf(h_vs.size() * sizeof(float), h_vs.data());
    auto b_ml = g_ctx.buf((size_t)max_T * n_heads * num_splits * 2 * sizeof(float));
    auto b_acc = g_ctx.buf((size_t)max_T * n_heads * num_splits * head_dim * sizeof(float));
    auto b_out_ref = g_ctx.buf((size_t)max_T * n_heads * head_dim * sizeof(uint16_t));
    auto b_out_sh = g_ctx.buf((size_t)max_T * n_heads * head_dim * sizeof(uint16_t));

    for (uint32_t T : {1u, 5u, 8u}) {
        AttnSplitKParams skp{start_pos, T, total_pos, 0u, 0u, n_heads, n_kv_heads, head_dim, rel_extent, num_splits};
        id<MTLCommandBuffer> cb1 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
        [e1 setComputePipelineState:p_fp8_ref];
        [e1 setBuffer:b_Q offset:0 atIndex:0];
        [e1 setBuffer:b_k_fp8 offset:0 atIndex:1];
        [e1 setBuffer:b_v_fp8 offset:0 atIndex:2];
        [e1 setBuffer:b_ks offset:0 atIndex:3];
        [e1 setBuffer:b_vs offset:0 atIndex:4];
        [e1 setBuffer:b_rel offset:0 atIndex:5];
        [e1 setBuffer:b_ml offset:0 atIndex:6];
        [e1 setBuffer:b_acc offset:0 atIndex:7];
        [e1 setBytes:&skp length:sizeof(skp) atIndex:8];
        [e1 setBuffer:b_bt offset:0 atIndex:9];
        [e1 dispatchThreadgroups:MTLSizeMake(n_heads, T, num_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e1 setComputePipelineState:p_red];
        [e1 setBuffer:b_ml offset:0 atIndex:0];
        [e1 setBuffer:b_acc offset:0 atIndex:1];
        [e1 setBuffer:b_gate offset:0 atIndex:2];
        [e1 setBuffer:b_sinks offset:0 atIndex:3];
        [e1 setBuffer:b_out_ref offset:0 atIndex:4];
        [e1 setBytes:&skp length:sizeof(skp) atIndex:5];
        [e1 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e1 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb1));

        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        [e2 setComputePipelineState:p_fp8_sh];
        [e2 setBuffer:b_Q offset:0 atIndex:0];
        [e2 setBuffer:b_k_fp8 offset:0 atIndex:1];
        [e2 setBuffer:b_v_fp8 offset:0 atIndex:2];
        [e2 setBuffer:b_ks offset:0 atIndex:3];
        [e2 setBuffer:b_vs offset:0 atIndex:4];
        [e2 setBuffer:b_rel offset:0 atIndex:5];
        [e2 setBuffer:b_ml offset:0 atIndex:6];
        [e2 setBuffer:b_acc offset:0 atIndex:7];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:8];
        [e2 setBuffer:b_bt offset:0 atIndex:9];
        [e2 dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e2 setComputePipelineState:p_red];
        [e2 setBuffer:b_ml offset:0 atIndex:0];
        [e2 setBuffer:b_acc offset:0 atIndex:1];
        [e2 setBuffer:b_gate offset:0 atIndex:2];
        [e2 setBuffer:b_sinks offset:0 atIndex:3];
        [e2 setBuffer:b_out_sh offset:0 atIndex:4];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:5];
        [e2 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* r_u16 = (const uint16_t*)b_out_ref.contents;
        const uint16_t* s_u16 = (const uint16_t*)b_out_sh.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)T * n_heads * head_dim; ++i) {
            float d = std::fabs(bf16_to_f32(r_u16[i]) - bf16_to_f32(s_u16[i]));
            if (d > max_diff) max_diff = d;
        }
        EXPECT_TRUE(max_diff < 2e-2f);
    }

    const uint32_t win = 64, cap = 64, loc_start = 85, loc_splits = 4;
    std::vector<uint16_t> h_k_loc((size_t)cap * n_kv_heads * head_dim);
    std::vector<uint16_t> h_v_loc((size_t)cap * n_kv_heads * head_dim);
    for (auto& v : h_k_loc) v = f32_to_bf16(dist(rng));
    for (auto& v : h_v_loc) v = f32_to_bf16(dist(rng));
    auto b_k_loc = g_ctx.buf(h_k_loc.size() * sizeof(uint16_t), h_k_loc.data());
    auto b_v_loc = g_ctx.buf(h_v_loc.size() * sizeof(uint16_t), h_v_loc.data());

    for (uint32_t T : {2u, 7u, 8u}) {
        AttnParams ap{loc_start, T, cap, 1u, win, n_heads, n_kv_heads, head_dim, rel_extent};
        AttnSplitKParams skp{loc_start, T, cap, 1u, win, n_heads, n_kv_heads, head_dim, rel_extent, loc_splits};

        id<MTLCommandBuffer> cb1 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
        [e1 setComputePipelineState:p_loc_ref];
        [e1 setBuffer:b_Q offset:0 atIndex:0];
        [e1 setBuffer:b_k_loc offset:0 atIndex:1];
        [e1 setBuffer:b_v_loc offset:0 atIndex:2];
        [e1 setBuffer:b_rel offset:0 atIndex:3];
        [e1 setBuffer:b_gate offset:0 atIndex:4];
        [e1 setBuffer:b_sinks offset:0 atIndex:5];
        [e1 setBuffer:b_out_ref offset:0 atIndex:6];
        [e1 setBytes:&ap length:sizeof(ap) atIndex:7];
        [e1 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e1 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb1));

        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        [e2 setComputePipelineState:p_loc_sh];
        [e2 setBuffer:b_Q offset:0 atIndex:0];
        [e2 setBuffer:b_k_loc offset:0 atIndex:1];
        [e2 setBuffer:b_v_loc offset:0 atIndex:2];
        [e2 setBuffer:b_rel offset:0 atIndex:3];
        [e2 setBuffer:b_ml offset:0 atIndex:4];
        [e2 setBuffer:b_acc offset:0 atIndex:5];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:6];
        [e2 dispatchThreadgroups:MTLSizeMake(n_kv_heads, loc_splits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e2 setComputePipelineState:p_red];
        [e2 setBuffer:b_ml offset:0 atIndex:0];
        [e2 setBuffer:b_acc offset:0 atIndex:1];
        [e2 setBuffer:b_gate offset:0 atIndex:2];
        [e2 setBuffer:b_sinks offset:0 atIndex:3];
        [e2 setBuffer:b_out_sh offset:0 atIndex:4];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:5];
        [e2 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* r_u16 = (const uint16_t*)b_out_ref.contents;
        const uint16_t* s_u16 = (const uint16_t*)b_out_sh.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)T * n_heads * head_dim; ++i) {
            float d = std::fabs(bf16_to_f32(r_u16[i]) - bf16_to_f32(s_u16[i]));
            if (d > max_diff) max_diff = d;
        }
        EXPECT_TRUE(max_diff < 2e-2f);
    }
}

static void test_metal4_batched_verify_and_fp8_mpp_parity() {
    id<MTLFunction> f_fp8_mpp = [g_ctx.lib newFunctionWithName:@"attention_fp8_verify_mpp_splitk_kernel"];
    id<MTLFunction> f_loc_mpp = [g_ctx.lib newFunctionWithName:@"attention_local_verify_mpp_splitk_kernel"];
    id<MTLFunction> f_gemm_mpp = [g_ctx.lib newFunctionWithName:@"fp8_gemm_mpp64_kernel"];
    if (!f_fp8_mpp || !f_loc_mpp || !f_gemm_mpp) return;

    auto p_fp8_mpp = g_ctx.pso("attention_fp8_verify_mpp_splitk_kernel");
    auto p_loc_mpp = g_ctx.pso("attention_local_verify_mpp_splitk_kernel");
    auto p_red_b = g_ctx.pso("attention_fp8_reduce_batched_kernel");
    auto p_fp8_ref = g_ctx.pso("attention_fp8_splitk_kernel");
    auto p_loc_ref = g_ctx.pso("attention_kernel");
    auto p_red = g_ctx.pso("attention_fp8_reduce_kernel");
    auto p_gemm_mpp = g_ctx.pso("fp8_gemm_mpp64_kernel");
    auto p_gemm_ref = g_ctx.pso("fp8_gemm_tiled_kernel");
    EXPECT_TRUE(p_fp8_mpp && p_loc_mpp && p_red_b && p_fp8_ref && p_loc_ref && p_red && p_gemm_mpp && p_gemm_ref);
    if (!p_fp8_mpp || !p_loc_mpp || !p_red_b || !p_fp8_ref || !p_loc_ref || !p_red || !p_gemm_mpp || !p_gemm_ref) return;

    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };
    struct AttnSplitKParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent, num_splits;
    };
    struct AttnBatchSplitKParams {
        uint32_t T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
        uint32_t num_splits, n_seq, max_blocks_per_seq, _pad;
        uint32_t slots[64];
        uint32_t positions[64];
    };
    struct GemvParams { uint32_t M, N, K, out_fp32; };

    const uint32_t n_seq = 3, T = 5, n_heads = 24, n_kv_heads = 8, head_dim = 128, rel_extent = 128;
    const uint32_t max_blocks = 12, num_splits = 6;
    const uint32_t slots[3] = {2u, 0u, 1u};
    const uint32_t positions[3] = {520u, 300u, 610u};

    std::mt19937 rng(9913);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::uniform_int_distribution<int> byte_dist(0, 118);

    std::vector<uint16_t> h_Q((size_t)n_seq * T * n_heads * head_dim);
    std::vector<uint16_t> h_rel((size_t)n_seq * T * n_heads * rel_extent);
    std::vector<uint16_t> h_gate((size_t)n_seq * T * n_heads * head_dim);
    std::vector<uint16_t> h_sinks((size_t)n_seq * T * n_heads);
    for (auto& v : h_Q) v = f32_to_bf16(dist(rng));
    for (auto& v : h_rel) v = f32_to_bf16(dist(rng) * 0.25f);
    for (auto& v : h_gate) v = f32_to_bf16(dist(rng));
    for (auto& v : h_sinks) v = f32_to_bf16(dist(rng) * 0.5f);

    const uint32_t total_blocks = 3 * max_blocks;
    std::vector<int32_t> h_bt(total_blocks);
    for (uint32_t i = 0; i < total_blocks; ++i) h_bt[i] = (int32_t)(total_blocks - 1u - i);

    const size_t n_slots_fp8 = (size_t)total_blocks * 64u * n_kv_heads;
    std::vector<uint8_t> h_k_fp8(n_slots_fp8 * head_dim);
    std::vector<uint8_t> h_v_fp8(n_slots_fp8 * head_dim);
    std::vector<float> h_ks(n_slots_fp8), h_vs(n_slots_fp8);
    for (size_t i = 0; i < h_k_fp8.size(); ++i) {
        h_k_fp8[i] = (uint8_t)(byte_dist(rng) | ((rng() & 1u) ? 0x80u : 0x00u));
        h_v_fp8[i] = (uint8_t)(byte_dist(rng) | ((rng() & 1u) ? 0x80u : 0x00u));
    }
    for (size_t i = 0; i < n_slots_fp8; ++i) {
        h_ks[i] = 0.02f + 0.01f * (float)(i % 7u);
        h_vs[i] = 0.03f + 0.01f * (float)(i % 5u);
    }

    auto b_Q = g_ctx.buf(h_Q.size() * 2, h_Q.data());
    auto b_rel = g_ctx.buf(h_rel.size() * 2, h_rel.data());
    auto b_gate = g_ctx.buf(h_gate.size() * 2, h_gate.data());
    auto b_sinks = g_ctx.buf(h_sinks.size() * 2, h_sinks.data());
    auto b_bt = g_ctx.buf(h_bt.size() * sizeof(int32_t), h_bt.data());
    auto b_k_fp8 = g_ctx.buf(h_k_fp8.size(), h_k_fp8.data());
    auto b_v_fp8 = g_ctx.buf(h_v_fp8.size(), h_v_fp8.data());
    auto b_ks = g_ctx.buf(h_ks.size() * sizeof(float), h_ks.data());
    auto b_vs = g_ctx.buf(h_vs.size() * sizeof(float), h_vs.data());
    auto b_ml = g_ctx.buf((size_t)n_seq * T * n_heads * num_splits * 2 * sizeof(float));
    auto b_acc = g_ctx.buf((size_t)n_seq * T * n_heads * num_splits * head_dim * sizeof(float));
    auto b_out_mpp = g_ctx.buf((size_t)n_seq * T * n_heads * head_dim * 2);
    auto b_out_ref = g_ctx.buf((size_t)n_seq * T * n_heads * head_dim * 2);

    AttnBatchSplitKParams bskp{};
    bskp.T = T;
    bskp.cache_cap = 1024u;
    bskp.is_local = 0u;
    bskp.window_size = 0u;
    bskp.n_heads = n_heads;
    bskp.n_kv_heads = n_kv_heads;
    bskp.head_dim = head_dim;
    bskp.rel_extent = rel_extent;
    bskp.num_splits = num_splits;
    bskp.n_seq = n_seq;
    bskp.max_blocks_per_seq = max_blocks;
    for (uint32_t b = 0; b < n_seq; ++b) {
        bskp.slots[b] = slots[b];
        bskp.positions[b] = positions[b];
    }

    id<MTLCommandBuffer> cb1 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
    [e1 setComputePipelineState:p_fp8_mpp];
    [e1 setBuffer:b_Q offset:0 atIndex:0];
    [e1 setBuffer:b_k_fp8 offset:0 atIndex:1];
    [e1 setBuffer:b_v_fp8 offset:0 atIndex:2];
    [e1 setBuffer:b_ks offset:0 atIndex:3];
    [e1 setBuffer:b_vs offset:0 atIndex:4];
    [e1 setBuffer:b_rel offset:0 atIndex:5];
    [e1 setBuffer:b_ml offset:0 atIndex:6];
    [e1 setBuffer:b_acc offset:0 atIndex:7];
    [e1 setBytes:&bskp length:sizeof(bskp) atIndex:8];
    [e1 setBuffer:b_bt offset:0 atIndex:9];
    [e1 dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, n_seq) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e1 setComputePipelineState:p_red_b];
    [e1 setBuffer:b_ml offset:0 atIndex:0];
    [e1 setBuffer:b_acc offset:0 atIndex:1];
    [e1 setBuffer:b_gate offset:0 atIndex:2];
    [e1 setBuffer:b_sinks offset:0 atIndex:3];
    [e1 setBuffer:b_out_mpp offset:0 atIndex:4];
    [e1 setBytes:&bskp length:sizeof(bskp) atIndex:5];
    [e1 dispatchThreadgroups:MTLSizeMake(n_heads, T, n_seq) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e1 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb1));

    for (uint32_t b = 0; b < n_seq; ++b) {
        size_t q_off = (size_t)b * T * n_heads * head_dim * 2;
        size_t r_off = (size_t)b * T * n_heads * rel_extent * 2;
        size_t s_off = (size_t)b * T * n_heads * 2;
        size_t bt_off = (size_t)slots[b] * max_blocks * sizeof(int32_t);
        AttnSplitKParams skp{positions[b], T, 1024u, 0u, 0u, n_heads, n_kv_heads, head_dim, rel_extent, num_splits};
        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        [e2 setComputePipelineState:p_fp8_ref];
        [e2 setBuffer:b_Q offset:q_off atIndex:0];
        [e2 setBuffer:b_k_fp8 offset:0 atIndex:1];
        [e2 setBuffer:b_v_fp8 offset:0 atIndex:2];
        [e2 setBuffer:b_ks offset:0 atIndex:3];
        [e2 setBuffer:b_vs offset:0 atIndex:4];
        [e2 setBuffer:b_rel offset:r_off atIndex:5];
        [e2 setBuffer:b_ml offset:0 atIndex:6];
        [e2 setBuffer:b_acc offset:0 atIndex:7];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:8];
        [e2 setBuffer:b_bt offset:bt_off atIndex:9];
        [e2 dispatchThreadgroups:MTLSizeMake(n_heads, T, num_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e2 setComputePipelineState:p_red];
        [e2 setBuffer:b_ml offset:0 atIndex:0];
        [e2 setBuffer:b_acc offset:0 atIndex:1];
        [e2 setBuffer:b_gate offset:q_off atIndex:2];
        [e2 setBuffer:b_sinks offset:s_off atIndex:3];
        [e2 setBuffer:b_out_ref offset:q_off atIndex:4];
        [e2 setBytes:&skp length:sizeof(skp) atIndex:5];
        [e2 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));
    }

    {
        const uint16_t* r_u16 = (const uint16_t*)b_out_ref.contents;
        const uint16_t* m_u16 = (const uint16_t*)b_out_mpp.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)n_seq * T * n_heads * head_dim; ++i) {
            float d = std::fabs(bf16_to_f32(r_u16[i]) - bf16_to_f32(m_u16[i]));
            if (d > max_diff) max_diff = d;
        }
        EXPECT_TRUE(max_diff < 2.5e-2f);
    }

    const uint32_t win = 64, cap = 64, loc_splits = 4;
    const uint32_t loc_pos[3] = {85u, 40u, 110u};
    std::vector<uint16_t> h_k_loc((size_t)3 * cap * n_kv_heads * head_dim);
    std::vector<uint16_t> h_v_loc((size_t)3 * cap * n_kv_heads * head_dim);
    for (auto& v : h_k_loc) v = f32_to_bf16(dist(rng));
    for (auto& v : h_v_loc) v = f32_to_bf16(dist(rng));
    auto b_k_loc = g_ctx.buf(h_k_loc.size() * 2, h_k_loc.data());
    auto b_v_loc = g_ctx.buf(h_v_loc.size() * 2, h_v_loc.data());

    bskp.cache_cap = cap;
    bskp.is_local = 1u;
    bskp.window_size = win;
    bskp.num_splits = loc_splits;
    for (uint32_t b = 0; b < n_seq; ++b) bskp.positions[b] = loc_pos[b];

    id<MTLCommandBuffer> cb3 = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e3 = [cb3 computeCommandEncoder];
    [e3 setComputePipelineState:p_loc_mpp];
    [e3 setBuffer:b_Q offset:0 atIndex:0];
    [e3 setBuffer:b_k_loc offset:0 atIndex:1];
    [e3 setBuffer:b_v_loc offset:0 atIndex:2];
    [e3 setBuffer:b_rel offset:0 atIndex:3];
    [e3 setBuffer:b_ml offset:0 atIndex:4];
    [e3 setBuffer:b_acc offset:0 atIndex:5];
    [e3 setBytes:&bskp length:sizeof(bskp) atIndex:6];
    [e3 dispatchThreadgroups:MTLSizeMake(n_kv_heads, loc_splits, n_seq) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e3 setComputePipelineState:p_red_b];
    [e3 setBuffer:b_ml offset:0 atIndex:0];
    [e3 setBuffer:b_acc offset:0 atIndex:1];
    [e3 setBuffer:b_gate offset:0 atIndex:2];
    [e3 setBuffer:b_sinks offset:0 atIndex:3];
    [e3 setBuffer:b_out_mpp offset:0 atIndex:4];
    [e3 setBytes:&bskp length:sizeof(bskp) atIndex:5];
    [e3 dispatchThreadgroups:MTLSizeMake(n_heads, T, n_seq) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e3 endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb3));

    for (uint32_t b = 0; b < n_seq; ++b) {
        size_t q_off = (size_t)b * T * n_heads * head_dim * 2;
        size_t r_off = (size_t)b * T * n_heads * rel_extent * 2;
        size_t s_off = (size_t)b * T * n_heads * 2;
        size_t kv_off = (size_t)slots[b] * cap * n_kv_heads * head_dim * 2;
        AttnParams ap{loc_pos[b], T, cap, 1u, win, n_heads, n_kv_heads, head_dim, rel_extent};
        id<MTLCommandBuffer> cb4 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
        [e4 setComputePipelineState:p_loc_ref];
        [e4 setBuffer:b_Q offset:q_off atIndex:0];
        [e4 setBuffer:b_k_loc offset:kv_off atIndex:1];
        [e4 setBuffer:b_v_loc offset:kv_off atIndex:2];
        [e4 setBuffer:b_rel offset:r_off atIndex:3];
        [e4 setBuffer:b_gate offset:q_off atIndex:4];
        [e4 setBuffer:b_sinks offset:s_off atIndex:5];
        [e4 setBuffer:b_out_ref offset:q_off atIndex:6];
        [e4 setBytes:&ap length:sizeof(ap) atIndex:7];
        [e4 dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e4 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb4));
    }

    {
        const uint16_t* r_u16 = (const uint16_t*)b_out_ref.contents;
        const uint16_t* m_u16 = (const uint16_t*)b_out_mpp.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)n_seq * T * n_heads * head_dim; ++i) {
            float d = std::fabs(bf16_to_f32(r_u16[i]) - bf16_to_f32(m_u16[i]));
            if (d > max_diff) max_diff = d;
        }
        EXPECT_TRUE(max_diff < 2.5e-2f);
    }

    const uint32_t M = 32, N = 192, K = 256;
    std::vector<uint16_t> h_X((size_t)M * K);
    std::vector<uint8_t> h_W8((size_t)N * K);
    std::vector<float> h_Wsc(N);
    for (auto& v : h_X) v = f32_to_bf16(dist(rng));
    for (auto& v : h_W8) v = (uint8_t)(byte_dist(rng) | ((rng() & 1u) ? 0x80u : 0x00u));
    for (uint32_t n = 0; n < N; ++n) h_Wsc[n] = 0.01f + 0.003f * (float)(n % 11u);
    auto b_X = g_ctx.buf(h_X.size() * 2, h_X.data());
    auto b_W8 = g_ctx.buf(h_W8.size(), h_W8.data());
    auto b_Wsc = g_ctx.buf(h_Wsc.size() * sizeof(float), h_Wsc.data());
    auto b_Yref = g_ctx.buf((size_t)M * N * 2);
    auto b_Ympp = g_ctx.buf((size_t)M * N * 2);
    auto b_Yf32_ref = g_ctx.buf((size_t)M * N * sizeof(float));
    auto b_Yf32_mpp = g_ctx.buf((size_t)M * N * sizeof(float));

    for (uint32_t out_fp32 : {0u, 1u}) {
        GemvParams gp{M, N, K, out_fp32};
        id<MTLCommandBuffer> cb5 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e5 = [cb5 computeCommandEncoder];
        [e5 setComputePipelineState:p_gemm_ref];
        [e5 setBuffer:b_X offset:0 atIndex:0];
        [e5 setBuffer:b_W8 offset:0 atIndex:1];
        [e5 setBuffer:b_Wsc offset:0 atIndex:2];
        [e5 setBuffer:b_Yref offset:0 atIndex:3];
        [e5 setBuffer:b_Yf32_ref offset:0 atIndex:4];
        [e5 setBytes:&gp length:sizeof(gp) atIndex:5];
        [e5 dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e5 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb5));

        id<MTLCommandBuffer> cb6 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e6 = [cb6 computeCommandEncoder];
        [e6 setComputePipelineState:p_gemm_mpp];
        [e6 setBuffer:b_X offset:0 atIndex:0];
        [e6 setBuffer:b_W8 offset:0 atIndex:1];
        [e6 setBuffer:b_Wsc offset:0 atIndex:2];
        [e6 setBuffer:b_Ympp offset:0 atIndex:3];
        [e6 setBuffer:b_Yf32_mpp offset:0 atIndex:4];
        [e6 setBytes:&gp length:sizeof(gp) atIndex:5];
        [e6 dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e6 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb6));

        float max_diff = 0.0f;
        if (out_fp32 == 0u) {
            const uint16_t* r = (const uint16_t*)b_Yref.contents;
            const uint16_t* m = (const uint16_t*)b_Ympp.contents;
            for (size_t i = 0; i < (size_t)M * N; ++i) {
                float d = std::fabs(bf16_to_f32(r[i]) - bf16_to_f32(m[i]));
                if (d > max_diff) max_diff = d;
            }
        } else {
            const float* r = (const float*)b_Yf32_ref.contents;
            const float* m = (const float*)b_Yf32_mpp.contents;
            for (size_t i = 0; i < (size_t)M * N; ++i) {
                float d = std::fabs(r[i] - m[i]);
                if (d > max_diff) max_diff = d;
            }
        }
        EXPECT_TRUE(max_diff < 5e-2f);
    }
}

static void test_kv_int4_bms_parity() {
    auto p_seal = g_ctx.pso("attn_prep_kv_int4_seal16_kernel");
    auto p_tok = g_ctx.pso("attn_prep_kv_int4_tok_kernel");
    auto p_pref = g_ctx.pso("attention_int4_bms_prefill_kernel");
    auto p_pref4 = g_ctx.pso("attention_int4_bms_prefill4_kernel");
    auto p_sh = g_ctx.pso("attention_int4_bms_verify_shared_splitk_kernel");
    auto p_mpp = g_ctx.pso("attention_int4_bms_verify_mpp_splitk_kernel");
    auto p_red = g_ctx.pso("attention_fp8_reduce_kernel");
    auto p_red_b = g_ctx.pso("attention_fp8_reduce_batched_kernel");
    auto p_fp8_prep = g_ctx.pso("attn_prep_kv_fp8_kernel");
    auto p_fp8_sk = g_ctx.pso("attention_fp8_splitk_kernel");
    EXPECT_TRUE(p_seal && p_tok && p_pref && p_pref4 && p_sh && p_red && p_red_b && p_fp8_prep && p_fp8_sk);
    if (!p_seal || !p_tok || !p_pref || !p_pref4 || !p_sh || !p_red || !p_red_b || !p_fp8_prep || !p_fp8_sk) return;

    struct AttnPrepKVParams {
        uint32_t start_pos, T, cache_cap, is_local, n_kv_heads, head_dim;
        float qk_clip, eps;
    };
    struct AttnPrepKVInt4SealParams {
        uint32_t start_pos, first_sb_tok, num_sb, n_kv_heads, head_dim;
        float qk_clip, eps;
    };
    struct AttnParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
    };
    struct AttnSplitKParams {
        uint32_t start_pos, T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent, num_splits;
    };
    struct AttnBatchSplitKParams {
        uint32_t T, cache_cap, is_local, window_size, n_heads, n_kv_heads, head_dim, rel_extent;
        uint32_t num_splits, n_seq, max_blocks_per_seq, _pad;
        uint32_t slots[64];
        uint32_t positions[64];
    };

    const uint32_t n_heads = 24, n_kv_heads = 8, head_dim = 128, rel_extent = 128;
    const uint32_t total_len = 197, sealed_len = 192, tail_len = 5, T_ver = 5, ver_pos = 192;
    const uint32_t max_blocks = 4, num_splits = 4;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> bias_d(-1.2f, 1.2f);
    std::uniform_real_distribution<float> res_d(-0.25f, 0.25f);

    std::vector<float> ch_bias_k((size_t)n_kv_heads * head_dim);
    std::vector<float> ch_bias_v((size_t)n_kv_heads * head_dim);
    for (auto& v : ch_bias_k) v = bias_d(rng);
    for (auto& v : ch_bias_v) v = bias_d(rng);

    std::vector<uint16_t> h_K((size_t)total_len * n_kv_heads * head_dim);
    std::vector<uint16_t> h_V((size_t)total_len * n_kv_heads * head_dim);
    for (uint32_t t = 0; t < total_len; ++t) {
        for (uint32_t h = 0; h < n_kv_heads; ++h) {
            for (uint32_t d = 0; d < head_dim; ++d) {
                size_t idx = ((size_t)t * n_kv_heads + h) * head_dim + d;
                h_K[idx] = f32_to_bf16(ch_bias_k[h * head_dim + d] + res_d(rng));
                h_V[idx] = f32_to_bf16(ch_bias_v[h * head_dim + d] + res_d(rng));
            }
        }
    }

    std::vector<uint16_t> h_Q((size_t)T_ver * n_heads * head_dim);
    std::vector<uint16_t> h_rel((size_t)T_ver * n_heads * rel_extent);
    std::vector<uint16_t> h_gate((size_t)T_ver * n_heads * head_dim);
    std::vector<uint16_t> h_sinks((size_t)T_ver * n_heads);
    for (auto& v : h_Q) v = f32_to_bf16(res_d(rng) * 2.0f);
    for (auto& v : h_rel) v = f32_to_bf16(res_d(rng));
    for (auto& v : h_gate) v = f32_to_bf16(res_d(rng) * 2.0f);
    for (auto& v : h_sinks) v = f32_to_bf16(res_d(rng));

    std::vector<int32_t> h_bt = {3, 1, 0, 2};
    const size_t total_toks = (size_t)max_blocks * 64u;
    const size_t total_sbs = (size_t)max_blocks * 4u;

    auto b_K = g_ctx.buf(h_K.size() * 2, h_K.data());
    auto b_V = g_ctx.buf(h_V.size() * 2, h_V.data());
    auto b_Q = g_ctx.buf(h_Q.size() * 2, h_Q.data());
    auto b_rel = g_ctx.buf(h_rel.size() * 2, h_rel.data());
    auto b_gate = g_ctx.buf(h_gate.size() * 2, h_gate.data());
    auto b_sinks = g_ctx.buf(h_sinks.size() * 2, h_sinks.data());
    auto b_bt = g_ctx.buf(h_bt.size() * sizeof(int32_t), h_bt.data());

    auto b_ki4 = g_ctx.buf(total_toks * n_kv_heads * 64u);
    auto b_vi4 = g_ctx.buf(total_toks * n_kv_heads * 64u);
    auto b_ks4 = g_ctx.buf(total_toks * n_kv_heads * 2u);
    auto b_vs4 = g_ctx.buf(total_toks * n_kv_heads * 2u);
    auto b_kmu = g_ctx.buf(total_sbs * n_kv_heads * 64u);
    auto b_vmu = g_ctx.buf(total_sbs * n_kv_heads * 64u);
    auto b_kms = g_ctx.buf(total_sbs * n_kv_heads * 2u);
    auto b_vms = g_ctx.buf(total_sbs * n_kv_heads * 2u);

    auto b_kfp8 = g_ctx.buf(total_toks * n_kv_heads * head_dim);
    auto b_vfp8 = g_ctx.buf(total_toks * n_kv_heads * head_dim);
    auto b_ksfp8 = g_ctx.buf(total_toks * n_kv_heads * sizeof(float));
    auto b_vsfp8 = g_ctx.buf(total_toks * n_kv_heads * sizeof(float));

    auto b_ml = g_ctx.buf((size_t)T_ver * n_heads * num_splits * 2 * sizeof(float));
    auto b_acc = g_ctx.buf((size_t)T_ver * n_heads * num_splits * head_dim * sizeof(float));
    auto b_out_fp8 = g_ctx.buf((size_t)T_ver * n_heads * head_dim * 2);
    auto b_out_pref = g_ctx.buf((size_t)T_ver * n_heads * head_dim * 2);
    auto b_out_pref4 = g_ctx.buf((size_t)T_ver * n_heads * head_dim * 2);
    auto b_out_sh = g_ctx.buf((size_t)T_ver * n_heads * head_dim * 2);
    auto b_out_mpp = g_ctx.buf((size_t)T_ver * n_heads * head_dim * 2);

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

    AttnPrepKVParams p_fp8{0u, total_len, 256u, 0u, n_kv_heads, head_dim, 64.0f, 1e-6f};
    [e setComputePipelineState:p_fp8_prep];
    [e setBuffer:b_K offset:0 atIndex:0];
    [e setBuffer:b_V offset:0 atIndex:1];
    [e setBuffer:b_kfp8 offset:0 atIndex:2];
    [e setBuffer:b_vfp8 offset:0 atIndex:3];
    [e setBuffer:b_ksfp8 offset:0 atIndex:4];
    [e setBuffer:b_vsfp8 offset:0 atIndex:5];
    [e setBytes:&p_fp8 length:sizeof(p_fp8) atIndex:6];
    [e setBuffer:b_bt offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, total_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AttnPrepKVInt4SealParams p_s16{0u, 0u, sealed_len / 16u, n_kv_heads, head_dim, 64.0f, 1e-6f};
    [e setComputePipelineState:p_seal];
    [e setBuffer:b_K offset:0 atIndex:0];
    [e setBuffer:b_V offset:0 atIndex:1];
    [e setBuffer:b_ki4 offset:0 atIndex:2];
    [e setBuffer:b_vi4 offset:0 atIndex:3];
    [e setBuffer:b_ks4 offset:0 atIndex:4];
    [e setBuffer:b_vs4 offset:0 atIndex:5];
    [e setBuffer:b_kmu offset:0 atIndex:6];
    [e setBuffer:b_vmu offset:0 atIndex:7];
    [e setBuffer:b_kms offset:0 atIndex:8];
    [e setBuffer:b_vms offset:0 atIndex:9];
    [e setBytes:&p_s16 length:sizeof(p_s16) atIndex:10];
    [e setBuffer:b_bt offset:0 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, sealed_len / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    AttnPrepKVParams p_tail{sealed_len, tail_len, 256u, 0u, n_kv_heads, head_dim, 64.0f, 1e-6f};
    size_t tail_off = (size_t)sealed_len * n_kv_heads * head_dim * 2;
    [e setComputePipelineState:p_tok];
    [e setBuffer:b_K offset:tail_off atIndex:0];
    [e setBuffer:b_V offset:tail_off atIndex:1];
    [e setBuffer:b_ki4 offset:0 atIndex:2];
    [e setBuffer:b_vi4 offset:0 atIndex:3];
    [e setBuffer:b_ks4 offset:0 atIndex:4];
    [e setBuffer:b_vs4 offset:0 atIndex:5];
    [e setBuffer:b_kmu offset:0 atIndex:6];
    [e setBuffer:b_vmu offset:0 atIndex:7];
    [e setBuffer:b_kms offset:0 atIndex:8];
    [e setBuffer:b_vms offset:0 atIndex:9];
    [e setBytes:&p_tail length:sizeof(p_tail) atIndex:10];
    [e setBuffer:b_bt offset:0 atIndex:11];
    [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, tail_len, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    AttnSplitKParams skp{ver_pos, T_ver, 256u, 0u, 0u, n_heads, n_kv_heads, head_dim, rel_extent, num_splits};
    [e setComputePipelineState:p_fp8_sk];
    [e setBuffer:b_Q offset:0 atIndex:0];
    [e setBuffer:b_kfp8 offset:0 atIndex:1];
    [e setBuffer:b_vfp8 offset:0 atIndex:2];
    [e setBuffer:b_ksfp8 offset:0 atIndex:3];
    [e setBuffer:b_vsfp8 offset:0 atIndex:4];
    [e setBuffer:b_rel offset:0 atIndex:5];
    [e setBuffer:b_ml offset:0 atIndex:6];
    [e setBuffer:b_acc offset:0 atIndex:7];
    [e setBytes:&skp length:sizeof(skp) atIndex:8];
    [e setBuffer:b_bt offset:0 atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(n_heads, T_ver, num_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:p_red];
    [e setBuffer:b_ml offset:0 atIndex:0];
    [e setBuffer:b_acc offset:0 atIndex:1];
    [e setBuffer:b_gate offset:0 atIndex:2];
    [e setBuffer:b_sinks offset:0 atIndex:3];
    [e setBuffer:b_out_fp8 offset:0 atIndex:4];
    [e setBytes:&skp length:sizeof(skp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n_heads, T_ver, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    AttnParams ap{ver_pos, T_ver, 256u, 0u, 0u, n_heads, n_kv_heads, head_dim, rel_extent};
    [e setComputePipelineState:p_pref];
    [e setBuffer:b_Q offset:0 atIndex:0];
    [e setBuffer:b_ki4 offset:0 atIndex:1];
    [e setBuffer:b_vi4 offset:0 atIndex:2];
    [e setBuffer:b_ks4 offset:0 atIndex:3];
    [e setBuffer:b_vs4 offset:0 atIndex:4];
    [e setBuffer:b_kmu offset:0 atIndex:5];
    [e setBuffer:b_vmu offset:0 atIndex:6];
    [e setBuffer:b_kms offset:0 atIndex:7];
    [e setBuffer:b_vms offset:0 atIndex:8];
    [e setBuffer:b_rel offset:0 atIndex:9];
    [e setBuffer:b_gate offset:0 atIndex:10];
    [e setBuffer:b_sinks offset:0 atIndex:11];
    [e setBuffer:b_out_pref offset:0 atIndex:12];
    [e setBytes:&ap length:sizeof(ap) atIndex:13];
    [e setBuffer:b_bt offset:0 atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, (T_ver + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:p_pref4];
    [e setBuffer:b_Q offset:0 atIndex:0];
    [e setBuffer:b_ki4 offset:0 atIndex:1];
    [e setBuffer:b_vi4 offset:0 atIndex:2];
    [e setBuffer:b_ks4 offset:0 atIndex:3];
    [e setBuffer:b_vs4 offset:0 atIndex:4];
    [e setBuffer:b_kmu offset:0 atIndex:5];
    [e setBuffer:b_vmu offset:0 atIndex:6];
    [e setBuffer:b_kms offset:0 atIndex:7];
    [e setBuffer:b_vms offset:0 atIndex:8];
    [e setBuffer:b_rel offset:0 atIndex:9];
    [e setBuffer:b_gate offset:0 atIndex:10];
    [e setBuffer:b_sinks offset:0 atIndex:11];
    [e setBuffer:b_out_pref4 offset:0 atIndex:12];
    [e setBytes:&ap length:sizeof(ap) atIndex:13];
    [e setBuffer:b_bt offset:0 atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(n_heads, (T_ver + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [e setComputePipelineState:p_sh];
    [e setBuffer:b_Q offset:0 atIndex:0];
    [e setBuffer:b_ki4 offset:0 atIndex:1];
    [e setBuffer:b_vi4 offset:0 atIndex:2];
    [e setBuffer:b_ks4 offset:0 atIndex:3];
    [e setBuffer:b_vs4 offset:0 atIndex:4];
    [e setBuffer:b_kmu offset:0 atIndex:5];
    [e setBuffer:b_vmu offset:0 atIndex:6];
    [e setBuffer:b_kms offset:0 atIndex:7];
    [e setBuffer:b_vms offset:0 atIndex:8];
    [e setBuffer:b_rel offset:0 atIndex:9];
    [e setBuffer:b_ml offset:0 atIndex:10];
    [e setBuffer:b_acc offset:0 atIndex:11];
    [e setBytes:&skp length:sizeof(skp) atIndex:12];
    [e setBuffer:b_bt offset:0 atIndex:13];
    [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:p_red];
    [e setBuffer:b_ml offset:0 atIndex:0];
    [e setBuffer:b_acc offset:0 atIndex:1];
    [e setBuffer:b_gate offset:0 atIndex:2];
    [e setBuffer:b_sinks offset:0 atIndex:3];
    [e setBuffer:b_out_sh offset:0 atIndex:4];
    [e setBytes:&skp length:sizeof(skp) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(n_heads, T_ver, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (p_mpp) {
        AttnBatchSplitKParams bskp{};
        bskp.T = T_ver;
        bskp.cache_cap = 256u;
        bskp.is_local = 0u;
        bskp.window_size = 0u;
        bskp.n_heads = n_heads;
        bskp.n_kv_heads = n_kv_heads;
        bskp.head_dim = head_dim;
        bskp.rel_extent = rel_extent;
        bskp.num_splits = num_splits;
        bskp.n_seq = 1u;
        bskp.max_blocks_per_seq = max_blocks;
        bskp.slots[0] = 0u;
        bskp.positions[0] = ver_pos;
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_mpp];
        [e setBuffer:b_Q offset:0 atIndex:0];
        [e setBuffer:b_ki4 offset:0 atIndex:1];
        [e setBuffer:b_vi4 offset:0 atIndex:2];
        [e setBuffer:b_ks4 offset:0 atIndex:3];
        [e setBuffer:b_vs4 offset:0 atIndex:4];
        [e setBuffer:b_kmu offset:0 atIndex:5];
        [e setBuffer:b_vmu offset:0 atIndex:6];
        [e setBuffer:b_kms offset:0 atIndex:7];
        [e setBuffer:b_vms offset:0 atIndex:8];
        [e setBuffer:b_rel offset:0 atIndex:9];
        [e setBuffer:b_ml offset:0 atIndex:10];
        [e setBuffer:b_acc offset:0 atIndex:11];
        [e setBytes:&bskp length:sizeof(bskp) atIndex:12];
        [e setBuffer:b_bt offset:0 atIndex:13];
        [e dispatchThreadgroups:MTLSizeMake(n_kv_heads, num_splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red_b];
        [e setBuffer:b_ml offset:0 atIndex:0];
        [e setBuffer:b_acc offset:0 atIndex:1];
        [e setBuffer:b_gate offset:0 atIndex:2];
        [e setBuffer:b_sinks offset:0 atIndex:3];
        [e setBuffer:b_out_mpp offset:0 atIndex:4];
        [e setBytes:&bskp length:sizeof(bskp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(n_heads, T_ver, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const uint16_t* o_fp8 = (const uint16_t*)b_out_fp8.contents;
    const uint16_t* o_pref = (const uint16_t*)b_out_pref.contents;
    const uint16_t* o_pref4 = (const uint16_t*)b_out_pref4.contents;
    const uint16_t* o_sh = (const uint16_t*)b_out_sh.contents;
    const uint16_t* o_mpp = (const uint16_t*)b_out_mpp.contents;
    size_t n_elems = (size_t)T_ver * n_heads * head_dim;

    float max_sh_pref = 0.0f, max_p4_pref = 0.0f, max_mpp_pref = 0.0f;
    double mae_vs_fp8 = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        float vf = bf16_to_f32(o_fp8[i]);
        float vp = bf16_to_f32(o_pref[i]);
        float vp4 = bf16_to_f32(o_pref4[i]);
        float vs = bf16_to_f32(o_sh[i]);
        EXPECT_TRUE(std::isfinite(vp) && std::isfinite(vp4) && std::isfinite(vs));
        max_sh_pref = std::max(max_sh_pref, std::fabs(vp - vs));
        max_p4_pref = std::max(max_p4_pref, std::fabs(vp - vp4));
        mae_vs_fp8 += std::fabs(vp - vf);
        if (p_mpp) {
            float vm = bf16_to_f32(o_mpp[i]);
            EXPECT_TRUE(std::isfinite(vm));
            max_mpp_pref = std::max(max_mpp_pref, std::fabs(vp - vm));
        }
    }
    mae_vs_fp8 /= (double)n_elems;
    EXPECT_TRUE(max_sh_pref < 2.0e-2f);
    EXPECT_TRUE(max_p4_pref < 2.5e-2f);
    if (p_mpp) EXPECT_TRUE(max_mpp_pref < 2.5e-2f);
    EXPECT_TRUE(mae_vs_fp8 < 3.0e-2);
}

static void test_qwen4_metal_kernels_parity() {
    auto p_rmsnorm = g_ctx.pso("qwen4_rmsnorm_kernel");
    auto p_rmsnorm_gated = g_ctx.pso("qwen4_rmsnorm_gated_kernel");
    auto p_repeat_hc = g_ctx.pso("qwen4_repeat_hc_kernel");
    auto p_hc_silu = g_ctx.pso("qwen4_hc_silu_scale_kernel");
    auto p_hc_mix = g_ctx.pso("qwen4_hc_mix_kernel");
    auto p_hc_inj = g_ctx.pso("qwen4_hc_inject_kernel");
    auto p_hc_mean = g_ctx.pso("qwen4_hc_mean_kernel");
    auto p_ple_lookup = g_ctx.pso("qwen4_ple_ngram_lookup_kernel");
    auto p_ple_hist = g_ctx.pso("qwen4_ple_update_hist_kernel");
    auto p_ple_gate = g_ctx.pso("qwen4_ple_gate_kernel");
    auto p_dil_conv = g_ctx.pso("qwen4_dilated_conv1d_silu_add_kernel");
    auto p_cconv = g_ctx.pso("qwen4_causal_conv1d_silu_kernel");
    auto p_delta = g_ctx.pso("qwen4_gated_delta_rule_kernel");
    auto p_qk_prep = g_ctx.pso("qwen4_attn_qk_prep_kernel");
    auto p_qsa_q = g_ctx.pso("qwen4_qsa_q_prep_kernel");
    auto p_qsa_k = g_ctx.pso("qwen4_qsa_k_compress_kernel");
    auto p_qsa_score = g_ctx.pso("qwen4_qsa_score_groups_kernel");
    auto p_qsa_topk = g_ctx.pso("qwen4_qsa_topk_groups_kernel");
    auto p_sparse_attn = g_ctx.pso("qwen4_sparse_attn_kernel");
    auto p_router = g_ctx.pso("qwen4_moe_router_kernel");
    auto p_moe_gu = g_ctx.pso("qwen4_moe_nvfp4_gate_up_kernel");
    auto p_moe_down = g_ctx.pso("qwen4_moe_nvfp4_down_kernel");
    auto p_moe_gu2 = g_ctx.pso("qwen4_moe_nvfp4_gate_up_2row_kernel");
    auto p_moe_down2 = g_ctx.pso("qwen4_moe_nvfp4_down_2row_kernel");
    auto p_swiglu = g_ctx.pso("qwen4_swiglu_kernel");
    auto p_add_sh = g_ctx.pso("qwen4_add_gated_shared_kernel");
    auto p_am1 = g_ctx.pso("qwen4_argmax_stage1_kernel");
    auto p_am2 = g_ctx.pso("qwen4_argmax_stage2_kernel");
    EXPECT_TRUE(p_rmsnorm && p_rmsnorm_gated && p_repeat_hc && p_hc_silu && p_hc_mix && p_hc_inj && p_hc_mean);
    EXPECT_TRUE(p_ple_lookup && p_ple_hist && p_ple_gate && p_dil_conv);
    EXPECT_TRUE(p_cconv && p_delta);
    EXPECT_TRUE(p_qk_prep && p_qsa_q && p_qsa_k && p_qsa_score && p_qsa_topk && p_sparse_attn);
    EXPECT_TRUE(p_router && p_moe_gu && p_moe_down && p_swiglu && p_add_sh && p_am1 && p_am2);

    auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto sig_f = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto sp_f = [](float x) { return (x > 20.0f) ? x : std::log(1.0f + std::exp(x)); };
    static const float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    // 1. Grouped (1+w) RMSNorm + 1-centered Gated RMSNorm
    {
        const uint32_t T = 2, hc = 4, D = 256, total_dim = hc * D;
        const float eps = 1e-6f;
        std::vector<uint16_t> hx(T * total_dim), hw(total_dim);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(std::sin((float)i * 0.11f));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.2f * std::cos((float)i * 0.05f));
        auto bx = g_ctx.buf(hx.size() * 2, hx.data());
        auto bw = g_ctx.buf(hw.size() * 2, hw.data());
        auto bo = g_ctx.buf(hx.size() * 2);

        struct { uint32_t total_dim; uint32_t group_size; float eps; } rp{total_dim, D, eps};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_rmsnorm];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw offset:0 atIndex:1];
        [e setBuffer:bo offset:0 atIndex:2];
        [e setBytes:&rp length:sizeof(rp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(T * hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* go = (const uint16_t*)bo.contents;
        for (uint32_t r = 0; r < T; ++r) {
            for (uint32_t g = 0; g < hc; ++g) {
                float ss = 0.0f;
                for (uint32_t i = 0; i < D; ++i) {
                    float v = bf16_to_f32(hx[r * total_dim + g * D + i]);
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss / (float)D + eps);
                for (uint32_t i = 0; i < D; ++i) {
                    float ref = bf16_to_f32(hx[r * total_dim + g * D + i]) * inv * (1.0f + bf16_to_f32(hw[g * D + i]));
                    float got = bf16_to_f32(go[r * total_dim + g * D + i]);
                    EXPECT_TRUE(std::fabs(got - ref) < 2e-2f);
                }
            }
        }

        // Gated RMSNorm (1-centered, sigmoid)
        const uint32_t rows = 4, hd = 128;
        std::vector<uint16_t> gx(rows * hd), gz(rows * hd), gw(hd);
        for (size_t i = 0; i < gx.size(); ++i) {
            gx[i] = f32_to_bf16(std::sin((float)i * 0.17f));
            gz[i] = f32_to_bf16(std::cos((float)i * 0.09f));
        }
        for (size_t i = 0; i < gw.size(); ++i) gw[i] = f32_to_bf16(0.8f + 0.3f * std::sin((float)i * 0.07f));
        auto bgx = g_ctx.buf(gx.size() * 2, gx.data());
        auto bgz = g_ctx.buf(gz.size() * 2, gz.data());
        auto bgw = g_ctx.buf(gw.size() * 2, gw.data());
        auto bgo = g_ctx.buf(gx.size() * 2);
        struct { uint32_t head_dim; float eps; uint32_t use_sigmoid; } grp{hd, eps, 1u};
        cb = [g_ctx.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_rmsnorm_gated];
        [e setBuffer:bgx offset:0 atIndex:0];
        [e setBuffer:bgz offset:0 atIndex:1];
        [e setBuffer:bgw offset:0 atIndex:2];
        [e setBuffer:bgo offset:0 atIndex:3];
        [e setBytes:&grp length:sizeof(grp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* ggo = (const uint16_t*)bgo.contents;
        for (uint32_t r = 0; r < rows; ++r) {
            float ss = 0.0f;
            for (uint32_t i = 0; i < hd; ++i) {
                float v = bf16_to_f32(gx[r * hd + i]);
                ss += v * v;
            }
            float inv = 1.0f / std::sqrt(ss / (float)hd + eps);
            for (uint32_t i = 0; i < hd; ++i) {
                float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(gx[r * hd + i]) * inv));
                float ref = v * bf16_to_f32(gw[i]) * sig_f(bf16_to_f32(gz[r * hd + i]));
                EXPECT_TRUE(std::fabs(bf16_to_f32(ggo[r * hd + i]) - ref) < 2e-2f);
            }
        }
    }

    // 2. Hyper-Connections (repeat, silu_scale, mix, inject, mean)
    {
        const uint32_t T = 2, hc = 4, D = 64;
        std::vector<uint16_t> emb(T * D), up(T * hc * D), sub(T * D), inj(T * hc), sc(T * 32);
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = f32_to_bf16(std::sin((float)i * 0.19f));
        for (size_t i = 0; i < up.size(); ++i) up[i] = f32_to_bf16(std::cos((float)i * 0.07f));
        for (size_t i = 0; i < sub.size(); ++i) sub[i] = f32_to_bf16(0.5f * std::sin((float)i * 0.23f));
        for (size_t i = 0; i < inj.size(); ++i) inj[i] = f32_to_bf16(0.4f * (float)i - 1.0f);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = f32_to_bf16((float)i * 0.1f - 2.0f);

        auto b_emb = g_ctx.buf(emb.size() * 2, emb.data());
        auto b_hyp = g_ctx.buf(T * hc * D * 2);
        auto b_up  = g_ctx.buf(up.size() * 2, up.data());
        auto b_mix = g_ctx.buf(T * D * 2);
        auto b_sub = g_ctx.buf(sub.size() * 2, sub.data());
        auto b_inj = g_ctx.buf(inj.size() * 2, inj.data());
        auto b_out = g_ctx.buf(T * hc * D * 2);
        auto b_mn  = g_ctx.buf(T * D * 2);
        auto b_sc  = g_ctx.buf(sc.size() * 2, sc.data());

        struct { uint32_t T; uint32_t hc; uint32_t D; } hp{T, hc, D};
        struct { uint32_t n; float inv_hc; } sp{(uint32_t)sc.size(), 1.0f / (float)hc};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_repeat_hc];
        [e setBuffer:b_emb offset:0 atIndex:0]; [e setBuffer:b_hyp offset:0 atIndex:1];
        [e setBytes:&hp length:sizeof(hp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((T * hc * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_hc_silu];
        [e setBuffer:b_sc offset:0 atIndex:0]; [e setBytes:&sp length:sizeof(sp) atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_hc_mix];
        [e setBuffer:b_hyp offset:0 atIndex:0]; [e setBuffer:b_up offset:0 atIndex:1];
        [e setBuffer:b_mix offset:0 atIndex:2]; [e setBytes:&hp length:sizeof(hp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_hc_inj];
        [e setBuffer:b_hyp offset:0 atIndex:0]; [e setBuffer:b_sub offset:0 atIndex:1];
        [e setBuffer:b_inj offset:0 atIndex:2]; [e setBuffer:b_out offset:0 atIndex:3];
        [e setBytes:&hp length:sizeof(hp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((T * hc * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_hc_mean];
        [e setBuffer:b_out offset:0 atIndex:0]; [e setBuffer:b_mn offset:0 atIndex:1];
        [e setBytes:&hp length:sizeof(hp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* g_sc = (const uint16_t*)b_sc.contents;
        for (size_t i = 0; i < sc.size(); ++i) {
            float ref = silu_f(bf16_to_f32(sc[i]) / (float)hc);
            EXPECT_TRUE(std::fabs(bf16_to_f32(g_sc[i]) - ref) < 2e-2f);
        }
        const uint16_t* g_mix = (const uint16_t*)b_mix.contents;
        const uint16_t* g_mn  = (const uint16_t*)b_mn.contents;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float ev = bf16_to_f32(emb[t * D + d]);
                float sv = bf16_to_f32(sub[t * D + d]);
                float mix_ref = 0.0f, mean_ref = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    mix_ref += sig_f(bf16_to_f32(up[(t * hc + s) * D + d])) * ev;
                    float w = 2.0f * sig_f(bf16_to_f32(inj[t * hc + s]) / (float)hc);
                    mean_ref += ev + w * sv;
                }
                mix_ref /= (float)hc;
                mean_ref /= (float)hc;
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_mix[t * D + d]) - mix_ref) < 2e-2f);
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_mn[t * D + d]) - mean_ref) < 2e-2f);
            }
        }
    }

    // 3. PLE N-gram 4-shard FP8 Lookup + History Update + PLE Gate + Dilated Conv1d
    {
        const uint32_t T = 3;
        const int32_t eos = 999;
        const int64_t rows_per_shard = 8;
        const float w_scale = 0.25f;
        std::vector<int32_t> toks = {10, eos, 42};
        std::vector<int64_t> hist = {eos, 7};
        std::vector<int64_t> mult = {131, 257, 521};
        std::vector<int64_t> h_vs(16, 2), h_off(16);
        for (int h = 0; h < 16; ++h) h_off[h] = h * 2; // total 32 rows across 4 shards of 8 rows

        std::vector<id<MTLBuffer>> shards(4);
        std::vector<__unsafe_unretained id<MTLResource>> shard_res(4);
        std::vector<std::vector<uint8_t>> h_shards(4, std::vector<uint8_t>(rows_per_shard * 128));
        auto b_ptrs = g_ctx.buf(4 * sizeof(uint64_t));
        uint64_t* ptr_tbl = (uint64_t*)b_ptrs.contents;
        for (int s = 0; s < 4; ++s) {
            for (size_t i = 0; i < h_shards[s].size(); ++i) h_shards[s][i] = (uint8_t)((s * 37 + i * 13) & 0x7E);
            shards[s] = g_ctx.buf(h_shards[s].size(), h_shards[s].data());
            shard_res[s] = shards[s];
            ptr_tbl[s] = shards[s].gpuAddress;
        }

        auto b_tok = g_ctx.buf(T * 4, toks.data());
        auto b_hist = g_ctx.buf(2 * 8, hist.data());
        auto b_mult = g_ctx.buf(3 * 8, mult.data());
        auto b_vs = g_ctx.buf(16 * 8, h_vs.data());
        auto b_off = g_ctx.buf(16 * 8, h_off.data());
        auto b_out = g_ctx.buf(T * 2048 * 2);

        struct { uint32_t T; int32_t eos; int64_t rps; float scale; } pp{T, eos, rows_per_shard, w_scale};
        struct { uint32_t T; } hp{T};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e useResources:shard_res.data() count:shard_res.size() usage:MTLResourceUsageRead];
        [e setComputePipelineState:p_ple_lookup];
        [e setBuffer:b_tok offset:0 atIndex:0];
        [e setBuffer:b_hist offset:0 atIndex:1];
        [e setBuffer:b_mult offset:0 atIndex:2];
        [e setBuffer:b_vs offset:0 atIndex:3];
        [e setBuffer:b_off offset:0 atIndex:4];
        [e setBuffer:b_ptrs offset:0 atIndex:5];
        [e setBuffer:b_out offset:0 atIndex:6];
        [e setBytes:&pp length:sizeof(pp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(T, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_ple_hist];
        [e setBuffer:b_tok offset:0 atIndex:0];
        [e setBuffer:b_hist offset:0 atIndex:1];
        [e setBytes:&hp length:sizeof(hp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* g_ple = (const uint16_t*)b_out.contents;
        auto get_h = [&](int idx) -> int64_t { return idx < 2 ? hist[idx] : (int64_t)toks[idx - 2]; };
        for (uint32_t t = 0; t < T; ++t) {
            int64_t s0 = get_h((int)t + 2), p1 = get_h((int)t + 1), p2 = get_h((int)t);
            int64_t s1 = (p1 == eos) ? eos : p1;
            int64_t s2 = (p1 == eos || p2 == eos) ? eos : p2;
            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (int64_t)((uint64_t)s0 * (uint64_t)mult[0]) ^ (int64_t)((uint64_t)s1 * (uint64_t)mult[1]);
                if (h >= 8) mixed ^= (int64_t)((uint64_t)s2 * (uint64_t)mult[2]);
                int64_t r = mixed % h_vs[h];
                if (r < 0) r += h_vs[h];
                int64_t gr = r + h_off[h];
                int64_t sh = gr / rows_per_shard, lr = gr % rows_per_shard;
                for (int d = 0; d < 128; ++d) {
                    float ref = e4m3_ref(h_shards[sh][lr * 128 + d]) * w_scale;
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_ple[t * 2048 + h * 128 + d]) - ref) < 2e-2f);
                }
            }
        }
        const int64_t* new_hist = (const int64_t*)b_hist.contents;
        EXPECT_TRUE(new_hist[0] == eos && new_hist[1] == 42);

        // Dilated conv1d (K=4, dilation=3, state_len=9) + SiLU + residual add
        const uint32_t C = 64, K = 4, dil = 3, slen = (K - 1) * dil, Td = 5;
        std::vector<uint16_t> dx(Td * C), dres(Td * C), dw(C * K), dst(slen * C);
        for (size_t i = 0; i < dx.size(); ++i) {
            dx[i] = f32_to_bf16(0.3f * std::sin((float)i * 0.13f));
            dres[i] = f32_to_bf16(0.2f * std::cos((float)i * 0.07f));
        }
        for (size_t i = 0; i < dw.size(); ++i) dw[i] = f32_to_bf16(0.4f * std::sin((float)i * 0.21f));
        for (size_t i = 0; i < dst.size(); ++i) dst[i] = f32_to_bf16(0.1f * std::cos((float)i * 0.11f));
        auto b_dx = g_ctx.buf(dx.size() * 2, dx.data());
        auto b_dr = g_ctx.buf(dres.size() * 2, dres.data());
        auto b_dw = g_ctx.buf(dw.size() * 2, dw.data());
        auto b_ds = g_ctx.buf(dst.size() * 2, dst.data());
        auto b_do = g_ctx.buf(dx.size() * 2);
        struct { uint32_t T; uint32_t C; uint32_t K; uint32_t dil; } dcp{Td, C, K, dil};
        cb = [g_ctx.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_dil_conv];
        [e setBuffer:b_dx offset:0 atIndex:0]; [e setBuffer:b_dr offset:0 atIndex:1];
        [e setBuffer:b_dw offset:0 atIndex:2]; [e setBuffer:b_ds offset:0 atIndex:3];
        [e setBuffer:b_do offset:0 atIndex:4]; [e setBytes:&dcp length:sizeof(dcp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* g_do = (const uint16_t*)b_do.contents;
        const uint16_t* g_ds = (const uint16_t*)b_ds.contents;
        for (uint32_t c = 0; c < C; ++c) {
            float hbuf[9];
            for (uint32_t i = 0; i < slen; ++i) hbuf[i] = bf16_to_f32(dst[i * C + c]);
            float w0 = bf16_to_f32(dw[c * K + 0]), w1 = bf16_to_f32(dw[c * K + 1]);
            float w2 = bf16_to_f32(dw[c * K + 2]), w3 = bf16_to_f32(dw[c * K + 3]);
            for (uint32_t t = 0; t < Td; ++t) {
                float cur = bf16_to_f32(dx[t * C + c]);
                float ref = bf16_to_f32(dres[t * C + c]) + silu_f(w0 * hbuf[0] + w1 * hbuf[dil] + w2 * hbuf[2 * dil] + w3 * cur);
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_do[t * C + c]) - ref) < 2e-2f);
                for (uint32_t i = 0; i < slen - 1; ++i) hbuf[i] = hbuf[i + 1];
                hbuf[slen - 1] = cur;
            }
            for (uint32_t i = 0; i < slen; ++i) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_ds[i * C + c]) - hbuf[i]) < 2e-2f);
            }
        }
    }

    // 4. Gated DeltaNet (causal_conv1d_silu + gated_delta_rule)
    {
        const uint32_t T = 3, kh = 2, vh = 4, hd = 128;
        const uint32_t key_dim = kh * hd, val_dim = vh * hd, C = 2 * key_dim + val_dim;
        std::vector<uint16_t> qkv(T * C), cw(C * 4), cstate(3 * C);
        std::vector<uint16_t> a_in(T * vh), b_in(T * vh), A_log(vh), dt_b(vh);
        std::vector<float> ssm(vh * hd * hd);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = f32_to_bf16(0.2f * std::sin((float)i * 0.05f));
        for (size_t i = 0; i < cw.size(); ++i) cw[i] = f32_to_bf16(0.3f * std::cos((float)i * 0.09f));
        for (size_t i = 0; i < cstate.size(); ++i) cstate[i] = f32_to_bf16(0.1f * std::sin((float)i * 0.03f));
        for (size_t i = 0; i < a_in.size(); ++i) {
            a_in[i] = f32_to_bf16(0.5f * std::sin((float)i * 0.3f));
            b_in[i] = f32_to_bf16(0.5f * std::cos((float)i * 0.4f));
        }
        for (uint32_t h = 0; h < vh; ++h) {
            A_log[h] = f32_to_bf16(-1.0f - 0.2f * (float)h);
            dt_b[h] = f32_to_bf16(0.1f * (float)h);
        }
        for (size_t i = 0; i < ssm.size(); ++i) ssm[i] = 0.01f * std::sin((float)i * 0.013f);

        auto b_qkv = g_ctx.buf(qkv.size() * 2, qkv.data());
        auto b_cw  = g_ctx.buf(cw.size() * 2, cw.data());
        auto b_cs  = g_ctx.buf(cstate.size() * 2, cstate.data());
        auto b_qkv_c = g_ctx.buf(qkv.size() * 2);
        auto b_a   = g_ctx.buf(a_in.size() * 2, a_in.data());
        auto b_b   = g_ctx.buf(b_in.size() * 2, b_in.data());
        auto b_Al  = g_ctx.buf(A_log.size() * 2, A_log.data());
        auto b_dt  = g_ctx.buf(dt_b.size() * 2, dt_b.data());
        auto b_ssm = g_ctx.buf(ssm.size() * 4, ssm.data());
        auto b_out = g_ctx.buf(T * val_dim * 2);

        struct { uint32_t T; uint32_t C; uint32_t K; } ccp{T, C, 4u};
        struct { uint32_t T; uint32_t kh; uint32_t vh; uint32_t hd; } dp{T, kh, vh, hd};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_cconv];
        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_cw offset:0 atIndex:1];
        [e setBuffer:b_cs offset:0 atIndex:2]; [e setBuffer:b_qkv_c offset:0 atIndex:3];
        [e setBytes:&ccp length:sizeof(ccp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((C + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_delta];
        [e setBuffer:b_qkv_c offset:0 atIndex:0]; [e setBuffer:b_a offset:0 atIndex:1];
        [e setBuffer:b_b offset:0 atIndex:2]; [e setBuffer:b_Al offset:0 atIndex:3];
        [e setBuffer:b_dt offset:0 atIndex:4]; [e setBuffer:b_ssm offset:0 atIndex:5];
        [e setBuffer:b_out offset:0 atIndex:6]; [e setBytes:&dp length:sizeof(dp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        // CPU reference for conv + delta rule
        std::vector<uint16_t> qkv_c_ref(T * C);
        for (uint32_t c = 0; c < C; ++c) {
            float s0 = bf16_to_f32(cstate[0 * C + c]), s1 = bf16_to_f32(cstate[1 * C + c]), s2 = bf16_to_f32(cstate[2 * C + c]);
            float w0 = bf16_to_f32(cw[c * 4 + 0]), w1 = bf16_to_f32(cw[c * 4 + 1]);
            float w2 = bf16_to_f32(cw[c * 4 + 2]), w3 = bf16_to_f32(cw[c * 4 + 3]);
            for (uint32_t t = 0; t < T; ++t) {
                float cur = bf16_to_f32(qkv[t * C + c]);
                qkv_c_ref[t * C + c] = f32_to_bf16(silu_f(w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur));
                s0 = s1; s1 = s2; s2 = cur;
            }
        }
        std::vector<float> ssm_ref = ssm;
        const uint16_t* g_out = (const uint16_t*)b_out.contents;
        const float* g_ssm = (const float*)b_ssm.contents;
        for (uint32_t hv = 0; hv < vh; ++hv) {
            uint32_t hk = hv / (vh / kh);
            float neg_exp_A = -std::exp(bf16_to_f32(A_log[hv]));
            float dtb = bf16_to_f32(dt_b[hv]);
            float q_sc = 1.0f / std::sqrt((float)hd);
            float* S = ssm_ref.data() + hv * hd * hd;
            for (uint32_t t = 0; t < T; ++t) {
                float qv[128], kv[128], vv[128];
                float qss = 0.0f, kss = 0.0f;
                for (uint32_t i = 0; i < hd; ++i) {
                    qv[i] = bf16_to_f32(qkv_c_ref[t * C + hk * hd + i]);
                    kv[i] = bf16_to_f32(qkv_c_ref[t * C + key_dim + hk * hd + i]);
                    vv[i] = bf16_to_f32(qkv_c_ref[t * C + 2 * key_dim + hv * hd + i]);
                    qss += qv[i] * qv[i];
                    kss += kv[i] * kv[i];
                }
                for (uint32_t i = 0; i < hd; ++i) {
                    qv[i] = qv[i] / std::sqrt(qss + 1e-6f) * q_sc;
                    kv[i] = kv[i] / std::sqrt(kss + 1e-6f);
                }
                float beta = sig_f(bf16_to_f32(b_in[t * vh + hv]));
                float decay = std::exp(neg_exp_A * sp_f(bf16_to_f32(a_in[t * vh + hv]) + dtb));
                for (uint32_t j = 0; j < hd; ++j) {
                    float kv_mem = 0.0f;
                    for (uint32_t i = 0; i < hd; ++i) {
                        S[i * hd + j] *= decay;
                        kv_mem += S[i * hd + j] * kv[i];
                    }
                    float delta = (vv[j] - kv_mem) * beta;
                    float oj = 0.0f;
                    for (uint32_t i = 0; i < hd; ++i) {
                        S[i * hd + j] += kv[i] * delta;
                        oj += S[i * hd + j] * qv[i];
                    }
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_out[t * val_dim + hv * hd + j]) - oj) < 2e-2f);
                }
            }
        }
        for (size_t i = 0; i < ssm_ref.size(); ++i) {
            EXPECT_TRUE(std::fabs(g_ssm[i] - ssm_ref[i]) < 2e-3f);
        }
    }

    // 5. Full Attention + QSA (qk_prep, qsa_q_prep, qsa_k_compress, score, topk, sparse_attn)
    {
        const uint32_t T = 10, Hq = 4, Hkv = 2, HD = 256, rdim = 64;
        const uint32_t idx_h = 4, idx_d = 128, cr = 4, budget = 8, gbud = budget / cr;
        const float theta = 1e7f, eps = 1e-6f;
        std::vector<uint16_t> qproj(T * Hq * 2 * HD), kin(T * Hkv * HD), vin(T * Hkv * HD);
        std::vector<uint16_t> qnw(HD), knw(HD), iqk(T * (idx_h + 1) * idx_d), iqnw(idx_d), iknw(idx_d);
        for (size_t i = 0; i < qproj.size(); ++i) qproj[i] = f32_to_bf16(0.25f * std::sin((float)i * 0.03f));
        for (size_t i = 0; i < kin.size(); ++i) {
            kin[i] = f32_to_bf16(0.25f * std::cos((float)i * 0.05f));
            vin[i] = f32_to_bf16(0.25f * std::sin((float)i * 0.07f));
        }
        for (size_t i = 0; i < HD; ++i) { qnw[i] = f32_to_bf16(0.1f); knw[i] = f32_to_bf16(-0.1f); }
        for (size_t i = 0; i < iqk.size(); ++i) iqk[i] = f32_to_bf16(0.3f * std::sin((float)i * 0.11f));
        for (size_t i = 0; i < idx_d; ++i) { iqnw[i] = f32_to_bf16(0.05f); iknw[i] = f32_to_bf16(-0.05f); }

        auto b_qp = g_ctx.buf(qproj.size() * 2, qproj.data());
        auto b_ki = g_ctx.buf(kin.size() * 2, kin.data());
        auto b_vi = g_ctx.buf(vin.size() * 2, vin.data());
        auto b_qnw = g_ctx.buf(HD * 2, qnw.data());
        auto b_knw = g_ctx.buf(HD * 2, knw.data());
        auto b_qo = g_ctx.buf(T * Hq * HD * 2);
        auto b_go = g_ctx.buf(T * Hq * HD * 2);
        auto b_kc = g_ctx.buf(T * Hkv * HD * 2);
        auto b_vc = g_ctx.buf(T * Hkv * HD * 2);
        auto b_iqk = g_ctx.buf(iqk.size() * 2, iqk.data());
        auto b_iqnw = g_ctx.buf(idx_d * 2, iqnw.data());
        auto b_iknw = g_ctx.buf(idx_d * 2, iknw.data());
        auto b_iq = g_ctx.buf(T * idx_h * idx_d * 2);
        auto b_ktail = g_ctx.buf(cr * idx_d * 2);
        auto b_ck = g_ctx.buf(4 * idx_d * 2);
        auto b_sc = g_ctx.buf(T * 4 * 4);
        auto b_sel = g_ctx.buf(T * gbud * 4);
        auto b_ao = g_ctx.buf(T * Hq * HD * 2);

        struct { uint32_t T, sp, Hq, Hkv, HD, rdim; float theta, eps; } qkp{T, 0u, Hq, Hkv, HD, rdim, theta, eps};
        struct { uint32_t T, sp, nh, hd, rdim, cr; float theta, eps; } qsap{T, 0u, idx_h, idx_d, rdim, cr, theta, eps};
        struct { uint32_t T, sp, ngs, ih, id, cr; } qsc{T, 0u, 2u, idx_h, idx_d, cr};
        struct { uint32_t T, sp, ngs, cr, gbud; } qtk{T, 0u, 2u, cr, gbud};
        struct { uint32_t T, sp, Hq, Hkv, HD, cr, gbud, use_sp; } sap{T, 0u, Hq, Hkv, HD, cr, gbud, 1u};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_qk_prep];
        [e setBuffer:b_qp offset:0 atIndex:0]; [e setBuffer:b_ki offset:0 atIndex:1];
        [e setBuffer:b_vi offset:0 atIndex:2]; [e setBuffer:b_qnw offset:0 atIndex:3];
        [e setBuffer:b_knw offset:0 atIndex:4]; [e setBuffer:b_qo offset:0 atIndex:5];
        [e setBuffer:b_go offset:0 atIndex:6]; [e setBuffer:b_kc offset:0 atIndex:7];
        [e setBuffer:b_vc offset:0 atIndex:8]; [e setBytes:&qkp length:sizeof(qkp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];

        [e setComputePipelineState:p_qsa_q];
        [e setBuffer:b_iqk offset:0 atIndex:0]; [e setBuffer:b_iqnw offset:0 atIndex:1];
        [e setBuffer:b_iq offset:0 atIndex:2]; [e setBytes:&qsap length:sizeof(qsap) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(T, idx_h, 1) threadsPerThreadgroup:MTLSizeMake(idx_d, 1, 1)];

        [e setComputePipelineState:p_qsa_k];
        [e setBuffer:b_iqk offset:0 atIndex:0]; [e setBuffer:b_iknw offset:0 atIndex:1];
        [e setBuffer:b_ktail offset:0 atIndex:2]; [e setBuffer:b_ck offset:0 atIndex:3];
        [e setBytes:&qsap length:sizeof(qsap) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_d, 1, 1)];

        [e setComputePipelineState:p_qsa_score];
        [e setBuffer:b_iq offset:0 atIndex:0]; [e setBuffer:b_ck offset:0 atIndex:1];
        [e setBuffer:b_sc offset:0 atIndex:2]; [e setBytes:&qsc length:sizeof(qsc) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_qsa_topk];
        [e setBuffer:b_sc offset:0 atIndex:0]; [e setBuffer:b_sel offset:0 atIndex:1];
        [e setBytes:&qtk length:sizeof(qtk) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:p_sparse_attn];
        [e setBuffer:b_qo offset:0 atIndex:0]; [e setBuffer:b_go offset:0 atIndex:1];
        [e setBuffer:b_kc offset:0 atIndex:2]; [e setBuffer:b_vc offset:0 atIndex:3];
        [e setBuffer:b_sel offset:0 atIndex:4]; [e setBuffer:b_ao offset:0 atIndex:5];
        [e setBytes:&sap length:sizeof(sap) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(T, Hq, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        // Verify sparse attention output against exact CPU reference using GPU's prepared Q/K/V/gate
        const uint16_t* g_qo = (const uint16_t*)b_qo.contents;
        const uint16_t* g_go = (const uint16_t*)b_go.contents;
        const uint16_t* g_kc = (const uint16_t*)b_kc.contents;
        const uint16_t* g_vc = (const uint16_t*)b_vc.contents;
        const uint16_t* g_ao = (const uint16_t*)b_ao.contents;
        // For T=10 and gbud=2, complete_groups at t=9 is 2 <= gbud, so all 10 tokens (2 groups + 2 tail) are attended!
        float attn_sc = 1.0f / std::sqrt((float)HD);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hq = 0; hq < Hq; ++hq) {
                uint32_t hkv = hq / (Hq / Hkv);
                std::vector<float> scores(t + 1);
                float mx = -1e30f;
                for (uint32_t kp = 0; kp <= t; ++kp) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; ++d) {
                        dot += bf16_to_f32(g_qo[(t * Hq + hq) * HD + d]) * bf16_to_f32(g_kc[(kp * Hkv + hkv) * HD + d]);
                    }
                    scores[kp] = dot * attn_sc;
                    mx = std::max(mx, scores[kp]);
                }
                float sum_e = 0.0f;
                for (uint32_t kp = 0; kp <= t; ++kp) { scores[kp] = std::exp(scores[kp] - mx); sum_e += scores[kp]; }
                for (uint32_t d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (uint32_t kp = 0; kp <= t; ++kp) acc += (scores[kp] / sum_e) * bf16_to_f32(g_vc[(kp * Hkv + hkv) * HD + d]);
                    float ref = acc * sig_f(bf16_to_f32(g_go[(t * Hq + hq) * HD + d]));
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_ao[(t * Hq + hq) * HD + d]) - ref) < 2e-2f);
                }
            }
        }
    }

    // 6. MoE Router + NVFP4 MoE (group_size=16) + SwiGLU + Gated Shared + Argmax
    {
        const uint32_t T = 2, E = 256, K = 8, D = 128, inter = 64;
        std::vector<uint16_t> rlogits(T * E), hx(T * D), sh_out(T * D), sh_gl(T);
        for (size_t i = 0; i < rlogits.size(); ++i) rlogits[i] = f32_to_bf16(std::sin((float)i * 0.29f) * 3.0f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(0.5f * std::cos((float)i * 0.13f));
        for (size_t i = 0; i < sh_out.size(); ++i) sh_out[i] = f32_to_bf16(0.25f * std::sin((float)i * 0.17f));
        for (uint32_t t = 0; t < T; ++t) sh_gl[t] = f32_to_bf16(0.5f - (float)t);

        const uint32_t E_small = 16; // test NVFP4 MoE on E_small=16 experts
        std::vector<uint8_t> wg(E_small * inter * (D / 2)), wg_sc(E_small * inter * (D / 16));
        std::vector<uint8_t> wu(E_small * inter * (D / 2)), wu_sc(E_small * inter * (D / 16));
        std::vector<uint8_t> wd(E_small * D * (inter / 2)), wd_sc(E_small * D * (inter / 16));
        std::vector<float> wg_gs(E_small), wu_gs(E_small), wd_gs(E_small);
        for (size_t i = 0; i < wg.size(); ++i) { wg[i] = (uint8_t)((i * 37 + 11) & 0xFF); wu[i] = (uint8_t)((i * 53 + 7) & 0xFF); }
        for (size_t i = 0; i < wg_sc.size(); ++i) { wg_sc[i] = 0x30; wu_sc[i] = 0x34; } // 0.5 and 0.75 in E4M3
        for (size_t i = 0; i < wd.size(); ++i) wd[i] = (uint8_t)((i * 29 + 5) & 0xFF);
        for (size_t i = 0; i < wd_sc.size(); ++i) wd_sc[i] = 0x28; // 0.25 in E4M3
        for (uint32_t e = 0; e < E_small; ++e) { wg_gs[e] = 0.05f; wu_gs[e] = 0.04f; wd_gs[e] = 0.06f; }

        auto b_rl = g_ctx.buf(rlogits.size() * 2, rlogits.data());
        auto b_ids = g_ctx.buf(T * K * 4);
        auto b_wts = g_ctx.buf(T * K * 4);
        struct { uint32_t E; uint32_t K; uint32_t norm; } rtp{E, K, 1u};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_router];
        [e setBuffer:b_rl offset:0 atIndex:0]; [e setBuffer:b_ids offset:0 atIndex:1];
        [e setBuffer:b_wts offset:0 atIndex:2]; [e setBytes:&rtp length:sizeof(rtp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const int32_t* g_ids = (const int32_t*)b_ids.contents;
        const float* g_wts = (const float*)b_wts.contents;
        for (uint32_t t = 0; t < T; ++t) {
            float sum_w = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                EXPECT_TRUE(g_ids[t * K + k] >= 0 && g_ids[t * K + k] < (int32_t)E);
                sum_w += g_wts[t * K + k];
            }
            EXPECT_TRUE(std::fabs(sum_w - 1.0f) < 1e-4f);
        }

        // Now test NVFP4 MoE + gated shared add with explicit topk_ids in [0..E_small)
        std::vector<int32_t> tids(T * K);
        std::vector<float> twts(T * K, 1.0f / (float)K);
        for (uint32_t i = 0; i < T * K; ++i) tids[i] = (int32_t)((i * 3 + 1) % E_small);
        auto b_x = g_ctx.buf(hx.size() * 2, hx.data());
        auto b_tids = g_ctx.buf(tids.size() * 4, tids.data());
        auto b_twts = g_ctx.buf(twts.size() * 4, twts.data());
        auto b_wg = g_ctx.buf(wg.size(), wg.data()); auto b_wgsc = g_ctx.buf(wg_sc.size(), wg_sc.data()); auto b_wggs = g_ctx.buf(wg_gs.size() * 4, wg_gs.data());
        auto b_wu = g_ctx.buf(wu.size(), wu.data()); auto b_wusc = g_ctx.buf(wu_sc.size(), wu_sc.data()); auto b_wugs = g_ctx.buf(wu_gs.size() * 4, wu_gs.data());
        auto b_wd = g_ctx.buf(wd.size(), wd.data()); auto b_wdsc = g_ctx.buf(wd_sc.size(), wd_sc.data()); auto b_wdgs = g_ctx.buf(wd_gs.size() * 4, wd_gs.data());
        auto b_act = g_ctx.buf(T * K * inter * 2);
        auto b_mo = g_ctx.buf(T * D * 2);
        auto b_sho = g_ctx.buf(sh_out.size() * 2, sh_out.data());
        auto b_shg = g_ctx.buf(sh_gl.size() * 2, sh_gl.data());
        struct { uint32_t D; uint32_t inter; uint32_t K; uint32_t e_count; } mp{D, inter, K, E_small};
        struct { uint32_t T; uint32_t D; } asp{T, D};

        cb = [g_ctx.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_moe_gu];
        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_tids offset:0 atIndex:1];
        [e setBuffer:b_wg offset:0 atIndex:2]; [e setBuffer:b_wgsc offset:0 atIndex:3]; [e setBuffer:b_wggs offset:0 atIndex:4];
        [e setBuffer:b_wu offset:0 atIndex:5]; [e setBuffer:b_wusc offset:0 atIndex:6]; [e setBuffer:b_wugs offset:0 atIndex:7];
        [e setBuffer:b_act offset:0 atIndex:8]; [e setBytes:&mp length:sizeof(mp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_moe_down];
        [e setBuffer:b_act offset:0 atIndex:0]; [e setBuffer:b_tids offset:0 atIndex:1]; [e setBuffer:b_twts offset:0 atIndex:2];
        [e setBuffer:b_wd offset:0 atIndex:3]; [e setBuffer:b_wdsc offset:0 atIndex:4]; [e setBuffer:b_wdgs offset:0 atIndex:5];
        [e setBuffer:b_mo offset:0 atIndex:6]; [e setBytes:&mp length:sizeof(mp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(T, (D + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_add_sh];
        [e setBuffer:b_mo offset:0 atIndex:0]; [e setBuffer:b_sho offset:0 atIndex:1]; [e setBuffer:b_shg offset:0 atIndex:2];
        [e setBytes:&asp length:sizeof(asp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        // Also verify 2-row NVFP4 MoE kernels match 1-row kernels tightly
        auto b_act2 = g_ctx.buf(T * K * inter * 2);
        auto b_mo2 = g_ctx.buf(T * D * 2);
        cb = [g_ctx.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_moe_gu2];
        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_tids offset:0 atIndex:1];
        [e setBuffer:b_wg offset:0 atIndex:2]; [e setBuffer:b_wgsc offset:0 atIndex:3]; [e setBuffer:b_wggs offset:0 atIndex:4];
        [e setBuffer:b_wu offset:0 atIndex:5]; [e setBuffer:b_wusc offset:0 atIndex:6]; [e setBuffer:b_wugs offset:0 atIndex:7];
        [e setBuffer:b_act2 offset:0 atIndex:8]; [e setBytes:&mp length:sizeof(mp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(T * K, (inter + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_moe_down2];
        [e setBuffer:b_act2 offset:0 atIndex:0]; [e setBuffer:b_tids offset:0 atIndex:1]; [e setBuffer:b_twts offset:0 atIndex:2];
        [e setBuffer:b_wd offset:0 atIndex:3]; [e setBuffer:b_wdsc offset:0 atIndex:4]; [e setBuffer:b_wdgs offset:0 atIndex:5];
        [e setBuffer:b_mo2 offset:0 atIndex:6]; [e setBytes:&mp length:sizeof(mp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(T, (D + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:p_add_sh];
        [e setBuffer:b_mo2 offset:0 atIndex:0]; [e setBuffer:b_sho offset:0 atIndex:1]; [e setBuffer:b_shg offset:0 atIndex:2];
        [e setBytes:&asp length:sizeof(asp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((T * D + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        {
            const uint16_t* g_mo1 = (const uint16_t*)b_mo.contents;
            const uint16_t* g_mo2 = (const uint16_t*)b_mo2.contents;
            for (uint32_t i = 0; i < T * D; ++i) {
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_mo1[i]) - bf16_to_f32(g_mo2[i])) < 1e-2f);
            }
        }

        const uint16_t* g_mo = (const uint16_t*)b_mo.contents;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> out_ref(D, 0.0f);
            for (uint32_t k = 0; k < K; ++k) {
                int ex = tids[t * K + k];
                std::vector<float> act(inter);
                for (uint32_t r = 0; r < inter; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (uint32_t g = 0; g < D / 16; ++g) {
                        float sg = e4m3_ref(wg_sc[(ex * inter + r) * (D / 16) + g]);
                        float su = e4m3_ref(wu_sc[(ex * inter + r) * (D / 16) + g]);
                        float lg = 0.0f, lu = 0.0f;
                        for (uint32_t b = 0; b < 8; ++b) {
                            uint8_t bg = wg[(ex * inter + r) * (D / 2) + g * 8 + b];
                            uint8_t bu = wu[(ex * inter + r) * (D / 2) + g * 8 + b];
                            float x0 = bf16_to_f32(hx[t * D + g * 16 + b * 2]);
                            float x1 = bf16_to_f32(hx[t * D + g * 16 + b * 2 + 1]);
                            lg += x0 * kE2M1[bg & 0xF] + x1 * kE2M1[(bg >> 4) & 0xF];
                            lu += x0 * kE2M1[bu & 0xF] + x1 * kE2M1[(bu >> 4) & 0xF];
                        }
                        ag += lg * sg;
                        au += lu * su;
                    }
                    act[r] = bf16_to_f32(f32_to_bf16(silu_f(ag * wg_gs[ex]) * (au * wu_gs[ex])));
                }
                for (uint32_t d = 0; d < D; ++d) {
                    float ad = 0.0f;
                    for (uint32_t g = 0; g < inter / 16; ++g) {
                        float sd = e4m3_ref(wd_sc[(ex * D + d) * (inter / 16) + g]);
                        float ld = 0.0f;
                        for (uint32_t b = 0; b < 8; ++b) {
                            uint8_t bd = wd[(ex * D + d) * (inter / 2) + g * 8 + b];
                            ld += act[g * 16 + b * 2] * kE2M1[bd & 0xF] + act[g * 16 + b * 2 + 1] * kE2M1[(bd >> 4) & 0xF];
                        }
                        ad += ld * sd;
                    }
                    out_ref[d] += (ad * wd_gs[ex]) * twts[t * K + k];
                }
            }
            float sg_gate = sig_f(bf16_to_f32(sh_gl[t]));
            for (uint32_t d = 0; d < D; ++d) {
                float ref = bf16_to_f32(f32_to_bf16(out_ref[d])) + sg_gate * bf16_to_f32(sh_out[t * D + d]);
                EXPECT_TRUE(std::fabs(bf16_to_f32(g_mo[t * D + d]) - ref) < 3e-2f);
            }
        }

        // Two-stage argmax with tie-breaking
        const uint32_t V = 10000;
        std::vector<uint16_t> logits(V, f32_to_bf16(-1.0f));
        logits[3456] = f32_to_bf16(7.5f);
        logits[7890] = f32_to_bf16(7.5f); // tie: lower index 3456 must win
        auto b_lg = g_ctx.buf(V * 2, logits.data());
        auto b_pv = g_ctx.buf(256 * 4);
        auto b_pi = g_ctx.buf(256 * 4);
        auto b_ai = g_ctx.buf(4);
        struct { uint32_t V; uint32_t nb; } amp{V, 256u};
        cb = [g_ctx.q commandBuffer];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_am1];
        [e setBuffer:b_lg offset:0 atIndex:0]; [e setBuffer:b_pv offset:0 atIndex:1];
        [e setBuffer:b_pi offset:0 atIndex:2]; [e setBytes:&amp length:sizeof(amp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:p_am2];
        [e setBuffer:b_pv offset:0 atIndex:0]; [e setBuffer:b_pi offset:0 atIndex:1];
        [e setBuffer:b_ai offset:0 atIndex:2]; [e setBytes:&amp length:sizeof(amp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        EXPECT_TRUE(((const int32_t*)b_ai.contents)[0] == 3456);
    }
}

static void test_qwen4_nvme_ple_bit_exact_parity() {
    auto p_ple_lookup = g_ctx.pso("qwen4_ple_ngram_lookup_kernel");
    auto p_ple_dequant = g_ctx.pso("qwen4_ple_dequant_staged_kernel");
    auto p_ple_hist = g_ctx.pso("qwen4_ple_update_hist_kernel");
    EXPECT_TRUE(p_ple_lookup != nil && p_ple_dequant != nil && p_ple_hist != nil);

    // Build 4 synthetic FP8 n-gram shards (64 rows x 128 dims each = 256 total rows)
    // and write them into a real temporary safetensors file so SafetensorsFile::pread_slice is exercised end-to-end.
    const int num_shards = 4;
    const int64_t rows_per_shard = 64;
    const size_t shard_bytes = static_cast<size_t>(rows_per_shard) * 128u;
    const int32_t eos_token_id = 248044;
    const float weight_scale = 0.03125f * 1.37f;

    std::vector<std::vector<uint8_t>> shards(num_shards, std::vector<uint8_t>(shard_bytes));
    for (int s = 0; s < num_shards; ++s) {
        for (size_t i = 0; i < shard_bytes; ++i) {
            // Cover all 256 FP8 E4M3 bit patterns (including 0x7F/0xFF NaN, +/-0.0, subnormals, max 448)
            shards[s][i] = static_cast<uint8_t>((s * 67u + i * 29u + (i / 128u) * 13u) & 0xFFu);
        }
    }

    std::string tmp_path = "/tmp/warpgrid_test_q4_nvme_ple_" + std::to_string((int)getpid()) + ".safetensors";
    {
        std::string hdr = "{";
        size_t cur_off = 0;
        for (int s = 0; s < num_shards; ++s) {
            if (s > 0) hdr += ",";
            hdr += "\"shard_" + std::to_string(s) + "\":{\"dtype\":\"F8_E4M3\",\"shape\":[64,128],\"data_offsets\":[" +
                   std::to_string(cur_off) + "," + std::to_string(cur_off + shard_bytes) + "]}";
            cur_off += shard_bytes;
        }
        hdr += "}";
        std::ofstream f(tmp_path, std::ios::binary);
        EXPECT_TRUE(f.good());
        uint64_t hlen = static_cast<uint64_t>(hdr.size());
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (int s = 0; s < num_shards; ++s) {
            f.write(reinterpret_cast<const char*>(shards[s].data()), static_cast<std::streamsize>(shard_bytes));
        }
    }

    SafetensorsFile st;
    st.open(tmp_path);

    // Large 64-bit multipliers that trigger negative signed 64-bit hashes
    int64_t mult[3] = {
        static_cast<int64_t>(0x9E3779B97F4A7C15ULL),
        static_cast<int64_t>(0xBF58476D1CE4E5B9ULL),
        static_cast<int64_t>(0x94D049BB133111EBULL)
    };
    int64_t head_vs[16];
    int64_t head_off[16];
    int64_t off_acc = 0;
    for (int h = 0; h < 16; ++h) {
        head_vs[h] = 16; // 16 * 16 = 256 total rows across 4 shards
        head_off[h] = off_acc;
        off_acc += head_vs[h];
    }

    // Upload resident GPU buffers
    std::vector<id<MTLBuffer>> shard_bufs(num_shards);
    std::vector<__unsafe_unretained id<MTLResource>> shard_res(num_shards);
    auto b_shard_ptrs = g_ctx.buf(sizeof(uint64_t) * num_shards);
    uint64_t* ptr_tbl = static_cast<uint64_t*>(b_shard_ptrs.contents);
    for (int s = 0; s < num_shards; ++s) {
        shard_bufs[s] = g_ctx.buf(shard_bytes, shards[s].data());
        shard_res[s] = shard_bufs[s];
        ptr_tbl[s] = shard_bufs[s].gpuAddress;
    }
    auto b_mult = g_ctx.buf(sizeof(mult), mult);
    auto b_hvs = g_ctx.buf(sizeof(head_vs), head_vs);
    auto b_hoff = g_ctx.buf(sizeof(head_off), head_off);

    int64_t init_hist[2] = {eos_token_id, eos_token_id};
    auto b_hist_res = g_ctx.buf(sizeof(init_hist), init_hist);
    auto b_hist_nvme = g_ctx.buf(sizeof(init_hist), init_hist);

    // Run 2 consecutive chunks: Chunk 0 = prefill (T=5 with mid-chunk EOS), Chunk 1 = decode (T=1)
    std::vector<std::vector<int32_t>> chunks = {
        {12345, 67890, eos_token_id, 42, 99999},
        {54321}
    };

    for (const auto& chunk : chunks) {
        const uint32_t T = static_cast<uint32_t>(chunk.size());
        auto b_toks = g_ctx.buf(sizeof(int32_t) * T, chunk.data());
        auto b_out_res = g_ctx.buf(sizeof(uint16_t) * T * 2048u);
        auto b_out_nvme = g_ctx.buf(sizeof(uint16_t) * T * 2048u);
        auto b_staged = g_ctx.buf(static_cast<size_t>(T) * 2048u);

        // Path A: Resident Metal GPU qwen4_ple_ngram_lookup_kernel + history update
        struct { uint32_t T; int32_t eos; int64_t rps; float ws; } lp{T, eos_token_id, rows_per_shard, weight_scale};
        struct { uint32_t T; } hp{T};
        {
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e useResources:shard_res.data() count:shard_res.size() usage:MTLResourceUsageRead];
            [e setComputePipelineState:p_ple_lookup];
            [e setBuffer:b_toks offset:0 atIndex:0];
            [e setBuffer:b_hist_res offset:0 atIndex:1];
            [e setBuffer:b_mult offset:0 atIndex:2];
            [e setBuffer:b_hvs offset:0 atIndex:3];
            [e setBuffer:b_hoff offset:0 atIndex:4];
            [e setBuffer:b_shard_ptrs offset:0 atIndex:5];
            [e setBuffer:b_out_res offset:0 atIndex:6];
            [e setBytes:&lp length:sizeof(lp) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(T, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [e setComputePipelineState:p_ple_hist];
            [e setBuffer:b_toks offset:0 atIndex:0];
            [e setBuffer:b_hist_res offset:0 atIndex:1];
            [e setBytes:&hp length:sizeof(hp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
        }

        // Path B: NVMe pread() -> staging MTLBuffer -> qwen4_ple_dequant_staged_kernel + history update
        const int64_t* hist_nvme = static_cast<const int64_t*>(b_hist_nvme.contents);
        uint8_t* staged_ptr = static_cast<uint8_t*>(b_staged.contents);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < 16u; ++h) {
                auto loc = ink::qwen4_ple_ngram_locate(
                    chunk.data(), hist_nvme, mult, head_vs, head_off,
                    eos_token_id, rows_per_shard, t, h);
                EXPECT_TRUE(loc.shard >= 0 && loc.shard < num_shards);
                st.pread_slice("shard_" + std::to_string(loc.shard),
                               static_cast<size_t>(loc.local_row) * 128u,
                               staged_ptr + (static_cast<size_t>(t) * 16u + static_cast<size_t>(h)) * 128u,
                               128u);
            }
        }
        {
            struct { uint32_t n; float ws; } dp{T * 2048u, weight_scale};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_ple_dequant];
            [e setBuffer:b_staged offset:0 atIndex:0];
            [e setBuffer:b_out_nvme offset:0 atIndex:1];
            [e setBytes:&dp length:sizeof(dp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake((T * 2048u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [e setComputePipelineState:p_ple_hist];
            [e setBuffer:b_toks offset:0 atIndex:0];
            [e setBuffer:b_hist_nvme offset:0 atIndex:1];
            [e setBytes:&hp length:sizeof(hp) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [e endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
        }

        // Path C: Pure CPU FP8->BF16 dequantization from the same staged bytes
        std::vector<uint16_t> cpu_out(static_cast<size_t>(T) * 2048u);
        ink::qwen4_ple_dequant_fp8_to_bf16(staged_ptr, cpu_out.data(), cpu_out.size(), weight_scale);

        // Verify 100% bit-exact BF16 equality across Path A (resident GPU), Path B (NVMe+Metal), and Path C (CPU)
        const uint16_t* g_res = static_cast<const uint16_t*>(b_out_res.contents);
        const uint16_t* g_nvme = static_cast<const uint16_t*>(b_out_nvme.contents);
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            EXPECT_TRUE(g_res[i] == g_nvme[i]);
            EXPECT_TRUE(g_res[i] == cpu_out[i]);
        }
        // Verify token history matches identically
        const int64_t* hr = static_cast<const int64_t*>(b_hist_res.contents);
        const int64_t* hn = static_cast<const int64_t*>(b_hist_nvme.contents);
        EXPECT_TRUE(hr[0] == hn[0] && hr[1] == hn[1]);
    }

    st.close_all();
    ::unlink(tmp_path.c_str());
}

static void test_qwen4_moe_q2_parity() {
    auto p_q2_gu = g_ctx.pso("qwen4_moe_q2_gate_up_kernel");
    auto p_q2_dn = g_ctx.pso("qwen4_moe_q2_down_kernel");
    auto p_lin_nv = g_ctx.pso("qwen4_linear_nvfp4_kernel");
    auto p_emb_nv = g_ctx.pso("qwen4_embed_nvfp4_kernel");

    static constexpr float kQ2Lm[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_int_distribution<int> ufp8(8, 110); // positive E4M3 codes

    // 1. Q2_G32_SYM_FP8 MoE gate_up + down parity against CPU FP32 reference
    {
        const uint32_t T = 3, D = 128, inter = 64, E = 12, K = 4;
        std::vector<uint16_t> x_bf(T * D);
        std::vector<float> x_f(T * D);
        for (size_t i = 0; i < x_bf.size(); ++i) {
            x_bf[i] = f32_to_bf16(uf(rng));
            x_f[i] = bf16_to_f32(x_bf[i]);
        }
        std::vector<int32_t> topk_ids = {
            0, 3, 7, 11,
            2, 5, 8, 10,
            1, 4, 6, 9
        };
        std::vector<float> topk_w(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            float s = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                topk_w[t * K + k] = 0.2f + 0.1f * float(k + 1) + 0.05f * float(t);
                s += topk_w[t * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) topk_w[t * K + k] /= s;
        }

        std::vector<uint8_t> wg(E * inter * (D / 4)), wu(E * inter * (D / 4)), wd(E * D * (inter / 4));
        std::vector<uint8_t> wg_sc(E * inter * (D / 32)), wu_sc(E * inter * (D / 32)), wd_sc(E * D * (inter / 32));
        std::vector<float> wg_gs(E), wu_gs(E), wd_gs(E);
        for (auto& b : wg) b = (uint8_t)ubyte(rng);
        for (auto& b : wu) b = (uint8_t)ubyte(rng);
        for (auto& b : wd) b = (uint8_t)ubyte(rng);
        for (auto& b : wg_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wu_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wd_sc) b = (uint8_t)ufp8(rng);
        for (uint32_t e = 0; e < E; ++e) {
            wg_gs[e] = 0.01f + 0.002f * float(e);
            wu_gs[e] = 0.012f + 0.0015f * float(e);
            wd_gs[e] = 0.009f + 0.001f * float(e);
        }

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_ids = g_ctx.buf(topk_ids.size() * sizeof(int32_t), topk_ids.data());
        auto b_wts = g_ctx.buf(topk_w.size() * sizeof(float), topk_w.data());
        auto b_wg = g_ctx.buf(wg.size(), wg.data());
        auto b_wg_sc = g_ctx.buf(wg_sc.size(), wg_sc.data());
        auto b_wg_gs = g_ctx.buf(wg_gs.size() * sizeof(float), wg_gs.data());
        auto b_wu = g_ctx.buf(wu.size(), wu.data());
        auto b_wu_sc = g_ctx.buf(wu_sc.size(), wu_sc.data());
        auto b_wu_gs = g_ctx.buf(wu_gs.size() * sizeof(float), wu_gs.data());
        auto b_wd = g_ctx.buf(wd.size(), wd.data());
        auto b_wd_sc = g_ctx.buf(wd_sc.size(), wd_sc.data());
        auto b_wd_gs = g_ctx.buf(wd_gs.size() * sizeof(float), wd_gs.data());
        auto b_act = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_out = g_ctx.buf(sizeof(uint16_t) * T * D);

        struct Q4MoeParams { uint32_t D, inter, K, e_count; } mp{D, inter, K, E};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q2_gu];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wg offset:0 atIndex:2];
        [enc setBuffer:b_wg_sc offset:0 atIndex:3];
        [enc setBuffer:b_wg_gs offset:0 atIndex:4];
        [enc setBuffer:b_wu offset:0 atIndex:5];
        [enc setBuffer:b_wu_sc offset:0 atIndex:6];
        [enc setBuffer:b_wu_gs offset:0 atIndex:7];
        [enc setBuffer:b_act offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_q2_dn];
        [enc setBuffer:b_act offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBuffer:b_wd offset:0 atIndex:3];
        [enc setBuffer:b_wd_sc offset:0 atIndex:4];
        [enc setBuffer:b_wd_gs offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        // CPU FP32 reference
        std::vector<float> act_ref(T * K * inter, 0.0f);
        for (uint32_t tk = 0; tk < T * K; ++tk) {
            uint32_t t = tk / K;
            int e = topk_ids[tk];
            for (uint32_t r = 0; r < inter; ++r) {
                float ag = 0.0f, au = 0.0f;
                for (uint32_t c = 0; c < D; ++c) {
                    size_t w_idx = ((size_t)e * inter + r) * (D / 4) + (c / 4);
                    size_t sc_idx = ((size_t)e * inter + r) * (D / 32) + (c / 32);
                    uint32_t sh = (c & 3u) * 2u;
                    float gv = kQ2Lm[(wg[w_idx] >> sh) & 3u] * ink::qwen4_fp8_e4m3_to_f32(wg_sc[sc_idx]) * wg_gs[e];
                    float uv = kQ2Lm[(wu[w_idx] >> sh) & 3u] * ink::qwen4_fp8_e4m3_to_f32(wu_sc[sc_idx]) * wu_gs[e];
                    ag += x_f[t * D + c] * gv;
                    au += x_f[t * D + c] * uv;
                }
                float silu_g = ag / (1.0f + std::exp(-ag));
                act_ref[tk * inter + r] = bf16_to_f32(f32_to_bf16(silu_g * au));
            }
        }
        std::vector<float> out_ref(T * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float tot = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t tk = t * K + k;
                    int e = topk_ids[tk];
                    float acc = 0.0f;
                    for (uint32_t r = 0; r < inter; ++r) {
                        size_t w_idx = ((size_t)e * D + d) * (inter / 4) + (r / 4);
                        size_t sc_idx = ((size_t)e * D + d) * (inter / 32) + (r / 32);
                        uint32_t sh = (r & 3u) * 2u;
                        float dv = kQ2Lm[(wd[w_idx] >> sh) & 3u] * ink::qwen4_fp8_e4m3_to_f32(wd_sc[sc_idx]) * wd_gs[e];
                        acc += act_ref[tk * inter + r] * dv;
                    }
                    tot += acc * topk_w[tk];
                }
                out_ref[t * D + d] = tot;
            }
        }

        const uint16_t* gpu_out = static_cast<const uint16_t*>(b_out.contents);
        float max_rel = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            float gv = bf16_to_f32(gpu_out[i]);
            float rel = std::fabs(gv - out_ref[i]) / std::max(1.0f, std::fabs(out_ref[i]));
            max_rel = std::max(max_rel, rel);
        }
        EXPECT_TRUE(max_rel < 2e-2f);
    }

    // 2. NVFP4 dense linear (BF16 + FP32 output) and NVFP4 embed lookup parity
    {
        const uint32_t M = 3, N = 48, K = 128;
        std::vector<uint16_t> x_bf(M * K);
        std::vector<float> x_f(M * K);
        for (size_t i = 0; i < x_bf.size(); ++i) {
            x_bf[i] = f32_to_bf16(uf(rng));
            x_f[i] = bf16_to_f32(x_bf[i]);
        }
        std::vector<uint8_t> w(N * (K / 2)), w_sc(N * (K / 16));
        for (auto& b : w) b = (uint8_t)ubyte(rng);
        for (auto& b : w_sc) b = (uint8_t)ufp8(rng);
        const float gs = 0.005f;

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_w = g_ctx.buf(w.size(), w.data());
        auto b_wsc = g_ctx.buf(w_sc.size(), w_sc.data());
        auto b_ybf = g_ctx.buf(sizeof(uint16_t) * M * N);
        auto b_yf32 = g_ctx.buf(sizeof(float) * M * N);

        struct LinParams { uint32_t M, N, K, out_fp32; float gscale; };
        LinParams p_bf{M, N, K, 0u, gs};
        LinParams p_f32{M, N, K, 1u, gs};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_lin_nv];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_w offset:0 atIndex:1];
        [enc setBuffer:b_wsc offset:0 atIndex:2];
        [enc setBuffer:b_ybf offset:0 atIndex:3];
        [enc setBuffer:b_yf32 offset:0 atIndex:4];
        [enc setBytes:&p_bf length:sizeof(p_bf) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setBytes:&p_f32 length:sizeof(p_f32) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* g_bf = static_cast<const uint16_t*>(b_ybf.contents);
        const float* g_f32 = static_cast<const float*>(b_yf32.contents);
        float max_diff_f32 = 0.0f, max_diff_bf = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    uint8_t byte = w[(size_t)n * (K / 2) + (k / 2)];
                    uint32_t nib = (k & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                    float sc = ink::qwen4_fp8_e4m3_to_f32(w_sc[(size_t)n * (K / 16) + (k / 16)]) * gs;
                    ref += x_f[m * K + k] * (kE2M1[nib] * sc);
                }
                max_diff_f32 = std::max(max_diff_f32, std::fabs(g_f32[m * N + n] - ref));
                max_diff_bf = std::max(max_diff_bf, std::fabs(bf16_to_f32(g_bf[m * N + n]) - ref));
            }
        }
        EXPECT_TRUE(max_diff_f32 < 1e-3f);
        EXPECT_TRUE(max_diff_bf < 2e-2f);

        // NVFP4 embed lookup test reusing w as [V=N, D=K]
        std::vector<int32_t> toks = {0, 17, 47};
        auto b_toks = g_ctx.buf(toks.size() * sizeof(int32_t), toks.data());
        auto b_eout = g_ctx.buf(sizeof(uint16_t) * toks.size() * K);
        struct EmbParams { uint32_t T, D; float gscale; } ep{(uint32_t)toks.size(), K, gs};
        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:p_emb_nv];
        [enc2 setBuffer:b_w offset:0 atIndex:0];
        [enc2 setBuffer:b_wsc offset:0 atIndex:1];
        [enc2 setBuffer:b_toks offset:0 atIndex:2];
        [enc2 setBuffer:b_eout offset:0 atIndex:3];
        [enc2 setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc2 dispatchThreadgroups:MTLSizeMake((uint32_t(toks.size()) * K + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* ge = static_cast<const uint16_t*>(b_eout.contents);
        for (size_t t = 0; t < toks.size(); ++t) {
            uint32_t row = (uint32_t)toks[t];
            for (uint32_t d = 0; d < K; ++d) {
                uint8_t byte = w[(size_t)row * (K / 2) + (d / 2)];
                uint32_t nib = (d & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                float sc = ink::qwen4_fp8_e4m3_to_f32(w_sc[(size_t)row * (K / 16) + (d / 16)]) * gs;
                uint16_t ref_bf = f32_to_bf16(kE2M1[nib] * sc);
                EXPECT_TRUE(ge[t * K + d] == ref_bf);
            }
        }
    }
}

static void test_qwen4_moe_fp8_parity() {
    auto p_fp8_gu = g_ctx.pso("qwen4_moe_fp8_gate_up_kernel");
    auto p_fp8_dn = g_ctx.pso("qwen4_moe_fp8_down_kernel");
    auto p_fp8_gu_t1 = g_ctx.pso("qwen4_moe_fp8_gate_up_t1_kernel");
    auto p_fp8_dn_t1 = g_ctx.pso("qwen4_moe_fp8_down_t1_kernel");
    auto p_sort = g_ctx.pso("qwen4_moe_group_sort_kernel");
    auto p_sort_act = g_ctx.pso("qwen4_moe_group_sort_active_kernel");
    auto p_fp8_gu_dd = g_ctx.pso("qwen4_moe_fp8_gate_up_dedup_kernel");
    auto p_fp8_dn_dd = g_ctx.pso("qwen4_moe_fp8_down_dedup_kernel");
    auto p_fp8_gu_grp = g_ctx.pso("qwen4_moe_fp8_gate_up_grouped_kernel");
    auto p_fp8_dn_grp = g_ctx.pso("qwen4_moe_fp8_down_grouped_kernel");
    auto p_reduce = g_ctx.pso("qwen4_moe_down_reduce_kernel");

    auto fp8_e4m3_to_f32 = [](uint8_t b) -> float {
        uint32_t s = (b >> 7) & 1u;
        uint32_t e = (b >> 3) & 0xFu;
        uint32_t m = b & 7u;
        if (e == 15u && m == 7u) return 0.0f;
        float val = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                              : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
        return s ? -val : val;
    };
    auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

    std::mt19937 rng(484848);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ufp8(0, 255);
    std::uniform_real_distribution<float> usc(0.0003f, 0.0018f);

    const uint32_t D = 512, inter = 256, E = 8, K = 4;
    const uint32_t D_blk = D / 128u;
    const uint32_t inter_blk = inter / 128u;

    std::vector<uint8_t> wg((size_t)E * inter * D);
    std::vector<uint8_t> wu((size_t)E * inter * D);
    std::vector<uint8_t> wd((size_t)E * D * inter);
    std::vector<float> wg_sc((size_t)E * inter_blk * D_blk);
    std::vector<float> wu_sc((size_t)E * inter_blk * D_blk);
    std::vector<float> wd_sc((size_t)E * D_blk * inter_blk);
    for (auto& b : wg) { uint8_t v = (uint8_t)ufp8(rng); b = ((v & 0x7Fu) == 0x7Fu) ? 0x00u : v; }
    for (auto& b : wu) { uint8_t v = (uint8_t)ufp8(rng); b = ((v & 0x7Fu) == 0x7Fu) ? 0x00u : v; }
    for (auto& b : wd) { uint8_t v = (uint8_t)ufp8(rng); b = ((v & 0x7Fu) == 0x7Fu) ? 0x00u : v; }
    for (auto& s : wg_sc) s = usc(rng);
    for (auto& s : wu_sc) s = usc(rng);
    for (auto& s : wd_sc) s = usc(rng);
    std::vector<float> dummy_gs(E, 1.0f);

    auto b_wg = g_ctx.buf(wg.size(), wg.data());
    auto b_wg_sc = g_ctx.buf(wg_sc.size() * sizeof(float), wg_sc.data());
    auto b_wu = g_ctx.buf(wu.size(), wu.data());
    auto b_wu_sc = g_ctx.buf(wu_sc.size() * sizeof(float), wu_sc.data());
    auto b_wd = g_ctx.buf(wd.size(), wd.data());
    auto b_wd_sc = g_ctx.buf(wd_sc.size() * sizeof(float), wd_sc.data());
    auto b_gs = g_ctx.buf(dummy_gs.size() * sizeof(float), dummy_gs.data());

    auto compute_ref = [&](uint32_t T, const std::vector<float>& x_f,
                           const std::vector<int32_t>& ids, const std::vector<float>& wts) {
        std::vector<float> out((size_t)T * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t e = (uint32_t)ids[t * K + k];
                float rw = wts[t * K + k];
                std::vector<float> act(inter, 0.0f);
                for (uint32_t r = 0; r < inter; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    uint32_t rb = r >> 7;
                    for (uint32_t c = 0; c < D; ++c) {
                        uint32_t cb = c >> 7;
                        size_t widx = ((size_t)e * inter + r) * D + c;
                        size_t sidx = ((size_t)e * inter_blk + rb) * D_blk + cb;
                        float xv = x_f[t * D + c];
                        ag += fp8_e4m3_to_f32(wg[widx]) * wg_sc[sidx] * xv;
                        au += fp8_e4m3_to_f32(wu[widx]) * wu_sc[sidx] * xv;
                    }
                    act[r] = bf16_to_f32(f32_to_bf16(silu(ag) * au));
                }
                for (uint32_t d = 0; d < D; ++d) {
                    float ad = 0.0f;
                    uint32_t db = d >> 7;
                    for (uint32_t r = 0; r < inter; ++r) {
                        uint32_t rb = r >> 7;
                        size_t widx = ((size_t)e * D + d) * inter + r;
                        size_t sidx = ((size_t)e * D_blk + db) * inter_blk + rb;
                        ad += fp8_e4m3_to_f32(wd[widx]) * wd_sc[sidx] * act[r];
                    }
                    out[t * D + d] += ad * rw;
                }
            }
        }
        return out;
    };

    struct Q4MoeParams { uint32_t D, inter, K, e_count; } mp{D, inter, K, E};

    {
        const uint32_t T = 1;
        std::vector<uint16_t> x_bf(T * D);
        std::vector<float> x_f(T * D);
        for (size_t i = 0; i < x_bf.size(); ++i) {
            x_bf[i] = f32_to_bf16(uf(rng));
            x_f[i] = bf16_to_f32(x_bf[i]);
        }
        std::vector<int32_t> ids = {0, 2, 5, 7};
        std::vector<float> wts = {0.4f, 0.3f, 0.2f, 0.1f};
        auto ref = compute_ref(T, x_f, ids, wts);

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_ids = g_ctx.buf(ids.size() * sizeof(int32_t), ids.data());
        auto b_wts = g_ctx.buf(wts.size() * sizeof(float), wts.data());
        auto b_act = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_out = g_ctx.buf(sizeof(uint16_t) * T * D);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_fp8_gu_t1];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wg offset:0 atIndex:2];
        [enc setBuffer:b_wg_sc offset:0 atIndex:3];
        [enc setBuffer:b_gs offset:0 atIndex:4];
        [enc setBuffer:b_wu offset:0 atIndex:5];
        [enc setBuffer:b_wu_sc offset:0 atIndex:6];
        [enc setBuffer:b_gs offset:0 atIndex:7];
        [enc setBuffer:b_act offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(K, (inter + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_fp8_dn_t1];
        [enc setBuffer:b_act offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBuffer:b_wd offset:0 atIndex:3];
        [enc setBuffer:b_wd_sc offset:0 atIndex:4];
        [enc setBuffer:b_gs offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, (D + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* got = (const uint16_t*)b_out.contents;
        float max_rel = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            float err = std::fabs(bf16_to_f32(got[i]) - ref[i]);
            max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref[i])));
        }
        EXPECT_TRUE(max_rel < 2e-2f);
    }

    {
        const uint32_t T = 6;
        std::vector<uint16_t> x_bf(T * D);
        std::vector<float> x_f(T * D);
        for (size_t i = 0; i < x_bf.size(); ++i) {
            x_bf[i] = f32_to_bf16(uf(rng));
            x_f[i] = bf16_to_f32(x_bf[i]);
        }
        std::vector<int32_t> ids = {
            0, 1, 2, 3,
            0, 2, 4, 6,
            1, 3, 5, 7,
            0, 1, 4, 5,
            2, 3, 6, 7,
            0, 2, 5, 7
        };
        std::vector<float> wts(T * K, 0.25f);
        auto ref = compute_ref(T, x_f, ids, wts);

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_ids = g_ctx.buf(ids.size() * sizeof(int32_t), ids.data());
        auto b_wts = g_ctx.buf(wts.size() * sizeof(float), wts.data());
        auto b_act = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_out = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto b_off = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_cnt = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_stk = g_ctx.buf(sizeof(int32_t) * T * K);
        auto b_act_e = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_ind_gu = g_ctx.buf(sizeof(uint32_t) * 3);
        auto b_ind_dn = g_ctx.buf(sizeof(uint32_t) * 3);
        auto b_dtmp = g_ctx.buf(sizeof(uint16_t) * T * K * D);

        {
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_fp8_gu];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wg offset:0 atIndex:2];
            [enc setBuffer:b_wg_sc offset:0 atIndex:3];
            [enc setBuffer:b_gs offset:0 atIndex:4];
            [enc setBuffer:b_wu offset:0 atIndex:5];
            [enc setBuffer:b_wu_sc offset:0 atIndex:6];
            [enc setBuffer:b_gs offset:0 atIndex:7];
            [enc setBuffer:b_act offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fp8_dn];
            [enc setBuffer:b_act offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wts offset:0 atIndex:2];
            [enc setBuffer:b_wd offset:0 atIndex:3];
            [enc setBuffer:b_wd_sc offset:0 atIndex:4];
            [enc setBuffer:b_gs offset:0 atIndex:5];
            [enc setBuffer:b_out offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_out.contents;
            float max_rel = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                float err = std::fabs(bf16_to_f32(got[i]) - ref[i]);
                max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref[i])));
            }
            EXPECT_TRUE(max_rel < 2e-2f);
        }

        {
            struct SortActParams { uint32_t T, K, E, gu_y, dn_y; } sap{T, K, E, (inter + 3u) / 4u, (D + 15u) / 16u};
            struct ReduceParams { uint32_t T, D, K; } rp{T, D, K};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_sort_act];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_act_e offset:0 atIndex:4];
            [enc setBuffer:b_ind_gu offset:0 atIndex:5];
            [enc setBuffer:b_ind_dn offset:0 atIndex:6];
            [enc setBytes:&sap length:sizeof(sap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_fp8_gu_dd];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_act_e offset:0 atIndex:1];
            [enc setBuffer:b_off offset:0 atIndex:2];
            [enc setBuffer:b_cnt offset:0 atIndex:3];
            [enc setBuffer:b_stk offset:0 atIndex:4];
            [enc setBuffer:b_wg offset:0 atIndex:5];
            [enc setBuffer:b_wg_sc offset:0 atIndex:6];
            [enc setBuffer:b_gs offset:0 atIndex:7];
            [enc setBuffer:b_wu offset:0 atIndex:8];
            [enc setBuffer:b_wu_sc offset:0 atIndex:9];
            [enc setBuffer:b_gs offset:0 atIndex:10];
            [enc setBuffer:b_act offset:0 atIndex:11];
            [enc setBytes:&mp length:sizeof(mp) atIndex:12];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fp8_dn_dd];
            [enc setBuffer:b_act offset:0 atIndex:0];
            [enc setBuffer:b_act_e offset:0 atIndex:1];
            [enc setBuffer:b_off offset:0 atIndex:2];
            [enc setBuffer:b_cnt offset:0 atIndex:3];
            [enc setBuffer:b_stk offset:0 atIndex:4];
            [enc setBuffer:b_wts offset:0 atIndex:5];
            [enc setBuffer:b_wd offset:0 atIndex:6];
            [enc setBuffer:b_wd_sc offset:0 atIndex:7];
            [enc setBuffer:b_gs offset:0 atIndex:8];
            [enc setBuffer:b_dtmp offset:0 atIndex:9];
            [enc setBytes:&mp length:sizeof(mp) atIndex:10];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_reduce];
            [enc setBuffer:b_dtmp offset:0 atIndex:0];
            [enc setBuffer:b_out offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_out.contents;
            float max_rel = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                float err = std::fabs(bf16_to_f32(got[i]) - ref[i]);
                max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref[i])));
            }
            EXPECT_TRUE(max_rel < 2e-2f);
        }

        {
            struct SortParams { uint32_t T, K, E; } sp{T, K, E};
            struct ReduceParams { uint32_t T, D, K; } rp{T, D, K};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_sort];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_fp8_gu_grp];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_wg offset:0 atIndex:4];
            [enc setBuffer:b_wg_sc offset:0 atIndex:5];
            [enc setBuffer:b_gs offset:0 atIndex:6];
            [enc setBuffer:b_wu offset:0 atIndex:7];
            [enc setBuffer:b_wu_sc offset:0 atIndex:8];
            [enc setBuffer:b_gs offset:0 atIndex:9];
            [enc setBuffer:b_act offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(E, (inter + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fp8_dn_grp];
            [enc setBuffer:b_act offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_wts offset:0 atIndex:4];
            [enc setBuffer:b_wd offset:0 atIndex:5];
            [enc setBuffer:b_wd_sc offset:0 atIndex:6];
            [enc setBuffer:b_gs offset:0 atIndex:7];
            [enc setBuffer:b_dtmp offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(E, (D + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_reduce];
            [enc setBuffer:b_dtmp offset:0 atIndex:0];
            [enc setBuffer:b_out offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_out.contents;
            float max_rel = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                float err = std::fabs(bf16_to_f32(got[i]) - ref[i]);
                max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref[i])));
            }
            EXPECT_TRUE(max_rel < 2e-2f);
        }

        id<MTLFunction> fn_gu_mpp = [g_ctx.lib newFunctionWithName:@"qwen4_moe_fp8_gate_up_mpp64_kernel"];
        id<MTLFunction> fn_dn_mpp = [g_ctx.lib newFunctionWithName:@"qwen4_moe_fp8_down_mpp64_kernel"];
        if (fn_gu_mpp != nil && fn_dn_mpp != nil) {
            NSError* err = nil;
            id<MTLComputePipelineState> p_gu_mpp = [g_ctx.dev newComputePipelineStateWithFunction:fn_gu_mpp error:&err];
            id<MTLComputePipelineState> p_dn_mpp = [g_ctx.dev newComputePipelineStateWithFunction:fn_dn_mpp error:&err];
            EXPECT_TRUE(p_gu_mpp != nil && p_dn_mpp != nil);
            if (p_gu_mpp != nil && p_dn_mpp != nil) {
                struct SortParams { uint32_t T, K, E; } sp{T, K, E};
                struct ReduceParams { uint32_t T, D, K; } rp{T, D, K};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_sort];
                [enc setBuffer:b_ids offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_gu_mpp];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBuffer:b_wg offset:0 atIndex:4];
                [enc setBuffer:b_wg_sc offset:0 atIndex:5];
                [enc setBuffer:b_gs offset:0 atIndex:6];
                [enc setBuffer:b_wu offset:0 atIndex:7];
                [enc setBuffer:b_wu_sc offset:0 atIndex:8];
                [enc setBuffer:b_gs offset:0 atIndex:9];
                [enc setBuffer:b_act offset:0 atIndex:10];
                [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(E, (inter + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_dn_mpp];
                [enc setBuffer:b_act offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBuffer:b_wts offset:0 atIndex:4];
                [enc setBuffer:b_wd offset:0 atIndex:5];
                [enc setBuffer:b_wd_sc offset:0 atIndex:6];
                [enc setBuffer:b_gs offset:0 atIndex:7];
                [enc setBuffer:b_dtmp offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(E, (D + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_reduce];
                [enc setBuffer:b_dtmp offset:0 atIndex:0];
                [enc setBuffer:b_out offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* got = (const uint16_t*)b_out.contents;
                float max_rel = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    float err = std::fabs(bf16_to_f32(got[i]) - ref[i]);
                    max_rel = std::max(max_rel, err / std::max(1.0f, std::fabs(ref[i])));
                }
                EXPECT_TRUE(max_rel < 2e-2f);
            }
        }
    }
}

static void test_qwen4_moe_q3_parity() {
    auto p_q3_gu = g_ctx.pso("qwen4_moe_q3_gate_up_kernel");
    auto p_q3_dn = g_ctx.pso("qwen4_moe_q3_down_kernel");
    auto p_sort = g_ctx.pso("qwen4_moe_group_sort_kernel");
    auto p_q3_gu_grp = g_ctx.pso("qwen4_moe_q3_gate_up_grouped_kernel");
    auto p_q3_dn_grp = g_ctx.pso("qwen4_moe_q3_down_grouped_kernel");
    auto p_reduce = g_ctx.pso("qwen4_moe_down_reduce_kernel");

    static constexpr float kQ3Lm[8] = {
        -2.151946f, -1.343909f, -0.756005f, -0.245094f,
         0.245094f,  0.756005f,  1.343909f,  2.151946f
    };

    auto unpack_q3_code = [](const uint8_t* row_bytes, uint32_t c) -> uint32_t {
        uint32_t blk = c >> 3;
        uint32_t rem = c & 7u;
        size_t off = (size_t)blk * 3u;
        uint32_t v = (uint32_t)row_bytes[off] | ((uint32_t)row_bytes[off + 1u] << 8) | ((uint32_t)row_bytes[off + 2u] << 16);
        return (v >> (rem * 3u)) & 7u;
    };

    std::mt19937 rng(333333);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_int_distribution<int> ufp8(8, 110);

    // 1. Decode / general Q3_G32_SYM_FP8 MoE gate_up + down parity against CPU FP32 reference
    {
        const uint32_t T = 3, D = 128, inter = 64, E = 12, K = 4;
        std::vector<uint16_t> x_bf(T * D);
        std::vector<float> x_f(T * D);
        for (size_t i = 0; i < x_bf.size(); ++i) {
            x_bf[i] = f32_to_bf16(uf(rng));
            x_f[i] = bf16_to_f32(x_bf[i]);
        }
        std::vector<int32_t> topk_ids = {
            0, 3, 7, 11,
            2, 5, 8, 10,
            1, 4, 6, 9
        };
        std::vector<float> topk_w(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            float s = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                topk_w[t * K + k] = 0.2f + 0.1f * float(k + 1) + 0.05f * float(t);
                s += topk_w[t * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) topk_w[t * K + k] /= s;
        }

        const size_t wg_row = (size_t)(D / 8) * 3u;
        const size_t wd_row = (size_t)(inter / 8) * 3u;
        std::vector<uint8_t> wg(E * inter * wg_row), wu(E * inter * wg_row), wd(E * D * wd_row);
        std::vector<uint8_t> wg_sc(E * inter * (D / 32)), wu_sc(E * inter * (D / 32)), wd_sc(E * D * (inter / 32));
        std::vector<float> wg_gs(E), wu_gs(E), wd_gs(E);
        for (auto& b : wg) b = (uint8_t)ubyte(rng);
        for (auto& b : wu) b = (uint8_t)ubyte(rng);
        for (auto& b : wd) b = (uint8_t)ubyte(rng);
        for (auto& b : wg_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wu_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wd_sc) b = (uint8_t)ufp8(rng);
        for (uint32_t e = 0; e < E; ++e) {
            wg_gs[e] = 0.01f + 0.002f * float(e);
            wu_gs[e] = 0.012f + 0.0015f * float(e);
            wd_gs[e] = 0.009f + 0.001f * float(e);
        }

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_ids = g_ctx.buf(topk_ids.size() * sizeof(int32_t), topk_ids.data());
        auto b_wts = g_ctx.buf(topk_w.size() * sizeof(float), topk_w.data());
        auto b_wg = g_ctx.buf(wg.size(), wg.data());
        auto b_wg_sc = g_ctx.buf(wg_sc.size(), wg_sc.data());
        auto b_wg_gs = g_ctx.buf(wg_gs.size() * sizeof(float), wg_gs.data());
        auto b_wu = g_ctx.buf(wu.size(), wu.data());
        auto b_wu_sc = g_ctx.buf(wu_sc.size(), wu_sc.data());
        auto b_wu_gs = g_ctx.buf(wu_gs.size() * sizeof(float), wu_gs.data());
        auto b_wd = g_ctx.buf(wd.size(), wd.data());
        auto b_wd_sc = g_ctx.buf(wd_sc.size(), wd_sc.data());
        auto b_wd_gs = g_ctx.buf(wd_gs.size() * sizeof(float), wd_gs.data());
        auto b_act = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_out = g_ctx.buf(sizeof(uint16_t) * T * D);

        struct Q4MoeParams { uint32_t D, inter, K, e_count; } mp{D, inter, K, E};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q3_gu];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wg offset:0 atIndex:2];
        [enc setBuffer:b_wg_sc offset:0 atIndex:3];
        [enc setBuffer:b_wg_gs offset:0 atIndex:4];
        [enc setBuffer:b_wu offset:0 atIndex:5];
        [enc setBuffer:b_wu_sc offset:0 atIndex:6];
        [enc setBuffer:b_wu_gs offset:0 atIndex:7];
        [enc setBuffer:b_act offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_q3_dn];
        [enc setBuffer:b_act offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBuffer:b_wd offset:0 atIndex:3];
        [enc setBuffer:b_wd_sc offset:0 atIndex:4];
        [enc setBuffer:b_wd_gs offset:0 atIndex:5];
        [enc setBuffer:b_out offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        std::vector<float> act_ref(T * K * inter, 0.0f);
        for (uint32_t tk = 0; tk < T * K; ++tk) {
            uint32_t t = tk / K;
            int e = topk_ids[tk];
            for (uint32_t r = 0; r < inter; ++r) {
                float ag = 0.0f, au = 0.0f;
                const uint8_t* rg = wg.data() + ((size_t)e * inter + r) * wg_row;
                const uint8_t* ru = wu.data() + ((size_t)e * inter + r) * wg_row;
                for (uint32_t c = 0; c < D; ++c) {
                    size_t sc_idx = ((size_t)e * inter + r) * (D / 32) + (c / 32);
                    float gv = kQ3Lm[unpack_q3_code(rg, c)] * ink::qwen4_fp8_e4m3_to_f32(wg_sc[sc_idx]) * wg_gs[e];
                    float uv = kQ3Lm[unpack_q3_code(ru, c)] * ink::qwen4_fp8_e4m3_to_f32(wu_sc[sc_idx]) * wu_gs[e];
                    ag += x_f[t * D + c] * gv;
                    au += x_f[t * D + c] * uv;
                }
                float silu_g = ag / (1.0f + std::exp(-ag));
                act_ref[tk * inter + r] = bf16_to_f32(f32_to_bf16(silu_g * au));
            }
        }
        std::vector<float> out_ref(T * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float tot = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t tk = t * K + k;
                    int e = topk_ids[tk];
                    float acc = 0.0f;
                    const uint8_t* rd = wd.data() + ((size_t)e * D + d) * wd_row;
                    for (uint32_t r = 0; r < inter; ++r) {
                        size_t sc_idx = ((size_t)e * D + d) * (inter / 32) + (r / 32);
                        float dv = kQ3Lm[unpack_q3_code(rd, r)] * ink::qwen4_fp8_e4m3_to_f32(wd_sc[sc_idx]) * wd_gs[e];
                        acc += act_ref[tk * inter + r] * dv;
                    }
                    tot += acc * topk_w[tk];
                }
                out_ref[t * D + d] = tot;
            }
        }

        const uint16_t* gpu_out = static_cast<const uint16_t*>(b_out.contents);
        float max_rel = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            float gv = bf16_to_f32(gpu_out[i]);
            float rel = std::fabs(gv - out_ref[i]) / std::max(1.0f, std::fabs(out_ref[i]));
            max_rel = std::max(max_rel, rel);
        }
        EXPECT_TRUE(max_rel < 2e-2f);
    }

    // 2. Grouped & MPP64 Q3_G32_SYM_FP8 prefill parity against decode Q3 kernel (D=1024, inter=512)
    {
        const uint32_t T = 20, D = 1024, inter = 512, E = 8, K = 4;
        std::vector<uint16_t> x_bf(T * D);
        for (size_t i = 0; i < x_bf.size(); ++i) x_bf[i] = f32_to_bf16(uf(rng) * 0.25f);
        std::vector<int32_t> topk_ids(T * K);
        std::vector<float> topk_w(T * K);
        for (uint32_t t = 0; t < T; ++t) {
            float s = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                topk_ids[t * K + k] = (int32_t)((t + k * 2u) % E);
                topk_w[t * K + k] = 0.25f + 0.05f * float(k);
                s += topk_w[t * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) topk_w[t * K + k] /= s;
        }
        const size_t wg_row = (size_t)(D / 8) * 3u;
        const size_t wd_row = (size_t)(inter / 8) * 3u;
        std::vector<uint8_t> wg(E * inter * wg_row), wu(E * inter * wg_row), wd(E * D * wd_row);
        std::vector<uint8_t> wg_sc(E * inter * (D / 32)), wu_sc(E * inter * (D / 32)), wd_sc(E * D * (inter / 32));
        std::vector<float> wg_gs(E, 0.0025f), wu_gs(E, 0.0025f), wd_gs(E, 0.0025f);
        for (auto& b : wg) b = (uint8_t)ubyte(rng);
        for (auto& b : wu) b = (uint8_t)ubyte(rng);
        for (auto& b : wd) b = (uint8_t)ubyte(rng);
        for (auto& b : wg_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wu_sc) b = (uint8_t)ufp8(rng);
        for (auto& b : wd_sc) b = (uint8_t)ufp8(rng);

        auto b_x = g_ctx.buf(x_bf.size() * sizeof(uint16_t), x_bf.data());
        auto b_ids = g_ctx.buf(topk_ids.size() * sizeof(int32_t), topk_ids.data());
        auto b_wts = g_ctx.buf(topk_w.size() * sizeof(float), topk_w.data());
        auto b_wg = g_ctx.buf(wg.size(), wg.data());
        auto b_wg_sc = g_ctx.buf(wg_sc.size(), wg_sc.data());
        auto b_wg_gs = g_ctx.buf(wg_gs.size() * sizeof(float), wg_gs.data());
        auto b_wu = g_ctx.buf(wu.size(), wu.data());
        auto b_wu_sc = g_ctx.buf(wu_sc.size(), wu_sc.data());
        auto b_wu_gs = g_ctx.buf(wu_gs.size() * sizeof(float), wu_gs.data());
        auto b_wd = g_ctx.buf(wd.size(), wd.data());
        auto b_wd_sc = g_ctx.buf(wd_sc.size(), wd_sc.data());
        auto b_wd_gs = g_ctx.buf(wd_gs.size() * sizeof(float), wd_gs.data());
        auto b_act_ref = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_out_ref = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto b_act_grp = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_down_tmp = g_ctx.buf(sizeof(uint16_t) * T * K * D);
        auto b_out_grp = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto b_off = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_cnt = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_stk = g_ctx.buf(sizeof(int32_t) * T * K);

        struct Q4MoeParams { uint32_t D, inter, K, e_count; } mp{D, inter, K, E};
        struct Q4SortParams { uint32_t T, K, E; } sp{T, K, E};
        struct Q4RedParams { uint32_t T, D, K; } rp{T, D, K};

        // Run decode reference + grouped prefill
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_q3_gu];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wg offset:0 atIndex:2];
        [enc setBuffer:b_wg_sc offset:0 atIndex:3];
        [enc setBuffer:b_wg_gs offset:0 atIndex:4];
        [enc setBuffer:b_wu offset:0 atIndex:5];
        [enc setBuffer:b_wu_sc offset:0 atIndex:6];
        [enc setBuffer:b_wu_gs offset:0 atIndex:7];
        [enc setBuffer:b_act_ref offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(T * K, (inter + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_q3_dn];
        [enc setBuffer:b_act_ref offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBuffer:b_wd offset:0 atIndex:3];
        [enc setBuffer:b_wd_sc offset:0 atIndex:4];
        [enc setBuffer:b_wd_gs offset:0 atIndex:5];
        [enc setBuffer:b_out_ref offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_sort];
        [enc setBuffer:b_ids offset:0 atIndex:0];
        [enc setBuffer:b_off offset:0 atIndex:1];
        [enc setBuffer:b_cnt offset:0 atIndex:2];
        [enc setBuffer:b_stk offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_q3_gu_grp];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:b_off offset:0 atIndex:1];
        [enc setBuffer:b_cnt offset:0 atIndex:2];
        [enc setBuffer:b_stk offset:0 atIndex:3];
        [enc setBuffer:b_wg offset:0 atIndex:4];
        [enc setBuffer:b_wg_sc offset:0 atIndex:5];
        [enc setBuffer:b_wg_gs offset:0 atIndex:6];
        [enc setBuffer:b_wu offset:0 atIndex:7];
        [enc setBuffer:b_wu_sc offset:0 atIndex:8];
        [enc setBuffer:b_wu_gs offset:0 atIndex:9];
        [enc setBuffer:b_act_grp offset:0 atIndex:10];
        [enc setBytes:&mp length:sizeof(mp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(E, (inter + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_q3_dn_grp];
        [enc setBuffer:b_act_grp offset:0 atIndex:0];
        [enc setBuffer:b_off offset:0 atIndex:1];
        [enc setBuffer:b_cnt offset:0 atIndex:2];
        [enc setBuffer:b_stk offset:0 atIndex:3];
        [enc setBuffer:b_wts offset:0 atIndex:4];
        [enc setBuffer:b_wd offset:0 atIndex:5];
        [enc setBuffer:b_wd_sc offset:0 atIndex:6];
        [enc setBuffer:b_wd_gs offset:0 atIndex:7];
        [enc setBuffer:b_down_tmp offset:0 atIndex:8];
        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(E, (D + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:p_reduce];
        [enc setBuffer:b_down_tmp offset:0 atIndex:0];
        [enc setBuffer:b_out_grp offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* a_ref = static_cast<const uint16_t*>(b_act_ref.contents);
        const uint16_t* a_grp = static_cast<const uint16_t*>(b_act_grp.contents);
        float max_act_rel = 0.0f;
        for (size_t i = 0; i < (size_t)T * K * inter; ++i) {
            float r = bf16_to_f32(a_ref[i]);
            float g = bf16_to_f32(a_grp[i]);
            max_act_rel = std::max(max_act_rel, std::fabs(g - r) / std::max(1.0f, std::fabs(r)));
        }
        const uint16_t* o_ref = static_cast<const uint16_t*>(b_out_ref.contents);
        const uint16_t* o_grp = static_cast<const uint16_t*>(b_out_grp.contents);
        float max_rel = 0.0f;
        for (size_t i = 0; i < (size_t)T * D; ++i) {
            float r = bf16_to_f32(o_ref[i]);
            float g = bf16_to_f32(o_grp[i]);
            max_rel = std::max(max_rel, std::fabs(g - r) / std::max(1.0f, std::fabs(r)));
        }
        EXPECT_TRUE(max_act_rel < 2e-2f);
        EXPECT_TRUE(max_rel < 2e-2f);

        // If Metal 4 MPP64 Q3 kernels exist, test them too!
        id<MTLFunction> fn_gu_mpp = [g_ctx.lib newFunctionWithName:@"qwen4_moe_q3_gate_up_mpp64_kernel"];
        id<MTLFunction> fn_dn_mpp = [g_ctx.lib newFunctionWithName:@"qwen4_moe_q3_down_mpp64_kernel"];
        if (fn_gu_mpp != nil && fn_dn_mpp != nil) {
            NSError* err = nil;
            id<MTLComputePipelineState> p_gu_mpp = [g_ctx.dev newComputePipelineStateWithFunction:fn_gu_mpp error:&err];
            id<MTLComputePipelineState> p_dn_mpp = [g_ctx.dev newComputePipelineStateWithFunction:fn_dn_mpp error:&err];
            EXPECT_TRUE(p_gu_mpp != nil && p_dn_mpp != nil);

            auto b_out_mpp = g_ctx.buf(sizeof(uint16_t) * T * D);
            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:p_gu_mpp];
            [enc2 setBuffer:b_x offset:0 atIndex:0];
            [enc2 setBuffer:b_off offset:0 atIndex:1];
            [enc2 setBuffer:b_cnt offset:0 atIndex:2];
            [enc2 setBuffer:b_stk offset:0 atIndex:3];
            [enc2 setBuffer:b_wg offset:0 atIndex:4];
            [enc2 setBuffer:b_wg_sc offset:0 atIndex:5];
            [enc2 setBuffer:b_wg_gs offset:0 atIndex:6];
            [enc2 setBuffer:b_wu offset:0 atIndex:7];
            [enc2 setBuffer:b_wu_sc offset:0 atIndex:8];
            [enc2 setBuffer:b_wu_gs offset:0 atIndex:9];
            [enc2 setBuffer:b_act_grp offset:0 atIndex:10];
            [enc2 setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc2 dispatchThreadgroups:MTLSizeMake(E, (inter + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc2 setComputePipelineState:p_dn_mpp];
            [enc2 setBuffer:b_act_grp offset:0 atIndex:0];
            [enc2 setBuffer:b_off offset:0 atIndex:1];
            [enc2 setBuffer:b_cnt offset:0 atIndex:2];
            [enc2 setBuffer:b_stk offset:0 atIndex:3];
            [enc2 setBuffer:b_wts offset:0 atIndex:4];
            [enc2 setBuffer:b_wd offset:0 atIndex:5];
            [enc2 setBuffer:b_wd_sc offset:0 atIndex:6];
            [enc2 setBuffer:b_wd_gs offset:0 atIndex:7];
            [enc2 setBuffer:b_down_tmp offset:0 atIndex:8];
            [enc2 setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc2 dispatchThreadgroups:MTLSizeMake(E, (D + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc2 setComputePipelineState:p_reduce];
            [enc2 setBuffer:b_down_tmp offset:0 atIndex:0];
            [enc2 setBuffer:b_out_mpp offset:0 atIndex:1];
            [enc2 setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc2 dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));

            const uint16_t* o_mpp = static_cast<const uint16_t*>(b_out_mpp.contents);
            float max_rel_mpp = 0.0f;
            for (size_t i = 0; i < (size_t)T * D; ++i) {
                float r = bf16_to_f32(o_ref[i]);
                float g = bf16_to_f32(o_mpp[i]);
                max_rel_mpp = std::max(max_rel_mpp, std::fabs(g - r) / std::max(1.0f, std::fabs(r)));
            }
            EXPECT_TRUE(max_rel_mpp < 3e-2f);
        }
    }
}

static void test_qwen4_depth_first_vs_breadth_first_parity() {
    // Compare Breadth-First (3 chunks of m=16 through 2 layers: DeltaNet causal conv1d + gated delta rule +
    // Q3 1-token MoE GEMV) vs Depth-First (Layer 0 over all T=48 with grouped Q3 MoE, then Layer 1 over all
    // T=48 with grouped Q3 MoE). Verify hidden outputs, conv1d states, and SSM states match!
    const uint32_t T = 48u;
    const uint32_t chunk = 16u;
    const uint32_t D = 1024u;
    const uint32_t inter = 512u;
    const uint32_t E = 8u;
    const uint32_t K = 4u;
    const uint32_t lin_kh = 2u;
    const uint32_t lin_vh = 4u;
    const uint32_t lin_vdim = 128u;
    const uint32_t lin_conv_dim = lin_kh * lin_vdim * 2u + lin_vh * lin_vdim; // 1024
    const uint32_t conv_k = 4u;

    struct Q4CausalConvParamsLocal { uint32_t T; uint32_t dim; uint32_t kernel_size; };
    struct Q4DeltaRuleParamsLocal  { uint32_t T; uint32_t n_kh; uint32_t n_vh; uint32_t hd; };
    struct Q4MoeNvfp4ParamsLocal   { uint32_t D; uint32_t inter; uint32_t K; uint32_t e_count; };
    struct Q4MoeGroupSortParamsLocal { uint32_t T; uint32_t K; uint32_t E; };
    struct Q4MoeDownReduceParamsLocal { uint32_t T; uint32_t D; uint32_t K; };

    auto p_conv   = g_ctx.pso("qwen4_causal_conv1d_silu_kernel");
    auto p_delta  = g_ctx.pso("qwen4_gated_delta_rule_kernel");
    auto p_gu_1t  = g_ctx.pso("qwen4_moe_q3_gate_up_kernel");
    auto p_dn_1t  = g_ctx.pso("qwen4_moe_q3_down_kernel");
    auto p_sort   = g_ctx.pso("qwen4_moe_group_sort_kernel");
    auto p_gu_grp = g_ctx.pso("qwen4_moe_q3_gate_up_grouped_kernel");
    auto p_dn_grp = g_ctx.pso("qwen4_moe_q3_down_grouped_kernel");
    auto p_red    = g_ctx.pso("qwen4_moe_down_reduce_kernel");
    EXPECT_TRUE(p_conv && p_delta && p_gu_1t && p_dn_1t && p_sort && p_gu_grp && p_dn_grp && p_red);

    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    auto b_x0 = g_ctx.buf(sizeof(uint16_t) * T * D);
    auto b_a  = g_ctx.buf(sizeof(uint16_t) * T * lin_vh);
    auto b_b  = g_ctx.buf(sizeof(uint16_t) * T * lin_vh);
    auto b_Alog = g_ctx.buf(sizeof(float) * lin_vh);
    auto b_dt   = g_ctx.buf(sizeof(float) * lin_vh);
    auto b_cw   = g_ctx.buf(sizeof(uint16_t) * lin_conv_dim * conv_k);
    for (size_t i = 0; i < (size_t)T * D; ++i) ((uint16_t*)b_x0.contents)[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < (size_t)T * lin_vh; ++i) {
        ((uint16_t*)b_a.contents)[i] = f32_to_bf16(dist(rng));
        ((uint16_t*)b_b.contents)[i] = f32_to_bf16(dist(rng));
    }
    for (uint32_t h = 0; h < lin_vh; ++h) {
        ((float*)b_Alog.contents)[h] = -2.0f + 0.1f * (float)h;
        ((float*)b_dt.contents)[h]   = -0.5f;
    }
    for (size_t i = 0; i < (size_t)lin_conv_dim * conv_k; ++i) ((uint16_t*)b_cw.contents)[i] = f32_to_bf16(dist(rng));

    // Shared Q3 expert weights & deterministic routing for 2 layers
    const size_t wg_bytes = (size_t)E * inter * (3u * D / 8u);
    const size_t wg_sc_bytes = (size_t)E * inter * (D / 32u);
    const size_t wd_bytes = (size_t)E * D * (3u * inter / 8u);
    const size_t wd_sc_bytes = (size_t)E * D * (inter / 32u);
    auto b_wg = g_ctx.buf(wg_bytes);
    auto b_wg_sc = g_ctx.buf(wg_sc_bytes);
    auto b_wg_gs = g_ctx.buf(sizeof(float) * E);
    auto b_wu = g_ctx.buf(wg_bytes);
    auto b_wu_sc = g_ctx.buf(wg_sc_bytes);
    auto b_wu_gs = g_ctx.buf(sizeof(float) * E);
    auto b_wd = g_ctx.buf(wd_bytes);
    auto b_wd_sc = g_ctx.buf(wd_sc_bytes);
    auto b_wd_gs = g_ctx.buf(sizeof(float) * E);
    for (size_t i = 0; i < wg_bytes; ++i) { ((uint8_t*)b_wg.contents)[i] = (uint8_t)byte_dist(rng); ((uint8_t*)b_wu.contents)[i] = (uint8_t)byte_dist(rng); }
    for (size_t i = 0; i < wg_sc_bytes; ++i) { ((uint8_t*)b_wg_sc.contents)[i] = 0x30; ((uint8_t*)b_wu_sc.contents)[i] = 0x30; }
    for (size_t i = 0; i < wd_bytes; ++i) ((uint8_t*)b_wd.contents)[i] = (uint8_t)byte_dist(rng);
    for (size_t i = 0; i < wd_sc_bytes; ++i) ((uint8_t*)b_wd_sc.contents)[i] = 0x30;
    for (uint32_t e = 0; e < E; ++e) {
        ((float*)b_wg_gs.contents)[e] = 0.05f;
        ((float*)b_wu_gs.contents)[e] = 0.05f;
        ((float*)b_wd_gs.contents)[e] = 0.05f;
    }

    auto b_topk = g_ctx.buf(sizeof(int32_t) * T * K);
    auto b_wts  = g_ctx.buf(sizeof(float) * T * K);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            ((int32_t*)b_topk.contents)[t * K + k] = (int32_t)((t + k * 2u) % E);
            ((float*)b_wts.contents)[t * K + k] = 1.0f / (float)K;
        }
    }

    auto run_mode = [&](bool depth_first, std::vector<uint16_t>& out_h,
                        std::vector<uint16_t>& out_conv, std::vector<float>& out_ssm) {
        const size_t conv_st_bytes = sizeof(uint16_t) * (conv_k - 1u) * lin_conv_dim;
        const size_t ssm_st_bytes = sizeof(float) * lin_vh * lin_vdim * lin_vdim;
        id<MTLBuffer> conv_st[2] = { g_ctx.buf(conv_st_bytes), g_ctx.buf(conv_st_bytes) };
        id<MTLBuffer> ssm_st[2]  = { g_ctx.buf(ssm_st_bytes),  g_ctx.buf(ssm_st_bytes) };
        for (int l = 0; l < 2; ++l) {
            memset(conv_st[l].contents, 0, conv_st_bytes);
            memset(ssm_st[l].contents, 0, ssm_st_bytes);
        }
        auto b_h = g_ctx.buf(sizeof(uint16_t) * T * D);
        memcpy(b_h.contents, b_x0.contents, sizeof(uint16_t) * T * D);
        auto b_qkv_conv = g_ctx.buf(sizeof(uint16_t) * T * lin_conv_dim);
        auto b_lin_out  = g_ctx.buf(sizeof(uint16_t) * T * lin_vh * lin_vdim);
        auto b_moe_act  = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto b_down_tmp = g_ctx.buf(sizeof(uint16_t) * T * K * D);
        auto b_off      = g_ctx.buf(sizeof(uint32_t) * (E + 1u));
        auto b_cnt      = g_ctx.buf(sizeof(uint32_t) * E);
        auto b_stk      = g_ctx.buf(sizeof(int32_t) * T * K);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (!depth_first) {
            // Breadth-first: chunk -> layer 0 -> layer 1
            for (uint32_t c = 0; c < T; c += chunk) {
                for (int l = 0; l < 2; ++l) {
                    size_t h_off = (size_t)c * D * sizeof(uint16_t);
                    size_t ab_off = (size_t)c * lin_vh * sizeof(uint16_t);
                    size_t tk_off = (size_t)c * K * sizeof(int32_t);
                    Q4CausalConvParamsLocal cp{chunk, lin_conv_dim, conv_k};
                    [enc setComputePipelineState:p_conv];
                    [enc setBuffer:b_h offset:h_off atIndex:0];
                    [enc setBuffer:b_cw offset:0 atIndex:1];
                    [enc setBuffer:conv_st[l] offset:0 atIndex:2];
                    [enc setBuffer:b_qkv_conv offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Q4DeltaRuleParamsLocal dp{chunk, lin_kh, lin_vh, lin_vdim};
                    [enc setComputePipelineState:p_delta];
                    [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:b_a offset:ab_off atIndex:1];
                    [enc setBuffer:b_b offset:ab_off atIndex:2];
                    [enc setBuffer:b_Alog offset:0 atIndex:3];
                    [enc setBuffer:b_dt offset:0 atIndex:4];
                    [enc setBuffer:ssm_st[l] offset:0 atIndex:5];
                    [enc setBuffer:b_lin_out offset:0 atIndex:6];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    // 1-token Q3 MoE GEMV (legacy cold path)
                    Q4MoeNvfp4ParamsLocal mp{D, inter, K, E};
                    [enc setComputePipelineState:p_gu_1t];
                    [enc setBuffer:b_h offset:h_off atIndex:0];
                    [enc setBuffer:b_topk offset:tk_off atIndex:1];
                    [enc setBuffer:b_wg offset:0 atIndex:2];
                    [enc setBuffer:b_wg_sc offset:0 atIndex:3];
                    [enc setBuffer:b_wg_gs offset:0 atIndex:4];
                    [enc setBuffer:b_wu offset:0 atIndex:5];
                    [enc setBuffer:b_wu_sc offset:0 atIndex:6];
                    [enc setBuffer:b_wu_gs offset:0 atIndex:7];
                    [enc setBuffer:b_moe_act offset:0 atIndex:8];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk * K, (inter + 3u) / 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_dn_1t];
                    [enc setBuffer:b_moe_act offset:0 atIndex:0];
                    [enc setBuffer:b_topk offset:tk_off atIndex:1];
                    [enc setBuffer:b_wts offset:tk_off atIndex:2];
                    [enc setBuffer:b_wd offset:0 atIndex:3];
                    [enc setBuffer:b_wd_sc offset:0 atIndex:4];
                    [enc setBuffer:b_wd_gs offset:0 atIndex:5];
                    [enc setBuffer:b_h offset:h_off atIndex:6];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, (D + 3u) / 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        } else {
            // Depth-first: layer 0 over all chunks + grouped Q3 MoE -> layer 1 over all chunks + grouped Q3 MoE
            for (int l = 0; l < 2; ++l) {
                for (uint32_t c = 0; c < T; c += chunk) {
                    size_t h_off = (size_t)c * D * sizeof(uint16_t);
                    size_t ab_off = (size_t)c * lin_vh * sizeof(uint16_t);
                    Q4CausalConvParamsLocal cp{chunk, lin_conv_dim, conv_k};
                    [enc setComputePipelineState:p_conv];
                    [enc setBuffer:b_h offset:h_off atIndex:0];
                    [enc setBuffer:b_cw offset:0 atIndex:1];
                    [enc setBuffer:conv_st[l] offset:0 atIndex:2];
                    [enc setBuffer:b_qkv_conv offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((lin_conv_dim + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Q4DeltaRuleParamsLocal dp{chunk, lin_kh, lin_vh, lin_vdim};
                    [enc setComputePipelineState:p_delta];
                    [enc setBuffer:b_qkv_conv offset:0 atIndex:0];
                    [enc setBuffer:b_a offset:ab_off atIndex:1];
                    [enc setBuffer:b_b offset:ab_off atIndex:2];
                    [enc setBuffer:b_Alog offset:0 atIndex:3];
                    [enc setBuffer:b_dt offset:0 atIndex:4];
                    [enc setBuffer:ssm_st[l] offset:0 atIndex:5];
                    [enc setBuffer:b_lin_out offset:0 atIndex:6];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                // Grouped Q3 MoE over ALL T tokens at once!
                Q4MoeGroupSortParamsLocal sp{T, K, E};
                [enc setComputePipelineState:p_sort];
                [enc setBuffer:b_topk offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                Q4MoeNvfp4ParamsLocal mp{D, inter, K, E};
                [enc setComputePipelineState:p_gu_grp];
                [enc setBuffer:b_h offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBuffer:b_wg offset:0 atIndex:4];
                [enc setBuffer:b_wg_sc offset:0 atIndex:5];
                [enc setBuffer:b_wg_gs offset:0 atIndex:6];
                [enc setBuffer:b_wu offset:0 atIndex:7];
                [enc setBuffer:b_wu_sc offset:0 atIndex:8];
                [enc setBuffer:b_wu_gs offset:0 atIndex:9];
                [enc setBuffer:b_moe_act offset:0 atIndex:10];
                [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(E, (inter + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_dn_grp];
                [enc setBuffer:b_moe_act offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_cnt offset:0 atIndex:2];
                [enc setBuffer:b_stk offset:0 atIndex:3];
                [enc setBuffer:b_wts offset:0 atIndex:4];
                [enc setBuffer:b_wd offset:0 atIndex:5];
                [enc setBuffer:b_wd_sc offset:0 atIndex:6];
                [enc setBuffer:b_wd_gs offset:0 atIndex:7];
                [enc setBuffer:b_down_tmp offset:0 atIndex:8];
                [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(E, (D + 3u) / 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Q4MoeDownReduceParamsLocal rp{T, D, K};
                [enc setComputePipelineState:p_red];
                [enc setBuffer:b_down_tmp offset:0 atIndex:0];
                [enc setBuffer:b_h offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        out_h.assign((const uint16_t*)b_h.contents, (const uint16_t*)b_h.contents + (size_t)T * D);
        out_conv.assign((const uint16_t*)conv_st[1].contents,
                        (const uint16_t*)conv_st[1].contents + (size_t)(conv_k - 1u) * lin_conv_dim);
        out_ssm.assign((const float*)ssm_st[1].contents,
                       (const float*)ssm_st[1].contents + (size_t)lin_vh * lin_vdim * lin_vdim);
    };

    std::vector<uint16_t> bf_h, df_h, bf_conv, df_conv;
    std::vector<float> bf_ssm, df_ssm;
    run_mode(false, bf_h, bf_conv, bf_ssm);
    run_mode(true,  df_h, df_conv, df_ssm);

    float max_h_diff = 0.0f;
    for (size_t i = 0; i < bf_h.size(); ++i) {
        max_h_diff = std::max(max_h_diff, std::fabs(bf16_to_f32(bf_h[i]) - bf16_to_f32(df_h[i])));
    }
    float max_conv_diff = 0.0f;
    for (size_t i = 0; i < bf_conv.size(); ++i) {
        max_conv_diff = std::max(max_conv_diff, std::fabs(bf16_to_f32(bf_conv[i]) - bf16_to_f32(df_conv[i])));
    }
    float max_ssm_diff = 0.0f;
    for (size_t i = 0; i < bf_ssm.size(); ++i) {
        max_ssm_diff = std::max(max_ssm_diff, std::fabs(bf_ssm[i] - df_ssm[i]));
    }
    EXPECT_TRUE(max_h_diff < 2e-2f);
    EXPECT_TRUE(max_conv_diff < 2e-2f);
    EXPECT_TRUE(max_ssm_diff < 2e-2f);
}

static void test_dynamic_prefill_topk_pruning_parity() {
    // 1. Qwen4 dynamic prefill top-K router + masked down-reduce parity
    {
        const uint32_t T = 40u;
        const uint32_t E = 64u;
        const uint32_t K = 8u;
        const uint32_t D = 64u;
        const uint32_t prune_k = 4u;
        const uint32_t prune_limit = 24u; // tokens [0..24) pruned to top-4; [24..40) exact top-8

        struct Q4RouterP { uint32_t E; uint32_t K; uint32_t norm; };
        struct Q4RouterPruneP { uint32_t E; uint32_t K; uint32_t norm; uint32_t prune_k; uint32_t prune_limit; };
        struct Q4RedP { uint32_t T; uint32_t D; uint32_t K; };

        auto p_ref   = g_ctx.pso("qwen4_moe_router_kernel");
        auto p_prune = g_ctx.pso("qwen4_moe_router_prefill_prune_kernel");
        auto p_redm  = g_ctx.pso("qwen4_moe_down_reduce_masked_kernel");
        EXPECT_TRUE(p_ref && p_prune && p_redm);

        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        auto b_logits = g_ctx.buf(sizeof(uint16_t) * T * E);
        for (size_t i = 0; i < (size_t)T * E; ++i) ((uint16_t*)b_logits.contents)[i] = f32_to_bf16(dist(rng));

        auto b_ids_ref = g_ctx.buf(sizeof(int32_t) * T * K);
        auto b_wts_ref = g_ctx.buf(sizeof(float) * T * K);
        auto b_ids_pr  = g_ctx.buf(sizeof(int32_t) * T * K);
        auto b_wts_pr  = g_ctx.buf(sizeof(float) * T * K);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q4RouterP rp{E, K, 1u};
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_ids_ref offset:0 atIndex:1];
        [enc setBuffer:b_wts_ref offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        Q4RouterPruneP rpp{E, K, 1u, prune_k, prune_limit};
        [enc setComputePipelineState:p_prune];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_ids_pr offset:0 atIndex:1];
        [enc setBuffer:b_wts_pr offset:0 atIndex:2];
        [enc setBytes:&rpp length:sizeof(rpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const int32_t* ids_ref = (const int32_t*)b_ids_ref.contents;
        const float*   wts_ref = (const float*)b_wts_ref.contents;
        const int32_t* ids_pr  = (const int32_t*)b_ids_pr.contents;
        const float*   wts_pr  = (const float*)b_wts_pr.contents;

        for (uint32_t t = 0; t < T; ++t) {
            if (t < prune_limit) {
                float wsum = 0.0f;
                for (uint32_t k = 0; k < prune_k; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == ids_ref[t * K + k]);
                    EXPECT_TRUE(wts_pr[t * K + k] > 0.0f);
                    wsum += wts_pr[t * K + k];
                }
                EXPECT_TRUE(std::fabs(wsum - 1.0f) < 1e-4f);
                for (uint32_t k = prune_k; k < K; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == -1);
                    EXPECT_TRUE(wts_pr[t * K + k] == 0.0f);
                }
            } else {
                // Exact tail: bit-for-bit identical to unpruned router
                for (uint32_t k = 0; k < K; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == ids_ref[t * K + k]);
                    EXPECT_TRUE(std::fabs(wts_pr[t * K + k] - wts_ref[t * K + k]) < 1e-6f);
                }
            }
        }

        // Poison pruned slots in down_tmp with large values and verify masked reduce ignores them!
        auto b_down = g_ctx.buf(sizeof(uint16_t) * T * K * D);
        auto b_out  = g_ctx.buf(sizeof(uint16_t) * T * D);
        std::vector<float> ref_out(T * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                bool pruned = (ids_pr[t * K + k] < 0);
                for (uint32_t d = 0; d < D; ++d) {
                    float v = pruned ? 1234.0f : (0.1f * (float)(k + 1u));
                    ((uint16_t*)b_down.contents)[(t * K + k) * D + d] = f32_to_bf16(v);
                    if (!pruned) ref_out[t * D + d] += bf16_to_f32(f32_to_bf16(v));
                }
            }
        }
        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        Q4RedP redp{T, D, K};
        [enc2 setComputePipelineState:p_redm];
        [enc2 setBuffer:b_down offset:0 atIndex:0];
        [enc2 setBuffer:b_ids_pr offset:0 atIndex:1];
        [enc2 setBuffer:b_out offset:0 atIndex:2];
        [enc2 setBytes:&redp length:sizeof(redp) atIndex:3];
        [enc2 dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* got = (const uint16_t*)b_out.contents;
        for (size_t i = 0; i < (size_t)T * D; ++i) {
            EXPECT_TRUE(std::fabs(bf16_to_f32(got[i]) - ref_out[i]) < 2e-2f);
        }
    }

    // 2. Inkling dynamic prefill top-K router + masked reduce parity
    {
        const uint32_t T = 36u;
        const uint32_t E = 128u;
        const uint32_t K = 8u;
        const uint32_t D = 64u;
        const float route_scale = 2.5f;
        const uint32_t prune_k = 4u;
        const uint32_t prune_limit = 20u;

        struct InkRouterP { uint32_t T; uint32_t D; uint32_t E; uint32_t K; float route_scale; };
        struct InkRouterPruneP { uint32_t T; uint32_t D; uint32_t E; uint32_t K; float route_scale; uint32_t prune_k; uint32_t prune_limit; };
        struct InkMoeP { uint32_t T; uint32_t D; uint32_t inter; uint32_t K; float gcap; float ucap; };

        auto p_ref   = g_ctx.pso("moe_router_topk_kernel");
        auto p_prune = g_ctx.pso("moe_router_topk_prune_kernel");
        auto p_redm  = g_ctx.pso("moe_reduce_k_masked_kernel");
        EXPECT_TRUE(p_ref && p_prune && p_redm);

        std::mt19937 rng(888);
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        auto b_logits = g_ctx.buf(sizeof(float) * T * E);
        auto b_bias   = g_ctx.buf(sizeof(float) * E);
        for (size_t i = 0; i < (size_t)T * E; ++i) ((float*)b_logits.contents)[i] = dist(rng);
        for (uint32_t e = 0; e < E; ++e) ((float*)b_bias.contents)[e] = 0.05f * dist(rng);

        auto b_ids_ref = g_ctx.buf(sizeof(int32_t) * T * K);
        auto b_wts_ref = g_ctx.buf(sizeof(float) * T * K);
        auto b_ids_pr  = g_ctx.buf(sizeof(int32_t) * T * K);
        auto b_wts_pr  = g_ctx.buf(sizeof(float) * T * K);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        InkRouterP rp{T, D, E, K, route_scale};
        [enc setComputePipelineState:p_ref];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_bias offset:0 atIndex:1];
        [enc setBuffer:b_ids_ref offset:0 atIndex:2];
        [enc setBuffer:b_wts_ref offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        InkRouterPruneP rpp{T, D, E, K, route_scale, prune_k, prune_limit};
        [enc setComputePipelineState:p_prune];
        [enc setBuffer:b_logits offset:0 atIndex:0];
        [enc setBuffer:b_bias offset:0 atIndex:1];
        [enc setBuffer:b_ids_pr offset:0 atIndex:2];
        [enc setBuffer:b_wts_pr offset:0 atIndex:3];
        [enc setBytes:&rpp length:sizeof(rpp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const int32_t* ids_ref = (const int32_t*)b_ids_ref.contents;
        const float*   wts_ref = (const float*)b_wts_ref.contents;
        const int32_t* ids_pr  = (const int32_t*)b_ids_pr.contents;
        const float*   wts_pr  = (const float*)b_wts_pr.contents;

        for (uint32_t t = 0; t < T; ++t) {
            if (t < prune_limit) {
                float wsum = 0.0f;
                for (uint32_t k = 0; k < prune_k; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == ids_ref[t * K + k]);
                    wsum += wts_pr[t * K + k];
                }
                EXPECT_TRUE(std::fabs(wsum - route_scale) < 1e-4f);
                for (uint32_t k = prune_k; k < K; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == -1);
                    EXPECT_TRUE(wts_pr[t * K + k] == 0.0f);
                }
            } else {
                for (uint32_t k = 0; k < K; ++k) {
                    EXPECT_TRUE(ids_pr[t * K + k] == ids_ref[t * K + k]);
                    EXPECT_TRUE(std::fabs(wts_pr[t * K + k] - wts_ref[t * K + k]) < 1e-6f);
                }
            }
        }

        auto b_w2  = g_ctx.buf(sizeof(uint16_t) * T * K * D);
        auto b_out = g_ctx.buf(sizeof(uint16_t) * T * D);
        std::vector<float> ref_out(T * D, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                bool pruned = (ids_pr[t * K + k] < 0);
                for (uint32_t d = 0; d < D; ++d) {
                    float v = pruned ? -999.0f : (0.15f * (float)(k + 1u));
                    ((uint16_t*)b_w2.contents)[(t * K + k) * D + d] = f32_to_bf16(v);
                    if (!pruned) ref_out[t * D + d] += bf16_to_f32(f32_to_bf16(v));
                }
            }
        }
        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        InkMoeP mp{T, D, 512u, K, 0.0f, 0.0f};
        [enc2 setComputePipelineState:p_redm];
        [enc2 setBuffer:b_w2 offset:0 atIndex:0];
        [enc2 setBuffer:b_ids_pr offset:0 atIndex:1];
        [enc2 setBuffer:b_out offset:0 atIndex:2];
        [enc2 setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc2 dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        const uint16_t* got = (const uint16_t*)b_out.contents;
        for (size_t i = 0; i < (size_t)T * D; ++i) {
            EXPECT_TRUE(std::fabs(bf16_to_f32(got[i]) - ref_out[i]) < 2e-2f);
        }
    }
}

static void test_qwen4_chunked_wy_deltanet_parity() {
    const uint32_t nc = 3u;
    const uint32_t T = nc * 64u; // 192 tokens
    const uint32_t lin_kh = 2u;
    const uint32_t lin_vh = 4u;
    const uint32_t HD = 128u;
    const uint32_t key_dim = lin_kh * HD;
    const uint32_t val_dim = lin_vh * HD;
    const uint32_t qkv_dim = key_dim * 2u + val_dim;

    struct Q4DeltaRuleP { uint32_t T; uint32_t n_kh; uint32_t n_vh; uint32_t hd; };
    struct Q4DeltaChunkP { uint32_t T_chunks; uint32_t num_chunks; uint32_t n_kh; uint32_t n_vh; };

    auto p_serial = g_ctx.pso("qwen4_gated_delta_rule_kernel");
    auto p_prep   = g_ctx.pso("qwen4_deltanet_chunk_prep_kernel");
    auto p_akmq   = g_ctx.pso("qwen4_deltanet_chunk_ak_mq_kernel");
    auto p_solve  = g_ctx.pso("qwen4_deltanet_chunk_wy_solve_kernel");
    auto p_wu     = g_ctx.pso("qwen4_deltanet_chunk_wu_kernel");
    auto p_rec    = g_ctx.pso("qwen4_deltanet_chunk_recurrence_kernel");
    auto p_out    = g_ctx.pso("qwen4_deltanet_chunk_out_kernel");
    EXPECT_TRUE(p_serial && p_prep && p_akmq && p_solve && p_wu && p_rec && p_out);

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    auto b_qkv   = g_ctx.buf(sizeof(uint16_t) * T * qkv_dim);
    auto b_a     = g_ctx.buf(sizeof(uint16_t) * T * lin_vh);
    auto b_b     = g_ctx.buf(sizeof(uint16_t) * T * lin_vh);
    auto b_Alog  = g_ctx.buf(sizeof(uint16_t) * lin_vh);
    auto b_dt    = g_ctx.buf(sizeof(uint16_t) * lin_vh);
    auto b_s_ref = g_ctx.buf(sizeof(float) * lin_vh * HD * HD);
    auto b_s_chk = g_ctx.buf(sizeof(float) * lin_vh * HD * HD);
    auto b_o_ref = g_ctx.buf(sizeof(uint16_t) * T * val_dim);
    auto b_o_chk = g_ctx.buf(sizeof(uint16_t) * T * val_dim);

    for (size_t i = 0; i < (size_t)T * qkv_dim; ++i) ((uint16_t*)b_qkv.contents)[i] = f32_to_bf16(dist(rng));
    for (size_t i = 0; i < (size_t)T * lin_vh; ++i) {
        ((uint16_t*)b_a.contents)[i] = f32_to_bf16(dist(rng));
        ((uint16_t*)b_b.contents)[i] = f32_to_bf16(dist(rng));
    }
    for (uint32_t h = 0; h < lin_vh; ++h) {
        ((uint16_t*)b_Alog.contents)[h] = f32_to_bf16(-1.5f - 0.2f * (float)h);
        ((uint16_t*)b_dt.contents)[h]   = f32_to_bf16(-0.4f);
    }
    for (size_t i = 0; i < (size_t)lin_vh * HD * HD; ++i) {
        float sv = 0.05f * dist(rng);
        ((float*)b_s_ref.contents)[i] = sv;
        ((float*)b_s_chk.contents)[i] = sv;
    }

    const size_t hb = (size_t)lin_vh * nc;
    auto b_dn_Q   = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_K   = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_Qs  = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_Ks  = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_Kbg = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_Vb  = g_ctx.buf(sizeof(uint16_t) * hb * 64u * HD);
    auto b_dn_A   = g_ctx.buf(sizeof(float)    * hb * 64u * 64u);
    auto b_dn_M   = g_ctx.buf(sizeof(float)    * hb * 64u * 64u);
    auto b_dn_Twy = g_ctx.buf(sizeof(uint16_t) * hb * 64u * 64u);
    auto b_dn_Mb  = g_ctx.buf(sizeof(uint16_t) * hb * 64u * 64u);
    auto b_dn_G   = g_ctx.buf(sizeof(float)    * hb * 64u);
    auto b_dn_bt  = g_ctx.buf(sizeof(float)    * hb * 64u);
    auto b_dn_Gl  = g_ctx.buf(sizeof(float)    * hb);

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // 1. Serial reference
    Q4DeltaRuleP sp{T, lin_kh, lin_vh, HD};
    [enc setComputePipelineState:p_serial];
    [enc setBuffer:b_qkv offset:0 atIndex:0];
    [enc setBuffer:b_a offset:0 atIndex:1];
    [enc setBuffer:b_b offset:0 atIndex:2];
    [enc setBuffer:b_Alog offset:0 atIndex:3];
    [enc setBuffer:b_dt offset:0 atIndex:4];
    [enc setBuffer:b_s_ref offset:0 atIndex:5];
    [enc setBuffer:b_o_ref offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof(sp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. Chunked WY C=64
    Q4DeltaChunkP cp{T, nc, lin_kh, lin_vh};
    [enc setComputePipelineState:p_prep];
    [enc setBuffer:b_qkv offset:0 atIndex:0];
    [enc setBuffer:b_a offset:0 atIndex:1];
    [enc setBuffer:b_b offset:0 atIndex:2];
    [enc setBuffer:b_Alog offset:0 atIndex:3];
    [enc setBuffer:b_dt offset:0 atIndex:4];
    [enc setBuffer:b_dn_Q offset:0 atIndex:5];
    [enc setBuffer:b_dn_K offset:0 atIndex:6];
    [enc setBuffer:b_dn_Qs offset:0 atIndex:7];
    [enc setBuffer:b_dn_Ks offset:0 atIndex:8];
    [enc setBuffer:b_dn_Kbg offset:0 atIndex:9];
    [enc setBuffer:b_dn_Vb offset:0 atIndex:10];
    [enc setBuffer:b_dn_G offset:0 atIndex:11];
    [enc setBuffer:b_dn_Gl offset:0 atIndex:12];
    [enc setBuffer:b_dn_bt offset:0 atIndex:13];
    [enc setBytes:&cp length:sizeof(cp) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_akmq];
    [enc setBuffer:b_dn_Q offset:0 atIndex:0];
    [enc setBuffer:b_dn_K offset:0 atIndex:1];
    [enc setBuffer:b_dn_A offset:0 atIndex:2];
    [enc setBuffer:b_dn_M offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_solve];
    [enc setBuffer:b_dn_A offset:0 atIndex:0];
    [enc setBuffer:b_dn_M offset:0 atIndex:1];
    [enc setBuffer:b_dn_Twy offset:0 atIndex:2];
    [enc setBuffer:b_dn_Mb offset:0 atIndex:3];
    [enc setBuffer:b_dn_G offset:0 atIndex:4];
    [enc setBuffer:b_dn_bt offset:0 atIndex:5];
    [enc setBytes:&cp length:sizeof(cp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:p_wu];
    [enc setBuffer:b_dn_Twy offset:0 atIndex:0];
    [enc setBuffer:b_dn_Kbg offset:0 atIndex:1];
    [enc setBuffer:b_dn_Vb offset:0 atIndex:2];
    [enc setBuffer:b_dn_Q offset:0 atIndex:3];
    [enc setBuffer:b_dn_K offset:0 atIndex:4];
    [enc setBytes:&cp length:sizeof(cp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_rec];
    [enc setBuffer:b_dn_Q offset:0 atIndex:0];
    [enc setBuffer:b_dn_K offset:0 atIndex:1];
    [enc setBuffer:b_dn_Qs offset:0 atIndex:2];
    [enc setBuffer:b_dn_Ks offset:0 atIndex:3];
    [enc setBuffer:b_dn_Gl offset:0 atIndex:4];
    [enc setBuffer:b_s_chk offset:0 atIndex:5];
    [enc setBuffer:b_dn_Vb offset:0 atIndex:6];
    [enc setBytes:&cp length:sizeof(cp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_out];
    [enc setBuffer:b_dn_Vb offset:0 atIndex:0];
    [enc setBuffer:b_dn_Mb offset:0 atIndex:1];
    [enc setBuffer:b_dn_K offset:0 atIndex:2];
    [enc setBuffer:b_o_chk offset:0 atIndex:3];
    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    float max_o_diff = 0.0f;
    const uint16_t* o_ref = (const uint16_t*)b_o_ref.contents;
    const uint16_t* o_chk = (const uint16_t*)b_o_chk.contents;
    for (size_t i = 0; i < (size_t)T * val_dim; ++i) {
        max_o_diff = std::max(max_o_diff, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_chk[i])));
    }
    float max_s_diff = 0.0f;
    const float* s_ref = (const float*)b_s_ref.contents;
    const float* s_chk = (const float*)b_s_chk.contents;
    for (size_t i = 0; i < (size_t)lin_vh * HD * HD; ++i) {
        max_s_diff = std::max(max_s_diff, std::fabs(s_ref[i] - s_chk[i]));
    }
    EXPECT_TRUE(max_o_diff < 5e-3f);
    EXPECT_TRUE(max_s_diff < 5e-3f);

    // Also test Metal 4 MPP Neural Accelerator Chunked WY DeltaNet when available
    id<MTLFunction> fn_akmq_m = [g_ctx.lib newFunctionWithName:@"qwen4_deltanet_chunk_ak_mq_mpp_kernel"];
    id<MTLFunction> fn_wu_m   = [g_ctx.lib newFunctionWithName:@"qwen4_deltanet_chunk_wu_mpp_kernel"];
    id<MTLFunction> fn_rec_m  = [g_ctx.lib newFunctionWithName:@"qwen4_deltanet_chunk_recurrence_mpp_kernel"];
    id<MTLFunction> fn_out_m  = [g_ctx.lib newFunctionWithName:@"qwen4_deltanet_chunk_out_mpp_kernel"];
    if (fn_akmq_m && fn_wu_m && fn_rec_m && fn_out_m) {
        NSError* err = nil;
        auto pm_akmq = [g_ctx.dev newComputePipelineStateWithFunction:fn_akmq_m error:&err];
        auto pm_wu   = [g_ctx.dev newComputePipelineStateWithFunction:fn_wu_m error:&err];
        auto pm_rec  = [g_ctx.dev newComputePipelineStateWithFunction:fn_rec_m error:&err];
        auto pm_out  = [g_ctx.dev newComputePipelineStateWithFunction:fn_out_m error:&err];
        EXPECT_TRUE(pm_akmq && pm_wu && pm_rec && pm_out);

        auto b_s_mpp = g_ctx.buf(sizeof(float) * lin_vh * HD * HD);
        auto b_o_mpp = g_ctx.buf(sizeof(uint16_t) * T * val_dim);
        // Reset initial state
        std::mt19937 rng2(424242);
        std::uniform_real_distribution<float> d2(-0.35f, 0.35f);
        for (size_t i = 0; i < (size_t)T * qkv_dim; ++i) (void)d2(rng2);
        for (size_t i = 0; i < (size_t)T * lin_vh; ++i) { (void)d2(rng2); (void)d2(rng2); }
        for (size_t i = 0; i < (size_t)lin_vh * HD * HD; ++i) ((float*)b_s_mpp.contents)[i] = 0.05f * d2(rng2);

        id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
        [e2 setComputePipelineState:p_prep];
        [e2 setBuffer:b_qkv offset:0 atIndex:0]; [e2 setBuffer:b_a offset:0 atIndex:1];
        [e2 setBuffer:b_b offset:0 atIndex:2];   [e2 setBuffer:b_Alog offset:0 atIndex:3];
        [e2 setBuffer:b_dt offset:0 atIndex:4];  [e2 setBuffer:b_dn_Q offset:0 atIndex:5];
        [e2 setBuffer:b_dn_K offset:0 atIndex:6]; [e2 setBuffer:b_dn_Qs offset:0 atIndex:7];
        [e2 setBuffer:b_dn_Ks offset:0 atIndex:8]; [e2 setBuffer:b_dn_Kbg offset:0 atIndex:9];
        [e2 setBuffer:b_dn_Vb offset:0 atIndex:10]; [e2 setBuffer:b_dn_G offset:0 atIndex:11];
        [e2 setBuffer:b_dn_Gl offset:0 atIndex:12]; [e2 setBuffer:b_dn_bt offset:0 atIndex:13];
        [e2 setBytes:&cp length:sizeof(cp) atIndex:14];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e2 setComputePipelineState:pm_akmq];
        [e2 setBuffer:b_dn_Q offset:0 atIndex:0]; [e2 setBuffer:b_dn_K offset:0 atIndex:1];
        [e2 setBuffer:b_dn_A offset:0 atIndex:2]; [e2 setBuffer:b_dn_M offset:0 atIndex:3];
        [e2 setBytes:&cp length:sizeof(cp) atIndex:4];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e2 setComputePipelineState:p_solve];
        [e2 setBuffer:b_dn_A offset:0 atIndex:0]; [e2 setBuffer:b_dn_M offset:0 atIndex:1];
        [e2 setBuffer:b_dn_Twy offset:0 atIndex:2]; [e2 setBuffer:b_dn_Mb offset:0 atIndex:3];
        [e2 setBuffer:b_dn_G offset:0 atIndex:4]; [e2 setBuffer:b_dn_bt offset:0 atIndex:5];
        [e2 setBytes:&cp length:sizeof(cp) atIndex:6];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [e2 setComputePipelineState:pm_wu];
        [e2 setBuffer:b_dn_Twy offset:0 atIndex:0]; [e2 setBuffer:b_dn_Kbg offset:0 atIndex:1];
        [e2 setBuffer:b_dn_Vb offset:0 atIndex:2];  [e2 setBuffer:b_dn_Q offset:0 atIndex:3];
        [e2 setBuffer:b_dn_K offset:0 atIndex:4];   [e2 setBytes:&cp length:sizeof(cp) atIndex:5];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e2 setComputePipelineState:pm_rec];
        [e2 setBuffer:b_dn_Q offset:0 atIndex:0];  [e2 setBuffer:b_dn_K offset:0 atIndex:1];
        [e2 setBuffer:b_dn_Qs offset:0 atIndex:2]; [e2 setBuffer:b_dn_Ks offset:0 atIndex:3];
        [e2 setBuffer:b_dn_Gl offset:0 atIndex:4]; [e2 setBuffer:b_s_mpp offset:0 atIndex:5];
        [e2 setBuffer:b_dn_Vb offset:0 atIndex:6]; [e2 setBytes:&cp length:sizeof(cp) atIndex:7];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e2 setComputePipelineState:pm_out];
        [e2 setBuffer:b_dn_Vb offset:0 atIndex:0]; [e2 setBuffer:b_dn_Mb offset:0 atIndex:1];
        [e2 setBuffer:b_dn_K offset:0 atIndex:2];  [e2 setBuffer:b_o_mpp offset:0 atIndex:3];
        [e2 setBytes:&cp length:sizeof(cp) atIndex:4];
        [e2 dispatchThreadgroups:MTLSizeMake(lin_vh, nc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e2 endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb2));

        float max_om = 0.0f, max_sm = 0.0f;
        const uint16_t* o_m = (const uint16_t*)b_o_mpp.contents;
        const float*    s_m = (const float*)b_s_mpp.contents;
        for (size_t i = 0; i < (size_t)T * val_dim; ++i)
            max_om = std::max(max_om, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_m[i])));
        for (size_t i = 0; i < (size_t)lin_vh * HD * HD; ++i)
            max_sm = std::max(max_sm, std::fabs(s_ref[i] - s_m[i]));
        EXPECT_TRUE(max_om < 1e-2f);
        EXPECT_TRUE(max_sm < 1e-2f);
    }
}

static void test_qwen4_flash_attn_dense_tiled_and_k_compress_parity() {
    // 1. Parallel vs serial qsa_k_compress parity (T=130 = 32 complete groups + 2 tail tokens)
    {
        const uint32_t T = 130u;
        const uint32_t start_pos = 16u;
        const uint32_t idx_heads = 4u;
        const uint32_t idx_dim = 128u;
        const uint32_t cr = 4u;
        const uint32_t stride = (idx_heads + 1u) * idx_dim;
        const uint32_t max_grps = (start_pos + T) / cr + 2u;

        struct Q4QsaPrepP { uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim; uint32_t rotary_dim; uint32_t cr; float theta; float eps; };
        auto p_ser = g_ctx.pso("qwen4_qsa_k_compress_kernel");
        auto p_par = g_ctx.pso("qwen4_qsa_k_compress_parallel_kernel");
        EXPECT_TRUE(p_ser && p_par);

        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        auto b_idx   = g_ctx.buf(sizeof(uint16_t) * T * stride);
        auto b_knorm = g_ctx.buf(sizeof(uint16_t) * idx_dim);
        auto b_t_ser = g_ctx.buf(sizeof(uint16_t) * cr * idx_dim);
        auto b_t_par = g_ctx.buf(sizeof(uint16_t) * cr * idx_dim);
        auto b_c_ser = g_ctx.buf(sizeof(uint16_t) * max_grps * idx_dim);
        auto b_c_par = g_ctx.buf(sizeof(uint16_t) * max_grps * idx_dim);
        for (size_t i = 0; i < (size_t)T * stride; ++i) ((uint16_t*)b_idx.contents)[i] = f32_to_bf16(dist(rng));
        for (uint32_t d = 0; d < idx_dim; ++d) ((uint16_t*)b_knorm.contents)[d] = f32_to_bf16(0.1f * dist(rng));
        memset(b_t_ser.contents, 0, sizeof(uint16_t) * cr * idx_dim);
        memset(b_t_par.contents, 0, sizeof(uint16_t) * cr * idx_dim);
        memset(b_c_ser.contents, 0, sizeof(uint16_t) * max_grps * idx_dim);
        memset(b_c_par.contents, 0, sizeof(uint16_t) * max_grps * idx_dim);

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q4QsaPrepP qp{T, start_pos, idx_heads, idx_dim, 64u, cr, 1000000.0f, 1e-6f};
        [enc setComputePipelineState:p_ser];
        [enc setBuffer:b_idx offset:0 atIndex:0];
        [enc setBuffer:b_knorm offset:0 atIndex:1];
        [enc setBuffer:b_t_ser offset:0 atIndex:2];
        [enc setBuffer:b_c_ser offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];

        [enc setComputePipelineState:p_par];
        [enc setBuffer:b_idx offset:0 atIndex:0];
        [enc setBuffer:b_knorm offset:0 atIndex:1];
        [enc setBuffer:b_t_par offset:0 atIndex:2];
        [enc setBuffer:b_c_par offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((T / cr) + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* c_ser = (const uint16_t*)b_c_ser.contents;
        const uint16_t* c_par = (const uint16_t*)b_c_par.contents;
        for (size_t i = 0; i < (size_t)max_grps * idx_dim; ++i) {
            EXPECT_TRUE(c_ser[i] == c_par[i]);
        }
        const uint16_t* t_ser = (const uint16_t*)b_t_ser.contents;
        const uint16_t* t_par = (const uint16_t*)b_t_par.contents;
        for (size_t i = 0; i < (size_t)(T % cr) * idx_dim; ++i) {
            EXPECT_TRUE(t_ser[i] == t_par[i]);
        }
    }

    // 2. Tiled FlashAttention dense prefill vs gqa8 reference parity (T=73, start_pos=32, HD=256)
    {
        const uint32_t T = 73u;
        const uint32_t start_pos = 32u;
        const uint32_t Hq = 16u;
        const uint32_t Hkv = 2u;
        const uint32_t HD = 256u;
        const uint32_t total_kv = start_pos + T;

        struct Q4SparseAttnP { uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD; uint32_t cr; uint32_t gb; uint32_t use_sparse; };
        auto p_ref   = g_ctx.pso("qwen4_sparse_attn_prefill_gqa8_kernel");
        auto p_tiled = g_ctx.pso("qwen4_flash_attn_dense_tiled_kernel");
        EXPECT_TRUE(p_ref && p_tiled);

        std::mt19937 rng(98765);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        auto b_q    = g_ctx.buf(sizeof(uint16_t) * T * Hq * HD);
        auto b_gate = g_ctx.buf(sizeof(uint16_t) * T * Hq * HD);
        auto b_kc   = g_ctx.buf(sizeof(uint16_t) * total_kv * Hkv * HD);
        auto b_vc   = g_ctx.buf(sizeof(uint16_t) * total_kv * Hkv * HD);
        auto b_sel  = g_ctx.buf(sizeof(int32_t) * 64);
        auto b_oref = g_ctx.buf(sizeof(uint16_t) * T * Hq * HD);
        auto b_otil = g_ctx.buf(sizeof(uint16_t) * T * Hq * HD);

        for (size_t i = 0; i < (size_t)T * Hq * HD; ++i) {
            ((uint16_t*)b_q.contents)[i]    = f32_to_bf16(dist(rng));
            ((uint16_t*)b_gate.contents)[i] = f32_to_bf16(dist(rng));
        }
        for (size_t i = 0; i < (size_t)total_kv * Hkv * HD; ++i) {
            ((uint16_t*)b_kc.contents)[i] = f32_to_bf16(dist(rng));
            ((uint16_t*)b_vc.contents)[i] = f32_to_bf16(dist(rng));
        }

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q4SparseAttnP ap{T, start_pos, Hq, Hkv, HD, 4u, 512u, 0u};

        [enc setComputePipelineState:p_ref];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_gate offset:0 atIndex:1];
        [enc setBuffer:b_kc offset:0 atIndex:2];
        [enc setBuffer:b_vc offset:0 atIndex:3];
        [enc setBuffer:b_sel offset:0 atIndex:4];
        [enc setBuffer:b_oref offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(T, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_tiled];
        [enc setBuffer:b_q offset:0 atIndex:0];
        [enc setBuffer:b_gate offset:0 atIndex:1];
        [enc setBuffer:b_kc offset:0 atIndex:2];
        [enc setBuffer:b_vc offset:0 atIndex:3];
        [enc setBuffer:b_otil offset:0 atIndex:4];
        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, Hq, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_r = (const uint16_t*)b_oref.contents;
        const uint16_t* o_t = (const uint16_t*)b_otil.contents;
        float max_diff = 0.0f;
        for (size_t i = 0; i < (size_t)T * Hq * HD; ++i) {
            max_diff = std::max(max_diff, std::fabs(bf16_to_f32(o_r[i]) - bf16_to_f32(o_t[i])));
        }
        EXPECT_TRUE(max_diff < 1e-2f);

        // Also test Metal 4 MPP Neural Accelerator FlashAttention dense prefill when available
        id<MTLFunction> fn_fa_m = [g_ctx.lib newFunctionWithName:@"qwen4_flash_attn_dense_mpp_kernel"];
        if (fn_fa_m) {
            NSError* err = nil;
            auto p_fa_m = [g_ctx.dev newComputePipelineStateWithFunction:fn_fa_m error:&err];
            EXPECT_TRUE(p_fa_m != nil);
            auto b_ompp = g_ctx.buf(sizeof(uint16_t) * T * Hq * HD);
            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
            [e2 setComputePipelineState:p_fa_m];
            [e2 setBuffer:b_q offset:0 atIndex:0];
            [e2 setBuffer:b_gate offset:0 atIndex:1];
            [e2 setBuffer:b_kc offset:0 atIndex:2];
            [e2 setBuffer:b_vc offset:0 atIndex:3];
            [e2 setBuffer:b_ompp offset:0 atIndex:4];
            [e2 setBytes:&ap length:sizeof(ap) atIndex:5];
            [e2 dispatchThreadgroups:MTLSizeMake((T + 31u) / 32u, Hq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));

            const uint16_t* o_m = (const uint16_t*)b_ompp.contents;
            float max_md = 0.0f;
            for (size_t i = 0; i < (size_t)T * Hq * HD; ++i)
                max_md = std::max(max_md, std::fabs(bf16_to_f32(o_r[i]) - bf16_to_f32(o_m[i])));
            EXPECT_TRUE(max_md < 1e-2f);
        }
    }
}

static void test_m5_metal4_fast_fp8_climber_parity() {
    auto buf_from = [&](const void* src, size_t n) {
        auto b = g_ctx.buf(n);
        memcpy(b.contents, src, n);
        return b;
    };
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Qwen4 fused HC down+inj (BF16) + HC up+mix (BF16) + HC inject+RMSNorm (T=6)
    {
        const uint32_t T = 6, hc = 4, D = 256, hc_D = hc * D, lowrank = 64, split_k = 32;
        const float eps = 1e-6f;
        std::vector<uint16_t> h_hyp(T * hc_D), h_xnorm(T * hc_D), h_sub(T * D);
        std::vector<uint16_t> h_wd(lowrank * hc_D), h_wu(hc_D * lowrank), h_winj(hc * hc_D), h_nw(hc_D);
        for (auto& v : h_hyp)   v = f32_to_bf16(dist(rng));
        for (auto& v : h_xnorm) v = f32_to_bf16(dist(rng));
        for (auto& v : h_sub)   v = f32_to_bf16(dist(rng));
        for (auto& v : h_wd)    v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wu)    v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_winj)  v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_nw)    v = f32_to_bf16(dist(rng) * 0.2f);

        auto b_hyp = buf_from(h_hyp.data(), h_hyp.size() * 2);
        auto b_xnorm = buf_from(h_xnorm.data(), h_xnorm.size() * 2);
        auto b_sub = buf_from(h_sub.data(), h_sub.size() * 2);
        auto b_wd = buf_from(h_wd.data(), h_wd.size() * 2);
        auto b_wu = buf_from(h_wu.data(), h_wu.size() * 2);
        auto b_winj = buf_from(h_winj.data(), h_winj.size() * 2);
        auto b_nw = buf_from(h_nw.data(), h_nw.size() * 2);
        auto b_down = g_ctx.buf(sizeof(uint16_t) * T * lowrank);
        auto b_part = g_ctx.buf(sizeof(float) * split_k * T * hc);
        auto b_mixed = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto b_hnorm = g_ctx.buf(sizeof(uint16_t) * T * hc_D);

        struct { uint32_t N, K; float inv_hc; uint32_t T; } dp{lowrank, hc_D, 1.0f / float(hc), T};
        struct { uint32_t D, hc, lowrank, T; } up{D, hc, lowrank, T};
        struct { uint32_t hc, D, split_k, T; float eps; } irp{hc, D, split_k, T, eps};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_hc_down_silu_inj_bf16_kernel")];
        [e setBuffer:b_xnorm offset:0 atIndex:0];
        [e setBuffer:b_wd offset:0 atIndex:1];
        [e setBuffer:b_winj offset:0 atIndex:2];
        [e setBuffer:b_down offset:0 atIndex:3];
        [e setBuffer:b_part offset:0 atIndex:4];
        [e setBytes:&dp length:sizeof(dp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(lowrank + split_k, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_hc_up_mix_bf16_kernel")];
        [e setBuffer:b_down offset:0 atIndex:0];
        [e setBuffer:b_xnorm offset:0 atIndex:1];
        [e setBuffer:b_wu offset:0 atIndex:2];
        [e setBuffer:b_mixed offset:0 atIndex:3];
        [e setBytes:&up length:sizeof(up) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_hc_inject_rmsnorm_from_part_kernel")];
        [e setBuffer:b_hyp offset:0 atIndex:0];
        [e setBuffer:b_sub offset:0 atIndex:1];
        [e setBuffer:b_part offset:0 atIndex:2];
        [e setBuffer:b_nw offset:0 atIndex:3];
        [e setBuffer:b_hnorm offset:0 atIndex:4];
        [e setBytes:&irp length:sizeof(irp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(T * hc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        // CPU reference
        auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
        auto sig_f  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        std::vector<float> ref_down(T * lowrank, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t n = 0; n < lowrank; ++n) {
                float s = 0.0f;
                for (uint32_t k = 0; k < hc_D; ++k) s += bf16_to_f32(h_xnorm[t * hc_D + k]) * bf16_to_f32(h_wd[n * hc_D + k]);
                ref_down[t * lowrank + n] = bf16_to_f32(f32_to_bf16(silu_f(s / float(hc))));
            }
        }
        const uint16_t* g_mix = (const uint16_t*)b_mixed.contents;
        float max_mix_d = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < hc; ++s) {
                    uint32_t row = s * D + d;
                    float u = 0.0f;
                    for (uint32_t k = 0; k < lowrank; ++k) u += ref_down[t * lowrank + k] * bf16_to_f32(h_wu[row * lowrank + k]);
                    acc += sig_f(u) * bf16_to_f32(h_xnorm[t * hc_D + row]);
                }
                max_mix_d = std::max(max_mix_d, std::fabs(acc / float(hc) - bf16_to_f32(g_mix[t * D + d])));
            }
        }
        EXPECT_TRUE(max_mix_d < 2e-2f);

        const uint16_t* g_hnorm = (const uint16_t*)b_hnorm.contents;
        float max_hn_d = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t s = 0; s < hc; ++s) {
                float inj_dot = 0.0f;
                for (uint32_t k = 0; k < hc_D; ++k) inj_dot += bf16_to_f32(h_xnorm[t * hc_D + k]) * bf16_to_f32(h_winj[s * hc_D + k]);
                float winj = 2.0f * sig_f(inj_dot / float(hc));
                std::vector<float> hnew(D);
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(h_hyp[(t * hc + s) * D + d]) + winj * bf16_to_f32(h_sub[t * D + d])));
                    hnew[d] = v;
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss / float(D) + eps);
                for (uint32_t d = 0; d < D; ++d) {
                    float ref = hnew[d] * inv * (1.0f + bf16_to_f32(h_nw[s * D + d]));
                    max_hn_d = std::max(max_hn_d, std::fabs(ref - bf16_to_f32(g_hnorm[(t * hc + s) * D + d])));
                }
            }
        }
        EXPECT_TRUE(max_hn_d < 2e-2f);
    }

    // 2. Qwen4 fused Shared Expert (gate+up+SwiGLU+shared_expert_gate + down_add, T=6, BF16) + bf16_gemv_1row_tg (M=6)
    {
        const uint32_t T = 6, D = 256, sh_inter = 128;
        std::vector<uint16_t> h_x(T * D), h_wg(sh_inter * D), h_wu(sh_inter * D), h_wd(D * sh_inter), h_wsg(D), h_out(T * D);
        for (auto& v : h_x)   v = f32_to_bf16(dist(rng));
        for (auto& v : h_wg)  v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wu)  v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wd)  v = f32_to_bf16(dist(rng) * 0.1f);
        for (auto& v : h_wsg) v = f32_to_bf16(dist(rng) * 0.2f);
        for (auto& v : h_out) v = f32_to_bf16(dist(rng));

        auto b_x = buf_from(h_x.data(), h_x.size() * 2);
        auto b_wg = buf_from(h_wg.data(), h_wg.size() * 2);
        auto b_wu = buf_from(h_wu.data(), h_wu.size() * 2);
        auto b_wd = buf_from(h_wd.data(), h_wd.size() * 2);
        auto b_wsg = buf_from(h_wsg.data(), h_wsg.size() * 2);
        auto b_act = g_ctx.buf(sizeof(uint16_t) * T * sh_inter);
        auto b_glog = g_ctx.buf(sizeof(uint16_t) * T);
        auto b_out = buf_from(h_out.data(), h_out.size() * 2);
        auto b_gemv = g_ctx.buf(sizeof(uint16_t) * T * sh_inter);

        struct { uint32_t N, K; float inv_hc; uint32_t T; } gp{sh_inter, D, 1.0f, T};
        struct { uint32_t N, K; float inv_hc; uint32_t T; } dp{D, sh_inter, 1.0f, T};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_shared_gate_up_swiglu_bf16_kernel")];
        [e setBuffer:b_x offset:0 atIndex:0];
        [e setBuffer:b_wg offset:0 atIndex:1];
        [e setBuffer:b_wu offset:0 atIndex:2];
        [e setBuffer:b_wsg offset:0 atIndex:3];
        [e setBuffer:b_act offset:0 atIndex:4];
        [e setBuffer:b_glog offset:0 atIndex:5];
        [e setBytes:&gp length:sizeof(gp) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(sh_inter + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_shared_down_add_bf16_kernel")];
        [e setBuffer:b_act offset:0 atIndex:0];
        [e setBuffer:b_wd offset:0 atIndex:1];
        [e setBuffer:b_glog offset:0 atIndex:2];
        [e setBuffer:b_out offset:0 atIndex:3];
        [e setBytes:&dp length:sizeof(dp) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_bf16_gemv_1row_tg_kernel")];
        [e setBuffer:b_x offset:0 atIndex:0];
        [e setBuffer:b_wg offset:0 atIndex:1];
        [e setBuffer:b_gemv offset:0 atIndex:2];
        [e setBytes:&gp length:sizeof(gp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(sh_inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        auto silu_f = [](float x) { return x / (1.0f + std::exp(-x)); };
        auto sig_f  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
        const uint16_t* g_out = (const uint16_t*)b_out.contents;
        const uint16_t* g_gemv = (const uint16_t*)b_gemv.contents;
        float max_sh_d = 0.0f, max_gv_d = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            float glog = 0.0f;
            for (uint32_t k = 0; k < D; ++k) glog += bf16_to_f32(h_x[t * D + k]) * bf16_to_f32(h_wsg[k]);
            float g = sig_f(bf16_to_f32(f32_to_bf16(glog)));
            std::vector<float> act(sh_inter);
            for (uint32_t j = 0; j < sh_inter; ++j) {
                float gv = 0.0f, uv = 0.0f;
                for (uint32_t k = 0; k < D; ++k) {
                    float xv = bf16_to_f32(h_x[t * D + k]);
                    gv += xv * bf16_to_f32(h_wg[j * D + k]);
                    uv += xv * bf16_to_f32(h_wu[j * D + k]);
                }
                max_gv_d = std::max(max_gv_d, std::fabs(gv - bf16_to_f32(g_gemv[t * sh_inter + j])));
                act[j] = bf16_to_f32(f32_to_bf16(silu_f(gv) * uv));
            }
            for (uint32_t d = 0; d < D; ++d) {
                float dn = 0.0f;
                for (uint32_t j = 0; j < sh_inter; ++j) dn += act[j] * bf16_to_f32(h_wd[d * sh_inter + j]);
                float ref = bf16_to_f32(h_out[t * D + d]) + g * dn;
                max_sh_d = std::max(max_sh_d, std::fabs(ref - bf16_to_f32(g_out[t * D + d])));
            }
        }
        EXPECT_TRUE(max_gv_d < 2e-2f);
        EXPECT_TRUE(max_sh_d < 2e-2f);
    }

    // 3. Qwen4 Active-Expert Dedup NVFP4 MoE (T=6, K=4, E=16 with duplicate experts) vs 2row reference
    {
        const uint32_t T = 6, K = 4, E = 16, D = 512, inter = 128;
        std::vector<uint16_t> h_x(T * D);
        for (auto& v : h_x) v = f32_to_bf16(dist(rng));
        // Deliberately include cnt=1, 2, 3, and 5 duplicates
        std::vector<int32_t> h_ids = {
            0, 1, 2, 3,
            0, 1, 4, 5,
            0, 2, 6, 7,
            0, 1, 8, 9,
            0, 10, 11, 12,
            2, 13, 14, 15
        };
        std::vector<float> h_wts(T * K);
        for (auto& w : h_wts) w = 0.1f + 0.3f * std::fabs(dist(rng));

        std::vector<uint8_t> wg(E * inter * (D / 2)), wu(E * inter * (D / 2)), wd(E * D * (inter / 2));
        std::vector<uint8_t> wgs(E * inter * (D / 16)), wus(E * inter * (D / 16)), wds(E * D * (inter / 16));
        std::vector<float> ggs(E, 0.05f), ugs(E, 0.05f), dgs(E, 0.05f);
        for (auto& b : wg) b = uint8_t(rng() & 0xFFu);
        for (auto& b : wu) b = uint8_t(rng() & 0xFFu);
        for (auto& b : wd) b = uint8_t(rng() & 0xFFu);
        for (auto& s : wgs) s = 0x38u; // 1.0 in E4M3
        for (auto& s : wus) s = 0x38u;
        for (auto& s : wds) s = 0x38u;

        auto bx = buf_from(h_x.data(), h_x.size() * 2);
        auto bids = buf_from(h_ids.data(), h_ids.size() * 4);
        auto bwts = buf_from(h_wts.data(), h_wts.size() * 4);
        auto bwg = buf_from(wg.data(), wg.size()), bwgs = buf_from(wgs.data(), wgs.size()), bggs = buf_from(ggs.data(), ggs.size() * 4);
        auto bwu = buf_from(wu.data(), wu.size()), bwus = buf_from(wus.data(), wus.size()), bugs = buf_from(ugs.data(), ugs.size() * 4);
        auto bwd = buf_from(wd.data(), wd.size()), bwds = buf_from(wds.data(), wds.size()), bdgs = buf_from(dgs.data(), dgs.size() * 4);

        auto bact_ref = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto bout_ref = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto bact_ded = g_ctx.buf(sizeof(uint16_t) * T * K * inter);
        auto btmp_ded = g_ctx.buf(sizeof(uint16_t) * T * K * D);
        auto bout_ded = g_ctx.buf(sizeof(uint16_t) * T * D);
        auto boff = g_ctx.buf(sizeof(uint32_t) * (E + 1));
        auto bcnt = g_ctx.buf(sizeof(uint32_t) * E);
        auto bstk = g_ctx.buf(sizeof(int32_t) * T * K);
        auto bacte = g_ctx.buf(sizeof(uint32_t) * E);
        auto bind_gu = g_ctx.buf(sizeof(uint32_t) * 3);
        auto bind_dn = g_ctx.buf(sizeof(uint32_t) * 3);

        struct { uint32_t D, inter, K, e_count; } mp{D, inter, K, E};
        struct { uint32_t T, K, E, gu_y, dn_y; } sp{T, K, E, (inter + 3u) / 4u, (D + 15u) / 16u};
        struct { uint32_t T, D, K; } rp{T, D, K};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_moe_nvfp4_gate_up_2row_kernel")];
        [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bids offset:0 atIndex:1];
        [e setBuffer:bwg offset:0 atIndex:2]; [e setBuffer:bwgs offset:0 atIndex:3]; [e setBuffer:bggs offset:0 atIndex:4];
        [e setBuffer:bwu offset:0 atIndex:5]; [e setBuffer:bwus offset:0 atIndex:6]; [e setBuffer:bugs offset:0 atIndex:7];
        [e setBuffer:bact_ref offset:0 atIndex:8]; [e setBytes:&mp length:sizeof(mp) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(T * K, (inter + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_moe_nvfp4_down_2row_kernel")];
        [e setBuffer:bact_ref offset:0 atIndex:0]; [e setBuffer:bids offset:0 atIndex:1]; [e setBuffer:bwts offset:0 atIndex:2];
        [e setBuffer:bwd offset:0 atIndex:3]; [e setBuffer:bwds offset:0 atIndex:4]; [e setBuffer:bdgs offset:0 atIndex:5];
        [e setBuffer:bout_ref offset:0 atIndex:6]; [e setBytes:&mp length:sizeof(mp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(T, (D + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_moe_group_sort_active_kernel")];
        [e setBuffer:bids offset:0 atIndex:0]; [e setBuffer:boff offset:0 atIndex:1]; [e setBuffer:bcnt offset:0 atIndex:2];
        [e setBuffer:bstk offset:0 atIndex:3]; [e setBuffer:bacte offset:0 atIndex:4];
        [e setBuffer:bind_gu offset:0 atIndex:5]; [e setBuffer:bind_dn offset:0 atIndex:6]; [e setBytes:&sp length:sizeof(sp) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_moe_nvfp4_gate_up_dedup_kernel")];
        [e setBuffer:bx offset:0 atIndex:0]; [e setBuffer:bacte offset:0 atIndex:1]; [e setBuffer:boff offset:0 atIndex:2];
        [e setBuffer:bcnt offset:0 atIndex:3]; [e setBuffer:bstk offset:0 atIndex:4];
        [e setBuffer:bwg offset:0 atIndex:5]; [e setBuffer:bwgs offset:0 atIndex:6]; [e setBuffer:bggs offset:0 atIndex:7];
        [e setBuffer:bwu offset:0 atIndex:8]; [e setBuffer:bwus offset:0 atIndex:9]; [e setBuffer:bugs offset:0 atIndex:10];
        [e setBuffer:bact_ded offset:0 atIndex:11]; [e setBytes:&mp length:sizeof(mp) atIndex:12];
        [e dispatchThreadgroupsWithIndirectBuffer:bind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_moe_nvfp4_down_dedup_kernel")];
        [e setBuffer:bact_ded offset:0 atIndex:0]; [e setBuffer:bacte offset:0 atIndex:1]; [e setBuffer:boff offset:0 atIndex:2];
        [e setBuffer:bcnt offset:0 atIndex:3]; [e setBuffer:bstk offset:0 atIndex:4]; [e setBuffer:bwts offset:0 atIndex:5];
        [e setBuffer:bwd offset:0 atIndex:6]; [e setBuffer:bwds offset:0 atIndex:7]; [e setBuffer:bdgs offset:0 atIndex:8];
        [e setBuffer:btmp_ded offset:0 atIndex:9]; [e setBytes:&mp length:sizeof(mp) atIndex:10];
        [e dispatchThreadgroupsWithIndirectBuffer:bind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_moe_down_reduce_kernel")];
        [e setBuffer:btmp_ded offset:0 atIndex:0]; [e setBuffer:bout_ded offset:0 atIndex:1]; [e setBytes:&rp length:sizeof(rp) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const uint16_t* o_r = (const uint16_t*)bout_ref.contents;
        const uint16_t* o_d = (const uint16_t*)bout_ded.contents;
        float max_md = 0.0f;
        for (size_t i = 0; i < (size_t)T * D; ++i)
            max_md = std::max(max_md, std::fabs(bf16_to_f32(o_r[i]) - bf16_to_f32(o_d[i])));
        EXPECT_TRUE(max_md < 5e-2f);
    }

    // 4. Qwen4 2-stage parallel batch argmax vs single-stage reference (L=6, V=10000 with ties)
    {
        const uint32_t L = 6, V = 10000, NB = 64;
        std::vector<uint16_t> h_log(L * V);
        for (auto& v : h_log) v = f32_to_bf16(dist(rng) * 10.0f);
        // Inject exact ties on row 2
        h_log[2 * V + 1234] = f32_to_bf16(99.0f);
        h_log[2 * V + 5678] = f32_to_bf16(99.0f);

        auto blog = g_ctx.buf(h_log.size() * 2);
    memcpy(blog.contents, h_log.data(), h_log.size() * 2);
        auto bref = g_ctx.buf(sizeof(int32_t) * L);
        auto bvals = g_ctx.buf(sizeof(float) * L * NB);
        auto bidxs = g_ctx.buf(sizeof(int32_t) * L * NB);
        auto bnew = g_ctx.buf(sizeof(int32_t) * L);

        struct { uint32_t L, V; } p0{L, V};
        struct { uint32_t L, V, num_blocks; } p1{L, V, NB};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_argmax_batch_kernel")];
        [e setBuffer:blog offset:0 atIndex:0]; [e setBuffer:bref offset:0 atIndex:1]; [e setBytes:&p0 length:sizeof(p0) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_argmax_batch_stage1_kernel")];
        [e setBuffer:blog offset:0 atIndex:0]; [e setBuffer:bvals offset:0 atIndex:1]; [e setBuffer:bidxs offset:0 atIndex:2];
        [e setBytes:&p1 length:sizeof(p1) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(NB, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_argmax_batch_stage2_kernel")];
        [e setBuffer:bvals offset:0 atIndex:0]; [e setBuffer:bidxs offset:0 atIndex:1]; [e setBuffer:bnew offset:0 atIndex:2];
        [e setBytes:&p1 length:sizeof(p1) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(L, 1, 1) threadsPerThreadgroup:MTLSizeMake(NB, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const int32_t* ir = (const int32_t*)bref.contents;
        const int32_t* inew = (const int32_t*)bnew.contents;
        for (uint32_t r = 0; r < L; ++r) EXPECT_TRUE(ir[r] == inew[r]);
        EXPECT_TRUE(inew[2] == 1234);
    }

    // 5. Inkling parallel SIMD moe_group_tokens_active_indirect_kernel vs moe_group_tokens_active_kernel
    {
        const uint32_t total_tk = 64, E = 128, w13_x = 128, w2_x = 288;
        std::vector<int32_t> h_ids(total_tk);
        for (uint32_t i = 0; i < total_tk; ++i) h_ids[i] = int32_t((i * 17u + 3u) % 37u); // 37 active experts with duplicates
        auto bids = buf_from(h_ids.data(), h_ids.size() * 4);
        auto boff_r = g_ctx.buf(sizeof(uint32_t) * (E + 1)), bstk_r = g_ctx.buf(sizeof(uint32_t) * total_tk);
        auto bact_r = g_ctx.buf(sizeof(uint32_t) * E), bcnt_r = g_ctx.buf(sizeof(uint32_t));
        auto boff_n = g_ctx.buf(sizeof(uint32_t) * (E + 1)), bstk_n = g_ctx.buf(sizeof(uint32_t) * total_tk);
        auto bact_n = g_ctx.buf(sizeof(uint32_t) * E), bcnt_n = g_ctx.buf(sizeof(uint32_t));
        auto bw13 = g_ctx.buf(sizeof(uint32_t) * 3), bw2 = g_ctx.buf(sizeof(uint32_t) * 3);

        struct { uint32_t total_tk, E; } gp{total_tk, E};
        struct { uint32_t total_tk, E, w13_x, w2_x; } gip{total_tk, E, w13_x, w2_x};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("moe_group_tokens_active_kernel")];
        [e setBuffer:bids offset:0 atIndex:0]; [e setBuffer:boff_r offset:0 atIndex:1]; [e setBuffer:bstk_r offset:0 atIndex:2];
        [e setBuffer:bact_r offset:0 atIndex:3]; [e setBuffer:bcnt_r offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("moe_group_tokens_active_indirect_kernel")];
        [e setBuffer:bids offset:0 atIndex:0]; [e setBuffer:boff_n offset:0 atIndex:1]; [e setBuffer:bstk_n offset:0 atIndex:2];
        [e setBuffer:bact_n offset:0 atIndex:3]; [e setBuffer:bcnt_n offset:0 atIndex:4];
        [e setBuffer:bw13 offset:0 atIndex:5]; [e setBuffer:bw2 offset:0 atIndex:6]; [e setBytes:&gip length:sizeof(gip) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        uint32_t na_r = ((const uint32_t*)bcnt_r.contents)[0];
        uint32_t na_n = ((const uint32_t*)bcnt_n.contents)[0];
        EXPECT_TRUE(na_r == na_n && na_n == 37u);
        const uint32_t* ind13 = (const uint32_t*)bw13.contents;
        const uint32_t* ind2  = (const uint32_t*)bw2.contents;
        EXPECT_TRUE(ind13[0] == w13_x && ind13[1] == na_n && ind13[2] == 1u);
        EXPECT_TRUE(ind2[0] == w2_x && ind2[1] == na_n && ind2[2] == 1u);
        const uint32_t* off_r = (const uint32_t*)boff_r.contents;
        const uint32_t* off_n = (const uint32_t*)boff_n.contents;
        for (uint32_t i = 0; i <= E; ++i) EXPECT_TRUE(off_r[i] == off_n[i]);
        const uint32_t* act_r = (const uint32_t*)bact_r.contents;
        const uint32_t* act_n = (const uint32_t*)bact_n.contents;
        for (uint32_t i = 0; i < na_n; ++i) EXPECT_TRUE(act_r[i] == act_n[i]);
    }
}

static void test_qwen4_batched_decode_argmax_64() {
    const uint32_t B = 64, V = 4096, NB = 64;
    std::vector<uint16_t> h_log(B * V, f32_to_bf16(-5.0f));
    std::vector<int32_t> expected(B, 0);
    for (uint32_t r = 0; r < B; ++r) {
        int32_t win = (int32_t)((r * 59u + 17u) % V);
        expected[r] = win;
        h_log[r * V + (uint32_t)win] = f32_to_bf16(42.0f + (float)(r & 7u));
        if ((r & 3u) == 0u && win + 100 < (int32_t)V) {
            h_log[r * V + (uint32_t)(win + 100)] = f32_to_bf16(42.0f + (float)(r & 7u));
        }
    }
    auto blog = g_ctx.buf(h_log.size() * 2);
    memcpy(blog.contents, h_log.data(), h_log.size() * 2);
    auto bvals = g_ctx.buf(sizeof(float) * B * NB);
    auto bidxs = g_ctx.buf(sizeof(int32_t) * B * NB);
    auto bout = g_ctx.buf(sizeof(int32_t) * B);
    struct { uint32_t L, V, num_blocks; } p1{B, V, NB};
    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_ctx.pso("qwen4_argmax_batch_stage1_kernel")];
    [e setBuffer:blog offset:0 atIndex:0];
    [e setBuffer:bvals offset:0 atIndex:1];
    [e setBuffer:bidxs offset:0 atIndex:2];
    [e setBytes:&p1 length:sizeof(p1) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(NB, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e setComputePipelineState:g_ctx.pso("qwen4_argmax_batch_stage2_kernel")];
    [e setBuffer:bvals offset:0 atIndex:0];
    [e setBuffer:bidxs offset:0 atIndex:1];
    [e setBuffer:bout offset:0 atIndex:2];
    [e setBytes:&p1 length:sizeof(p1) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(NB, 1, 1)];
    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));
    const int32_t* got = (const int32_t*)bout.contents;
    for (uint32_t r = 0; r < B; ++r) EXPECT_TRUE(got[r] == expected[r]);
}

static void test_inkling_sconv_static_batched_t1_parity() {
    const uint32_t n_seq = 8, C = 256, max_slots = 16;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x(n_seq * C), h_w(C * 4), h_state(max_slots * 3 * C);
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));
    for (auto& v : h_w) v = f32_to_bf16(dist(rng));
    for (auto& v : h_state) v = f32_to_bf16(dist(rng));
    uint32_t slots[8] = {15, 2, 11, 0, 7, 4, 13, 9};

    auto bx = g_ctx.buf(h_x.size() * 2); memcpy(bx.contents, h_x.data(), h_x.size() * 2);
    auto bw = g_ctx.buf(h_w.size() * 2); memcpy(bw.contents, h_w.data(), h_w.size() * 2);
    auto bs_ref = g_ctx.buf(h_state.size() * 2); memcpy(bs_ref.contents, h_state.data(), h_state.size() * 2);
    auto bs_bat = g_ctx.buf(h_state.size() * 2); memcpy(bs_bat.contents, h_state.data(), h_state.size() * 2);
    auto bo_ref = g_ctx.buf(n_seq * C * 2);
    auto bo_bat = g_ctx.buf(n_seq * C * 2);
    auto bdummy = g_ctx.buf(64);

    struct { uint32_t T, C, has_snap; } sp{1u, C, 0u};
    struct { uint32_t n_seq, C, slots[64]; } bp{};
    bp.n_seq = n_seq; bp.C = C;
    for (uint32_t b = 0; b < n_seq; ++b) bp.slots[b] = slots[b];

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (uint32_t b = 0; b < n_seq; ++b) {
        [e setComputePipelineState:g_ctx.pso("sconv_static_kernel")];
        [e setBuffer:bx offset:(size_t)b * C * 2 atIndex:0];
        [e setBuffer:bw offset:0 atIndex:1];
        [e setBuffer:bs_ref offset:(size_t)slots[b] * 3 * C * 2 atIndex:2];
        [e setBuffer:bo_ref offset:(size_t)b * C * 2 atIndex:3];
        [e setBuffer:bdummy offset:0 atIndex:4];
        [e setBytes:&sp length:sizeof(sp) atIndex:5];
        [e dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e setComputePipelineState:g_ctx.pso("sconv_static_batched_t1_kernel")];
    [e setBuffer:bx offset:0 atIndex:0];
    [e setBuffer:bw offset:0 atIndex:1];
    [e setBuffer:bs_bat offset:0 atIndex:2];
    [e setBuffer:bo_bat offset:0 atIndex:3];
    [e setBytes:&bp length:sizeof(bp) atIndex:4];
    [e dispatchThreads:MTLSizeMake(C, n_seq, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    EXPECT_TRUE(memcmp(bo_ref.contents, bo_bat.contents, n_seq * C * 2) == 0);
    EXPECT_TRUE(memcmp(bs_ref.contents, bs_bat.contents, h_state.size() * 2) == 0);
}

static void test_qwen4_quant_bf16_to_nvfp4_and_gather_parity() {
    {
        const uint32_t M = 4, N = 64, K = 128;
        const float gscale = 1.0f / 64.0f;
        std::mt19937 rng(2026);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        std::vector<uint16_t> h_x(M * K), h_w(N * K);
        for (auto& v : h_x) v = f32_to_bf16(dist(rng));
        for (uint32_t n = 0; n < N; ++n) {
            float row_scale = (n == 0) ? 0.0f : ((n == 1) ? 0.02f : 1.0f);
            for (uint32_t k = 0; k < K; ++k) {
                h_w[n * K + k] = f32_to_bf16(dist(rng) * row_scale);
            }
        }
        auto bx = g_ctx.buf(h_x.size() * 2, h_x.data());
        auto bw_bf = g_ctx.buf(h_w.size() * 2, h_w.data());
        auto bw_q = g_ctx.buf((size_t)N * (K / 2));
        auto bw_sc = g_ctx.buf((size_t)N * (K / 16));
        auto by_f32 = g_ctx.buf((size_t)M * N * sizeof(float));
        auto by_bf = g_ctx.buf((size_t)M * N * sizeof(uint16_t));

        struct { uint32_t N, K; float gscale; } qp{N, K, gscale};
        struct { uint32_t M, N, K, out_fp32; float gscale; } lp_f32{M, N, K, 1u, gscale};
        struct { uint32_t M, N, K, out_fp32; float gscale; } lp_bf{M, N, K, 0u, gscale};

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_quant_bf16_to_nvfp4_kernel")];
        [e setBuffer:bw_bf offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBytes:&qp length:sizeof(qp) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(((K / 16u) + 255u) / 256u, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBuffer:by_bf offset:0 atIndex:3];
        [e setBuffer:by_f32 offset:0 atIndex:4];
        [e setBytes:&lp_f32 length:sizeof(lp_f32) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBuffer:by_bf offset:0 atIndex:3];
        [e setBuffer:by_f32 offset:0 atIndex:4];
        [e setBytes:&lp_bf length:sizeof(lp_bf) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        const float* got_f32 = (const float*)by_f32.contents;
        const uint16_t* got_bf = (const uint16_t*)by_bf.contents;
        double dot_rg = 0.0, norm_r = 0.0, norm_g = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    ref += bf16_to_f32(h_x[m * K + k]) * bf16_to_f32(h_w[n * K + k]);
                }
                float g = got_f32[m * N + n];
                EXPECT_TRUE(std::isfinite(g));
                if (n == 0) EXPECT_TRUE(std::fabs(g) < 1e-6f);
                EXPECT_TRUE(std::fabs(bf16_to_f32(got_bf[m * N + n]) - g) <= 0.05f * std::max(1.0f, std::fabs(g)));
                dot_rg += (double)ref * (double)g;
                norm_r += (double)ref * (double)ref;
                norm_g += (double)g * (double)g;
            }
        }
        double cos_sim = dot_rg / std::sqrt(norm_r * norm_g);
        EXPECT_TRUE(cos_sim > 0.99);
    }

    {
        const uint32_t total_T = 32, B = 5, D = 128;
        std::vector<uint16_t> hx(total_T * D);
        for (uint32_t i = 0; i < total_T * D; ++i) hx[i] = (uint16_t)(0x3C00u + (i % 1024u));
        std::vector<uint32_t> hidx = {3u, 0u, 31u, 17u, 9u};
        auto bx = g_ctx.buf(hx.size() * 2, hx.data());
        auto bidx = g_ctx.buf(hidx.size() * 4, hidx.data());
        auto by = g_ctx.buf((size_t)B * D * 2);
        struct { uint32_t B, D; } gp{B, D};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_ctx.pso("qwen4_gather_rows_bf16_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bidx offset:0 atIndex:1];
        [e setBuffer:by offset:0 atIndex:2];
        [e setBytes:&gp length:sizeof(gp) atIndex:3];
        [e dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        const uint16_t* gy = (const uint16_t*)by.contents;
        for (uint32_t b = 0; b < B; ++b) {
            EXPECT_TRUE(memcmp(gy + (size_t)b * D, hx.data() + (size_t)hidx[b] * D, D * 2) == 0);
        }
    }
}

static void test_qwen4_nvfp4_gemv4_and_mpp_gemm_parity() {
    const uint32_t M = 37, N = 131, K = 144;
    const float gscale = 1.0f / 64.0f;
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<uint16_t> h_x(M * K), h_w(N * K);
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));
    for (auto& v : h_w) v = f32_to_bf16(dist(rng));

    auto bx = g_ctx.buf(h_x.size() * 2, h_x.data());
    auto bw_bf = g_ctx.buf(h_w.size() * 2, h_w.data());
    auto bw_q = g_ctx.buf((size_t)N * (K / 2));
    auto bw_sc = g_ctx.buf((size_t)N * (K / 16));
    auto by_ref_m1 = g_ctx.buf((size_t)N * sizeof(float));
    auto by_g4_m1 = g_ctx.buf((size_t)N * sizeof(float));
    auto by_g4_bf = g_ctx.buf((size_t)N * sizeof(uint16_t));
    auto by_ref_gemm = g_ctx.buf((size_t)M * N * sizeof(float));
    auto by_mpp_gemm = g_ctx.buf((size_t)M * N * sizeof(float));
    auto by_mpp_bf = g_ctx.buf((size_t)M * N * sizeof(uint16_t));
    auto bdummy = g_ctx.buf(64);

    struct { uint32_t N, K; float gscale; } qp{N, K, gscale};
    struct { uint32_t M, N, K, out_fp32; float gscale; } lp1{1u, N, K, 1u, gscale};
    struct { uint32_t M, N, K, out_fp32; float gscale; } lp1_bf{1u, N, K, 0u, gscale};
    struct { uint32_t M, N, K, out_fp32; float gscale; } lpm{M, N, K, 1u, gscale};
    struct { uint32_t M, N, K, out_fp32; float gscale; } lpm_bf{M, N, K, 0u, gscale};

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_ctx.pso("qwen4_quant_bf16_to_nvfp4_kernel")];
    [e setBuffer:bw_bf offset:0 atIndex:0];
    [e setBuffer:bw_q offset:0 atIndex:1];
    [e setBuffer:bw_sc offset:0 atIndex:2];
    [e setBytes:&qp length:sizeof(qp) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((K / 16u) + 255u) / 256u, N, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_kernel")];
    [e setBuffer:bx offset:0 atIndex:0];
    [e setBuffer:bw_q offset:0 atIndex:1];
    [e setBuffer:bw_sc offset:0 atIndex:2];
    [e setBuffer:bdummy offset:0 atIndex:3];
    [e setBuffer:by_ref_m1 offset:0 atIndex:4];
    [e setBytes:&lp1 length:sizeof(lp1) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_gemv4_kernel")];
    [e setBuffer:bx offset:0 atIndex:0];
    [e setBuffer:bw_q offset:0 atIndex:1];
    [e setBuffer:bw_sc offset:0 atIndex:2];
    [e setBuffer:bdummy offset:0 atIndex:3];
    [e setBuffer:by_g4_m1 offset:0 atIndex:4];
    [e setBytes:&lp1 length:sizeof(lp1) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_gemv4_kernel")];
    [e setBuffer:bx offset:0 atIndex:0];
    [e setBuffer:bw_q offset:0 atIndex:1];
    [e setBuffer:bw_sc offset:0 atIndex:2];
    [e setBuffer:by_g4_bf offset:0 atIndex:3];
    [e setBuffer:bdummy offset:0 atIndex:4];
    [e setBytes:&lp1_bf length:sizeof(lp1_bf) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    id<MTLFunction> fn_mpp = [g_ctx.lib newFunctionWithName:@"qwen4_linear_nvfp4_mpp64_kernel"];
    const bool has_mpp = (fn_mpp != nil);

    if (has_mpp) {
        [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBuffer:bdummy offset:0 atIndex:3];
        [e setBuffer:by_ref_gemm offset:0 atIndex:4];
        [e setBytes:&lpm length:sizeof(lpm) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_mpp64_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBuffer:bdummy offset:0 atIndex:3];
        [e setBuffer:by_mpp_gemm offset:0 atIndex:4];
        [e setBytes:&lpm length:sizeof(lpm) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [e setComputePipelineState:g_ctx.pso("qwen4_linear_nvfp4_mpp64_kernel")];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bw_q offset:0 atIndex:1];
        [e setBuffer:bw_sc offset:0 atIndex:2];
        [e setBuffer:by_mpp_bf offset:0 atIndex:3];
        [e setBuffer:bdummy offset:0 atIndex:4];
        [e setBytes:&lpm_bf length:sizeof(lpm_bf) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    const float* ref1 = (const float*)by_ref_m1.contents;
    const float* g4 = (const float*)by_g4_m1.contents;
    const uint16_t* g4_bf = (const uint16_t*)by_g4_bf.contents;
    for (uint32_t n = 0; n < N; ++n) {
        EXPECT_TRUE(std::fabs(g4[n] - ref1[n]) <= 1e-4f * std::max(1.0f, std::fabs(ref1[n])));
        EXPECT_TRUE(std::fabs(bf16_to_f32(g4_bf[n]) - ref1[n]) <= 2e-2f * std::max(1.0f, std::fabs(ref1[n])));
    }

    if (has_mpp) {
        const float* refm = (const float*)by_ref_gemm.contents;
        const float* mpp = (const float*)by_mpp_gemm.contents;
        const uint16_t* mpp_bf = (const uint16_t*)by_mpp_bf.contents;
        for (uint32_t i = 0; i < M * N; ++i) {
            EXPECT_TRUE(std::fabs(mpp[i] - refm[i]) <= 2e-2f * std::max(1.0f, std::fabs(refm[i])));
            EXPECT_TRUE(std::fabs(bf16_to_f32(mpp_bf[i]) - refm[i]) <= 3e-2f * std::max(1.0f, std::fabs(refm[i])));
        }
    }
}

static void test_mtlio_async_submit_finish_parity() {
    if (@available(macOS 14.0, *)) {
        const uint32_t N = 256;
        std::vector<uint8_t> raw(8192, 0u);
        const size_t off_bf = 137u;
        const size_t off_f32 = 4099u;
        std::vector<uint16_t> h_src(N);
        for (uint32_t i = 0; i < N; ++i) h_src[i] = f32_to_bf16(0.5f + 0.01f * (float)i);
        const float h_gs = 0.375f;
        memcpy(raw.data() + off_bf, h_src.data(), N * sizeof(uint16_t));
        memcpy(raw.data() + off_f32, &h_gs, sizeof(float));

        char tmpl[] = "/tmp/wg_mtlio_test_XXXXXX";
        int fd = mkstemp(tmpl);
        EXPECT_TRUE(fd >= 0);
        if (fd < 0) return;
        ssize_t nw = write(fd, raw.data(), raw.size());
        close(fd);
        EXPECT_TRUE(nw == (ssize_t)raw.size());

        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmpl]];
        id<MTLIOFileHandle> fh = [g_ctx.dev newIOFileHandleWithURL:url error:&err];
        MTLIOCommandQueueDescriptor* desc = [MTLIOCommandQueueDescriptor new];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> ioq = [g_ctx.dev newIOCommandQueueWithDescriptor:desc error:&err];
        id<MTLSharedEvent> ev = [g_ctx.dev newSharedEvent];
        EXPECT_TRUE(fh != nil && ioq != nil && ev != nil);

        auto b_dst = g_ctx.buf(N * sizeof(uint16_t));
        auto b_gs = g_ctx.buf(sizeof(float));
        auto b_out = g_ctx.buf(N * sizeof(uint16_t));
        memset(b_dst.contents, 0, b_dst.length);
        memset(b_gs.contents, 0, b_gs.length);

        id<MTLIOCommandBuffer> iocb = [ioq commandBuffer];
        [iocb loadBuffer:b_dst offset:0 size:N * sizeof(uint16_t) sourceHandle:fh sourceHandleOffset:off_bf];
        [iocb loadBuffer:b_gs offset:0 size:sizeof(float) sourceHandle:fh sourceHandleOffset:off_f32];
        [iocb signalEvent:ev value:1ull];
        [iocb commit];

        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        [cb encodeWaitForEvent:ev value:1ull];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t n_elems = N;
        [enc setComputePipelineState:g_ctx.pso("qwen4_bf16_copy_kernel")];
        [enc setBuffer:b_dst offset:0 atIndex:0];
        [enc setBuffer:b_out offset:0 atIndex:1];
        [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));
        unlink(tmpl);

        EXPECT_TRUE(memcmp(b_out.contents, h_src.data(), N * sizeof(uint16_t)) == 0);
        EXPECT_TRUE(memcmp(b_gs.contents, &h_gs, sizeof(float)) == 0);
    }
}

static void test_qwen4_kv_nvme_staged_prep_and_gathered_attn_parity() {
    const uint32_t Hq = 16, Hkv = 2, HD = 256, compress_ratio = 4, group_budget = 8;
    const uint32_t seq_len = 66, T = 3, start_pos = seq_len - T;
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.2f);

    std::vector<uint16_t> h_kc(seq_len * Hkv * HD), h_vc(seq_len * Hkv * HD);
    for (auto& v : h_kc) v = f32_to_bf16(dist(rng));
    for (auto& v : h_vc) v = f32_to_bf16(dist(rng));

    std::vector<uint16_t> h_qproj(T * Hq * 2 * HD), h_kin(T * Hkv * HD), h_vin(T * Hkv * HD);
    std::vector<uint16_t> h_qnorm(HD, f32_to_bf16(0.0f)), h_knorm(HD, f32_to_bf16(0.0f));
    for (auto& v : h_qproj) v = f32_to_bf16(dist(rng));
    for (auto& v : h_kin) v = f32_to_bf16(dist(rng));
    for (auto& v : h_vin) v = f32_to_bf16(dist(rng));

    auto b_qproj = g_ctx.buf(h_qproj.size() * 2, h_qproj.data());
    auto b_kin = g_ctx.buf(h_kin.size() * 2, h_kin.data());
    auto b_vin = g_ctx.buf(h_vin.size() * 2, h_vin.data());
    auto b_qnorm = g_ctx.buf(h_qnorm.size() * 2, h_qnorm.data());
    auto b_knorm = g_ctx.buf(h_knorm.size() * 2, h_knorm.data());
    auto b_q_ref = g_ctx.buf(T * Hq * HD * 2);
    auto b_g_ref = g_ctx.buf(T * Hq * HD * 2);
    auto b_q_stg = g_ctx.buf(T * Hq * HD * 2);
    auto b_g_stg = g_ctx.buf(T * Hq * HD * 2);
    auto b_kc_ref = g_ctx.buf(h_kc.size() * 2, h_kc.data());
    auto b_vc_ref = g_ctx.buf(h_vc.size() * 2, h_vc.data());
    auto b_k_stg = g_ctx.buf(T * Hkv * HD * 2);
    auto b_v_stg = g_ctx.buf(T * Hkv * HD * 2);

    struct { uint32_t T, start_pos, Hq, Hkv, head_dim, rotary_dim; float rope_theta, eps; } pp{
        T, start_pos, Hq, Hkv, HD, 64u, 1000000.0f, 1e-6f
    };

    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_ctx.pso("qwen4_attn_qk_prep_kernel")];
    [e setBuffer:b_qproj offset:0 atIndex:0];
    [e setBuffer:b_kin offset:0 atIndex:1];
    [e setBuffer:b_vin offset:0 atIndex:2];
    [e setBuffer:b_qnorm offset:0 atIndex:3];
    [e setBuffer:b_knorm offset:0 atIndex:4];
    [e setBuffer:b_q_ref offset:0 atIndex:5];
    [e setBuffer:b_g_ref offset:0 atIndex:6];
    [e setBuffer:b_kc_ref offset:0 atIndex:7];
    [e setBuffer:b_vc_ref offset:0 atIndex:8];
    [e setBytes:&pp length:sizeof(pp) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];

    [e setComputePipelineState:g_ctx.pso("qwen4_attn_qk_prep_staged_kernel")];
    [e setBuffer:b_qproj offset:0 atIndex:0];
    [e setBuffer:b_kin offset:0 atIndex:1];
    [e setBuffer:b_vin offset:0 atIndex:2];
    [e setBuffer:b_qnorm offset:0 atIndex:3];
    [e setBuffer:b_knorm offset:0 atIndex:4];
    [e setBuffer:b_q_stg offset:0 atIndex:5];
    [e setBuffer:b_g_stg offset:0 atIndex:6];
    [e setBuffer:b_k_stg offset:0 atIndex:7];
    [e setBuffer:b_v_stg offset:0 atIndex:8];
    [e setBytes:&pp length:sizeof(pp) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(T, Hq + Hkv, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    EXPECT_TRUE(memcmp(b_q_ref.contents, b_q_stg.contents, T * Hq * HD * 2) == 0);
    EXPECT_TRUE(memcmp(b_g_ref.contents, b_g_stg.contents, T * Hq * HD * 2) == 0);
    size_t tok_bytes = (size_t)Hkv * HD * 2;
    EXPECT_TRUE(memcmp((const uint8_t*)b_kc_ref.contents + start_pos * tok_bytes, b_k_stg.contents, T * tok_bytes) == 0);
    EXPECT_TRUE(memcmp((const uint8_t*)b_vc_ref.contents + start_pos * tok_bytes, b_v_stg.contents, T * tok_bytes) == 0);

    std::vector<int32_t> h_sel_glob(T * group_budget, -1);
    for (uint32_t t = 0; t < T; ++t) {
        int32_t gset[8] = {0, 1, 2, 3, 5, 8, 12, 14};
        for (uint32_t i = 0; i < group_budget; ++i) h_sel_glob[t * group_budget + i] = gset[i];
    }
    std::vector<int32_t> uniq = {0, 1, 2, 3, 5, 8, 12, 14, 15, 16};
    std::vector<int32_t> h_sel_loc(T * group_budget, -1);
    std::vector<uint32_t> h_tail_loc(T, 0u);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < group_budget; ++i) {
            int32_t g = h_sel_glob[t * group_budget + i];
            for (size_t u = 0; u < uniq.size(); ++u) {
                if (uniq[u] == g) { h_sel_loc[t * group_budget + i] = (int32_t)u; break; }
            }
        }
        uint32_t pos = start_pos + t;
        int32_t tg = (int32_t)((pos + 1u) / compress_ratio);
        for (size_t u = 0; u < uniq.size(); ++u) {
            if (uniq[u] == tg) { h_tail_loc[t] = (uint32_t)u; break; }
        }
    }

    size_t grp_bytes = (size_t)compress_ratio * tok_bytes;
    auto b_kg = g_ctx.buf(uniq.size() * grp_bytes);
    auto b_vg = g_ctx.buf(uniq.size() * grp_bytes);
    memset(b_kg.contents, 0, b_kg.length);
    memset(b_vg.contents, 0, b_vg.length);
    for (size_t u = 0; u < uniq.size(); ++u) {
        size_t tok0 = (size_t)uniq[u] * compress_ratio;
        size_t cnt = std::min<size_t>(compress_ratio, seq_len - tok0);
        memcpy((uint8_t*)b_kg.contents + u * grp_bytes, (const uint8_t*)b_kc_ref.contents + tok0 * tok_bytes, cnt * tok_bytes);
        memcpy((uint8_t*)b_vg.contents + u * grp_bytes, (const uint8_t*)b_vc_ref.contents + tok0 * tok_bytes, cnt * tok_bytes);
    }

    auto b_sel_glob = g_ctx.buf(h_sel_glob.size() * 4, h_sel_glob.data());
    auto b_sel_loc = g_ctx.buf(h_sel_loc.size() * 4, h_sel_loc.data());
    auto b_tail_loc = g_ctx.buf(h_tail_loc.size() * 4, h_tail_loc.data());
    auto b_out_ref = g_ctx.buf(T * Hq * HD * 2);
    auto b_out_gat = g_ctx.buf(T * Hq * HD * 2);

    struct { uint32_t T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget, use_sparse; } ap{
        T, start_pos, Hq, Hkv, HD, compress_ratio, group_budget, 1u
    };

    cb = [g_ctx.q commandBuffer];
    e = [cb computeCommandEncoder];
    [e setComputePipelineState:g_ctx.pso("qwen4_sparse_attn_prefill_gqa8_kernel")];
    [e setBuffer:b_q_ref offset:0 atIndex:0];
    [e setBuffer:b_g_ref offset:0 atIndex:1];
    [e setBuffer:b_kc_ref offset:0 atIndex:2];
    [e setBuffer:b_vc_ref offset:0 atIndex:3];
    [e setBuffer:b_sel_glob offset:0 atIndex:4];
    [e setBuffer:b_out_ref offset:0 atIndex:5];
    [e setBytes:&ap length:sizeof(ap) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(T, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [e setComputePipelineState:g_ctx.pso("qwen4_sparse_attn_gathered_gqa8_kernel")];
    [e setBuffer:b_q_stg offset:0 atIndex:0];
    [e setBuffer:b_g_stg offset:0 atIndex:1];
    [e setBuffer:b_kg offset:0 atIndex:2];
    [e setBuffer:b_vg offset:0 atIndex:3];
    [e setBuffer:b_sel_loc offset:0 atIndex:4];
    [e setBuffer:b_tail_loc offset:0 atIndex:5];
    [e setBuffer:b_out_gat offset:0 atIndex:6];
    [e setBytes:&ap length:sizeof(ap) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(T, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    EXPECT_TRUE(g_ctx.run_cb(cb));

    EXPECT_TRUE(memcmp(b_out_ref.contents, b_out_gat.contents, T * Hq * HD * 2) == 0);
}

static void test_qwen4_verify_rollback_snapshots_parity() {
    auto p_cconv = g_ctx.pso("qwen4_causal_conv1d_silu_kernel");
    auto p_cconv_snaps = g_ctx.pso("qwen4_causal_conv1d_silu_snaps_kernel");
    auto p_delta = g_ctx.pso("qwen4_gated_delta_rule_kernel");
    auto p_delta_snaps = g_ctx.pso("qwen4_gated_delta_rule_snaps_kernel");
    auto p_qsa = g_ctx.pso("qwen4_qsa_k_compress_kernel");
    auto p_qsa_snaps = g_ctx.pso("qwen4_qsa_k_compress_snaps_kernel");
    auto p_ple = g_ctx.pso("qwen4_dilated_conv1d_silu_add_kernel");
    auto p_ple_snaps = g_ctx.pso("qwen4_dilated_conv1d_silu_add_snaps_kernel");
    EXPECT_TRUE(p_cconv && p_cconv_snaps && p_delta && p_delta_snaps);
    EXPECT_TRUE(p_qsa && p_qsa_snaps && p_ple && p_ple_snaps);

    const uint32_t L = 6u;
    std::mt19937 rng(20260419u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    {
        const uint32_t C = 256u;
        const uint32_t K = 4u;
        const size_t state_bytes = sizeof(uint16_t) * (K - 1u) * C;
        struct Q4CausalConvP { uint32_t T; uint32_t C; uint32_t K; };

        auto b_x = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * C);
        auto b_w = g_ctx.buf(sizeof(uint16_t) * C * K);
        auto b_init = g_ctx.buf(state_bytes);
        auto b_state_v = g_ctx.buf(state_bytes);
        auto b_out_v = g_ctx.buf(sizeof(uint16_t) * L * C);
        auto b_snaps = g_ctx.buf(state_bytes * L);
        for (size_t i = 0; i < (size_t)(L + 1u) * C; ++i) ((uint16_t*)b_x.contents)[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < (size_t)C * K; ++i) ((uint16_t*)b_w.contents)[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < (size_t)(K - 1u) * C; ++i) ((uint16_t*)b_init.contents)[i] = f32_to_bf16(dist(rng));
        memcpy(b_state_v.contents, b_init.contents, state_bytes);

        Q4CausalConvP pv{L, C, K};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_cconv_snaps];
        [e setBuffer:b_x offset:0 atIndex:0];
        [e setBuffer:b_w offset:0 atIndex:1];
        [e setBuffer:b_state_v offset:0 atIndex:2];
        [e setBuffer:b_out_v offset:0 atIndex:3];
        [e setBuffer:b_snaps offset:0 atIndex:4];
        [e setBytes:&pv length:sizeof(pv) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        auto b_state_rb = g_ctx.buf(state_bytes);
        auto b_state_ref = g_ctx.buf(state_bytes);
        auto b_out_rb = g_ctx.buf(sizeof(uint16_t) * C);
        auto b_out_ref = g_ctx.buf(sizeof(uint16_t) * C);
        for (uint32_t accepted = 1u; accepted < L; ++accepted) {
            memcpy(b_state_ref.contents, b_init.contents, state_bytes);
            Q4CausalConvP p1{1u, C, K};
            id<MTLCommandBuffer> cb_r = [g_ctx.q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb_r blitCommandEncoder];
            [bl copyFromBuffer:b_snaps sourceOffset:(size_t)(accepted - 1u) * state_bytes
                      toBuffer:b_state_rb destinationOffset:0 size:state_bytes];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> er = [cb_r computeCommandEncoder];
            [er setComputePipelineState:p_cconv];
            for (uint32_t t = 0u; t < accepted; ++t) {
                [er setBuffer:b_x offset:(size_t)t * C * sizeof(uint16_t) atIndex:0];
                [er setBuffer:b_w offset:0 atIndex:1];
                [er setBuffer:b_state_ref offset:0 atIndex:2];
                [er setBuffer:b_out_ref offset:0 atIndex:3];
                [er setBytes:&p1 length:sizeof(p1) atIndex:4];
                [er dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [er endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_r));
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);

            id<MTLCommandBuffer> cb_f = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cb_f computeCommandEncoder];
            [ef setComputePipelineState:p_cconv];
            [ef setBuffer:b_x offset:(size_t)L * C * sizeof(uint16_t) atIndex:0];
            [ef setBuffer:b_w offset:0 atIndex:1];
            [ef setBuffer:b_state_rb offset:0 atIndex:2];
            [ef setBuffer:b_out_rb offset:0 atIndex:3];
            [ef setBytes:&p1 length:sizeof(p1) atIndex:4];
            [ef dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ef setBuffer:b_state_ref offset:0 atIndex:2];
            [ef setBuffer:b_out_ref offset:0 atIndex:3];
            [ef dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ef endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_f));
            EXPECT_TRUE(memcmp(b_out_rb.contents, b_out_ref.contents, sizeof(uint16_t) * C) == 0);
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);
        }
    }

    {
        const uint32_t lin_kh = 2u;
        const uint32_t lin_vh = 4u;
        const uint32_t HD = 128u;
        const uint32_t val_dim = lin_vh * HD;
        const uint32_t qkv_dim = lin_kh * HD * 2u + val_dim;
        const size_t state_bytes = sizeof(float) * lin_vh * HD * HD;
        struct Q4DeltaRuleP { uint32_t T; uint32_t n_kh; uint32_t n_vh; uint32_t hd; };

        auto b_qkv = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * qkv_dim);
        auto b_a = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * lin_vh);
        auto b_b = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * lin_vh);
        auto b_Alog = g_ctx.buf(sizeof(uint16_t) * lin_vh);
        auto b_dt = g_ctx.buf(sizeof(uint16_t) * lin_vh);
        auto b_init = g_ctx.buf(state_bytes);
        auto b_state_v = g_ctx.buf(state_bytes);
        auto b_out_v = g_ctx.buf(sizeof(uint16_t) * L * val_dim);
        auto b_snaps = g_ctx.buf(state_bytes * L);
        for (size_t i = 0; i < (size_t)(L + 1u) * qkv_dim; ++i) ((uint16_t*)b_qkv.contents)[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < (size_t)(L + 1u) * lin_vh; ++i) {
            ((uint16_t*)b_a.contents)[i] = f32_to_bf16(dist(rng));
            ((uint16_t*)b_b.contents)[i] = f32_to_bf16(dist(rng));
        }
        for (uint32_t h = 0; h < lin_vh; ++h) {
            ((uint16_t*)b_Alog.contents)[h] = f32_to_bf16(-1.4f - 0.15f * (float)h);
            ((uint16_t*)b_dt.contents)[h] = f32_to_bf16(-0.35f);
        }
        for (size_t i = 0; i < (size_t)lin_vh * HD * HD; ++i) ((float*)b_init.contents)[i] = 0.05f * dist(rng);
        memcpy(b_state_v.contents, b_init.contents, state_bytes);

        Q4DeltaRuleP pv{L, lin_kh, lin_vh, HD};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_delta_snaps];
        [e setBuffer:b_qkv offset:0 atIndex:0];
        [e setBuffer:b_a offset:0 atIndex:1];
        [e setBuffer:b_b offset:0 atIndex:2];
        [e setBuffer:b_Alog offset:0 atIndex:3];
        [e setBuffer:b_dt offset:0 atIndex:4];
        [e setBuffer:b_state_v offset:0 atIndex:5];
        [e setBuffer:b_out_v offset:0 atIndex:6];
        [e setBuffer:b_snaps offset:0 atIndex:7];
        [e setBytes:&pv length:sizeof(pv) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        auto b_state_rb = g_ctx.buf(state_bytes);
        auto b_state_ref = g_ctx.buf(state_bytes);
        auto b_out_rb = g_ctx.buf(sizeof(uint16_t) * val_dim);
        auto b_out_ref = g_ctx.buf(sizeof(uint16_t) * val_dim);
        for (uint32_t accepted = 1u; accepted < L; ++accepted) {
            memcpy(b_state_ref.contents, b_init.contents, state_bytes);
            Q4DeltaRuleP p1{1u, lin_kh, lin_vh, HD};
            id<MTLCommandBuffer> cb_r = [g_ctx.q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb_r blitCommandEncoder];
            [bl copyFromBuffer:b_snaps sourceOffset:(size_t)(accepted - 1u) * state_bytes
                      toBuffer:b_state_rb destinationOffset:0 size:state_bytes];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> er = [cb_r computeCommandEncoder];
            [er setComputePipelineState:p_delta];
            for (uint32_t t = 0u; t < accepted; ++t) {
                [er setBuffer:b_qkv offset:(size_t)t * qkv_dim * sizeof(uint16_t) atIndex:0];
                [er setBuffer:b_a offset:(size_t)t * lin_vh * sizeof(uint16_t) atIndex:1];
                [er setBuffer:b_b offset:(size_t)t * lin_vh * sizeof(uint16_t) atIndex:2];
                [er setBuffer:b_Alog offset:0 atIndex:3];
                [er setBuffer:b_dt offset:0 atIndex:4];
                [er setBuffer:b_state_ref offset:0 atIndex:5];
                [er setBuffer:b_out_ref offset:0 atIndex:6];
                [er setBytes:&p1 length:sizeof(p1) atIndex:7];
                [er dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [er endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_r));
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);

            id<MTLCommandBuffer> cb_f = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cb_f computeCommandEncoder];
            [ef setComputePipelineState:p_delta];
            [ef setBuffer:b_qkv offset:(size_t)L * qkv_dim * sizeof(uint16_t) atIndex:0];
            [ef setBuffer:b_a offset:(size_t)L * lin_vh * sizeof(uint16_t) atIndex:1];
            [ef setBuffer:b_b offset:(size_t)L * lin_vh * sizeof(uint16_t) atIndex:2];
            [ef setBuffer:b_Alog offset:0 atIndex:3];
            [ef setBuffer:b_dt offset:0 atIndex:4];
            [ef setBuffer:b_state_rb offset:0 atIndex:5];
            [ef setBuffer:b_out_rb offset:0 atIndex:6];
            [ef setBytes:&p1 length:sizeof(p1) atIndex:7];
            [ef dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [ef setBuffer:b_state_ref offset:0 atIndex:5];
            [ef setBuffer:b_out_ref offset:0 atIndex:6];
            [ef dispatchThreadgroups:MTLSizeMake(lin_vh, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [ef endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_f));
            EXPECT_TRUE(memcmp(b_out_rb.contents, b_out_ref.contents, sizeof(uint16_t) * val_dim) == 0);
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);
        }
    }

    {
        const uint32_t start_pos = 14u;
        const uint32_t idx_heads = 4u;
        const uint32_t idx_dim = 128u;
        const uint32_t cr = 4u;
        const uint32_t stride = (idx_heads + 1u) * idx_dim;
        const uint32_t max_grps = (start_pos + L + 1u) / cr + 2u;
        const size_t tail_bytes = sizeof(uint16_t) * cr * idx_dim;
        const size_t comp_bytes = sizeof(uint16_t) * max_grps * idx_dim;
        struct Q4QsaPrepP { uint32_t T; uint32_t start_pos; uint32_t n_heads; uint32_t head_dim; uint32_t rotary_dim; uint32_t cr; float theta; float eps; };

        auto b_idx = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * stride);
        auto b_knorm = g_ctx.buf(sizeof(uint16_t) * idx_dim);
        auto b_init_tail = g_ctx.buf(tail_bytes);
        auto b_tail_v = g_ctx.buf(tail_bytes);
        auto b_comp_v = g_ctx.buf(comp_bytes);
        auto b_snaps = g_ctx.buf(tail_bytes * L);
        for (size_t i = 0; i < (size_t)(L + 1u) * stride; ++i) ((uint16_t*)b_idx.contents)[i] = f32_to_bf16(dist(rng));
        for (uint32_t d = 0; d < idx_dim; ++d) ((uint16_t*)b_knorm.contents)[d] = f32_to_bf16(0.1f * dist(rng));
        for (size_t i = 0; i < (size_t)cr * idx_dim; ++i) ((uint16_t*)b_init_tail.contents)[i] = f32_to_bf16(dist(rng));
        memcpy(b_tail_v.contents, b_init_tail.contents, tail_bytes);
        memset(b_comp_v.contents, 0, comp_bytes);

        Q4QsaPrepP pv{L, start_pos, idx_heads, idx_dim, 64u, cr, 1000000.0f, 1e-6f};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_qsa_snaps];
        [e setBuffer:b_idx offset:0 atIndex:0];
        [e setBuffer:b_knorm offset:0 atIndex:1];
        [e setBuffer:b_tail_v offset:0 atIndex:2];
        [e setBuffer:b_comp_v offset:0 atIndex:3];
        [e setBuffer:b_snaps offset:0 atIndex:4];
        [e setBytes:&pv length:sizeof(pv) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        auto b_tail_rb = g_ctx.buf(tail_bytes);
        auto b_tail_ref = g_ctx.buf(tail_bytes);
        auto b_comp_rb = g_ctx.buf(comp_bytes);
        auto b_comp_ref = g_ctx.buf(comp_bytes);
        for (uint32_t accepted = 1u; accepted < L; ++accepted) {
            memcpy(b_tail_ref.contents, b_init_tail.contents, tail_bytes);
            memset(b_comp_rb.contents, 0, comp_bytes);
            memset(b_comp_ref.contents, 0, comp_bytes);
            id<MTLCommandBuffer> cb_r = [g_ctx.q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb_r blitCommandEncoder];
            [bl copyFromBuffer:b_snaps sourceOffset:(size_t)(accepted - 1u) * tail_bytes
                      toBuffer:b_tail_rb destinationOffset:0 size:tail_bytes];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> er = [cb_r computeCommandEncoder];
            [er setComputePipelineState:p_qsa];
            for (uint32_t t = 0u; t < accepted; ++t) {
                Q4QsaPrepP pt{1u, start_pos + t, idx_heads, idx_dim, 64u, cr, 1000000.0f, 1e-6f};
                [er setBuffer:b_idx offset:(size_t)t * stride * sizeof(uint16_t) atIndex:0];
                [er setBuffer:b_knorm offset:0 atIndex:1];
                [er setBuffer:b_tail_ref offset:0 atIndex:2];
                [er setBuffer:b_comp_ref offset:0 atIndex:3];
                [er setBytes:&pt length:sizeof(pt) atIndex:4];
                [er dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            }
            [er endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_r));
            EXPECT_TRUE(memcmp(b_tail_rb.contents, b_tail_ref.contents, tail_bytes) == 0);

            const uint32_t next_pos = start_pos + accepted;
            Q4QsaPrepP pf{1u, next_pos, idx_heads, idx_dim, 64u, cr, 1000000.0f, 1e-6f};
            id<MTLCommandBuffer> cb_f = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cb_f computeCommandEncoder];
            [ef setComputePipelineState:p_qsa];
            [ef setBuffer:b_idx offset:(size_t)L * stride * sizeof(uint16_t) atIndex:0];
            [ef setBuffer:b_knorm offset:0 atIndex:1];
            [ef setBuffer:b_tail_rb offset:0 atIndex:2];
            [ef setBuffer:b_comp_rb offset:0 atIndex:3];
            [ef setBytes:&pf length:sizeof(pf) atIndex:4];
            [ef dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            [ef setBuffer:b_tail_ref offset:0 atIndex:2];
            [ef setBuffer:b_comp_ref offset:0 atIndex:3];
            [ef dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(idx_dim, 1, 1)];
            [ef endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_f));
            EXPECT_TRUE(memcmp(b_tail_rb.contents, b_tail_ref.contents, tail_bytes) == 0);
            if (((next_pos + 1u) % cr) == 0u) {
                const size_t grp_off = (size_t)(next_pos / cr) * idx_dim * sizeof(uint16_t);
                EXPECT_TRUE(memcmp((const uint8_t*)b_comp_rb.contents + grp_off,
                                   (const uint8_t*)b_comp_ref.contents + grp_off,
                                   idx_dim * sizeof(uint16_t)) == 0);
            }
        }
    }

    {
        const uint32_t C = 256u;
        const uint32_t K = 4u;
        const uint32_t dilation = 3u;
        const uint32_t state_len = (K - 1u) * dilation;
        const size_t state_bytes = sizeof(uint16_t) * state_len * C;
        struct Q4DilatedConvP { uint32_t T; uint32_t C; uint32_t K; uint32_t dilation; };

        auto b_x = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * C);
        auto b_res = g_ctx.buf(sizeof(uint16_t) * (L + 1u) * C);
        auto b_w = g_ctx.buf(sizeof(uint16_t) * C * K);
        auto b_init = g_ctx.buf(state_bytes);
        auto b_state_v = g_ctx.buf(state_bytes);
        auto b_out_v = g_ctx.buf(sizeof(uint16_t) * L * C);
        auto b_snaps = g_ctx.buf(state_bytes * L);
        for (size_t i = 0; i < (size_t)(L + 1u) * C; ++i) {
            ((uint16_t*)b_x.contents)[i] = f32_to_bf16(dist(rng));
            ((uint16_t*)b_res.contents)[i] = f32_to_bf16(dist(rng));
        }
        for (size_t i = 0; i < (size_t)C * K; ++i) ((uint16_t*)b_w.contents)[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < (size_t)state_len * C; ++i) ((uint16_t*)b_init.contents)[i] = f32_to_bf16(dist(rng));
        memcpy(b_state_v.contents, b_init.contents, state_bytes);

        Q4DilatedConvP pv{L, C, K, dilation};
        id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_ple_snaps];
        [e setBuffer:b_x offset:0 atIndex:0];
        [e setBuffer:b_res offset:0 atIndex:1];
        [e setBuffer:b_w offset:0 atIndex:2];
        [e setBuffer:b_state_v offset:0 atIndex:3];
        [e setBuffer:b_out_v offset:0 atIndex:4];
        [e setBuffer:b_snaps offset:0 atIndex:5];
        [e setBytes:&pv length:sizeof(pv) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        EXPECT_TRUE(g_ctx.run_cb(cb));

        auto b_state_rb = g_ctx.buf(state_bytes);
        auto b_state_ref = g_ctx.buf(state_bytes);
        auto b_out_rb = g_ctx.buf(sizeof(uint16_t) * C);
        auto b_out_ref = g_ctx.buf(sizeof(uint16_t) * C);
        for (uint32_t accepted = 1u; accepted < L; ++accepted) {
            memcpy(b_state_ref.contents, b_init.contents, state_bytes);
            Q4DilatedConvP p1{1u, C, K, dilation};
            id<MTLCommandBuffer> cb_r = [g_ctx.q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb_r blitCommandEncoder];
            [bl copyFromBuffer:b_snaps sourceOffset:(size_t)(accepted - 1u) * state_bytes
                      toBuffer:b_state_rb destinationOffset:0 size:state_bytes];
            [bl endEncoding];
            id<MTLComputeCommandEncoder> er = [cb_r computeCommandEncoder];
            [er setComputePipelineState:p_ple];
            for (uint32_t t = 0u; t < accepted; ++t) {
                [er setBuffer:b_x offset:(size_t)t * C * sizeof(uint16_t) atIndex:0];
                [er setBuffer:b_res offset:(size_t)t * C * sizeof(uint16_t) atIndex:1];
                [er setBuffer:b_w offset:0 atIndex:2];
                [er setBuffer:b_state_ref offset:0 atIndex:3];
                [er setBuffer:b_out_ref offset:0 atIndex:4];
                [er setBytes:&p1 length:sizeof(p1) atIndex:5];
                [er dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [er endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_r));
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);

            id<MTLCommandBuffer> cb_f = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> ef = [cb_f computeCommandEncoder];
            [ef setComputePipelineState:p_ple];
            [ef setBuffer:b_x offset:(size_t)L * C * sizeof(uint16_t) atIndex:0];
            [ef setBuffer:b_res offset:(size_t)L * C * sizeof(uint16_t) atIndex:1];
            [ef setBuffer:b_w offset:0 atIndex:2];
            [ef setBuffer:b_state_rb offset:0 atIndex:3];
            [ef setBuffer:b_out_rb offset:0 atIndex:4];
            [ef setBytes:&p1 length:sizeof(p1) atIndex:5];
            [ef dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ef setBuffer:b_state_ref offset:0 atIndex:3];
            [ef setBuffer:b_out_ref offset:0 atIndex:4];
            [ef dispatchThreadgroups:MTLSizeMake((C + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [ef endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb_f));
            EXPECT_TRUE(memcmp(b_out_rb.contents, b_out_ref.contents, sizeof(uint16_t) * C) == 0);
            EXPECT_TRUE(memcmp(b_state_rb.contents, b_state_ref.contents, state_bytes) == 0);
        }
    }
}

int main() {
    @autoreleasepool {
        if (!g_ctx.init()) {
            fprintf(stderr, "Failed to initialize Metal context\n");
            return 1;
        }
        printf("Metal kernel tests on %s\n", g_ctx.dev.name.UTF8String);
        run_test("test_rmsnorm_and_add", test_rmsnorm_and_add);
        run_test("test_sconv_static_and_dynamic", test_sconv_static_and_dynamic);
        run_test("test_moe_nvfp4_and_mxfp8", test_moe_nvfp4_and_mxfp8);
        run_test("test_bf16_gemv_and_softcap_argmax", test_bf16_gemv_and_softcap_argmax);
        run_test("test_w8a16_fp8_quant_and_gemv", test_w8a16_fp8_quant_and_gemv);
        run_test("test_bf16_gemm_tiled", test_bf16_gemm_tiled);
        run_test("test_dspark_and_verify_kernels", test_dspark_and_verify_kernels);
        run_test("test_attention_fp8_splitk", test_attention_fp8_splitk);
        run_test("test_moe_router_and_grouped_parity", test_moe_router_and_grouped_parity);
        run_test("test_dflash2_kernels", test_dflash2_kernels);
        run_test("test_moe_q2_parity", test_moe_q2_parity);
        run_test("test_moe_q3_parity", test_moe_q3_parity);
        run_test("test_fp8_gemm_tiled", test_fp8_gemm_tiled);
        run_test("test_prefill_kernels_parity", test_prefill_kernels_parity);
        run_test("test_decode_ceiling_kernels", test_decode_ceiling_kernels);
        run_test("test_vision_metal_kernels", test_vision_metal_kernels);
        run_test("test_m5_opt_kernels_parity", test_m5_opt_kernels_parity);
        run_test("test_sampled_verify_extract_and_parity", test_sampled_verify_extract_and_parity);
        run_test("test_m5_next_wave_kernels_parity", test_m5_next_wave_kernels_parity);
        run_test("test_m5_raw_decode_kernels_parity", test_m5_raw_decode_kernels_parity);
        run_test("test_m5_raw_decode_fused_kernels_parity", test_m5_raw_decode_fused_kernels_parity);
        run_test("test_m5_4k_prefill_kernels_parity", test_m5_4k_prefill_kernels_parity);
        run_test("test_sampled_verify_extract_sparse_dry_parity", test_sampled_verify_extract_sparse_dry_parity);
        run_test("test_metal_cold_moe_q3_tiered_parity", test_metal_cold_moe_q3_tiered_parity);
        run_test("test_moe_q3_grouped_parity", test_moe_q3_grouped_parity);
        run_test("test_shared_tile_verify_attention_parity", test_shared_tile_verify_attention_parity);
        run_test("test_metal4_batched_verify_and_fp8_mpp_parity", test_metal4_batched_verify_and_fp8_mpp_parity);
        run_test("test_kv_int4_bms_parity", test_kv_int4_bms_parity);
        run_test("test_qwen4_metal_kernels_parity", test_qwen4_metal_kernels_parity);
        run_test("test_qwen4_nvme_ple_bit_exact_parity", test_qwen4_nvme_ple_bit_exact_parity);
        run_test("test_qwen4_moe_q2_parity", test_qwen4_moe_q2_parity);
        run_test("test_qwen4_moe_q3_parity", test_qwen4_moe_q3_parity);
        run_test("test_qwen4_moe_fp8_parity", test_qwen4_moe_fp8_parity);
        run_test("test_qwen4_depth_first_vs_breadth_first_parity", test_qwen4_depth_first_vs_breadth_first_parity);
        run_test("test_dynamic_prefill_topk_pruning_parity", test_dynamic_prefill_topk_pruning_parity);
        run_test("test_qwen4_chunked_wy_deltanet_parity", test_qwen4_chunked_wy_deltanet_parity);
        run_test("test_qwen4_flash_attn_dense_tiled_and_k_compress_parity", test_qwen4_flash_attn_dense_tiled_and_k_compress_parity);
        run_test("test_m5_metal4_fast_fp8_climber_parity", test_m5_metal4_fast_fp8_climber_parity);
        run_test("test_qwen4_batched_decode_argmax_64", test_qwen4_batched_decode_argmax_64);
        run_test("test_inkling_sconv_static_batched_t1_parity", test_inkling_sconv_static_batched_t1_parity);
        run_test("test_qwen4_quant_bf16_to_nvfp4_and_gather_parity", test_qwen4_quant_bf16_to_nvfp4_and_gather_parity);
        run_test("test_qwen4_nvfp4_gemv4_and_mpp_gemm_parity", test_qwen4_nvfp4_gemv4_and_mpp_gemm_parity);
        run_test("test_mtlio_async_submit_finish_parity", test_mtlio_async_submit_finish_parity);
        run_test("test_qwen4_kv_nvme_staged_prep_and_gathered_attn_parity", test_qwen4_kv_nvme_staged_prep_and_gathered_attn_parity);
        run_test("test_qwen4_verify_rollback_snapshots_parity", test_qwen4_verify_rollback_snapshots_parity);
        run_test("test_qwen4_loop_sidecar_metal_kernels_parity", []() {
            const uint32_t T = 3, hc = 4, H = 256, SD = hc * H, R = 32;
            ink::Qwen4LoopSidecarHost host;
            host.cfg.hc_count = hc; host.cfg.hidden_size = H;
            host.cfg.entry_rank = R; host.cfg.mixer_rank = R;
            host.cfg.delta_rms_match = true; host.cfg.s_hat_mode = "rms_match";
            host.cfg.rms_eps = 1e-6f;
            host.entry_norm_s_w.resize(SD);
            host.entry_norm_a_w.resize(SD);
            host.entry_a_bf16.resize(R * 2 * SD);
            host.entry_b_bf16.resize(SD * R);
            host.entry_gs_tanh.assign(1, std::vector<float>(SD));
            host.entry_gm_eff.assign(1, std::vector<float>(SD));
            host.mixer_norm_w.assign(1, std::vector<float>(SD));
            host.mixer_a_bf16.assign(1, std::vector<uint16_t>(R * SD));
            host.mixer_b_bf16.assign(1, std::vector<uint16_t>(SD * R));
            host.mixer_g_eff.assign(1, std::vector<std::vector<float>>(1, std::vector<float>(SD)));
            host.mixer_dk_eff.assign(1, std::vector<std::vector<float>>(1, std::vector<float>(SD)));

            auto randf = [](uint32_t& s) -> float {
                s = s * 1664525u + 1013904223u;
                return ((float)((int32_t)(s >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 0.5f;
            };
            uint32_t seed = 42u;
            for (uint32_t i = 0; i < SD; ++i) {
                host.entry_norm_s_w[i] = 1.0f + 0.05f * randf(seed);
                host.entry_norm_a_w[i] = 1.0f + 0.05f * randf(seed);
                host.entry_gs_tanh[0][i] = std::tanh(0.2f * randf(seed));
                host.entry_gm_eff[0][i] = std::tanh(0.2f * randf(seed));
                host.mixer_norm_w[0][i] = 1.0f + 0.05f * randf(seed);
                host.mixer_g_eff[0][0][i] = std::tanh(0.2f * randf(seed));
                host.mixer_dk_eff[0][0][i] = std::tanh(0.2f * randf(seed));
            }
            for (auto& v : host.entry_a_bf16) v = ink::Qwen4LoopSidecarHost::f32_to_bf16(0.1f * randf(seed));
            for (auto& v : host.entry_b_bf16) v = ink::Qwen4LoopSidecarHost::f32_to_bf16(0.1f * randf(seed));
            for (auto& v : host.mixer_a_bf16[0]) v = ink::Qwen4LoopSidecarHost::f32_to_bf16(0.1f * randf(seed));
            for (auto& v : host.mixer_b_bf16[0]) v = ink::Qwen4LoopSidecarHost::f32_to_bf16(0.1f * randf(seed));

            std::vector<uint16_t> h_anchor_bf16(T * SD), h_sprev_bf16(T * SD);
            std::vector<float> h_anchor(T * SD), h_sprev(T * SD);
            for (uint32_t i = 0; i < T * SD; ++i) {
                h_anchor_bf16[i] = ink::Qwen4LoopSidecarHost::f32_to_bf16(randf(seed));
                h_sprev_bf16[i]  = ink::Qwen4LoopSidecarHost::f32_to_bf16(randf(seed));
                h_anchor[i] = ink::Qwen4LoopSidecarHost::bf16_to_f32(h_anchor_bf16[i]);
                h_sprev[i]  = ink::Qwen4LoopSidecarHost::bf16_to_f32(h_sprev_bf16[i]);
            }

            auto mk = [&](const void* ptr, size_t nbytes) -> id<MTLBuffer> {
                id<MTLBuffer> b = [g_ctx.dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
                if (ptr) std::memcpy(b.contents, ptr, nbytes);
                return b;
            };
            id<MTLComputePipelineState> pso_ep = g_ctx.pso("qwen4_loop_entry_prep_kernel");
            id<MTLComputePipelineState> pso_pr = g_ctx.pso("qwen4_loop_bf16w_f32io_proj_kernel");
            id<MTLComputePipelineState> pso_ec = g_ctx.pso("qwen4_loop_entry_combine_kernel");
            id<MTLComputePipelineState> pso_mn = g_ctx.pso("qwen4_loop_mixer_norm_kernel");
            id<MTLComputePipelineState> pso_mc = g_ctx.pso("qwen4_loop_mixer_combine_kernel");
            id<MTLComputePipelineState> pso_sy = g_ctx.pso("qwen4_loop_hc_syndrome_kernel");

            id<MTLBuffer> b_anc = mk(h_anchor_bf16.data(), T * SD * 2);
            id<MTLBuffer> b_sp  = mk(h_sprev_bf16.data(), T * SD * 2);
            id<MTLBuffer> b_ns  = mk(host.entry_norm_s_w.data(), SD * 4);
            id<MTLBuffer> b_na  = mk(host.entry_norm_a_w.data(), SD * 4);
            id<MTLBuffer> b_ea  = mk(host.entry_a_bf16.data(), R * 2 * SD * 2);
            id<MTLBuffer> b_eb  = mk(host.entry_b_bf16.data(), SD * R * 2);
            id<MTLBuffer> b_gs  = mk(host.entry_gs_tanh[0].data(), SD * 4);
            id<MTLBuffer> b_gm  = mk(host.entry_gm_eff[0].data(), SD * 4);
            id<MTLBuffer> b_cat = mk(nullptr, T * 2 * SD * 4);
            id<MTLBuffer> b_sh  = mk(nullptr, T * SD * 4);
            id<MTLBuffer> b_mid = mk(nullptr, T * R * 4);
            id<MTLBuffer> b_del = mk(nullptr, T * SD * 4);
            id<MTLBuffer> b_rms = mk(nullptr, T * hc * 4);
            id<MTLBuffer> b_out = mk(nullptr, T * SD * 2);
            id<MTLBuffer> b_syn = mk(nullptr, T * 4);

            struct EP { uint32_t T, hc, H; float eps; uint32_t mul; } ep{T, hc, H, 1e-6f, 0u};
            struct PR { uint32_t T, N, K; };
            struct CB { uint32_t T, hc, H; float eps; uint32_t drm; } cb_p{T, hc, H, 1e-6f, 1u};
            struct SY { uint32_t T, hc, H; } sy_p{T, hc, H};

            id<MTLCommandBuffer> cmd = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_ep];
            [enc setBuffer:b_anc offset:0 atIndex:0]; [enc setBuffer:b_sp offset:0 atIndex:1];
            [enc setBuffer:b_ns offset:0 atIndex:2];  [enc setBuffer:b_na offset:0 atIndex:3];
            [enc setBuffer:b_cat offset:0 atIndex:4]; [enc setBuffer:b_sh offset:0 atIndex:5];
            [enc setBuffer:b_rms offset:0 atIndex:6]; [enc setBytes:&ep length:sizeof(ep) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PR pr1{T, R, 2 * SD}, pr2{T, SD, R};
            [enc setComputePipelineState:pso_pr];
            [enc setBuffer:b_cat offset:0 atIndex:0]; [enc setBuffer:b_ea offset:0 atIndex:1];
            [enc setBuffer:b_mid offset:0 atIndex:2]; [enc setBytes:&pr1 length:sizeof(pr1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:b_mid offset:0 atIndex:0]; [enc setBuffer:b_eb offset:0 atIndex:1];
            [enc setBuffer:b_del offset:0 atIndex:2]; [enc setBytes:&pr2 length:sizeof(pr2) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SD, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:pso_ec];
            [enc setBuffer:b_anc offset:0 atIndex:0]; [enc setBuffer:b_sh offset:0 atIndex:1];
            [enc setBuffer:b_del offset:0 atIndex:2]; [enc setBuffer:b_rms offset:0 atIndex:3];
            [enc setBuffer:b_gs offset:0 atIndex:4];  [enc setBuffer:b_gm offset:0 atIndex:5];
            [enc setBuffer:b_out offset:0 atIndex:6]; [enc setBytes:&cb_p length:sizeof(cb_p) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:pso_sy];
            [enc setBuffer:b_out offset:0 atIndex:0]; [enc setBuffer:b_syn offset:0 atIndex:1];
            [enc setBytes:&sy_p length:sizeof(sy_p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const uint16_t* gpu_out = static_cast<const uint16_t*>(b_out.contents);
            const float* gpu_syn = static_cast<const float*>(b_syn.contents);
            float max_entry_err = 0.0f, max_syn_err = 0.0f;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> ref(SD);
                host.entry_forward_cpu(h_anchor.data() + t * SD, h_sprev.data() + t * SD, 0, ref.data());
                for (uint32_t i = 0; i < SD; ++i) {
                    float gv = ink::Qwen4LoopSidecarHost::bf16_to_f32(gpu_out[t * SD + i]);
                    max_entry_err = std::max(max_entry_err, std::fabs(gv - ref[i]));
                }
                std::vector<float> gpu_f32(SD);
                for (uint32_t i = 0; i < SD; ++i) gpu_f32[i] = ink::Qwen4LoopSidecarHost::bf16_to_f32(gpu_out[t * SD + i]);
                float ref_syn = ink::Qwen4LoopSidecarHost::hc_syndrome_l27_cpu(gpu_f32.data(), hc, H);
                max_syn_err = std::max(max_syn_err, std::fabs(gpu_syn[t] - ref_syn));
            }
            EXPECT_TRUE(max_entry_err < 5e-3f);
            EXPECT_TRUE(max_syn_err < 1e-4f);

            id<MTLBuffer> b_mnw = mk(host.mixer_norm_w[0].data(), SD * 4);
            id<MTLBuffer> b_ma  = mk(host.mixer_a_bf16[0].data(), R * SD * 2);
            id<MTLBuffer> b_mb  = mk(host.mixer_b_bf16[0].data(), SD * R * 2);
            id<MTLBuffer> b_mg  = mk(host.mixer_g_eff[0][0].data(), SD * 4);
            id<MTLBuffer> b_mdk = mk(host.mixer_dk_eff[0][0].data(), SD * 4);
            id<MTLBuffer> b_mx  = mk(h_anchor_bf16.data(), T * SD * 2);
            cmd = [g_ctx.q commandBuffer];
            enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_mn];
            [enc setBuffer:b_sp offset:0 atIndex:0]; [enc setBuffer:b_mnw offset:0 atIndex:1];
            [enc setBuffer:b_sh offset:0 atIndex:2]; [enc setBytes:&cb_p length:sizeof(cb_p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PR pm1{T, R, SD}, pm2{T, SD, R};
            [enc setComputePipelineState:pso_pr];
            [enc setBuffer:b_sh offset:0 atIndex:0]; [enc setBuffer:b_ma offset:0 atIndex:1];
            [enc setBuffer:b_mid offset:0 atIndex:2]; [enc setBytes:&pm1 length:sizeof(pm1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(R, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:b_mid offset:0 atIndex:0]; [enc setBuffer:b_mb offset:0 atIndex:1];
            [enc setBuffer:b_del offset:0 atIndex:2]; [enc setBytes:&pm2 length:sizeof(pm2) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(SD, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:pso_mc];
            [enc setBuffer:b_mx offset:0 atIndex:0]; [enc setBuffer:b_del offset:0 atIndex:1];
            [enc setBuffer:b_mg offset:0 atIndex:2]; [enc setBuffer:b_mdk offset:0 atIndex:3];
            [enc setBytes:&cb_p length:sizeof(cb_p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, hc, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            const uint16_t* gpu_mx = static_cast<const uint16_t*>(b_mx.contents);
            float max_mix_err = 0.0f;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> ref(SD);
                host.mixer_forward_cpu(h_anchor.data() + t * SD, h_sprev.data() + t * SD, 0, 0, ref.data());
                for (uint32_t i = 0; i < SD; ++i) {
                    float gv = ink::Qwen4LoopSidecarHost::bf16_to_f32(gpu_mx[t * SD + i]);
                    max_mix_err = std::max(max_mix_err, std::fabs(gv - ref[i]));
                }
            }
            EXPECT_TRUE(max_mix_err < 5e-3f);
        });
        run_test("bf16_gemm_tiled32x64_and_f32_parity", []() {
            struct GemvP { uint32_t M, N, K, out_fp32; };
            id<MTLComputePipelineState> pso_f32 = g_ctx.pso("bf16_gemm_tiled_f32_kernel");
            EXPECT_TRUE(pso_f32 != nil);
            id<MTLComputePipelineState> pso_32x64 = g_ctx.pso("bf16_gemm_tiled32x64_kernel");
            id<MTLComputePipelineState> pso_32x64_f32 = g_ctx.pso("bf16_gemm_tiled32x64_f32_kernel");

            const uint32_t cases[][3] = {
                {9u, 17u, 64u},
                {14u, 129u, 128u},
                {24u, 256u, 128u},
                {37u, 65u, 64u},
                {12u, 1u, 64u}
            };
            for (const auto& c : cases) {
                uint32_t M = c[0], N = c[1], K = c[2];
                std::vector<uint16_t> hX((size_t)M * K), hW((size_t)N * K);
                for (size_t i = 0; i < hX.size(); ++i) hX[i] = f32_to_bf16(0.05f * std::sin(float(i * 7 + 3)));
                for (size_t i = 0; i < hW.size(); ++i) hW[i] = f32_to_bf16(0.05f * std::cos(float(i * 5 + 1)));

                std::vector<float> ref((size_t)M * N, 0.0f);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            acc += bf16_to_f32(hX[m * K + k]) * bf16_to_f32(hW[n * K + k]);
                        }
                        ref[m * N + n] = acc;
                    }
                }

                id<MTLBuffer> bX = [g_ctx.dev newBufferWithBytes:hX.data() length:hX.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bW = [g_ctx.dev newBufferWithBytes:hW.data() length:hW.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYf = [g_ctx.dev newBufferWithLength:ref.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bYb = [g_ctx.dev newBufferWithLength:ref.size() * 2 options:MTLResourceStorageModeShared];

                GemvP gp{M, N, K, 1u};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_f32];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bYf offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const float* yf = static_cast<const float*>(bYf.contents);
                float max_err = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(yf[i] - ref[i]));
                EXPECT_TRUE(max_err < 1e-3f);

                if (pso_32x64_f32 != nil) {
                    memset(bYf.contents, 0, bYf.length);
                    cb = [g_ctx.q commandBuffer];
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_32x64_f32];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bW offset:0 atIndex:1];
                    [enc setBuffer:bYf offset:0 atIndex:2];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    max_err = 0.0f;
                    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(yf[i] - ref[i]));
                    EXPECT_TRUE(max_err < 1e-3f);
                }
                if (pso_32x64 != nil) {
                    GemvP gpb{M, N, K, 0u};
                    memset(bYb.contents, 0, bYb.length);
                    cb = [g_ctx.q commandBuffer];
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_32x64];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bW offset:0 atIndex:1];
                    [enc setBuffer:bYb offset:0 atIndex:2];
                    [enc setBytes:&gpb length:sizeof(gpb) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const uint16_t* yb = static_cast<const uint16_t*>(bYb.contents);
                    max_err = 0.0f;
                    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(bf16_to_f32(yb[i]) - ref[i]));
                    EXPECT_TRUE(max_err < 5e-3f);
                }
            }
        });
        run_test("qwen4_df2_batched_conv_and_gather_draft_rows", []() {
            struct Df2ConvP { uint32_t T, D, group_size, half_idx; };
            struct Df2ConvBatchP { uint32_t B_seq, block_len, D, group_size, half_idx; };
            struct Df2GatherP { uint32_t B_seq, block_len, nd, D; float eps; };

            id<MTLComputePipelineState> pso_single = g_ctx.pso("dflash2_grouped_dyn_conv_kernel");
            id<MTLComputePipelineState> pso_batch = g_ctx.pso("qwen4_df2_grouped_dyn_conv_batch_kernel");
            id<MTLComputePipelineState> pso_gather = g_ctx.pso("qwen4_df2_gather_draft_rows_rmsnorm_kernel");
            EXPECT_TRUE(pso_single != nil && pso_batch != nil && pso_gather != nil);

            const uint32_t B_seq = 4u, blk = 6u, nd = 5u, D = 128u, gs = 16u;
            const uint32_t total_T = B_seq * blk;
            const uint32_t dyn_dim = 4u * (D / gs);

            std::vector<uint16_t> hX((size_t)total_T * D), hBase((size_t)2u * D), hDyn((size_t)total_T * dyn_dim), hNorm(D);
            for (size_t i = 0; i < hX.size(); ++i) hX[i] = f32_to_bf16(0.25f * std::sin(float(i * 11 + 2)));
            for (size_t i = 0; i < hBase.size(); ++i) hBase[i] = f32_to_bf16(0.5f * std::cos(float(i * 3 + 1)));
            for (size_t i = 0; i < hDyn.size(); ++i) hDyn[i] = f32_to_bf16(0.1f * std::sin(float(i * 13 + 7)));
            for (size_t i = 0; i < hNorm.size(); ++i) hNorm[i] = f32_to_bf16(1.0f + 0.1f * std::cos(float(i)));

            id<MTLBuffer> bX = [g_ctx.dev newBufferWithBytes:hX.data() length:hX.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bBase = [g_ctx.dev newBufferWithBytes:hBase.data() length:hBase.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDyn = [g_ctx.dev newBufferWithBytes:hDyn.data() length:hDyn.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOutSingle = [g_ctx.dev newBufferWithLength:hX.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOutBatch = [g_ctx.dev newBufferWithLength:hX.size() * 2 options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t b = 0; b < B_seq; ++b) {
                Df2ConvP sp{blk, D, gs, 0u};
                [enc setComputePipelineState:pso_single];
                [enc setBuffer:bX offset:(size_t)b * blk * D * 2 atIndex:0];
                [enc setBuffer:bBase offset:0 atIndex:1];
                [enc setBuffer:bDyn offset:(size_t)b * blk * dyn_dim * 2 atIndex:2];
                [enc setBuffer:bOutSingle offset:(size_t)b * blk * D * 2 atIndex:3];
                [enc setBytes:&sp length:sizeof(sp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, blk, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            Df2ConvBatchP bp{B_seq, blk, D, gs, 0u};
            [enc setComputePipelineState:pso_batch];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bBase offset:0 atIndex:1];
            [enc setBuffer:bDyn offset:0 atIndex:2];
            [enc setBuffer:bOutBatch offset:0 atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, total_T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            EXPECT_TRUE(memcmp(bOutSingle.contents, bOutBatch.contents, hX.size() * 2) == 0);

            id<MTLBuffer> bNorm = [g_ctx.dev newBufferWithBytes:hNorm.data() length:hNorm.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGath = [g_ctx.dev newBufferWithLength:(size_t)B_seq * nd * D * 2 options:MTLResourceStorageModeShared];
            Df2GatherP gp{B_seq, blk, nd, D, 1e-6f};
            cb = [g_ctx.q commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_gather];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bNorm offset:0 atIndex:1];
            [enc setBuffer:bGath offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B_seq * nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint16_t* gath = static_cast<const uint16_t*>(bGath.contents);
            float max_err = 0.0f;
            for (uint32_t b = 0; b < B_seq; ++b) {
                for (uint32_t p = 0; p < nd; ++p) {
                    const uint32_t src_row = b * blk + 1u + p;
                    const uint32_t dst_row = b * nd + p;
                    float ss = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        float v = bf16_to_f32(hX[src_row * D + d]);
                        ss += v * v;
                    }
                    float inv = 1.0f / std::sqrt(ss / float(D) + 1e-6f);
                    for (uint32_t d = 0; d < D; ++d) {
                        float ref_v = bf16_to_f32(hX[src_row * D + d]) * inv * bf16_to_f32(hNorm[d]);
                        max_err = std::max(max_err, std::fabs(bf16_to_f32(gath[dst_row * D + d]) - ref_v));
                    }
                }
            }
            EXPECT_TRUE(max_err < 5e-3f);
        });
        run_test("qwen4_ragged_multislot_rollback_snapshot_isolation", []() {
            struct ConvP { uint32_t T, dim, k_size; };
            id<MTLComputePipelineState> pso_snaps = g_ctx.pso("qwen4_causal_conv1d_silu_snaps_kernel");
            id<MTLComputePipelineState> pso_plain = g_ctx.pso("qwen4_causal_conv1d_silu_kernel");
            EXPECT_TRUE(pso_snaps != nil && pso_plain != nil);

            const uint32_t dim = 256u, k_size = 4u;
            const uint32_t L0 = 6u, L1 = 4u, acc0 = 2u, acc1 = 3u;
            const uint32_t total_T = L0 + L1;
            std::vector<uint16_t> hIn((size_t)total_T * dim), hW((size_t)dim * k_size);
            for (size_t i = 0; i < hIn.size(); ++i) hIn[i] = f32_to_bf16(0.2f * std::sin(float(i * 9 + 5)));
            for (size_t i = 0; i < hW.size(); ++i) hW[i] = f32_to_bf16(0.3f * std::cos(float(i * 4 + 1)));

            size_t state_bytes = (size_t)dim * (k_size - 1u) * 2u;
            id<MTLBuffer> bIn = [g_ctx.dev newBufferWithBytes:hIn.data() length:hIn.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [g_ctx.dev newBufferWithBytes:hW.data() length:hW.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOut = [g_ctx.dev newBufferWithLength:hIn.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bState0 = [g_ctx.dev newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bState1 = [g_ctx.dev newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRef0 = [g_ctx.dev newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bRef1 = [g_ctx.dev newBufferWithLength:state_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSnaps0 = [g_ctx.dev newBufferWithLength:state_bytes * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSnaps1 = [g_ctx.dev newBufferWithLength:state_bytes * 8u options:MTLResourceStorageModeShared];
            memset(bState0.contents, 0, state_bytes);
            memset(bState1.contents, 0, state_bytes);
            memset(bRef0.contents, 0, state_bytes);
            memset(bRef1.contents, 0, state_bytes);

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ConvP p0{L0, dim, k_size}, p1{L1, dim, k_size};
            [enc setComputePipelineState:pso_snaps];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bState0 offset:0 atIndex:2];
            [enc setBuffer:bOut offset:0 atIndex:3];
            [enc setBuffer:bSnaps0 offset:0 atIndex:4];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:bIn offset:(size_t)L0 * dim * 2 atIndex:0];
            [enc setBuffer:bState1 offset:0 atIndex:2];
            [enc setBuffer:bOut offset:(size_t)L0 * dim * 2 atIndex:3];
            [enc setBuffer:bSnaps1 offset:0 atIndex:4];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ConvP r0{acc0, dim, k_size}, r1{acc1, dim, k_size};
            [enc setComputePipelineState:pso_plain];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bRef0 offset:0 atIndex:2];
            [enc setBuffer:bOut offset:0 atIndex:3];
            [enc setBytes:&r0 length:sizeof(r0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:bIn offset:(size_t)L0 * dim * 2 atIndex:0];
            [enc setBuffer:bRef1 offset:0 atIndex:2];
            [enc setBuffer:bOut offset:(size_t)L0 * dim * 2 atIndex:3];
            [enc setBytes:&r1 length:sizeof(r1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:bSnaps0 sourceOffset:(size_t)(acc0 - 1u) * state_bytes toBuffer:bState0 destinationOffset:0 size:state_bytes];
            [blit copyFromBuffer:bSnaps1 sourceOffset:(size_t)(acc1 - 1u) * state_bytes toBuffer:bState1 destinationOffset:0 size:state_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            EXPECT_TRUE(memcmp(bState0.contents, bRef0.contents, state_bytes) == 0);
            EXPECT_TRUE(memcmp(bState1.contents, bRef1.contents, state_bytes) == 0);
        });
        run_test("test_qwen4_moe_q3_dedup_and_32lane_down_parity", [] {
            id<MTLComputePipelineState> pso_sort = g_ctx.pso("qwen4_moe_group_sort_kernel");
            id<MTLComputePipelineState> pso_sort_act = g_ctx.pso("qwen4_moe_group_sort_active_kernel");
            id<MTLComputePipelineState> pso_gu_ref = g_ctx.pso("qwen4_moe_q3_gate_up_grouped_kernel");
            id<MTLComputePipelineState> pso_dn_ref = g_ctx.pso("qwen4_moe_q3_down_grouped_kernel");
            id<MTLComputePipelineState> pso_gu_dir = g_ctx.pso("qwen4_moe_q3_gate_up_kernel");
            id<MTLComputePipelineState> pso_dn_dir = g_ctx.pso("qwen4_moe_q3_down_kernel");
            id<MTLComputePipelineState> pso_gu_dd = g_ctx.pso("qwen4_moe_q3_gate_up_dedup_kernel");
            id<MTLComputePipelineState> pso_dn_dd = g_ctx.pso("qwen4_moe_q3_down_dedup_kernel");
            id<MTLComputePipelineState> pso_red = g_ctx.pso("qwen4_moe_down_reduce_kernel");
            EXPECT_TRUE(pso_sort && pso_sort_act && pso_gu_ref && pso_dn_ref &&
                        pso_gu_dir && pso_dn_dir && pso_gu_dd && pso_dn_dd && pso_red);
            if (!pso_gu_dd || !pso_dn_dd) return;

            constexpr uint32_t T = 8, D = 2048, INTER = 512, K = 8, E = 16;
            struct Q4MoeNvfp4Params { uint32_t D; uint32_t inter; uint32_t K; uint32_t e_count; };
            struct Q4MoeGroupSortParams { uint32_t T; uint32_t K; uint32_t e_count; };
            struct Q4MoeGroupSortActiveParams { uint32_t T; uint32_t K; uint32_t e_count; uint32_t gu_y; uint32_t dn_y; };
            struct Q4MoeDownReduceParams { uint32_t T; uint32_t D; uint32_t K; };

            std::vector<uint16_t> h_x(T * D);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = f32_to_bf16(0.25f * std::sin((float)i * 0.013f));
            // Deliberate duplicates: expert 3 hit 6 times (> BM=4), expert 0 hit 1 time, others 2-4 times
            std::vector<int32_t> h_topk(T * K);
            std::vector<float> h_topw(T * K);
            for (uint32_t t = 0; t < T; ++t) {
                h_topk[t * K + 0] = (t < 6u) ? 3 : 7;
                h_topk[t * K + 1] = (int32_t)((t % 3u) + 1u);
                h_topk[t * K + 2] = (t == 0u) ? 0 : (int32_t)(5u + (t % 4u));
                h_topk[t * K + 3] = (int32_t)(10u + (t % 5u));
                h_topk[t * K + 4] = (int32_t)(4u + ((t + 1u) % 4u));
                h_topk[t * K + 5] = (int32_t)(8u + ((t + 2u) % 4u));
                h_topk[t * K + 6] = (int32_t)(12u + (t % 4u));
                h_topk[t * K + 7] = (int32_t)((t * 3u + 2u) % E);
                for (uint32_t k = 0; k < K; ++k) h_topw[t * K + k] = 0.08f + 0.02f * (float)k;
            }

            size_t gu_w_bytes = (size_t)E * INTER * ((D >> 3) * 3u);
            size_t gu_sc_bytes = (size_t)E * INTER * (D >> 5);
            size_t dn_w_bytes = (size_t)E * D * ((INTER >> 3) * 3u);
            size_t dn_sc_bytes = (size_t)E * D * (INTER >> 5);
            std::vector<uint8_t> h_wg(gu_w_bytes), h_wu(gu_w_bytes), h_wd(dn_w_bytes);
            std::vector<uint8_t> h_wg_sc(gu_sc_bytes), h_wu_sc(gu_sc_bytes), h_wd_sc(dn_sc_bytes);
            std::vector<float> h_wg_gs(E), h_wu_gs(E), h_wd_gs(E);
            for (size_t i = 0; i < h_wg.size(); ++i) {
                h_wg[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
                h_wu[i] = (uint8_t)((i * 53u + 7u) & 0xFFu);
            }
            for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = (uint8_t)((i * 41u + 19u) & 0xFFu);
            // Valid small positive FP8 E4M3 scales (0x30..0x3F -> 0.5..1.875)
            for (size_t i = 0; i < h_wg_sc.size(); ++i) {
                h_wg_sc[i] = (uint8_t)(0x30u + (i & 0x0Fu));
                h_wu_sc[i] = (uint8_t)(0x30u + ((i * 3u) & 0x0Fu));
            }
            for (size_t i = 0; i < h_wd_sc.size(); ++i) h_wd_sc[i] = (uint8_t)(0x30u + ((i * 5u) & 0x0Fu));
            for (uint32_t e = 0; e < E; ++e) {
                h_wg_gs[e] = 0.02f + 0.002f * (float)e;
                h_wu_gs[e] = 0.02f + 0.001f * (float)e;
                h_wd_gs[e] = 0.02f + 0.003f * (float)e;
            }

            auto b_x = g_ctx.buf(h_x.size() * 2, h_x.data());
            auto b_topk = g_ctx.buf(h_topk.size() * 4, h_topk.data());
            auto b_topw = g_ctx.buf(h_topw.size() * 4, h_topw.data());
            auto b_wg = g_ctx.buf(h_wg.size(), h_wg.data());
            auto b_wg_sc = g_ctx.buf(h_wg_sc.size(), h_wg_sc.data());
            auto b_wg_gs = g_ctx.buf(h_wg_gs.size() * 4, h_wg_gs.data());
            auto b_wu = g_ctx.buf(h_wu.size(), h_wu.data());
            auto b_wu_sc = g_ctx.buf(h_wu_sc.size(), h_wu_sc.data());
            auto b_wu_gs = g_ctx.buf(h_wu_gs.size() * 4, h_wu_gs.data());
            auto b_wd = g_ctx.buf(h_wd.size(), h_wd.data());
            auto b_wd_sc = g_ctx.buf(h_wd_sc.size(), h_wd_sc.data());
            auto b_wd_gs = g_ctx.buf(h_wd_gs.size() * 4, h_wd_gs.data());

            auto b_off = g_ctx.buf(E * 4);
            auto b_cnt = g_ctx.buf(E * 4);
            auto b_stk = g_ctx.buf(T * K * 4);
            auto b_act_e = g_ctx.buf(E * 4);
            auto b_ind_gu = g_ctx.buf(16);
            auto b_ind_dn = g_ctx.buf(16);
            auto b_act_ref = g_ctx.buf(T * K * INTER * 2);
            auto b_act_dir = g_ctx.buf(T * K * INTER * 2);
            auto b_act_dd = g_ctx.buf(T * K * INTER * 2);
            auto b_dtmp_ref = g_ctx.buf(T * K * D * 2);
            auto b_dtmp_dd = g_ctx.buf(T * K * D * 2);
            auto b_out_ref = g_ctx.buf(T * D * 2);
            auto b_out_dir = g_ctx.buf(T * D * 2);
            auto b_out_dd = g_ctx.buf(T * D * 2);

            Q4MoeNvfp4Params mp{D, INTER, K, E};
            Q4MoeGroupSortParams sp{T, K, E};
            Q4MoeGroupSortActiveParams sap{T, K, E, (INTER + 3u) / 4u, (D + 15u) / 16u};
            Q4MoeDownReduceParams rp{T, D, K};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. Reference grouped path
            [enc setComputePipelineState:pso_sort];
            [enc setBuffer:b_topk offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_gu_ref];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_wg offset:0 atIndex:4];
            [enc setBuffer:b_wg_sc offset:0 atIndex:5];
            [enc setBuffer:b_wg_gs offset:0 atIndex:6];
            [enc setBuffer:b_wu offset:0 atIndex:7];
            [enc setBuffer:b_wu_sc offset:0 atIndex:8];
            [enc setBuffer:b_wu_gs offset:0 atIndex:9];
            [enc setBuffer:b_act_ref offset:0 atIndex:10];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(E, (INTER + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dn_ref];
            [enc setBuffer:b_act_ref offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_topw offset:0 atIndex:4];
            [enc setBuffer:b_wd offset:0 atIndex:5];
            [enc setBuffer:b_wd_sc offset:0 atIndex:6];
            [enc setBuffer:b_wd_gs offset:0 atIndex:7];
            [enc setBuffer:b_dtmp_ref offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(E, (D + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_red];
            [enc setBuffer:b_dtmp_ref offset:0 atIndex:0];
            [enc setBuffer:b_out_ref offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Direct path (updated 32-lane down + LUT)
            [enc setComputePipelineState:pso_gu_dir];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_topk offset:0 atIndex:1];
            [enc setBuffer:b_wg offset:0 atIndex:2];
            [enc setBuffer:b_wg_sc offset:0 atIndex:3];
            [enc setBuffer:b_wg_gs offset:0 atIndex:4];
            [enc setBuffer:b_wu offset:0 atIndex:5];
            [enc setBuffer:b_wu_sc offset:0 atIndex:6];
            [enc setBuffer:b_wu_gs offset:0 atIndex:7];
            [enc setBuffer:b_act_dir offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(T * K, (INTER + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dn_dir];
            [enc setBuffer:b_act_dir offset:0 atIndex:0];
            [enc setBuffer:b_topk offset:0 atIndex:1];
            [enc setBuffer:b_topw offset:0 atIndex:2];
            [enc setBuffer:b_wd offset:0 atIndex:3];
            [enc setBuffer:b_wd_sc offset:0 atIndex:4];
            [enc setBuffer:b_wd_gs offset:0 atIndex:5];
            [enc setBuffer:b_out_dir offset:0 atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, (D + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 3. New Q3 dedup indirect path
            [enc setComputePipelineState:pso_sort_act];
            [enc setBuffer:b_topk offset:0 atIndex:0];
            [enc setBuffer:b_off offset:0 atIndex:1];
            [enc setBuffer:b_cnt offset:0 atIndex:2];
            [enc setBuffer:b_stk offset:0 atIndex:3];
            [enc setBuffer:b_act_e offset:0 atIndex:4];
            [enc setBuffer:b_ind_gu offset:0 atIndex:5];
            [enc setBuffer:b_ind_dn offset:0 atIndex:6];
            [enc setBytes:&sap length:sizeof(sap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_gu_dd];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_act_e offset:0 atIndex:1];
            [enc setBuffer:b_off offset:0 atIndex:2];
            [enc setBuffer:b_cnt offset:0 atIndex:3];
            [enc setBuffer:b_stk offset:0 atIndex:4];
            [enc setBuffer:b_wg offset:0 atIndex:5];
            [enc setBuffer:b_wg_sc offset:0 atIndex:6];
            [enc setBuffer:b_wg_gs offset:0 atIndex:7];
            [enc setBuffer:b_wu offset:0 atIndex:8];
            [enc setBuffer:b_wu_sc offset:0 atIndex:9];
            [enc setBuffer:b_wu_gs offset:0 atIndex:10];
            [enc setBuffer:b_act_dd offset:0 atIndex:11];
            [enc setBytes:&mp length:sizeof(mp) atIndex:12];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dn_dd];
            [enc setBuffer:b_act_dd offset:0 atIndex:0];
            [enc setBuffer:b_act_e offset:0 atIndex:1];
            [enc setBuffer:b_off offset:0 atIndex:2];
            [enc setBuffer:b_cnt offset:0 atIndex:3];
            [enc setBuffer:b_stk offset:0 atIndex:4];
            [enc setBuffer:b_topw offset:0 atIndex:5];
            [enc setBuffer:b_wd offset:0 atIndex:6];
            [enc setBuffer:b_wd_sc offset:0 atIndex:7];
            [enc setBuffer:b_wd_gs offset:0 atIndex:8];
            [enc setBuffer:b_dtmp_dd offset:0 atIndex:9];
            [enc setBytes:&mp length:sizeof(mp) atIndex:10];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_red];
            [enc setBuffer:b_dtmp_dd offset:0 atIndex:0];
            [enc setBuffer:b_out_dd offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((T * D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const uint16_t* o_ref = (const uint16_t*)b_out_ref.contents;
            const uint16_t* o_dir = (const uint16_t*)b_out_dir.contents;
            const uint16_t* o_dd = (const uint16_t*)b_out_dd.contents;
            float max_err_dir = 0.0f, max_err_dd = 0.0f;
            for (uint32_t i = 0; i < T * D; ++i) {
                float r = bf16_to_f32(o_ref[i]);
                max_err_dir = std::max(max_err_dir, std::fabs(bf16_to_f32(o_dir[i]) - r));
                max_err_dd = std::max(max_err_dd, std::fabs(bf16_to_f32(o_dd[i]) - r));
            }
            EXPECT_TRUE(max_err_dir < 5e-2f);
            EXPECT_TRUE(max_err_dd < 1e-4f);

            // 4. T=1 shared-memory Q3 kernels vs direct path on token 0
            id<MTLComputePipelineState> pso_gu_t1 = g_ctx.pso("qwen4_moe_q3_gate_up_t1_kernel");
            id<MTLComputePipelineState> pso_dn_t1 = g_ctx.pso("qwen4_moe_q3_down_t1_kernel");
            EXPECT_TRUE(pso_gu_t1 && pso_dn_t1);
            if (pso_gu_t1 && pso_dn_t1) {
                auto b_act_t1 = g_ctx.buf(K * INTER * 2);
                auto b_out_t1 = g_ctx.buf(D * 2);
                id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:pso_gu_t1];
                [enc2 setBuffer:b_x offset:0 atIndex:0];
                [enc2 setBuffer:b_topk offset:0 atIndex:1];
                [enc2 setBuffer:b_wg offset:0 atIndex:2];
                [enc2 setBuffer:b_wg_sc offset:0 atIndex:3];
                [enc2 setBuffer:b_wg_gs offset:0 atIndex:4];
                [enc2 setBuffer:b_wu offset:0 atIndex:5];
                [enc2 setBuffer:b_wu_sc offset:0 atIndex:6];
                [enc2 setBuffer:b_wu_gs offset:0 atIndex:7];
                [enc2 setBuffer:b_act_t1 offset:0 atIndex:8];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:9];
                [enc2 dispatchThreadgroups:MTLSizeMake(K, (INTER + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc2 setComputePipelineState:pso_dn_t1];
                [enc2 setBuffer:b_act_t1 offset:0 atIndex:0];
                [enc2 setBuffer:b_topk offset:0 atIndex:1];
                [enc2 setBuffer:b_topw offset:0 atIndex:2];
                [enc2 setBuffer:b_wd offset:0 atIndex:3];
                [enc2 setBuffer:b_wd_sc offset:0 atIndex:4];
                [enc2 setBuffer:b_wd_gs offset:0 atIndex:5];
                [enc2 setBuffer:b_out_t1 offset:0 atIndex:6];
                [enc2 setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc2 dispatchThreadgroups:MTLSizeMake(1, (D + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc2 endEncoding];
                [cb2 commit];
                [cb2 waitUntilCompleted];

                const uint16_t* o_t1 = (const uint16_t*)b_out_t1.contents;
                float max_err_t1 = 0.0f;
                for (uint32_t i = 0; i < D; ++i) {
                    max_err_t1 = std::max(max_err_t1, std::fabs(bf16_to_f32(o_t1[i]) - bf16_to_f32(o_dir[i])));
                }
                EXPECT_TRUE(max_err_t1 < 1e-4f);
            }
        });
        run_test("test_qwen4_nvme_ple_multiseg_dequant_and_hist_parity", [] {
            auto p_ple_lookup = g_ctx.pso("qwen4_ple_ngram_lookup_kernel");
            auto p_ple_dequant = g_ctx.pso("qwen4_ple_dequant_staged_kernel");
            auto p_ple_hist = g_ctx.pso("qwen4_ple_update_hist_kernel");
            EXPECT_TRUE(p_ple_lookup != nil && p_ple_dequant != nil && p_ple_hist != nil);
            if (!p_ple_lookup || !p_ple_dequant || !p_ple_hist) return;

            constexpr int num_shards = 4;
            constexpr int64_t rows_per_shard = 64;
            constexpr size_t shard_bytes = static_cast<size_t>(rows_per_shard) * 128u;
            constexpr int32_t eos_id = 248044;
            constexpr float w_scale = 0.03125f * 1.19f;

            std::vector<std::vector<uint8_t>> shards(num_shards, std::vector<uint8_t>(shard_bytes));
            std::vector<id<MTLBuffer>> shard_bufs(num_shards);
            std::vector<uint64_t> shard_addrs(num_shards);
            for (int s = 0; s < num_shards; ++s) {
                for (size_t i = 0; i < shard_bytes; ++i) {
                    shards[s][i] = static_cast<uint8_t>((s * 59u + i * 31u + (i / 128u) * 17u) & 0xFFu);
                }
                shard_bufs[s] = g_ctx.buf(shard_bytes, shards[s].data());
                shard_addrs[s] = [shard_bufs[s] gpuAddress];
            }
            auto b_shard_ptrs = g_ctx.buf(num_shards * sizeof(uint64_t), shard_addrs.data());

            std::vector<int64_t> mults(48), hv_sizes(16), h_offs(16);
            for (int h = 0; h < 16; ++h) {
                mults[h * 3 + 0] = 17 + h * 13;
                mults[h * 3 + 1] = 29 + h * 19;
                mults[h * 3 + 2] = 41 + h * 23;
                hv_sizes[h] = 16;
                h_offs[h] = h * 16;
            }
            auto b_mults = g_ctx.buf(mults.size() * 8, mults.data());
            auto b_hv = g_ctx.buf(hv_sizes.size() * 8, hv_sizes.data());
            auto b_ho = g_ctx.buf(h_offs.size() * 8, h_offs.data());

            // 3 ragged segments: lens [2, 3, 1], total_T = 6, each with distinct initial history
            const int32_t seg_offs[4] = {0, 2, 5, 6};
            const uint32_t total_T = 6;
            const int32_t toks[6] = {101, 202, 303, 404, 505, 606};
            int64_t init_hist[3][3] = {{11, 22, 33}, {44, 55, 66}, {77, 88, 99}};

            // Stage FP8 rows on CPU exactly like stage_ple_nvme_multi
            std::vector<uint8_t> staged_fp8(total_T * 16u * 128u, 0);
            for (int b = 0; b < 3; ++b) {
                uint32_t soff = (uint32_t)seg_offs[b];
                uint32_t slen = (uint32_t)(seg_offs[b + 1] - seg_offs[b]);
                for (uint32_t t = 0; t < slen; ++t) {
                    for (uint32_t h = 0; h < 16u; ++h) {
                        ink::Qwen4PleLocation loc = ink::qwen4_ple_ngram_locate(
                            toks + soff, init_hist[b], mults.data(), hv_sizes.data(), h_offs.data(),
                            eos_id, rows_per_shard, t, h);
                        EXPECT_TRUE(loc.shard >= 0 && loc.shard < num_shards && loc.local_row >= 0);
                        std::memcpy(staged_fp8.data() + ((size_t)(soff + t) * 16u + h) * 128u,
                                    shards[(size_t)loc.shard].data() + (size_t)loc.local_row * 128u, 128u);
                    }
                }
            }

            struct Q4PleLookupParams { uint32_t T; int32_t eos_token_id; int64_t rows_per_shard; float weight_scale; };
            struct Q4PleDequantParams { uint32_t n; float weight_scale; };
            struct Q4PleUpdateHistParams { uint32_t T; };

            auto b_toks = g_ctx.buf(sizeof(toks), toks);
            auto b_staged = g_ctx.buf(staged_fp8.size(), staged_fp8.data());
            auto b_out_multi = g_ctx.buf(total_T * 2048u * 2u);
            auto b_out_ref = g_ctx.buf(total_T * 2048u * 2u);
            std::vector<id<MTLBuffer>> b_hist_multi(3), b_hist_ref(3);
            for (int b = 0; b < 3; ++b) {
                b_hist_multi[b] = g_ctx.buf(3 * sizeof(int64_t), init_hist[b]);
                b_hist_ref[b] = g_ctx.buf(3 * sizeof(int64_t), init_hist[b]);
            }

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Multi-seg NVMe dequant + per-segment hist update
            Q4PleDequantParams dp{total_T * 2048u, w_scale};
            [enc setComputePipelineState:p_ple_dequant];
            [enc setBuffer:b_staged offset:0 atIndex:0];
            [enc setBuffer:b_out_multi offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((total_T * 2048u + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            for (int b = 0; b < 3; ++b) {
                uint32_t soff = (uint32_t)seg_offs[b];
                uint32_t slen = (uint32_t)(seg_offs[b + 1] - seg_offs[b]);
                Q4PleUpdateHistParams up{slen};
                [enc setComputePipelineState:p_ple_hist];
                [enc setBuffer:b_toks offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                [enc setBuffer:b_hist_multi[b] offset:0 atIndex:1];
                [enc setBytes:&up length:sizeof(up) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }

            // Reference: GPU lookup + hist update per segment
            for (int s = 0; s < num_shards; ++s) [enc useResource:shard_bufs[s] usage:MTLResourceUsageRead];
            for (int b = 0; b < 3; ++b) {
                uint32_t soff = (uint32_t)seg_offs[b];
                uint32_t slen = (uint32_t)(seg_offs[b + 1] - seg_offs[b]);
                Q4PleLookupParams lp{slen, eos_id, rows_per_shard, w_scale};
                [enc setComputePipelineState:p_ple_lookup];
                [enc setBuffer:b_toks offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                [enc setBuffer:b_hist_ref[b] offset:0 atIndex:1];
                [enc setBuffer:b_mults offset:0 atIndex:2];
                [enc setBuffer:b_hv offset:0 atIndex:3];
                [enc setBuffer:b_ho offset:0 atIndex:4];
                [enc setBuffer:b_shard_ptrs offset:0 atIndex:5];
                [enc setBuffer:b_out_ref offset:(size_t)soff * 2048u * sizeof(uint16_t) atIndex:6];
                [enc setBytes:&lp length:sizeof(lp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(slen, 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                Q4PleUpdateHistParams up{slen};
                [enc setComputePipelineState:p_ple_hist];
                [enc setBuffer:b_toks offset:(size_t)soff * sizeof(int32_t) atIndex:0];
                [enc setBuffer:b_hist_ref[b] offset:0 atIndex:1];
                [enc setBytes:&up length:sizeof(up) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            EXPECT_TRUE(std::memcmp(b_out_multi.contents, b_out_ref.contents, total_T * 2048u * 2u) == 0);
            for (int b = 0; b < 3; ++b) {
                EXPECT_TRUE(std::memcmp(b_hist_multi[b].contents, b_hist_ref[b].contents, 3 * sizeof(int64_t)) == 0);
            }
        });
        run_test("exl3_mul1_unpack_all_bits_x2", []() {
            auto f16_to_f32 = [](uint16_t h) -> float {
                __fp16 hf;
                std::memcpy(&hf, &h, 2);
                return (float)hf;
            };
            auto f32_to_f16 = [](float f) -> uint16_t {
                __fp16 hf = (__fp16)f;
                uint16_t h = 0;
                std::memcpy(&h, &hf, 2);
                return h;
            };
            auto decode_mul1_cpu = [&](uint16_t state) -> uint16_t {
                uint32_t x = (uint32_t)state * 0x83DCD12Du;
                uint32_t sum = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu) + 0x6400u;
                float fsum = f16_to_f32((uint16_t)sum);
                float k_inv = f16_to_f32(0x1eee);
                float k_bias = f16_to_f32(0xc931);
                return f32_to_f16(std::fma(fsum, k_inv, k_bias));
            };
            auto decode_tile_cpu_bits = [&](const uint32_t* words, uint32_t bits_x2, uint16_t out_h[256]) {
                uint32_t nwords = bits_x2 * 4u;
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t r0 = (lane % 4u) * 2u;
                    uint32_t c0 = lane / 4u;
                    uint32_t rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
                    uint32_t cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint32_t t_off = lane * 8u + j;
                        uint32_t b1 = ((t_off + 257u) * bits_x2) >> 1u;
                        uint32_t b0 = b1 - 16u;
                        uint32_t i0 = b0 >> 5u;
                        uint32_t i1 = (b1 - 1u) >> 5u;
                        uint32_t s0 = ((i1 + 1u) << 5u) - b1;
                        uint32_t a = words[i0 % nwords];
                        uint32_t b = words[i1 % nwords];
                        uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
                        uint16_t state = (uint16_t)((merged >> s0) & 0xffffu);
                        out_h[rows[j] * 16u + cols[j]] = decode_mul1_cpu(state);
                    }
                }
            };
            std::mt19937 rng(2026u);
            for (uint32_t bx2 : ink::kExl3SupportedBitsX2) {
                auto p_unpack = g_ctx.pso_const_u32("exl3_unpack_tile_kernel", bx2);
                EXPECT_TRUE(p_unpack != nil);
                const uint32_t n_tiles = 4u;
                const uint32_t nwords = bx2 * 4u;
                std::vector<uint32_t> h_t(n_tiles * nwords);
                for (auto& w : h_t) w = rng();
                auto bt = g_ctx.buf(h_t.size() * sizeof(uint32_t), h_t.data());
                auto bo = g_ctx.buf(n_tiles * 256u * sizeof(uint16_t));
                struct UnpackParams { uint32_t n_tiles; } up{n_tiles};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_unpack];
                [enc setBuffer:bt offset:0 atIndex:0];
                [enc setBuffer:bo offset:0 atIndex:1];
                [enc setBytes:&up length:sizeof(up) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got = (const uint16_t*)bo.contents;
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    uint16_t ref[256];
                    decode_tile_cpu_bits(h_t.data() + ti * nwords, bx2, ref);
                    for (uint32_t k = 0; k < 256u; ++k) {
                        uint16_t g = got[ti * 256u + k];
                        uint16_t r = ref[k];
                        EXPECT_TRUE(g == r);
                    }
                }
            }
        });
        run_test("exl3_hadamard128_roundtrip_and_parity", []() {
            auto p_pre = g_ctx.pso("exl3_hadamard128_pre_f32_to_f16");
            auto p_post = g_ctx.pso("exl3_hadamard128_post_f32");
            EXPECT_TRUE(p_pre != nil && p_post != nil);
            auto f32_to_f16 = [](float f) -> uint16_t {
                __fp16 hf = (__fp16)f;
                uint16_t h = 0;
                std::memcpy(&h, &hf, 2);
                return h;
            };
            auto f16_to_f32 = [](uint16_t h) -> float {
                __fp16 hf;
                std::memcpy(&hf, &h, 2);
                return (float)hf;
            };
            auto fwht128_cpu = [](std::vector<float>& v) {
                const float inv_s = 1.0f / std::sqrt(128.0f);
                for (size_t base = 0; base < v.size(); base += 128) {
                    for (size_t len = 1; len < 128; len <<= 1) {
                        for (size_t i = 0; i < 128; i += (len << 1)) {
                            for (size_t j = 0; j < len; ++j) {
                                float a = v[base + i + j];
                                float b = v[base + i + j + len];
                                v[base + i + j] = a + b;
                                v[base + i + j + len] = a - b;
                            }
                        }
                    }
                    for (size_t i = 0; i < 128; ++i) v[base + i] *= inv_s;
                }
            };
            const uint32_t M = 5u, K = 256u;
            std::mt19937 rng(31415u);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> h_x(M * K);
            std::vector<uint16_t> h_suh(K);
            for (auto& v : h_x) v = dist(rng);
            for (auto& s : h_suh) s = f32_to_f16((rng() & 1u) ? 1.0f : -1.0f);
            auto bx = g_ctx.buf(h_x.size() * sizeof(float), h_x.data());
            auto bsuh = g_ctx.buf(h_suh.size() * sizeof(uint16_t), h_suh.data());
            auto bxh = g_ctx.buf(h_x.size() * sizeof(uint16_t));
            auto bxh_f32 = g_ctx.buf(h_x.size() * sizeof(float));
            auto brout = g_ctx.buf(h_x.size() * sizeof(float));
            struct HParams { uint32_t M; uint32_t K; } hp{M, K};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_pre];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bsuh offset:0 atIndex:1];
            [enc setBuffer:bxh offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const uint16_t* got_xh = (const uint16_t*)bxh.contents;
            float* xh_f32_p = (float*)bxh_f32.contents;
            float max_err = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> ref(K);
                for (uint32_t k = 0; k < K; ++k) ref[k] = h_x[m * K + k] * f16_to_f32(h_suh[k]);
                fwht128_cpu(ref);
                for (uint32_t k = 0; k < K; ++k) {
                    float gv = f16_to_f32(got_xh[m * K + k]);
                    xh_f32_p[m * K + k] = gv;
                    max_err = std::max(max_err, std::fabs(gv - ref[k]));
                }
            }
            EXPECT_TRUE(max_err < 3e-3f);
            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:p_post];
            [enc2 setBuffer:bxh_f32 offset:0 atIndex:0];
            [enc2 setBuffer:bsuh offset:0 atIndex:1];
            [enc2 setBuffer:brout offset:0 atIndex:2];
            [enc2 setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc2 dispatchThreadgroups:MTLSizeMake(K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));
            const float* got_rt = (const float*)brout.contents;
            float rt_err = 0.0f;
            for (size_t i = 0; i < h_x.size(); ++i) {
                rt_err = std::max(rt_err, std::fabs(got_rt[i] - h_x[i]));
            }
            EXPECT_TRUE(rt_err < 3e-3f);
        });
        run_test("exl3_gemv_decode_and_gemm_prefill_parity", []() {
            auto p_pre = g_ctx.pso("exl3_hadamard128_pre_f32_to_f16");
            EXPECT_TRUE(p_pre != nil);
            auto f32_to_f16 = [](float f) -> uint16_t {
                __fp16 hf = (__fp16)f;
                uint16_t h = 0;
                std::memcpy(&h, &hf, 2);
                return h;
            };
            auto f16_to_f32 = [](uint16_t h) -> float {
                __fp16 hf;
                std::memcpy(&hf, &h, 2);
                return (float)hf;
            };
            auto decode_mul1_f32 = [&](uint16_t state) -> float {
                uint32_t x = (uint32_t)state * 0x83DCD12Du;
                uint32_t sum = (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + ((x >> 24) & 0xffu) + 0x6400u;
                float fsum = f16_to_f32((uint16_t)sum);
                float k_inv = f16_to_f32(0x1eee);
                float k_bias = f16_to_f32(0xc931);
                return f16_to_f32(f32_to_f16(std::fma(fsum, k_inv, k_bias)));
            };
            auto fwht128_cpu = [](std::vector<float>& v) {
                const float inv_s = 1.0f / std::sqrt(128.0f);
                for (size_t base = 0; base < v.size(); base += 128) {
                    for (size_t len = 1; len < 128; len <<= 1) {
                        for (size_t i = 0; i < 128; i += (len << 1)) {
                            for (size_t j = 0; j < len; ++j) {
                                float a = v[base + i + j];
                                float b = v[base + i + j + len];
                                v[base + i + j] = a + b;
                                v[base + i + j + len] = a - b;
                            }
                        }
                    }
                    for (size_t i = 0; i < 128; ++i) v[base + i] *= inv_s;
                }
            };
            auto exl3_cpu = [&](const float* x, const uint32_t* trellis, const uint16_t* suh, const uint16_t* svh,
                                float* y, uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2) {
                uint32_t tk_n = K / 16u, tn_n = N / 16u, nwords = bits_x2 * 4u;
                for (uint32_t m = 0; m < M; ++m) {
                    std::vector<float> xh(K);
                    for (uint32_t k = 0; k < K; ++k) xh[k] = x[m * K + k] * f16_to_f32(suh[k]);
                    fwht128_cpu(xh);
                    std::vector<float> yh(N, 0.0f);
                    for (uint32_t tk = 0; tk < tk_n; ++tk) {
                        for (uint32_t tn = 0; tn < tn_n; ++tn) {
                            const uint32_t* tw = trellis + ((size_t)tk * tn_n + tn) * nwords;
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                uint32_t r0 = (lane % 4u) * 2u;
                                uint32_t c0 = lane / 4u;
                                uint32_t rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
                                uint32_t cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    uint32_t t_off = lane * 8u + j;
                                    uint32_t b1 = ((t_off + 257u) * bits_x2) >> 1u;
                                    uint32_t b0 = b1 - 16u;
                                    uint32_t i0 = b0 >> 5u;
                                    uint32_t i1 = (b1 - 1u) >> 5u;
                                    uint32_t s0 = ((i1 + 1u) << 5u) - b1;
                                    uint64_t merged = ((uint64_t)tw[i0 % nwords] << 32) | (uint64_t)tw[i1 % nwords];
                                    float w = decode_mul1_f32((uint16_t)((merged >> s0) & 0xffffu));
                                    yh[tn * 16u + cols[j]] += xh[tk * 16u + rows[j]] * w;
                                }
                            }
                        }
                    }
                    fwht128_cpu(yh);
                    for (uint32_t n = 0; n < N; ++n) y[m * N + n] = yh[n] * f16_to_f32(svh[n]);
                }
            };
            std::mt19937 rng(777u);
            std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
            for (uint32_t bx2 : ink::kExl3SupportedBitsX2) {
                auto p_gemv = g_ctx.pso_const_u32("exl3_gemv_from_xh_f16", bx2);
                auto p_gemm = g_ctx.pso_const_u32("exl3_gemm_from_xh_f16", bx2);
                auto p_post = g_ctx.pso("exl3_hadamard128_post_f32");
                EXPECT_TRUE(p_gemv != nil && p_gemm != nil && p_post != nil);
                const uint32_t N = 128u, K = 128u;
                std::vector<uint32_t> h_t((K / 16u) * (N / 16u) * (bx2 * 4u));
                for (auto& w : h_t) w = rng();
                std::vector<uint16_t> h_suh(K), h_svh(N);
                for (auto& s : h_suh) s = f32_to_f16(dist(rng) + 1.0f);
                for (auto& s : h_svh) s = f32_to_f16(dist(rng) + 1.0f);
                auto bt = g_ctx.buf(h_t.size() * sizeof(uint32_t), h_t.data());
                auto bsuh = g_ctx.buf(K * sizeof(uint16_t), h_suh.data());
                auto bsvh = g_ctx.buf(N * sizeof(uint16_t), h_svh.data());

                for (uint32_t M : {1u, 4u, 36u}) {
                    std::vector<float> h_x(M * K), h_ref(M * N, 0.0f);
                    for (auto& v : h_x) v = dist(rng);
                    exl3_cpu(h_x.data(), h_t.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, bx2);
                    auto bx = g_ctx.buf(h_x.size() * sizeof(float), h_x.data());
                    auto bxh = g_ctx.buf(h_x.size() * sizeof(uint16_t));
                    auto byh = g_ctx.buf(h_ref.size() * sizeof(float));
                    auto by = g_ctx.buf(h_ref.size() * sizeof(float));
                    struct HParams { uint32_t M; uint32_t K; } hp{M, K}, hpost{M, N};
                    struct GemvParams { uint32_t M; uint32_t N; uint32_t K; } gp{M, N, K};
                    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_pre];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bsuh offset:0 atIndex:1];
                    [enc setBuffer:bxh offset:0 atIndex:2];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (M < 16u) {
                        [enc setComputePipelineState:p_gemv];
                        [enc setBuffer:bxh offset:0 atIndex:0];
                        [enc setBuffer:bt offset:0 atIndex:1];
                        [enc setBuffer:bsvh offset:0 atIndex:2];
                        [enc setBuffer:by offset:0 atIndex:3];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_gemm];
                        [enc setBuffer:bxh offset:0 atIndex:0];
                        [enc setBuffer:bt offset:0 atIndex:1];
                        [enc setBuffer:byh offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:p_post];
                        [enc setBuffer:byh offset:0 atIndex:0];
                        [enc setBuffer:bsvh offset:0 atIndex:1];
                        [enc setBuffer:by offset:0 atIndex:2];
                        [enc setBytes:&hpost length:sizeof(hpost) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb));
                    const float* got = (const float*)by.contents;
                    float max_err = 0.0f;
                    for (size_t i = 0; i < h_ref.size(); ++i) {
                        max_err = std::max(max_err, std::fabs(got[i] - h_ref[i]));
                    }
                    EXPECT_TRUE(max_err < 2e-2f);
                }
            }
        });
        run_test("deepseek_v41_metal_kernels_parity", []() {
            auto p_hc_mix = g_ctx.pso("ds_hc_mixes");
            auto p_router = g_ctx.pso("ds_router_sqrtsoftplus_topk");
            auto p_engram = g_ctx.pso("ds_engram_apply_bf16");
            auto p_comp = g_ctx.pso("ds_comp_group_reduce");
            auto p_idx = g_ctx.pso("ds_indexer_score_topk");
            auto p_mqa = g_ctx.pso("ds_mqa_sink_comp_attn");
            EXPECT_TRUE(p_hc_mix != nil && p_router != nil && p_engram != nil &&
                        p_comp != nil && p_idx != nil && p_mqa != nil);

            const uint32_t T = 2u, E = 128u, top_k = 6u;
            std::mt19937 rng(999u);
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            std::vector<float> logits(T * E), bias(E);
            for (auto& v : logits) v = dist(rng);
            for (auto& v : bias) v = dist(rng) * 0.1f;
            auto bl = g_ctx.buf(logits.size() * sizeof(float), logits.data());
            auto bb = g_ctx.buf(bias.size() * sizeof(float), bias.data());
            auto bids = g_ctx.buf(T * top_k * sizeof(int32_t));
            auto bw = g_ctx.buf(T * top_k * sizeof(float));
            struct RouterParams {
                uint32_t T; uint32_t E; uint32_t top_k; uint32_t has_bias;
                float route_scale; float router_top_p; uint32_t router_min_k;
            } rp{T, E, top_k, 1u, 1.5f, 1.0f, 0u};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_router];
            [enc setBuffer:bl offset:0 atIndex:0];
            [enc setBuffer:bb offset:0 atIndex:1];
            [enc setBuffer:bids offset:0 atIndex:2];
            [enc setBuffer:bw offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const int32_t* g_ids = (const int32_t*)bids.contents;
            const float* g_w = (const float*)bw.contents;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<std::pair<float, int32_t>> cand;
                std::vector<float> pvals(E);
                for (uint32_t e = 0; e < E; ++e) {
                    float x = logits[t * E + e];
                    float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
                    float p = std::sqrt(std::max(sp, 0.0f));
                    pvals[e] = p;
                    cand.push_back({p + bias[e], (int32_t)e});
                }
                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
                float denom = 1e-20f;
                for (uint32_t k = 0; k < top_k; ++k) denom += pvals[(size_t)cand[k].second];
                for (uint32_t k = 0; k < top_k; ++k) {
                    EXPECT_TRUE(g_ids[t * top_k + k] == cand[k].second);
                    float ref_w = (pvals[(size_t)cand[k].second] / denom) * rp.route_scale;
                    EXPECT_TRUE(std::fabs(g_w[t * top_k + k] - ref_w) < 1e-5f);
                }
            }
        });
        run_test("muse_glimmer_metal_kernels_parity", []() {
            auto p_embed = g_ctx.pso("mg_embed_norm_nvfp4");
            auto p_rms = g_ctx.pso("mg_rmsnorm");
            auto p_post_res = g_ctx.pso("mg_centered_rmsnorm_residual_add");
            auto p_post_pre = g_ctx.pso("mg_post_norm_res_pre_norm");
            auto p_gemv1 = g_ctx.pso("mg_nvfp4_gemv_t1");
            auto p_gemvm = g_ctx.pso_const_u32("mg_nvfp4_gemv_multi_m", 4u);
            auto p_qkvg1 = g_ctx.pso("mg_nvfp4_gemv_qkvg_t1");
            auto p_qkvgm = g_ctx.pso_const_u32("mg_nvfp4_gemv_qkvg_multi_m", 4u);
            auto p_gu1 = g_ctx.pso("mg_nvfp4_gate_up_swiglu_t1");
            auto p_gum = g_ctx.pso_const_u32("mg_nvfp4_gate_up_swiglu_multi_m", 4u);
            auto p_gemm = g_ctx.pso("mg_nvfp4_gemm_mpp");
            auto p_swiglu = g_ctx.pso("mg_swiglu");
            auto p_qk = g_ctx.pso("mg_qk_norm_rope_kv_write");
            auto p_qk_b = g_ctx.pso("mg_qk_norm_rope_kv_write_batch");
            auto p_attn = g_ctx.pso("mg_attn_gated_decode");
            auto p_attn_b = g_ctx.pso("mg_attn_gated_batch");
            auto p_attn_p = g_ctx.pso("mg_attn_gated_prefill");
            auto p_lm1 = g_ctx.pso("mg_nvfp4_lm_head_softcap_t1");
            auto p_lmm = g_ctx.pso_const_u32("mg_nvfp4_lm_head_softcap_multi_m", 4u);
            auto p_argmax = g_ctx.pso("mg_argmax_f32");
            EXPECT_TRUE(p_embed != nil && p_rms != nil && p_post_res != nil && p_post_pre != nil &&
                        p_gemv1 != nil && p_gemvm != nil && p_qkvg1 != nil && p_qkvgm != nil &&
                        p_gu1 != nil && p_gum != nil && p_gemm != nil && p_swiglu != nil &&
                        p_qk != nil && p_qk_b != nil && p_attn != nil && p_attn_b != nil &&
                        p_attn_p != nil && p_lm1 != nil && p_lmm != nil && p_argmax != nil);

            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            auto dequant_nvfp4_cpu = [](const std::vector<uint8_t>& w, const std::vector<uint8_t>& sc,
                                        float gs, int N, int K) {
                std::vector<float> out((size_t)N * (size_t)K);
                for (int n = 0; n < N; ++n) {
                    for (int g = 0; g < K / 16; ++g) {
                        float s = e4m3_ref(sc[(size_t)n * (size_t)(K / 16) + (size_t)g]) * gs;
                        for (int i = 0; i < 8; ++i) {
                            uint8_t byte = w[(size_t)n * (size_t)(K / 2) + (size_t)g * 8u + (size_t)i];
                            out[(size_t)n * (size_t)K + (size_t)g * 16u + (size_t)(2 * i)] = kE2M1[byte & 0xFu] * s;
                            out[(size_t)n * (size_t)K + (size_t)g * 16u + (size_t)(2 * i + 1)] = kE2M1[(byte >> 4) & 0xFu] * s;
                        }
                    }
                }
                return out;
            };

            std::mt19937 rng(4242u);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> sc_dist(0x20, 0x48);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

            const uint32_t V_emb = 8u, D = 128u;
            const float gscale = 0.25f;
            std::vector<uint8_t> h_emb_w(V_emb * (D / 2u)), h_emb_sc(V_emb * (D / 16u));
            for (auto& b : h_emb_w) b = (uint8_t)byte_dist(rng);
            for (auto& s : h_emb_sc) s = (uint8_t)sc_dist(rng);
            std::vector<int32_t> h_toks = {2, 5};
            auto emb_f32 = dequant_nvfp4_cpu(h_emb_w, h_emb_sc, gscale, (int)V_emb, (int)D);

            struct MgEmbedParams { uint32_t T; uint32_t D; uint32_t vocab_size; float gscale; float eps; } ep{2u, D, V_emb, gscale, 1e-5f};
            auto b_toks = g_ctx.buf(h_toks.size() * sizeof(int32_t), h_toks.data());
            auto b_ew = g_ctx.buf(h_emb_w.size(), h_emb_w.data());
            auto b_esc = g_ctx.buf(h_emb_sc.size(), h_emb_sc.data());
            auto b_eout = g_ctx.buf(2u * D * sizeof(uint16_t));
            {
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_embed];
                [enc setBuffer:b_toks offset:0 atIndex:0];
                [enc setBuffer:b_ew offset:0 atIndex:1];
                [enc setBuffer:b_esc offset:0 atIndex:2];
                [enc setBuffer:b_eout offset:0 atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got = (const uint16_t*)b_eout.contents;
                for (uint32_t t = 0; t < 2u; ++t) {
                    std::vector<float> ref(D);
                    ink::muse_glimmer_normed_embedding_cpu(emb_f32.data() + (size_t)h_toks[t] * D, ref.data(), (int)D, 1e-5f);
                    for (uint32_t d = 0; d < D; ++d) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got[t * D + d]) - ref[d]) < 3e-2f);
                    }
                }
            }

            std::vector<uint16_t> h_sub(2u * D), h_res(2u * D), h_pw(D), h_nw(D);
            std::vector<float> f_sub(2u * D), f_res(2u * D), f_pw(D), f_nw(D);
            for (size_t i = 0; i < 2u * D; ++i) {
                h_sub[i] = f32_to_bf16(fdist(rng));
                f_sub[i] = bf16_to_f32(h_sub[i]);
                h_res[i] = f32_to_bf16(fdist(rng));
                f_res[i] = bf16_to_f32(h_res[i]);
            }
            for (size_t i = 0; i < D; ++i) {
                h_pw[i] = f32_to_bf16(fdist(rng) * 0.2f);
                f_pw[i] = bf16_to_f32(h_pw[i]);
                h_nw[i] = f32_to_bf16(fdist(rng) * 0.2f);
                f_nw[i] = bf16_to_f32(h_nw[i]);
            }
            struct MgPostNormResParams { uint32_t rows; uint32_t D; float post_eps; float next_eps; uint32_t next_centered; } pnp{2u, D, 1e-8f, 1e-5f, 1u};
            auto b_sub = g_ctx.buf(h_sub.size() * 2u, h_sub.data());
            auto b_res = g_ctx.buf(h_res.size() * 2u, h_res.data());
            auto b_pw = g_ctx.buf(h_pw.size() * 2u, h_pw.data());
            auto b_nw = g_ctx.buf(h_nw.size() * 2u, h_nw.data());
            auto b_nout = g_ctx.buf(h_sub.size() * 2u);
            {
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:b_sub offset:0 atIndex:0];
                [enc setBuffer:b_pw offset:0 atIndex:1];
                [enc setBuffer:b_res offset:0 atIndex:2];
                [enc setBuffer:b_nw offset:0 atIndex:3];
                [enc setBuffer:b_nout offset:0 atIndex:4];
                [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got_res = (const uint16_t*)b_res.contents;
                const uint16_t* got_n = (const uint16_t*)b_nout.contents;
                for (uint32_t r = 0; r < 2u; ++r) {
                    std::vector<float> pn(D), ur(D), nn(D);
                    ink::muse_glimmer_centered_rmsnorm_cpu(f_sub.data() + r * D, f_pw.data(), pn.data(), (int)D, 1e-8f);
                    for (uint32_t d = 0; d < D; ++d) ur[d] = f_res[r * D + d] + pn[d];
                    ink::muse_glimmer_centered_rmsnorm_cpu(ur.data(), f_nw.data(), nn.data(), (int)D, 1e-5f);
                    for (uint32_t d = 0; d < D; ++d) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_res[r * D + d]) - ur[d]) < 3e-2f);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_n[r * D + d]) - nn[d]) < 3e-2f);
                    }
                }
            }

            const uint32_t K = 128u, N = 64u;
            std::vector<uint8_t> h_w(N * (K / 2u)), h_sc(N * (K / 16u));
            for (auto& b : h_w) b = (uint8_t)byte_dist(rng);
            for (auto& s : h_sc) s = (uint8_t)sc_dist(rng);
            auto wf = dequant_nvfp4_cpu(h_w, h_sc, gscale, (int)N, (int)K);
            auto bw = g_ctx.buf(h_w.size(), h_w.data());
            auto bsc = g_ctx.buf(h_sc.size(), h_sc.data());
            for (uint32_t M : {1u, 4u, 36u}) {
                std::vector<uint16_t> hx(M * K);
                std::vector<float> fx(M * K), ref(M * N, 0.0f);
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx[i] = f32_to_bf16(fdist(rng) * 0.5f);
                    fx[i] = bf16_to_f32(hx[i]);
                }
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * wf[n * K + k];
                        ref[m * N + n] = acc;
                    }
                }
                auto bx = g_ctx.buf(hx.size() * 2u, hx.data());
                auto by = g_ctx.buf(M * N * 2u);
                struct MgNvfp4GemvParams { uint32_t M; uint32_t N; uint32_t K; float gscale; } gp{M, N, K, gscale};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (M == 1u) {
                    [enc setComputePipelineState:p_gemv1];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bsc offset:0 atIndex:2];
                    [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M <= 8u) {
                    [enc setComputePipelineState:p_gemvm];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bsc offset:0 atIndex:2];
                    [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_gemm];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bsc offset:0 atIndex:2];
                    [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got = (const uint16_t*)by.contents;
                for (size_t i = 0; i < ref.size(); ++i) {
                    float tol = std::max(5e-2f, std::fabs(ref[i]) * 2e-2f);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(got[i]) - ref[i]) < tol);
                }
            }

            {
                const uint32_t V_lm = 64u;
                const float out_mult = 0.196116135f, softcap = 20.0f;
                std::vector<uint16_t> hx(K);
                std::vector<float> fx(K), ref(V_lm, 0.0f);
                for (uint32_t k = 0; k < K; ++k) {
                    hx[k] = f32_to_bf16(fdist(rng));
                    fx[k] = bf16_to_f32(hx[k]);
                }
                for (uint32_t n = 0; n < V_lm; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) acc += fx[k] * wf[n * K + k];
                    ref[n] = acc;
                }
                ink::muse_glimmer_logit_softcap_cpu(ref.data(), (int)V_lm, out_mult, softcap);
                int32_t ref_argmax = 0;
                for (uint32_t n = 1; n < V_lm; ++n) {
                    if (ref[n] > ref[(size_t)ref_argmax]) ref_argmax = (int32_t)n;
                }
                struct MgLmHeadParams { uint32_t M; uint32_t V; uint32_t K; float gscale; float out_mult; float softcap; } lp{1u, V_lm, K, gscale, out_mult, softcap};
                struct MgArgmaxParams { uint32_t B; uint32_t V; } ap{1u, V_lm};
                auto bx = g_ctx.buf(K * 2u, hx.data());
                auto bl = g_ctx.buf(V_lm * sizeof(float));
                auto bo = g_ctx.buf(sizeof(int32_t));
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_lm1];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bw offset:0 atIndex:1];
                [enc setBuffer:bsc offset:0 atIndex:2];
                [enc setBuffer:bl offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V_lm + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_argmax];
                [enc setBuffer:bl offset:0 atIndex:0];
                [enc setBuffer:bo offset:0 atIndex:1];
                [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const float* got_l = (const float*)bl.contents;
                for (uint32_t n = 0; n < V_lm; ++n) {
                    EXPECT_TRUE(std::fabs(got_l[n] - ref[n]) < 2e-2f);
                }
                EXPECT_TRUE(((const int32_t*)bo.contents)[0] == ref_argmax);
            }

            {
                const uint32_t T = 4u, Hq = 4u, Hkv = 2u, HD = 128u, kv_cap = 16u;
                std::vector<uint16_t> hq(T * Hq * HD), hk(T * Hkv * HD), hv(T * Hkv * HD), hg(T * Hq * HD);
                std::vector<float> fq(T * Hq * HD), fk(T * Hkv * HD), fv(T * Hkv * HD), fg(T * Hq * HD);
                for (size_t i = 0; i < hq.size(); ++i) {
                    hq[i] = f32_to_bf16(fdist(rng)); fq[i] = bf16_to_f32(hq[i]);
                    hg[i] = f32_to_bf16(fdist(rng)); fg[i] = bf16_to_f32(hg[i]);
                }
                for (size_t i = 0; i < hk.size(); ++i) {
                    hk[i] = f32_to_bf16(fdist(rng)); fk[i] = bf16_to_f32(hk[i]);
                    hv[i] = f32_to_bf16(fdist(rng)); fv[i] = bf16_to_f32(hv[i]);
                }
                auto bq = g_ctx.buf(hq.size() * 2u, hq.data());
                auto bk = g_ctx.buf(hk.size() * 2u, hk.data());
                auto bv = g_ctx.buf(hv.size() * 2u, hv.data());
                auto bg = g_ctx.buf(hg.size() * 2u, hg.data());
                auto bkc = g_ctx.buf(kv_cap * Hkv * HD * 2u);
                auto bvc = g_ctx.buf(kv_cap * Hkv * HD * 2u);
                auto bout = g_ctx.buf(hq.size() * 2u);
                struct MgQkRopeParams {
                    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                    uint32_t kv_cap; uint32_t slot_id; uint64_t slot_stride;
                    float rope_theta; float eps; float qk_scale;
                } qkp{T, 0u, Hq, Hkv, HD, kv_cap, 0u, (uint64_t)kv_cap * Hkv * HD, 0.0f, 1e-5f, 3.87f};
                struct MgAttnParams {
                    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                    uint32_t kv_cap; uint32_t sliding_window; uint32_t slot_id; uint64_t slot_stride;
                } attnp{T, 0u, Hq, Hkv, HD, kv_cap, 0u, 0u, (uint64_t)kv_cap * Hkv * HD};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_qk];
                [enc setBuffer:bq offset:0 atIndex:0];
                [enc setBuffer:bk offset:0 atIndex:1];
                [enc setBuffer:bv offset:0 atIndex:2];
                [enc setBuffer:bkc offset:0 atIndex:3];
                [enc setBuffer:bvc offset:0 atIndex:4];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:p_attn];
                [enc setBuffer:bq offset:0 atIndex:0];
                [enc setBuffer:bg offset:0 atIndex:1];
                [enc setBuffer:bkc offset:0 atIndex:2];
                [enc setBuffer:bvc offset:0 atIndex:3];
                [enc setBuffer:bout offset:0 atIndex:4];
                [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                std::vector<float> qn(T * Hq * HD), kn(T * Hkv * HD);
                for (uint32_t t = 0; t < T; ++t) {
                    ink::muse_glimmer_qk_norm_cpu(
                        fq.data() + t * Hq * HD, fk.data() + t * Hkv * HD,
                        qn.data() + t * Hq * HD, kn.data() + t * Hkv * HD,
                        (int)Hq, (int)Hkv, (int)HD, 1e-5f, 3.87f);
                }
                const uint16_t* got_o = (const uint16_t*)bout.contents;
                const float inv_sqrt_d = 1.0f / std::sqrt((float)HD);
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t h = 0; h < Hq; ++h) {
                        uint32_t kh = h / (Hq / Hkv);
                        std::vector<float> scores(t + 1u);
                        float m = -1e30f;
                        for (uint32_t k = 0; k <= t; ++k) {
                            float dot = 0.0f;
                            for (uint32_t d = 0; d < HD; ++d) {
                                dot += qn[(t * Hq + h) * HD + d] * kn[(k * Hkv + kh) * HD + d];
                            }
                            scores[k] = dot * inv_sqrt_d;
                            m = std::max(m, scores[k]);
                        }
                        float l = 0.0f;
                        for (uint32_t k = 0; k <= t; ++k) { scores[k] = std::exp(scores[k] - m); l += scores[k]; }
                        std::vector<float> ao(HD, 0.0f), gated(HD, 0.0f);
                        for (uint32_t k = 0; k <= t; ++k) {
                            float w = scores[k] / l;
                            for (uint32_t d = 0; d < HD; ++d) ao[d] += w * fv[(k * Hkv + kh) * HD + d];
                        }
                        ink::muse_glimmer_attn_gate_cpu(ao.data(), fg.data() + (t * Hq + h) * HD, gated.data(), (int)HD);
                        for (uint32_t d = 0; d < HD; ++d) {
                            EXPECT_TRUE(std::fabs(bf16_to_f32(got_o[(t * Hq + h) * HD + d]) - gated[d]) < 4e-2f);
                        }
                    }
                }

                auto bout_p = g_ctx.buf(hq.size() * 2u);
                {
                    id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                    [enc2 setComputePipelineState:p_attn_p];
                    [enc2 setBuffer:bq offset:0 atIndex:0];
                    [enc2 setBuffer:bg offset:0 atIndex:1];
                    [enc2 setBuffer:bkc offset:0 atIndex:2];
                    [enc2 setBuffer:bvc offset:0 atIndex:3];
                    [enc2 setBuffer:bout_p offset:0 atIndex:4];
                    [enc2 setBytes:&attnp length:sizeof(attnp) atIndex:5];
                    [enc2 dispatchThreadgroups:MTLSizeMake(Hq, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc2 endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb2));
                    const uint16_t* got_p = (const uint16_t*)bout_p.contents;
                    for (size_t i = 0; i < hq.size(); ++i) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_p[i]) - bf16_to_f32(got_o[i])) < 4e-2f);
                    }
                }

                {
                    const uint32_t T2 = 96u, kv_cap2 = 128u, sw2 = 80u;
                    std::vector<uint16_t> hq2(T2 * Hq * HD), hk2(T2 * Hkv * HD), hv2(T2 * Hkv * HD), hg2(T2 * Hq * HD);
                    for (size_t i = 0; i < hq2.size(); ++i) {
                        hq2[i] = f32_to_bf16(fdist(rng));
                        hg2[i] = f32_to_bf16(fdist(rng));
                    }
                    for (size_t i = 0; i < hk2.size(); ++i) {
                        hk2[i] = f32_to_bf16(fdist(rng));
                        hv2[i] = f32_to_bf16(fdist(rng));
                    }
                    auto bq2 = g_ctx.buf(hq2.size() * 2u, hq2.data());
                    auto bk2 = g_ctx.buf(hk2.size() * 2u, hk2.data());
                    auto bv2 = g_ctx.buf(hv2.size() * 2u, hv2.data());
                    auto bg2 = g_ctx.buf(hg2.size() * 2u, hg2.data());
                    auto bkc2 = g_ctx.buf(kv_cap2 * Hkv * HD * 2u);
                    auto bvc2 = g_ctx.buf(kv_cap2 * Hkv * HD * 2u);
                    auto bout_d2 = g_ctx.buf(hq2.size() * 2u);
                    auto bout_p2 = g_ctx.buf(hq2.size() * 2u);
                    MgQkRopeParams qkp2{T2, 0u, Hq, Hkv, HD, kv_cap2, 0u, (uint64_t)kv_cap2 * Hkv * HD, 500000.0f, 1e-5f, 3.87f};
                    MgAttnParams attnp2{T2, 0u, Hq, Hkv, HD, kv_cap2, sw2, 0u, (uint64_t)kv_cap2 * Hkv * HD};
                    id<MTLCommandBuffer> cb3 = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
                    [enc3 setComputePipelineState:p_qk];
                    [enc3 setBuffer:bq2 offset:0 atIndex:0];
                    [enc3 setBuffer:bk2 offset:0 atIndex:1];
                    [enc3 setBuffer:bv2 offset:0 atIndex:2];
                    [enc3 setBuffer:bkc2 offset:0 atIndex:3];
                    [enc3 setBuffer:bvc2 offset:0 atIndex:4];
                    [enc3 setBytes:&qkp2 length:sizeof(qkp2) atIndex:5];
                    [enc3 dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T2, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc3 setComputePipelineState:p_attn];
                    [enc3 setBuffer:bq2 offset:0 atIndex:0];
                    [enc3 setBuffer:bg2 offset:0 atIndex:1];
                    [enc3 setBuffer:bkc2 offset:0 atIndex:2];
                    [enc3 setBuffer:bvc2 offset:0 atIndex:3];
                    [enc3 setBuffer:bout_d2 offset:0 atIndex:4];
                    [enc3 setBytes:&attnp2 length:sizeof(attnp2) atIndex:5];
                    [enc3 dispatchThreadgroups:MTLSizeMake(Hq, T2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc3 setComputePipelineState:p_attn_p];
                    [enc3 setBuffer:bq2 offset:0 atIndex:0];
                    [enc3 setBuffer:bg2 offset:0 atIndex:1];
                    [enc3 setBuffer:bkc2 offset:0 atIndex:2];
                    [enc3 setBuffer:bvc2 offset:0 atIndex:3];
                    [enc3 setBuffer:bout_p2 offset:0 atIndex:4];
                    [enc3 setBytes:&attnp2 length:sizeof(attnp2) atIndex:5];
                    [enc3 dispatchThreadgroups:MTLSizeMake(Hq, (T2 + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc3 endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb3));
                    const uint16_t* gd2 = (const uint16_t*)bout_d2.contents;
                    const uint16_t* gp2 = (const uint16_t*)bout_p2.contents;
                    for (size_t i = 0; i < hq2.size(); ++i) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gp2[i]) - bf16_to_f32(gd2[i])) < 4e-2f);
                    }
                }
            }
        });

        run_test("muse_glimmer_metal_dflash2_and_mpp_parity", []() {
            auto p_add_rms = g_ctx.pso("mg_df2_add_rmsnorm");
            auto p_copy = g_ctx.pso("mg_copy_bf16");
            auto p_deq = g_ctx.pso("mg_dequant_nvfp4_bf16");
            auto p_bf16_128 = g_ctx.pso("mg_bf16_gemm_mpp128x64");
            auto p_mpp16 = g_ctx.pso("mg_nvfp4_gemm_mpp16");
            auto p_mpp16_sk = g_ctx.pso("mg_nvfp4_gemm_mpp16_splitk");
            auto p_sk4_red = g_ctx.pso("mg_splitk4_reduce_bf16");
            auto p_lm32 = g_ctx.pso("mg_nvfp4_lm_head_mpp32");

            std::mt19937 rng(20261219u);
            std::uniform_real_distribution<float> fdist(-0.6f, 0.6f);
            std::uniform_int_distribution<int> idist(0, 15);
            const float fp4_lut[16] = {
                 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };

            {
                const uint32_t T = 2u, D = 6656u;
                std::vector<uint16_t> hx(T * D), hr(T * D), hw(D);
                std::vector<float> fx(T * D), fr(T * D), fw(D);
                for (uint32_t i = 0; i < T * D; ++i) {
                    hx[i] = f32_to_bf16(fdist(rng)); fx[i] = bf16_to_f32(hx[i]);
                    hr[i] = f32_to_bf16(fdist(rng)); fr[i] = bf16_to_f32(hr[i]);
                }
                for (uint32_t d = 0; d < D; ++d) {
                    hw[d] = f32_to_bf16(0.25f + 0.5f * std::fabs(fdist(rng)));
                    fw[d] = bf16_to_f32(hw[d]);
                }
                auto bx = g_ctx.buf(hx.size() * 2u, hx.data());
                auto br = g_ctx.buf(hr.size() * 2u, hr.data());
                auto bw = g_ctx.buf(hw.size() * 2u, hw.data());
                auto bo = g_ctx.buf(hx.size() * 2u);
                auto bc = g_ctx.buf(hx.size() * 2u);
                struct MgDf2RmsParams { uint32_t T; uint32_t D; float eps; } rp{T, D, 1e-5f};
                struct MgCopyParams { uint32_t n; } cp{T * D};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_add_rms];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:br offset:0 atIndex:1];
                [enc setBuffer:bw offset:0 atIndex:2];
                [enc setBuffer:bo offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_copy];
                [enc setBuffer:bo offset:0 atIndex:0];
                [enc setBuffer:bc offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                uint32_t n4 = (T * D + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got_r = (const uint16_t*)br.contents;
                const uint16_t* got_o = (const uint16_t*)bo.contents;
                const uint16_t* got_c = (const uint16_t*)bc.contents;
                for (uint32_t t = 0; t < T; ++t) {
                    float ss = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        float v = fr[t * D + d] + fx[t * D + d];
                        ss += v * v;
                    }
                    float inv = 1.0f / std::sqrt(ss / (float)D + 1e-5f);
                    for (uint32_t d = 0; d < D; ++d) {
                        float v = fr[t * D + d] + fx[t * D + d];
                        float ref = v * inv * fw[d];
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_r[t * D + d]) - v) < 2e-2f);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_o[t * D + d]) - ref) < 2e-2f);
                        EXPECT_TRUE(got_c[t * D + d] == got_o[t * D + d]);
                    }
                }
            }

            {
                const uint32_t M = 16u, N = 64u, K = 512u;
                const float gscale = 0.25f;
                std::vector<uint16_t> hx(M * K);
                std::vector<float> fx(M * K), fw(N * K);
                for (uint32_t i = 0; i < M * K; ++i) {
                    hx[i] = f32_to_bf16(fdist(rng));
                    fx[i] = bf16_to_f32(hx[i]);
                }
                std::vector<uint8_t> w_fp4(N * (K / 2u), 0u);
                std::vector<uint8_t> w_sc(N * (K / 16u), 0x38u);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t k = 0; k < K; k += 2u) {
                        int q0 = idist(rng), q1 = idist(rng);
                        w_fp4[n * (K / 2u) + (k / 2u)] = (uint8_t)((q1 << 4) | q0);
                        fw[n * K + k] = fp4_lut[q0] * gscale;
                        fw[n * K + k + 1u] = fp4_lut[q1] * gscale;
                    }
                }
                std::vector<float> ref(M * N, 0.0f);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * fw[n * K + k];
                        ref[m * N + n] = acc;
                    }
                }
                auto bx = g_ctx.buf(hx.size() * 2u, hx.data());
                auto bfp4 = g_ctx.buf(w_fp4.size(), w_fp4.data());
                auto bsc = g_ctx.buf(w_sc.size(), w_sc.data());
                auto bdeq = g_ctx.buf(N * K * 2u);
                auto by_bf16 = g_ctx.buf(M * N * 2u);
                auto by_mpp16 = g_ctx.buf(M * N * 2u);
                auto bpart = g_ctx.buf(4u * M * N * sizeof(float));
                auto by_sk = g_ctx.buf(M * N * 2u);
                auto bl_raw = g_ctx.buf(M * N * sizeof(float));
                struct MgGemvParams { uint32_t M; uint32_t N; uint32_t K; float gscale; } gp{M, N, K, gscale};
                struct MgCopyParams { uint32_t n; } rdp{M * N};
                struct MgLmHeadParams { uint32_t M; uint32_t V; uint32_t K; float gscale; float out_mult; float softcap; }
                    lp{M, N, K, gscale, 1.0f, 0.0f};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t nblks = N * (K / 16u);
                [enc setComputePipelineState:p_deq];
                [enc setBuffer:bfp4 offset:0 atIndex:0];
                [enc setBuffer:bsc offset:0 atIndex:1];
                [enc setBuffer:bdeq offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((nblks + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_bf16_128];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bdeq offset:0 atIndex:1];
                [enc setBuffer:by_bf16 offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 127u) / 128u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_mpp16];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bfp4 offset:0 atIndex:1];
                [enc setBuffer:bsc offset:0 atIndex:2];
                [enc setBuffer:by_mpp16 offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_mpp16_sk];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bfp4 offset:0 atIndex:1];
                [enc setBuffer:bsc offset:0 atIndex:2];
                [enc setBuffer:bpart offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 4u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:p_sk4_red];
                [enc setBuffer:bpart offset:0 atIndex:0];
                [enc setBuffer:by_sk offset:0 atIndex:1];
                [enc setBytes:&rdp length:sizeof(rdp) atIndex:2];
                uint32_t rn4 = (M * N + 3u) / 4u;
                [enc dispatchThreadgroups:MTLSizeMake((rn4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_lm32];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:bfp4 offset:0 atIndex:1];
                [enc setBuffer:bsc offset:0 atIndex:2];
                [enc setBuffer:bl_raw offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* g_bf16 = (const uint16_t*)by_bf16.contents;
                const uint16_t* g_mpp16 = (const uint16_t*)by_mpp16.contents;
                const uint16_t* g_sk = (const uint16_t*)by_sk.contents;
                const float* g_lm = (const float*)bl_raw.contents;
                for (uint32_t i = 0; i < M * N; ++i) {
                    const float tol = 0.15f + 0.02f * std::fabs(ref[i]);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_bf16[i]) - ref[i]) < tol);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_mpp16[i]) - ref[i]) < tol);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_sk[i]) - ref[i]) < tol);
                    EXPECT_TRUE(std::fabs(g_lm[i] - ref[i]) < tol);
                }
            }
        });
        run_test("muse_glimmer_metal_fast_nvfp4_4r_and_qkv_parity", []() {
            auto p_gemv1_4r = g_ctx.pso("mg_nvfp4_gemv_t1_4r");
            auto p_qkvg1_4r = g_ctx.pso("mg_nvfp4_gemv_qkvg_t1_4r");
            auto p_gu1_2r = g_ctx.pso("mg_nvfp4_gate_up_swiglu_t1_2r");
            auto p_post_pre = g_ctx.pso("mg_post_norm_res_pre_norm");
            EXPECT_TRUE(p_gemv1_4r != nil && p_qkvg1_4r != nil && p_gu1_2r != nil && p_post_pre != nil);

            std::mt19937 rng(20261221u);
            std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
            std::uniform_int_distribution<int> idist(0, 15);
            const float fp4_lut[16] = {
                 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            auto make_nvfp4 = [&](uint32_t N, uint32_t K, float gscale,
                                  std::vector<uint8_t>& fp4, std::vector<uint8_t>& sc, std::vector<float>& fw) {
                fp4.assign(N * (K / 2u), 0u);
                sc.assign(N * (K / 16u), 0x38u);
                fw.assign(N * K, 0.0f);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t k = 0; k < K; k += 2u) {
                        int q0 = idist(rng), q1 = idist(rng);
                        fp4[n * (K / 2u) + (k / 2u)] = (uint8_t)((q1 << 4) | q0);
                        fw[n * K + k] = fp4_lut[q0] * gscale;
                        fw[n * K + k + 1u] = fp4_lut[q1] * gscale;
                    }
                }
            };

            const uint32_t K = 256u;
            const uint32_t N = 67u;
            const uint32_t Nq = 35u, Nk = 13u, Nv = 13u;
            std::vector<uint8_t> w_fp4, w_sc, wq_f, wq_s, wk_f, wk_s, wv_f, wv_s, wu_f, wu_s;
            std::vector<float> fw, fwq, fwk, fwv, fwu;
            make_nvfp4(N, K, 0.25f, w_fp4, w_sc, fw);
            make_nvfp4(Nq, K, 0.25f, wq_f, wq_s, fwq);
            make_nvfp4(Nk, K, 0.5f, wk_f, wk_s, fwk);
            make_nvfp4(Nv, K, 0.125f, wv_f, wv_s, fwv);
            make_nvfp4(N, K, 0.375f, wu_f, wu_s, fwu);

            auto b_wf = g_ctx.buf(w_fp4.size(), w_fp4.data());
            auto b_ws = g_ctx.buf(w_sc.size(), w_sc.data());
            auto b_wqf = g_ctx.buf(wq_f.size(), wq_f.data());
            auto b_wqs = g_ctx.buf(wq_s.size(), wq_s.data());
            auto b_wkf = g_ctx.buf(wk_f.size(), wk_f.data());
            auto b_wks = g_ctx.buf(wk_s.size(), wk_s.data());
            auto b_wvf = g_ctx.buf(wv_f.size(), wv_f.data());
            auto b_wvs = g_ctx.buf(wv_s.size(), wv_s.data());
            auto b_wuf = g_ctx.buf(wu_f.size(), wu_f.data());
            auto b_wus = g_ctx.buf(wu_s.size(), wu_s.data());

            struct MgGemvParams { uint32_t M; uint32_t N; uint32_t K; float gscale; };
            struct MgQkvgParams {
                uint32_t M; uint32_t K; uint32_t Nq; uint32_t Nk; uint32_t Nv; uint32_t Ng;
                float gsq; float gsk; float gsv; float gsg;
            };
            struct MgGuParams { uint32_t M; uint32_t inter; uint32_t K; float gsg; float gsu; };
            struct MgLmParams { uint32_t M; uint32_t V; uint32_t K; float gscale; float out_mult; float softcap; };

            for (uint32_t M : {1u, 2u, 3u, 4u}) {
                std::vector<uint16_t> hx(M * K);
                std::vector<float> fx(M * K);
                for (uint32_t i = 0; i < M * K; ++i) {
                    hx[i] = f32_to_bf16(fdist(rng));
                    fx[i] = bf16_to_f32(hx[i]);
                }
                auto bx = g_ctx.buf(hx.size() * 2u, hx.data());
                auto by = g_ctx.buf(M * N * 2u);
                auto byq = g_ctx.buf(M * Nq * 2u);
                auto byk = g_ctx.buf(M * Nk * 2u);
                auto byv = g_ctx.buf(M * Nv * 2u);
                auto byg = g_ctx.buf(16u);
                auto by_gu = g_ctx.buf(M * N * 2u);
                auto by_lm = g_ctx.buf(M * N * sizeof(float));

                id<MTLComputePipelineState> pm_gemv = (M == 1u) ? p_gemv1_4r : g_ctx.pso_const_u32("mg_nvfp4_gemv_m4_h4", M);
                id<MTLComputePipelineState> pm_qkvg = (M == 1u) ? p_qkvg1_4r : g_ctx.pso_const_u32("mg_nvfp4_gemv_qkvg_m4_h4", M);
                id<MTLComputePipelineState> pm_gu   = (M == 1u) ? p_gu1_2r   : g_ctx.pso_const_u32("mg_nvfp4_gate_up_swiglu_m4_h4", M);
                id<MTLComputePipelineState> pm_lm   = (M == 1u) ? g_ctx.pso("mg_nvfp4_lm_head_softcap_t1")
                                                                : g_ctx.pso_const_u32("mg_nvfp4_lm_head_m4_h4", M);
                EXPECT_TRUE(pm_gemv != nil && pm_qkvg != nil && pm_gu != nil && pm_lm != nil);

                MgGemvParams gp{M, N, K, 0.25f};
                MgQkvgParams qp{M, K, Nq, Nk, Nv, 0u, 0.25f, 0.5f, 0.125f, 1.0f};
                MgGuParams gup{M, N, K, 0.25f, 0.375f};
                MgLmParams lmp{M, N, K, 0.25f, 0.196f, 20.0f};

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pm_gemv];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:b_wf offset:0 atIndex:1];
                [enc setBuffer:b_ws offset:0 atIndex:2]; [enc setBuffer:by offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pm_qkvg];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:b_wqf offset:0 atIndex:1]; [enc setBuffer:b_wqs offset:0 atIndex:2]; [enc setBuffer:byq offset:0 atIndex:3];
                [enc setBuffer:b_wkf offset:0 atIndex:4]; [enc setBuffer:b_wks offset:0 atIndex:5]; [enc setBuffer:byk offset:0 atIndex:6];
                [enc setBuffer:b_wvf offset:0 atIndex:7]; [enc setBuffer:b_wvs offset:0 atIndex:8]; [enc setBuffer:byv offset:0 atIndex:9];
                [enc setBuffer:b_wqf offset:0 atIndex:10]; [enc setBuffer:b_wqs offset:0 atIndex:11]; [enc setBuffer:byg offset:0 atIndex:12];
                [enc setBytes:&qp length:sizeof(qp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake((Nq + Nk + Nv + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pm_gu];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:b_wf offset:0 atIndex:1]; [enc setBuffer:b_ws offset:0 atIndex:2];
                [enc setBuffer:b_wuf offset:0 atIndex:3]; [enc setBuffer:b_wus offset:0 atIndex:4];
                [enc setBuffer:by_gu offset:0 atIndex:5]; [enc setBytes:&gup length:sizeof(gup) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pm_lm];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:b_wf offset:0 atIndex:1];
                [enc setBuffer:b_ws offset:0 atIndex:2]; [enc setBuffer:by_lm offset:0 atIndex:3];
                [enc setBytes:&lmp length:sizeof(lmp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* gy = (const uint16_t*)by.contents;
                const uint16_t* gyq = (const uint16_t*)byq.contents;
                const uint16_t* gyk = (const uint16_t*)byk.contents;
                const uint16_t* gyv = (const uint16_t*)byv.contents;
                const uint16_t* gy_gu = (const uint16_t*)by_gu.contents;
                const float* gy_lm = (const float*)by_lm.contents;

                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        float acc = 0.0f, acc_u = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            acc += fx[m * K + k] * fw[n * K + k];
                            acc_u += fx[m * K + k] * fwu[n * K + k];
                        }
                        const float tol = 0.12f + 0.02f * std::fabs(acc);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gy[m * N + n]) - acc) < tol);
                        float ref_gu = (acc / (1.0f + std::exp(-acc))) * acc_u;
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gy_gu[m * N + n]) - ref_gu) < 0.15f + 0.03f * std::fabs(ref_gu));
                        float ref_lm = 20.0f * std::tanh(acc * (0.196f / 20.0f));
                        EXPECT_TRUE(std::fabs(gy_lm[m * N + n] - ref_lm) < 0.05f);
                    }
                    for (uint32_t n = 0; n < Nq; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * fwq[n * K + k];
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gyq[m * Nq + n]) - acc) < 0.12f + 0.02f * std::fabs(acc));
                    }
                    for (uint32_t n = 0; n < Nk; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * fwk[n * K + k];
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gyk[m * Nk + n]) - acc) < 0.12f + 0.02f * std::fabs(acc));
                    }
                    for (uint32_t n = 0; n < Nv; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += fx[m * K + k] * fwv[n * K + k];
                        EXPECT_TRUE(std::fabs(bf16_to_f32(gyv[m * Nv + n]) - acc) < 0.12f + 0.02f * std::fabs(acc));
                    }
                }
            }

            {
                const uint32_t rows = 2u, D = 6656u;
                std::vector<uint16_t> h_sub(rows * D), h_res(rows * D), h_pw(D), h_nw(D);
                std::vector<float> f_sub(rows * D), f_res(rows * D), f_pw(D), f_nw(D);
                for (uint32_t i = 0; i < rows * D; ++i) {
                    h_sub[i] = f32_to_bf16(fdist(rng)); f_sub[i] = bf16_to_f32(h_sub[i]);
                    h_res[i] = f32_to_bf16(fdist(rng)); f_res[i] = bf16_to_f32(h_res[i]);
                }
                for (uint32_t d = 0; d < D; ++d) {
                    h_pw[d] = f32_to_bf16(fdist(rng)); f_pw[d] = bf16_to_f32(h_pw[d]);
                    h_nw[d] = f32_to_bf16(fdist(rng)); f_nw[d] = bf16_to_f32(h_nw[d]);
                }
                auto b_sub = g_ctx.buf(h_sub.size() * 2u, h_sub.data());
                auto b_res = g_ctx.buf(h_res.size() * 2u, h_res.data());
                auto b_pw = g_ctx.buf(h_pw.size() * 2u, h_pw.data());
                auto b_nw = g_ctx.buf(h_nw.size() * 2u, h_nw.data());
                auto b_out = g_ctx.buf(h_sub.size() * 2u);
                struct MgPostNormResParams { uint32_t rows; uint32_t D; float post_eps; float next_eps; uint32_t next_centered; }
                    pnp{rows, D, 1e-8f, 1e-5f, 1u};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_post_pre];
                [enc setBuffer:b_sub offset:0 atIndex:0]; [enc setBuffer:b_pw offset:0 atIndex:1];
                [enc setBuffer:b_res offset:0 atIndex:2]; [enc setBuffer:b_nw offset:0 atIndex:3];
                [enc setBuffer:b_out offset:0 atIndex:4]; [enc setBytes:&pnp length:sizeof(pnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* got_r = (const uint16_t*)b_res.contents;
                const uint16_t* got_o = (const uint16_t*)b_out.contents;
                for (uint32_t r = 0; r < rows; ++r) {
                    std::vector<float> pn(D), ur(D), nn(D);
                    ink::muse_glimmer_centered_rmsnorm_cpu(f_sub.data() + r * D, f_pw.data(), pn.data(), (int)D, 1e-8f);
                    for (uint32_t d = 0; d < D; ++d) ur[d] = bf16_to_f32(f32_to_bf16(f_res[r * D + d] + pn[d]));
                    ink::muse_glimmer_centered_rmsnorm_cpu(ur.data(), f_nw.data(), nn.data(), (int)D, 1e-5f);
                    for (uint32_t d = 0; d < D; ++d) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_r[r * D + d]) - ur[d]) < 3e-2f);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_o[r * D + d]) - nn[d]) < 3e-2f);
                    }
                }
            }

            {
                auto p_attn_d = g_ctx.pso("mg_attn_gated_decode");
                auto p_attn_sk = g_ctx.pso("mg_attn_gated_decode_splitk");
                auto p_attn_red = g_ctx.pso("mg_attn_gated_splitk_reduce");
                EXPECT_TRUE(p_attn_d != nil && p_attn_sk != nil && p_attn_red != nil);

                const uint32_t T = 4u, Hq = 8u, Hkv = 2u, HD = 128u;
                const uint32_t kv_cap = 2048u, start_pos = 1900u, sw = 1024u, n_splits = 8u;
                std::vector<uint16_t> hq(T * Hq * HD), hg(T * Hq * HD);
                std::vector<uint16_t> hk(kv_cap * Hkv * HD), hv(kv_cap * Hkv * HD);
                for (auto& v : hq) v = f32_to_bf16(fdist(rng));
                for (auto& v : hg) v = f32_to_bf16(fdist(rng));
                for (auto& v : hk) v = f32_to_bf16(fdist(rng));
                for (auto& v : hv) v = f32_to_bf16(fdist(rng));

                auto bq = g_ctx.buf(hq.size() * 2u, hq.data());
                auto bg = g_ctx.buf(hg.size() * 2u, hg.data());
                auto bk = g_ctx.buf(hk.size() * 2u, hk.data());
                auto bv = g_ctx.buf(hv.size() * 2u, hv.data());
                auto bo_ref = g_ctx.buf(hq.size() * 2u);
                auto bo_sk = g_ctx.buf(hq.size() * 2u);
                auto bm = g_ctx.buf(T * Hq * n_splits * sizeof(float));
                auto bl = g_ctx.buf(T * Hq * n_splits * sizeof(float));
                auto bo_p = g_ctx.buf(T * Hq * n_splits * HD * sizeof(float));

                struct MgAttnP {
                    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                    uint32_t kv_cap; uint32_t sliding_window; uint32_t slot_id; uint64_t slot_stride;
                } ap{T, start_pos, Hq, Hkv, HD, kv_cap, sw, 0u, (uint64_t)kv_cap * Hkv * HD};
                struct MgAttnSkP {
                    uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                    uint32_t kv_cap; uint32_t sliding_window; uint32_t slot_id; uint64_t slot_stride;
                    uint32_t num_splits;
                } skp{T, start_pos, Hq, Hkv, HD, kv_cap, sw, 0u, (uint64_t)kv_cap * Hkv * HD, n_splits};

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_attn_d];
                [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bg offset:0 atIndex:1];
                [enc setBuffer:bk offset:0 atIndex:2]; [enc setBuffer:bv offset:0 atIndex:3];
                [enc setBuffer:bo_ref offset:0 atIndex:4]; [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_attn_sk];
                [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bk offset:0 atIndex:1];
                [enc setBuffer:bv offset:0 atIndex:2]; [enc setBuffer:bm offset:0 atIndex:3];
                [enc setBuffer:bl offset:0 atIndex:4]; [enc setBuffer:bo_p offset:0 atIndex:5];
                [enc setBytes:&skp length:sizeof(skp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, T, n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_attn_red];
                [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:bm offset:0 atIndex:1];
                [enc setBuffer:bl offset:0 atIndex:2]; [enc setBuffer:bo_p offset:0 atIndex:3];
                [enc setBuffer:bo_sk offset:0 atIndex:4]; [enc setBytes:&skp length:sizeof(skp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* g_ref = (const uint16_t*)bo_ref.contents;
                const uint16_t* g_sk = (const uint16_t*)bo_sk.contents;
                for (size_t i = 0; i < hq.size(); ++i) {
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g_sk[i]) - bf16_to_f32(g_ref[i])) < 1e-2f);
                }
            }

            {
                auto pm_gemv4 = g_ctx.pso_const_u32("mg_nvfp4_gemv_m4_h4", 4u);
                const uint32_t Mo = 4u, No = 8u, Ko = 32u;
                std::vector<uint16_t> hxo(Mo * Ko, f32_to_bf16(1024.0f));
                std::vector<uint8_t> wfo(No * (Ko / 2u), 0x77u);
                std::vector<uint8_t> wso(No * (Ko / 16u), 0x08u);
                auto bxo = g_ctx.buf(hxo.size() * 2u, hxo.data());
                auto bwfo = g_ctx.buf(wfo.size(), wfo.data());
                auto bwso = g_ctx.buf(wso.size(), wso.data());
                auto byo = g_ctx.buf(Mo * No * 2u);
                MgGemvParams gpo{Mo, No, Ko, 1.0f / 64.0f};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pm_gemv4];
                [enc setBuffer:bxo offset:0 atIndex:0]; [enc setBuffer:bwfo offset:0 atIndex:1];
                [enc setBuffer:bwso offset:0 atIndex:2]; [enc setBuffer:byo offset:0 atIndex:3];
                [enc setBytes:&gpo length:sizeof(gpo) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const uint16_t* gyo = (const uint16_t*)byo.contents;
                for (uint32_t i = 0; i < Mo * No; ++i) {
                    float v = bf16_to_f32(gyo[i]);
                    EXPECT_TRUE(std::isfinite(v) && std::fabs(v - 48.0f) < 0.5f);
                }
            }
        });
        run_test("muse_glimmer_metal_swa_inplace_truncation_reuse", []() {
            auto p_qk = g_ctx.pso("mg_qk_norm_rope_kv_write");
            auto p_attn = g_ctx.pso("mg_attn_gated_decode");
            auto p_attn_p = g_ctx.pso("mg_attn_gated_prefill");
            EXPECT_TRUE(p_qk != nil && p_attn != nil && p_attn_p != nil);

            const uint32_t Hq = 4u, Hkv = 2u, HD = 128u;
            const uint32_t W = 16u;
            const uint32_t slack = 16u;
            const uint32_t kv_cap = W + slack;
            const uint32_t prefix_len = 24u;
            const uint32_t turn1_gen = 8u;
            const uint32_t turn2_suffix = 6u;
            const uint32_t turn2_total = prefix_len + turn2_suffix;
            const uint64_t slot_stride = (uint64_t)kv_cap * Hkv * HD;

            std::mt19937 rng(777u);
            std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
            auto make_bufs = [&](uint32_t T) {
                std::vector<uint16_t> q(T * Hq * HD), g(T * Hq * HD), k(T * Hkv * HD), v(T * Hkv * HD);
                for (auto& x : q) x = f32_to_bf16(fdist(rng));
                for (auto& x : g) x = f32_to_bf16(fdist(rng));
                for (auto& x : k) x = f32_to_bf16(fdist(rng));
                for (auto& x : v) x = f32_to_bf16(fdist(rng));
                return std::make_tuple(std::move(q), std::move(g), std::move(k), std::move(v));
            };
            auto [q_pref, g_pref, k_pref, v_pref] = make_bufs(prefix_len);
            auto [q_gen1, g_gen1, k_gen1, v_gen1] = make_bufs(turn1_gen);
            auto [q_suf2, g_suf2, k_suf2, v_suf2] = make_bufs(turn2_suffix);
            auto [q_dec, g_dec, k_dec, v_dec] = make_bufs(1u);

            std::vector<uint16_t> q_full(turn2_total * Hq * HD), g_full(turn2_total * Hq * HD);
            std::vector<uint16_t> k_full(turn2_total * Hkv * HD), v_full(turn2_total * Hkv * HD);
            std::copy(q_pref.begin(), q_pref.end(), q_full.begin());
            std::copy(q_suf2.begin(), q_suf2.end(), q_full.begin() + q_pref.size());
            std::copy(g_pref.begin(), g_pref.end(), g_full.begin());
            std::copy(g_suf2.begin(), g_suf2.end(), g_full.begin() + g_pref.size());
            std::copy(k_pref.begin(), k_pref.end(), k_full.begin());
            std::copy(k_suf2.begin(), k_suf2.end(), k_full.begin() + k_pref.size());
            std::copy(v_pref.begin(), v_pref.end(), v_full.begin());
            std::copy(v_suf2.begin(), v_suf2.end(), v_full.begin() + v_pref.size());

            auto bkc = g_ctx.buf(2u * slot_stride * 2u);
            auto bvc = g_ctx.buf(2u * slot_stride * 2u);
            struct MgQkRopeParams {
                uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                uint32_t kv_cap; uint32_t slot_id; uint64_t slot_stride;
                float rope_theta; float eps; float qk_scale;
            };
            struct MgAttnParams {
                uint32_t T; uint32_t start_pos; uint32_t Hq; uint32_t Hkv; uint32_t HD;
                uint32_t kv_cap; uint32_t sliding_window; uint32_t slot_id; uint64_t slot_stride;
            };
            auto run_step = [&](const std::vector<uint16_t>& hq, const std::vector<uint16_t>& hg,
                                const std::vector<uint16_t>& hk, const std::vector<uint16_t>& hv,
                                uint32_t T, uint32_t start_pos, uint32_t slot_id, bool use_prefill,
                                std::vector<uint16_t>& out) {
                auto bq = g_ctx.buf(hq.size() * 2u, hq.data());
                auto bg = g_ctx.buf(hg.size() * 2u, hg.data());
                auto bk = g_ctx.buf(hk.size() * 2u, hk.data());
                auto bv = g_ctx.buf(hv.size() * 2u, hv.data());
                auto bout = g_ctx.buf(hq.size() * 2u);
                MgQkRopeParams qkp{T, start_pos, Hq, Hkv, HD, kv_cap, slot_id, slot_stride, 500000.0f, 1e-5f, 3.87f};
                MgAttnParams attnp{T, start_pos, Hq, Hkv, HD, kv_cap, W, slot_id, slot_stride};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_qk];
                [enc setBuffer:bq offset:0 atIndex:0];
                [enc setBuffer:bk offset:0 atIndex:1];
                [enc setBuffer:bv offset:0 atIndex:2];
                [enc setBuffer:bkc offset:0 atIndex:3];
                [enc setBuffer:bvc offset:0 atIndex:4];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:(use_prefill ? p_attn_p : p_attn)];
                [enc setBuffer:bq offset:0 atIndex:0];
                [enc setBuffer:bg offset:0 atIndex:1];
                [enc setBuffer:bkc offset:0 atIndex:2];
                [enc setBuffer:bvc offset:0 atIndex:3];
                [enc setBuffer:bout offset:0 atIndex:4];
                [enc setBytes:&attnp length:sizeof(attnp) atIndex:5];
                if (use_prefill) {
                    [enc dispatchThreadgroups:MTLSizeMake(Hq, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(Hq, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                out.resize(hq.size());
                std::memcpy(out.data(), bout.contents, out.size() * 2u);
            };

            std::vector<uint16_t> unused, out_reuse_suf, out_reuse_dec, out_fresh_all, out_fresh_dec;
            run_step(q_pref, g_pref, k_pref, v_pref, prefix_len, 0u, 0u, true, unused);
            run_step(q_gen1, g_gen1, k_gen1, v_gen1, turn1_gen, prefix_len, 0u, false, unused);
            run_step(q_suf2, g_suf2, k_suf2, v_suf2, turn2_suffix, prefix_len, 0u, true, out_reuse_suf);
            run_step(q_dec, g_dec, k_dec, v_dec, 1u, turn2_total, 0u, false, out_reuse_dec);

            run_step(q_full, g_full, k_full, v_full, turn2_total, 0u, 1u, true, out_fresh_all);
            run_step(q_dec, g_dec, k_dec, v_dec, 1u, turn2_total, 1u, false, out_fresh_dec);

            for (size_t i = 0; i < out_reuse_suf.size(); ++i) {
                float got = bf16_to_f32(out_reuse_suf[i]);
                float ref = bf16_to_f32(out_fresh_all[q_pref.size() + i]);
                EXPECT_TRUE(std::fabs(got - ref) < 2e-2f);
            }
            for (size_t i = 0; i < out_reuse_dec.size(); ++i) {
                float got = bf16_to_f32(out_reuse_dec[i]);
                float ref = bf16_to_f32(out_fresh_dec[i]);
                EXPECT_TRUE(std::fabs(got - ref) < 2e-2f);
            }
        });
        run_test("nemochonk_wide_residual_parity", []() {
            auto p_emb = g_ctx.pso("nc_embed_broadcast");
            auto p_wr = g_ctx.pso("nc_wide_residual_write");
            auto p_rd = g_ctx.pso("nc_wide_residual_read_rmsnorm");
            EXPECT_TRUE(p_emb != nil && p_wr != nil && p_rd != nil);

            const uint32_t T = 2u, D = 64u, R = 3u;
            std::mt19937 rng(42u);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<int32_t> h_ids = {1, 3};
            std::vector<uint16_t> h_emb(4u * D);
            for (auto& v : h_emb) v = f32_to_bf16(dist(rng));
            std::vector<float> h_read = {-0.5f, 0.25f, 1.0f};
            std::vector<float> h_write = {-1.0f, 0.0f, 0.5f};
            std::vector<float> h_ret = {-2.0f, 0.0f, 2.0f};
            std::vector<uint16_t> h_nw(D), h_upd(T * D), h_ext(T * D);
            for (auto& v : h_nw) v = f32_to_bf16(0.5f + 0.5f * dist(rng));
            for (uint32_t i = 0; i < T * D; ++i) {
                h_upd[i] = f32_to_bf16(dist(rng));
                h_ext[i] = f32_to_bf16(dist(rng));
            }

            auto b_ids = g_ctx.buf(h_ids.size() * sizeof(int32_t), h_ids.data());
            auto b_emb = g_ctx.buf(h_emb.size() * sizeof(uint16_t), h_emb.data());
            auto b_streams = g_ctx.buf(T * R * D * sizeof(uint16_t));
            auto b_nw = g_ctx.buf(D * sizeof(uint16_t), h_nw.data());
            auto b_out = g_ctx.buf(T * D * sizeof(uint16_t));
            auto b_upd = g_ctx.buf(T * D * sizeof(uint16_t), h_upd.data());
            auto b_ext = g_ctx.buf(T * D * sizeof(uint16_t), h_ext.data());
            auto b_rl = g_ctx.buf(R * sizeof(float), h_read.data());
            auto b_wl = g_ctx.buf(R * sizeof(float), h_write.data());
            auto b_retl = g_ctx.buf(R * sizeof(float), h_ret.data());

            struct EmbP { uint32_t T; uint32_t D; uint32_t R; } ep{T, D, R};
            struct WrP { uint32_t T; uint32_t D; uint32_t R; uint32_t has_extra; float max_forget; } wp{T, D, R, 1u, 0.1f};
            struct RdP { uint32_t T; uint32_t D; uint32_t R; float eps; } rp{T, D, R, 1e-5f};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_emb];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_emb offset:0 atIndex:1];
            [enc setBuffer:b_streams offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_wr];
            [enc setBuffer:b_streams offset:0 atIndex:0];
            [enc setBuffer:b_upd offset:0 atIndex:1];
            [enc setBuffer:b_ext offset:0 atIndex:2];
            [enc setBuffer:b_wl offset:0 atIndex:3];
            [enc setBuffer:b_retl offset:0 atIndex:4];
            [enc setBytes:&wp length:sizeof(wp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_rd];
            [enc setBuffer:b_streams offset:0 atIndex:0];
            [enc setBuffer:b_rl offset:0 atIndex:1];
            [enc setBuffer:b_nw offset:0 atIndex:2];
            [enc setBuffer:b_out offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_out.contents;
            auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> st(R * D);
                for (uint32_t s = 0; s < R; ++s) {
                    float wf = 2.0f * sig(h_write[s]);
                    float rf = 1.0f - 0.1f * sig(-h_ret[s]);
                    for (uint32_t d = 0; d < D; ++d) {
                        float x0 = bf16_to_f32(h_emb[(uint32_t)h_ids[t] * D + d]);
                        float u = bf16_to_f32(h_upd[t * D + d]) + bf16_to_f32(h_ext[t * D + d]);
                        st[s * D + d] = ink::nemochonk_round_bf16_f32(rf * x0 + wf * u);
                    }
                }
                std::vector<float> mix(D, 0.0f);
                float sq = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float m = 0.0f;
                    for (uint32_t s = 0; s < R; ++s) {
                        float f = ink::nemochonk_round_bf16_f32(sig(h_read[s]));
                        m += f * st[s * D + d];
                    }
                    mix[d] = ink::nemochonk_round_bf16_f32(m);
                    sq += mix[d] * mix[d];
                }
                float inv_rms = 1.0f / std::sqrt(sq / (float)D + 1e-5f);
                for (uint32_t d = 0; d < D; ++d) {
                    float ref = mix[d] * inv_rms * bf16_to_f32(h_nw[d]);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(got[t * D + d]) - ref) < 2e-2f);
                }
            }
        });
        run_test("nemochonk_wide_residual_read_raw_parity", []() {
            auto p_rd_raw = g_ctx.pso("nc_wide_residual_read");
            EXPECT_TRUE(p_rd_raw != nil);

            const uint32_t T = 2u, D = 64u, R = 3u;
            std::mt19937 rng(123u);
            std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
            std::vector<uint16_t> h_streams(T * R * D);
            for (auto& v : h_streams) v = f32_to_bf16(dist(rng));
            std::vector<float> h_read = {-0.5f, 0.25f, 1.0f};

            auto b_streams = g_ctx.buf(h_streams.size() * sizeof(uint16_t), h_streams.data());
            auto b_rl = g_ctx.buf(h_read.size() * sizeof(float), h_read.data());
            auto b_out = g_ctx.buf(T * D * sizeof(uint16_t));

            struct RdP { uint32_t T; uint32_t D; uint32_t R; float eps; } rp{T, D, R, 0.0f};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rd_raw];
            [enc setBuffer:b_streams offset:0 atIndex:0];
            [enc setBuffer:b_rl offset:0 atIndex:1];
            [enc setBuffer:b_out offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_out.contents;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<float> st(R * D);
                for (uint32_t i = 0; i < R * D; ++i) st[i] = bf16_to_f32(h_streams[t * R * D + i]);
                std::vector<float> ref(D, 0.0f);
                ink::nemochonk_wide_residual_read_ref(st.data(), (int)D, (int)R, h_read.data(), ref.data());
                for (uint32_t d = 0; d < D; ++d) {
                    EXPECT_TRUE(std::fabs(bf16_to_f32(got[t * D + d]) - ref[d]) < 2e-2f);
                }
            }
        });
        run_test("nemochonk_gdp_kernels_parity", []() {
            auto p_conv = g_ctx.pso("nc_gdp_conv1d_silu");
            auto p_rec = g_ctx.pso("nc_gdp_recurrence");
            auto p_gn = g_ctx.pso("nc_gdp_gated_rmsnorm");
            EXPECT_TRUE(p_conv != nil && p_rec != nil && p_gn != nil);

            const uint32_t T = 3u, H = 2u, dk = 128u, dv = 64u, Nh = 3u, Kconv = 4u;
            std::mt19937 rng(123u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

            std::vector<uint16_t> h_q(T * H * dk), h_k(T * H * Nh * dk), h_v(T * H * Nh * dv);
            std::vector<uint16_t> h_dec(T * H), h_beta(T * H * Nh), h_gate(T * H * dv), h_onorm(H * dv);
            std::vector<uint16_t> h_wc(H * dk * Kconv);
            std::vector<float> h_A(H), h_dt(H);
            for (auto& x : h_q) x = f32_to_bf16(dist(rng));
            for (auto& x : h_k) x = f32_to_bf16(dist(rng));
            for (auto& x : h_v) x = f32_to_bf16(dist(rng));
            for (auto& x : h_dec) x = f32_to_bf16(dist(rng));
            for (auto& x : h_beta) x = f32_to_bf16(dist(rng));
            for (auto& x : h_gate) x = f32_to_bf16(dist(rng));
            for (auto& x : h_onorm) x = f32_to_bf16(0.5f + dist(rng));
            for (auto& x : h_wc) x = f32_to_bf16(dist(rng));
            for (auto& x : h_A) x = dist(rng);
            for (auto& x : h_dt) x = dist(rng);

            auto b_q = g_ctx.buf(h_q.size() * 2, h_q.data());
            auto b_qc = g_ctx.buf(h_q.size() * 2);
            auto b_wc = g_ctx.buf(h_wc.size() * 2, h_wc.data());
            auto b_cst = g_ctx.buf(H * dk * (Kconv - 1) * 2);
            auto b_cck = g_ctx.buf(T * H * dk * (Kconv - 1) * 2);
            memset(b_cst.contents, 0, H * dk * (Kconv - 1) * 2);
            auto b_k = g_ctx.buf(h_k.size() * 2, h_k.data());
            auto b_v = g_ctx.buf(h_v.size() * 2, h_v.data());
            auto b_dec = g_ctx.buf(h_dec.size() * 2, h_dec.data());
            auto b_beta = g_ctx.buf(h_beta.size() * 2, h_beta.data());
            auto b_A = g_ctx.buf(H * 4, h_A.data());
            auto b_dt = g_ctx.buf(H * 4, h_dt.data());
            auto b_ssm = g_ctx.buf(H * dv * dk * 4);
            auto b_sck = g_ctx.buf(T * H * dv * dk * 4);
            memset(b_ssm.contents, 0, H * dv * dk * 4);
            auto b_y = g_ctx.buf(T * H * dv * 2);
            auto b_gate = g_ctx.buf(h_gate.size() * 2, h_gate.data());
            auto b_onorm = g_ctx.buf(h_onorm.size() * 2, h_onorm.data());
            auto b_yn = g_ctx.buf(T * H * dv * 2);
            auto b_dummy_slots = g_ctx.buf(4);

            struct ConvP { uint32_t T; uint32_t C; uint32_t K; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; } cp{T, H * dk, Kconv, 1u, 0u, 0u};
            struct RecP { uint32_t T; uint32_t n_heads; uint32_t d_k; uint32_t d_v; uint32_t num_h; uint32_t has_lb; float lb; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; } rp{T, H, dk, dv, Nh, 0u, 0.0f, 1u, 0u, 0u};
            struct GnP { uint32_t T; uint32_t n_heads; uint32_t d_v; float eps; } gp{T, H, dv, 1e-5f};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_wc offset:0 atIndex:1];
            [enc setBuffer:b_cst offset:0 atIndex:2];
            [enc setBuffer:b_qc offset:0 atIndex:3];
            [enc setBuffer:b_cck offset:0 atIndex:4];
            [enc setBuffer:b_dummy_slots offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((H * dk + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_rec];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_k offset:0 atIndex:1];
            [enc setBuffer:b_v offset:0 atIndex:2];
            [enc setBuffer:b_dec offset:0 atIndex:3];
            [enc setBuffer:b_beta offset:0 atIndex:4];
            [enc setBuffer:b_A offset:0 atIndex:5];
            [enc setBuffer:b_dt offset:0 atIndex:6];
            [enc setBuffer:b_ssm offset:0 atIndex:7];
            [enc setBuffer:b_y offset:0 atIndex:8];
            [enc setBuffer:b_sck offset:0 atIndex:9];
            [enc setBuffer:b_dummy_slots offset:0 atIndex:10];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_gn];
            [enc setBuffer:b_y offset:0 atIndex:0];
            [enc setBuffer:b_gate offset:0 atIndex:1];
            [enc setBuffer:b_onorm offset:0 atIndex:2];
            [enc setBuffer:b_yn offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got = (const uint16_t*)b_yn.contents;
            std::vector<float> S(H * dv * dk, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    float dec = bf16_to_f32(h_dec[t * H + h]);
                    float xsp = dec + h_dt[h];
                    float sp = xsp > 20.0f ? xsp : std::log1p(std::exp(xsp));
                    float dm = std::exp(-std::exp(h_A[h]) * sp);
                    for (uint32_t i = 0; i < dv * dk; ++i) S[h * dv * dk + i] *= dm;
                    for (uint32_t j = 0; j < Nh; ++j) {
                        float b = 1.0f / (1.0f + std::exp(-bf16_to_f32(h_beta[(t * H + h) * Nh + j])));
                        std::vector<float> kh(dk);
                        float kn = 0.0f;
                        for (uint32_t c = 0; c < dk; ++c) {
                            kh[c] = bf16_to_f32(h_k[((t * H + h) * Nh + j) * dk + c]);
                            kn += kh[c] * kh[c];
                        }
                        kn = std::sqrt(kn) + 1e-6f;
                        for (uint32_t c = 0; c < dk; ++c) kh[c] /= kn;
                        for (uint32_t r = 0; r < dv; ++r) {
                            float pred = 0.0f;
                            for (uint32_t c = 0; c < dk; ++c) pred += S[(h * dv + r) * dk + c] * kh[c];
                            float err = b * (bf16_to_f32(h_v[((t * H + h) * Nh + j) * dv + r]) - pred);
                            for (uint32_t c = 0; c < dk; ++c) S[(h * dv + r) * dk + c] += err * kh[c];
                        }
                    }
                    std::vector<float> qh(dk);
                    float qn = 0.0f;
                    for (uint32_t c = 0; c < dk; ++c) {
                        qh[c] = bf16_to_f32(h_q[(t * H + h) * dk + c]);
                        qn += qh[c] * qh[c];
                    }
                    qn = std::sqrt(qn) + 1e-6f;
                    for (uint32_t c = 0; c < dk; ++c) qh[c] /= qn;
                    std::vector<float> z(dv);
                    float sq = 0.0f;
                    for (uint32_t r = 0; r < dv; ++r) {
                        float dot = 0.0f;
                        for (uint32_t c = 0; c < dk; ++c) dot += S[(h * dv + r) * dk + c] * qh[c];
                        float yv = ink::nemochonk_round_bf16_f32(dot / std::sqrt((float)dk));
                        float gv = bf16_to_f32(h_gate[(t * H + h) * dv + r]);
                        z[r] = yv * (gv / (1.0f + std::exp(-gv)));
                        sq += z[r] * z[r];
                    }
                    float inv_rms = 1.0f / std::sqrt(sq / (float)dv + 1e-5f);
                    for (uint32_t r = 0; r < dv; ++r) {
                        float ref = z[r] * inv_rms * bf16_to_f32(h_onorm[h * dv + r]);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got[(t * H + h) * dv + r]) - ref) < 2e-2f);
                    }
                }
            }
        });
        run_test("nemochonk_mxfp4_moe_and_router_parity", []() {
            auto p_rt = g_ctx.pso("nc_moe_router_topk");
            auto p_w1 = g_ctx.pso("nc_mxfp4_expert_w1_clamped_relu2");
            auto p_w2 = g_ctx.pso("nc_mxfp4_expert_w2_accum");
            EXPECT_TRUE(p_rt != nil && p_w1 != nil && p_w2 != nil);

            const uint32_t T = 2u, E = 8u, K = 2u, D_lat = 64u, I = 64u;
            std::mt19937 rng(7u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::uniform_int_distribution<int> byte_dist(0, 255);

            std::vector<float> h_logits(T * E), h_bias(E);
            for (auto& x : h_logits) x = dist(rng);
            for (auto& x : h_bias) x = dist(rng) * 0.2f;
            std::vector<uint16_t> h_lat(T * D_lat);
            for (auto& x : h_lat) x = f32_to_bf16(dist(rng));
            std::vector<uint8_t> h_w1(E * I * (D_lat / 2)), h_w1s(E * I * (D_lat / 32), 126u);
            std::vector<uint8_t> h_w2(E * D_lat * (I / 2)), h_w2s(E * D_lat * (I / 32), 125u);
            for (auto& b : h_w1) b = (uint8_t)byte_dist(rng);
            for (auto& b : h_w2) b = (uint8_t)byte_dist(rng);

            auto b_logits = g_ctx.buf(h_logits.size() * 4, h_logits.data());
            auto b_bias = g_ctx.buf(h_bias.size() * 4, h_bias.data());
            auto b_ids = g_ctx.buf(T * K * 4);
            auto b_wts = g_ctx.buf(T * K * 4);
            auto b_lat = g_ctx.buf(h_lat.size() * 2, h_lat.data());
            auto b_inter = g_ctx.buf(T * K * I * 2);
            auto b_ylat = g_ctx.buf(T * D_lat * 2);
            auto b_w1 = g_ctx.buf(h_w1.size(), h_w1.data());
            auto b_w1s = g_ctx.buf(h_w1s.size(), h_w1s.data());
            auto b_w2 = g_ctx.buf(h_w2.size(), h_w2.data());
            auto b_w2s = g_ctx.buf(h_w2s.size(), h_w2s.data());

            struct RtP { uint32_t T; uint32_t E; uint32_t K; float routed_scale; uint32_t has_bias; uint32_t bias_on_logits; } rtp{T, E, K, 3.16f, 1u, 0u};
            struct W1P { uint32_t T; uint32_t K; uint32_t I; uint32_t D_lat; float clamp_scale; } w1p{T, K, I, D_lat, 16.0f};
            struct W2P { uint32_t T; uint32_t K; uint32_t D_lat; uint32_t I; } w2p{T, K, D_lat, I};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rt];
            [enc setBuffer:b_logits offset:0 atIndex:0];
            [enc setBuffer:b_bias offset:0 atIndex:1];
            [enc setBuffer:b_ids offset:0 atIndex:2];
            [enc setBuffer:b_wts offset:0 atIndex:3];
            [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_w1];
            [enc setBuffer:b_lat offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_w1 offset:0 atIndex:2];
            [enc setBuffer:b_w1s offset:0 atIndex:3];
            [enc setBuffer:b_inter offset:0 atIndex:4];
            [enc setBytes:&w1p length:sizeof(w1p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, K, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2];
            [enc setBuffer:b_inter offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wts offset:0 atIndex:2];
            [enc setBuffer:b_w2 offset:0 atIndex:3];
            [enc setBuffer:b_w2s offset:0 atIndex:4];
            [enc setBuffer:b_ylat offset:0 atIndex:5];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got_y = (const uint16_t*)b_ylat.contents;
            for (uint32_t t = 0; t < T; ++t) {
                int32_t rids[2]; float rwts[2];
                ink::nemochonk_route_topk_ref(&h_logits[t * E], h_bias.data(), (int)E, (int)K, 3.16f, ink::NemoChonkRouterBiasSpace::Score, rids, rwts);
                std::vector<float> yref(D_lat, 0.0f);
                for (uint32_t ki = 0; ki < K; ++ki) {
                    int e = rids[ki];
                    std::vector<float> inter(I, 0.0f);
                    for (uint32_t r = 0; r < I; ++r) {
                        float acc = 0.0f;
                        for (uint32_t blk = 0; blk < D_lat / 32; ++blk) {
                            float sc = ink::nemochonk_e8m0_to_f32(h_w1s[(e * I + r) * (D_lat / 32) + blk]);
                            float bacc = 0.0f;
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint8_t byte = h_w1[(e * I + r) * (D_lat / 2) + blk * 16 + j];
                                bacc += bf16_to_f32(h_lat[t * D_lat + blk * 32 + 2 * j]) * ink::nemochonk_mxfp4_e2m1(byte & 0xFu);
                                bacc += bf16_to_f32(h_lat[t * D_lat + blk * 32 + 2 * j + 1]) * ink::nemochonk_mxfp4_e2m1(byte >> 4);
                            }
                            acc += bacc * sc;
                        }
                        inter[r] = ink::nemochonk_round_bf16_f32(ink::nemochonk_clamped_relu2(acc, 16.0f));
                    }
                    for (uint32_t r = 0; r < D_lat; ++r) {
                        float acc = 0.0f;
                        for (uint32_t blk = 0; blk < I / 32; ++blk) {
                            float sc = ink::nemochonk_e8m0_to_f32(h_w2s[(e * D_lat + r) * (I / 32) + blk]);
                            float bacc = 0.0f;
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint8_t byte = h_w2[(e * D_lat + r) * (I / 2) + blk * 16 + j];
                                bacc += inter[blk * 32 + 2 * j] * ink::nemochonk_mxfp4_e2m1(byte & 0xFu);
                                bacc += inter[blk * 32 + 2 * j + 1] * ink::nemochonk_mxfp4_e2m1(byte >> 4);
                            }
                            acc += bacc * sc;
                        }
                        yref[r] += rwts[ki] * acc;
                    }
                }
                for (uint32_t r = 0; r < D_lat; ++r) {
                    float tol = 0.05f + 0.01f * std::fabs(yref[r]);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(got_y[t * D_lat + r]) - yref[r]) < tol);
                }
            }
        });
        run_test("nemochonk_dsa_indexer_and_sparse_mqa_parity", []() {
            auto p_ln = g_ctx.pso("nc_layernorm_bf16");
            auto p_iq = g_ctx.pso("nc_indexer_q_quant_scale");
            auto p_ik = g_ctx.pso("nc_indexer_k_norm_cache_write");
            auto p_sc = g_ctx.pso("nc_indexer_score");
            auto p_tk = g_ctx.pso("nc_indexer_select_topk");
            auto p_kv = g_ctx.pso("nc_kv_fp8_cache_write");
            auto p_at = g_ctx.pso("nc_sparse_mqa_attn");
            EXPECT_TRUE(p_ln != nil && p_iq != nil && p_ik != nil && p_sc != nil && p_tk != nil && p_kv != nil && p_at != nil);

            const uint32_t T = 4u, n_heads = 4u, head_dim = 256u, idx_heads = 4u, idx_dim = 128u, topk = 8u, max_seq = 16u;
            std::mt19937 rng(99u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<uint16_t> h_q(T * n_heads * head_dim), h_k(T * head_dim), h_v(T * head_dim);
            std::vector<uint16_t> h_iq(T * idx_heads * idx_dim), h_ik(T * idx_dim), h_iw(T * idx_heads);
            std::vector<uint16_t> h_knw(idx_dim, f32_to_bf16(1.0f)), h_knb(idx_dim, f32_to_bf16(0.0f));
            for (auto& x : h_q) x = f32_to_bf16(dist(rng));
            for (auto& x : h_k) x = f32_to_bf16(dist(rng));
            for (auto& x : h_v) x = f32_to_bf16(dist(rng));
            for (auto& x : h_iq) x = f32_to_bf16(dist(rng));
            for (auto& x : h_ik) x = f32_to_bf16(dist(rng));
            for (auto& x : h_iw) x = f32_to_bf16(0.5f + dist(rng));

            auto b_q = g_ctx.buf(h_q.size() * 2, h_q.data());
            auto b_k = g_ctx.buf(h_k.size() * 2, h_k.data());
            auto b_v = g_ctx.buf(h_v.size() * 2, h_v.data());
            auto b_out = g_ctx.buf(h_q.size() * 2);
            auto b_iq = g_ctx.buf(h_iq.size() * 2, h_iq.data());
            auto b_ik = g_ctx.buf(h_ik.size() * 2, h_ik.data());
            auto b_iw = g_ctx.buf(h_iw.size() * 2, h_iw.data());
            auto b_knw = g_ctx.buf(idx_dim * 2, h_knw.data());
            auto b_knb = g_ctx.buf(idx_dim * 2, h_knb.data());
            auto b_iq_fp8 = g_ctx.buf(T * idx_heads * idx_dim);
            auto b_ik_cache = g_ctx.buf(max_seq * 132u);
            auto b_kv_cache = g_ctx.buf(max_seq * 528u);
            auto b_iw_sc = g_ctx.buf(T * idx_heads * 4);
            auto b_scores = g_ctx.buf(T * max_seq * 4);
            auto b_topk = g_ctx.buf(T * topk * 4);
            auto b_dummy = g_ctx.buf(16);

            float w_sc = 1.0f / std::sqrt((float)idx_dim * (float)idx_heads);
            struct IqP { uint32_t T; uint32_t n_heads; uint32_t head_dim; float w_scale; float amax_floor; } iqp{T, idx_heads, idx_dim, w_sc, 1e-10f};
            struct IkP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t head_dim; uint32_t slot_stride; float eps; float amax_floor; } ikp{T, 0u, 0u, 0u, idx_dim, 0u, 1e-6f, 1e-10f};
            struct TkP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t topk; uint32_t max_seq; } tkp{T, 0u, 0u, 0u, topk, max_seq};
            struct KvP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t head_dim; uint32_t slot_stride; float amax_floor; } kvp{T, 0u, 0u, 0u, head_dim, 0u, 0.0f};
            struct AtP { uint32_t T; uint32_t n_heads; uint32_t head_dim; uint32_t topk; uint32_t is_batch; uint32_t slot_stride; float scale; } atp{T, n_heads, head_dim, topk, 0u, 0u, 1.0f / 16.0f};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_iq];
            [enc setBuffer:b_iq offset:0 atIndex:0];
            [enc setBuffer:b_iw offset:0 atIndex:1];
            [enc setBuffer:b_iq_fp8 offset:0 atIndex:2];
            [enc setBuffer:b_iw_sc offset:0 atIndex:3];
            [enc setBytes:&iqp length:sizeof(iqp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_ik];
            [enc setBuffer:b_ik offset:0 atIndex:0];
            [enc setBuffer:b_knw offset:0 atIndex:1];
            [enc setBuffer:b_knb offset:0 atIndex:2];
            [enc setBuffer:b_ik_cache offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4];
            [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&ikp length:sizeof(ikp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_tk];
            [enc setBuffer:b_scores offset:0 atIndex:0];
            [enc setBuffer:b_topk offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_kv];
            [enc setBuffer:b_k offset:0 atIndex:0];
            [enc setBuffer:b_v offset:0 atIndex:1];
            [enc setBuffer:b_kv_cache offset:0 atIndex:2];
            [enc setBuffer:b_dummy offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_at];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_kv_cache offset:0 atIndex:1];
            [enc setBuffer:b_topk offset:0 atIndex:2];
            [enc setBuffer:b_out offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4];
            [enc setBytes:&atp length:sizeof(atp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got_out = (const uint16_t*)b_out.contents;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < n_heads; ++h) {
                    std::vector<float> logits(t + 1);
                    float m = -1e30f;
                    for (uint32_t j = 0; j <= t; ++j) {
                        float dot = 0.0f;
                        for (uint32_t c = 0; c < head_dim; ++c) {
                            dot += bf16_to_f32(h_q[(t * n_heads + h) * head_dim + c]) * bf16_to_f32(h_k[j * head_dim + c]);
                        }
                        logits[j] = dot / 16.0f;
                        if (logits[j] > m) m = logits[j];
                    }
                    float l = 0.0f;
                    for (uint32_t j = 0; j <= t; ++j) {
                        logits[j] = std::exp(logits[j] - m);
                        l += logits[j];
                    }
                    for (uint32_t c = 0; c < head_dim; ++c) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j <= t; ++j) acc += (logits[j] / l) * bf16_to_f32(h_v[j * head_dim + c]);
                        EXPECT_TRUE(std::fabs(bf16_to_f32(got_out[(t * n_heads + h) * head_dim + c]) - acc) < 4e-2f);
                    }
                }
            }
        });
        run_test("nemochonk_linear_bf16_and_mxfp8_parity", []() {
            auto p_bf16_t1 = g_ctx.pso("nc_bf16_gemv_t1");
            auto p_bf16_st = g_ctx.pso("nc_bf16_linear_small_t");
            auto p_bf16_mm = g_ctx.pso("nc_bf16_gemm_mpp64");
            auto p_fp8_st = g_ctx.pso("nc_mxfp8_linear_small_t");
            auto p_fp8_mm = g_ctx.pso("nc_mxfp8_gemm_mpp64");
            EXPECT_TRUE(p_bf16_t1 != nil && p_bf16_st != nil && p_bf16_mm != nil && p_fp8_st != nil && p_fp8_mm != nil);

            const uint32_t T = 64u, N = 128u, K = 128u;
            std::mt19937 rng(314u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<uint16_t> h_x(T * K), h_w(N * K);
            for (auto& x : h_x) x = f32_to_bf16(dist(rng));
            for (auto& w : h_w) w = f32_to_bf16(dist(rng));
            std::vector<uint8_t> h_w_fp8(N * K), h_w_su8(N * (K / 32u));
            ink::nemochonk_quantize_bf16_to_mxfp8_block32(h_w.data(), h_w_fp8.data(), h_w_su8.data(), (int)N, (int)K);

            auto b_x = g_ctx.buf(h_x.size() * 2, h_x.data());
            auto b_w = g_ctx.buf(h_w.size() * 2, h_w.data());
            auto b_wfp8 = g_ctx.buf(h_w_fp8.size(), h_w_fp8.data());
            auto b_wsu8 = g_ctx.buf(h_w_su8.size(), h_w_su8.data());
            auto b_dummy_sf32 = g_ctx.buf(4);
            auto b_y1 = g_ctx.buf(N * 2);
            auto b_y4 = g_ctx.buf(4u * N * 2);
            auto b_y64 = g_ctx.buf(T * N * 2);
            auto b_yfp8_4 = g_ctx.buf(4u * N * 4);
            auto b_yfp8_64 = g_ctx.buf(T * N * 2);
            auto b_dummy_y = g_ctx.buf(4);

            struct LinP { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; uint32_t use_f32_scale; float clamp_relu2_scale; };
            LinP lp1{1u, N, K, 0u, 0u, 0.0f};
            LinP lp4{4u, N, K, 0u, 0u, 0.0f};
            LinP lp64{T, N, K, 0u, 0u, 0.0f};
            LinP lp4f{4u, N, K, 1u, 0u, 0.0f};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_bf16_t1];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_w offset:0 atIndex:1];
            [enc setBuffer:b_y1 offset:0 atIndex:2];
            [enc setBuffer:b_dummy_y offset:0 atIndex:3];
            [enc setBytes:&lp1 length:sizeof(lp1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_bf16_st];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_w offset:0 atIndex:1];
            [enc setBuffer:b_y4 offset:0 atIndex:2];
            [enc setBuffer:b_dummy_y offset:0 atIndex:3];
            [enc setBytes:&lp4 length:sizeof(lp4) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_bf16_mm];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_w offset:0 atIndex:1];
            [enc setBuffer:b_y64 offset:0 atIndex:2];
            [enc setBuffer:b_dummy_y offset:0 atIndex:3];
            [enc setBytes:&lp64 length:sizeof(lp64) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fp8_st];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_wfp8 offset:0 atIndex:1];
            [enc setBuffer:b_dummy_sf32 offset:0 atIndex:2];
            [enc setBuffer:b_wsu8 offset:0 atIndex:3];
            [enc setBuffer:b_dummy_y offset:0 atIndex:4];
            [enc setBuffer:b_yfp8_4 offset:0 atIndex:5];
            [enc setBytes:&lp4f length:sizeof(lp4f) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_fp8_mm];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_wfp8 offset:0 atIndex:1];
            [enc setBuffer:b_dummy_sf32 offset:0 atIndex:2];
            [enc setBuffer:b_wsu8 offset:0 atIndex:3];
            [enc setBuffer:b_yfp8_64 offset:0 atIndex:4];
            [enc setBuffer:b_dummy_y offset:0 atIndex:5];
            [enc setBytes:&lp64 length:sizeof(lp64) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* g1 = (const uint16_t*)b_y1.contents;
            const uint16_t* g4 = (const uint16_t*)b_y4.contents;
            const uint16_t* g64 = (const uint16_t*)b_y64.contents;
            const float* gf4 = (const float*)b_yfp8_4.contents;
            const uint16_t* gf64 = (const uint16_t*)b_yfp8_64.contents;

            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref_bf = 0.0f;
                    float ref_fp8 = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        float xv = bf16_to_f32(h_x[t * K + k]);
                        ref_bf += xv * bf16_to_f32(h_w[n * K + k]);
                        float sc = ink::nemochonk_e8m0_to_f32(h_w_su8[n * (K / 32u) + (k / 32u)]);
                        ref_fp8 += xv * ink::nemochonk_fp8_e4m3_to_f32(h_w_fp8[n * K + k]) * sc;
                    }
                    if (t == 0) EXPECT_TRUE(std::fabs(bf16_to_f32(g1[n]) - ref_bf) < 2e-2f);
                    if (t < 4u) {
                        EXPECT_TRUE(std::fabs(bf16_to_f32(g4[t * N + n]) - ref_bf) < 2e-2f);
                        EXPECT_TRUE(std::fabs(gf4[t * N + n] - ref_fp8) < 2e-2f);
                    }
                    EXPECT_TRUE(std::fabs(bf16_to_f32(g64[t * N + n]) - ref_bf) < 3e-2f);
                    EXPECT_TRUE(std::fabs(bf16_to_f32(gf64[t * N + n]) - ref_fp8) < 3e-2f);
                }
            }
        });
        run_test("nemochonk_mtp_helpers_and_argmax_parity", []() {
            auto p_er = g_ctx.pso("nc_embed_rows");
            auto p_rms = g_ctx.pso("nc_rmsnorm_bf16");
            auto p_cat = g_ctx.pso("nc_concat_2d_bf16");
            auto p_add = g_ctx.pso("nc_residual_add_bf16");
            auto p_cr = g_ctx.pso("nc_clamped_relu2_bf16");
            auto p_am = g_ctx.pso("nc_argmax_f32_batch");
            EXPECT_TRUE(p_er != nil && p_rms != nil && p_cat != nil && p_add != nil && p_cr != nil && p_am != nil);

            const uint32_t T = 3u, V = 1024u;
            std::vector<float> logits(T * V, -1.0f);
            logits[0 * V + 42u] = 9.5f;
            logits[1 * V + 777u] = 12.25f;
            logits[2 * V + 0u] = 3.0f;
            auto b_l = g_ctx.buf(logits.size() * 4, logits.data());
            auto b_out = g_ctx.buf(T * 4);
            struct AmP { uint32_t T; uint32_t V; } amp{T, V};
            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_am];
            [enc setBuffer:b_l offset:0 atIndex:0];
            [enc setBuffer:b_out offset:0 atIndex:1];
            [enc setBytes:&amp length:sizeof(amp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            const int32_t* ids = (const int32_t*)b_out.contents;
            EXPECT_TRUE(ids[0] == 42 && ids[1] == 777 && ids[2] == 0);
        });
        run_test("nemochonk_grouped_moe_prefill_and_mxfp8_t1_parity", []() {
            auto p_sort = g_ctx.pso("nc_moe_group_sort");
            auto p_w1g = g_ctx.pso("nc_mxfp4_expert_w1_grouped");
            auto p_w2g = g_ctx.pso("nc_mxfp4_expert_w2_grouped");
            auto p_red = g_ctx.pso("nc_moe_reduce_pairs");
            auto p_w1 = g_ctx.pso("nc_mxfp4_expert_w1_clamped_relu2");
            auto p_w2 = g_ctx.pso("nc_mxfp4_expert_w2_accum");
            auto p_fp8_t1 = g_ctx.pso("nc_mxfp8_gemv_t1");
            EXPECT_TRUE(p_sort != nil && p_w1g != nil && p_w2g != nil && p_red != nil && p_w1 != nil && p_w2 != nil && p_fp8_t1 != nil);

            const uint32_t T = 36u, E = 16u, K = 4u, D_lat = 128u, I = 128u;
            std::mt19937 rng(777u);
            std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
            std::uniform_int_distribution<int> byte_dist(0, 255);
            std::uniform_int_distribution<int> exp_dist(0, (int)E - 1);

            std::vector<uint16_t> h_lat(T * D_lat);
            for (auto& x : h_lat) x = f32_to_bf16(dist(rng));
            std::vector<int32_t> h_ids(T * K);
            std::vector<float> h_wts(T * K);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    h_ids[t * K + k] = (exp_dist(rng) + (int)k) % (int)E;
                    h_wts[t * K + k] = 0.25f * (float)(k + 1u);
                }
            }
            std::vector<uint8_t> h_w1(E * I * (D_lat / 2)), h_w1s(E * I * (D_lat / 32), 126u);
            std::vector<uint8_t> h_w2(E * D_lat * (I / 2)), h_w2s(E * D_lat * (I / 32), 125u);
            for (auto& b : h_w1) b = (uint8_t)byte_dist(rng);
            for (auto& b : h_w2) b = (uint8_t)byte_dist(rng);

            auto b_lat = g_ctx.buf(h_lat.size() * 2, h_lat.data());
            auto b_ids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
            auto b_wts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
            auto b_w1 = g_ctx.buf(h_w1.size(), h_w1.data());
            auto b_w1s = g_ctx.buf(h_w1s.size(), h_w1s.data());
            auto b_w2 = g_ctx.buf(h_w2.size(), h_w2.data());
            auto b_w2s = g_ctx.buf(h_w2s.size(), h_w2s.data());
            auto b_inter_ref = g_ctx.buf(T * K * I * 2);
            auto b_y_ref = g_ctx.buf(T * D_lat * 2);
            auto b_inter_grp = g_ctx.buf(T * K * I * 2);
            auto b_pair_out = g_ctx.buf(T * K * D_lat * 4);
            auto b_y_grp = g_ctx.buf(T * D_lat * 2);
            auto b_offs = g_ctx.buf((E + 1u) * 4);
            auto b_sorted = g_ctx.buf(T * K * 4);
            auto b_act = g_ctx.buf(E * 4);
            auto b_act_n = g_ctx.buf(16);

            struct W1P { uint32_t T; uint32_t K; uint32_t I; uint32_t D_lat; float clamp_scale; } w1p{T, K, I, D_lat, 16.0f};
            struct W2P { uint32_t T; uint32_t K; uint32_t D_lat; uint32_t I; } w2p{T, K, D_lat, I};
            struct SortP { uint32_t T; uint32_t K; uint32_t E; } sp{T, K, E};
            struct GW1P { uint32_t T; uint32_t K; uint32_t E; uint32_t I; uint32_t D_lat; float clamp_scale; } gw1p{T, K, E, I, D_lat, 16.0f};
            struct GW2P { uint32_t T; uint32_t K; uint32_t E; uint32_t D_lat; uint32_t I; } gw2p{T, K, E, D_lat, I};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_w1];
            [enc setBuffer:b_lat offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_w1 offset:0 atIndex:2];
            [enc setBuffer:b_w1s offset:0 atIndex:3];
            [enc setBuffer:b_inter_ref offset:0 atIndex:4];
            [enc setBytes:&w1p length:sizeof(w1p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, K, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2];
            [enc setBuffer:b_inter_ref offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wts offset:0 atIndex:2];
            [enc setBuffer:b_w2 offset:0 atIndex:3];
            [enc setBuffer:b_w2s offset:0 atIndex:4];
            [enc setBuffer:b_y_ref offset:0 atIndex:5];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_sort];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_offs offset:0 atIndex:1];
            [enc setBuffer:b_sorted offset:0 atIndex:2];
            [enc setBuffer:b_act offset:0 atIndex:3];
            [enc setBuffer:b_act_n offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_w1g];
            [enc setBuffer:b_lat offset:0 atIndex:0];
            [enc setBuffer:b_offs offset:0 atIndex:1];
            [enc setBuffer:b_sorted offset:0 atIndex:2];
            [enc setBuffer:b_act offset:0 atIndex:3];
            [enc setBuffer:b_act_n offset:0 atIndex:4];
            [enc setBuffer:b_w1 offset:0 atIndex:5];
            [enc setBuffer:b_w1s offset:0 atIndex:6];
            [enc setBuffer:b_inter_grp offset:0 atIndex:7];
            [enc setBytes:&gw1p length:sizeof(gw1p) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_w2g];
            [enc setBuffer:b_inter_grp offset:0 atIndex:0];
            [enc setBuffer:b_offs offset:0 atIndex:1];
            [enc setBuffer:b_sorted offset:0 atIndex:2];
            [enc setBuffer:b_act offset:0 atIndex:3];
            [enc setBuffer:b_act_n offset:0 atIndex:4];
            [enc setBuffer:b_wts offset:0 atIndex:5];
            [enc setBuffer:b_w2 offset:0 atIndex:6];
            [enc setBuffer:b_w2s offset:0 atIndex:7];
            [enc setBuffer:b_pair_out offset:0 atIndex:8];
            [enc setBytes:&gw2p length:sizeof(gw2p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_red];
            [enc setBuffer:b_pair_out offset:0 atIndex:0];
            [enc setBuffer:b_y_grp offset:0 atIndex:1];
            [enc setBytes:&w2p length:sizeof(w2p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* yr = (const uint16_t*)b_y_ref.contents;
            const uint16_t* yg = (const uint16_t*)b_y_grp.contents;
            for (uint32_t i = 0; i < T * D_lat; ++i) {
                float a = bf16_to_f32(yr[i]);
                float b = bf16_to_f32(yg[i]);
                EXPECT_TRUE(std::fabs(a - b) < 0.08f + 0.02f * std::fabs(a));
            }

            const uint32_t N = 256u, K2 = 128u;
            std::vector<uint16_t> h_x(K2), h_w(N * K2);
            for (auto& x : h_x) x = f32_to_bf16(dist(rng));
            for (auto& w : h_w) w = f32_to_bf16(dist(rng));
            std::vector<uint8_t> h_wfp8(N * K2), h_wsu8(N * (K2 / 32u));
            ink::nemochonk_quantize_bf16_to_mxfp8_block32(h_w.data(), h_wfp8.data(), h_wsu8.data(), (int)N, (int)K2);
            auto bx = g_ctx.buf(h_x.size() * 2, h_x.data());
            auto bw = g_ctx.buf(h_wfp8.size(), h_wfp8.data());
            auto bs = g_ctx.buf(h_wsu8.size(), h_wsu8.data());
            auto bd = g_ctx.buf(16);
            auto by = g_ctx.buf(N * 4);
            struct LinP { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; uint32_t use_f32_scale; float clamp_relu2_scale; } lp{1u, N, K2, 1u, 0u, 0.0f};
            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:p_fp8_t1];
            [enc2 setBuffer:bx offset:0 atIndex:0];
            [enc2 setBuffer:bw offset:0 atIndex:1];
            [enc2 setBuffer:bd offset:0 atIndex:2];
            [enc2 setBuffer:bs offset:0 atIndex:3];
            [enc2 setBuffer:bd offset:0 atIndex:4];
            [enc2 setBuffer:by offset:0 atIndex:5];
            [enc2 setBytes:&lp length:sizeof(lp) atIndex:6];
            [enc2 dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));
            const float* gy = (const float*)by.contents;
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K2; ++k) {
                    float sc = ink::nemochonk_e8m0_to_f32(h_wsu8[n * (K2 / 32u) + (k / 32u)]);
                    ref += bf16_to_f32(h_x[k]) * ink::nemochonk_fp8_e4m3_to_f32(h_wfp8[n * K2 + k]) * sc;
                }
                EXPECT_TRUE(std::fabs(gy[n] - ref) < 2e-2f);
            }
        });
        run_test("nemochonk_dsa_topk_and_batch_slots_parity", []() {
            auto p_iq = g_ctx.pso("nc_indexer_q_quant_scale");
            auto p_ik = g_ctx.pso("nc_indexer_k_norm_cache_write");
            auto p_sc = g_ctx.pso("nc_indexer_score");
            auto p_tk = g_ctx.pso("nc_indexer_select_topk");
            auto p_conv = g_ctx.pso("nc_gdp_conv1d_silu");
            auto p_rec = g_ctx.pso("nc_gdp_recurrence");
            EXPECT_TRUE(p_iq != nil && p_ik != nil && p_sc != nil && p_tk != nil && p_conv != nil && p_rec != nil);

            const uint32_t T = 12u, idx_heads = 4u, idx_dim = 128u, topk = 4u, max_seq = 16u;
            std::mt19937 rng(321u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<uint16_t> h_iq(T * idx_heads * idx_dim), h_ik(T * idx_dim), h_iw(T * idx_heads, f32_to_bf16(1.0f));
            std::vector<uint16_t> h_knw(idx_dim, f32_to_bf16(1.0f)), h_knb(idx_dim, f32_to_bf16(0.0f));
            for (auto& x : h_iq) x = f32_to_bf16(dist(rng));
            for (auto& x : h_ik) x = f32_to_bf16(dist(rng));

            auto b_iq = g_ctx.buf(h_iq.size() * 2, h_iq.data());
            auto b_ik = g_ctx.buf(h_ik.size() * 2, h_ik.data());
            auto b_iw = g_ctx.buf(h_iw.size() * 2, h_iw.data());
            auto b_knw = g_ctx.buf(idx_dim * 2, h_knw.data());
            auto b_knb = g_ctx.buf(idx_dim * 2, h_knb.data());
            auto b_iq_fp8 = g_ctx.buf(T * idx_heads * idx_dim);
            auto b_ik_cache = g_ctx.buf(max_seq * 132u);
            auto b_iw_sc = g_ctx.buf(T * idx_heads * 4);
            auto b_scores = g_ctx.buf(T * max_seq * 4);
            auto b_topk = g_ctx.buf(T * topk * 4);
            auto b_dummy = g_ctx.buf(16);

            float w_sc = 1.0f / std::sqrt((float)idx_dim * (float)idx_heads);
            struct IqP { uint32_t T; uint32_t n_heads; uint32_t head_dim; float w_scale; float amax_floor; } iqp{T, idx_heads, idx_dim, w_sc, 1e-10f};
            struct IkP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t head_dim; uint32_t slot_stride; float eps; float amax_floor; } ikp{T, 0u, 0u, 0u, idx_dim, 0u, 1e-6f, 1e-10f};
            struct ScP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t n_heads; uint32_t head_dim; uint32_t topk; uint32_t max_seq; uint32_t slot_stride; } scp{T, 0u, 0u, 0u, idx_heads, idx_dim, topk, max_seq, 0u};
            struct TkP { uint32_t T; uint32_t start_pos; uint32_t use_dpos; uint32_t is_batch; uint32_t topk; uint32_t max_seq; } tkp{T, 0u, 0u, 0u, topk, max_seq};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_iq];
            [enc setBuffer:b_iq offset:0 atIndex:0]; [enc setBuffer:b_iw offset:0 atIndex:1];
            [enc setBuffer:b_iq_fp8 offset:0 atIndex:2]; [enc setBuffer:b_iw_sc offset:0 atIndex:3];
            [enc setBytes:&iqp length:sizeof(iqp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, idx_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_ik];
            [enc setBuffer:b_ik offset:0 atIndex:0]; [enc setBuffer:b_knw offset:0 atIndex:1];
            [enc setBuffer:b_knb offset:0 atIndex:2]; [enc setBuffer:b_ik_cache offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&ikp length:sizeof(ikp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_sc];
            [enc setBuffer:b_iq_fp8 offset:0 atIndex:0]; [enc setBuffer:b_iw_sc offset:0 atIndex:1];
            [enc setBuffer:b_ik_cache offset:0 atIndex:2]; [enc setBuffer:b_scores offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4]; [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&scp length:sizeof(scp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((T + 127u) / 128u, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_tk];
            [enc setBuffer:b_scores offset:0 atIndex:0]; [enc setBuffer:b_topk offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const int32_t* got_tk = (const int32_t*)b_topk.contents;
            for (uint32_t i = 0; i < topk; ++i) {
                int32_t idx = got_tk[(T - 1u) * topk + i];
                EXPECT_TRUE(idx >= 0 && idx < (int32_t)T);
            }

            const uint32_t B = 2u, H = 2u, dk = 128u, dv = 64u, Nh = 3u, Kconv = 4u;
            const uint32_t qdim = H * dk;
            std::vector<uint16_t> hq(B * qdim), hk(B * H * Nh * dk), hv(B * H * Nh * dv), hdec(B * H), hbeta(B * H * Nh), hwc(qdim * Kconv);
            std::vector<float> hA(H, -0.5f), hdt(H, 0.1f);
            for (auto& x : hq) x = f32_to_bf16(dist(rng));
            for (auto& x : hk) x = f32_to_bf16(dist(rng));
            for (auto& x : hv) x = f32_to_bf16(dist(rng));
            for (auto& x : hdec) x = f32_to_bf16(dist(rng));
            for (auto& x : hbeta) x = f32_to_bf16(dist(rng));
            for (auto& x : hwc) x = f32_to_bf16(dist(rng));
            std::vector<int32_t> h_slots = {1, 0};

            auto bq = g_ctx.buf(hq.size() * 2, hq.data());
            auto bk = g_ctx.buf(hk.size() * 2, hk.data());
            auto bv = g_ctx.buf(hv.size() * 2, hv.data());
            auto bdec = g_ctx.buf(hdec.size() * 2, hdec.data());
            auto bbeta = g_ctx.buf(hbeta.size() * 2, hbeta.data());
            auto bwc = g_ctx.buf(hwc.size() * 2, hwc.data());
            auto bA = g_ctx.buf(H * 4, hA.data());
            auto bdt = g_ctx.buf(H * 4, hdt.data());
            auto bslots = g_ctx.buf(B * 4, h_slots.data());

            size_t c_slot_elems = qdim * (Kconv - 1u);
            size_t s_slot_elems = H * dv * dk;
            auto b_cst_b = g_ctx.buf(2 * c_slot_elems * 2);
            auto b_ssm_b = g_ctx.buf(2 * s_slot_elems * 4);
            auto b_cst_s = g_ctx.buf(2 * c_slot_elems * 2);
            auto b_ssm_s = g_ctx.buf(2 * s_slot_elems * 4);
            memset(b_cst_b.contents, 0, 2 * c_slot_elems * 2);
            memset(b_ssm_b.contents, 0, 2 * s_slot_elems * 4);
            memset(b_cst_s.contents, 0, 2 * c_slot_elems * 2);
            memset(b_ssm_s.contents, 0, 2 * s_slot_elems * 4);
            auto b_qob = g_ctx.buf(hq.size() * 2), b_qos = g_ctx.buf(hq.size() * 2);
            auto b_yb = g_ctx.buf(B * H * dv * 2), b_ys = g_ctx.buf(B * H * dv * 2);

            struct ConvP { uint32_t T; uint32_t C; uint32_t K; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; };
            struct RecP { uint32_t T; uint32_t n_heads; uint32_t d_k; uint32_t d_v; uint32_t num_h; uint32_t has_lb; float lb; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride; };
            ConvP cpb{B, qdim, Kconv, 0u, 1u, (uint32_t)c_slot_elems};
            RecP rpb{B, H, dk, dv, Nh, 0u, 0.0f, 0u, 1u, (uint32_t)s_slot_elems};
            ConvP cps{1u, qdim, Kconv, 0u, 0u, 0u};
            RecP rps{1u, H, dk, dv, Nh, 0u, 0.0f, 0u, 0u, 0u};

            id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:p_conv];
            [enc2 setBuffer:bq offset:0 atIndex:0]; [enc2 setBuffer:bwc offset:0 atIndex:1];
            [enc2 setBuffer:b_cst_b offset:0 atIndex:2]; [enc2 setBuffer:b_qob offset:0 atIndex:3];
            [enc2 setBuffer:b_dummy offset:0 atIndex:4]; [enc2 setBuffer:bslots offset:0 atIndex:5];
            [enc2 setBytes:&cpb length:sizeof(cpb) atIndex:6];
            [enc2 dispatchThreadgroups:MTLSizeMake((qdim + 255u) / 256u, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc2 setComputePipelineState:p_rec];
            [enc2 setBuffer:b_qob offset:0 atIndex:0]; [enc2 setBuffer:bk offset:0 atIndex:1];
            [enc2 setBuffer:bv offset:0 atIndex:2]; [enc2 setBuffer:bdec offset:0 atIndex:3];
            [enc2 setBuffer:bbeta offset:0 atIndex:4]; [enc2 setBuffer:bA offset:0 atIndex:5];
            [enc2 setBuffer:bdt offset:0 atIndex:6]; [enc2 setBuffer:b_ssm_b offset:0 atIndex:7];
            [enc2 setBuffer:b_yb offset:0 atIndex:8]; [enc2 setBuffer:b_dummy offset:0 atIndex:9];
            [enc2 setBuffer:bslots offset:0 atIndex:10]; [enc2 setBytes:&rpb length:sizeof(rpb) atIndex:11];
            [enc2 dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t b = 0; b < B; ++b) {
                uint32_t sl = (uint32_t)h_slots[b];
                [enc2 setComputePipelineState:p_conv];
                [enc2 setBuffer:bq offset:b * qdim * 2 atIndex:0]; [enc2 setBuffer:bwc offset:0 atIndex:1];
                [enc2 setBuffer:b_cst_s offset:sl * c_slot_elems * 2 atIndex:2]; [enc2 setBuffer:b_qos offset:b * qdim * 2 atIndex:3];
                [enc2 setBuffer:b_dummy offset:0 atIndex:4]; [enc2 setBuffer:b_dummy offset:0 atIndex:5];
                [enc2 setBytes:&cps length:sizeof(cps) atIndex:6];
                [enc2 dispatchThreadgroups:MTLSizeMake((qdim + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc2 setComputePipelineState:p_rec];
                [enc2 setBuffer:b_qos offset:b * qdim * 2 atIndex:0]; [enc2 setBuffer:bk offset:b * H * Nh * dk * 2 atIndex:1];
                [enc2 setBuffer:bv offset:b * H * Nh * dv * 2 atIndex:2]; [enc2 setBuffer:bdec offset:b * H * 2 atIndex:3];
                [enc2 setBuffer:bbeta offset:b * H * Nh * 2 atIndex:4]; [enc2 setBuffer:bA offset:0 atIndex:5];
                [enc2 setBuffer:bdt offset:0 atIndex:6]; [enc2 setBuffer:b_ssm_s offset:sl * s_slot_elems * 4 atIndex:7];
                [enc2 setBuffer:b_ys offset:b * H * dv * 2 atIndex:8]; [enc2 setBuffer:b_dummy offset:0 atIndex:9];
                [enc2 setBuffer:b_dummy offset:0 atIndex:10]; [enc2 setBytes:&rps length:sizeof(rps) atIndex:11];
                [enc2 dispatchThreadgroups:MTLSizeMake(H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb2));

            const uint16_t* yb = (const uint16_t*)b_yb.contents;
            const uint16_t* ys = (const uint16_t*)b_ys.contents;
            for (uint32_t i = 0; i < B * H * dv; ++i) EXPECT_TRUE(yb[i] == ys[i]);
        });

        run_test("nemochonk_flash_router_top10_logit_bias_parity", []() {
            auto p_rt = g_ctx.pso("nc_moe_router_topk");
            EXPECT_TRUE(p_rt != nil);
            const uint32_t T = 4u, E = 512u, K = 10u;
            const float rscale = 3.16f;
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            std::vector<float> h_logits(T * E), h_bias(E);
            for (auto& v : h_logits) v = dist(rng);
            for (auto& v : h_bias) v = 0.25f * dist(rng);

            auto b_l = g_ctx.buf(h_logits.size() * 4, h_logits.data());
            auto b_b = g_ctx.buf(h_bias.size() * 4, h_bias.data());
            auto b_ids = g_ctx.buf(T * K * 4);
            auto b_wts = g_ctx.buf(T * K * 4);
            struct RtP { uint32_t T; uint32_t E; uint32_t K; float routed_scale; uint32_t has_bias; uint32_t bias_on_logits; } rp{T, E, K, rscale, 1u, 1u};

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_rt];
            [enc setBuffer:b_l offset:0 atIndex:0]; [enc setBuffer:b_b offset:0 atIndex:1];
            [enc setBuffer:b_ids offset:0 atIndex:2]; [enc setBuffer:b_wts offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const int32_t* got_ids = (const int32_t*)b_ids.contents;
            const float* got_wts = (const float*)b_wts.contents;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<int32_t> ref_ids(K);
                std::vector<float> ref_wts(K);
                ink::nemochonk_route_topk_ref(
                    h_logits.data() + t * E, h_bias.data(), (int)E, (int)K, rscale,
                    ink::NemoChonkRouterBiasSpace::Logit, ref_ids.data(), ref_wts.data());
                for (uint32_t k = 0; k < K; ++k) {
                    EXPECT_TRUE(got_ids[t * K + k] == ref_ids[k]);
                    EXPECT_TRUE(std::fabs(got_wts[t * K + k] - ref_wts[k]) < 1e-4f);
                }
            }
        });

        run_test("nemochonk_flash_cold_moe_two_pass_prefill_parity", []() {
            auto p_sort = g_ctx.pso("nc_moe_group_sort");
            auto p_w1g = g_ctx.pso("nc_mxfp4_expert_w1_grouped");
            auto p_w2g = g_ctx.pso("nc_mxfp4_expert_w2_grouped");
            auto p_red = g_ctx.pso("nc_moe_reduce_pairs");
            EXPECT_TRUE(p_sort != nil && p_w1g != nil && p_w2g != nil && p_red != nil);

            const uint32_t T = 24u, K = 10u, E = 32u, I = 128u, D_lat = 64u;
            const uint32_t n_hot = 8u, n_dyn = 6u, vram_slots = n_hot + n_dyn;
            const size_t w1_b = (size_t)I * (size_t)(D_lat / 2u);
            const size_t w1s_b = (size_t)I * (size_t)(D_lat / 32u);
            const size_t w2_b = (size_t)D_lat * (size_t)(I / 2u);
            const size_t w2s_b = (size_t)D_lat * (size_t)(I / 32u);

            std::mt19937 rng(9911);
            std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
            std::uniform_int_distribution<int> bdist(0, 255);
            std::uniform_int_distribution<int> edist(0, (int)E - 1);

            std::vector<uint16_t> h_lat(T * D_lat);
            for (auto& v : h_lat) v = f32_to_bf16(fdist(rng));
            std::vector<uint8_t> all_w1(E * w1_b), all_w1s(E * w1s_b), all_w2(E * w2_b), all_w2s(E * w2s_b);
            for (auto& v : all_w1) v = (uint8_t)bdist(rng);
            for (auto& v : all_w2) v = (uint8_t)bdist(rng);
            for (auto& v : all_w1s) v = (uint8_t)(124 + (bdist(rng) & 3));
            for (auto& v : all_w2s) v = (uint8_t)(124 + (bdist(rng) & 3));

            std::vector<int32_t> h_ids(T * K);
            std::vector<float> h_wts(T * K);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    h_ids[t * K + k] = (edist(rng) + (int)k) % (int)E;
                    h_wts[t * K + k] = 0.2f + 0.05f * (float)k;
                }
            }

            auto b_hlat = g_ctx.buf(h_lat.size() * 2, h_lat.data());
            auto b_ids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
            auto b_wts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
            auto b_full_w1 = g_ctx.buf(all_w1.size(), all_w1.data());
            auto b_full_w1s = g_ctx.buf(all_w1s.size(), all_w1s.data());
            auto b_full_w2 = g_ctx.buf(all_w2.size(), all_w2.data());
            auto b_full_w2s = g_ctx.buf(all_w2s.size(), all_w2s.data());
            auto b_inter = g_ctx.buf(T * K * I * 2);
            auto b_pair_ref = g_ctx.buf(T * K * D_lat * 4);
            auto b_pair_cold = g_ctx.buf(T * K * D_lat * 4);
            auto b_offs = g_ctx.buf((E + 1u) * 4);
            auto b_sorted = g_ctx.buf(T * K * 4);
            auto b_act = g_ctx.buf(E * 4);
            auto b_act_cnt = g_ctx.buf(16);
            auto b_y_ref = g_ctx.buf(T * D_lat * 2);
            auto b_y_cold = g_ctx.buf(T * D_lat * 2);

            struct SortP { uint32_t T; uint32_t K; uint32_t E; };
            struct W1GP { uint32_t T; uint32_t K; uint32_t E; uint32_t I; uint32_t D_lat; float clamp_scale; };
            struct W2GP { uint32_t T; uint32_t K; uint32_t E; uint32_t D_lat; uint32_t I; };
            struct RedP { uint32_t T; uint32_t K; uint32_t D_lat; uint32_t I; };

            {
                SortP sp{T, K, E};
                W1GP w1p{T, K, E, I, D_lat, 16.0f};
                W2GP w2p{T, K, E, D_lat, I};
                RedP rp{T, K, D_lat, I};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_sort];
                [enc setBuffer:b_ids offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_w1g];
                [enc setBuffer:b_hlat offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBuffer:b_full_w1 offset:0 atIndex:5];
                [enc setBuffer:b_full_w1s offset:0 atIndex:6]; [enc setBuffer:b_inter offset:0 atIndex:7];
                [enc setBytes:&w1p length:sizeof(w1p) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_w2g];
                [enc setBuffer:b_inter offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBuffer:b_wts offset:0 atIndex:5];
                [enc setBuffer:b_full_w2 offset:0 atIndex:6]; [enc setBuffer:b_full_w2s offset:0 atIndex:7];
                [enc setBuffer:b_pair_ref offset:0 atIndex:8]; [enc setBytes:&w2p length:sizeof(w2p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_red];
                [enc setBuffer:b_pair_ref offset:0 atIndex:0]; [enc setBuffer:b_y_ref offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }

            auto b_cw1 = g_ctx.buf(vram_slots * w1_b);
            auto b_cw1s = g_ctx.buf(vram_slots * w1s_b);
            auto b_cw2 = g_ctx.buf(vram_slots * w2_b);
            auto b_cw2s = g_ctx.buf(vram_slots * w2s_b);
            auto b_slot_ids = g_ctx.buf(T * K * 4);
            std::memcpy(b_cw1.contents, all_w1.data(), n_hot * w1_b);
            std::memcpy(b_cw1s.contents, all_w1s.data(), n_hot * w1s_b);
            std::memcpy(b_cw2.contents, all_w2.data(), n_hot * w2_b);
            std::memcpy(b_cw2s.contents, all_w2s.data(), n_hot * w2s_b);
            std::memset(b_pair_cold.contents, 0, T * K * D_lat * 4);

            auto run_wave = [&](const std::vector<int32_t>& slot_map) {
                std::memcpy(b_slot_ids.contents, slot_map.data(), slot_map.size() * 4);
                SortP sp{T, K, vram_slots};
                W1GP w1p{T, K, vram_slots, I, D_lat, 16.0f};
                W2GP w2p{T, K, vram_slots, D_lat, I};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_sort];
                [enc setBuffer:b_slot_ids offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:p_w1g];
                [enc setBuffer:b_hlat offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBuffer:b_cw1 offset:0 atIndex:5];
                [enc setBuffer:b_cw1s offset:0 atIndex:6]; [enc setBuffer:b_inter offset:0 atIndex:7];
                [enc setBytes:&w1p length:sizeof(w1p) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 63u) / 64u, vram_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_w2g];
                [enc setBuffer:b_inter offset:0 atIndex:0]; [enc setBuffer:b_offs offset:0 atIndex:1];
                [enc setBuffer:b_sorted offset:0 atIndex:2]; [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_act_cnt offset:0 atIndex:4]; [enc setBuffer:b_wts offset:0 atIndex:5];
                [enc setBuffer:b_cw2 offset:0 atIndex:6]; [enc setBuffer:b_cw2s offset:0 atIndex:7];
                [enc setBuffer:b_pair_cold offset:0 atIndex:8]; [enc setBytes:&w2p length:sizeof(w2p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 63u) / 64u, vram_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            };

            std::vector<int32_t> smap(T * K, -1);
            std::vector<int32_t> uniq_cold;
            std::vector<uint8_t> seen(E, 0);
            for (size_t i = 0; i < h_ids.size(); ++i) {
                int32_t e = h_ids[i];
                if ((uint32_t)e < n_hot) smap[i] = e;
                else if (!seen[(size_t)e]) { seen[(size_t)e] = 1; uniq_cold.push_back(e); }
            }
            run_wave(smap);

            for (size_t w0 = 0; w0 < uniq_cold.size(); w0 += n_dyn) {
                size_t w1 = std::min(uniq_cold.size(), w0 + n_dyn);
                std::vector<int32_t> e_to_slot(E, -1);
                for (size_t wi = w0; wi < w1; ++wi) {
                    uint32_t slot = n_hot + (uint32_t)(wi - w0);
                    int32_t e = uniq_cold[wi];
                    std::memcpy((uint8_t*)b_cw1.contents + slot * w1_b, all_w1.data() + (size_t)e * w1_b, w1_b);
                    std::memcpy((uint8_t*)b_cw1s.contents + slot * w1s_b, all_w1s.data() + (size_t)e * w1s_b, w1s_b);
                    std::memcpy((uint8_t*)b_cw2.contents + slot * w2_b, all_w2.data() + (size_t)e * w2_b, w2_b);
                    std::memcpy((uint8_t*)b_cw2s.contents + slot * w2s_b, all_w2s.data() + (size_t)e * w2s_b, w2s_b);
                    e_to_slot[(size_t)e] = (int32_t)slot;
                }
                std::fill(smap.begin(), smap.end(), -1);
                for (size_t i = 0; i < h_ids.size(); ++i) {
                    int32_t e = h_ids[i];
                    if (e_to_slot[(size_t)e] >= 0) smap[i] = e_to_slot[(size_t)e];
                }
                run_wave(smap);
            }

            {
                RedP rp{T, K, D_lat, I};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_red];
                [enc setBuffer:b_pair_cold offset:0 atIndex:0]; [enc setBuffer:b_y_cold offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }

            const uint16_t* yr = (const uint16_t*)b_y_ref.contents;
            const uint16_t* yc = (const uint16_t*)b_y_cold.contents;
            float max_err = 0.0f;
            for (uint32_t i = 0; i < T * D_lat; ++i) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(yr[i]) - bf16_to_f32(yc[i])));
            }
            EXPECT_TRUE(max_err < 1e-4f);
        });
        run_test("nemochonk_dflash2_conv4_norope_and_full_attn_parity", []() {
            auto p_conv = g_ctx.pso("nc_df2_grouped_dyn_conv");
            auto p_qk = g_ctx.pso("nc_df2_qk_norm_rope");
            auto p_attn = g_ctx.pso("nc_df2_block_attn");
            auto p_tks = g_ctx.pso("nc_df2_topk_split");
            auto p_tkm = g_ctx.pso("nc_df2_topk_merge");

            const uint32_t T = 6u, D = 64u, G = 16u, K = 4u;
            const uint32_t nG = D / G;
            const uint32_t dyn_dim = 2u * K * nG;
            auto b_x = g_ctx.buf(T * D * 2u);
            auto b_base = g_ctx.buf(2u * K * D * 2u);
            auto b_dyn = g_ctx.buf(T * dyn_dim * 2u);
            auto b_out = g_ctx.buf(T * D * 2u);

            uint16_t* hx = (uint16_t*)b_x.contents;
            uint16_t* hb = (uint16_t*)b_base.contents;
            uint16_t* hd = (uint16_t*)b_dyn.contents;
            for (uint32_t i = 0; i < T * D; ++i) hx[i] = f32_to_bf16(0.05f * float((int)(i % 19) - 9));
            for (uint32_t i = 0; i < 2u * K * D; ++i) hb[i] = f32_to_bf16((i % (K * D) < D) ? 1.0f : 0.03f * float((int)(i % 7) - 3));
            for (uint32_t i = 0; i < T * dyn_dim; ++i) hd[i] = f32_to_bf16(0.02f * float((int)(i % 11) - 5));

            struct ConvP { uint32_t T; uint32_t D; uint32_t group_size; uint32_t kernel_size; uint32_t half_idx; };
            for (uint32_t half_idx = 0u; half_idx < 2u; ++half_idx) {
                ConvP cp{T, D, G, K, half_idx};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_conv];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_base offset:(size_t)half_idx * (size_t)K * (size_t)D * 2u atIndex:1];
                [enc setBuffer:b_dyn offset:0 atIndex:2];
                [enc setBuffer:b_out offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* ho = (const uint16_t*)b_out.contents;
                float max_err = 0.0f;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t d = 0; d < D; ++d) {
                        uint32_t g = d / G;
                        size_t d_base = (size_t)t * dyn_dim + (size_t)half_idx * K * nG + g;
                        float ref = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            if (t >= k) {
                                float w = bf16_to_f32(hb[(half_idx * K + k) * D + d]) + bf16_to_f32(hd[d_base + k * nG]);
                                ref += w * bf16_to_f32(hx[(t - k) * D + d]);
                            }
                        }
                        max_err = std::max(max_err, std::fabs(bf16_to_f32(ho[t * D + d]) - ref));
                    }
                }
                EXPECT_TRUE(max_err < 2e-2f);
            }

            const uint32_t H = 2u, HD = 128u;
            auto b_q_nope = g_ctx.buf(2u * H * HD * 2u);
            auto b_q_rope = g_ctx.buf(2u * H * HD * 2u);
            auto b_nw = g_ctx.buf(HD * 2u);
            for (uint32_t i = 0; i < 2u * H * HD; ++i) {
                uint16_t v = f32_to_bf16(0.1f * float((int)(i % 13) - 6));
                ((uint16_t*)b_q_nope.contents)[i] = v;
                ((uint16_t*)b_q_rope.contents)[i] = v;
            }
            for (uint32_t d = 0; d < HD; ++d) ((uint16_t*)b_nw.contents)[d] = f32_to_bf16(1.0f);
            struct QkP { uint32_t start_pos; uint32_t T; uint32_t n_heads; uint32_t head_dim; float rope_theta; float eps; uint32_t use_rope; };
            {
                QkP p0{7u, 2u, H, HD, 10000.0f, 1e-6f, 0u};
                QkP p1{7u, 2u, H, HD, 10000.0f, 1e-6f, 1u};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_qk];
                [enc setBuffer:b_q_nope offset:0 atIndex:0];
                [enc setBuffer:b_nw offset:0 atIndex:1];
                [enc setBytes:&p0 length:sizeof(p0) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(H, 2u, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                [enc setBuffer:b_q_rope offset:0 atIndex:0];
                [enc setBuffer:b_nw offset:0 atIndex:1];
                [enc setBytes:&p1 length:sizeof(p1) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(H, 2u, 1) threadsPerThreadgroup:MTLSizeMake(HD, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }
            float diff_rope = 0.0f;
            for (uint32_t i = 0; i < 2u * H * HD; ++i) {
                diff_rope = std::max(diff_rope, std::fabs(bf16_to_f32(((uint16_t*)b_q_nope.contents)[i]) - bf16_to_f32(((uint16_t*)b_q_rope.contents)[i])));
            }
            EXPECT_TRUE(diff_rope > 0.1f);

            const uint32_t anchor_pos = 6u, B = 2u, cap = 16u;
            auto b_qb = g_ctx.buf(B * H * HD * 2u);
            auto b_kb = g_ctx.buf(B * H * HD * 2u);
            auto b_vb = g_ctx.buf(B * H * HD * 2u);
            auto b_kc = g_ctx.buf(cap * H * HD * 2u);
            auto b_vc = g_ctx.buf(cap * H * HD * 2u);
            auto b_ao_full = g_ctx.buf(B * H * HD * 2u);
            auto b_ao_swa = g_ctx.buf(B * H * HD * 2u);
            std::memset(b_qb.contents, 0, B * H * HD * 2u);
            std::memset(b_kb.contents, 0, B * H * HD * 2u);
            std::memset(b_vb.contents, 0, B * H * HD * 2u);
            std::memset(b_kc.contents, 0, cap * H * HD * 2u);
            std::memset(b_vc.contents, 0, cap * H * HD * 2u);
            for (uint32_t h = 0; h < H; ++h) {
                ((uint16_t*)b_qb.contents)[h * HD] = f32_to_bf16(8.0f);
                ((uint16_t*)b_kc.contents)[h * HD] = f32_to_bf16(8.0f);
                ((uint16_t*)b_vc.contents)[h * HD] = f32_to_bf16(3.0f);
            }
            struct AttnP { uint32_t anchor_pos; uint32_t B; uint32_t cap; uint32_t window_size; uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; };
            {
                AttnP pf{anchor_pos, B, cap, 0u, H, H, HD};
                AttnP ps{anchor_pos, B, cap, 3u, H, H, HD};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_attn];
                [enc setBuffer:b_qb offset:0 atIndex:0]; [enc setBuffer:b_kb offset:0 atIndex:1]; [enc setBuffer:b_vb offset:0 atIndex:2];
                [enc setBuffer:b_kc offset:0 atIndex:3]; [enc setBuffer:b_vc offset:0 atIndex:4]; [enc setBuffer:b_ao_full offset:0 atIndex:5];
                [enc setBytes:&pf length:sizeof(pf) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setBuffer:b_ao_swa offset:0 atIndex:5];
                [enc setBytes:&ps length:sizeof(ps) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }
            EXPECT_TRUE(bf16_to_f32(((uint16_t*)b_ao_full.contents)[0]) > 2.0f);
            EXPECT_TRUE(std::fabs(bf16_to_f32(((uint16_t*)b_ao_swa.contents)[0])) < 1e-3f);

            const uint32_t M_tk = 2u, V_tk = 4096u, K_tk = 32u, S_tk = 32u;
            auto b_lg = g_ctx.buf(M_tk * V_tk * sizeof(float));
            auto b_pv = g_ctx.buf(M_tk * S_tk * K_tk * sizeof(float));
            auto b_pi = g_ctx.buf(M_tk * S_tk * K_tk * sizeof(int32_t));
            auto b_tv = g_ctx.buf(M_tk * K_tk * sizeof(float));
            auto b_ti = g_ctx.buf(M_tk * K_tk * sizeof(int32_t));
            float* lg = (float*)b_lg.contents;
            for (uint32_t m = 0; m < M_tk; ++m) {
                for (uint32_t v = 0; v < V_tk; ++v) lg[m * V_tk + v] = -5.0f;
                for (uint32_t k = 0; k < K_tk; ++k) lg[m * V_tk + (m * 17u + k * 97u) % V_tk] = 100.0f - float(k);
            }
            struct TopKP { uint32_t M; uint32_t V; uint32_t K; uint32_t num_splits; };
            {
                TopKP tkp{M_tk, V_tk, K_tk, S_tk};
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_tks];
                [enc setBuffer:b_lg offset:0 atIndex:0]; [enc setBuffer:b_pv offset:0 atIndex:1]; [enc setBuffer:b_pi offset:0 atIndex:2];
                [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(S_tk, M_tk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_tkm];
                [enc setBuffer:b_pv offset:0 atIndex:0]; [enc setBuffer:b_pi offset:0 atIndex:1];
                [enc setBuffer:b_tv offset:0 atIndex:2]; [enc setBuffer:b_ti offset:0 atIndex:3];
                [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M_tk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }
            for (uint32_t m = 0; m < M_tk; ++m) {
                EXPECT_TRUE(((int32_t*)b_ti.contents)[m * K_tk] == (int32_t)((m * 17u) % V_tk));
                EXPECT_TRUE(std::fabs(((float*)b_tv.contents)[m * K_tk] - 100.0f) < 1e-4f);
                EXPECT_TRUE(std::fabs(((float*)b_tv.contents)[m * K_tk + K_tk - 1] - (100.0f - float(K_tk - 1))) < 1e-4f);
            }
        });
        run_test("nemochonk_exl3_bf16_linear_and_moe_parity", []() {
            auto p_pre_bf16 = g_ctx.pso("exl3_hadamard128_pre_bf16_to_f16");
            auto p_post_bf16 = g_ctx.pso("exl3_hadamard128_post_f32_to_bf16");
            auto p_moe_pre_bf16 = g_ctx.pso("exl3_moe_hadamard128_pre_bf16_to_f16");
            auto p_moe_slot_pre = g_ctx.pso("exl3_moe_slot_hadamard128_pre_f32_to_f16");
            auto p_moe_down_bf16 = g_ctx.pso("exl3_moe_down_reduce_to_bf16");

            auto f16_bits = [](float f) -> uint16_t { return ink::exl3_f32_to_f16_bits(f); };
            auto clamped_relu2 = [](float x, float s) -> float {
                if (x <= 0.0f) return 0.0f;
                if (s <= 0.0f) return x * x;
                float c = s * std::tanh(x / s);
                float cb = bf16_to_f32(f32_to_bf16(c));
                return cb * cb;
            };

            struct Exl3LinearParams { uint32_t M; uint32_t N; uint32_t K; float clamp_scale; };
            struct Exl3HadamardPostParams { uint32_t M; uint32_t K; float clamp_scale; };
            struct Exl3HadamardParams { uint32_t M; uint32_t K; };
            struct Exl3GemvParams { uint32_t M; uint32_t N; uint32_t K; };
            struct Exl3MoeParams {
                uint32_t T; uint32_t top_k; uint32_t N; uint32_t K;
                uint32_t e_start; uint32_t e_count; uint32_t stride_words; float clamp_val;
            };

            uint32_t rng = 0x55AA1234u;
            auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
            auto next_f = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f; };

            const uint32_t test_bx2[] = {3u, 5u, 6u, 7u, 9u, 10u, 11u, 13u, 14u, 15u, 16u};
            for (uint32_t bx2 : test_bx2) {
                auto p_gemv_bf16 = g_ctx.pso_const_u32("exl3_gemv_from_xh_f16_to_bf16", bx2);
                auto p_gemm = g_ctx.pso_const_u32("exl3_gemm_from_xh_f16", bx2);
                const uint32_t K = 256u, N = 256u;
                const size_t t_words = (size_t)(K / 16u) * (N / 16u) * (size_t)(bx2 * 4u);
                std::vector<uint32_t> h_t(t_words);
                for (auto& w : h_t) w = next_u32();
                std::vector<uint16_t> h_suh(K), h_svh(N);
                for (uint32_t i = 0; i < K; ++i) h_suh[i] = f16_bits((i & 1u) ? -0.5f : 0.5f);
                for (uint32_t i = 0; i < N; ++i) h_svh[i] = f16_bits((i & 2u) ? -0.4f : 0.6f);

                for (uint32_t M : {1u, 32u}) {
                    std::vector<uint16_t> h_x_bf16(M * K);
                    std::vector<float> h_x_f32(M * K), h_ref(M * N);
                    for (uint32_t i = 0; i < M * K; ++i) {
                        h_x_bf16[i] = f32_to_bf16(next_f());
                        h_x_f32[i] = bf16_to_f32(h_x_bf16[i]);
                    }
                    ink::exl3_gemv_cpu(h_x_f32.data(), h_t.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, (int)bx2);
                    const float clamp_s = (M == 1u) ? 16.0f : 0.0f;
                    if (clamp_s > 0.0f) {
                        for (auto& v : h_ref) v = clamped_relu2(v, clamp_s);
                    }

                    auto b_x = g_ctx.buf(h_x_bf16.size() * 2, h_x_bf16.data());
                    auto b_t = g_ctx.buf(h_t.size() * 4, h_t.data());
                    auto b_suh = g_ctx.buf(h_suh.size() * 2, h_suh.data());
                    auto b_svh = g_ctx.buf(h_svh.size() * 2, h_svh.data());
                    auto b_xh = g_ctx.buf(M * K * 2);
                    auto b_yh = g_ctx.buf(M * N * 4);
                    auto b_y = g_ctx.buf(M * N * 2);

                    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    Exl3HadamardParams hp{M, K};
                    [enc setComputePipelineState:p_pre_bf16];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:b_suh offset:0 atIndex:1];
                    [enc setBuffer:b_xh offset:0 atIndex:2];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (M == 1u) {
                        Exl3LinearParams lp{M, N, K, clamp_s};
                        [enc setComputePipelineState:p_gemv_bf16];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_t offset:0 atIndex:1];
                        [enc setBuffer:b_svh offset:0 atIndex:2];
                        [enc setBuffer:b_y offset:0 atIndex:3];
                        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N + 127u) / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        Exl3GemvParams gp{M, N, K};
                        [enc setComputePipelineState:p_gemm];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_t offset:0 atIndex:1];
                        [enc setBuffer:b_yh offset:0 atIndex:2];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        Exl3HadamardPostParams pp{M, N, clamp_s};
                        [enc setComputePipelineState:p_post_bf16];
                        [enc setBuffer:b_yh offset:0 atIndex:0];
                        [enc setBuffer:b_svh offset:0 atIndex:1];
                        [enc setBuffer:b_y offset:0 atIndex:2];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb));

                    const uint16_t* got = (const uint16_t*)b_y.contents;
                    float max_err = 0.0f;
                    for (uint32_t i = 0; i < M * N; ++i) {
                        max_err = std::max(max_err, std::fabs(bf16_to_f32(got[i]) - h_ref[i]));
                    }
                    EXPECT_TRUE(max_err < 0.05f);
                }
            }

            const uint32_t T = 2u, top_k = 2u, E = 4u, D_lat = 128u, I = 256u;
            const uint32_t w1_bx2 = 6u, w2_bx2 = 7u;
            const uint32_t w1_stride_w = (D_lat / 16u) * (I / 16u) * (w1_bx2 * 4u);
            const uint32_t w2_stride_w = (I / 16u) * (D_lat / 16u) * (w2_bx2 * 4u);
            std::vector<uint32_t> h_w1_t(E * w1_stride_w), h_w2_t(E * w2_stride_w);
            for (auto& w : h_w1_t) w = next_u32();
            for (auto& w : h_w2_t) w = next_u32();
            std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
            for (auto& v : h_w1_suh) v = f16_bits(next_f());
            for (auto& v : h_w1_svh) v = f16_bits(next_f());
            for (auto& v : h_w2_suh) v = f16_bits(next_f());
            for (auto& v : h_w2_svh) v = f16_bits(next_f());
            std::vector<uint16_t> h_in_bf16(T * D_lat);
            std::vector<float> h_in_f32(T * D_lat);
            for (uint32_t i = 0; i < T * D_lat; ++i) {
                h_in_bf16[i] = f32_to_bf16(next_f());
                h_in_f32[i] = bf16_to_f32(h_in_bf16[i]);
            }
            std::vector<int32_t> h_ids = {1, 3, 2, 0};
            std::vector<float> h_wts = {0.6f, 0.4f, 0.7f, 0.3f};
            std::vector<float> h_ref_out(T * D_lat, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    int e = h_ids[t * top_k + k];
                    float w = h_wts[t * top_k + k];
                    std::vector<float> inter(I), down(D_lat);
                    ink::exl3_gemv_cpu(h_in_f32.data() + t * D_lat,
                                       h_w1_t.data() + (size_t)e * w1_stride_w,
                                       h_w1_suh.data() + (size_t)e * D_lat,
                                       h_w1_svh.data() + (size_t)e * I,
                                       inter.data(), 1u, I, D_lat, (int)w1_bx2);
                    for (float& v : inter) v = clamped_relu2(v, 16.0f);
                    ink::exl3_gemv_cpu(inter.data(),
                                       h_w2_t.data() + (size_t)e * w2_stride_w,
                                       h_w2_suh.data() + (size_t)e * I,
                                       h_w2_svh.data() + (size_t)e * D_lat,
                                       down.data(), 1u, D_lat, I, (int)w2_bx2);
                    for (uint32_t d = 0; d < D_lat; ++d) h_ref_out[t * D_lat + d] += w * down[d];
                }
            }

            auto p_moe_w1 = g_ctx.pso_const_u32("exl3_moe_gemv_from_xh_f16_clamped_relu2", w1_bx2);
            auto p_moe_w2 = g_ctx.pso_const_u32("exl3_moe_gemv_from_xh_f16", w2_bx2);
            auto b_in = g_ctx.buf(h_in_bf16.size() * 2, h_in_bf16.data());
            auto b_w1_t = g_ctx.buf(h_w1_t.size() * 4, h_w1_t.data());
            auto b_w1_suh = g_ctx.buf(h_w1_suh.size() * 2, h_w1_suh.data());
            auto b_w1_svh = g_ctx.buf(h_w1_svh.size() * 2, h_w1_svh.data());
            auto b_w2_t = g_ctx.buf(h_w2_t.size() * 4, h_w2_t.data());
            auto b_w2_suh = g_ctx.buf(h_w2_suh.size() * 2, h_w2_suh.data());
            auto b_w2_svh = g_ctx.buf(h_w2_svh.size() * 2, h_w2_svh.data());
            auto b_ids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
            auto b_wts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
            auto b_xh = g_ctx.buf(T * top_k * std::max(D_lat, I) * 2);
            auto b_inter = g_ctx.buf(T * top_k * I * 4);
            auto b_down = g_ctx.buf(T * top_k * D_lat * 4);
            auto b_out = g_ctx.buf(T * D_lat * 2);

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Exl3MoeParams mp1{T, top_k, I, D_lat, 0u, E, w1_stride_w, 16.0f};
            [enc setComputePipelineState:p_moe_pre_bf16];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:b_w1_suh offset:0 atIndex:1];
            [enc setBuffer:b_ids offset:0 atIndex:2];
            [enc setBuffer:b_xh offset:0 atIndex:3];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D_lat / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_moe_w1];
            [enc setBuffer:b_xh offset:0 atIndex:0];
            [enc setBuffer:b_w1_t offset:0 atIndex:1];
            [enc setBuffer:b_w1_svh offset:0 atIndex:2];
            [enc setBuffer:b_ids offset:0 atIndex:3];
            [enc setBuffer:b_inter offset:0 atIndex:4];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((I + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Exl3MoeParams mp2{T, top_k, D_lat, I, 0u, E, w2_stride_w, 0.0f};
            [enc setComputePipelineState:p_moe_slot_pre];
            [enc setBuffer:b_inter offset:0 atIndex:0];
            [enc setBuffer:b_w2_suh offset:0 atIndex:1];
            [enc setBuffer:b_ids offset:0 atIndex:2];
            [enc setBuffer:b_xh offset:0 atIndex:3];
            [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(I / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_moe_w2];
            [enc setBuffer:b_xh offset:0 atIndex:0];
            [enc setBuffer:b_w2_t offset:0 atIndex:1];
            [enc setBuffer:b_w2_svh offset:0 atIndex:2];
            [enc setBuffer:b_ids offset:0 atIndex:3];
            [enc setBuffer:b_down offset:0 atIndex:4];
            [enc setBytes:&mp2 length:sizeof(mp2) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((D_lat + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_moe_down_bf16];
            [enc setBuffer:b_down offset:0 atIndex:0];
            [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBuffer:b_wts offset:0 atIndex:2];
            [enc setBuffer:b_out offset:0 atIndex:3];
            [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(std::min(D_lat, 256u), 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* got_moe = (const uint16_t*)b_out.contents;
            float max_moe_err = 0.0f;
            for (uint32_t i = 0; i < T * D_lat; ++i) {
                max_moe_err = std::max(max_moe_err, std::fabs(bf16_to_f32(got_moe[i]) - h_ref_out[i]));
            }
            EXPECT_TRUE(max_moe_err < 0.05f);
        });
        run_test("nemochonk_exl3_splitk_multirow_and_grouped_moe_parity", []() {
            struct Exl3HadamardParams { uint32_t M, K; };
            struct Exl3MoeParams { uint32_t T, top_k, N, K, e_start, e_count, stride_words; float clamp_val; };
            struct Exl3SplitKParams { uint32_t M, N, K, split_k; float clamp_scale; };
            struct Exl3MoeSplitKParams { uint32_t T, top_k, N, K, e_start, e_count, stride_words, split_k; float clamp_val; };
            struct Exl3MoeGroupedParams { uint32_t T, top_k, E, N, K, stride_words; float clamp_val; };
            struct NcMoeGroupSortParams { uint32_t T, K, E; };

            auto p_pre_bf16 = g_ctx.pso("exl3_hadamard128_pre_bf16_to_f16");
            auto p_post_sk_f32 = g_ctx.pso("exl3_hadamard128_post_splitk_f32");
            auto p_post_sk_bf16 = g_ctx.pso("exl3_hadamard128_post_splitk_f32_to_bf16");
            auto p_moe_pre_bf16 = g_ctx.pso("exl3_moe_hadamard128_pre_bf16_to_f16");
            auto p_moe_slot_pre = g_ctx.pso("exl3_moe_slot_hadamard128_pre_f32_to_f16");
            auto p_moe_down_bf16 = g_ctx.pso("exl3_moe_down_reduce_to_bf16");
            auto p_moe_w2_post_red = g_ctx.pso("exl3_moe_w2_post_splitk_reduce_bf16");
            auto p_sort = g_ctx.pso("nc_moe_group_sort");
            auto p_moe_w2_sk_mix = g_ctx.pso("exl3_moe_gemv_splitk_from_xh_f16_mixed");
            auto p_moe_w1_gs_mix = g_ctx.pso("exl3_moe_w1_grouped_small_mixed");
            auto p_moe_w2_gs_mix = g_ctx.pso("exl3_moe_w2_grouped_small_mixed");
            auto p_moe_w1_grp_mix = g_ctx.pso("exl3_moe_w1_grouped_mixed");
            auto p_moe_w2_grp_mix = g_ctx.pso("exl3_moe_w2_grouped_mixed");
            EXPECT_TRUE(p_post_sk_f32 != nil && p_post_sk_bf16 != nil && p_moe_w2_post_red != nil &&
                        p_moe_w2_sk_mix != nil && p_moe_w1_gs_mix != nil && p_moe_w2_gs_mix != nil &&
                        p_moe_w1_grp_mix != nil && p_moe_w2_grp_mix != nil);

            auto f16_bits = [](float f) -> uint16_t { return ink::exl3_f32_to_f16_bits(f); };
            auto clamped_relu2 = [](float x, float scale) -> float {
                if (x <= 0.0f) return 0.0f;
                if (scale <= 0.0f) return x * x;
                float c = scale * std::tanh(std::min(x / scale, 20.0f));
                float cb = bf16_to_f32(f32_to_bf16(c));
                return cb * cb;
            };

            std::mt19937 rng(202612u);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::uniform_int_distribution<uint32_t> udist(0u, 0xffffffffu);

            const uint32_t test_bx2[] = {2u, 3u, 5u, 6u, 8u, 10u, 12u, 14u, 16u};
            for (uint32_t bx2 : test_bx2) {
                auto p_sk_m1 = g_ctx.pso_const_u32("exl3_gemv_splitk_m1_from_xh_f16", bx2);
                auto p_sk = g_ctx.pso_const_u32("exl3_gemv_splitk_from_xh_f16", bx2);
                EXPECT_TRUE(p_sk_m1 != nil && p_sk != nil);
                const uint32_t N = 256u, K = 256u, sk = 4u;
                for (uint32_t M : {1u, 4u}) {
                    std::vector<uint16_t> h_x_bf16(M * K);
                    std::vector<float> h_x_f32(M * K);
                    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
                        h_x_bf16[i] = f32_to_bf16(dist(rng));
                        h_x_f32[i] = bf16_to_f32(h_x_bf16[i]);
                    }
                    std::vector<uint16_t> h_suh(K), h_svh(N);
                    for (uint32_t i = 0; i < K; ++i) h_suh[i] = f16_bits((i & 1u) ? -1.0f : 1.0f);
                    for (uint32_t i = 0; i < N; ++i) h_svh[i] = f16_bits((i & 2u) ? -0.5f : 0.5f);
                    size_t nwords = (size_t)(K / 16u) * (N / 16u) * bx2 * 4u;
                    std::vector<uint32_t> h_t(nwords);
                    for (auto& w : h_t) w = udist(rng);

                    std::vector<float> h_ref(M * N, 0.0f);
                    ink::exl3_gemv_cpu(h_x_f32.data(), h_t.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, (int)bx2);

                    auto b_x = g_ctx.buf(M * K * 2, h_x_bf16.data());
                    auto b_suh = g_ctx.buf(K * 2, h_suh.data());
                    auto b_svh = g_ctx.buf(N * 2, h_svh.data());
                    auto b_t = g_ctx.buf(nwords * 4, h_t.data());
                    auto b_xh = g_ctx.buf(M * K * 2);
                    auto b_yh = g_ctx.buf((size_t)sk * M * N * 4);
                    auto b_yf32 = g_ctx.buf(M * N * 4);
                    auto b_ybf16 = g_ctx.buf(M * N * 2);

                    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    Exl3HadamardParams hp{M, K};
                    [enc setComputePipelineState:p_pre_bf16];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:b_suh offset:0 atIndex:1];
                    [enc setBuffer:b_xh offset:0 atIndex:2];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(K / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    Exl3SplitKParams sp{M, N, K, sk, 0.0f};
                    [enc setComputePipelineState:(M == 1u ? p_sk_m1 : p_sk)];
                    [enc setBuffer:b_xh offset:0 atIndex:0];
                    [enc setBuffer:b_t offset:0 atIndex:1];
                    [enc setBuffer:b_yh offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N / 16u + 3u) / 4u, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_post_sk_f32];
                    [enc setBuffer:b_yh offset:0 atIndex:0];
                    [enc setBuffer:b_svh offset:0 atIndex:1];
                    [enc setBuffer:b_yf32 offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    Exl3SplitKParams sp_c{M, N, K, sk, 16.0f};
                    [enc setComputePipelineState:p_post_sk_bf16];
                    [enc setBuffer:b_yh offset:0 atIndex:0];
                    [enc setBuffer:b_svh offset:0 atIndex:1];
                    [enc setBuffer:b_ybf16 offset:0 atIndex:2];
                    [enc setBytes:&sp_c length:sizeof(sp_c) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 128u, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb));

                    const float* got_f32 = (const float*)b_yf32.contents;
                    const uint16_t* got_bf16 = (const uint16_t*)b_ybf16.contents;
                    float max_err_f32 = 0.0f;
                    bool bf16_ok = true;
                    for (uint32_t i = 0; i < M * N; ++i) {
                        max_err_f32 = std::max(max_err_f32, std::fabs(got_f32[i] - h_ref[i]));
                        float ref_c = clamped_relu2(h_ref[i], 16.0f);
                        float err_c = std::fabs(bf16_to_f32(got_bf16[i]) - ref_c);
                        if (err_c > 0.05f + 0.02f * std::fabs(ref_c)) bf16_ok = false;
                    }
                    EXPECT_TRUE(max_err_f32 < 0.05f);
                    EXPECT_TRUE(bf16_ok);
                }
            }

            const uint32_t E = 4u, top_k = 2u, D_lat = 128u, I = 256u;
            const uint8_t e_bx2[4] = {4u, 6u, 10u, 12u};
            std::vector<uint8_t> h_w1_b, h_w2_b;
            std::vector<uint64_t> h_w1_off(E), h_w2_off(E);
            for (uint32_t e = 0; e < E; ++e) {
                h_w1_off[e] = h_w1_b.size();
                size_t w1_bytes = (size_t)(D_lat / 16u) * (I / 16u) * e_bx2[e] * 16u;
                h_w1_b.resize(h_w1_b.size() + w1_bytes);
                for (size_t j = 0; j < w1_bytes; j += 4u) {
                    uint32_t v = udist(rng);
                    std::memcpy(h_w1_b.data() + h_w1_off[e] + j, &v, 4u);
                }
                h_w2_off[e] = h_w2_b.size();
                size_t w2_bytes = (size_t)(I / 16u) * (D_lat / 16u) * e_bx2[e] * 16u;
                h_w2_b.resize(h_w2_b.size() + w2_bytes);
                for (size_t j = 0; j < w2_bytes; j += 4u) {
                    uint32_t v = udist(rng);
                    std::memcpy(h_w2_b.data() + h_w2_off[e] + j, &v, 4u);
                }
            }
            std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
            for (auto& v : h_w1_suh) v = f16_bits(dist(rng) > 0.0f ? 1.0f : -1.0f);
            for (auto& v : h_w1_svh) v = f16_bits(dist(rng) > 0.0f ? 0.5f : -0.5f);
            for (auto& v : h_w2_suh) v = f16_bits(dist(rng) > 0.0f ? 1.0f : -1.0f);
            for (auto& v : h_w2_svh) v = f16_bits(dist(rng) > 0.0f ? 0.5f : -0.5f);

            auto b_w1_b = g_ctx.buf(h_w1_b.size(), h_w1_b.data());
            auto b_w2_b = g_ctx.buf(h_w2_b.size(), h_w2_b.data());
            auto b_w1_suh = g_ctx.buf(h_w1_suh.size() * 2, h_w1_suh.data());
            auto b_w1_svh = g_ctx.buf(h_w1_svh.size() * 2, h_w1_svh.data());
            auto b_w2_suh = g_ctx.buf(h_w2_suh.size() * 2, h_w2_suh.data());
            auto b_w2_svh = g_ctx.buf(h_w2_svh.size() * 2, h_w2_svh.data());
            auto b_bx2 = g_ctx.buf(E, e_bx2);
            auto b_w1_off = g_ctx.buf(E * 8, h_w1_off.data());
            auto b_w2_off = g_ctx.buf(E * 8, h_w2_off.data());

            for (uint32_t T : {1u, 4u, 16u}) {
                std::vector<uint16_t> h_in_bf16(T * D_lat);
                std::vector<float> h_in_f32(T * D_lat);
                for (size_t i = 0; i < h_in_bf16.size(); ++i) {
                    h_in_bf16[i] = f32_to_bf16(dist(rng));
                    h_in_f32[i] = bf16_to_f32(h_in_bf16[i]);
                }
                std::vector<int32_t> h_ids(T * top_k);
                std::vector<float> h_wts(T * top_k);
                for (uint32_t t = 0; t < T; ++t) {
                    h_ids[t * top_k + 0] = (int32_t)(t % E);
                    h_ids[t * top_k + 1] = (int32_t)((t + 1u) % E);
                    h_wts[t * top_k + 0] = 0.65f;
                    h_wts[t * top_k + 1] = 0.35f;
                }
                std::vector<float> h_ref_out(T * D_lat, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t k = 0; k < top_k; ++k) {
                        uint32_t e = (uint32_t)h_ids[t * top_k + k];
                        float w = h_wts[t * top_k + k];
                        std::vector<float> inter(I), down(D_lat);
                        ink::exl3_gemv_cpu(h_in_f32.data() + t * D_lat,
                                           reinterpret_cast<const uint32_t*>(h_w1_b.data() + h_w1_off[e]),
                                           h_w1_suh.data() + (size_t)e * D_lat,
                                           h_w1_svh.data() + (size_t)e * I,
                                           inter.data(), 1u, I, D_lat, (int)e_bx2[e]);
                        for (float& v : inter) v = clamped_relu2(v, 16.0f);
                        ink::exl3_gemv_cpu(inter.data(),
                                           reinterpret_cast<const uint32_t*>(h_w2_b.data() + h_w2_off[e]),
                                           h_w2_suh.data() + (size_t)e * I,
                                           h_w2_svh.data() + (size_t)e * D_lat,
                                           down.data(), 1u, D_lat, I, (int)e_bx2[e]);
                        for (uint32_t d = 0; d < D_lat; ++d) h_ref_out[t * D_lat + d] += w * down[d];
                    }
                }

                auto b_in = g_ctx.buf(T * D_lat * 2, h_in_bf16.data());
                auto b_ids = g_ctx.buf(T * top_k * 4, h_ids.data());
                auto b_wts = g_ctx.buf(T * top_k * 4, h_wts.data());
                auto b_xh = g_ctx.buf(T * top_k * std::max(D_lat, I) * 2);
                auto b_inter = g_ctx.buf(T * top_k * I * 4);
                auto b_down = g_ctx.buf(T * top_k * D_lat * 4);
                auto b_out = g_ctx.buf(T * D_lat * 2);
                auto b_exp_off = g_ctx.buf((E + 1u) * 4);
                auto b_sorted = g_ctx.buf(T * top_k * 4);
                auto b_act = g_ctx.buf(E * 4);
                auto b_act_cnt = g_ctx.buf(4);

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                Exl3MoeParams mp1{T, top_k, I, D_lat, 0u, E, 0u, 16.0f};
                [enc setComputePipelineState:p_moe_pre_bf16];
                [enc setBuffer:b_in offset:0 atIndex:0];
                [enc setBuffer:b_w1_suh offset:0 atIndex:1];
                [enc setBuffer:b_ids offset:0 atIndex:2];
                [enc setBuffer:b_xh offset:0 atIndex:3];
                [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(D_lat / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (T == 1u) {
                    auto p_w1_mix = g_ctx.pso("exl3_moe_gemv_from_xh_f16_clamped_relu2_mixed");
                    [enc setComputePipelineState:p_w1_mix];
                    [enc setBuffer:b_xh offset:0 atIndex:0];
                    [enc setBuffer:b_w1_b offset:0 atIndex:1];
                    [enc setBuffer:b_w1_svh offset:0 atIndex:2];
                    [enc setBuffer:b_ids offset:0 atIndex:3];
                    [enc setBuffer:b_inter offset:0 atIndex:4];
                    [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                    [enc setBuffer:b_bx2 offset:0 atIndex:6];
                    [enc setBuffer:b_w1_off offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((I + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Exl3MoeParams mp2{T, top_k, D_lat, I, 0u, E, 0u, 0.0f};
                    [enc setComputePipelineState:p_moe_slot_pre];
                    [enc setBuffer:b_inter offset:0 atIndex:0];
                    [enc setBuffer:b_w2_suh offset:0 atIndex:1];
                    [enc setBuffer:b_ids offset:0 atIndex:2];
                    [enc setBuffer:b_xh offset:0 atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    const uint32_t sk2 = 4u;
                    auto b_yh2 = g_ctx.buf((size_t)sk2 * T * top_k * D_lat * 4);
                    Exl3MoeSplitKParams msk2{T, top_k, D_lat, I, 0u, E, 0u, sk2, 0.0f};
                    [enc setComputePipelineState:p_moe_w2_sk_mix];
                    [enc setBuffer:b_xh offset:0 atIndex:0];
                    [enc setBuffer:b_w2_b offset:0 atIndex:1];
                    [enc setBuffer:b_ids offset:0 atIndex:2];
                    [enc setBuffer:b_yh2 offset:0 atIndex:3];
                    [enc setBytes:&msk2 length:sizeof(msk2) atIndex:4];
                    [enc setBuffer:b_bx2 offset:0 atIndex:5];
                    [enc setBuffer:b_w2_off offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((D_lat / 16u + 3u) / 4u, T * top_k, sk2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_moe_w2_post_red];
                    [enc setBuffer:b_yh2 offset:0 atIndex:0];
                    [enc setBuffer:b_w2_svh offset:0 atIndex:1];
                    [enc setBuffer:b_ids offset:0 atIndex:2];
                    [enc setBuffer:b_wts offset:0 atIndex:3];
                    [enc setBuffer:b_out offset:0 atIndex:4];
                    [enc setBytes:&msk2 length:sizeof(msk2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(D_lat / 128u, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    NcMoeGroupSortParams sp{T, top_k, E};
                    [enc setComputePipelineState:p_sort];
                    [enc setBuffer:b_ids offset:0 atIndex:0];
                    [enc setBuffer:b_exp_off offset:0 atIndex:1];
                    [enc setBuffer:b_sorted offset:0 atIndex:2];
                    [enc setBuffer:b_act offset:0 atIndex:3];
                    [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    const uint32_t max_act = std::min(E, T * top_k);
                    Exl3MoeGroupedParams gp1{T, top_k, E, I, D_lat, 0u, 16.0f};
                    id<MTLComputePipelineState> pw1 = (T >= 16u) ? p_moe_w1_grp_mix : p_moe_w1_gs_mix;
                    [enc setComputePipelineState:pw1];
                    [enc setBuffer:b_xh offset:0 atIndex:0];
                    [enc setBuffer:b_exp_off offset:0 atIndex:1];
                    [enc setBuffer:b_sorted offset:0 atIndex:2];
                    [enc setBuffer:b_act offset:0 atIndex:3];
                    [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                    [enc setBuffer:b_w1_b offset:0 atIndex:5];
                    [enc setBuffer:b_w1_svh offset:0 atIndex:6];
                    [enc setBuffer:b_inter offset:0 atIndex:7];
                    [enc setBytes:&gp1 length:sizeof(gp1) atIndex:8];
                    [enc setBuffer:b_bx2 offset:0 atIndex:9];
                    [enc setBuffer:b_w1_off offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((I + 127u) / 128u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    Exl3MoeParams mp2{T, top_k, D_lat, I, 0u, E, 0u, 0.0f};
                    [enc setComputePipelineState:p_moe_slot_pre];
                    [enc setBuffer:b_inter offset:0 atIndex:0];
                    [enc setBuffer:b_w2_suh offset:0 atIndex:1];
                    [enc setBuffer:b_ids offset:0 atIndex:2];
                    [enc setBuffer:b_xh offset:0 atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    Exl3MoeGroupedParams gp2{T, top_k, E, D_lat, I, 0u, 0.0f};
                    id<MTLComputePipelineState> pw2 = (T >= 16u) ? p_moe_w2_grp_mix : p_moe_w2_gs_mix;
                    [enc setComputePipelineState:pw2];
                    [enc setBuffer:b_xh offset:0 atIndex:0];
                    [enc setBuffer:b_exp_off offset:0 atIndex:1];
                    [enc setBuffer:b_sorted offset:0 atIndex:2];
                    [enc setBuffer:b_act offset:0 atIndex:3];
                    [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                    [enc setBuffer:b_w2_b offset:0 atIndex:5];
                    [enc setBuffer:b_w2_svh offset:0 atIndex:6];
                    [enc setBuffer:b_down offset:0 atIndex:7];
                    [enc setBytes:&gp2 length:sizeof(gp2) atIndex:8];
                    [enc setBuffer:b_bx2 offset:0 atIndex:9];
                    [enc setBuffer:b_w2_off offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake((D_lat + 127u) / 128u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p_moe_down_bf16];
                    [enc setBuffer:b_down offset:0 atIndex:0];
                    [enc setBuffer:b_ids offset:0 atIndex:1];
                    [enc setBuffer:b_wts offset:0 atIndex:2];
                    [enc setBuffer:b_out offset:0 atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(std::min(D_lat, 256u), 1, 1)];
                }
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* got = (const uint16_t*)b_out.contents;
                float max_err = 0.0f;
                for (uint32_t i = 0; i < T * D_lat; ++i) {
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(got[i]) - h_ref_out[i]));
                }
                EXPECT_TRUE(max_err < 0.08f);
            }
        });
        run_test("exl3_var_inter_moe_w1_w2_parity", []() {
            struct Exl3MoeParams { uint32_t T, top_k, N, K, e_start, e_count, stride_words; float clamp_val; };
            struct Exl3MoeSplitKParams { uint32_t T, top_k, N, K, e_start, e_count, stride_words, split_k; float clamp_val; };
            struct Exl3MoeGroupedParams { uint32_t T, top_k, E, N, K, stride_words; float clamp_val; };
            struct NcMoeGroupSortParams { uint32_t T, K, E; };

            auto p_moe_pre_bf16 = g_ctx.pso("exl3_moe_hadamard128_pre_bf16_to_f16");
            auto p_moe_slot_pre_var = g_ctx.pso("exl3_moe_slot_hadamard128_pre_f32_to_f16_var");
            auto p_moe_w1_var = g_ctx.pso("exl3_moe_gemv_from_xh_f16_clamped_relu2_var");
            auto p_moe_w2_var = g_ctx.pso("exl3_moe_gemv_from_xh_f16_var");
            auto p_moe_w2_sk_var = g_ctx.pso("exl3_moe_gemv_splitk_from_xh_f16_var");
            auto p_moe_w2_post_red = g_ctx.pso("exl3_moe_w2_post_splitk_reduce_bf16");
            auto p_moe_down_bf16 = g_ctx.pso("exl3_moe_down_reduce_to_bf16");
            auto p_sort = g_ctx.pso("nc_moe_group_sort");
            auto p_moe_w1_gs_var = g_ctx.pso("exl3_moe_w1_grouped_small_var");
            auto p_moe_w2_gs_var = g_ctx.pso("exl3_moe_w2_grouped_small_var");
            auto p_moe_w1_grp_var = g_ctx.pso("exl3_moe_w1_grouped_var");
            auto p_moe_w2_grp_var = g_ctx.pso("exl3_moe_w2_grouped_var");
            EXPECT_TRUE(p_moe_pre_bf16 != nil && p_moe_slot_pre_var != nil && p_moe_w1_var != nil &&
                        p_moe_w2_var != nil && p_moe_w2_sk_var != nil && p_moe_w2_post_red != nil &&
                        p_moe_down_bf16 != nil && p_sort != nil && p_moe_w1_gs_var != nil &&
                        p_moe_w2_gs_var != nil && p_moe_w1_grp_var != nil && p_moe_w2_grp_var != nil);

            auto f16_bits = [](float f) -> uint16_t { return ink::exl3_f32_to_f16_bits(f); };
            auto clamped_relu2 = [](float x, float scale) -> float {
                if (x <= 0.0f) return 0.0f;
                if (scale <= 0.0f) return x * x;
                float c = scale * std::tanh(std::min(x / scale, 20.0f));
                float cb = bf16_to_f32(f32_to_bf16(c));
                return cb * cb;
            };

            std::mt19937 rng(202622u);
            std::uniform_real_distribution<float> dist(-0.20f, 0.20f);
            std::uniform_int_distribution<uint32_t> udist(0u, 0xffffffffu);

            const uint32_t E = 4u, top_k = 2u, D_lat = 128u;
            const std::vector<uint32_t> e_inter = {128u, 256u, 384u, 512u};
            const std::vector<std::vector<uint8_t>> bit_cases = {
                {4u, 4u, 4u, 4u},
                {4u, 6u, 10u, 12u}
            };

            for (const auto& e_bx2 : bit_cases) {
                const auto w1_layout = ink::exl3_build_variable_expert_layout(D_lat, true, e_bx2, e_inter);
                const auto w2_layout = ink::exl3_build_variable_expert_layout(D_lat, false, e_bx2, e_inter);
                const uint32_t max_I = w1_layout.max_inter;

                std::vector<uint8_t> h_w1_b((size_t)w1_layout.total_bytes), h_w2_b((size_t)w2_layout.total_bytes);
                for (size_t j = 0; j < h_w1_b.size(); j += 4u) {
                    uint32_t v = udist(rng);
                    std::memcpy(h_w1_b.data() + j, &v, 4u);
                }
                for (size_t j = 0; j < h_w2_b.size(); j += 4u) {
                    uint32_t v = udist(rng);
                    std::memcpy(h_w2_b.data() + j, &v, 4u);
                }

                std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh((size_t)w1_layout.total_inter_elems);
                std::vector<uint16_t> h_w2_suh((size_t)w2_layout.total_inter_elems), h_w2_svh(E * D_lat);
                for (auto& v : h_w1_suh) v = f16_bits(dist(rng) + 0.5f);
                for (auto& v : h_w1_svh) v = f16_bits(dist(rng) + 0.5f);
                for (auto& v : h_w2_suh) v = f16_bits(dist(rng) + 0.5f);
                for (auto& v : h_w2_svh) v = f16_bits(dist(rng) + 0.5f);

                auto b_w1_b = g_ctx.buf(h_w1_b.size(), h_w1_b.data());
                auto b_w2_b = g_ctx.buf(h_w2_b.size(), h_w2_b.data());
                auto b_w1_suh = g_ctx.buf(h_w1_suh.size() * 2, h_w1_suh.data());
                auto b_w1_svh = g_ctx.buf(h_w1_svh.size() * 2, h_w1_svh.data());
                auto b_w2_suh = g_ctx.buf(h_w2_suh.size() * 2, h_w2_suh.data());
                auto b_w2_svh = g_ctx.buf(h_w2_svh.size() * 2, h_w2_svh.data());
                auto b_bx2 = g_ctx.buf(E, e_bx2.data());
                auto b_w1_off = g_ctx.buf(E * sizeof(uint64_t), w1_layout.offsets.data());
                auto b_w2_off = g_ctx.buf(E * sizeof(uint64_t), w2_layout.offsets.data());
                auto b_inter_dim = g_ctx.buf(E * sizeof(uint32_t), e_inter.data());
                auto b_inter_off = g_ctx.buf(E * sizeof(uint64_t), w1_layout.inter_offsets.data());

                for (uint32_t T : {1u, 4u, 32u}) {
                    std::vector<uint16_t> h_x_bf16(T * D_lat);
                    std::vector<float> h_x_f32(T * D_lat);
                    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
                        h_x_bf16[i] = f32_to_bf16(dist(rng));
                        h_x_f32[i] = bf16_to_f32(h_x_bf16[i]);
                    }
                    std::vector<int32_t> h_ids(T * top_k);
                    std::vector<float> h_wts(T * top_k);
                    for (uint32_t t = 0; t < T; ++t) {
                        h_ids[t * top_k + 0u] = (int32_t)((t * 2u) % E);
                        h_ids[t * top_k + 1u] = (int32_t)((t * 2u + 1u) % E);
                        h_wts[t * top_k + 0u] = 0.6f;
                        h_wts[t * top_k + 1u] = 0.4f;
                    }

                    std::vector<float> h_ref_out(T * D_lat, 0.0f);
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t k = 0; k < top_k; ++k) {
                            uint32_t e = (uint32_t)h_ids[t * top_k + k];
                            uint32_t Ie = e_inter[e];
                            uint64_t ioff = w1_layout.inter_offsets[e];
                            std::vector<float> inter(Ie, 0.0f), y2(D_lat, 0.0f);
                            ink::exl3_gemv_cpu(
                                h_x_f32.data() + t * D_lat,
                                reinterpret_cast<const uint32_t*>(h_w1_b.data() + w1_layout.offsets[e]),
                                h_w1_suh.data() + e * D_lat,
                                h_w1_svh.data() + ioff,
                                inter.data(), 1u, Ie, D_lat, (int)e_bx2[e]);
                            for (uint32_t i = 0; i < Ie; ++i) inter[i] = clamped_relu2(inter[i], 16.0f);
                            ink::exl3_gemv_cpu(
                                inter.data(),
                                reinterpret_cast<const uint32_t*>(h_w2_b.data() + w2_layout.offsets[e]),
                                h_w2_suh.data() + ioff,
                                h_w2_svh.data() + e * D_lat,
                                y2.data(), 1u, D_lat, Ie, (int)e_bx2[e]);
                            for (uint32_t d = 0; d < D_lat; ++d) {
                                h_ref_out[t * D_lat + d] += h_wts[t * top_k + k] * y2[d];
                            }
                        }
                    }

                    auto b_x = g_ctx.buf(h_x_bf16.size() * 2, h_x_bf16.data());
                    auto b_ids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
                    auto b_wts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
                    auto b_xh = g_ctx.buf((size_t)T * top_k * std::max(D_lat, max_I) * 2);
                    auto b_inter = g_ctx.buf((size_t)T * top_k * max_I * 4);
                    auto b_pair = g_ctx.buf((size_t)T * top_k * D_lat * 4);
                    auto b_out = g_ctx.buf((size_t)T * D_lat * 2);
                    auto b_exp_off = g_ctx.buf((E + 1u) * 4);
                    auto b_sorted = g_ctx.buf((size_t)T * top_k * 4);
                    auto b_act = g_ctx.buf(E * 4);
                    auto b_act_cnt = g_ctx.buf(4);

                    id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    Exl3MoeParams mp1{T, top_k, max_I, D_lat, 0u, E, 0u, 16.0f};
                    [enc setComputePipelineState:p_moe_pre_bf16];
                    [enc setBuffer:b_x offset:0 atIndex:0];
                    [enc setBuffer:b_w1_suh offset:0 atIndex:1];
                    [enc setBuffer:b_ids offset:0 atIndex:2];
                    [enc setBuffer:b_xh offset:0 atIndex:3];
                    [enc setBytes:&mp1 length:sizeof(mp1) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(D_lat / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (T == 1u) {
                        [enc setComputePipelineState:p_moe_w1_var];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_w1_b offset:0 atIndex:1];
                        [enc setBuffer:b_w1_svh offset:0 atIndex:2];
                        [enc setBuffer:b_ids offset:0 atIndex:3];
                        [enc setBuffer:b_inter offset:0 atIndex:4];
                        [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                        [enc setBuffer:b_bx2 offset:0 atIndex:6];
                        [enc setBuffer:b_w1_off offset:0 atIndex:7];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:8];
                        [enc setBuffer:b_inter_off offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((max_I + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        Exl3MoeParams mp2{T, top_k, D_lat, max_I, 0u, E, 0u, 0.0f};
                        [enc setComputePipelineState:p_moe_slot_pre_var];
                        [enc setBuffer:b_inter offset:0 atIndex:0];
                        [enc setBuffer:b_w2_suh offset:0 atIndex:1];
                        [enc setBuffer:b_ids offset:0 atIndex:2];
                        [enc setBuffer:b_xh offset:0 atIndex:3];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:5];
                        [enc setBuffer:b_inter_off offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(max_I / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        const uint32_t sk2 = 4u;
                        auto b_yh2 = g_ctx.buf((size_t)sk2 * T * top_k * D_lat * 4);
                        Exl3MoeSplitKParams msk2{T, top_k, D_lat, max_I, 0u, E, 0u, sk2, 0.0f};
                        [enc setComputePipelineState:p_moe_w2_sk_var];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_w2_b offset:0 atIndex:1];
                        [enc setBuffer:b_ids offset:0 atIndex:2];
                        [enc setBuffer:b_yh2 offset:0 atIndex:3];
                        [enc setBytes:&msk2 length:sizeof(msk2) atIndex:4];
                        [enc setBuffer:b_bx2 offset:0 atIndex:5];
                        [enc setBuffer:b_w2_off offset:0 atIndex:6];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((D_lat / 16u + 3u) / 4u, T * top_k, sk2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:p_moe_w2_post_red];
                        [enc setBuffer:b_yh2 offset:0 atIndex:0];
                        [enc setBuffer:b_w2_svh offset:0 atIndex:1];
                        [enc setBuffer:b_ids offset:0 atIndex:2];
                        [enc setBuffer:b_wts offset:0 atIndex:3];
                        [enc setBuffer:b_out offset:0 atIndex:4];
                        [enc setBytes:&msk2 length:sizeof(msk2) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(D_lat / 128u, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_moe_w2_var];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_w2_b offset:0 atIndex:1];
                        [enc setBuffer:b_w2_svh offset:0 atIndex:2];
                        [enc setBuffer:b_ids offset:0 atIndex:3];
                        [enc setBuffer:b_pair offset:0 atIndex:4];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:5];
                        [enc setBuffer:b_bx2 offset:0 atIndex:6];
                        [enc setBuffer:b_w2_off offset:0 atIndex:7];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((D_lat + 127u) / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        NcMoeGroupSortParams sp{T, top_k, E};
                        [enc setComputePipelineState:p_sort];
                        [enc setBuffer:b_ids offset:0 atIndex:0];
                        [enc setBuffer:b_exp_off offset:0 atIndex:1];
                        [enc setBuffer:b_sorted offset:0 atIndex:2];
                        [enc setBuffer:b_act offset:0 atIndex:3];
                        [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        const uint32_t max_act = std::min(E, T * top_k);
                        Exl3MoeGroupedParams gp1{T, top_k, E, max_I, D_lat, 0u, 16.0f};
                        id<MTLComputePipelineState> pw1 = (T >= 16u) ? p_moe_w1_grp_var : p_moe_w1_gs_var;
                        [enc setComputePipelineState:pw1];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_exp_off offset:0 atIndex:1];
                        [enc setBuffer:b_sorted offset:0 atIndex:2];
                        [enc setBuffer:b_act offset:0 atIndex:3];
                        [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                        [enc setBuffer:b_w1_b offset:0 atIndex:5];
                        [enc setBuffer:b_w1_svh offset:0 atIndex:6];
                        [enc setBuffer:b_inter offset:0 atIndex:7];
                        [enc setBytes:&gp1 length:sizeof(gp1) atIndex:8];
                        [enc setBuffer:b_bx2 offset:0 atIndex:9];
                        [enc setBuffer:b_w1_off offset:0 atIndex:10];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:11];
                        [enc setBuffer:b_inter_off offset:0 atIndex:12];
                        [enc dispatchThreadgroups:MTLSizeMake((max_I + 127u) / 128u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        Exl3MoeParams mp2{T, top_k, D_lat, max_I, 0u, E, 0u, 0.0f};
                        [enc setComputePipelineState:p_moe_slot_pre_var];
                        [enc setBuffer:b_inter offset:0 atIndex:0];
                        [enc setBuffer:b_w2_suh offset:0 atIndex:1];
                        [enc setBuffer:b_ids offset:0 atIndex:2];
                        [enc setBuffer:b_xh offset:0 atIndex:3];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:5];
                        [enc setBuffer:b_inter_off offset:0 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(max_I / 128u, T * top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        Exl3MoeGroupedParams gp2{T, top_k, E, D_lat, max_I, 0u, 0.0f};
                        id<MTLComputePipelineState> pw2 = (T >= 16u) ? p_moe_w2_grp_var : p_moe_w2_gs_var;
                        [enc setComputePipelineState:pw2];
                        [enc setBuffer:b_xh offset:0 atIndex:0];
                        [enc setBuffer:b_exp_off offset:0 atIndex:1];
                        [enc setBuffer:b_sorted offset:0 atIndex:2];
                        [enc setBuffer:b_act offset:0 atIndex:3];
                        [enc setBuffer:b_act_cnt offset:0 atIndex:4];
                        [enc setBuffer:b_w2_b offset:0 atIndex:5];
                        [enc setBuffer:b_w2_svh offset:0 atIndex:6];
                        [enc setBuffer:b_pair offset:0 atIndex:7];
                        [enc setBytes:&gp2 length:sizeof(gp2) atIndex:8];
                        [enc setBuffer:b_bx2 offset:0 atIndex:9];
                        [enc setBuffer:b_w2_off offset:0 atIndex:10];
                        [enc setBuffer:b_inter_dim offset:0 atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake((D_lat + 127u) / 128u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_moe_down_bf16];
                        [enc setBuffer:b_pair offset:0 atIndex:0];
                        [enc setBuffer:b_ids offset:0 atIndex:1];
                        [enc setBuffer:b_wts offset:0 atIndex:2];
                        [enc setBuffer:b_out offset:0 atIndex:3];
                        [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(D_lat, 256u), 1, 1)];
                    }
                    [enc endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(cb));

                    const uint16_t* got = (const uint16_t*)b_out.contents;
                    float max_err = 0.0f;
                    for (uint32_t i = 0; i < T * D_lat; ++i) {
                        max_err = std::max(max_err, std::fabs(bf16_to_f32(got[i]) - h_ref_out[i]));
                    }
                    EXPECT_TRUE(max_err < 0.08f);
                    if (T == 1u) {
                        const float* p_got = (const float*)b_pair.contents;
                        float max_err_non_sk = 0.0f;
                        for (uint32_t d = 0; d < D_lat; ++d) {
                            float acc = h_wts[0] * p_got[d] + h_wts[1] * p_got[D_lat + d];
                            max_err_non_sk = std::max(max_err_non_sk, std::fabs(acc - h_ref_out[d]));
                        }
                        EXPECT_TRUE(max_err_non_sk < 0.08f);
                    }
                }
            }
        });
        run_test("nemochonk_grouped_small_moe_batch4_parity", []() {
            auto p_sort = g_ctx.pso("nc_moe_group_sort");
            auto p_w1s = g_ctx.pso("nc_mxfp4_expert_w1_grouped_small");
            auto p_w2s = g_ctx.pso("nc_mxfp4_expert_w2_grouped_small");
            auto p_red = g_ctx.pso("nc_moe_reduce_pairs");
            auto p_w1 = g_ctx.pso("nc_mxfp4_expert_w1_clamped_relu2");
            auto p_w2 = g_ctx.pso("nc_mxfp4_expert_w2_accum");
            EXPECT_TRUE(p_sort != nil && p_w1s != nil && p_w2s != nil && p_red != nil && p_w1 != nil && p_w2 != nil);

            const uint32_t E = 16u, K = 4u, D_lat = 128u, I = 256u;
            std::mt19937 rng(707u);
            std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
            std::uniform_int_distribution<int> nib_dist(0, 15);
            std::uniform_int_distribution<int> sc_dist(124, 129);

            std::vector<uint8_t> h_w1(E * I * (D_lat / 2u)), h_w1s(E * I * (D_lat / 32u));
            std::vector<uint8_t> h_w2(E * D_lat * (I / 2u)), h_w2s(E * D_lat * (I / 32u));
            for (auto& b : h_w1) b = (uint8_t)((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
            for (auto& b : h_w2) b = (uint8_t)((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
            for (auto& s : h_w1s) s = (uint8_t)sc_dist(rng);
            for (auto& s : h_w2s) s = (uint8_t)sc_dist(rng);

            auto bw1 = g_ctx.buf(h_w1.size(), h_w1.data());
            auto bw1s = g_ctx.buf(h_w1s.size(), h_w1s.data());
            auto bw2 = g_ctx.buf(h_w2.size(), h_w2.data());
            auto bw2s = g_ctx.buf(h_w2s.size(), h_w2s.data());

            for (uint32_t T : {2u, 4u, 6u}) {
                std::vector<uint16_t> h_lat(T * D_lat);
                for (auto& x : h_lat) x = f32_to_bf16(dist(rng));
                std::vector<int32_t> h_ids(T * K);
                std::vector<float> h_wts(T * K);
                for (uint32_t t = 0; t < T; ++t) {
                    h_ids[t * K + 0] = 0;
                    h_ids[t * K + 1] = (t < 3u) ? 1 : 2;
                    h_ids[t * K + 2] = (int32_t)(3u + (t % 2u));
                    h_ids[t * K + 3] = (int32_t)(6u + t);
                    for (uint32_t k = 0; k < K; ++k) h_wts[t * K + k] = 0.25f * (float)(k + 1u);
                }

                auto b_lat = g_ctx.buf(h_lat.size() * 2, h_lat.data());
                auto b_ids = g_ctx.buf(h_ids.size() * 4, h_ids.data());
                auto b_wts = g_ctx.buf(h_wts.size() * 4, h_wts.data());
                auto b_inter_ref = g_ctx.buf(T * K * I * 2);
                auto b_y_ref = g_ctx.buf(T * D_lat * 2);
                auto b_inter_grp = g_ctx.buf(T * K * I * 2);
                auto b_pair_grp = g_ctx.buf(T * K * D_lat * 4);
                auto b_y_grp = g_ctx.buf(T * D_lat * 2);
                auto b_off = g_ctx.buf((E + 1u) * 4);
                auto b_sp = g_ctx.buf(T * K * 4);
                auto b_act = g_ctx.buf(E * 4);
                auto b_cnt = g_ctx.buf(16);

                struct W1P { uint32_t T; uint32_t K; uint32_t I; uint32_t D_lat; float clamp_scale; } w1p{T, K, I, D_lat, 16.0f};
                struct W2P { uint32_t T; uint32_t K; uint32_t D_lat; uint32_t I; } w2p{T, K, D_lat, I};
                struct SortP { uint32_t T; uint32_t K; uint32_t E; } sortp{T, K, E};
                struct Gw1P { uint32_t T; uint32_t K; uint32_t E; uint32_t I; uint32_t D_lat; float clamp_scale; } gw1p{T, K, E, I, D_lat, 16.0f};
                struct Gw2P { uint32_t T; uint32_t K; uint32_t E; uint32_t D_lat; uint32_t I; } gw2p{T, K, E, D_lat, I};

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                [enc setComputePipelineState:p_w1];
                [enc setBuffer:b_lat offset:0 atIndex:0];
                [enc setBuffer:b_ids offset:0 atIndex:1];
                [enc setBuffer:bw1 offset:0 atIndex:2];
                [enc setBuffer:bw1s offset:0 atIndex:3];
                [enc setBuffer:b_inter_ref offset:0 atIndex:4];
                [enc setBytes:&w1p length:sizeof(w1p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, K, T) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_w2];
                [enc setBuffer:b_inter_ref offset:0 atIndex:0];
                [enc setBuffer:b_ids offset:0 atIndex:1];
                [enc setBuffer:b_wts offset:0 atIndex:2];
                [enc setBuffer:bw2 offset:0 atIndex:3];
                [enc setBuffer:bw2s offset:0 atIndex:4];
                [enc setBuffer:b_y_ref offset:0 atIndex:5];
                [enc setBytes:&w2p length:sizeof(w2p) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(D_lat, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_sort];
                [enc setBuffer:b_ids offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_sp offset:0 atIndex:2];
                [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_cnt offset:0 atIndex:4];
                [enc setBytes:&sortp length:sizeof(sortp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                uint32_t max_act = std::min(E, T * K);
                [enc setComputePipelineState:p_w1s];
                [enc setBuffer:b_lat offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_sp offset:0 atIndex:2];
                [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_cnt offset:0 atIndex:4];
                [enc setBuffer:bw1 offset:0 atIndex:5];
                [enc setBuffer:bw1s offset:0 atIndex:6];
                [enc setBuffer:b_inter_grp offset:0 atIndex:7];
                [enc setBytes:&gw1p length:sizeof(gw1p) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_w2s];
                [enc setBuffer:b_inter_grp offset:0 atIndex:0];
                [enc setBuffer:b_off offset:0 atIndex:1];
                [enc setBuffer:b_sp offset:0 atIndex:2];
                [enc setBuffer:b_act offset:0 atIndex:3];
                [enc setBuffer:b_cnt offset:0 atIndex:4];
                [enc setBuffer:b_wts offset:0 atIndex:5];
                [enc setBuffer:bw2 offset:0 atIndex:6];
                [enc setBuffer:bw2s offset:0 atIndex:7];
                [enc setBuffer:b_pair_grp offset:0 atIndex:8];
                [enc setBytes:&gw2p length:sizeof(gw2p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 15u) / 16u, max_act, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_red];
                [enc setBuffer:b_pair_grp offset:0 atIndex:0];
                [enc setBuffer:b_y_grp offset:0 atIndex:1];
                [enc setBytes:&w2p length:sizeof(w2p) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D_lat + 255u) / 256u, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* yr = (const uint16_t*)b_y_ref.contents;
                const uint16_t* yg = (const uint16_t*)b_y_grp.contents;
                for (uint32_t i = 0; i < T * D_lat; ++i) {
                    float a = bf16_to_f32(yr[i]);
                    float b = bf16_to_f32(yg[i]);
                    EXPECT_TRUE(std::fabs(a - b) <= 0.02f + 0.01f * std::fabs(a));
                }
            }
        });
        run_test("nemochonk_cross_slot_prefix_snapshot_blit_parity", []() {
            auto p_conv = g_ctx.pso("nc_gdp_qkvg_conv_split");
            auto p_rec = g_ctx.pso("nc_gdp_recurrence");
            auto p_kv = g_ctx.pso("nc_kv_fp8_cache_write");
            auto p_mqa = g_ctx.pso("nc_sparse_mqa_attn");
            auto p_df2_kv = g_ctx.pso("nc_df2_store_ring_kv");
            EXPECT_TRUE(p_conv != nil && p_rec != nil && p_kv != nil && p_mqa != nil && p_df2_kv != nil);

            const uint32_t T_pfx = 32u, blk_sz = 16u, n_blks = 2u, max_seq = 64u, n_slots = 2u;
            const uint32_t n_heads = 2u, dk = 128u, dv = 64u, num_h = 1u, conv_k = 4u;
            const uint32_t q_dim = n_heads * dk, k_dim = n_heads * num_h * dk, v_dim = n_heads * num_h * dv, g_dim = n_heads * dv;
            const uint32_t conv_dim = q_dim + k_dim + v_dim;
            const uint32_t total_qkvg = conv_dim + g_dim;
            const size_t conv_slot_b = (size_t)conv_dim * (size_t)(conv_k - 1u) * 2u;
            const size_t ssm_slot_b = (size_t)n_heads * (size_t)dv * (size_t)dk * 4u;
            const size_t kv_row_b = 528u;
            const size_t kv_slot_b = (size_t)max_seq * kv_row_b;
            const uint32_t df2_cap = 64u, df2_kv_dim = 64u;
            const size_t df2_slot_b = (size_t)df2_cap * (size_t)df2_kv_dim * 2u;

            std::mt19937 rng(909u);
            std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
            std::vector<uint16_t> h_qkvg((T_pfx + 1u) * total_qkvg);
            std::vector<uint16_t> h_cw(conv_dim * conv_k);
            std::vector<uint16_t> h_dec((T_pfx + 1u) * n_heads), h_beta((T_pfx + 1u) * n_heads * num_h);
            std::vector<float> h_alog(n_heads, -1.0f), h_dtb(n_heads, 0.1f);
            std::vector<uint16_t> h_dsa_k((T_pfx + 1u) * 256u), h_dsa_v((T_pfx + 1u) * 256u), h_dsa_q(4u * 256u);
            std::vector<uint16_t> h_df2_k(T_pfx * df2_kv_dim), h_df2_v(T_pfx * df2_kv_dim);
            for (auto& x : h_qkvg) x = f32_to_bf16(dist(rng));
            for (auto& x : h_cw) x = f32_to_bf16(dist(rng));
            for (auto& x : h_dec) x = f32_to_bf16(dist(rng));
            for (auto& x : h_beta) x = f32_to_bf16(dist(rng));
            for (auto& x : h_dsa_k) x = f32_to_bf16(dist(rng));
            for (auto& x : h_dsa_v) x = f32_to_bf16(dist(rng));
            for (auto& x : h_dsa_q) x = f32_to_bf16(dist(rng));
            for (auto& x : h_df2_k) x = f32_to_bf16(dist(rng));
            for (auto& x : h_df2_v) x = f32_to_bf16(dist(rng));

            auto b_qkvg = g_ctx.buf(h_qkvg.size() * 2, h_qkvg.data());
            auto b_cw = g_ctx.buf(h_cw.size() * 2, h_cw.data());
            auto b_dec = g_ctx.buf(h_dec.size() * 2, h_dec.data());
            auto b_beta = g_ctx.buf(h_beta.size() * 2, h_beta.data());
            auto b_alog = g_ctx.buf(h_alog.size() * 4, h_alog.data());
            auto b_dtb = g_ctx.buf(h_dtb.size() * 4, h_dtb.data());
            auto b_conv_st = g_ctx.buf(n_slots * conv_slot_b);
            auto b_ssm_st = g_ctx.buf(n_slots * ssm_slot_b);
            auto b_snap_conv = g_ctx.buf(conv_slot_b);
            auto b_snap_ssm = g_ctx.buf(ssm_slot_b);
            auto b_kv = g_ctx.buf(n_slots * kv_slot_b);
            auto b_kv_pool = g_ctx.buf(4u * blk_sz * kv_row_b);
            auto b_df2_k_cache = g_ctx.buf(n_slots * df2_slot_b);
            auto b_df2_v_cache = g_ctx.buf(n_slots * df2_slot_b);
            auto b_snap_df2_k = g_ctx.buf(df2_slot_b);
            auto b_snap_df2_v = g_ctx.buf(df2_slot_b);
            auto b_qc = g_ctx.buf(T_pfx * q_dim * 2);
            auto b_kc = g_ctx.buf(T_pfx * k_dim * 2);
            auto b_vc = g_ctx.buf(T_pfx * v_dim * 2);
            auto b_g = g_ctx.buf(T_pfx * g_dim * 2);
            auto b_out0 = g_ctx.buf(T_pfx * g_dim * 2);
            auto b_out1 = g_ctx.buf(g_dim * 2);
            auto b_dsa_k = g_ctx.buf(h_dsa_k.size() * 2, h_dsa_k.data());
            auto b_dsa_v = g_ctx.buf(h_dsa_v.size() * 2, h_dsa_v.data());
            auto b_dsa_q = g_ctx.buf(h_dsa_q.size() * 2, h_dsa_q.data());
            auto b_df2_k_in = g_ctx.buf(h_df2_k.size() * 2, h_df2_k.data());
            auto b_df2_v_in = g_ctx.buf(h_df2_v.size() * 2, h_df2_v.data());
            auto b_mqa0 = g_ctx.buf(4u * 256u * 2);
            auto b_mqa1 = g_ctx.buf(4u * 256u * 2);
            auto b_dummy = g_ctx.buf(16);
            std::vector<int32_t> h_topk(33);
            for (int i = 0; i < 33; ++i) h_topk[(size_t)i] = i;
            auto b_topk = g_ctx.buf(h_topk.size() * 4, h_topk.data());

            struct ConvP { uint32_t T, q_dim, k_dim, v_dim, g_dim, conv_k, save_ckpts, is_batch, slot_stride; };
            struct RecP { uint32_t T, n_heads, d_k, d_v, num_h, has_lb; float lb; uint32_t save_ckpts, is_batch, slot_stride; };
            struct KvP { uint32_t T, start_pos, use_dpos, is_batch, head_dim, slot_stride; float amax_floor; };
            struct MqaP { uint32_t T, n_heads, head_dim, topk, is_batch, slot_stride; float scale; };
            struct Df2KvP { uint32_t T, start_pos, kv_cap, kv_dim; };

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ConvP cp0{T_pfx, q_dim, k_dim, v_dim, g_dim, conv_k, 0u, 0u, 0u};
            [enc setComputePipelineState:p_conv];
            [enc setBuffer:b_qkvg offset:0 atIndex:0];
            [enc setBuffer:b_cw offset:0 atIndex:1];
            [enc setBuffer:b_conv_st offset:0 atIndex:2];
            [enc setBuffer:b_qc offset:0 atIndex:3];
            [enc setBuffer:b_kc offset:0 atIndex:4];
            [enc setBuffer:b_vc offset:0 atIndex:5];
            [enc setBuffer:b_g offset:0 atIndex:6];
            [enc setBuffer:b_dummy offset:0 atIndex:7];
            [enc setBuffer:b_dummy offset:0 atIndex:8];
            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((total_qkvg + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            RecP rp0{T_pfx, n_heads, dk, dv, num_h, 0u, 0.0f, 0u, 0u, 0u};
            [enc setComputePipelineState:p_rec];
            [enc setBuffer:b_qc offset:0 atIndex:0];
            [enc setBuffer:b_kc offset:0 atIndex:1];
            [enc setBuffer:b_vc offset:0 atIndex:2];
            [enc setBuffer:b_dec offset:0 atIndex:3];
            [enc setBuffer:b_beta offset:0 atIndex:4];
            [enc setBuffer:b_alog offset:0 atIndex:5];
            [enc setBuffer:b_dtb offset:0 atIndex:6];
            [enc setBuffer:b_ssm_st offset:0 atIndex:7];
            [enc setBuffer:b_out0 offset:0 atIndex:8];
            [enc setBuffer:b_dummy offset:0 atIndex:9];
            [enc setBuffer:b_dummy offset:0 atIndex:10];
            [enc setBytes:&rp0 length:sizeof(rp0) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            KvP kvp0{T_pfx, 0u, 0u, 0u, 256u, (uint32_t)kv_slot_b, 0.0f};
            [enc setComputePipelineState:p_kv];
            [enc setBuffer:b_dsa_k offset:0 atIndex:0];
            [enc setBuffer:b_dsa_v offset:0 atIndex:1];
            [enc setBuffer:b_kv offset:0 atIndex:2];
            [enc setBuffer:b_dummy offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4];
            [enc setBytes:&kvp0 length:sizeof(kvp0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(T_pfx, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            Df2KvP dfp{T_pfx, 0u, df2_cap, df2_kv_dim};
            [enc setComputePipelineState:p_df2_kv];
            [enc setBuffer:b_df2_k_in offset:0 atIndex:0];
            [enc setBuffer:b_df2_v_in offset:0 atIndex:1];
            [enc setBuffer:b_df2_k_cache offset:0 atIndex:2];
            [enc setBuffer:b_df2_v_cache offset:0 atIndex:3];
            [enc setBytes:&dfp length:sizeof(dfp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(T_pfx * df2_kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            const int32_t phys_blks[2] = {3, 1};
            const size_t blk_bytes = (size_t)blk_sz * kv_row_b;
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (uint32_t b = 0; b < n_blks; ++b) {
                [blit copyFromBuffer:b_kv sourceOffset:(size_t)b * blk_bytes
                            toBuffer:b_kv_pool destinationOffset:(size_t)phys_blks[b] * blk_bytes size:blk_bytes];
            }
            [blit copyFromBuffer:b_conv_st sourceOffset:0 toBuffer:b_snap_conv destinationOffset:0 size:conv_slot_b];
            [blit copyFromBuffer:b_ssm_st sourceOffset:0 toBuffer:b_snap_ssm destinationOffset:0 size:ssm_slot_b];
            [blit copyFromBuffer:b_df2_k_cache sourceOffset:0 toBuffer:b_snap_df2_k destinationOffset:0 size:df2_slot_b];
            [blit copyFromBuffer:b_df2_v_cache sourceOffset:0 toBuffer:b_snap_df2_v destinationOffset:0 size:df2_slot_b];
            for (uint32_t b = 0; b < n_blks; ++b) {
                [blit copyFromBuffer:b_kv_pool sourceOffset:(size_t)phys_blks[b] * blk_bytes
                            toBuffer:b_kv destinationOffset:kv_slot_b + (size_t)b * blk_bytes size:blk_bytes];
            }
            [blit copyFromBuffer:b_snap_conv sourceOffset:0 toBuffer:b_conv_st destinationOffset:conv_slot_b size:conv_slot_b];
            [blit copyFromBuffer:b_snap_ssm sourceOffset:0 toBuffer:b_ssm_st destinationOffset:ssm_slot_b size:ssm_slot_b];
            [blit copyFromBuffer:b_snap_df2_k sourceOffset:0 toBuffer:b_df2_k_cache destinationOffset:df2_slot_b size:df2_slot_b];
            [blit copyFromBuffer:b_snap_df2_v sourceOffset:0 toBuffer:b_df2_v_cache destinationOffset:df2_slot_b size:df2_slot_b];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
            for (uint32_t sl = 0; sl < 2u; ++sl) {
                ConvP cp1{1u, q_dim, k_dim, v_dim, g_dim, conv_k, 0u, 0u, 0u};
                [enc2 setComputePipelineState:p_conv];
                [enc2 setBuffer:b_qkvg offset:(size_t)T_pfx * total_qkvg * 2u atIndex:0];
                [enc2 setBuffer:b_cw offset:0 atIndex:1];
                [enc2 setBuffer:b_conv_st offset:(size_t)sl * conv_slot_b atIndex:2];
                [enc2 setBuffer:b_qc offset:0 atIndex:3];
                [enc2 setBuffer:b_kc offset:0 atIndex:4];
                [enc2 setBuffer:b_vc offset:0 atIndex:5];
                [enc2 setBuffer:b_g offset:0 atIndex:6];
                [enc2 setBuffer:b_dummy offset:0 atIndex:7];
                [enc2 setBuffer:b_dummy offset:0 atIndex:8];
                [enc2 setBytes:&cp1 length:sizeof(cp1) atIndex:9];
                [enc2 dispatchThreadgroups:MTLSizeMake((total_qkvg + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                RecP rp1{1u, n_heads, dk, dv, num_h, 0u, 0.0f, 0u, 0u, 0u};
                [enc2 setComputePipelineState:p_rec];
                [enc2 setBuffer:b_qc offset:0 atIndex:0];
                [enc2 setBuffer:b_kc offset:0 atIndex:1];
                [enc2 setBuffer:b_vc offset:0 atIndex:2];
                [enc2 setBuffer:b_dec offset:(size_t)T_pfx * n_heads * 2u atIndex:3];
                [enc2 setBuffer:b_beta offset:(size_t)T_pfx * n_heads * num_h * 2u atIndex:4];
                [enc2 setBuffer:b_alog offset:0 atIndex:5];
                [enc2 setBuffer:b_dtb offset:0 atIndex:6];
                [enc2 setBuffer:b_ssm_st offset:(size_t)sl * ssm_slot_b atIndex:7];
                [enc2 setBuffer:(sl == 0u ? b_out0 : b_out1) offset:0 atIndex:8];
                [enc2 setBuffer:b_dummy offset:0 atIndex:9];
                [enc2 setBuffer:b_dummy offset:0 atIndex:10];
                [enc2 setBytes:&rp1 length:sizeof(rp1) atIndex:11];
                [enc2 dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                KvP kvp1{1u, T_pfx, 0u, 0u, 256u, (uint32_t)kv_slot_b, 0.0f};
                [enc2 setComputePipelineState:p_kv];
                [enc2 setBuffer:b_dsa_k offset:(size_t)T_pfx * 256u * 2u atIndex:0];
                [enc2 setBuffer:b_dsa_v offset:(size_t)T_pfx * 256u * 2u atIndex:1];
                [enc2 setBuffer:b_kv offset:(size_t)sl * kv_slot_b atIndex:2];
                [enc2 setBuffer:b_dummy offset:0 atIndex:3];
                [enc2 setBuffer:b_dummy offset:0 atIndex:4];
                [enc2 setBytes:&kvp1 length:sizeof(kvp1) atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                MqaP mqp{1u, 4u, 256u, 33u, 0u, (uint32_t)kv_slot_b, 1.0f / 16.0f};
                [enc2 setComputePipelineState:p_mqa];
                [enc2 setBuffer:b_dsa_q offset:0 atIndex:0];
                [enc2 setBuffer:b_kv offset:(size_t)sl * kv_slot_b atIndex:1];
                [enc2 setBuffer:b_topk offset:0 atIndex:2];
                [enc2 setBuffer:(sl == 0u ? b_mqa0 : b_mqa1) offset:0 atIndex:3];
                [enc2 setBuffer:b_dummy offset:0 atIndex:4];
                [enc2 setBytes:&mqp length:sizeof(mqp) atIndex:5];
                [enc2 dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc2 endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            EXPECT_TRUE(std::memcmp(b_out0.contents, b_out1.contents, g_dim * 2u) == 0);
            EXPECT_TRUE(std::memcmp(b_mqa0.contents, b_mqa1.contents, 4u * 256u * 2u) == 0);
            EXPECT_TRUE(std::memcmp((const uint8_t*)b_df2_k_cache.contents,
                                    (const uint8_t*)b_df2_k_cache.contents + df2_slot_b, df2_slot_b) == 0);
            EXPECT_TRUE(std::memcmp((const uint8_t*)b_df2_v_cache.contents,
                                    (const uint8_t*)b_df2_v_cache.contents + df2_slot_b, df2_slot_b) == 0);
        });
        run_test("nemochonk_mtp_chain_accept_rollback_and_nvfp4", []() {
            id<MTLComputePipelineState> p_accept = g_ctx.pso("nc_mtp_greedy_accept_and_setup");
            id<MTLComputePipelineState> p_rb = g_ctx.pso("nc_gdp_rollback_from_device");
            id<MTLComputePipelineState> p_nvfp4 = g_ctx.pso("nc_nvfp4_linear_tiled");
            EXPECT_TRUE(p_accept != nil);
            EXPECT_TRUE(p_rb != nil);
            EXPECT_TRUE(p_nvfp4 != nil);
            if (!p_accept || !p_rb || !p_nvfp4) return;

            struct AcceptP { uint32_t T; uint32_t next_B; uint32_t D; };
            struct RbP { uint32_t T; uint32_t conv_elems; uint32_t ssm_elems; };
            struct LinP { uint32_t M; uint32_t N; uint32_t K; uint32_t out_fp32; uint32_t use_f32_scale; float clamp_relu2_scale; };

            const uint32_t T = 4u, next_B = 3u, D = 64u;
            id<MTLBuffer> b_tok = g_ctx.buf(T * 4u);
            id<MTLBuffer> b_arg = g_ctx.buf(T * 4u);
            id<MTLBuffer> b_pos = g_ctx.buf(4u);
            id<MTLBuffer> b_vh = g_ctx.buf(T * D * 2u);
            id<MTLBuffer> b_acc = g_ctx.buf(4u);
            id<MTLBuffer> b_emit = g_ctx.buf(4u);
            id<MTLBuffer> b_anc = g_ctx.buf(4u);
            id<MTLBuffer> b_mpos = g_ctx.buf(next_B * 4u);
            id<MTLBuffer> b_lh = g_ctx.buf(D * 2u);

            int32_t* tok = (int32_t*)b_tok.contents;
            int32_t* arg = (int32_t*)b_arg.contents;
            tok[0] = 10; tok[1] = 20; tok[2] = 30; tok[3] = 40;
            arg[0] = 20; arg[1] = 99; arg[2] = 77; arg[3] = 88;
            ((int32_t*)b_pos.contents)[0] = 100;
            uint16_t* vh = (uint16_t*)b_vh.contents;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < D; ++d) {
                    vh[t * D + d] = (uint16_t)(0x3F80u + t * 100u + d);
                }
            }

            const uint32_t conv_elems = 32u, ssm_elems = 48u;
            id<MTLBuffer> b_live_c = g_ctx.buf(conv_elems * 2u);
            id<MTLBuffer> b_ckpt_c = g_ctx.buf(T * conv_elems * 2u);
            id<MTLBuffer> b_live_s = g_ctx.buf(ssm_elems * 4u);
            id<MTLBuffer> b_ckpt_s = g_ctx.buf(T * ssm_elems * 4u);
            for (uint32_t i = 0; i < conv_elems; ++i) ((uint16_t*)b_live_c.contents)[i] = 0xBEEFu;
            for (uint32_t i = 0; i < ssm_elems; ++i) ((float*)b_live_s.contents)[i] = -999.0f;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t i = 0; i < conv_elems; ++i) ((uint16_t*)b_ckpt_c.contents)[t * conv_elems + i] = (uint16_t)(0x1000u + t * 64u + i);
                for (uint32_t i = 0; i < ssm_elems; ++i) ((float*)b_ckpt_s.contents)[t * ssm_elems + i] = (float)(t * 100u + i);
            }

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            AcceptP ap{T, next_B, D};
            [enc setComputePipelineState:p_accept];
            [enc setBuffer:b_tok offset:0 atIndex:0];
            [enc setBuffer:b_arg offset:0 atIndex:1];
            [enc setBuffer:b_pos offset:0 atIndex:2];
            [enc setBuffer:b_vh offset:0 atIndex:3];
            [enc setBuffer:b_acc offset:0 atIndex:4];
            [enc setBuffer:b_emit offset:0 atIndex:5];
            [enc setBuffer:b_anc offset:0 atIndex:6];
            [enc setBuffer:b_mpos offset:0 atIndex:7];
            [enc setBuffer:b_lh offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            RbP rp{T, conv_elems, ssm_elems};
            [enc setComputePipelineState:p_rb];
            [enc setBuffer:b_acc offset:0 atIndex:0];
            [enc setBuffer:b_live_c offset:0 atIndex:1];
            [enc setBuffer:b_ckpt_c offset:0 atIndex:2];
            [enc setBuffer:b_live_s offset:0 atIndex:3];
            [enc setBuffer:b_ckpt_s offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((std::max(conv_elems, ssm_elems) + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            EXPECT_TRUE(((int32_t*)b_acc.contents)[0] == 1);
            EXPECT_TRUE(((int32_t*)b_emit.contents)[0] == 2);
            EXPECT_TRUE(((int32_t*)b_anc.contents)[0] == 99);
            EXPECT_TRUE(((int32_t*)b_mpos.contents)[0] == 101);
            EXPECT_TRUE(((int32_t*)b_mpos.contents)[1] == 102);
            EXPECT_TRUE(((int32_t*)b_mpos.contents)[2] == 103);
            for (uint32_t d = 0; d < D; ++d) {
                EXPECT_TRUE(((uint16_t*)b_lh.contents)[d] == vh[1u * D + d]);
            }
            for (uint32_t i = 0; i < conv_elems; ++i) {
                EXPECT_TRUE(((uint16_t*)b_live_c.contents)[i] == (uint16_t)(0x1000u + 64u + i));
            }
            for (uint32_t i = 0; i < ssm_elems; ++i) {
                EXPECT_TRUE(std::fabs(((float*)b_live_s.contents)[i] - (float)(100u + i)) < 1e-6f);
            }

            arg[0] = 20; arg[1] = 30; arg[2] = 40; arg[3] = 55;
            for (uint32_t i = 0; i < conv_elems; ++i) ((uint16_t*)b_live_c.contents)[i] = 0xCAFEu;
            for (uint32_t i = 0; i < ssm_elems; ++i) ((float*)b_live_s.contents)[i] = 777.0f;
            cb = [g_ctx.q commandBuffer];
            enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_accept];
            [enc setBuffer:b_tok offset:0 atIndex:0];
            [enc setBuffer:b_arg offset:0 atIndex:1];
            [enc setBuffer:b_pos offset:0 atIndex:2];
            [enc setBuffer:b_vh offset:0 atIndex:3];
            [enc setBuffer:b_acc offset:0 atIndex:4];
            [enc setBuffer:b_emit offset:0 atIndex:5];
            [enc setBuffer:b_anc offset:0 atIndex:6];
            [enc setBuffer:b_mpos offset:0 atIndex:7];
            [enc setBuffer:b_lh offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:p_rb];
            [enc setBuffer:b_acc offset:0 atIndex:0];
            [enc setBuffer:b_live_c offset:0 atIndex:1];
            [enc setBuffer:b_ckpt_c offset:0 atIndex:2];
            [enc setBuffer:b_live_s offset:0 atIndex:3];
            [enc setBuffer:b_ckpt_s offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((std::max(conv_elems, ssm_elems) + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));
            EXPECT_TRUE(((int32_t*)b_acc.contents)[0] == 3);
            EXPECT_TRUE(((int32_t*)b_emit.contents)[0] == 4);
            EXPECT_TRUE(((int32_t*)b_anc.contents)[0] == 55);
            EXPECT_TRUE(((uint16_t*)b_live_c.contents)[0] == 0xCAFEu);
            EXPECT_TRUE(std::fabs(((float*)b_live_s.contents)[0] - 777.0f) < 1e-6f);

            const uint32_t M = 5u, N = 16u, K = 64u;
            id<MTLBuffer> b_x = g_ctx.buf(M * K * 2u);
            id<MTLBuffer> b_wp = g_ctx.buf(N * (K / 2u));
            id<MTLBuffer> b_ws = g_ctx.buf(N * (K / 16u));
            id<MTLBuffer> b_ybf = g_ctx.buf(M * N * 2u);
            id<MTLBuffer> b_yf32 = g_ctx.buf(M * N * 4u);
            std::vector<float> xf(M * K), wf(N * K);
            std::vector<uint16_t> xbf(M * K), wbf(N * K);
            for (uint32_t i = 0; i < M * K; ++i) {
                xf[i] = std::cos((float)i * 0.13f);
                uint32_t u = 0; std::memcpy(&u, &xf[i], 4);
                xbf[i] = (uint16_t)(u >> 16);
                u = (uint32_t)xbf[i] << 16; std::memcpy(&xf[i], &u, 4);
            }
            for (uint32_t i = 0; i < N * K; ++i) {
                wf[i] = std::sin((float)i * 0.07f) * 1.5f;
                uint32_t u = 0; std::memcpy(&u, &wf[i], 4);
                wbf[i] = (uint16_t)(u >> 16);
                u = (uint32_t)wbf[i] << 16; std::memcpy(&wf[i], &u, 4);
            }
            std::memcpy(b_x.contents, xbf.data(), M * K * 2u);
            static constexpr float kE2M1[16] = {
                0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
            };
            uint8_t* wp = (uint8_t*)b_wp.contents;
            uint8_t* ws = (uint8_t*)b_ws.contents;
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t blk = 0; blk < K / 16u; ++blk) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 16u; ++j) amax = std::max(amax, std::fabs(wf[n * K + blk * 16u + j]));
                    float sc = (amax > 0.0f) ? (amax / 6.0f) : 0.0f;
                    uint8_t sb = 0u;
                    if (sc > 0.0f) {
                        int exp = 0;
                        float mant = std::frexp(sc, &exp);
                        float m = mant * 2.0f;
                        int e = exp - 1 + 7;
                        if (e <= 0) {
                            int qm = (int)std::lround(sc * 512.0f);
                            sb = (uint8_t)std::clamp(qm, 1, 7);
                        } else if (e >= 15) {
                            sb = 0x7Eu;
                        } else {
                            int qm = (int)std::lround((m - 1.0f) * 8.0f);
                            if (qm >= 8) { qm = 0; ++e; }
                            sb = (e >= 15) ? 0x7Eu : (uint8_t)((e << 3) | (qm & 7));
                        }
                    }
                    ws[n * (K / 16u) + blk] = sb;
                    int e = (sb >> 3) & 0xF;
                    int m = sb & 0x7;
                    float sc_q = (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
                    float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                    for (uint32_t j = 0; j < 16u; j += 2u) {
                        auto q_nib = [&](float val) -> uint8_t {
                            float s = val * inv_sc;
                            uint8_t sign = (s < 0.0f) ? 8u : 0u;
                            float a = std::fabs(s);
                            uint8_t mag = 0u;
                            if (a >= 5.0f) mag = 7u;
                            else if (a >= 3.5f) mag = 6u;
                            else if (a >= 2.5f) mag = 5u;
                            else if (a >= 1.75f) mag = 4u;
                            else if (a >= 1.25f) mag = 3u;
                            else if (a >= 0.75f) mag = 2u;
                            else if (a >= 0.25f) mag = 1u;
                            return (uint8_t)(sign | mag);
                        };
                        uint8_t lo = q_nib(wf[n * K + blk * 16u + j]);
                        uint8_t hi = q_nib(wf[n * K + blk * 16u + j + 1u]);
                        wp[n * (K / 2u) + blk * 8u + (j >> 1u)] = (uint8_t)(lo | (hi << 4));
                    }
                }
            }
            cb = [g_ctx.q commandBuffer];
            enc = [cb computeCommandEncoder];
            LinP lp{M, N, K, 1u, 0u, 0.0f};
            [enc setComputePipelineState:p_nvfp4];
            [enc setBuffer:b_x offset:0 atIndex:0];
            [enc setBuffer:b_wp offset:0 atIndex:1];
            [enc setBuffer:b_ws offset:0 atIndex:2];
            [enc setBuffer:b_ybf offset:0 atIndex:3];
            [enc setBuffer:b_yf32 offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const float* yf = (const float*)b_yf32.contents;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (uint32_t blk = 0; blk < K / 16u; ++blk) {
                        uint8_t sb = ws[n * (K / 16u) + blk];
                        int e = (sb >> 3) & 0xF;
                        int mb = sb & 0x7;
                        float sc = (e == 0) ? std::ldexp((float)mb, -9) : std::ldexp(1.0f + (float)mb / 8.0f, e - 7);
                        for (uint32_t j = 0; j < 16u; ++j) {
                            uint8_t byte = wp[n * (K / 2u) + blk * 8u + (j >> 1u)];
                            uint8_t nib = (j & 1u) ? (byte >> 4) : (byte & 0xFu);
                            ref += xf[m * K + blk * 16u + j] * (kE2M1[nib] * sc);
                        }
                    }
                    EXPECT_TRUE(std::fabs(yf[m * N + n] - ref) < 1e-3f);
                }
            }
        });
        run_test("nemochonk_df2_block_attn_splitk_and_swa_wrap_parity", []() {
            auto p_ref = g_ctx.pso("nc_df2_block_attn");
            auto p_sk = g_ctx.pso("nc_df2_block_attn_splitk");
            auto p_red = g_ctx.pso("nc_df2_block_attn_reduce");
            struct RefP { uint32_t anchor_pos, B, cap, window_size, n_heads, n_kv_heads, head_dim; };
            struct SkP { uint32_t anchor_pos, B, cap, window_size, n_heads, n_kv_heads, head_dim, num_splits; };

            const uint32_t n_heads = 24u, n_kv = 8u, hd = 128u;
            const uint32_t kv_dim = n_kv * hd;
            const uint32_t q_dim = n_heads * hd;
            const uint32_t max_B = 16u, max_cap = 8192u, max_S = 16u;

            id<MTLBuffer> b_q = [g_ctx.dev newBufferWithLength:(size_t)max_B * q_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kb = [g_ctx.dev newBufferWithLength:(size_t)max_B * kv_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vb = [g_ctx.dev newBufferWithLength:(size_t)max_B * kv_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kc = [g_ctx.dev newBufferWithLength:(size_t)max_cap * kv_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vc = [g_ctx.dev newBufferWithLength:(size_t)max_cap * kv_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out_ref = [g_ctx.dev newBufferWithLength:(size_t)max_B * q_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out_sk = [g_ctx.dev newBufferWithLength:(size_t)max_B * q_dim * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_po = [g_ctx.dev newBufferWithLength:(size_t)max_S * max_B * q_dim * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pml = [g_ctx.dev newBufferWithLength:(size_t)max_S * max_B * n_heads * 2u * sizeof(float) options:MTLResourceStorageModeShared];

            auto fill_bf = [](id<MTLBuffer> buf, size_t n, uint32_t seed) {
                uint16_t* p = (uint16_t*)buf.contents;
                for (size_t i = 0; i < n; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    float v = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.4f;
                    p[i] = f32_to_bf16(v);
                }
            };
            fill_bf(b_q, (size_t)max_B * q_dim, 11u);
            fill_bf(b_kb, (size_t)max_B * kv_dim, 22u);
            fill_bf(b_vb, (size_t)max_B * kv_dim, 33u);
            fill_bf(b_kc, (size_t)max_cap * kv_dim, 44u);
            fill_bf(b_vc, (size_t)max_cap * kv_dim, 55u);

            struct Case { uint32_t apos, B, cap, win, S; };
            Case cases[3] = {
                {5000u, 4u, 4096u, 4096u, 8u},
                {8192u, 4u, 8192u, 0u, 16u},
                {6000u, 16u, 8192u, 0u, 12u}
            };
            for (const auto& c : cases) {
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                RefP rp{c.apos, c.B, c.cap, c.win, n_heads, n_kv, hd};
                [enc setComputePipelineState:p_ref];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_kb offset:0 atIndex:1];
                [enc setBuffer:b_vb offset:0 atIndex:2];
                [enc setBuffer:b_kc offset:0 atIndex:3];
                [enc setBuffer:b_vc offset:0 atIndex:4];
                [enc setBuffer:b_out_ref offset:0 atIndex:5];
                [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, c.B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                SkP sp{c.apos, c.B, c.cap, c.win, n_heads, n_kv, hd, c.S};
                [enc setComputePipelineState:p_sk];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_kc offset:0 atIndex:1];
                [enc setBuffer:b_vc offset:0 atIndex:2];
                [enc setBuffer:b_po offset:0 atIndex:3];
                [enc setBuffer:b_pml offset:0 atIndex:4];
                [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_kv, c.S, (c.B + 3u) / 4u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_red];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_kb offset:0 atIndex:1];
                [enc setBuffer:b_vb offset:0 atIndex:2];
                [enc setBuffer:b_po offset:0 atIndex:3];
                [enc setBuffer:b_pml offset:0 atIndex:4];
                [enc setBuffer:b_out_sk offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads, c.B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* o_ref = (const uint16_t*)b_out_ref.contents;
                const uint16_t* o_sk = (const uint16_t*)b_out_sk.contents;
                float max_err = 0.0f;
                for (size_t i = 0; i < (size_t)c.B * q_dim; ++i) {
                    max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_sk[i])));
                }
                EXPECT_TRUE(max_err < 2e-3f);
            }
        });
        run_test("nemochonk_sparse_mqa_splitk_and_radix_topk_parity", []() {
            auto p_mqa_ref = g_ctx.pso("nc_sparse_mqa_attn");
            auto p_mqa_sk = g_ctx.pso("nc_sparse_mqa_attn_splitk");
            auto p_mqa_red = g_ctx.pso("nc_sparse_mqa_attn_reduce");
            auto p_topk = g_ctx.pso("nc_indexer_select_topk");

            struct MqaRefP { uint32_t T, n_heads, head_dim, topk, is_batch, slot_stride; float scale; };
            struct MqaSkP { uint32_t T, n_heads, head_dim, topk, is_batch, slot_stride; float scale; uint32_t num_splits; };
            struct TopkP { uint32_t T, start_pos, use_dpos, is_batch, topk, max_seq; };

            const uint32_t T = 4u, n_heads = 16u, hd = 256u, topk = 2048u, seq_len = 8192u, S = 8u;
            id<MTLBuffer> b_q = [g_ctx.dev newBufferWithLength:(size_t)T * n_heads * hd * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_kv = [g_ctx.dev newBufferWithLength:(size_t)seq_len * 528u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_idx = [g_ctx.dev newBufferWithLength:(size_t)T * topk * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_ref = [g_ctx.dev newBufferWithLength:(size_t)T * n_heads * hd * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_o_sk = [g_ctx.dev newBufferWithLength:(size_t)T * n_heads * hd * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_po = [g_ctx.dev newBufferWithLength:(size_t)S * T * n_heads * hd * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pml = [g_ctx.dev newBufferWithLength:(size_t)S * T * n_heads * 2u * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_dummy = [g_ctx.dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc = [g_ctx.dev newBufferWithLength:(size_t)T * seq_len * 4u options:MTLResourceStorageModeShared];

            uint32_t seed = 777u;
            uint16_t* qp = (uint16_t*)b_q.contents;
            for (size_t i = 0; i < (size_t)T * n_heads * hd; ++i) {
                seed = seed * 1664525u + 1013904223u;
                qp[i] = f32_to_bf16(((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.5f);
            }
            uint8_t* kvp = (uint8_t*)b_kv.contents;
            for (uint32_t r = 0; r < seq_len; ++r) {
                uint8_t* row = kvp + (size_t)r * 528u;
                for (uint32_t j = 0; j < 512u; ++j) {
                    seed = seed * 1664525u + 1013904223u;
                    row[j] = (uint8_t)((seed >> 24) & 0x3Eu);
                }
                float* sc = (float*)(row + 512u);
                sc[0] = 0.02f; sc[1] = 0.02f; sc[2] = 0.02f; sc[3] = 0.02f;
            }
            float* scp = (float*)b_sc.contents;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t j = 0; j < seq_len; ++j) {
                    seed = seed * 1664525u + 1013904223u;
                    scp[(size_t)t * seq_len + j] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 20.0f;
                }
            }

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            TopkP tkp{T, seq_len - T, 0u, 0u, topk, seq_len};
            [enc setComputePipelineState:p_topk];
            [enc setBuffer:b_sc offset:0 atIndex:0];
            [enc setBuffer:b_idx offset:0 atIndex:1];
            [enc setBuffer:b_dummy offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MqaRefP mrp{T, n_heads, hd, topk, 0u, seq_len * 528u, 0.0625f};
            [enc setComputePipelineState:p_mqa_ref];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_kv offset:0 atIndex:1];
            [enc setBuffer:b_idx offset:0 atIndex:2];
            [enc setBuffer:b_o_ref offset:0 atIndex:3];
            [enc setBuffer:b_dummy offset:0 atIndex:4];
            [enc setBytes:&mrp length:sizeof(mrp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            MqaSkP msp{T, n_heads, hd, topk, 0u, seq_len * 528u, 0.0625f, S};
            [enc setComputePipelineState:p_mqa_sk];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_kv offset:0 atIndex:1];
            [enc setBuffer:b_idx offset:0 atIndex:2];
            [enc setBuffer:b_po offset:0 atIndex:3];
            [enc setBuffer:b_pml offset:0 atIndex:4];
            [enc setBuffer:b_dummy offset:0 atIndex:5];
            [enc setBytes:&msp length:sizeof(msp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(S, T, (n_heads + 15u) / 16u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_mqa_red];
            [enc setBuffer:b_po offset:0 atIndex:0];
            [enc setBuffer:b_pml offset:0 atIndex:1];
            [enc setBuffer:b_o_sk offset:0 atIndex:2];
            [enc setBytes:&msp length:sizeof(msp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const int* idxp = (const int*)b_idx.contents;
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t sl = (seq_len - T) + t + 1u;
                std::vector<float> sorted_sc(scp + (size_t)t * seq_len, scp + (size_t)t * seq_len + sl);
                std::nth_element(sorted_sc.begin(), sorted_sc.begin() + topk - 1, sorted_sc.end(), std::greater<float>());
                const float kth = sorted_sc[topk - 1];
                std::vector<uint8_t> seen(sl, 0);
                for (uint32_t k = 0; k < topk; ++k) {
                    int id = idxp[(size_t)t * topk + k];
                    EXPECT_TRUE(id >= 0 && (uint32_t)id < sl);
                    EXPECT_TRUE(seen[(size_t)id] == 0);
                    seen[(size_t)id] = 1;
                    EXPECT_TRUE(scp[(size_t)t * seq_len + (size_t)id] >= kth);
                }
            }

            const uint16_t* o_ref = (const uint16_t*)b_o_ref.contents;
            const uint16_t* o_sk = (const uint16_t*)b_o_sk.contents;
            float max_err = 0.0f;
            for (size_t i = 0; i < (size_t)T * n_heads * hd; ++i) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(o_ref[i]) - bf16_to_f32(o_sk[i])));
            }
            EXPECT_TRUE(max_err < 2e-3f);
        });
        run_test("nemochonk_dflash2_select_path_gpu_parity", []() {
            auto p_sel = g_ctx.pso("nc_df2_select_path");
            EXPECT_TRUE(p_sel != nil);

            struct NcDf2SelectPathParamsTest {
                int32_t anchor_tok;
                uint32_t nd;
                uint32_t rank;
                uint32_t cand_k;
                uint32_t has_selector;
                uint32_t write_q;
                float inv_temp;
                float top_p;
                int32_t top_k;
                float min_p;
                float softcap;
                float u[16];
            };
            static_assert(sizeof(ink::DraftTokenDist) == 136, "DraftTokenDist layout mismatch");

            const int nd = 4;
            const int rank = 256;
            const int cand_k = 32;
            const int vocab = 256;
            const int32_t anchor_tok = 17;

            std::mt19937 rng(20261222u);
            std::uniform_real_distribution<float> ldist(-4.0f, 6.0f);
            std::uniform_real_distribution<float> cbdist(-0.15f, 0.15f);

            std::vector<float> h_top_v((size_t)nd * (size_t)cand_k);
            std::vector<int32_t> h_top_i((size_t)nd * (size_t)cand_k);
            std::vector<uint16_t> h_sel((size_t)nd * (size_t)rank);
            std::vector<uint16_t> h_pred_cb((size_t)vocab * (size_t)rank);
            std::vector<uint16_t> h_succ_cb((size_t)vocab * (size_t)rank);
            for (int p = 0; p < nd; ++p) {
                for (int k = 0; k < cand_k; ++k) {
                    h_top_v[(size_t)p * (size_t)cand_k + (size_t)k] = ldist(rng) + (k == 0 ? 2.5f : 0.0f);
                    h_top_i[(size_t)p * (size_t)cand_k + (size_t)k] = (p * 37 + k * 7 + 3) % vocab;
                }
            }
            for (auto& x : h_sel) x = f32_to_bf16(cbdist(rng));
            for (auto& x : h_pred_cb) x = f32_to_bf16(cbdist(rng));
            for (auto& x : h_succ_cb) x = f32_to_bf16(cbdist(rng));

            auto b_top_v = g_ctx.buf(h_top_v.size() * sizeof(float), h_top_v.data());
            auto b_top_i = g_ctx.buf(h_top_i.size() * sizeof(int32_t), h_top_i.data());
            auto b_h_sel = g_ctx.buf(h_sel.size() * sizeof(uint16_t), h_sel.data());
            auto b_pred = g_ctx.buf(h_pred_cb.size() * sizeof(uint16_t), h_pred_cb.data());
            auto b_succ = g_ctx.buf(h_succ_cb.size() * sizeof(uint16_t), h_succ_cb.data());
            auto b_out_tok = g_ctx.buf((size_t)nd * sizeof(int32_t));
            auto b_out_q = g_ctx.buf((size_t)nd * sizeof(ink::DraftTokenDist));

            auto run_case = [&](float inv_temp, float top_p, int32_t top_k, float min_p, float softcap, bool use_sel, const float u_vals[4]) {
                ink::DFlash2SelectParams sp{};
                sp.inv_temp = inv_temp;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.min_p = min_p;
                sp.softcap = softcap;
                for (int i = 0; i < 4; ++i) sp.u[i] = u_vals[i];

                int32_t ref_tok[4] = {};
                ink::DraftTokenDist ref_q[4] = {};
                ink::dflash2_select_path_host(
                    anchor_tok, h_top_v.data(), h_top_i.data(),
                    use_sel ? h_sel.data() : nullptr,
                    use_sel ? h_pred_cb.data() : nullptr,
                    use_sel ? h_succ_cb.data() : nullptr,
                    nd, use_sel ? rank : 0, cand_k, ref_tok, ref_q, nullptr, &sp);

                NcDf2SelectPathParamsTest gp{};
                gp.anchor_tok = anchor_tok;
                gp.nd = (uint32_t)nd;
                gp.rank = (uint32_t)(use_sel ? rank : 0);
                gp.cand_k = (uint32_t)cand_k;
                gp.has_selector = use_sel ? 1u : 0u;
                gp.write_q = 1u;
                gp.inv_temp = inv_temp;
                gp.top_p = top_p;
                gp.top_k = top_k;
                gp.min_p = min_p;
                gp.softcap = softcap;
                for (int i = 0; i < 4; ++i) gp.u[i] = u_vals[i];

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_sel];
                [enc setBuffer:b_top_v offset:0 atIndex:0];
                [enc setBuffer:b_top_i offset:0 atIndex:1];
                [enc setBuffer:b_h_sel offset:0 atIndex:2];
                [enc setBuffer:b_pred offset:0 atIndex:3];
                [enc setBuffer:b_succ offset:0 atIndex:4];
                [enc setBuffer:b_out_tok offset:0 atIndex:5];
                [enc setBuffer:b_out_q offset:0 atIndex:6];
                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const int32_t* gpu_tok = (const int32_t*)b_out_tok.contents;
                const ink::DraftTokenDist* gpu_q = (const ink::DraftTokenDist*)b_out_q.contents;
                for (int p = 0; p < nd; ++p) {
                    EXPECT_TRUE(gpu_tok[p] == ref_tok[p]);
                    EXPECT_TRUE(gpu_q[p].count == ref_q[p].count);
                    EXPECT_TRUE(std::fabs(gpu_q[p].pre_conf - ref_q[p].pre_conf) < 1e-4f);
                    for (int k = 0; k < ref_q[p].count; ++k) {
                        EXPECT_TRUE(gpu_q[p].ids[k] == ref_q[p].ids[k]);
                        EXPECT_TRUE(std::fabs(gpu_q[p].probs[k] - ref_q[p].probs[k]) < 1e-4f);
                    }
                }
            };

            const float u0[4] = {0.13f, 0.71f, 0.42f, 0.89f};
            const float u1[4] = {0.01f, 0.99f, 0.50f, 0.25f};
            run_case(0.0f, 1.0f, 0, 0.0f, 0.0f, true, u0);
            run_case(1.0f, 0.92f, 12, 0.005f, 30.0f, true, u0);
            run_case(1.0f / 0.7f, 0.95f, 0, 0.02f, 0.0f, true, u1);
            run_case(1.0f / 0.8f, 0.90f, 8, 0.01f, 0.0f, false, u0);
        });
        run_test("nemochonk_dflash2_async_fused_rollback_kv_commit_and_snapshot_safety", []() {
            auto p_kv = g_ctx.pso("nc_df2_store_ring_kv");
            auto p_attn = g_ctx.pso("nc_df2_block_attn");
            EXPECT_TRUE(p_kv != nil && p_attn != nil);

            const uint32_t H = 4u, KVH = 2u, HD = 128u, cap = 32u, B = 2u;
            const uint32_t kv_dim = KVH * HD;
            const uint32_t q_dim = H * HD;
            const size_t state_bytes = 256u * sizeof(float);
            const size_t kv_slot_bytes = (size_t)cap * (size_t)kv_dim * 2u;

            std::mt19937 rng(777u);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
            std::vector<float> h_ckpt(4u * 256u);
            for (auto& x : h_ckpt) x = dist(rng);
            std::vector<uint16_t> h_k_in(3u * kv_dim), h_v_in(3u * kv_dim);
            std::vector<uint16_t> h_qb(B * q_dim), h_kb(B * kv_dim), h_vb(B * kv_dim);
            for (auto& x : h_k_in) x = f32_to_bf16(dist(rng));
            for (auto& x : h_v_in) x = f32_to_bf16(dist(rng));
            for (auto& x : h_qb) x = f32_to_bf16(dist(rng));
            for (auto& x : h_kb) x = f32_to_bf16(dist(rng));
            for (auto& x : h_vb) x = f32_to_bf16(dist(rng));

            auto b_ckpt = g_ctx.buf(h_ckpt.size() * sizeof(float), h_ckpt.data());
            auto b_live_async = g_ctx.buf(state_bytes);
            auto b_live_sync = g_ctx.buf(state_bytes);
            auto b_snap_state = g_ctx.buf(state_bytes);
            auto b_k_in = g_ctx.buf(h_k_in.size() * 2u, h_k_in.data());
            auto b_v_in = g_ctx.buf(h_v_in.size() * 2u, h_v_in.data());
            auto b_kc_async = g_ctx.buf(kv_slot_bytes);
            auto b_vc_async = g_ctx.buf(kv_slot_bytes);
            auto b_kc_sync = g_ctx.buf(kv_slot_bytes);
            auto b_vc_sync = g_ctx.buf(kv_slot_bytes);
            auto b_snap_kc = g_ctx.buf(kv_slot_bytes);
            auto b_snap_vc = g_ctx.buf(kv_slot_bytes);
            auto b_qb = g_ctx.buf(h_qb.size() * 2u, h_qb.data());
            auto b_kb = g_ctx.buf(h_kb.size() * 2u, h_kb.data());
            auto b_vb = g_ctx.buf(h_vb.size() * 2u, h_vb.data());
            auto b_out_async = g_ctx.buf(B * q_dim * 2u);
            auto b_out_sync = g_ctx.buf(B * q_dim * 2u);

            struct RingP { uint32_t T, start_pos, kv_cap, kv_dim; };
            struct AttnP { uint32_t anchor_pos, B, kv_cap, window_size, n_heads, n_kv_heads, head_dim; };
            RingP rp{2u, 0u, cap, kv_dim};
            AttnP ap{2u, B, cap, 0u, H, KVH, HD};

            {
                id<MTLCommandBuffer> cb1 = [g_ctx.q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb1 blitCommandEncoder];
                [bl copyFromBuffer:b_ckpt sourceOffset:state_bytes toBuffer:b_live_sync destinationOffset:0 size:state_bytes];
                [bl endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb1));

                id<MTLCommandBuffer> cb2 = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                [enc setComputePipelineState:p_kv];
                [enc setBuffer:b_k_in offset:0 atIndex:0];
                [enc setBuffer:b_v_in offset:0 atIndex:1];
                [enc setBuffer:b_kc_sync offset:0 atIndex:2];
                [enc setBuffer:b_vc_sync offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(rp.T * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb2));

                id<MTLCommandBuffer> cb3 = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
                [enc3 setComputePipelineState:p_attn];
                [enc3 setBuffer:b_qb offset:0 atIndex:0];
                [enc3 setBuffer:b_kb offset:0 atIndex:1];
                [enc3 setBuffer:b_vb offset:0 atIndex:2];
                [enc3 setBuffer:b_kc_sync offset:0 atIndex:3];
                [enc3 setBuffer:b_vc_sync offset:0 atIndex:4];
                [enc3 setBuffer:b_out_sync offset:0 atIndex:5];
                [enc3 setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc3 dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc3 endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb3));
            }

            {
                id<MTLCommandBuffer> cb_fused = [g_ctx.q commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb_fused blitCommandEncoder];
                [bl copyFromBuffer:b_ckpt sourceOffset:state_bytes toBuffer:b_live_async destinationOffset:0 size:state_bytes];
                [bl endEncoding];
                id<MTLComputeCommandEncoder> enc = [cb_fused computeCommandEncoder];
                [enc setComputePipelineState:p_kv];
                [enc setBuffer:b_k_in offset:0 atIndex:0];
                [enc setBuffer:b_v_in offset:0 atIndex:1];
                [enc setBuffer:b_kc_async offset:0 atIndex:2];
                [enc setBuffer:b_vc_async offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(rp.T * kv_dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb_fused commit];

                id<MTLCommandBuffer> cb_draft = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc_d = [cb_draft computeCommandEncoder];
                [enc_d setComputePipelineState:p_attn];
                [enc_d setBuffer:b_qb offset:0 atIndex:0];
                [enc_d setBuffer:b_kb offset:0 atIndex:1];
                [enc_d setBuffer:b_vb offset:0 atIndex:2];
                [enc_d setBuffer:b_kc_async offset:0 atIndex:3];
                [enc_d setBuffer:b_vc_async offset:0 atIndex:4];
                [enc_d setBuffer:b_out_async offset:0 atIndex:5];
                [enc_d setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc_d dispatchThreadgroups:MTLSizeMake(H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc_d endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb_draft));
                EXPECT_TRUE(cb_fused.error == nil);

                id<MTLCommandBuffer> cb_snap = [g_ctx.q commandBuffer];
                id<MTLBlitCommandEncoder> bl_s = [cb_snap blitCommandEncoder];
                [bl_s copyFromBuffer:b_live_async sourceOffset:0 toBuffer:b_snap_state destinationOffset:0 size:state_bytes];
                [bl_s copyFromBuffer:b_kc_async sourceOffset:0 toBuffer:b_snap_kc destinationOffset:0 size:kv_slot_bytes];
                [bl_s copyFromBuffer:b_vc_async sourceOffset:0 toBuffer:b_snap_vc destinationOffset:0 size:kv_slot_bytes];
                [bl_s endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb_snap));

                std::memset(b_live_async.contents, 0, state_bytes);
                std::memset(b_kc_async.contents, 0, kv_slot_bytes);
                std::memset(b_vc_async.contents, 0, kv_slot_bytes);

                id<MTLCommandBuffer> cb_rest = [g_ctx.q commandBuffer];
                id<MTLBlitCommandEncoder> bl_r = [cb_rest blitCommandEncoder];
                [bl_r copyFromBuffer:b_snap_state sourceOffset:0 toBuffer:b_live_async destinationOffset:0 size:state_bytes];
                [bl_r copyFromBuffer:b_snap_kc sourceOffset:0 toBuffer:b_kc_async destinationOffset:0 size:kv_slot_bytes];
                [bl_r copyFromBuffer:b_snap_vc sourceOffset:0 toBuffer:b_vc_async destinationOffset:0 size:kv_slot_bytes];
                [bl_r endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb_rest));
            }

            EXPECT_TRUE(std::memcmp(b_live_async.contents, b_live_sync.contents, state_bytes) == 0);
            EXPECT_TRUE(std::memcmp(b_out_async.contents, b_out_sync.contents, B * q_dim * 2u) == 0);
            EXPECT_TRUE(std::memcmp(b_kc_async.contents, b_kc_sync.contents, kv_slot_bytes) == 0);
            EXPECT_TRUE(std::memcmp(b_vc_async.contents, b_vc_sync.contents, kv_slot_bytes) == 0);
        });
        run_test("nemochonk_mtp_q4_shortlist_and_eagle3_taps_parity", []() {
            auto p_q4 = g_ctx.pso("nc_q4_linear_f32");
            auto p_tap = g_ctx.pso("nc_eagle3_pack_tap_unit_rmsnorm_bf16");
            auto p_hcat = g_ctx.pso("nc_eagle3_build_hcat_bf16");
            auto p_map = g_ctx.pso("nc_map_ids_i32");
            EXPECT_TRUE(p_q4 != nil && p_tap != nil && p_hcat != nil && p_map != nil);

            struct Q4P { uint32_t M, N, K; };
            struct TapP { uint32_t T, D, tap_slot; float eps; };
            struct HcatP { uint32_t T, D; float eps; };
            struct MapP { uint32_t count; };

            std::mt19937 rng(4242u);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            const uint32_t N = 64u, K = 256u;
            std::vector<uint8_t> h_q4((size_t)N * (K / 2u));
            std::vector<uint16_t> h_sc((size_t)N * (K / 32u));
            for (uint32_t r = 0; r < N; ++r) {
                std::vector<uint16_t> row_bf16(K);
                for (uint32_t c = 0; c < K; ++c) row_bf16[c] = ink::nemochonk_f32_to_bf16_rn(nd(rng));
                ink::nemochonk_quantize_bf16_row_to_q4(row_bf16.data(), (int)K, h_q4.data() + (size_t)r * (K / 2u), h_sc.data() + (size_t)r * (K / 32u));
            }
            auto b_q4 = g_ctx.buf(h_q4.size(), h_q4.data());
            auto b_sc = g_ctx.buf(h_sc.size() * 2u, h_sc.data());

            for (uint32_t M : {1u, 3u}) {
                std::vector<uint16_t> h_x((size_t)M * K);
                std::vector<float> h_xf((size_t)M * K);
                for (size_t i = 0; i < h_x.size(); ++i) {
                    h_x[i] = ink::nemochonk_f32_to_bf16_rn(nd(rng));
                    h_xf[i] = ink::nemochonk_bf16_to_f32(h_x[i]);
                }
                auto b_x = g_ctx.buf(h_x.size() * 2u, h_x.data());
                auto b_y = g_ctx.buf((size_t)M * N * 4u);
                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                Q4P qp{M, N, K};
                [enc setComputePipelineState:p_q4];
                [enc setBuffer:b_x offset:0 atIndex:0];
                [enc setBuffer:b_q4 offset:0 atIndex:1];
                [enc setBuffer:b_sc offset:0 atIndex:2];
                [enc setBuffer:b_y offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
                const float* gy = (const float*)b_y.contents;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t r = 0; r < N; ++r) {
                        float ref = ink::nemochonk_q4_row_dot_f32(h_q4.data() + (size_t)r * (K / 2u), h_sc.data() + (size_t)r * (K / 32u), h_xf.data() + (size_t)m * K, (int)K);
                        EXPECT_TRUE(std::fabs(gy[(size_t)m * N + r] - ref) < 1e-3f);
                    }
                }
            }

            const uint32_t T = 2u, D = 128u;
            const float eps = 1e-5f;
            std::vector<uint16_t> h_s0(T * D), h_s1(T * D), h_hf(T * D);
            for (size_t i = 0; i < (size_t)T * D; ++i) {
                h_s0[i] = ink::nemochonk_f32_to_bf16_rn(nd(rng));
                h_s1[i] = ink::nemochonk_f32_to_bf16_rn(nd(rng));
                h_hf[i] = ink::nemochonk_f32_to_bf16_rn(nd(rng));
            }
            auto b_s0 = g_ctx.buf(h_s0.size() * 2u, h_s0.data());
            auto b_s1 = g_ctx.buf(h_s1.size() * 2u, h_s1.data());
            auto b_hf = g_ctx.buf(h_hf.size() * 2u, h_hf.data());
            auto b_taps = g_ctx.buf((size_t)T * 3u * D * 2u);
            auto b_hcat = g_ctx.buf((size_t)T * 3u * D * 2u);

            std::vector<int32_t> h_ids = {2, 0, 3, 1};
            std::vector<int32_t> h_lut = {100, 200, 300, 400};
            auto b_ids = g_ctx.buf(h_ids.size() * 4u, h_ids.data());
            auto b_lut = g_ctx.buf(h_lut.size() * 4u, h_lut.data());

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            TapP tp0{T, D, 0u, eps};
            [enc setComputePipelineState:p_tap];
            [enc setBuffer:b_s0 offset:0 atIndex:0];
            [enc setBuffer:b_taps offset:0 atIndex:1];
            [enc setBytes:&tp0 length:sizeof(tp0) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            TapP tp1{T, D, 1u, eps};
            [enc setBuffer:b_s1 offset:0 atIndex:0];
            [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            HcatP hp{T, D, eps};
            [enc setComputePipelineState:p_hcat];
            [enc setBuffer:b_taps offset:0 atIndex:0];
            [enc setBuffer:b_hf offset:0 atIndex:1];
            [enc setBuffer:b_hcat offset:0 atIndex:2];
            [enc setBytes:&hp length:sizeof(hp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            MapP mp{4u};
            [enc setComputePipelineState:p_map];
            [enc setBuffer:b_ids offset:0 atIndex:0];
            [enc setBuffer:b_lut offset:0 atIndex:1];
            [enc setBytes:&mp length:sizeof(mp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            const uint16_t* gh = (const uint16_t*)b_hcat.contents;
            for (uint32_t t = 0; t < T; ++t) {
                std::vector<uint16_t> u0(D), u1(D), ref_cat(3u * D);
                ink::nemochonk_eagle3_unit_rmsnorm_bf16(h_s0.data() + t * D, u0.data(), (int)D, eps);
                ink::nemochonk_eagle3_unit_rmsnorm_bf16(h_s1.data() + t * D, u1.data(), (int)D, eps);
                ink::nemochonk_eagle3_build_hcat_bf16(u0.data(), u1.data(), h_hf.data() + t * D, ref_cat.data(), (int)D, eps);
                for (uint32_t i = 0; i < 3u * D; ++i) {
                    float a = ink::nemochonk_bf16_to_f32(gh[(size_t)t * 3u * D + i]);
                    float b = ink::nemochonk_bf16_to_f32(ref_cat[i]);
                    EXPECT_TRUE(std::fabs(a - b) < 2e-2f);
                }
            }
            const int32_t* gids = (const int32_t*)b_ids.contents;
            EXPECT_TRUE(gids[0] == 300);
            EXPECT_TRUE(gids[1] == 100);
            EXPECT_TRUE(gids[2] == 400);
            EXPECT_TRUE(gids[3] == 200);
        });
        run_test("nemochonk_elastic_decode_tap_ring_gpu", []() {
            struct TapP { uint32_t T; uint32_t D; uint32_t tap_slot; float eps; };
            struct HcatP { uint32_t T; uint32_t D; float eps; };
            struct PushP { uint32_t B; uint32_t D; uint32_t has_3tap; uint32_t ring_cap; };
            struct ExtP { uint32_t N; uint32_t D; uint32_t ring_start; uint32_t has_3tap; };

            auto p_tap = g_ctx.pso("nc_eagle3_pack_tap_unit_rmsnorm_bf16");
            auto p_hcat = g_ctx.pso("nc_eagle3_build_hcat_bf16");
            auto p_push = g_ctx.pso("nc_mtp_tap_ring_push_batch");
            auto p_ext = g_ctx.pso("nc_mtp_tap_ring_extract_h");
            EXPECT_TRUE(p_push != nil);
            EXPECT_TRUE(p_ext != nil);
            if (!p_push || !p_ext) return;

            const uint32_t D = 64u;
            const uint32_t max_slots = 4u;
            const uint32_t ring_cap = 64u;
            const float eps = 1e-5f;

            auto b_ring3 = g_ctx.buf((size_t)max_slots * ring_cap * 3u * D * 2u);
            std::memset(b_ring3.contents, 0, b_ring3.length);

            const uint32_t B = 4u;
            auto b_s0 = g_ctx.buf((size_t)B * D * 2u);
            auto b_s1 = g_ctx.buf((size_t)B * D * 2u);
            auto b_hf = g_ctx.buf((size_t)B * D * 2u);
            auto b_taps = g_ctx.buf((size_t)B * 3u * D * 2u);
            auto b_slots = g_ctx.buf((size_t)B * sizeof(int32_t));
            auto b_widx = g_ctx.buf((size_t)B * sizeof(int32_t));

            std::vector<std::vector<uint16_t>> ref_s0(10), ref_s1(10), ref_hf(10);
            for (int step = 0; step < 10; ++step) {
                const int widx = (60 + step) % (int)ring_cap;
                uint16_t* p0 = (uint16_t*)b_s0.contents;
                uint16_t* p1 = (uint16_t*)b_s1.contents;
                uint16_t* pf = (uint16_t*)b_hf.contents;
                for (uint32_t b = 0; b < B; ++b) {
                    for (uint32_t d = 0; d < D; ++d) {
                        float v0 = 0.05f * (float)(((step * 7 + (int)b * 3 + (int)d) % 19) - 9);
                        float v1 = 0.06f * (float)(((step * 5 + (int)b * 11 + (int)d) % 17) - 8);
                        float vf = 0.07f * (float)(((step * 13 + (int)b * 2 + (int)d) % 23) - 11);
                        p0[b * D + d] = ink::nemochonk_f32_to_bf16_rn(v0);
                        p1[b * D + d] = ink::nemochonk_f32_to_bf16_rn(v1);
                        pf[b * D + d] = ink::nemochonk_f32_to_bf16_rn(vf);
                    }
                }
                ref_s0[(size_t)step].assign(p0 + 2u * D, p0 + 3u * D);
                ref_s1[(size_t)step].assign(p1 + 2u * D, p1 + 3u * D);
                ref_hf[(size_t)step].assign(pf + 2u * D, pf + 3u * D);

                int32_t h_sl[4] = {0, 1, 2, 3};
                int32_t h_wi[4] = {step, -1, widx, step};
                std::memcpy(b_slots.contents, h_sl, sizeof(h_sl));
                std::memcpy(b_widx.contents, h_wi, sizeof(h_wi));

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                TapP tp0{B, D, 0u, eps};
                [enc setComputePipelineState:p_tap];
                [enc setBuffer:b_s0 offset:0 atIndex:0];
                [enc setBuffer:b_taps offset:0 atIndex:1];
                [enc setBytes:&tp0 length:sizeof(tp0) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                TapP tp1{B, D, 1u, eps};
                [enc setBuffer:b_s1 offset:0 atIndex:0];
                [enc setBytes:&tp1 length:sizeof(tp1) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                PushP pp{B, D, 1u, ring_cap};
                [enc setComputePipelineState:p_push];
                [enc setBuffer:b_taps offset:0 atIndex:0];
                [enc setBuffer:b_hf offset:0 atIndex:1];
                [enc setBuffer:b_ring3 offset:0 atIndex:2];
                [enc setBuffer:b_slots offset:0 atIndex:3];
                [enc setBuffer:b_widx offset:0 atIndex:4];
                [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));
            }

            const uint16_t* slot1_ptr = (const uint16_t*)b_ring3.contents + (size_t)1u * ring_cap * 3u * D;
            for (size_t i = 0; i < (size_t)ring_cap * 3u * D; ++i) {
                EXPECT_TRUE(slot1_ptr[i] == 0u);
            }

            const size_t slot2_byte_off = (size_t)2u * ring_cap * 3u * D * 2u;
            const int seg_starts[2] = {60, 0};
            const int seg_lens[2] = {4, 6};
            int step_cursor = 0;
            for (int seg = 0; seg < 2; ++seg) {
                const uint32_t N = (uint32_t)seg_lens[seg];
                const uint32_t rstart = (uint32_t)seg_starts[seg];
                auto b_out_h = g_ctx.buf((size_t)N * D * 2u);
                auto b_hcat = g_ctx.buf((size_t)N * 3u * D * 2u);

                id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ExtP ep{N, D, rstart, 1u};
                [enc setComputePipelineState:p_ext];
                [enc setBuffer:b_ring3 offset:slot2_byte_off atIndex:0];
                [enc setBuffer:b_out_h offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                HcatP hp{N, D, eps};
                [enc setComputePipelineState:p_hcat];
                [enc setBuffer:b_ring3 offset:slot2_byte_off + (size_t)rstart * 3u * D * 2u atIndex:0];
                [enc setBuffer:b_out_h offset:0 atIndex:1];
                [enc setBuffer:b_hcat offset:0 atIndex:2];
                [enc setBytes:&hp length:sizeof(hp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(cb));

                const uint16_t* gh = (const uint16_t*)b_hcat.contents;
                for (uint32_t i = 0; i < N; ++i) {
                    std::vector<uint16_t> u0(D), u1(D), ref_cat(3u * D);
                    ink::nemochonk_eagle3_unit_rmsnorm_bf16(ref_s0[(size_t)step_cursor].data(), u0.data(), (int)D, eps);
                    ink::nemochonk_eagle3_unit_rmsnorm_bf16(ref_s1[(size_t)step_cursor].data(), u1.data(), (int)D, eps);
                    ink::nemochonk_eagle3_build_hcat_bf16(u0.data(), u1.data(), ref_hf[(size_t)step_cursor].data(), ref_cat.data(), (int)D, eps);
                    for (uint32_t j = 0; j < 3u * D; ++j) {
                        float a = ink::nemochonk_bf16_to_f32(gh[(size_t)i * 3u * D + j]);
                        float b = ink::nemochonk_bf16_to_f32(ref_cat[j]);
                        EXPECT_TRUE(std::fabs(a - b) < 2e-2f);
                    }
                    ++step_cursor;
                }
            }
        });
        run_test("nemochonk_elastic_decode_ragged_gdp_conv_and_recurrence_gpu", []() {
            struct ConvP {
                uint32_t T; uint32_t q_dim; uint32_t k_dim; uint32_t v_dim; uint32_t g_dim;
                uint32_t K; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride;
            };
            struct ConvRaggedP {
                uint32_t B; uint32_t q_dim; uint32_t k_dim; uint32_t v_dim; uint32_t g_dim;
                uint32_t K; uint32_t save_ckpts; uint32_t slot_stride; uint32_t ckpt_slot_stride;
                uint32_t ckpt_width;
            };
            struct RecP {
                uint32_t T; uint32_t n_heads; uint32_t d_k; uint32_t d_v; uint32_t num_h;
                uint32_t has_lb; float lb; uint32_t save_ckpts; uint32_t is_batch; uint32_t slot_stride;
            };
            struct RecRaggedP {
                uint32_t B; uint32_t n_heads; uint32_t d_k; uint32_t d_v; uint32_t num_h;
                uint32_t has_lb; float lb; uint32_t save_ckpts; uint32_t slot_stride;
                uint32_t ckpt_slot_stride; uint32_t ckpt_width;
            };

            auto p_conv = g_ctx.pso("nc_gdp_qkvg_conv_split");
            auto p_conv_rag = g_ctx.pso("nc_gdp_qkvg_conv_split_ragged_batch");
            auto p_rec = g_ctx.pso("nc_gdp_recurrence");
            auto p_rec_rag = g_ctx.pso("nc_gdp_recurrence_ragged_batch");
            EXPECT_TRUE(p_conv_rag != nil);
            EXPECT_TRUE(p_rec_rag != nil);
            if (!p_conv_rag || !p_rec_rag) return;

            const uint32_t B = 4u;
            const uint32_t max_slots = 4u;
            const uint32_t ckpt_width = 4u;
            const int32_t h_slots[4] = {0, 1, 2, 3};
            const int32_t h_lens[4] = {4, 1, 2, 1};
            const int32_t h_offs[4] = {0, 4, 5, 7};
            const uint32_t total_rows = 8u;
            const int32_t emitted[4] = {2, 1, 1, 1};

            const uint32_t n_heads = 2u;
            const uint32_t d_k = 128u;
            const uint32_t d_v = 64u;
            const uint32_t num_h = 2u;
            const uint32_t K = 4u;
            const uint32_t state_len = K - 1u;
            const uint32_t q_dim = n_heads * d_k;
            const uint32_t k_dim = n_heads * num_h * d_k;
            const uint32_t v_dim = n_heads * num_h * d_v;
            const uint32_t g_dim = n_heads * d_v;
            const uint32_t conv_dim = q_dim + k_dim + v_dim;
            const uint32_t total_dim = conv_dim + g_dim;
            const uint32_t conv_slot_elems = conv_dim * state_len;
            const uint32_t ssm_slot_elems = n_heads * d_v * d_k;

            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

            std::vector<uint16_t> h_qkvg((size_t)total_rows * total_dim);
            std::vector<uint16_t> h_wconv((size_t)conv_dim * K);
            std::vector<uint16_t> h_conv_init((size_t)max_slots * conv_slot_elems);
            std::vector<uint16_t> h_decay((size_t)total_rows * n_heads);
            std::vector<uint16_t> h_beta((size_t)total_rows * n_heads * num_h);
            std::vector<float> h_alog(n_heads, -0.5f);
            std::vector<float> h_dtbias(n_heads, 0.1f);
            std::vector<float> h_ssm_init((size_t)max_slots * ssm_slot_elems);

            for (auto& x : h_qkvg) x = ink::nemochonk_f32_to_bf16_rn(dist(rng));
            for (auto& x : h_wconv) x = ink::nemochonk_f32_to_bf16_rn(dist(rng));
            for (auto& x : h_conv_init) x = ink::nemochonk_f32_to_bf16_rn(dist(rng));
            for (auto& x : h_decay) x = ink::nemochonk_f32_to_bf16_rn(dist(rng));
            for (auto& x : h_beta) x = ink::nemochonk_f32_to_bf16_rn(dist(rng));
            for (auto& x : h_ssm_init) x = dist(rng);

            auto b_qkvg = g_ctx.buf(h_qkvg.size() * 2u, h_qkvg.data());
            auto b_wconv = g_ctx.buf(h_wconv.size() * 2u, h_wconv.data());
            auto b_decay = g_ctx.buf(h_decay.size() * 2u, h_decay.data());
            auto b_beta = g_ctx.buf(h_beta.size() * 2u, h_beta.data());
            auto b_alog = g_ctx.buf(h_alog.size() * 4u, h_alog.data());
            auto b_dtbias = g_ctx.buf(h_dtbias.size() * 4u, h_dtbias.data());
            auto b_slots = g_ctx.buf(sizeof(h_slots), h_slots);
            auto b_offs = g_ctx.buf(sizeof(h_offs), h_offs);
            auto b_lens = g_ctx.buf(sizeof(h_lens), h_lens);

            auto b_conv_st = g_ctx.buf(h_conv_init.size() * 2u, h_conv_init.data());
            auto b_conv_ck = g_ctx.buf((size_t)max_slots * ckpt_width * conv_slot_elems * 2u);
            auto b_ssm_st = g_ctx.buf(h_ssm_init.size() * 4u, h_ssm_init.data());
            auto b_ssm_ck = g_ctx.buf((size_t)max_slots * ckpt_width * ssm_slot_elems * 4u);
            auto b_q_out = g_ctx.buf((size_t)total_rows * q_dim * 2u);
            auto b_k_out = g_ctx.buf((size_t)total_rows * k_dim * 2u);
            auto b_v_out = g_ctx.buf((size_t)total_rows * v_dim * 2u);
            auto b_g_out = g_ctx.buf((size_t)total_rows * g_dim * 2u);
            auto b_attn_out = g_ctx.buf((size_t)total_rows * n_heads * d_v * 2u);

            id<MTLCommandBuffer> cb = [g_ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            ConvRaggedP crp{B, q_dim, k_dim, v_dim, g_dim, K, 1u, conv_slot_elems, ckpt_width * conv_slot_elems, ckpt_width};
            [enc setComputePipelineState:p_conv_rag];
            [enc setBuffer:b_qkvg offset:0 atIndex:0];
            [enc setBuffer:b_wconv offset:0 atIndex:1];
            [enc setBuffer:b_conv_st offset:0 atIndex:2];
            [enc setBuffer:b_q_out offset:0 atIndex:3];
            [enc setBuffer:b_k_out offset:0 atIndex:4];
            [enc setBuffer:b_v_out offset:0 atIndex:5];
            [enc setBuffer:b_g_out offset:0 atIndex:6];
            [enc setBuffer:b_conv_ck offset:0 atIndex:7];
            [enc setBuffer:b_slots offset:0 atIndex:8];
            [enc setBuffer:b_offs offset:0 atIndex:9];
            [enc setBuffer:b_lens offset:0 atIndex:10];
            [enc setBytes:&crp length:sizeof(crp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((total_dim + 255u) / 256u, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            RecRaggedP rrp{B, n_heads, d_k, d_v, num_h, 0u, 0.0f, 1u, ssm_slot_elems, ckpt_width * ssm_slot_elems, ckpt_width};
            [enc setComputePipelineState:p_rec_rag];
            [enc setBuffer:b_q_out offset:0 atIndex:0];
            [enc setBuffer:b_k_out offset:0 atIndex:1];
            [enc setBuffer:b_v_out offset:0 atIndex:2];
            [enc setBuffer:b_decay offset:0 atIndex:3];
            [enc setBuffer:b_beta offset:0 atIndex:4];
            [enc setBuffer:b_alog offset:0 atIndex:5];
            [enc setBuffer:b_dtbias offset:0 atIndex:6];
            [enc setBuffer:b_ssm_st offset:0 atIndex:7];
            [enc setBuffer:b_attn_out offset:0 atIndex:8];
            [enc setBuffer:b_ssm_ck offset:0 atIndex:9];
            [enc setBuffer:b_slots offset:0 atIndex:10];
            [enc setBuffer:b_offs offset:0 atIndex:11];
            [enc setBuffer:b_lens offset:0 atIndex:12];
            [enc setBytes:&rrp length:sizeof(rrp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, B, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc endEncoding];
            EXPECT_TRUE(g_ctx.run_cb(cb));

            auto b_dummy = g_ctx.buf(64u);
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t L = (uint32_t)h_lens[b];
                const uint32_t off = (uint32_t)h_offs[b];
                const uint32_t em = (uint32_t)emitted[b];

                auto r_conv = g_ctx.buf((size_t)conv_slot_elems * 2u, h_conv_init.data() + (size_t)b * conv_slot_elems);
                auto r_ssm = g_ctx.buf((size_t)ssm_slot_elems * 4u, h_ssm_init.data() + (size_t)b * ssm_slot_elems);
                auto r_q = g_ctx.buf((size_t)L * q_dim * 2u);
                auto r_k = g_ctx.buf((size_t)L * k_dim * 2u);
                auto r_v = g_ctx.buf((size_t)L * v_dim * 2u);
                auto r_g = g_ctx.buf((size_t)L * g_dim * 2u);
                auto r_out = g_ctx.buf((size_t)L * n_heads * d_v * 2u);

                id<MTLCommandBuffer> rcb = [g_ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> renc = [rcb computeCommandEncoder];
                ConvP cp{L, q_dim, k_dim, v_dim, g_dim, K, 0u, 0u, 0u};
                [renc setComputePipelineState:p_conv];
                [renc setBuffer:b_qkvg offset:(size_t)off * total_dim * 2u atIndex:0];
                [renc setBuffer:b_wconv offset:0 atIndex:1];
                [renc setBuffer:r_conv offset:0 atIndex:2];
                [renc setBuffer:r_q offset:0 atIndex:3];
                [renc setBuffer:r_k offset:0 atIndex:4];
                [renc setBuffer:r_v offset:0 atIndex:5];
                [renc setBuffer:r_g offset:0 atIndex:6];
                [renc setBuffer:b_dummy offset:0 atIndex:7];
                [renc setBuffer:b_dummy offset:0 atIndex:8];
                [renc setBytes:&cp length:sizeof(cp) atIndex:9];
                [renc dispatchThreadgroups:MTLSizeMake((total_dim + 255u) / 256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                RecP rp{L, n_heads, d_k, d_v, num_h, 0u, 0.0f, 0u, 0u, 0u};
                [renc setComputePipelineState:p_rec];
                [renc setBuffer:r_q offset:0 atIndex:0];
                [renc setBuffer:r_k offset:0 atIndex:1];
                [renc setBuffer:r_v offset:0 atIndex:2];
                [renc setBuffer:b_decay offset:(size_t)off * n_heads * 2u atIndex:3];
                [renc setBuffer:b_beta offset:(size_t)off * n_heads * num_h * 2u atIndex:4];
                [renc setBuffer:b_alog offset:0 atIndex:5];
                [renc setBuffer:b_dtbias offset:0 atIndex:6];
                [renc setBuffer:r_ssm offset:0 atIndex:7];
                [renc setBuffer:r_out offset:0 atIndex:8];
                [renc setBuffer:b_dummy offset:0 atIndex:9];
                [renc setBuffer:b_dummy offset:0 atIndex:10];
                [renc setBytes:&rp length:sizeof(rp) atIndex:11];
                [renc dispatchThreadgroups:MTLSizeMake(n_heads, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [renc endEncoding];
                EXPECT_TRUE(g_ctx.run_cb(rcb));

                const uint16_t* got_o = (const uint16_t*)b_attn_out.contents + (size_t)off * n_heads * d_v;
                const uint16_t* ref_o = (const uint16_t*)r_out.contents;
                for (size_t i = 0; i < (size_t)L * n_heads * d_v; ++i) {
                    EXPECT_TRUE(got_o[i] == ref_o[i]);
                }

                if (em < L) {
                    auto e_conv = g_ctx.buf((size_t)conv_slot_elems * 2u, h_conv_init.data() + (size_t)b * conv_slot_elems);
                    auto e_ssm = g_ctx.buf((size_t)ssm_slot_elems * 4u, h_ssm_init.data() + (size_t)b * ssm_slot_elems);
                    auto e_q = g_ctx.buf((size_t)em * q_dim * 2u);
                    auto e_k = g_ctx.buf((size_t)em * k_dim * 2u);
                    auto e_v = g_ctx.buf((size_t)em * v_dim * 2u);
                    auto e_g = g_ctx.buf((size_t)em * g_dim * 2u);
                    auto e_out = g_ctx.buf((size_t)em * n_heads * d_v * 2u);

                    id<MTLCommandBuffer> ecb = [g_ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> eenc = [ecb computeCommandEncoder];
                    ConvP ecp{em, q_dim, k_dim, v_dim, g_dim, K, 0u, 0u, 0u};
                    [eenc setComputePipelineState:p_conv];
                    [eenc setBuffer:b_qkvg offset:(size_t)off * total_dim * 2u atIndex:0];
                    [eenc setBuffer:b_wconv offset:0 atIndex:1];
                    [eenc setBuffer:e_conv offset:0 atIndex:2];
                    [eenc setBuffer:e_q offset:0 atIndex:3];
                    [eenc setBuffer:e_k offset:0 atIndex:4];
                    [eenc setBuffer:e_v offset:0 atIndex:5];
                    [eenc setBuffer:e_g offset:0 atIndex:6];
                    [eenc setBuffer:b_dummy offset:0 atIndex:7];
                    [eenc setBuffer:b_dummy offset:0 atIndex:8];
                    [eenc setBytes:&ecp length:sizeof(ecp) atIndex:9];
                    [eenc dispatchThreadgroups:MTLSizeMake((total_dim + 255u) / 256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                    RecP erp{em, n_heads, d_k, d_v, num_h, 0u, 0.0f, 0u, 0u, 0u};
                    [eenc setComputePipelineState:p_rec];
                    [eenc setBuffer:e_q offset:0 atIndex:0];
                    [eenc setBuffer:e_k offset:0 atIndex:1];
                    [eenc setBuffer:e_v offset:0 atIndex:2];
                    [eenc setBuffer:b_decay offset:(size_t)off * n_heads * 2u atIndex:3];
                    [eenc setBuffer:b_beta offset:(size_t)off * n_heads * num_h * 2u atIndex:4];
                    [eenc setBuffer:b_alog offset:0 atIndex:5];
                    [eenc setBuffer:b_dtbias offset:0 atIndex:6];
                    [eenc setBuffer:e_ssm offset:0 atIndex:7];
                    [eenc setBuffer:e_out offset:0 atIndex:8];
                    [eenc setBuffer:b_dummy offset:0 atIndex:9];
                    [eenc setBuffer:b_dummy offset:0 atIndex:10];
                    [eenc setBytes:&erp length:sizeof(erp) atIndex:11];
                    [eenc dispatchThreadgroups:MTLSizeMake(n_heads, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    [eenc endEncoding];
                    EXPECT_TRUE(g_ctx.run_cb(ecb));

                    const uint16_t* ck_c = (const uint16_t*)b_conv_ck.contents + ((size_t)b * ckpt_width + (size_t)(em - 1u)) * conv_slot_elems;
                    const uint16_t* ref_c = (const uint16_t*)e_conv.contents;
                    for (size_t i = 0; i < conv_slot_elems; ++i) {
                        EXPECT_TRUE(ck_c[i] == ref_c[i]);
                    }
                    const float* ck_s = (const float*)b_ssm_ck.contents + ((size_t)b * ckpt_width + (size_t)(em - 1u)) * ssm_slot_elems;
                    const float* ref_s = (const float*)e_ssm.contents;
                    for (size_t i = 0; i < ssm_slot_elems; ++i) {
                        EXPECT_TRUE(std::fabs(ck_s[i] - ref_s[i]) < 1e-5f);
                    }
                }
            }
        });
        printf("Metal kernel tests: %d passed, %d failed\n", g_passed, g_failed);
        return g_failed == 0 ? 0 : 1;
    }
}
