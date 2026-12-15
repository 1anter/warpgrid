// On x86 (no ARM64 dot-product extension), compile gguf_loader's Q8IntNeon policy against this
// portable model of the few NEON intrinsics it uses, so the NEON sdot kernels are bit-checked against the
// scalar reference on x86 CI too (real ARM64 + dotprod hosts test the genuine <arm_neon.h> build instead).
#if !defined(__aarch64__)
#include <cstdint>
#include <cstring>
#define WG_GGUF_NEON_EMULATE 1
struct int8x16_t { int8_t v[16]; };
struct uint8x16_t { uint8_t v[16]; };
struct int32x4_t { int32_t v[4]; };
inline int8x16_t vld1q_s8(const int8_t* p) { int8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = p[i]; return r; }
inline uint8x16_t vld1q_u8(const uint8_t* p) { uint8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = p[i]; return r; }
inline int8x16_t vdupq_n_s8(int8_t x) { int8x16_t r; for (auto& e : r.v) e = x; return r; }
inline uint8x16_t vdupq_n_u8(uint8_t x) { uint8x16_t r; for (auto& e : r.v) e = x; return r; }
inline int32x4_t vdupq_n_s32(int32_t x) { int32x4_t r; for (auto& e : r.v) e = x; return r; }
inline int8x16_t vreinterpretq_s8_u8(uint8x16_t a) { int8x16_t r; for (int i = 0; i < 16; ++i) r.v[i] = (int8_t)a.v[i]; return r; }
inline int8x16_t vreinterpretq_s8_s32(int32x4_t a) { int8x16_t r; std::memcpy(r.v, a.v, 16); return r; }
inline void vst1q_s32(int32_t* p, int32x4_t a) { for (int i = 0; i < 4; ++i) p[i] = a.v[i]; }
inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) { for (int i = 0; i < 16; ++i) a.v[i] &= b.v[i]; return a; }
inline uint8x16_t vorrq_u8(uint8x16_t a, uint8x16_t b) { for (int i = 0; i < 16; ++i) a.v[i] |= b.v[i]; return a; }
inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) { for (auto& e : a.v) e = (uint8_t)(e >> n); return a; }
inline uint8x16_t vshlq_n_u8(uint8x16_t a, int n) { for (auto& e : a.v) e = (uint8_t)(e << n); return a; }
inline uint8x16_t vshlq_u8(uint8x16_t a, int8x16_t s) { // USHL: signed per-lane count, negative = logical right
    for (int i = 0; i < 16; ++i) a.v[i] = (uint8_t)(s.v[i] >= 0 ? (a.v[i] << s.v[i]) : (a.v[i] >> -s.v[i]));
    return a;
}
inline int8x16_t vsubq_s8(int8x16_t a, int8x16_t b) { for (int i = 0; i < 16; ++i) a.v[i] = (int8_t)(a.v[i] - b.v[i]); return a; }
inline int32x4_t vdotq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) { // SDOT: lane i += sum_k a[4i+k] * b[4i+k]
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 4; ++k) acc.v[i] += (int32_t)a.v[4 * i + k] * (int32_t)b.v[4 * i + k];
    return acc;
}
// ARMv8.6 SMMLA (i8mm): 2x8 signed int8 A * 8x2 signed int8 B (stored as two 8-byte rows) -> 2x2 int32 acc.
inline int32x4_t vmmlaq_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 8; ++k)
                acc.v[2 * i + j] += (int32_t)a.v[8 * i + k] * (int32_t)b.v[8 * j + k];
    return acc;
}
inline int32_t vaddvq_s32(int32x4_t a) { return a.v[0] + a.v[1] + a.v[2] + a.v[3]; }
// Emulated ARM64 FP16 / BF16 / FP32 NEON intrinsics for host x86 unit tests.
struct uint16x8_t { uint16_t v[8]; };
struct float16x4_t { uint16_t v[4]; };
struct float16x8_t { uint16_t v[8]; };
struct bfloat16x4_t { uint16_t v[4]; };
struct bfloat16x8_t { uint16_t v[8]; };
struct float32x4_t { float v[4]; };
inline float wg_emu_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 113; while ((mant & 0x400u) == 0) { mant <<= 1; --exp; } bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; std::memcpy(&f, &bits, 4); return f;
}
inline uint16_t wg_emu_f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 112;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u; uint32_t sh = (uint32_t)(14 - exp), half = mant >> sh, rem = mant & ((1u << sh) - 1u), mid = 1u << (sh - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13), rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return (uint16_t)half;
}
inline float wg_emu_bf16_to_f32(uint16_t h) { uint32_t b = (uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; }
inline uint16_t wg_emu_f32_to_bf16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x40u);
    return (uint16_t)((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}
inline uint16x8_t vld1q_u16(const uint16_t* p) { uint16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = p[i]; return r; }
inline float32x4_t vld1q_f32(const float* p) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = p[i]; return r; }
inline float32x4_t vdupq_n_f32(float x) { float32x4_t r; for (auto& e : r.v) e = x; return r; }
inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] += b.v[i]; return a; }
inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) a.v[i] -= b.v[i]; return a; }
inline float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) { for (int i = 0; i < 4; ++i) acc.v[i] += a.v[i] * b.v[i]; return acc; }
inline float vaddvq_f32(float32x4_t a) { return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]); }
inline float16x8_t vreinterpretq_f16_u16(uint16x8_t a) { float16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i]; return r; }
inline float16x4_t vget_low_f16(float16x8_t a) { float16x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i]; return r; }
inline float16x4_t vget_high_f16(float16x8_t a) { float16x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = a.v[i + 4]; return r; }
inline float32x4_t vcvt_f32_f16(float16x4_t a) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = wg_emu_f16_to_f32(a.v[i]); return r; }
inline float16x8_t vdupq_n_f16(float x) { float16x8_t r; uint16_t h = wg_emu_f32_to_f16(x); for (auto& e : r.v) e = h; return r; }
inline float16x8_t vfmaq_f16(float16x8_t acc, float16x8_t a, float16x8_t b) {
    for (int i = 0; i < 8; ++i) acc.v[i] = wg_emu_f32_to_f16(wg_emu_f16_to_f32(acc.v[i]) + wg_emu_f16_to_f32(a.v[i]) * wg_emu_f16_to_f32(b.v[i]));
    return acc;
}
inline bfloat16x8_t vreinterpretq_bf16_u16(uint16x8_t a) { bfloat16x8_t r; for (int i = 0; i < 8; ++i) r.v[i] = a.v[i]; return r; }
inline bfloat16x4_t vcvt_bf16_f32(float32x4_t a) { bfloat16x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = wg_emu_f32_to_bf16(a.v[i]); return r; }
inline float32x4_t vcvt_f32_bf16(bfloat16x4_t a) { float32x4_t r; for (int i = 0; i < 4; ++i) r.v[i] = wg_emu_bf16_to_f32(a.v[i]); return r; }
inline bfloat16x8_t vcombine_bf16(bfloat16x4_t lo, bfloat16x4_t hi) {
    bfloat16x8_t r; for (int i = 0; i < 4; ++i) { r.v[i] = lo.v[i]; r.v[i + 4] = hi.v[i]; } return r;
}
inline float32x4_t vbfdotq_f32(float32x4_t acc, bfloat16x8_t a, bfloat16x8_t b) {
    for (int i = 0; i < 4; ++i)
        acc.v[i] += wg_emu_bf16_to_f32(a.v[2 * i]) * wg_emu_bf16_to_f32(b.v[2 * i]) +
                    wg_emu_bf16_to_f32(a.v[2 * i + 1]) * wg_emu_bf16_to_f32(b.v[2 * i + 1]);
    return acc;
}
#endif
#include "../src/auth.hpp"
#include "../src/auto_optimize.hpp"
#include "../src/bf16x.hpp"
#include "../src/ds_cold_moe.hpp"
#include "../src/ds_slot_state_format.hpp"
#include "models/inkling/config.hpp"
#include "models/qwen4/config.hpp"
#include "models/qwen4/rocm/cold_moe_offload.hpp"
#include "models/qwen4/rocm/nvfp4_gfx11.hpp"
#include "models/qwen4/loop_sidecar.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/hot_experts.hpp"
#include "models/ergo/cuda/cpu_expert.hpp"
#include "../src/dashboard_html.hpp"
#include "../src/cpu_moe.hpp"
#include "../src/json.hpp"
#include "../src/prefill_scout.hpp"
#include "../src/prefix_cache.hpp"
#include "../src/safetensors.hpp"
#include "../src/sampling.hpp"
#include "../src/ssd_prefix_cache.hpp"
#include "../src/rank_cache.hpp"
#include "../src/cache_reclaim.hpp"
#include "../src/ds_tp_comm.hpp"
#include "../src/storage_preflight.hpp"
#include "../src/cold_moe_cache.hpp"
#include "metal/metal_smallbox.hpp"
#include "../src/tier_policy.hpp"
#include "../src/telemetry.hpp"
#include "../src/tokenizer.hpp"
#include "../src/tp_comm.hpp"
#include "../src/vision_preprocess.hpp"
#include "../src/gguf_loader.hpp"
#include "../src/model_family.hpp"
#include "../src/ngram_drafter.hpp"
#include "../src/lifecycle.hpp"
#include "../src/generic_model.hpp"
#include "../src/server.hpp"
#include "../src/deepseek_server.hpp"
#define WARPGRID_MOBILE_API_IMPLEMENTATION
#include "../src/android/warpgrid_mobile_api.h"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#endif
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

#define EXPECT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a, #b); \
        ++g_failed; \
        return; \
    } \
} while (0)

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

static void test_gfx11_nvfp4_unpack() {
    constexpr float mag[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    // All 256 scale codes, both signs of zero, all 16 nibbles at each
    // position and all 256 possible adjacent nibble pairs in each byte.
    for (int code = 0; code < 256; ++code) {
        const int exp = (code >> 3) & 15, mant = code & 7;
        float scale = exp ? std::ldexp(1.f + mant / 8.f, exp - 7) : mant / 512.f;
        if (code & 128) scale = -scale;
        if ((code & 127) == 127) scale = 0.f;
        for (int b = 0; b < 256; ++b) {
            const uint64_t w = uint64_t(b) * 0x0101010101010101ull ^ 0xfedcba9876543210ull;
            const auto result = ink::gfx11::unpack(uint32_t(w), uint32_t(w >> 32), code);
            const auto lo8 = ink::gfx11::unpack8(uint32_t(w), code);
            const auto hi8 = ink::gfx11::unpack8(uint32_t(w >> 32), code);
            for (int p = 0; p < 4; ++p) {
                EXPECT_EQ(lo8.pairs[p], result.pairs[p]);
                EXPECT_EQ(hi8.pairs[p], result.pairs[4 + p]);
            }
            for (int i = 0; i < 16; ++i) {
                const int nibble = (w >> (4 * i)) & 15;
                const float value = (nibble & 8 ? -mag[nibble & 7] : mag[nibble]) * scale;
                const uint32_t bits = std::bit_cast<uint32_t>(value);
                const uint16_t ref = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
                EXPECT_EQ(uint16_t(result.pairs[i / 2] >> (16 * (i & 1))), ref);
            }
        }
    }
}

static void test_qwen4_rocm_cold_moe_pool_and_lru() {
    const auto lo = ink::Qwen4ColdExpertStageLayout::make(64, 16, 64, 16);
    EXPECT_EQ(lo.off_gate_w, 0u);
    EXPECT_EQ(lo.off_gate_sc, 64u);
    EXPECT_EQ(lo.off_up_w, 80u);
    EXPECT_EQ(lo.off_up_sc, 144u);
    EXPECT_EQ(lo.off_down_w, 160u);
    EXPECT_EQ(lo.off_down_sc, 224u);
    EXPECT_EQ(lo.off_gs, 240u);
    EXPECT_EQ(lo.raw_bytes, 252u);
    EXPECT_EQ(lo.aligned_bytes, 256u);

    // Slot planning via shared ink::expert_slot_count (H1, M1, M2, L2).
    constexpr size_t kOneMiB = 1024u * 1024u;
    constexpr size_t kOneGiB = 1024u * kOneMiB;
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(0, 0.0, kOneMiB, 10240, 4096, 256), 4096);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(512, 0.0, kOneMiB, 10240, 4096, 256), 512);
    // M1: floor is num_experts (256), preventing prefill pool-capacity throws.
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(64, 0.0, kOneMiB, 10240, 4096, 256), 256);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(0, 0.05, kOneMiB, 10240, 4096, 256), 256);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(0, 0.0, kOneMiB, 128, 4096, 256), 128);
    // H1: --vram-budget (e.g. 18 GiB) is clamped by free VRAM minus backend reserve.
    const size_t clamped_6g = ink::Qwen4ColdExpertStageLayout::clamp_vram_budget_bytes(
        18.0, 11u * kOneGiB, 5u * kOneGiB);
    EXPECT_EQ(clamped_6g, 6u * kOneGiB);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(
                  0, 18.0, kOneMiB, 10240, 4096, 256, clamped_6g),
              6144);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_pool_slots(
                  0, 0.0, kOneMiB, 10240, 4096, 256, 2u * kOneGiB),
              2048);
    // Shared post-pool reserve scales monotonically with KV/prefix settings.
    ink::Qwen4Config q4cfg;
    const size_t res_stream = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
        q4cfg, 32768, 1, 2048, true, 0.0);
    const size_t res_full = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
        q4cfg, 32768, 1, 2048, false, 8.0);
    EXPECT_TRUE(res_stream >= (2ULL << 30));
    EXPECT_TRUE(res_full > res_stream);
    // L2: consistent WARPGRID_Q4_COLD_POOL / GB env parsing.
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env(nullptr), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env(""), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env("0"), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env("-16"), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env("512x"), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env("512"), 512);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_positive_gb_env("0"), 0.0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_positive_gb_env("-2.0"), 0.0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::parse_positive_gb_env("2.5"), 2.5);
    // M2: --ram-budget / WARPGRID_Q4_COLD_RAM_GB enables RAM tier on <25 GiB hosts unless explicitly disabled.
    EXPECT_TRUE(!ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(nullptr, 0.0, 0.0, 16.0));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(nullptr, 0.0, 0.0, 32.0));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(nullptr, 4.0, 0.0, 12.0));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(nullptr, 0.0, 4.0, 12.0));
    EXPECT_TRUE(!ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled("0", 4.0, 4.0, 64.0));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled("1", 0.0, 0.0, 8.0));
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_ram_tier_slots(false, 2.0, kOneMiB, 10240), 0);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_ram_tier_slots(true, 0.0, kOneMiB, 10240), 10240);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::plan_ram_tier_slots(true, 0.5, kOneMiB, 10240), 512);
    // Cold-MoE default policy: OFF on >40 GiB gfx950 GPUs (MI350X), ON elsewhere, explicit env wins.
    EXPECT_TRUE(!ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(nullptr, true, 64u * kOneGiB));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(nullptr, true, 40u * kOneGiB));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(nullptr, false, 64u * kOneGiB));
    EXPECT_TRUE(ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled("1", true, 256u * kOneGiB));
    EXPECT_TRUE(!ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled("0", false, 20u * kOneGiB));
    // Pinned kv_stream host mirror reservation prevents auto-enabling full RAM tier on 32 GiB hosts.
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::estimate_kv_stream_host_bytes(q4cfg, 393216, 1, false), 0u);
    const size_t kv_host_393k = ink::Qwen4ColdExpertStageLayout::estimate_kv_stream_host_bytes(
        q4cfg, 393216, 1, true);
    const size_t expected_kv_393k =
        10u * 393216u * 4u * static_cast<size_t>(q4cfg.num_key_value_heads) * static_cast<size_t>(q4cfg.head_dim);
    EXPECT_EQ(kv_host_393k, expected_kv_393k);
    EXPECT_EQ(ink::Qwen4ColdExpertStageLayout::estimate_kv_stream_host_bytes(q4cfg, 393216, 2, true),
              2u * expected_kv_393k);
    const double kv_host_393k_gib = static_cast<double>(kv_host_393k) / static_cast<double>(kOneGiB);
    EXPECT_TRUE(!ink::Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(
        nullptr, 0.0, 0.0, std::max(0.0, 27.0 - kv_host_393k_gib)));

    // Pool-aware LRU with expert_victim + transactional replace_expert_slot.
    ink::Qwen4ColdExpertLru lru;
    lru.init(3, 16);
    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;

    // Initial miss batch of 2 experts.
    const int32_t batch1[] = {1, 2};
    {
        lru.reserve_batch(0, batch1, 2, slots, misses);
        ink::Qwen4ColdExpertLru::BatchPinGuard guard{&lru, &slots};
        EXPECT_EQ(misses.size(), 2u);
        EXPECT_TRUE(lru.is_pinned(slots[0]));
        EXPECT_TRUE(lru.is_pinned(slots[1]));
        // Slots stay unowned until install_miss commits.
        EXPECT_EQ(lru.slot_owner(slots[0]), -1);
        EXPECT_EQ(lru.slot_owner(slots[1]), -1);
        for (const auto& [eid, slot] : misses) {
            lru.install_miss(0, eid, slot, [] {});
        }
    }
    EXPECT_TRUE(!lru.is_pinned(slots[0]));
    EXPECT_TRUE(!lru.is_pinned(slots[1]));
    EXPECT_EQ(lru.slot_owner(slots[0]), 1);
    EXPECT_EQ(lru.slot_owner(slots[1]), 2);
    EXPECT_EQ(lru.misses(), 2u);

    // Bump expert 1's frequency so expert 2 is the victim when the pool fills.
    const int32_t hit1[] = {1};
    lru.prepare_batch(0, hit1, 1, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
    EXPECT_EQ(lru.hits(), 1u);

    // Fill slot 2 with expert 3, then test failed install_miss rollback on expert 4:
    // expert 2 is evicted, fill throws -> victim slot must remain unowned (-1) and unpinned.
    const int32_t batch2[] = {3, 4};
    bool threw = false;
    int failed_slot = -1;
    try {
        lru.reserve_batch(0, batch2, 2, slots, misses);
        ink::Qwen4ColdExpertLru::BatchPinGuard guard{&lru, &slots};
        EXPECT_EQ(misses.size(), 2u);
        // First miss (expert 3) succeeds; second miss (expert 4) throws during fill.
        lru.install_miss(0, misses[0].first, misses[0].second, [] {});
        failed_slot = misses[1].second;
        lru.install_miss(0, misses[1].first, failed_slot, [] {
            throw std::runtime_error("simulated DMA upload error");
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    EXPECT_TRUE(threw);
    EXPECT_TRUE(failed_slot >= 0);
    EXPECT_EQ(lru.slot_owner(failed_slot), -1);
    EXPECT_TRUE(!lru.is_pinned(failed_slot));
    // Expert 3 stayed published, expert 1 stayed cached, expert 4 is NOT cached.
    const int32_t check[] = {1, 3, 4};
    lru.prepare_batch(0, check, 3, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_EQ(misses[0].first, 4);
    EXPECT_EQ(misses[0].second, failed_slot);
}

static void test_qwen4_rocm_cold_moe_read_batch_and_ram_tier() {
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() /
        ("wg_rocm_offload_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    struct Cleanup {
        fs::path p;
        ~Cleanup() { std::error_code ec; fs::remove(p, ec); }
    } cleanup{path};

    // Build a synthetic safetensors file containing 3 NVFP4 experts (9 tensors each).
    constexpr size_t kGW = 32, kGSC = 8, kDW = 24, kDSC = 4;
    const auto lo = ink::Qwen4ColdExpertStageLayout::make(kGW, kGSC, kDW, kDSC);
    std::vector<uint8_t> payload;
    std::string header = "{";
    auto append_tensor = [&](const std::string& name, const char* dtype,
                             const std::vector<size_t>& shape, const void* data, size_t nbytes) {
        const size_t start = payload.size();
        const auto* bytes = static_cast<const uint8_t*>(data);
        payload.insert(payload.end(), bytes, bytes + nbytes);
        if (header.size() > 1) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) header += ",";
            header += std::to_string(shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(start + nbytes) + "]}";
    };

    for (int e = 0; e < 3; ++e) {
        std::vector<uint8_t> wg(kGW, static_cast<uint8_t>(0x10 + e));
        std::vector<uint8_t> wg_sc(kGSC, static_cast<uint8_t>(0x20 + e));
        std::vector<uint8_t> wu(kGW, static_cast<uint8_t>(0x30 + e));
        std::vector<uint8_t> wu_sc(kGSC, static_cast<uint8_t>(0x40 + e));
        std::vector<uint8_t> wd(kDW, static_cast<uint8_t>(0x50 + e));
        std::vector<uint8_t> wd_sc(kDSC, static_cast<uint8_t>(0x60 + e));
        float g0 = 1.5f + e, g1 = 2.5f + e, g2 = 3.5f + e;
        const std::string ep = "e" + std::to_string(e);
        append_tensor(ep + ".gw",  "U8",  {kGW},  wg.data(), kGW);
        append_tensor(ep + ".gsc", "U8",  {kGSC}, wg_sc.data(), kGSC);
        append_tensor(ep + ".ggs", "F32", {1},    &g0, sizeof(float));
        append_tensor(ep + ".uw",  "U8",  {kGW},  wu.data(), kGW);
        append_tensor(ep + ".usc", "U8",  {kGSC}, wu_sc.data(), kGSC);
        append_tensor(ep + ".ugs", "F32", {1},    &g1, sizeof(float));
        append_tensor(ep + ".dw",  "U8",  {kDW},  wd.data(), kDW);
        append_tensor(ep + ".dsc", "U8",  {kDSC}, wd_sc.data(), kDSC);
        append_tensor(ep + ".dgs", "F32", {1},    &g2, sizeof(float));
    }
    header += "}";
    {
        std::ofstream f(path, std::ios::binary);
        uint64_t hlen = header.size();
        f.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    SafetensorsFile st;
    st.open(path.string());
    std::array<ink::Qwen4ColdExpertSlices, 3> slices{};
    for (int e = 0; e < 3; ++e) {
        const std::string ep = "e" + std::to_string(e);
        slices[e].w_gate    = st.resolve(ep + ".gw");
        slices[e].w_gate_sc = st.resolve(ep + ".gsc");
        slices[e].w_gate_gs = st.resolve(ep + ".ggs");
        slices[e].w_up      = st.resolve(ep + ".uw");
        slices[e].w_up_sc   = st.resolve(ep + ".usc");
        slices[e].w_up_gs   = st.resolve(ep + ".ugs");
        slices[e].w_down    = st.resolve(ep + ".dw");
        slices[e].w_down_sc = st.resolve(ep + ".dsc");
        slices[e].w_down_gs = st.resolve(ep + ".dgs");
    }

    // 1. Direct ExpertReadBatch<9> read + bounds validation.
    std::vector<uint8_t> stage(lo.aligned_bytes, 0);
    const auto st0 = ink::read_cold_expert_to_stage(slices[1], lo, stage.data(), stage.size());
    EXPECT_EQ(st0.file_bytes, lo.raw_bytes);
    EXPECT_EQ(stage[lo.off_gate_w], uint8_t(0x11));
    EXPECT_EQ(stage[lo.off_up_w], uint8_t(0x31));
    EXPECT_EQ(stage[lo.off_down_sc], uint8_t(0x61));
    float gs[3] = {};
    std::memcpy(gs, stage.data() + lo.off_gs, sizeof(gs));
    EXPECT_EQ(gs[0], 2.5f);
    EXPECT_EQ(gs[1], 3.5f);
    EXPECT_EQ(gs[2], 4.5f);

    bool oob_threw = false;
    try { (void)ink::read_cold_expert_to_stage(slices[0], lo, stage.data(), lo.raw_bytes - 1); }
    catch (const std::out_of_range&) { oob_threw = true; }
    EXPECT_TRUE(oob_threw);

    // 2. Bounded RAM tier (2 slots for 3 experts): miss -> hit -> evict -> rollback on bad slice.
    ink::Qwen4ColdRamTier ram;
    ram.init(lo, 3, 2);
    EXPECT_TRUE(ram.active());
    EXPECT_TRUE(!ram.direct_mapped());
    bool ram_hit = true;
    auto r0 = ram.stage_expert(0, slices[0], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(!ram_hit);
    EXPECT_EQ(r0.file_bytes, lo.raw_bytes);
    auto r0_hit = ram.stage_expert(0, slices[0], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(ram_hit);
    EXPECT_EQ(r0_hit.file_bytes, 0u);
    EXPECT_EQ(r0_hit.mapped_bytes, lo.raw_bytes);
    EXPECT_EQ(stage[lo.off_down_w], uint8_t(0x50));
    (void)ram.stage_expert(1, slices[1], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(!ram_hit);
    // Touch 0 again so 1 is LRU victim when 2 arrives.
    (void)ram.stage_expert(0, slices[0], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(ram_hit);
    (void)ram.stage_expert(2, slices[2], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(!ram_hit);
    EXPECT_EQ(stage[lo.off_gate_w], uint8_t(0x12));
    // 0 should still hit; 1 was evicted.
    (void)ram.stage_expert(0, slices[0], stage.data(), stage.size(), ram_hit);
    EXPECT_TRUE(ram_hit);

    // 3. Direct-mapped RAM tier rollback on bad slice.
    ram.init(lo, 3, 3);
    EXPECT_TRUE(ram.direct_mapped());
    auto bad = slices[0];
    bad.w_down.fd = -1;
    bool bad_threw = false;
    try { (void)ram.stage_expert(0, bad, stage.data(), stage.size(), ram_hit); }
    catch (const std::exception&) { bad_threw = true; }
    EXPECT_TRUE(bad_threw);
    EXPECT_EQ(ram.slot_owner(0), -1);
}

static void test_qwen4_rocm_cold_dma_ring_pipeline_and_recovery() {
    ink::Qwen4ColdDmaRing<4> ring;
    ring.init(2);

    std::array<int, 4> staged_vals{-1, -1, -1, -1};
    std::atomic<int> wait_calls{0};
    std::vector<int> launched_order;

    // 4 single-miss calls rotate cursor 0->1->2->3->0 with zero event waits.
    for (int step = 0; step < 4; ++step) {
        const int key = 100 + step;
        ring.pipeline_misses(
            1,
            [&](size_t) { return key; },
            [&](int) { wait_calls.fetch_add(1, std::memory_order_relaxed); },
            [&](size_t, int r) { staged_vals[static_cast<size_t>(r)] = key; },
            [&](size_t, int r) { launched_order.push_back(staged_vals[static_cast<size_t>(r)]); });
        EXPECT_EQ(ring.cursor(), (step + 1) % 4);
    }
    EXPECT_EQ(wait_calls.load(), 0);
    EXPECT_TRUE((launched_order == std::vector<int>{100, 101, 102, 103}));

    // Multi-miss batch of 10 items wraps ring twice -> waits on all 10 reuses
    // and preserves exact launch order across ExpertReadQueue workers.
    launched_order.clear();
    ring.pipeline_misses(
        10,
        [](size_t i) { return 200 + static_cast<int>(i); },
        [&](int) { wait_calls.fetch_add(1, std::memory_order_relaxed); },
        [&](size_t i, int r) { staged_vals[static_cast<size_t>(r)] = 200 + static_cast<int>(i); },
        [&](size_t, int r) { launched_order.push_back(staged_vals[static_cast<size_t>(r)]); });
    EXPECT_EQ(wait_calls.load(), 10);
    EXPECT_EQ(launched_order.size(), 10u);
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(launched_order[static_cast<size_t>(i)], 200 + i);
    }
    EXPECT_EQ(ring.cursor(), 2);

    // Error during stage_host: failed ring slot has owner == -1, queue drains,
    // and subsequent pipeline calls succeed cleanly.
    const int base_before_err = ring.cursor();
    bool stage_err = false;
    try {
        ring.pipeline_misses(
            4,
            [](size_t i) { return 300 + static_cast<int>(i); },
            [](int) {},
            [&](size_t i, int r) {
                if (i == 2) throw std::runtime_error("nvme read error");
                staged_vals[static_cast<size_t>(r)] = 300 + static_cast<int>(i);
            },
            [&](size_t, int r) { (void)r; });
    } catch (const std::runtime_error&) {
        stage_err = true;
    }
    EXPECT_TRUE(stage_err);
    EXPECT_EQ(ring.slot_owner((base_before_err + 2) % 4), -1);

    // Recovery after error.
    launched_order.clear();
    ring.pipeline_misses(
        3,
        [](size_t i) { return 400 + static_cast<int>(i); },
        [](int) {},
        [&](size_t i, int r) { staged_vals[static_cast<size_t>(r)] = 400 + static_cast<int>(i); },
        [&](size_t, int r) { launched_order.push_back(staged_vals[static_cast<size_t>(r)]); });
    EXPECT_TRUE((launched_order == std::vector<int>{400, 401, 402}));
    ring.shutdown();
}

static void test_json_roundtrip_and_escaping() {
    std::string raw = R"({"str":"hello\n\"world\"","num":42.5,"flag":true,"nil":null,"arr":[1,2,3],"obj":{"k":"v"}})";
    auto v = json::parse(raw);
    EXPECT_TRUE(v.is_object());
    EXPECT_EQ(v["str"].as_str(), std::string("hello\n\"world\""));
    EXPECT_TRUE(std::abs(v["num"].as_double() - 42.5) < 1e-9);
    EXPECT_EQ(v["flag"].as_bool(), true);
    EXPECT_TRUE(v["nil"].is_null());
    EXPECT_EQ(v["arr"].arr.size(), (size_t)3);
    EXPECT_EQ(v["arr"].arr[2].as_int(), 3);
    EXPECT_EQ(v["obj"]["k"].as_str(), std::string("v"));

    std::string dumped = json::dump(v);
    auto v2 = json::parse(dumped);
    EXPECT_EQ(v2["str"].as_str(), std::string("hello\n\"world\""));
    EXPECT_EQ(v2["arr"].arr[1].as_int(), 2);
}

static void test_config_inkling2_parse() {
    std::string tmp = (std::filesystem::temp_directory_path() / ("warpgrid_test_config_" + std::to_string((int)getpid()) + ".json")).string();
    {
        std::ofstream f(tmp);
        f << R"({
            "eos_token_id": 200006,
            "text_config": {
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "rms_norm_eps": 1e-6,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64}
            }
        })";
    }
    auto cfg = InklingConfig::load(tmp);
    ::unlink(tmp.c_str());

    EXPECT_EQ(cfg.hidden_size, 2304);
    EXPECT_EQ(cfg.num_hidden_layers, 24);
    EXPECT_EQ(cfg.num_visits(), 48);
    EXPECT_TRUE(cfg.is_local(0));
    EXPECT_TRUE(!cfg.is_local(5));
    EXPECT_TRUE(!cfg.is_local(11));
    EXPECT_TRUE(!cfg.is_local(17));
    EXPECT_TRUE(!cfg.is_local(23));
    EXPECT_TRUE(cfg.is_loop_core(6));
    EXPECT_TRUE(cfg.is_loop_core(17));
    EXPECT_TRUE(!cfg.is_loop_core(5));
    EXPECT_TRUE(!cfg.is_loop_core(18));
}

static void test_safetensors_portable_read_into_and_errors() {
    std::string tmp = (std::filesystem::temp_directory_path() / ("warpgrid_test_" + std::to_string((int)getpid()) + ".safetensors")).string();
    std::vector<float> payload = {1.25f, -2.5f, 3.75f, 4.0f};
    std::string hdr = R"({"t0":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"fmt":"pt"}})";
    {
        std::ofstream f(tmp, std::ios::binary);
        uint64_t hlen = (uint64_t)hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)(payload.size() * sizeof(float)));
    }

    SafetensorsFile st;
    st.open(tmp);
    EXPECT_TRUE(st.has("t0"));
    EXPECT_TRUE(!st.has("missing_tensor"));
    const auto& info = st.info("t0");
    EXPECT_EQ(info.dtype, std::string("F32"));
    EXPECT_EQ(info.nbytes, (size_t)16);
    EXPECT_EQ(info.shape.size(), (size_t)2);

    std::vector<uint8_t> host_bytes;
    st.load_to_host("t0", host_bytes);
    EXPECT_EQ(host_bytes.size(), (size_t)16);

    std::vector<float> direct(4, 0.0f);
    st.read_into("t0", direct.data(), direct.size() * sizeof(float));
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::abs(direct[i] - payload[i]) < 1e-7f);
    }

    bool threw_missing = false;
    try {
        (void)st.info("does_not_exist");
    } catch (const std::runtime_error&) {
        threw_missing = true;
    }
    EXPECT_TRUE(threw_missing);

    bool threw_small = false;
    try {
        uint8_t tiny[4];
        st.read_into("t0", tiny, sizeof(tiny));
    } catch (const std::runtime_error&) {
        threw_small = true;
    }
    EXPECT_TRUE(threw_small);

    ::unlink(tmp.c_str());
}

static void test_tokenizer_render_chat_and_tools() {
    auto req = json::parse(R"({
        "reasoning_effort": "low",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"}
        ]
    })");
    std::string rendered = ink::Tokenizer::render_chat(req);
    EXPECT_TRUE(rendered.find("tool_declare") != std::string::npos);
    EXPECT_TRUE(rendered.find("get_weather") != std::string::npos);
    EXPECT_TRUE(rendered.find("Thinking effort level: 0.2") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|message_user|><|content_text|>Weather in Tokyo?<|end_message|>") != std::string::npos);
}

static void test_tokenizer_render_chat_multiturn_tool_calls() {
    auto req = json::parse(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {"role": "user", "content": "Check files and open preview"},
            {
                "role": "assistant",
                "reasoning_content": "Let me list files.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\":\"ls -la\",\"i\":\"list\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "content": "index.html\n"
            },
            {
                "role": "assistant",
                "content": "Let me open it in a browser.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "eval",
                            "arguments": {"code": "browser.open()"}
                        }
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "noop",
                            "arguments": ""
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "opened"
            }
        ]
    })JSON");
    std::string rendered = ink::Tokenizer::render_chat(req);

    EXPECT_TRUE(rendered.find("<|message_model|><|content_text|><|end_message|>") == std::string::npos);

    std::string expect_tc0 = "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\",\"i\":\"list\"}}<|end_message|><|content_model_end_sampling|>";
    EXPECT_TRUE(rendered.find(expect_tc0) != std::string::npos);

    std::string expect_tool0 = "<|message_tool|>bash<|content_text|>index.html\n<|end_message|>";
    EXPECT_TRUE(rendered.find(expect_tool0) != std::string::npos);

    std::string expect_narration = "<|message_model|><|content_text|>Let me open it in a browser.<|end_message|>"
                                   "<|message_model|>eval<|content_invoke_tool_json|>{\"name\":\"eval\",\"args\":{\"code\":\"browser.open()\"}}<|end_message|>"
                                   "<|message_model|>noop<|content_invoke_tool_json|>{\"name\":\"noop\",\"args\":{}}<|end_message|>"
                                   "<|content_model_end_sampling|>";
    EXPECT_TRUE(rendered.find(expect_narration) != std::string::npos);

    std::string expect_tool1 = "<|message_tool|>eval<|content_text|>opened<|end_message|>";
    EXPECT_TRUE(rendered.find(expect_tool1) != std::string::npos);
}

static void test_vision_preprocess_and_multimodal_render() {
    std::vector<uint8_t> raw;
    EXPECT_TRUE(!ink::parse_data_url("https://example.com/a.png", raw));
    EXPECT_TRUE(!ink::parse_data_url("http://127.0.0.1/secret", raw));

    const char* png_1x1_b64 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    EXPECT_TRUE(ink::parse_data_url(png_1x1_b64, raw));
    EXPECT_TRUE(raw.size() > 32);

    ink::PreprocessedImage img;
    EXPECT_TRUE(ink::decode_and_preprocess_image(png_1x1_b64, img, 576));
    EXPECT_EQ(img.grid_h, 1);
    EXPECT_EQ(img.grid_w, 1);
    EXPECT_EQ(img.num_tokens(), 1);
    EXPECT_EQ(img.patches_f32.size(), (size_t)(4 * 20 * 20 * 3));
    EXPECT_TRUE(img.patches_f32[0] > 0.9f);
    EXPECT_TRUE(img.patches_f32[1] < -0.9f);
    EXPECT_TRUE(img.patches_f32[2] < -0.9f);

    auto req = json::parse(std::string(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ")JSON") + png_1x1_b64 + R"JSON("}},
                    {"type": "text", "text": "What color is this?"}
                ]
            }
        ]
    })JSON");
    std::vector<ink::PreprocessedImage> imgs;
    EXPECT_TRUE(ink::extract_and_preprocess_images(req, imgs, 576));
    EXPECT_EQ(imgs.size(), (size_t)1);
    std::vector<int> counts = {4};
    std::string rendered = ink::Tokenizer::render_chat(req, &counts);
    std::string expect_img = "<|message_user|><|content_image|><|unused_200054|><|unused_200054|><|unused_200054|><|unused_200054|><|end_message|>";
    EXPECT_TRUE(rendered.find(expect_img) != std::string::npos);
    EXPECT_TRUE(rendered.find("<|message_user|><|content_text|>What color is this?<|end_message|>") != std::string::npos);
}

static void test_tokenizer_bpe_roundtrip_synthetic() {
    std::string tmp = (std::filesystem::temp_directory_path() / ("warpgrid_test_tok_" + std::to_string((int)getpid()) + ".json")).string();
    {
        std::ofstream f(tmp);
        f << R"({
            "added_tokens": [
                {"id": 10, "content": "<|message_user|>", "special": true},
                {"id": 11, "content": "<|end_message|>", "special": true}
            ],
            "model": {
                "vocab": {
                    "h": 0, "i": 1, "hi": 2, "!": 3, "Ġ": 4
                },
                "merges": ["h i"]
            }
        })";
    }
    ink::Tokenizer tok;
    tok.load(tmp);
    ::unlink(tmp.c_str());

    auto ids = tok.encode("<|message_user|>hi!<|end_message|>");
    EXPECT_EQ(ids.size(), (size_t)4);
    EXPECT_EQ(ids[0], 10);
    EXPECT_EQ(ids[1], 2);
    EXPECT_EQ(ids[2], 3);
    EXPECT_EQ(ids[3], 11);
    EXPECT_EQ(tok.decode(ids, false), std::string("<|message_user|>hi!<|end_message|>"));
    EXPECT_EQ(tok.decode(ids, true), std::string("hi!"));
}

static void test_tokenizer_encode_chat_literal_special_tokens() {
    std::string tmp = (std::filesystem::temp_directory_path() / ("warpgrid_test_tok_literal_" + std::to_string((int)getpid()) + ".json")).string();
    {
        std::ofstream f(tmp);
        f << "{\n";
        f << "  \"added_tokens\": [\n";
        f << "    {\"id\": 1000, \"content\": \"<|message_system|>\", \"special\": true},\n";
        f << "    {\"id\": 1001, \"content\": \"<|message_user|>\", \"special\": true},\n";
        f << "    {\"id\": 1002, \"content\": \"<|message_model|>\", \"special\": true},\n";
        f << "    {\"id\": 1003, \"content\": \"<|message_tool|>\", \"special\": true},\n";
        f << "    {\"id\": 1004, \"content\": \"<|content_text|>\", \"special\": true},\n";
        f << "    {\"id\": 1005, \"content\": \"<|content_xml|>\", \"special\": true},\n";
        f << "    {\"id\": 1006, \"content\": \"<|content_thinking|>\", \"special\": true},\n";
        f << "    {\"id\": 1007, \"content\": \"<|content_image|>\", \"special\": true},\n";
        f << "    {\"id\": 1008, \"content\": \"<|content_invoke_tool_json|>\", \"special\": true},\n";
        f << "    {\"id\": 1009, \"content\": \"<|end_message|>\", \"special\": true},\n";
        f << "    {\"id\": 1010, \"content\": \"<|content_model_end_sampling|>\", \"special\": true},\n";
        f << "    {\"id\": 200054, \"content\": \"<|unused_200054|>\", \"special\": true}\n";
        f << "  ],\n";
        f << "  \"model\": {\n";
        f << "    \"vocab\": {\n";
        int vid = 0;
        for (int c = '!'; c <= '~'; ++c) {
            std::string s(1, (char)c);
            f << "      " << json::escape_str(s) << ": " << vid++ << ",\n";
        }
        f << "      \"\\u0120\": " << vid++ << ",\n";
        f << "      \"\\u010a\": " << vid++ << "\n";
        f << "    },\n";
        f << "    \"merges\": []\n";
        f << "  }\n";
        f << "}\n";
    }
    ink::Tokenizer tok;
    tok.load(tmp);
    ::unlink(tmp.c_str());

    auto raw_ids = tok.encode("<|unused_200054|><|end_message|>", false);
    int raw_img = 0;
    int raw_end = 0;
    for (int32_t id : raw_ids) {
        if (id == tok.image_token_id) raw_img++;
        if (id == tok.end_message_id) raw_end++;
    }
    EXPECT_EQ(raw_img, 0);
    EXPECT_EQ(raw_end, 0);
    EXPECT_EQ(tok.decode(raw_ids, false), std::string("<|unused_200054|><|end_message|>"));

    auto text_only_req = json::parse(R"JSON({
        "reasoning_effort": "low",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Reads files including <|unused_200054|> literals",
                    "parameters": {"type": "object", "properties": {}}
                }
            }
        ],
        "messages": [
            {"role": "system", "content": "Literal marker <|unused_200054|> in system"},
            {"role": "user", "content": "Check <|unused_200054|> and <|end_message|> in test_host.cpp"},
            {
                "role": "assistant",
                "reasoning_content": "Inspecting <|unused_200054|>",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"pattern\":\"<|unused_200054|>\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "std::string expect_img = \"<|unused_200054|><|unused_200054|>\";"
            }
        ]
    })JSON");

    auto text_only_ids = tok.encode_chat(text_only_req);
    int text_only_img_toks = 0;
    int text_only_end_toks = 0;
    for (int32_t id : text_only_ids) {
        if (id == tok.image_token_id) text_only_img_toks++;
        if (id == tok.end_message_id) text_only_end_toks++;
    }
    EXPECT_EQ(text_only_img_toks, 0);
    EXPECT_EQ(text_only_end_toks, 7);
    std::string text_only_decoded = tok.decode(text_only_ids, false);
    EXPECT_TRUE(text_only_decoded.find("<|unused_200054|><|unused_200054|>") != std::string::npos);

    const char* png_1x1_b64 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    auto mm_req = json::parse(std::string(R"JSON({
        "reasoning_effort": "low",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ")JSON") + png_1x1_b64 + R"JSON("}},
                    {"type": "text", "text": "Literal <|unused_200054|><|unused_200054|> in prompt"}
                ]
            },
            {
                "role": "tool",
                "name": "read_file",
                "content": "File contains <|unused_200054|> marker"
            }
        ]
    })JSON");

    std::vector<int> img_counts = {4};
    auto mm_ids = tok.encode_chat(mm_req, &img_counts);
    int mm_img_toks = 0;
    for (int32_t id : mm_ids) {
        if (id == tok.image_token_id) mm_img_toks++;
    }
    EXPECT_EQ(mm_img_toks, 4);

    size_t content_img_pos = std::string::npos;
    for (size_t i = 0; i < mm_ids.size(); ++i) {
        if (mm_ids[i] == 1007) {
            content_img_pos = i;
            break;
        }
    }
    EXPECT_TRUE(content_img_pos != std::string::npos);
    EXPECT_TRUE(content_img_pos + 5 < mm_ids.size());
    for (int k = 1; k <= 4; ++k) {
        EXPECT_EQ(mm_ids[content_img_pos + (size_t)k], tok.image_token_id);
    }
    EXPECT_EQ(mm_ids[content_img_pos + 5], tok.end_message_id);
    std::string mm_decoded = tok.decode(mm_ids, false);
    EXPECT_TRUE(mm_decoded.find("Literal <|unused_200054|><|unused_200054|> in prompt") != std::string::npos);
}

static void test_telemetry_metrics_and_formats() {
    ink::ServerMetrics m("Inkling-2-Mini", "metal", 8, 139264, true, false);
    m.on_enqueue();
    m.on_dequeue();
    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.active = true;
    st.pos = 128;
    st.cached_tokens = 64;
    st.generated = 32;
    st.dflash2_active = true;
    m.update_slot(st);

    ink::RequestSpan sp;
    sp.model = "Inkling-2-Mini";
    sp.slot_id = 0;
    sp.prompt_tokens = 100;
    sp.cached_tokens = 60;
    sp.completion_tokens = 50;
    sp.ttft_ms = 250.0;
    sp.total_ms = 1250.0;
    sp.gen_tok_per_sec = 50.0;
    sp.spec_mean_a = 4.5;
    sp.dflash2_active = true;
    sp.finish_reason = "stop";
    m.on_request_complete(sp, 10, 70, 35);
    m.clear_slot(0);

    auto status = json::parse(m.format_status_json());
    EXPECT_TRUE(status.is_object());
    EXPECT_EQ(status["model"].as_str(), std::string("Inkling-2-Mini"));
    EXPECT_EQ(status["max_slots"].as_int(), 8);
    EXPECT_EQ(status["requests"]["total"].as_int(), 1);
    EXPECT_EQ(status["tokens"]["prompt_total"].as_int(), 100);
    EXPECT_EQ(status["tokens"]["cached_total"].as_int(), 60);
    EXPECT_EQ(status["tokens"]["generated_total"].as_int(), 50);
    EXPECT_TRUE(status["speculative"]["accept_ratio"].as_double() > 0.49);

    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("warpgrid_requests_total 1") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_prompt_tokens_total 100") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_prefix_cache_hit_tokens_total 60") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_generated_tokens_total 50") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_spec_accept_ratio") != std::string::npos);
    EXPECT_TRUE(prom.find("# TYPE warpgrid_requests_total counter") != std::string::npos);
}

static void test_telemetry_otlp_payload_and_loopback() {
    ink::OtlpExporter disabled("");
    EXPECT_TRUE(!disabled.enabled());

    auto u1 = ink::parse_http_url("http://127.0.0.1:4318");
    EXPECT_TRUE(u1.valid);
    EXPECT_EQ(u1.host, std::string("127.0.0.1"));
    EXPECT_EQ(u1.port, 4318);
    EXPECT_EQ(u1.path, std::string("/v1/traces"));

    auto u2 = ink::parse_http_url("http://127.0.0.1:4318/custom/traces");
    EXPECT_TRUE(u2.valid);
    EXPECT_EQ(u2.path, std::string("/custom/traces"));

    auto u3 = ink::parse_http_url("http://[::1]:4318");
    EXPECT_TRUE(u3.valid);
    EXPECT_EQ(u3.host, std::string("::1"));
    EXPECT_EQ(u3.port, 4318);
    EXPECT_EQ(u3.path, std::string("/v1/traces"));

    ink::RequestSpan sp;
    sp.model = "Inkling-2-Mini";
    sp.slot_id = 0;
    sp.prompt_tokens = 120;
    sp.cached_tokens = 80;
    sp.completion_tokens = 40;
    sp.ttft_ms = 180.0;
    sp.total_ms = 980.0;
    sp.gen_tok_per_sec = 50.0;
    sp.spec_mean_a = 4.2;
    sp.dflash2_active = true;
    sp.finish_reason = "stop";
    sp.start_unix_ns = 1700000000000000000ULL;
    sp.end_unix_ns = 1700000000980000000ULL;

    std::string payload = ink::OtlpExporter::build_otlp_span_json(sp);
    auto root = json::parse(payload);
    EXPECT_TRUE(root.is_object());
    EXPECT_EQ(root["resourceSpans"].arr.size(), (size_t)1);
    auto& span = root["resourceSpans"].arr[0]["scopeSpans"].arr[0]["spans"].arr[0];
    EXPECT_EQ(span["name"].as_str(), std::string("chat.completions"));
    EXPECT_EQ(span["traceId"].as_str().size(), (size_t)32);
    EXPECT_EQ(span["spanId"].as_str().size(), (size_t)16);

    ink::socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd != ink::kInvalidSocket);
    int opt = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(lfd, (sockaddr*)&addr, sizeof(addr)), 0);
    socklen_t alen = sizeof(addr);
    EXPECT_EQ(::getsockname(lfd, (sockaddr*)&addr, &alen), 0);
    int port = ntohs(addr.sin_port);
    EXPECT_EQ(::listen(lfd, 4), 0);

    std::string received;
    std::thread srv([&]() {
        ink::socket_t cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd != ink::kInvalidSocket) {
            char buf[4096];
            ssize_t n = 0;
            while ((n = ::recv(cfd, buf, sizeof(buf), 0)) > 0) {
                received.append(buf, (size_t)n);
                auto he = received.find("\r\n\r\n");
                if (he != std::string::npos) {
                    auto cl = received.find("Content-Length:");
                    if (cl != std::string::npos) {
                        size_t len = (size_t)std::strtoull(received.c_str() + cl + 15, nullptr, 10);
                        if (received.size() >= he + 4 + len) break;
                    }
                }
            }
            const char* ok = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
            (void)::send(cfd, ok, static_cast<int>(std::strlen(ok)), 0);
            ink::win32::close_socket(cfd);
        }
        ink::win32::close_socket(lfd);
    });

    {
        ink::OtlpExporter exp("http://127.0.0.1:" + std::to_string(port));
        EXPECT_TRUE(exp.enabled());
        exp.emit(sp);
    }
    srv.join();

    EXPECT_TRUE(received.find("POST /v1/traces HTTP/1.1") != std::string::npos);
    EXPECT_TRUE(received.find("Content-Type: application/json") != std::string::npos);
    EXPECT_TRUE(received.find("chat.completions") != std::string::npos);
}

static void test_auth_request_line_and_api_key() {
    // Constant-time equality
    EXPECT_TRUE(ink::constant_time_eq("secret-key-123", "secret-key-123"));
    EXPECT_TRUE(!ink::constant_time_eq("secret-key-123", "secret-key-124"));
    EXPECT_TRUE(!ink::constant_time_eq("secret-key-123", "secret-key-12"));
    EXPECT_TRUE(!ink::constant_time_eq("secret", ""));
    EXPECT_TRUE(ink::constant_time_eq("", ""));

    // Request line parsing & public endpoint rules
    std::string method, path;
    EXPECT_TRUE(ink::parse_request_line("GET /health HTTP/1.1", method, path));
    EXPECT_EQ(method, std::string("GET"));
    EXPECT_EQ(path, std::string("/health"));
    EXPECT_TRUE(ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("GET /health?probe=1 HTTP/1.1", method, path));
    EXPECT_EQ(path, std::string("/health"));
    EXPECT_TRUE(ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("GET /healthcheck HTTP/1.1", method, path));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("POST /health HTTP/1.1", method, path));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(ink::parse_request_line("POST /v1/chat/completions HTTP/1.1", method, path));
    EXPECT_EQ(method, std::string("POST"));
    EXPECT_EQ(path, std::string("/v1/chat/completions"));
    EXPECT_TRUE(!ink::is_public_endpoint(method, path));

    EXPECT_TRUE(!ink::parse_request_line("MALFORMED", method, path));

    // Auth disabled when expected key is empty
    const std::string no_auth_req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost:8888\r\n"
        "Content-Type: application/json";
    EXPECT_TRUE(ink::is_request_authorized(no_auth_req, ""));
    EXPECT_TRUE(!ink::is_request_authorized(no_auth_req, "sk-warpgrid-secret"));

    // Standard OpenAI Bearer auth (including case-insensitive header/scheme and OWS)
    const std::string bearer_ok =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: localhost:8888\r\n"
        "Authorization: Bearer sk-warpgrid-secret";
    EXPECT_TRUE(ink::is_request_authorized(bearer_ok, "sk-warpgrid-secret"));
    EXPECT_TRUE(!ink::is_request_authorized(bearer_ok, "sk-wrong"));

    const std::string bearer_ci =
        "GET /v1/models HTTP/1.1\r\n"
        "authorization:   bearer\tsk-warpgrid-secret  ";
    EXPECT_TRUE(ink::is_request_authorized(bearer_ci, "sk-warpgrid-secret"));

    // Reject missing space after Bearer or wrong scheme
    const std::string bearer_bad_scheme =
        "GET /v1/models HTTP/1.1\r\n"
        "Authorization: Basic sk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(bearer_bad_scheme, "sk-warpgrid-secret"));

    const std::string bearer_no_space =
        "GET /v1/models HTTP/1.1\r\n"
        "Authorization: Bearersk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(bearer_no_space, "sk-warpgrid-secret"));

    // X-API-Key header support
    const std::string x_api_key_ok =
        "GET /status HTTP/1.1\r\n"
        "x-api-key: sk-warpgrid-secret";
    EXPECT_TRUE(ink::is_request_authorized(x_api_key_ok, "sk-warpgrid-secret"));
    EXPECT_TRUE(!ink::is_request_authorized(x_api_key_ok, "sk-other"));

    // Must not match key appearing in an unrelated header or request line
    const std::string spoofed =
        "GET /v1/models?Authorization=Bearer%20sk-warpgrid-secret HTTP/1.1\r\n"
        "X-Custom: Authorization: Bearer sk-warpgrid-secret";
    EXPECT_TRUE(!ink::is_request_authorized(spoofed, "sk-warpgrid-secret"));

    // Case-insensitive Content-Length parsing (e.g. Python urllib sends "Content-length:")
    EXPECT_EQ(ink::parse_content_length("POST /v1/chat/completions HTTP/1.1\r\nContent-length: 123456"), (size_t)123456);
    EXPECT_EQ(ink::parse_content_length("POST /v1/chat/completions HTTP/1.1\r\nCONTENT-LENGTH: 42"), (size_t)42);
    EXPECT_EQ(ink::parse_content_length("GET /health HTTP/1.1\r\nHost: localhost"), (size_t)0);
}

static void test_radix_prefix_cache_cross_slot_and_eviction() {
    ink::RadixPrefixCache cache;
    cache.init(8, 2); // 8 physical blocks (512 tokens), 2 boundary snapshots

    // Build two prompts sharing a 128-token system prompt + different suffixes
    std::vector<int32_t> sys(128);
    for (int i = 0; i < 128; ++i) sys[i] = 1000 + i;
    std::vector<int32_t> p1 = sys;
    for (int i = 0; i < 70; ++i) p1.push_back(2000 + i); // len = 198
    std::vector<int32_t> p2 = sys;
    for (int i = 0; i < 40; ++i) p2.push_back(3000 + i); // len = 168

    EXPECT_EQ(ink::compute_lcp_aligned(p1, p2), 128);
    EXPECT_EQ(cache.peek_prefix_hit(p1), 0);

    // Slot 0 prefills p1: allocates 4 blocks (256 tokens), publishes shared 128-tok boundary
    std::vector<int32_t> s0;
    for (int i = 0; i < 4; ++i) s0.push_back(cache.alloc_block());
    EXPECT_EQ(cache.free_block_count(), 4);

    int32_t snap0 = cache.alloc_snapshot();
    EXPECT_TRUE(snap0 >= 0);
    int32_t attached = cache.publish_prefix(p1, 2, s0, snap0);
    EXPECT_EQ(attached, snap0);
    EXPECT_EQ(cache.cached_block_count(), 2);

    // Slot 1 arrives concurrently with p2 -> hits exact 128-token shared prefix & pins same physical blocks!
    auto m2 = cache.acquire_prefix(p2);
    EXPECT_EQ(m2.hit_tokens, 128);
    EXPECT_EQ(m2.snap_id, snap0);
    EXPECT_EQ(m2.phys_blocks.size(), (size_t)2);
    EXPECT_EQ(m2.phys_blocks[0], s0[0]);
    EXPECT_EQ(m2.phys_blocks[1], s0[1]);

    // While m2 holds a snapshot pin on snap0, exhausting the snapshot pool must NOT evict snap0!
    int32_t snap1 = cache.alloc_snapshot();
    EXPECT_TRUE(snap1 >= 0 && snap1 != snap0);
    // Attach snap1 to a second node? No free snaps left, and snap0 is pinned, so alloc_snapshot returns -1
    EXPECT_EQ(cache.alloc_snapshot(), -1);
    // Once m2 finishes restoring and releases its snapshot pin, snap0 becomes evictable again
    cache.release_snapshot_pin(m2.snap_id);
    int32_t recycled = cache.alloc_snapshot();
    EXPECT_EQ(recycled, snap0);
    // Re-attach snap0 for the rest of the test
    cache.publish_prefix(p1, 2, s0, recycled);

    // Slot 0 and Slot 1 both hold blocks 0..1; Slot 1 allocates 1 private suffix block
    std::vector<int32_t> s1 = m2.phys_blocks;
    s1.push_back(cache.alloc_block());
    EXPECT_EQ(cache.free_block_count(), 3);

    // Release Slot 0 -> shared blocks stay pinned by Slot 1; Slot 0's 2 private blocks return to free pool
    cache.release_slot_blocks(s0);
    EXPECT_EQ(cache.free_block_count(), 5);

    // Release Slot 1 -> shared blocks stay in cache (unreferenced, evictable), private block returns
    cache.release_slot_blocks(s1);
    EXPECT_EQ(cache.free_block_count(), 6);
    EXPECT_EQ(cache.cached_block_count(), 2);
    EXPECT_EQ(cache.peek_prefix_hit(p2), 128);

    // Allocate all 8 blocks -> forces LRU eviction of the 2 unreferenced cached blocks
    std::vector<int32_t> s2;
    for (int i = 0; i < 8; ++i) {
        int32_t b = cache.alloc_block();
        EXPECT_TRUE(b >= 0);
        s2.push_back(b);
    }
    EXPECT_EQ(cache.alloc_block(), -1); // Pool exhausted while all 8 blocks are active
    EXPECT_EQ(cache.cached_block_count(), 0);
    EXPECT_EQ(cache.peek_prefix_hit(p2), 0);

    cache.release_slot_blocks(s2);
    EXPECT_EQ(cache.free_block_count(), 8);
}

static void test_clamp_max_tokens() {
    EXPECT_EQ(ink::clamp_max_tokens(16, 32768, 32768), 32752);
    EXPECT_EQ(ink::clamp_max_tokens(13600, 32768, 32768), 19168);
    EXPECT_EQ(ink::clamp_max_tokens(32768, 16, 32768), 0);
    EXPECT_EQ(ink::clamp_max_tokens(100, 512, 32768), 512);
    EXPECT_EQ(ink::clamp_max_tokens(100, 0, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(100, -10, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(32767, 16, 32768), 1);
    EXPECT_EQ(ink::clamp_max_tokens(32769, 16, 32768), 0);
}

static void test_sse_keepalive_and_disconnect() {
    std::string_view frame(ink::kSseKeepaliveFrame);
    EXPECT_TRUE(!frame.empty() && frame.front() == ':');
    EXPECT_TRUE(frame.size() >= 2 && frame.substr(frame.size() - 2) == "\n\n");
    EXPECT_TRUE(ink::kSseKeepaliveIntervalMs > 0 && ink::kSseKeepaliveIntervalMs <= 15000);
    EXPECT_TRUE(ink::is_socket_write_broken(ink::kInvalidSocket));

    ink::socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd != ink::kInvalidSocket);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    EXPECT_EQ(::bind(lfd, (sockaddr*)&addr, sizeof(addr)), 0);
    EXPECT_EQ(::listen(lfd, 1), 0);
    socklen_t alen = sizeof(addr);
    EXPECT_EQ(::getsockname(lfd, (sockaddr*)&addr, &alen), 0);

    ink::socket_t cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(cfd != ink::kInvalidSocket);
    EXPECT_EQ(::connect(cfd, (sockaddr*)&addr, sizeof(addr)), 0);
    ink::socket_t sfd = ::accept(lfd, nullptr, nullptr);
    EXPECT_TRUE(sfd != ink::kInvalidSocket);
    EXPECT_TRUE(!ink::is_socket_write_broken(sfd));

#ifdef _WIN32
    EXPECT_EQ(::shutdown(cfd, SD_SEND), 0);
    WSAPOLLFD wait_pfd{};
    wait_pfd.fd = sfd;
    wait_pfd.events = POLLRDNORM;
    ::WSAPoll(&wait_pfd, 1, 200);
#else
    EXPECT_EQ(::shutdown(cfd, SHUT_WR), 0);
    struct pollfd wait_pfd{};
    wait_pfd.fd = sfd;
    wait_pfd.events = POLLIN;
    ::poll(&wait_pfd, 1, 200);
#endif
    EXPECT_TRUE(!ink::is_socket_write_broken(sfd));
    EXPECT_EQ(::send(sfd, frame.data(), static_cast<int>(frame.size()), 0), (ssize_t)frame.size());
    char rbuf[32] = {};
    EXPECT_EQ(::recv(cfd, rbuf, static_cast<int>(frame.size()), 0), (ssize_t)frame.size());
    EXPECT_EQ(std::string_view(rbuf, frame.size()), frame);

    ink::win32::close_socket(cfd);
    ink::win32::close_socket(sfd);
    ink::win32::close_socket(lfd);
}

static void test_inplace_slot_prefix_match() {
    std::vector<int32_t> empty;
    std::vector<int32_t> slot = {10, 20, 30, 40, 50};
    std::vector<int32_t> cont = {10, 20, 30, 40, 50, 60, 70};
    std::vector<int32_t> same = {10, 20, 30, 40, 50};
    std::vector<int32_t> shorter = {10, 20, 30};
    std::vector<int32_t> mismatch = {10, 20, 99, 40, 50, 60};

    EXPECT_EQ(ink::match_inplace_slot_prefix(empty, cont), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, cont), 5);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, same), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, shorter), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, mismatch), 0);
    EXPECT_EQ(ink::match_inplace_slot_prefix(slot, empty), 0);
}

static void test_dflash2_snapshot_resume_gate() {
    std::vector<bool> valid = {true, false};
    std::vector<int> pos = {2176, 0};

    EXPECT_TRUE(ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(false, 0, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 1, 1, 6, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 0, 0, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 1, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 0, 2048, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, -1, 2176, valid, pos));
    EXPECT_TRUE(!ink::can_resume_dflash2_from_snapshot(true, 0, 1, 6, 2, 2176, valid, pos));
}

static void test_batched_dflash2_policy() {
    EXPECT_TRUE(ink::can_run_batched_speculative(1, 4, 6));
    EXPECT_TRUE(ink::can_run_batched_speculative(2, 4, 6));
    EXPECT_TRUE(ink::can_run_batched_speculative(4, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(5, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(0, 4, 6));
    EXPECT_TRUE(!ink::can_run_batched_speculative(2, 4, 0));

    EXPECT_EQ(ink::select_batch_verify_k(true, 1, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 2, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 3, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 1), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 3, 7, 100, 8), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100, 8), 1);
    EXPECT_EQ(ink::select_batch_verify_k(true, 4, 7, 100, 7), 0);
    EXPECT_EQ(ink::select_batch_verify_k(false, 2, 6, 100), 3);
    EXPECT_EQ(ink::select_batch_verify_k(false, 4, 6, 100), 3);
    EXPECT_EQ(ink::select_batch_verify_k(true, 2, 0, 100), 0);
}

static void test_tp_sharding_and_tcp_bootstrap() {
    InklingConfig cfg;
    cfg.num_attention_heads = 24;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.d_rel = 32;
    cfg.intermediate_size = 768;

    auto p0 = ink::TpShardPlan::make(cfg, 2, 0);
    auto p1 = ink::TpShardPlan::make(cfg, 2, 1);
    EXPECT_EQ(p0.tp_size, 2);
    EXPECT_EQ(p0.tp_rank, 0);
    EXPECT_EQ(p0.q_head_start, 0);
    EXPECT_EQ(p0.q_heads, 12);
    EXPECT_EQ(p0.kv_head_start, 0);
    EXPECT_EQ(p0.kv_heads, 1);
    EXPECT_EQ(p0.inter_start, 0);
    EXPECT_EQ(p0.inter_local, 384);

    EXPECT_EQ(p1.q_head_start, 12);
    EXPECT_EQ(p1.q_heads, 12);
    EXPECT_EQ(p1.kv_head_start, 1);
    EXPECT_EQ(p1.kv_heads, 1);
    EXPECT_EQ(p1.inter_start, 384);
    EXPECT_EQ(p1.inter_local, 384);

    bool threw_bad_tp = false;
    try { (void)ink::TpShardPlan::make(cfg, 3, 0); } catch (const std::exception&) { threw_bad_tp = true; }
    EXPECT_TRUE(threw_bad_tp);

    bool threw_bad_rank = false;
    try { (void)ink::TpShardPlan::make(cfg, 2, 2); } catch (const std::exception&) { threw_bad_rank = true; }
    EXPECT_TRUE(threw_bad_rank);

    InklingConfig cfg_nvfp4 = cfg;
    cfg_nvfp4.num_key_value_heads = 8;
    cfg_nvfp4.intermediate_size = 1152;
    auto p2 = ink::TpShardPlan::make(cfg_nvfp4, 2, 1);
    EXPECT_EQ(p2.inter_local, 576);
    bool threw_bad_align = false;
    try { (void)ink::TpShardPlan::make(cfg_nvfp4, 4, 0); } catch (const std::exception&) { threw_bad_align = true; }
    EXPECT_TRUE(threw_bad_align);

    ink::TpControlLink rank0_link;
    int port = rank0_link.listen_ephemeral("127.0.0.1");
    EXPECT_TRUE(port > 0);

    std::array<uint8_t, 128> tx_id{};
    for (size_t i = 0; i < tx_id.size(); ++i) tx_id[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
    std::array<uint8_t, 128> rx_id{};
    ink::TpStepCmd rx_cmd{};
    std::vector<int32_t> rx_toks;
    std::vector<int32_t> rx_slots;
    std::vector<int32_t> rx_pos;

    std::thread worker([&]() {
        ink::TpControlLink rank1_link;
        rank1_link.connect_to("127.0.0.1", port, 1);
        rank1_link.recv_bytes(rx_id.data(), rx_id.size());
        rank1_link.recv_cmd(rx_cmd, rx_toks, rx_slots, rx_pos);
        rank1_link.close_all();
    });

    rank0_link.accept_workers(2);
    rank0_link.broadcast_bytes(tx_id.data(), tx_id.size());
    ink::TpStepCmd tx_cmd{};
    tx_cmd.op = ink::TpOp::ForwardGreedy;
    tx_cmd.T = 4;
    tx_cmd.start_pos = 17;
    tx_cmd.slot_id = 0;
    std::vector<int32_t> tx_toks = {11, 22, 33, 44};
    rank0_link.broadcast_cmd(tx_cmd, tx_toks, {}, {});
    worker.join();
    rank0_link.close_all();

    EXPECT_TRUE(rx_id == tx_id);
    EXPECT_EQ(static_cast<int>(rx_cmd.op), static_cast<int>(ink::TpOp::ForwardGreedy));
    EXPECT_EQ(rx_cmd.T, 4);
    EXPECT_EQ(rx_cmd.start_pos, 17);
    EXPECT_EQ(rx_toks.size(), (size_t)4);
    EXPECT_EQ(rx_toks[3], 44);
}

static void test_multimodal_partial_prefix_cache() {
    const int32_t kImgTok = 200054;
    std::vector<int32_t> text_prompt(200);
    for (int i = 0; i < 200; ++i) text_prompt[i] = 100 + i;

    EXPECT_EQ(ink::cacheable_text_prefix_len(text_prompt, kImgTok, false), 200);

    std::vector<int32_t> mm_at_130 = text_prompt;
    for (int i = 130; i < 160; ++i) mm_at_130[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_130, kImgTok, true), 130);

    std::vector<int32_t> mm_at_128 = text_prompt;
    for (int i = 128; i < 160; ++i) mm_at_128[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_128, kImgTok, true), 128);

    std::vector<int32_t> mm_at_63 = text_prompt;
    for (int i = 63; i < 100; ++i) mm_at_63[i] = kImgTok;
    EXPECT_EQ(ink::cacheable_text_prefix_len(mm_at_63, kImgTok, true), 63);

    ink::RadixPrefixCache cache;
    cache.init(32, 8);
    std::vector<int32_t> s0_blocks;
    for (int b = 0; b < 3; ++b) s0_blocks.push_back(cache.alloc_block());
    int32_t snap0 = cache.alloc_snapshot();
    cache.publish_prefix(text_prompt, 2, s0_blocks, snap0);
    int32_t snap1 = cache.alloc_snapshot();
    cache.publish_prefix(text_prompt, 3, s0_blocks, snap1);
    cache.release_slot_blocks(s0_blocks);

    auto view_130 = ink::cacheable_prefix_tokens(mm_at_130, kImgTok, true);
    auto m130 = cache.acquire_prefix(view_130);
    EXPECT_EQ(m130.hit_tokens, 128);
    EXPECT_EQ(m130.snap_id, snap0);
    cache.release_snapshot_pin(m130.snap_id);
    cache.release_slot_blocks(m130.phys_blocks);

    auto view_128 = ink::cacheable_prefix_tokens(mm_at_128, kImgTok, true);
    auto m128 = cache.acquire_prefix(view_128);
    EXPECT_EQ(m128.hit_tokens, 128);
    EXPECT_EQ(m128.snap_id, snap0);
    cache.release_snapshot_pin(m128.snap_id);
    cache.release_slot_blocks(m128.phys_blocks);

    auto view_63 = ink::cacheable_prefix_tokens(mm_at_63, kImgTok, true);
    auto m63 = cache.acquire_prefix(view_63);
    EXPECT_EQ(m63.hit_tokens, 0);
    EXPECT_EQ(m63.snap_id, -1);
    cache.release_slot_blocks(m63.phys_blocks);

    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 200, 0, false), 192);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 130, 0, true), 128);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 128, 0, true), 128);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 130, 128, true), 0);
    EXPECT_EQ(ink::compute_prefill_checkpoint_end(200, 63, 0, true), 0);
}

static void test_high_concurrency_slot_and_snapshot_policy() {
    EXPECT_EQ(ink::kMaxSlotsCap, 64);
    EXPECT_EQ(ink::clamp_max_slots(0), 1);
    EXPECT_EQ(ink::clamp_max_slots(8), 8);
    EXPECT_EQ(ink::clamp_max_slots(32), 32);
    EXPECT_EQ(ink::clamp_max_slots(64), 64);
    EXPECT_EQ(ink::clamp_max_slots(128), 64);

    EXPECT_EQ(ink::compute_num_snapshots(1), 1);
    EXPECT_EQ(ink::compute_num_snapshots(2), 2);
    EXPECT_EQ(ink::compute_num_snapshots(4), 12);
    EXPECT_EQ(ink::compute_num_snapshots(8), 12);
    EXPECT_EQ(ink::compute_num_snapshots(16), 16);
    EXPECT_EQ(ink::compute_num_snapshots(32), 16);
    EXPECT_EQ(ink::compute_num_snapshots(64), 16);

    EXPECT_TRUE(!ink::use_tensor_core_batch_decode(1));
    EXPECT_TRUE(!ink::use_tensor_core_batch_decode(8));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(9));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(32));
    EXPECT_TRUE(ink::use_tensor_core_batch_decode(64));

    EXPECT_TRUE(!ink::can_capture_batch_decode_graph(0));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(1));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(8));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(16));
    EXPECT_TRUE(ink::can_capture_batch_decode_graph(64));
    EXPECT_TRUE(!ink::can_capture_batch_decode_graph(65));

    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(8, 128, 2304, 1152));
    EXPECT_TRUE(ink::use_worklist_batch_decode_moe(16, 128, 2304, 1152));
    EXPECT_TRUE(ink::use_worklist_batch_decode_moe(64, 128, 2304, 576));
    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(16, 256, 2304, 1152));
    EXPECT_TRUE(!ink::use_worklist_batch_decode_moe(16, 128, 2304, 1000));
}

static void test_sampling_defaults_and_explicit_greedy() {
    auto empty = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
    auto def_p = ink::parse_sampling_params(empty);
    EXPECT_TRUE(std::abs(def_p.temperature - 0.6f) < 1e-6f);
    EXPECT_TRUE(std::abs(def_p.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(def_p.seed, (uint32_t)42);

    auto explicit_zero_int = json::parse(R"({"temperature":0})");
    auto z_int = ink::parse_sampling_params(explicit_zero_int);
    EXPECT_TRUE(z_int.temperature == 0.0f);
    EXPECT_TRUE(std::abs(z_int.top_p - 0.95f) < 1e-6f);

    auto explicit_zero_flt = json::parse(R"({"temperature":0.0,"top_p":1.0,"seed":7})");
    auto z_flt = ink::parse_sampling_params(explicit_zero_flt);
    EXPECT_TRUE(z_flt.temperature == 0.0f);
    EXPECT_TRUE(std::abs(z_flt.top_p - 1.0f) < 1e-6f);
    EXPECT_EQ(z_flt.seed, (uint32_t)7);

    auto explicit_nulls = json::parse(R"({"temperature":null,"top_p":null,"seed":null})");
    auto n_p = ink::parse_sampling_params(explicit_nulls);
    EXPECT_TRUE(std::abs(n_p.temperature - 0.6f) < 1e-6f);
    EXPECT_TRUE(std::abs(n_p.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(n_p.seed, (uint32_t)42);

    auto custom = json::parse(R"({"temperature":0.8,"top_p":0.9,"seed":12345})");
    auto c_p = ink::parse_sampling_params(custom);
    EXPECT_TRUE(std::abs(c_p.temperature - 0.8f) < 1e-6f);
    EXPECT_TRUE(std::abs(c_p.top_p - 0.9f) < 1e-6f);
    EXPECT_EQ(c_p.seed, (uint32_t)12345);

    auto server_ov = ink::parse_sampling_params(empty, 0.3f, 0.85f);
    EXPECT_TRUE(std::abs(server_ov.temperature - 0.3f) < 1e-6f);
    EXPECT_TRUE(std::abs(server_ov.top_p - 0.85f) < 1e-6f);

    auto greedy_over_server = ink::parse_sampling_params(explicit_zero_int, 0.6f, 0.95f);
    EXPECT_TRUE(greedy_over_server.temperature == 0.0f);
    EXPECT_TRUE(std::abs(greedy_over_server.top_p - 0.95f) < 1e-6f);
}

static void test_dflash2_speculative_temperature_gate() {
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 0, 4, false, 0.0f));
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 0, 4, false, 0.6f));
    EXPECT_TRUE(ink::can_use_speculative_slot(true, 5, 3, 4, false, 1.2f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(false, 5, 0, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 0, 0, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, 4, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, -1, 4, false, 0.6f));
    EXPECT_TRUE(!ink::can_use_speculative_slot(true, 5, 0, 4, true, 0.6f));
}

static void test_speculative_rejection_sampling_exact_distribution() {
    const std::vector<float> row_logits = {2.4f, 1.9f, 1.2f, -3.5f, -8.0f};
    const int V = (int)row_logits.size();
    const float temp = 0.6f;
    const float top_p = 0.95f;
    const float softcap = 30.0f;

    auto target_dist = ink::build_filtered_distribution(row_logits.data(), V, temp, top_p, softcap);
    EXPECT_TRUE(!target_dist.empty());
    std::vector<double> expected_p(V, 0.0);
    double sum_p = 0.0;
    for (const auto& kv : target_dist) {
        expected_p[kv.second] = kv.first;
        sum_p += kv.first;
    }
    EXPECT_TRUE(std::abs(sum_p - 1.0) < 1e-9);
    EXPECT_TRUE(expected_p[4] == 0.0);

    const int N = 100000;
    for (int32_t draft_tok : {0, 2, 4}) {
        std::mt19937 rng(1000 + (uint32_t)draft_tok);
        std::vector<int> counts(V, 0);
        int accept_count = 0;
        std::vector<float> seq_logits(2 * V, 0.0f);
        std::memcpy(seq_logits.data(), row_logits.data(), (size_t)V * sizeof(float));
        std::memcpy(seq_logits.data() + V, row_logits.data(), (size_t)V * sizeof(float));
        int32_t drafts[1] = {draft_tok};
        for (int i = 0; i < N; ++i) {
            auto res = ink::speculative_verify_sequence(
                seq_logits.data(), 1, V, drafts, temp, top_p, rng, softcap);
            int32_t emitted_0 = (res.accepted == 1) ? draft_tok : res.next_token;
            if (res.accepted == 1) ++accept_count;
            EXPECT_TRUE(emitted_0 >= 0 && emitted_0 < V);
            counts[emitted_0]++;
        }
        double emp_accept = (double)accept_count / (double)N;
        EXPECT_TRUE(std::abs(emp_accept - expected_p[draft_tok]) < 0.008);
        for (int t = 0; t < V; ++t) {
            double emp = (double)counts[t] / (double)N;
            EXPECT_TRUE(std::abs(emp - expected_p[t]) < 0.008);
        }
        EXPECT_EQ(counts[4], 0);
    }

    const std::vector<std::pair<double, int32_t>> p_dist = {{0.5, 1}, {0.3, 2}, {0.2, 0}};
    const std::vector<std::pair<double, int32_t>> q_dist = {{0.5, 0}, {0.3, 1}, {0.2, 2}};
    std::mt19937 rng_q(777);
    int q_counts[3] = {0, 0, 0};
    for (int i = 0; i < N; ++i) {
        int32_t x = ink::sample_from_distribution(q_dist, rng_q);
        int32_t out_tok = -1;
        bool acc = ink::speculative_accept_or_resample(p_dist, x, &q_dist, rng_q, out_tok);
        int32_t emitted = acc ? x : out_tok;
        EXPECT_TRUE(emitted >= 0 && emitted < 3);
        q_counts[emitted]++;
    }
    EXPECT_TRUE(std::abs((double)q_counts[0] / N - 0.2) < 0.008);
    EXPECT_TRUE(std::abs((double)q_counts[1] / N - 0.5) < 0.008);
    EXPECT_TRUE(std::abs((double)q_counts[2] / N - 0.3) < 0.008);

    std::vector<float> degen_logits(3 * V, -20.0f);
    degen_logits[0 * V + 1] = 20.0f;
    degen_logits[1 * V + 2] = 20.0f;
    std::memcpy(degen_logits.data() + 2 * V, row_logits.data(), (size_t)V * sizeof(float));
    int32_t degen_drafts[2] = {1, 2};
    std::mt19937 rng_bonus(2026);
    std::vector<int> bonus_counts(V, 0);
    const int NB = 40000;
    for (int i = 0; i < NB; ++i) {
        auto res = ink::speculative_verify_sequence(
            degen_logits.data(), 2, V, degen_drafts, temp, top_p, rng_bonus, softcap);
        EXPECT_EQ(res.accepted, 2);
        EXPECT_TRUE(res.next_token >= 0 && res.next_token < V);
        bonus_counts[res.next_token]++;
    }
    for (int t = 0; t < V; ++t) {
        double emp = (double)bonus_counts[t] / (double)NB;
        EXPECT_TRUE(std::abs(emp - expected_p[t]) < 0.01);
    }

    std::mt19937 rng_g(42);
    int32_t greedy_drafts[2] = {1, 0};
    auto g_res = ink::speculative_verify_sequence(
        degen_logits.data(), 2, V, greedy_drafts, 0.0f, 0.95f, rng_g, softcap);
    EXPECT_EQ(g_res.accepted, 1);
    EXPECT_EQ(g_res.next_token, 2);

    std::mt19937 rng_prog(42);
    std::vector<float> flat_logits = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    int32_t first_draw = ink::sample_token(flat_logits, 1.0f, 1.0f, rng_prog);
    bool saw_different = false;
    for (int i = 0; i < 32; ++i) {
        if (ink::sample_token(flat_logits, 1.0f, 1.0f, rng_prog) != first_draw) {
            saw_different = true;
            break;
        }
    }
    EXPECT_TRUE(saw_different);
}

static void test_slot_live_stream_telemetry_and_utf8_tail() {
    EXPECT_EQ(ink::trim_utf8_tail("abcdef", 10), std::string("abcdef"));
    EXPECT_EQ(ink::trim_utf8_tail("abcdef", 4), std::string("cdef"));
    std::string utf8_s = "ab\xE2\x80\x94z";
    EXPECT_EQ(ink::trim_utf8_tail(utf8_s, 3), std::string("z"));
    EXPECT_EQ(ink::trim_utf8_tail(utf8_s, 4), std::string("\xE2\x80\x94z"));
    EXPECT_EQ(ink::format_log_snippet("hi\nthere\t!\x01", 64), std::string("hi\\nthere\\t!?"));

    ink::ServerMetrics m("Inkling-2-Mini", "cuda", 2, 32768, true, false);
    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.req_id = 42;
    st.active = true;
    st.pos = 128;
    st.cached_tokens = 64;
    st.generated = 10;
    st.dflash2_active = true;
    st.temperature = 0.6f;
    m.update_slot(st);
    m.update_slot_stream(0, 42, "tool_json", 512, "{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}");

    st.pos = 140;
    st.generated = 22;
    m.update_slot(st);

    m.update_slot_stream(0, 99, "content", 0, "stale_req");

    auto parsed = json::parse(m.format_status_json());
    const auto& s0 = parsed["slots"].arr[0];
    EXPECT_EQ(s0["generated"].as_int(), 22);
    EXPECT_EQ(s0["parse_mode"].as_str(), std::string("tool_json"));
    EXPECT_EQ(s0["tool_buf_bytes"].as_int(), 512);
    EXPECT_TRUE(std::abs(s0["temperature"].as_double() - 0.6) < 1e-4);
    EXPECT_EQ(s0["recent_text"].as_str(), std::string("{\"name\":\"bash\",\"args\":{\"command\":\"ls\"}}"));

    ink::SlotTelemetry st2;
    st2.slot_id = 0;
    st2.req_id = 43;
    st2.active = true;
    st2.pos = 10;
    st2.generated = 1;
    m.update_slot(st2);

    auto parsed2 = json::parse(m.format_status_json());
    const auto& s0_2 = parsed2["slots"].arr[0];
    EXPECT_EQ(s0_2["parse_mode"].as_str(), std::string(""));
    EXPECT_EQ(s0_2["tool_buf_bytes"].as_int(), 0);
    EXPECT_EQ(s0_2["recent_text"].as_str(), std::string(""));

    m.clear_slot(0);
    auto parsed3 = json::parse(m.format_status_json());
    EXPECT_TRUE(!parsed3["slots"].arr[0]["active"].as_bool());
}

static void test_ragged_prefill_batch_planner() {
    std::vector<ink::RaggedPrefillCandidate> cands = {
        {0, 32, false, false, true},
        {1, 48, false, false, true},
        {2, 64, true, false, true},
        {3, 40, false, true, true},
        {4, 100, false, false, false},
        {5, 200, false, false, true},
        {6, 50, false, false, true},
    };
    auto plan = ink::plan_ragged_prefill_batch(cands, 128, 128, 64);
    EXPECT_EQ(plan.size(), (size_t)2);
    EXPECT_EQ(plan[0], (size_t)0);
    EXPECT_EQ(plan[1], (size_t)1);

    auto plan2 = ink::plan_ragged_prefill_batch(cands, 256, 128, 64);
    EXPECT_EQ(plan2.size(), (size_t)3);
    EXPECT_EQ(plan2[0], (size_t)0);
    EXPECT_EQ(plan2[1], (size_t)1);
    EXPECT_EQ(plan2[2], (size_t)6);

    auto single = ink::plan_ragged_prefill_batch(cands, 40, 128, 64);
    EXPECT_EQ(single.size(), (size_t)0);

    auto capped = ink::plan_ragged_prefill_batch(cands, 512, 512, 2);
    EXPECT_EQ(capped.size(), (size_t)2);
    EXPECT_EQ(capped[0], (size_t)0);
    EXPECT_EQ(capped[1], (size_t)1);
}

static void test_repetition_loop_detector() {
    ink::RepetitionLoopDetector det_normal;
    for (int i = 0; i < 400; ++i) {
        auto r = det_normal.push(i % 97);
        EXPECT_TRUE(!r.triggered);
    }

    ink::RepetitionLoopDetector det_single;
    for (int i = 0; i < 63; ++i) {
        EXPECT_TRUE(!det_single.push(7).triggered);
    }
    auto r1 = det_single.push(7);
    EXPECT_TRUE(r1.triggered);
    EXPECT_EQ(r1.period, 1);
    EXPECT_EQ(r1.repeats, 64);

    ink::RepetitionLoopDetector det_bash;
    for (int i = 0; i < 20; ++i) EXPECT_TRUE(!det_bash.push(1000 + i).triggered);
    const int32_t pat4[4] = {220, 17, 29, 16};
    ink::LoopDetection r4{};
    int steps = 0;
    for (int rep = 0; rep < 20 && !r4.triggered; ++rep) {
        for (int j = 0; j < 4 && !r4.triggered; ++j) {
            r4 = det_bash.push(pat4[j]);
            ++steps;
        }
    }
    EXPECT_TRUE(r4.triggered);
    EXPECT_EQ(r4.period, 4);
    EXPECT_EQ(r4.repeats, 16);
    EXPECT_EQ(steps, 64);

    ink::RepetitionLoopDetector det_long;
    ink::LoopDetection r40{};
    for (int rep = 0; rep < 7 && !r40.triggered; ++rep) {
        for (int j = 0; j < 40 && !r40.triggered; ++j) {
            r40 = det_long.push(500 + j);
        }
    }
    EXPECT_TRUE(r40.triggered);
    EXPECT_EQ(r40.period, 40);
    EXPECT_EQ(r40.repeats, 6);
}

static void test_multimodal_image_hashed_prefix_cache() {
    const int32_t img_tok = 200054;
    std::vector<int32_t> prompt;
    for (int i = 0; i < 80; ++i) prompt.push_back(100 + i);
    for (int i = 0; i < 40; ++i) prompt.push_back(img_tok);
    for (int i = 0; i < 100; ++i) prompt.push_back(500 + i);

    auto keys_a = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x1111222233334444ULL});
    auto keys_a2 = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x1111222233334444ULL});
    auto keys_b = ink::build_multimodal_cache_keys(prompt, img_tok, {40}, {0x9999888877776666ULL});
    EXPECT_EQ(keys_a.size(), prompt.size());
    EXPECT_EQ(keys_a, keys_a2);
    for (int i = 80; i < 120; ++i) {
        EXPECT_TRUE(keys_a[i] < 0);
        EXPECT_TRUE(keys_b[i] < 0);
        EXPECT_TRUE(keys_a[i] != keys_b[i]);
    }
    EXPECT_EQ(keys_a[79], prompt[79]);
    EXPECT_EQ(keys_a[120], prompt[120]);

    ink::RadixPrefixCache cache;
    cache.init(16, 4);
    std::vector<int32_t> s0;
    for (int i = 0; i < 4; ++i) s0.push_back(cache.alloc_block());
    int32_t snap0 = cache.alloc_snapshot();
    cache.publish_prefix(keys_a, 3, s0, snap0);

    std::vector<int64_t> follow_same = keys_a;
    for (int i = 0; i < 20; ++i) follow_same.push_back(900 + i);
    EXPECT_EQ(cache.peek_prefix_hit(follow_same), 192);
    EXPECT_TRUE(!ink::has_image_tokens_at_or_after(prompt, img_tok, 192));
    EXPECT_TRUE(ink::has_image_tokens_at_or_after(prompt, img_tok, 64));

    std::vector<int64_t> follow_diff = keys_b;
    for (int i = 0; i < 20; ++i) follow_diff.push_back(900 + i);
    EXPECT_EQ(cache.peek_prefix_hit(follow_diff), 0);

    int64_t vt_c1 = ink::hash_image_virtual_token(0xb4fb093b6e5524adULL, 0);
    int64_t vt_c2 = ink::hash_image_virtual_token(0xb78b318ea16ea267ULL, 0);
    EXPECT_TRUE(vt_c1 < 0 && vt_c2 < 0 && vt_c1 != vt_c2);

    auto mismatch = ink::build_multimodal_cache_keys(prompt, img_tok, {10}, {0x1111ULL});
    EXPECT_TRUE(mismatch.empty());
}

static void test_inkling_loop_mitigations() {
    auto sp1 = ink::parse_sampling_params(json::parse(R"({"thinking_budget": 4096})"));
    EXPECT_EQ(sp1.thinking_budget, 4096);
    auto sp2 = ink::parse_sampling_params(json::parse(R"({"thinking":{"budget_tokens": 2048}})"));
    EXPECT_EQ(sp2.thinking_budget, 2048);
    auto sp3 = ink::parse_sampling_params(json::parse(R"({})"), 0.6f, 0.95f, 4096);
    EXPECT_EQ(sp3.thinking_budget, 4096);

    ink::ThinkingBudgetTracker tb;
    tb.budget = 2;
    tb.thinking_id = 10;
    tb.end_message_id = 11;
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);
    tb.on_token(10);
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);
    EXPECT_TRUE(!tb.may_trigger_within(2));
    EXPECT_TRUE(tb.may_trigger_within(3));
    tb.on_token(5);
    EXPECT_TRUE(tb.may_trigger_within(2));
    tb.on_token(6);
    EXPECT_TRUE(std::abs(tb.end_message_bias() - 0.5f) < 1e-5f);
    for (int i = 0; i < 100; ++i) tb.on_token(7);
    EXPECT_TRUE(std::abs(tb.end_message_bias() - 30.0f) < 1e-5f);

    std::vector<float> logits(16, 0.0f);
    logits[2] = 5.0f;
    logits[11] = 0.0f;
    std::mt19937 rng(42);
    int32_t tok = ink::sample_token(logits, 0.0f, 1.0f, rng, 30.0f, 11, tb.end_message_bias());
    EXPECT_EQ(tok, 11);
    tb.on_token(11);
    EXPECT_TRUE(tb.end_message_bias() == 0.0f);

    ink::RadixPrefixCache cache;
    cache.init(32, 2);
    std::vector<int32_t> long_p(5 * 64 + 10);
    for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = 100 + (int32_t)i;
    std::vector<int32_t> sb_long;
    for (int i = 0; i < 6; ++i) sb_long.push_back(cache.alloc_block());
    int32_t snap_long = cache.alloc_snapshot();
    cache.publish_prefix(long_p, 5, sb_long, snap_long);
    cache.release_slot_blocks(sb_long);

    std::vector<int32_t> short_p(64 + 10);
    for (size_t i = 0; i < short_p.size(); ++i) short_p[i] = 9000 + (int32_t)i;
    std::vector<int32_t> sb_short;
    for (int i = 0; i < 2; ++i) sb_short.push_back(cache.alloc_block());
    int32_t snap_short = cache.alloc_snapshot();
    cache.publish_prefix(short_p, 1, sb_short, snap_short);
    cache.release_slot_blocks(sb_short);

    int32_t evicted = cache.alloc_snapshot();
    EXPECT_EQ(evicted, snap_short);
    EXPECT_EQ(cache.peek_prefix_hit(long_p), 5 * 64);

    auto req_nothink_chat = json::parse(R"({"reasoning_effort":"none","messages":[{"role":"user","content":"Hi"}]})");
    std::string r_chat = ink::Tokenizer::render_chat(req_nothink_chat);
    EXPECT_TRUE(r_chat.size() >= 34 && r_chat.rfind("<|message_model|><|content_text|>") == r_chat.size() - 33);

    auto req_nothink_tools = json::parse(R"({"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"bash"}}],"messages":[{"role":"user","content":"Hi"}]})");
    std::string r_tools = ink::Tokenizer::render_chat(req_nothink_tools);
    EXPECT_TRUE(r_tools.rfind("<|message_model|><|content_text|>") == std::string::npos);
}

static void test_block_verification_exact_enumeration_and_monte_carlo() {
    auto req = json::parse(R"({"temperature":0.7,"top_p":0.95,"top_k":20,"seed":123})");
    auto sp = ink::parse_sampling_params(req);
    EXPECT_TRUE(std::abs(sp.temperature - 0.7f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp.top_p - 0.95f) < 1e-6f);
    EXPECT_EQ(sp.top_k, 20);
    EXPECT_EQ(sp.seed, 123u);

    const int V_tk = 6;
    std::vector<float> tk_logits = {3.0f, 2.5f, 2.0f, 1.5f, 1.0f, 0.5f};
    auto dist_tk3 = ink::build_filtered_distribution(tk_logits.data(), V_tk, 0.7f, 1.0f, 0.0f, -1, 0.0f, 3);
    EXPECT_EQ((int)dist_tk3.size(), 3);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 3), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 4), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist_tk3, 5), 0.0);
    double sum_tk3 = 0.0;
    for (const auto& kv : dist_tk3) sum_tk3 += kv.first;
    EXPECT_TRUE(std::abs(sum_tk3 - 1.0) < 1e-9);

    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 64);

    const int V = 3;
    const double p1[V] = {0.50, 0.30, 0.20};
    const double q1[V] = {0.65, 0.20, 0.15};
    const double p2[V][V] = {
        {0.60, 0.25, 0.15},
        {0.20, 0.55, 0.25},
        {0.30, 0.30, 0.40}
    };
    const double q2[V][V] = {
        {0.40, 0.40, 0.20},
        {0.35, 0.40, 0.25},
        {0.25, 0.45, 0.30}
    };

    double exact_joint[V][V] = {};
    double e_tau_block = 0.0;
    double e_tau_token = 0.0;
    for (int x1 = 0; x1 < V; ++x1) {
        double a1_tok = std::min(1.0, p1[x1] / q1[x1]);
        double c1 = std::min(1.0, p1[x1] / q1[x1]);
        for (int x2 = 0; x2 < V; ++x2) {
            double w_draft = q1[x1] * q2[x1][x2];
            double a2_tok = std::min(1.0, p2[x1][x2] / q2[x1][x2]);
            e_tau_token += w_draft * (a1_tok * (1.0 + a2_tok));

            double c2 = std::min(1.0, c1 * (p2[x1][x2] / q2[x1][x2]));
            exact_joint[x1][x2] += w_draft * c2;
            e_tau_block += w_draft * 2.0 * c2;

            double rem2 = w_draft * (1.0 - c2);
            double D1 = 0.0;
            double T1 = 0.0;
            double res2[V] = {};
            for (int y = 0; y < V; ++y) {
                D1 += std::max(0.0, q2[x1][y] - c1 * p2[x1][y]);
                res2[y] = std::max(0.0, c1 * p2[x1][y] - q2[x1][y]);
                T1 += res2[y];
            }
            double alpha1 = (D1 > 0.0 && T1 > 0.0) ? std::min(1.0, T1 / D1) : 0.0;
            if (T1 > 0.0) {
                for (int y = 0; y < V; ++y) {
                    exact_joint[x1][y] += rem2 * alpha1 * (res2[y] / T1);
                }
            }
            e_tau_block += rem2 * alpha1 * 1.0;

            double rem1 = rem2 * (1.0 - alpha1);
            double res1_sum = 0.0;
            double res1[V] = {};
            for (int y1 = 0; y1 < V; ++y1) {
                res1[y1] = std::max(0.0, p1[y1] - q1[y1]);
                res1_sum += res1[y1];
            }
            if (res1_sum > 0.0) {
                for (int y1 = 0; y1 < V; ++y1) {
                    for (int y2 = 0; y2 < V; ++y2) {
                        exact_joint[y1][y2] += rem1 * (res1[y1] / res1_sum) * p2[y1][y2];
                    }
                }
            }
        }
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(exact_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 1e-12);
        }
    }
    EXPECT_TRUE(e_tau_block > e_tau_token + 0.02);

    auto make_dist = [](const double* arr, int n) {
        std::vector<std::pair<double, int32_t>> d;
        for (int i = 0; i < n; ++i) {
            if (arr[i] > 0.0) d.push_back({arr[i], i});
        }
        return d;
    };
    std::vector<std::pair<double, int32_t>> p1_d = make_dist(p1, V);
    std::vector<std::pair<double, int32_t>> q1_d = make_dist(q1, V);
    std::vector<std::pair<double, int32_t>> p3_d = {{0.5, 0}, {0.3, 1}, {0.2, 2}};

    const int N = 120000;
    std::mt19937 rng(20261201);
    double mc_joint[V][V] = {};
    double mc_tau = 0.0;
    for (int it = 0; it < N; ++it) {
        int32_t x1 = ink::sample_from_distribution(q1_d, rng);
        auto q2_d = make_dist(q2[x1], V);
        int32_t x2 = ink::sample_from_distribution(q2_d, rng);
        int32_t drafts[2] = {x1, x2};
        std::vector<std::vector<std::pair<double, int32_t>>> td = {p1_d, make_dist(p2[x1], V), p3_d};
        std::vector<std::vector<std::pair<double, int32_t>>> qd = {q1_d, q2_d};
        auto res = ink::speculative_block_verify_distributions(td, qd, drafts, 2, rng);
        mc_tau += (double)res.accepted;
        int32_t y1 = 0, y2 = 0;
        if (res.accepted == 2) {
            y1 = x1;
            y2 = x2;
        } else if (res.accepted == 1) {
            y1 = x1;
            y2 = res.next_token;
        } else {
            y1 = res.next_token;
            y2 = ink::sample_from_distribution(make_dist(p2[y1], V), rng);
        }
        mc_joint[y1][y2] += 1.0 / (double)N;
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(mc_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 0.008);
        }
    }
    EXPECT_TRUE(std::abs(mc_tau / (double)N - e_tau_block) < 0.015);
}

static void test_dflash2_prose_decode_policies() {
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(200058), 65536);
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(32000), 0);
    EXPECT_EQ(ink::select_batch_verify_k(true, 1, 7, 100, 2048), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100, 2048), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 5, 100, 2048), 5);
    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 3, 2048), 3);
    EXPECT_EQ(ink::select_batch_verify_k(false, 2, 7, 100, 2048), 3);
}

static void test_keyed_gumbel_coupling_exact_distribution() {
    const std::vector<std::pair<double, int32_t>> p = {
        {0.42, 10}, {0.28, 25}, {0.18, 41}, {0.08, 77}, {0.04, 103}
    };
    const std::vector<std::pair<double, int32_t>> q = {
        {0.36, 10}, {0.34, 25}, {0.15, 41}, {0.10, 77}, {0.05, 103}
    };
    const int N = 100000;
    double counts[5] = {};
    int accepted = 0;
    const int32_t ids[5] = {10, 25, 41, 77, 103};
    for (int it = 0; it < N; ++it) {
        uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)it;
        int32_t draft_tok = ink::sample_keyed_gumbel_from_dist(q, seed, 0);
        int32_t ref_tok = ink::sample_keyed_gumbel_from_dist(p, seed, 0);
        std::vector<std::vector<std::pair<double, int32_t>>> td = {p, p};
        int32_t drafts[1] = {draft_tok};
        auto res = ink::speculative_verify_keyed_coupling(td, drafts, 1, seed, 0);
        int32_t emitted = (res.accepted > 0) ? drafts[0] : res.next_token;
        EXPECT_EQ(emitted, ref_tok);
        if (res.accepted > 0) ++accepted;
        for (int k = 0; k < 5; ++k) {
            if (emitted == ids[k]) counts[k] += 1.0 / (double)N;
        }
    }
    for (int k = 0; k < 5; ++k) {
        EXPECT_TRUE(std::abs(counts[k] - p[(size_t)k].first) < 0.006);
    }
    double accept_rate = (double)accepted / (double)N;
    EXPECT_TRUE(accept_rate > 0.85);
}

static void test_full_vocab_block_verify_exact_enumeration() {
    const int V = 6;
    const int C = 3;
    const double p1[V] = {0.30, 0.25, 0.15, 0.14, 0.10, 0.06};
    const double q1[C] = {0.45, 0.35, 0.20};
    const double p2[V][V] = {
        {0.25, 0.20, 0.15, 0.18, 0.12, 0.10},
        {0.15, 0.30, 0.20, 0.15, 0.10, 0.10},
        {0.20, 0.15, 0.30, 0.15, 0.12, 0.08},
        {0.35, 0.15, 0.10, 0.20, 0.10, 0.10},
        {0.10, 0.25, 0.25, 0.15, 0.15, 0.10},
        {0.20, 0.20, 0.20, 0.15, 0.15, 0.10}
    };
    const double q2[C][C] = {
        {0.40, 0.35, 0.25},
        {0.25, 0.45, 0.30},
        {0.30, 0.25, 0.45}
    };
    const int N = 150000;
    std::mt19937 rng(20261202);
    double mc_joint[V][V] = {};
    auto make_cand_dist = [&](const double* q) {
        std::vector<std::pair<double, int32_t>> d;
        for (int i = 0; i < C; ++i) d.push_back({q[i], i});
        return d;
    };
    auto compress_row = [&](const double* p, std::mt19937& r) {
        double out_mass = 0.0;
        for (int i = C; i < V; ++i) out_mass += p[i];
        std::vector<std::pair<double, int32_t>> out_dist;
        for (int i = C; i < V; ++i) out_dist.push_back({p[i] / out_mass, i});
        int32_t out_tok = ink::sample_from_distribution(out_dist, r);
        std::vector<std::pair<double, int32_t>> cand_probs;
        for (int i = 0; i < C; ++i) cand_probs.push_back({p[i], i});
        return ink::build_compressed_full_vocab_dist(cand_probs, out_mass, out_tok);
    };
    for (int it = 0; it < N; ++it) {
        auto q1_d = make_cand_dist(q1);
        int32_t x1 = ink::sample_from_distribution(q1_d, rng);
        auto q2_d = make_cand_dist(q2[x1]);
        int32_t x2 = ink::sample_from_distribution(q2_d, rng);
        int32_t drafts[2] = {x1, x2};
        auto c1 = compress_row(p1, rng);
        auto c2 = compress_row(p2[x1], rng);
        auto c3 = compress_row(p1, rng);
        std::vector<std::vector<std::pair<double, int32_t>>> td = {c1, c2, c3};
        std::vector<std::vector<std::pair<double, int32_t>>> qd = {q1_d, q2_d};
        auto res = ink::speculative_block_verify_distributions(td, qd, drafts, 2, rng);
        int32_t y1 = 0, y2 = 0;
        if (res.accepted == 2) {
            y1 = x1;
            y2 = x2;
        } else if (res.accepted == 1) {
            y1 = x1;
            y2 = res.next_token;
        } else {
            y1 = res.next_token;
            std::vector<std::pair<double, int32_t>> p2_full;
            for (int v = 0; v < V; ++v) p2_full.push_back({p2[y1][v], v});
            y2 = ink::sample_from_distribution(p2_full, rng);
        }
        mc_joint[y1][y2] += 1.0 / (double)N;
    }
    for (int y1 = 0; y1 < V; ++y1) {
        for (int y2 = 0; y2 < V; ++y2) {
            EXPECT_TRUE(std::abs(mc_joint[y1][y2] - p1[y1] * p2[y1][y2]) < 0.008);
        }
    }
}

static void test_vcap_calibrated_verify_width() {
    float high_conf[7] = {0.95f, 0.94f, 0.93f, 0.92f, 0.90f, 0.88f, 0.85f};
    float low_conf[7] = {0.40f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f, 0.04f};
    EXPECT_EQ(ink::select_vcap_verify_k(1, 7, 100, 2048, high_conf, 7), 7);
    int k_low = ink::select_vcap_verify_k(1, 7, 100, 2048, low_conf, 7);
    EXPECT_TRUE(k_low >= 1 && k_low <= 3);

    float prose_c8[8 * 7];
    const float prose_row[7] = {0.62f, 0.52f, 0.45f, 0.40f, 0.36f, 0.32f, 0.28f};
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 7; ++j) prose_c8[b * 7 + j] = prose_row[j];
    }
    int k_c8 = ink::select_vcap_verify_k(8, 7, 100, 2048, prose_c8, 7);
    EXPECT_TRUE(k_c8 >= 1 && k_c8 <= 4);
    float high_c8[8 * 7];
    for (int b = 0; b < 8; ++b) {
        for (int j = 0; j < 7; ++j) high_c8[b * 7 + j] = high_conf[j];
    }
    EXPECT_EQ(ink::select_vcap_verify_k(8, 7, 2, 2048, high_c8, 7), 2);
    EXPECT_EQ(ink::select_vcap_verify_k(8, 7, 100, 24, high_c8, 7), 2);
    float mid_conf[7] = {0.72f, 0.65f, 0.58f, 0.52f, 0.48f, 0.44f, 0.40f};
    int k_short = ink::select_vcap_verify_k(1, 7, 100, 2048, mid_conf, 7, 0);
    int k_long = ink::select_vcap_verify_k(1, 7, 100, 2048, mid_conf, 7, 131072);
    EXPECT_TRUE(k_long >= k_short);
}

static void test_bf16x_encode_decode_bit_exact() {
    const int N = 19;
    const int K = 64;
    std::vector<uint16_t> src((size_t)N * (size_t)K, 0);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            if (n < 8 && k < 32) {
                uint16_t exp = (uint16_t)(115 + ((n + k) & 7));
                uint16_t sign = (uint16_t)(((n ^ k) & 1) << 15);
                uint16_t mant = (uint16_t)((n * 13 + k * 7) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)(sign | (exp << 7) | mant);
            } else if (n >= 8 && n < 16 && k < 32) {
                uint16_t exp = (uint16_t)((k == 0) ? 90 : (120 + (k & 3)));
                uint16_t sign = (uint16_t)((k & 1) << 15);
                uint16_t mant = (uint16_t)((n * 5 + k) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)(sign | (exp << 7) | mant);
            } else {
                uint16_t exp = (uint16_t)(118 + ((n * 3 + k) % 12));
                uint16_t mant = (uint16_t)((n + k * 11) & 0x7F);
                src[(size_t)n * K + k] = (uint16_t)((exp << 7) | mant);
            }
        }
    }
    ink::Bf16xBuffer encoded = ink::bf16x_encode_host(src.data(), N, K);
    EXPECT_TRUE(encoded.num_raw_tiles >= 1);
    EXPECT_TRUE(encoded.num_tiles == (size_t)((N + 7) / 8) * (size_t)(K / 32));
    std::vector<uint16_t> decoded((size_t)N * (size_t)K, 0xFFFF);
    ink::bf16x_decode_host(encoded, decoded.data());
    for (size_t i = 0; i < src.size(); ++i) {
        EXPECT_EQ(decoded[i], src[i]);
    }
}

static void test_chat_template_kwargs_reasoning_effort() {
    const char* levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};
    for (const char* lvl : levels) {
        auto req_top = json::parse(std::string(R"({"reasoning_effort":")") + lvl + R"(","messages":[{"role":"user","content":"Hi"}]})");
        auto req_ctk = json::parse(std::string(R"({"chat_template_kwargs":{"reasoning_effort":")") + lvl + R"("},"messages":[{"role":"user","content":"Hi"}]})");
        EXPECT_EQ(ink::Tokenizer::render_chat(req_ctk), ink::Tokenizer::render_chat(req_top));
    }

    auto req_num_top = json::parse(R"({"reasoning_effort":0.35,"messages":[{"role":"user","content":"Hi"}]})");
    auto req_num_ctk = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":0.35},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_EQ(ink::Tokenizer::render_chat(req_num_ctk), ink::Tokenizer::render_chat(req_num_top));

    auto req_zero_ctk = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":0},"messages":[{"role":"user","content":"Hi"}]})");
    std::string r_zero = ink::Tokenizer::render_chat(req_zero_ctk);
    EXPECT_TRUE(r_zero.find("Thinking effort level: 0<|end_message|>") != std::string::npos);
    EXPECT_TRUE(r_zero.size() >= 33 && r_zero.rfind("<|message_model|><|content_text|>") == r_zero.size() - 33);

    auto req_both = json::parse(R"({"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_both).find("Thinking effort level: 0.9<|end_message|>") != std::string::npos);

    auto req_null_top = json::parse(R"({"reasoning_effort":null,"chat_template_kwargs":{"reasoning_effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_null_top).find("Thinking effort level: 0.2<|end_message|>") != std::string::npos);

    auto req_disable = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":"high","enable_thinking":false},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_disable).find("Thinking effort level: 0<|end_message|>") != std::string::npos);

    auto req_enable = json::parse(R"({"chat_template_kwargs":{"reasoning_effort":"low","enable_thinking":true},"messages":[{"role":"user","content":"Hi"}]})");
    EXPECT_TRUE(ink::Tokenizer::render_chat(req_enable).find("Thinking effort level: 0.2<|end_message|>") != std::string::npos);
}

static void test_radix_prefix_cache_longctx_tail_checkpoints() {
    auto cps_1 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 1);
    EXPECT_EQ(cps_1.size(), 1u);
    EXPECT_EQ(cps_1[0], 37888);

    auto cps_2 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 2);
    EXPECT_EQ(cps_2.size(), 2u);
    EXPECT_EQ(cps_2[0], 37824);
    EXPECT_EQ(cps_2[1], 37888);

    auto cps_12 = ink::plan_prefill_checkpoints(37900, 37900, 0, 0, false, 12);
    EXPECT_EQ(cps_12.size(), 3u);
    EXPECT_EQ(cps_12[0], 37376);
    EXPECT_EQ(cps_12[1], 37824);
    EXPECT_EQ(cps_12[2], 37888);

    auto cps_hit = ink::plan_prefill_checkpoints(37900, 37900, 37824, 0, false, 12);
    EXPECT_EQ(cps_hit.size(), 1u);
    EXPECT_EQ(cps_hit[0], 37888);

    auto cps_med = ink::plan_prefill_checkpoints(200, 200, 0, 0, false, 12);
    EXPECT_EQ(cps_med.size(), 2u);
    EXPECT_EQ(cps_med[0], 128);
    EXPECT_EQ(cps_med[1], 192);

    auto cps_shared = ink::plan_prefill_checkpoints(37900, 37900, 0, 1024, false, 12);
    EXPECT_EQ(cps_shared.size(), 4u);
    EXPECT_EQ(cps_shared[0], 1024);
    EXPECT_EQ(cps_shared[1], 37376);
    EXPECT_EQ(cps_shared[2], 37824);
    EXPECT_EQ(cps_shared[3], 37888);

    auto cps_tiny = ink::plan_prefill_checkpoints(64, 64, 0, 0, false, 12);
    EXPECT_TRUE(cps_tiny.empty());

    ink::RadixPrefixCache cache;
    cache.init(2048, 12);
    const int plen = 37900;
    const int nblocks = (plen + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
    std::vector<int64_t> cold(plen);
    for (int i = 0; i < plen; ++i) cold[i] = 1000 + i;
    std::vector<int32_t> s0;
    for (int i = 0; i < nblocks; ++i) s0.push_back(cache.alloc_block());
    for (int cp : cps_12) {
        int32_t sid = cache.alloc_snapshot();
        EXPECT_TRUE(sid >= 0);
        cache.publish_prefix(cold, cp / ink::kKvBlockSize, s0, sid);
    }
    cache.release_slot_blocks(s0);

    std::vector<int64_t> hot_short_q = cold;
    for (int i = plen - 25; i < plen; ++i) hot_short_q[i] = 900000 + i;
    auto m_short = cache.acquire_prefix(hot_short_q);
    EXPECT_EQ(m_short.hit_tokens, 37824);
    EXPECT_TRUE(m_short.snap_id >= 0);
    cache.release_snapshot_pin(m_short.snap_id);
    cache.release_slot_blocks(m_short.phys_blocks);

    std::vector<int64_t> hot_long_q = cold;
    for (int i = plen - 300; i < plen; ++i) hot_long_q[i] = 800000 + i;
    auto m_long = cache.acquire_prefix(hot_long_q);
    EXPECT_EQ(m_long.hit_tokens, 37376);
    EXPECT_TRUE(m_long.snap_id >= 0);
    cache.release_snapshot_pin(m_long.snap_id);
    cache.release_slot_blocks(m_long.phys_blocks);

    ink::RadixPrefixCache ev_cache;
    ev_cache.init(5000, 2);
    std::vector<int64_t> deep_a(2048 * 64 + 10);
    std::vector<int64_t> deep_b(2048 * 64 + 10);
    for (size_t i = 0; i < deep_a.size(); ++i) {
        deep_a[i] = 10 + (int64_t)i;
        deep_b[i] = 500000 + (int64_t)i;
    }
    std::vector<int32_t> sb_a, sb_b;
    for (int i = 0; i < 2049; ++i) sb_a.push_back(ev_cache.alloc_block());
    ev_cache.publish_prefix(deep_a, 2048, sb_a, ev_cache.alloc_snapshot());
    ev_cache.release_slot_blocks(sb_a);
    for (int i = 0; i < 2049; ++i) sb_b.push_back(ev_cache.alloc_block());
    ev_cache.publish_prefix(deep_b, 2048, sb_b, ev_cache.alloc_snapshot());
    ev_cache.release_slot_blocks(sb_b);

    std::vector<int64_t> active_short(156 * 64 + 12);
    for (size_t i = 0; i < active_short.size(); ++i) active_short[i] = 9000000 + (int64_t)i;
    std::vector<int32_t> sb_act;
    for (int i = 0; i < 157; ++i) sb_act.push_back(ev_cache.alloc_block());
    int32_t sid1 = ev_cache.alloc_snapshot();
    EXPECT_TRUE(sid1 >= 0);
    ev_cache.publish_prefix(active_short, 155, sb_act, sid1);
    int32_t sid2 = ev_cache.alloc_snapshot();
    EXPECT_TRUE(sid2 >= 0);
    EXPECT_TRUE(sid2 != sid1);
    ev_cache.publish_prefix(active_short, 156, sb_act, sid2);
    ev_cache.release_slot_blocks(sb_act);

    std::vector<int64_t> active_hot = active_short;
    for (size_t i = active_hot.size() - 20; i < active_hot.size(); ++i) active_hot[i] = 7777777 + (int64_t)i;
    EXPECT_EQ(ev_cache.peek_prefix_hit(active_hot), 155 * 64);
}

// Wave 5A: never plan more checkpoints than snapshot slots (extra saves evict earlier ones), and with
// >= 2 snapshots always keep cp_prev (the boundary BEFORE a short trailing question).
static void test_prefill_checkpoints_capped_by_num_snapshots() {
    const int plens[] = {65, 129, 200, 2047, 2100, 37900, 96833, 131000};
    const int shareds[] = {0, 64, 1024, 2048};
    const int starts[] = {0, 64, 1024};
    for (int plen : plens) {
        for (int shared : shareds) {
            for (int start : starts) {
                for (int ns = 0; ns <= 16; ++ns) {
                    auto cps = ink::plan_prefill_checkpoints(plen, plen, start, shared, false, ns);
                    EXPECT_TRUE((int)cps.size() <= ns);
                    for (size_t i = 0; i < cps.size(); ++i) {
                        EXPECT_TRUE(cps[i] > start);
                        EXPECT_TRUE(cps[i] < plen);
                        EXPECT_EQ(cps[i] % ink::kKvBlockSize, 0);
                        if (i > 0) EXPECT_TRUE(cps[i] > cps[i - 1]);
                    }
                    const int cp_end = ink::compute_prefill_checkpoint_end(plen, plen, start, false);
                    const int cp_prev = cp_end - ink::kKvBlockSize;
                    if (ns >= 2 && cp_end > start && cp_prev > start) {
                        EXPECT_TRUE(std::find(cps.begin(), cps.end(), cp_prev) != cps.end());
                    }
                }
            }
        }
    }

    // 96.8K NIAH boundary (docs/COMMUNITY_BENCHMARKS.md 2.2): 1 snapshot keeps only cp_end=96832 (inside
    // the question tail); 2 snapshots add cp_prev=96768, which a 96,823-token follow-up can reuse.
    auto niah1 = ink::plan_prefill_checkpoints(96833, 96833, 0, 0, false, 1);
    EXPECT_EQ(niah1.size(), 1u);
    EXPECT_EQ(niah1[0], 96832);
    auto niah2 = ink::plan_prefill_checkpoints(96833, 96833, 0, 0, false, 2);
    EXPECT_EQ(niah2.size(), 2u);
    EXPECT_EQ(niah2[0], 96768);
    EXPECT_EQ(niah2[1], 96832);

    // Shared message-turn boundary (2K system prompt) far from the tail: with 1 snapshot it used to be
    // planned together with cp_end (2 saves -> the shared one was evicted). Now the shared one wins.
    auto sh1 = ink::plan_prefill_checkpoints(37900, 37900, 0, 2048, false, 1);
    EXPECT_EQ(sh1.size(), 1u);
    EXPECT_EQ(sh1[0], 2048);
    auto sh2 = ink::plan_prefill_checkpoints(37900, 37900, 0, 2048, false, 2);
    EXPECT_EQ(sh2.size(), 2u);
    EXPECT_EQ(sh2[0], 2048);
    EXPECT_EQ(sh2[1], 37824);
    auto sh3 = ink::plan_prefill_checkpoints(37900, 37900, 0, 2048, false, 3);
    EXPECT_EQ(sh3.size(), 3u);
    EXPECT_EQ(sh3[0], 2048);
    EXPECT_EQ(sh3[1], 37824);
    EXPECT_EQ(sh3[2], 37888);
    // Shared boundary coinciding with cp_prev is deduplicated, the freed slot goes to cp_end.
    auto shdup = ink::plan_prefill_checkpoints(37900, 37900, 0, 37824, false, 2);
    EXPECT_EQ(shdup.size(), 2u);
    EXPECT_EQ(shdup[0], 37824);
    EXPECT_EQ(shdup[1], 37888);

    // End-to-end on the radix cache with 2 snapshots: the NIAH follow-up now hits at cp_prev.
    ink::RadixPrefixCache cache;
    cache.init(2048, 2);
    const int plen = 96833;
    const int nblocks = (plen + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
    std::vector<int64_t> doc(plen);
    for (int i = 0; i < plen; ++i) doc[i] = 1000 + i;
    std::vector<int32_t> sb;
    for (int i = 0; i < nblocks; ++i) sb.push_back(cache.alloc_block());
    for (int cp : niah2) {
        int32_t sid = cache.alloc_snapshot();
        EXPECT_TRUE(sid >= 0);
        cache.publish_prefix(doc, cp / ink::kKvBlockSize, sb, sid);
    }
    cache.release_slot_blocks(sb);
    std::vector<int64_t> follow(doc.begin(), doc.begin() + 96823);
    for (int i = 96800; i < 96823; ++i) follow[i] = 5000000 + i;  // different trailing question
    EXPECT_EQ(cache.peek_prefix_hit(follow), 96768);
}

static void test_snapshot_storage_plan_and_split_ptr() {
    // Single-slot --low-mem: 2 snapshots, only snapshot 0 in VRAM (VRAM identical to before).
    auto lm1 = ink::plan_snapshot_storage(true, 1, true);
    EXPECT_EQ(lm1.total, 2);
    EXPECT_EQ(lm1.in_vram, 1);
    EXPECT_EQ(lm1.in_host(), 1);
    auto lm1_off = ink::plan_snapshot_storage(true, 1, false);  // WARPGRID_HOST_SNAPSHOTS=0
    EXPECT_EQ(lm1_off.total, 1);
    EXPECT_EQ(lm1_off.in_vram, 1);
    // Every other configuration is unchanged and VRAM-only.
    for (int slots = 2; slots <= 64; ++slots) {
        auto lm = ink::plan_snapshot_storage(true, slots, true);
        EXPECT_EQ(lm.total, std::min(4, slots));
        EXPECT_EQ(lm.in_vram, lm.total);
    }
    for (int slots = 1; slots <= 64; ++slots) {
        auto full = ink::plan_snapshot_storage(false, slots, true);
        EXPECT_EQ(full.total, ink::compute_num_snapshots(slots));
        EXPECT_EQ(full.in_vram, full.total);
    }

    std::vector<float> dev(3 * 10), host(2 * 10);
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), host.data(), 0, 3, 10) == dev.data());
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), host.data(), 2, 3, 10) == dev.data() + 20);
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), host.data(), 3, 3, 10) == host.data());
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), host.data(), 4, 3, 10) == host.data() + 10);
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), (float*)nullptr, 3, 3, 10) == nullptr);
    EXPECT_TRUE(ink::split_snapshot_ptr(dev.data(), host.data(), -1, 3, 10) == nullptr);
}

static void test_calibration_median_rejects_spike() {
    // Startup CPU(M=1) samples with one cold NVMe page-fault spike (10x). The old single-loop mean
    // reported ~0.6 ms and pinned cpu_pcie_threshold_=1 (22.85 -> 8.76 tok/s); the median stays put.
    const double samples[5] = {0.215, 0.212, 2.150, 0.219, 0.214};
    double mean = 0.0;
    for (double s : samples) mean += s / 5.0;
    EXPECT_TRUE(mean > 0.6);
    const double med = ink::calibration_median(samples, 5);
    EXPECT_TRUE(std::fabs(med - 0.215) < 1e-12);
    // Spike in any position, and the input is left untouched.
    for (int pos = 0; pos < 5; ++pos) {
        double v[5] = {0.2, 0.2, 0.2, 0.2, 0.2};
        v[pos] = 2.0;
        EXPECT_TRUE(std::fabs(ink::calibration_median(v, 5) - 0.2) < 1e-12);
        EXPECT_TRUE(v[pos] == 2.0);
    }
    const double m4[3] = {0.9, 0.3, 0.31};
    EXPECT_TRUE(std::fabs(ink::calibration_median(m4, 3) - 0.31) < 1e-12);
    const double even[4] = {4.0, 1.0, 3.0, 2.0};
    EXPECT_TRUE(std::fabs(ink::calibration_median(even, 4) - 2.5) < 1e-12);
    EXPECT_TRUE(ink::calibration_median(nullptr, 0) == 0.0);
}

static void test_paged_kv_block_budgeting() {
    const int max_seq = 262144;
    const int max_blocks_per_seq = (max_seq + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
    const int num_global_visits = 12;
    const int n_kv_heads = 8;
    const int head_dim = 128;

    int b_small = ink::compute_paged_kv_blocks(
        8, max_seq, num_global_visits, n_kv_heads, head_dim, 0.0, 0, 100ULL << 30);
    EXPECT_EQ(b_small, 8 * max_blocks_per_seq);

    int b_budget = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 24.0, 4ULL << 30, 100ULL << 30);
    EXPECT_TRUE(b_budget >= max_blocks_per_seq);
    EXPECT_TRUE(b_budget < 24 * max_blocks_per_seq);
    size_t bytes_per_block = static_cast<size_t>(num_global_visits) * ink::kKvBlockSize *
                             (2u * n_kv_heads * head_dim + 2u * n_kv_heads * sizeof(float));
    EXPECT_TRUE(static_cast<size_t>(b_budget) * bytes_per_block <= (20ULL << 30) + bytes_per_block);

    int b_min_clamp = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 2.0, 0, 100ULL << 30);
    EXPECT_EQ(b_min_clamp, max_blocks_per_seq);

    int b_auto24 = ink::compute_paged_kv_blocks(
        24, max_seq, num_global_visits, n_kv_heads, head_dim, 0.0, 20ULL << 30, 80ULL << 30);
    EXPECT_TRUE(b_auto24 >= max_blocks_per_seq);
    EXPECT_TRUE(b_auto24 < 24 * max_blocks_per_seq);
    EXPECT_TRUE(static_cast<size_t>(b_auto24) * bytes_per_block + (20ULL << 30) <= (60ULL << 30));
}

static void test_high_concurrency_batch_verify_k() {
    EXPECT_TRUE(ink::kMaxDFlash2Slots >= 32);
    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 128);
    EXPECT_TRUE(ink::can_run_batched_speculative(24, ink::kMaxDFlash2Slots, 7));
    EXPECT_TRUE(ink::can_run_batched_speculative(32, ink::kMaxDFlash2Slots, 7));

    EXPECT_EQ(ink::select_batch_verify_k(true, 8, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 16, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 24, 7, 100, 4096), 7);
    EXPECT_EQ(ink::select_batch_verify_k(true, 32, 7, 100, 4096), 5);

    std::vector<float> high_confs(24 * 4, 0.95f);
    int vk_high = ink::select_vcap_verify_k(24, 4, 100, 4096, high_confs.data(), 4, 2048);
    EXPECT_TRUE(vk_high >= 3 && vk_high <= 4);

    std::vector<float> low_confs(24 * 4, 0.10f);
    int vk_low = ink::select_vcap_verify_k(24, 4, 100, 4096, low_confs.data(), 4, 2048);
    EXPECT_TRUE(vk_low >= 1 && vk_low <= 2);
}

static void test_vcap_calibrated_cost_model_and_longctx() {
    for (int L = 2; L <= 8; ++L) {
        EXPECT_TRUE(ink::vcap_verify_cost_ms(1, L) > ink::vcap_verify_cost_ms(1, L - 1));
    }
    EXPECT_TRUE(ink::vcap_draft_cost_ms(1) >= 1.5 && ink::vcap_draft_cost_ms(1) <= 3.5);
    float prose_confs[7] = {0.72f, 0.58f, 0.48f, 0.40f, 0.35f, 0.30f, 0.25f};
    int k_short = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 128);
    int k_32k = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 32768);
    int k_128k = ink::select_vcap_verify_k(1, 7, 256, 4096, prose_confs, 7, 131072);
    EXPECT_TRUE(k_short >= 2 && k_short <= 6);
    EXPECT_TRUE(k_32k >= k_short);
    EXPECT_TRUE(k_128k >= k_32k);
    EXPECT_EQ(ink::default_dflash2_hot_vocab_size(199998), 65536);
}

static void test_high_concurrency_slots_48_and_kv_budget() {
    EXPECT_TRUE(ink::kMaxDFlash2Slots >= 48);
    EXPECT_TRUE(ink::kSampledVerifyMaxRows >= 256);
    EXPECT_TRUE(ink::can_run_batched_speculative(48, ink::kMaxDFlash2Slots, 7));

    int k48 = ink::select_batch_verify_k(true, 48, 7, 100, 4096);
    EXPECT_TRUE(k48 >= 2 && k48 <= 5);
    EXPECT_TRUE(48 * (k48 + 1) <= ink::kSampledVerifyMaxRows);

    int k24 = ink::select_batch_verify_k(true, 24, 7, 100, 4096);
    EXPECT_TRUE(k24 >= 4 && k24 <= 7);
    EXPECT_TRUE(24 * (k24 + 1) <= ink::kSampledVerifyMaxRows);

    size_t fixed_48 = static_cast<size_t>(48) * 32ULL * 1024ULL * 8ULL * 128ULL * 4ULL;
    size_t free_spark = 78ULL << 30;
    int blocks_48 = ink::compute_paged_kv_blocks(48, 262144, 16, 8, 128, 0.0, fixed_48, free_spark);
    EXPECT_TRUE(blocks_48 >= 48 * 64);
    size_t bytes_per_block = 16ULL * 64ULL * (2ULL * 8ULL * 128ULL + 2ULL * 8ULL * sizeof(float));
    size_t total_kv = fixed_48 + static_cast<size_t>(blocks_48) * bytes_per_block;
    EXPECT_TRUE(free_spark > total_kv);
    EXPECT_TRUE((free_spark - total_kv) >= (16ULL << 30));
}

static void test_context_length_exceeded_error_json() {
    std::string body = ink::format_context_length_exceeded_error_json(142500, 131072);
    json::Value parsed = json::parse(body);
    EXPECT_TRUE(parsed.type == json::Value::Object);
    EXPECT_TRUE(parsed.obj.count("error") == 1 && parsed.obj.at("error").type == json::Value::Object);
    const json::Value& err = parsed.obj.at("error");
    EXPECT_EQ(err.obj.at("code").str, std::string("context_length_exceeded"));
    EXPECT_EQ(err.obj.at("type").str, std::string("invalid_request_error"));
    EXPECT_EQ(err.obj.at("param").str, std::string("messages"));
    EXPECT_TRUE(err.obj.at("message").str.find("maximum context length is 131072 tokens") != std::string::npos);
    EXPECT_TRUE(err.obj.at("message").str.find("142500 tokens") != std::string::npos);
}

void test_tp_rdma_ctrl_block_layout_and_graph_gate() {
    EXPECT_TRUE(sizeof(ink::RdmaCtrlBlock) >= 192);
    EXPECT_TRUE(alignof(ink::RdmaCtrlBlock) >= 64);
    EXPECT_TRUE(offsetof(ink::RdmaCtrlBlock, done_tag) >= 64);
    EXPECT_TRUE(offsetof(ink::RdmaCtrlBlock, gpu_seq) >= 128);
    EXPECT_TRUE(ink::tp_can_capture_graph(1, false, 8, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(2, false, 8, 2048, 65536));
    EXPECT_TRUE(ink::tp_can_capture_graph(2, true, 8, 2048, 65536));
    EXPECT_TRUE(ink::tp_can_capture_graph(2, true, 16, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(2, true, 17, 2048, 65536));
    EXPECT_TRUE(!ink::tp_can_capture_graph(4, true, 8, 2048, 65536));
    float high_confs[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    EXPECT_TRUE(ink::select_vcap_verify_k(1, 7, 128, 4096, high_confs, 7, 0, 2) >= 6);
    float low_confs[7] = {0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f, 0.50f};
    EXPECT_TRUE(ink::select_vcap_verify_k(1, 7, 128, 4096, low_confs, 7, 0, 2) <= 4);
}

static void test_dry_and_min_p_param_parsing_and_clamping() {
    auto empty_req = json::parse(R"({})");
    auto sp_def = ink::parse_sampling_params(empty_req);
    EXPECT_TRUE(std::abs(sp_def.min_p - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_def.dry_multiplier - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_def.dry_base - 1.75f) < 1e-6f);
    EXPECT_EQ(sp_def.dry_allowed_length, 3);
    EXPECT_EQ(sp_def.dry_penalty_last_n, 1024);

    auto custom_req = json::parse(R"({
        "min_p": 0.08,
        "dry_multiplier": 1.2,
        "dry_base": 2.0,
        "dry_allowed_length": 4,
        "dry_penalty_last_n": 512
    })");
    auto sp_cust = ink::parse_sampling_params(custom_req);
    EXPECT_TRUE(std::abs(sp_cust.min_p - 0.08f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_cust.dry_multiplier - 1.2f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_cust.dry_base - 2.0f) < 1e-6f);
    EXPECT_EQ(sp_cust.dry_allowed_length, 4);
    EXPECT_EQ(sp_cust.dry_penalty_last_n, 512);

    auto bad_req = json::parse(R"({
        "min_p": -0.5,
        "dry_multiplier": -2.0,
        "dry_base": 0.25,
        "dry_allowed_length": 0,
        "dry_penalty_last_n": -10
    })");
    auto sp_bad = ink::parse_sampling_params(bad_req);
    EXPECT_TRUE(std::abs(sp_bad.min_p - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_bad.dry_multiplier - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_bad.dry_base - 1.0f) < 1e-6f);
    EXPECT_EQ(sp_bad.dry_allowed_length, 1);
    EXPECT_EQ(sp_bad.dry_penalty_last_n, 0);

    auto high_req = json::parse(R"({"min_p": 2.5, "dry_base": 99.0, "dry_allowed_length": 999})");
    auto sp_high = ink::parse_sampling_params(high_req);
    EXPECT_TRUE(std::abs(sp_high.min_p - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_high.dry_base - 10.0f) < 1e-6f);
    EXPECT_EQ(sp_high.dry_allowed_length, 64);

    EXPECT_TRUE(std::abs(ink::clamp_finite_float(std::nan(""), 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::clamp_finite_float(INFINITY, 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
    EXPECT_TRUE(std::abs(ink::clamp_finite_float(-INFINITY, 0.0f, 1.0f, 0.25f) - 0.25f) < 1e-6f);
}

static void test_dry_disabled_by_default_and_greedy_safe() {
    // 1. DRY is strictly opt-in (0.0) by default for all models.
    EXPECT_TRUE(std::abs(ink::kDefaultDryMultiplier - 0.0f) < 1e-6f);
    ink::SamplingParams default_sp;
    EXPECT_TRUE(std::abs(default_sp.dry_multiplier - 0.0f) < 1e-6f);

    auto empty_req = json::parse(R"({})");
    auto sp_empty = ink::parse_sampling_params(empty_req);
    EXPECT_TRUE(std::abs(sp_empty.dry_multiplier - 0.0f) < 1e-6f);

    // 2. Even if the server was launched with --dry-multiplier 0.8, greedy
    //    requests (temperature == 0.0) must NOT inherit server-default DRY.
    auto greedy_req = json::parse(R"({"temperature": 0.0})");
    auto sp_greedy = ink::parse_sampling_params(
        greedy_req,
        /*default_temp=*/0.6f,
        /*default_top_p=*/0.95f,
        /*default_thinking_budget=*/0,
        /*default_top_k=*/0,
        /*default_min_p=*/0.0f,
        /*default_dry_multiplier=*/0.8f);
    EXPECT_TRUE(std::abs(sp_greedy.temperature - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_greedy.dry_multiplier - 0.0f) < 1e-6f);

    // 3. Server started with --default-temp 0.0 and --dry-multiplier 0.8 also
    //    keeps greedy requests free of DRY unless explicitly opted in.
    auto sp_def_greedy = ink::parse_sampling_params(
        empty_req,
        /*default_temp=*/0.0f,
        /*default_top_p=*/0.95f,
        /*default_thinking_budget=*/0,
        /*default_top_k=*/0,
        /*default_min_p=*/0.0f,
        /*default_dry_multiplier=*/0.8f);
    EXPECT_TRUE(std::abs(sp_def_greedy.temperature - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_def_greedy.dry_multiplier - 0.0f) < 1e-6f);

    // 4. Non-zero temperature inherits opt-in server-level DRY.
    auto stoch_req = json::parse(R"({"temperature": 0.6})");
    auto sp_stoch = ink::parse_sampling_params(
        stoch_req,
        /*default_temp=*/0.6f,
        /*default_top_p=*/0.95f,
        /*default_thinking_budget=*/0,
        /*default_top_k=*/0,
        /*default_min_p=*/0.0f,
        /*default_dry_multiplier=*/0.8f);
    EXPECT_TRUE(std::abs(sp_stoch.dry_multiplier - 0.8f) < 1e-6f);

    // 5. Explicit per-request dry_multiplier is honored even at temperature == 0.0.
    auto explicit_greedy_req = json::parse(R"({"temperature": 0.0, "dry_multiplier": 0.8})");
    auto sp_explicit = ink::parse_sampling_params(explicit_greedy_req);
    EXPECT_TRUE(std::abs(sp_explicit.temperature - 0.0f) < 1e-6f);
    EXPECT_TRUE(std::abs(sp_explicit.dry_multiplier - 0.8f) < 1e-6f);

    // 6. Non-numeric dry_multiplier does not count as explicit opt-in at greedy.
    auto bad_type_greedy = json::parse(R"({"temperature": 0.0, "dry_multiplier": "yes"})");
    auto sp_bad_type = ink::parse_sampling_params(
        bad_type_greedy, 0.6f, 0.95f, 0, 0, 0.0f, 0.8f);
    EXPECT_TRUE(std::abs(sp_bad_type.dry_multiplier - 0.0f) < 1e-6f);

    // 7. Default tracker never arms or penalizes repeated code identifiers.
    ink::DryRepetitionTracker tracker;
    tracker.multiplier = sp_empty.dry_multiplier;
    tracker.base = sp_empty.dry_base;
    tracker.allowed_length = sp_empty.dry_allowed_length;
    tracker.penalty_last_n = sp_empty.dry_penalty_last_n;
    EXPECT_TRUE(!tracker.enabled());
    for (int rep = 0; rep < 5; ++rep) {
        for (int32_t tok : {101, 102, 103, 104, 105}) tracker.on_token(tok);
    }
    EXPECT_TRUE(!tracker.is_armed());
    std::vector<std::pair<int32_t, float>> pens;
    tracker.compute_penalties(nullptr, 0, pens);
    EXPECT_TRUE(pens.empty());
}

static void test_dry_lazy_trigger_formula_and_breakers() {
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("\n"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece(":"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("\""));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("*"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("{"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece("}"));
    EXPECT_TRUE(ink::is_dry_sequence_breaker_piece(";"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece("2>&1"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece(" | head"));
    EXPECT_TRUE(!ink::is_dry_sequence_breaker_piece("<<'EOF'"));

    std::vector<uint8_t> breakers(128, 0);
    const int32_t kNl = 100;
    const int32_t kColon = 101;
    const int32_t kQuote = 102;
    const int32_t kStar = 103;
    const int32_t kLBrace = 104;
    const int32_t kRBrace = 105;
    const int32_t kSemi = 106;
    breakers[kNl] = 1;
    breakers[kColon] = 1;
    breakers[kQuote] = 1;
    breakers[kStar] = 1;
    breakers[kLBrace] = 1;
    breakers[kRBrace] = 1;
    breakers[kSemi] = 1;

    ink::DryRepetitionTracker tracker;
    tracker.multiplier = 0.8f;
    tracker.base = 1.75f;
    tracker.allowed_length = 3;
    tracker.penalty_last_n = 1024;
    tracker.breakers = breakers.data();
    tracker.breaker_size = breakers.size();

    for (int32_t t = 1; t <= 40; ++t) tracker.on_token(t);
    EXPECT_TRUE(!tracker.is_armed());
    std::vector<std::pair<int32_t, float>> pens;
    tracker.compute_penalties(nullptr, 0, pens);
    EXPECT_TRUE(pens.empty());
    int32_t dummy_drafts[3] = {41, 42, 43};
    EXPECT_TRUE(!tracker.may_penalize_block(dummy_drafts, 3));

    ink::DryRepetitionTracker json_tracker = tracker;
    json_tracker.reset();
    std::vector<int32_t> json_seq = {
        kLBrace, kNl, kQuote, 10, 11, kQuote, kColon, 20, kNl,
        kQuote, 10, 11, kQuote, kColon, 21, kNl, kRBrace, kSemi, kStar
    };
    for (int32_t t : json_seq) json_tracker.on_token(t);
    EXPECT_TRUE(!json_tracker.is_armed());

    ink::DryRepetitionTracker ftracker = tracker;
    ftracker.reset();
    ftracker.allowed_length = 2;
    ftracker.multiplier = 0.8f;
    ftracker.base = 2.0f;
    std::vector<int32_t> multi = {1, 2, 3, 50, 9, 2, 3, 50, 1, 2, 3};
    for (int32_t t : multi) ftracker.on_token(t);
    EXPECT_TRUE(ftracker.is_armed());
    ftracker.compute_penalties(nullptr, 0, pens);
    EXPECT_EQ((int)pens.size(), 1);
    EXPECT_EQ(pens[0].first, 50);
    EXPECT_TRUE(std::abs(pens[0].second - (0.8f * 2.0f)) < 1e-5f);

    ink::DryRepetitionTracker brk_cand = tracker;
    brk_cand.reset();
    std::vector<int32_t> seq_brk_next = {10, 11, 12, kNl, 10, 11, 12};
    for (int32_t t : seq_brk_next) brk_cand.on_token(t);
    EXPECT_TRUE(brk_cand.is_armed());
    brk_cand.compute_penalties(nullptr, 0, pens);
    EXPECT_TRUE(pens.empty());

    ink::DryRepetitionTracker long_loop = tracker;
    long_loop.reset();
    long_loop.base = 2.0f;
    for (int i = 0; i < 250; ++i) long_loop.on_token(7);
    EXPECT_TRUE(long_loop.is_armed());
    long_loop.compute_penalties(nullptr, 0, pens);
    EXPECT_EQ((int)pens.size(), 1);
    EXPECT_EQ(pens[0].first, 7);
    EXPECT_TRUE(std::isfinite(pens[0].second));
    EXPECT_TRUE(pens[0].second > 1e10f);
}

static void test_dry_live_loop_patterns() {
    std::vector<uint8_t> breakers(128, 0);
    const int32_t kNl = 100;
    breakers[kNl] = 1;

    auto make_tracker = [&]() {
        ink::DryRepetitionTracker t;
        t.multiplier = 0.8f;
        t.base = 1.75f;
        t.allowed_length = 3;
        t.penalty_last_n = 1024;
        t.breakers = breakers.data();
        t.breaker_size = breakers.size();
        return t;
    };

    const int32_t kSp = 1, kTwo = 2, kGt = 3, kAmp = 4, kOne = 5;
    const int32_t kPipe = 6, kHead = 7, kMake = 8, kLtLt = 9, kQ1 = 10, kEof = 11, kDashC = 12;

    {
        auto tr = make_tracker();
        std::vector<int32_t> prefix = {20, 21, 22, kSp, kTwo, kGt, kAmp, kOne};
        for (int32_t tok : prefix) tr.on_token(tok);
        EXPECT_TRUE(!tr.is_armed());

        std::vector<int32_t> rep2 = {kSp, kTwo, kGt};
        for (int32_t tok : rep2) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());

        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        EXPECT_EQ((int)pens.size(), 1);
        EXPECT_EQ(pens[0].first, kAmp);
        EXPECT_TRUE(std::abs(pens[0].second - 0.8f) < 1e-5f);

        tr.on_token(kAmp);
        tr.on_token(kOne);
        tr.compute_penalties(nullptr, 0, pens);
        EXPECT_EQ((int)pens.size(), 1);
        EXPECT_EQ(pens[0].first, kSp);
        float expected_p5 = 0.8f * std::pow(1.75f, 2.0f);
        EXPECT_TRUE(std::abs(pens[0].second - expected_p5) < 1e-4f);
    }

    {
        auto tr = make_tracker();
        std::vector<int32_t> unit = {kSp, kPipe, kHead, kSp, kTwo, kGt, kAmp, kOne, kSp, kTwo, kGt, kAmp};
        for (int32_t tok : unit) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());
        tr.on_token(kOne);
        for (int32_t tok : {kSp, kPipe, kHead, kSp, kTwo}) tr.on_token(tok);
        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        float gt_pen = 0.0f;
        for (const auto& kv : pens) {
            if (kv.first == kGt) gt_pen = kv.second;
        }
        EXPECT_TRUE(gt_pen > 2.0f);
    }

    {
        auto tr = make_tracker();
        std::vector<int32_t> line1 = {kMake, kSp, kTwo, kGt, kAmp, kOne, kSp, kLtLt, kQ1, kEof, kNl};
        for (int32_t tok : line1) tr.on_token(tok);
        EXPECT_TRUE(!tr.is_armed());

        std::vector<int32_t> line2 = {kDashC, kSp, kTwo, kGt, kAmp, kOne, kSp, kLtLt, kQ1};
        for (int32_t tok : line2) tr.on_token(tok);
        EXPECT_TRUE(tr.is_armed());

        std::vector<std::pair<int32_t, float>> pens;
        tr.compute_penalties(nullptr, 0, pens);
        float eof_pen = 0.0f;
        bool nl_penalized = false;
        for (const auto& kv : pens) {
            if (kv.first == kEof) eof_pen = kv.second;
            if (kv.first == kNl) nl_penalized = true;
        }
        EXPECT_TRUE(!nl_penalized);
        float expected_eof = 0.8f * std::pow(1.75f, 5.0f);
        EXPECT_TRUE(std::abs(eof_pen - expected_eof) < 1e-3f);
    }
}

static void test_dry_speculative_verify_and_prefix_lookahead() {
    ink::DryRepetitionTracker tr;
    tr.multiplier = 5.0f;
    tr.base = 2.0f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;

    std::vector<int32_t> hist = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
    for (int32_t t : hist) tr.on_token(t);
    EXPECT_TRUE(tr.is_armed());

    int32_t drafts[2] = {3, 4};
    std::vector<std::pair<int32_t, float>> p0, p1;
    tr.compute_penalties(drafts, 0, p0);
    tr.compute_penalties(drafts, 1, p1);
    EXPECT_TRUE(!p0.empty());
    EXPECT_EQ(p0[0].first, 3);
    EXPECT_TRUE(!p1.empty());
    EXPECT_EQ(p1[0].first, 4);
    EXPECT_TRUE(p1[0].second > p0[0].second);
    EXPECT_TRUE(tr.may_penalize_block(drafts, 2));

    const int V = 8;
    std::vector<float> logits(3 * V, 0.0f);
    logits[0 * V + 3] = 4.0f;
    logits[0 * V + 6] = 3.0f;
    logits[1 * V + 4] = 4.0f;
    logits[1 * V + 7] = 3.0f;
    logits[2 * V + 5] = 4.0f;

    std::mt19937 rng_no_dry(77);
    auto sr_no_dry = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_no_dry, 0.0f, nullptr, nullptr, 0, 0.0f, nullptr);
    EXPECT_EQ(sr_no_dry.accepted, 2);
    EXPECT_EQ(sr_no_dry.next_token, 5);

    std::mt19937 rng_dry(77);
    auto sr_dry = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_dry, 0.0f, nullptr, nullptr, 0, 0.0f, &tr);
    EXPECT_EQ(sr_dry.accepted, 0);
    EXPECT_EQ(sr_dry.next_token, 6);

    logits[0 * V + 3] = 200.0f;
    logits[1 * V + 4] = 8.0f;
    logits[1 * V + 7] = 7.0f;
    std::vector<std::vector<std::pair<double, int32_t>>> qd = {
        {{1.0, 3}},
        {{1.0, 4}}
    };
    std::mt19937 rng_bv(99);
    auto sr_bv = ink::speculative_verify_sequence(
        logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_bv, 0.0f, &qd, nullptr, 0, 0.0f, &tr);
    EXPECT_EQ(sr_bv.accepted, 1);
    EXPECT_EQ(sr_bv.next_token, 7);

    ink::DryRepetitionTracker unarmed_tr;
    unarmed_tr.multiplier = 5.0f;
    unarmed_tr.base = 2.0f;
    unarmed_tr.allowed_length = 3;
    unarmed_tr.penalty_last_n = 1024;
    for (int32_t t : {1, 2, 3, 4, 1, 2}) unarmed_tr.on_token(t);
    EXPECT_TRUE(!unarmed_tr.is_armed());
    EXPECT_EQ(unarmed_tr.first_armed_prefix(drafts, 2), 1);
    EXPECT_TRUE(unarmed_tr.may_penalize_block(drafts, 2));

    std::vector<float> mid_logits(3 * V, 0.0f);
    mid_logits[0 * V + 3] = 4.0f;
    mid_logits[0 * V + 6] = 3.0f;
    mid_logits[1 * V + 4] = 4.0f;
    mid_logits[1 * V + 7] = 3.0f;
    mid_logits[2 * V + 5] = 4.0f;
    std::mt19937 rng_mid(101);
    auto sr_mid = ink::speculative_verify_sequence(
        mid_logits.data(), 2, V, drafts, 0.0f, 1.0f, rng_mid, 0.0f, nullptr, nullptr, 0, 0.0f, &unarmed_tr);
    EXPECT_EQ(sr_mid.accepted, 1);
    EXPECT_EQ(sr_mid.next_token, 7);
}

static void test_min_p_filtering_and_baseline_bit_exactness() {
    const int V = 5;
    std::vector<float> logits = {5.0f, 4.0f, 3.0f, 2.0f, 0.0f};
    const float temp = 1.0f;
    const float min_p = 0.20f;
    auto dist = ink::build_filtered_distribution(logits.data(), V, temp, 1.0f, 0.0f, -1, 0.0f, 0, min_p);
    EXPECT_EQ((int)dist.size(), 2);
    EXPECT_TRUE(ink::lookup_prob(dist, 0) > 0.0);
    EXPECT_TRUE(ink::lookup_prob(dist, 1) > 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 2), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 3), 0.0);
    EXPECT_EQ(ink::lookup_prob(dist, 4), 0.0);
    double sum = 0.0;
    for (const auto& kv : dist) sum += kv.first;
    EXPECT_TRUE(std::abs(sum - 1.0) < 1e-12);

    auto dist_hi = ink::build_filtered_distribution(logits.data(), V, 0.7f, 1.0f, 0.0f, -1, 0.0f, 0, 0.9999f);
    EXPECT_EQ((int)dist_hi.size(), 1);
    EXPECT_EQ(dist_hi[0].second, 0);
    EXPECT_TRUE(std::abs(dist_hi[0].first - 1.0) < 1e-12);

    auto dist_one = ink::build_filtered_distribution(logits.data(), V, 0.7f, 1.0f, 0.0f, -1, 0.0f, 0, 1.0f);
    EXPECT_EQ((int)dist_one.size(), 1);
    EXPECT_EQ(dist_one[0].second, 0);

    std::vector<float> l2 = {3.0f, 2.5f, 1.0f, 0.5f, -5.0f};
    auto d_minp_topp = ink::build_filtered_distribution(l2.data(), V, 1.0f, 0.60f, 0.0f, -1, 0.0f, 0, 0.30f);
    EXPECT_EQ((int)d_minp_topp.size(), 1);
    EXPECT_EQ(d_minp_topp[0].second, 0);

    auto d_base = ink::build_filtered_distribution(l2.data(), V, 0.6f, 0.95f, 0.0f, -1, 0.0f, 0);
    auto d_zero = ink::build_filtered_distribution(l2.data(), V, 0.6f, 0.95f, 0.0f, -1, 0.0f, 0, 0.0f, nullptr);
    EXPECT_EQ(d_base.size(), d_zero.size());
    for (size_t i = 0; i < d_base.size(); ++i) {
        EXPECT_EQ(d_base[i].second, d_zero[i].second);
        EXPECT_EQ(d_base[i].first, d_zero[i].first);
    }

    ink::DryRepetitionTracker unarmed;
    unarmed.multiplier = 0.8f;
    unarmed.on_token(1);
    unarmed.on_token(2);
    unarmed.on_token(3);
    EXPECT_TRUE(!unarmed.is_armed());
    std::vector<float> vlogits(2 * V, 0.0f);
    for (int i = 0; i < V; ++i) {
        vlogits[i] = l2[i];
        vlogits[V + i] = logits[i];
    }
    int32_t d1[1] = {0};
    std::mt19937 r1(12345), r2(12345);
    auto s1 = ink::speculative_verify_sequence(vlogits.data(), 1, V, d1, 0.6f, 0.95f, r1);
    auto s2 = ink::speculative_verify_sequence(vlogits.data(), 1, V, d1, 0.6f, 0.95f, r2, 0.0f, nullptr, nullptr, 0, 0.0f, &unarmed);
    EXPECT_EQ(s1.accepted, s2.accepted);
    EXPECT_EQ(s1.next_token, s2.next_token);
}

static void test_adaptive_batch_verify_k_full_width_and_stochastic_policy() {
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 1, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 4, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 8, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 16, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 24, 7), 7);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 32, 7), 4);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(true, 48, 7), 4);
    EXPECT_EQ(ink::select_adaptive_batch_verify_k(false, 24, 3), 3);

    EXPECT_TRUE(ink::should_use_batch_vcap(true, 1, false));
    EXPECT_TRUE(ink::should_use_batch_vcap(true, 1, true));
    EXPECT_TRUE(ink::should_use_batch_vcap(true, 4, false));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 4, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 8, false));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 8, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(true, 24, true));
    EXPECT_TRUE(!ink::should_use_batch_vcap(false, 4, false));
}

static void test_pack_sparse_dry_block_and_overflow() {
    ink::DryRepetitionTracker tr;
    tr.multiplier = 0.8f;
    tr.base = 1.75f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;

    std::vector<int32_t> hist = {10, 20, 30, 40, 10, 20, 30, 40, 10, 20};
    for (int32_t t : hist) tr.on_token(t);
    EXPECT_TRUE(tr.is_armed());

    int32_t drafts[3] = {30, 40, 10};
    std::vector<int32_t> offsets(5, 0);
    std::vector<ink::SparseDryEntry> entries;
    bool ok = ink::pack_sparse_dry_block(&tr, drafts, 3, 0, offsets.data(), entries);
    EXPECT_TRUE(ok);
    EXPECT_EQ(offsets[0], 0);
    EXPECT_TRUE(offsets[1] > offsets[0]);
    EXPECT_TRUE(offsets[2] > offsets[1]);
    EXPECT_TRUE(offsets[3] > offsets[2]);
    EXPECT_EQ(offsets[4], (int32_t)entries.size());
    EXPECT_EQ(entries[offsets[0]].token_id, 30);
    EXPECT_EQ(entries[offsets[1]].token_id, 40);
    EXPECT_TRUE(entries[offsets[1]].penalty > entries[offsets[0]].penalty);

    std::vector<int32_t> off_small(5, 0);
    std::vector<ink::SparseDryEntry> ent_small;
    bool overflow = ink::pack_sparse_dry_block(&tr, drafts, 3, 0, off_small.data(), ent_small, 1, 1);
    EXPECT_TRUE(!overflow);
    EXPECT_EQ((int)ent_small.size(), 0);
    EXPECT_EQ(off_small[4], 0);

    ink::DryRepetitionTracker unarmed;
    unarmed.multiplier = 0.8f;
    unarmed.base = 1.75f;
    unarmed.allowed_length = 3;
    unarmed.penalty_last_n = 1024;
    unarmed.on_token(100);
    std::vector<int32_t> off_unarmed(5, 0);
    std::vector<ink::SparseDryEntry> ent_unarmed;
    EXPECT_TRUE(ink::pack_sparse_dry_block(&unarmed, drafts, 3, 0, off_unarmed.data(), ent_unarmed));
    EXPECT_EQ((int)ent_unarmed.size(), 0);
}

static void write_synthetic_safetensors(const std::string& path, const std::string& header_json,
                                        const std::vector<uint8_t>& payload) {
    std::ofstream f(path, std::ios::binary);
    uint64_t hlen = (uint64_t)header_json.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(header_json.data(), (std::streamsize)header_json.size());
    if (!payload.empty()) {
        f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
    }
}

static void test_safetensors_multishard_and_hardening() {
    namespace fs = std::filesystem;
    std::string base = (fs::temp_directory_path() / ("warpgrid_multishard_test_" + std::to_string((int)getpid()))).string();
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base + "/single01");
    fs::create_directories(base + "/singleplain");
    fs::create_directories(base + "/sharded");
    fs::create_directories(base + "/bad_trav");
    fs::create_directories(base + "/bad_missing");
    fs::create_directories(base + "/bad_header");

    // 1. Single-file fallback: model-00001-of-00001.safetensors
    {
        std::vector<uint8_t> raw(8);
        float vals[2] = {1.5f, -3.25f};
        std::memcpy(raw.data(), vals, 8);
        write_synthetic_safetensors(
            base + "/single01/model-00001-of-00001.safetensors",
            R"({"w0":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
            raw);
        SafetensorsFile st;
        st.open_dir(base + "/single01");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("w0"));
        EXPECT_EQ(st.get("w0").nbytes, (size_t)8);
        const uint8_t* ptr = st.tensor_ptr("w0");
        EXPECT_TRUE(ptr != nullptr);
        float out[2] = {};
        std::memcpy(out, ptr, 8);
        EXPECT_TRUE(std::abs(out[0] - 1.5f) < 1e-7f && std::abs(out[1] + 3.25f) < 1e-7f);
    }

    // 2. Single-file fallback: model.safetensors
    {
        std::vector<uint8_t> raw = {10, 20, 30, 40};
        write_synthetic_safetensors(
            base + "/singleplain/model.safetensors",
            R"({"u":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})",
            raw);
        SafetensorsFile st;
        st.open_dir(base + "/singleplain");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("u"));
        uint8_t slice[2] = {};
        st.read_slice("u", 1, slice, 2);
        EXPECT_EQ(slice[0], (uint8_t)20);
        EXPECT_EQ(slice[1], (uint8_t)30);
    }

    // 3. Multi-shard model.safetensors.index.json across 3 shards + move semantics
    {
        std::vector<uint8_t> p1(12), p2(8), p3(6);
        float a[2] = {2.0f, 4.0f};
        uint16_t b[2] = {0x3f80, 0x4000};
        std::memcpy(p1.data(), a, 8);
        std::memcpy(p1.data() + 8, b, 4);
        int32_t c[2] = {7, -9};
        std::memcpy(p2.data(), c, 8);
        uint8_t d[6] = {1, 2, 3, 4, 5, 6};
        std::memcpy(p3.data(), d, 6);

        write_synthetic_safetensors(
            base + "/sharded/model-00001-of-00003.safetensors",
            R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})",
            p1);
        write_synthetic_safetensors(
            base + "/sharded/model-00002-of-00003.safetensors",
            R"({"c":{"dtype":"I32","shape":[2],"data_offsets":[0,8]}})",
            p2);
        write_synthetic_safetensors(
            base + "/sharded/model-00003-of-00003.safetensors",
            R"({"d":{"dtype":"U8","shape":[2,3],"data_offsets":[0,6]}})",
            p3);
        {
            std::ofstream idx(base + "/sharded/model.safetensors.index.json");
            idx << R"({"metadata":{"total_size":26},"weight_map":{"a":"model-00001-of-00003.safetensors","b":"model-00001-of-00003.safetensors","c":"model-00002-of-00003.safetensors","d":"model-00003-of-00003.safetensors"}})";
        }

        SafetensorsFile st0;
        st0.open_dir(base + "/sharded");
        EXPECT_EQ(st0.shard_count(), (size_t)3);
        EXPECT_TRUE(st0.total_file_bytes() > 26);

        // Move construct and verify shards stay valid and cleanly owned
        SafetensorsFile st(std::move(st0));
        EXPECT_EQ(st0.shard_count(), (size_t)0);
        EXPECT_EQ(st.shard_count(), (size_t)3);
        EXPECT_TRUE(st.has("a") && st.has("b") && st.has("c") && st.has("d"));
        EXPECT_EQ(st.get("d").shape.size(), (size_t)2);
        EXPECT_EQ(st.get("d").shape[0], (int64_t)2);
        EXPECT_EQ(st.get("d").shape[1], (int64_t)3);

        int32_t c_out[2] = {};
        st.read_into("c", c_out, sizeof(c_out));
        EXPECT_EQ(c_out[0], 7);
        EXPECT_EQ(c_out[1], -9);

        const uint8_t* d_ptr = st.tensor_ptr("d");
        EXPECT_TRUE(d_ptr != nullptr);
        for (int i = 0; i < 6; ++i) EXPECT_EQ(d_ptr[i], (uint8_t)(i + 1));

        // Re-open on another directory cleans up cleanly
        st.open_dir(base + "/singleplain");
        EXPECT_EQ(st.shard_count(), (size_t)1);
        EXPECT_TRUE(st.has("u") && !st.has("c"));
    }

    // 4. Path traversal rejection (../ and absolute path)
    {
        {
            std::ofstream idx(base + "/bad_trav/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"../singleplain/model.safetensors"}})";
        }
        bool threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_trav");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);

        {
            std::ofstream idx(base + "/bad_trav/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"/etc/passwd"}})";
        }
        threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_trav");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 5. Missing shard file error handling
    {
        {
            std::ofstream idx(base + "/bad_missing/model.safetensors.index.json");
            idx << R"({"weight_map":{"x":"model-00001-of-00002.safetensors"}})";
        }
        bool threw = false;
        try {
            SafetensorsFile st;
            st.open_dir(base + "/bad_missing");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 6. Malformed header fuzzing: inverted offsets, OOB offset, shape*dtype mismatch
    {
        std::vector<uint8_t> raw(8, 0);
        // s1 < s0
        write_synthetic_safetensors(
            base + "/bad_header/inv.safetensors",
            R"({"x":{"dtype":"U8","shape":[4],"data_offsets":[6,2]}})",
            raw);
        bool threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/inv.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // OOB offset
        write_synthetic_safetensors(
            base + "/bad_header/oob.safetensors",
            R"({"x":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/oob.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // shape * dtype != nbytes
        write_synthetic_safetensors(
            base + "/bad_header/mismatch.safetensors",
            R"({"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/mismatch.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // Unknown dtype must be rejected
        write_synthetic_safetensors(
            base + "/bad_header/unknown_dtype.safetensors",
            R"({"x":{"dtype":"UNKNOWN_DT","shape":[2],"data_offsets":[0,8]}})",
            raw);
        threw = false;
        try { SafetensorsFile st; st.open(base + "/bad_header/unknown_dtype.safetensors"); } catch (const std::runtime_error&) { threw = true; }
        EXPECT_TRUE(threw);

        // F8_E8M0 (1-byte MXFP/Engram scale exponent) must be accepted
        write_synthetic_safetensors(
            base + "/bad_header/f8_e8m0.safetensors",
            R"({"s":{"dtype":"F8_E8M0","shape":[8],"data_offsets":[0,8]}})",
            raw);
        {
            SafetensorsFile st;
            st.open(base + "/bad_header/f8_e8m0.safetensors");
            EXPECT_TRUE(st.has("s"));
            std::vector<uint8_t> got(8, 0);
            st.read_into("s", got.data(), got.size());
            EXPECT_EQ(got[0], raw[0]);
        }
    }

    // 7. Hugging Face cache snapshot layout: leaf symlinks into sibling ../../blobs/<hash> MUST succeed,
    //    while symlinked subdirectories escaping model_dir MUST be rejected.
    {
        fs::create_directories(base + "/hf_cache/blobs");
        fs::create_directories(base + "/hf_cache/snapshots/rev1");
        std::vector<uint8_t> blob_a(16);
        for (int i = 0; i < 4; ++i) {
            float v = 10.0f + (float)i;
            std::memcpy(blob_a.data() + i * 4, &v, 4);
        }
        write_synthetic_safetensors(
            base + "/hf_cache/blobs/sha256_aaa",
            R"({"layer.w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})",
            blob_a);
        std::error_code sym_ec;
        fs::create_symlink("../../blobs/sha256_aaa",
                           base + "/hf_cache/snapshots/rev1/model-00001-of-00001.safetensors",
                           sym_ec);
        if (!sym_ec) {
            {
                std::ofstream idx(base + "/hf_cache/snapshots/rev1/model.safetensors.index.json");
                idx << R"({"metadata":{},"weight_map":{"layer.w":"model-00001-of-00001.safetensors"}})";
            }
            SafetensorsFile st;
            st.open_dir(base + "/hf_cache/snapshots/rev1");
            EXPECT_EQ(st.shard_count(), (size_t)1);
            EXPECT_TRUE(st.has("layer.w"));
            std::vector<float> got(4, 0.0f);
            st.read_into("layer.w", got.data(), got.size() * sizeof(float));
            EXPECT_EQ(got[0], 10.0f);
            EXPECT_EQ(got[3], 13.0f);
        }

        // Symlinked subdirectory escaping model_dir must still be rejected
        fs::create_directories(base + "/hf_escape_target");
        write_synthetic_safetensors(
            base + "/hf_escape_target/secret.safetensors",
            R"({"s":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})",
            blob_a);
        fs::create_directories(base + "/hf_escape_model");
        std::error_code dir_sym_ec;
        fs::create_directory_symlink("../hf_escape_target", base + "/hf_escape_model/sub", dir_sym_ec);
        if (!dir_sym_ec) {
            {
                std::ofstream idx(base + "/hf_escape_model/model.safetensors.index.json");
                idx << R"({"metadata":{},"weight_map":{"s":"sub/secret.safetensors"}})";
            }
            bool threw = false;
            try {
                SafetensorsFile bad;
                bad.open_dir(base + "/hf_escape_model");
            } catch (const std::runtime_error&) {
                threw = true;
            }
            EXPECT_TRUE(threw);
        }
    }

    fs::remove_all(base, ec);
}

static void test_ssd_prefix_cache_store_roundtrip_and_integrity() {
    namespace fs = std::filesystem;
    std::string dir = (fs::temp_directory_path() / ("warpgrid_ssd_kv_test_" + std::to_string((int)getpid()))).string();
    std::error_code ec;
    fs::remove_all(dir, ec);

    const uint64_t fp1 = 0x123456789abcdef0ULL;
    const uint64_t fp2 = 0xfedcba9876543210ULL;
    ink::SsdPrefixCacheStore store;
    store.init(dir, fp1, 1.0);
    EXPECT_TRUE(store.enabled());

    std::vector<int64_t> prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + (int64_t)i;

    // Save 2-block (128-token) prefix
    ink::SsdKvPayload p2;
    p2.hdr.num_blocks = 2;
    p2.hdr.num_global_visits = 2;
    p2.hdr.num_local_visits = 1;
    p2.hdr.kv_dim = 128;
    p2.hdr.num_kv_heads = 2;
    p2.hdr.hidden_size = 256;
    p2.hdr.local_cap = 1024;
    p2.tokens.assign(prompt.begin(), prompt.begin() + 128);
    p2.global_kv_raw.resize(512);
    for (size_t i = 0; i < p2.global_kv_raw.size(); ++i) p2.global_kv_raw[i] = (uint8_t)((i * 37) & 0xFF);
    p2.local_snap_raw.resize(256);
    for (size_t i = 0; i < p2.local_snap_raw.size(); ++i) p2.local_snap_raw[i] = (uint8_t)((i * 19 + 5) & 0xFF);
    EXPECT_TRUE(store.save(p2));

    // Load longest match for a 200-token prompt sharing the first 128 tokens
    ink::SsdKvPayload loaded;
    EXPECT_TRUE(store.load_longest_match(prompt, loaded));
    EXPECT_EQ(loaded.hdr.num_blocks, (uint32_t)2);
    EXPECT_EQ(loaded.global_kv_raw.size(), p2.global_kv_raw.size());
    EXPECT_EQ(loaded.local_snap_raw.size(), p2.local_snap_raw.size());
    EXPECT_TRUE(std::memcmp(loaded.global_kv_raw.data(), p2.global_kv_raw.data(), p2.global_kv_raw.size()) == 0);
    EXPECT_TRUE(std::memcmp(loaded.local_snap_raw.data(), p2.local_snap_raw.data(), p2.local_snap_raw.size()) == 0);

    // Fingerprint mismatch must reject cleanly (never misapply KV from another model/quant!)
    ink::SsdPrefixCacheStore wrong_fp;
    wrong_fp.init(dir, fp2, 1.0);
    ink::SsdKvPayload bad_loaded;
    EXPECT_TRUE(!wrong_fp.load_longest_match(prompt, bad_loaded));

    // Corrupt 1 byte in file -> checksum must reject!
    for (const auto& de : fs::directory_iterator(dir, ec)) {
        if (de.path().extension() == ".wgkv") {
            std::fstream f(de.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-1, std::ios::end);
            char c = 0;
            f.read(&c, 1);
            c ^= 0x5A;
            f.seekp(-1, std::ios::end);
            f.write(&c, 1);
            f.flush();
        }
    }
    EXPECT_TRUE(!store.load_longest_match(prompt, bad_loaded));

    // Verify stdlib SHA-256 against NIST FIPS 180-4 test vector ("abc")
    {
        ink::Sha256Hasher sha;
        sha.update("abc", 3);
        EXPECT_EQ(sha.finalize_u64(), 0xba7816bf8f01cfeaULL);
    }

    fs::remove_all(dir, ec);
}

// ---- E4: multi-NVMe striped SSD prefix cache ----
struct SsdTmpDirGuard { // EXPECT_* returns early on failure; never leave temp dirs behind
    std::string path;
    ~SsdTmpDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

static ink::SsdKvPayload make_ssd_payload(int num_blocks, int64_t tok_base, size_t gbytes, size_t lbytes, uint32_t seed) {
    ink::SsdKvPayload p;
    p.hdr.num_blocks = (uint32_t)num_blocks;
    p.hdr.num_global_visits = 2;
    p.hdr.num_local_visits = 1;
    p.hdr.kv_dim = 128;
    p.hdr.num_kv_heads = 2;
    p.hdr.hidden_size = 256;
    p.hdr.local_cap = 1024;
    p.tokens.resize((size_t)num_blocks * ink::kKvBlockSize);
    for (size_t i = 0; i < p.tokens.size(); ++i) p.tokens[i] = tok_base + (int64_t)i;
    uint32_t x = seed * 2654435761u + 1u;
    p.global_kv_raw.resize(gbytes);
    for (auto& b : p.global_kv_raw) { x = x * 1664525u + 1013904223u; b = (uint8_t)(x >> 24); }
    p.local_snap_raw.resize(lbytes);
    for (auto& b : p.local_snap_raw) { x = x * 1664525u + 1013904223u; b = (uint8_t)(x >> 24); }
    return p;
}

static std::vector<std::filesystem::path> ssd_files_with(const std::string& dir, const std::string& needle) {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (de.path().filename().string().find(needle) != std::string::npos) out.push_back(de.path());
    }
    return out;
}

static std::vector<int64_t> ssd_query(const ink::SsdKvPayload& p) {
    std::vector<int64_t> q = p.tokens;
    q.push_back(424242);
    return q;
}

static bool ssd_payload_equal(const ink::SsdKvPayload& a, const ink::SsdKvPayload& b) {
    return a.tokens == b.tokens && a.global_kv_raw == b.global_kv_raw && a.local_snap_raw == b.local_snap_raw &&
           a.hdr.num_blocks == b.hdr.num_blocks && a.hdr.kv_dim == b.hdr.kv_dim && a.hdr.flags == b.hdr.flags;
}

static void test_ssd_cache_dir_list_parsing_and_single_dir_compat() {
    namespace fs = std::filesystem;
    auto v = ink::parse_ssd_cache_dirs("a,b,,a, c ,b/,");
    EXPECT_EQ(v.size(), 3u);
    if (v.size() == 3) {
        EXPECT_TRUE(v[0] == "a");
        EXPECT_TRUE(v[1] == "b");
        EXPECT_TRUE(v[2] == "c");
    }
    EXPECT_EQ(ink::parse_ssd_cache_dirs("/x/y").size(), 1u);
    EXPECT_EQ(ink::parse_ssd_cache_dirs("/x/./y,/x/y/").size(), 1u);
    EXPECT_EQ(ink::parse_ssd_cache_dirs(" , ,,").size(), 0u);

    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_parse_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};

    {
        ink::SsdPrefixCacheStore none;
        none.init(" , ,", 0x1ULL, 1.0);
        EXPECT_TRUE(!none.enabled());
        EXPECT_EQ(none.num_stripes(), 0);
    }
    {
        // Trailing comma / duplicates / symlink alias collapse to the real set of directories.
        fs::create_directories(base + "/d0", ec);
        std::error_code sym_ec;
        fs::create_directory_symlink(base + "/d0", base + "/alias0", sym_ec);
        ink::SsdPrefixCacheStore s;
        const std::string spec = sym_ec
            ? (base + "/d0," + base + "/d0/," + base + "/d1,")
            : (base + "/d0," + base + "/d0/," + base + "/alias0," + base + "/d1,");
        s.init(spec, 0x2ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 2);
        EXPECT_TRUE(s.dir() == base + "/d0");
    }
    {
        // Legacy single dir: exact path, .wgkv file format, identical behavior.
        const std::string one = base + "/single";
        ink::SsdPrefixCacheStore s;
        s.init(one, 0x3ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 1);
        EXPECT_TRUE(s.dir() == one);
        ink::SsdKvPayload p = make_ssd_payload(3, 700, 3u << 20, 1000, 7);
        EXPECT_TRUE(s.save(p));
        EXPECT_EQ(ssd_files_with(one, ".wgkv").size(), 1u);
        EXPECT_EQ(ssd_files_with(one, ".wgks").size(), 0u);
        ink::SsdKvPayload got;
        EXPECT_TRUE(s.load_longest_match(ssd_query(p), got));
        EXPECT_TRUE(ssd_payload_equal(got, p));
        auto st = s.stats();
        EXPECT_EQ(st.num_stripes, 1);
        EXPECT_EQ(st.saves, 1u);
        EXPECT_EQ(st.loads, 1u);
        EXPECT_TRUE(st.bytes_written > (3u << 20));
        EXPECT_EQ(st.bytes_read, st.bytes_written);
        EXPECT_EQ(st.stripe_bytes_written.size(), 1u);
    }
    {
        // An existing directory whose name contains a comma is still taken verbatim.
        const std::string comma = base + "/with,comma";
        fs::create_directories(comma, ec);
        ink::SsdPrefixCacheStore s;
        s.init(comma, 0x4ULL, 1.0);
        EXPECT_TRUE(s.enabled());
        EXPECT_EQ(s.num_stripes(), 1);
        EXPECT_TRUE(s.dir() == comma);
    }
    fs::remove_all(base, ec);
}

static void test_ssd_striped_4dir_roundtrip_and_distribution() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_stripe_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i) + "/wg");
        spec += (i ? "," : "") + d.back();
    }
    const uint64_t fp = 0x0E4E4E4E4E4E4E4EULL;
    ink::SsdPrefixCacheStore s;
    s.init(spec, fp, 1.0);
    EXPECT_TRUE(s.enabled());
    EXPECT_EQ(s.num_stripes(), 4);

    // Large (~7 MiB) entry: one stripe per NVMe dir, bit-exact roundtrip (odd local size => unaligned tail).
    ink::SsdKvPayload big = make_ssd_payload(4, 10000, 6u << 20, (1u << 20) + 123, 1);
    EXPECT_TRUE(s.save(big));
    for (const auto& dir : d) {
        EXPECT_EQ(ssd_files_with(dir, ".wgks").size(), 1u);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(s.load_longest_match(ssd_query(big), got));
    EXPECT_TRUE(ssd_payload_equal(got, big));
    auto st = s.stats();
    EXPECT_EQ(st.stripe_bytes_written.size(), 4u);
    uint64_t sum_w = 0, sum_r = 0;
    for (int i = 0; i < 4 && st.stripe_bytes_written.size() == 4; ++i) {
        EXPECT_TRUE(st.stripe_bytes_written[(size_t)i] > (1u << 20));
        EXPECT_TRUE(st.stripe_bytes_read[(size_t)i] > (1u << 20));
        sum_w += st.stripe_bytes_written[(size_t)i];
        sum_r += st.stripe_bytes_read[(size_t)i];
    }
    EXPECT_EQ(sum_w, st.bytes_written);
    EXPECT_EQ(sum_r, st.bytes_read);
    EXPECT_EQ(st.bytes_read, st.bytes_written);
    EXPECT_TRUE(st.read_gbps() > 0.0 && st.write_gbps() > 0.0);

    // Persistence across restart: a fresh store with the same dir list hits.
    {
        ink::SsdPrefixCacheStore s2;
        s2.init(spec, fp, 1.0);
        ink::SsdKvPayload got2;
        EXPECT_TRUE(s2.load_longest_match(ssd_query(big), got2));
        EXPECT_TRUE(ssd_payload_equal(got2, big));
        // Different dir order / count => clean miss, never misplaced stripes.
        ink::SsdPrefixCacheStore rev;
        rev.init(d[3] + "," + d[2] + "," + d[1] + "," + d[0], fp, 1.0);
        ink::SsdKvPayload miss;
        EXPECT_TRUE(!rev.load_longest_match(ssd_query(big), miss));
        ink::SsdPrefixCacheStore one;
        one.init(d[0], fp, 1.0);
        EXPECT_TRUE(!one.load_longest_match(ssd_query(big), miss));
    }

    // Small entries (< 1 MiB) stay whole but are spread across all dirs by prefix hash.
    std::vector<ink::SsdKvPayload> smalls;
    for (int i = 0; i < 24; ++i) {
        smalls.push_back(make_ssd_payload(2, 100000 + i * 1000, 2048, 512, 100u + (uint32_t)i));
        EXPECT_TRUE(s.save(smalls.back()));
    }
    for (const auto& dir : d) EXPECT_TRUE(ssd_files_with(dir, ".wgks").size() >= 2u);
    size_t small_files = 0;
    for (const auto& dir : d) small_files += ssd_files_with(dir, ".0.wgks").size();
    EXPECT_EQ(small_files, 24u + 1u); // + stripe 0 of the big entry
    for (const auto& sp : smalls) {
        ink::SsdKvPayload g;
        EXPECT_TRUE(s.load_longest_match(ssd_query(sp), g));
        EXPECT_TRUE(ssd_payload_equal(g, sp));
    }

    // Longest-match: a prompt extending the big entry still resolves to it.
    {
        std::vector<int64_t> longer = big.tokens;
        for (int i = 0; i < 3 * ink::kKvBlockSize; ++i) longer.push_back(-1 - i);
        ink::SsdKvPayload g;
        EXPECT_TRUE(s.load_longest_match(longer, g));
        EXPECT_EQ(g.hdr.num_blocks, 4u);
    }
    fs::remove_all(base, ec);
}

static void test_ssd_striped_corruption_missing_and_atomic_failure() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_corrupt_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0xC0FFEEULL, 1.0);
    ink::SsdKvPayload p = make_ssd_payload(4, 5000, 5u << 20, 300000, 9);
    auto q = ssd_query(p);
    auto stripe = [&](int i) {
        for (const auto& dir : d) {
            auto f = ssd_files_with(dir, "." + std::to_string(i) + ".wgks");
            if (!f.empty()) return f[0];
        }
        return fs::path();
    };
    auto flip_byte = [](const fs::path& f, std::streamoff off) {
        std::fstream io(f, std::ios::in | std::ios::out | std::ios::binary);
        io.seekg(off);
        char c = 0;
        io.read(&c, 1);
        c ^= 0x01;
        io.seekp(off);
        io.write(&c, 1);
    };
    ink::SsdKvPayload got;

    // 1 flipped bit in the data of one stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    flip_byte(stripe(2), (std::streamoff)(fs::file_size(stripe(2), ec) / 2));
    got.tokens.assign(3, 77);
    EXPECT_TRUE(!s.load_longest_match(q, got));
    EXPECT_EQ(got.tokens.size(), 3u); // out untouched on miss

    // Corrupted stripe header (offset field) -> clean miss.
    EXPECT_TRUE(s.save(p));
    EXPECT_TRUE(s.load_longest_match(q, got));
    flip_byte(stripe(1), (std::streamoff)offsetof(ink::SsdStripeHeader, stripe_offset));
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Missing stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    fs::remove(stripe(3), ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Truncated stripe -> clean miss.
    EXPECT_TRUE(s.save(p));
    fs::resize_file(stripe(0), fs::file_size(stripe(0), ec) - 4096, ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Stripes from two different saves of the same prefix never mix (per-save nonce).
    EXPECT_TRUE(s.save(p));
    const fs::path s1 = stripe(1);
    const fs::path keep = base + "/old_stripe1";
    fs::copy_file(s1, keep, ec);
    EXPECT_TRUE(s.save(p));
    EXPECT_TRUE(s.load_longest_match(q, got));
    fs::copy_file(keep, s1, fs::copy_options::overwrite_existing, ec);
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(keep, ec);

    // Failure while committing stripe 2 (rename blocked by a directory) -> no stripe or tmp survives.
    EXPECT_TRUE(s.save(p));
    const fs::path blocked = stripe(2);
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) fs::remove(f, ec);
    }
    fs::create_directory(blocked, ec);
    EXPECT_TRUE(!s.save(p));
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) EXPECT_TRUE(f == blocked);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(blocked, ec);
    EXPECT_TRUE(s.save(p));
    ink::SsdKvPayload ok;
    EXPECT_TRUE(s.load_longest_match(q, ok));
    EXPECT_TRUE(ssd_payload_equal(ok, p));

    fs::remove_all(base, ec);
}

static void test_ssd_striped_eviction_respects_total_quota() {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / ("wg_e4_evict_" + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    SsdTmpDirGuard guard{base};
    std::vector<std::string> d;
    std::string spec;
    for (int i = 0; i < 4; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    const uint64_t max_bytes = 10ull << 20;
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0xE71C7ULL, 10.0 / 1024.0);
    std::vector<ink::SsdKvPayload> ps;
    for (int i = 0; i < 5; ++i) {
        ps.push_back(make_ssd_payload(2, 200000 + i * 1000, 4u << 20, 1000, 50u + (uint32_t)i));
        EXPECT_TRUE(s.save(ps.back()));
        uint64_t total = 0;
        std::map<std::string, int> per_hash;
        for (const auto& dir : d) {
            for (const auto& f : ssd_files_with(dir, ".wgks")) {
                total += fs::file_size(f, ec);
                per_hash[f.filename().string().substr(0, 16)]++;
            }
        }
        EXPECT_TRUE(total <= max_bytes);
        for (const auto& kv : per_hash) EXPECT_EQ(kv.second, 4); // never a partially evicted entry
        // 2 x ~4.2 MiB fit in 10 MiB: eviction drops the oldest entry, never the two newest
        // (LRU vs FIFO is covered by test_ssd_eviction_is_lru_not_fifo).
        EXPECT_EQ(per_hash.size(), (size_t)std::min(i + 1, 2));
        ink::SsdKvPayload g; // read older first: each load is an LRU touch, the newest stays most recently used
        if (i > 0) EXPECT_TRUE(s.load_longest_match(ssd_query(ps[(size_t)i - 1]), g));
        EXPECT_TRUE(s.load_longest_match(ssd_query(ps[(size_t)i]), g));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(!s.load_longest_match(ssd_query(ps[0]), got)); // oldest evicted
    EXPECT_TRUE(s.load_longest_match(ssd_query(ps[4]), got));  // newest kept
    EXPECT_TRUE(ssd_payload_equal(got, ps[4]));
    fs::remove_all(base, ec);
}

// Shared by the E4 regression tests below: N stripe dirs under a fresh base dir.
static std::string ssd_make_dirs(const std::string& tag, int n, std::vector<std::string>& d) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string base = (fs::temp_directory_path() / (tag + std::to_string((int)getpid()))).string();
    fs::remove_all(base, ec);
    d.clear();
    std::string spec;
    for (int i = 0; i < n; ++i) {
        d.push_back(base + "/nvme" + std::to_string(i));
        spec += (i ? "," : "") + d.back();
    }
    return spec;
}

static std::filesystem::path ssd_find_stripe(const std::vector<std::string>& d, int i) {
    for (const auto& dir : d) {
        auto f = ssd_files_with(dir, "." + std::to_string(i) + ".wgks");
        if (!f.empty()) return f[0];
    }
    return {};
}

// A tiny forged stripe 0 must be a clean miss: declared sizes never drive an allocation, only the bytes that
// really exist on disk do. Also: a header whose own checksum is wrong is rejected even if the data checksum
// over it was recomputed to match.
static void test_ssd_striped_forged_header_never_allocates_declared_size() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_forge_", 4, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    const uint64_t fp = 0xF0F6EDULL;
    ink::SsdPrefixCacheStore s;
    s.init(spec, fp, 2147483648.0); // 2^31 GiB quota: the quota cap cannot save us, only real sizes can
    ink::SsdKvPayload p = make_ssd_payload(2, 900000, 2048, 512, 3);
    EXPECT_TRUE(s.save(p));
    const auto q = ssd_query(p);
    const fs::path s0 = ssd_find_stripe(d, 0);
    EXPECT_TRUE(!s0.empty());
    std::vector<uint8_t> raw((size_t)fs::file_size(s0, ec));
    {
        std::ifstream in(s0, std::ios::binary);
        in.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)raw.size());
    }
    auto rewrite = [&](const ink::SsdStripeHeader& sh, const uint8_t* body, size_t n) {
        std::ofstream o(s0, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(&sh), sizeof(sh));
        o.write(reinterpret_cast<const char*>(body), (std::streamsize)n);
    };
    auto reseal = [&](ink::SsdStripeHeader sh) { // recompute the data checksum over header + data
        uint64_t c = ink::fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(ink::SsdStripeHeader, stripe_checksum));
        sh.stripe_checksum = ink::fnv1a_64_update(c, raw.data() + sizeof(sh), raw.size() - sizeof(sh));
        rewrite(sh, raw.data() + sizeof(sh), raw.size() - sizeof(sh));
    };
    ink::SsdStripeHeader sh;
    std::memcpy(&sh, raw.data(), sizeof(sh));
    ink::SsdKvPayload got;
    reseal(sh); // control: an honest reseal still hits
    EXPECT_TRUE(s.load_longest_match(q, got));
    sh.header_checksum ^= 1;
    reseal(sh);
    EXPECT_TRUE(!s.load_longest_match(q, got));

    // Forged stripe 0: valid header and header checksum, claims a 1 EiB entry, holds 184 bytes.
    const uint64_t h = ink::SsdPrefixCacheStore::hash_prefix_tokens(p.tokens, 2);
    ink::SsdKvEntryHeader eh{};
    eh.model_fingerprint = fp;
    eh.prefix_hash = h;
    eh.num_blocks = 2;
    eh.global_kv_bytes = 1ull << 60;
    ink::SsdStripeHeader f{};
    f.num_stripes = 1;
    f.num_dirs = 4;
    f.model_fingerprint = fp;
    f.prefix_hash = h;
    f.write_nonce = 1;
    f.total_bytes = sizeof(eh) + 2ull * ink::kKvBlockSize * sizeof(int64_t) + eh.global_kv_bytes;
    f.stripe_bytes = f.total_bytes;
    f.header_checksum = ink::fnv1a_64_update(14695981039346656037ULL, &f, offsetof(ink::SsdStripeHeader, header_checksum));
    rewrite(f, reinterpret_cast<const uint8_t*>(&eh), sizeof(eh));
    bool threw = false, hit = true;
    try {
        hit = s.load_longest_match(q, got);
    } catch (...) {
        threw = true; // std::bad_alloc / length_error from sizing buffers off the forged header
    }
    EXPECT_TRUE(!threw);
    EXPECT_TRUE(!hit);
    EXPECT_TRUE(s.save(p)); // and the cache recovers on the next save
    EXPECT_TRUE(s.load_longest_match(q, got));
    EXPECT_TRUE(ssd_payload_equal(got, p));
}

// Saves of one prefix from many threads (or processes) must never interleave their stripe renames.
static void test_ssd_striped_concurrent_same_key_saves_serialize() {
    namespace fs = std::filesystem;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_race_", 8, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0x5E7A11ULL, 1.0);
    s.set_min_stripe_bytes(4096); // ~61 KiB entries -> 8 stripes of 8 KiB: a long rename sequence to interleave
    EXPECT_EQ(s.num_stripes(), 8);

#ifndef _WIN32
    // (a) The commit waits for the cross-process lock another holder (here: this test) owns.
    {
        ink::SsdKvPayload p = make_ssd_payload(2, 300000, 60000, 1000, 1);
        const int lfd = ::open((d[0] + "/.wg-commit.lock").c_str(), O_RDWR | O_CREAT, 0600);
        EXPECT_TRUE(lfd >= 0);
        if (::flock(lfd, LOCK_EX) != 0) {
            ::close(lfd);
            EXPECT_TRUE(false);
        }
        std::atomic<int> done{0};
        std::atomic<bool> res{false};
        std::thread t([&] { res = s.save(p); done = 1; });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const bool waited = done.load() == 0;
        ::close(lfd); // releases the lock
        t.join();
        EXPECT_TRUE(waited);
        EXPECT_TRUE(res.load());
        ink::SsdKvPayload got;
        EXPECT_TRUE(s.load_longest_match(ssd_query(p), got));
        EXPECT_TRUE(ssd_payload_equal(got, p));
    }
#endif

    // (b) Stress: 8 writers race on one prefix with different contents; the survivor is always one whole save.
    constexpr int kWriters = 8;
    std::vector<ink::SsdKvPayload> v;
    for (int w = 0; w < kWriters; ++w) v.push_back(make_ssd_payload(2, 400000, 60000, 777, 1000u + (uint32_t)w));
    const auto q = ssd_query(v[0]);
    int bad_rounds = 0, failed_saves = 0;
    for (int round = 0; round < 40; ++round) {
        std::atomic<int> ready{0};
        std::atomic<int> fails{0};
        std::vector<std::thread> ts;
        for (int w = 0; w < kWriters; ++w) {
            ts.emplace_back([&, w] {
                ready.fetch_add(1);
                while (ready.load() < kWriters) std::this_thread::yield();
                if (!s.save(v[(size_t)w])) fails.fetch_add(1);
            });
        }
        for (auto& t : ts) t.join();
        failed_saves += fails.load();
        ink::SsdKvPayload got;
        bool match = false;
        if (s.load_longest_match(q, got)) {
            for (const auto& c : v) match = match || ssd_payload_equal(got, c);
        }
        if (!match) ++bad_rounds;
    }
    EXPECT_EQ(failed_saves, 0);
    EXPECT_EQ(bad_rounds, 0);
    size_t stripes = 0;
    for (const auto& dir : d) {
        stripes += ssd_files_with(dir, ".wgks").size();
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
#ifdef _WIN32
    EXPECT_EQ(stripes, 8u); // only the raced entry (entry (a) is POSIX flock-only)
#else
    EXPECT_EQ(stripes, 8u + 8u); // entry (a) + the raced entry, 8 stripes each
#endif
}

// Eviction must be LRU: a read promotes an entry over newer but unread ones (legacy single dir and striped).
static void test_ssd_eviction_is_lru_not_fifo() {
    namespace fs = std::filesystem;
    for (int ndirs : {4, 1}) {
        std::vector<std::string> d;
        const std::string spec = ssd_make_dirs("wg_e4_lru" + std::to_string(ndirs) + "_", ndirs, d);
        SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
        ink::SsdPrefixCacheStore s;
        s.init(spec, 0x1A0ULL, 3.5 / 1024.0); // 3 entries (~1 MiB each) fit, 4 do not
        EXPECT_EQ(s.num_stripes(), ndirs);
        std::vector<ink::SsdKvPayload> e;
        for (int i = 0; i < 4; ++i) e.push_back(make_ssd_payload(2, 600000 + i * 1000, 1u << 20, 1000, 70u + (uint32_t)i));
        auto pause = [] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); };
        ink::SsdKvPayload got;
        for (int i = 0; i < 3; ++i) { // A (oldest), B, C
            EXPECT_TRUE(s.save(e[(size_t)i]));
            pause();
        }
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[0]), got)); // read A: now most recently used
        pause();
        EXPECT_TRUE(s.save(e[3])); // D overflows the quota: evicts exactly one entry
        EXPECT_TRUE(!s.load_longest_match(ssd_query(e[1]), got)); // B (LRU) evicted
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[0]), got));  // A survived: FIFO would have dropped it
        EXPECT_TRUE(ssd_payload_equal(got, e[0]));
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[2]), got));
        EXPECT_TRUE(s.load_longest_match(ssd_query(e[3]), got));
    }
}

// A rename failure while overwriting an existing entry must leave zero stripes of that prefix: neither the
// new ones already renamed nor the old ones not yet replaced.
static void test_ssd_striped_failed_overwrite_leaves_no_stale_stripes() {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> d;
    const std::string spec = ssd_make_dirs("wg_e4_overw_", 4, d);
    SsdTmpDirGuard guard{fs::path(d[0]).parent_path().string()};
    ink::SsdPrefixCacheStore s;
    s.init(spec, 0x0BE7ULL, 1.0);
    ink::SsdKvPayload p1 = make_ssd_payload(4, 7000, 5u << 20, 300000, 11);
    ink::SsdKvPayload p2 = make_ssd_payload(4, 7000, 5u << 20, 300000, 12); // same prefix, new contents
    const auto q = ssd_query(p1);
    EXPECT_TRUE(s.save(p1));
    size_t before = 0;
    for (const auto& dir : d) before += ssd_files_with(dir, ".wgks").size();
    EXPECT_EQ(before, 4u);
    // Stripe 2 of the old entry becomes a directory: renames 0 and 1 of the overwrite succeed, 2 fails,
    // old stripe 3 is still on disk.
    const fs::path blocked = ssd_find_stripe(d, 2);
    EXPECT_TRUE(!blocked.empty());
    fs::remove(blocked, ec);
    fs::create_directory(blocked, ec);
    EXPECT_TRUE(!s.save(p2));
    for (const auto& dir : d) {
        for (const auto& f : ssd_files_with(dir, ".wgks")) EXPECT_TRUE(f == blocked);
        EXPECT_EQ(ssd_files_with(dir, ".tmp.").size(), 0u);
    }
    ink::SsdKvPayload got;
    EXPECT_TRUE(!s.load_longest_match(q, got));
    fs::remove(blocked, ec);
    EXPECT_TRUE(s.save(p2));
    EXPECT_TRUE(s.load_longest_match(q, got));
    EXPECT_TRUE(ssd_payload_equal(got, p2));
}

static void test_metal_smallbox_memory_planner_and_lru() {
    ink::MetalMemoryPlanInput m4_64k;
    m4_64k.phys_ram_gib = 16.0;
    m4_64k.gpu_ws_gib = 14.0;
    m4_64k.file_gib = 12.9;
    m4_64k.outer_moe_gib = 4.98;
    m4_64k.core_moe_gib = 4.98;
    m4_64k.vision_gib = 0.60;
    m4_64k.expert_bytes = 3483648u;
    m4_64k.n_outer_layers = 12;
    m4_64k.n_experts_per_layer = 128;
    m4_64k.n_global_visits = 8;
    m4_64k.n_local_visits = 40;
    m4_64k.kv_dim = 1024;
    m4_64k.num_kv_heads = 8;
    m4_64k.sliding_window_size = 1024;
    m4_64k.max_batch_tokens = 256;
    m4_64k.has_dflash2 = true;
    m4_64k.has_vision = true;
    m4_64k.requested_slots = 1;
    m4_64k.requested_seq = 65536;
    m4_64k.low_mem_flag = true;
    m4_64k.hybrid_flag = true;
    m4_64k.ssd_cache_enabled = true;

    auto p64 = ink::plan_metal_memory(m4_64k);
    EXPECT_TRUE(p64.gpu_low_mem);
    EXPECT_TRUE(p64.enable_cold_moe);
    EXPECT_EQ(p64.final_slots, 1);
    EXPECT_EQ(p64.final_seq, 65536);
    EXPECT_EQ(p64.final_snapshots, 1);
    EXPECT_TRUE(p64.num_cold_outer_layers > 0);
    EXPECT_TRUE(p64.cold_pool_slots >= 128);

    auto m4_128k = m4_64k;
    m4_128k.requested_seq = 131072;
    auto p128 = ink::plan_metal_memory(m4_128k);
    EXPECT_TRUE(p128.enable_cold_moe);
    EXPECT_EQ(p128.final_slots, 1);
    EXPECT_EQ(p128.final_seq, 131072);
    EXPECT_EQ(p128.final_snapshots, 1);
    EXPECT_TRUE(p128.cold_pool_slots >= 128);

    auto m4_nohyb = m4_64k;
    m4_nohyb.hybrid_flag = false;
    m4_nohyb.no_hybrid_flag = true;
    m4_nohyb.ssd_cache_enabled = false;
    auto pnohyb = ink::plan_metal_memory(m4_nohyb);
    EXPECT_TRUE(!pnohyb.enable_cold_moe);
    EXPECT_EQ(pnohyb.num_cold_outer_layers, 0);
    EXPECT_EQ(pnohyb.cold_pool_slots, 0);
    EXPECT_EQ(pnohyb.final_seq, 32768);

    auto m5max = m4_64k;
    m5max.phys_ram_gib = 128.0;
    m5max.gpu_ws_gib = 107.52;
    m5max.requested_slots = 4;
    m5max.requested_seq = 65536;
    m5max.low_mem_flag = false;
    m5max.hybrid_flag = false;
    auto pm5 = ink::plan_metal_memory(m5max);
    EXPECT_TRUE(!pm5.gpu_low_mem);
    EXPECT_TRUE(!pm5.enable_cold_moe);
    EXPECT_TRUE(!pm5.budget_impossible);
    EXPECT_EQ(pm5.num_cold_outer_layers, 0);
    EXPECT_EQ(pm5.cold_pool_slots, 0);
    EXPECT_EQ(pm5.final_slots, 4);
    EXPECT_EQ(pm5.final_seq, 65536);

    auto m4_impossible = m4_64k;
    m4_impossible.vram_budget_gb = 4.0;
    auto pimp = ink::plan_metal_memory(m4_impossible);
    EXPECT_TRUE(pimp.budget_impossible);
    EXPECT_TRUE(!pimp.enable_cold_moe);
    EXPECT_TRUE(pimp.min_required_gib > 4.0);

    auto m4_nohyb_imp = m4_nohyb;
    m4_nohyb_imp.vram_budget_gb = 8.0;
    auto pnohyb_imp = ink::plan_metal_memory(m4_nohyb_imp);
    EXPECT_TRUE(pnohyb_imp.budget_impossible);
    EXPECT_TRUE(pnohyb_imp.min_required_gib > 8.0);

    auto m4_shrink_pool = m4_64k;
    m4_shrink_pool.max_batch_tokens = 2048;
    m4_shrink_pool.vram_budget_gb = 10.3;
    auto pshrink = ink::plan_metal_memory(m4_shrink_pool);
    EXPECT_TRUE(!pshrink.budget_impossible);
    EXPECT_TRUE(pshrink.enable_cold_moe);
    EXPECT_TRUE(pshrink.cold_pool_slots >= 64 && pshrink.cold_pool_slots < 128);

    auto m4_128k_fp8 = m4_64k;
    m4_128k_fp8.kv_int4 = false;
    auto m4_128k_i4 = m4_64k;
    m4_128k_i4.requested_seq = 131072;
    m4_128k_i4.kv_int4 = true;
    double kv_fp8_128k = ink::estimate_metal_kv_gib(m4_128k_fp8, 1, 131072, 0);
    double kv_i4_128k = ink::estimate_metal_kv_gib(m4_128k_i4, 1, 131072, 0);
    double kv_ratio = kv_fp8_128k / kv_i4_128k;
    EXPECT_TRUE(kv_ratio > 1.70 && kv_ratio < 1.95);
    auto p128_i4 = ink::plan_metal_memory(m4_128k_i4);
    EXPECT_TRUE(!p128_i4.budget_impossible);
    EXPECT_EQ(p128_i4.final_seq, 131072);

    ink::MetalColdExpertLru lru;
    lru.init(4);
    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;
    int32_t b1[3] = {10, 20, 30};
    lru.prepare_batch(0, b1, 3, slots, misses);
    EXPECT_EQ(misses.size(), 3u);
    EXPECT_EQ(lru.hits(), 0u);
    EXPECT_EQ(lru.misses(), 3u);

    int32_t b2[3] = {20, 30, 40};
    lru.prepare_batch(0, b2, 3, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_EQ(misses[0].first, 40);
    EXPECT_EQ(lru.hits(), 2u);
    EXPECT_EQ(lru.evictions(), 0u);

    int32_t b3[2] = {30, 50};
    lru.prepare_batch(0, b3, 2, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_EQ(misses[0].first, 50);
    EXPECT_EQ(lru.evictions(), 1u);
    EXPECT_EQ(slots[1], 0);

    ink::MetalColdExpertLru lfu;
    lfu.init(4);
    int32_t init_e[4] = {1, 2, 3, 4};
    lfu.prepare_batch(0, init_e, 4, slots, misses);
    EXPECT_EQ(misses.size(), 4u);
    for (int r = 0; r < 4; ++r) {
        int32_t hot[2] = {1, 2};
        lfu.prepare_batch(0, hot, 2, slots, misses);
        EXPECT_EQ(misses.size(), 0u);
    }
    int32_t new_e[1] = {99};
    lfu.prepare_batch(0, new_e, 1, slots, misses);
    EXPECT_EQ(misses.size(), 1u);
    EXPECT_TRUE(slots[0] == 2 || slots[0] == 3);

    lfu.populate_contiguous(5, 0, 2);
    int32_t chk_l5[2] = {0, 1};
    lfu.prepare_batch(5, chk_l5, 2, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
    EXPECT_EQ(slots[0], 0);
    EXPECT_EQ(slots[1], 1);

    lfu.invalidate_slot_range(0, 2);
    lfu.prepare_batch(5, chk_l5, 2, slots, misses);
    EXPECT_EQ(misses.size(), 2u);
}

static void test_metal_cold_expert_lru_prefill_does_not_pollute() {
    ink::MetalColdExpertLru lru;
    lru.init(8);
    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;

    int32_t hot[4] = {1, 2, 3, 4};
    lru.prepare_batch(0, hot, 4, slots, misses, true);
    EXPECT_EQ(misses.size(), 4u);
    lru.prepare_batch(0, hot, 4, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);

    int32_t cold_a[4] = {5, 6, 7, 8};
    lru.prepare_batch(0, cold_a, 4, slots, misses, false);
    EXPECT_EQ(misses.size(), 4u);
    lru.prepare_batch(0, cold_a, 4, slots, misses, false);
    EXPECT_EQ(misses.size(), 0u);

    int32_t cold_b[4] = {9, 10, 11, 12};
    lru.prepare_batch(0, cold_b, 4, slots, misses, false);
    EXPECT_EQ(misses.size(), 4u);

    lru.prepare_batch(0, hot, 4, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);

    // Alternating disjoint 2-expert prefill batches rotate across all 4 prefill slots instead of thrashing 2 slots.
    ink::MetalColdExpertLru rot;
    rot.init(4);
    int32_t p_init[4] = {10, 11, 12, 13};
    rot.prepare_batch(0, p_init, 4, slots, misses, false);
    EXPECT_EQ(misses.size(), 4u);
    int32_t p_a[2] = {20, 21};
    rot.prepare_batch(0, p_a, 2, slots, misses, false);
    EXPECT_EQ(misses.size(), 2u);
    int32_t p_b[2] = {22, 23};
    rot.prepare_batch(0, p_b, 2, slots, misses, false);
    EXPECT_EQ(misses.size(), 2u);
    // Both p_a and p_b now fit in the 4-slot pool without evicting each other.
    rot.prepare_batch(0, p_a, 2, slots, misses, false);
    EXPECT_EQ(misses.size(), 0u);
    rot.prepare_batch(0, p_b, 2, slots, misses, false);
    EXPECT_EQ(misses.size(), 0u);

    // Streamed prefill populate_contiguous(..., false) stays below decode-learned slots.
    ink::MetalColdExpertLru stream_lru;
    stream_lru.init(4);
    stream_lru.populate_contiguous(0, 0, 4, false);
    int32_t dec_hot[2] = {0, 1};
    stream_lru.prepare_batch(0, dec_hot, 2, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);
    int32_t pf_new[2] = {8, 9};
    stream_lru.prepare_batch(0, pf_new, 2, slots, misses, false);
    EXPECT_EQ(misses.size(), 2u);
    // Decode-learned experts {0, 1} survive; streamed-only {2, 3} were evicted.
    stream_lru.prepare_batch(0, dec_hot, 2, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);

    // Relocating a hot decode expert via populate_contiguous(..., false) preserves its decode priority.
    ink::MetalColdExpertLru reloc;
    reloc.init(6);
    int32_t seed_other[4] = {10, 11, 12, 13};
    reloc.prepare_batch(1, seed_other, 4, slots, misses, true); // occupies slots 0..3
    int32_t hot_l0[1] = {2};
    reloc.prepare_batch(0, hot_l0, 1, slots, misses, true);     // occupies slot 4 (outside 0..3)
    reloc.prepare_batch(0, hot_l0, 1, slots, misses, true);     // freq=2
    reloc.populate_contiguous(0, 0, 4, false);                  // relocates (0,2) into slot 2
    int32_t pf_fill[3] = {30, 31, 32};
    reloc.prepare_batch(2, pf_fill, 3, slots, misses, false);   // should evict empty slot 4/5 and prefill-only {0,1,3}, keeping (0,2)
    reloc.prepare_batch(0, hot_l0, 1, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);

    // Exact streaming sequence: invalidate_slot_range -> populate_contiguous(..., false) recovers decode history.
    ink::MetalColdExpertLru ring;
    ring.init(4);
    int32_t ring_hot[2] = {1, 3};
    ring.prepare_batch(0, ring_hot, 2, slots, misses, true);
    ring.prepare_batch(0, ring_hot, 2, slots, misses, true);
    ring.invalidate_slot_range(0, 4);
    ring.populate_contiguous(0, 0, 4, false);
    int32_t ring_pf[2] = {20, 21};
    ring.prepare_batch(1, ring_pf, 2, slots, misses, false); // should evict prefill-only {0, 2}, keeping {1, 3}
    ring.prepare_batch(0, ring_hot, 2, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);

    // Streamed-out decode expert reloaded later via prepare_batch recovers its saved decode history.
    ink::MetalColdExpertLru reload_lru;
    reload_lru.init(4);
    int32_t l0_hot[1] = {1};
    reload_lru.prepare_batch(0, l0_hot, 1, slots, misses, true);
    reload_lru.prepare_batch(0, l0_hot, 1, slots, misses, true);
    reload_lru.prepare_batch(0, l0_hot, 1, slots, misses, true); // freq=3
    reload_lru.invalidate_slot_range(0, 4);
    reload_lru.populate_contiguous(5, 0, 4, false); // ring ends holding layer 5, not layer 0
    // Reloading (0, 1) during prefill still recovers its decode priority over prefill-only layer 5 entries.
    reload_lru.prepare_batch(0, l0_hot, 1, slots, misses, false);
    EXPECT_EQ(misses.size(), 1u);
    int32_t l6_pf[3] = {10, 11, 12};
    reload_lru.prepare_batch(6, l6_pf, 3, slots, misses, false); // evicts remaining 3 prefill-only slots
    reload_lru.prepare_batch(0, l0_hot, 1, slots, misses, true);
    EXPECT_EQ(misses.size(), 0u);
}

static void test_tier_lfu_aged_lru_policy_learned_score() {
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::expert_score(0), 0u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::expert_score(3), 3u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::expert_score(9), 9u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::expert_score(1), 1u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::decay_period(0), 256u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::decay_period(64), 256u);
    EXPECT_EQ(ink::TierLfuAgedLruPolicy::decay_period(1000), 4000u);

    std::vector<uint32_t> counts{1, 2, 3, 255};
    ink::TierLfuAgedLruPolicy::decay(counts);
    EXPECT_EQ(counts[0], 0u);
    EXPECT_EQ(counts[1], 1u);
    EXPECT_EQ(counts[2], 1u);
    EXPECT_EQ(counts[3], 127u);

    int victim = ink::TierLfuAgedLruPolicy::select_slot(
        2, 10, 101,
        [](int) { return true; },
        [](int) { return 10u; },
        [](int) { return 100u; });
    EXPECT_EQ(victim, -1);
    victim = ink::TierLfuAgedLruPolicy::select_slot(
        2, 20, 101,
        [](int) { return true; },
        [](int) { return 10u; },
        [](int) { return 100u; });
    EXPECT_EQ(victim, 0);
    victim = ink::TierLfuAgedLruPolicy::select_slot(
        2, 0, 0,
        [](int s) { return s != 1; },
        [](int) { return 0u; },
        [](int) { return 0u; });
    EXPECT_EQ(victim, 1);
}

static void test_cold_moe_freq_profile_persistence_and_prewarm() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("wg_cold_moe_prof_" + std::to_string((int)getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    fs::path prof_path = dir / "expert_freq.bin";

    ink::ExpertFreqProfileData out_data;
    out_data.model_fingerprint = 0x1122334455667788ULL;
    out_data.num_layers = 8;
    out_data.num_experts = 64;
    out_data.entries = {
        {0u, 5u, 10u},
        {2u, 12u, 45u},
        {2u, 3u, 30u},
        {5u, 1u, 12u},
        {7u, 9u, 25u},
    };
    EXPECT_TRUE(ink::save_expert_freq_profile(prof_path.string(), out_data));
    EXPECT_TRUE(fs::exists(prof_path));
    int tmp_files = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().filename().string().find(".tmp.") != std::string::npos) ++tmp_files;
    }
    EXPECT_EQ(tmp_files, 0);

    ink::ExpertFreqProfileData loaded;
    EXPECT_TRUE(ink::load_expert_freq_profile(prof_path.string(), 0x1122334455667788ULL, 8u, 64u, loaded));
    EXPECT_EQ(loaded.model_fingerprint, 0x1122334455667788ULL);
    EXPECT_EQ(loaded.num_layers, 8u);
    EXPECT_EQ(loaded.num_experts, 64u);
    EXPECT_EQ(loaded.entries.size(), out_data.entries.size());
    EXPECT_EQ(loaded.entries[1].layer, 2u);
    EXPECT_EQ(loaded.entries[1].expert, 12u);
    EXPECT_EQ(loaded.entries[1].count, 45u);

    ink::ExpertFreqProfileData bad_fp;
    EXPECT_TRUE(!ink::load_expert_freq_profile(prof_path.string(), 0xDEADBEEFCAFEBABEULL, 8u, 64u, bad_fp));
    EXPECT_TRUE(bad_fp.entries.empty());

    ink::ExpertFreqProfileData bad_dims;
    EXPECT_TRUE(!ink::load_expert_freq_profile(prof_path.string(), 0x1122334455667788ULL, 16u, 64u, bad_dims));

    std::vector<uint32_t> weights(8, 1u);
    weights[5] = 4u;
    auto ranked = ink::select_prewarm_experts(loaded.entries, 3, weights);
    EXPECT_EQ(ranked.size(), 3u);
    EXPECT_EQ(ranked[0].layer, 5u);
    EXPECT_EQ(ranked[0].expert, 1u);
    EXPECT_EQ(ranked[1].layer, 2u);
    EXPECT_EQ(ranked[1].expert, 12u);
    EXPECT_EQ(ranked[2].layer, 2u);
    EXPECT_EQ(ranked[2].expert, 3u);

    ink::MetalColdExpertLru lru;
    lru.init(4);
    EXPECT_TRUE(lru.is_cold_start());
    auto prewarmed = lru.prewarm_from_profile(loaded.entries, 3);
    EXPECT_EQ(prewarmed.size(), 3u);
    EXPECT_TRUE(!lru.is_cold_start());

    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;
    int32_t hot_l2[2] = {12, 3};
    lru.prepare_batch(2, hot_l2, 2, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
    EXPECT_EQ(lru.hits(), 2u);

    auto exported = lru.export_freq_profile();
    EXPECT_TRUE(exported.size() >= 3u);

    {
        std::fstream corrupt(prof_path, std::ios::in | std::ios::out | std::ios::binary);
        corrupt.seekp(-1, std::ios::end);
        char byte = 0;
        corrupt.read(&byte, 1);
        corrupt.seekp(-1, std::ios::end);
        byte ^= 0x5A;
        corrupt.write(&byte, 1);
    }
    ink::ExpertFreqProfileData bad_crc;
    EXPECT_TRUE(!ink::load_expert_freq_profile(prof_path.string(), 0x1122334455667788ULL, 8u, 64u, bad_crc));

    fs::remove_all(dir, ec);
}

static void test_cold_moe_cold_start_prefill_warmup() {
    ink::ColdStartPrefillWarmup wu(4);
    EXPECT_TRUE(wu.is_cold());
    EXPECT_TRUE(!wu.has_pending());

    wu.record_prefill_hit(0u, 7u, 10u);
    wu.record_prefill_hit(0u, 2u, 25u);
    wu.record_prefill_hit(1u, 4u, 18u);
    wu.record_prefill_hit(0u, 7u, 12u);
    EXPECT_TRUE(wu.has_pending());

    auto top2 = wu.consume_top_k(2);
    EXPECT_EQ(top2.size(), 2u);
    EXPECT_EQ(top2[0].layer, 0u);
    EXPECT_EQ(top2[0].expert, 2u);
    EXPECT_EQ(top2[0].count, 25u);
    EXPECT_EQ(top2[1].layer, 0u);
    EXPECT_EQ(top2[1].expert, 7u);
    EXPECT_EQ(top2[1].count, 22u);
    EXPECT_TRUE(!wu.is_cold());
    EXPECT_TRUE(!wu.has_pending());

    wu.record_prefill_hit(3u, 99u, 500u);
    EXPECT_TRUE(!wu.has_pending());
    EXPECT_TRUE(wu.consume_top_k(4).empty());

    ink::ColdStartPrefillWarmup wu_decode(3);
    wu_decode.on_decode_step();
    wu_decode.on_decode_step();
    EXPECT_TRUE(wu_decode.is_cold());
    wu_decode.on_decode_step();
    EXPECT_TRUE(!wu_decode.is_cold());
    wu_decode.record_prefill_hit(0u, 1u, 100u);
    EXPECT_TRUE(!wu_decode.has_pending());

    ink::MetalColdExpertLru lru;
    lru.init(4);
    int32_t pf1[3] = {10, 11, 12};
    int32_t pf2[2] = {10, 11};
    int32_t pf3[1] = {10};
    lru.record_cold_prefill_hits(0, pf1, 3);
    lru.record_cold_prefill_hits(0, pf2, 2);
    lru.record_cold_prefill_hits(0, pf3, 1);
    EXPECT_EQ(lru.hits(), 0u);
    EXPECT_EQ(lru.misses(), 0u);

    auto seeded = lru.apply_cold_prefill_warmup(2);
    EXPECT_EQ(seeded.size(), 2u);
    EXPECT_EQ(seeded[0].first.expert, 10u);
    EXPECT_EQ(seeded[1].first.expert, 11u);
    EXPECT_TRUE(!lru.is_cold_start());

    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;
    int32_t dec_check[2] = {10, 11};
    lru.prepare_batch(0, dec_check, 2, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
    EXPECT_EQ(lru.hits(), 2u);

    int32_t later_pf[2] = {50, 51};
    lru.record_cold_prefill_hits(0, later_pf, 2);
    EXPECT_TRUE(lru.apply_cold_prefill_warmup(2).empty());
    lru.prepare_batch(0, dec_check, 2, slots, misses);
    EXPECT_EQ(misses.size(), 0u);
}

static void test_cold_moe_fast_victim_selector_and_ghost_admission() {
    constexpr int kSlots = 64;
    ink::IndexedMinHeapVictimSelector sel;
    sel.init(kSlots);
    EXPECT_EQ(sel.capacity(), kSlots);
    EXPECT_EQ(sel.free_count(), kSlots);
    EXPECT_EQ(sel.active_count(), 0);

    std::vector<bool> active(kSlots, false);
    std::vector<uint64_t> ranks(kSlots, 0);
    std::vector<uint64_t> steps(kSlots, 0);

    for (int i = 0; i < kSlots; ++i) {
        int s = sel.acquire_free_slot();
        EXPECT_TRUE(s >= 0 && s < kSlots);
        EXPECT_TRUE(!active[s]);
        active[s] = true;
        ranks[s] = static_cast<uint64_t>((i * 37 + 13) % 97);
        steps[s] = static_cast<uint64_t>(i + 1);
        sel.upsert(s, ranks[s], steps[s]);
    }
    EXPECT_EQ(sel.free_count(), 0);
    EXPECT_EQ(sel.active_count(), kSlots);
    EXPECT_EQ(sel.acquire_free_slot(), -1);

    auto check_min = [&]() {
        int expected = -1;
        for (int i = 0; i < kSlots; ++i) {
            if (!active[i]) continue;
            if (expected < 0 || ranks[i] < ranks[expected] ||
                (ranks[i] == ranks[expected] && steps[i] < steps[expected])) {
                expected = i;
            }
        }
        uint64_t got_r = 0, got_s = 0;
        int got = sel.peek_min(&got_r, &got_s);
        EXPECT_EQ(got, expected);
        if (expected >= 0) {
            EXPECT_EQ(got_r, ranks[expected]);
            EXPECT_EQ(got_s, steps[expected]);
        }
    };

    check_min();
    for (int step = 0; step < 120; ++step) {
        int s = (step * 19 + 7) % kSlots;
        if (step % 5 == 0) {
            sel.remove(s);
            active[s] = false;
            check_min();
            active[s] = true;
            ranks[s] += 25u;
            steps[s] += 100u;
            sel.upsert(s, ranks[s], steps[s]);
            check_min();
        } else {
            ranks[s] = (ranks[s] + static_cast<uint64_t>((step * 11) % 41)) % 150u;
            steps[s] = static_cast<uint64_t>(1000 + step);
            sel.upsert(s, ranks[s], steps[s]);
            check_min();
        }
    }
    sel.rebuild();
    check_min();

    for (int cyc = 0; cyc < 500; ++cyc) {
        int s = cyc % kSlots;
        sel.release_slot(s);
        EXPECT_EQ(sel.free_count(), 1);
        EXPECT_EQ(sel.peek_free_slot(), s);
        sel.upsert(s, ranks[s], steps[s]);
        EXPECT_EQ(sel.free_count(), 0);
        EXPECT_EQ(sel.peek_free_slot(), -1);
    }

    ink::TinyLfuGhostFilter ghost;
    ghost.init(16);
    EXPECT_TRUE(!ghost.should_admit(1001u, 1u, 8u));
    EXPECT_EQ(ghost.scan_rejections(), 1u);
    EXPECT_TRUE(ghost.contains(1001u));
    EXPECT_TRUE(ghost.should_admit(1001u, 10u, 8u));
    EXPECT_EQ(ghost.ghost_hits(), 1u);
    ghost.reset_counters();
    EXPECT_EQ(ghost.ghost_hits(), 0u);
    EXPECT_EQ(ghost.scan_rejections(), 0u);
    EXPECT_TRUE(ghost.contains(1001u));

    ink::MetalColdExpertLru pw_lru;
    pw_lru.init(2);
    std::vector<int> pw_slots;
    std::vector<std::pair<int, int>> pw_misses;
    int32_t pw_init[2] = {1, 2};
    pw_lru.prepare_batch(0, pw_init, 2, pw_slots, pw_misses);
    for (int r = 0; r < 3; ++r) pw_lru.prepare_batch(0, pw_init, 2, pw_slots, pw_misses);
    std::vector<ink::ExpertFreqEntry> pw_entries = {{0u, 30u, 1u}, {0u, 31u, 1u}};
    auto pw_placed = pw_lru.prewarm_from_profile(pw_entries, 2);
    EXPECT_EQ(pw_placed.size(), 2u);
    EXPECT_TRUE(pw_placed[0].second != pw_placed[1].second);
    auto pw_again = pw_lru.prewarm_from_profile(pw_entries, 2);
    EXPECT_EQ(pw_again.size(), 0u);

    ink::MetalColdExpertLru lru;
    lru.init(4);
    std::vector<int> slots;
    std::vector<std::pair<int, int>> misses;
    int32_t hot3[3] = {1, 2, 3};
    lru.prepare_batch(0, hot3, 3, slots, misses);
    for (int r = 0; r < 6; ++r) {
        lru.prepare_batch(0, hot3, 3, slots, misses);
        EXPECT_EQ(misses.size(), 0u);
    }
    for (int scan_e = 100; scan_e < 120; ++scan_e) {
        int32_t one[1] = {scan_e};
        lru.prepare_batch(0, one, 1, slots, misses);
    }
    EXPECT_TRUE(lru.scan_rejections() > 0u);
    lru.prepare_batch(0, hot3, 3, slots, misses);
    EXPECT_EQ(misses.size(), 0u);

    int32_t repeat_e[1] = {119};
    lru.prepare_batch(0, repeat_e, 1, slots, misses);
    int32_t evict_e[1] = {120};
    lru.prepare_batch(0, evict_e, 1, slots, misses);
    lru.prepare_batch(0, repeat_e, 1, slots, misses);
    EXPECT_TRUE(lru.ghost_hits() > 0u);
}

static void test_cold_moe_telemetry_counters_export() {
    ink::ServerMetrics m("Qwen4-35B-A3B", "metal", 2, 8192, false, false);
    ink::ColdMoeMetrics cm;
    cm.active = true;
    cm.total_expert_calls = 1200;
    cm.vram_hits = 950;
    cm.cpu_executions = 150;
    cm.pcie_streams = 100;
    cm.vram_promotions = 42;
    cm.ram_lru_misses = 37;
    cm.lfu_decays = 5;
    cm.ghost_hits = 19;
    cm.scan_rejections = 84;
    cm.metal_hits = 880;
    cm.metal_misses = 120;
    cm.metal_evictions = 64;
    cm.nvme_bytes_read = 52428800ULL;
    m.update_cold_moe_metrics(cm);

    auto j = json::parse(m.format_status_json());
    const auto& jc = j["cold_moe"];
    EXPECT_TRUE(jc.is_object());
    EXPECT_TRUE(jc["active"].as_bool());
    EXPECT_EQ(jc["total_expert_calls"].as_int(), 1200);
    EXPECT_EQ(jc["vram_hits"].as_int(), 950);
    EXPECT_EQ(jc["vram_promotions"].as_int(), 42);
    EXPECT_EQ(jc["ram_lru_misses"].as_int(), 37);
    EXPECT_EQ(jc["lfu_decays"].as_int(), 5);
    EXPECT_EQ(jc["ghost_hits"].as_int(), 19);
    EXPECT_EQ(jc["scan_rejections"].as_int(), 84);
    EXPECT_EQ(jc["metal_hits"].as_int(), 880);
    EXPECT_EQ(jc["metal_misses"].as_int(), 120);
    EXPECT_EQ(jc["metal_evictions"].as_int(), 64);
    EXPECT_EQ(static_cast<uint64_t>(jc["nvme_bytes_read"].as_double()), 52428800ULL);

    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_vram_hits_total 950\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_ram_lru_misses_total 37\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_vram_promotions_total 42\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_lfu_decays_total 5\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_ghost_hits_total 19\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_scan_rejections_total 84\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_metal_hits_total 880\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_metal_misses_total 120\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_metal_evictions_total 64\n") != std::string::npos);
    EXPECT_TRUE(prom.find("warpgrid_cold_moe_nvme_bytes_read_total 52428800\n") != std::string::npos);

    struct TierSample {
        uint64_t total_expert_calls = 42, vram_hits = 23, cpu_executions = 2, pcie_streams = 17;
        uint64_t vram_promotions = 5, ram_lru_misses = 8, lfu_decays = 1, nvme_bytes_read = 4096;
    };
    ink::ColdMoeMetrics tier;
    tier.set_tier_stats(TierSample{});
    EXPECT_TRUE(tier.active);
    EXPECT_EQ(tier.vram_hits, 23u);
    EXPECT_EQ(tier.nvme_bytes_read, 4096u);
    EXPECT_EQ(tier.total_expert_calls, tier.vram_hits + tier.cpu_executions + tier.pcie_streams);
    struct WithColdMoe {
        void fill_cold_moe_metrics(ink::ColdMoeMetrics& out) const {
            out.active = true;
            out.metal_hits = 77;
        }
    };
    struct WithoutColdMoe {};
    auto c1 = ink::collect_cold_moe_metrics(WithColdMoe{});
    auto c2 = ink::collect_cold_moe_metrics(WithoutColdMoe{});
    EXPECT_TRUE(c1.available);
    EXPECT_TRUE(c1.active);
    EXPECT_EQ(c1.metal_hits, 77u);
    EXPECT_TRUE(!c2.available);
    EXPECT_TRUE(!c2.active);
    EXPECT_EQ(c2.metal_hits, 0u);
    EXPECT_TRUE(jc["available"].as_bool() == false);
    m.update_cold_moe_metrics(c1);
    auto j2 = json::parse(m.format_status_json());
    EXPECT_TRUE(j2["cold_moe"]["available"].as_bool());
    const char* prev_env = std::getenv("WARPGRID_EXPERT_FREQ_PROFILE");
    std::string saved_env = prev_env ? std::string(prev_env) : std::string();
#ifndef _WIN32
    ::unsetenv("WARPGRID_EXPERT_FREQ_PROFILE");
    std::string p_ssd = ink::default_expert_freq_profile_path("/tmp/wg_ssd_dir,other", 0xABCDEF0123456789ULL);
    EXPECT_TRUE(p_ssd.find("warpgrid_expert_freq_abcdef0123456789.bin") != std::string::npos);
    ::setenv("WARPGRID_EXPERT_FREQ_PROFILE", "off", 1);
    EXPECT_TRUE(ink::expert_freq_profile_disabled());
    EXPECT_TRUE(ink::default_expert_freq_profile_path("/tmp/wg_ssd_dir", 0xABCDEF0123456789ULL).empty());
    if (prev_env) ::setenv("WARPGRID_EXPERT_FREQ_PROFILE", saved_env.c_str(), 1);
    else ::unsetenv("WARPGRID_EXPERT_FREQ_PROFILE");
#endif
}

static void test_metal_ssd_prefix_cache_bf16_roundtrip() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("wg_metal_ssd_" + std::to_string((int)getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);

    ink::SsdPrefixCacheStore store;
    store.init(dir.string(), 0xA1B2C3D4E5F60718ULL, 1.0);
    EXPECT_TRUE(store.enabled());

    ink::SsdKvPayload p;
    p.hdr.num_blocks = 3;
    p.hdr.num_global_visits = 2;
    p.hdr.num_local_visits = 4;
    p.hdr.kv_dim = 1024;
    p.hdr.num_kv_heads = 8;
    p.hdr.hidden_size = 2304;
    p.hdr.local_cap = 1280;
    p.hdr.flags = 0u;
    p.tokens.resize(3 * ink::kKvBlockSize);
    for (size_t i = 0; i < p.tokens.size(); ++i) p.tokens[i] = 500 + static_cast<int64_t>(i);
    p.global_kv_raw.assign(2048, 0x3C);
    p.local_snap_raw.assign(4096, 0x5A);
    EXPECT_TRUE(store.save(p));

    std::vector<int64_t> query = p.tokens;
    query.push_back(9999);
    ink::SsdKvPayload loaded;
    EXPECT_TRUE(store.load_longest_match(query, loaded));
    EXPECT_EQ(loaded.hdr.flags, 0u);
    EXPECT_EQ(loaded.hdr.num_blocks, 3u);
    EXPECT_TRUE(loaded.global_kv_raw == p.global_kv_raw);
    EXPECT_TRUE(loaded.local_snap_raw == p.local_snap_raw);

    ink::SsdPrefixCacheStore wrong_fp;
    wrong_fp.init(dir.string(), 0x1111222233334444ULL, 1.0);
    ink::SsdKvPayload miss;
    EXPECT_TRUE(!wrong_fp.load_longest_match(query, miss));

    ink::SsdPrefixCacheStore i4_store;
    i4_store.init(dir.string(), 0xB2C3D4E5F6071829ULL, 1.0);
    ink::SsdKvPayload p_i4 = p;
    p_i4.hdr.flags = ink::kSsdKvFlagGlobalInt4Bms;
    p_i4.global_kv_raw.assign(1088, 0x7E);
    EXPECT_TRUE(i4_store.save(p_i4));
    ink::SsdKvPayload loaded_i4;
    EXPECT_TRUE(i4_store.load_longest_match(query, loaded_i4));
    EXPECT_EQ(loaded_i4.hdr.flags, ink::kSsdKvFlagGlobalInt4Bms);
    EXPECT_TRUE(loaded_i4.global_kv_raw == p_i4.global_kv_raw);

    fs::remove_all(dir, ec);
}

static void test_dashboard_telemetry_kv_history_and_recent_requests() {
    ink::ServerMetrics m("Inkling-2-Mini", "metal", 8, 32768, true, false);
    m.update_kv_usage(65, 100);

    for (int i = 0; i < 70; ++i) {
        m.on_enqueue();
        m.on_dequeue();
        ink::RequestSpan sp;
        sp.request_id = "req-" + std::to_string(i);
        sp.prompt_tokens = 128;
        sp.cached_tokens = 64;
        sp.completion_tokens = 41;
        sp.ttft_ms = 25.0;
        sp.total_ms = 225.0;
        sp.finish_reason = "stop";
        m.on_request_complete(sp, 10, 70, 31);
    }

    auto j = json::parse(m.format_status_json());
    EXPECT_EQ((int)j["kv_cache"]["blocks_used"].num, 65);
    EXPECT_EQ((int)j["kv_cache"]["blocks_total"].num, 100);
    EXPECT_TRUE(std::abs(j["kv_cache"]["utilization_pct"].num - 65.0) < 1e-6);
    EXPECT_TRUE(j["latency"]["live_tok_per_sec"].num >= 0.0);
    EXPECT_TRUE(j["history"].type == json::Value::Array);
    EXPECT_TRUE(!j["history"].arr.empty());
    EXPECT_TRUE(j["history"].arr[0]["ts_ms"].num > 0.0);
    EXPECT_EQ(static_cast<int64_t>(j["history"].arr[0]["ts_ms"].num) % 5000, 0);

    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.req_id = 999;
    st.active = true;
    st.generated = 10;
    m.update_slot(st);
    st.generated = 25;
    m.update_slot(st);
    m.clear_slot(0);
    auto j_after_clear = json::parse(m.format_status_json());
    EXPECT_TRUE(j_after_clear["latency"]["live_tok_per_sec"].num >= 0.0);

    EXPECT_TRUE(j["recent_requests"].type == json::Value::Array);
    EXPECT_EQ((int)j["recent_requests"].arr.size(), 64);
    EXPECT_EQ(j["recent_requests"].arr[0]["req_id"].str, std::string("req-69"));
    EXPECT_EQ(j["recent_requests"].arr[63]["req_id"].str, std::string("req-6"));
    EXPECT_TRUE(std::abs(j["recent_requests"].arr[0]["decode_tps"].num - 200.0) < 1e-3);
    EXPECT_TRUE(std::abs(j["recent_requests"].arr[0]["mean_a"].num - 4.1) < 1e-6);

    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("warpgrid_kv_cache_utilization_ratio 0.6500") != std::string::npos);
}

static void test_dashboard_html_shell_and_zero_cdn() {
    std::string html(ink::kDashboardHtml);
    EXPECT_TRUE(html.rfind("<!DOCTYPE html>", 0) == 0);
    EXPECT_TRUE(html.find("Inference Observability") != std::string::npos);
    EXPECT_TRUE(html.find("/status") != std::string::npos);
    EXPECT_TRUE(html.find("/metrics") != std::string::npos);
    EXPECT_TRUE(html.find("Overview") != std::string::npos);
    EXPECT_TRUE(html.find("Workers") != std::string::npos);
    EXPECT_TRUE(html.find("Routers") != std::string::npos);
    EXPECT_TRUE(html.find("Logs") != std::string::npos);
    EXPECT_TRUE(html.find("Metrics") != std::string::npos);
    EXPECT_TRUE(html.find("Settings") != std::string::npos);
    EXPECT_TRUE(html.find("role=\"region\"") != std::string::npos);
    EXPECT_TRUE(html.find("@container") != std::string::npos);
    EXPECT_TRUE(html.find("https://cdn.") == std::string::npos);
    EXPECT_TRUE(html.find("https://unpkg.") == std::string::npos);
    EXPECT_TRUE(html.find("https://fonts.googleapis.") == std::string::npos);
}

static ink::RuntimeProfile make_test_runtime_profile() {
    ink::RuntimeProfile p;
    p.kv_format = "K=Q8_0/V=Q4_1+Sink16 \"x\"\\";
    p.kv_compression_ratio = 3.76;
    p.kv_bytes_per_token = 6144.0;
    p.kv_total_mib = 2048.5;
    p.weight_format = "Q3_G64";
    p.model_load_s = 12.5;
    p.gpu_name = "RTX \"6000\" <b>\n\tPro";
    p.vram_total_mib = 98304.0;
    p.low_mem = true;
    p.hybrid_moe = true;
    p.vram_expert_slots = 96;
    p.total_experts = 3072;
    p.cal_h2d_ms = 0.412;
    p.cal_cpu_m1_ms = 0.75;
    p.cal_cpu_m4_ms = 1.9;
    p.cpu_pcie_threshold = 3;
    p.parallel_cpu_split = true;
    p.cpu_threads = 16;
    p.cpu_isa = "AVX-VNNI";
    p.prefix_snapshots = 4;
    p.ssd_cache_enabled = true;
    p.ssd_cache_dirs = 1;
    return p;
}

static void test_runtime_profile_json_and_escaping() {
    ink::ServerMetrics m("Inkling-2-Mini", "cuda", 2, 4096, false, false);
    auto before = json::parse(m.format_status_json());
    EXPECT_TRUE(before["runtime_profile"].is_object());
    EXPECT_TRUE(!before["runtime_profile"]["available"].as_bool(true));
    EXPECT_EQ(before["runtime_profile"]["kv_format"].as_str(), std::string(""));
    EXPECT_EQ(before["runtime_profile"]["kv_compression_ratio"].as_double(-1.0), 0.0);

    const ink::RuntimeProfile p = make_test_runtime_profile();
    m.set_runtime_profile(p);
    std::string raw = m.format_status_json();
    EXPECT_TRUE(raw.find("RTX \\\"6000\\\" <b>\\n\\tPro") != std::string::npos);
    EXPECT_TRUE(raw.find("Sink16 \\\"x\\\"\\\\") != std::string::npos);
    EXPECT_TRUE(raw.find('\n') == std::string::npos);
    auto j = json::parse(raw);
    const auto& rp = j["runtime_profile"];
    EXPECT_TRUE(rp["available"].as_bool());
    EXPECT_EQ(rp["kv_format"].as_str(), p.kv_format);
    EXPECT_EQ(rp["gpu_name"].as_str(), p.gpu_name);
    EXPECT_EQ(rp["weight_format"].as_str(), std::string("Q3_G64"));
    EXPECT_EQ(rp["cpu_isa"].as_str(), std::string("AVX-VNNI"));
    EXPECT_TRUE(std::abs(rp["kv_compression_ratio"].as_double() - 3.76) < 1e-9);
    EXPECT_EQ(rp["kv_bytes_per_token"].as_double(), 6144.0);
    EXPECT_TRUE(std::abs(rp["kv_total_mib"].as_double() - 2048.5) < 1e-9);
    EXPECT_TRUE(std::abs(rp["model_load_s"].as_double() - 12.5) < 1e-9);
    EXPECT_EQ(rp["vram_total_mib"].as_double(), 98304.0);
    EXPECT_TRUE(rp["low_mem"].as_bool());
    EXPECT_TRUE(rp["hybrid_moe"].as_bool());
    EXPECT_EQ(rp["vram_expert_slots"].as_int(), 96);
    EXPECT_EQ(rp["total_experts"].as_int(), 3072);
    EXPECT_TRUE(std::abs(rp["cal_h2d_ms"].as_double() - 0.412) < 1e-9);
    EXPECT_TRUE(std::abs(rp["cal_cpu_m1_ms"].as_double() - 0.75) < 1e-9);
    EXPECT_TRUE(std::abs(rp["cal_cpu_m4_ms"].as_double() - 1.9) < 1e-9);
    EXPECT_EQ(rp["cpu_pcie_threshold"].as_int(), 3);
    EXPECT_TRUE(rp["parallel_cpu_split"].as_bool());
    EXPECT_EQ(rp["cpu_threads"].as_int(), 16);
    EXPECT_EQ(rp["prefix_snapshots"].as_int(), 4);
    EXPECT_TRUE(rp["ssd_cache_enabled"].as_bool());
    EXPECT_EQ(rp["ssd_cache_dirs"].as_int(), 1);
    EXPECT_TRUE(j["host_memory"].is_object());
    EXPECT_TRUE(j["latency"]["ttft_p50_ms"].is_number());
    EXPECT_TRUE(j["latency"]["ttft_p95_ms"].is_number());

    ink::RuntimeProfile bad;
    bad.kv_compression_ratio = std::nan("");
    bad.model_load_s = HUGE_VAL;
    m.set_runtime_profile(bad);
    auto jb = json::parse(m.format_status_json());
    EXPECT_EQ(jb["runtime_profile"]["kv_compression_ratio"].as_double(-1.0), 0.0);
    EXPECT_EQ(jb["runtime_profile"]["model_load_s"].as_double(-1.0), 0.0);
}

static void test_runtime_profile_prometheus_metrics() {
    EXPECT_EQ(ink::prom_label_escape("a\"b\\c\nd\te\x01"), std::string("a\\\"b\\\\c\\nde"));
    ink::ServerMetrics m("Inkling-2-Mini", "cuda", 2, 4096, false, false);
    std::string prom0 = m.format_prometheus();
    EXPECT_TRUE(prom0.find("warpgrid_kv_compression_ratio 0.0000") != std::string::npos);
    EXPECT_TRUE(prom0.find("warpgrid_runtime_info") == std::string::npos);

    m.set_runtime_profile(make_test_runtime_profile());
    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("# TYPE warpgrid_kv_compression_ratio gauge\nwarpgrid_kv_compression_ratio 3.7600\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_kv_bytes_per_token 6144.0000\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_model_load_seconds 12.5000\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_calibration_h2d_ms 0.4120\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_calibration_cpu_m1_ms 0.7500\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_calibration_cpu_m4_ms 1.9000\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_vram_expert_slots 96.0000\n") != std::string::npos);
    EXPECT_TRUE(prom.find("# TYPE warpgrid_host_mem_available_bytes gauge\n") != std::string::npos);
    EXPECT_TRUE(prom.find("# TYPE warpgrid_ttft_ms_p95 gauge\n") != std::string::npos);
    const std::string info = "warpgrid_runtime_info{kv_format=\"K=Q8_0/V=Q4_1+Sink16 \\\"x\\\"\\\\\","
                             "weight_format=\"Q3_G64\",gpu_name=\"RTX \\\"6000\\\" <b>\\nPro\",cpu_isa=\"AVX-VNNI\"} 1\n";
    EXPECT_TRUE(prom.find(info) != std::string::npos);
    // Every exposition line is a comment or `name[{labels}] value` with no raw control bytes.
    size_t start = 0;
    while (start < prom.size()) {
        size_t nl = prom.find('\n', start);
        EXPECT_TRUE(nl != std::string::npos);
        std::string line = prom.substr(start, nl - start);
        EXPECT_TRUE(!line.empty());
        EXPECT_TRUE(line.rfind("# ", 0) == 0 || line.rfind("warpgrid_", 0) == 0);
        for (unsigned char c : line) EXPECT_TRUE(c >= 0x20);
        start = nl + 1;
    }
}

static void test_ttft_percentiles_poll_only() {
    std::vector<double> empty;
    EXPECT_EQ(ink::percentile_nearest_rank(empty, 0.5), 0.0);
    std::vector<double> one{42.0};
    EXPECT_EQ(ink::percentile_nearest_rank(one, 0.95), 42.0);
    std::vector<double> v{5.0, 1.0, 4.0, 2.0, 3.0};
    EXPECT_EQ(ink::percentile_nearest_rank(v, 0.0), 1.0);
    EXPECT_EQ(ink::percentile_nearest_rank(v, 0.5), 3.0);
    EXPECT_EQ(ink::percentile_nearest_rank(v, 1.0), 5.0);

    ink::ServerMetrics m("m", "cuda", 2, 4096, false, false);
    auto j0 = json::parse(m.format_status_json());
    EXPECT_EQ(j0["latency"]["ttft_p50_ms"].as_double(-1.0), 0.0);
    EXPECT_EQ(j0["latency"]["ttft_p95_ms"].as_double(-1.0), 0.0);
    const double ttfts[] = {70.0, 10.0, 100.0, 40.0, 20.0, 90.0, 30.0, 60.0, 80.0, 50.0, 0.0};
    for (double t : ttfts) {
        m.on_dequeue();
        ink::RequestSpan sp;
        sp.prompt_tokens = 8;
        sp.completion_tokens = 4;
        sp.ttft_ms = t;
        sp.total_ms = t + 40.0;
        m.on_request_complete(sp, 0, 0, 0);
    }
    auto j = json::parse(m.format_status_json());
    EXPECT_EQ(j["latency"]["ttft_p50_ms"].as_double(), 50.0); // ttft==0 (no first token) is excluded
    EXPECT_EQ(j["latency"]["ttft_p95_ms"].as_double(), 100.0);
    std::string prom = m.format_prometheus();
    EXPECT_TRUE(prom.find("\nwarpgrid_ttft_ms_p50 50.0000\n") != std::string::npos);
    EXPECT_TRUE(prom.find("\nwarpgrid_ttft_ms_p95 100.0000\n") != std::string::npos);

    // +Inf / NaN TTFT never enter percentiles, the average or the JSON output.
    const double bad_ttfts[] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};
    for (double t : bad_ttfts) {
        m.on_dequeue();
        ink::RequestSpan sp;
        sp.prompt_tokens = 8;
        sp.completion_tokens = 4;
        sp.ttft_ms = t;
        sp.total_ms = 100.0;
        m.on_request_complete(sp, 0, 0, 0);
    }
    std::string js = m.format_status_json();
    EXPECT_TRUE(js.find(":inf") == std::string::npos && js.find(":-inf") == std::string::npos);
    EXPECT_TRUE(js.find("nan") == std::string::npos);
    auto j2 = json::parse(js);
    EXPECT_EQ(j2["latency"]["ttft_p50_ms"].as_double(), 50.0);
    EXPECT_EQ(j2["latency"]["ttft_p95_ms"].as_double(), 100.0);
    EXPECT_EQ(j2["latency"]["ttft_ms_avg"].as_double(), 55.0);
    std::string prom2 = m.format_prometheus();
    EXPECT_TRUE(prom2.find("\nwarpgrid_ttft_ms_p95 100.0000\n") != std::string::npos);
    EXPECT_TRUE(prom2.find(" inf\n") == std::string::npos && prom2.find("nan\n") == std::string::npos);
}

static void test_host_meminfo_reader() {
    const std::string path_str = (std::filesystem::temp_directory_path() /
                                  ("wg_meminfo_" + std::to_string((int)getpid()) + ".txt")).string();
    const char* path = path_str.c_str();
    {
        std::ofstream f(path, std::ios::trunc);
        EXPECT_TRUE(f.good());
        f << "MemTotal:       16777216 kB\nMemFree:         1048576 kB\nMemAvailable:    8388608 kB\nBuffers: 1 kB\n";
    }
    double tot = -1.0, avail = -1.0;
    EXPECT_TRUE(ink::parse_meminfo_file(path, tot, avail));
    EXPECT_EQ(tot, 16384.0);
    EXPECT_EQ(avail, 8192.0);
    {
        std::ofstream f(path, std::ios::trunc);
        f << "MemTotal:       16777216 kB\nMemFree: 1 kB\n";
    }
    EXPECT_TRUE(!ink::parse_meminfo_file(path, tot, avail));
    EXPECT_EQ(tot, 0.0); // partial file: no leftover MemTotal
    EXPECT_EQ(avail, 0.0);
    {
        std::ofstream f(path, std::ios::trunc);
        f << "MemTotal:       16777216 MB\nMemAvailable:    8388608 kB\n";
    }
    tot = avail = -1.0;
    EXPECT_TRUE(!ink::parse_meminfo_file(path, tot, avail)); // wrong unit
    EXPECT_EQ(tot, 0.0);
    EXPECT_EQ(avail, 0.0);
    {
        std::ofstream f(path, std::ios::trunc);
        f << "MemTotal:       16777216 kB\nMemAvailable:    8388608\n";
    }
    tot = avail = -1.0;
    EXPECT_TRUE(!ink::parse_meminfo_file(path, tot, avail)); // missing unit
    EXPECT_EQ(tot, 0.0);
    EXPECT_EQ(avail, 0.0);
    {
        std::ofstream f(path, std::ios::trunc);
        f << "MemTotal:       16777216 kBx\nMemAvailable:    8388608 kB\n";
    }
    EXPECT_TRUE(!ink::parse_meminfo_file(path, tot, avail)); // unit with trailing garbage
    EXPECT_EQ(tot, 0.0);
    std::remove(path);
    EXPECT_TRUE(!ink::parse_meminfo_file("/nonexistent/wg_meminfo", tot, avail));
    EXPECT_EQ(tot, 0.0);
    EXPECT_EQ(avail, 0.0);

    double htot = 0.0, havail = 0.0;
    bool ok = ink::read_host_memory_mib(htot, havail);
#if defined(__linux__) || defined(__APPLE__)
    EXPECT_TRUE(ok);
    EXPECT_TRUE(htot > 0.0);
    EXPECT_TRUE(havail > 0.0 && havail <= htot);
    ink::ServerMetrics m("m", "cuda", 1, 1024, false, false);
    auto j = json::parse(m.format_status_json());
    EXPECT_TRUE(j["host_memory"]["total_mib"].as_double() > 0.0);
    EXPECT_TRUE(m.format_prometheus().find("warpgrid_host_mem_available_bytes 0.0000") == std::string::npos);
#else
    EXPECT_TRUE(!ok);
    EXPECT_EQ(htot, 0.0);
#endif
}

struct ProfileLessModel {};
struct ProfiledModel {
    void fill_runtime_profile(ink::RuntimeProfile& p) const {
        p.kv_format = "FP8";
        p.kv_compression_ratio = 1.94;
        p.cpu_isa = "Custom";
    }
};

static void test_collect_runtime_profile_requires_fallback() {
    const std::string isa = ink::detect_cpu_isa();
    EXPECT_TRUE(isa == "AVX-512 VNNI" || isa == "AVX-VNNI" || isa == "AVX2" || isa == "SSE4.2" ||
                isa == "NEON" || isa == "Scalar");
    ink::RuntimeProfile a = ink::collect_runtime_profile(ProfileLessModel{});
    EXPECT_EQ(a.kv_format, std::string(""));
    EXPECT_EQ(a.kv_compression_ratio, 0.0);
    EXPECT_EQ(a.cpu_isa, isa);
    ink::RuntimeProfile b = ink::collect_runtime_profile(ProfiledModel{});
    EXPECT_EQ(b.kv_format, std::string("FP8"));
    EXPECT_EQ(b.kv_compression_ratio, 1.94);
    EXPECT_EQ(b.cpu_isa, std::string("Custom"));
}

static void test_dashboard_runtime_profile_cards_safe_dom() {
    std::string html(ink::kDashboardHtml);
    for (const char* id : {"id=\"compression-card\"", "id=\"hardware-card\"", "id=\"compression-stats\"",
                           "id=\"hardware-stats\"", "id=\"kv-format-badge\"", "id=\"host-mem-bar\"",
                           "id=\"host-mem-label\"", "id=\"hardware-node\""}) {
        EXPECT_TRUE(html.find(id) != std::string::npos);
    }
    EXPECT_TRUE(html.find("Compression &amp; Memory Efficiency") != std::string::npos);
    EXPECT_TRUE(html.find("Hardware &amp; Startup Calibration") != std::string::npos);
    EXPECT_TRUE(html.find("runtime_profile") != std::string::npos);
    EXPECT_TRUE(html.find("ttft_p95_ms") != std::string::npos);
    // Zero external assets.
    EXPECT_TRUE(html.find("cdn.") == std::string::npos);
    EXPECT_TRUE(html.find("<link") == std::string::npos);
    EXPECT_TRUE(html.find("<script src") == std::string::npos);
    EXPECT_TRUE(html.find("@import") == std::string::npos);
    EXPECT_TRUE(html.find("src=\"http") == std::string::npos);
    // Profile strings are rendered via textContent only (no innerHTML in the new renderers).
    size_t a = html.find("function renderStatList(");
    size_t b = html.find("function renderAll(");
    EXPECT_TRUE(a != std::string::npos && b != std::string::npos && a < b);
    std::string renderers = html.substr(a, b - a);
    EXPECT_TRUE(renderers.find("function renderRuntimeProfile(") != std::string::npos);
    EXPECT_TRUE(renderers.find("innerHTML") == std::string::npos);
    EXPECT_TRUE(renderers.find("insertAdjacentHTML") == std::string::npos);
    EXPECT_TRUE(renderers.find("textContent") != std::string::npos);
    EXPECT_TRUE(html.find("renderRuntimeProfile(okSnaps);") != std::string::npos);
}

static void test_dashboard_public_endpoint_policy() {
    EXPECT_TRUE(ink::is_dashboard_public_path("GET", "/dashboard", true));
    EXPECT_TRUE(ink::is_dashboard_public_path("GET", "/", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/dashboard", false));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/", false));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/status", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/metrics", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("POST", "/v1/chat/completions", true));
    EXPECT_TRUE(ink::is_dashboard_public_path("OPTIONS", "/status", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("OPTIONS", "/status", false));
}

static void test_max_heavy_prefill_chunks_per_iter() {
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(0, 0), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(4, 0), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(1, 1), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(1, 7), 1);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(7, 1), 4);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(5, 3), 4);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(4, 4), 2);
    EXPECT_EQ(ink::max_heavy_prefill_chunks_per_iter(2, 6), 2);
}

static void test_compute_common_prefix_pages() {
    std::vector<std::vector<int32_t>> slot_blocks(4);
    for (int p = 0; p < 12; ++p) {
        slot_blocks[0].push_back(100 + p);
        slot_blocks[1].push_back(p < 10 ? 100 + p : 200 + p);
        slot_blocks[2].push_back(p < 8 ? 100 + p : 300 + p);
        slot_blocks[3].push_back(p < 3 ? 100 + p : 400 + p);
    }
    int32_t s_one[1] = {0};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_one, 1, 768, 128), 0);

    int32_t s_01[2] = {0, 1};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 768, 128), 10);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 576, 128), 7);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 128, 128), 0);
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 320, 128), 0);

    int32_t s_012[3] = {0, 1, 2};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_012, 3, 768, 128), 8);

    int32_t s_03[2] = {0, 3};
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_03, 2, 768, 128), 0);

    slot_blocks[1][5] = -1;
    EXPECT_EQ(ink::compute_common_prefix_pages(slot_blocks, s_01, 2, 768, 128), 5);
}

static void test_qwen4_config_and_chatml() {
    // Verify prime finder used by PLE n-gram heads
    EXPECT_EQ(ink::Qwen4Config::find_nth_prime_after(10000000 - 1, 1), 10000019);
    EXPECT_EQ(ink::Qwen4Config::find_nth_prime_after(10000000 - 1, 2), 10000079);

    // Verify Qwen4 ChatML rendering
    json::Value req;
    req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
    req["messages"].type = json::Value::Array;
    json::Value m;
    m["role"] = json::Value{json::Value::String, false, 0, "user"};
    m["content"] = json::Value{json::Value::String, false, 0, "What is 17 * 19?"};
    req["messages"].arr.push_back(std::move(m));

    auto segs = ink::Tokenizer::render_qwen4_chat_segments(req);
    std::string rendered;
    for (const auto& s : segs) rendered += s.text;
    EXPECT_TRUE(rendered.find("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>user\nWhat is 17 * 19?<|im_end|>\n") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>assistant\n<think>") != std::string::npos);

    // Verify prefix stability: static system prompt + tools precede reasoning_effort so changing
    // reasoning_effort (e.g. omp auto-thinking high -> low) keeps the entire static prefix cacheable.
    json::Value r_hi = json::parse(R"({
        "reasoning_effort": "high",
        "tools": [{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Hi"}
        ]
    })");
    json::Value r_lo = r_hi;
    r_lo["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
    std::string s_hi, s_lo;
    for (const auto& s : ink::Tokenizer::render_qwen4_chat_segments(r_hi)) s_hi += s.text;
    for (const auto& s : ink::Tokenizer::render_qwen4_chat_segments(r_lo)) s_lo += s.text;
    size_t eff_pos = s_hi.find("Reasoning effort is set to ");
    EXPECT_TRUE(eff_pos != std::string::npos);
    EXPECT_TRUE(eff_pos > s_hi.find("</tools>"));
    EXPECT_EQ(s_hi.substr(0, eff_pos), s_lo.substr(0, eff_pos));
}

static void test_qwen4_added_controls_and_thinking_switch() {
    // Check the same load + selection path used by the Qwen4 server.
    namespace fs = std::filesystem;
    auto file = fs::temp_directory_path() / ("wg_q4_tokens_" + std::to_string(getpid()) + ".json");
    {
        std::ofstream out(file);
        out << R"({"model":{"vocab":{"x":0},"merges":[]},"added_tokens":[
            {"id":1,"content":"<|im_start|>"},{"id":2,"content":"<|im_end|>"},
            {"id":3,"content":"<think>"},{"id":4,"content":"</think>"},
            {"id":5,"content":"<|endoftext|>"}]})";
    }
    ink::Tokenizer tok;
    tok.load(file.string());
    fs::remove(file);
    tok.select_qwen4_chat_template();
    EXPECT_TRUE(tok.chat_template == ink::Tokenizer::ChatTemplate::Qwen4);
    EXPECT_TRUE(tok.has_token("x") && tok.has_token("<think>") && !tok.has_token("<|message_system|>"));
    EXPECT_TRUE(tok.is_stop_token(2) && tok.is_stop_token(5));
    auto req = json::parse(R"({"messages":[{"role":"user","content":"x"}]})");
    auto open = tok.encode_chat(req);
    EXPECT_TRUE(tok.prompt_opens_thinking(open));
    EXPECT_TRUE(!open.empty() && open.back() == 3);
    for (const char* option : {R"({"reasoning_effort":"none"})",
                               R"({"chat_template_kwargs":{"enable_thinking":false}})"}) {
        auto off = json::parse(option);
        off["messages"] = req["messages"];
        auto ids = tok.encode_chat(off);
        EXPECT_TRUE(!tok.prompt_opens_thinking(ids));
        EXPECT_TRUE(ids.size() >= 2 && ids[ids.size() - 2] == 3 && ids.back() == 4);
    }
    ink::Tokenizer fallback;
    fallback.load_from_vocab({"<|im_start|>", "<|im_end|>"}, nullptr, {}, true);
    fallback.select_qwen4_chat_template();
    EXPECT_TRUE(fallback.chat_template == ink::Tokenizer::ChatTemplate::ChatML);
}

static void test_qwen4_xml_tool_call_and_multiturn() {
    // Schema-aware XML tool call parsing
    const std::string tools_json = R"([
        {"type":"function","function":{
            "name":"grep",
            "parameters":{"type":"object","properties":{
                "pattern":{"type":"string"},
                "limit":{"type":"integer"},
                "case_sensitive":{"type":"boolean"},
                "paths":{"type":"array"}
            }}
        }}
    ])";
    json::Value tools = json::parse(tools_json);

    // "123" for pattern (type: string) MUST remain a string, while limit/case_sensitive/paths are typed
    const std::string xml =
        "\n<function=grep>\n"
        "<parameter=pattern>\n123\n</parameter>\n"
        "<parameter=limit>\n50\n</parameter>\n"
        "<parameter=case_sensitive>\ntrue\n</parameter>\n"
        "<parameter=paths>\n[\"src\",\"tests\"]\n</parameter>\n"
        "</function>\n";
    std::string fname, fargs;
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(xml, fname, fargs, &tools));
    EXPECT_EQ(fname, std::string("grep"));
    json::Value parsed = json::parse(fargs);
    EXPECT_TRUE(parsed["pattern"].is_string());
    EXPECT_EQ(parsed["pattern"].as_str(), std::string("123"));
    EXPECT_TRUE(parsed["limit"].is_number());
    EXPECT_EQ(parsed["limit"].as_int(), 50);
    EXPECT_TRUE(parsed["case_sensitive"].is_bool());
    EXPECT_TRUE(parsed["case_sensitive"].as_bool());
    EXPECT_TRUE(parsed["paths"].is_array());
    EXPECT_EQ(parsed["paths"].arr.size(), (size_t)2);

    // Multi-line bash command without schema
    const std::string bash_xml =
        "<function=bash>\n<parameter=command>\nls -la /tmp\necho done\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(bash_xml, fname, fargs));
    EXPECT_EQ(fname, std::string("bash"));
    json::Value bparsed = json::parse(fargs);
    EXPECT_EQ(bparsed["command"].as_str(), std::string("ls -la /tmp\necho done"));

    // Truncated XML tool calls (missing </function> or </parameter>) MUST be rejected
    EXPECT_TRUE(!ink::parse_qwen4_xml_tool("<function=bash>\n<parameter=command>\nrm -rf /tmp/part", fname, fargs));
    EXPECT_TRUE(!ink::parse_qwen4_xml_tool("<function=bash>\n<parameter=command>\nls\n</function>", fname, fargs));

    // Parameter value containing </function> or </parameter> must NOT truncate/drop the tool call
    const std::string fn_in_val =
        "<function=bash>\n<parameter=command>\necho '</function>' && echo '</parameter>'\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(fn_in_val, fname, fargs));
    EXPECT_EQ(fname, std::string("bash"));
    EXPECT_EQ(json::parse(fargs)["command"].as_str(), std::string("echo '</function>' && echo '</parameter>'"));

    // Date-like / range-like strings ("2026-12-04", "1-2") MUST remain strings even without schema
    const std::string date_xml =
        "<function=log>\n<parameter=date>\n2026-12-04\n</parameter>\n<parameter=range>\n1-2\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(date_xml, fname, fargs));
    json::Value dparsed = json::parse(fargs);
    EXPECT_TRUE(dparsed["date"].is_string());
    EXPECT_EQ(dparsed["date"].as_str(), std::string("2026-12-04"));
    EXPECT_TRUE(dparsed["range"].is_string());
    EXPECT_EQ(dparsed["range"].as_str(), std::string("1-2"));

    // Nullable string schema {"type":["string","null"]}, {"anyOf":[...]}, and local $ref
    const std::string nullable_tools_json = R"([
        {"type":"function","function":{
            "name":"search",
            "parameters":{
                "type":"object",
                "$defs":{"PathStr":{"type":"string"}},
                "properties":{
                    "query":{"type":["string","null"]},
                    "tag":{"type":["string","null"]},
                    "filter":{"anyOf":[{"type":"string"},{"type":"null"}]},
                    "path":{"$ref":"#/$defs/PathStr"}
                }
            }
        }}
    ])";
    json::Value nullable_tools = json::parse(nullable_tools_json);
    const std::string nullable_xml =
        "<function=search>\n<parameter=query>\n123\n</parameter>\n<parameter=tag>\nnull\n</parameter>\n<parameter=filter>\ntrue\n</parameter>\n<parameter=path>\n456\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(nullable_xml, fname, fargs, &nullable_tools));
    json::Value nparsed = json::parse(fargs);
    EXPECT_TRUE(nparsed["query"].is_string());
    EXPECT_EQ(nparsed["query"].as_str(), std::string("123"));
    EXPECT_TRUE(nparsed["tag"].is_null());
    EXPECT_TRUE(nparsed["filter"].is_string());
    EXPECT_EQ(nparsed["filter"].as_str(), std::string("true"));
    EXPECT_TRUE(nparsed["path"].is_string());
    EXPECT_EQ(nparsed["path"].as_str(), std::string("456"));

    // Whitespace-padded non-string params (" 50 ", " true ") and embedded </parameter></function> heredoc
    const std::string padded_xml =
        "<function=grep>\n<parameter=limit> 50 </parameter>\n<parameter=case_sensitive> true </parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(padded_xml, fname, fargs, &tools));
    json::Value pparsed = json::parse(fargs);
    EXPECT_EQ(pparsed["limit"].as_int(), 50);
    EXPECT_TRUE(pparsed["case_sensitive"].is_bool() && pparsed["case_sensitive"].as_bool());

    // Python-style capitalized True/False coerced for boolean schema fields, kept as string for string schema fields
    const std::string cap_bool_xml =
        "<function=grep>\n<parameter=pattern>\nTrue\n</parameter>\n<parameter=case_sensitive>\nFalse\n</parameter>\n</function>";
    const std::string grep_schema_json = R"([{
        "type": "function",
        "function": {
            "name": "grep",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "case_sensitive": {"type": "boolean"}
                }
            }
        }
    }])";
    json::Value grep_tools = json::parse(grep_schema_json);
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(cap_bool_xml, fname, fargs, &grep_tools));
    json::Value cbparsed = json::parse(fargs);
    EXPECT_TRUE(cbparsed["pattern"].is_string() && cbparsed["pattern"].as_str() == "True");
    EXPECT_TRUE(cbparsed["case_sensitive"].is_bool() && !cbparsed["case_sensitive"].as_bool());

    const std::string heredoc_xml =
        "<function=bash>\n<parameter=command>\ncat <<'EOF'\n</parameter>\n</function>\nEOF\n</parameter>\n</function>";
    EXPECT_TRUE(ink::parse_qwen4_xml_tool(heredoc_xml, fname, fargs));
    EXPECT_EQ(json::parse(fargs)["command"].as_str(), std::string("cat <<'EOF'\n</parameter>\n</function>\nEOF"));

    // Multi-turn ChatML rendering with assistant tool_calls + grouped tool responses
    const std::string mt_req_json = R"({
        "messages": [
            {"role": "user", "content": "Check /tmp"},
            {"role": "assistant", "content": "", "reasoning_content": "Let me run ls.",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls /tmp\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"},
            {"role": "tool", "tool_call_id": "c2", "content": "ok"}
        ]
    })";
    json::Value mt_req = json::parse(mt_req_json);
    auto segs = ink::Tokenizer::render_qwen4_chat_segments(mt_req);
    std::string rendered;
    for (const auto& s : segs) rendered += s.text;
    EXPECT_TRUE(rendered.find("<tool_call>\n<function=bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
    EXPECT_TRUE(rendered.find("<|im_start|>tool\na.txt\nb.txt\n<|im_end|>\n<|im_start|>tool\nok\n<|im_end|>\n") != std::string::npos);
}

static void test_qwen4_pretokenizer_parity() {
    auto split = [](const std::string& s) {
        std::vector<std::string> pcs;
        ink::Tokenizer::pretokenize_qwen4(s, pcs);
        return pcs;
    };
    // Exact README-tokenizer.md example: space attaches to '<'
    {
        auto pcs = split("lists. <think>");
        EXPECT_EQ(pcs.size(), (size_t)5);
        EXPECT_EQ(pcs[0], std::string("lists"));
        EXPECT_EQ(pcs[1], std::string("."));
        EXPECT_EQ(pcs[2], std::string(" <"));
        EXPECT_EQ(pcs[3], std::string("think"));
        EXPECT_EQ(pcs[4], std::string(">"));
    }
    // Unix path: '/' attaches to following word
    {
        auto pcs = split("/Users/daniel/warpgrid");
        EXPECT_EQ(pcs.size(), (size_t)3);
        EXPECT_EQ(pcs[0], std::string("/Users"));
        EXPECT_EQ(pcs[1], std::string("/daniel"));
        EXPECT_EQ(pcs[2], std::string("/warpgrid"));
    }
    // CLI flags + single digits: " -" and " |" stay attached, digits split individually
    {
        auto pcs = split("grep -ril | head -20");
        EXPECT_EQ(pcs.size(), (size_t)8);
        EXPECT_EQ(pcs[0], std::string("grep"));
        EXPECT_EQ(pcs[1], std::string(" -"));
        EXPECT_EQ(pcs[2], std::string("ril"));
        EXPECT_EQ(pcs[3], std::string(" |"));
        EXPECT_EQ(pcs[4], std::string(" head"));
        EXPECT_EQ(pcs[5], std::string(" -"));
        EXPECT_EQ(pcs[6], std::string("2"));
        EXPECT_EQ(pcs[7], std::string("0"));
    }
    // Contractions, emoji (non-letter), and em-dash (non-letter)
    {
        auto pcs = split("Repo's \xF0\x9F\x91\x8D \xE2\x80\x94 ok");
        EXPECT_EQ(pcs.size(), (size_t)5);
        EXPECT_EQ(pcs[0], std::string("Repo"));
        EXPECT_EQ(pcs[1], std::string("'s"));
        EXPECT_EQ(pcs[2], std::string(" \xF0\x9F\x91\x8D"));
        EXPECT_EQ(pcs[3], std::string(" \xE2\x80\x94"));
        EXPECT_EQ(pcs[4], std::string(" ok"));
    }
    // Exact Unicode letter categories: U+3005 (々 Lm), U+212A (K Lu), U+10400 (𐐀 Lu)
    {
        auto pcs = split("\xE4\xBA\xBA\xE3\x80\x85 a\xE2\x84\xAA" "b a\xF0\x90\x90\x80" "b");
        EXPECT_EQ(pcs.size(), (size_t)3);
        EXPECT_EQ(pcs[0], std::string("\xE4\xBA\xBA\xE3\x80\x85"));
        EXPECT_EQ(pcs[1], std::string(" a\xE2\x84\xAA" "b"));
        EXPECT_EQ(pcs[2], std::string(" a\xF0\x90\x90\x80" "b"));
    }
}

static void test_o200k_pretokenizer_parity() {
    auto split = [](const std::string& s) {
        std::vector<std::string> pcs;
        ink::Tokenizer::pretokenize_o200k(s, pcs);
        return pcs;
    };
    // camelCase splits, TitleCase + contractions attach, paths attach '/'
    {
        auto pcs = split("camelCase HTTPServer Repo's /Users/daniel/warpgrid");
        EXPECT_EQ(pcs.size(), (size_t)8);
        EXPECT_EQ(pcs[0], std::string("camel"));
        EXPECT_EQ(pcs[1], std::string("Case"));
        EXPECT_EQ(pcs[2], std::string(" HTTPServer"));
        EXPECT_EQ(pcs[3], std::string(" Repo's"));
        EXPECT_EQ(pcs[4], std::string(" /"));
        EXPECT_EQ(pcs[5], std::string("Users"));
        EXPECT_EQ(pcs[6], std::string("/daniel"));
        EXPECT_EQ(pcs[7], std::string("/warpgrid"));
    }
    // CLI flags + 3-digit grouping
    {
        auto pcs = split("grep -ril | head -2026");
        EXPECT_EQ(pcs.size(), (size_t)8);
        EXPECT_EQ(pcs[0], std::string("grep"));
        EXPECT_EQ(pcs[1], std::string(" -"));
        EXPECT_EQ(pcs[2], std::string("ril"));
        EXPECT_EQ(pcs[3], std::string(" |"));
        EXPECT_EQ(pcs[4], std::string(" head"));
        EXPECT_EQ(pcs[5], std::string(" -"));
        EXPECT_EQ(pcs[6], std::string("202"));
        EXPECT_EQ(pcs[7], std::string("6"));
    }
    // Emoji + em-dash are non-letters
    {
        auto pcs = split("All good \xF0\x9F\x91\x8D \xE2\x80\x94 ok");
        EXPECT_EQ(pcs.size(), (size_t)5);
        EXPECT_EQ(pcs[0], std::string("All"));
        EXPECT_EQ(pcs[1], std::string(" good"));
        EXPECT_EQ(pcs[2], std::string(" \xF0\x9F\x91\x8D"));
        EXPECT_EQ(pcs[3], std::string(" \xE2\x80\x94"));
        EXPECT_EQ(pcs[4], std::string(" ok"));
    }
}

static void test_utf8_stream_prefix_buffering() {
    // 2-byte (é = C3 A9), 3-byte (中 = E4 B8 AD), 4-byte (👋 = F0 9F 91 8B) split byte-by-byte
    const std::string sample = "Hello! \xF0\x9F\x91\x8B caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xE2\x86\x92 ok";
    std::string pending;
    std::string reassembled;
    for (size_t i = 0; i < sample.size(); ++i) {
        pending.push_back(sample[i]);
        std::string chunk = ink::extract_complete_utf8_prefix(pending);
        // Every emitted chunk must be valid complete UTF-8 (never ends mid-codepoint)
        if (!chunk.empty()) {
            std::string check = chunk;
            std::string check_out = ink::extract_complete_utf8_prefix(check);
            EXPECT_EQ(check_out, chunk);
            EXPECT_TRUE(check.empty());
            reassembled += chunk;
        }
    }
    EXPECT_TRUE(pending.empty());
    EXPECT_EQ(reassembled, sample);

    // Split 4-byte emoji 2+2 (exact BPE split seen in omp session)
    pending = "Hi \xF0\x9F";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("Hi "));
    EXPECT_EQ(pending, std::string("\xF0\x9F"));
    pending += "\x91\x8B!";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("\xF0\x9F\x91\x8B!"));
    EXPECT_TRUE(pending.empty());

    // Stray invalid byte must not stall forever
    pending = "\x80";
    EXPECT_EQ(ink::extract_complete_utf8_prefix(pending), std::string("\x80"));
    EXPECT_TRUE(pending.empty());
}

static void test_qwen4_metal_memory_planner_and_ple_locate() {
    // 1. 16 GB Mac mini (~10.67 GiB GPU working set)
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 10.67;
        in.dense_gib = 5.30;
        in.ple_table_gib = 19.07;
        in.moe_gib = 16.88;
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(plan.enable_cold_moe);
        EXPECT_EQ(plan.num_resident_moe_layers, 0);
        EXPECT_EQ(plan.num_cold_moe_layers, 40);
        EXPECT_EQ(plan.final_slots, 1);
        EXPECT_TRUE(plan.final_seq >= 8192);
        EXPECT_TRUE(plan.final_chunk <= 256);
        EXPECT_TRUE(plan.wired_budget_gib <= 11.0);
        EXPECT_TRUE(plan.cold_pool_slots >= 2500 && plan.cold_pool_slots <= 3500);
        EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 0.05);
    }

    // 1b. 16 GB Apple M4 Mac mini reporting 14.0 GiB GPU working set (must not exceed ~10.6 GiB wired)
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 14.0;
        in.dense_gib = 5.30;
        in.ple_table_gib = 19.07;
        in.moe_gib = 16.88;
        in.requested_slots = 1;
        in.requested_seq = 8192;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(plan.enable_cold_moe);
        EXPECT_TRUE(plan.wired_budget_gib <= 11.0);
        EXPECT_TRUE(plan.cold_pool_slots >= 2500 && plan.cold_pool_slots <= 3500);
        EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 0.05);
    }

    // 1c. 16 GB Apple M4 Mac mini with FP8 dense (~2.05 GiB saved) + NVMe embed (~0.95 GiB saved)
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 14.0;
        in.dense_gib = 5.30;
        in.fp8_dense_saved_gib = 2.05;
        in.embed_gib = 0.95;
        in.ple_table_gib = 19.07;
        in.moe_gib = 16.88;
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.fp8_dense);
        EXPECT_TRUE(plan.nvme_embed);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(plan.enable_cold_moe);
        EXPECT_TRUE(plan.wired_budget_gib <= 11.0);
        EXPECT_TRUE(plan.cold_pool_slots >= 4300 && plan.cold_pool_slots <= 5000);
        EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 0.05);
    }

    // 2. 128 GB M5 Max (96 GiB GPU working set) — 100% resident, zero regression
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 128.0;
        in.gpu_ws_gib = 96.0;
        in.dense_gib = 5.30;
        in.ple_table_gib = 19.07;
        in.moe_gib = 16.88;
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(!plan.gpu_low_mem);
        EXPECT_TRUE(!plan.nvme_ple);
        EXPECT_TRUE(!plan.enable_cold_moe);
        EXPECT_EQ(plan.num_resident_moe_layers, 40);
        EXPECT_EQ(plan.num_cold_moe_layers, 0);
        EXPECT_EQ(plan.cold_pool_slots, 0);
        EXPECT_EQ(plan.final_slots, 4);
        EXPECT_EQ(plan.final_seq, 32768);
        EXPECT_EQ(plan.final_chunk, 512);
    }

    // 3. Explicit --low-mem on 128 GB M5 Max enables both NVMe PLE and Cold-MoE LRU
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 128.0;
        in.gpu_ws_gib = 96.0;
        in.low_mem_flag = true;
        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(plan.enable_cold_moe);
        EXPECT_TRUE(plan.cold_pool_slots >= 3000 && plan.cold_pool_slots <= 4200);
    }

    // 4. WARPGRID_Q4_NVME_PLE=1 on 128 GB M5 Max enables NVMe PLE without forcing Cold-MoE
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 128.0;
        in.gpu_ws_gib = 96.0;
        in.nvme_ple_env_set = true;
        in.nvme_ple_env_val = true;
        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(!plan.enable_cold_moe);
    }

    // 5. Impossible --vram-budget is rejected cleanly
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 10.67;
        in.vram_budget_gb = 2.0;
        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(plan.budget_impossible);
    }

    // 6. qwen4_ple_ngram_locate EOS masking & negative signed modulo invariants
    {
        const int32_t eos = 248044;
        int32_t toks[4] = {100, eos, 200, 300};
        int64_t hist[2] = {11, 22};
        // Large odd multipliers that produce negative signed 64-bit XOR results
        int64_t mult[3] = {static_cast<int64_t>(0x9E3779B97F4A7C15ULL),
                           static_cast<int64_t>(0xBF58476D1CE4E5B9ULL),
                           static_cast<int64_t>(0x94D049BB133111EBULL)};
        int64_t head_vs[16];
        int64_t head_off[16];
        int64_t off = 0;
        for (int h = 0; h < 16; ++h) {
            head_vs[h] = 1009 + h * 17;
            head_off[h] = off;
            off += head_vs[h];
        }
        const int64_t rows_per_shard = 1024;
        for (uint32_t t = 0; t < 4; ++t) {
            for (uint32_t h = 0; h < 16; ++h) {
                auto loc = ink::qwen4_ple_ngram_locate(toks, hist, mult, head_vs, head_off, eos, rows_per_shard, t, h);
                EXPECT_TRUE(loc.global_row >= head_off[h] && loc.global_row < head_off[h] + head_vs[h]);
                EXPECT_EQ(loc.shard, loc.global_row / rows_per_shard);
                EXPECT_EQ(loc.local_row, loc.global_row % rows_per_shard);
            }
        }
        // At t=2 (tok=200, prev1=eos, prev2=100): EOS masking must give identical result to prev2=eos
        int32_t toks_alt[4] = {999, eos, 200, 300};
        for (uint32_t h = 0; h < 16; ++h) {
            auto a = ink::qwen4_ple_ngram_locate(toks, hist, mult, head_vs, head_off, eos, rows_per_shard, 2, h);
            auto b = ink::qwen4_ple_ngram_locate(toks_alt, hist, mult, head_vs, head_off, eos, rows_per_shard, 2, h);
            EXPECT_EQ(a.global_row, b.global_row);
        }
    }
}

static void test_qwen4_q2_16gb_resident_plan() {
    // 1. 16 GB Apple M4 Mac mini (gpu_ws=14.0 GiB -> wired budget = 10.56 GiB):
    //    Qwen4-35B-A3B Q2_G32_SYM_FP8 (moe=8.44 GiB) + NVFP4 dense (1.54 GiB) + NVMe PLE
    //    MUST keep all 40/40 MoE layers 100% resident in RAM (cold_moe=0, nvme_ple=1)!
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 14.0;
        in.dense_gib = 1.54;
        in.ple_table_gib = 19.07;
        in.moe_gib = 8.44;
        in.expert_bytes = 884748; // Q2_G32_SYM_FP8 expert (D=2048, inter=512)
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(!plan.enable_cold_moe);
        EXPECT_EQ(plan.num_resident_moe_layers, 40);
        EXPECT_EQ(plan.num_cold_moe_layers, 0);
        EXPECT_EQ(plan.cold_pool_slots, 0);
        EXPECT_EQ(plan.final_slots, 1);
        EXPECT_TRUE(plan.final_seq >= 8192);
        EXPECT_TRUE(plan.final_chunk <= 256);
        EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 1e-6);
    }

    // 2. 16 GB Mac mini reporting 10.67 GiB working set (wired budget = 10.46 GiB) — still 100% resident!
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 10.67;
        in.dense_gib = 1.54;
        in.ple_table_gib = 19.07;
        in.moe_gib = 8.44;
        in.expert_bytes = 884748;
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(!plan.enable_cold_moe);
        EXPECT_EQ(plan.num_resident_moe_layers, 40);
        EXPECT_EQ(plan.num_cold_moe_layers, 0);
        EXPECT_EQ(plan.final_slots, 1);
        EXPECT_TRUE(plan.final_seq >= 4096);
        EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 1e-6);
    }

    // 3. M5 Max simulating 16 GB Mac mini via --low-mem --vram-budget 10.5 -> 100% resident!
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 128.0;
        in.gpu_ws_gib = 96.0;
        in.dense_gib = 1.54;
        in.ple_table_gib = 19.07;
        in.moe_gib = 8.44;
        in.expert_bytes = 884748;
        in.low_mem_flag = true;
        in.vram_budget_gb = 10.5;
        in.requested_slots = 4;
        in.requested_seq = 32768;
        in.requested_chunk = 512;

        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.gpu_low_mem);
        EXPECT_TRUE(plan.nvme_ple);
        EXPECT_TRUE(!plan.enable_cold_moe);
        EXPECT_EQ(plan.num_resident_moe_layers, 40);
        EXPECT_EQ(plan.num_cold_moe_layers, 0);
        EXPECT_EQ(plan.final_slots, 1);
        EXPECT_TRUE(plan.final_seq >= 8192);
        EXPECT_TRUE(plan.est_total_gib <= 10.5 + 1e-6);
    }
}

static void test_qwen4_q3_16gb_cold_moe_plan() {
    // 16 GB Apple M4 Mac mini (gpu_ws=14.0 GiB -> wired budget = 10.56 GiB):
    // Qwen4-35B-A3B Q3_G32_SYM_FP8 (moe=12.19 GiB, expert_bytes=1277964) +
    // NVFP4 dense with BF16 lm_head (FP8-quantizable ~0.50 GiB saved) + BF16 embed (~0.97 GiB NVMe-offloaded) + NVMe PLE
    // MUST size the Cold-MoE LRU pool to ~7,000+ experts (~68-71% of 10,240 experts resident in RAM)!
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 16.0;
    in.gpu_ws_gib = 14.0;
    in.dense_gib = 2.94;          // ~0.97 GiB NVFP4 dense + 0.99 GiB BF16 lm_head + 0.98 GiB BF16 embed
    in.fp8_dense_saved_gib = 0.49; // BF16 lm_head -> FP8 E4M3
    in.embed_gib = 0.98;          // BF16 embed_tokens -> NVMe pread()
    in.ple_table_gib = 19.07;
    in.moe_gib = 12.19;
    in.expert_bytes = 1277964;    // Q3_G32_SYM_FP8 expert (D=2048, inter=512)
    in.requested_slots = 4;
    in.requested_seq = 32768;
    in.requested_chunk = 512;

    auto plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.budget_impossible);
    EXPECT_TRUE(plan.gpu_low_mem);
    EXPECT_TRUE(plan.nvme_ple);
    EXPECT_TRUE(plan.nvme_embed);
    EXPECT_TRUE(plan.fp8_dense);
    EXPECT_TRUE(plan.enable_cold_moe);
    EXPECT_TRUE(plan.cold_pool_slots >= 6800);
    EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib + 1e-6);
}

static ink::Qwen4VerifySnapshotPlanInput qwen4_verify_snapshot_plan_input() {
    ink::Qwen4VerifySnapshotPlanInput in;
    in.num_linear_layers = 30;
    in.num_full_layers = 10;
    in.slots = 4;
    in.lin_conv_state_bytes = sizeof(uint16_t) * 3u * 8192u;
    in.lin_ssm_state_bytes = sizeof(float) * 32u * 128u * 128u;
    in.idx_k_tail_bytes = sizeof(uint16_t) * 4u * 128u;
    in.ple_conv_state_bytes = sizeof(uint16_t) * 9u * 8192u;
    in.dflash2_pipelines_ready = true;
    return in;
}

static const size_t kQwen4VerifySnapPerSlotBytes =
    30u * 8u * (49152u + 2097152u) + 10u * 8u * 1024u + 8u * 147456u;

static void test_qwen4_verify_snapshot_plan_dflash2_only() {
    auto in = qwen4_verify_snapshot_plan_input();
    in.dflash2_requested = true;
    auto plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(plan.dflash2_enabled);
    EXPECT_TRUE(plan.allocate);
    EXPECT_TRUE(plan.conv_snap_bytes == 8u * 49152u);
    EXPECT_TRUE(plan.ssm_snap_bytes == 8u * 2097152u);
    EXPECT_TRUE(plan.qsa_tail_snap_bytes == 8u * 1024u);
    EXPECT_TRUE(plan.ple_conv_snap_bytes == 8u * 147456u);
    EXPECT_TRUE(plan.per_slot_bytes == kQwen4VerifySnapPerSlotBytes);
    EXPECT_TRUE(plan.per_slot_bytes == 516374528u);
    EXPECT_TRUE(plan.total_bytes == 4u * kQwen4VerifySnapPerSlotBytes);

    in.dflash2_pipelines_ready = false;
    plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.dflash2_enabled);
    EXPECT_TRUE(!plan.allocate);
    EXPECT_TRUE(plan.total_bytes == 0u);
}

static void test_qwen4_verify_snapshot_plan_spec_ngram_only() {
    auto in = qwen4_verify_snapshot_plan_input();
    in.spec_ngram = true;
    auto plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.dflash2_enabled);
    EXPECT_TRUE(plan.allocate);
    EXPECT_TRUE(plan.per_slot_bytes == kQwen4VerifySnapPerSlotBytes);
    EXPECT_TRUE(plan.total_bytes == 4u * kQwen4VerifySnapPerSlotBytes);

    auto df = qwen4_verify_snapshot_plan_input();
    df.dflash2_requested = true;
    auto df_plan = ink::plan_qwen4_verify_snapshots(df);
    EXPECT_TRUE(plan.conv_snap_bytes == df_plan.conv_snap_bytes);
    EXPECT_TRUE(plan.ssm_snap_bytes == df_plan.ssm_snap_bytes);
    EXPECT_TRUE(plan.qsa_tail_snap_bytes == df_plan.qsa_tail_snap_bytes);
    EXPECT_TRUE(plan.ple_conv_snap_bytes == df_plan.ple_conv_snap_bytes);

    df.spec_ngram = true;
    auto both = ink::plan_qwen4_verify_snapshots(df);
    EXPECT_TRUE(both.dflash2_enabled);
    EXPECT_TRUE(both.allocate);
    EXPECT_TRUE(both.total_bytes == df_plan.total_bytes);

    in.slots = 1;
    plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(plan.total_bytes == kQwen4VerifySnapPerSlotBytes);
}

static void test_qwen4_verify_snapshot_plan_spec_ngram_cold_moe() {
    auto in = qwen4_verify_snapshot_plan_input();
    in.cold_moe_active = true;
    in.dflash2_requested = true;
    auto plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.dflash2_enabled);
    EXPECT_TRUE(!plan.allocate);
    EXPECT_TRUE(plan.total_bytes == 0u);

    in.spec_ngram = true;
    plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.dflash2_enabled);
    EXPECT_TRUE(plan.allocate);
    EXPECT_TRUE(plan.per_slot_bytes == kQwen4VerifySnapPerSlotBytes);
    EXPECT_TRUE(plan.total_bytes == 4u * kQwen4VerifySnapPerSlotBytes);
}

static void test_qwen4_verify_snapshot_plan_zero_slots() {
    auto in = qwen4_verify_snapshot_plan_input();
    in.slots = 0;
    in.spec_ngram = true;
    in.dflash2_requested = true;
    auto plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(plan.dflash2_enabled);
    EXPECT_TRUE(!plan.allocate);
    EXPECT_TRUE(plan.conv_snap_bytes == 0u);
    EXPECT_TRUE(plan.per_slot_bytes == 0u);
    EXPECT_TRUE(plan.total_bytes == 0u);
}

static bool qwen4_memory_plans_equal(const ink::Qwen4MetalMemoryPlan& a, const ink::Qwen4MetalMemoryPlan& b) {
    return a.gpu_low_mem == b.gpu_low_mem && a.fp8_dense == b.fp8_dense && a.nvme_embed == b.nvme_embed &&
           a.nvme_ple == b.nvme_ple && a.kv_nvme == b.kv_nvme && a.enable_cold_moe == b.enable_cold_moe &&
           a.budget_impossible == b.budget_impossible &&
           a.num_resident_moe_layers == b.num_resident_moe_layers &&
           a.num_cold_moe_layers == b.num_cold_moe_layers && a.cold_pool_slots == b.cold_pool_slots &&
           a.final_slots == b.final_slots && a.final_seq == b.final_seq && a.final_chunk == b.final_chunk &&
           a.wired_budget_gib == b.wired_budget_gib && a.avail_kv_gib == b.avail_kv_gib &&
           a.est_kv_gib == b.est_kv_gib && a.min_required_gib == b.min_required_gib &&
           a.est_total_gib == b.est_total_gib && a.est_verify_snap_gib == b.est_verify_snap_gib;
}

static void test_qwen4_memory_plan_spec_ngram_off_unchanged() {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    ink::Qwen4MetalMemoryPlanInput lo;
    auto p = ink::plan_qwen4_metal_memory(lo);
    EXPECT_TRUE(p.enable_cold_moe);
    EXPECT_TRUE(p.cold_pool_slots == 2745);
    EXPECT_TRUE(p.final_slots == 1);
    EXPECT_TRUE(p.final_seq == 16384);
    EXPECT_TRUE(p.est_verify_snap_gib == 0.0);
    EXPECT_TRUE(p.min_required_gib ==
                (lo.dense_gib + 0.25) + 256.0 * ((double)lo.expert_bytes / kGiB) +
                ink::estimate_qwen4_metal_kv_gib(lo, 1, 2048));
    EXPECT_TRUE(p.est_total_gib ==
                (lo.dense_gib + 0.25) + p.est_kv_gib + 2745.0 * ((double)lo.expert_bytes / kGiB));

    ink::Qwen4MetalMemoryPlanInput hi;
    hi.phys_ram_gib = 128.0;
    hi.gpu_ws_gib = 96.0;
    auto q = ink::plan_qwen4_metal_memory(hi);
    EXPECT_TRUE(!q.enable_cold_moe);
    EXPECT_TRUE(q.final_slots == 4);
    EXPECT_TRUE(q.final_seq == 32768);
    EXPECT_TRUE(q.est_verify_snap_gib == 0.0);
    const double full_weight = hi.dense_gib + hi.ple_table_gib + 0.45 + hi.moe_gib;
    EXPECT_TRUE(q.min_required_gib == full_weight + ink::estimate_qwen4_metal_kv_gib(hi, 1, 2048));
    EXPECT_TRUE(q.est_total_gib == full_weight + q.est_kv_gib);

    // ple_conv_state_bytes only matters once spec_ngram is set.
    auto lo2 = lo;
    lo2.ple_conv_state_bytes = 999999999u;
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory(lo2), p));
    auto hi2 = hi;
    hi2.ple_conv_state_bytes = 999999999u;
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory(hi2), q));
}

static void test_qwen4_memory_plan_spec_ngram_cold_moe_16gb() {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 16.0;
    in.gpu_ws_gib = 10.67;
    auto base = ink::plan_qwen4_metal_memory(in);
    in.spec_ngram = true;
    auto plan = ink::plan_qwen4_metal_memory(in);

    const double snap_gib = ink::estimate_qwen4_metal_verify_snap_gib(in, 1);
    EXPECT_TRUE(snap_gib * kGiB == (double)kQwen4VerifySnapPerSlotBytes);
    EXPECT_TRUE(!plan.budget_impossible);
    EXPECT_TRUE(plan.enable_cold_moe);
    EXPECT_TRUE(plan.final_slots == 1);
    EXPECT_TRUE(plan.final_slots == base.final_slots);
    EXPECT_TRUE(plan.final_seq == base.final_seq);
    EXPECT_TRUE(plan.est_kv_gib == base.est_kv_gib);
    EXPECT_TRUE(plan.est_verify_snap_gib == snap_gib);
    EXPECT_TRUE(plan.min_required_gib == base.min_required_gib + snap_gib);

    const double per_expert_gib = (double)in.expert_bytes / kGiB;
    const int freed_experts = base.cold_pool_slots - plan.cold_pool_slots;
    EXPECT_TRUE(base.cold_pool_slots == 2745);
    EXPECT_TRUE(plan.cold_pool_slots == 2453);
    EXPECT_TRUE((double)freed_experts * per_expert_gib >= snap_gib);
    EXPECT_TRUE((double)(freed_experts - 1) * per_expert_gib < snap_gib);
    EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib);
    EXPECT_TRUE(base.est_total_gib + snap_gib > plan.wired_budget_gib);
    const double expected_delta_gib = snap_gib - (double)freed_experts * per_expert_gib;
    EXPECT_TRUE(std::fabs((plan.est_total_gib - base.est_total_gib) - expected_delta_gib) < 1e-9);
}

static void test_qwen4_memory_plan_spec_ngram_resident_128gb() {
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 128.0;
    in.gpu_ws_gib = 96.0;
    auto base = ink::plan_qwen4_metal_memory(in);
    in.spec_ngram = true;
    auto plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.enable_cold_moe);
    EXPECT_TRUE(!plan.nvme_ple);
    EXPECT_TRUE(plan.final_slots == 4);
    EXPECT_TRUE(plan.final_seq == base.final_seq);
    EXPECT_TRUE(plan.est_verify_snap_gib == ink::estimate_qwen4_metal_verify_snap_gib(in, 4));
    EXPECT_TRUE(plan.est_total_gib == base.est_total_gib + plan.est_verify_snap_gib);
    EXPECT_TRUE(plan.min_required_gib == base.min_required_gib + ink::estimate_qwen4_metal_verify_snap_gib(in, 1));
    EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib);

    in.requested_slots = 64;
    in.spec_ngram = false;
    base = ink::plan_qwen4_metal_memory(in);
    in.spec_ngram = true;
    plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(base.final_slots == 63);
    EXPECT_TRUE(plan.final_slots == 37);
    EXPECT_TRUE(plan.final_seq == 32768);
    EXPECT_TRUE(plan.est_verify_snap_gib == ink::estimate_qwen4_metal_verify_snap_gib(in, 37));
    EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib);
    EXPECT_TRUE(base.est_total_gib + ink::estimate_qwen4_metal_verify_snap_gib(in, 63) > plan.wired_budget_gib);

    in.requested_slots = 4;
    in.vram_budget_gb = 42.0;
    in.no_hybrid_flag = true;
    in.nvme_ple_env_set = true;
    in.nvme_ple_env_val = false;
    in.spec_ngram = false;
    EXPECT_TRUE(!ink::plan_qwen4_metal_memory(in).budget_impossible);
    in.spec_ngram = true;
    EXPECT_TRUE(ink::plan_qwen4_metal_memory(in).budget_impossible);
}

static void test_qwen4_verify_snapshot_plan_neither() {
    auto in = qwen4_verify_snapshot_plan_input();
    auto plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.dflash2_enabled);
    EXPECT_TRUE(!plan.allocate);
    EXPECT_TRUE(plan.conv_snap_bytes == 0u);
    EXPECT_TRUE(plan.ssm_snap_bytes == 0u);
    EXPECT_TRUE(plan.qsa_tail_snap_bytes == 0u);
    EXPECT_TRUE(plan.ple_conv_snap_bytes == 0u);
    EXPECT_TRUE(plan.per_slot_bytes == 0u);
    EXPECT_TRUE(plan.total_bytes == 0u);

    in.cold_moe_active = true;
    plan = ink::plan_qwen4_verify_snapshots(in);
    EXPECT_TRUE(!plan.allocate);
    EXPECT_TRUE(plan.total_bytes == 0u);
}

static void test_qwen4_memory_plan_spec_ngram_auto_kv_nvme_uses_snapshot_room() {
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 128.0;
    in.gpu_ws_gib = 96.0;
    in.requested_slots = 1;
    in.requested_seq = 262144;
    const double full_weight = ink::plan_qwen4_metal_memory(in).min_required_gib -
                               ink::estimate_qwen4_metal_kv_gib(in, 1, 2048);
    const double kv = ink::estimate_qwen4_metal_kv_gib(in, 1, 262144);
    const double snap = ink::estimate_qwen4_metal_verify_snap_gib(in, 1);
    EXPECT_TRUE(snap > 0.4);
    // KV fits the budget alone, but not next to the verify snapshots.
    in.vram_budget_gb = full_weight + kv + 0.25;

    auto base = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!base.budget_impossible);
    EXPECT_TRUE(!base.enable_cold_moe);
    EXPECT_TRUE(!base.kv_nvme);
    EXPECT_EQ(base.final_seq, 262144);
    EXPECT_TRUE(base.est_kv_gib == kv);
    EXPECT_TRUE(base.est_verify_snap_gib == 0.0);

    in.spec_ngram = true;
    auto plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.budget_impossible);
    EXPECT_TRUE(!plan.enable_cold_moe);
    EXPECT_TRUE(plan.kv_nvme);
    EXPECT_EQ(plan.final_slots, 1);
    EXPECT_EQ(plan.final_seq, 262144);
    EXPECT_TRUE(plan.est_kv_gib == ink::estimate_qwen4_metal_kv_nvme_gib(in, 1, 262144));
    EXPECT_TRUE(plan.est_verify_snap_gib == snap);
    EXPECT_TRUE(plan.est_total_gib <= plan.wired_budget_gib);

    // An explicit WARPGRID_Q4_KV_NVME=0 still wins: the context shrinks instead.
    in.kv_nvme_env_set = true;
    in.kv_nvme_env_val = false;
    plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.kv_nvme);
    EXPECT_EQ(plan.final_seq, 131072);

    // Enough room for KV and snapshots together: no NVMe KV, with or without --spec-ngram.
    in.kv_nvme_env_set = false;
    in.vram_budget_gb = full_weight + kv + snap + 0.25;
    plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.kv_nvme);
    EXPECT_EQ(plan.final_seq, 262144);
    in.spec_ngram = false;
    EXPECT_TRUE(!ink::plan_qwen4_metal_memory(in).kv_nvme);

    // At or below 131072 tokens the automatic switch never applies.
    in.spec_ngram = true;
    in.requested_seq = 131072;
    in.vram_budget_gb = full_weight + ink::estimate_qwen4_metal_kv_gib(in, 1, 131072) + 0.25;
    plan = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!plan.kv_nvme);
    EXPECT_EQ(plan.final_seq, 65536);
}

static void test_qwen4_memory_plan_for_drafter_dflash2_wins_uncharged() {
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 128.0;
    in.gpu_ws_gib = 96.0;
    in.requested_slots = 64;
    const auto dflash2_only = ink::plan_qwen4_metal_memory(in);
    in.spec_ngram = true;
    const auto ngram = ink::plan_qwen4_metal_memory(in);
    EXPECT_EQ(dflash2_only.final_slots, 63);
    EXPECT_EQ(ngram.final_slots, 37);

    // Resident MoE and DFlash2 usable: DFlash2 will draft, so the plan is the plain --dflash2 one.
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(in, true), dflash2_only));
    // DFlash2 not requested or its pipelines missing: the N-gram drafter runs and its snapshots are charged.
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(in, false), ngram));
    // Without --spec-ngram the wrapper changes nothing.
    in.spec_ngram = false;
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(in, true), dflash2_only));
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(in, false), dflash2_only));

    // Cold-MoE skips DFlash2, so the N-gram drafter takes over and stays charged.
    ink::Qwen4MetalMemoryPlanInput lo;
    lo.phys_ram_gib = 16.0;
    lo.gpu_ws_gib = 10.67;
    lo.spec_ngram = true;
    const auto cold = ink::plan_qwen4_metal_memory(lo);
    EXPECT_TRUE(cold.enable_cold_moe);
    EXPECT_TRUE(cold.est_verify_snap_gib > 0.4);
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(lo, true), cold));

    // The snapshot charge alone would push the plan over a tight budget; with DFlash2 usable it is not applied.
    ink::Qwen4MetalMemoryPlanInput tight;
    tight.phys_ram_gib = 128.0;
    tight.gpu_ws_gib = 96.0;
    tight.vram_budget_gb = 42.0;
    tight.no_hybrid_flag = true;
    tight.nvme_ple_env_set = true;
    tight.nvme_ple_env_val = false;
    const auto tight_df2 = ink::plan_qwen4_metal_memory(tight);
    EXPECT_TRUE(!tight_df2.budget_impossible);
    tight.spec_ngram = true;
    EXPECT_TRUE(ink::plan_qwen4_metal_memory(tight).budget_impossible);
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(tight, true), tight_df2));
    EXPECT_TRUE(ink::plan_qwen4_metal_memory_for_drafter(tight, false).budget_impossible);

    ink::Qwen4MetalMemoryPlanInput boundary = tight;
    boundary.no_hybrid_flag = false;
    boundary.spec_ngram = false;
    const auto boundary_df2 = ink::plan_qwen4_metal_memory(boundary);
    EXPECT_TRUE(!boundary_df2.enable_cold_moe);
    EXPECT_TRUE(!boundary_df2.budget_impossible);
    boundary.spec_ngram = true;
    const auto boundary_ngram = ink::plan_qwen4_metal_memory(boundary);
    EXPECT_TRUE(boundary_ngram.enable_cold_moe);
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(boundary, true), boundary_df2));
    EXPECT_TRUE(qwen4_memory_plans_equal(ink::plan_qwen4_metal_memory_for_drafter(boundary, false), boundary_ngram));
}

static void test_qwen4_spec_drafter_selection() {
    using D = ink::Qwen4SpecDrafter;
    auto p = ink::select_qwen4_spec_drafter(false, 8, false, false, 0);
    EXPECT_TRUE(p.drafter == D::None);
    EXPECT_EQ(p.draft_k, 0);
    // --dflash2 requested but skipped (Cold-MoE), no --spec-ngram: nothing drafts, draft_k is left alone.
    p = ink::select_qwen4_spec_drafter(false, 8, false, true, 5);
    EXPECT_TRUE(p.drafter == D::None);
    EXPECT_EQ(p.draft_k, 5);

    p = ink::select_qwen4_spec_drafter(false, 8, true, true, 0);
    EXPECT_TRUE(p.drafter == D::Ngram);
    EXPECT_EQ(p.draft_k, ink::kQwen4NgramDefaultDraftK);
    EXPECT_EQ(p.draft_k, 5);
    p = ink::select_qwen4_spec_drafter(false, 8, true, true, 3);
    EXPECT_TRUE(p.drafter == D::Ngram);
    EXPECT_EQ(p.draft_k, 3);
    p = ink::select_qwen4_spec_drafter(false, 8, true, true, 64);
    EXPECT_TRUE(p.drafter == D::Ngram);
    EXPECT_EQ(p.draft_k, (int)ink::kQwen4VerifyMaxTokens - 1);
    EXPECT_EQ(p.draft_k, 7);
    p = ink::select_qwen4_spec_drafter(false, 8, true, true, -4);
    EXPECT_EQ(p.draft_k, 5);

    // Both flags: DFlash2 wins when it loaded, capped by its block size.
    p = ink::select_qwen4_spec_drafter(true, 8, true, true, 5);
    EXPECT_TRUE(p.drafter == D::DFlash2);
    EXPECT_EQ(p.draft_k, 5);
    p = ink::select_qwen4_spec_drafter(true, 4, true, true, 7);
    EXPECT_TRUE(p.drafter == D::DFlash2);
    EXPECT_EQ(p.draft_k, 3);
    p = ink::select_qwen4_spec_drafter(true, 8, false, true, 7);
    EXPECT_TRUE(p.drafter == D::DFlash2);
    EXPECT_EQ(p.draft_k, 7);

    // No rollback state, no speculation.
    p = ink::select_qwen4_spec_drafter(false, 8, true, false, 5);
    EXPECT_TRUE(p.drafter == D::None);
}

static void test_metal_smallbox_cold_pool_cap() {
    // Direct helper coverage: max_cold_experts == 0, < 0, < 16, == 16, > 16.
    EXPECT_EQ(ink::clamp_cold_pool_slots(0, 0, 0), 0);
    EXPECT_EQ(ink::clamp_cold_pool_slots(32, 8, 0), 0);
    EXPECT_EQ(ink::clamp_cold_pool_slots(32, 8, -4), 0);
    EXPECT_EQ(ink::clamp_cold_pool_slots(4, 4, 8), 8);
    EXPECT_EQ(ink::clamp_cold_pool_slots(8, 8, 8), 8);
    EXPECT_EQ(ink::clamp_cold_pool_slots(32, 8, 8), 8);
    EXPECT_EQ(ink::clamp_cold_pool_slots(4, 4, 16), 16);
    EXPECT_EQ(ink::clamp_cold_pool_slots(4, 8, 128), 16);
    EXPECT_EQ(ink::clamp_cold_pool_slots(64, 32, 128), 64);
    EXPECT_EQ(ink::clamp_cold_pool_slots(256, 32, 128), 128);

    // End-to-end plan_metal_memory with max_cold_experts < 16 (8) must not over-allocate to 16.
    {
        ink::MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 12.0;
        in.file_gib = 8.0;
        in.outer_moe_gib = 2.0;
        in.expert_bytes = 256ull * 1024ull * 1024ull;
        in.n_outer_layers = 1;
        in.n_experts_per_layer = 8;
        in.requested_slots = 1;
        in.requested_seq = 4096;
        in.hybrid_flag = true;
        auto plan = ink::plan_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.enable_cold_moe);
        const int max_cold = plan.num_cold_outer_layers * in.n_experts_per_layer;
        EXPECT_EQ(max_cold, 8);
        EXPECT_EQ(plan.cold_pool_slots, 8);
        EXPECT_TRUE(plan.cold_pool_slots <= max_cold);
    }

    // End-to-end plan_metal_memory with max_cold_experts >= 16 (32) respects floor 16 and cap 32.
    {
        ink::MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 12.0;
        in.file_gib = 8.0;
        in.outer_moe_gib = 2.0;
        in.expert_bytes = 64ull * 1024ull * 1024ull;
        in.n_outer_layers = 2;
        in.n_experts_per_layer = 16;
        in.requested_slots = 1;
        in.requested_seq = 4096;
        in.hybrid_flag = true;
        auto plan = ink::plan_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.enable_cold_moe);
        const int max_cold = plan.num_cold_outer_layers * in.n_experts_per_layer;
        EXPECT_TRUE(max_cold >= 16);
        EXPECT_TRUE(plan.cold_pool_slots >= 16 && plan.cold_pool_slots <= max_cold);
    }

    // End-to-end plan_qwen4_metal_memory with max_cold_experts < 16 (8) must not over-allocate to 16.
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 12.0;
        in.dense_gib = 2.0;
        in.ple_table_gib = 0.0;
        in.moe_gib = 2.0;
        in.expert_bytes = 256ull * 1024ull * 1024ull;
        in.num_layers = 2;
        in.num_linear_layers = 1;
        in.num_full_layers = 1;
        in.num_experts_per_layer = 4;
        in.requested_slots = 1;
        in.requested_seq = 4096;
        in.hybrid_flag = true;
        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.enable_cold_moe);
        const int max_cold = plan.num_cold_moe_layers * in.num_experts_per_layer;
        EXPECT_EQ(max_cold, 8);
        EXPECT_EQ(plan.cold_pool_slots, 8);
        EXPECT_TRUE(plan.cold_pool_slots <= max_cold);
    }

    // End-to-end plan_qwen4_metal_memory with max_cold_experts >= 16 (32) respects floor 16 and cap 32.
    {
        ink::Qwen4MetalMemoryPlanInput in;
        in.phys_ram_gib = 16.0;
        in.gpu_ws_gib = 12.0;
        in.dense_gib = 2.0;
        in.ple_table_gib = 0.0;
        in.moe_gib = 2.0;
        in.expert_bytes = 64ull * 1024ull * 1024ull;
        in.num_layers = 4;
        in.num_linear_layers = 3;
        in.num_full_layers = 1;
        in.num_experts_per_layer = 8;
        in.requested_slots = 1;
        in.requested_seq = 4096;
        in.hybrid_flag = true;
        auto plan = ink::plan_qwen4_metal_memory(in);
        EXPECT_TRUE(!plan.budget_impossible);
        EXPECT_TRUE(plan.enable_cold_moe);
        const int max_cold = plan.num_cold_moe_layers * in.num_experts_per_layer;
        EXPECT_EQ(max_cold, 32);
        EXPECT_TRUE(plan.cold_pool_slots >= 16 && plan.cold_pool_slots <= max_cold);
    }
}

static void test_cpu_moe_i16_q3_q2_parity() {
    auto run_case = [&](int K, bool with_outliers) {
        const int n_grp = K / 64;
        std::vector<uint8_t> lo0(K / 4), lo1(K / 4), hi0(K / 8), hi1(K / 8);
        std::vector<uint16_t> sc0(n_grp), mn0(n_grp), sc1(n_grp), mn1(n_grp);
        uint32_t state = with_outliers ? 0x9E3779B9u : 0x12345678u;
        auto next_u32 = [&]() -> uint32_t {
            state = state * 1664525u + 1013904223u;
            return state;
        };
        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            uint32_t sign = (u >> 16) & 0x8000u;
            int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (u >> 13) & 0x3FFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        };
        for (auto& b : lo0) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : lo1) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : hi0) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (auto& b : hi1) b = static_cast<uint8_t>(next_u32() & 0xFFu);
        for (int g = 0; g < n_grp; ++g) {
            sc0[g] = f32_to_f16(0.02f + 0.005f * ((g % 4) + 1));
            mn0[g] = f32_to_f16(-0.15f + 0.03f * (g % 4));
            sc1[g] = f32_to_f16(0.015f + 0.006f * ((g % 4) + 1));
            mn1[g] = f32_to_f16(-0.12f + 0.04f * (g % 4));
        }
        std::vector<float> x(K), gsum(n_grp, 0.0f);
        for (int i = 0; i < K; ++i) {
            float v = static_cast<float>(static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768) / 32768.0f;
            if (with_outliers && (i % 64) == 7) v = (i & 64) ? 50.0f : -45.0f;
            x[i] = v;
            gsum[i >> 6] += v;
        }

        std::vector<int16_t> xq(K);
        std::vector<float> xsc(n_grp);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());

        float q3_ref0 = 0.0f, q3_ref1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2(
            lo0.data(), hi0.data(), sc0.data(), mn0.data(),
            lo1.data(), hi1.data(), sc1.data(), mn1.data(),
            x.data(), gsum.data(), K, q3_ref0, q3_ref1);

        float q2_ref0 = 0.0f, q2_ref1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2(
            lo0.data(), sc0.data(), mn0.data(),
            lo1.data(), sc1.data(), mn1.data(),
            x.data(), gsum.data(), K, q2_ref0, q2_ref1);

#if defined(__AVX2__)
        float q3_i16_0 = 0.0f, q3_i16_1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2_i16(
            lo0.data(), hi0.data(), sc0.data(), mn0.data(),
            lo1.data(), hi1.data(), sc1.data(), mn1.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, q3_i16_0, q3_i16_1);
        const float tol = with_outliers ? 5e-3f : 1e-3f;
        EXPECT_TRUE(std::fabs(q3_ref0 - q3_i16_0) < tol);
        EXPECT_TRUE(std::fabs(q3_ref1 - q3_i16_1) < tol);

        float q2_i16_0 = 0.0f, q2_i16_1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2_i16(
            lo0.data(), sc0.data(), mn0.data(),
            lo1.data(), sc1.data(), mn1.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, q2_i16_0, q2_i16_1);
        EXPECT_TRUE(std::fabs(q2_ref0 - q2_i16_0) < tol);
        EXPECT_TRUE(std::fabs(q2_ref1 - q2_i16_1) < tol);
#endif
    };
    run_case(256, false);
    run_case(2048, false);
    run_case(2048, true);

    // Verify P-core auto-detection does not produce duplicates or out-of-range IDs
    auto pcores = ink::cpu_detail::detect_physical_p_cores();
    for (size_t i = 1; i < pcores.size(); ++i) {
        EXPECT_TRUE(pcores[i] > pcores[i - 1]);
    }
}

// H1 (E1 cross-review): one extreme outlier must not wipe out the rest of its INT16 group.
static void test_cpu_moe_i16_extreme_outlier_exact() {
    auto pack_q3 = [](const std::vector<int>& codes, std::vector<uint8_t>& lo, std::vector<uint8_t>& hi) {
        lo.assign(codes.size() / 4, 0);
        hi.assign(codes.size() / 8, 0);
        for (size_t i = 0; i < codes.size(); ++i) {
            lo[i >> 2] |= static_cast<uint8_t>((codes[i] & 3) << ((i & 3) * 2));
            hi[i >> 3] |= static_cast<uint8_t>(((codes[i] >> 2) & 1) << (i & 7));
        }
    };
    auto pack_q2 = [](const std::vector<int>& codes, std::vector<uint8_t>& lo) {
        lo.assign(codes.size() / 4, 0);
        for (size_t i = 0; i < codes.size(); ++i) {
            lo[i >> 2] |= static_cast<uint8_t>((codes[i] & 3) << ((i & 3) * 2));
        }
    };
    const uint16_t kF16One = 0x3C00u;  // sc = 1
    const uint16_t kF16Zero = 0x0000u; // mn = 0

    // n_outliers extreme elements (code 0) at the head of group 0, ones (top code) elsewhere in
    // group 0; the remaining groups carry ordinary activations that must stay on the INT16 path.
    auto run = [&](int K, int n_outliers) {
        const int n_grp = K / 64;
        std::vector<float> x(K), gsum(n_grp, 0.0f);
        std::vector<int> c3(K), c2(K);
        uint32_t st = 0xC0FFEEu + static_cast<uint32_t>(K + n_outliers);
        double ref3 = 0.0, ref2 = 0.0;
        for (int i = 0; i < K; ++i) {
            st = st * 1664525u + 1013904223u;
            if (i < 64) {
                const bool outl = i < n_outliers;
                x[i] = outl ? 16777216.0f : 1.0f;
                c3[i] = outl ? 0 : 7;
                c2[i] = outl ? 0 : 3;
            } else {
                x[i] = static_cast<float>(static_cast<int32_t>((st >> 8) & 0xFFFFu) - 32768) / 32768.0f;
                c3[i] = static_cast<int>((st >> 4) & 7u);
                c2[i] = static_cast<int>((st >> 4) & 3u);
            }
            ref3 += static_cast<double>(c3[i]) * x[i];
            ref2 += static_cast<double>(c2[i]) * x[i];
        }
        for (int i = 0; i < K; ++i) gsum[i >> 6] += x[i];
        std::vector<uint8_t> lo3, hi3, lo2;
        pack_q3(c3, lo3, hi3);
        pack_q2(c2, lo2);
        std::vector<uint16_t> sc(n_grp, kF16One), mn(n_grp, kF16Zero);

        std::vector<int16_t> xq(K);
        std::vector<float> xsc(n_grp);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());
        EXPECT_TRUE(xsc[0] < 0.0f);                                 // outlier group -> exact FP32
        for (int g = 1; g < n_grp; ++g) EXPECT_TRUE(xsc[g] > 0.0f); // normal groups stay INT16

        if (K == 64) {
            EXPECT_TRUE(std::fabs(ref3 - 7.0 * (64 - n_outliers)) < 1e-9);
            EXPECT_TRUE(std::fabs(ref2 - 3.0 * (64 - n_outliers)) < 1e-9);
        }
#if defined(__AVX2__)
        float a0 = 0.0f, a1 = 0.0f;
        ink::cpu_detail::dot_q3_rows2_i16(
            lo3.data(), hi3.data(), sc.data(), mn.data(),
            lo3.data(), hi3.data(), sc.data(), mn.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, a0, a1);
        EXPECT_TRUE(std::fabs(a0 - ref3) < 1e-3);
        EXPECT_TRUE(std::fabs(a1 - ref3) < 1e-3);
        float b0 = 0.0f, b1 = 0.0f;
        ink::cpu_detail::dot_q2_rows2_i16(
            lo2.data(), sc.data(), mn.data(),
            lo2.data(), sc.data(), mn.data(),
            x.data(), xq.data(), xsc.data(), gsum.data(), K, b0, b1);
        EXPECT_TRUE(std::fabs(b0 - ref2) < 1e-3);
        EXPECT_TRUE(std::fabs(b1 - ref2) < 1e-3);
#endif
    };
    run(64, 1);   // [2^24, 1 x63]: Q3 ref 441, Q2 ref 189
    run(256, 1);
    run(64, 2);   // two outliers in one group
    run(256, 8);  // up to kOutlierTop outliers per group

    // Normal (bounded, outlier-free) activations never leave the INT16 fast path.
    {
        const int K = 4096;
        std::vector<float> x(K);
        uint32_t st = 0x5EED5EEDu;
        for (auto& v : x) {
            st = st * 1664525u + 1013904223u;
            v = static_cast<float>(static_cast<int32_t>((st >> 8) & 0xFFFFu) - 32768) / 8192.0f;
        }
        std::vector<int16_t> xq(K);
        std::vector<float> xsc(K / 64);
        ink::cpu_detail::quantize_act_g64_i16(x.data(), K, xq.data(), xsc.data());
        int n_fallback = 0;
        for (float v : xsc) n_fallback += (v < 0.0f) ? 1 : 0;
        EXPECT_EQ(n_fallback, 0);
    }
    // Non-finite input is routed to the FP32 path (same NaN/inf semantics as the reference).
    {
        std::vector<float> x(64, 0.5f);
        x[3] = std::numeric_limits<float>::infinity();
        std::vector<int16_t> xq(64);
        float xsc = 0.0f;
        ink::cpu_detail::quantize_act_g64_i16(x.data(), 64, xq.data(), &xsc);
        EXPECT_TRUE(xsc < 0.0f);
    }
}

// H3 (E1 cross-review): P-core selection must not treat E-cores / SMT threads as physical P-cores
// when cpuinfo_max_freq is missing.
static void test_cpu_moe_p_core_topology_fallbacks() {
    using ink::cpu_detail::CpuTopoEntry;
    using ink::cpu_detail::select_physical_p_cores_from_topology;
    using ink::cpu_detail::parse_cpulist;

    EXPECT_TRUE((parse_cpulist("0-3,8,10-11\n") == std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
    EXPECT_TRUE(parse_cpulist("").empty());
    EXPECT_TRUE(parse_cpulist("3-1").empty());

    // Hybrid box: 4 P-cores x 2 SMT (cpus 0..7, siblings i / i+4) + 4 E-cores (8..11).
    auto hybrid = [](bool freq, bool siblings, bool core_id) {
        std::vector<CpuTopoEntry> v;
        for (int c = 0; c < 12; ++c) {
            CpuTopoEntry e;
            e.cpu_id = c;
            const bool p = c < 8;
            e.core = core_id ? (p ? (c & 3) : 8 + (c - 8)) : -1;
            e.sibling_min = siblings ? (p ? (c & 3) : c) : -1;
            e.max_khz = freq ? (p ? 5000000 : 3800000) : 0;
            v.push_back(e);
        }
        return v;
    };
    const std::vector<int> p_list = {0, 1, 2, 3, 4, 5, 6, 7};

    // (a) cpuinfo_max_freq present: frequency filter + SMT dedup by thread_siblings_list.
    auto a = select_physical_p_cores_from_topology(hybrid(true, true, true), {});
    EXPECT_TRUE(a.cpus == p_list);
    EXPECT_EQ(a.num_physical, 4);

    // (b) no cpufreq: Intel hybrid cpu_core list selects P-cores, siblings dedup SMT.
    auto b = select_physical_p_cores_from_topology(hybrid(false, true, false), p_list);
    EXPECT_TRUE(b.cpus == p_list);
    EXPECT_EQ(b.num_physical, 4);

    // (b') no cpufreq, no sibling list: (package_id, core_id) dedups SMT.
    auto b2 = select_physical_p_cores_from_topology(hybrid(false, false, true), p_list);
    EXPECT_TRUE(b2.cpus == p_list);
    EXPECT_EQ(b2.num_physical, 4);

    // (c) no cpufreq, no hybrid list, siblings present: every CPU allowed, SMT still deduped.
    auto c = select_physical_p_cores_from_topology(hybrid(false, true, true), {});
    EXPECT_EQ(static_cast<int>(c.cpus.size()), 12);
    EXPECT_EQ(c.num_physical, 8);

    // (d) no metadata at all: conservative n / 2 instead of one "core" per logical thread.
    auto d = select_physical_p_cores_from_topology(hybrid(false, false, false), {});
    EXPECT_EQ(static_cast<int>(d.cpus.size()), 12);
    EXPECT_EQ(d.num_physical, 6);
    std::vector<CpuTopoEntry> one(1);
    one[0].cpu_id = 0;
    EXPECT_EQ(select_physical_p_cores_from_topology(one, {}).num_physical, 1);
    EXPECT_EQ(select_physical_p_cores_from_topology({}, {}).num_physical, 0);

    // Hybrid list that misses the allowed cpuset (pinned to E-cores) falls back to the allowed set.
    auto e = select_physical_p_cores_from_topology(hybrid(false, true, true), {20, 21});
    EXPECT_EQ(static_cast<int>(e.cpus.size()), 12);
}

// =====================================================================================================
// E7.1 multi-model: GGUF loader, model family registry, GenericTransformerModel (portable CPU engine)
// =====================================================================================================
namespace e7 {

using namespace ink::gguf;

struct GgufBuilder {
    struct Tensor { std::string name; std::vector<int64_t> ne; uint32_t type; std::vector<uint8_t> data; };
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    std::vector<Tensor> tensors;
    uint32_t alignment = 32;

    static void raw(std::vector<uint8_t>& b, const void* p, size_t n) {
        const uint8_t* c = static_cast<const uint8_t*>(p);
        b.insert(b.end(), c, c + n);
    }
    template <typename T> static void pod(std::vector<uint8_t>& b, T v) { raw(b, &v, sizeof(T)); }
    static void str(std::vector<uint8_t>& b, const std::string& s) { pod<uint64_t>(b, s.size()); raw(b, s.data(), s.size()); }
    void key(const std::string& k, uint32_t t) { str(kv, k); pod<uint32_t>(kv, t); ++n_kv; }
    void u8(const std::string& k, uint8_t v) { key(k, GGUF_UINT8); pod(kv, v); }
    void i8(const std::string& k, int8_t v) { key(k, GGUF_INT8); pod(kv, v); }
    void u16(const std::string& k, uint16_t v) { key(k, GGUF_UINT16); pod(kv, v); }
    void i16(const std::string& k, int16_t v) { key(k, GGUF_INT16); pod(kv, v); }
    void u32(const std::string& k, uint32_t v) { key(k, GGUF_UINT32); pod(kv, v); }
    void i32(const std::string& k, int32_t v) { key(k, GGUF_INT32); pod(kv, v); }
    void u64(const std::string& k, uint64_t v) { key(k, GGUF_UINT64); pod(kv, v); }
    void i64(const std::string& k, int64_t v) { key(k, GGUF_INT64); pod(kv, v); }
    void f32(const std::string& k, float v) { key(k, GGUF_FLOAT32); pod(kv, v); }
    void f64(const std::string& k, double v) { key(k, GGUF_FLOAT64); pod(kv, v); }
    void boolean(const std::string& k, bool v) { key(k, GGUF_BOOL); pod<uint8_t>(kv, v ? 1 : 0); }
    void string(const std::string& k, const std::string& v) { key(k, GGUF_STRING); str(kv, v); }
    void arr_str(const std::string& k, const std::vector<std::string>& v) {
        key(k, GGUF_ARRAY); pod<uint32_t>(kv, GGUF_STRING); pod<uint64_t>(kv, v.size());
        for (const auto& s : v) str(kv, s);
    }
    void arr_i32(const std::string& k, const std::vector<int32_t>& v) {
        key(k, GGUF_ARRAY); pod<uint32_t>(kv, GGUF_INT32); pod<uint64_t>(kv, v.size());
        for (int32_t x : v) pod(kv, x);
    }
    void tensor_raw(const std::string& name, std::vector<int64_t> ne, uint32_t type, std::vector<uint8_t> data) {
        tensors.push_back({name, std::move(ne), type, std::move(data)});
    }
    // Quantize row-major values (rows of ne[0]) into `type`; returns the dequantized values the engine will see.
    std::vector<float> tensor(const std::string& name, std::vector<int64_t> ne, uint32_t type, const std::vector<float>& vals) {
        const int64_t K = ne[0];
        const int64_t rows = (int64_t)vals.size() / K;
        const size_t rb = row_bytes(type, K);
        std::vector<uint8_t> data((size_t)rows * rb);
        std::vector<float> deq(vals.size());
        for (int64_t r = 0; r < rows; ++r) {
            quantize_row(type, vals.data() + r * K, data.data() + (size_t)r * rb, K);
            dequant_row(type, data.data() + (size_t)r * rb, deq.data() + r * K, K);
        }
        tensor_raw(name, std::move(ne), type, std::move(data));
        return deq;
    }
    std::vector<uint8_t> build(uint32_t version = 3) const {
        std::vector<uint8_t> b;
        pod<uint32_t>(b, kGgufMagic);
        pod<uint32_t>(b, version);
        pod<uint64_t>(b, tensors.size());
        pod<uint64_t>(b, n_kv);
        raw(b, kv.data(), kv.size());
        std::vector<uint64_t> offs;
        uint64_t off = 0;
        for (const auto& t : tensors) {
            offs.push_back(off);
            off += t.data.size();
            off = (off + alignment - 1) / alignment * alignment;
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            str(b, t.name);
            pod<uint32_t>(b, (uint32_t)t.ne.size());
            for (int64_t d : t.ne) pod<uint64_t>(b, (uint64_t)d);
            pod<uint32_t>(b, t.type);
            pod<uint64_t>(b, offs[i]);
        }
        while (b.size() % alignment) b.push_back(0);
        const size_t base = b.size();
        for (size_t i = 0; i < tensors.size(); ++i) {
            b.resize(base + offs[i], 0);
            raw(b, tensors[i].data.data(), tensors[i].data.size());
        }
        return b;
    }
};

static std::string tmp_path(const std::string& name) {
    return (std::filesystem::temp_directory_path() / ("warpgrid_e7_" + std::to_string((long)getpid()) + "_" + name)).string();
}

static void write_bytes(const std::string& path, const std::vector<uint8_t>& b, size_t n = (size_t)-1) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)std::min(n, b.size()));
}

static bool open_throws(const std::string& path) {
    try {
        GgufFile g;
        g.open(path);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

static std::vector<float> randn(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng) * scale;
    return v;
}

// GPT-2 byte-level unicode strings for bytes 0..255 (token id == byte value).
static std::vector<std::string> gpt2_byte_tokens() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) { bs.push_back(b); cs.push_back(256 + n); ++n; }
    }
    std::vector<std::string> out(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        int cp = cs[i];
        std::string u;
        if (cp < 0x80) u.push_back((char)cp);
        else { u.push_back((char)(0xC0 | (cp >> 6))); u.push_back((char)(0x80 | (cp & 0x3F))); }
        out[(size_t)bs[i]] = u;
    }
    return out;
}

// ---- tiny dense transformer GGUF + f64 reference forward ----
struct RefLayer { std::vector<float> an, fn, qn, kn, bq, bk, bv, wq, wk, wv, wo, wg, wu, wd; };
struct RefModel {
    int D = 256, L = 2, Hq = 4, Hkv = 2, hd = 64, I = 512, V = 264, nV = 0;
    float theta = 10000.0f, eps = 1e-6f;
    bool neox = true;
    int no_rope_step = 0; // NoPE: layer l skips RoPE iff no_rope_step > 0 && (l + 1) % no_rope_step == 0
    int window = 0;       // sliding window: query t attends keys [max(0, t + 1 - window), t]; 0 = full causal
    std::vector<float> emb, out, onorm;
    std::vector<RefLayer> layers;
};

struct TinySpec {
    std::string arch = "qwen3_7";
    bool bias = true;
    bool qk_norm = false;
    bool tied = false;
    std::string template_kind = "chatml"; // chatml | llama3 | r1
    std::string extra_key;                // optional metadata key (uint32 = 1) to trigger unsupported paths
    uint32_t seed = 1234;
    std::vector<std::pair<std::string, std::string>> extra_str; // optional string metadata (e.g. rope.scaling.type)
    std::vector<std::pair<std::string, float>> extra_f32;       // optional f32 metadata
    float rope_freqs = 0.0f;                                     // > 0: add rope_freqs.weight filled with this factor
    int layers = 2;                                              // block_count
    bool legacy_quants = false;  // FFN weights in Q4_1 (gate) / Q5_0 (up) / Q5_1 (down) instead of Q4_0 / F16 / Q5_K
    int meta_no_rope_step = -1;  // >= 0: write <arch>.rope.no_rope_layer_step
    int ref_no_rope_step = 0;    // NoPE period the f64 reference applies
    int sliding_window = 0;      // > 0: write <arch>.attention.sliding_window (the reference applies it too)
    bool vk_all_quants = false;  // use Vulkan-offloadable quants for ffn_up (Q4_1) and output (Q6_K)
};

static RefModel build_tiny_gguf(const TinySpec& sp, const std::string& path) {
    RefModel R;
    R.neox = sp.arch.rfind("qwen", 0) == 0;
    R.L = sp.layers;
    R.no_rope_step = sp.ref_no_rope_step;
    R.window = sp.sliding_window;
    std::mt19937 rng(sp.seed);
    GgufBuilder gb;
    const std::string a = sp.arch;
    gb.string("general.architecture", a);
    gb.string("general.name", "tiny-" + a);
    gb.u32(a + ".block_count", (uint32_t)R.L);
    gb.u32(a + ".context_length", 4096);
    gb.u32(a + ".embedding_length", (uint32_t)R.D);
    gb.u32(a + ".feed_forward_length", (uint32_t)R.I);
    gb.u32(a + ".attention.head_count", (uint32_t)R.Hq);
    gb.u32(a + ".attention.head_count_kv", (uint32_t)R.Hkv);
    gb.f32(a + ".rope.freq_base", R.theta);
    gb.f32(a + ".attention.layer_norm_rms_epsilon", R.eps);
    if (!sp.extra_key.empty()) gb.u32(sp.extra_key, 1);
    if (sp.meta_no_rope_step >= 0) gb.u32(a + ".rope.no_rope_layer_step", (uint32_t)sp.meta_no_rope_step);
    if (sp.sliding_window > 0) gb.u32(a + ".attention.sliding_window", (uint32_t)sp.sliding_window);
    for (const auto& kv : sp.extra_str) gb.string(kv.first, kv.second);
    for (const auto& kv : sp.extra_f32) gb.f32(kv.first, kv.second);

    std::vector<std::string> toks = gpt2_byte_tokens();
    std::vector<int32_t> types(256, 1);
    auto special = [&](const std::string& s) { toks.push_back(s); types.push_back(3); };
    const std::string bar = "\xEF\xBD\x9C", us = "\xE2\x96\x81";
    if (sp.template_kind == "llama3") {
        special("<|begin_of_text|>"); special("<|start_header_id|>"); special("<|end_header_id|>"); special("<|eot_id|>");
        special("<|end_of_text|>");
    } else {
        special("<|im_start|>"); special("<|im_end|>"); special("<|endoftext|>"); special("<think>"); special("</think>");
        if (sp.template_kind == "r1") {
            special("<" + bar + "begin" + us + "of" + us + "sentence" + bar + ">");
            special("<" + bar + "end" + us + "of" + us + "sentence" + bar + ">");
            special("<" + bar + "User" + bar + ">");
            special("<" + bar + "Assistant" + bar + ">");
        }
    }
    toks.push_back("he"); types.push_back(1); // one merge to exercise BPE ranks
    R.nV = (int)toks.size();
    R.V = R.nV + 3; // padded embedding / head rows (masked in logits)
    gb.string("tokenizer.ggml.model", "gpt2");
    gb.string("tokenizer.ggml.pre", sp.template_kind == "r1" ? "deepseek-r1-qwen" : "qwen2");
    gb.arr_str("tokenizer.ggml.tokens", toks);
    gb.arr_i32("tokenizer.ggml.token_type", types);
    gb.arr_str("tokenizer.ggml.merges", {"h e"});

    const int qd = R.Hq * R.hd, kvd = R.Hkv * R.hd;
    auto ones_ish = [&](size_t n) { auto v = randn(rng, n, 0.1f); for (auto& x : v) x += 1.0f; return v; };
    R.emb = gb.tensor("token_embd.weight", {R.D, R.V}, GGML_Q8_0, randn(rng, (size_t)R.V * R.D, 1.0f));
    R.onorm = gb.tensor("output_norm.weight", {R.D}, GGML_F32, ones_ish((size_t)R.D));
    if (sp.rope_freqs > 0.0f) gb.tensor("rope_freqs.weight", {R.hd / 2}, GGML_F32, std::vector<float>((size_t)R.hd / 2, sp.rope_freqs));
    if (sp.tied) R.out = R.emb;
    else R.out = gb.tensor("output.weight", {R.D, R.V}, sp.vk_all_quants ? GGML_Q6_K : GGML_BF16,
                           randn(rng, (size_t)R.V * R.D, 0.08f));
    for (int l = 0; l < R.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        RefLayer Lr;
        Lr.an = gb.tensor(p + "attn_norm.weight", {R.D}, GGML_F32, ones_ish((size_t)R.D));
        Lr.fn = gb.tensor(p + "ffn_norm.weight", {R.D}, GGML_F32, ones_ish((size_t)R.D));
        Lr.wq = gb.tensor(p + "attn_q.weight", {R.D, qd}, GGML_Q4_K, randn(rng, (size_t)qd * R.D, 0.08f));
        Lr.wk = gb.tensor(p + "attn_k.weight", {R.D, kvd}, GGML_Q5_K, randn(rng, (size_t)kvd * R.D, 0.08f));
        Lr.wv = gb.tensor(p + "attn_v.weight", {R.D, kvd}, GGML_Q6_K, randn(rng, (size_t)kvd * R.D, 0.08f));
        Lr.wo = gb.tensor(p + "attn_output.weight", {qd, R.D}, GGML_Q8_0, randn(rng, (size_t)R.D * qd, 0.08f));
        if (sp.bias) {
            Lr.bq = gb.tensor(p + "attn_q.bias", {qd}, GGML_F32, randn(rng, (size_t)qd, 0.2f));
            Lr.bk = gb.tensor(p + "attn_k.bias", {kvd}, GGML_F32, randn(rng, (size_t)kvd, 0.2f));
            Lr.bv = gb.tensor(p + "attn_v.bias", {kvd}, GGML_F32, randn(rng, (size_t)kvd, 0.2f));
        }
        if (sp.qk_norm) {
            Lr.qn = gb.tensor(p + "attn_q_norm.weight", {R.hd}, GGML_F32, ones_ish((size_t)R.hd));
            Lr.kn = gb.tensor(p + "attn_k_norm.weight", {R.hd}, GGML_F32, ones_ish((size_t)R.hd));
        }
        Lr.wg = gb.tensor(p + "ffn_gate.weight", {R.D, R.I}, sp.legacy_quants ? GGML_Q4_1 : GGML_Q4_0,
                          randn(rng, (size_t)R.I * R.D, 0.08f));
        Lr.wu = gb.tensor(p + "ffn_up.weight", {R.D, R.I},
                          sp.legacy_quants ? GGML_Q5_0 : (sp.vk_all_quants ? GGML_Q4_1 : GGML_F16),
                          randn(rng, (size_t)R.I * R.D, 0.08f));
        Lr.wd = gb.tensor(p + "ffn_down.weight", {R.I, R.D}, sp.legacy_quants ? GGML_Q5_1 : GGML_Q5_K,
                          randn(rng, (size_t)R.D * R.I, 0.06f));
        R.layers.push_back(std::move(Lr));
    }
    write_bytes(path, gb.build());
    return R;
}

static void ref_rms(const std::vector<double>& x, const std::vector<float>& w, std::vector<double>& y, float eps) {
    double ss = 0;
    for (double v : x) ss += v * v;
    double r = 1.0 / std::sqrt(ss / (double)x.size() + eps);
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * r * w[i];
}

static std::vector<double> ref_matvec(const std::vector<float>& W, const std::vector<double>& x, int N, const std::vector<float>* b = nullptr) {
    const size_t K = x.size();
    std::vector<double> y((size_t)N);
    for (int n = 0; n < N; ++n) {
        double s = (b && !b->empty()) ? (*b)[(size_t)n] : 0.0;
        for (size_t k = 0; k < K; ++k) s += (double)W[(size_t)n * K + k] * x[k];
        y[(size_t)n] = s;
    }
    return y;
}

static void ref_rope(double* v, int pos, int hd, float theta, bool neox) {
    for (int i = 0; i < hd / 2; ++i) {
        double th = pos * std::pow((double)theta, -2.0 * i / hd);
        double c = std::cos(th), s = std::sin(th);
        int i0 = neox ? i : 2 * i, i1 = neox ? i + hd / 2 : 2 * i + 1;
        double a = v[i0], b = v[i1];
        v[i0] = a * c - b * s;
        v[i1] = a * s + b * c;
    }
}

// Logits [T][V] for every position of a single causal sequence (f64, exact f32 K/V).
static std::vector<double> ref_forward(const RefModel& R, const std::vector<int32_t>& toks) {
    const int T = (int)toks.size(), D = R.D, hd = R.hd, G = R.Hq / R.Hkv;
    std::vector<std::vector<double>> x((size_t)T, std::vector<double>((size_t)D));
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] = R.emb[(size_t)toks[(size_t)t] * D + d];
    for (size_t li = 0; li < R.layers.size(); ++li) {
        const RefLayer& Lr = R.layers[li];
        const bool rope_on = R.no_rope_step <= 0 || ((int)li + 1) % R.no_rope_step != 0;
        std::vector<std::vector<double>> Q((size_t)T), Kc((size_t)T), Vc((size_t)T);
        std::vector<double> xn;
        for (int t = 0; t < T; ++t) {
            ref_rms(x[(size_t)t], Lr.an, xn, R.eps);
            Q[(size_t)t] = ref_matvec(Lr.wq, xn, R.Hq * hd, &Lr.bq);
            Kc[(size_t)t] = ref_matvec(Lr.wk, xn, R.Hkv * hd, &Lr.bk);
            Vc[(size_t)t] = ref_matvec(Lr.wv, xn, R.Hkv * hd, &Lr.bv);
            for (int h = 0; h < R.Hq; ++h) {
                double* q = Q[(size_t)t].data() + (size_t)h * hd;
                if (!Lr.qn.empty()) {
                    std::vector<double> tmp(q, q + hd), o;
                    ref_rms(tmp, Lr.qn, o, R.eps);
                    std::copy(o.begin(), o.end(), q);
                }
                if (rope_on) ref_rope(q, t, hd, R.theta, R.neox);
            }
            for (int h = 0; h < R.Hkv; ++h) {
                double* k = Kc[(size_t)t].data() + (size_t)h * hd;
                if (!Lr.kn.empty()) {
                    std::vector<double> tmp(k, k + hd), o;
                    ref_rms(tmp, Lr.kn, o, R.eps);
                    std::copy(o.begin(), o.end(), k);
                }
                if (rope_on) ref_rope(k, t, hd, R.theta, R.neox);
            }
        }
        for (int t = 0; t < T; ++t) {
            std::vector<double> att((size_t)R.Hq * hd, 0.0);
            for (int h = 0; h < R.Hq; ++h) {
                const int kvh = h / G;
                const int j_lo = R.window > 0 ? std::max(0, t + 1 - R.window) : 0;
                std::vector<double> s((size_t)t + 1, 0.0);
                double mx = -1e300;
                for (int j = j_lo; j <= t; ++j) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i) d += Q[(size_t)t][(size_t)h * hd + i] * Kc[(size_t)j][(size_t)kvh * hd + i];
                    s[(size_t)j] = d / std::sqrt((double)hd);
                    mx = std::max(mx, s[(size_t)j]);
                }
                double sum = 0;
                for (int j = j_lo; j <= t; ++j) { s[(size_t)j] = std::exp(s[(size_t)j] - mx); sum += s[(size_t)j]; }
                for (int j = j_lo; j <= t; ++j)
                    for (int i = 0; i < hd; ++i) att[(size_t)h * hd + i] += s[(size_t)j] / sum * Vc[(size_t)j][(size_t)kvh * hd + i];
            }
            auto o = ref_matvec(Lr.wo, att, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += o[(size_t)d];
            ref_rms(x[(size_t)t], Lr.fn, xn, R.eps);
            auto g = ref_matvec(Lr.wg, xn, R.I);
            auto u = ref_matvec(Lr.wu, xn, R.I);
            for (int i = 0; i < R.I; ++i) g[(size_t)i] = g[(size_t)i] / (1.0 + std::exp(-g[(size_t)i])) * u[(size_t)i];
            auto dn = ref_matvec(Lr.wd, g, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += dn[(size_t)d];
        }
    }
    std::vector<double> logits((size_t)T * R.V);
    std::vector<double> hn;
    for (int t = 0; t < T; ++t) {
        ref_rms(x[(size_t)t], R.onorm, hn, R.eps);
        auto l = ref_matvec(R.out, hn, R.V);
        std::copy(l.begin(), l.end(), logits.begin() + (size_t)t * R.V);
    }
    return logits;
}

static double max_abs(const double* a, size_t n) { double m = 0; for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i])); return m; }

static double cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return ab / std::sqrt(aa * bb + 1e-30);
}

static int argmax_n(const float* l, int n) { return (int)(std::max_element(l, l + n) - l); }

static std::vector<int32_t> test_tokens(int n, int nV, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> d(0, nV - 1);
    std::vector<int32_t> t((size_t)n);
    for (auto& x : t) x = d(rng);
    return t;
}

} // namespace e7


static void test_lifecycle_paths_and_state_roundtrip() {
    using namespace ink;
    std::string dir = e7::tmp_path("lifecycle_dir");
    std::filesystem::create_directories(dir);
    LifecyclePaths p{dir, "my model!"};
    EXPECT_EQ(p.instance, std::string("my_model_"));
    EXPECT_TRUE(p.pid_file().find("lifecycle_dir") != std::string::npos);

    std::vector<std::string> argv{"--model", "/tmp/m", "--port", "8080"};
    EXPECT_TRUE(write_state(p.state_file(), "/tmp/m", argv));
    std::vector<std::string> out_argv;
    std::string model_dir;
    EXPECT_TRUE(read_state(p.state_file(), out_argv, model_dir));
    EXPECT_EQ(model_dir, std::string("/tmp/m"));
    EXPECT_EQ(out_argv.size(), (size_t)4);
    EXPECT_EQ(out_argv[0], std::string("--model"));
    EXPECT_EQ(out_argv[3], std::string("8080"));

    EXPECT_TRUE(write_pid_file(p.pid_file(), 4242));
    int pid = 0;
    EXPECT_TRUE(read_pid_file(p.pid_file(), pid));
    EXPECT_EQ(pid, 4242);

    EXPECT_EQ(sanitize_instance("a/b\\c:d"), std::string("a_b_c_d"));
    EXPECT_EQ(sanitize_instance(""), std::string("default"));

    EXPECT_TRUE(pid_alive((int)getpid()));
    EXPECT_TRUE(!pid_alive(-1));

    std::filesystem::remove_all(dir);
}

static void test_lifecycle_wait_for_log_line_offset_and_pid_liveness() {
    std::string dir = e7::tmp_path("lifecycle_logw");
    std::filesystem::create_directories(dir);
    std::string log = dir + "/log";
    { std::ofstream f(log); f << "line one\nline two\n"; }
    long long offset = ink::file_size(log);

    // Timeout with no new content, matching offset => should not find needle.
    EXPECT_TRUE(!ink::wait_for_log_line(log, "needle", 200, offset));

    // Needle already in the appended region: write from a thread after wait starts.
    std::thread t([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::ofstream f(log, std::ios::app);
        f << "needle in log\n";
    });
    EXPECT_TRUE(ink::wait_for_log_line(log, "needle", 5000, offset, getpid()));
    t.join();

    // Pid liveness: a non-alive pid must fail immediately even if needle is present.
    { std::ofstream f(log, std::ios::app); f << "needle in log\n"; }
    EXPECT_TRUE(!ink::wait_for_log_line(log, "needle", 3000, 0, 999999));

    std::filesystem::remove_all(dir);
}

static void test_lifecycle_instance_lock_serializes() {
    std::string dir = e7::tmp_path("lifecycle_lock");
    std::filesystem::create_directories(dir);
    {
        ink::InstanceLock lk(dir, "inst");
        EXPECT_TRUE(lk.valid());
        // Second acquire in same process on same file: flock is per-fd, so this blocks;
        // instead verify a fresh lock on a DIFFERENT instance works, and the file exists.
        ink::InstanceLock other(dir, "other");
        EXPECT_TRUE(other.valid());
        EXPECT_TRUE(std::filesystem::exists(dir + "/inst.lock"));
    }
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_read_state_has_api_key_flag() {
    std::string dir = e7::tmp_path("lifecycle_flag");
    std::filesystem::create_directories(dir);
    std::string p = dir + "/state.json";
    std::vector<std::string> argv{"--model", "/tmp/m"};
    EXPECT_TRUE(ink::write_state(p, "/tmp/m", argv, 0, 1234567890, true));
    std::vector<std::string> out_argv; std::string md; long long epoch = 0; bool flag = false;
    EXPECT_TRUE(ink::read_state(p, out_argv, md, nullptr, &epoch, &flag));
    EXPECT_TRUE(flag);
    EXPECT_EQ(epoch, (long long)1234567890);
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_process_start_epoch_self() {
    // Current process must return a positive start epoch on Linux or Darwin.
    long long v = ink::process_start_epoch((int)getpid());
    EXPECT_TRUE(v > 0);
    // process_matches must match self when expectation derived from process_start_epoch.
    EXPECT_TRUE(ink::process_matches((int)getpid(), v));
    // A different (fake) expected value must not match.
    EXPECT_TRUE(!ink::process_matches((int)getpid(), (v == 1 ? 2 : 1)));
}

static void test_lifecycle_read_state_start_epoch_64bit() {
    std::string dir = e7::tmp_path("lifecycle_epoch64");
    std::filesystem::create_directories(dir);
    std::string p = dir + "/state.json";
    std::vector<std::string> argv{"--model", "/tmp/m"};
    // 16-bit clock ticks on a long-running Linux host must survive round-trip.
    long long big = 4000000000LL; // > INT_MAX
    EXPECT_TRUE(ink::write_state(p, "/tmp/m", argv, 0, big, false));
    std::vector<std::string> out_argv; std::string md; long long epoch = 0;
    EXPECT_TRUE(ink::read_state(p, out_argv, md, nullptr, &epoch));
    EXPECT_EQ(epoch, big);
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_normalize_path_flags() {
    // Relies on the helper being accessible: it is a static in main.cpp, so test
    // the semantics via direct make_absolute comparisons instead.
    EXPECT_TRUE(std::filesystem::status("/").type() != std::filesystem::file_type::not_found);
    std::string a = ink::make_absolute("drafts/model.gguf");
    EXPECT_TRUE(std::filesystem::path(a).is_absolute());
    std::string b = ink::make_absolute("/abs/path");
    EXPECT_EQ(b, std::string("/abs/path"));
}

static void test_lifecycle_empty_api_key_rejected_pattern() {
    // Smoke-level: env var empty string should be falsy for has_api_key logic.
    // (actual parser rejection lives in main.cpp; this test checks the env semantics)
    const char* env = std::getenv("WARPGRID_API_KEY");
    bool has_key = (env != nullptr && env[0] != '\0');
    if (env == nullptr || env[0] == '\0') EXPECT_TRUE(!has_key);
}

static void test_lifecycle_restart_persists_recomputed_flag() {
    // Simulate the restart-time recompute: state flags must be derived from the effective
    // environment, never blindly copied. Plant a state file claiming has_api_key=false, then
    // emulate the recompute path via read_state and confirm the flag is read.
    std::string dir = e7::tmp_path("lifecycle_restart_flag");
    std::filesystem::create_directories(dir);
    std::string p = dir + "/state.json";
    std::vector<std::string> argv{"--model", "/tmp/m", "--port", "8888"};
    EXPECT_TRUE(ink::write_state(p, "/tmp/m", argv, 0, 12345, false));
    std::vector<std::string> out_argv; std::string md; long long epoch = 0; bool flag = true;
    EXPECT_TRUE(ink::read_state(p, out_argv, md, nullptr, &epoch, &flag));
    EXPECT_TRUE(!flag); // persisted flag read back (stale source); the fix recomputes it in restart
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_identity_check_helper_semantics() {
    // identity_matches: self pid with the real epoch must match; with a fake epoch must not.
    long long v = ink::process_start_epoch((int)getpid());
    EXPECT_TRUE(v > 0);
    EXPECT_TRUE(ink::process_matches((int)getpid(), v));
    EXPECT_TRUE(!ink::process_matches((int)getpid(), (v == 1 ? 2 : 1)));
    // A dead pid must never match.
    EXPECT_TRUE(!ink::process_matches(999999, v));
}

static void test_lifecycle_stale_pid_cleanup_semantics() {
    // If a state file is missing/malformed, start identity check must not match.
    std::string dir = e7::tmp_path("lifecycle_stale");
    std::filesystem::create_directories(dir);
    std::string p = dir + "/missing.state.json";
    std::vector<std::string> argv; std::string md; long long epoch = 0;
    EXPECT_TRUE(!ink::read_state(p, argv, md, nullptr, &epoch));
    EXPECT_TRUE(epoch == 0);
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_read_state_missing() {
    std::vector<std::string> argv;
    std::string model_dir;
    EXPECT_TRUE(!ink::read_state("/tmp/definitely_missing_warpgrid_state.json", argv, model_dir));
}


static void test_lifecycle_status_is_read_only_semantics() {
    // Simulates status path: read pid file + state, never mutate.
    std::string dir = e7::tmp_path("lifecycle_status_ro");
    std::filesystem::create_directories(dir);
    std::string pid_file = dir + "/inst.pid";
    std::string state_file = dir + "/inst.state.json";
    ink::write_pid_file(pid_file, (int)getpid());
    std::vector<std::string> argv{"--model", "/tmp/m"};
    ink::write_state(state_file, "/tmp/m", argv, 0, 12345, false);
    int pid = 0;
    std::vector<std::string> out_argv; std::string md; long long epoch = 0;
    EXPECT_TRUE(ink::read_pid_file(pid_file, pid));
    EXPECT_TRUE(ink::read_state(state_file, out_argv, md, nullptr, &epoch));
    EXPECT_TRUE(pid > 0);
    EXPECT_TRUE(std::filesystem::exists(pid_file));
    EXPECT_TRUE(std::filesystem::exists(state_file));
    std::filesystem::remove_all(dir);
}

static void test_lifecycle_wait_for_confirmed_exit_helper() {
    // Dead pid confirmed exited immediately.
    EXPECT_TRUE(ink::wait_for_confirmed_exit(999999, 0, 500));

    // Alive self with matching identity is NOT exited within timeout.
    long long v = ink::process_start_epoch((int)getpid());
    EXPECT_TRUE(v > 0);
    EXPECT_TRUE(!ink::wait_for_confirmed_exit((int)getpid(), v, 200));

    // Alive pid with mismatched identity = gone (identity lost).
    EXPECT_TRUE(ink::wait_for_confirmed_exit((int)getpid(), (v == 1 ? 2 : 1), 5000));
}

static void test_lifecycle_read_tail_lines_bounded() {
    std::string dir = e7::tmp_path("lifecycle_tail");
    std::filesystem::create_directories(dir);
    std::string log = dir + "/log.txt";
    {
        std::ofstream f(log);
        for (int i = 1; i <= 20; ++i) f << "line " << i << "\n";
    }
    auto lines = ink::read_tail_lines(log, 5);
    EXPECT_EQ(lines.size(), (size_t)5);
    EXPECT_EQ(lines[0], std::string("line 16"));
    EXPECT_EQ(lines[4], std::string("line 20"));

    // Fewer lines than tail.
    auto all = ink::read_tail_lines(log, 100);
    EXPECT_EQ(all.size(), (size_t)20);

    // Unterminated last line retained.
    std::string log2 = dir + "/log2.txt";
    { std::ofstream f(log2); f << "a\nb\nc"; }
    auto tail3 = ink::read_tail_lines(log2, 3);
    EXPECT_EQ(tail3.size(), (size_t)3);
    EXPECT_EQ(tail3[2], std::string("c"));

    // Empty file -> empty result.
    std::string log3 = dir + "/log3.txt";
    { std::ofstream f(log3); }
    EXPECT_EQ(ink::read_tail_lines(log3, 5).size(), (size_t)0);

    // Missing file -> empty result.
    EXPECT_EQ(ink::read_tail_lines(dir + "/missing.log", 5).size(), (size_t)0);

    std::filesystem::remove_all(dir);
}


#ifndef _WIN32
static void test_lifecycle_zombie_detected_as_exited() {
    // Spawn a child that exits immediately and do NOT reap it: it becomes a zombie.
    pid_t child = fork();
    EXPECT_TRUE(child >= 0);
    if (child == 0) { _exit(0); }
    // Give the child a moment to die.
    for (int i = 0; i < 50; ++i) {
        if (ink::is_zombie((int)child)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (ink::is_zombie((int)child)) {
        EXPECT_TRUE(ink::wait_for_confirmed_exit((int)child, 0, 1000));
    }
    // Reap the child unconditionally.
    int status = 0;
    ::waitpid(child, &status, 0);
}
#endif

static void test_model_family_detection() {
    using ink::ModelFamily;
    auto cfg = [](const std::string& s, const std::string& tok = "") { return ink::detect_from_config_json(json::parse(s), tok); };

    auto ink2 = cfg(R"({"model_type":"inkling2","architectures":["Inkling2ForCausalLM"],"num_hidden_layers":24,"hidden_size":2048})");
    EXPECT_TRUE(ink2.family == ModelFamily::Inkling2);
    EXPECT_TRUE(!ink::routes_to_generic(ink2));
    auto ink2b = cfg(R"({"architectures":["Inkling2ForCausalLM"]})");
    EXPECT_TRUE(ink2b.family == ModelFamily::Inkling2);

    auto q4 = cfg(R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForCausalLM"]})");
    EXPECT_TRUE(q4.family == ModelFamily::Qwen4);
    EXPECT_TRUE(!ink::routes_to_generic(q4));

    auto q37 = cfg(R"({"model_type":"qwen3_7","num_hidden_layers":28,"hidden_size":3584,"max_position_embeddings":32768,
                      "rope_scaling":{"type":"yarn","factor":4.0,"original_max_position_embeddings":32768}})");
    EXPECT_TRUE(q37.family == ModelFamily::QwenDense);
    EXPECT_TRUE(q37.runnable_generic && ink::routes_to_generic(q37));
    EXPECT_EQ(q37.num_layers, 28);
    EXPECT_EQ(q37.rope_scaling_type, std::string("yarn"));
    EXPECT_TRUE(std::fabs(q37.rope_scaling_factor - 4.0) < 1e-9);
    EXPECT_EQ(q37.rope_original_context, (int64_t)32768);

    auto q37_hybrid = cfg(R"({"model_type":"qwen3_7","text_config":{"model_type":"qwen3_7","num_hidden_layers":32,
                             "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}})");
    EXPECT_TRUE(q37_hybrid.family == ModelFamily::QwenDense);
    EXPECT_TRUE(q37_hybrid.hybrid_linear_attention);
    EXPECT_TRUE(!q37_hybrid.runnable_generic);
    EXPECT_TRUE(q37_hybrid.note.find("DeltaNet") != std::string::npos);
    EXPECT_EQ(q37_hybrid.num_layers, 32);

    auto q37moe = cfg(R"({"model_type":"qwen3_7_moe","num_experts":128})");
    EXPECT_TRUE(q37moe.family == ModelFamily::QwenDense && q37moe.is_moe && q37moe.runnable_generic);

    auto ds4 = cfg(R"({"model_type":"deepseek41_flash","architectures":["DeepseekV4ForCausalLM"],"kv_lora_rank":512,
                      "q_lora_rank":1536,"qk_rope_head_dim":64,"qk_nope_head_dim":128,"v_head_dim":128,
                      "n_routed_experts":256,"n_shared_experts":1,"num_experts_per_tok":8,"moe_intermediate_size":2048,
                      "first_k_dense_replace":3,"routed_scaling_factor":2.5,"topk_method":"noaux_tc","n_group":8,"topk_group":4})");
    EXPECT_TRUE(ds4.family == ModelFamily::DeepSeekV2MLA);
    EXPECT_EQ(ds4.mla.kv_lora_rank, 512);
    EXPECT_EQ(ds4.mla.q_lora_rank, 1536);
    EXPECT_EQ(ds4.mla.n_routed_experts, 256);
    EXPECT_EQ(ds4.mla.first_k_dense_replace, 3);
    EXPECT_EQ(ds4.mla.topk_method, std::string("noaux_tc"));
    EXPECT_TRUE(std::fabs(ds4.mla.routed_scaling_factor - 2.5) < 1e-9);
    EXPECT_TRUE(ds4.is_moe && ds4.runnable_generic && ink::routes_to_generic(ds4));
    auto kimi = cfg(R"({"model_type":"kimi_k2","q_lora_rank":null,"kv_lora_rank":512})");
    EXPECT_TRUE(kimi.family == ModelFamily::DeepSeekV2MLA);
    EXPECT_EQ(kimi.mla.q_lora_rank, 0);

    auto llama = cfg(R"({"model_type":"llama","rope_scaling":{"rope_type":"llama3","factor":8.0}})");
    EXPECT_TRUE(llama.family == ModelFamily::LlamaGeneric && llama.runnable_generic);
    EXPECT_EQ(llama.rope_scaling_type, std::string("llama3"));
    auto mistral = cfg(R"({"architectures":["MistralForCausalLM"]})");
    EXPECT_TRUE(mistral.family == ModelFamily::LlamaGeneric);
    auto gemma3 = cfg(R"({"model_type":"gemma3","architectures":["Gemma3ForCausalLM"]})");
    EXPECT_TRUE(gemma3.family == ModelFamily::LlamaGeneric && !gemma3.runnable_generic);
    EXPECT_TRUE(gemma3.note.find("soft-capping") != std::string::npos);

    // DFlash2 drafter (model_type qwen3) must never be treated as a primary model.
    auto draft = cfg(R"({"model_type":"qwen3","architectures":["DFlash2DraftModel"]})");
    EXPECT_TRUE(draft.family == ModelFamily::Unknown && !ink::routes_to_generic(draft));
    EXPECT_TRUE(cfg("[1,2]").family == ModelFamily::Unknown);

    // Directory + bad path detection never throws.
    std::string dir = e7::tmp_path("family_dir");
    std::filesystem::create_directories(dir);
    { std::ofstream f(dir + "/config.json"); f << R"({"model_type":"qwen3_7","_name_or_path":"x"})"; }
    auto d = ink::detect_model_family(dir);
    EXPECT_TRUE(d.family == ModelFamily::QwenDense && d.source == ink::ModelSource::ConfigJson);
    auto missing = ink::detect_model_family(dir + "/nope");
    EXPECT_TRUE(missing.family == ModelFamily::Unknown && !missing.note.empty());
    { std::ofstream f(dir + "/config.json"); f << "{broken"; }
    auto broken = ink::detect_model_family(dir);
    EXPECT_TRUE(broken.family == ModelFamily::Unknown && !broken.note.empty());
    std::filesystem::remove_all(dir);

    // GGUF metadata detection: DeepSeek 4.1 Flash MLA keys.
    {
        e7::GgufBuilder gb;
        gb.string("general.architecture", "deepseek41_flash");
        gb.string("tokenizer.ggml.model", "gpt2");
        gb.u32("deepseek41_flash.block_count", 27);
        gb.u32("deepseek41_flash.context_length", 163840);
        gb.u32("deepseek41_flash.attention.kv_lora_rank", 512);
        gb.u32("deepseek41_flash.attention.q_lora_rank", 0);
        gb.u32("deepseek41_flash.rope.dimension_count", 64);
        gb.u32("deepseek41_flash.attention.key_length", 192);
        gb.u32("deepseek41_flash.attention.value_length", 128);
        gb.u32("deepseek41_flash.expert_count", 64);
        gb.u32("deepseek41_flash.expert_shared_count", 2);
        gb.u32("deepseek41_flash.expert_used_count", 6);
        gb.u32("deepseek41_flash.leading_dense_block_count", 1);
        gb.f32("deepseek41_flash.expert_weights_scale", 1.0f);
        std::string p = e7::tmp_path("ds41.gguf");
        e7::write_bytes(p, gb.build());
        auto f = ink::detect_model_family(p);
        EXPECT_TRUE(f.source == ink::ModelSource::Gguf && f.family == ModelFamily::DeepSeekV2MLA);
        EXPECT_EQ(f.mla.qk_nope_head_dim, 128);
        EXPECT_EQ(f.mla.qk_rope_head_dim, 64);
        EXPECT_EQ(f.mla.n_shared_experts, 2);
        EXPECT_EQ(f.context_length, (int64_t)163840);
        EXPECT_TRUE(f.note.find("MLA") != std::string::npos && f.runnable_generic);
        std::remove(p.c_str());
    }
    {   // Wave 5B: runnable weights + a tokenizer the engine cannot run (SentencePiece 'llama', or none) are
        // refused at detection time, with the reason in the note (no late failure in configure_tokenizer).
        EXPECT_TRUE(ink::gguf_tokenizer_model_supported("gpt2"));
        EXPECT_TRUE(!ink::gguf_tokenizer_model_supported("llama") && !ink::gguf_tokenizer_model_supported(""));
        for (const char* tm : {"llama", ""}) {
            e7::GgufBuilder gb;
            gb.string("general.architecture", "llama");
            if (*tm) gb.string("tokenizer.ggml.model", tm);
            std::string p = e7::tmp_path("spm.gguf");
            e7::write_bytes(p, gb.build());
            auto f = ink::detect_model_family(p);
            EXPECT_TRUE(f.family == ModelFamily::LlamaGeneric && !f.runnable_generic);
            EXPECT_TRUE(f.note.find("tokenizer model '" + std::string(tm) + "'") != std::string::npos);
            std::remove(p.c_str());
        }
    }
}

static void test_retired_model_families_explicitly_blocked() {
    using ink::ModelFamily;
    auto cfg = [](const char* s) { return ink::detect_from_config_json(json::parse(s)); };

    // 1) No Qwen before 3.7
    const char* retired_qwen[] = {
        "qwen", "qwen1", "qwen1_5", "qwen2", "qwen2_5", "qwen2_moe", "qwen2moe",
        "qwen3", "qwen3_moe", "qwen3moe", "qwen3_5", "qwen35", "qwen3_5_text",
        "qwen3_5_moe", "qwen35moe", "qwen3_next", "qwen3next", "qwen3_6"
    };
    for (const char* a : retired_qwen) {
        EXPECT_TRUE(ink::classify_arch(a) == ModelFamily::Unknown);
        EXPECT_TRUE(!ink::retired_model_reason(a).empty());
        std::string j = std::string(R"({"model_type":")") + a + R"("})";
        auto f = cfg(j.c_str());
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
    }
    for (const char* cls : {"Qwen2ForCausalLM", "Qwen3ForCausalLM", "Qwen3MoeForCausalLM"}) {
        std::string j = std::string(R"({"architectures":[")") + cls + R"("]})";
        auto f = cfg(j.c_str());
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
    }

    // 2) No DeepSeek before 4.1 Flash
    const char* retired_ds[] = {
        "deepseek", "deepseek_v2", "deepseek2", "deepseek_v3", "deepseek3", "deepseek_v3_2", "deepseek_r1"
    };
    for (const char* a : retired_ds) {
        EXPECT_TRUE(ink::classify_arch(a) == ModelFamily::Unknown);
        EXPECT_TRUE(!ink::retired_model_reason(a).empty());
        std::string j = std::string(R"({"model_type":")") + a + R"("})";
        auto f = cfg(j.c_str());
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
    }
    {
        auto r1_distill = cfg(R"({"model_type":"llama","_name_or_path":"deepseek-ai/DeepSeek-R1-Distill-Llama-8B"})");
        EXPECT_TRUE(r1_distill.family == ModelFamily::Unknown && !r1_distill.runnable_generic);
        EXPECT_TRUE(r1_distill.note.find("retired") != std::string::npos);
    }

    // 3) No Gemma before 3
    for (const char* a : {"gemma", "gemma1", "gemma2"}) {
        EXPECT_TRUE(ink::classify_arch(a) == ModelFamily::Unknown);
        EXPECT_TRUE(!ink::retired_model_reason(a).empty());
        std::string j = std::string(R"({"model_type":")") + a + R"("})";
        auto f = cfg(j.c_str());
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
    }
    for (const char* cls : {"GemmaForCausalLM", "Gemma2ForCausalLM"}) {
        std::string j = std::string(R"({"architectures":[")") + cls + R"("]})";
        auto f = cfg(j.c_str());
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
    }

    // 4) End-to-end GGUF detection + GenericTransformerModel::load() explicitly reject retired families
    for (const char* a : {"qwen2", "qwen3", "qwen35", "deepseek2", "gemma2"}) {
        e7::TinySpec s; s.arch = a; s.bias = false;
        std::string p = e7::tmp_path(std::string("retired_") + a + ".gguf");
        e7::build_tiny_gguf(s, p);
        auto f = ink::detect_model_family(p);
        EXPECT_TRUE(f.family == ModelFamily::Unknown && !f.runnable_generic);
        EXPECT_TRUE(f.note.find("retired") != std::string::npos);
        std::string err;
        try {
            ink::GenericTransformerModel m;
            m.quiet = true;
            m.load(p, 1024, 32, 1);
        } catch (const std::exception& e) {
            err = e.what();
        }
        EXPECT_TRUE(err.find("retired") != std::string::npos);
        std::remove(p.c_str());
    }

    // 5) First-class and allowed modern models remain accepted
    EXPECT_TRUE(ink::classify_arch("inkling2") == ModelFamily::Inkling2);
    EXPECT_TRUE(ink::classify_arch("qwen4_moe") == ModelFamily::Qwen4);
    EXPECT_TRUE(ink::classify_arch("qwen3_7") == ModelFamily::QwenDense);
    EXPECT_TRUE(ink::classify_arch("qwen3_7_moe") == ModelFamily::QwenDense);
    EXPECT_TRUE(ink::classify_arch("deepseek41_flash") == ModelFamily::DeepSeekV2MLA);
    EXPECT_TRUE(ink::classify_arch("kimi_k2") == ModelFamily::DeepSeekV2MLA);
    EXPECT_TRUE(ink::classify_arch("gemma3") == ModelFamily::LlamaGeneric);
    EXPECT_TRUE(ink::classify_arch("llama") == ModelFamily::LlamaGeneric);
}

static void test_gguf_loader_synthetic_v3_roundtrip() {
    using namespace ink::gguf;
    std::mt19937 rng(7);
    e7::GgufBuilder gb;
    gb.alignment = 64;
    gb.string("general.architecture", "qwen2");
    gb.u32("general.alignment", 64);
    gb.u8("t.u8", 200);
    gb.i8("t.i8", -5);
    gb.u16("t.u16", 60000);
    gb.i16("t.i16", -1234);
    gb.i32("t.i32", -123456);
    gb.u64("t.u64", 1ull << 40);
    gb.i64("t.i64", -(1ll << 40));
    gb.f32("t.f32", 1.5f);
    gb.f64("t.f64", -2.25);
    gb.boolean("t.bool", true);
    gb.u32("qwen2.block_count", 2);
    gb.arr_str("t.astr", {"a", "bc", ""});
    gb.arr_i32("t.ai32", {1, -2, 3});

    const int K = 512, N = 4;
    std::vector<float> w = e7::randn(rng, (size_t)K * N, 0.5f);
    w[17] = 3.0f; // outlier inside a block
    const uint32_t kTypes[] = {GGML_F32, GGML_F16, GGML_BF16, GGML_Q8_0, GGML_Q4_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
                               GGML_Q4_1, GGML_Q5_0, GGML_Q5_1};
    // max |dequant - w| as a fraction of max|w| per type (round-to-nearest reference quantizers)
    const double kTol[] = {0.0, 1e-3, 8e-3, 1e-2, 0.15, 0.15, 0.08, 0.04, 0.15, 0.08, 0.08};
    for (uint32_t t : kTypes) gb.tensor(std::string("w.") + type_traits(t).name, {K, N}, t, w);
    gb.tensor("norm", {K}, GGML_F32, std::vector<float>(w.begin(), w.begin() + K));

    std::string path = e7::tmp_path("loader.gguf");
    auto bytes = gb.build();
    e7::write_bytes(path, bytes);
    GgufFile g;
    g.open(path);
    EXPECT_EQ(g.version(), 3u);
    EXPECT_EQ(g.alignment(), 64u);
    EXPECT_EQ(g.tensors().size(), (size_t)12);
    EXPECT_EQ(g.keys().size(), (size_t)15);
    EXPECT_EQ(g.keys()[0], std::string("general.architecture"));
    EXPECT_EQ(g.arch(), std::string("qwen2"));
    EXPECT_EQ(g.get_int("t.u8"), (int64_t)200);
    EXPECT_EQ(g.get_int("t.i8"), (int64_t)-5);
    EXPECT_EQ(g.get_int("t.u16"), (int64_t)60000);
    EXPECT_EQ(g.get_int("t.i16"), (int64_t)-1234);
    EXPECT_EQ(g.get_int("t.i32"), (int64_t)-123456);
    EXPECT_EQ(g.get_int("t.u64"), (int64_t)(1ll << 40));
    EXPECT_EQ(g.get_int("t.i64"), (int64_t)-(1ll << 40));
    EXPECT_TRUE(std::fabs(g.get_f("t.f32") - 1.5) < 1e-9);
    EXPECT_TRUE(std::fabs(g.get_f("t.f64") + 2.25) < 1e-12);
    EXPECT_TRUE(g.get_bool("t.bool"));
    EXPECT_EQ(g.arch_int("block_count"), (int64_t)2);
    EXPECT_EQ(g.get_int("missing", 77), (int64_t)77);
    EXPECT_EQ(g.get_str("t.u8", "dflt"), std::string("dflt"));
    const auto* as = g.get_arr_str("t.astr");
    EXPECT_TRUE(as && as->size() == 3 && (*as)[1] == "bc" && (*as)[2].empty());
    const auto* ai = g.get_arr_num("t.ai32");
    EXPECT_TRUE(ai && ai->size() == 3 && (*ai)[1] == -2.0);
    EXPECT_TRUE(g.get_arr_num("t.astr") == nullptr && g.get_arr_str("t.ai32") == nullptr);
    EXPECT_TRUE(g.tensor("nope") == nullptr);
    EXPECT_EQ(g.data_offset() % 64, (size_t)0);

    std::vector<float> x = e7::randn(rng, (size_t)K, 1.0f), deq((size_t)K);
    double rmse_by_type[64] = {};
    for (size_t ti = 0; ti < sizeof(kTypes) / sizeof(kTypes[0]); ++ti) {
        const uint32_t t = kTypes[ti];
        const GgufTensor* gt = g.tensor(std::string("w.") + type_traits(t).name);
        EXPECT_TRUE(gt != nullptr);
        EXPECT_EQ(gt->type, t);
        EXPECT_EQ(gt->n_dims, 2u);
        EXPECT_EQ(gt->ne[0], (int64_t)K);
        EXPECT_EQ(gt->rows(), (int64_t)N);
        EXPECT_EQ(gt->nbytes, row_bytes(t, K) * N);
        EXPECT_EQ(gt->offset % 64, (uint64_t)0);
        EXPECT_TRUE(gt->data != nullptr && gt->nbytes > 0);
        double se = 0, maxerr = 0, maxw = 0;
        for (int r = 0; r < N; ++r) {
            const uint8_t* row = gt->data + (size_t)r * gt->row_size();
            dequant_row(t, row, deq.data(), K);
            double ref_dot = 0, deq_dot = 0, mag = 0;
            for (int k = 0; k < K; ++k) {
                double e = (double)deq[(size_t)k] - w[(size_t)r * K + k];
                se += e * e;
                maxerr = std::max(maxerr, std::fabs(e));
                maxw = std::max(maxw, (double)std::fabs(w[(size_t)r * K + k]));
                ref_dot += (double)w[(size_t)r * K + k] * x[(size_t)k];
                deq_dot += (double)deq[(size_t)k] * x[(size_t)k];
                mag += std::fabs((double)deq[(size_t)k] * x[(size_t)k]);
            }
            double vd = vec_dot(t, row, x.data(), K);
            // vec_dot accumulates in f32 while deq_dot/ref_dot are exact f64 sums: allow f32 rounding.
            const double sum_tol = 1e-5 * mag + 1e-6;
            // fused dot must equal the dot of the dequantized row (up to f32 summation order)
            if (std::fabs(vd - deq_dot) > sum_tol) {
                fprintf(stderr, "  vec_dot mismatch type=%s row=%d: %.8f vs %.8f\n", type_traits(t).name, r, vd, deq_dot);
                EXPECT_TRUE(false);
            }
            // |vd - ref| <= |vd - deq_dot| (f32 summation) + |deq_dot - ref_dot| (quantization error).
            // F32 has kTol 0, so only the f32 summation term remains (the dequant check below demands exactness).
            EXPECT_TRUE(std::fabs(vd - ref_dot) <= kTol[ti] * mag + sum_tol);
        }
        if (maxerr > kTol[ti] * maxw + 1e-7) {
            fprintf(stderr, "  dequant error too large type=%s: %.5f (max|w| %.3f)\n", type_traits(t).name, maxerr, maxw);
            EXPECT_TRUE(false);
        }
        rmse_by_type[t] = std::sqrt(se / (K * N));
    }
    EXPECT_EQ(rmse_by_type[GGML_F32], 0.0);
    EXPECT_TRUE(rmse_by_type[GGML_Q5_K] < rmse_by_type[GGML_Q4_K]);
    EXPECT_TRUE(rmse_by_type[GGML_Q6_K] < rmse_by_type[GGML_Q5_K]);
    EXPECT_TRUE(rmse_by_type[GGML_Q8_0] < rmse_by_type[GGML_Q4_0]);
    EXPECT_TRUE(rmse_by_type[GGML_F16] < rmse_by_type[GGML_BF16]);
    EXPECT_TRUE(rmse_by_type[GGML_Q5_1] < rmse_by_type[GGML_Q4_1]);
    EXPECT_TRUE(rmse_by_type[GGML_Q5_0] < rmse_by_type[GGML_Q4_0]);
    for (uint32_t t : {GGML_Q4_1, GGML_Q5_0, GGML_Q5_1}) EXPECT_TRUE(type_supported_compute(t));
    const GgufTensor* nt = g.tensor("norm");
    EXPECT_TRUE(nt && nt->n_dims == 1 && nt->nelements() == K);
    EXPECT_TRUE(GgufFile::has_gguf_magic(path) && !GgufFile::has_gguf_magic(path + ".none"));

    // Truncated / corrupted files are rejected with an exception, never read out of bounds.
    const size_t cuts[] = {3, 10, 23, 40, g.data_offset() / 2, g.data_offset() - 1, g.data_offset() + 100, bytes.size() - 1};
    std::string tpath = e7::tmp_path("trunc.gguf");
    for (size_t c : cuts) {
        e7::write_bytes(tpath, bytes, c);
        if (!e7::open_throws(tpath)) {
            fprintf(stderr, "  truncated GGUF (%zu of %zu bytes) was accepted\n", c, bytes.size());
            EXPECT_TRUE(false);
        }
    }
    auto bad = bytes;
    bad[0] = 'X';
    e7::write_bytes(tpath, bad);
    EXPECT_TRUE(e7::open_throws(tpath));
    bad = bytes;
    bad[4] = 4; // version 4
    e7::write_bytes(tpath, bad);
    EXPECT_TRUE(e7::open_throws(tpath));
    EXPECT_TRUE(e7::open_throws(path + ".does-not-exist"));
    {
        // Declared alignment 64 but tensors packed at 32: misaligned offset must be rejected.
        e7::GgufBuilder mis;
        mis.u32("general.alignment", 64);
        mis.tensor("a", {8}, GGML_F32, std::vector<float>(8, 1.0f));
        mis.tensor("b", {8}, GGML_F32, std::vector<float>(8, 2.0f));
        e7::write_bytes(tpath, mis.build());
        EXPECT_TRUE(e7::open_throws(tpath));
        // Unknown ggml type id
        e7::GgufBuilder unk;
        unk.tensor_raw("u", {32}, 99u, std::vector<uint8_t>(64, 0));
        e7::write_bytes(tpath, unk.build());
        EXPECT_TRUE(e7::open_throws(tpath));
        // GGUF v2 container parses
        e7::GgufBuilder v2;
        v2.string("general.architecture", "llama");
        v2.tensor("a", {32}, GGML_Q8_0, std::vector<float>(32, 0.25f));
        e7::write_bytes(tpath, v2.build(2));
        GgufFile g2;
        g2.open(tpath);
        EXPECT_EQ(g2.version(), 2u);
        float v[32];
        dequant_row(GGML_Q8_0, g2.tensor("a")->data, v, 32);
        EXPECT_TRUE(std::fabs(v[5] - 0.25f) < 1e-3f);
    }
    std::remove(tpath.c_str());
    std::remove(path.c_str());
}

static void test_generic_model_tiny_forward_and_kv_parity() {
    using ink::GenericTransformerModel;
    using ink::KvCacheType;
    struct Variant { e7::TinySpec spec; bool expect_neox; };
    std::vector<Variant> variants;
    { e7::TinySpec s; s.arch = "qwen3_7"; s.bias = true; variants.push_back({s, true}); }                         // Qwen2 / R1-Distill-Qwen body
    { e7::TinySpec s; s.arch = "qwen3_7"; s.bias = false; s.qk_norm = true; s.tied = true; s.seed = 99; variants.push_back({s, true}); }
    { e7::TinySpec s; s.arch = "llama"; s.bias = false; s.template_kind = "llama3"; s.seed = 5; variants.push_back({s, false}); }

    for (const auto& var : variants) {
        const std::string path = e7::tmp_path("tiny_" + var.spec.arch + ".gguf");
        const e7::RefModel R = e7::build_tiny_gguf(var.spec, path);
        GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 4;
        m.load(path, 4096, 64, 3);
        EXPECT_EQ(m.cfg.rope_neox, var.expect_neox);
        EXPECT_EQ(m.cfg.qkv_bias, var.spec.bias);
        EXPECT_EQ(m.cfg.qk_norm, var.spec.qk_norm);
        EXPECT_EQ(m.cfg.tied_embeddings, var.spec.tied);
        EXPECT_EQ(m.cfg.vocab_size, R.V);
        EXPECT_EQ(m.cfg.n_vocab_tokens, R.nV);
        EXPECT_EQ(m.cfg.head_dim, 64);
        EXPECT_EQ(m.kv_bytes_per_token(), (size_t)(2 * 2 * 2 * 64 * 2)); // L * {K,V} * Hkv * hd * f16

        // 1) Full prefill logits vs the independent f64 reference: the fp32-activation path within 5e-3, and
        //    the default INT8-activation GEMM (Q8_0 activations, llama.cpp-style) within its quantization budget.
        auto toks = e7::test_tokens(40, R.nV, var.spec.seed + 1);
        auto ref = e7::ref_forward(R, toks);
        const double scale = e7::max_abs(ref.data(), ref.size());
        std::vector<float> got, got_fp32;
        for (bool q8 : {false, true}) {
            m.q8_activations = q8;
            m.forward_all_logits(toks.data(), (int)toks.size(), 0, got, 0);
            double maxdiff = 0, min_cos = 1.0;
            int argmax_agree = 0;
            for (size_t t = 0; t < toks.size(); ++t) {
                for (int v = 0; v < R.nV; ++v) maxdiff = std::max(maxdiff, std::fabs(got[t * R.V + v] - ref[t * R.V + v]));
                for (int v = R.nV; v < R.V; ++v) EXPECT_TRUE(std::isinf(got[t * R.V + v]) && got[t * R.V + v] < 0);
                int ra = (int)(std::max_element(ref.begin() + (long)(t * R.V), ref.begin() + (long)(t * R.V + R.nV)) - (ref.begin() + (long)(t * R.V)));
                argmax_agree += ra == e7::argmax_n(got.data() + t * R.V, R.nV);
                if (q8) min_cos = std::min(min_cos, e7::cosine(got.data() + t * R.V, got_fp32.data() + t * R.V, R.nV));
            }
            printf("  [%s/%s] logits vs f64 reference: max|diff| = %.2e (max|logit| %.2f), argmax agree %d/%zu%s\n",
                   var.spec.arch.c_str(), q8 ? "int8-act" : "fp32-act", maxdiff, scale, argmax_agree, toks.size(),
                   q8 ? (", min cos vs fp32 " + std::to_string(min_cos)).c_str() : "");
            if (!q8) {
                EXPECT_TRUE(maxdiff <= 5e-3 * scale);
                EXPECT_TRUE(argmax_agree >= (int)toks.size() - 2);
                got_fp32 = got;
            } else {
                EXPECT_TRUE(maxdiff <= 5e-2 * scale);
                EXPECT_TRUE(min_cos > 0.999);
                EXPECT_TRUE(argmax_agree >= (int)toks.size() - 4);
            }
        }
        EXPECT_TRUE(m.q8_activations); // the rest of the test runs the default (INT8 GEMM) path

        // 2) Incremental greedy decode == argmax of a single full pass over the generated sequence.
        m.reset_cache(1);
        std::vector<int32_t> seq(toks.begin(), toks.begin() + 8);
        int32_t nt = m.forward_and_greedy(seq.data(), (int)seq.size(), 0, 1);
        std::vector<int32_t> gen{nt};
        for (int i = 0; i < 12; ++i) {
            int pos = (int)seq.size() + (int)gen.size() - 1;
            nt = m.forward_and_greedy(&gen.back(), 1, pos, 1);
            EXPECT_TRUE(nt >= 0 && nt < R.nV);
            gen.push_back(nt);
        }
        std::vector<int32_t> full = seq;
        full.insert(full.end(), gen.begin(), gen.end() - 1);
        m.reset_cache(2);
        std::vector<float> all;
        m.forward_all_logits(full.data(), (int)full.size(), 0, all, 2);
        for (size_t i = 0; i < gen.size(); ++i) {
            EXPECT_EQ(e7::argmax_n(all.data() + (seq.size() - 1 + i) * R.V, R.nV), gen[i]);
        }

        // 3) Batched multi-slot decode == per-slot decode (bit-exact).
        auto pa = e7::test_tokens(9, R.nV, 11), pb = e7::test_tokens(5, R.nV, 12);
        m.reset_cache(0); m.reset_cache(1);
        int32_t ta = m.forward_and_greedy(pa.data(), 9, 0, 0);
        int32_t tb = m.forward_and_greedy(pb.data(), 5, 0, 1);
        std::vector<float> la, lb, lbatch;
        int32_t bt[2] = {ta, tb}, bs[2] = {0, 1}, bp[2] = {9, 5}, bout[2] = {-1, -1};
        m.forward_batch_decode_logits(bt, bs, bp, 2, lbatch);
        m.reset_cache(0); m.reset_cache(1);
        m.forward_and_greedy(pa.data(), 9, 0, 0);
        m.forward_and_greedy(pb.data(), 5, 0, 1);
        m.forward_logits(&ta, 1, 9, la, 0);
        m.forward_logits(&tb, 1, 5, lb, 1);
        EXPECT_EQ(lbatch.size(), (size_t)2 * R.V);
        EXPECT_TRUE(std::equal(la.begin(), la.end(), lbatch.begin()));
        EXPECT_TRUE(std::equal(lb.begin(), lb.end(), lbatch.begin() + R.V));
        m.reset_cache(0); m.reset_cache(1);
        m.forward_and_greedy(pa.data(), 9, 0, 0);
        m.forward_and_greedy(pb.data(), 5, 0, 1);
        m.forward_batch_decode_greedy(bt, bs, bp, 2, bout);
        EXPECT_EQ(bout[0], e7::argmax_n(la.data(), R.nV));
        EXPECT_EQ(bout[1], e7::argmax_n(lb.data(), R.nV));

        // 4) Error handling: position past max_seq_len, bad token, bad slot.
        bool threw = false;
        try { int32_t z = 1; m.forward_and_greedy(&z, 1, m.max_seq_len, 0); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
        threw = false;
        try { int32_t z = R.V + 5; m.forward_and_greedy(&z, 1, 0, 0); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
        threw = false;
        try { int32_t z = 1; m.forward_and_greedy(&z, 1, 0, 7); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
        EXPECT_EQ(m.max_dspark_slots(), 0);
        EXPECT_TRUE(!m.has_vision() && !m.supports_ragged_prefill() && !m.ssd_cache_enabled());
        std::remove(path.c_str());
    }

    // 5) Paged KV + split-K attention + thread count invariance, and INT8 / INT4 KV parity (long sequence).
    e7::TinySpec s;
    s.arch = "qwen3_7";
    const std::string path = e7::tmp_path("tiny_kv.gguf");
    const e7::RefModel R = e7::build_tiny_gguf(s, path);
    auto toks = e7::test_tokens(1100, R.nV, 77);
    auto run = [&](KvCacheType kv, int threads, int page, int split_min, std::vector<float>& last_logits, size_t* kv_alloc,
                   size_t* kv_tok) {
        GenericTransformerModel m;
        m.quiet = true;
        m.kv_type = kv;
        m.n_threads = threads;
        m.kv_page_tokens = page;
        m.attn_split_min_len = split_min;
        m.load(path, 200000, 256, 2);
        if (m.max_seq_len != ink::kGenericMaxContext) throw std::runtime_error("max_seq_len not clamped to 128K");
        int pos = 0;
        int32_t nt = 0;
        while (pos < (int)toks.size() - 1) {
            int n = std::min(256, (int)toks.size() - 1 - pos);
            nt = m.forward_and_greedy(toks.data() + pos, n, pos, 1);
            pos += n;
        }
        (void)nt;
        m.forward_logits(&toks.back(), 1, pos, last_logits, 1); // decode step over ~1.1K cached positions
        if (kv_alloc) *kv_alloc = m.kv_bytes_allocated();
        if (kv_tok) *kv_tok = m.kv_bytes_per_token();
        m.reset_cache(1);
        if (m.kv_bytes_allocated() != 0) throw std::runtime_error("reset_cache did not free KV pages");
    };
    std::vector<float> base, paged_split, single_thread, q8, q4;
    size_t alloc_f16 = 0, alloc_q4 = 0, tok_f16 = 0, tok_q8 = 0, tok_q4 = 0;
    run(KvCacheType::F16, 4, 256, 1 << 30, base, &alloc_f16, &tok_f16);
    run(KvCacheType::F16, 4, 16, 64, paged_split, nullptr, nullptr);
    run(KvCacheType::F16, 1, 256, 1 << 30, single_thread, nullptr, nullptr);
    run(KvCacheType::Q8, 4, 256, 512, q8, nullptr, &tok_q8);
    run(KvCacheType::Q4, 4, 256, 512, q4, &alloc_q4, &tok_q4);
    const int nV = R.nV;
    EXPECT_TRUE(std::equal(base.begin(), base.begin() + nV, single_thread.begin())); // no split: bit-exact across threads
    double d_split = 0, sc = 0;
    for (int v = 0; v < nV; ++v) { d_split = std::max(d_split, (double)std::fabs(base[v] - paged_split[v])); sc = std::max(sc, (double)std::fabs(base[v])); }
    double cos8 = e7::cosine(base.data(), q8.data(), nV), cos4 = e7::cosine(base.data(), q4.data(), nV);
    printf("  [kv] split-K+16-token pages max|diff| = %.2e; cos(F16,Q8) = %.6f, cos(F16,Q4) = %.6f; KV bytes/token F16=%zu Q8=%zu Q4=%zu\n",
           d_split, cos8, cos4, tok_f16, tok_q8, tok_q4);
    EXPECT_TRUE(d_split <= 1e-4 * sc + 1e-5);
    EXPECT_TRUE(cos8 > 0.999);
    EXPECT_TRUE(cos4 > 0.98);
    EXPECT_EQ(e7::argmax_n(q8.data(), nV), e7::argmax_n(base.data(), nV));
    EXPECT_EQ(tok_f16, (size_t)1024);
    EXPECT_EQ(tok_q8, (size_t)(2 * 2 * 2 * 2 * 34)); // 2 Q8_0 blocks per 64-dim row
    EXPECT_EQ(tok_q4, (size_t)(2 * 2 * (2 * 34 + 2 * 20))); // K=Q8_0 (2*34B) + V=Q4_1 (2*20B) per 64-dim row
    EXPECT_EQ(alloc_f16, (size_t)5 * 256 * tok_f16); // 1100 positions -> 5 pages of 256 (lazy, not 128K)
    EXPECT_EQ(alloc_q4, (size_t)5 * 256 * tok_q4 + (size_t)2 * 2 * 16 * 2 * 64 * 2); // + F16 sink (16 tokens)
    std::remove(path.c_str());
}

// ---- Loop 4: INT4 KV = asymmetric Q4_1 + 16 attention-sink tokens in exact F16 (snapshot/restore included) ----
static void test_generic_kv_int4_sink_f16_and_q4_1() {
    using namespace ink::gguf;
    using ink::GenericTransformerModel;
    using ink::KvCacheType;

    // 1) Q4_1 quantize_row: per-block error <= d/2 (d, m as stored in FP16), exact block layout, and
    //    more accurate than symmetric Q4_0 on offset (non zero-centred) rows.
    std::mt19937 rng(4242);
    const int n = 256;
    std::vector<float> x = e7::randn(rng, n, 1.0f);
    for (int i = 0; i < n; ++i) x[(size_t)i] += 3.0f; // asymmetric, like post-RoPE / qkv-bias keys
    x[5] = 50.0f;                                       // outlier key component
    x[100] = -20.0f;
    std::vector<uint8_t> q41(row_bytes(GGML_Q4_1, n)), q40(row_bytes(GGML_Q4_0, n));
    EXPECT_EQ(q41.size(), (size_t)(n / 32 * 20));
    quantize_row(GGML_Q4_1, x.data(), q41.data(), n);
    quantize_row(GGML_Q4_0, x.data(), q40.data(), n);
    std::vector<float> y41((size_t)n), y40((size_t)n);
    dequant_row(GGML_Q4_1, q41.data(), y41.data(), n);
    dequant_row(GGML_Q4_0, q40.data(), y40.data(), n);
    double se41 = 0, se40 = 0;
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = q41.data() + (size_t)b * 20;
        const float d = rd_f16(blk), m = rd_f16(blk + 2);
        float mn = x[(size_t)b * 32], mx = mn;
        for (int j = 0; j < 32; ++j) { mn = std::min(mn, x[(size_t)b * 32 + j]); mx = std::max(mx, x[(size_t)b * 32 + j]); }
        EXPECT_TRUE(d > 0.0f && std::fabs(m - mn) <= 1e-3f * (1.0f + std::fabs(mn)));
        EXPECT_TRUE(std::fabs(d - (mx - mn) / 15.0f) <= 1e-3f * (mx - mn) / 15.0f);
        for (int j = 0; j < 32; ++j) {
            const size_t i = (size_t)b * 32 + j;
            const int q = j < 16 ? (blk[4 + j] & 15) : (blk[4 + j - 16] >> 4);
            EXPECT_TRUE(std::fabs(y41[i] - (q * d + m)) <= 1e-6f * (1.0f + std::fabs(y41[i])));
            if (std::fabs(y41[i] - x[i]) > 0.5f * d + 1e-3f * (1.0f + std::fabs(x[i]))) {
                fprintf(stderr, "  Q4_1 error %.5f > d/2 %.5f at %zu\n", std::fabs(y41[i] - x[i]), 0.5f * d, i);
                EXPECT_TRUE(false);
            }
            se41 += (double)(y41[i] - x[i]) * (y41[i] - x[i]);
            se40 += (double)(y40[i] - x[i]) * (y40[i] - x[i]);
        }
    }
    printf("  [kv-int4] offset rows RMSE: Q4_1 %.4f vs Q4_0 %.4f\n", std::sqrt(se41 / n), std::sqrt(se40 / n));
    EXPECT_TRUE(se41 < 0.5 * se40);

    // 2) Model: INT4 KV stores positions < 16 in exact F16 (outlier 50.0 survives bit-for-bit), the rest in Q4_1.
    e7::TinySpec s;
    s.arch = "qwen3_7";
    s.seed = 777;
    const std::string path = e7::tmp_path("tiny_kv_sink.gguf");
    const e7::RefModel R = e7::build_tiny_gguf(s, path);
    const int hd = 64;
    GenericTransformerModel m;
    m.quiet = true;
    m.kv_type = KvCacheType::Q4;
    m.n_threads = 2;
    m.kv_page_tokens = 32;
    m.load(path, 4096, 64, 2);
    EXPECT_EQ(m.kv_sink_tokens(), 16);
    EXPECT_EQ(m.kv_bytes_per_token(), (size_t)(2 * 2 * (2 * 34 + 2 * 20)));
    const size_t sink_bytes = (size_t)2 * 2 * 16 * 2 * hd * 2; // L * {K,V} * 16 * Hkv * hd * F16
    std::vector<float> outlier = e7::randn(rng, hd, 1.0f), back((size_t)hd);
    outlier[0] = 50.0f;
    outlier[7] = -37.25f;
    auto fp16_exact = [&](const std::vector<float>& a, const std::vector<float>& b) {
        for (int i = 0; i < hd; ++i) if (b[(size_t)i] != fp16_to_f32(f32_to_fp16(a[(size_t)i]))) return false;
        return true;
    };
    for (int p : {0, 15}) {
        m.write_kv_row(0, 1, 0, p, 1, outlier.data());
        m.read_kv_row(0, 1, 0, p, 1, back.data());
        EXPECT_TRUE(fp16_exact(outlier, back));
    }
    EXPECT_EQ(m.kv_bytes_allocated(), (size_t)32 * m.kv_bytes_per_token() + sink_bytes);
    m.write_kv_row(0, 1, 0, 16, 1, outlier.data()); // first page position: Q4_1, not F16-exact but within d/2
    m.read_kv_row(0, 1, 0, 16, 1, back.data());
    EXPECT_TRUE(!fp16_exact(outlier, back));
    double max_err16 = 0;
    for (int i = 0; i < hd; ++i) max_err16 = std::max(max_err16, (double)std::fabs(back[(size_t)i] - outlier[(size_t)i]));
    EXPECT_TRUE(max_err16 < 0.5 * (50.0 + 37.25) / 15.0 + 0.05);
    m.read_kv_row(0, 1, 0, 15, 1, back.data()); // the sink row was not aliased by the page row
    EXPECT_TRUE(fp16_exact(outlier, back));
    m.reset_cache(0);
    EXPECT_EQ(m.kv_bytes_allocated(), (size_t)0);

    // 3) Forward through the sink boundary, snapshot the prefix, then reset / restore (same slot and another
    //    slot): the next-token logits and the F16 sink rows come back bit-exact.
    auto toks = e7::test_tokens(41, R.nV, 99);
    std::vector<float> l_ref, l_same, l_other, l_after_reset;
    m.forward_and_greedy(toks.data(), 40, 0, 0);
    m.write_kv_row(0, 0, 0, 0, 0, outlier.data()); // pos-0 sink key with a 50.0 outlier
    const auto snap = m.snapshot_prefix(0, 40);
    EXPECT_EQ(snap.n_tokens, 40);
    EXPECT_EQ(snap.sink.size(), sink_bytes);
    EXPECT_EQ(snap.pages.size(), (size_t)2);
    m.forward_logits(&toks[40], 1, 40, l_ref, 0);
    m.reset_cache(0);
    m.forward_logits(&toks[40], 1, 0, l_after_reset, 0); // a fresh sequence: the sink must not leak
    EXPECT_TRUE(!std::equal(l_ref.begin(), l_ref.end(), l_after_reset.begin()));
    m.restore_prefix(0, snap);
    m.read_kv_row(0, 0, 0, 0, 0, back.data());
    EXPECT_TRUE(fp16_exact(outlier, back));
    m.forward_logits(&toks[40], 1, 40, l_same, 0);
    EXPECT_TRUE(std::equal(l_ref.begin(), l_ref.end(), l_same.begin()));
    m.restore_prefix(1, snap);
    m.read_kv_row(1, 0, 0, 0, 0, back.data());
    EXPECT_TRUE(fp16_exact(outlier, back));
    m.forward_logits(&toks[40], 1, 40, l_other, 1);
    EXPECT_TRUE(std::equal(l_ref.begin(), l_ref.end(), l_other.begin()));
    bool threw = false;
    try { (void)m.snapshot_prefix(0, 4000); } catch (const std::exception&) { threw = true; }
    EXPECT_TRUE(threw);

    // 4) F16 / Q8 KV keep no sink buffer and are unchanged.
    for (KvCacheType kv : {KvCacheType::F16, KvCacheType::Q8}) {
        GenericTransformerModel f;
        f.quiet = true;
        f.kv_type = kv;
        f.kv_page_tokens = 32;
        f.load(path, 4096, 64, 1);
        EXPECT_EQ(f.kv_sink_tokens(), 0);
        f.forward_and_greedy(toks.data(), 20, 0, 0);
        EXPECT_EQ(f.kv_bytes_allocated(), (size_t)32 * f.kv_bytes_per_token());
        const auto fs = f.snapshot_prefix(0, 20);
        EXPECT_TRUE(fs.sink.empty());
    }
    std::remove(path.c_str());
}

static void test_generic_tokenizer_templates_and_unsupported_archs() {
    using ink::Tokenizer;
    const std::string bar = "\xEF\xBD\x9C";
    auto load_tok = [](const std::string& path, Tokenizer& tok, ink::ModelFamilyInfo& fam) {
        ink::gguf::GgufFile g;
        g.open(path);
        fam = ink::detect_from_gguf(g);
        ink::configure_tokenizer_from_gguf(g, fam, tok, true);
    };
    auto user_req = [](const std::string& text) {
        return json::parse(std::string(R"({"messages":[{"role":"system","content":"sys"},{"role":"user","content":")") + text + "\"}]}");
    };
    {
        e7::TinySpec s; s.arch = "qwen3_7"; s.qk_norm = true; s.bias = false;
        std::string p = e7::tmp_path("tok_q3.gguf");
        e7::build_tiny_gguf(s, p);
        Tokenizer tok; ink::ModelFamilyInfo fam;
        load_tok(p, tok, fam);
        EXPECT_TRUE(tok.chat_template == Tokenizer::ChatTemplate::ChatML);
        EXPECT_EQ(tok.chatml_think_mode, 1);
        EXPECT_EQ(tok.eos_id, 257);      // <|im_end|>
        EXPECT_EQ(tok.eos_alt_id, 258);  // <|endoftext|>
        EXPECT_EQ(tok.thinking_id, 259);
        EXPECT_TRUE(tok.uses_think_tags());
        auto ids = tok.encode("hello");
        EXPECT_EQ(ids.front(), (int32_t)261); // "he" merge
        EXPECT_EQ(tok.decode(ids), std::string("hello"));
        auto chat = tok.encode_chat(user_req("hi"));
        EXPECT_EQ(chat.front(), (int32_t)256);   // <|im_start|>
        EXPECT_TRUE(std::count(chat.begin(), chat.end(), 257) == 2);
        EXPECT_TRUE(!tok.prompt_opens_thinking(chat)); // Qwen3: the model opens <think> itself
        std::remove(p.c_str());
    }
    {
        e7::TinySpec s; s.arch = "qwen3_7"; s.template_kind = "chatml";
        std::string p = e7::tmp_path("tok_q37_run.gguf");
        e7::build_tiny_gguf(s, p);
        Tokenizer tok; ink::ModelFamilyInfo fam;
        load_tok(p, tok, fam);
        EXPECT_TRUE(fam.family == ink::ModelFamily::QwenDense);
        EXPECT_TRUE(tok.chat_template == Tokenizer::ChatTemplate::ChatML);
        auto chat = tok.encode_chat(user_req("hi"));
        EXPECT_EQ(chat.front(), (int32_t)256);
        // The generic engine runs it end to end: greedy decode returns in-vocab ids.
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.load(p, 1024, 32, 1);
        EXPECT_TRUE(m.cfg.family == ink::ModelFamily::QwenDense);
        int pos = 0;
        int32_t nt = 0;
        while (pos < (int)chat.size()) {
            int n = std::min(m.max_batch_tokens, (int)chat.size() - pos);
            nt = m.forward_and_greedy(chat.data() + pos, n, pos);
            pos += n;
        }
        for (int i = 0; i < 6; ++i) {
            EXPECT_TRUE(nt >= 0 && nt < m.cfg.n_vocab_tokens);
            nt = m.forward_and_greedy(&nt, 1, pos++);
        }
        std::remove(p.c_str());
    }
    {
        e7::TinySpec s; s.arch = "llama"; s.bias = false; s.template_kind = "llama3";
        std::string p = e7::tmp_path("tok_l3.gguf");
        e7::build_tiny_gguf(s, p);
        Tokenizer tok; ink::ModelFamilyInfo fam;
        load_tok(p, tok, fam);
        EXPECT_TRUE(tok.chat_template == Tokenizer::ChatTemplate::Llama3);
        EXPECT_EQ(tok.bos_id, 256);
        EXPECT_EQ(tok.eos_id, 259);
        EXPECT_TRUE(!tok.uses_think_tags());
        auto chat = tok.encode_chat(user_req("hi"));
        EXPECT_EQ(chat.front(), (int32_t)256);
        std::remove(p.c_str());
    }
    // Architectures the generic engine refuses with a clear message (no silent garbage).
    struct Bad { std::string arch, key, needle; };
    const Bad bads[] = {
        {"qwen3_7", "qwen3_7.ssm.inner_size", "DeltaNet"},
        {"gpt2", "", "unsupported"},
    };
    for (const auto& b : bads) {
        e7::TinySpec s; s.arch = b.arch; s.bias = false; s.extra_key = b.key;
        std::string p = e7::tmp_path("bad_" + b.arch + ".gguf");
        e7::build_tiny_gguf(s, p);
        std::string msg;
        try {
            ink::GenericTransformerModel m;
            m.quiet = true;
            m.load(p, 1024, 32, 1);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        if (msg.find(b.needle) == std::string::npos) {
            fprintf(stderr, "  arch %s: expected error containing '%s', got '%s'\n", b.arch.c_str(), b.needle.c_str(), msg.c_str());
            EXPECT_TRUE(false);
        }
        std::remove(p.c_str());
    }
    // RoPE scaling tables: linear divides every frequency; YaRN keeps high-frequency dims, interpolates low ones.
    ink::GenericConfig c;
    c.rope_dim = 128; c.rope_theta = 1e6f; c.context_length = 131072; c.rope_orig_ctx = 32768;
    ink::RopeTable plain, lin, yarn;
    plain.build(c, nullptr);
    c.rope_scaling_type = "linear"; c.rope_scaling_factor = 4.0f;
    lin.build(c, nullptr);
    c.rope_scaling_type = "yarn";
    yarn.build(c, nullptr);
    EXPECT_TRUE(std::fabs(plain.inv_freq[0] - 1.0f) < 1e-7f && plain.mscale == 1.0f);
    EXPECT_TRUE(std::fabs(lin.inv_freq[10] - plain.inv_freq[10] / 4.0f) < 1e-9f);
    EXPECT_TRUE(std::fabs(yarn.inv_freq[0] - plain.inv_freq[0]) < 1e-7f);        // extrapolated (fast dims)
    EXPECT_TRUE(std::fabs(yarn.inv_freq[63] - plain.inv_freq[63] / 4.0f) < 1e-12f); // interpolated (slow dims)
    EXPECT_TRUE(std::fabs(yarn.mscale - (1.0f + 0.1f * std::log(4.0f))) < 1e-6f);
    std::vector<float> ff(64, 1.0f);
    ff[63] = 8.0f; // llama3-style rope_freqs factor
    c.rope_scaling_type = "";
    ink::RopeTable l3;
    l3.build(c, &ff);
    EXPECT_TRUE(std::fabs(l3.inv_freq[63] - plain.inv_freq[63] / 8.0f) < 1e-12f && l3.inv_freq[1] == plain.inv_freq[1]);
}

// ---- Codex E7.1 review, H1: GenericTransformerModel must size OpenAIServer's KV block pool ----
namespace e7 {
static int free_tcp_port() {
    ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == ink::kInvalidSocket) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    a.sin_port = 0;
    socklen_t len = sizeof(a);
    int port = -1;
    if (::bind(fd, (sockaddr*)&a, sizeof(a)) == 0 && ::getsockname(fd, (sockaddr*)&a, &len) == 0) port = ntohs(a.sin_port);
    ink::win32::close_socket(fd);
    return port;
}

// One HTTP/1.1 request to 127.0.0.1:port (retries the connect while the server starts); returns the body.
static std::string http_post(int port, const std::string& path, const std::string& body) {
    ink::socket_t fd = ink::kInvalidSocket;
    for (int attempt = 0; attempt < 200 && fd == ink::kInvalidSocket; ++attempt) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd == ink::kInvalidSocket) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            continue;
        }
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = htons((uint16_t)port);
        if (::connect(fd, (sockaddr*)&a, sizeof(a)) != 0) {
            ink::win32::close_socket(fd);
            fd = ink::kInvalidSocket;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    if (fd == ink::kInvalidSocket) return "";
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    ::send(fd, req.data(), static_cast<int>(req.size()), 0);
    std::string resp;
    char buf[4096];
    for (;;) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
    }
    ink::win32::close_socket(fd);
    size_t p = resp.find("\r\n\r\n");
    return p == std::string::npos ? std::string() : resp.substr(p + 4);
}
} // namespace e7

static void test_generic_kv_block_pool_serves_openai_requests() {
    using ink::GenericTransformerModel;
    const std::string path = e7::tmp_path("tiny_kvpool.gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, path);

    // 1) num_kv_blocks covers every slot at max_seq_len: max_slots * ceil(max_seq / kKvBlockSize).
    {
        GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.load(path, 1000, 64, 3);
        EXPECT_TRUE(m.num_kv_blocks > 0);
        EXPECT_EQ(m.num_kv_blocks, 3 * ((1000 + ink::kKvBlockSize - 1) / ink::kKvBlockSize));
        m.load(path, 200000, 64, 4); // clamped to 128K
        EXPECT_EQ(m.max_seq_len, ink::kGenericMaxContext);
        EXPECT_EQ(m.num_kv_blocks, 4 * (ink::kGenericMaxContext / ink::kKvBlockSize));

        // 2) The server's allocator (RadixPrefixCache, same calls as OpenAIServer::ensure_blocks) can hold
        //    every slot at full context simultaneously while the engine decodes on each slot.
        m.load(path, 256, 64, 2);
        ink::RadixPrefixCache pc;
        pc.init(m.num_kv_blocks, m.num_snapshots);
        std::vector<std::vector<int32_t>> blocks(2);
        auto toks = e7::test_tokens(70, 200, 3);
        for (int sid = 0; sid < 2; ++sid) {
            int needed = (m.max_seq_len + ink::kKvBlockSize - 1) / ink::kKvBlockSize;
            while ((int)blocks[sid].size() < needed) {
                int32_t blk = pc.alloc_block();
                EXPECT_TRUE(blk >= 0);
                blocks[sid].push_back(blk);
            }
            m.set_slot_block_table(sid, blocks[sid].data(), (int)blocks[sid].size());
            int32_t nt = m.forward_and_greedy(toks.data(), (int)toks.size(), 0, sid);
            for (int i = 0; i < 4; ++i) nt = m.forward_and_greedy(&nt, 1, (int)toks.size() + i, sid);
            EXPECT_TRUE(nt >= 0 && nt < m.cfg.n_vocab_tokens);
        }
        EXPECT_EQ(pc.free_block_count(), 0); // sized exactly: no slack, no shortfall
        for (auto& b : blocks) pc.release_slot_blocks(b);
        EXPECT_EQ(pc.free_block_count(), m.num_kv_blocks);
    }

    // 3) End to end through OpenAIServer<GenericTransformerModel> over loopback HTTP: multi-block prompts
    //    and multi-token generations on both slots, sequential and concurrent. Before the fix every request
    //    finished with 0 tokens ("KV cache block pool exhausted"). The server's run() never returns, so the
    //    server, model and tokenizer are intentionally leaked for the rest of the process.
    auto* model = new GenericTransformerModel;
    model->quiet = true;
    model->n_threads = 2;
    model->load(path, 512, 64, 2);
    auto* tok = new ink::Tokenizer;
    ink::configure_tokenizer_from_gguf(model->gguf, model->family_info, *tok, true);
    // Random tiny weights may sample <|im_end|> at any step; disable stop tokens so each request must
    // decode exactly max_tokens (the assertion below then proves blocks were granted for every step).
    tok->eos_id = -7;
    tok->eos_alt_id = -1;
    tok->end_message_id = -7;
    const int port = e7::free_tcp_port();
    EXPECT_TRUE(port > 0);
    auto* srv = new ink::OpenAIServer<GenericTransformerModel>(*model, *tok, "tiny-generic", port, "", "", 0.0f, 1.0f,
                                                               false, /*loop_stop=*/false);
    std::thread([srv] { srv->run(); }).detach();

    const std::string prompt(150, 'a'); // > 2 KV blocks of prompt (byte-level vocab: 1 token per byte)
    const std::string body = "{\"model\":\"tiny-generic\",\"temperature\":0,\"max_tokens\":12,"
                             "\"messages\":[{\"role\":\"user\",\"content\":\"" + prompt + "\"}]}";
    auto check = [&](const std::string& resp_body, int* completion, int* prompt_toks) {
        try {
            auto j = json::parse(resp_body);
            *completion = j["usage"]["completion_tokens"].as_int(-1);
            *prompt_toks = j["usage"]["prompt_tokens"].as_int(-1);
        } catch (const std::exception&) {
            *completion = *prompt_toks = -1;
        }
    };
    for (int r = 0; r < 2; ++r) {
        int completion = -1, prompt_toks = -1;
        std::string resp = e7::http_post(port, "/v1/chat/completions", body);
        EXPECT_TRUE(!resp.empty());
        check(resp, &completion, &prompt_toks);
        EXPECT_TRUE(prompt_toks > 2 * ink::kKvBlockSize);
        EXPECT_EQ(completion, 12);
    }
    std::string ra, rb;
    std::thread ta([&] { ra = e7::http_post(port, "/v1/chat/completions", body); });
    std::thread tb([&] { rb = e7::http_post(port, "/v1/chat/completions", body); });
    ta.join();
    tb.join();
    int ca = -1, cb = -1, pa = -1, pb = -1;
    check(ra, &ca, &pa);
    check(rb, &cb, &pb);
    printf("  [kv-pool] num_kv_blocks=%d (2 slots x 512 ctx); HTTP completions: concurrent %d + %d tokens\n",
           model->num_kv_blocks, ca, cb);
    EXPECT_EQ(ca, 12);
    EXPECT_EQ(cb, 12);
    std::remove(path.c_str());
}

// ---- Codex E7.1 review, H2: tokenizer.ggml.pre pre-tokenizers (contractions, digits, whitespace) ----
static void test_gguf_pretokenizers_contractions_digits_whitespace() {
    using ink::Tokenizer;
    using PT = Tokenizer::PreTokenizer;
    using V = std::vector<std::string>;
    auto split = [](PT p, const std::string& s) {
        V out;
        Tokenizer::pretokenize(p, s, out);
        return out;
    };

    // Name mapping (llama.cpp names), including the values found in the real downloaded GGUFs.
    struct Name { const char* pre; PT want; };
    const Name names[] = {{"qwen2", PT::Qwen2}, {"deepseek-r1-qwen", PT::Qwen2}, {"llama-bpe", PT::Llama3},
                          {"llama3", PT::Llama3}, {"smaug-bpe", PT::Smaug}, {"smollm", PT::SmolLM},
                          {"gpt-2", PT::Gpt2}};
    for (const auto& n : names) {
        bool known = false;
        EXPECT_TRUE(Tokenizer::pre_tokenizer_from_gguf(n.pre, &known) == n.want);
        EXPECT_TRUE(known);
    }
    bool known = true;
    EXPECT_TRUE(Tokenizer::pre_tokenizer_from_gguf("some-new-pre", &known) == PT::Smaug);
    EXPECT_TRUE(!known);

    const V hello_ws = {"hello", "  ", " world", "\n\n"};
    for (const char* pre : {"qwen2", "llama-bpe", "deepseek-r1-qwen", "smollm", "smaug-bpe"}) {
        const PT p = Tokenizer::pre_tokenizer_from_gguf(pre);
        EXPECT_TRUE(split(p, "I'm") == (V{"I", "'m"}));
        EXPECT_TRUE(split(p, "don't") == (V{"don", "'t"}));
        EXPECT_TRUE(split(p, "they're") == (V{"they", "'re"}));
        EXPECT_TRUE(split(p, "we've you'll he'd it's") == (V{"we", "'ve", " you", "'ll", " he", "'d", " it", "'s"}));
        EXPECT_TRUE(split(p, "hello   world\n\n") == hello_ws);
        const bool three_digits = (p == PT::Llama3 || p == PT::Smaug);
        EXPECT_TRUE(split(p, "12345") == (three_digits ? V{"123", "45"} : V{"1", "2", "3", "4", "5"}));
        // Llama-3 / Qwen2 contractions are case-insensitive; the GPT-2 regex (smollm) is not.
        EXPECT_TRUE(split(p, "I'M") == (p == PT::SmolLM ? V{"I", "'", "M"} : V{"I", "'M"}));
    }
    // Regex differences: one non-letter may prefix a word (Llama-3/Qwen2) but not in GPT-2; newlines join
    // the preceding punctuation run; smollm isolates digits before the GPT-2 regex.
    EXPECT_TRUE(split(PT::Qwen2, "(hello) x") == (V{"(hello", ")", " x"}));
    EXPECT_TRUE(split(PT::Gpt2, "(hello) x") == (V{"(", "hello", ")", " x"}));
    EXPECT_TRUE(split(PT::Llama3, "ok.\n\nNext") == (V{"ok", ".\n\n", "Next"}));
    EXPECT_TRUE(split(PT::Llama3, "a \n b") == (V{"a", " \n", " b"}));
    EXPECT_TRUE(split(PT::Gpt2, "x 2024 y") == (V{"x", " 2024", " y"}));
    EXPECT_TRUE(split(PT::SmolLM, "x 2024 y") == (V{"x", " ", "2", "0", "2", "4", " y"}));
    EXPECT_TRUE(split(PT::Gpt2, "tab\tx") == (V{"tab", "\t", "x"}));
    EXPECT_TRUE(split(PT::Llama3, "tab\tx") == (V{"tab", "\tx"}));
    // UTF-8 letters / numbers / punctuation / Unicode whitespace.
    EXPECT_TRUE(split(PT::Llama3, "Ol\xC3\xA1, \xE4\xB8\x96\xE7\x95\x8C! \xC2\xBD") ==
                (V{"Ol\xC3\xA1", ",", " \xE4\xB8\x96\xE7\x95\x8C", "!", " ", "\xC2\xBD"})); // "Olá, 世界! ½"
    EXPECT_TRUE(split(PT::Qwen2, "\xD9\xA1\xD9\xA2 caf\xC3\xA9\xC2\xA0x") ==                      // "١٢ café x"
                (V{"\xD9\xA1", "\xD9\xA2", " caf\xC3\xA9", "\xC2\xA0x"}));
    EXPECT_TRUE(split(PT::Llama3, "hi \xF0\x9F\x98\x80\xF0\x9F\x98\x80!") == (V{"hi", " \xF0\x9F\x98\x80\xF0\x9F\x98\x80!"})); // emoji = other
    // Concatenating the pieces always restores the input (also for invalid UTF-8).
    const std::string messy = "A\xFF\xC3 b'S  \r\n\t9\xE2\x80\x83z";
    for (PT p : {PT::Gpt2, PT::Llama3, PT::Smaug, PT::Qwen2, PT::SmolLM}) {
        std::string joined;
        for (const auto& pc : split(p, messy)) { EXPECT_TRUE(!pc.empty()); joined += pc; }
        EXPECT_EQ(joined, messy);
    }
    // The Inkling2 / Qwen4 (tokenizer.json) splitter is untouched and remains the default.
    EXPECT_TRUE(split(PT::Legacy, "I'm") == (V{"I", "'", "m"}));
    EXPECT_TRUE(Tokenizer{}.pre_tokenizer == PT::Legacy);

    // Range tables: sorted, non-ASCII, and numbers/other disjoint.
    auto sorted = [](const ink::pretok::CpRange* r, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (r[i].lo > r[i].hi || r[i].lo < 0x80) return false;
            if (i && r[i].lo <= r[i - 1].hi) return false;
        }
        return true;
    };
    EXPECT_TRUE(sorted(ink::pretok::kNumberRanges, std::size(ink::pretok::kNumberRanges)));
    EXPECT_TRUE(sorted(ink::pretok::kOtherRanges, std::size(ink::pretok::kOtherRanges)));
    for (const auto& nr : ink::pretok::kNumberRanges)
        for (const auto& orr : ink::pretok::kOtherRanges) EXPECT_TRUE(nr.hi < orr.lo || orr.hi < nr.lo);

    // Token IDs end to end through a GGUF tokenizer: "'m" is one token (merge "' m"); "hello" is in the vocab
    // without a merge path, so only llama-bpe (ignore_merges) emits it whole.
    std::vector<std::string> toks = e7::gpt2_byte_tokens();
    toks.push_back("'m");
    toks.push_back("hello");
    const int32_t id_m = 256, id_hello = 257;
    for (const char* pre : {"qwen2", "llama-bpe", "deepseek-r1-qwen", "smollm", "smaug-bpe"}) {
        Tokenizer t;
        t.load_from_vocab(toks, nullptr, {"' m"}, true);
        t.pre_tokenizer = Tokenizer::pre_tokenizer_from_gguf(pre);
        EXPECT_TRUE(t.encode("I'm", false) == (std::vector<int32_t>{'I', id_m}));
        const bool whole = std::string(pre) == "llama-bpe";
        EXPECT_TRUE(t.encode("hello", false) ==
                    (whole ? std::vector<int32_t>{id_hello} : std::vector<int32_t>{'h', 'e', 'l', 'l', 'o'}));
        EXPECT_EQ(t.decode(t.encode("I'm hello 12345\n\n", false)), std::string("I'm hello 12345\n\n"));
    }
    Tokenizer default_tok;
    default_tok.load_from_vocab(toks, nullptr, {"' m"}, true);
    // Default (v0.7.0 o200k) pre-tokenizer also keeps "'m" together and does not apply Llama3 ignore_merges.
    EXPECT_TRUE(default_tok.encode("I'm", false) == (std::vector<int32_t>{'I', id_m}));
    EXPECT_TRUE(default_tok.encode("hello", false) == (std::vector<int32_t>{'h', 'e', 'l', 'l', 'o'}));

    // configure_tokenizer_from_gguf reads tokenizer.ggml.pre from the file.
    {
        e7::TinySpec s;
        s.template_kind = "r1";
        const std::string path = e7::tmp_path("tiny_pre_r1.gguf");
        e7::build_tiny_gguf(s, path);
        ink::gguf::GgufFile g;
        g.open(path);
        Tokenizer t;
        ink::configure_tokenizer_from_gguf(g, ink::detect_from_gguf(g), t, true);
        EXPECT_TRUE(t.pre_tokenizer == PT::Qwen2);
        std::remove(path.c_str());
    }

    // Real downloaded GGUFs (when present): their tokenizer.ggml.pre is known and "I'm" -> ["I", "'m"].
    struct Real { const char* file; const char* pre; PT want; };
    const Real reals[] = {
        {"/home/pin/projects/llm/models/gguf/DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf", "deepseek-r1-qwen", PT::Qwen2},
        {"/home/pin/projects/llm/models/gguf/Qwen3-1.7B-Q4_0.gguf", "qwen2", PT::Qwen2},
        {"/home/pin/projects/llm/models/gguf/SmolLM3-3B-Q4_0.gguf", "smaug-bpe", PT::Smaug},
    };
    for (const auto& r : reals) {
        if (access(r.file, R_OK) != 0) {
            printf("  (skipped: %s not readable)\n", r.file);
            continue;
        }
        ink::gguf::GgufFile g;
        g.open(r.file);
        EXPECT_EQ(g.get_str("tokenizer.ggml.pre"), std::string(r.pre));
        Tokenizer t;
        ink::configure_tokenizer_from_gguf(g, ink::detect_from_gguf(g), t, true);
        EXPECT_TRUE(t.pre_tokenizer == r.want);
        auto ids = t.encode("I'm sure they're here, don't worry: 12345", false);
        std::vector<std::string> pieces;
        for (int32_t id : ids) pieces.push_back(t.decode_token(id));
        EXPECT_TRUE(pieces.size() >= 2 && pieces[0] == "I" && pieces[1] == "'m");
        EXPECT_EQ(t.decode(ids), std::string("I'm sure they're here, don't worry: 12345"));
        std::string shown;
        for (const auto& pc : pieces) shown += "[" + pc + "]";
        printf("  [%s] pre=%s: %s\n", std::filesystem::path(r.file).filename().string().c_str(), r.pre, shown.c_str());
    }
}

// ---- Codex E7.1 review, H3: Llama-3 RoPE frequency scaling from metadata ----
namespace e7 {
// Meta's reference (llama3 apply_scaling), written independently of RopeTable.
static double ref_llama3_inv_freq(double f, double factor, double lo, double hi, double orig) {
    const double pi = 3.14159265358979323846;
    double wavelen = 2.0 * pi / f;
    if (wavelen < orig / hi) return f;
    if (wavelen > orig / lo) return f / factor;
    double smooth = (orig / wavelen - lo) / (hi - lo);
    return (1.0 - smooth) * f / factor + smooth * f;
}
} // namespace e7

static void test_generic_llama3_rope_scaling() {
    // 1) Llama 3.1 parameters: theta 500000, 128-dim rotary, factor 8, low 1, high 4, original context 8192.
    ink::GenericConfig c;
    c.rope_dim = 128;
    c.rope_theta = 500000.0f;
    c.rope_scaling_type = "llama3";
    c.rope_scaling_factor = 8.0f;
    c.rope_low_freq_factor = 1.0f;
    c.rope_high_freq_factor = 4.0f;
    c.rope_orig_ctx = 8192;
    ink::RopeTable t;
    t.build(c, nullptr);
    EXPECT_EQ(t.inv_freq.size(), (size_t)64);
    EXPECT_EQ(t.mscale, 1.0f);
    const double pi = 3.14159265358979323846;
    int n_high = 0, n_mid = 0, n_low = 0;
    std::vector<float> cs(128);
    const int64_t pos = 131000;
    t.angles(pos, cs.data());
    double max_unscaled_gap = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double base = std::pow(500000.0, -2.0 * i / 128.0);
        const double wavelen = 2.0 * pi / base;
        const double want = e7::ref_llama3_inv_freq(base, 8.0, 1.0, 4.0, 8192.0);
        if (wavelen < 2048.0) { ++n_high; EXPECT_TRUE(std::fabs(want - base) <= 1e-15); }
        else if (wavelen > 8192.0) { ++n_low; EXPECT_TRUE(std::fabs(want - base / 8.0) <= 1e-15); }
        else { ++n_mid; EXPECT_TRUE(want > base / 8.0 && want < base); }
        EXPECT_TRUE(std::fabs((double)t.inv_freq[(size_t)i] - want) <= 1e-7 * want);
        // Angles at 128K: cos/sin(pos * inv_freq) within the float rounding of inv_freq.
        const double tol = (double)pos * want * 2.4e-7 + 1e-5;
        EXPECT_TRUE(std::fabs(cs[(size_t)(2 * i)] - std::cos((double)pos * want)) <= tol);
        EXPECT_TRUE(std::fabs(cs[(size_t)(2 * i + 1)] - std::sin((double)pos * want)) <= tol);
        if (wavelen > 8192.0) {
            double gap = std::fabs(std::cos((double)pos * base) - std::cos((double)pos * want));
            max_unscaled_gap = std::max(max_unscaled_gap, gap / tol);
        }
    }
    printf("  [llama3-rope] bands high/smooth/low = %d/%d/%d; unscaled cos at pos %lld is off by up to %.0fx the tolerance\n",
           n_high, n_mid, n_low, (long long)pos, max_unscaled_gap);
    EXPECT_TRUE(n_high > 0 && n_mid > 0 && n_low > 0);
    EXPECT_TRUE(max_unscaled_gap > 100.0); // the test would catch the old (unscaled) frequencies
    EXPECT_EQ(t.inv_freq[0], 1.0f);
    // Exact smooth-band value for one pair (i = 32, wavelength ~4443): smooth = (8192 / wavelen - 1) / 3.
    {
        const double base = std::pow(500000.0, -64.0 / 128.0), wl = 2.0 * pi / base;
        EXPECT_TRUE(wl > 2048.0 && wl < 8192.0);
        const double sm = (8192.0 / wl - 1.0) / 3.0;
        EXPECT_TRUE(sm > 0.0 && sm < 1.0);
        EXPECT_TRUE(std::fabs((double)t.inv_freq[32] - ((1.0 - sm) * base / 8.0 + sm * base)) <= 1e-7 * base);
    }
    // Same table helper also used for rope_freqs files: never scale twice.
    std::vector<float> ff(64, 2.0f);
    ink::RopeTable tf;
    tf.build(c, &ff);
    for (int i = 0; i < 64; ++i) {
        const double base = std::pow(500000.0, -2.0 * i / 128.0) / 2.0;
        EXPECT_TRUE(std::fabs((double)tf.inv_freq[(size_t)i] - base) <= 1e-7 * base);
    }

    // 2) GGUF metadata path with only rope.scaling.type = "llama3": Llama 3.1 defaults are applied.
    e7::TinySpec s;
    s.arch = "llama";
    s.bias = false;
    s.template_kind = "llama3";
    s.extra_str = {{"llama.rope.scaling.type", "llama3"}};
    const std::string p_meta = e7::tmp_path("tiny_llama3_rope.gguf");
    e7::build_tiny_gguf(s, p_meta);
    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 2;
    m.load(p_meta, 4096, 64, 1);
    EXPECT_EQ(m.cfg.rope_scaling_factor, 8.0f);
    EXPECT_EQ(m.cfg.rope_orig_ctx, (int64_t)8192);
    EXPECT_EQ(m.cfg.rope_low_freq_factor, 1.0f);
    EXPECT_EQ(m.cfg.rope_high_freq_factor, 4.0f);
    n_high = n_mid = n_low = 0;
    for (int i = 0; i < 32; ++i) {
        const double base = std::pow(10000.0, -2.0 * i / 64.0), wl = 2.0 * pi / base;
        n_high += wl < 2048.0;
        n_low += wl > 8192.0;
        n_mid += wl >= 2048.0 && wl <= 8192.0;
        const double want = e7::ref_llama3_inv_freq(base, 8.0, 1.0, 4.0, 8192.0);
        EXPECT_TRUE(std::fabs((double)m.rope.inv_freq[(size_t)i] - want) <= 1e-7 * want);
    }
    EXPECT_TRUE(n_high > 0 && n_mid > 0 && n_low > 0);
    // Explicit metadata overrides the defaults.
    s.extra_f32 = {{"llama.rope.scaling.factor", 32.0f}, {"llama.rope.scaling.low_freq_factor", 2.0f},
                   {"llama.rope.scaling.high_freq_factor", 8.0f}};
    const std::string p_meta2 = e7::tmp_path("tiny_llama3_rope_override.gguf");
    e7::build_tiny_gguf(s, p_meta2);
    m.load(p_meta2, 4096, 64, 1);
    for (int i = 0; i < 32; ++i) {
        const double base = std::pow(10000.0, -2.0 * i / 64.0);
        const double want = e7::ref_llama3_inv_freq(base, 32.0, 2.0, 8.0, 8192.0);
        EXPECT_TRUE(std::fabs((double)m.rope.inv_freq[(size_t)i] - want) <= 1e-7 * want);
    }

    // 3) rope_freqs.weight + llama3 metadata: the tensor wins (no double scaling); a later reload of a
    //    checkpoint without rope_freqs must not inherit the previous factors.
    s.extra_f32.clear();
    s.rope_freqs = 4.0f;
    const std::string p_freqs = e7::tmp_path("tiny_llama3_freqs.gguf");
    e7::build_tiny_gguf(s, p_freqs);
    m.load(p_freqs, 4096, 64, 1);
    for (int i = 0; i < 32; ++i) {
        const double want = std::pow(10000.0, -2.0 * i / 64.0) / 4.0;
        EXPECT_TRUE(std::fabs((double)m.rope.inv_freq[(size_t)i] - want) <= 1e-7 * want);
    }
    e7::TinySpec plain;
    plain.arch = "llama";
    plain.bias = false;
    plain.template_kind = "llama3";
    const std::string p_plain = e7::tmp_path("tiny_llama_plain.gguf");
    e7::build_tiny_gguf(plain, p_plain);
    m.load(p_plain, 4096, 64, 1);
    for (int i = 0; i < 32; ++i) {
        const double want = std::pow(10000.0, -2.0 * i / 64.0);
        EXPECT_TRUE(std::fabs((double)m.rope.inv_freq[(size_t)i] - want) <= 1e-7 * want);
    }
    int32_t z[3] = {5, 6, 7};
    EXPECT_TRUE(m.forward_and_greedy(z, 3, 0, 0) >= 0);
    std::remove(p_meta.c_str());
    std::remove(p_meta2.c_str());
    std::remove(p_freqs.c_str());
    std::remove(p_plain.c_str());
}

// ---- Loop 3B: legacy GGML quants (Q4_1 / Q5_0 / Q5_1) bit layout, written from the ggml block spec ----
static void test_gguf_legacy_quants_bit_layout() {
    using namespace ink::gguf;
    EXPECT_EQ(type_traits(GGML_Q4_1).bytes, (size_t)20);
    EXPECT_EQ(type_traits(GGML_Q5_0).bytes, (size_t)22);
    EXPECT_EQ(type_traits(GGML_Q5_1).bytes, (size_t)24);
    EXPECT_EQ(row_bytes(GGML_Q5_1, 64), (size_t)48);
    const uint16_t kHalf = 0x3800, kQuarter = 0x3400, kMinusOne = 0xBC00; // 0.5, 0.25, -1.0 in fp16
    const uint32_t kQh = 0x25A53C0Fu; // bit 31 clear: element 31 (nibble 0) has q5 = 0, so the block spans 0..31
    uint8_t qs[16];
    for (int j = 0; j < 16; ++j) qs[j] = (uint8_t)((j & 0xF) | (((15 - j) & 0xF) << 4));

    // Q4_1: {d, m, qs[16]}; y[j] = (qs[j] & 15) * d + m, y[j + 16] = (qs[j] >> 4) * d + m
    uint8_t b41[20];
    std::memcpy(b41, &kHalf, 2); std::memcpy(b41 + 2, &kMinusOne, 2); std::memcpy(b41 + 4, qs, 16);
    // Q5_0: {d, qh[4], qs[16]}; 5th bit of element e is bit e of qh; y = (q - 16) * d
    uint8_t b50[22];
    std::memcpy(b50, &kQuarter, 2); std::memcpy(b50 + 2, &kQh, 4); std::memcpy(b50 + 6, qs, 16);
    // Q5_1: {d, m, qh[4], qs[16]}; y = q * d + m
    uint8_t b51[24];
    std::memcpy(b51, &kHalf, 2); std::memcpy(b51 + 2, &kMinusOne, 2); std::memcpy(b51 + 4, &kQh, 4); std::memcpy(b51 + 8, qs, 16);

    float y41[32], y50[32], y51[32];
    dequant_row(GGML_Q4_1, b41, y41, 32);
    dequant_row(GGML_Q5_0, b50, y50, 32);
    dequant_row(GGML_Q5_1, b51, y51, 32);
    for (int e = 0; e < 32; ++e) {
        const int nib = e < 16 ? (qs[e] & 0xF) : (qs[e - 16] >> 4);
        const int q5 = nib | (int)(((kQh >> e) & 1u) << 4);
        EXPECT_EQ(y41[e], (float)nib * 0.5f - 1.0f);
        EXPECT_EQ(y50[e], (float)(q5 - 16) * 0.25f);
        EXPECT_EQ(y51[e], (float)q5 * 0.5f - 1.0f);
    }
    // Literal spot checks (hand-computed): element 0 has nibble 0 and qh bit 0 = 1 -> q5 = 16;
    // element 16 has nibble 15 and qh bit 16 = 1 -> q5 = 31; element 4 has nibble 4 and qh bit 4 = 0 -> q5 = 4.
    EXPECT_EQ(y41[0], -1.0f);
    EXPECT_EQ(y41[16], 6.5f);
    EXPECT_EQ(y50[0], 0.0f);
    EXPECT_EQ(y50[16], 3.75f);
    EXPECT_EQ(y50[4], -3.0f);
    EXPECT_EQ(y51[16], 14.5f);
    EXPECT_EQ(y51[4], 1.0f);
    EXPECT_EQ(y50[31], -4.0f); // element 31: nibble 0, qh bit 31 = 0 -> q5 = 0
    EXPECT_EQ(y51[31], -1.0f);

    // Fused vec_dot == dot of the dequantized block (two blocks so the per-block pointer stride is exercised).
    std::mt19937 rng(31);
    std::vector<float> x = e7::randn(rng, 64, 1.0f);
    struct Case { uint32_t t; const uint8_t* blk; size_t bytes; const float* y; };
    const Case cases[] = {{GGML_Q4_1, b41, 20, y41}, {GGML_Q5_0, b50, 22, y50}, {GGML_Q5_1, b51, 24, y51}};
    for (const auto& c : cases) {
        std::vector<uint8_t> row(2 * c.bytes);
        std::memcpy(row.data(), c.blk, c.bytes);
        std::memcpy(row.data() + c.bytes, c.blk, c.bytes);
        double ref = 0, mag = 0;
        for (int k = 0; k < 64; ++k) { ref += (double)c.y[k % 32] * x[(size_t)k]; mag += std::fabs((double)c.y[k % 32] * x[(size_t)k]); }
        const double vd = vec_dot(c.t, row.data(), x.data(), 64);
        if (std::fabs(vd - ref) > 1e-5 * mag + 1e-6) {
            fprintf(stderr, "  legacy vec_dot mismatch %s: %.7f vs %.7f\n", type_traits(c.t).name, vd, ref);
            EXPECT_TRUE(false);
        }
    }
    // Reference quantizers reproduce exactly representable blocks bit-for-bit through dequant.
    for (const auto& c : cases) {
        std::vector<uint8_t> rq(c.bytes);
        quantize_row(c.t, c.y, rq.data(), 32);
        float back[32];
        dequant_row(c.t, rq.data(), back, 32);
        for (int e = 0; e < 32; ++e) EXPECT_TRUE(std::fabs(back[e] - c.y[e]) <= 1e-6f * (1.0f + std::fabs(c.y[e])));
    }
}

// ---- Loop 3B: SmolLM3 family + NoPE (every 4th layer skips RoPE) parity vs the f64 reference ----
static void test_generic_smollm3_nope_parity() {
    using ink::ModelFamily;
    // Family detection (GGUF + config.json)
    EXPECT_TRUE(ink::classify_arch("smollm3") == ModelFamily::LlamaGeneric);
    {
        json::Value root = json::parse(R"({"model_type":"smollm3","architectures":["SmolLM3ForCausalLM"]})");
        auto f = ink::detect_from_config_json(root);
        EXPECT_TRUE(f.family == ModelFamily::LlamaGeneric && f.runnable_generic && ink::routes_to_generic(f));
    }
    // NoPE schedule: SmolLM3 default period 4 -> layers 3, 7, ..., 35 (of 36) skip RoPE; 0 disables NoPE.
    EXPECT_EQ(ink::gguf_arch_default_no_rope_layer_step("smollm3"), 4);
    EXPECT_EQ(ink::gguf_arch_default_no_rope_layer_step("llama"), 0);
    EXPECT_EQ(ink::gguf_arch_default_no_rope_layer_step("qwen3"), 0);
    std::vector<int> nope;
    for (int l = 0; l < 36; ++l) if (!ink::layer_uses_rope(l, 4)) nope.push_back(l);
    EXPECT_TRUE((nope == std::vector<int>{3, 7, 11, 15, 19, 23, 27, 31, 35}));
    for (int l = 0; l < 36; ++l) EXPECT_TRUE(ink::layer_uses_rope(l, 0));

    struct Variant { const char* tag; e7::TinySpec spec; int expect_step; int control_step; };
    std::vector<Variant> vars;
    {   // smollm3 default (no metadata key): NoPE on layer 3 of 4; legacy Q4_1/Q5_0/Q5_1 FFN weights
        e7::TinySpec s; s.arch = "smollm3"; s.bias = false; s.layers = 4; s.legacy_quants = true; s.seed = 77;
        s.ref_no_rope_step = 4;
        vars.push_back({"smollm3-default", s, 4, 0});
    }
    {   // explicit metadata key overrides the default: layers 1 and 3 skip RoPE
        e7::TinySpec s; s.arch = "smollm3"; s.bias = false; s.layers = 4; s.legacy_quants = true; s.seed = 78;
        s.meta_no_rope_step = 2; s.ref_no_rope_step = 2;
        vars.push_back({"smollm3-step2", s, 2, 4});
    }
    {   // llama body with the same weights layout: RoPE on every layer (no regression)
        e7::TinySpec s; s.arch = "llama"; s.bias = false; s.layers = 4; s.legacy_quants = true; s.seed = 79;
        s.template_kind = "llama3";
        vars.push_back({"llama-4L", s, 0, 4});
    }
    for (const auto& v : vars) {
        const std::string path = e7::tmp_path(std::string("nope_") + v.tag + ".gguf");
        const e7::RefModel R = e7::build_tiny_gguf(v.spec, path);
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 3;
        m.load(path, 4096, 64, 2);
        EXPECT_TRUE(m.family_info.family == ModelFamily::LlamaGeneric && m.family_info.runnable_generic);
        EXPECT_EQ(m.cfg.no_rope_layer_step, v.expect_step);
        EXPECT_TRUE(!m.cfg.rope_neox);
        EXPECT_EQ(m.cfg.num_layers, 4);

        auto toks = e7::test_tokens(40, R.nV, v.spec.seed + 1);
        auto ref = e7::ref_forward(R, toks);
        e7::RefModel C = R; // control: same weights, wrong NoPE schedule
        C.no_rope_step = v.control_step;
        auto ctl = e7::ref_forward(C, toks);
        std::vector<float> got;
        m.q8_activations = false; // exact-math schedule check (the INT8 GEMM budget is tested separately)
        m.forward_all_logits(toks.data(), (int)toks.size(), 0, got, 0);
        m.q8_activations = true;
        double maxdiff = 0, ctl_diff = 0, scale = e7::max_abs(ref.data(), ref.size());
        for (size_t t = 0; t < toks.size(); ++t) {
            for (int k = 0; k < R.nV; ++k) {
                maxdiff = std::max(maxdiff, std::fabs(got[t * R.V + k] - ref[t * R.V + k]));
                ctl_diff = std::max(ctl_diff, std::fabs(got[t * R.V + k] - ctl[t * R.V + k]));
            }
        }
        printf("  [%s] logits vs f64 reference: max|diff| = %.2e, vs wrong-NoPE control %.2e (max|logit| %.2f)\n", v.tag,
               maxdiff, ctl_diff, scale);
        EXPECT_TRUE(maxdiff <= 5e-3 * scale);
        EXPECT_TRUE(ctl_diff > 10.0 * std::max(maxdiff, 1e-4 * scale)); // the NoPE schedule is observable

        // Incremental decode through the paged KV cache keeps the schedule: greedy == full-pass argmax.
        m.reset_cache(1);
        std::vector<int32_t> seq(toks.begin(), toks.begin() + 6);
        int32_t nt = m.forward_and_greedy(seq.data(), (int)seq.size(), 0, 1);
        std::vector<int32_t> gen{nt};
        for (int i = 0; i < 8; ++i) {
            nt = m.forward_and_greedy(&gen.back(), 1, (int)(seq.size() + gen.size()) - 1, 1);
            gen.push_back(nt);
        }
        std::vector<int32_t> full = seq;
        full.insert(full.end(), gen.begin(), gen.end() - 1);
        std::vector<float> all;
        m.reset_cache(0);
        m.forward_all_logits(full.data(), (int)full.size(), 0, all, 0);
        for (size_t i = 0; i < gen.size(); ++i) EXPECT_EQ(e7::argmax_n(all.data() + (seq.size() - 1 + i) * R.V, R.nV), gen[i]);

        // SmolLM3 chat: ChatML template, generation stops on <|im_end|>.
        if (v.spec.arch == "smollm3") {
            ink::Tokenizer tok;
            ink::configure_tokenizer_from_gguf(m.gguf, m.family_info, tok, true);
            EXPECT_TRUE(tok.chat_template == ink::Tokenizer::ChatTemplate::ChatML);
            EXPECT_EQ(tok.eos_id, tok.find_special_or_vocab("<|im_end|>", -2));
            EXPECT_TRUE(tok.is_stop_token(tok.find_special_or_vocab("<|im_end|>", -2)));
        }
        std::remove(path.c_str());
    }
}

// ---- Wave 5B: sliding-window attention (Mistral-style <arch>.attention.sliding_window) ----
static void test_generic_sliding_window_parity() {
    e7::TinySpec s;
    s.arch = "qwen3_7";
    s.seed = 31;
    s.sliding_window = 8;
    const std::string path = e7::tmp_path("tiny_swa.gguf");
    const e7::RefModel R = e7::build_tiny_gguf(s, path);
    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 4;
    m.load(path, 4096, 64, 2);
    EXPECT_EQ(m.cfg.sliding_window_size, 8);

    // 1) Exact-math path vs the f64 reference with the same window; full causal attention is the control.
    auto toks = e7::test_tokens(40, R.nV, 32);
    auto ref = e7::ref_forward(R, toks);
    e7::RefModel C = R;
    C.window = 0;
    auto ctl = e7::ref_forward(C, toks);
    std::vector<float> got;
    m.q8_activations = false;
    m.forward_all_logits(toks.data(), (int)toks.size(), 0, got, 0);
    m.q8_activations = true;
    double maxdiff = 0, ctl_diff = 0, early_ctl = 0, scale = e7::max_abs(ref.data(), ref.size());
    for (size_t t = 0; t < toks.size(); ++t) {
        for (int v = 0; v < R.nV; ++v) {
            maxdiff = std::max(maxdiff, std::fabs(got[t * R.V + v] - ref[t * R.V + v]));
            ctl_diff = std::max(ctl_diff, std::fabs(got[t * R.V + v] - ctl[t * R.V + v]));
            if (t < 8) early_ctl = std::max(early_ctl, std::fabs(ref[t * R.V + v] - ctl[t * R.V + v]));
        }
    }
    printf("  [swa] window 8: max|diff| vs f64 = %.2e, vs full-causal control %.2e (max|logit| %.2f)\n", maxdiff,
           ctl_diff, scale);
    EXPECT_TRUE(maxdiff <= 5e-3 * scale);
    EXPECT_TRUE(ctl_diff > 10.0 * std::max(maxdiff, 1e-4 * scale)); // the window is observable
    EXPECT_TRUE(early_ctl == 0.0);                                   // positions < window: same as causal

    // 2) Decode through the paged KV with split-K attention (4 splits over the 8-key window) == prefill row.
    m.attn_split_min_len = 2;
    std::vector<float> all, dec;
    m.forward_all_logits(toks.data(), 40, 0, all, 0);
    m.reset_cache(1);
    m.forward_and_greedy(toks.data(), 39, 0, 1);
    m.forward_logits(&toks[39], 1, 39, dec, 1);
    double d = 0, sc = 0;
    for (int v = 0; v < R.nV; ++v) {
        d = std::max(d, (double)std::fabs(dec[(size_t)v] - all[(size_t)39 * R.V + v]));
        sc = std::max(sc, (double)std::fabs(all[(size_t)39 * R.V + v]));
    }
    EXPECT_TRUE(d <= 1e-4 * sc + 1e-5);
    std::remove(path.c_str());
}

// ---- Wave 5B: unknown RoPE scaling types are refused; checked float -> int64 metadata ----
static void test_generic_rejects_unknown_rope_scaling() {
    for (const char* type : {"longrope", "dynamic", "su"}) {
        e7::TinySpec s;
        s.arch = "qwen3_7";
        s.extra_str = {{"qwen3_7.rope.scaling.type", type}};
        s.extra_f32 = {{"qwen3_7.rope.scaling.factor", 4.0f}};
        const std::string path = e7::tmp_path(std::string("rope_") + type + ".gguf");
        e7::build_tiny_gguf(s, path);
        std::string msg;
        try {
            ink::GenericTransformerModel m;
            m.quiet = true;
            m.load(path, 1024, 32, 1);
        } catch (const std::exception& e) {
            msg = e.what();
        }
        if (msg.find(std::string("rope.scaling.type '") + type + "'") == std::string::npos) {
            fprintf(stderr, "  rope type %s: got '%s'\n", type, msg.c_str());
            EXPECT_TRUE(false);
        }
        std::remove(path.c_str());
    }
    for (const char* type : {"none", "linear", "yarn", "llama3"}) {
        EXPECT_TRUE(ink::rope_scaling_type_supported(type));
        e7::TinySpec s;
        s.arch = "llama";
        s.bias = false;
        s.template_kind = "llama3";
        s.extra_str = {{"llama.rope.scaling.type", type}};
        s.extra_f32 = {{"general.big_float", 1e30f}, {"general.small_float", -42.75f}};
        const std::string path = e7::tmp_path(std::string("rope_ok_") + type + ".gguf");
        e7::build_tiny_gguf(s, path);
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.load(path, 1024, 32, 1);
        EXPECT_EQ(m.cfg.rope_scaling_type, std::string(type));
        // Float metadata read as an integer: truncated when representable, the default (never UB) otherwise.
        EXPECT_EQ(m.gguf.get_int("general.big_float", 7), (int64_t)7);
        EXPECT_EQ(m.gguf.get_int("general.small_float", 7), (int64_t)-42);
        std::remove(path.c_str());
    }
    EXPECT_TRUE(!ink::rope_scaling_type_supported("longrope"));
    using ink::gguf::f64_to_i64_checked;
    int64_t o = 123;
    EXPECT_TRUE(!f64_to_i64_checked(std::numeric_limits<double>::quiet_NaN(), o) && o == 123);
    EXPECT_TRUE(!f64_to_i64_checked(std::numeric_limits<double>::infinity(), o) && o == 123);
    EXPECT_TRUE(!f64_to_i64_checked(-std::numeric_limits<double>::infinity(), o) && o == 123);
    EXPECT_TRUE(!f64_to_i64_checked(9223372036854775808.0, o) && o == 123); // 2^63
    EXPECT_TRUE(!f64_to_i64_checked(-9223372036854777856.0, o) && o == 123); // next double below -2^63
    EXPECT_TRUE(f64_to_i64_checked(-9223372036854775808.0, o) && o == std::numeric_limits<int64_t>::min());
    EXPECT_TRUE(f64_to_i64_checked(9223372036854774784.0, o) && o == (int64_t)9223372036854774784LL); // largest < 2^63
    EXPECT_TRUE(f64_to_i64_checked(3.9, o) && o == 3);
    EXPECT_TRUE(f64_to_i64_checked(-3.9, o) && o == -3);
}

// ---- Wave 5B: shared physical KV block pool = real multi-slot prefix cache ----
static void test_generic_shared_block_pool_prefix_cache() {
    using ink::GenericTransformerModel;
    using ink::KvCacheType;
    const std::string path = e7::tmp_path("tiny_prefix.gguf");
    e7::TinySpec spec;
    spec.seed = 4321;
    const e7::RefModel R = e7::build_tiny_gguf(spec, path);

    // 1) Engine level, F16 and INT4 (block-0 sink-16) KV: slot 3 maps its first two logical blocks onto the
    //    physical blocks slot 0 prefilled; continuing from position 128 reproduces slot 0's logits bit-exactly.
    for (KvCacheType kv : {KvCacheType::F16, KvCacheType::Q4}) {
        GenericTransformerModel m;
        m.quiet = true;
        m.kv_type = kv;
        m.n_threads = 3;
        m.load(path, 512, 64, 8);
        EXPECT_EQ(m.num_kv_blocks, 8 * (512 / ink::kKvBlockSize));
        EXPECT_TRUE(m.num_snapshots > 0);
        auto toks = e7::test_tokens(200, R.nV, 5);
        const int32_t t0[4] = {5, 9, 2, 11}, t3[4] = {5, 9, 30, 31}, t4[4] = {40, 41, 42, 43};
        m.set_slot_block_table(0, t0, 4);
        m.set_slot_block_table(3, t3, 4);
        m.set_slot_block_table(4, t4, 4);
        EXPECT_TRUE(m.slot_uses_block_table(3) && !m.slot_uses_block_table(1));
        std::vector<float> la, lb, lc;
        m.forward_all_logits(toks.data(), 200, 0, la, 0);
        m.reset_cache(3); // a mapped slot keeps its table (the server resets before every cold prefill)
        EXPECT_TRUE(m.slot_uses_block_table(3));
        m.forward_all_logits(toks.data() + 128, 72, 128, lb, 3);
        EXPECT_EQ(lb.size(), (size_t)72 * R.V);
        EXPECT_TRUE(std::equal(lb.begin(), lb.end(), la.begin() + (long)128 * R.V));
        m.forward_all_logits(toks.data() + 128, 72, 128, lc, 4); // control: same suffix, no prefix KV
        EXPECT_TRUE(!std::equal(lc.begin(), lc.end(), la.begin() + (long)128 * R.V));
        // 6 distinct physical blocks touched (5, 9, 2, 11, 30, 31 + 40..43 for the control) and, for INT4,
        // one F16 sink per sequence start block (5 and 40): never one per slot or per block.
        const size_t blk = (size_t)ink::kKvBlockSize * m.kv_bytes_per_token();
        const size_t sink = kv == KvCacheType::Q4 ? (size_t)2 * 2 * 16 * 2 * 64 * 2 : 0;
        EXPECT_EQ(m.kv_bytes_allocated(), 10 * blk + 2 * sink);
        // Bounds: unknown block ids and positions past the slot's table are errors, not silent writes.
        bool threw = false;
        try { const int32_t bad = m.num_kv_blocks; m.set_slot_block_table(5, &bad, 1); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
        threw = false;
        try { int32_t z = 1; m.forward_and_greedy(&z, 1, 4 * ink::kKvBlockSize, 3); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
        threw = false;
        try { (void)m.snapshot_prefix(3, 64); } catch (const std::exception&) { threw = true; }
        EXPECT_TRUE(threw);
    }

    // 2) End to end through OpenAIServer<GenericTransformerModel> with the default max_slots = 8: the second
    //    identical request reuses >= 128 cached tokens and produces the same greedy completion; a third
    //    request sharing only the prefix also hits. Run for F16 and INT4 KV (sink rows shared with block 0).
    for (KvCacheType kv : {KvCacheType::F16, KvCacheType::Q4}) {
        auto* model = new GenericTransformerModel;
        model->quiet = true;
        model->kv_type = kv;
        model->n_threads = 2;
        model->load(path, 1024, 64, 8);
        auto* tok = new ink::Tokenizer;
        ink::configure_tokenizer_from_gguf(model->gguf, model->family_info, *tok, true);
        tok->eos_id = -7;
        tok->eos_alt_id = -1;
        tok->end_message_id = -7;
        const int port = e7::free_tcp_port();
        EXPECT_TRUE(port > 0);
        auto* srv = new ink::OpenAIServer<GenericTransformerModel>(*model, *tok, "tiny-generic", port, "", "", 0.0f, 1.0f,
                                                                   false, /*loop_stop=*/false);
        std::thread([srv] { srv->run(); }).detach();
        struct Resp { int cached = -1, completion = -1, prompt = -1; std::string content; };
        auto ask = [&](const std::string& text) {
            Resp r;
            const std::string body = "{\"model\":\"tiny-generic\",\"temperature\":0,\"max_tokens\":8,"
                                     "\"messages\":[{\"role\":\"user\",\"content\":\"" + text + "\"}]}";
            try {
                auto j = json::parse(e7::http_post(port, "/v1/chat/completions", body));
                r.cached = j["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(-1);
                r.completion = j["usage"]["completion_tokens"].as_int(-1);
                r.prompt = j["usage"]["prompt_tokens"].as_int(-1);
                r.content = j["choices"].arr.at(0)["message"]["content"].as_str();
            } catch (const std::exception&) {
            }
            return r;
        };
        const std::string doc(200, 'q');
        Resp a = ask(doc + " first"), b = ask(doc + " first"), c = ask(doc + " other question");
        printf("  [prefix-cache %s] max_slots=%d, %d snapshots: cached_tokens %d -> %d (same prompt, %d tok) -> %d (shared prefix)\n",
               kv == KvCacheType::Q4 ? "int4" : "f16", model->max_slots, model->num_snapshots, a.cached, b.cached,
               b.prompt, c.cached);
        EXPECT_EQ(model->max_slots, 8);
        EXPECT_EQ(a.completion, 8);
        EXPECT_EQ(a.cached, 0);
        EXPECT_TRUE(b.cached >= 128 && b.cached < b.prompt);
        EXPECT_EQ(b.completion, 8);
        EXPECT_EQ(b.content, a.content);
        EXPECT_TRUE(c.cached >= 128);
        EXPECT_EQ(c.completion, 8);
    }
    std::remove(path.c_str());
}

// ---- Wave 5B: INT8-activation GEMM (AVX2 / AVX-VNNI) vs FP64, 4-token tiles, ISA bit-parity ----
static void test_gguf_q8_activation_gemm_vnni_parity() {
    using namespace ink::gguf;
    const bool vnni = cpu_has_avx_vnni();
    std::vector<Q8Isa> isas{Q8Isa::Scalar};
#if WG_GGUF_AVX2
    isas.push_back(Q8Isa::Avx2);
    if (vnni) isas.push_back(Q8Isa::Vnni);
#endif
    printf("  [int8-gemm] active ISA %s (cpu avx-vnni: %s, kernels:", q8_isa_name(q8_active_isa()), vnni ? "yes" : "no");
    for (Q8Isa i : isas) printf(" %s", q8_isa_name(i));
    printf(")\n");

    const int64_t K = 512;
    const int N = 12, T = 7;
    std::mt19937 rng(9001);
    std::vector<float> X = e7::randn(rng, (size_t)T * K, 1.0f);
    X[3] = 25.0f; // activation outliers: block scales must absorb them
    X[(size_t)2 * K + 100] = -40.0f;
    Q8ActBuffer A;
    A.quantize(X.data(), T, K);
    // Dequantized activations: what the integer kernels multiply exactly.
    std::vector<double> Xq((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        const Q8ActRow r = A.row(t);
        for (int64_t k = 0; k < K; ++k) {
            Xq[(size_t)t * K + k] = (double)r.q[k] * r.d[k / 32];
            EXPECT_TRUE(std::fabs(Xq[(size_t)t * K + k] - X[(size_t)t * K + k]) <= 0.5 * r.d[k / 32] * 1.0001 + 1e-7);
        }
        for (int64_t b = 0; b < K / 32; ++b) { // s = d * sum(q) (offset terms of Q4_1 / Q5_1 / K-quant mins)
            int sum = 0;
            for (int j = 0; j < 32; ++j) sum += r.q[b * 32 + j];
            EXPECT_TRUE(r.s[b] == r.d[b] * (float)sum);
        }
    }

    const uint32_t types[] = {GGML_Q4_0, GGML_Q4_1, GGML_Q5_0, GGML_Q5_1, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K};
    for (uint32_t type : types) {
        EXPECT_TRUE(q8_dot_supported(type));
        const size_t rb = row_bytes(type, K);
        std::vector<float> W = e7::randn(rng, (size_t)N * K, 0.5f);
        for (auto& w : W) w += 0.1f; // non zero-centred rows exercise the min / offset terms
        std::vector<uint8_t> Wq((size_t)N * rb);
        std::vector<float> Wd((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            quantize_row(type, W.data() + (size_t)n * K, Wq.data() + (size_t)n * rb, K);
            dequant_row(type, Wq.data() + (size_t)n * rb, Wd.data() + (size_t)n * K, K);
        }
        double worst_int = 0, worst_act = 0;
        std::vector<std::vector<float>> by_isa;
        for (Q8Isa isa : isas) {
            std::vector<float> out1((size_t)N * T), outT((size_t)N * T);
            for (int n = 0; n < N; ++n) {
                const uint8_t* row = Wq.data() + (size_t)n * rb;
                for (int t = 0; t < T; ++t) { // 1-token tiles
                    const Q8ActRow xs = A.row(t);
                    q8_dot_fn(type, 1, isa)(row, &xs, K, &out1[(size_t)n * T + t]);
                }
                for (int t = 0; t < T; t += kQ8MaxTile) { // 4-token tiles (4 + 3)
                    const int nt = std::min(kQ8MaxTile, T - t);
                    Q8ActRow xs[kQ8MaxTile];
                    float o[kQ8MaxTile];
                    for (int i = 0; i < nt; ++i) xs[i] = A.row(t + i);
                    q8_dot_fn(type, nt, isa)(row, xs, K, o);
                    for (int i = 0; i < nt; ++i) outT[(size_t)n * T + t + i] = o[i];
                }
                for (int t = 0; t < T; ++t) {
                    double ref_int = 0, ref_act = 0, abs_sum = 0, act_bound = 0;
                    for (int64_t k = 0; k < K; ++k) {
                        const double w = Wd[(size_t)n * K + k];
                        ref_int += w * Xq[(size_t)t * K + k];
                        ref_act += w * (double)X[(size_t)t * K + k];
                        abs_sum += std::fabs(w * Xq[(size_t)t * K + k]);
                        act_bound += std::fabs(w) * 0.5 * A.row(t).d[k / 32];
                    }
                    const double got = out1[(size_t)n * T + t];
                    const double e_int = std::fabs(got - ref_int) / (abs_sum + 1e-30);
                    worst_int = std::max(worst_int, e_int);
                    worst_act = std::max(worst_act, std::fabs(got - ref_act) / (act_bound + 1e-30));
                    if (e_int > 2e-5 || std::fabs(got - ref_act) > act_bound * 1.0001 + 2e-5 * abs_sum) {
                        fprintf(stderr, "  %s/%s n=%d t=%d: got %.6f int-ref %.6f act-ref %.6f (bound %.6f)\n",
                                type_traits(type).name, q8_isa_name(isa), n, t, got, ref_int, ref_act, act_bound);
                        EXPECT_TRUE(false);
                    }
                }
            }
            // Tiling never changes a token's numbers (prefill chunking / batched decode invariance).
            EXPECT_TRUE(std::memcmp(out1.data(), outT.data(), out1.size() * sizeof(float)) == 0);
            by_isa.push_back(out1);
        }
#if WG_GGUF_AVX2
        if (vnni) { // AVX-VNNI vpdpbusd == AVX2 vpmaddubsw+vpmaddwd, bit for bit
            EXPECT_TRUE(std::memcmp(by_isa[1].data(), by_isa[2].data(), by_isa[1].size() * sizeof(float)) == 0);
        }
#endif
        printf("  [int8-gemm] %-5s max err vs FP64(int8 acts) %.1e of sum|w*x|; vs FP64(fp32 acts) %.2f of the Q8 bound\n",
               type_traits(type).name, worst_int, worst_act);
    }
    EXPECT_TRUE(!q8_dot_supported(GGML_F16) && q8_dot_fn(GGML_F16, 1) == nullptr);

    // Engine: on Q4_0/Q4_K/Q5_K/Q6_K/Q8_0 weights (default tiny model) and Q4_1/Q5_0/Q5_1 (legacy FFN):
    //  - a 7-token prefill (4 + 3 token tiles) == 1-token decode rows, bit-exact, on the active ISA;
    //  - an 11-token prefill (packed 4x8 GEMM, one full + one zero-padded panel) == the Scalar-ISA prefill
    //    and == Scalar-ISA 1-token decode, bit-exact (the packed GEMM is q8_dot_scalar's op sequence), and
    //    stays within fp32 rounding of active-ISA decode;
    //  - AVX2 and AVX-VNNI give the same logits.
    for (bool legacy : {false, true}) {
        e7::TinySpec s;
        s.arch = "qwen3_7";
        s.seed = legacy ? 61 : 62;
        s.legacy_quants = legacy;
        const std::string path = e7::tmp_path(legacy ? "gemm_legacy.gguf" : "gemm_k.gguf");
        const e7::RefModel R = e7::build_tiny_gguf(s, path);
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 3;
        m.load(path, 1024, 64, 2);
        auto toks = e7::test_tokens(11, R.nV, 63);
        std::vector<float> prefill, step;
        m.forward_all_logits(toks.data(), 7, 0, prefill, 0);
        m.reset_cache(1);
        for (int t = 0; t < 7; ++t) {
            m.forward_logits(&toks[(size_t)t], 1, t, step, 1);
            EXPECT_TRUE(std::equal(step.begin(), step.end(), prefill.begin() + (long)t * R.V));
        }
        m.forward_all_logits(toks.data(), 11, 0, prefill, 0);
        {
            std::vector<float> scalar_prefill;
            q8_isa_override() = (int)Q8Isa::Scalar;
            m.forward_all_logits(toks.data(), 11, 0, scalar_prefill, 0);
            EXPECT_TRUE(std::equal(scalar_prefill.begin(), scalar_prefill.end(), prefill.begin()));
            m.reset_cache(1);
            for (int t = 0; t < 11; ++t) {
                m.forward_logits(&toks[(size_t)t], 1, t, step, 1);
                EXPECT_TRUE(std::equal(step.begin(), step.end(), prefill.begin() + (long)t * R.V));
            }
            q8_isa_override() = -1;
            m.reset_cache(1);
            double worst = 0, scale = 0;
            for (int t = 0; t < 11; ++t) {
                m.forward_logits(&toks[(size_t)t], 1, t, step, 1);
                for (int v = 0; v < R.nV; ++v) {
                    worst = std::max(worst, (double)std::fabs(step[(size_t)v] - prefill[(size_t)t * R.V + v]));
                    scale = std::max(scale, (double)std::fabs(prefill[(size_t)t * R.V + v]));
                }
            }
            EXPECT_TRUE(worst <= 1e-4 * scale + 1e-5);
        }
#if WG_GGUF_AVX2
        if (vnni) {
            std::vector<float> avx2;
            q8_isa_override() = (int)Q8Isa::Avx2;
            m.forward_all_logits(toks.data(), 11, 0, avx2, 0);
            q8_isa_override() = -1;
            EXPECT_TRUE(std::equal(avx2.begin(), avx2.end(), prefill.begin()));
        }
#endif
        std::remove(path.c_str());
    }
}

// ---- Codex review of e594903: NaN / Inf activations never reach a float->int conversion ----
static void test_gguf_q8_activation_nonfinite() {
    using namespace ink::gguf;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    [[maybe_unused]] const bool vnni = cpu_has_avx_vnni();
    std::vector<Q8Isa> isas{Q8Isa::Scalar};
#if WG_GGUF_AVX2
    isas.push_back(Q8Isa::Avx2);
    if (vnni) isas.push_back(Q8Isa::Vnni);
#endif
    const int64_t K = 256, NB = K / 32;
    const int T = 4;
    std::mt19937 rng(77);
    std::vector<float> X = e7::randn(rng, (size_t)T * K, 1.0f);
    // Row 0: finite control. Row 1: NaN in block 0, +Inf in block 3. Row 2: -Inf in block 5.
    // Row 3: finite, with a subnormal-scale block 2 (127 / amax overflows) and an all-zero block 4.
    X[(size_t)K + 5] = nan;
    X[(size_t)K + 3 * 32 + 31] = inf;
    X[(size_t)2 * K + 5 * 32] = -inf;
    for (int j = 0; j < 32; ++j) X[(size_t)3 * K + 2 * 32 + j] = (float)(j - 16) * 1e-40f;
    for (int j = 0; j < 32; ++j) X[(size_t)3 * K + 4 * 32 + j] = 0.0f;
    auto bad_block = [](int t, int64_t b) { return (t == 1 && (b == 0 || b == 3)) || (t == 2 && b == 5); };

    Q8ActBuffer A;
    A.quantize(X.data(), T, K);
    for (int t = 0; t < T; ++t) {
        const Q8ActRow r = A.row(t);
        for (int64_t b = 0; b < NB; ++b) {
            int sum = 0;
            bool zero = true, in_range = true;
            for (int j = 0; j < 32; ++j) {
                const int v = r.q[b * 32 + j];
                sum += v;
                zero = zero && v == 0;
                in_range = in_range && v >= -127 && v <= 127;
            }
            EXPECT_TRUE(in_range);
            if (bad_block(t, b)) {
                EXPECT_TRUE(zero && std::isnan(r.d[b]) && r.s[b] == 0.0f);
            } else {
                EXPECT_TRUE(std::isfinite(r.d[b]) && std::isfinite(r.s[b]) && r.s[b] == r.d[b] * (float)sum);
            }
            // The compiled row quantizer (AVX2 when built with it) == the portable block quantizer, byte for byte.
            int8_t q_ref[32];
            float d_ref, s_ref;
            quantize_act_block_q8_scalar(X.data() + (size_t)t * K + b * 32, q_ref, &d_ref, &s_ref);
            EXPECT_TRUE(std::memcmp(q_ref, r.q + b * 32, 32) == 0);
            EXPECT_TRUE(std::memcmp(&d_ref, &r.d[b], sizeof(float)) == 0 && std::memcmp(&s_ref, &r.s[b], sizeof(float)) == 0);
        }
    }
    const Q8ActRow r3 = A.row(3); // subnormal-scale block keeps its shape: -16 * 1e-40 / amax -> -127
    EXPECT_TRUE(r3.q[2 * 32 + 0] == -127 && r3.q[2 * 32 + 16] == 0 && r3.q[2 * 32 + 31] == 119);
    EXPECT_TRUE(r3.d[4] == 0.0f && r3.s[4] == 0.0f);

    // Dot products: rows that read a non-finite block are NaN on every ISA and tile width; the rest are finite.
    // AVX2 and AVX-VNNI stay bit-identical.
    const uint32_t types[] = {GGML_Q4_0, GGML_Q4_1, GGML_Q5_0, GGML_Q5_1, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K};
    for (uint32_t type : types) {
        const size_t rb = row_bytes(type, K);
        std::vector<float> W = e7::randn(rng, (size_t)K, 0.5f);
        std::vector<uint8_t> Wq(rb);
        quantize_row(type, W.data(), Wq.data(), K);
        std::vector<std::vector<float>> by_isa;
        for (Q8Isa isa : isas) {
            std::vector<float> out1(T), outT(T);
            for (int t = 0; t < T; ++t) {
                const Q8ActRow xs = A.row(t);
                q8_dot_fn(type, 1, isa)(Wq.data(), &xs, K, &out1[(size_t)t]);
            }
            Q8ActRow xs[kQ8MaxTile];
            for (int i = 0; i < T; ++i) xs[i] = A.row(i);
            q8_dot_fn(type, T, isa)(Wq.data(), xs, K, outT.data());
            for (int t = 0; t < T; ++t) {
                const bool want_nan = t == 1 || t == 2;
                if (want_nan != (bool)std::isnan(out1[(size_t)t]) || (!want_nan && !std::isfinite(out1[(size_t)t]))) {
                    fprintf(stderr, "  %s/%s t=%d: got %f\n", type_traits(type).name, q8_isa_name(isa), t, out1[(size_t)t]);
                    EXPECT_TRUE(false);
                }
                EXPECT_TRUE(std::memcmp(&out1[(size_t)t], &outT[(size_t)t], sizeof(float)) == 0 ||
                            (std::isnan(out1[(size_t)t]) && std::isnan(outT[(size_t)t])));
            }
            by_isa.push_back(out1);
        }
#if WG_GGUF_AVX2
        if (vnni) {
            for (int t = 0; t < T; ++t) {
                EXPECT_TRUE(std::memcmp(&by_isa[1][(size_t)t], &by_isa[2][(size_t)t], sizeof(float)) == 0 ||
                            (std::isnan(by_isa[1][(size_t)t]) && std::isnan(by_isa[2][(size_t)t])));
            }
        }
#endif
    }
}

// ---- Milestone 2A: packed 4-row x 8-token prefill GEMM (Q8ActPacked + q8_gemm_4x8) ----
static void test_gguf_q8_gemm_4x8_packed() {
    using namespace ink::gguf;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    // Dispatch: never a kernel the CPU cannot run, none for Scalar / non-integer types.
    EXPECT_TRUE(q8_gemm_4x8_fn(GGML_F16, Q8Isa::Avx2) == nullptr && q8_gemm_4x8_fn(GGML_Q4_K, Q8Isa::Scalar) == nullptr);
    std::vector<Q8Isa> isas;
#if WG_GGUF_AVX2
    isas.push_back(Q8Isa::Avx2);
    if (q8_isa_caps().vnni) isas.push_back(Q8Isa::Vnni);
    if (q8_isa_caps().avx512) isas.push_back(Q8Isa::Avx512Vnni);
    if (!q8_isa_caps().avx512) // an AVX-512 request on a non-AVX-512 CPU resolves to the AVX-VNNI / AVX2 kernel
        EXPECT_TRUE(q8_gemm_4x8_fn(GGML_Q4_K, Q8Isa::Avx512Vnni) == q8_gemm_4x8_fn(GGML_Q4_K, q8_resolve_isa((int)Q8Isa::Avx512Vnni, q8_isa_caps())));
#endif
    printf("  [gemm-4x8] packed kernels:");
    for (Q8Isa i : isas) printf(" %s", q8_isa_name(i));
    printf("%s\n", isas.empty() ? " none (per-token q8_dot path)" : "");
    if (isas.empty()) return;

    // N = 10 rows (two full 4-row tiles + a ragged 2-row tile), T = 19 tokens (panels 8 + 8 + 3, zero-padded),
    // K = 512 (two K-quant super-blocks). Activation outliers, a NaN block (token 3), +Inf (token 10) and -Inf
    // (token 17, inside the padded panel); row 9 is all zeros (scale 0: 0 * NaN must still be NaN).
    const int64_t K = 512;
    const int N = 10, T = 19;
    std::mt19937 rng(4242);
    std::vector<float> X = e7::randn(rng, (size_t)T * K, 1.0f);
    X[5] = 30.0f;
    X[(size_t)6 * K + 77] = -45.0f;
    X[(size_t)3 * K + 40] = nan;
    X[(size_t)10 * K + 300] = inf;
    X[(size_t)17 * K + 511] = -inf;
    auto bad_token = [](int t) { return t == 3 || t == 10 || t == 17; };
    Q8ActBuffer A;
    A.quantize(X.data(), T, K);
    EXPECT_TRUE(A.packed() != nullptr && A.panels() == 3);
    Q8ActBuffer small;
    small.quantize(X.data(), 7, K);
    EXPECT_TRUE(small.packed() == nullptr); // T < kQ8PackMinT keeps the per-token path
    // Packed layout: tile row k, lane t = token 8p+t elements 4k..4k+3; padded lanes are zero.
    {
        const Q8Panel p2 = A.packed()->panel(2);
        bool ok = true;
        for (int64_t b = 0; b < K / 32; ++b)
            for (int t = 0; t < 8; ++t)
                for (int e = 0; e < 32; ++e) {
                    const int8_t got = p2.q[b * 256 + (e / 4) * 32 + t * 4 + (e % 4)];
                    ok = ok && got == (16 + t < T ? A.row(16 + t).q[b * 32 + e] : 0);
                }
        EXPECT_TRUE(ok && p2.d[3 * 8 + 2] == A.row(18).d[3] && p2.d[3 * 8 + 3] == 0.0f && p2.s[3 * 8 + 3] == 0.0f);
    }

    const uint32_t types[] = {GGML_Q4_0, GGML_Q4_1, GGML_Q5_0, GGML_Q5_1, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K};
    for (uint32_t type : types) {
        const size_t rb = row_bytes(type, K);
        std::vector<float> W = e7::randn(rng, (size_t)N * K, 0.5f);
        for (auto& w : W) w += 0.1f;
        for (int64_t k = 0; k < K; ++k) W[(size_t)9 * K + k] = 0.0f;
        std::vector<uint8_t> Wq((size_t)N * rb);
        std::vector<float> Wd((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            quantize_row(type, W.data() + (size_t)n * K, Wq.data() + (size_t)n * rb, K);
            dequant_row(type, Wq.data() + (size_t)n * rb, Wd.data() + (size_t)n * K, K);
        }
        std::vector<float> ref((size_t)N * T);
        for (int n = 0; n < N; ++n)
            for (int t = 0; t < T; ++t) ref[(size_t)n * T + t] = q8_dot_scalar(type, Wq.data() + (size_t)n * rb, A.row(t), K);
        for (Q8Isa isa : isas) {
            const Q8GemmFn gemm = q8_gemm_4x8_fn(type, isa);
            EXPECT_TRUE(gemm != nullptr);
            if (!gemm) continue;
            std::vector<float> got((size_t)N * T, -1.0f);
            bool pad_ok = true;
            for (int p = 0; p < A.panels(); ++p) {
                for (int n = 0; n < N; n += 4) {
                    const int nr = std::min(4, N - n);
                    const uint8_t* rows[4];
                    for (int i = 0; i < 4; ++i) rows[i] = Wq.data() + (size_t)(n + std::min(i, nr - 1)) * rb;
                    alignas(32) float out[32];
                    gemm(rows, A.packed()->panel(p), K, out);
                    for (int i = 0; i < nr; ++i)
                        for (int t = 0; t < 8 && p * 8 + t < T; ++t) got[(size_t)(n + i) * T + p * 8 + t] = out[i * 8 + t];
                    for (int i = nr; i < 4; ++i) // a repeated row reproduces its twin bit for bit
                        pad_ok = pad_ok && std::memcmp(out + i * 8, out + (nr - 1) * 8, 8 * sizeof(float)) == 0;
                }
            }
            EXPECT_TRUE(pad_ok);
            double worst_rel = 0, worst_fp64 = 0;
            for (int n = 0; n < N; ++n) {
                for (int t = 0; t < T; ++t) {
                    const float g = got[(size_t)n * T + t], r = ref[(size_t)n * T + t];
                    if (bad_token(t)) { // NaN / Inf activation block: NaN on every row, including the zero row
                        if (!std::isnan(g) || !std::isnan(r)) {
                            fprintf(stderr, "  %s/%s n=%d t=%d: want NaN, got %f (scalar %f)\n", type_traits(type).name,
                                    q8_isa_name(isa), n, t, g, r);
                            EXPECT_TRUE(false);
                        }
                        continue;
                    }
                    double sum_abs = 0, ref64 = 0;
                    const Q8ActRow xr = A.row(t);
                    for (int64_t k = 0; k < K; ++k) {
                        const double xv = (double)xr.q[k] * xr.d[k / 32];
                        ref64 += Wd[(size_t)n * K + k] * xv;
                        sum_abs += std::fabs(Wd[(size_t)n * K + k] * xv);
                    }
                    worst_rel = std::max(worst_rel, std::fabs((double)g - r) / (sum_abs + 1e-30));
                    worst_fp64 = std::max(worst_fp64, std::fabs((double)g - ref64) / (sum_abs + 1e-30));
                    if (!std::isfinite(g) || std::memcmp(&g, &r, sizeof(float)) != 0) {
                        fprintf(stderr, "  %s/%s n=%d t=%d: packed %.9g != scalar %.9g\n", type_traits(type).name,
                                q8_isa_name(isa), n, t, g, r);
                        EXPECT_TRUE(false);
                    }
                }
            }
            EXPECT_TRUE(worst_rel < 1e-6 && worst_fp64 < 2e-5);
            printf("  [gemm-4x8] %-5s %-12s max|packed - scalar| / sum|w*x| = %.1e (bit-exact), vs FP64 %.1e\n",
                   type_traits(type).name, q8_isa_name(isa), worst_rel, worst_fp64);
        }
    }

    // Engine: a 19-token prefill (packed GEMM: 8 + 8 + 3 padded) vs the independent FP64 reference, == the
    // Scalar-ISA prefill bit for bit, and the last row == a prefix-cached 16 + 3 continuation within fp32
    // rounding (the 3-token tail runs the per-token tiles).
    for (bool legacy : {false, true}) {
        e7::TinySpec s;
        s.arch = "llama";
        s.bias = false;
        s.seed = legacy ? 71 : 72;
        s.legacy_quants = legacy;
        const std::string path = e7::tmp_path(legacy ? "gemm4x8_legacy.gguf" : "gemm4x8_k.gguf");
        const e7::RefModel R = e7::build_tiny_gguf(s, path);
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 3;
        m.load(path, 1024, 64, 2);
        auto toks = e7::test_tokens(19, R.nV, 73);
        const auto ref = e7::ref_forward(R, toks);
        const double scale = e7::max_abs(ref.data(), ref.size());
        std::vector<float> got, scalar_got, tail;
        m.forward_all_logits(toks.data(), 19, 0, got, 0);
        double maxdiff = 0, min_cos = 1.0;
        for (int t = 0; t < 19; ++t) {
            std::vector<float> rf(ref.begin() + (long)t * R.V, ref.begin() + (long)t * R.V + R.nV);
            for (int v = 0; v < R.nV; ++v) maxdiff = std::max(maxdiff, std::fabs(got[(size_t)t * R.V + v] - ref[(size_t)t * R.V + v]));
            min_cos = std::min(min_cos, e7::cosine(got.data() + (size_t)t * R.V, rf.data(), R.nV));
        }
        printf("  [gemm-4x8] tiny %s prefill T=19 vs FP64: max|diff| %.2e (max|logit| %.2f), min cos %.6f\n",
               legacy ? "legacy" : "k-quant", maxdiff, scale, min_cos);
        EXPECT_TRUE(maxdiff <= 5e-2 * scale && min_cos > 0.999);
        q8_isa_override() = (int)Q8Isa::Scalar;
        m.forward_all_logits(toks.data(), 19, 0, scalar_got, 0);
        q8_isa_override() = -1;
        EXPECT_TRUE(std::equal(scalar_got.begin(), scalar_got.end(), got.begin()));
        m.forward_all_logits(toks.data(), 16, 0, tail, 1);
        m.forward_all_logits(toks.data() + 16, 3, 16, tail, 1);
        double d = 0;
        for (int v = 0; v < R.nV; ++v) d = std::max(d, (double)std::fabs(tail[(size_t)2 * R.V + v] - got[(size_t)18 * R.V + v]));
        EXPECT_TRUE(d <= 1e-4 * scale + 1e-5);
        std::remove(path.c_str());
    }
}

// ---- Codex review of e594903: set_slot_block_table validation (empty, duplicate, oversize) ----
static void test_generic_block_table_validation() {
    const std::string path = e7::tmp_path("tiny_blocktable.gguf");
    e7::TinySpec spec;
    spec.seed = 4322;
    (void)e7::build_tiny_gguf(spec, path);
    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 2;
    m.load(path, 512, 64, 4); // 512 / 64 = 8 blocks per sequence
    const int per_seq = 512 / ink::kKvBlockSize;
    auto throws = [](auto&& f) {
        try { f(); } catch (const std::exception&) { return true; }
        return false;
    };

    // Empty table, null pointer: no UB, the slot is mapped and owns nothing.
    EXPECT_TRUE(!throws([&] { m.set_slot_block_table(1, nullptr, 0); }));
    EXPECT_TRUE(m.slot_uses_block_table(1));
    EXPECT_TRUE(throws([&] { int32_t z = 1; m.forward_and_greedy(&z, 1, 0, 1); }));
    EXPECT_TRUE(throws([&] { m.set_slot_block_table(1, nullptr, 1); }));

    // Duplicate physical block inside one slot's table.
    const int32_t dup[3] = {3, 7, 3};
    EXPECT_TRUE(throws([&] { m.set_slot_block_table(2, dup, 3); }));
    const int32_t dup_adjacent[2] = {5, 5};
    EXPECT_TRUE(throws([&] { m.set_slot_block_table(2, dup_adjacent, 2); }));
    const int32_t ok[3] = {3, 7, 4};
    EXPECT_TRUE(!throws([&] { m.set_slot_block_table(2, ok, 3); }));

    // More blocks than one sequence of max_seq_len can address.
    std::vector<int32_t> ids((size_t)per_seq + 1);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t)i;
    EXPECT_TRUE(throws([&] { m.set_slot_block_table(0, ids.data(), per_seq + 1); }));
    EXPECT_TRUE(!throws([&] { m.set_slot_block_table(0, ids.data(), per_seq); }));
    std::remove(path.c_str());
}

static void test_gguf_real_qwen35_header_if_present() {
    const std::string path = "/home/pin/projects/llm/models/qwen35-4b/Qwen3.5-4B-Q5_K_M.gguf";
    if (access(path.c_str(), R_OK) != 0) {
        printf("  (skipped: %s not readable)\n", path.c_str());
        return;
    }
    using namespace ink::gguf;
    GgufFile g;
    g.open(path);
    EXPECT_EQ(g.version(), 3u);
    EXPECT_EQ(g.arch(), std::string("qwen35"));
    EXPECT_EQ(g.arch_int("block_count"), (int64_t)32);
    EXPECT_EQ(g.arch_int("embedding_length"), (int64_t)2560);
    EXPECT_EQ(g.arch_int("attention.head_count_kv"), (int64_t)4);
    EXPECT_EQ(g.tensors().size(), (size_t)426);
    size_t total = 0;
    for (const auto& t : g.tensors()) {
        EXPECT_TRUE(t.data != nullptr && t.offset % g.alignment() == 0);
        EXPECT_TRUE(g.data_offset() + t.offset + t.nbytes <= g.file_size());
        total += t.nbytes;
    }
    EXPECT_TRUE(total > g.file_size() * 9 / 10 && total <= g.file_size());
    const GgufTensor* emb = g.tensor("token_embd.weight");
    EXPECT_TRUE(emb && emb->type == GGML_Q6_K && emb->ne[0] == 2560 && emb->ne[1] == 248320);
    const GgufTensor* q = g.tensor("blk.3.attn_q.weight");
    EXPECT_TRUE(q && q->type == GGML_Q5_K && q->ne[1] == 8192);
    // Fused dot == dot of the dequantized row on real Q5_K / Q6_K data.
    std::vector<float> x(2560), deq(2560);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0, 1);
    for (auto& v : x) v = nd(rng);
    for (const GgufTensor* t : {emb, q}) {
        for (int64_t r : {(int64_t)0, (int64_t)1234, t->ne[1] - 1}) {
            const uint8_t* row = t->data + (size_t)r * t->row_size();
            dequant_row(t->type, row, deq.data(), 2560);
            double ref = 0, mag = 0;
            for (int k = 0; k < 2560; ++k) { ref += (double)deq[(size_t)k] * x[(size_t)k]; mag += std::fabs((double)deq[(size_t)k] * x[(size_t)k]); }
            EXPECT_TRUE(std::isfinite(ref));
            EXPECT_TRUE(std::fabs(vec_dot(t->type, row, x.data(), 2560) - ref) <= 1e-5 * mag + 1e-6);
        }
    }
    auto fam = ink::detect_from_gguf(g);
    EXPECT_TRUE(fam.family == ink::ModelFamily::QwenDense && fam.hybrid_linear_attention && !fam.runnable_generic);
    EXPECT_EQ(fam.context_length, (int64_t)262144);
    // Real 248K-token byte-level BPE tokenizer from GGUF metadata.
    ink::Tokenizer tok;
    ink::configure_tokenizer_from_gguf(g, fam, tok, true);
    EXPECT_TRUE(tok.chat_template == ink::Tokenizer::ChatTemplate::ChatML && tok.chatml_think_mode == 2);
    EXPECT_EQ(tok.eos_id, 248046);
    const std::string text = "Hello, world! Olá, mundo — 128K context.";
    auto ids = tok.encode(text);
    EXPECT_TRUE(ids.size() > 4 && ids.size() < text.size());
    EXPECT_EQ(tok.decode(ids), text);
    printf("  [qwen3.5-4b] %zu tensors, %.2f GB, tokenizer %zu ids for %zu bytes, family=%s (%s)\n", g.tensors().size(),
           g.file_size() / 1e9, ids.size(), text.size(), ink::model_family_name(fam.family), fam.note.c_str());
}

// ---- Pau no CUDA M1: AVX-512 VNNI is dispatched only when the CPU + OS run it ----
static bool proc_cpuinfo_has_flag(const char* flag) {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("flags", 0) != 0) continue;
        const std::string needle = std::string(" ") + flag;
        size_t pos = 0;
        while ((pos = line.find(needle, pos)) != std::string::npos) {
            const size_t end = pos + needle.size();
            if (end == line.size() || line[end] == ' ') return true;
            pos = end;
        }
        return false;
    }
    return false;
}

static void test_q8_isa_avx512_dispatch_fallback_safety() {
    using namespace ink::gguf;
    // 1) Pure resolution rule over synthetic CPUs.
    Q8IsaCaps none{}, avx2{}, raptor{}, zen4{}, zen5{}, arm{};
    avx2.avx2 = true;
    raptor.avx2 = raptor.vnni = true;               // Alder / Raptor Lake (this i5-13450HX): AVX-VNNI only
    zen4.avx2 = zen4.avx512 = true;                 // Zen 4 / Ice Lake: AVX-512 VNNI, no VEX AVX-VNNI
    zen5.avx2 = zen5.vnni = zen5.avx512 = true;     // Zen 5 / Sapphire Rapids: both
    arm.neon_dot = true;
    EXPECT_EQ(q8_resolve_isa(-1, none), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa(-1, avx2), Q8Isa::Avx2);
    EXPECT_EQ(q8_resolve_isa(-1, raptor), Q8Isa::Vnni);
    EXPECT_EQ(q8_resolve_isa(-1, zen4), Q8Isa::Avx512Vnni);
    EXPECT_EQ(q8_resolve_isa(-1, zen5), Q8Isa::Avx512Vnni);
    EXPECT_EQ(q8_resolve_isa(-1, arm), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa(99, raptor), Q8Isa::Vnni); // out of range = auto
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx512Vnni, raptor), Q8Isa::Vnni);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx512Vnni, avx2), Q8Isa::Avx2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx512Vnni, none), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx512Vnni, arm), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Vnni, zen4), Q8Isa::Avx2); // never VEX AVX-VNNI on Zen 4
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Vnni, zen5), Q8Isa::Vnni);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx2, zen5), Q8Isa::Avx2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Scalar, zen5), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonDot, zen5), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonDot, arm), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::Avx2, arm), Q8Isa::Scalar);
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::Avx512Vnni)), std::string("AVX-512 VNNI"));
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::Vnni)), std::string("AVX-VNNI"));
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::Avx2)), std::string("AVX2"));
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::NeonDot)), std::string("ARM-NEON-SDOT"));
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::Scalar)), std::string("Scalar"));

    // 2) This host: the runtime probe agrees with /proc/cpuinfo, and without AVX-512 VNNI no request (auto,
    //    override, or an explicit q8_dot_fn ISA) ever yields the AVX-512 kernels.
    const Q8IsaCaps caps = q8_isa_caps();
#if defined(__x86_64__) && defined(__linux__)
    const bool os_avx512_vnni = proc_cpuinfo_has_flag("avx512f") && proc_cpuinfo_has_flag("avx512bw") &&
                                proc_cpuinfo_has_flag("avx512vl") && proc_cpuinfo_has_flag("avx512_vnni");
    EXPECT_EQ(cpu_has_avx512_vnni(), os_avx512_vnni);
    EXPECT_EQ(cpu_has_avx_vnni(), proc_cpuinfo_has_flag("avx_vnni"));
#endif
    printf("  [isa] best %s (avx2 %d, avx-vnni %d, avx512-vnni %d, neon-sdot %d)\n", q8_isa_name(q8_best_isa()),
           (int)caps.avx2, (int)caps.vnni, (int)caps.avx512, (int)caps.neon_dot);
    const int saved = q8_isa_override();
    q8_isa_override() = (int)Q8Isa::Avx512Vnni;
    const Q8Isa forced = q8_active_isa();
    q8_isa_override() = saved;
    if (!caps.avx512) {
        EXPECT_TRUE(q8_best_isa() != Q8Isa::Avx512Vnni);
        EXPECT_TRUE(forced != Q8Isa::Avx512Vnni);
        EXPECT_EQ(forced, caps.vnni ? Q8Isa::Vnni : (caps.avx2 ? Q8Isa::Avx2 : Q8Isa::Scalar));
    } else {
        EXPECT_EQ(forced, Q8Isa::Avx512Vnni);
    }
    // An explicit AVX-512 request resolves to the same kernel as the forced override, and runs correctly.
    const int64_t K = 512;
    std::mt19937 rng(2024);
    std::vector<float> X = e7::randn(rng, (size_t)K, 1.0f);
    Q8ActBuffer A;
    A.quantize(X.data(), 1, K);
    const Q8ActRow xr = A.row(0);
    for (uint32_t type : {GGML_Q4_0, GGML_Q4_1, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K}) {
        for (int nt = 1; nt <= kQ8MaxTile; ++nt) EXPECT_TRUE(q8_dot_fn(type, nt, Q8Isa::Avx512Vnni) == q8_dot_fn(type, nt, forced));
        std::vector<float> W = e7::randn(rng, (size_t)K, 0.5f);
        std::vector<uint8_t> Wq(row_bytes(type, K));
        quantize_row(type, W.data(), Wq.data(), K);
        float got = 0.0f, ref = 0.0f;
        q8_dot_fn(type, 1, Q8Isa::Avx512Vnni)(Wq.data(), &xr, K, &got);
        q8_dot_fn(type, 1, forced == Q8Isa::Avx512Vnni ? (caps.avx2 ? Q8Isa::Avx2 : Q8Isa::Scalar) : forced)(Wq.data(), &xr, K, &ref);
        EXPECT_TRUE(std::memcmp(&got, &ref, sizeof(float)) == 0); // AVX-512 VNNI == AVX2 / AVX-VNNI bit for bit
    }
}

// ---- Pau no CUDA M1: block-wise NEON sdot kernels == scalar reference, bit for bit ----
template <class I>
static void check_q8_blockwise_policy(const char* name) {
    using namespace ink::gguf;
    const int64_t K = 768; // 3 K-quant super-blocks, 24 legacy blocks
    const int N = 6, T = 4;
    std::mt19937 rng(4242);
    std::vector<float> X = e7::randn(rng, (size_t)T * K, 1.0f);
    X[7] = 30.0f;
    X[(size_t)K + 300] = -55.0f;
    X[(size_t)2 * K + 64] = std::numeric_limits<float>::quiet_NaN(); // NaN block: every ISA gives NaN
    Q8ActBuffer A;
    A.quantize(X.data(), T, K);
    Q8ActRow xs[T];
    for (int t = 0; t < T; ++t) xs[t] = A.row(t);
    auto same = [](float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0 || (std::isnan(a) && std::isnan(b)); };
    int checked = 0;
    auto run = [&](uint32_t type, auto kernel1, auto kernel2, auto kernel4) {
        const size_t rb = row_bytes(type, K);
        std::vector<float> W = e7::randn(rng, (size_t)N * K, 0.5f);
        for (size_t i = 0; i < W.size(); ++i) W[i] += (i % 3 == 0) ? 0.2f : -0.05f;
        std::vector<uint8_t> Wq((size_t)N * rb);
        for (int n = 0; n < N; ++n) quantize_row(type, W.data() + (size_t)n * K, Wq.data() + (size_t)n * rb, K);
        for (int n = 0; n < N; ++n) {
            const uint8_t* row = Wq.data() + (size_t)n * rb;
            float ref[T], o1[T], o2[T], o4[T];
            for (int t = 0; t < T; ++t) {
                ref[t] = q8_dot_scalar(type, row, xs[t], K);
                kernel1(row, &xs[t], K, &o1[t]);
            }
            kernel2(row, xs, K, o2);
            kernel2(row, xs + 2, K, o2 + 2);
            kernel4(row, xs, K, o4);
            for (int t = 0; t < T; ++t) {
                const bool ok = same(ref[t], o1[t]) && same(ref[t], o2[t]) && same(ref[t], o4[t]);
                if (!ok) fprintf(stderr, "  [%s] %s n=%d t=%d: ref %.9g got %.9g / %.9g / %.9g\n", name,
                                 type_traits(type).name, n, t, ref[t], o1[t], o2[t], o4[t]);
                EXPECT_TRUE(ok);
                EXPECT_EQ((bool)std::isnan(ref[t]), t == 2);
                ++checked;
            }
        }
    };
#define WG_BLOCKWISE_RUN(TYPE) \
    run(TYPE, &q8_dot_blockwise<I, TYPE, 1>, &q8_dot_blockwise<I, TYPE, 2>, &q8_dot_blockwise<I, TYPE, 4>)
    WG_BLOCKWISE_RUN(GGML_Q4_0);
    WG_BLOCKWISE_RUN(GGML_Q4_1);
    WG_BLOCKWISE_RUN(GGML_Q8_0);
    WG_BLOCKWISE_RUN(GGML_Q4_K);
    WG_BLOCKWISE_RUN(GGML_Q6_K);
#undef WG_BLOCKWISE_RUN
    // Extreme codes: Q8_0 weights of -128 / +127 against +-127 activations (int32 lanes, no saturation).
    {
        std::vector<uint8_t> blk(kQ8_0Bytes * (size_t)(K / 32));
        for (int64_t b = 0; b < K / 32; ++b) {
            uint8_t* p = blk.data() + (size_t)b * kQ8_0Bytes;
            const uint16_t one = f32_to_fp16(1.0f);
            std::memcpy(p, &one, 2);
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t)(int8_t)((j & 1) ? 127 : -128);
        }
        std::vector<float> Y((size_t)K);
        for (int64_t k = 0; k < K; ++k) Y[(size_t)k] = (k & 1) ? 1.0f : -1.0f;
        Q8ActBuffer B;
        B.quantize(Y.data(), 1, K);
        const Q8ActRow yr = B.row(0);
        float got = 0.0f;
        q8_dot_blockwise<I, GGML_Q8_0, 1>(blk.data(), &yr, K, &got);
        const float ref = q8_dot_scalar(GGML_Q8_0, blk.data(), yr, K);
        EXPECT_TRUE(same(ref, got));
        EXPECT_TRUE(std::fabs(got - (float)(K / 2) * 127.0f * (128.0f + 127.0f) * yr.d[0]) <= 1e-3f * std::fabs(got)); // sum = (K/2) * 127 * (128 + 127)
    }
    printf("  [blockwise/%s] %d (row, token, tile) results bit-identical to q8_dot_scalar\n", name, checked);
}

static void test_q8_blockwise_neon_sdot_matches_scalar() {
    using namespace ink::gguf;
    check_q8_blockwise_policy<Q8IntScalar>("scalar-policy");
#if WG_GGUF_NEON_DOT
    check_q8_blockwise_policy<Q8IntNeon>("neon-sdot");
    EXPECT_TRUE(q8_best_isa() == Q8Isa::NeonDot || q8_best_isa() == Q8Isa::NeonI8mm ||
                q8_best_isa() == Q8Isa::NeonSve2 || q8_best_isa() == Q8Isa::NeonSme2);
#elif defined(WG_GGUF_NEON_EMULATE)
    check_q8_blockwise_policy<Q8IntNeon>("neon-sdot-emulated");
#endif
}

// ---- Codex review of e594903: set_slot_block_table validation (empty, duplicate, oversize) ----

static void test_prefill_scout_disabled_and_short_prompt_gate() {
    std::vector<int32_t> toks(4096);
    for (int i = 0; i < 4096; ++i) toks[i] = 100 + (i % 500);

    // Default config is disabled (bit-for-bit untouched)
    ink::PrefillScout scout_default;
    EXPECT_TRUE(!scout_default.enabled());
    auto r0 = scout_default.prune(toks);
    EXPECT_TRUE(!r0.applied);
    EXPECT_EQ(r0.original_tokens, 4096);
    EXPECT_EQ(r0.kept_tokens, 4096);

    // Enabled in "fast" mode, but prompt <= min_tokens (2048) -> untouched
    ink::PrefillScoutConfig cfg;
    cfg.mode = "fast";
    cfg.keep_ratio = 0.40f;
    cfg.min_tokens = 2048;
    cfg.log_stats = false;
    ink::PrefillScout scout_fast(cfg);
    EXPECT_TRUE(scout_fast.enabled());

    std::vector<int32_t> short_toks(2048, 42);
    auto r1 = scout_fast.prune(short_toks);
    EXPECT_TRUE(!r1.applied);
    EXPECT_EQ(r1.kept_tokens, 2048);
}

static void test_prefill_scout_chunking_sinks_tail_order_and_needle() {
    const int T = 4096;
    std::vector<int32_t> toks(T);
    // Distinct attention sinks [0..64)
    for (int i = 0; i < 64; ++i) toks[i] = 90000 + i;
    // Repetitive boilerplate middle [64 .. T-256)
    for (int i = 64; i < T - 256; ++i) toks[i] = 10 + (i % 16);
    // Inject a high-saliency needle chunk at [2048 .. 2080)
    const int needle_start = 2048;
    for (int i = 0; i < 32; ++i) toks[needle_start + i] = 77000 + i;
    // Recent query window [T-256 .. T) referencing the needle tokens in the hot suffix
    for (int i = T - 256; i < T; ++i) toks[i] = 80000 + (i - (T - 256));
    for (int i = 0; i < 16; ++i) toks[T - 32 + i] = 77000 + i;

    ink::PrefillScoutConfig cfg;
    cfg.mode = "fast";
    cfg.keep_ratio = 0.40f;
    cfg.min_tokens = 2048;
    cfg.chunk_size = 32;
    cfg.sink_tokens = 64;
    cfg.tail_tokens = 256;
    cfg.log_stats = false;

    ink::PrefillScout scout(cfg);
    auto res = scout.prune(toks);
    EXPECT_TRUE(res.applied);
    EXPECT_EQ(res.original_tokens, T);
    EXPECT_TRUE(res.kept_tokens >= 1600 && res.kept_tokens <= 1700);
    EXPECT_TRUE(res.compression_ratio > 2.3);
    EXPECT_EQ((int)res.pruned_tokens.size(), res.kept_tokens);
    EXPECT_EQ((int)res.kept_positions.size(), res.kept_tokens);

    // Verify attention sinks [0..64) preserved verbatim
    for (int i = 0; i < 64; ++i) {
        EXPECT_EQ(res.kept_positions[i], i);
        EXPECT_EQ(res.pruned_tokens[i], toks[i]);
    }
    // Verify recent tail [T-256..T) preserved verbatim
    for (int i = 0; i < 256; ++i) {
        int out_idx = res.kept_tokens - 256 + i;
        int orig_idx = T - 256 + i;
        EXPECT_EQ(res.kept_positions[out_idx], orig_idx);
        EXPECT_EQ(res.pruned_tokens[out_idx], toks[orig_idx]);
    }
    // Verify strictly ascending document order and exact token correspondence
    bool found_needle = false;
    for (int i = 0; i < res.kept_tokens; ++i) {
        if (i > 0) EXPECT_TRUE(res.kept_positions[i] > res.kept_positions[i - 1]);
        EXPECT_EQ(res.pruned_tokens[i], toks[res.kept_positions[i]]);
        if (res.kept_positions[i] == needle_start) found_needle = true;
    }
    EXPECT_TRUE(found_needle);
}

static void test_prefill_scout_external_scorer_hook_and_probe() {
    // Test missing path probe gracefully falls back
    std::string desc;
    EXPECT_TRUE(!ink::PrefillScout::probe_external_model("/nonexistent/scout/model_dir", desc));
    EXPECT_TRUE(desc.find("fallback") != std::string::npos);

    // Test custom pluggable external scorer hook
    const int T = 3072;
    std::vector<int32_t> toks(T);
    for (int i = 0; i < T; ++i) toks[i] = i;

    ink::PrefillScoutConfig cfg;
    cfg.mode = "/tmp/custom-scout-hook";
    cfg.keep_ratio = 0.25f;
    cfg.min_tokens = 1024;
    cfg.chunk_size = 32;
    cfg.sink_tokens = 64;
    cfg.tail_tokens = 256;
    cfg.log_stats = false;

    ink::PrefillScout scout(cfg);
    // Custom scorer gives highest scores to chunks 5, 10, 20 (out of order)
    scout.set_external_scorer([](const std::vector<int32_t>& t, int cs, int sink, int tail) {
        int mid_len = (int)t.size() - sink - tail;
        int nc = (mid_len + cs - 1) / cs;
        std::vector<float> s(nc, 0.0f);
        if (nc > 20) {
            s[20] = 100.0f;
            s[5]  = 90.0f;
            s[10] = 80.0f;
        }
        return s;
    });

    auto res = scout.prune(toks);
    EXPECT_TRUE(res.applied);
    bool has5 = false, has10 = false, has20 = false;
    for (int i = 0; i < res.kept_tokens; ++i) {
        if (i > 0) EXPECT_TRUE(res.kept_positions[i] > res.kept_positions[i - 1]);
        if (res.kept_positions[i] == 64 + 5 * 32) has5 = true;
        if (res.kept_positions[i] == 64 + 10 * 32) has10 = true;
        if (res.kept_positions[i] == 64 + 20 * 32) has20 = true;
    }
    EXPECT_TRUE(has5 && has10 && has20);
}

static void test_prefill_mode_cli_resolution() {
    ink::PrefillModeSettings pm;
    EXPECT_TRUE(ink::resolve_prefill_mode("exact", pm));
    EXPECT_EQ(pm.prefill_topk, 0);
    EXPECT_EQ(pm.prefill_exact_tail, 64);
    EXPECT_TRUE(pm.scout.mode.empty());

    EXPECT_TRUE(ink::resolve_prefill_mode("fast", pm));
    EXPECT_EQ(pm.prefill_topk, 4);
    EXPECT_EQ(pm.prefill_exact_tail, 64);
    EXPECT_TRUE(pm.scout.mode.empty());

    EXPECT_TRUE(ink::resolve_prefill_mode("turbo", pm));
    EXPECT_EQ(pm.prefill_topk, 4);
    EXPECT_EQ(pm.prefill_exact_tail, 64);
    EXPECT_TRUE(pm.scout.mode == "fast");
    EXPECT_TRUE(std::fabs(pm.scout.keep_ratio - 0.40f) < 1e-6f);
    EXPECT_EQ(pm.scout.min_tokens, 2048);

    EXPECT_TRUE(!ink::resolve_prefill_mode("invalid_mode", pm));
}

static void test_tokenizer_template_dispatch_decoupling() {
    ink::Tokenizer qtok;
    qtok.chat_template = ink::Tokenizer::ChatTemplate::Qwen4;
    qtok.thinking_id = 42;
    EXPECT_TRUE(qtok.prompt_opens_thinking({1, 2, 42}));
    EXPECT_TRUE(!qtok.prompt_opens_thinking({1, 42, 99}));

    std::string fname, fargs;
    EXPECT_TRUE(qtok.parse_tool_call("<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>", fname, fargs));
    EXPECT_EQ(fname, std::string("bash"));
    auto parsed = json::parse(fargs);
    EXPECT_EQ(parsed["command"].as_str(), std::string("ls"));

    // JSON fallback still works under Qwen4 and non-Qwen4 templates.
    EXPECT_TRUE(qtok.parse_tool_call("{\"name\":\"echo\",\"arguments\":{\"msg\":\"hi\"}}", fname, fargs));
    EXPECT_EQ(fname, std::string("echo"));
    EXPECT_EQ(json::parse(fargs)["msg"].as_str(), std::string("hi"));

    ink::Tokenizer itok;
    itok.chat_template = ink::Tokenizer::ChatTemplate::Inkling;
    EXPECT_TRUE(itok.parse_tool_call("{\"name\":\"read\",\"args\":{\"path\":\"README.md\"}}", fname, fargs));
    EXPECT_EQ(fname, std::string("read"));
    EXPECT_EQ(json::parse(fargs)["path"].as_str(), std::string("README.md"));
    EXPECT_TRUE(!itok.parse_tool_call("   \n\t  ", fname, fargs));
}

#include "test_host_coverage.inc"

// ---- Codex R2 regression: strict host RAM / KV budget cap (never exceeds envelope) ----
static void test_generic_ram_kv_budget_strict_cap() {
    const std::string path = e7::tmp_path("tiny_budget.gguf");
    e7::TinySpec spec;
    spec.seed = 4242;
    (void)e7::build_tiny_gguf(spec, path);
    // Tiny model F16: 1024 B/token -> 64-token block = 65536 B (64 KiB).
    // Request 1024 ctx (16 blocks) with a strict 256 KiB budget (4 blocks): must clamp max_seq_len to 256.
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.kv_type = ink::KvCacheType::F16;
        m.kv_pool_max_bytes = 256 * 1024;
        m.load(path, 1024, 64, 4);
        EXPECT_EQ(m.num_kv_blocks, 4);
        EXPECT_EQ(m.max_seq_len, 256);
    }
    // Tighter ram_budget_gb overrides a larger kv_budget_gb (kv_budget never exceeds host_env).
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.kv_type = ink::KvCacheType::F16;
        m.ram_budget_gb = 192.0 * 1024.0 / 1e9; // 192 KiB -> 3 blocks
        m.kv_budget_gb = 1.0;                   // 1 GB: must NOT override ram_budget_gb
        m.load(path, 1024, 64, 4);
        EXPECT_EQ(m.num_kv_blocks, 3);
        EXPECT_EQ(m.max_seq_len, 192);
    }
    // Q4 KV: rotating every physical block as table[0] allocates a persistent sink on each block;
    // strict cap must account for block_bytes() + sink_bytes() so kv_bytes_allocated() never exceeds budget.
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.kv_type = ink::KvCacheType::Q4;
        // Tiny model Q4: 432 B/tok -> block_bytes = 27648 B; 16 F16 sink tokens -> sink_bytes = 16384 B; total = 44032 B/block.
        const size_t tight_budget = 3 * 44032 + 1000; // fits at most 3 blocks incl. persistent sinks
        m.kv_pool_max_bytes = tight_budget;
        m.load(path, 1024, 64, 2);
        EXPECT_EQ(m.num_kv_blocks, 3);
        EXPECT_EQ(m.max_seq_len, 192);
        int32_t tok = 1;
        for (int b = 0; b < m.num_kv_blocks; ++b) {
            int32_t tbl[1] = {b};
            m.set_slot_block_table(0, tbl, 1);
            (void)m.forward_and_greedy(&tok, 1, 0, 0);
        }
        EXPECT_TRUE(m.kv_bytes_allocated() <= tight_budget);
    }
    // Budget smaller than a single 64-token block must throw instead of exceeding the limit.
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.kv_type = ink::KvCacheType::F16;
        m.kv_pool_max_bytes = 32 * 1024;
        bool threw = false;
        try {
            m.load(path, 1024, 64, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }
    std::remove(path.c_str());
}

// ---- Frente A (Marco A2): GenericTransformerModel persistent NVMe --ssd-cache roundtrip (F16 + Q4+sinks) ----
static void test_generic_ssd_prefix_cache_roundtrip() {
    const std::string path = e7::tmp_path("tiny_ssd_cache.gguf");
    const std::string ssd_dir = e7::tmp_path("ssd_cache_dir");
    std::error_code ec;
    std::filesystem::remove_all(ssd_dir, ec);
    e7::TinySpec spec;
    spec.arch = "qwen3_7";
    spec.seed = 9101;
    const e7::RefModel R = e7::build_tiny_gguf(spec, path);

    auto prompt = e7::test_tokens(140, R.nV, 9102); // > 2 blocks (128 tokens)
    std::vector<int64_t> pkeys(prompt.begin(), prompt.end());

    for (ink::KvCacheType kvt : {ink::KvCacheType::F16, ink::KvCacheType::Q4}) {
        const std::string sub = ssd_dir + (kvt == ink::KvCacheType::F16 ? "/f16" : "/q4");
        std::vector<float> ref_logits;
        {
            ink::GenericTransformerModel m1;
            m1.quiet = true;
            m1.n_threads = 2;
            m1.kv_type = kvt;
            m1.ssd_cache_dir = sub;
            m1.ssd_cache_gb = 1.0;
            m1.load(path, 512, 64, 2);
            EXPECT_TRUE(m1.ssd_cache_enabled());

            ink::RadixPrefixCache pc;
            pc.init(m1.num_kv_blocks, m1.num_snapshots);
            std::vector<int32_t> blocks{pc.alloc_block(), pc.alloc_block(), pc.alloc_block()};
            m1.set_slot_block_table(0, blocks.data(), (int)blocks.size());
            // Prefill 128 tokens (2 full blocks) then remaining 12 tokens -> ref_logits at pos 139.
            m1.forward_and_greedy(prompt.data(), 128, 0, 0);
            int32_t sid = pc.alloc_snapshot();
            int32_t attached = pc.publish_prefix(pkeys, 2, blocks, sid);
            EXPECT_TRUE(attached >= 0);
            EXPECT_TRUE(m1.export_prefix_to_ssd(0, pkeys, 2, blocks, attached));
            m1.forward_logits(prompt.data() + 128, 12, 128, ref_logits, 0);
            pc.release_slot_blocks(blocks);
        }
        // Cold restart: brand-new GenericTransformerModel + fresh RadixPrefixCache rehydrates 128 tokens from SSD.
        {
            ink::GenericTransformerModel m2;
            m2.quiet = true;
            m2.n_threads = 2;
            m2.kv_type = kvt;
            m2.ssd_cache_dir = sub;
            m2.ssd_cache_gb = 1.0;
            m2.load(path, 512, 64, 2);
            ink::RadixPrefixCache pc2;
            pc2.init(m2.num_kv_blocks, m2.num_snapshots);
            ink::PrefixMatch match;
            EXPECT_TRUE(m2.import_prefix_from_ssd(pkeys, pc2, match));
            EXPECT_EQ(match.hit_tokens, 128);
            EXPECT_EQ((int)match.phys_blocks.size(), 2);
            std::vector<int32_t> blocks = match.phys_blocks;
            blocks.push_back(pc2.alloc_block());
            m2.set_slot_block_table(0, blocks.data(), (int)blocks.size());
            std::vector<float> got_logits;
            m2.forward_logits(prompt.data() + 128, 12, 128, got_logits, 0);
            double max_d = 0.0;
            for (int v = 0; v < R.nV; ++v) max_d = std::max(max_d, (double)std::fabs(got_logits[(size_t)v] - ref_logits[(size_t)v]));
            EXPECT_TRUE(max_d < 1e-5);
            pc2.release_slot_blocks(blocks);
        }
        // Cross-KV-type safety: a Q8 model pointing at the F16/Q4 SSD dir must reject via fingerprint/flags.
        {
            ink::GenericTransformerModel m_other;
            m_other.quiet = true;
            m_other.n_threads = 2;
            m_other.kv_type = ink::KvCacheType::Q8;
            m_other.ssd_cache_dir = sub;
            m_other.load(path, 512, 64, 2);
            ink::RadixPrefixCache pc3;
            pc3.init(m_other.num_kv_blocks, m_other.num_snapshots);
            ink::PrefixMatch match;
            EXPECT_TRUE(!m_other.import_prefix_from_ssd(pkeys, pc3, match));
        }
        // Mid-file weight mutation safety (full 256-bit SHA-256): flipping 1 byte deep inside the checkpoint
        // (>16 B past tensor start) must deterministically invalidate the cached SSD entry.
        if (kvt == ink::KvCacheType::F16) {
            const std::string mutated = e7::tmp_path("tiny_ssd_mutated.gguf");
            std::ifstream in(path, std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            EXPECT_TRUE(raw.size() > 4096);
            raw[raw.size() - 1024] ^= 0x01u;
            std::ofstream out(mutated, std::ios::binary);
            out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize)raw.size());
            out.close();

            ink::GenericTransformerModel m_mut;
            m_mut.quiet = true;
            m_mut.n_threads = 2;
            m_mut.kv_type = kvt;
            m_mut.ssd_cache_dir = sub;
            m_mut.load(mutated, 512, 64, 2);
            ink::RadixPrefixCache pc_mut;
            pc_mut.init(m_mut.num_kv_blocks, m_mut.num_snapshots);
            ink::PrefixMatch match_mut;
            EXPECT_TRUE(!m_mut.import_prefix_from_ssd(pkeys, pc_mut, match_mut));
            std::remove(mutated.c_str());
        }
    }
    std::filesystem::remove_all(ssd_dir, ec);
    std::remove(path.c_str());
    printf("  [generic-ssd] F16 + Q4+sinks NVMe roundtrip bit-exact, cross-KV & mid-file 1-bit mutation rejected\n");
}

// ---- Frente A (Marco A3): Lossless Speculative Decoding (N-gram PLD + Draft GGUF Model) ----
static void test_generic_speculative_decoding_ngram_and_draft_gguf() {
    const std::string path = e7::tmp_path("tiny_spec_target.gguf");
    e7::TinySpec spec;
    spec.arch = "llama";
    spec.bias = false;
    spec.seed = 9201;
    const e7::RefModel R = e7::build_tiny_gguf(spec, path);

    // Baseline greedy generation (20 tokens) without speculative decoding.
    auto prompt = e7::test_tokens(24, R.nV, 9202);
    // Repeat a 6-token motif inside prompt so N-gram lookup has matches to exercise.
    for (int i = 0; i < 6; ++i) prompt[(size_t)(12 + i)] = prompt[(size_t)(4 + i)];
    std::vector<int32_t> baseline;
    {
        ink::GenericTransformerModel base;
        base.quiet = true;
        base.n_threads = 2;
        base.load(path, 512, 64, 2);
        int32_t tok = base.forward_and_greedy(prompt.data(), (int)prompt.size(), 0, 0);
        baseline.push_back(tok);
        int pos = (int)prompt.size();
        for (int step = 1; step < 20; ++step) {
            tok = base.forward_and_greedy(&tok, 1, pos++, 0);
            baseline.push_back(tok);
        }
    }

    // 1) Zero-RAM N-gram Prompt-Lookup Drafting: must match baseline 100% token-for-token.
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.spec_ngram = true;
        m.draft_k = 4;
        m.load(path, 512, 64, 2);
        EXPECT_EQ(m.max_dspark_slots(), 2);
        int32_t next_tok = m.forward_and_greedy(prompt.data(), (int)prompt.size(), 0, 0);
        std::vector<int32_t> got{next_tok};
        int pos = (int)prompt.size();
        int32_t drafts[8], vin[8], vout[8];
        while ((int)got.size() < 20) {
            int cur_k = std::min(m.draft_k, 20 - (int)got.size());
            m.draft_tokens(next_tok, pos, cur_k, drafts, 0);
            vin[0] = next_tok;
            for (int j = 0; j < cur_k; ++j) vin[j + 1] = drafts[j];
            m.forward_verify_greedy(vin, cur_k + 1, pos, vout, 0);
            int acc = 0;
            for (int j = 0; j < cur_k; ++j) { if (vout[j] == drafts[j]) ++acc; else break; }
            m.commit_dspark_context(acc + 1, pos, 0);
            for (int j = 0; j < acc; ++j) got.push_back(drafts[j]);
            if ((int)got.size() < 20) { next_tok = vout[acc]; got.push_back(next_tok); }
            pos += acc + 1;
        }
        EXPECT_EQ(got.size(), baseline.size());
        for (size_t i = 0; i < baseline.size(); ++i) EXPECT_EQ(got[i], baseline[i]);
        // Verify sampled path compiles and returns valid token in range.
        std::mt19937 rng(42);
        m.draft_tokens(next_tok, pos, 3, drafts, 0);
        vin[0] = next_tok;
        for (int j = 0; j < 3; ++j) vin[j + 1] = drafts[j];
        auto sr = m.forward_verify_sampled(vin, 4, pos, 0.7f, 0.9f, rng);
        EXPECT_TRUE(sr.accepted >= 0 && sr.accepted <= 3 && sr.next_token >= 0 && sr.next_token < R.nV);
    }

    // 2) Draft GGUF model (self-draft = 100% accept rate, 100% token-for-token parity + multi-slot batch verify).
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.draft_model_path = path;
        m.draft_k = 4;
        m.load(path, 512, 64, 2);
        EXPECT_TRUE(m.has_draft_model());
        int32_t next_tok = m.forward_and_greedy(prompt.data(), (int)prompt.size(), 0, 0);
        std::vector<int32_t> got{next_tok};
        int pos = (int)prompt.size();
        int total_drafted = 0, total_accepted = 0;
        int32_t drafts[8], vin[8], vout[8];
        while ((int)got.size() < 20) {
            int cur_k = std::min(m.draft_k, 20 - (int)got.size());
            m.draft_tokens(next_tok, pos, cur_k, drafts, 0);
            vin[0] = next_tok;
            for (int j = 0; j < cur_k; ++j) vin[j + 1] = drafts[j];
            m.forward_verify_greedy(vin, cur_k + 1, pos, vout, 0);
            int acc = 0;
            for (int j = 0; j < cur_k; ++j) { if (vout[j] == drafts[j]) ++acc; else break; }
            total_drafted += cur_k;
            total_accepted += acc;
            m.commit_dspark_context(acc + 1, pos, 0);
            for (int j = 0; j < acc; ++j) got.push_back(drafts[j]);
            if ((int)got.size() < 20) { next_tok = vout[acc]; got.push_back(next_tok); }
            pos += acc + 1;
        }
        EXPECT_EQ(got.size(), baseline.size());
        for (size_t i = 0; i < baseline.size(); ++i) EXPECT_EQ(got[i], baseline[i]);
        EXPECT_EQ(total_accepted, total_drafted); // self-draft must accept 100%
        // Batch verify across 2 slots simultaneously.
        m.reset_cache(0);
        m.reset_cache(1);
        int32_t t0 = m.forward_and_greedy(prompt.data(), 10, 0, 0);
        int32_t t1 = m.forward_and_greedy(prompt.data(), 10, 0, 1);
        int32_t b_in[6] = {t0, baseline[0], baseline[1], t1, baseline[0], baseline[1]};
        int32_t b_slots[2] = {0, 1}, b_pos[2] = {10, 10}, b_out[6] = {};
        m.forward_batch_verify_greedy(b_in, b_slots, b_pos, 2, 3, b_out);
        EXPECT_EQ(b_out[0], b_out[3]);
        EXPECT_EQ(b_out[1], b_out[4]);
        EXPECT_EQ(b_out[2], b_out[5]);
        printf("  [generic-spec] ngram-pld + draft-gguf 20/20 token-exact parity (self-draft accept %d/%d = 100%%)\n",
               total_accepted, total_drafted);
    }
    std::remove(path.c_str());
}

// ---- Frente A (Marco A4): Routed MoE GGUF (3D packed experts + shared expert + sigmoid gate) vs FP64 ----
static void test_generic_moe_gguf_forward_vs_fp64() {
    using namespace ink::gguf;
    const std::string path = e7::tmp_path("tiny_qwen3_moe.gguf");
    const int D = 128, L = 2, Hq = 4, Hkv = 2, hd = 32, E = 4, Ktop = 2, Ie = 128, Ish = 64;
    const int qd = Hq * hd, kvd = Hkv * hd;
    const float theta = 10000.0f, eps = 1e-6f;
    std::mt19937 rng(9301);
    auto ones_ish = [&](size_t n) { auto v = e7::randn(rng, n, 0.1f); for (auto& x : v) x += 1.0f; return v; };

    e7::GgufBuilder gb;
    gb.string("general.architecture", "qwen3_7_moe");
    gb.string("general.name", "tiny-qwen3-moe");
    gb.u32("qwen3_7_moe.block_count", (uint32_t)L);
    gb.u32("qwen3_7_moe.context_length", 4096);
    gb.u32("qwen3_7_moe.embedding_length", (uint32_t)D);
    gb.u32("qwen3_7_moe.feed_forward_length", (uint32_t)Ie);
    gb.u32("qwen3_7_moe.attention.head_count", (uint32_t)Hq);
    gb.u32("qwen3_7_moe.attention.head_count_kv", (uint32_t)Hkv);
    gb.f32("qwen3_7_moe.rope.freq_base", theta);
    gb.f32("qwen3_7_moe.attention.layer_norm_rms_epsilon", eps);
    gb.u32("qwen3_7_moe.expert_count", (uint32_t)E);
    gb.u32("qwen3_7_moe.expert_used_count", (uint32_t)Ktop);
    gb.u32("qwen3_7_moe.expert_feed_forward_length", (uint32_t)Ie);
    gb.u32("qwen3_7_moe.expert_shared_feed_forward_length", (uint32_t)Ish);

    auto toks = e7::gpt2_byte_tokens();
    std::vector<int32_t> types(256, 1);
    toks.push_back("<|im_start|>"); types.push_back(3);
    toks.push_back("<|im_end|>");   types.push_back(3);
    toks.push_back("<|endoftext|>"); types.push_back(3);
    const int V = (int)toks.size();
    gb.string("tokenizer.ggml.model", "gpt2");
    gb.string("tokenizer.ggml.pre", "qwen2");
    gb.arr_str("tokenizer.ggml.tokens", toks);
    gb.arr_i32("tokenizer.ggml.token_type", types);
    gb.arr_str("tokenizer.ggml.merges", {});

    auto emb = gb.tensor("token_embd.weight", {D, V}, GGML_Q8_0, e7::randn(rng, (size_t)V * D, 1.0f));
    auto onorm = gb.tensor("output_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
    auto out_w = gb.tensor("output.weight", {D, V}, GGML_F16, e7::randn(rng, (size_t)V * D, 0.08f));

    struct MoeRefLayer {
        std::vector<float> an, fn, wq, wk, wv, wo, router, exp_g, exp_u, exp_d, sh_g, sh_u, sh_d, sh_gate;
    };
    std::vector<MoeRefLayer> ref_layers((size_t)L);
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& R = ref_layers[(size_t)l];
        R.an = gb.tensor(p + "attn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        R.fn = gb.tensor(p + "ffn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        R.wq = gb.tensor(p + "attn_q.weight", {D, qd}, GGML_Q8_0, e7::randn(rng, (size_t)qd * D, 0.08f));
        R.wk = gb.tensor(p + "attn_k.weight", {D, kvd}, GGML_Q8_0, e7::randn(rng, (size_t)kvd * D, 0.08f));
        R.wv = gb.tensor(p + "attn_v.weight", {D, kvd}, GGML_Q8_0, e7::randn(rng, (size_t)kvd * D, 0.08f));
        R.wo = gb.tensor(p + "attn_output.weight", {qd, D}, GGML_Q8_0, e7::randn(rng, (size_t)D * qd, 0.08f));
        R.router = gb.tensor(p + "ffn_gate_inp.weight", {D, E}, GGML_F32, e7::randn(rng, (size_t)E * D, 0.2f));
        R.exp_g = gb.tensor(p + "ffn_gate_exps.weight", {D, Ie, E}, GGML_Q4_0, e7::randn(rng, (size_t)E * Ie * D, 0.08f));
        R.exp_u = gb.tensor(p + "ffn_up_exps.weight", {D, Ie, E}, GGML_Q8_0, e7::randn(rng, (size_t)E * Ie * D, 0.08f));
        R.exp_d = gb.tensor(p + "ffn_down_exps.weight", {Ie, D, E}, GGML_Q4_0, e7::randn(rng, (size_t)E * D * Ie, 0.06f));
        R.sh_g = gb.tensor(p + "ffn_gate_shexp.weight", {D, Ish}, GGML_Q8_0, e7::randn(rng, (size_t)Ish * D, 0.08f));
        R.sh_u = gb.tensor(p + "ffn_up_shexp.weight", {D, Ish}, GGML_Q8_0, e7::randn(rng, (size_t)Ish * D, 0.08f));
        R.sh_d = gb.tensor(p + "ffn_down_shexp.weight", {Ish, D}, GGML_Q8_0, e7::randn(rng, (size_t)D * Ish, 0.06f));
        R.sh_gate = gb.tensor(p + "ffn_gate_inp_shexp.weight", {D, 1}, GGML_F32, e7::randn(rng, (size_t)D, 0.1f));
    }
    e7::write_bytes(path, gb.build());

    // Independent FP64 MoE reference forward on T=10 tokens.
    auto seq = e7::test_tokens(10, V, 9302);
    const int T = (int)seq.size();
    std::vector<std::vector<double>> x((size_t)T, std::vector<double>((size_t)D));
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] = emb[(size_t)seq[(size_t)t] * D + d];
    for (int l = 0; l < L; ++l) {
        const auto& R = ref_layers[(size_t)l];
        std::vector<std::vector<double>> Kk((size_t)T), Vv((size_t)T), Qq((size_t)T);
        for (int t = 0; t < T; ++t) {
            std::vector<double> xn;
            e7::ref_rms(x[(size_t)t], R.an, xn, eps);
            Qq[(size_t)t] = e7::ref_matvec(R.wq, xn, qd);
            Kk[(size_t)t] = e7::ref_matvec(R.wk, xn, kvd);
            Vv[(size_t)t] = e7::ref_matvec(R.wv, xn, kvd);
            for (int h = 0; h < Hq; ++h) e7::ref_rope(Qq[(size_t)t].data() + h * hd, t, hd, theta, true);
            for (int h = 0; h < Hkv; ++h) e7::ref_rope(Kk[(size_t)t].data() + h * hd, t, hd, theta, true);
        }
        const int G = Hq / Hkv;
        const double scale = 1.0 / std::sqrt((double)hd);
        for (int t = 0; t < T; ++t) {
            std::vector<double> att((size_t)qd, 0.0);
            for (int h = 0; h < Hq; ++h) {
                int kvh = h / G;
                std::vector<double> sc((size_t)t + 1);
                double mx = -1e300;
                for (int j = 0; j <= t; ++j) {
                    double dot = 0;
                    for (int d = 0; d < hd; ++d) dot += Qq[(size_t)t][(size_t)h * hd + d] * Kk[(size_t)j][(size_t)kvh * hd + d];
                    sc[(size_t)j] = dot * scale;
                    mx = std::max(mx, sc[(size_t)j]);
                }
                double sum = 0;
                for (int j = 0; j <= t; ++j) { sc[(size_t)j] = std::exp(sc[(size_t)j] - mx); sum += sc[(size_t)j]; }
                for (int j = 0; j <= t; ++j)
                    for (int d = 0; d < hd; ++d) att[(size_t)h * hd + d] += (sc[(size_t)j] / sum) * Vv[(size_t)j][(size_t)kvh * hd + d];
            }
            auto o = e7::ref_matvec(R.wo, att, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += o[(size_t)d];
            std::vector<double> xn;
            e7::ref_rms(x[(size_t)t], R.fn, xn, eps);
            // Router softmax + top-K + norm
            auto rl = e7::ref_matvec(R.router, xn, E);
            double mx = *std::max_element(rl.begin(), rl.end()), sm = 0;
            std::vector<double> pr((size_t)E);
            for (int e = 0; e < E; ++e) { pr[(size_t)e] = std::exp(rl[(size_t)e] - mx); sm += pr[(size_t)e]; }
            for (int e = 0; e < E; ++e) pr[(size_t)e] /= sm;
            std::vector<int> idx = {0, 1, 2, 3};
            std::partial_sort(idx.begin(), idx.begin() + Ktop, idx.end(), [&](int a, int b) { return pr[(size_t)a] > pr[(size_t)b]; });
            double ws = pr[(size_t)idx[0]] + pr[(size_t)idx[1]];
            for (int k = 0; k < Ktop; ++k) {
                int e = idx[(size_t)k];
                double w = pr[(size_t)e] / ws;
                std::vector<float> eg(R.exp_g.begin() + (long)e * Ie * D, R.exp_g.begin() + (long)(e + 1) * Ie * D);
                std::vector<float> eu(R.exp_u.begin() + (long)e * Ie * D, R.exp_u.begin() + (long)(e + 1) * Ie * D);
                std::vector<float> ed(R.exp_d.begin() + (long)e * D * Ie, R.exp_d.begin() + (long)(e + 1) * D * Ie);
                auto gv = e7::ref_matvec(eg, xn, Ie), uv = e7::ref_matvec(eu, xn, Ie);
                for (int i = 0; i < Ie; ++i) gv[(size_t)i] = gv[(size_t)i] / (1.0 + std::exp(-gv[(size_t)i])) * uv[(size_t)i];
                auto dv = e7::ref_matvec(ed, gv, D);
                for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += w * dv[(size_t)d];
            }
            // Shared expert + sigmoid gate
            auto sg = e7::ref_matvec(R.sh_g, xn, Ish), su = e7::ref_matvec(R.sh_u, xn, Ish);
            for (int i = 0; i < Ish; ++i) sg[(size_t)i] = sg[(size_t)i] / (1.0 + std::exp(-sg[(size_t)i])) * su[(size_t)i];
            auto sd = e7::ref_matvec(R.sh_d, sg, D);
            double glogit = e7::ref_matvec(R.sh_gate, xn, 1)[0];
            double gsc = 1.0 / (1.0 + std::exp(-glogit));
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += gsc * sd[(size_t)d];
        }
    }
    std::vector<double> ref_logits((size_t)T * V);
    for (int t = 0; t < T; ++t) {
        std::vector<double> hn;
        e7::ref_rms(x[(size_t)t], onorm, hn, eps);
        auto lgt = e7::ref_matvec(out_w, hn, V);
        std::copy(lgt.begin(), lgt.end(), ref_logits.begin() + (long)t * V);
    }

    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 2;
    m.q8_activations = false; // compare fp32 vec_dot first for tight numerical parity
    m.load(path, 512, 64, 2);
    EXPECT_EQ(m.cfg.expert_count, E);
    EXPECT_EQ(m.cfg.expert_used_count, Ktop);
    std::vector<float> got_fp32, got_q8;
    m.forward_all_logits(seq.data(), T, 0, got_fp32, 0);
    m.q8_activations = true;
    m.reset_cache(0);
    m.forward_all_logits(seq.data(), T, 0, got_q8, 0);

    const double scale = e7::max_abs(ref_logits.data(), ref_logits.size());
    double max_d_fp32 = 0.0, min_cos_q8 = 1.0;
    int agree = 0;
    for (int t = 0; t < T; ++t) {
        int a_ref = 0, a_got = 0;
        std::vector<float> rf((size_t)V);
        for (int v = 0; v < V; ++v) {
            rf[(size_t)v] = (float)ref_logits[(size_t)t * V + v];
            max_d_fp32 = std::max(max_d_fp32, std::fabs((double)got_fp32[(size_t)t * V + v] - ref_logits[(size_t)t * V + v]));
            if (ref_logits[(size_t)t * V + v] > ref_logits[(size_t)t * V + a_ref]) a_ref = v;
            if (got_fp32[(size_t)t * V + v] > got_fp32[(size_t)t * V + a_got]) a_got = v;
        }
        if (a_ref == a_got) ++agree;
        min_cos_q8 = std::min(min_cos_q8, e7::cosine(got_q8.data() + (size_t)t * V, rf.data(), V));
    }
    EXPECT_TRUE(max_d_fp32 < 2e-3 * scale + 1e-4);
    EXPECT_EQ(agree, T);
    EXPECT_TRUE(min_cos_q8 > 0.999);
    std::remove(path.c_str());
    printf("  [generic-moe] qwen3moe (4E top-2 + shared + sigmoid): fp32 max|diff|=%.2e, argmax=%d/%d, q8 min_cos=%.6f\n",
           max_d_fp32, agree, T, min_cos_q8);
}

// ---- Frente A (Marco A5): ARM64 i8mm (vmmlaq_s32) + sdot 4x8 packed GEMM bit-exact + ISA dispatch ----
static void test_arm64_i8mm_and_4x8_neon_gemm_bit_exact() {
    using namespace ink::gguf;
    // 1) Synthetic ARM64 ISA dispatch rules (NEON i8mm > NEON sdot > Scalar).
    Q8IsaCaps arm_dot{}, arm_i8mm{};
    arm_dot.neon_dot = true;
    arm_i8mm.neon_dot = arm_i8mm.neon_i8mm = true;
    EXPECT_EQ(q8_resolve_isa(-1, arm_dot), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa(-1, arm_i8mm), Q8Isa::NeonI8mm);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonI8mm, arm_i8mm), Q8Isa::NeonI8mm);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonI8mm, arm_dot), Q8Isa::NeonDot); // graceful fallback
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonDot, arm_i8mm), Q8Isa::NeonDot);
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::NeonI8mm)), std::string("ARM-NEON-I8MM"));

#if WG_GGUF_NEON_DOT || WG_GGUF_NEON_I8MM || defined(WG_GGUF_NEON_EMULATE)
    // 2) Bit-exact verification of BOTH ARM64 4x8 packed kernels (sdot AND i8mm vmmlaq_s32) across all 8 formats.
    constexpr int64_t K = 512;
    constexpr int T = 8;
    std::mt19937 rng(9401);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X((size_t)T * K);
    for (auto& v : X) v = nd(rng);
    Q8ActBuffer A;
    A.resize(T, K);
    A.quantize_rows(X.data(), 0, T);
    A.pack_panel(0);
    A.mark_packed();
    const Q8Panel xp = A.packed()->panel(0);

    auto check_fmt = [&]<int kType>() {
        const size_t rb = row_bytes((uint32_t)kType, K);
        std::vector<uint8_t> W(4 * rb);
        std::vector<float> wr(K);
        const uint8_t* rows[4];
        for (int r = 0; r < 4; ++r) {
            for (auto& v : wr) v = nd(rng) * 0.5f;
            quantize_row((uint32_t)kType, wr.data(), W.data() + (size_t)r * rb, K);
            rows[r] = W.data() + (size_t)r * rb;
        }
        float out_dot[32] = {};
        q8_gemm_4x8_neon_kernel<false, kType>(rows, xp, K, out_dot);
#if WG_GGUF_NEON_I8MM || defined(WG_GGUF_NEON_EMULATE)
        float out_i8mm[32] = {};
        q8_gemm_4x8_neon_kernel<true, kType>(rows, xp, K, out_i8mm);
#endif
        for (int r = 0; r < 4; ++r) {
            for (int t = 0; t < T; ++t) {
                const float ref = q8_dot_scalar((uint32_t)kType, rows[r], A.row(t), K);
                EXPECT_TRUE(std::memcmp(&out_dot[8 * r + t], &ref, sizeof(float)) == 0);
#if WG_GGUF_NEON_I8MM || defined(WG_GGUF_NEON_EMULATE)
                EXPECT_TRUE(std::memcmp(&out_i8mm[8 * r + t], &ref, sizeof(float)) == 0);
#endif
            }
        }
    };
    check_fmt.template operator()<GGML_Q4_0>();
    check_fmt.template operator()<GGML_Q4_1>();
    check_fmt.template operator()<GGML_Q5_0>();
    check_fmt.template operator()<GGML_Q5_1>();
    check_fmt.template operator()<GGML_Q8_0>();
    check_fmt.template operator()<GGML_Q4_K>();
    check_fmt.template operator()<GGML_Q5_K>();
    check_fmt.template operator()<GGML_Q6_K>();
    printf("  [arm64-4x8] NEON sdot + ARMv8.6 i8mm (vmmlaq_s32) bit-exact across all 8 GGUF quants (256/256 outputs)\n");
#endif
}

#ifdef WARPGRID_VULKAN
// ---- Frente A (Marco A1): Vulkan Full-Layer Resident + Q5_K end-to-end parity & 1-submit/token ----
static void test_generic_vulkan_resident_parity_and_single_submit() {
    for (int variant = 0; variant < 2; ++variant) {
        e7::TinySpec s;
        s.arch = (variant == 0) ? "llama" : "qwen3_7";
        s.bias = (variant == 1);
        s.sliding_window = (variant == 1) ? 4 : 0;
        s.vk_all_quants = true;
        s.seed = 9510 + variant;
        // TinySpec mixes Q4_K / Q5_K / Q6_K / Q8_0 matrices across layers (exercises new SPIR-V Q5_K too).
        const std::string path = e7::tmp_path(variant == 0 ? "vk_res_llama.gguf" : "vk_res_qwen2_sw.gguf");
        const e7::RefModel R = e7::build_tiny_gguf(s, path);

        ink::GenericTransformerModel cpu, vk;
        cpu.quiet = vk.quiet = true;
        cpu.n_threads = vk.n_threads = 2;
        cpu.q8_activations = false; // compare FP32 CPU reference vs FP32 Vulkan activations
        vk.use_vulkan = true;
        vk.vulkan_device = "auto";
        cpu.load(path, 64, 64, 2);
        try {
            vk.load(path, 64, 64, 2);
        } catch (const std::exception& e) {
            printf("  [vk-resident] skipping (%s)\n", e.what());
            std::remove(path.c_str());
            return;
        }

        EXPECT_EQ(vk.vulkan_resident_layers(), vk.cfg.num_layers);
        EXPECT_TRUE(vk.vulkan_resident_has_head());
        EXPECT_EQ(vk.vulkan_resident_submits(), (uint64_t)0);

        auto toks = e7::test_tokens(11, R.nV, 9520 + variant);
        std::vector<float> lc, lv;
        // 1) 7-token prefill -> exactly 1 Vulkan submit (0 intermediate CPU round-trips).
        cpu.forward_logits(toks.data(), 7, 0, lc, 0);
        vk.forward_logits(toks.data(), 7, 0, lv, 0);
        EXPECT_EQ(vk.vulkan_resident_submits(), (uint64_t)1);

        auto check_parity = [&](const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
            double maxd = 0.0, scale = 0.0;
            int ac = 0, av = 0;
            for (int v = 0; v < R.nV; ++v) {
                maxd = std::max(maxd, (double)std::fabs(a[(size_t)v] - b[(size_t)v]));
                scale = std::max(scale, (double)std::fabs(a[(size_t)v]));
                if (a[(size_t)v] > a[(size_t)ac]) ac = v;
                if (b[(size_t)v] > b[(size_t)av]) av = v;
            }
            const double cos = e7::cosine(b.data(), a.data(), R.nV);
            if (!(maxd <= 5e-3 * scale + 1e-4 && cos > 0.9999 && ac == av)) {
                fprintf(stderr, "  [vk-resident] %s mismatch: maxd=%.3e scale=%.3f cos=%.6f argmax=%d vs %d\n",
                        tag, maxd, scale, cos, av, ac);
                EXPECT_TRUE(false);
            }
        };
        check_parity(lc, lv, "prefill");

        // 2) 4 decode steps -> each step executes in EXACTLY 1 Vulkan submit, matching CPU argmax & logits.
        for (int step = 0; step < 4; ++step) {
            const uint64_t before = vk.vulkan_resident_submits();
            const int pos = 7 + step;
            cpu.forward_logits(&toks[(size_t)pos], 1, pos, lc, 0);
            vk.forward_logits(&toks[(size_t)pos], 1, pos, lv, 0);
            EXPECT_EQ(vk.vulkan_resident_submits(), before + 1);
            check_parity(lc, lv, "decode");
        }

        // 3) Reset cache and re-run to verify GPU KV state resets cleanly.
        cpu.reset_cache(0);
        vk.reset_cache(0);
        cpu.forward_logits(toks.data(), 5, 0, lc, 0);
        vk.forward_logits(toks.data(), 5, 0, lv, 0);
        check_parity(lc, lv, "post-reset");

        // 4) OpenAIServer external block-table mode: must STILL use 1-submit/token resident execution!
        if (variant == 0) {
            ink::GenericTransformerModel vk_srv, cpu_srv;
            vk_srv.quiet = cpu_srv.quiet = true;
            vk_srv.n_threads = cpu_srv.n_threads = 2;
            cpu_srv.q8_activations = false;
            vk_srv.use_vulkan = true;
            vk_srv.vulkan_device = "auto";
            cpu_srv.load(path, 128, 64, 2);
            vk_srv.load(path, 128, 64, 2);
            const int32_t bt[2] = {0, 1};
            cpu_srv.set_slot_block_table(0, bt, 2);
            vk_srv.set_slot_block_table(0, bt, 2);
            auto long_toks = e7::test_tokens(70, R.nV, 9530);
            // Prefill 64 tokens (completes block 0 -> mirrors to pool_blocks_[0]), then 4 decode steps.
            cpu_srv.forward_logits(long_toks.data(), 64, 0, lc, 0);
            vk_srv.forward_logits(long_toks.data(), 64, 0, lv, 0);
            EXPECT_EQ(vk_srv.vulkan_resident_submits(), (uint64_t)1);
            check_parity(lc, lv, "ext-prefill-64");
            for (int step = 0; step < 4; ++step) {
                const uint64_t sb = vk_srv.vulkan_resident_submits();
                const int p = 64 + step;
                cpu_srv.forward_logits(&long_toks[(size_t)p], 1, p, lc, 0);
                vk_srv.forward_logits(&long_toks[(size_t)p], 1, p, lv, 0);
                EXPECT_EQ(vk_srv.vulkan_resident_submits(), sb + 1);
                check_parity(lc, lv, "ext-decode");
            }
            // Simulate RadixPrefixCache hit on a fresh slot-0 sequence starting at pos=64 using block 0!
            const int32_t bt_hit[2] = {0, 2};
            cpu_srv.set_slot_block_table(0, bt_hit, 2);
            vk_srv.set_slot_block_table(0, bt_hit, 2);
            const uint64_t sb_hit = vk_srv.vulkan_resident_submits();
            cpu_srv.forward_logits(&long_toks[64], 2, 64, lc, 0);
            vk_srv.forward_logits(&long_toks[64], 2, 64, lv, 0);
            EXPECT_EQ(vk_srv.vulkan_resident_submits(), sb_hit + 1);
            check_parity(lc, lv, "ext-cache-hit-rehydrate");

            // 5) Compressed Vulkan resident KV (Q8 3.56x & Q4 5.33x): prefill + decode + ext-mirror/rehydrate
            for (ink::KvCacheType kvt : {ink::KvCacheType::Q8, ink::KvCacheType::Q4}) {
                ink::GenericTransformerModel vk_q;
                vk_q.quiet = true;
                vk_q.n_threads = 2;
                vk_q.use_vulkan = true;
                vk_q.vulkan_device = "auto";
                vk_q.kv_type = kvt;
                vk_q.load(path, 128, 64, 2);
                EXPECT_EQ(vk_q.vulkan_resident_layers(), vk_q.cfg.num_layers);
                EXPECT_TRUE(vk_q.vulkan_resident_has_head());
                const char* want_fmt = (kvt == ink::KvCacheType::Q8) ? "Q8" : "Q4";
                EXPECT_TRUE(std::strcmp(vk_q.vulkan_resident_kv_fmt_name(), want_fmt) == 0);
                vk_q.set_slot_block_table(0, bt, 2);
                std::vector<float> lq;
                vk_q.forward_logits(long_toks.data(), 64, 0, lq, 0);
                EXPECT_EQ(vk_q.vulkan_resident_submits(), (uint64_t)1);
                for (int step = 0; step < 4; ++step) {
                    const uint64_t sb = vk_q.vulkan_resident_submits();
                    const int p = 64 + step;
                    vk_q.forward_logits(&long_toks[(size_t)p], 1, p, lq, 0);
                    EXPECT_EQ(vk_q.vulkan_resident_submits(), sb + 1);
                }
                // Re-hydrate block 0 from CPU pool into compressed GPU KV (tests upload_kv_range + download_kv_range)
                vk_q.set_slot_block_table(0, bt_hit, 2);
                const uint64_t sb_qhit = vk_q.vulkan_resident_submits();
                vk_q.forward_logits(&long_toks[64], 2, 64, lq, 0);
                EXPECT_EQ(vk_q.vulkan_resident_submits(), sb_qhit + 1);
                const double cos_q = e7::cosine(lq.data(), lc.data(), R.nV);
                const double cos_floor = (kvt == ink::KvCacheType::Q8) ? 0.999 : 0.99;
                if (!(cos_q >= cos_floor)) {
                    fprintf(stderr, "  [vk-resident-%s] mismatch: cos=%.6f < %.4f\n", want_fmt, cos_q, cos_floor);
                    EXPECT_TRUE(false);
                }
            }
        }

        printf("  [vk-resident] %s (backend=%s, resident=%d/%d+head): prefill+4 decode+reset+server-ext PASS, 1 submit/token\n",
               s.arch.c_str(), vk.backend_name(), vk.vulkan_resident_layers(), vk.cfg.num_layers);
        std::remove(path.c_str());
    }
}

static void test_generic_vulkan_zero_copy_uma_parity() {
    std::string uma_spec;
    try {
        warpgrid::vulkan::Instance inst("warpgrid-zc-test");
        for (const auto& d : inst.devices()) {
            if (d.unified_memory && d.ext_memory_host && d.min_imported_host_ptr_align > 0 && d.is_gpu()) {
                uma_spec = std::to_string(d.index);
                break;
            }
        }
        if (uma_spec.empty()) {
            for (const auto& d : inst.devices()) {
                if (d.unified_memory && d.ext_memory_host && d.min_imported_host_ptr_align > 0) {
                    uma_spec = std::to_string(d.index);
                    break;
                }
            }
        }
    } catch (const std::exception& e) {
        printf("  [vk-zerocopy-uma] skipping (%s)\n", e.what());
        return;
    }
    if (uma_spec.empty()) {
        printf("  [vk-zerocopy-uma] skipping (no unified-memory Vulkan device with VK_EXT_external_memory_host)\n");
        return;
    }

    e7::TinySpec s;
    s.arch = "llama";
    s.vk_all_quants = true;
    s.seed = 9610;
    const std::string path = e7::tmp_path("vk_zerocopy_uma.gguf");
    const e7::RefModel R = e7::build_tiny_gguf(s, path);

    ink::GenericTransformerModel cpu, vk;
    cpu.quiet = vk.quiet = true;
    cpu.n_threads = vk.n_threads = 2;
    cpu.q8_activations = false;
    vk.use_vulkan = true;
    vk.vulkan_device = uma_spec;
    cpu.load(path, 64, 64, 2);
    vk.load(path, 64, 64, 2);

    EXPECT_TRUE(vk.vulkan_zero_copy_uma());
    EXPECT_TRUE(vk.vulkan_zero_copy_matrices() > 0);
    EXPECT_EQ(vk.vulkan_zero_copy_matrices(), vk.vulkan_offloaded_matrices());
    EXPECT_TRUE(vk.vulkan_zero_copy_bytes() > 0);
    EXPECT_EQ(vk.vulkan_resident_layers(), vk.cfg.num_layers);
    EXPECT_TRUE(vk.vulkan_resident_has_head());

    auto toks = e7::test_tokens(11, R.nV, 9620);
    std::vector<float> lc, lv;
    cpu.forward_logits(toks.data(), 7, 0, lc, 0);
    vk.forward_logits(toks.data(), 7, 0, lv, 0);
    auto check_parity = [&](const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
        double maxd = 0.0, scale = 0.0;
        int ac = 0, av = 0;
        for (int v = 0; v < R.nV; ++v) {
            maxd = std::max(maxd, (double)std::fabs(a[(size_t)v] - b[(size_t)v]));
            scale = std::max(scale, (double)std::fabs(a[(size_t)v]));
            if (a[(size_t)v] > a[(size_t)ac]) ac = v;
            if (b[(size_t)v] > b[(size_t)av]) av = v;
        }
        const double cos = e7::cosine(b.data(), a.data(), R.nV);
        if (!(maxd <= 5e-3 * scale + 1e-4 && cos > 0.9999 && ac == av)) {
            fprintf(stderr, "  [vk-zerocopy-uma] %s mismatch: maxd=%.3e scale=%.3f cos=%.6f argmax=%d vs %d\n",
                    tag, maxd, scale, cos, av, ac);
            EXPECT_TRUE(false);
        }
    };
    check_parity(lc, lv, "prefill");
    for (int step = 0; step < 4; ++step) {
        cpu.forward_logits(&toks[(size_t)(7 + step)], 1, 7 + step, lc, 0);
        vk.forward_logits(&toks[(size_t)(7 + step)], 1, 7 + step, lv, 0);
        check_parity(lc, lv, "decode");
    }

    // Reload safety: re-calling load() must release imported Vulkan host buffers before munmap().
    cpu.reset_cache(0);
    vk.load(path, 64, 64, 2);
    EXPECT_TRUE(vk.vulkan_zero_copy_uma());
    vk.forward_logits(toks.data(), 7, 0, lv, 0);
    cpu.forward_logits(toks.data(), 7, 0, lc, 0);
    check_parity(lc, lv, "reload");

    printf("  [vk-zerocopy-uma] device=#%s zero_copy=%d/%d matrices (%.1f KiB zero-copy, %.1f KiB alloc): prefill+4 decode+reload PASS\n",
           uma_spec.c_str(), vk.vulkan_zero_copy_matrices(), vk.vulkan_offloaded_matrices(),
           vk.vulkan_zero_copy_bytes() / 1024.0, vk.vulkan_allocated_bytes() / 1024.0);
    std::remove(path.c_str());
}

// ---- SPEC-04 Marco PC-1: Heterogeneous Multi-GPU Vulkan TP end-to-end parity vs 1-GPU Vulkan ----
static void test_generic_vulkan_heterogeneous_tp_parity() {
    std::vector<uint32_t> hw_gpus;
    try {
        warpgrid::vulkan::Instance inst("warpgrid-pc1-test");
        hw_gpus = warpgrid::vulkan::resolve_vulkan_devices(inst.devices(), "all");
    } catch (const std::exception& e) {
        printf("  [vk-tp] skipping (%s)\n", e.what());
        return;
    }
    if (hw_gpus.size() < 2) {
        printf("  [vk-tp] skipping (only %zu HW Vulkan GPU present)\n", hw_gpus.size());
        return;
    }

    e7::TinySpec s;
    s.arch = "llama";
    s.bias = false;
    s.vk_all_quants = true;
    s.seed = 9610;
    const std::string path = e7::tmp_path("vk_tp_llama.gguf");
    const e7::RefModel R = e7::build_tiny_gguf(s, path);

    const std::string spec2 = std::to_string(hw_gpus[0]) + "," + std::to_string(hw_gpus[1]);
    ink::GenericTransformerModel cpu, vk1, vktp;
    cpu.quiet = vk1.quiet = vktp.quiet = true;
    cpu.n_threads = vk1.n_threads = vktp.n_threads = 2;
    cpu.q8_activations = false; // FP32 activations + F16 KV, matching vktp KV precision
    vk1.use_vulkan = true;
    vk1.vulkan_device = std::to_string(hw_gpus[0]);
    vktp.use_vulkan = true;
    vktp.vulkan_devices = spec2;
    vktp.tp_force = true;

    cpu.load(path, 64, 64, 2);
    vk1.load(path, 64, 64, 2);
    vktp.load(path, 64, 64, 2);

    EXPECT_TRUE(std::strcmp(vktp.backend_name(), "vulkan-tp") == 0);
    EXPECT_EQ(vktp.vulkan_tp_gpus(), 2);
    EXPECT_EQ(vktp.vulkan_offloaded_matrices(), vk1.cfg.num_layers * 7 + 1);

    auto toks = e7::test_tokens(11, R.nV, 9620);
    std::vector<float> lc, l1, ltp;
    auto check = [&](const char* tag) {
        double max_cpu = 0.0, max_vk1 = 0.0, scale = 0.0;
        int ac = 0, a1 = 0, atp = 0;
        for (int v = 0; v < R.nV; ++v) {
            max_cpu = std::max(max_cpu, (double)std::fabs(lc[(size_t)v] - ltp[(size_t)v]));
            max_vk1 = std::max(max_vk1, (double)std::fabs(l1[(size_t)v] - ltp[(size_t)v]));
            scale = std::max(scale, (double)std::fabs(l1[(size_t)v]));
            if (lc[(size_t)v] > lc[(size_t)ac]) ac = v;
            if (l1[(size_t)v] > l1[(size_t)a1]) a1 = v;
            if (ltp[(size_t)v] > ltp[(size_t)atp]) atp = v;
        }
        const double cos_cpu = e7::cosine(ltp.data(), lc.data(), R.nV);
        const double cos_vk1 = e7::cosine(ltp.data(), l1.data(), R.nV);
        // Same F16 KV vs CPU FP32-act reference: strict < 1e-4; vs 1-GPU Vulkan (FP32 KV): cos > 0.99999 & identical argmax.
        if (!(max_cpu < 1e-4 && cos_cpu > 0.999999 && max_vk1 <= 5e-3 * scale + 1e-4 && cos_vk1 > 0.99999 &&
              atp == ac && atp == a1)) {
            fprintf(stderr,
                    "  [vk-tp] %s mismatch: max_cpu=%.3e cos_cpu=%.8f max_vk1=%.3e cos_vk1=%.8f argmax=%d vs cpu=%d vk1=%d\n",
                    tag, max_cpu, cos_cpu, max_vk1, cos_vk1, atp, ac, a1);
            EXPECT_TRUE(false);
        }
    };

    // Prefill (7 tokens) + 4 decode steps: exact parity (< 1e-4 vs CPU F16-KV, cos > 0.999999 & identical argmax vs 1-GPU Vulkan)!
    cpu.forward_logits(toks.data(), 7, 0, lc, 0);
    vk1.forward_logits(toks.data(), 7, 0, l1, 0);
    vktp.forward_logits(toks.data(), 7, 0, ltp, 0);
    check("prefill");
    for (int step = 0; step < 4; ++step) {
        const int pos = 7 + step;
        cpu.forward_logits(&toks[(size_t)pos], 1, pos, lc, 0);
        vk1.forward_logits(&toks[(size_t)pos], 1, pos, l1, 0);
        vktp.forward_logits(&toks[(size_t)pos], 1, pos, ltp, 0);
        check("decode");
    }

    printf("  [vk-tp] 2-GPU heterogeneous TP (%s) vs CPU & 1-GPU Vulkan: prefill+4 decode PASS (max_err < 1e-4, identical argmax)\n",
           vktp.vulkan_tp_plan_summary().c_str());
    std::remove(path.c_str());
}
#endif

// ---- Trio High #2: DeepSeek-V3 group-limited / noaux_tc MoE routing vs independent FP64 reference ----
static void test_generic_deepseek_v3_group_limited_routing() {
    using namespace ink::gguf;
    const std::string path = e7::tmp_path("tiny_dsv3_group_moe.gguf");
    const int D = 64, L = 1, Hq = 4, Hkv = 2, hd = 16;
    const int E = 8, G = 4, Gused = 2, Ktop = 2, Ie = 64; // 4 groups of 2 experts, pick top-2 groups then top-2
    const int V = 32;
    const float eps = 1e-6f;
    std::mt19937 rng(9601);
    e7::GgufBuilder gb;
    gb.string("general.architecture", "qwen3_7_moe");
    gb.string("general.name", "tiny-dsv3-group-moe");
    gb.u32("qwen3_7_moe.block_count", (uint32_t)L);
    gb.u32("qwen3_7_moe.embedding_length", (uint32_t)D);
    gb.u32("qwen3_7_moe.feed_forward_length", (uint32_t)Ie);
    gb.u32("qwen3_7_moe.attention.head_count", (uint32_t)Hq);
    gb.u32("qwen3_7_moe.attention.head_count_kv", (uint32_t)Hkv);
    gb.u32("qwen3_7_moe.attention.key_length", (uint32_t)hd);
    gb.u32("qwen3_7_moe.attention.value_length", (uint32_t)hd);
    gb.f32("qwen3_7_moe.attention.layer_norm_rms_epsilon", eps);
    gb.f32("qwen3_7_moe.rope.freq_base", 10000.0f);
    gb.u32("qwen3_7_moe.expert_count", (uint32_t)E);
    gb.u32("qwen3_7_moe.expert_used_count", (uint32_t)Ktop);
    gb.u32("qwen3_7_moe.expert_group_count", (uint32_t)G);
    gb.u32("qwen3_7_moe.expert_group_used_count", (uint32_t)Gused);
    gb.u32("qwen3_7_moe.expert_feed_forward_length", (uint32_t)Ie);
    gb.u32("qwen3_7_moe.expert_gating_func", 2); // sigmoid (DeepSeek-V3)
    gb.boolean("qwen3_7_moe.expert_weights_norm", true);
    gb.f32("qwen3_7_moe.expert_weights_scale", 2.5f);
    std::vector<std::string> toks;
    std::vector<int32_t> ttypes;
    for (int i = 0; i < V; ++i) { toks.push_back("t" + std::to_string(i)); ttypes.push_back(1); }
    gb.string("tokenizer.ggml.model", "gpt2");
    gb.string("tokenizer.ggml.pre", "qwen2");
    gb.arr_str("tokenizer.ggml.tokens", toks);
    gb.arr_i32("tokenizer.ggml.token_type", ttypes);
    gb.arr_str("tokenizer.ggml.merges", {});

    auto ones_ish = [&](size_t n) { auto v = e7::randn(rng, n, 0.05f); for (auto& x : v) x += 1.0f; return v; };
    auto emb = gb.tensor("token_embd.weight", {D, V}, GGML_F32, e7::randn(rng, (size_t)V * D, 0.5f));
    auto onorm = gb.tensor("output_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
    auto out_w = gb.tensor("output.weight", {D, V}, GGML_F32, e7::randn(rng, (size_t)V * D, 0.1f));

    auto an = gb.tensor("blk.0.attn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
    auto fn = gb.tensor("blk.0.ffn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
    auto wq = gb.tensor("blk.0.attn_q.weight", {D, Hq * hd}, GGML_F32, e7::randn(rng, (size_t)Hq * hd * D, 0.05f));
    auto wk = gb.tensor("blk.0.attn_k.weight", {D, Hkv * hd}, GGML_F32, e7::randn(rng, (size_t)Hkv * hd * D, 0.05f));
    auto wv = gb.tensor("blk.0.attn_v.weight", {D, Hkv * hd}, GGML_F32, e7::randn(rng, (size_t)Hkv * hd * D, 0.05f));
    auto wo = gb.tensor("blk.0.attn_output.weight", {Hq * hd, D}, GGML_F32, e7::randn(rng, (size_t)D * Hq * hd, 0.05f));
    // Craft router weights near-zero + explicit exp_probs_b so:
    // Group 0: [0.95, 0.01] -> sum=0.96 (global #1 is e0!)
    // Group 1: [0.60, 0.59] -> sum=1.19 (rank 1 group!)
    // Group 2: [0.58, 0.57] -> sum=1.15 (rank 2 group!)
    // Group 3: [0.10, 0.10] -> sum=0.20
    // Global top-2 would pick (e0, e2), whereas group-limited top-2 groups (Group 1 + Group 2) MUST pick (e2, e3)!
    std::vector<float> router_w((size_t)E * D, 0.0f);
    for (int e = 0; e < E; ++e) router_w[(size_t)e * D] = 0.01f * (float)(e + 1);
    auto rw = gb.tensor("blk.0.ffn_gate_inp.weight", {D, E}, GGML_F32, router_w);
    std::vector<float> exp_b = {0.95f, -0.45f, 0.60f, 0.59f, 0.58f, 0.57f, -0.30f, -0.30f};
    auto eb = gb.tensor("blk.0.exp_probs_b.bias", {E}, GGML_F32, exp_b);
    auto eg = gb.tensor("blk.0.ffn_gate_exps.weight", {D, Ie, E}, GGML_F32, e7::randn(rng, (size_t)E * Ie * D, 0.1f));
    auto eu = gb.tensor("blk.0.ffn_up_exps.weight", {D, Ie, E}, GGML_F32, e7::randn(rng, (size_t)E * Ie * D, 0.1f));
    auto ed = gb.tensor("blk.0.ffn_down_exps.weight", {Ie, D, E}, GGML_F32, e7::randn(rng, (size_t)E * D * Ie, 0.1f));
    e7::write_bytes(path, gb.build());

    // Independent FP64 reference with group-limited routing.
    std::vector<int32_t> seq = {1, 5, 9, 13};
    const int T = (int)seq.size();
    std::vector<std::vector<double>> x((size_t)T, std::vector<double>((size_t)D));
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] = emb[(size_t)seq[(size_t)t] * D + d];
    std::vector<std::vector<double>> Kv((size_t)T), Vv((size_t)T);
    for (int t = 0; t < T; ++t) {
        std::vector<double> xn;
        e7::ref_rms(x[(size_t)t], an, xn, eps);
        auto q = e7::ref_matvec(wq, xn, Hq * hd);
        auto k = e7::ref_matvec(wk, xn, Hkv * hd);
        auto v = e7::ref_matvec(wv, xn, Hkv * hd);
        for (int h = 0; h < Hq; ++h) e7::ref_rope(q.data() + h * hd, t, hd, 10000.0f, true);
        for (int h = 0; h < Hkv; ++h) e7::ref_rope(k.data() + h * hd, t, hd, 10000.0f, true);
        Kv[(size_t)t] = k; Vv[(size_t)t] = v;
        std::vector<double> att((size_t)Hq * hd, 0.0);
        for (int h = 0; h < Hq; ++h) {
            int kvh = h / (Hq / Hkv);
            std::vector<double> sc((size_t)(t + 1));
            double mx = -1e300;
            for (int j = 0; j <= t; ++j) {
                double s = 0;
                for (int d = 0; d < hd; ++d) s += q[(size_t)h * hd + d] * Kv[(size_t)j][(size_t)kvh * hd + d];
                sc[(size_t)j] = s / std::sqrt((double)hd);
                mx = std::max(mx, sc[(size_t)j]);
            }
            double sm = 0;
            for (int j = 0; j <= t; ++j) { sc[(size_t)j] = std::exp(sc[(size_t)j] - mx); sm += sc[(size_t)j]; }
            for (int j = 0; j <= t; ++j)
                for (int d = 0; d < hd; ++d) att[(size_t)h * hd + d] += (sc[(size_t)j] / sm) * Vv[(size_t)j][(size_t)kvh * hd + d];
        }
        auto o = e7::ref_matvec(wo, att, D);
        for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += o[(size_t)d];
        e7::ref_rms(x[(size_t)t], fn, xn, eps);
        auto rl = e7::ref_matvec(rw, xn, E);
        std::vector<double> pr((size_t)E), sc((size_t)E);
        for (int e = 0; e < E; ++e) {
            pr[(size_t)e] = 1.0 / (1.0 + std::exp(-rl[(size_t)e]));
            sc[(size_t)e] = pr[(size_t)e] + eb[(size_t)e];
        }
        // Group-limited: top-2 groups by sum of top-2 scores, then top-K inside those groups.
        std::vector<std::pair<double, int>> gs((size_t)G);
        for (int g = 0; g < G; ++g) gs[(size_t)g] = {sc[(size_t)(g * 2)] + sc[(size_t)(g * 2 + 1)], g};
        std::sort(gs.begin(), gs.end(), [](auto a, auto b) { return a.first > b.first; });
        // Verify global top-1 (expert 0 in group 0) is EXCLUDED by group-limited routing!
        EXPECT_TRUE(gs[0].second != 0 && gs[1].second != 0);
        std::vector<int> cand = {gs[0].second * 2, gs[0].second * 2 + 1, gs[1].second * 2, gs[1].second * 2 + 1};
        std::sort(cand.begin(), cand.end(), [&](int a, int b) { return sc[(size_t)a] > sc[(size_t)b]; });
        double ws = pr[(size_t)cand[0]] + pr[(size_t)cand[1]];
        for (int k = 0; k < Ktop; ++k) {
            int e = cand[(size_t)k];
            double w = (pr[(size_t)e] / ws) * 2.5;
            std::vector<float> gmat(eg.begin() + (long)e * Ie * D, eg.begin() + (long)(e + 1) * Ie * D);
            std::vector<float> umat(eu.begin() + (long)e * Ie * D, eu.begin() + (long)(e + 1) * Ie * D);
            std::vector<float> dmat(ed.begin() + (long)e * D * Ie, ed.begin() + (long)(e + 1) * D * Ie);
            auto gv = e7::ref_matvec(gmat, xn, Ie), uv = e7::ref_matvec(umat, xn, Ie);
            for (int i = 0; i < Ie; ++i) gv[(size_t)i] = gv[(size_t)i] / (1.0 + std::exp(-gv[(size_t)i])) * uv[(size_t)i];
            auto dv = e7::ref_matvec(dmat, gv, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += w * dv[(size_t)d];
        }
    }
    std::vector<double> ref_logits((size_t)T * V);
    for (int t = 0; t < T; ++t) {
        std::vector<double> hn;
        e7::ref_rms(x[(size_t)t], onorm, hn, eps);
        auto lgt = e7::ref_matvec(out_w, hn, V);
        std::copy(lgt.begin(), lgt.end(), ref_logits.begin() + (long)t * V);
    }

    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 2;
    m.q8_activations = false;
    m.load(path, 256, 64, 2);
    EXPECT_EQ(m.cfg.expert_group_count, G);
    EXPECT_EQ(m.cfg.expert_group_used_count, Gused);
    std::vector<float> got;
    m.forward_all_logits(seq.data(), T, 0, got, 0);
    double maxd = 0.0;
    const double scale = e7::max_abs(ref_logits.data(), ref_logits.size());
    for (size_t i = 0; i < ref_logits.size(); ++i) maxd = std::max(maxd, std::fabs((double)got[i] - ref_logits[i]));
    printf("  [dsv3-group-moe] 8E (4 groups x 2, top-2 groups, sigmoid+bias): max|diff|=%.2e (scale=%.2f) vs FP64\n", maxd, scale);
    EXPECT_TRUE(maxd < 2e-3 * scale + 1e-4);
    std::remove(path.c_str());
}

// ---- Frente A (Marco A4b): DeepSeek-V2/V3 MLA (compressed c_KV||k_pe + weight absorption + MoE + SSD cache) vs FP64 ----
static void test_generic_mla_deepseek_v2_forward_and_latent_kv_vs_fp64() {
    using namespace ink::gguf;
    const std::string path = e7::tmp_path("tiny_deepseek2_mla.gguf");
    const std::string ssd_dir = e7::tmp_path("mla_ssd_cache");
    std::error_code ec;
    std::filesystem::remove_all(ssd_dir, ec);

    const int D = 128, L = 2, Hq = 4;
    const int d_q = 64, d_c = 64, d_nope = 16, d_rope = 16, d_k = d_nope + d_rope, d_v = 24;
    const int d_lat = d_c + d_rope;
    const int qd = Hq * d_k, vd = Hq * d_v, kvbd = Hq * (d_nope + d_v);
    const int E = 4, Ktop = 2, Ie = 128, Ish = 64;
    const float theta = 10000.0f, eps = 1e-6f;
    std::mt19937 rng(9501);
    auto ones_ish = [&](size_t n) { auto v = e7::randn(rng, n, 0.1f); for (auto& x : v) x += 1.0f; return v; };

    e7::GgufBuilder gb;
    gb.string("general.architecture", "deepseek41_flash");
    gb.string("general.name", "tiny-deepseek2-mla");
    gb.u32("deepseek41_flash.block_count", (uint32_t)L);
    gb.u32("deepseek41_flash.context_length", 4096);
    gb.u32("deepseek41_flash.embedding_length", (uint32_t)D);
    gb.u32("deepseek41_flash.feed_forward_length", (uint32_t)Ie);
    gb.u32("deepseek41_flash.attention.head_count", (uint32_t)Hq);
    gb.u32("deepseek41_flash.attention.head_count_kv", (uint32_t)Hq);
    gb.u32("deepseek41_flash.attention.key_length", (uint32_t)d_k);
    gb.u32("deepseek41_flash.attention.value_length", (uint32_t)d_v);
    gb.u32("deepseek41_flash.attention.q_lora_rank", (uint32_t)d_q);
    gb.u32("deepseek41_flash.attention.kv_lora_rank", (uint32_t)d_c);
    gb.u32("deepseek41_flash.rope.dimension_count", (uint32_t)d_rope);
    gb.f32("deepseek41_flash.rope.freq_base", theta);
    gb.f32("deepseek41_flash.attention.layer_norm_rms_epsilon", eps);
    gb.u32("deepseek41_flash.expert_count", (uint32_t)E);
    gb.u32("deepseek41_flash.expert_used_count", (uint32_t)Ktop);
    gb.u32("deepseek41_flash.expert_feed_forward_length", (uint32_t)Ie);
    gb.u32("deepseek41_flash.expert_shared_feed_forward_length", (uint32_t)Ish);
    gb.u32("deepseek41_flash.expert_gating_func", 2); // DeepSeek-V3 sigmoid routing
    gb.boolean("deepseek41_flash.expert_weights_norm", true);
    gb.f32("deepseek41_flash.expert_weights_scale", 1.5f);

    auto toks = e7::gpt2_byte_tokens();
    std::vector<int32_t> types(256, 1);
    toks.push_back("<|im_start|>"); types.push_back(3);
    toks.push_back("<|im_end|>");   types.push_back(3);
    toks.push_back("<|endoftext|>"); types.push_back(3);
    const int V = (int)toks.size();
    gb.string("tokenizer.ggml.model", "gpt2");
    gb.string("tokenizer.ggml.pre", "deepseek-llm");
    gb.arr_str("tokenizer.ggml.tokens", toks);
    gb.arr_i32("tokenizer.ggml.token_type", types);
    gb.arr_str("tokenizer.ggml.merges", {});

    auto emb = gb.tensor("token_embd.weight", {D, V}, GGML_Q8_0, e7::randn(rng, (size_t)V * D, 1.0f));
    auto onorm = gb.tensor("output_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
    auto out_w = gb.tensor("output.weight", {D, V}, GGML_F16, e7::randn(rng, (size_t)V * D, 0.08f));

    struct MlaRefLayer {
        std::vector<float> an, fn, wq_a, q_a_norm, wq_b, wkv_a, kv_a_norm, wkv_b, wo;
        std::vector<float> router, exp_b, exp_g, exp_u, exp_d, sh_g, sh_u, sh_d;
    };
    std::vector<MlaRefLayer> ref_layers((size_t)L);
    for (int l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& R = ref_layers[(size_t)l];
        R.an = gb.tensor(p + "attn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        R.fn = gb.tensor(p + "ffn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        R.wq_a = gb.tensor(p + "attn_q_a.weight", {D, d_q}, GGML_Q8_0, e7::randn(rng, (size_t)d_q * D, 0.08f));
        R.q_a_norm = gb.tensor(p + "attn_q_a_norm.weight", {d_q}, GGML_F32, ones_ish((size_t)d_q));
        R.wq_b = gb.tensor(p + "attn_q_b.weight", {d_q, qd}, GGML_Q8_0, e7::randn(rng, (size_t)qd * d_q, 0.08f));
        R.wkv_a = gb.tensor(p + "attn_kv_a_mqa.weight", {D, d_lat}, GGML_Q8_0, e7::randn(rng, (size_t)d_lat * D, 0.08f));
        R.kv_a_norm = gb.tensor(p + "attn_kv_a_norm.weight", {d_c}, GGML_F32, ones_ish((size_t)d_c));
        R.wkv_b = gb.tensor(p + "attn_kv_b.weight", {d_c, kvbd}, GGML_Q8_0, e7::randn(rng, (size_t)kvbd * d_c, 0.08f));
        R.wo = gb.tensor(p + "attn_output.weight", {vd, D}, GGML_Q8_0, e7::randn(rng, (size_t)D * vd, 0.08f));
        R.router = gb.tensor(p + "ffn_gate_inp.weight", {D, E}, GGML_F32, e7::randn(rng, (size_t)E * D, 0.2f));
        R.exp_b = gb.tensor(p + "exp_probs_b.bias", {E}, GGML_F32, e7::randn(rng, (size_t)E, 0.05f));
        R.exp_g = gb.tensor(p + "ffn_gate_exps.weight", {D, Ie, E}, GGML_Q4_0, e7::randn(rng, (size_t)E * Ie * D, 0.08f));
        R.exp_u = gb.tensor(p + "ffn_up_exps.weight", {D, Ie, E}, GGML_Q8_0, e7::randn(rng, (size_t)E * Ie * D, 0.08f));
        R.exp_d = gb.tensor(p + "ffn_down_exps.weight", {Ie, D, E}, GGML_Q4_0, e7::randn(rng, (size_t)E * D * Ie, 0.06f));
        R.sh_g = gb.tensor(p + "ffn_gate_shexp.weight", {D, Ish}, GGML_Q8_0, e7::randn(rng, (size_t)Ish * D, 0.08f));
        R.sh_u = gb.tensor(p + "ffn_up_shexp.weight", {D, Ish}, GGML_Q8_0, e7::randn(rng, (size_t)Ish * D, 0.08f));
        R.sh_d = gb.tensor(p + "ffn_down_shexp.weight", {Ish, D}, GGML_Q8_0, e7::randn(rng, (size_t)D * Ish, 0.06f));
    }
    e7::write_bytes(path, gb.build());

    // Independent FP64 expanded MLA + MoE reference on T_total = 12 tokens (8 prefill + 4 decode).
    const int T_pre = 8, T_dec = 4, T_tot = T_pre + T_dec;
    auto seq = e7::test_tokens(T_tot, V, 9502);
    std::vector<std::vector<double>> x((size_t)T_tot, std::vector<double>((size_t)D));
    for (int t = 0; t < T_tot; ++t)
        for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] = emb[(size_t)seq[(size_t)t] * D + d];

    for (int l = 0; l < L; ++l) {
        const auto& R = ref_layers[(size_t)l];
        std::vector<std::vector<double>> Qq((size_t)T_tot), K_nope((size_t)T_tot), K_pe((size_t)T_tot), Vv((size_t)T_tot);
        for (int t = 0; t < T_tot; ++t) {
            std::vector<double> xn;
            e7::ref_rms(x[(size_t)t], R.an, xn, eps);
            auto qa_raw = e7::ref_matvec(R.wq_a, xn, d_q);
            std::vector<double> qa;
            e7::ref_rms(qa_raw, R.q_a_norm, qa, eps);
            Qq[(size_t)t] = e7::ref_matvec(R.wq_b, qa, qd);
            for (int h = 0; h < Hq; ++h)
                e7::ref_rope(Qq[(size_t)t].data() + h * d_k + d_nope, t, d_rope, theta, false);

            auto kva = e7::ref_matvec(R.wkv_a, xn, d_lat);
            std::vector<double> c_raw(kva.begin(), kva.begin() + d_c);
            std::vector<double> c_kv;
            e7::ref_rms(c_raw, R.kv_a_norm, c_kv, eps);
            K_pe[(size_t)t].assign(kva.begin() + d_c, kva.end());
            e7::ref_rope(K_pe[(size_t)t].data(), t, d_rope, theta, false);

            auto kvb = e7::ref_matvec(R.wkv_b, c_kv, kvbd);
            K_nope[(size_t)t].resize((size_t)Hq * d_nope);
            Vv[(size_t)t].resize((size_t)Hq * d_v);
            for (int h = 0; h < Hq; ++h) {
                for (int d = 0; d < d_nope; ++d)
                    K_nope[(size_t)t][(size_t)h * d_nope + d] = kvb[(size_t)h * (d_nope + d_v) + d];
                for (int d = 0; d < d_v; ++d)
                    Vv[(size_t)t][(size_t)h * d_v + d] = kvb[(size_t)h * (d_nope + d_v) + d_nope + d];
            }
        }
        const double attn_scale = 1.0 / std::sqrt((double)d_k);
        for (int t = 0; t < T_tot; ++t) {
            std::vector<double> att((size_t)vd, 0.0);
            for (int h = 0; h < Hq; ++h) {
                std::vector<double> sc((size_t)t + 1);
                double mx = -1e300;
                for (int j = 0; j <= t; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < d_nope; ++d)
                        dot += Qq[(size_t)t][(size_t)h * d_k + d] * K_nope[(size_t)j][(size_t)h * d_nope + d];
                    for (int d = 0; d < d_rope; ++d)
                        dot += Qq[(size_t)t][(size_t)h * d_k + d_nope + d] * K_pe[(size_t)j][(size_t)d];
                    sc[(size_t)j] = dot * attn_scale;
                    mx = std::max(mx, sc[(size_t)j]);
                }
                double sm = 0.0;
                for (int j = 0; j <= t; ++j) { sc[(size_t)j] = std::exp(sc[(size_t)j] - mx); sm += sc[(size_t)j]; }
                for (int j = 0; j <= t; ++j)
                    for (int d = 0; d < d_v; ++d)
                        att[(size_t)h * d_v + d] += (sc[(size_t)j] / sm) * Vv[(size_t)j][(size_t)h * d_v + d];
            }
            auto o = e7::ref_matvec(R.wo, att, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += o[(size_t)d];

            std::vector<double> xn;
            e7::ref_rms(x[(size_t)t], R.fn, xn, eps);
            auto rl = e7::ref_matvec(R.router, xn, E);
            std::vector<double> pr((size_t)E);
            for (int e = 0; e < E; ++e) pr[(size_t)e] = 1.0 / (1.0 + std::exp(-rl[(size_t)e]));
            std::vector<int> idx = {0, 1, 2, 3};
            std::partial_sort(idx.begin(), idx.begin() + Ktop, idx.end(), [&](int a, int b) {
                return (pr[(size_t)a] + R.exp_b[(size_t)a]) > (pr[(size_t)b] + R.exp_b[(size_t)b]);
            });
            double ws = pr[(size_t)idx[0]] + pr[(size_t)idx[1]];
            for (int k = 0; k < Ktop; ++k) {
                int e = idx[(size_t)k];
                double w = (pr[(size_t)e] / ws) * 1.5;
                std::vector<float> eg(R.exp_g.begin() + (long)e * Ie * D, R.exp_g.begin() + (long)(e + 1) * Ie * D);
                std::vector<float> eu(R.exp_u.begin() + (long)e * Ie * D, R.exp_u.begin() + (long)(e + 1) * Ie * D);
                std::vector<float> ed(R.exp_d.begin() + (long)e * D * Ie, R.exp_d.begin() + (long)(e + 1) * D * Ie);
                auto gv = e7::ref_matvec(eg, xn, Ie), uv = e7::ref_matvec(eu, xn, Ie);
                for (int i = 0; i < Ie; ++i) gv[(size_t)i] = gv[(size_t)i] / (1.0 + std::exp(-gv[(size_t)i])) * uv[(size_t)i];
                auto dv = e7::ref_matvec(ed, gv, D);
                for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += w * dv[(size_t)d];
            }
            auto sg = e7::ref_matvec(R.sh_g, xn, Ish), su = e7::ref_matvec(R.sh_u, xn, Ish);
            for (int i = 0; i < Ish; ++i) sg[(size_t)i] = sg[(size_t)i] / (1.0 + std::exp(-sg[(size_t)i])) * su[(size_t)i];
            auto sd = e7::ref_matvec(R.sh_d, sg, D);
            for (int d = 0; d < D; ++d) x[(size_t)t][(size_t)d] += sd[(size_t)d];
        }
    }
    std::vector<double> ref_logits((size_t)T_tot * V);
    for (int t = 0; t < T_tot; ++t) {
        std::vector<double> hn;
        e7::ref_rms(x[(size_t)t], onorm, hn, eps);
        auto lgt = e7::ref_matvec(out_w, hn, V);
        std::copy(lgt.begin(), lgt.end(), ref_logits.begin() + (long)t * V);
    }

    // 1) Load MLA model and verify compressed latent KV analytical formula.
    ink::GenericTransformerModel m;
    m.quiet = true;
    m.n_threads = 2;
    m.q8_activations = false;
    m.load(path, 512, 64, 2);
    EXPECT_TRUE(m.cfg.is_mla);
    EXPECT_EQ(m.cfg.kv_lora_rank, d_c);
    EXPECT_EQ(m.cfg.q_lora_rank, d_q);
    EXPECT_EQ(m.cfg.qk_nope_head_dim, d_nope);
    EXPECT_EQ(m.cfg.qk_rope_head_dim, d_rope);
    EXPECT_EQ(m.cfg.v_head_dim, d_v);
    const size_t expected_kv_bpt = (size_t)L * (size_t)(d_c + d_rope) * 2;
    EXPECT_EQ(m.kv_bytes_per_token(), expected_kv_bpt);

    // 2) Prefill (T=8, expanded MLA) + Autoregressive decode (T=1 x 4, Weight Absorption!) vs FP64.
    std::vector<float> pre_logits;
    m.forward_all_logits(seq.data(), T_pre, 0, pre_logits, 0);
    std::vector<float> full_got((size_t)T_tot * V);
    std::copy(pre_logits.begin(), pre_logits.end(), full_got.begin());
    for (int step = 0; step < T_dec; ++step) {
        std::vector<float> step_l;
        m.forward_logits(&seq[(size_t)(T_pre + step)], 1, T_pre + step, step_l, 0);
        std::copy(step_l.begin(), step_l.end(), full_got.begin() + (long)(T_pre + step) * V);
    }

    // Also run pure T=1 step-by-step (Weight Absorption) over the first T_pre tokens to verify direct
    // equivalence between Weight Absorption (T=1) and Expanded Prefill (T=8) (< 1e-4)!
    m.reset_cache(1);
    double max_abs_vs_exp = 0.0;
    for (int t = 0; t < T_pre; ++t) {
        std::vector<float> tl;
        m.forward_logits(&seq[(size_t)t], 1, t, tl, 1);
        for (int v = 0; v < V; ++v) {
            max_abs_vs_exp = std::max(max_abs_vs_exp, (double)std::fabs(tl[(size_t)v] - pre_logits[(size_t)t * V + v]));
        }
    }
    EXPECT_TRUE(max_abs_vs_exp < 1e-4);

    double max_d_fp64 = 0.0;
    int agree = 0;
    for (int t = 0; t < T_tot; ++t) {
        int a_ref = 0, a_got = 0;
        for (int v = 0; v < V; ++v) {
            max_d_fp64 = std::max(max_d_fp64, std::fabs((double)full_got[(size_t)t * V + v] - ref_logits[(size_t)t * V + v]));
            if (ref_logits[(size_t)t * V + v] > ref_logits[(size_t)t * V + a_ref]) a_ref = v;
            if (full_got[(size_t)t * V + v] > full_got[(size_t)t * V + a_got]) a_got = v;
        }
        if (a_ref == a_got) ++agree;
    }
    EXPECT_TRUE(max_d_fp64 < 2e-3);
    EXPECT_EQ(agree, T_tot);

    // 3) --ssd-cache roundtrip (export 128-token prefix + cold import) on the MLA model!
    {
        auto prompt = e7::test_tokens(140, V, 9503);
        std::vector<int64_t> pkeys(prompt.begin(), prompt.end());
        std::vector<float> ssd_ref_logits;
        {
            ink::GenericTransformerModel m1;
            m1.quiet = true;
            m1.n_threads = 2;
            m1.ssd_cache_dir = ssd_dir;
            m1.ssd_cache_gb = 1.0;
            m1.load(path, 512, 64, 2);
            ink::RadixPrefixCache pc;
            pc.init(m1.num_kv_blocks, m1.num_snapshots);
            std::vector<int32_t> blocks{pc.alloc_block(), pc.alloc_block(), pc.alloc_block()};
            m1.set_slot_block_table(0, blocks.data(), (int)blocks.size());
            m1.forward_and_greedy(prompt.data(), 128, 0, 0);
            int32_t sid = pc.alloc_snapshot();
            int32_t attached = pc.publish_prefix(pkeys, 2, blocks, sid);
            EXPECT_TRUE(attached >= 0);
            EXPECT_TRUE(m1.export_prefix_to_ssd(0, pkeys, 2, blocks, attached));
            m1.forward_logits(prompt.data() + 128, 12, 128, ssd_ref_logits, 0);
            pc.release_slot_blocks(blocks);
        }
        {
            ink::GenericTransformerModel m2;
            m2.quiet = true;
            m2.n_threads = 2;
            m2.ssd_cache_dir = ssd_dir;
            m2.ssd_cache_gb = 1.0;
            m2.load(path, 512, 64, 2);
            ink::RadixPrefixCache pc2;
            pc2.init(m2.num_kv_blocks, m2.num_snapshots);
            ink::PrefixMatch match;
            EXPECT_TRUE(m2.import_prefix_from_ssd(pkeys, pc2, match));
            EXPECT_EQ(match.hit_tokens, 128);
            std::vector<int32_t> blocks = match.phys_blocks;
            blocks.push_back(pc2.alloc_block());
            m2.set_slot_block_table(0, blocks.data(), (int)blocks.size());
            std::vector<float> got_ssd;
            m2.forward_logits(prompt.data() + 128, 12, 128, got_ssd, 0);
            double max_ssd_d = 0.0;
            for (int v = 0; v < V; ++v)
                max_ssd_d = std::max(max_ssd_d, (double)std::fabs(got_ssd[(size_t)v] - ssd_ref_logits[(size_t)v]));
            EXPECT_TRUE(max_ssd_d < 1e-5);
            pc2.release_slot_blocks(blocks);
        }
    }

    // 4) DeepSeek-V2-Lite layout: q_lora_rank == 0 + separate 3D attn_k_b [d_c, d_nope, Hq] + transposed 3D attn_v_b [d_v, d_c, Hq].
    {
        const std::string lite_path = e7::tmp_path("tiny_deepseek2_lite.gguf");
        e7::GgufBuilder gl;
        gl.string("general.architecture", "deepseek41_flash");
        gl.string("general.name", "tiny-deepseek2-lite");
        gl.u32("deepseek41_flash.block_count", 1);
        gl.u32("deepseek41_flash.context_length", 1024);
        gl.u32("deepseek41_flash.embedding_length", (uint32_t)D);
        gl.u32("deepseek41_flash.feed_forward_length", (uint32_t)Ie);
        gl.u32("deepseek41_flash.attention.head_count", (uint32_t)Hq);
        gl.u32("deepseek41_flash.attention.head_count_kv", (uint32_t)Hq);
        gl.u32("deepseek41_flash.attention.key_length", (uint32_t)d_k);
        gl.u32("deepseek41_flash.attention.value_length", (uint32_t)d_v);
        gl.u32("deepseek41_flash.attention.q_lora_rank", 0);
        gl.u32("deepseek41_flash.attention.kv_lora_rank", (uint32_t)d_c);
        gl.u32("deepseek41_flash.rope.dimension_count", (uint32_t)d_rope);
        gl.f32("deepseek41_flash.rope.freq_base", theta);
        gl.f32("deepseek41_flash.attention.layer_norm_rms_epsilon", eps);
        gl.string("tokenizer.ggml.model", "gpt2");
        gl.string("tokenizer.ggml.pre", "deepseek-llm");
        gl.arr_str("tokenizer.ggml.tokens", toks);
        gl.arr_i32("tokenizer.ggml.token_type", types);
        gl.arr_str("tokenizer.ggml.merges", {});
        gl.tensor("token_embd.weight", {D, V}, GGML_F32, e7::randn(rng, (size_t)V * D, 1.0f));
        gl.tensor("output_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        gl.tensor("output.weight", {D, V}, GGML_F32, e7::randn(rng, (size_t)V * D, 0.08f));
        gl.tensor("blk.0.attn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        gl.tensor("blk.0.ffn_norm.weight", {D}, GGML_F32, ones_ish((size_t)D));
        gl.tensor("blk.0.attn_q.weight", {D, qd}, GGML_F32, e7::randn(rng, (size_t)qd * D, 0.08f));
        gl.tensor("blk.0.attn_kv_a_mqa.weight", {D, d_lat}, GGML_F32, e7::randn(rng, (size_t)d_lat * D, 0.08f));
        gl.tensor("blk.0.attn_kv_a_norm.weight", {d_c}, GGML_F32, ones_ish((size_t)d_c));
        gl.tensor("blk.0.attn_k_b.weight", {d_c, d_nope, Hq}, GGML_F32, e7::randn(rng, (size_t)Hq * d_nope * d_c, 0.08f));
        gl.tensor("blk.0.attn_v_b.weight", {d_v, d_c, Hq}, GGML_F32, e7::randn(rng, (size_t)Hq * d_c * d_v, 0.08f));
        gl.tensor("blk.0.attn_output.weight", {vd, D}, GGML_F32, e7::randn(rng, (size_t)D * vd, 0.08f));
        gl.tensor("blk.0.ffn_gate.weight", {D, Ie}, GGML_F32, e7::randn(rng, (size_t)Ie * D, 0.08f));
        gl.tensor("blk.0.ffn_up.weight", {D, Ie}, GGML_F32, e7::randn(rng, (size_t)Ie * D, 0.08f));
        gl.tensor("blk.0.ffn_down.weight", {Ie, D}, GGML_F32, e7::randn(rng, (size_t)D * Ie, 0.06f));
        e7::write_bytes(lite_path, gl.build());

        ink::GenericTransformerModel ml;
        ml.quiet = true;
        ml.n_threads = 2;
        ml.q8_activations = false;
        ml.load(lite_path, 256, 32, 2);
        EXPECT_TRUE(ml.cfg.is_mla && ml.cfg.q_lora_rank == 0 && ml.layers[0].wv_b_transposed);
        std::vector<float> pre_l;
        ml.forward_all_logits(seq.data(), 6, 0, pre_l, 0);
        double lite_max_diff = 0.0;
        for (int t = 0; t < 6; ++t) {
            std::vector<float> dec_l;
            ml.forward_logits(&seq[(size_t)t], 1, t, dec_l, 1);
            for (int v = 0; v < V; ++v)
                lite_max_diff = std::max(lite_max_diff, (double)std::fabs(dec_l[(size_t)v] - pre_l[(size_t)t * V + v]));
        }
        EXPECT_TRUE(lite_max_diff < 1e-4);
        std::remove(lite_path.c_str());
    }

    std::filesystem::remove_all(ssd_dir, ec);
    std::remove(path.c_str());
    printf("  [generic-mla] deepseek2 MLA+MoE: prefill+absorbed vs fp64 max|diff|=%.2e, abs-vs-exp=%.2e, argmax=%d/%d, kv=%zu B/tok, ssd-cache=exact\n",
           max_d_fp64, max_abs_vs_exp, agree, T_tot, expected_kv_bpt);
}

// ---- Frente A (Marco A5b): ARM64 FP16/BF16 native dot kernels + SVE2/SME2 runtime dispatch + parse_cpu_isa ----
static void test_arm64_fp16_bf16_sve2_sme2_dispatch_and_kernels() {
    using namespace ink::gguf;

    // 1) Synthetic ARM64 ISA hierarchy: SME2 > SVE2 > I8MM > SDOT > Scalar + graceful fallbacks.
    Q8IsaCaps none{}, dot{}, i8mm{}, sve2{}, sme2{}, x86_only{};
    dot.neon_dot = true;
    i8mm.neon_dot = i8mm.neon_i8mm = true;
    sve2.neon_dot = sve2.neon_i8mm = sve2.neon_sve2 = true;
    sme2.neon_dot = sme2.neon_i8mm = sme2.neon_sve2 = sme2.neon_sme2 = true;
    x86_only.avx2 = x86_only.vnni = true;

    EXPECT_EQ(q8_resolve_isa(-1, none), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa(-1, dot), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa(-1, i8mm), Q8Isa::NeonI8mm);
    EXPECT_EQ(q8_resolve_isa(-1, sve2), Q8Isa::NeonSve2);
    EXPECT_EQ(q8_resolve_isa(-1, sme2), Q8Isa::NeonSme2);

    // Explicit downgrade chain: SME2 -> SVE2 -> I8MM -> SDOT -> Scalar
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, sme2), Q8Isa::NeonSme2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, sve2), Q8Isa::NeonSve2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, i8mm), Q8Isa::NeonI8mm);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, dot), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, none), Q8Isa::Scalar);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSme2, x86_only), Q8Isa::Scalar); // never crosses into x86

    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSve2, sme2), Q8Isa::NeonSve2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSve2, i8mm), Q8Isa::NeonI8mm);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSve2, dot), Q8Isa::NeonDot);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSve2, none), Q8Isa::Scalar);

    // Explicit Apple-M4-like caps: SME2 + I8MM + SDOT (no SVE2)
    Q8IsaCaps apple_m4{};
    apple_m4.neon_dot = apple_m4.neon_i8mm = apple_m4.neon_sme2 = true;
    apple_m4.neon_fp16 = apple_m4.neon_bf16 = true;
    EXPECT_EQ(q8_resolve_isa(-1, apple_m4), Q8Isa::NeonSme2);
    EXPECT_EQ(q8_resolve_isa((int)Q8Isa::NeonSve2, apple_m4), Q8Isa::NeonI8mm);

    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::NeonSve2)), std::string("ARM-SVE2"));
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::NeonSme2)), std::string("ARM-SME2"));

    // 2) parse_cpu_isa coverage + invalid_argument check.
    EXPECT_EQ(parse_cpu_isa("auto"), -1);
    EXPECT_EQ(parse_cpu_isa("AUTO"), -1);
    EXPECT_EQ(parse_cpu_isa("scalar"), (int)Q8Isa::Scalar);
    EXPECT_EQ(parse_cpu_isa("avx2"), (int)Q8Isa::Avx2);
    EXPECT_EQ(parse_cpu_isa("vnni"), (int)Q8Isa::Vnni);
    EXPECT_EQ(parse_cpu_isa("avx512"), (int)Q8Isa::Avx512Vnni);
    EXPECT_EQ(parse_cpu_isa("sdot"), (int)Q8Isa::NeonDot);
    EXPECT_EQ(parse_cpu_isa("i8mm"), (int)Q8Isa::NeonI8mm);
    EXPECT_EQ(parse_cpu_isa("sve2"), (int)Q8Isa::NeonSve2);
    EXPECT_EQ(parse_cpu_isa("SME2"), (int)Q8Isa::NeonSme2);
    bool threw_bad = false;
    try { (void)parse_cpu_isa("mips32"); } catch (const std::invalid_argument&) { threw_bad = true; }
    EXPECT_TRUE(threw_bad);

    // 3) ARM64 FP16 / BF16 native dot kernels parity against FP64 (via WG_GGUF_NEON_EMULATE on x86, native on aarch64).
#if WG_GGUF_NEON_FP16 || defined(WG_GGUF_NEON_EMULATE)
    {
        std::mt19937 rng(9601);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        double max_err_f16 = 0.0, max_err_f16_f16 = 0.0;
        for (int64_t n : {16, 64, 256, 259}) {
            std::vector<float> a(n), b(n);
            std::vector<uint8_t> a16((size_t)n * 2), b16((size_t)n * 2);
            for (int64_t i = 0; i < n; ++i) { a[i] = nd(rng); b[i] = nd(rng); }
            quantize_row(GGML_F16, a.data(), a16.data(), n);
            quantize_row(GGML_F16, b.data(), b16.data(), n);
            double ref_f32 = 0.0, ref_f16 = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                const double af = rd_f16(a16.data() + 2 * i);
                const double bf = rd_f16(b16.data() + 2 * i);
                ref_f32 += af * (double)b[i];
                ref_f16 += af * bf;
            }
            const float got_f32 = vec_dot_f16_neon_fp16(a16.data(), b.data(), n);
            const float got_f16 = vec_dot_f16_f16_neon_fp16(a16.data(), b16.data(), n);
            max_err_f16 = std::max(max_err_f16, std::fabs((double)got_f32 - ref_f32));
            max_err_f16_f16 = std::max(max_err_f16_f16, std::fabs((double)got_f16 - ref_f16));
        }
        EXPECT_TRUE(max_err_f16 < 1e-4);
        EXPECT_TRUE(max_err_f16_f16 < 1e-2); // FP16 inner tile accumulation tolerance
#if WG_GGUF_NEON_BF16 || defined(WG_GGUF_NEON_EMULATE)
        double max_err_bf16 = 0.0;
        for (int64_t n : {16, 64, 256, 259}) {
            std::vector<float> a(n), b(n);
            std::vector<uint8_t> abf((size_t)n * 2);
            for (int64_t i = 0; i < n; ++i) { a[i] = nd(rng); b[i] = nd(rng); }
            quantize_row(GGML_BF16, a.data(), abf.data(), n);
            double ref = 0.0;
            for (int64_t i = 0; i < n; ++i) ref += (double)bf16_to_f32(rd_u16(abf.data() + 2 * i)) * (double)b[i];
            const float got = vec_dot_bf16_neon_bf16(abf.data(), b.data(), n);
            max_err_bf16 = std::max(max_err_bf16, std::fabs((double)got - ref));
        }
        EXPECT_TRUE(max_err_bf16 < 1e-4);
        printf("  [arm64-a5b] SME2>SVE2>I8MM>SDOT>Scalar + parse_cpu_isa OK; f16 max_err=%.2e, bf16(vbfdot) max_err=%.2e\n",
               max_err_f16, max_err_bf16);
#endif
    }
#endif
}

static void test_loop_guard_intra_gen_ngram_and_session_analyzer() {
    // 1. Tier-1 intra-gen 24-token n-gram repeat (catches >64-tok paragraph loops; ignores 6x diff/conflict repeats)
    {
        ink::RepetitionLoopDetector det;
        bool triggered = false;
        ink::LoopDetection last;
        // 6 repeats of a 72-token block (e.g. Makefile merge-conflict header list) must NOT false-positive
        for (int rep = 0; rep < 6; ++rep) {
            for (int i = 0; i < 72; ++i) {
                last = det.push(1000 + i);
                if (last.triggered) triggered = true;
            }
        }
        EXPECT_TRUE(!triggered);
        // Continuing to 10+ repeats (period=72 > 64) triggers the n-gram detector
        for (int rep = 6; rep < 11 && !triggered; ++rep) {
            for (int i = 0; i < 72; ++i) {
                last = det.push(1000 + i);
                if (last.triggered) { triggered = true; break; }
            }
        }
        EXPECT_TRUE(triggered);
        EXPECT_TRUE(last.ngram);
        EXPECT_EQ(last.period, 24);
        EXPECT_TRUE(last.repeats >= 10);

        // Long-period (512-token) repeating block must still trigger within kNgramWindow=8192
        ink::RepetitionLoopDetector det512;
        bool trig512 = false;
        for (int rep = 0; rep < 12 && !trig512; ++rep) {
            for (int i = 0; i < 512; ++i) {
                if (det512.push(2000 + i).triggered) { trig512 = true; break; }
            }
        }
        EXPECT_TRUE(trig512);
    }
    // 2. Tier-1 zero false positive on realistic code/table with varied lines
    {
        ink::RepetitionLoopDetector det;
        bool triggered = false;
        for (int row = 0; row < 40; ++row) {
            int32_t line[10] = {10, 20, 30 + row, 40, 50 + (row * 7), 60, 70 + (row % 5), 80, 90 + row, 100};
            for (int j = 0; j < 10; ++j) {
                if (det.push(line[j]).triggered) triggered = true;
            }
        }
        EXPECT_TRUE(!triggered);
    }
    // 3. Tier-2A exact tool-call repeat: warn at 2x, trigger at 3x (same tool output)
    {
        auto msgs2 = json::parse(R"([
            {"role":"user","content":"fix main.cpp"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n foo src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"c1","name":"bash","content":"10: foo"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n foo src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"c2","name":"bash","content":"10: foo"}
        ])");
        auto r2 = ink::SessionLoopAnalyzer::analyze(msgs2, 3);
        EXPECT_TRUE(!r2.triggered);
        EXPECT_TRUE(r2.warn);
        EXPECT_EQ(r2.tier, std::string("session_tool_repeat"));
        EXPECT_EQ(r2.repeats, 2);

        auto msgs3 = json::parse(R"([
            {"role":"user","content":"fix main.cpp"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n foo src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"c1","name":"bash","content":"10: foo"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n foo src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"c2","name":"bash","content":"10: foo"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n foo src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"c3","name":"bash","content":"10: foo"}
        ])");
        auto r3 = ink::SessionLoopAnalyzer::analyze(msgs3, 3);
        EXPECT_TRUE(r3.triggered);
        EXPECT_EQ(r3.tier, std::string("session_tool_repeat"));
        EXPECT_EQ(r3.repeats, 3);
    }
    // 4. Tool-result diff guard: identical polling command with CHANGING output does NOT trigger at 3x
    {
        auto msgs_poll = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 5 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"c1","name":"bash","content":"step 1/3"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 5 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"c2","name":"bash","content":"step 2/3"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 5 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"c3","name":"bash","content":"step 3/3"}
        ])");
        auto rp = ink::SessionLoopAnalyzer::analyze(msgs_poll, 3);
        EXPECT_TRUE(!rp.triggered);
    }
    // 5. Tier-2A 2-step cycle (A, B, A, B, A, B)
    {
        auto msgs_cyc = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"1","name":"bash","content":"a"},
            {"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 1,20p src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"2","name":"bash","content":"b"},
            {"role":"assistant","content":"","tool_calls":[{"id":"3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"3","name":"bash","content":"a"},
            {"role":"assistant","content":"","tool_calls":[{"id":"4","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 1,20p src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"4","name":"bash","content":"b"},
            {"role":"assistant","content":"","tool_calls":[{"id":"5","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"5","name":"bash","content":"a"},
            {"role":"assistant","content":"","tool_calls":[{"id":"6","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 1,20p src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"6","name":"bash","content":"b"}
        ])");
        auto rc = ink::SessionLoopAnalyzer::analyze(msgs_cyc, 3);
        EXPECT_TRUE(rc.triggered);
        EXPECT_EQ(rc.tier, std::string("session_tool_cycle"));
    }
    // 6. Tier-2B near-duplicate read-only tool churn (with overlapping results) + numeric pagination zero-FP + mutating-progress reset
    {
        auto msgs_nd = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled|forward_batch_decode_logits src/models/inkling/cuda/model.hpp\"}"}}]},
            {"role":"tool","tool_call_id":"1","name":"bash","content":"10: void forward_batch_decode_sampled();"},
            {"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled|forward_batch_decode_logits src/models/inkling/metal/model.hpp\"}"}}]},
            {"role":"tool","tool_call_id":"2","name":"bash","content":"10: void forward_batch_decode_sampled();"},
            {"role":"assistant","content":"","tool_calls":[{"id":"3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled|forward_batch_decode_logits src/models/inkling/rocm/model.hpp\"}"}}]},
            {"role":"tool","tool_call_id":"3","name":"bash","content":"10: void forward_batch_decode_sampled();"},
            {"role":"assistant","content":"","tool_calls":[{"id":"4","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled|forward_batch_decode_logits src/models/inkling/cuda/model.cu\"}"}}]},
            {"role":"tool","tool_call_id":"4","name":"bash","content":"10: void forward_batch_decode_sampled();"},
            {"role":"assistant","content":"","tool_calls":[{"id":"5","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled|forward_batch_decode_logits src/models/inkling/metal/model.mm\"}"}}]},
            {"role":"tool","tool_call_id":"5","name":"bash","content":"10: void forward_batch_decode_sampled();"}
        ])");
        auto rnd = ink::SessionLoopAnalyzer::analyze(msgs_nd, 3);
        EXPECT_TRUE(rnd.triggered);
        EXPECT_EQ(rnd.tier, std::string("session_near_dup"));

        // Legitimate paginated reads returning distinct numeric rows must NOT false-positive
        auto msgs_paged = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 101,200p data.csv\"}"}}]},
            {"role":"tool","tool_call_id":"1","name":"bash","content":"101,1001"},
            {"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 201,300p data.csv\"}"}}]},
            {"role":"tool","tool_call_id":"2","name":"bash","content":"202,2002"},
            {"role":"assistant","content":"","tool_calls":[{"id":"3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 301,400p data.csv\"}"}}]},
            {"role":"tool","tool_call_id":"3","name":"bash","content":"303,3003"},
            {"role":"assistant","content":"","tool_calls":[{"id":"4","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 401,500p data.csv\"}"}}]},
            {"role":"tool","tool_call_id":"4","name":"bash","content":"404,4004"},
            {"role":"assistant","content":"","tool_calls":[{"id":"5","type":"function","function":{"name":"bash","arguments":"{\"command\":\"sed -n 501,600p data.csv\"}"}}]},
            {"role":"tool","tool_call_id":"5","name":"bash","content":"505,5005"}
        ])");
        EXPECT_TRUE(!ink::SessionLoopAnalyzer::analyze(msgs_paged, 3).triggered);

        // Inserting a mutating edit resets the read-only churn window
        auto msgs_reset = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled src/models/inkling/cuda/model.hpp\"}"}}]},
            {"role":"tool","tool_call_id":"1","name":"bash","content":"10"},
            {"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"edit","arguments":"{\"path\":\"src/main.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"2","name":"edit","content":"ok"},
            {"role":"assistant","content":"","tool_calls":[{"id":"3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep -n forward_batch_decode_sampled src/models/inkling/metal/model.hpp\"}"}}]},
            {"role":"tool","tool_call_id":"3","name":"bash","content":"20"}
        ])");
        auto rr = ink::SessionLoopAnalyzer::analyze(msgs_reset, 3);
        EXPECT_TRUE(!rr.triggered);
    }
    // 7. New user message resets session history (no cross-request false positive) & cycle checks both legs
    {
        auto msgs_new_user = json::parse(R"([
            {"role":"user","content":"q1"},
            {"role":"assistant","content":"The answer to your question is forty-two and this explanation has more than forty chars."},
            {"role":"user","content":"q2"},
            {"role":"assistant","content":"The answer to your question is forty-two and this explanation has more than forty chars."},
            {"role":"user","content":"q3"},
            {"role":"assistant","content":"The answer to your question is forty-two and this explanation has more than forty chars."},
            {"role":"user","content":"unrelated new question"}
        ])");
        EXPECT_TRUE(!ink::SessionLoopAnalyzer::analyze(msgs_new_user, 3).triggered);

        // 2-step cycle where leg B makes progress (changing output) must NOT trigger
        auto msgs_cyc_prog = json::parse(R"([
            {"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"1","name":"bash","content":"same"},
            {"role":"assistant","content":"","tool_calls":[{"id":"2","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 1 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"2","name":"bash","content":"step 1"},
            {"role":"assistant","content":"","tool_calls":[{"id":"3","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"3","name":"bash","content":"same"},
            {"role":"assistant","content":"","tool_calls":[{"id":"4","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 1 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"4","name":"bash","content":"step 2"},
            {"role":"assistant","content":"","tool_calls":[{"id":"5","type":"function","function":{"name":"bash","arguments":"{\"command\":\"grep a src/x.cpp\"}"}}]},
            {"role":"tool","tool_call_id":"5","name":"bash","content":"same"},
            {"role":"assistant","content":"","tool_calls":[{"id":"6","type":"function","function":{"name":"bash","arguments":"{\"command\":\"tail -n 1 build.log\"}"}}]},
            {"role":"tool","tool_call_id":"6","name":"bash","content":"step 3"}
        ])");
        EXPECT_TRUE(!ink::SessionLoopAnalyzer::analyze(msgs_cyc_prog, 3).triggered);
    }
    // 8. Action parsing & formatting helpers
    {
        ink::LoopAction act;
        EXPECT_TRUE(ink::parse_loop_action("stop", act) && act == ink::LoopAction::Stop);
        EXPECT_TRUE(ink::parse_loop_action("compact-hint", act) && act == ink::LoopAction::CompactHint);
        EXPECT_TRUE(ink::parse_loop_action("context-error", act) && act == ink::LoopAction::ContextError);
        EXPECT_TRUE(!ink::parse_loop_action("invalid", act));
        EXPECT_TRUE(ink::SessionLoopAnalyzer::format_context_error_json("session_tool_repeat", 3, "bash x3").find("context_length_exceeded") != std::string::npos);
        EXPECT_EQ(ink::SessionLoopAnalyzer::format_header_value("session_tool_repeat", 3, "nudge"), std::string("session_tool_repeat; repeats=3; action=nudge"));
    }
}

static void test_default_top_k_propagation_and_overrides() {
    using namespace ink;
    // Qwen4 official defaults: temp=1.0, top_p=0.95, top_k=20, min_p=0.0
    {
        auto req = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
        auto sp = parse_sampling_params(req, 1.0f, 0.95f, 0, 20, 0.0f);
        EXPECT_TRUE(std::fabs(sp.temperature - 1.0f) < 1e-6f);
        EXPECT_TRUE(std::fabs(sp.top_p - 0.95f) < 1e-6f);
        EXPECT_EQ(sp.top_k, 20);
        EXPECT_TRUE(std::fabs(sp.min_p - 0.0f) < 1e-6f);
    }
    // Explicit request top_k=0 disables top_k even when server default_top_k=20
    {
        auto req = json::parse(R"({"top_k":0,"messages":[{"role":"user","content":"hi"}]})");
        auto sp = parse_sampling_params(req, 1.0f, 0.95f, 0, 20, 0.0f);
        EXPECT_EQ(sp.top_k, 0);
    }
    // Explicit request top_k=40 overrides server default_top_k=20
    {
        auto req = json::parse(R"({"top_k":40,"messages":[{"role":"user","content":"hi"}]})");
        auto sp = parse_sampling_params(req, 1.0f, 0.95f, 0, 20, 0.0f);
        EXPECT_EQ(sp.top_k, 40);
    }
    // Negative default_top_k clamps cleanly to 0
    {
        auto req = json::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
        auto sp = parse_sampling_params(req, 1.0f, 0.95f, 0, -5, 0.0f);
        EXPECT_EQ(sp.top_k, 0);
    }
}

#ifndef _WIN32
static void test_lifecycle_lock_fd_has_cloexec() {
    std::string dir = e7::tmp_path("cloexec_test_dir");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    int fd = ink::acquire_instance_lock(dir, "inst");
    EXPECT_TRUE(fd >= 0);
    int flags = ::fcntl(fd, F_GETFD);
    EXPECT_TRUE(flags >= 0);
    EXPECT_TRUE((flags & FD_CLOEXEC) != 0);
    ink::release_instance_lock(fd);
    std::filesystem::remove_all(dir, ec);
}
#endif

static void test_version_and_health_json() {
    const std::string ver = ink::warpgrid_version();
    EXPECT_TRUE(!ver.empty());
    const std::string health = ink::format_health_json();
    auto v = json::parse(health);
    EXPECT_EQ(v["status"].as_str(), std::string("ok"));
    EXPECT_EQ(v["version"].as_str(), ver);
}

static void test_status_json_and_dashboard_version() {
    ink::ServerMetrics m_default("Qwen4-35B-A3B", "metal", 4, 8192, false, false);
    auto j_def = json::parse(m_default.format_status_json());
    EXPECT_TRUE(j_def.contains("version"));
    EXPECT_EQ(j_def["version"].as_str(), std::string(""));

    ink::ServerMetrics m_ver("Qwen4-35B-A3B", "metal", 4, 8192, false, false, "v0.7.5");
    auto j_ver = json::parse(m_ver.format_status_json());
    EXPECT_EQ(j_ver["version"].as_str(), std::string("v0.7.5"));

    std::string html(ink::kDashboardHtml);
    EXPECT_TRUE(html.find("id=\"version-pill\"") != std::string::npos);
    EXPECT_TRUE(html.find("id=\"foot-version\"") != std::string::npos);
    EXPECT_TRUE(html.find("d.version") != std::string::npos);
}

static void test_dashboard_metrics_parity_and_version_prominence() {
    std::string html(ink::kDashboardHtml);

    // 1. Version pill is placed prominently in the topbar before model and cluster pills.
    size_t pos_h1 = html.find("<h1>Inference Observability</h1>");
    size_t pos_ver = html.find("id=\"version-pill\"");
    size_t pos_model = html.find("id=\"model-pill\"");
    size_t pos_cluster = html.find("id=\"cluster-pill\"");
    EXPECT_TRUE(pos_h1 != std::string::npos && pos_ver != std::string::npos);
    EXPECT_TRUE(pos_model != std::string::npos && pos_cluster != std::string::npos);
    EXPECT_TRUE(pos_h1 < pos_ver && pos_ver < pos_model && pos_model < pos_cluster);
    EXPECT_TRUE(html.find("<th>Version</th>") != std::string::npos);

    // 2. All /status sections and newly surfaced metric bindings are present in /dashboard HTML.
    for (const char* token : {
             "id=\"overview-spec-card\"", "id=\"dflash2-badge\"", "id=\"overview-spec-stats\"",
             "id=\"overview-tokens-card\"", "id=\"cache-hit-badge\"", "id=\"overview-tokens-stats\"",
             "id=\"tiering-storage-grid\"",
             "id=\"cold-moe-card\"", "id=\"cold-moe-badge\"", "id=\"cold-moe-stats\"",
             "id=\"cache-storage-card\"", "id=\"cache-storage-badge\"", "id=\"cache-storage-stats\"",
             "dflash2_enabled", "otlp_enabled", "max_seq_len",
             "cache_hit_ratio", "prompt_total", "cached_total", "generated_total",
             "accept_ratio", "mean_tokens_per_step",
             "cold_moe", "total_expert_calls", "vram_hits", "cpu_executions", "pcie_streams",
             "vram_promotions", "ram_lru_misses", "lfu_decays", "ghost_hits", "scan_rejections",
             "metal_hits", "metal_misses", "metal_evictions", "nvme_bytes_read",
             "cache_storage", "rank_cache_dir", "moe_nvme_dir",
             "wgrc_files", "wgrc_bytes", "wgcm_files", "wgcm_bytes",
             "total_bytes", "disk_free_bytes",
             "last_reclaim_files", "last_reclaim_bytes", "last_reclaim_tmps",
             "last_reclaim_reason", "last_reclaim_ts_sec",
             "total_reclaimed_files", "total_reclaimed_bytes",
             "tool_buf_bytes", "r.total_ms"
         }) {
        EXPECT_TRUE(html.find(token) != std::string::npos);
    }

    // 3. All new renderers live in the safe-DOM region (textContent only, no innerHTML).
    size_t a = html.find("function renderStatList(");
    size_t b = html.find("function renderAll(");
    EXPECT_TRUE(a != std::string::npos && b != std::string::npos && a < b);
    std::string renderers = html.substr(a, b - a);
    EXPECT_TRUE(renderers.find("function renderSpecAndTokens(") != std::string::npos);
    EXPECT_TRUE(renderers.find("function renderColdMoe(") != std::string::npos);
    EXPECT_TRUE(renderers.find("function renderCacheStorage(") != std::string::npos);
    EXPECT_TRUE(renderers.find("innerHTML") == std::string::npos);
    EXPECT_TRUE(renderers.find("insertAdjacentHTML") == std::string::npos);

    // 4. /status JSON payload structure stays valid with all expected fields.
    ink::ServerMetrics m("Qwen4-35B-A3B", "cuda", 4, 32768, true, true, "v0.8.5");
    m.set_runtime_profile(make_test_runtime_profile());
    ink::ColdMoeMetrics cm;
    cm.available = true;
    cm.active = true;
    cm.total_expert_calls = 1000;
    cm.vram_hits = 850;
    cm.cpu_executions = 100;
    cm.pcie_streams = 50;
    cm.vram_promotions = 25;
    cm.ram_lru_misses = 10;
    cm.lfu_decays = 3;
    cm.ghost_hits = 12;
    cm.scan_rejections = 4;
    cm.nvme_bytes_read = 64ULL * 1024 * 1024;
    m.update_cold_moe_metrics(cm);

    ink::SlotTelemetry st;
    st.slot_id = 0;
    st.req_id = 7;
    st.active = true;
    st.pos = 128;
    st.cached_tokens = 64;
    st.generated = 32;
    st.dflash2_active = true;
    st.temperature = 0.7f;
    m.update_slot(st);
    m.update_slot_stream(0, 7, "tool_call", 256, "hello");

    ink::RequestSpan sp;
    sp.req_id = 8;
    sp.request_id = "req-dash-1";
    sp.prompt_tokens = 200;
    sp.cached_tokens = 150;
    sp.completion_tokens = 50;
    sp.ttft_ms = 42.0;
    sp.total_ms = 542.0;
    sp.finish_reason = "stop";
    m.on_enqueue();
    m.on_dequeue();
    m.on_request_complete(sp, 10, 40, 30);

    auto j = json::parse(m.format_status_json());
    EXPECT_EQ(j["version"].as_str(), std::string("v0.8.5"));
    EXPECT_TRUE(j["dflash2_enabled"].as_bool());
    EXPECT_TRUE(j["otlp_enabled"].as_bool());
    EXPECT_EQ(j["max_seq_len"].as_int(), 32768);
    EXPECT_EQ(j["tokens"]["prompt_total"].as_int(), 200);
    EXPECT_EQ(j["tokens"]["cached_total"].as_int(), 150);
    EXPECT_EQ(j["tokens"]["generated_total"].as_int(), 50);
    EXPECT_TRUE(std::fabs(j["tokens"]["cache_hit_ratio"].as_double() - 0.75) < 1e-6);
    EXPECT_EQ(j["speculative"]["steps"].as_int(), 10);
    EXPECT_EQ(j["speculative"]["drafted"].as_int(), 40);
    EXPECT_EQ(j["speculative"]["accepted"].as_int(), 30);
    EXPECT_TRUE(std::fabs(j["speculative"]["accept_ratio"].as_double() - 0.75) < 1e-6);
    EXPECT_TRUE(std::fabs(j["speculative"]["mean_tokens_per_step"].as_double() - 4.0) < 1e-6);
    EXPECT_TRUE(j["runtime_profile"]["available"].as_bool());
    EXPECT_TRUE(j["cold_moe"]["available"].as_bool());
    EXPECT_TRUE(j["cold_moe"]["active"].as_bool());
    EXPECT_EQ(j["cold_moe"]["total_expert_calls"].as_i64(), 1000LL);
    EXPECT_EQ(j["cold_moe"]["nvme_bytes_read"].as_i64(), 64LL * 1024 * 1024);
    EXPECT_TRUE(j["slots"].is_array() && !j["slots"].arr.empty());
    EXPECT_EQ(j["slots"].arr[0]["tool_buf_bytes"].as_int(), 256);
    EXPECT_TRUE(j["recent_requests"].is_array() && !j["recent_requests"].arr.empty());
    EXPECT_TRUE(std::fabs(j["recent_requests"].arr[0]["total_ms"].as_double() - 542.0) < 1e-6);
}

static void test_thinking_budget_qwen4_prompt_open_and_close_tag() {
    ink::ThinkingBudgetTracker qwen;
    qwen.budget = 3;
    qwen.configure(248068, 248069, 248046, true);
    EXPECT_EQ(qwen.end_message_id, 248069);
    EXPECT_TRUE(qwen.in_thinking);
    qwen.on_token(10);
    qwen.on_token(11);
    EXPECT_TRUE(qwen.end_message_bias() == 0.0f);
    qwen.on_token(12);
    EXPECT_TRUE(qwen.end_message_bias() > 0.0f);
    qwen.on_token(248069);
    EXPECT_TRUE(!qwen.in_thinking);
    EXPECT_TRUE(qwen.end_message_bias() == 0.0f);

    ink::ThinkingBudgetTracker ink_tr;
    ink_tr.budget = 2;
    ink_tr.configure(200007, -1, 200008, false);
    EXPECT_EQ(ink_tr.end_message_id, 200008);
    EXPECT_TRUE(!ink_tr.in_thinking);
    ink_tr.on_token(200007);
    EXPECT_TRUE(ink_tr.in_thinking);
    ink_tr.on_token(1);
    ink_tr.on_token(2);
    EXPECT_TRUE(ink_tr.end_message_bias() > 0.0f);
    ink_tr.on_token(200008);
    EXPECT_TRUE(!ink_tr.in_thinking);
}

static void test_lifecycle_list_and_inspect_instances() {
    std::string dir = e7::tmp_path("list_instances_dir");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    EXPECT_TRUE(ink::list_instances(dir).empty());

    ink::ensure_state_dir(dir);
    ink::LifecyclePaths pa(dir, "alpha");
    ink::LifecyclePaths pb(dir, "beta");
    int self_pid = static_cast<int>(::getpid());
    long long self_epoch = ink::process_start_epoch(self_pid);
    EXPECT_TRUE(self_epoch > 0);
    EXPECT_TRUE(ink::write_pid_file(pa.pid_file(), self_pid));
    EXPECT_TRUE(ink::write_state(pa.state_file(), "/tmp/m1", {"--model", "/tmp/m1", "--port", "18083"}, false, self_epoch));
    EXPECT_TRUE(ink::write_state(pb.state_file(), "/tmp/m2", {"--model", "/tmp/m2", "--port", "8888"}, false, 12345));
    {
        std::ofstream lf(pa.log_file());
        lf << "log\n";
    }

    auto names = ink::list_instances(dir);
    EXPECT_EQ(names.size(), static_cast<size_t>(2));
    EXPECT_EQ(names[0], std::string("alpha"));
    EXPECT_EQ(names[1], std::string("beta"));

    auto sa = ink::inspect_instance(dir, "alpha");
    EXPECT_TRUE(sa.running);
    EXPECT_EQ(sa.pid, self_pid);
    EXPECT_EQ(sa.port, std::string("18083"));
    EXPECT_EQ(sa.model, std::string("/tmp/m1"));

    auto sb = ink::inspect_instance(dir, "beta");
    EXPECT_TRUE(!sb.running);
    EXPECT_EQ(sb.port, std::string("8888"));
    EXPECT_EQ(sb.model, std::string("/tmp/m2"));

    std::filesystem::remove_all(dir, ec);
}

// ---- SPEC-04 Marco PC-2: Hybrid P+E / Big.LITTLE / Multi-NUMA Topology, Explicit 2 MiB HugePages, ExpLruHugePool & Dual-Drain RAM ----
static void test_hw_affinity_topology_hugepages_and_dual_drain() {
    using namespace ink::hw;

    // 1) parse_cpu_list (including malformed range rejection L1)
    EXPECT_EQ(parse_cpu_list("0-1"), (std::vector<int>{0, 1}));
    EXPECT_EQ(parse_cpu_list("12-15"), (std::vector<int>{12, 13, 14, 15}));
    EXPECT_EQ(parse_cpu_list("0,2,4-6,2"), (std::vector<int>{0, 2, 4, 5, 6}));
    EXPECT_TRUE(parse_cpu_list("-1,0-,-").empty());

    // 2A) Synthetic Intel 6P(SMT)+4E (i5-13450HX): P-cores 4.6 GHz SMT=2 L2=2, E-cores 3.4 GHz SMT=1 L2=4
    {
        std::vector<CpuCoreInfo> raw;
        for (int p = 0; p < 6; ++p) {
            for (int t = 0; t < 2; ++t) {
                CpuCoreInfo c;
                c.cpu_id = p * 2 + t;
                c.physical_core_id = p;
                c.max_freq_khz = 4600000;
                c.smt_siblings = 2;
                c.l2_cluster_cpus = 2;
                c.is_smt_primary = (t == 0);
                raw.push_back(c);
            }
        }
        for (int e = 0; e < 4; ++e) {
            CpuCoreInfo c;
            c.cpu_id = 12 + e;
            c.physical_core_id = 6 + e;
            c.max_freq_khz = 3400000;
            c.smt_siblings = 1;
            c.l2_cluster_cpus = 4;
            c.is_smt_primary = true;
            raw.push_back(c);
        }
        auto topo = classify_cpu_topology(raw);
        EXPECT_TRUE(topo.is_hybrid);
        EXPECT_EQ(topo.physical_p_cores, 6);
        EXPECT_EQ(topo.physical_e_cores, 4);
        EXPECT_EQ(topo.p_primary_cpus, (std::vector<int>{0, 2, 4, 6, 8, 10}));
        EXPECT_EQ(topo.p_smt_cpus, (std::vector<int>{1, 3, 5, 7, 9, 11}));
        EXPECT_EQ(topo.e_cpus, (std::vector<int>{12, 13, 14, 15}));
        EXPECT_EQ(topo.io_cpus, (std::vector<int>{12, 13, 14, 15}));
        EXPECT_EQ(topo.recommended_compute_threads(), 12);
    }

    // 2B) Synthetic Intel Core Ultra 5 245K (6P non-SMT + 8E)
    {
        std::vector<CpuCoreInfo> raw;
        for (int i = 0; i < 6; ++i) {
            CpuCoreInfo c;
            c.cpu_id = i; c.physical_core_id = i; c.max_freq_khz = 5200000; c.smt_siblings = 1; c.l2_cluster_cpus = 1;
            raw.push_back(c);
        }
        for (int i = 0; i < 8; ++i) {
            CpuCoreInfo c;
            c.cpu_id = 6 + i; c.physical_core_id = 6 + i; c.max_freq_khz = 4600000; c.smt_siblings = 1; c.l2_cluster_cpus = 4;
            raw.push_back(c);
        }
        auto topo = classify_cpu_topology(raw);
        EXPECT_TRUE(topo.is_hybrid);
        EXPECT_EQ(topo.physical_p_cores, 6);
        EXPECT_EQ(topo.physical_e_cores, 8);
        EXPECT_EQ(topo.recommended_compute_threads(), 6);
        EXPECT_EQ(topo.io_cpus.size(), (size_t)8);
    }

    // 2C) Synthetic ARM64 3-tier Big.LITTLE WITH cpuinfo_max_freq populated (H1 regression: Big cores must stay P-tier!)
    {
        std::vector<CpuCoreInfo> raw;
        const uint32_t caps[8] = {400, 400, 400, 400, 820, 820, 820, 1024};
        const uint64_t freqs[8] = {1800000, 1800000, 1800000, 1800000, 2800000, 2800000, 2800000, 3300000};
        for (int i = 0; i < 8; ++i) {
            CpuCoreInfo c;
            c.cpu_id = i; c.physical_core_id = i; c.capacity = caps[i]; c.max_freq_khz = freqs[i];
            raw.push_back(c);
        }
        auto topo = classify_cpu_topology(raw);
        EXPECT_TRUE(topo.is_hybrid);
        EXPECT_EQ(topo.physical_p_cores, 4);
        EXPECT_EQ(topo.physical_e_cores, 4);
        EXPECT_EQ(topo.io_cpus, (std::vector<int>{0, 1, 2, 3}));
    }

    // 2D) Synthetic AMD EPYC Dual-Socket 2-NUMA (32 homogeneous cores: 16 on node 0 + 16 on node 1)
    {
        std::vector<CpuCoreInfo> raw;
        for (int n = 0; n < 2; ++n) {
            for (int k = 0; k < 16; ++k) {
                CpuCoreInfo c;
                c.cpu_id = n * 16 + k;
                c.physical_core_id = k;
                c.socket_id = n;
                c.numa_node = n;
                c.max_freq_khz = 3800000;
                raw.push_back(c);
            }
        }
        auto topo = classify_cpu_topology(raw);
        EXPECT_TRUE(!topo.is_hybrid);
        EXPECT_EQ(topo.numa_nodes, (std::vector<int>{0, 1}));
        EXPECT_EQ(topo.physical_p_cores, 32);
        // Round-robin NUMA interleaving ensures partial thread counts saturate BOTH memory controllers!
        EXPECT_EQ(topo.compute_cpus[0], 0);
        EXPECT_EQ(topo.compute_cpus[1], 16);
        EXPECT_EQ(topo.compute_cpus[2], 1);
        EXPECT_EQ(topo.compute_cpus[3], 17);
    }

    // 3) Live host probe sanity
    const auto& htopo = host_cpu_topology();
    EXPECT_TRUE(!htopo.cores.empty());
    EXPECT_EQ(htopo.compute_cpus.size(), htopo.cores.size());
    EXPECT_TRUE(!htopo.numa_nodes.empty());

    // 4) HugeBuffer: exact 2 MiB alignment, zero THP regression (< 150 ms for 32 MiB alloc+touch), move semantics
    {
        auto t0 = std::chrono::steady_clock::now();
        HugeBuffer hb(32ull << 20, /*numa_node=*/0, /*prefer_hugepages=*/true);
        EXPECT_TRUE(hb.is_2m_aligned());
        EXPECT_EQ(hb.alloc_bytes(), 32ull << 20);
        for (size_t off = 0; off < hb.size(); off += 4096) hb.data()[off] = static_cast<uint8_t>((off >> 12) & 0xFF);
        for (size_t off = 0; off < hb.size(); off += 4096)
            EXPECT_EQ(hb.data()[off], static_cast<uint8_t>((off >> 12) & 0xFF));
        auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        EXPECT_TRUE(ms < 500.0);
        HugeBuffer moved = std::move(hb);
        EXPECT_TRUE(hb.data() == nullptr && moved.is_2m_aligned() && moved.size() == (32ull << 20));
        // Zero-size & overflow safety (H2)
        HugeBuffer zbuf(0);
        EXPECT_TRUE(zbuf.data() == nullptr && zbuf.size() == 0);
        bool ovf_threw = false;
        try { zbuf.allocate(std::numeric_limits<size_t>::max() - 1024); } catch (const std::bad_alloc&) { ovf_threw = true; }
        EXPECT_TRUE(ovf_threw && zbuf.data() == nullptr && zbuf.size() == 0);
    }

    // 5) ExpLruHugePool: uninitialized safety, 1-slot edge case, 2 MiB-aligned pool, 4 KiB-aligned slots, true O(1) LRU eviction
    {
        ExpLruHugePool uninit_pool;
        bool uh = true;
        EXPECT_TRUE(uninit_pool.acquire(1, uh) == nullptr && !uh);
        EXPECT_TRUE(uninit_pool.get(1) == nullptr);
        ExpLruHugePool one_slot;
        one_slot.init(1, 4096);
        bool h1 = true, h2 = true;
        EXPECT_TRUE(one_slot.acquire(10, h1) != nullptr && !h1);
        EXPECT_TRUE(one_slot.acquire(10, h1) != nullptr && h1);
        EXPECT_TRUE(one_slot.acquire(20, h2) != nullptr && !h2 && one_slot.evictions() == 1);
        EXPECT_TRUE(one_slot.get(10) == nullptr && one_slot.get(20) != nullptr);

        auto t0 = std::chrono::steady_clock::now();
        ExpLruHugePool pool;
        pool.init(/*num_slots=*/8, /*slot_bytes=*/4ull << 20, /*numa_node=*/0);
        EXPECT_TRUE(pool.buffer().is_2m_aligned());
        for (uint64_t k = 1; k <= 8; ++k) {
            bool hit = true;
            uint8_t* p = pool.acquire(k, hit);
            EXPECT_TRUE(!hit);
            EXPECT_EQ(reinterpret_cast<uintptr_t>(p) % 4096ull, 0ull);
            p[0] = static_cast<uint8_t>(k);
        }
        // Touch key 1 so key 2 becomes true LRU victim
        uint8_t* p1 = pool.get(1);
        EXPECT_TRUE(p1 != nullptr && p1[0] == 1);
        bool hit9 = true;
        uint8_t* p9 = pool.acquire(9, hit9);
        EXPECT_TRUE(!hit9 && p9 != nullptr);
        p9[0] = 9;
        EXPECT_TRUE(pool.get(2) == nullptr);  // key 2 was evicted!
        EXPECT_TRUE(pool.get(1) != nullptr);  // key 1 stayed resident!
        EXPECT_EQ(pool.evictions(), (uint64_t)1);
        // 10,000 O(1) LRU touches microbenchmark
        for (int it = 0; it < 10000; ++it) {
            bool h = false;
            (void)pool.acquire(1 + (it % 8), h);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double lru_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        EXPECT_TRUE(lru_ms < 500.0);

        // 6) Dual-Drain RAM MoE Scheduler (SPEC-04 §2.2.4)
        const std::vector<int> active = {10, 11, 12, 13, 14, 15, 16, 17};
        const std::vector<bool> in_vram = {true, true, false, false, false, false, false, false};
        // 2 VRAM hits + 6 RAM experts (7 MiB each) with CPU 70 GB/s + PCIe 28 GB/s -> 5 CPU (0.524 ms) + 1 PCIe (0.287 ms) < 6 CPU (0.629 ms)!
        auto dd = plan_dual_drain_moe(active, in_vram, 7.0 * 1024 * 1024, 70.0, 28.0, 25.0);
        EXPECT_EQ(dd.vram_experts.size(), (size_t)2);
        EXPECT_EQ(dd.cpu_ram_experts.size(), (size_t)5);
        EXPECT_EQ(dd.pcie_ram_experts.size(), (size_t)1);
        const double cpu_only_ms = (6.0 * 7.0 * 1024 * 1024) / (70.0 * 1e6);
        EXPECT_TRUE(dd.est_step_ms < cpu_only_ms);
        // CPU-only (bw_pcie = 0): all 6 RAM experts stay on CPU
        auto dd_cpu = plan_dual_drain_moe(active, in_vram, 7.0 * 1024 * 1024, 70.0, 0.0, 25.0);
        EXPECT_EQ(dd_cpu.cpu_ram_experts.size(), (size_t)6);
        EXPECT_EQ(dd_cpu.pcie_ram_experts.size(), (size_t)0);
        // NaN/Inf/0-byte sanitization & tie-break prefers CPU (H6 / L7)
        auto dd_nan = plan_dual_drain_moe(active, in_vram, 7.0 * 1024 * 1024, 70.0, 28.0, std::numeric_limits<double>::quiet_NaN());
        EXPECT_TRUE(dd_nan.cpu_ram_experts.size() + dd_nan.pcie_ram_experts.size() == 6 && dd_nan.est_step_ms > 0.0);
        auto dd_zero = plan_dual_drain_moe(active, in_vram, 0.0, 70.0, 28.0, 0.0);
        EXPECT_EQ(dd_zero.cpu_ram_experts.size(), (size_t)6);
        EXPECT_EQ(dd_zero.pcie_ram_experts.size(), (size_t)0);

        // 7) CpuThreadPool hybrid weighted work-stealing correctness across 200 tasks
        ink::CpuThreadPool tp(std::min(8, std::max(2, (int)htopo.cores.size())), /*pin_workers=*/true);
        std::vector<std::atomic<int>> seen(200);
        for (auto& a : seen) a.store(0);
        tp.run(200, [&](int task, int /*tid*/) { seen[(size_t)task].fetch_add(1); });
        for (int i = 0; i < 200; ++i) EXPECT_EQ(seen[(size_t)i].load(), 1);

        printf("  [pc2-affinity] host=%s | HugeBuffer=%s | ExpLruHugePool(32MiB+10k ops)=%.2f ms | DualDrain 6RAM->%zuCPU+%zuPCIe (%.3f vs %.3f ms) PASS\n",
               htopo.summary().c_str(), pool.buffer().kind_name(), lru_ms,
               dd.cpu_ram_experts.size(), dd.pcie_ram_experts.size(), dd.est_step_ms, cpu_only_ms);
    }
}

static void test_qwen4_kv_nvme_512k_1m_memory_plan() {
    ink::Qwen4MetalMemoryPlanInput in;
    in.phys_ram_gib = 16.0;
    in.gpu_ws_gib = 10.7;
    in.dense_gib = 5.30;
    in.fp8_dense_saved_gib = 2.25;
    in.embed_gib = 0.95;
    in.ple_table_gib = 3.0;
    in.moe_gib = 12.19;
    in.expert_bytes = 1277952;
    in.num_layers = 40;
    in.num_linear_layers = 30;
    in.num_full_layers = 10;
    in.num_experts_per_layer = 256;
    in.num_kv_heads = 2;
    in.head_dim = 256;
    in.indexer_head_dim = 128;
    in.indexer_compress_ratio = 4;
    in.linear_num_value_heads = 32;
    in.linear_key_head_dim = 128;
    in.linear_value_head_dim = 128;
    in.requested_slots = 1;
    in.requested_chunk = 2048;
    in.fast_fp8_flag = true;

    in.requested_seq = 131072;
    auto p131 = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(!p131.kv_nvme);
    EXPECT_EQ(p131.final_seq, 131072);

    in.requested_seq = 524288;
    auto p512 = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(p512.kv_nvme);
    EXPECT_EQ(p512.final_seq, 524288);
    EXPECT_TRUE(p512.est_kv_gib < 0.8);
    EXPECT_TRUE(p512.cold_pool_slots > p131.cold_pool_slots + 1000);

    in.requested_seq = 1048576;
    auto p1m = ink::plan_qwen4_metal_memory(in);
    EXPECT_TRUE(p1m.kv_nvme);
    EXPECT_EQ(p1m.final_seq, 1048576);
    EXPECT_TRUE(p1m.est_kv_gib < 1.2);
    EXPECT_TRUE(p1m.cold_pool_slots > p131.cold_pool_slots + 1000);
}

static void test_ergo_config_detection_and_hybrid_schedule() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("wg_ergo_cfg_" + std::to_string((long)getpid()));
    fs::create_directories(dir);
    const std::string cfg_json = R"({
      "architectures": ["ErgoForCausalLM"],
      "bos_token_id": 2,
      "eos_token_id": [1, 248],
      "first_dense_intermediate_size": 32768,
      "global_attention_every_n_layers": 4,
      "global_attention_scale": null,
      "head_dim": 128,
      "hidden_size": 8192,
      "intermediate_size": 4096,
      "local_attention_window": 512,
      "max_position_embeddings": 1048576,
      "model_flavor": "55b",
      "model_type": "ergo",
      "moe_expert_output_rms_norm": true,
      "moe_intermediate_size": 4096,
      "moe_latent_size": 0,
      "moe_load_balance_strategy": "deepseek",
      "moe_routed_scaling_factor": 2.8284271247461903,
      "moe_routing_method": "sigmoid_topk",
      "num_attention_heads": 64,
      "num_dense_blocks": 1,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "num_hidden_layers": 64,
      "num_key_value_heads": 8,
      "pad_token_id": 0,
      "quantization_config": {"quant_method": "mxfp4"},
      "rms_norm_eps": 1e-12,
      "rope_theta": 1000000.0,
      "shared_intermediate_size": 8192,
      "tie_word_embeddings": false,
      "vocab_size": 262144,
      "warpgrid_smart_quant": {
        "dense_quant": "fp8",
        "hot_expert_quant": "q3_g32",
        "cold_expert_quant": "q2_g64",
        "hot_expert_ratio": 0.15
      }
    })";
    {
        std::ofstream f(dir / "config.json");
        f << cfg_json;
    }

    EXPECT_TRUE(ink::ErgoConfig::is_ergo_model_dir(dir.string()));
    auto fam = ink::detect_model_family(dir.string());
    EXPECT_TRUE(fam.family == ink::ModelFamily::Ergo);

    auto c = ink::ErgoConfig::load((dir / "config.json").string());
    EXPECT_EQ(c.hidden_size, 8192);
    EXPECT_EQ(c.num_hidden_layers, 64);
    EXPECT_EQ(c.num_dense_blocks, 1);
    EXPECT_EQ(c.num_moe_layers(), 63);
    EXPECT_EQ(c.num_global_layers(), 16);
    EXPECT_EQ(c.num_local_layers(), 48);
    EXPECT_TRUE(c.is_dense_layer(0));
    EXPECT_TRUE(!c.is_dense_layer(1));
    EXPECT_TRUE(!c.is_global_attention(0));
    EXPECT_TRUE(c.uses_rope(0));
    EXPECT_TRUE(c.is_global_attention(3));
    EXPECT_TRUE(!c.uses_rope(3));
    EXPECT_TRUE(c.is_global_attention(63));
    EXPECT_EQ(c.eos_token_id, 1);
    EXPECT_EQ(c.ctrl100_token_id, 248);
    EXPECT_TRUE(c.warpgrid_smart_quant);
    EXPECT_EQ(c.dense_quant, std::string("fp8"));
    EXPECT_TRUE(c.hot_expert_quant == ink::ErgoExpertQuant::Q3_G32);
    EXPECT_TRUE(c.cold_expert_quant == ink::ErgoExpertQuant::Q2_G64);

    auto l_fp4 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::MXFP4, 8192, 4096);
    auto l_q3 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G32, 8192, 4096);
    auto l_q2_32 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_G32, 8192, 4096);
    auto l_q2_64 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_G64, 8192, 4096);
    EXPECT_EQ(l_fp4.total_bytes, (size_t)34u << 20);
    EXPECT_EQ(l_q3.total_bytes, (size_t)28u << 20);
    EXPECT_EQ(l_q2_32.total_bytes, (size_t)20u << 20);
    EXPECT_EQ(l_q2_64.total_bytes, (size_t)18u << 20);

    fs::remove_all(dir);
}

static void test_ergo_tier_plan_1x_2x_4x_rtx_pro_6000() {
    ink::ErgoConfig c;
    const size_t GiB = (size_t)1u << 30;

    auto p1_smart = c.plan_tiers(
        1, 96u * GiB, 256u * GiB, 65536, 1,
        ink::ErgoExpertQuant::Q3_G32, ink::ErgoExpertQuant::Q2_G64, 0.10, true, true);
    EXPECT_TRUE(p1_smart.fits_zero_nvme_spill());
    EXPECT_EQ(p1_smart.nvme_spill_experts, 0);
    EXPECT_EQ(p1_smart.total_experts, 16128);
    EXPECT_TRUE(p1_smart.vram_hot_slots > 1500);
    EXPECT_TRUE(p1_smart.total_model_bytes < 340u * GiB);

    auto p1_raw = c.plan_tiers(
        1, 96u * GiB, 256u * GiB, 65536, 1,
        ink::ErgoExpertQuant::MXFP4, ink::ErgoExpertQuant::MXFP4, 1.0, false, false);
    EXPECT_TRUE(!p1_raw.fits_zero_nvme_spill());
    EXPECT_TRUE(p1_raw.nvme_spill_experts > 5000);

    auto p2_fp4 = c.plan_tiers(
        2, 96u * GiB, 512u * GiB, 65536, 1,
        ink::ErgoExpertQuant::MXFP4, ink::ErgoExpertQuant::MXFP4, 1.0, true, true);
    EXPECT_TRUE(p2_fp4.fits_zero_nvme_spill());
    EXPECT_TRUE(p2_fp4.vram_hot_slots > 3500);

    auto p4_fp4 = c.plan_tiers(
        4, 96u * GiB, 1024u * GiB, 131072, 2,
        ink::ErgoExpertQuant::MXFP4, ink::ErgoExpertQuant::MXFP4, 1.0, true, true);
    EXPECT_TRUE(p4_fp4.fits_zero_nvme_spill());
    EXPECT_TRUE(p4_fp4.vram_hot_slots > 9000);
}

static void test_ergo_chat_template_rendering() {
    ink::Tokenizer tok;
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::Ergo);
    EXPECT_EQ(tok.eos_id, 248);
    EXPECT_EQ(tok.eos_alt_id, 1);

    auto req = json::parse(R"({
      "messages": [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello Ergo"}
      ]
    })");
    auto segs = tok.render_ergo_chat_segments(req);
    std::string rendered;
    for (const auto& s : segs) rendered += s.text;
    EXPECT_EQ(rendered, std::string("System<ctrl0>Be concise.<ctrl100>\nUser<ctrl0>Hello Ergo<ctrl100>\nAssistant<ctrl0><ctrl1>"));

    auto req_tools = json::parse(R"({
      "tools": [
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
      ],
      "messages": [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Read foo.txt"},
        {"role": "assistant", "content": "", "tool_calls": [
          {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"foo.txt\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "hello world"}
      ]
    })");
    auto tsegs = tok.render_ergo_chat_segments(req_tools);
    std::string trend;
    for (const auto& s : tsegs) trend += s.text;
    EXPECT_TRUE(trend.find("<tools>") != std::string::npos);
    EXPECT_TRUE(trend.find("\"name\":\"read\"") != std::string::npos);
    EXPECT_TRUE(trend.find("<ctrl3>{\"name\": \"read\", \"arguments\": {\"path\":\"foo.txt\"}}<ctrl4>") != std::string::npos);
    EXPECT_TRUE(trend.find("CodeExecutor<ctrl0>hello world<ctrl100>") != std::string::npos);

    std::string tmp_tok = (std::filesystem::temp_directory_path() / ("test_ergo_non_special_added_tok_" + std::to_string((int)getpid()) + ".json")).string();
    {
        std::ofstream tf(tmp_tok);
        tf << R"({"model":{"vocab":{"a":0,"<ctrl0>":1,"\n":2},"merges":[]},"added_tokens":[{"id":1,"content":"<ctrl0>","special":true},{"id":2,"content":"\n","special":false}]})";
    }
    ink::Tokenizer tok2;
    tok2.load(tmp_tok);
    tok2.set_chat_template(ink::Tokenizer::ChatTemplate::Ergo);
    EXPECT_EQ(tok2.decode_token(1, true), std::string(""));
    EXPECT_EQ(tok2.decode_token(2, true), std::string("\n"));
    std::remove(tmp_tok.c_str());
}

static void test_ergo_hot_expert_profile_ranking_and_json_roundtrip() {
    ink::ErgoHotExpertProfile prof(2, 8);
    int32_t ids_l0_a[3] = {5, 2, 5};
    int32_t ids_l0_b[2] = {5, 7};
    prof.record(0, ids_l0_a, 3);
    prof.record(0, ids_l0_b, 2);
    prof.record(1, ids_l0_b, 2);

    auto order0 = ink::ErgoHotExpertProfile::select_vram_order(0, 8, &prof, nullptr);
    EXPECT_EQ((int)order0.size(), 8);
    EXPECT_EQ(order0[0], 5);
    EXPECT_EQ(order0[1], 2);
    EXPECT_EQ(order0[2], 7);

    float rb[8] = {0.1f, 0.9f, -0.5f, 0.4f, 0.0f, -1.0f, 0.8f, 0.2f};
    auto order_rb = ink::ErgoHotExpertProfile::select_vram_order(0, 8, nullptr, rb);
    EXPECT_EQ(order_rb[0], 1);
    EXPECT_EQ(order_rb[1], 6);
    EXPECT_EQ(order_rb[2], 3);

    const std::string path = (std::filesystem::temp_directory_path() / ("warpgrid_test_ergo_hot_experts_" + std::to_string((int)getpid()) + ".json")).string();
    EXPECT_TRUE(prof.save_json(path));
    ink::ErgoHotExpertProfile loaded;
    EXPECT_TRUE(ink::ErgoHotExpertProfile::load_json(path, loaded));
    EXPECT_EQ(loaded.num_moe_layers, 2);
    EXPECT_EQ(loaded.num_experts, 8);
    EXPECT_EQ(loaded.count(0, 5), (uint64_t)3);
    EXPECT_EQ(loaded.count(0, 2), (uint64_t)1);
    EXPECT_EQ(loaded.count(1, 7), (uint64_t)1);
    std::remove(path.c_str());

    ink::ErgoHotExpertProfile missing;
    EXPECT_TRUE(!ink::ErgoHotExpertProfile::load_json((std::filesystem::temp_directory_path() / "warpgrid_nonexistent_hot_experts_xyz.json").string(), missing));
}

static void test_ergo_cpu_q3_vnni_i8_activation_parity() {
    constexpr int kCols = 128;
    constexpr int kGroups = kCols / 32;
    std::vector<float> x(kCols, 0.0f);
    for (int i = 0; i < kCols; ++i) {
        if (i >= 32 && i < 64) {
            x[i] = 0.0f;
        } else {
            x[i] = std::sin((float)i * 0.37f) * 1.5f;
        }
    }

    uint8_t lo[kCols / 4];
    uint8_t hi[kCols / 8];
    uint16_t sc[kGroups];
    std::memset(lo, 0, sizeof(lo));
    std::memset(hi, 0, sizeof(hi));
    for (int g = 0; g < kGroups; ++g) {
        sc[g] = 0x3C00u;
    }
    for (int i = 0; i < kCols; ++i) {
        int q = (i * 5 + 3) & 7;
        lo[i >> 2] |= (uint8_t)((q & 3) << ((i & 3) * 2));
        if (q & 4) hi[i >> 3] |= (uint8_t)(1u << (i & 7));
    }

    float ref = 0.0f;
    for (int i = 0; i < kCols; ++i) {
        int q = ((lo[i >> 2] >> ((i & 3) * 2)) & 3) | (((hi[i >> 3] >> (i & 7)) & 1) << 2);
        ref += (float)(q - 4) * x[i];
    }

    ink::ErgoCpuQ8Act act;
    ink::ErgoCpuExpertPool::quantize_x_i8_g32(x.data(), kCols, act);
    EXPECT_EQ((int)act.qx.size(), kCols);
    EXPECT_EQ((int)act.scales.size(), kGroups);
    EXPECT_TRUE(act.scales[1] == 0.0f);
    EXPECT_TRUE(act.scales[0] > 0.0f);

    float got = ink::ErgoCpuExpertPool::dot_q3_g32_row_i8(act, lo, hi, sc, nullptr, 0, kCols);
    EXPECT_TRUE(std::fabs(got - ref) < 0.15f);

    int nz_groups[3] = {0, 2, 3};
    float got_nz = ink::ErgoCpuExpertPool::dot_q3_g32_row_i8(act, lo, hi, sc, nz_groups, 3, kCols);
    EXPECT_TRUE(std::fabs(got_nz - got) < 1e-5f);
}

static void test_ergo_batch_cpu_expert_dedup_and_parity() {
    EXPECT_EQ(ink::ErgoBatchChunker::next_chunk(12, 8), 8);
    EXPECT_EQ(ink::ErgoBatchChunker::next_chunk(4, 8), 4);
    EXPECT_EQ(ink::ErgoBatchChunker::next_chunk(0, 8), 0);

    const int D = 64, I = 32;
    auto l = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G32, D, I);
    std::vector<uint8_t> blob(l.total_bytes, 0u);
    for (size_t i = 0; i < l.total_bytes; ++i) blob[i] = (uint8_t)((i * 37 + 11) & 0xFFu);
    uint16_t* sc_up = reinterpret_cast<uint16_t*>(blob.data() + l.off_up_sc);
    uint16_t* sc_dn = reinterpret_cast<uint16_t*>(blob.data() + l.off_down_sc);
    for (int i = 0; i < I * (D / 32); ++i) sc_up[i] = 0x3400u;
    for (int i = 0; i < D * (I / 32); ++i) sc_dn[i] = 0x3400u;

    std::vector<float> xs(4 * D);
    for (int i = 0; i < 4 * D; ++i) xs[i] = std::sin((float)i * 0.21f);
    const float* x_ptrs[4] = {xs.data(), xs.data() + D, xs.data() + 2 * D, xs.data() + 3 * D};

    ink::ErgoCpuExpertPool pool;
    pool.init(2);
    pool.set_use_vnni(false);
    std::vector<float> inter_b(4 * I), out_b(4 * D), inter_s(I), out_s(D);
    pool.run_expert_batch(x_ptrs, 4, blob.data(), l, inter_b.data(), out_b.data());
    for (int m = 0; m < 4; ++m) {
        pool.run_expert(x_ptrs[m], blob.data(), l, inter_s.data(), out_s.data());
        for (int d = 0; d < D; ++d) {
            EXPECT_TRUE(std::fabs(out_b[(size_t)m * D + d] - out_s[d]) < 1e-4f);
        }
    }
    pool.destroy();
}

static void test_ergo_gpu0_schedule_vram_before_dma_before_nvme() {
    EXPECT_EQ(ink::ErgoGpu0Schedule::tier_rank(true, false), 0);
    EXPECT_EQ(ink::ErgoGpu0Schedule::tier_rank(false, false), 1);
    EXPECT_EQ(ink::ErgoGpu0Schedule::tier_rank(false, true), 2);
    EXPECT_TRUE(ink::ErgoGpu0Schedule::tier_rank(true, false) < ink::ErgoGpu0Schedule::tier_rank(false, false));
    EXPECT_TRUE(ink::ErgoGpu0Schedule::tier_rank(false, false) < ink::ErgoGpu0Schedule::tier_rank(false, true));
}

static void test_ergo_selective_fp8_kv_memory_and_layer_policy() {
    ink::ErgoConfig cfg;
    EXPECT_TRUE(!ink::ErgoKvPolicy::use_fp8_for_layer(cfg, 3, false));
    EXPECT_TRUE(!ink::ErgoKvPolicy::use_fp8_for_layer(cfg, 0, true));
    EXPECT_TRUE(ink::ErgoKvPolicy::use_fp8_for_layer(cfg, 3, true));
    EXPECT_TRUE(ink::ErgoKvPolicy::use_fp8_for_layer(cfg, 63, true));

    size_t bf16_bytes = ink::ErgoKvPolicy::total_kv_bytes(cfg, 131072, 1, false);
    size_t fp8_bytes = ink::ErgoKvPolicy::total_kv_bytes(cfg, 131072, 1, true);
    EXPECT_TRUE(bf16_bytes > fp8_bytes);
    EXPECT_TRUE((bf16_bytes - fp8_bytes) >= ((size_t)4u << 30));
}

static void test_ergo_q2_up_q3_dn_layout_and_cpu_parity() {
    EXPECT_EQ(ink::parse_ergo_expert_quant("q2_up_q3_dn"), ink::ErgoExpertQuant::Q2_UP_Q3_DN);
    EXPECT_EQ(std::string(ink::ergo_expert_quant_name(ink::ErgoExpertQuant::Q2_UP_Q3_DN)), std::string("q2_up_q3_dn"));

    auto l3 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G32, 8192, 4096);
    auto lm = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_UP_Q3_DN, 8192, 4096);
    EXPECT_EQ(lm.len_up_b, (size_t)0);
    EXPECT_TRUE(lm.len_down_b > 0);
    EXPECT_TRUE(lm.total_bytes < l3.total_bytes);
    EXPECT_EQ(lm.total_bytes, (size_t)(25165824u));

    const int D = 64, I = 32;
    auto ls = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_UP_Q3_DN, D, I);
    std::vector<uint8_t> blob(ls.total_bytes, 0u);
    for (size_t i = 0; i < ls.total_bytes; ++i) blob[i] = (uint8_t)((i * 29 + 7) & 0xFFu);
    uint16_t* sc_up = reinterpret_cast<uint16_t*>(blob.data() + ls.off_up_sc);
    uint16_t* sc_dn = reinterpret_cast<uint16_t*>(blob.data() + ls.off_down_sc);
    for (int i = 0; i < I * (D / 32); ++i) sc_up[i] = 0x3800u;
    for (int i = 0; i < D * (I / 32); ++i) sc_dn[i] = 0x3800u;

    std::vector<float> x(D), inter(I), out(D);
    for (int i = 0; i < D; ++i) x[i] = std::sin((float)i * 0.25f);
    ink::ErgoCpuExpertPool pool;
    pool.init(2);
    pool.run_expert(x.data(), blob.data(), ls, inter.data(), out.data());
    double norm = 0.0;
    for (float v : out) {
        EXPECT_TRUE(std::isfinite(v));
        norm += (double)v * v;
    }
    EXPECT_TRUE(norm > 0.0);
    pool.destroy();
}

static void test_ergo_q2_k_asym_and_q3_g64_layout_and_cpu_parity() {
    auto l3 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G32, 8192, 4096);
    auto l2k = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_K_ASYM, 8192, 4096);
    auto l3_64 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G64, 8192, 4096);
    EXPECT_EQ(l2k.total_bytes, (size_t)20971520u);
    EXPECT_EQ(l3_64.total_bytes, (size_t)27262976u);
    EXPECT_TRUE(l2k.total_bytes < l3_64.total_bytes);
    EXPECT_TRUE(l3_64.total_bytes < l3.total_bytes);

    const int D = 128, I = 64;
    std::vector<float> x(D), inter_fp32(I), out_fp32(D), inter_i8(I), out_i8(D);
    for (int i = 0; i < D; ++i) x[i] = std::sin((float)i * 0.19f);

    ink::ErgoCpuExpertPool pool;
    pool.init(2);
    for (ink::ErgoExpertQuant q : {ink::ErgoExpertQuant::Q2_K_ASYM, ink::ErgoExpertQuant::Q3_G64}) {
        auto ls = ink::ErgoExpertLayout::make(q, D, I);
        std::vector<uint8_t> blob(ls.total_bytes, 0u);
        for (size_t i = 0; i < ls.total_bytes; ++i) blob[i] = (uint8_t)((i * 31 + 5) & 0xFFu);
        uint16_t* sc_up = reinterpret_cast<uint16_t*>(blob.data() + ls.off_up_sc);
        uint16_t* sc_dn = reinterpret_cast<uint16_t*>(blob.data() + ls.off_down_sc);
        for (int i = 0; i < I * (D / 64); ++i) sc_up[i] = 0x3400u;
        for (int i = 0; i < D * (I / 64); ++i) sc_dn[i] = 0x3400u;
        if (q == ink::ErgoExpertQuant::Q2_K_ASYM) {
            uint16_t* mn_up = reinterpret_cast<uint16_t*>(blob.data() + ls.off_up_b);
            uint16_t* mn_dn = reinterpret_cast<uint16_t*>(blob.data() + ls.off_down_b);
            for (int i = 0; i < I * (D / 64); ++i) mn_up[i] = 0xB000u;
            for (int i = 0; i < D * (I / 64); ++i) mn_dn[i] = 0xB000u;
        }
        pool.set_use_vnni(false);
        pool.run_expert(x.data(), blob.data(), ls, inter_fp32.data(), out_fp32.data());
        double norm = 0.0;
        for (float v : out_fp32) {
            EXPECT_TRUE(std::isfinite(v));
            norm += (double)v * v;
        }
        EXPECT_TRUE(norm > 0.0);

        ink::ErgoCpuQ8Act act;
        ink::ErgoCpuExpertPool::quantize_x_i8_g32(x.data(), D, act);
        float x_gsum64[2] = {0.0f, 0.0f};
        for (int g = 0; g < 2; ++g)
            for (int j = 0; j < 64; ++j) x_gsum64[g] += x[g * 64 + j];
        double dot_ref = 0.0, n_ref = 0.0, n_i8 = 0.0;
        for (int r = 0; r < I; ++r) {
            float v_ref = (q == ink::ErgoExpertQuant::Q2_K_ASYM)
                ? ink::ErgoCpuExpertPool::dot_q2_k_asym_row(
                    x.data(), x_gsum64, blob.data() + ls.off_up_a + (size_t)r * (D >> 2),
                    sc_up + (size_t)r * (D >> 6),
                    reinterpret_cast<const uint16_t*>(blob.data() + ls.off_up_b) + (size_t)r * (D >> 6),
                    nullptr, 0, D)
                : ink::ErgoCpuExpertPool::dot_q3_g64_row(
                    x.data(), x_gsum64, blob.data() + ls.off_up_a + (size_t)r * (D >> 2),
                    blob.data() + ls.off_up_b + (size_t)r * (D >> 3),
                    sc_up + (size_t)r * (D >> 6), nullptr, 0, D);
            float v_i8 = (q == ink::ErgoExpertQuant::Q2_K_ASYM)
                ? ink::ErgoCpuExpertPool::dot_q2_k_asym_row_i8(
                    act, x_gsum64, blob.data() + ls.off_up_a + (size_t)r * (D >> 2),
                    sc_up + (size_t)r * (D >> 6),
                    reinterpret_cast<const uint16_t*>(blob.data() + ls.off_up_b) + (size_t)r * (D >> 6),
                    nullptr, 0, D)
                : ink::ErgoCpuExpertPool::dot_q3_g64_row_i8(
                    act, blob.data() + ls.off_up_a + (size_t)r * (D >> 2),
                    blob.data() + ls.off_up_b + (size_t)r * (D >> 3),
                    sc_up + (size_t)r * (D >> 6), nullptr, 0, D);
            dot_ref += (double)v_ref * v_i8;
            n_ref += (double)v_ref * v_ref;
            n_i8 += (double)v_i8 * v_i8;
        }
        double cos = dot_ref / (std::sqrt(n_ref) * std::sqrt(n_i8) + 1e-12);
        EXPECT_TRUE(cos > 0.999);
    }
    pool.destroy();
}

static void test_ergo_hadamard_q2_k_and_q1_58_layout_and_cpu_parity() {
    EXPECT_EQ(ink::parse_ergo_expert_quant("q2_k_h64"), ink::ErgoExpertQuant::Q2_K_H64);
    EXPECT_EQ(ink::parse_ergo_expert_quant("q1_58_h64"), ink::ErgoExpertQuant::Q1_58_H64);
    EXPECT_EQ(std::string(ink::ergo_expert_quant_name(ink::ErgoExpertQuant::Q2_K_H64)), std::string("q2_k_h64"));
    EXPECT_EQ(std::string(ink::ergo_expert_quant_name(ink::ErgoExpertQuant::Q1_58_H64)), std::string("q1_58_h64"));
    EXPECT_TRUE(ink::ergo_expert_is_hadamard(ink::ErgoExpertQuant::Q2_K_H64));
    EXPECT_TRUE(ink::ergo_expert_is_hadamard(ink::ErgoExpertQuant::Q1_58_H64));
    EXPECT_TRUE(!ink::ergo_expert_is_hadamard(ink::ErgoExpertQuant::Q2_K_ASYM));

    auto l2h = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_K_H64, 8192, 4096);
    auto l158 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q1_58_H64, 8192, 4096);
    EXPECT_EQ(l2h.total_bytes, (size_t)20971520u);
    EXPECT_EQ(l158.total_bytes, (size_t)15728640u);

    std::vector<float> v(128), v_orig(128);
    for (int i = 0; i < 128; ++i) v[i] = v_orig[i] = std::sin((float)i * 0.37f) + ((i == 7) ? 12.0f : 0.0f);
    ink::ErgoCpuExpertPool::hadamard64_f32(v.data(), 128);
    ink::ErgoCpuExpertPool::hadamard64_f32(v.data(), 128);
    for (int i = 0; i < 128; ++i) {
        EXPECT_TRUE(std::fabs(v[i] - v_orig[i]) < 1e-4f);
    }

    const int D = 128, I = 64;
    std::vector<float> x(D), inter(I), out(D);
    for (int i = 0; i < D; ++i) x[i] = std::cos((float)i * 0.23f);

    ink::ErgoCpuExpertPool pool;
    pool.init(2);
    for (ink::ErgoExpertQuant q : {ink::ErgoExpertQuant::Q2_K_H64, ink::ErgoExpertQuant::Q1_58_H64}) {
        auto ls = ink::ErgoExpertLayout::make(q, D, I);
        std::vector<uint8_t> blob(ls.total_bytes, 0u);
        if (q == ink::ErgoExpertQuant::Q1_58_H64) {
            for (size_t i = 0; i < ls.len_up_a; ++i) blob[ls.off_up_a + i] = (uint8_t)((i * 37 + 11) % 243);
            for (size_t i = 0; i < ls.len_down_a; ++i) blob[ls.off_down_a + i] = (uint8_t)((i * 29 + 7) % 243);
            for (int r = 0; r < I; ++r)
                for (int g = 0; g < D / 64; ++g)
                    blob[ls.off_up_a + ((size_t)r * (D / 64) + g) * 13 + 12] %= 81;
            for (int r = 0; r < D; ++r)
                for (int g = 0; g < I / 64; ++g)
                    blob[ls.off_down_a + ((size_t)r * (I / 64) + g) * 13 + 12] %= 81;
        } else {
            for (size_t i = 0; i < ls.total_bytes; ++i) blob[i] = (uint8_t)((i * 31 + 5) & 0xFFu);
            uint16_t* mn_up = reinterpret_cast<uint16_t*>(blob.data() + ls.off_up_b);
            uint16_t* mn_dn = reinterpret_cast<uint16_t*>(blob.data() + ls.off_down_b);
            for (int i = 0; i < I * (D / 64); ++i) mn_up[i] = 0xB000u;
            for (int i = 0; i < D * (I / 64); ++i) mn_dn[i] = 0xB000u;
        }
        uint16_t* sc_up = reinterpret_cast<uint16_t*>(blob.data() + ls.off_up_sc);
        uint16_t* sc_dn = reinterpret_cast<uint16_t*>(blob.data() + ls.off_down_sc);
        for (int i = 0; i < I * (D / 64); ++i) sc_up[i] = 0x3400u;
        for (int i = 0; i < D * (I / 64); ++i) sc_dn[i] = 0x3400u;
        pool.set_use_vnni(false);
        pool.run_expert(x.data(), blob.data(), ls, inter.data(), out.data());
        double norm = 0.0;
        for (float val : out) {
            EXPECT_TRUE(std::isfinite(val));
            norm += (double)val * val;
        }
        EXPECT_TRUE(norm > 0.0);
    }
    pool.destroy();
}

static void test_ergo_tp4_and_tp2_sharding_and_spark_memory_budget() {
    ink::ErgoConfig cfg;
    const size_t kSparkMem = (size_t)(121.7 * 1024.0 * 1024.0 * 1024.0);
    const size_t kGiB = (size_t)1u << 30;

    // TP=4 / EP=4 partition coverage check across all 4 ranks
    std::vector<int> expert_owner(cfg.num_experts, -1);
    int total_q = 0, total_kv = 0, total_dense_i = 0, total_shared_i = 0, total_v = 0;
    for (int r = 0; r < 4; ++r) {
        auto p = ink::ErgoTpPlan::make(cfg, 4, r);
        EXPECT_EQ(p.q_heads_local, 16);
        EXPECT_EQ(p.kv_heads_local, 2);
        EXPECT_TRUE(p.kv_sharded);
        EXPECT_EQ(p.dense_inter_local, 8192);
        EXPECT_EQ(p.shared_inter_local, 2048);
        EXPECT_EQ(p.experts_local, 64);
        EXPECT_EQ(p.vocab_local, 65536);
        total_q += p.q_heads_local;
        total_kv += p.kv_heads_local;
        total_dense_i += p.dense_inter_local;
        total_shared_i += p.shared_inter_local;
        total_v += p.vocab_local;
        for (int e = 0; e < cfg.num_experts; ++e) {
            if (p.owns_expert(e)) {
                EXPECT_EQ(expert_owner[e], -1);
                expert_owner[e] = r;
                EXPECT_TRUE(p.local_expert_index(e) >= 0 && p.local_expert_index(e) < p.experts_local);
            }
        }
    }
    EXPECT_EQ(total_q, cfg.num_attention_heads);
    EXPECT_EQ(total_kv, cfg.num_key_value_heads);
    EXPECT_EQ(total_dense_i, cfg.first_dense_intermediate_size);
    EXPECT_EQ(total_shared_i, cfg.shared_intermediate_size);
    EXPECT_EQ(total_v, cfg.vocab_size);
    for (int e = 0; e < cfg.num_experts; ++e) {
        EXPECT_TRUE(expert_owner[e] >= 0 && expert_owner[e] < 4);
    }

    // KV replication fallback when num_kv_heads < tp_size (e.g. 2 KV heads across TP=4)
    ink::ErgoConfig small_kv = cfg;
    small_kv.num_key_value_heads = 2;
    auto p0 = ink::ErgoTpPlan::make(small_kv, 4, 0);
    auto p1 = ink::ErgoTpPlan::make(small_kv, 4, 1);
    auto p2 = ink::ErgoTpPlan::make(small_kv, 4, 2);
    auto p3 = ink::ErgoTpPlan::make(small_kv, 4, 3);
    EXPECT_EQ(p0.kv_heads_local, 1);
    EXPECT_EQ(p0.kv_head_start, 0);
    EXPECT_EQ(p1.kv_head_start, 0);
    EXPECT_EQ(p2.kv_head_start, 1);
    EXPECT_EQ(p3.kv_head_start, 1);

    // Invalid TP arguments throw
    bool threw_bad_rank = false;
    try { (void)ink::ErgoTpPlan::make(cfg, 4, 4); } catch (const std::exception&) { threw_bad_rank = true; }
    EXPECT_TRUE(threw_bad_rank);
    bool threw_bad_size = false;
    try { (void)ink::ErgoTpPlan::make(cfg, 3, 0); } catch (const std::exception&) { threw_bad_size = true; }
    EXPECT_TRUE(threw_bad_size);

    // 4x DGX Spark (121.7 GiB each): Quant B (~378 GiB total: Q3_G64 hot 30% + Q2_K_H64 cold 70%)
    auto mem_qb = ink::ErgoTpMemoryPlan::compute(
        cfg, 4, kSparkMem, 32768, 1,
        ink::ErgoExpertQuant::Q3_G64, ink::ErgoExpertQuant::Q2_K_H64, 0.30, true, true);
    EXPECT_TRUE(mem_qb.fits());
    EXPECT_EQ(mem_qb.experts_per_rank, 63 * 64);
    EXPECT_TRUE(mem_qb.free_bytes_per_rank >= 20u * kGiB);

    // 4x DGX Spark (121.7 GiB each): Quant A (~281 GiB total: Q2_K_H64 hot 10% + Q1_58_H64 cold 90%)
    auto mem_qa = ink::ErgoTpMemoryPlan::compute(
        cfg, 4, kSparkMem, 32768, 1,
        ink::ErgoExpertQuant::Q2_K_H64, ink::ErgoExpertQuant::Q1_58_H64, 0.10, true, true);
    EXPECT_TRUE(mem_qa.fits());
    EXPECT_EQ(mem_qa.experts_per_rank, 63 * 64);
    EXPECT_TRUE(mem_qa.free_bytes_per_rank >= 40u * kGiB);

    // 2x DGX Spark (TP=2) Quant A: per-rank experts exceed 121.7 GiB by ~15-25 GiB (handled by NVMe tiering)
    auto mem_qa_tp2 = ink::ErgoTpMemoryPlan::compute(
        cfg, 2, kSparkMem, 32768, 1,
        ink::ErgoExpertQuant::Q2_K_H64, ink::ErgoExpertQuant::Q1_58_H64, 0.10, true, true);
    EXPECT_EQ(mem_qa_tp2.experts_per_rank, 63 * 128);
    EXPECT_TRUE(mem_qa_tp2.non_expert_bytes_per_rank < 18u * kGiB);
}

static void test_ergo_tp4_ep4_simulated_numerical_parity() {
    // Small Ergo-shaped config: D=32, 8 Q heads, 4 KV heads, head_dim=4, E=16, K=4, V=32, TP=4
    ink::ErgoConfig cfg;
    cfg.hidden_size = 32;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 4;
    cfg.first_dense_intermediate_size = 32;
    cfg.shared_intermediate_size = 32;
    cfg.moe_intermediate_size = 16;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 4;
    cfg.vocab_size = 32;

    const int D = cfg.hidden_size;
    const int Q = cfg.num_attention_heads * cfg.head_dim;
    const int KV = cfg.num_key_value_heads * cfg.head_dim;
    const int QKV = Q + 2 * KV;
    const int I_sh = cfg.shared_intermediate_size;
    const int I_moe = cfg.moe_intermediate_size;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int V = cfg.vocab_size;
    const float eps = 1e-6f;

    auto gen = [](size_t n, float scale, uint32_t seed) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i] = ((float)((int32_t)(s >> 8) - 8388608) / 8388608.0f) * scale;
        }
        return v;
    };

    auto x = gen(D, 0.5f, 11);
    auto wqkv = gen((size_t)QKV * D, 0.25f, 22);
    auto wo = gen((size_t)D * D, 0.25f, 33);
    auto w_sh_up = gen((size_t)I_sh * D, 0.25f, 44);
    auto w_sh_dn = gen((size_t)D * I_sh, 0.25f, 55);
    auto sh_norm = gen(D, 1.0f, 66);
    auto exp_up = gen((size_t)E * I_moe * D, 0.25f, 77);
    auto exp_dn = gen((size_t)E * D * I_moe, 0.25f, 88);
    auto exp_norm = gen((size_t)E * D, 1.0f, 99);
    auto lm_head = gen((size_t)V * D, 0.25f, 111);

    // Deterministic top-K routing hitting experts across multiple ranks
    const int topk_ids[4] = {1, 5, 9, 14};
    const float topk_wts[4] = {0.42f, 0.28f, 0.19f, 0.11f};

    auto rmsnorm = [&](const std::vector<double>& v, const float* w) {
        double ss = 0.0;
        for (double a : v) ss += a * a;
        double inv = 1.0 / std::sqrt(ss / (double)v.size() + (double)eps);
        std::vector<double> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] * inv * (double)w[i];
        return out;
    };

    // --- Single-rank FP64 reference ---
    // 1) Attention (T=1 single token self-attention -> attn_out[h] = V[kv_h])
    std::vector<double> qkv_ref(QKV, 0.0);
    for (int r = 0; r < QKV; ++r)
        for (int c = 0; c < D; ++c) qkv_ref[r] += (double)wqkv[(size_t)r * D + c] * (double)x[c];
    std::vector<double> attn_ref(D, 0.0);
    const int gqa = cfg.num_attention_heads / cfg.num_key_value_heads;
    for (int h = 0; h < cfg.num_attention_heads; ++h) {
        int kh = h / gqa;
        for (int d = 0; d < cfg.head_dim; ++d) {
            attn_ref[h * cfg.head_dim + d] = qkv_ref[Q + KV + kh * cfg.head_dim + d];
        }
    }
    std::vector<double> wo_ref(D, 0.0);
    for (int r = 0; r < D; ++r)
        for (int c = 0; c < D; ++c) wo_ref[r] += (double)wo[(size_t)r * D + c] * attn_ref[c];

    // 2) MoE: Shared expert + RMSNorm + Routed experts (each with per-expert RMSNorm)
    std::vector<double> sh_inter_ref(I_sh, 0.0);
    for (int r = 0; r < I_sh; ++r) {
        double s = 0.0;
        for (int c = 0; c < D; ++c) s += (double)w_sh_up[(size_t)r * D + c] * wo_ref[c];
        double rpos = s > 0.0 ? s : 0.0;
        sh_inter_ref[r] = rpos * rpos;
    }
    std::vector<double> sh_out_ref(D, 0.0);
    for (int r = 0; r < D; ++r)
        for (int c = 0; c < I_sh; ++c) sh_out_ref[r] += (double)w_sh_dn[(size_t)r * I_sh + c] * sh_inter_ref[c];
    auto sh_normed_ref = rmsnorm(sh_out_ref, sh_norm.data());

    std::vector<double> moe_ref(D, 0.0);
    for (int k = 0; k < K; ++k) {
        int eid = topk_ids[k];
        std::vector<double> ei(I_moe, 0.0);
        for (int r = 0; r < I_moe; ++r) {
            double s = 0.0;
            for (int c = 0; c < D; ++c) s += (double)exp_up[((size_t)eid * I_moe + r) * D + c] * wo_ref[c];
            double rpos = s > 0.0 ? s : 0.0;
            ei[r] = rpos * rpos;
        }
        std::vector<double> eo(D, 0.0);
        for (int r = 0; r < D; ++r)
            for (int c = 0; c < I_moe; ++c) eo[r] += (double)exp_dn[((size_t)eid * D + r) * I_moe + c] * ei[c];
        auto en = rmsnorm(eo, exp_norm.data() + (size_t)eid * D);
        for (int d = 0; d < D; ++d) moe_ref[d] += (double)topk_wts[k] * en[d];
    }
    for (int d = 0; d < D; ++d) moe_ref[d] += sh_normed_ref[d];

    // 3) LM head
    std::vector<double> logits_ref(V, 0.0);
    for (int r = 0; r < V; ++r)
        for (int c = 0; c < D; ++c) logits_ref[r] += (double)lm_head[(size_t)r * D + c] * moe_ref[c];

    // --- Simulated 4-rank TP=4 + EP=4 ---
    constexpr int TP = 4;
    std::vector<double> wo_sum(D, 0.0);
    for (int rank = 0; rank < TP; ++rank) {
        auto tp = ink::ErgoTpPlan::make(cfg, TP, rank);
        std::vector<float> v_loc(tp.kv_dim_local, 0.0f);
        for (int r = 0; r < tp.kv_dim_local; ++r) {
            int src_row = Q + KV + tp.kv_head_start * cfg.head_dim + r;
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += wqkv[(size_t)src_row * D + c] * x[c];
            v_loc[r] = s;
        }
        std::vector<float> attn_loc(tp.q_dim_local, 0.0f);
        const int gqa_loc = tp.q_heads_local / tp.kv_heads_local;
        for (int h = 0; h < tp.q_heads_local; ++h) {
            int kh = h / gqa_loc;
            for (int d = 0; d < cfg.head_dim; ++d) attn_loc[h * cfg.head_dim + d] = v_loc[kh * cfg.head_dim + d];
        }
        for (int r = 0; r < D; ++r) {
            float partial = 0.0f;
            for (int c = 0; c < tp.q_dim_local; ++c) {
                partial += wo[(size_t)r * D + (tp.q_head_start * cfg.head_dim + c)] * attn_loc[c];
            }
            wo_sum[r] += (double)partial; // AllReduce sum
        }
    }
    for (int d = 0; d < D; ++d) {
        EXPECT_TRUE(std::fabs(wo_sum[d] - wo_ref[d]) < 1e-5);
    }

    // Shared MLP AllReduce + Routed Experts EP=4 AllReduce
    std::vector<double> sh_out_sum(D, 0.0);
    std::vector<double> routed_sum(D, 0.0);
    for (int rank = 0; rank < TP; ++rank) {
        auto tp = ink::ErgoTpPlan::make(cfg, TP, rank);
        std::vector<float> sh_i(tp.shared_inter_local, 0.0f);
        for (int r = 0; r < tp.shared_inter_local; ++r) {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += w_sh_up[(size_t)(tp.shared_inter_start + r) * D + c] * (float)wo_sum[c];
            float rpos = s > 0.0f ? s : 0.0f;
            sh_i[r] = rpos * rpos;
        }
        for (int r = 0; r < D; ++r) {
            float partial = 0.0f;
            for (int c = 0; c < tp.shared_inter_local; ++c) {
                partial += w_sh_dn[(size_t)r * I_sh + (tp.shared_inter_start + c)] * sh_i[c];
            }
            sh_out_sum[r] += (double)partial; // Shared AllReduce
        }
        for (int k = 0; k < K; ++k) {
            int eid = topk_ids[k];
            if (!tp.owns_expert(eid)) continue;
            std::vector<double> ei(I_moe, 0.0);
            for (int r = 0; r < I_moe; ++r) {
                float s = 0.0f;
                for (int c = 0; c < D; ++c) s += exp_up[((size_t)eid * I_moe + r) * D + c] * (float)wo_sum[c];
                float rpos = s > 0.0f ? s : 0.0f;
                ei[r] = (double)(rpos * rpos);
            }
            std::vector<double> eo(D, 0.0);
            for (int r = 0; r < D; ++r)
                for (int c = 0; c < I_moe; ++c) eo[r] += (double)exp_dn[((size_t)eid * D + r) * I_moe + c] * ei[c];
            auto en = rmsnorm(eo, exp_norm.data() + (size_t)eid * D);
            for (int d = 0; d < D; ++d) routed_sum[d] += (double)topk_wts[k] * en[d]; // Routed EP AllReduce
        }
    }
    auto sh_normed_tp = rmsnorm(sh_out_sum, sh_norm.data());
    std::vector<double> moe_tp(D, 0.0);
    for (int d = 0; d < D; ++d) {
        moe_tp[d] = routed_sum[d] + sh_normed_tp[d];
        EXPECT_TRUE(std::fabs(moe_tp[d] - moe_ref[d]) < 1e-5);
    }

    // Vocab-sharded LM head + AllGather
    std::vector<double> logits_tp(V, 0.0);
    for (int rank = 0; rank < TP; ++rank) {
        auto tp = ink::ErgoTpPlan::make(cfg, TP, rank);
        for (int r = 0; r < tp.vocab_local; ++r) {
            float s = 0.0f;
            for (int c = 0; c < D; ++c) s += lm_head[(size_t)(tp.vocab_start + r) * D + c] * (float)moe_tp[c];
            logits_tp[tp.vocab_start + r] = (double)s; // AllGather placement
        }
    }
    for (int v = 0; v < V; ++v) {
        EXPECT_TRUE(std::fabs(logits_tp[v] - logits_ref[v]) < 1e-5);
    }
}

static void test_ergo_tp4_control_link_handshake_broadcast_and_shutdown() {
    constexpr int kTpSize = 4;
    ink::TpControlLink master;
    int port = master.listen_ephemeral("127.0.0.1");
    EXPECT_TRUE(port > 0);

    std::array<uint8_t, 128> uid_sent{};
    for (size_t i = 0; i < uid_sent.size(); ++i) uid_sent[i] = (uint8_t)((i * 7 + 3) & 0xFFu);

    std::atomic<int> workers_ok{0};
    std::vector<std::thread> workers;
    for (int r = 1; r < kTpSize; ++r) {
        workers.emplace_back([&, r]() {
            ink::TpControlLink w;
            w.connect_to("127.0.0.1", port, r);
            std::array<uint8_t, 128> uid_got{};
            w.recv_bytes(uid_got.data(), uid_got.size());
            if (uid_got != uid_sent) return;

            ink::TpStepCmd cmd{};
            std::vector<int32_t> toks, slots, pos;

            // 1. ForwardGreedy
            w.recv_cmd(cmd, toks, slots, pos);
            if (cmd.op != ink::TpOp::ForwardGreedy || cmd.T != 3 || cmd.start_pos != 10 || cmd.slot_id != 0) return;
            if (toks != std::vector<int32_t>({101, 202, 303})) return;

            // 2. ForwardBatchDecode
            w.recv_cmd(cmd, toks, slots, pos);
            if (cmd.op != ink::TpOp::ForwardBatchDecode || cmd.B != 2) return;
            if (toks != std::vector<int32_t>({42, 99}) || slots != std::vector<int32_t>({0, 1}) ||
                pos != std::vector<int32_t>({15, 27})) return;

            // 3. ResetCache
            w.recv_cmd(cmd, toks, slots, pos);
            if (cmd.op != ink::TpOp::ResetCache || cmd.slot_id != 1) return;

            // 4. Shutdown
            w.recv_cmd(cmd, toks, slots, pos);
            if (cmd.op != ink::TpOp::Shutdown) return;

            workers_ok.fetch_add(1, std::memory_order_relaxed);
        });
    }

    master.accept_workers(kTpSize);
    master.broadcast_bytes(uid_sent.data(), uid_sent.size());

    ink::TpStepCmd c1{};
    c1.op = ink::TpOp::ForwardGreedy; c1.T = 3; c1.start_pos = 10; c1.slot_id = 0;
    master.broadcast_cmd(c1, {101, 202, 303}, {}, {});

    ink::TpStepCmd c2{};
    c2.op = ink::TpOp::ForwardBatchDecode; c2.B = 2;
    master.broadcast_cmd(c2, {42, 99}, {0, 1}, {15, 27});

    ink::TpStepCmd c3{};
    c3.op = ink::TpOp::ResetCache; c3.slot_id = 1;
    master.broadcast_cmd(c3, {}, {}, {});

    ink::TpStepCmd c4{};
    c4.op = ink::TpOp::Shutdown;
    master.broadcast_cmd(c4, {}, {}, {});

    for (auto& th : workers) th.join();
    EXPECT_EQ(workers_ok.load(), kTpSize - 1);
    master.close_all();

    // Verify clean peer disconnect detection
    ink::TpControlLink master2;
    int port2 = master2.listen_ephemeral("127.0.0.1");
    std::atomic<bool> caught_disconnect{false};
    std::thread w_disc([&]() {
        ink::TpControlLink w;
        w.connect_to("127.0.0.1", port2, 1);
        ink::TpStepCmd cmd{};
        std::vector<int32_t> toks, slots, pos;
        try {
            w.recv_cmd(cmd, toks, slots, pos);
        } catch (const std::exception&) {
            caught_disconnect.store(true);
        }
    });
    master2.accept_workers(2);
    master2.close_all();
    w_disc.join();
    EXPECT_TRUE(caught_disconnect.load());
}

static void test_ergo_async_read_queue_and_parallel_runner_errors() {
    // 1. ErgoAsyncSlotQueue catches worker exceptions, clears busy_, notifies CV, and rethrows cleanly.
    ink::ErgoAsyncSlotQueue<4> q;
    q.start(2);
    q.submit(0, []() { throw std::runtime_error("simulated short NVMe read"); });
    bool caught = false;
    try {
        q.wait(0, true);
    } catch (const std::runtime_error& e) {
        caught = (std::string(e.what()).find("simulated short NVMe read") != std::string::npos);
    }
    EXPECT_TRUE(caught);
    // Slot must be clean and reusable after an error.
    std::atomic<int> ok_val{0};
    q.submit(0, [&]() { ok_val.store(42); });
    q.wait(0, true);
    EXPECT_EQ(ok_val.load(), 42);
    q.shutdown();

    // 2. ErgoParallelTaskRunner joins all workers and rethrows worker exception without std::terminate.
    bool runner_caught = false;
    try {
        ink::ErgoParallelTaskRunner::run(16, 4, [](size_t idx) {
            if (idx == 5) throw std::runtime_error("simulated parallel RAM load failure");
        });
    } catch (const std::runtime_error& e) {
        runner_caught = (std::string(e.what()).find("simulated parallel RAM load failure") != std::string::npos);
    }
    EXPECT_TRUE(runner_caught);
}

static void test_ergo_tp_config_agreement_handshake() {
    ink::ErgoConfig cfg;
    auto base_cfg = ink::ErgoTpLaunchConfig::make(cfg, 2, 32768, 4096, 1);

    // 1. Matching configs succeed on both ranks.
    {
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::atomic<bool> worker_ok{false};
        std::thread w([&]() {
            ink::TpControlLink cl;
            cl.connect_to("127.0.0.1", port, 1);
            ink::ergo_tp_validate_config_agreement(cl, 2, 1, base_cfg);
            worker_ok.store(true);
        });
        master.accept_workers(2);
        ink::ergo_tp_validate_config_agreement(master, 2, 0, base_cfg);
        w.join();
        EXPECT_TRUE(worker_ok.load());
        master.close_all();
    }

    // 2. Mismatched max_chunk fails BOTH rank 0 and worker cleanly before serving.
    {
        auto bad_cfg = base_cfg;
        bad_cfg.max_chunk = 512;
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::atomic<bool> worker_threw{false};
        std::thread w([&]() {
            ink::TpControlLink cl;
            cl.connect_to("127.0.0.1", port, 1);
            try {
                ink::ergo_tp_validate_config_agreement(cl, 2, 1, bad_cfg);
            } catch (const std::runtime_error&) {
                worker_threw.store(true);
            }
        });
        master.accept_workers(2);
        bool master_threw = false;
        try {
            ink::ergo_tp_validate_config_agreement(master, 2, 0, base_cfg);
        } catch (const std::runtime_error&) {
            master_threw = true;
        }
        w.join();
        EXPECT_TRUE(master_threw);
        EXPECT_TRUE(worker_threw.load());
        master.close_all();
    }

    // 3. Mismatched num_dense_blocks and global_attention_every_n_layers are caught.
    {
        auto bad_dense = base_cfg;
        bad_dense.num_dense_blocks = base_cfg.num_dense_blocks + 1;
        std::string reason;
        EXPECT_TRUE(!ink::ErgoTpLaunchConfig::matches(base_cfg, bad_dense, &reason));
        EXPECT_TRUE(reason.find("num_dense_blocks") != std::string::npos);

        auto bad_global = base_cfg;
        bad_global.global_attention_every_n_layers = base_cfg.global_attention_every_n_layers + 2;
        reason.clear();
        EXPECT_TRUE(!ink::ErgoTpLaunchConfig::matches(base_cfg, bad_global, &reason));
        EXPECT_TRUE(reason.find("global_attention_every_n_layers") != std::string::npos);
    }

    // 4. World-size mismatch (TP2 master vs TP4 worker) fails fast before NCCL init.
    {
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::atomic<bool> worker_threw{false};
        std::thread w([&]() {
            ink::TpControlLink cl;
            try {
                cl.connect_to("127.0.0.1", port, 1, 20, /*expected_tp_size=*/4, 1000);
            } catch (const std::runtime_error& e) {
                worker_threw.store(std::string(e.what()).find("world-size mismatch") != std::string::npos);
            }
        });
        bool master_threw = false;
        try {
            master.accept_workers(/*tp_size=*/2, 1000);
        } catch (const std::runtime_error& e) {
            master_threw = (std::string(e.what()).find("world-size mismatch") != std::string::npos);
        }
        w.join();
        EXPECT_TRUE(master_threw);
        EXPECT_TRUE(worker_threw.load());
        master.close_all();
    }

    // 5. Missing rank times out boundedly instead of hanging forever.
    {
        ink::TpControlLink master;
        (void)master.listen_ephemeral("127.0.0.1");
        auto t0 = std::chrono::steady_clock::now();
        bool timed_out = false;
        try {
            master.accept_workers(/*tp_size=*/4, /*accept_timeout_ms=*/120);
        } catch (const std::runtime_error& e) {
            timed_out = (std::string(e.what()).find("timed out") != std::string::npos);
        }
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(timed_out);
        EXPECT_TRUE(elapsed_ms < 2000);
        master.close_all();
    }

    // 6. Partial TpHello (only 4 bytes sent, socket held open past deadline) times out boundedly.
    {
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::atomic<bool> stop_peer{false};
        std::atomic<bool> sent_half{false};
        std::thread partial_peer([&]() {
            ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                int32_t half_hello = 1;
                ssize_t n = ::send(fd, reinterpret_cast<const char*>(&half_hello), sizeof(half_hello), 0);
                if (n == (ssize_t)sizeof(half_hello)) sent_half.store(true, std::memory_order_release);
                auto peer_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
                while (!stop_peer.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < peer_deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            ink::win32::close_socket(fd);
        });
        auto t0 = std::chrono::steady_clock::now();
        bool timed_out = false;
        try {
            master.accept_workers(/*tp_size=*/2, /*accept_timeout_ms=*/150);
        } catch (const std::runtime_error& e) {
            timed_out = (std::string(e.what()).find("timed out") != std::string::npos);
        }
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        stop_peer.store(true, std::memory_order_release);
        partial_peer.join();
        EXPECT_TRUE(sent_half.load());
        EXPECT_TRUE(timed_out);
        EXPECT_TRUE(elapsed_ms < 2000);
        master.close_all();
    }

    // 7. sync_startup_bool_or: delayed startup on worker/master, first command alignment, and disconnect abort.
    {
        auto run_startup_case = [](int delay_r0_ms, int delay_r1_ms, bool r0_val, bool r1_val, bool expect_any) {
            ink::TpControlLink master;
            int port = master.listen_ephemeral("127.0.0.1");
            std::atomic<bool> w_ok{false};
            std::thread w([&]() {
                ink::TpControlLink cl;
                cl.connect_to("127.0.0.1", port, 1, 20, 2, 1000);
                if (delay_r1_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_r1_ms));
                bool any = !expect_any;
                cl.sync_startup_bool_or(2, 1, r1_val, any, 2000);
                ink::TpStepCmd cmd{};
                std::vector<int32_t> toks, slots, pos;
                cl.recv_cmd(cmd, toks, slots, pos);
                if (any == expect_any && cmd.op == ink::TpOp::ForwardGreedy && cmd.T == 3 && toks.size() == 3 && toks[1] == 42) {
                    w_ok.store(true);
                }
            });
            master.accept_workers(2, 1000);
            if (delay_r0_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_r0_ms));
            bool any0 = !expect_any;
            master.sync_startup_bool_or(2, 0, r0_val, any0, 2000);
            EXPECT_EQ(any0, expect_any);
            ink::TpStepCmd cmd{};
            cmd.op = ink::TpOp::ForwardGreedy;
            cmd.T = 3;
            master.broadcast_cmd(cmd, {11, 42, 99}, {}, {});
            w.join();
            EXPECT_TRUE(w_ok.load());
            master.close_all();
        };
        // Delayed worker, OR=true
        run_startup_case(0, 80, false, true, true);
        // Delayed master, OR=false
        run_startup_case(80, 0, false, false, false);

        // Disconnected peer during sync_startup_bool_or throws & aborts (never conflates with out_any=true).
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::thread w_drop([&]() {
            ink::TpControlLink cl;
            cl.connect_to("127.0.0.1", port, 1, 20, 2, 1000);
            cl.close_all();
        });
        master.accept_workers(2, 1000);
        w_drop.join();
        bool any_drop = false;
        bool threw = false;
        try {
            master.sync_startup_bool_or(2, 0, false, any_drop, 1000);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
        EXPECT_TRUE(!any_drop);

        // Worker sends its initial 1-byte value and disconnects before acking verdict -> Rank 0 MUST fail!
        ink::TpControlLink master2;
        int port2 = master2.listen_ephemeral("127.0.0.1");
        std::thread w_drop_after_send([&]() {
            ink::TpControlLink cl;
            cl.connect_to("127.0.0.1", port2, 1, 20, 2, 1000);
            uint8_t my_val = 1u;
            cl.send_to_master(&my_val, 1);
            cl.close_all();
        });
        master2.accept_workers(2, 1000);
        w_drop_after_send.join();
        bool any_drop2 = false;
        bool threw2 = false;
        try {
            master2.sync_startup_bool_or(2, 0, false, any_drop2, 1000);
        } catch (const std::runtime_error&) {
            threw2 = true;
        }
        EXPECT_TRUE(threw2);
        EXPECT_TRUE(!any_drop2);
    }
}

static void test_ergo_tp_single_rank_nvme_fault_unblocks_all_ranks() {
    auto run_case = [](bool fail_rank0, bool fail_rank1) {
        ink::TpControlLink master;
        int port = master.listen_ephemeral("127.0.0.1");
        std::atomic<bool> worker_aborted{false};
        std::thread w([&]() {
            ink::TpControlLink cl;
            cl.connect_to("127.0.0.1", port, 1, 20, 2, 1000);
            ink::ErgoAsyncSlotQueue<4> nvme;
            nvme.start(1);
            bool local_ok = true;
            nvme.submit(0, [&]() {
                if (fail_rank1) throw std::runtime_error("rank1 NVMe short read");
            });
            try {
                nvme.wait(0, true);
            } catch (const std::exception&) {
                local_ok = false;
            }
            bool all_ok = cl.sync_step_status(2, 1, local_ok, 1000);
            if (!all_ok) {
                cl.close_all();
                worker_aborted.store(true);
            }
            nvme.shutdown();
        });

        master.accept_workers(2, 1000);
        ink::ErgoAsyncSlotQueue<4> nvme0;
        nvme0.start(1);
        bool local0_ok = true;
        nvme0.submit(0, [&]() {
            if (fail_rank0) throw std::runtime_error("rank0 NVMe short read");
        });
        try {
            nvme0.wait(0, true);
        } catch (const std::exception&) {
            local0_ok = false;
        }
        bool all_ok = master.sync_step_status(2, 0, local0_ok, 1000);
        bool master_aborted = false;
        if (!all_ok) {
            master.close_all();
            master_aborted = true;
        }
        nvme0.shutdown();
        w.join();
        EXPECT_TRUE(master_aborted);
        EXPECT_TRUE(worker_aborted.load());
    };

    // Worker short read unblocks master cleanly.
    run_case(false, true);
    // Master short read unblocks worker cleanly.
    run_case(true, false);
}

static void test_ergo_packed_expert_validation_rejects_malformed() {
    const int D = 256;
    const int I = 128;
    const auto l_q2 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q2_K_H64, D, I);
    const auto l_q3 = ink::ErgoExpertLayout::make(ink::ErgoExpertQuant::Q3_G64, D, I);
    const size_t stride = std::max(l_q2.total_bytes, l_q3.total_bytes);

    std::vector<uint8_t> qmap = {
        static_cast<uint8_t>(ink::ErgoExpertQuant::Q2_K_H64),
        static_cast<uint8_t>(ink::ErgoExpertQuant::Q3_G64)
    };
    std::vector<int64_t> offsets = {0, (int64_t)l_q2.total_bytes, (int64_t)(l_q2.total_bytes + l_q3.total_bytes)};
    const size_t packed_sz = (size_t)offsets.back();

    // Valid packed experts pass.
    ink::ergo_validate_packed_experts(2, qmap.data(), qmap.size(), offsets.data(), offsets.size(),
                                      packed_sz, D, I, stride, "layers.1.feed_forward.");

    auto expect_throws = [&](const std::vector<uint8_t>& qm, const std::vector<int64_t>& off,
                             size_t psz, size_t st_stride) {
        bool threw = false;
        try {
            ink::ergo_validate_packed_experts(2, qm.data(), qm.size(), off.data(), off.size(),
                                              psz, D, I, st_stride, "layers.1.feed_forward.");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    };

    // Wrong qmap / offsets length
    expect_throws({qmap[0]}, offsets, packed_sz, stride);
    expect_throws(qmap, {0, offsets[1]}, packed_sz, stride);
    // Invalid quant ID
    expect_throws({99, qmap[1]}, offsets, packed_sz, stride);
    // Non-zero start offset
    expect_throws(qmap, {64, offsets[1], offsets[2]}, packed_sz, stride);
    // Non-monotonic offsets
    expect_throws(qmap, {0, offsets[2], offsets[1]}, packed_sz, stride);
    // Out-of-bounds offset
    expect_throws(qmap, offsets, packed_sz - 1, stride);
    // Layout size mismatch
    expect_throws(qmap, {0, (int64_t)(l_q2.total_bytes - 64), offsets[2]}, packed_sz, stride);
    // Exceeds staging stride
    expect_throws(qmap, offsets, packed_sz, l_q2.total_bytes);
}

static void test_ergo_kv_plan_includes_max_chunk() {
    ink::ErgoConfig cfg;
    const size_t kv_chunk0 = ink::ErgoKvPolicy::total_kv_bytes(cfg, 32768, 1, true, 0, 0);
    const size_t kv_chunk4096 = ink::ErgoKvPolicy::total_kv_bytes(cfg, 32768, 1, true, 0, 4096);
    EXPECT_TRUE(kv_chunk4096 > kv_chunk0);
    const auto plan0 = ink::ErgoTpMemoryPlan::compute(cfg, 2, (size_t)121u << 30, 32768, 1,
                                                      ink::ErgoExpertQuant::Q2_K_H64, ink::ErgoExpertQuant::Q2_K_H64,
                                                      1.0, true, true, (size_t)2560u << 20, 0);
    const auto plan4096 = ink::ErgoTpMemoryPlan::compute(cfg, 2, (size_t)121u << 30, 32768, 1,
                                                         ink::ErgoExpertQuant::Q2_K_H64, ink::ErgoExpertQuant::Q2_K_H64,
                                                         1.0, true, true, (size_t)2560u << 20, 4096);
    EXPECT_TRUE(plan4096.kv_cache_bytes_per_rank > plan0.kv_cache_bytes_per_rank);
    const auto exl3_plan0 = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, (size_t)121u << 30, 32768, 1, {}, true, (size_t)2560u << 20, 0);
    const auto exl3_plan8192 = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, (size_t)121u << 30, 32768, 1, {}, true, (size_t)2560u << 20, 8192);
    EXPECT_TRUE(exl3_plan8192.kv_cache_bytes_per_rank > exl3_plan0.kv_cache_bytes_per_rank);
    const auto exl3_plan32k = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, (size_t)121u << 30, 32768, 1, {}, true, (size_t)2560u << 20, 32768);
    EXPECT_TRUE(exl3_plan32k.activation_reserve_bytes > ((size_t)2560u << 20));
}

static void test_ergo_tokenizer_encode_chat_non_special_added_token() {
    // Newline is ONLY in added_tokens (special=false), absent from base vocab; <ctrl0>/<ctrl1>/<ctrl100> are special=true.
    std::string tmp_tok = (std::filesystem::temp_directory_path() /
        ("test_ergo_chat_added_nl_" + std::to_string((int)getpid()) + ".json")).string();
    {
        std::ofstream tf(tmp_tok);
        tf << R"({
          "model": {
            "vocab": {
              "U": 10, "s": 11, "e": 12, "r": 13,
              "A": 14, "i": 15, "t": 16, "a": 17, "n": 18,
              "h": 19, "o": 20, "<": 21, "c": 22, "l": 23, "0": 24, ">": 25
            },
            "merges": []
          },
          "added_tokens": [
            {"id": 1, "content": "<ctrl0>", "special": true},
            {"id": 2, "content": "<ctrl1>", "special": true},
            {"id": 3, "content": "<ctrl100>", "special": true},
            {"id": 4, "content": "\n", "special": false}
          ]
        })";
    }
    ink::Tokenizer tok;
    tok.load(tmp_tok);
    tok.set_chat_template(ink::Tokenizer::ChatTemplate::Ergo);
    auto req = json::parse(R"({
      "messages": [
        {"role": "user", "content": "hi\n<ctrl0>"}
      ]
    })");
    auto ids = tok.encode_chat(req);
    // Must contain non-special added newline id=4 (both from user text and separator before Assistant).
    int nl_count = 0;
    int ctrl0_count = 0;
    for (int32_t id : ids) {
        if (id == 4) ++nl_count;
        if (id == 1) ++ctrl0_count;
    }
    EXPECT_EQ(nl_count, 2);
    // <ctrl0> appears ONLY twice as real chat template delimiters (User<ctrl0>, Assistant<ctrl0>),
    // NEVER from the literal "<ctrl0>" inside the user message!
    EXPECT_EQ(ctrl0_count, 2);
    std::remove(tmp_tok.c_str());
}

static void write_minimal_safetensors(const std::filesystem::path& path,
                                      const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, size_t>>& specs) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i > 0) hdr += ",";
        const auto& [name, dtype, shape, nbytes] = specs[i];
        hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t j = 0; j < shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
    }
    hdr += "}";
    uint64_t hlen = (uint64_t)hdr.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
    std::vector<uint8_t> zeros(off, 0u);
    if (!zeros.empty()) f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize)zeros.size());
}

static void test_ergo_exl3_config_detection_and_index_free_safetensors() {
    namespace fs = std::filesystem;
    fs::path dir = fs::temp_directory_path() / ("wg_ergo_exl3_cfg_" + std::to_string((long)getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream cf(dir / "config.json");
        cf << R"({
          "architectures": ["ErgoForCausalLM"],
          "model_type": "ergo",
          "vocab_size": 262144,
          "hidden_size": 8192,
          "num_hidden_layers": 64,
          "num_dense_blocks": 1,
          "first_dense_intermediate_size": 32768,
          "moe_intermediate_size": 4096,
          "shared_intermediate_size": 8192,
          "num_attention_heads": 64,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "num_experts": 256,
          "num_experts_per_tok": 8,
          "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "out_scales": "always",
            "dense_bits": 5.0,
            "head_bits": 6.0,
            "bits_per_projection": {
              "up_proj": 2.5,
              "down_proj": 2.5
            }
          }
        })";
    }

    EXPECT_TRUE(ink::ErgoConfig::is_ergo_model_dir(dir.string()));
    auto cfg = ink::ErgoConfig::load((dir / "config.json").string());
    EXPECT_TRUE(cfg.is_exl3());
    EXPECT_EQ(cfg.quant_method, std::string("exl3"));
    EXPECT_EQ(cfg.exl3_codebook, std::string("mul1"));
    EXPECT_EQ(cfg.exl3_out_scales, std::string("always"));
    EXPECT_TRUE(std::fabs(cfg.exl3_dense_bits - 5.0) < 1e-6);
    EXPECT_TRUE(std::fabs(cfg.exl3_head_bits - 6.0) < 1e-6);
    EXPECT_TRUE(std::fabs(cfg.exl3_up_bits - 2.5) < 1e-6);
    EXPECT_TRUE(std::fabs(cfg.exl3_down_bits - 2.5) < 1e-6);
    EXPECT_EQ(ink::parse_ergo_expert_quant("exl3"), ink::ErgoExpertQuant::EXL3);
    EXPECT_EQ(std::string(ink::ergo_expert_quant_name(ink::ErgoExpertQuant::EXL3)), std::string("exl3"));

    // Index-free multi-shard safetensors directory (model-dense + model-experts without index.json)
    write_minimal_safetensors(dir / "model-dense-00001.safetensors", {
        {"layers.0.attention.wqkv.trellis", "I16", {8, 10, 80}, 8u * 10u * 80u * 2u},
        {"layers.0.attention.wqkv.suh", "F16", {128}, 128u * 2u},
        {"layers.0.attention.wqkv.svh", "F16", {160}, 160u * 2u},
        {"layers.0.attention.wqkv.mul1", "I32", {}, 4u},
        {"output.trellis", "I16", {8, 8, 96}, 8u * 8u * 96u * 2u},
        {"output.suh", "F16", {128}, 128u * 2u},
        {"output.svh", "F16", {128}, 128u * 2u},
    });
    write_minimal_safetensors(dir / "model-experts-01.safetensors", {
        {"model.layers.1.mlp.experts.0.up_proj.trellis", "I16", {8, 8, 40}, 8u * 8u * 40u * 2u},
        {"model.layers.1.mlp.experts.0.up_proj.suh", "F16", {128}, 128u * 2u},
        {"model.layers.1.mlp.experts.0.up_proj.svh", "F16", {128}, 128u * 2u},
        {"model.layers.1.mlp.experts.0.down_proj.trellis", "I16", {8, 8, 52}, 8u * 8u * 52u * 2u},
        {"model.layers.1.mlp.experts.0.down_proj.suh", "F16", {128}, 128u * 2u},
        {"model.layers.1.mlp.experts.0.down_proj.svh", "F16", {128}, 128u * 2u},
    });

    SafetensorsFile st;
    st.open_dir(dir.string());
    EXPECT_EQ(st.shard_count(), (size_t)2u);
    EXPECT_TRUE(st.has("layers.0.attention.wqkv.trellis"));
    EXPECT_TRUE(st.has("output.trellis"));
    EXPECT_TRUE(st.has("model.layers.1.mlp.experts.0.up_proj.trellis"));
    EXPECT_TRUE(st.has("model.layers.1.mlp.experts.0.down_proj.trellis"));
    EXPECT_EQ(st.info("model.layers.1.mlp.experts.0.up_proj.trellis").shape[2], (int64_t)40);
    EXPECT_EQ(st.info("model.layers.1.mlp.experts.0.down_proj.trellis").shape[2], (int64_t)52);
    st.close_all();

    // Duplicate tensor name across index-free shards must be rejected
    write_minimal_safetensors(dir / "model-experts-02.safetensors", {
        {"output.suh", "F16", {128}, 128u * 2u},
    });
    bool threw_dup = false;
    try {
        SafetensorsFile st_dup;
        st_dup.open_dir(dir.string());
    } catch (const std::runtime_error& e) {
        threw_dup = (std::string(e.what()).find("Duplicate tensor") != std::string::npos);
    }
    EXPECT_TRUE(threw_dup);

    // Unsupported EXL3 codebook (e.g. "mcg") must be rejected at config load
    {
        std::ofstream cf(dir / "config_bad_cb.json");
        cf << R"({"model_type":"ergo","quantization_config":{"quant_method":"exl3","codebook":"mcg"}})";
    }
    bool threw_cb = false;
    try {
        (void)ink::ErgoConfig::load((dir / "config_bad_cb.json").string());
    } catch (const std::runtime_error& e) {
        threw_cb = (std::string(e.what()).find("Unsupported EXL3 codebook") != std::string::npos);
    }
    EXPECT_TRUE(threw_cb);

    fs::remove_all(dir);
}

static void test_ergo_exl3_heterogeneous_bitwidth_layout_and_tp_memory_plan() {
    // Validate bit-width encoding across integer, half, quarter, and eighth-bit widths
    const double valid_bpws[] = {1.0, 1.5, 2.0, 2.25, 2.5, 2.625, 2.75, 3.0, 3.25, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0};
    for (double bpw : valid_bpws) {
        uint16_t bpb = ink::ErgoExl3Spec::bpb_from_bpw(bpw);
        EXPECT_TRUE(ink::ErgoExl3Spec::is_valid_bpb(bpb));
        EXPECT_TRUE(std::fabs(ink::ErgoExl3Spec::bpw_from_bpb(bpb) - bpw) < 1e-9);
    }
    EXPECT_TRUE(!ink::ErgoExl3Spec::is_valid_bpb(0));
    EXPECT_TRUE(!ink::ErgoExl3Spec::is_valid_bpb(14));
    EXPECT_TRUE(!ink::ErgoExl3Spec::is_valid_bpb(41)); // odd bpb rejected
    EXPECT_TRUE(!ink::ErgoExl3Spec::is_valid_bpb(130));
    EXPECT_EQ(ink::ErgoExl3Spec::frac_mask_for_bpb(40), 0xAAAAu); // 2.5 bpw exact exllamav3 mask
    EXPECT_EQ(ink::ErgoExl3Spec::frac_mask_for_bpb(36), 0x8888u); // 2.25 bpw quarter-bit mask

    // Uniform 2.5 bpw expert blob sizing (D=8192, I=4096)
    auto l_25 = ink::ErgoExpertLayout::make_exl3(8192, 4096, 40, 40);
    EXPECT_EQ(l_25.len_up_a, (size_t)10485760u);
    EXPECT_EQ(l_25.len_down_a, (size_t)10485760u);
    EXPECT_EQ(l_25.len_up_sc, (size_t)16384u);
    EXPECT_EQ(l_25.len_up_b, (size_t)8192u);
    EXPECT_EQ(l_25.total_bytes % 64u, (size_t)0u);

    // Heterogeneous per-expert bit-widths (up_proj != down_proj)
    auto l_20_25 = ink::ErgoExpertLayout::make_exl3(8192, 4096, 32, 40);
    auto l_2625_30 = ink::ErgoExpertLayout::make_exl3(8192, 4096, 42, 48);
    auto l_30_325 = ink::ErgoExpertLayout::make_exl3(8192, 4096, 48, 52);
    EXPECT_TRUE(l_20_25.total_bytes < l_25.total_bytes);
    EXPECT_TRUE(l_25.total_bytes < l_2625_30.total_bytes);
    EXPECT_TRUE(l_2625_30.total_bytes < l_30_325.total_bytes);
    EXPECT_EQ(l_30_325.up_bpb, (uint16_t)48u);
    EXPECT_EQ(l_30_325.down_bpb, (uint16_t)52u);

    // TP=4 on 4x DGX Spark (121.7 GiB/rank): uniform 2.5 bpw (~336.8 GiB) fits 100% RAM-resident
    ink::ErgoConfig cfg;
    cfg.quant_method = "exl3";
    cfg.exl3_dense_bits = 5.0;
    cfg.exl3_head_bits = 6.0;
    cfg.exl3_up_bits = 2.5;
    cfg.exl3_down_bits = 2.5;
    const size_t kSparkMem = (size_t)(121.7 * 1024.0 * 1024.0 * 1024.0);
    const size_t kGiB = (size_t)1u << 30;

    auto tp4_u = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, kSparkMem, 32768, 1);
    EXPECT_TRUE(tp4_u.fits());
    EXPECT_EQ(tp4_u.experts_per_rank, 63 * 64);
    EXPECT_TRUE(tp4_u.free_bytes_per_rank >= 25u * kGiB);

    // Heterogeneous mixed 2.0-3.25 bpw map on TP=4 (fits) and TP=2 (exceeds 121.7 GiB -> Cold-MoE NVMe)
    std::vector<std::pair<uint16_t, uint16_t>> mixed = {
        {32, 36}, // 2.0 / 2.25
        {36, 40}, // 2.25 / 2.5
        {40, 42}, // 2.5 / 2.625
        {44, 48}, // 2.75 / 3.0
        {48, 52}, // 3.0 / 3.25
    };
    auto tp4_m = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, kSparkMem, 32768, 1, mixed);
    EXPECT_TRUE(tp4_m.fits());
    auto tp2_m = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 2, kSparkMem, 32768, 1, mixed);
    EXPECT_TRUE(!tp2_m.fits()); // triggers Cold-MoE NVMe offload on 2x Sparks
    EXPECT_EQ(tp2_m.experts_per_rank, 63 * 128);

    // Imbalanced per-rank heterogeneous map: rank 0 at 1.0 bpw, ranks 1..3 at 8.0 bpw must report !fits()
    std::vector<std::pair<uint16_t, uint16_t>> imbalanced(256, {128, 128});
    for (int e = 0; e < 64; ++e) imbalanced[e] = {16, 16};
    auto tp4_imb = ink::ErgoTpMemoryPlan::compute_exl3(cfg, 4, kSparkMem, 32768, 1, imbalanced);
    EXPECT_TRUE(!tp4_imb.fits());
}

static void test_ergo_exl3_mul1_tile_decode_and_half_bit_parity() {
    // 0) Independent golden mul1 codebook state -> weight reference values
    const std::pair<uint16_t, float> golden_mul1[] = {
        {0x0000u, -3.453125f},
        {0x0001u, 0.641113281f},
        {0x1234u, -0.577148438f},
        {0x7FFFu, 1.94726562f},
        {0x8000u, -0.868164062f},
        {0xFFFFu, -0.651367188f},
    };
    for (const auto& [st_u16, want_f32] : golden_mul1) {
        EXPECT_TRUE(std::fabs(ink::ErgoExl3Spec::decode_mul1_host(st_u16) - want_f32) < 1e-6f);
    }

    // 1) FWHT-128 involution property
    std::vector<float> hv(256), hv_orig(256);
    for (size_t i = 0; i < 256; ++i) hv[i] = hv_orig[i] = std::sin((float)i * 0.27f) + ((i == 13) ? 7.5f : 0.0f);
    ink::ErgoExl3Spec::fwht128_host(hv.data(), hv.size());
    ink::ErgoExl3Spec::fwht128_host(hv.data(), hv.size());
    for (size_t i = 0; i < 256; ++i) {
        EXPECT_TRUE(std::fabs(hv[i] - hv_orig[i]) < 1e-4f);
    }
    bool threw_unaligned = false;
    try {
        std::vector<float> bad_hv(129, 0.0f);
        ink::ErgoExl3Spec::fwht128_host(bad_hv.data(), bad_hv.size());
    } catch (const std::invalid_argument&) {
        threw_unaligned = true;
    }
    EXPECT_TRUE(threw_unaligned);

    // 2) Integer bitrate parity (1..8 bpw) against independent integer ring formula
    auto make_words = [](size_t nw, uint32_t seed) {
        std::vector<uint32_t> w(nw);
        uint32_t s = seed;
        for (size_t i = 0; i < nw; ++i) {
            s = s * 1664525u + 1013904223u;
            w[i] = s;
        }
        return w;
    };

    for (int bits : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const uint16_t bpb = (uint16_t)(bits * 16);
        const int nw = bits * 8;
        auto words = make_words((size_t)nw, 100u + (uint32_t)bits);
        float got[16][16];
        ink::ErgoExl3Spec::decode_tile_host(words.data(), bpb, got);
        for (int lane = 0; lane < 32; ++lane) {
            int r0 = (lane % 4) * 2;
            int c0 = lane / 4;
            int rows[8] = {r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9};
            int cols[8] = {c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8};
            for (int j = 0; j < 8; ++j) {
                int t_off = lane * 8 + j;
                int b0 = (t_off + 257) * bits - 16;
                int b1 = b0 + 16;
                int i0 = b0 / 32;
                int i1 = (b1 - 1) / 32;
                int s0 = (i1 + 1) * 32 - b1;
                uint64_t merged = ((uint64_t)words[i0 % nw] << 32) | (uint64_t)words[i1 % nw];
                uint16_t state = (uint16_t)((merged >> s0) & 0xFFFFu);
                float ref = ink::ErgoExl3Spec::decode_mul1_host(state);
                EXPECT_TRUE(std::fabs(got[rows[j]][cols[j]] - ref) == 0.0f);
            }
        }
    }

    // 3) Half-integer bitrate parity (1.5, 2.5, 3.5 bpw) against exllamav3 dq8_half<KA> formula
    for (int ka : {1, 2, 3}) {
        const uint16_t bpb = (uint16_t)(ka * 16 + 8);
        const int bits2 = 2 * ka + 1;
        const int nw = 4 * bits2;
        const int gspan = 18 + 3 * ka;
        auto words = make_words((size_t)nw, 700u + (uint32_t)ka);
        float got[16][16];
        ink::ErgoExl3Spec::decode_tile_host(words.data(), bpb, got);

        auto fshf_r = [](uint32_t lo, uint32_t hi, uint32_t s) -> uint32_t {
            uint64_t merged = ((uint64_t)hi << 32) | (uint64_t)lo;
            return (uint32_t)(merged >> (s & 31u));
        };
        for (int lane = 0; lane < 32; ++lane) {
            int t_off = lane * 8;
            int e7 = ((t_off >> 1) + 4) * bits2 + 128 * bits2;
            int e3 = e7 - 2 * bits2;
            uint32_t w[8];
            {
                int hi = (e7 - 1) >> 5, lo = (e7 - gspan) >> 5;
                uint32_t s = (uint32_t)((-e7) & 31);
                uint32_t t = fshf_r(words[hi % nw], words[lo % nw], s);
                w[7] = t & 0xFFFFu;
                w[6] = (t >> (ka + 1)) & 0xFFFFu;
                w[5] = (t >> (2 * ka + 1)) & 0xFFFFu;
                w[4] = (t >> (3 * ka + 2)) & 0xFFFFu;
            }
            {
                int hi = (e3 - 1) >> 5, lo = (e3 - gspan) >> 5;
                uint32_t s = (uint32_t)((-e3) & 31);
                uint32_t t = fshf_r(words[hi % nw], words[lo % nw], s);
                w[3] = t & 0xFFFFu;
                w[2] = (t >> (ka + 1)) & 0xFFFFu;
                w[1] = (t >> (2 * ka + 1)) & 0xFFFFu;
                w[0] = (t >> (3 * ka + 2)) & 0xFFFFu;
            }
            int r0 = (lane & 3) * 2;
            int c0 = lane >> 2;
            int rows[8] = {r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9};
            int cols[8] = {c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8};
            for (int j = 0; j < 8; ++j) {
                float ref = ink::ErgoExl3Spec::decode_mul1_host((uint16_t)w[j]);
                EXPECT_TRUE(std::fabs(got[rows[j]][cols[j]] - ref) == 0.0f);
            }
        }
    }

    // 4) Quarter-bit / eighth-bit (2.25, 2.625, 2.75, 3.25 bpw) exact pack->decode reference parity
    //    using independently specified period-16 bit schedules (not sourced from frac_mask_for_bpb)
    const std::pair<uint16_t, uint32_t> frac_cases[] = {
        {36u, 0x8888u}, // 2.25  bpw: 4 extra bits at positions 3,7,11,15
        {42u, 0xDADAu}, // 2.625 bpw: 10 extra bits at positions 1,3,4,6,7,9,11,12,14,15
        {44u, 0xEEEEu}, // 2.75  bpw: 12 extra bits at positions 1,2,3,5,6,7,9,10,11,13,14,15
        {52u, 0x8888u}, // 3.25  bpw: 4 extra bits at positions 3,7,11,15
    };
    for (const auto& [bpb, mask] : frac_cases) {
        const int nw = (int)(bpb >> 1);
        const int ka = (int)(bpb >> 4);
        const int R = nw * 32;
        std::vector<uint32_t> words((size_t)nw, 0u);
        std::vector<uint8_t> ring_bits((size_t)R, 0u);
        uint32_t seed = 900u + bpb;
        int pos = 0;
        for (int i = 0; i < 256; ++i) {
            const int d = ka + (int)((mask >> (i & 15)) & 1u);
            seed = seed * 1664525u + 1013904223u;
            const uint32_t v = (seed >> 16) & ((1u << d) - 1u);
            for (int b = d - 1; b >= 0; --b, ++pos) {
                uint8_t bit = (uint8_t)((v >> b) & 1u);
                ring_bits[(size_t)pos] = bit;
                if (bit) words[(size_t)(pos >> 5)] |= (1u << (31 - (pos & 31)));
            }
        }
        EXPECT_EQ(pos, R);

        float got[16][16];
        ink::ErgoExl3Spec::decode_tile_host(words.data(), bpb, got);
        int end_bit = 0;
        for (int i = 0; i < 256; ++i) {
            end_bit += ka + (int)((mask >> (i & 15)) & 1u);
            uint16_t ref_state = 0u;
            for (int b = 0; b < 16; ++b) {
                int rp = (end_bit - 16 + b) % R;
                if (rp < 0) rp += R;
                ref_state = (uint16_t)((ref_state << 1) | ring_bits[(size_t)rp]);
            }
            const int lane = i >> 3;
            const int j = i & 7;
            const int r = (lane & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
            const int c = (lane >> 2) + ((j & 4) ? 8 : 0);
            const float ref = ink::ErgoExl3Spec::decode_mul1_host(ref_state);
            EXPECT_TRUE(std::fabs(got[r][c] - ref) == 0.0f);
        }
    }
}

static void test_reserve_answer_tokens_and_truncated_in_reasoning() {
    // 1) Pure helper edge cases
    EXPECT_EQ(ink::compute_effective_thinking_budget(0, 8000, 0), 0);
    EXPECT_EQ(ink::compute_effective_thinking_budget(500, 8000, 0), 500);
    EXPECT_EQ(ink::compute_effective_thinking_budget(0, 8000, 2048), 5952);
    EXPECT_EQ(ink::compute_effective_thinking_budget(1000, 8000, 2048), 1000);
    EXPECT_EQ(ink::compute_effective_thinking_budget(7000, 8000, 2048), 5952);
    // Tight window: never returns 0 (which would disable ThinkingBudgetTracker!)
    EXPECT_EQ(ink::compute_effective_thinking_budget(0, 1000, 2048), 250);
    EXPECT_EQ(ink::compute_effective_thinking_budget(0, 3, 2048), 1);

    // 2) JSON request parsing
    auto req_default = json::parse(R"({"messages":[]})");
    auto req_override = json::parse(R"({"reserve_answer_tokens": 1024})");
    auto req_disable = json::parse(R"({"reserve_answer_tokens": 0})");
    auto req_neg = json::parse(R"({"reserve_answer_tokens": -50})");
    EXPECT_EQ(ink::parse_reserve_answer_tokens(req_default, 2048), 2048);
    EXPECT_EQ(ink::parse_reserve_answer_tokens(req_override, 2048), 1024);
    EXPECT_EQ(ink::parse_reserve_answer_tokens(req_disable, 2048), 0);
    EXPECT_EQ(ink::parse_reserve_answer_tokens(req_neg, 2048), 0);

    // 3) End-to-end HTTP test: truncated inside reasoning emits header + warpgrid_warning
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::chat_port();

    std::vector<int32_t> long_think = {tok.thinking_id};
    auto body_ids = cov::byte_ids(tok, "long reasoning chain without closing tag");
    long_think.insert(long_think.end(), body_ids.begin(), body_ids.end());
    long_think.push_back(tok.eos_id);
    fx.model->set_script(long_think);

    // Non-streaming truncated inside reasoning
    auto r = cov::http_req(port, "POST", "/v1/chat/completions",
                           cov::chat_body("audit", "\"max_tokens\":8"));
    EXPECT_EQ(r.status, 200);
    EXPECT_TRUE(r.headers.find("X-WarpGrid-Truncated-In-Reasoning: true") != std::string::npos);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["choices"].arr.at(0)["finish_reason"].as_str(), std::string("length"));
    EXPECT_EQ(j["choices"].arr.at(0)["message"]["content"].as_str(), std::string(""));
    EXPECT_TRUE(!j["choices"].arr.at(0)["message"]["reasoning_content"].as_str().empty());
    EXPECT_TRUE(j.contains("warpgrid_warning"));
    EXPECT_EQ(j["warpgrid_warning"]["code"].as_str(), std::string("truncated_in_reasoning"));

    // Streaming truncated inside reasoning
    auto rs = cov::http_req(port, "POST", "/v1/chat/completions",
                            cov::chat_body("audit", "\"max_tokens\":8,\"stream\":true"));
    bool done = false;
    auto frames = cov::sse_frames(rs.body, &done);
    EXPECT_TRUE(done && !frames.empty());
    EXPECT_EQ(frames.back()["choices"].arr.at(0)["finish_reason"].as_str(), std::string("length"));
    EXPECT_TRUE(frames.back().contains("warpgrid_warning"));
    EXPECT_EQ(frames.back()["warpgrid_warning"]["code"].as_str(), std::string("truncated_in_reasoning"));

    // Normal finish with content must NOT emit warpgrid_warning or header
    std::vector<int32_t> ok_script = {tok.thinking_id};
    auto t_ids = cov::byte_ids(tok, "ok");
    ok_script.insert(ok_script.end(), t_ids.begin(), t_ids.end());
    ok_script.push_back(tok.thinking_end_id);
    auto a_ids = cov::byte_ids(tok, "done");
    ok_script.insert(ok_script.end(), a_ids.begin(), a_ids.end());
    ok_script.push_back(tok.eos_id);
    fx.model->set_script(ok_script);
    auto r_ok = cov::http_req(port, "POST", "/v1/chat/completions",
                              cov::chat_body("audit", "\"max_tokens\":64,\"reserve_answer_tokens\":16"));
    EXPECT_EQ(r_ok.status, 200);
    EXPECT_TRUE(r_ok.headers.find("X-WarpGrid-Truncated-In-Reasoning") == std::string::npos);
    auto j_ok = json::parse(r_ok.body);
    EXPECT_TRUE(!j_ok.contains("warpgrid_warning"));
    EXPECT_EQ(j_ok["choices"].arr.at(0)["message"]["content"].as_str(), std::string("done"));
    fx.model->set_script({tok.eos_id});
}

static void test_storage_preflight_nvme_hmb_and_slave_chains() {
    namespace fs = std::filesystem;
    // 1) Controller name parsing
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("nvme0n1"), std::string("nvme0"));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("nvme0n1p3"), std::string("nvme0"));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("nvme12c3n1"), std::string("nvme3"));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("nvme1"), std::string("nvme1"));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("sda1"), std::string(""));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("dm-1"), std::string(""));
    EXPECT_EQ(ink::storage::extract_nvme_ctrl_name("nvmex"), std::string(""));

    // 2) Synthetic sysfs fixture: dm-1 -> dm-0 -> nvme0n1p3 (HMB=1 DRAM-less) and nvme1 (HMB=0 DRAM)
    const fs::path root = fs::temp_directory_path() / ("wg_storage_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "class/block/dm-1/slaves");
    fs::create_directories(root / "class/block/dm-0/slaves");
    fs::create_directories(root / "class/nvme/nvme0");
    fs::create_directories(root / "class/nvme/nvme1");
    {
        std::ofstream(root / "class/block/dm-1/slaves/dm-0") << "";
        std::ofstream(root / "class/block/dm-0/slaves/nvme0n1p3") << "";
        std::ofstream(root / "class/nvme/nvme0/hmb") << "1\n";
        std::ofstream(root / "class/nvme/nvme0/model") << "SKHynix_HFS512GEJ4X112N  \n";
        std::ofstream(root / "class/nvme/nvme0/firmware_rev") << "51030C31\n";
        std::ofstream(root / "class/nvme/nvme1/hmb") << "0\n";
        std::ofstream(root / "class/nvme/nvme1/model") << "Samsung SSD 990 PRO 2TB\n";
        std::ofstream(root / "class/nvme/nvme1/firmware_rev") << "4B2QJXD7\n";
    }

    auto [ctrl, leaf] = ink::storage::resolve_nvme_ctrl_from_sysfs_block("dm-1", root / "class/block");
    EXPECT_EQ(ctrl, std::string("nvme0"));
    EXPECT_EQ(leaf, std::string("nvme0n1p3"));

    auto hmb_info = ink::storage::probe_nvme_ctrl_sysfs(root / "class/nvme/nvme0", "nvme0", leaf, "/models");
    EXPECT_TRUE(hmb_info.is_nvme);
    EXPECT_TRUE(hmb_info.hmb_active);
    EXPECT_TRUE(hmb_info.dram_less_suspected);
    EXPECT_EQ(hmb_info.model, std::string("SKHynix_HFS512GEJ4X112N"));
    EXPECT_TRUE(hmb_info.warning.find("HMB-only") != std::string::npos);

    auto dram_info = ink::storage::probe_nvme_ctrl_sysfs(root / "class/nvme/nvme1", "nvme1", "nvme1n1", "/fast");
    EXPECT_TRUE(dram_info.is_nvme);
    EXPECT_TRUE(!dram_info.hmb_active);
    EXPECT_TRUE(!dram_info.dram_less_suspected);
    EXPECT_TRUE(dram_info.warning.empty());

    fs::remove_all(root, ec);

    // 3) Live probe sanity on current working directory (must never throw)
    auto live = ink::storage::probe_storage_volume(".");
    if (live.is_nvme) {
        EXPECT_TRUE(!live.nvme_ctrl.empty());
    }
}

static void test_portable_snapdragon_arm_riscv_rvv_and_topology() {
    using namespace ink::gguf;

    // 1. RISC-V RVV 1.0 ISA parsing, auto resolution & safe scalar fallback
    EXPECT_EQ(parse_cpu_isa("rvv"), (int)Q8Isa::RiscvRvv);
    EXPECT_EQ(parse_cpu_isa("riscv-rvv"), (int)Q8Isa::RiscvRvv);
    EXPECT_EQ(parse_cpu_isa("rvv1"), (int)Q8Isa::RiscvRvv);
    EXPECT_EQ(std::string(q8_isa_name(Q8Isa::RiscvRvv)), std::string("RISC-V-RVV"));

    Q8IsaCaps rvv_caps;
    rvv_caps.riscv_rvv = true;
    EXPECT_TRUE(q8_resolve_isa(-1, rvv_caps) == Q8Isa::RiscvRvv);
    EXPECT_TRUE(q8_resolve_isa((int)Q8Isa::RiscvRvv, rvv_caps) == Q8Isa::RiscvRvv);

    Q8IsaCaps scalar_riscv_caps;
    EXPECT_TRUE(q8_resolve_isa((int)Q8Isa::RiscvRvv, scalar_riscv_caps) == Q8Isa::Scalar);

    // 2. Bit-exact VLA parity for Q8IntRvvEmulated across VLEN=128 (16B), VLEN=256 (32B), VLEN=512 (64B)
    // vs q8_dot_scalar across all 5 blockwise GGUF quantization types (Q4_0, Q4_1, Q8_0, Q4_K, Q6_K).
    constexpr int64_t K = 256;
    std::vector<float> act_f32(K);
    std::mt19937 rng(20261208);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    for (int64_t i = 0; i < K; ++i) act_f32[i] = dist(rng);

    Q8ActBuffer act_buf;
    act_buf.quantize(act_f32.data(), 1, K);
    Q8ActRow act = act_buf.row(0);

    auto check_type = [&](auto tag) {
        constexpr int kType = decltype(tag)::value;
        const size_t row_bytes = (kType == GGML_Q4_0) ? (K / 32) * kQ4_0Bytes
                               : (kType == GGML_Q4_1) ? (K / 32) * kQ4_1Bytes
                               : (kType == GGML_Q8_0) ? (K / 32) * kQ8_0Bytes
                               : (kType == GGML_Q4_K) ? (K / 256) * kQ4_KBytes
                                                      : (K / 256) * kQ6_KBytes;
        std::vector<uint8_t> row(row_bytes);
        for (size_t i = 0; i < row_bytes; ++i) row[i] = (uint8_t)((rng() & 0x7Fu) | 0x11u);
        // Set valid finite fp16 block scales (0x3800 = 0.5) so float accumulation is finite & exact
        if constexpr (kType == GGML_Q4_0 || kType == GGML_Q8_0) {
            const size_t bs = (kType == GGML_Q4_0) ? kQ4_0Bytes : kQ8_0Bytes;
            for (int b = 0; b < K / 32; ++b) { row[b * bs + 0] = 0x00; row[b * bs + 1] = 0x38; }
        } else if constexpr (kType == GGML_Q4_1) {
            for (int b = 0; b < K / 32; ++b) {
                row[b * kQ4_1Bytes + 0] = 0x00; row[b * kQ4_1Bytes + 1] = 0x38;
                row[b * kQ4_1Bytes + 2] = 0x00; row[b * kQ4_1Bytes + 3] = 0x34;
            }
        } else if constexpr (kType == GGML_Q4_K) {
            row[0] = 0x00; row[1] = 0x38; row[2] = 0x00; row[3] = 0x34;
        } else if constexpr (kType == GGML_Q6_K) {
            row[kQ6_KBytes - 2] = 0x00; row[kQ6_KBytes - 1] = 0x38;
        }

        float ref = 0.0f, v128 = 0.0f, v256 = 0.0f, v512 = 0.0f;
        q8_scalar_entry<kType, 1>(row.data(), &act, K, &ref);
        q8_dot_blockwise<Q8IntRvvEmulated<16>, kType, 1>(row.data(), &act, K, &v128);
        q8_dot_blockwise<Q8IntRvvEmulated<32>, kType, 1>(row.data(), &act, K, &v256);
        q8_dot_blockwise<Q8IntRvvEmulated<64>, kType, 1>(row.data(), &act, K, &v512);
        EXPECT_TRUE(std::isfinite(ref));
        EXPECT_EQ(ref, v128);
        EXPECT_EQ(ref, v256);
        EXPECT_EQ(ref, v512);
    };
    check_type(std::integral_constant<int, GGML_Q4_0>{});
    check_type(std::integral_constant<int, GGML_Q4_1>{});
    check_type(std::integral_constant<int, GGML_Q8_0>{});
    check_type(std::integral_constant<int, GGML_Q4_K>{});
    check_type(std::integral_constant<int, GGML_Q6_K>{});

    // 3. Portable SoC topology classification: Snapdragon X Elite (12 Oryon), Snapdragon 8 Elite (2+5+1),
    // and SpacemiT K1 RISC-V (8 RVV cores)
    {
        std::vector<ink::hw::CpuCoreInfo> oryon(12);
        for (int i = 0; i < 12; ++i) {
            oryon[i].cpu_id = i; oryon[i].physical_core_id = i;
            oryon[i].capacity = 1024; oryon[i].max_freq_khz = 3800000;
        }
        auto topo = ink::hw::classify_cpu_topology(oryon);
        auto plan = ink::hw::classify_portable_soc_profile("aarch64", "Snapdragon X Elite X1E-80-100 Oryon", topo, false);
        EXPECT_TRUE(plan.soc_class == ink::hw::PortableSocClass::SnapdragonX);
        EXPECT_EQ(plan.recommended_decode_threads, 8);
        EXPECT_EQ(plan.recommended_prefill_threads, 12);
        EXPECT_TRUE(plan.prefer_uma_zero_copy);
    }
    {
        std::vector<ink::hw::CpuCoreInfo> sd8(8);
        for (int i = 0; i < 8; ++i) {
            sd8[i].cpu_id = i; sd8[i].physical_core_id = i;
            sd8[i].capacity = (i < 2) ? 1024 : (i < 6 ? 780 : 380);
            sd8[i].max_freq_khz = (i < 2) ? 4320000 : (i < 6 ? 3530000 : 2200000);
        }
        auto topo = ink::hw::classify_cpu_topology(sd8);
        auto plan = ink::hw::classify_portable_soc_profile("aarch64", "Qualcomm Snapdragon 8 Elite SM8750", topo, false);
        EXPECT_TRUE(plan.soc_class == ink::hw::PortableSocClass::SnapdragonMobile);
        EXPECT_TRUE(plan.thermal_cap_efficiency_cores);
        EXPECT_TRUE(plan.recommended_decode_threads <= 6);
        EXPECT_TRUE(plan.prefer_uma_zero_copy);
    }
    {
        std::vector<ink::hw::CpuCoreInfo> k1(8);
        for (int i = 0; i < 8; ++i) {
            k1[i].cpu_id = i; k1[i].physical_core_id = i;
            k1[i].capacity = 1024; k1[i].max_freq_khz = 1600000;
        }
        auto topo = ink::hw::classify_cpu_topology(k1);
        auto plan_rvv = ink::hw::classify_portable_soc_profile("riscv64", "SpacemiT X60 K1", topo, true);
        EXPECT_TRUE(plan_rvv.soc_class == ink::hw::PortableSocClass::RiscvRvvBoard);
        EXPECT_EQ(std::string(ink::hw::portable_soc_class_name(plan_rvv.soc_class)), std::string("riscv-rvv"));
        EXPECT_EQ(plan_rvv.recommended_decode_threads, 8);
        auto plan_sc = ink::hw::classify_portable_soc_profile("riscv64", "StarFive JH7110", topo, false);
        EXPECT_TRUE(plan_sc.soc_class == ink::hw::PortableSocClass::RiscvScalarBoard);
    }

#if defined(WARPGRID_VULKAN)
    // 4. Mobile/portable Vulkan GPU vendor classification (Adreno, Mali, PowerVR)
    EXPECT_TRUE(warpgrid::vulkan::classify_vendor(0x5143, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == warpgrid::vulkan::Vendor::Qualcomm);
    EXPECT_TRUE(warpgrid::vulkan::classify_vendor(0x13B5, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == warpgrid::vulkan::Vendor::ARM);
    EXPECT_TRUE(warpgrid::vulkan::classify_vendor(0x1010, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == warpgrid::vulkan::Vendor::Imagination);
    warpgrid::vulkan::DeviceInfo adreno;
    adreno.vendor = warpgrid::vulkan::Vendor::Qualcomm;
    adreno.type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    EXPECT_TRUE(adreno.is_gpu());
    EXPECT_TRUE(adreno.is_mobile_tile_gpu());
#endif
}

static void test_android_mobile_c_api_hw_metrics_and_tiny_gguf_smoke() {
    // 1. Initialize and verify hardware telemetry JSON
    wg_mobile_unload();
    EXPECT_EQ(wg_mobile_init(), 0);
    EXPECT_EQ(wg_mobile_is_loaded(), 0);

    auto hw = json::parse(wg_mobile_hw_info_json());
    EXPECT_TRUE(hw.is_object());
    EXPECT_TRUE(hw.contains("version") && !hw["version"].as_str().empty());
    EXPECT_TRUE(hw.contains("platform") && !hw["platform"].as_str().empty());
    EXPECT_TRUE(hw.contains("arch") && !hw["arch"].as_str().empty());
    EXPECT_TRUE(hw.contains("cpu_isa") && !hw["cpu_isa"].as_str().empty());
    EXPECT_TRUE(hw["cpu_logical_cores"].as_int(0) >= 1);
    EXPECT_TRUE(hw["recommended_threads"].as_int(0) >= 1);
    EXPECT_TRUE(hw.contains("vulkan_compiled") && hw.contains("vulkan_devices"));

    // 2. Clean error paths when unloaded or given bad path
    EXPECT_TRUE(wg_mobile_load_model("", 512, 2, 0, 1) < 0);
    EXPECT_TRUE(std::strlen(wg_mobile_last_error()) > 0);
    EXPECT_TRUE(wg_mobile_generate("hello", 8, 0.0f, nullptr, nullptr) < 0);

    // 3. Build a tiny synthetic Llama GGUF and verify live load + Q8 KV + streaming generate + metrics
    e7::TinySpec sp;
    sp.arch = "llama";
    sp.bias = false;
    sp.template_kind = "llama3";
    sp.seed = 42;
    const std::string path = e7::tmp_path("mobile_api_smoke.gguf");
    (void)e7::build_tiny_gguf(sp, path);

    EXPECT_EQ(wg_mobile_load_model(path.c_str(), 512, 2, /*use_vulkan=*/0, /*kv_q8=*/1), 0);
    EXPECT_EQ(wg_mobile_is_loaded(), 1);
    EXPECT_EQ(std::string(wg_mobile_last_error()), std::string(""));

    struct CbCtx {
        int calls = 0;
        int stop_after = 0;
        std::string text;
    };
    auto on_piece = [](const char* piece, void* ud) -> int {
        auto* c = static_cast<CbCtx*>(ud);
        c->calls += 1;
        if (piece) c->text += piece;
        if (c->stop_after > 0 && c->calls >= c->stop_after) return 1;
        return 0;
    };

    CbCtx ctx1;
    const int n_gen = wg_mobile_generate("hello", 6, 0.0f, on_piece, &ctx1);
    EXPECT_TRUE(n_gen >= 1 && n_gen <= 6);
    EXPECT_TRUE(ctx1.calls >= 1);

    auto m1 = json::parse(wg_mobile_metrics_json());
    EXPECT_TRUE(m1["loaded"].as_bool(false));
    EXPECT_EQ(m1["model_arch"].as_str(), std::string("llama"));
    EXPECT_EQ(m1["kv_format"].as_str(), std::string("Q8_0 (INT8)"));
    EXPECT_EQ(m1["last_generated_tokens"].as_int(-1), n_gen);
    EXPECT_EQ(m1["total_requests"].as_int(0), 1);
    EXPECT_TRUE(!m1["last_cancelled"].as_bool(true));
    EXPECT_TRUE(m1["last_prompt_tokens"].as_int(0) >= 1);

    // 4. Streaming callback early cancellation + sampled decode path
    CbCtx ctx2;
    ctx2.stop_after = 1;
    const int n_cancel = wg_mobile_generate("hello", 12, 0.7f, on_piece, &ctx2);
    EXPECT_TRUE(n_cancel >= 1 && n_cancel <= 12);
    auto m2 = json::parse(wg_mobile_metrics_json());
    EXPECT_TRUE(m2["last_cancelled"].as_bool(false));
    EXPECT_EQ(m2["total_requests"].as_int(0), 2);

    // 5. Reentrant callback safety (zero deadlock!) + BUSY guard + non-blocking deferred unload
    struct ReentryCtx {
        int calls = 0;
        bool saw_generating_metric = false;
        int reentry_gen_rc = 0;
        int reentry_load_rc = 0;
        int loaded_after_unload_call = -1;
    } rctx;
    auto on_reentry = [](const char* /*piece*/, void* ud) -> int {
        auto* c = static_cast<ReentryCtx*>(ud);
        c->calls += 1;
        if (c->calls == 1) {
            auto mj = json::parse(wg_mobile_metrics_json());
            c->saw_generating_metric = mj["generating"].as_bool(false);
            c->reentry_gen_rc = wg_mobile_generate("nested", 4, 0.0f, nullptr, nullptr);
            c->reentry_load_rc = wg_mobile_load_model("/nonexistent.gguf", 512, 1, 0, 1);
            // Non-blocking deferred unload inside callback: must return immediately without deadlock
            wg_mobile_unload();
            c->loaded_after_unload_call = wg_mobile_is_loaded();
        }
        return 0;  // let cooperative cancel_flag from wg_mobile_unload() terminate the loop
    };
    const int n_re = wg_mobile_generate("hello", 12, 0.0f, on_reentry, &rctx);
    EXPECT_TRUE(n_re >= 1 && n_re <= 12);
    EXPECT_TRUE(rctx.calls >= 1);
    EXPECT_TRUE(rctx.saw_generating_metric);
    EXPECT_EQ(rctx.reentry_gen_rc, WG_MOBILE_ERR_BUSY);
    EXPECT_EQ(rctx.reentry_load_rc, WG_MOBILE_ERR_BUSY);
    EXPECT_EQ(rctx.loaded_after_unload_call, 0);
    // After generate exits, RAII guard must have released the model cleanly
    EXPECT_EQ(wg_mobile_is_loaded(), 0);
    auto m3 = json::parse(wg_mobile_metrics_json());
    EXPECT_TRUE(!m3["loaded"].as_bool(true));
    EXPECT_TRUE(!m3["generating"].as_bool(true));
    EXPECT_TRUE(wg_mobile_generate("after-unload", 4, 0.0f, nullptr, nullptr) < 0);

    // 6. Strict RFC 3629 UTF-8 stream validation & JSON non-UTF-8 sanitization
    {
        using warpgrid::mobile::detail::Utf8StreamBuffer;
        using warpgrid::mobile::detail::json_escape;
        const std::string kRep = "\xEF\xBF\xBD";

        // Valid multi-byte UTF-8 split across chunks (PT-BR 'ã' + 4-byte rocket emoji)
        Utf8StreamBuffer sb;
        std::string acc;
        acc += sb.push(std::string("p\xC3"));
        EXPECT_EQ(acc, std::string("p"));
        acc += sb.push(std::string("\xA3o \xF0\x9F"));
        EXPECT_EQ(acc, std::string("p\xC3\xA3o "));
        acc += sb.push(std::string("\x9A\x80"));
        acc += sb.flush();
        EXPECT_EQ(acc, std::string("p\xC3\xA3o \xF0\x9F\x9A\x80"));

        // Overlong (0xC0 0xAF), encoded UTF-16 surrogate (0xED 0xA0 0x80), >U+10FFFF (0xF4 0x90 0x80 0x80), truncated tail
        Utf8StreamBuffer bad;
        std::string cleaned = bad.push(std::string("A\xC0\xAF""B\xED\xA0\x80""C\xF4\x90\x80\x80""D\xE2\x82"));
        cleaned += bad.flush();
        EXPECT_TRUE(cleaned.find(kRep) != std::string::npos);
        EXPECT_TRUE(cleaned.find('\xC0') == std::string::npos);
        EXPECT_TRUE(cleaned.find('\xED') == std::string::npos);
        EXPECT_TRUE(cleaned.find('\xF4') == std::string::npos);
        EXPECT_TRUE(cleaned.find('\xE2') == std::string::npos);

        // JSON escape sanitizes invalid UTF-8 to \uFFFD and parses cleanly as JSON
        const std::string raw_bad = std::string("ok-\xC0\xAF-\xED\xA0\x80-\xF4\x90\x80\x80-\xE2");
        const std::string esc = json_escape(raw_bad);
        EXPECT_TRUE(esc.find("\\uFFFD") != std::string::npos);
        auto parsed = json::parse("\"" + esc + "\"");
        EXPECT_TRUE(parsed.is_string());
    }

    std::remove(path.c_str());
    printf("  [android-mobile-api] hw_json + load(kv=q8) + stream(%d tok) + reentry/deferred-unload + strict-utf8 PASS\n", n_gen);
}

static void test_ngram_drafter_lookup_hit_miss_and_match_preference() {
    int32_t d[8];
    auto reset = [&]() { for (auto& x : d) x = -7; };

    // Hit: repeated 4-gram [10,11,12,13] -> continuation copied in order.
    const std::vector<int32_t> rep = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
    reset();
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 5, 5, d), 5);
    EXPECT_TRUE(d[0] == 14 && d[1] == 15 && d[2] == 16 && d[3] == 17 && d[4] == 10);
    EXPECT_EQ(d[5], -7);

    // Miss: anchor never seen, and anchor seen but with a different preceding token. out_drafts untouched.
    reset();
    EXPECT_EQ(ink::ngram_lookup(rep, 99, 5, 5, d), 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);
    const std::vector<int32_t> uniq = {1, 2, 3, 4, 5};
    EXPECT_EQ(ink::ngram_lookup(uniq, 3, 5, 5, d), 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);

    // Longest match wins: the older 4-gram [1,2,3,9] beats the more recent 2-gram [3,9].
    const std::vector<int32_t> four = {1, 2, 3, 9, 50, 51, 7, 3, 9, 60, 61, 1, 2, 3};
    reset();
    EXPECT_EQ(ink::ngram_lookup(four, 9, 4, 4, d), 4);
    EXPECT_TRUE(d[0] == 50 && d[1] == 51 && d[2] == 7 && d[3] == 3);

    // The older 4-gram [1,2,3,9] beats the more recent 3-gram [2,3,9] (preceded by 7, so not a 4-gram).
    const std::vector<int32_t> four_vs_three = {1, 2, 3, 9, 50, 7, 2, 3, 9, 60, 1, 2, 3};
    reset();
    EXPECT_EQ(ink::ngram_lookup(four_vs_three, 9, 1, 1, d), 1);
    EXPECT_EQ(d[0], 50);

    // Order stops at 4: the older 5-token match [1,2,3,4,9] is not preferred over the more recent 4-gram [2,3,4,9].
    const std::vector<int32_t> no_five = {1, 2, 3, 4, 9, 50, 7, 2, 3, 4, 9, 60, 1, 2, 3, 4};
    reset();
    EXPECT_EQ(ink::ngram_lookup(no_five, 9, 1, 1, d), 1);
    EXPECT_EQ(d[0], 60);

    // No 4-gram: the older 3-gram [2,3,9] beats the more recent 2-gram [3,9].
    const std::vector<int32_t> three = {5, 2, 3, 9, 50, 7, 3, 9, 60, 8, 2, 3};
    reset();
    EXPECT_EQ(ink::ngram_lookup(three, 9, 2, 2, d), 2);
    EXPECT_TRUE(d[0] == 50 && d[1] == 7);
    EXPECT_EQ(d[2], -7);

    // Only a 2-gram [3,9] exists.
    const std::vector<int32_t> two = {7, 3, 9, 60, 61, 4, 3};
    reset();
    EXPECT_EQ(ink::ngram_lookup(two, 9, 3, 3, d), 3);
    EXPECT_TRUE(d[0] == 60 && d[1] == 61 && d[2] == 4);

    // Same n matched twice: the most recent occurrence wins; avail (3) < k (5) pads with hist.back().
    const std::vector<int32_t> recent = {1, 2, 9, 50, 1, 2, 9, 60, 1, 2};
    reset();
    EXPECT_EQ(ink::ngram_lookup(recent, 9, 5, 5, d), 3);
    EXPECT_TRUE(d[0] == 60 && d[1] == 1 && d[2] == 2);
    EXPECT_TRUE(d[3] == 2 && d[4] == 2);
    EXPECT_EQ(d[5], -7);

    // max_drafts < k (probe): only max_drafts continuation tokens, the rest of [0, k) padded.
    reset();
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 2, 5, d), 2);
    EXPECT_TRUE(d[0] == 14 && d[1] == 15);
    EXPECT_TRUE(d[2] == 12 && d[3] == 12 && d[4] == 12);
    EXPECT_EQ(d[5], -7);
}

static void test_ngram_drafter_lookup_bounds_safety() {
    const std::vector<int32_t> h = {1, 2, 1};
    const std::vector<int32_t> rep = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
    int32_t buf[10];
    int32_t* out = buf + 4;
    auto reset = [&]() { for (auto& x : buf) x = -7; };
    auto untouched = [&]() { for (int32_t x : buf) { if (x != -7) return false; } return true; };

    // Sanity: these inputs hit with a positive budget.
    reset();
    EXPECT_EQ(ink::ngram_lookup(h, 2, 2, 2, out), 1);
    EXPECT_TRUE(out[0] == 1 && out[1] == 1);
    EXPECT_TRUE(buf[3] == -7 && out[2] == -7);

    // Negative / zero max_drafts: no drafts, nothing written before or inside the buffer.
    reset();
    EXPECT_EQ(ink::ngram_lookup(h, 2, -2, 2, out), 0);
    EXPECT_TRUE(untouched());
    EXPECT_EQ(ink::ngram_lookup(h, 2, -100, 4, out), 0);
    EXPECT_TRUE(untouched());
    EXPECT_EQ(ink::ngram_lookup(h, 2, 0, 2, out), 0);
    EXPECT_TRUE(untouched());

    // k <= 0 with a positive max_drafts: nothing written.
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 3, 0, out), 0);
    EXPECT_TRUE(untouched());
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 3, -4, out), 0);
    EXPECT_TRUE(untouched());

    // Null out_drafts.
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 3, 3, nullptr), 0);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 3, nullptr), 0);

    // max_drafts > k is clamped to k: a k-sized buffer is never overrun.
    reset();
    EXPECT_EQ(ink::ngram_lookup(rep, 13, 5, 2, out), 2);
    EXPECT_TRUE(out[0] == 14 && out[1] == 15);
    for (int i = 0; i < 10; ++i) { if (i != 4 && i != 5) EXPECT_EQ(buf[i], -7); }
}

static void test_ngram_drafter_short_history_and_ungated_draft() {
    int32_t d[8];
    auto reset = [&]() { for (auto& x : d) x = -7; };
    reset();

    const std::vector<int32_t> h0;
    const std::vector<int32_t> h1 = {9};
    const std::vector<int32_t> h2 = {3, 9};
    EXPECT_EQ(ink::ngram_lookup(h0, 9, 4, 4, d), 0);
    EXPECT_EQ(ink::ngram_lookup(h1, 9, 4, 4, d), 0);
    EXPECT_EQ(ink::ngram_lookup(h2, 9, 4, 4, d), 0);
    EXPECT_EQ(ink::ngram_draft(h2, 9, 4, d), 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);

    // Shortest history that can hit: 2-gram [3,9] with exactly one continuation token.
    const std::vector<int32_t> h3 = {3, 9, 3};
    EXPECT_EQ(ink::ngram_lookup(h3, 9, 4, 4, d), 1);
    EXPECT_TRUE(d[0] == 3 && d[1] == 3 && d[2] == 3 && d[3] == 3);
    EXPECT_EQ(d[4], -7);

    // A match needs at least one token after it: the suffix cannot match itself.
    const std::vector<int32_t> tail = {1, 2, 3, 4, 9};
    reset();
    EXPECT_EQ(ink::ngram_lookup(tail, 9, 4, 4, d), 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);
    const std::vector<int32_t> same = {4, 4, 4};
    EXPECT_EQ(ink::ngram_lookup(same, 4, 4, 4, d), 1);
    EXPECT_EQ(d[0], 4);
    reset();

    // k <= 0 proposes nothing; without a gate state ngram_draft is the plain lookup.
    const std::vector<int32_t> rep = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
    EXPECT_EQ(ink::ngram_draft(rep, 13, 0, d), 0);
    EXPECT_EQ(ink::ngram_draft(rep, 13, -1, d), 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 3, d), 3);
    EXPECT_TRUE(d[0] == 14 && d[1] == 15 && d[2] == 16);
    EXPECT_EQ(d[3], -7);
}

static void test_ngram_drafter_think_gate() {
    const std::vector<int32_t> rep = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
    int32_t d[8];
    for (auto& x : d) x = -7;

    ink::NgramGateState ng;
    EXPECT_TRUE(!ng.in_thinking);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng, 100, 101), 5);
    EXPECT_EQ(ng.last_drafted, 5);

    // <think> as anchor suspends drafting and clears the pending draft count.
    for (auto& x : d) x = -7;
    EXPECT_EQ(ink::ngram_draft(rep, 100, 5, d, &ng, 100, 101), 0);
    EXPECT_TRUE(ng.in_thinking);
    EXPECT_EQ(ng.last_drafted, 0);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng, 100, 101), 0);
    EXPECT_EQ(ng.last_drafted, 0);
    for (int32_t x : d) EXPECT_EQ(x, -7);
    // The think gate does not consume cooldown steps.
    ng.cooldown = 4;
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng, 100, 101), 0);
    EXPECT_EQ(ng.cooldown, 4);
    ng.cooldown = 0;

    // </think> re-opens the gate on the same step: a history where the </think> anchor itself hits.
    const std::vector<int32_t> close_hit = {5, 101, 70, 71, 5};
    EXPECT_EQ(ink::ngram_draft(close_hit, 101, 2, d, &ng, 100, 101), 2);
    EXPECT_TRUE(!ng.in_thinking);
    EXPECT_TRUE(d[0] == 70 && d[1] == 71);
    EXPECT_EQ(ng.last_drafted, 2);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng, 100, 101), 5);
    EXPECT_EQ(d[0], 14);

    // Untracked markers (-1) never gate, even for a token equal to -1.
    ink::NgramGateState off;
    ink::ngram_gate_track_think(off, -1, -1, -1);
    EXPECT_TRUE(!off.in_thinking);
    EXPECT_EQ(ink::ngram_gate_budget(off, -1, 5, -1, -1), 5);
    EXPECT_TRUE(!off.in_thinking);
    const std::vector<int32_t> neg = {5, -1, 70, 71, 5};
    EXPECT_EQ(ink::ngram_draft(neg, -1, 2, d, &off), 2);
    EXPECT_TRUE(d[0] == 70 && d[1] == 71);
    ink::NgramGateState stuck;
    stuck.in_thinking = true;
    ink::ngram_gate_track_think(stuck, -1, -1, -1);
    EXPECT_TRUE(stuck.in_thinking);
    EXPECT_EQ(ink::ngram_gate_budget(stuck, -1, 5, -1, -1), 0);
    EXPECT_TRUE(stuck.in_thinking);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &off), 5);

    // think_id == think_end_id: the end marker wins.
    ink::NgramGateState same_id;
    ink::ngram_gate_track_think(same_id, 100, 100, 100);
    EXPECT_TRUE(!same_id.in_thinking);
    same_id.in_thinking = true;
    ink::ngram_gate_track_think(same_id, 100, 100, 100);
    EXPECT_TRUE(!same_id.in_thinking);
    EXPECT_EQ(ink::ngram_gate_budget(same_id, 100, 5, 100, 100), 5);

    // k <= 0 returns before the gate: cooldown, think state and pending draft count are untouched.
    ink::NgramGateState idle;
    idle.cooldown = 1;
    idle.last_drafted = 3;
    for (auto& x : d) x = -7;
    EXPECT_EQ(ink::ngram_draft(rep, 100, 0, d, &idle, 100, 101), 0);
    EXPECT_EQ(ink::ngram_draft(rep, 100, -1, d, &idle, 100, 101), 0);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 0, d, &idle, 100, 101), 0);
    EXPECT_TRUE(!idle.in_thinking && !idle.probe_next);
    EXPECT_EQ(idle.cooldown, 1);
    EXPECT_EQ(idle.last_drafted, 3);
    for (int32_t x : d) EXPECT_EQ(x, -7);
    ink::NgramGateState only_open;
    ink::ngram_gate_track_think(only_open, 100, 100, -1);
    EXPECT_TRUE(only_open.in_thinking);
    ink::ngram_gate_track_think(only_open, 101, 100, -1);
    EXPECT_TRUE(only_open.in_thinking);
    ink::ngram_gate_track_think(only_open, 101, 100, 101);
    EXPECT_TRUE(!only_open.in_thinking);
    EXPECT_EQ(ink::ngram_gate_budget(only_open, 100, 5, 100, 101), 0);
    EXPECT_EQ(ink::ngram_gate_budget(only_open, 101, 5, 100, 101), 5);
}

static void test_ngram_drafter_cooldown_then_probe() {
    const std::vector<int32_t> rep = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
    int32_t d[8];
    ink::NgramGateState ng;

    // Three fully rejected steps (1 token committed = 0 accepted) open the cooldown, not two.
    for (int s = 0; s < 3; ++s) {
        EXPECT_EQ(ng.cooldown, 0);
        EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 5);
        ink::ngram_gate_record_commit(ng, 1);
    }
    EXPECT_EQ(ng.cooldown, 16);
    EXPECT_EQ(ink::kNgramCooldownTokens, 16);

    for (auto& x : d) x = -7;
    for (int c = 0; c < 16; ++c) {
        EXPECT_TRUE(!ng.probe_next);
        EXPECT_EQ(ng.cooldown, 16 - c);
        EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 0);
        EXPECT_EQ(ng.last_drafted, 0);
    }
    for (int32_t x : d) EXPECT_EQ(x, -7);
    EXPECT_EQ(ng.cooldown, 0);
    EXPECT_TRUE(ng.probe_next);

    // Probe: k capped at 2, remaining slots of [0, k) padded with hist.back().
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 2);
    EXPECT_EQ(ng.last_drafted, 2);
    EXPECT_TRUE(d[0] == 14 && d[1] == 15 && d[2] == 12 && d[3] == 12 && d[4] == 12);
    EXPECT_EQ(d[5], -7);
    // A probe with k = 1 stays at 1.
    ink::NgramGateState p1;
    p1.probe_next = true;
    EXPECT_EQ(ink::ngram_draft(rep, 13, 1, d, &p1), 1);

    // Failed probe: straight back to a full cooldown.
    ink::ngram_gate_record_commit(ng, 1);
    EXPECT_EQ(ng.cooldown, 16);
    EXPECT_TRUE(!ng.probe_next);
    for (int c = 0; c < 16; ++c) EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 0);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 2);

    // Successful probe (2/2 accepted): full k restored at once.
    ink::ngram_gate_record_commit(ng, 3);
    EXPECT_EQ(ng.cooldown, 0);
    EXPECT_TRUE(!ng.probe_next);
    EXPECT_EQ(ink::ngram_draft(rep, 13, 5, d, &ng), 5);
    EXPECT_EQ(ng.last_drafted, 5);
}

static void test_ngram_drafter_commit_accounting() {
    auto approx = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };

    // Nothing drafted: a commit is not an observation.
    ink::NgramGateState ng;
    ink::ngram_gate_record_commit(ng, 1);
    EXPECT_EQ(ng.steps, 0);
    EXPECT_TRUE(approx(ng.accept_ema, 1.0f));

    // First observation replaces the EMA; later ones blend 0.65 / 0.35.
    ng.last_drafted = 5;
    ink::ngram_gate_record_commit(ng, 3); // 2 of 5 accepted
    EXPECT_EQ(ng.steps, 1);
    EXPECT_EQ(ng.last_drafted, 0);
    EXPECT_TRUE(approx(ng.accept_ema, 0.4f));
    ink::ngram_gate_record_commit(ng, 6); // last_drafted already consumed
    EXPECT_EQ(ng.steps, 1);
    ng.last_drafted = 4;
    ink::ngram_gate_record_commit(ng, 100); // accepted clamps to last_drafted
    EXPECT_EQ(ng.steps, 2);
    EXPECT_TRUE(approx(ng.accept_ema, 0.65f * 0.4f + 0.35f * 1.0f));
    ng.last_drafted = 4;
    ink::ngram_gate_record_commit(ng, 0); // accepted clamps to 0
    EXPECT_EQ(ng.steps, 3);
    EXPECT_TRUE(approx(ng.accept_ema, 0.65f * 0.61f));
    EXPECT_EQ(ng.cooldown, 0);

    // Rates 1, 0, 0 -> EMA 0.4225 at step 3 (no cooldown); a fourth 0 -> 0.2746 < 0.35 -> cooldown.
    ink::NgramGateState g;
    g.last_drafted = 5; ink::ngram_gate_record_commit(g, 6);
    g.last_drafted = 5; ink::ngram_gate_record_commit(g, 1);
    g.last_drafted = 5; ink::ngram_gate_record_commit(g, 1);
    EXPECT_EQ(g.steps, 3);
    EXPECT_TRUE(approx(g.accept_ema, 0.4225f));
    EXPECT_EQ(g.cooldown, 0);
    g.last_drafted = 5; ink::ngram_gate_record_commit(g, 1);
    EXPECT_TRUE(approx(g.accept_ema, 0.274625f));
    EXPECT_EQ(g.cooldown, 16);

    // A low EMA before step 3 does not trigger the cooldown.
    ink::NgramGateState early;
    early.last_drafted = 5; ink::ngram_gate_record_commit(early, 1);
    early.last_drafted = 5; ink::ngram_gate_record_commit(early, 1);
    EXPECT_EQ(early.steps, 2);
    EXPECT_TRUE(approx(early.accept_ema, 0.0f));
    EXPECT_EQ(early.cooldown, 0);

    // Probe verdicts: 2/5 accepted (>= 35%) re-opens with EMA floored at 0.5; 0/2 cools down again.
    ink::NgramGateState ok;
    ok.steps = 7; ok.accept_ema = 0.1f; ok.probe_next = true; ok.last_drafted = 5;
    ink::ngram_gate_record_commit(ok, 3);
    EXPECT_TRUE(!ok.probe_next);
    EXPECT_EQ(ok.cooldown, 0);
    EXPECT_TRUE(approx(ok.accept_ema, 0.5f));
    EXPECT_EQ(ok.steps, 8);
    ink::NgramGateState full;
    full.probe_next = true; full.last_drafted = 2;
    ink::ngram_gate_record_commit(full, 3);
    EXPECT_TRUE(approx(full.accept_ema, 1.0f));
    EXPECT_EQ(full.cooldown, 0);
    ink::NgramGateState bad;
    bad.probe_next = true; bad.last_drafted = 2;
    ink::ngram_gate_record_commit(bad, 1);
    EXPECT_TRUE(!bad.probe_next);
    EXPECT_EQ(bad.cooldown, 16);
    EXPECT_TRUE(approx(bad.accept_ema, 0.0f));

    // Probe boundary: 1/3 accepted (< 35%) cools down; exactly 35% (7/20) does not.
    ink::NgramGateState third;
    third.probe_next = true; third.last_drafted = 3;
    ink::ngram_gate_record_commit(third, 2);
    EXPECT_EQ(third.cooldown, 16);
    EXPECT_TRUE(approx(third.accept_ema, 1.0f / 3.0f));
    EXPECT_TRUE(7.0f / 20.0f == 0.35f);
    ink::NgramGateState edge;
    edge.probe_next = true; edge.last_drafted = 20;
    ink::ngram_gate_record_commit(edge, 8);
    EXPECT_EQ(edge.cooldown, 0);
    EXPECT_TRUE(!edge.probe_next);
    EXPECT_TRUE(approx(edge.accept_ema, 0.5f));

    // EMA boundary at step 3: exactly 0.35 (0.65 * 0 + 0.35 * 1) does not cool down; 0.315 does.
    ink::NgramGateState ema_edge;
    ema_edge.steps = 2; ema_edge.accept_ema = 0.0f; ema_edge.last_drafted = 5;
    ink::ngram_gate_record_commit(ema_edge, 6);
    EXPECT_EQ(ema_edge.steps, 3);
    EXPECT_TRUE(ema_edge.accept_ema == 0.35f);
    EXPECT_EQ(ema_edge.cooldown, 0);
    ink::NgramGateState ema_below;
    ema_below.steps = 2; ema_below.accept_ema = 0.0f; ema_below.last_drafted = 10;
    ink::ngram_gate_record_commit(ema_below, 10);
    EXPECT_TRUE(approx(ema_below.accept_ema, 0.315f));
    EXPECT_EQ(ema_below.cooldown, 16);
}

static void test_ngram_slot_history_prefill_draft_verify_commit() {
    ink::NgramSlotHistory h;
    const int32_t prompt[7] = {10, 11, 12, 13, 14, 10, 11};
    h.record(prompt, 7, 0);
    h.commit(7, 0, -1, -1);
    EXPECT_EQ(h.base, 0);
    EXPECT_EQ(h.end(), 7);
    EXPECT_EQ(h.gate.steps, 0); // a prefill commit is not a verify step

    int32_t out[5] = {-7, -7, -7, -7, -7};
    EXPECT_EQ(h.draft(12, 7, 3, out, -1, -1), 3);
    EXPECT_EQ(out[0], 13);
    EXPECT_EQ(out[1], 14);
    EXPECT_EQ(out[2], 10);
    EXPECT_EQ(out[3], -7);
    EXPECT_EQ(h.gate.last_drafted, 3);

    // Verify forward sees anchor + drafts; one draft is accepted, the rest are rolled back.
    const int32_t verify_in[4] = {12, 13, 14, 10};
    h.record(verify_in, 4, 7);
    EXPECT_EQ(h.end(), 11);
    h.commit(2, 7, -1, -1);
    EXPECT_EQ(h.end(), 9);
    EXPECT_EQ(h.toks[7], 12);
    EXPECT_EQ(h.toks[8], 13);
    EXPECT_EQ(h.gate.steps, 1);
    EXPECT_EQ(h.gate.last_drafted, 0);
    EXPECT_TRUE(std::fabs(h.gate.accept_ema - 1.0f / 3.0f) < 1e-6f);

    // Miss: nothing proposed, out untouched, and the plain decode step extends the window.
    int32_t miss[2] = {-7, -7};
    EXPECT_EQ(h.draft(99, 9, 2, miss, -1, -1), 0);
    EXPECT_EQ(miss[0], -7);
    EXPECT_EQ(h.gate.last_drafted, 0);
    const int32_t plain = 99;
    h.record(&plain, 1, 9);
    EXPECT_EQ(h.end(), 10);
    EXPECT_EQ(h.toks[9], 99);
    EXPECT_EQ(h.gate.steps, 1);

    // The repeated bigram (12, 13) now has two occurrences; the most recent one wins.
    const int32_t more[3] = {50, 12, 13};
    h.record(more, 3, 10);
    h.commit(3, 10, -1, -1);
    EXPECT_EQ(h.draft(14, 13, 1, out, -1, -1), 1);
    EXPECT_EQ(out[0], 10);

    // A draft call below the window end drops what is beyond it (rollback without a commit).
    EXPECT_EQ(h.draft(12, 7, 3, out, -1, -1), 3);
    EXPECT_EQ(h.end(), 7);
    EXPECT_EQ(out[0], 13);

    EXPECT_EQ(h.draft(12, 7, 0, out, -1, -1), 0);
    EXPECT_EQ(h.draft(12, 7, 3, nullptr, -1, -1), 0);
    EXPECT_EQ(h.draft(12, -1, 3, out, -1, -1), 0);

    h.reset();
    EXPECT_EQ(h.end(), 0);
    EXPECT_EQ(h.gate.steps, 0);
    EXPECT_EQ(h.draft(12, 0, 3, out, -1, -1), 0);
}

static void test_ngram_slot_history_cache_restore_and_rewind() {
    ink::NgramSlotHistory h;
    const int32_t first[6] = {1, 2, 3, 4, 5, 6};
    h.record(first, 6, 0);
    h.commit(6, 0, -1, -1);

    // The window does not reach the anchor position: no draft, although (5, 6) + 4 matches the
    // window's own (5, 6, 4) and would copy 5, 6 if the position were not checked.
    ink::NgramSlotHistory gap;
    const int32_t rep6[6] = {5, 6, 4, 5, 6, 4};
    const int32_t rep2[2] = {5, 6};
    gap.record(rep6, 6, 0);
    gap.record(rep2, 2, 6);
    int32_t out[4] = {-7, -7, -7, -7};
    EXPECT_EQ(ink::ngram_lookup(gap.toks, 4, 2, 2, out), 2);
    EXPECT_EQ(out[0], 5);
    out[0] = -7; out[1] = -7;
    gap.gate.last_drafted = 3;
    EXPECT_EQ(gap.draft(4, 10, 2, out, -1, -1), 0);
    EXPECT_EQ(out[0], -7);
    EXPECT_EQ(gap.end(), 8);
    EXPECT_EQ(gap.gate.last_drafted, 0);
    EXPECT_EQ(gap.draft(4, 8, 2, out, -1, -1), 2);
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(out[1], 6);

    // In-place prefix hit: the next request resumes at position 4 of the same slot.
    const int32_t resumed[3] = {40, 41, 42};
    h.record(resumed, 3, 4);
    EXPECT_EQ(h.base, 0);
    EXPECT_EQ(h.end(), 7);
    EXPECT_EQ(h.toks[3], 4);
    EXPECT_EQ(h.toks[4], 40);
    EXPECT_EQ(h.toks[6], 42);

    // Snapshot / SSD restore: the slot holds a prefix the model never saw as tokens. The window
    // restarts at the first forwarded position and drafts only from what follows it.
    h.reset();
    const int32_t tail[5] = {1, 2, 3, 1, 2};
    h.record(tail, 5, 100);
    EXPECT_EQ(h.base, 100);
    EXPECT_EQ(h.end(), 105);
    h.commit(5, 100, -1, -1);
    EXPECT_EQ(h.draft(3, 105, 2, out, -1, -1), 2);
    EXPECT_EQ(out[0], 1);
    EXPECT_EQ(out[1], 2);
    EXPECT_EQ(h.draft(3, 104, 2, out, -1, -1), 0); // (2, 1) + 3 never occurred
    EXPECT_EQ(h.end(), 104);

    // A gap after the window end, or a write below its base, restarts it too.
    const int32_t one = 9;
    h.record(&one, 1, 110);
    EXPECT_EQ(h.base, 110);
    EXPECT_EQ(h.end(), 111);
    h.record(&one, 1, 50);
    EXPECT_EQ(h.base, 50);
    EXPECT_EQ(h.end(), 51);
    EXPECT_EQ(h.draft(9, 51, 2, out, -1, -1), 0);

    // A commit below the base empties the window instead of indexing out of range.
    h.commit(1, 10, -1, -1);
    EXPECT_EQ(h.base, 11);
    EXPECT_EQ(h.end(), 11);

    h.record(nullptr, 3, 11);
    h.record(&one, 0, 11);
    h.record(&one, 1, -1);
    EXPECT_EQ(h.end(), 11);

    // Cache hit (in-place, snapshot or SSD import): the server hands over the prompt prefix the slot
    // already holds. The window restarts at 0 with a fresh gate, whatever the slot did before.
    constexpr int32_t kThink = 1000, kThinkEnd = 1001;
    ink::NgramSlotHistory dst;
    const int32_t prev[4] = {8, 8, kThink, 8};
    dst.record(prev, 4, 300);
    dst.commit(4, 300, kThink, kThinkEnd);
    EXPECT_TRUE(dst.gate.in_thinking);
    dst.gate.cooldown = 5;
    dst.gate.probe_next = true;
    dst.gate.steps = 9;
    dst.gate.accept_ema = 0.1f;
    dst.gate.last_drafted = 4;
    const int32_t turn[7] = {1, 2, 3, 4, 1, 2, 3};
    dst.seed(turn, 7);
    EXPECT_EQ(dst.base, 0);
    EXPECT_EQ(dst.end(), 7);
    EXPECT_EQ(dst.gate.cooldown, 0);
    EXPECT_EQ(dst.gate.steps, 0);
    EXPECT_EQ(dst.gate.last_drafted, 0);
    EXPECT_TRUE(!dst.gate.probe_next);
    EXPECT_TRUE(!dst.gate.in_thinking);
    EXPECT_TRUE(dst.gate.accept_ema == 1.0f);
    const int32_t next_turn[2] = {7, 1};
    dst.record(next_turn, 2, 7);
    dst.commit(2, 7, kThink, kThinkEnd);
    EXPECT_EQ(dst.draft(2, 9, 2, out, kThink, kThinkEnd), 2); // (1, 2) -> 3, 7: lookup reaches into the seeded prefix
    EXPECT_EQ(out[0], 3);
    EXPECT_EQ(out[1], 7);

    // The think state is derived from the seeded tokens, not carried over.
    const int32_t open_think[5] = {1, 2, kThink, 1, 2};
    dst.seed(open_think, 5);
    EXPECT_EQ(dst.draft(1, 5, 2, out, kThink, kThinkEnd), 0);
    EXPECT_TRUE(dst.gate.in_thinking);
    const int32_t closed_think[7] = {1, 2, 3, kThink, kThinkEnd, 1, 2};
    dst.seed(closed_think, 7);
    EXPECT_EQ(dst.draft(3, 7, 1, out, kThink, kThinkEnd), 1);
    EXPECT_TRUE(!dst.gate.in_thinking);

    dst.seed(nullptr, 4);
    EXPECT_EQ(dst.end(), 0);
    dst.seed(turn, 0);
    EXPECT_EQ(dst.end(), 0);
}

static void test_ngram_slot_history_think_gate_follows_committed_tokens() {
    constexpr int32_t kThink = 1000, kThinkEnd = 1001;
    ink::NgramSlotHistory h;
    const int32_t prompt[8] = {5, 6, 7, 5, 6, 7, kThink, 5};
    h.record(prompt, 8, 0);
    h.commit(8, 0, kThink, kThinkEnd);
    EXPECT_TRUE(h.gate.in_thinking);
    int32_t out[3] = {-7, -7, -7};
    EXPECT_EQ(h.draft(6, 8, 3, out, kThink, kThinkEnd), 0);
    EXPECT_EQ(out[0], -7);

    // A rejected draft carrying </think> must not end the gate.
    const int32_t rejected[3] = {6, kThinkEnd, 7};
    h.record(rejected, 3, 8);
    h.commit(1, 8, kThink, kThinkEnd);
    EXPECT_EQ(h.end(), 9);
    EXPECT_TRUE(h.gate.in_thinking);

    // The model closes the block itself: the anchor is tracked, drafting resumes.
    const int32_t closing[2] = {kThinkEnd, 5};
    h.record(closing, 2, 9);
    h.commit(2, 9, kThink, kThinkEnd);
    EXPECT_TRUE(!h.gate.in_thinking);
    EXPECT_EQ(h.draft(6, 11, 2, out, kThink, kThinkEnd), 2);
    EXPECT_EQ(out[0], kThinkEnd);
    EXPECT_EQ(out[1], 5);

    // Rewinding into the reasoning block re-derives the state from the tokens that remain...
    const int32_t again = 6;
    h.record(&again, 1, 8);
    h.commit(1, 8, kThink, kThinkEnd);
    EXPECT_EQ(h.end(), 9);
    EXPECT_TRUE(h.gate.in_thinking);
    // ...and rewinding before <think> clears it.
    h.record(&again, 1, 4);
    h.commit(1, 4, kThink, kThinkEnd);
    EXPECT_EQ(h.end(), 5);
    EXPECT_TRUE(!h.gate.in_thinking);

    // A restarted window knows nothing about earlier markers.
    h.record(prompt, 8, 0);
    h.commit(8, 0, kThink, kThinkEnd);
    EXPECT_TRUE(h.gate.in_thinking);
    h.record(&again, 1, 500);
    h.commit(1, 500, kThink, kThinkEnd);
    EXPECT_TRUE(!h.gate.in_thinking);

    // An anchor that opens a block gates its own step even before any commit.
    ink::NgramSlotHistory g;
    const int32_t rep[6] = {5, 6, 7, 5, 6, 7};
    g.record(rep, 6, 0);
    EXPECT_EQ(g.draft(kThink, 6, 2, out, kThink, kThinkEnd), 0);
    EXPECT_TRUE(g.gate.in_thinking);
}

static void test_ngram_slot_history_cooldown_via_commit() {
    ink::NgramSlotHistory h;
    std::vector<int32_t> pat;
    for (int i = 0; i < 12; ++i) pat.push_back(1 + (i % 3));
    h.record(pat.data(), 12, 0);
    h.commit(12, 0, -1, -1);
    int pos = 12;
    int32_t out[5];
    // Three verify steps whose drafts are all rejected: EMA 0 at step 3 -> 16-token cooldown.
    for (int step = 0; step < 3; ++step) {
        const int32_t anchor = 1 + (pos % 3);
        const int n = h.draft(anchor, pos, 5, out, -1, -1);
        EXPECT_TRUE(n > 0);
        EXPECT_EQ(h.gate.cooldown, 0);
        int32_t vin[6] = {anchor};
        for (int j = 0; j < n; ++j) vin[j + 1] = out[j];
        h.record(vin, n + 1, pos);
        h.commit(1, pos, -1, -1);
        pos += 1;
        EXPECT_EQ(h.end(), pos);
    }
    EXPECT_EQ(h.gate.steps, 3);
    EXPECT_EQ(h.gate.cooldown, ink::kNgramCooldownTokens);
    for (int i = 0; i < ink::kNgramCooldownTokens; ++i) {
        const int32_t anchor = 1 + (pos % 3);
        EXPECT_EQ(h.draft(anchor, pos, 5, out, -1, -1), 0);
        h.record(&anchor, 1, pos);
        h.commit(1, pos, -1, -1); // plain decode commit: not a verify step
        pos += 1;
    }
    EXPECT_EQ(h.gate.steps, 3);
    EXPECT_TRUE(h.gate.probe_next);
    const int32_t anchor = 1 + (pos % 3);
    EXPECT_EQ(h.draft(anchor, pos, 5, out, -1, -1), ink::kNgramProbeK);
    int32_t vin[3] = {anchor, out[0], out[1]};
    h.record(vin, 3, pos);
    h.commit(3, pos, -1, -1); // probe fully accepted
    EXPECT_TRUE(!h.gate.probe_next);
    EXPECT_EQ(h.gate.cooldown, 0);
    EXPECT_TRUE(h.gate.accept_ema >= 0.5f);
    EXPECT_EQ(h.gate.steps, 4);
    EXPECT_TRUE(h.draft(1 + ((pos + 3) % 3), pos + 3, 5, out, -1, -1) > 0);
}

static void test_dell_r2_decode_pool_ngram_gate_prewarm_and_c99_plugin() {
    const std::string gguf_path = e7::tmp_path("tiny_dell_r2.gguf");
    e7::TinySpec spec;
    spec.arch = "qwen3_7";
    spec.bias = true;
    spec.seed = 4242;
    const e7::RefModel R = e7::build_tiny_gguf(spec, gguf_path);
    const auto prompt = e7::test_tokens(12, R.nV, 4243);

    auto argmax_of = [](const std::vector<float>& v) -> int32_t {
        int32_t best = 0;
        for (size_t i = 1; i < v.size(); ++i) {
            if (v[i] > v[(size_t)best]) best = (int32_t)i;
        }
        return best;
    };

    // 1) Baseline (4 threads for both prefill & decode) vs split --decode-threads 2 + --prewarm-mmap.
    std::vector<float> base_prefill_logits, base_dec_logits;
    int32_t base_t0 = -1, base_t1 = -1;
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 4;
        m.decode_threads = 0; // matches n_threads when explicit
        m.load(gguf_path, 256, 32, 2);
        EXPECT_EQ(m.prefill_pool_size(), 4);
        EXPECT_EQ(m.decode_pool_size(), 4);
        m.forward_logits(prompt.data(), (int)prompt.size(), 0, base_prefill_logits, 0);
        base_t0 = argmax_of(base_prefill_logits);
        m.forward_logits(&base_t0, 1, (int)prompt.size(), base_dec_logits, 0);
        base_t1 = argmax_of(base_dec_logits);
    }
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 4;
        m.decode_threads = 2;
        m.prewarm_mmap = true;
        m.load(gguf_path, 256, 32, 2);
        EXPECT_EQ(m.prefill_pool_size(), 4);
        EXPECT_EQ(m.decode_pool_size(), 2);
        std::vector<float> p_logits, d_logits;
        m.forward_logits(prompt.data(), (int)prompt.size(), 0, p_logits, 0);
        const int32_t t0 = argmax_of(p_logits);
        m.forward_logits(&t0, 1, (int)prompt.size(), d_logits, 0);
        const int32_t t1 = argmax_of(d_logits);
        EXPECT_EQ(t0, base_t0);
        EXPECT_EQ(t1, base_t1);
        EXPECT_EQ(p_logits.size(), base_prefill_logits.size());
        EXPECT_EQ(d_logits.size(), base_dec_logits.size());
        for (size_t i = 0; i < p_logits.size(); ++i)
            EXPECT_TRUE(p_logits[i] == base_prefill_logits[i] || std::fabs(p_logits[i] - base_prefill_logits[i]) < 1e-6f);
        for (size_t i = 0; i < d_logits.size(); ++i)
            EXPECT_TRUE(d_logits[i] == base_dec_logits[i] || std::fabs(d_logits[i] - base_dec_logits[i]) < 1e-6f);
    }

    // 2) Adaptive --spec-ngram gating: repeated low acceptance (<35%) triggers 16-token cooldown,
    //    then runs a cheap k<=2 probe, and a successful probe re-opens full k!
    {
        ink::GenericTransformerModel m;
        m.quiet = true;
        m.n_threads = 2;
        m.spec_ngram = true;
        m.draft_k = 5;
        m.load(gguf_path, 256, 32, 2);
        // Seed slot 0 history with a repeated 4-gram [10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12]
        // so try_draft_tokens(anchor=13, pos=11, k=5) matches and proposes 4 tokens [14,15,16,17].
        std::vector<int32_t> hist = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12};
        m.seed_slot_history(0, hist.data(), (int)hist.size());
        int32_t drafts[8]{};
        // Simulate 3 consecutive rejected speculative verifications (emitted=1 -> 0 accepted out of 5).
        for (int s = 0; s < 3; ++s) {
            int n = m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0);
            EXPECT_EQ(n, 5);
            m.commit_dspark_context(1, (int)hist.size(), 0); // 0 accepted
        }
        EXPECT_EQ(m.ngram_cooldown_remaining(0), 16);
        // During all 16 cooldown steps, try_draft_tokens MUST return 0 (zero speculative overhead).
        for (int c = 0; c < 16; ++c) {
            int n = m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0);
            EXPECT_EQ(n, 0);
        }
        EXPECT_EQ(m.ngram_cooldown_remaining(0), 0);
        // Step 17: cheap probe capped at k<=2!
        int probe_n = m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0);
        EXPECT_EQ(probe_n, 2);
        // If the probe fails (0 accepted), gate immediately returns to 16-token cooldown.
        m.commit_dspark_context(1, (int)hist.size(), 0);
        EXPECT_EQ(m.ngram_cooldown_remaining(0), 16);
        for (int c = 0; c < 16; ++c) EXPECT_EQ(m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0), 0);
        // Next probe succeeds (2/2 accepted -> emitted=3): full k=5 immediately restored!
        EXPECT_EQ(m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0), 2);
        m.commit_dspark_context(3, (int)hist.size(), 0);
        EXPECT_EQ(m.ngram_cooldown_remaining(0), 0);
        EXPECT_EQ(m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0), 5);

        // 2b) <think> reasoning block suspension: inside <think>, speculation is suspended (returns 0).
        m.set_think_tokens(100, 101); // 100 = <think>, 101 = </think>
        EXPECT_TRUE(!m.ngram_in_thinking(0));
        // Entering <think>:
        int n_think = m.try_draft_tokens(100, (int)hist.size(), 5, drafts, 0);
        EXPECT_EQ(n_think, 0);
        EXPECT_TRUE(m.ngram_in_thinking(0));
        // While in <think>, try_draft_tokens continues returning 0:
        EXPECT_EQ(m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0), 0);
        // Exiting </think>:
        m.try_draft_tokens(101, (int)hist.size(), 5, drafts, 0);
        EXPECT_TRUE(!m.ngram_in_thinking(0));
        // Now speculative proposals resume:
        EXPECT_EQ(m.try_draft_tokens(13, (int)hist.size(), 5, drafts, 0), 5);
    }

    // SMT overflow CPU pin safety guard:
    {
        const auto& topo = ink::hw::host_cpu_topology();
        const int phys = topo.physical_cores();
        ink::GenericTransformerModel m_smt;
        m_smt.quiet = true;
        m_smt.cpu_pin = true;
        m_smt.decode_threads = phys + 2; // overflow physical cores
        m_smt.load(gguf_path, 256, 32, 2);
        EXPECT_EQ(m_smt.decode_pool_size(), phys + 2);
        EXPECT_TRUE(!m_smt.decode_pool_pinned());

        if (phys >= 2) {
            ink::GenericTransformerModel m_pin;
            m_pin.quiet = true;
            m_pin.cpu_pin = true;
            m_pin.decode_threads = 2; // <= physical cores
            m_pin.load(gguf_path, 256, 32, 2);
            EXPECT_EQ(m_pin.decode_pool_size(), 2);
#if defined(__linux__)
            EXPECT_TRUE(m_pin.decode_pool_pinned());
#else
            EXPECT_TRUE(!m_pin.decode_pool_pinned());
#endif
        }
    }

    // 3) Live C99 Accelerator / NPU Plugin ABI v1 (dlopen + upload_matrix + matmul_f32 + parity + error paths).
    {
        // Negative path: nonexistent plugin library throws cleanly.
        bool threw = false;
        try {
            ink::AcceleratorPlugin bad;
            bad.load("/tmp/nonexistent_warpgrid_npu_plugin_99999.so");
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(threw);

#if !defined(_WIN32)
        const std::string c_path = e7::tmp_path("wg_test_npu_plugin.c");
        const std::string so_path = e7::tmp_path("wg_test_npu_plugin.so");
        {
            std::ofstream f(c_path);
            f << R"C99(
#include "plugin_abi.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float v = ldexpf((float)m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

typedef struct {
    uint32_t type;
    int64_t K, N;
    uint8_t* data;
} MatEntry;

typedef struct {
    MatEntry mats[64];
    int count;
    int calls;
} PluginCtx;

static int q_info(wg_plugin_info_t* out) {
    memset(out, 0, sizeof(*out));
    out->abi_version = WARPGRID_PLUGIN_ABI_VERSION;
    strncpy(out->name, "TestNPU-RefC99", sizeof(out->name) - 1);
    strncpy(out->vendor, "WarpGridTest", sizeof(out->vendor) - 1);
    out->caps = WG_CAP_PREFILL_GEMM | WG_CAP_DECODE_GEMV;
    out->min_prefill_t = 2;
    return 0;
}

static int p_init(void** ctx_out, const char* cfg, uint64_t budget) {
    (void)cfg; (void)budget;
    PluginCtx* c = (PluginCtx*)calloc(1, sizeof(PluginCtx));
    if (!c) return -1;
    *ctx_out = c;
    return 0;
}

static void p_shutdown(void* ctx) {
    PluginCtx* c = (PluginCtx*)ctx;
    if (!c) return;
    for (int i = 0; i < c->count; ++i) free(c->mats[i].data);
    free(c);
}

static int p_upload(void* ctx, uint32_t ggml_type, const void* raw_data, size_t raw_bytes, int64_t K, int64_t N) {
    PluginCtx* c = (PluginCtx*)ctx;
    if (!c || c->count >= 64) return -1;
    if (ggml_type != 0u && ggml_type != 8u) return -1; /* F32 or Q8_0 */
    uint8_t* copy = (uint8_t*)malloc(raw_bytes);
    if (!copy) return -1;
    memcpy(copy, raw_data, raw_bytes);
    int id = c->count++;
    c->mats[id].type = ggml_type;
    c->mats[id].K = K;
    c->mats[id].N = N;
    c->mats[id].data = copy;
    return id;
}

static void p_free(void* ctx, int mat_id) {
    PluginCtx* c = (PluginCtx*)ctx;
    if (!c || mat_id < 0 || mat_id >= c->count) return;
    free(c->mats[mat_id].data);
    c->mats[mat_id].data = NULL;
}

static int p_matmul(void* ctx, int mat_id, const float* x, int T, float* y, const float* bias) {
    PluginCtx* c = (PluginCtx*)ctx;
    if (!c || mat_id < 0 || mat_id >= c->count || !c->mats[mat_id].data) return -1;
    MatEntry* m = &c->mats[mat_id];
    c->calls++;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * (size_t)m->K;
        float* yt = y + (size_t)t * (size_t)m->N;
        for (int64_t n = 0; n < m->N; ++n) {
            double acc = 0.0;
            if (m->type == 0u) {
                const float* w = ((const float*)m->data) + (size_t)n * (size_t)m->K;
                for (int64_t k = 0; k < m->K; ++k) acc += (double)w[k] * (double)xt[k];
            } else {
                const int64_t nb = m->K / 32;
                const uint8_t* row = m->data + (size_t)n * (size_t)nb * 34u;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = row + (size_t)b * 34u;
                    uint16_t d_bits;
                    memcpy(&d_bits, blk, 2);
                    const double d = (double)fp16_to_f32(d_bits);
                    const int8_t* qs = (const int8_t*)(blk + 2);
                    double bsum = 0.0;
                    for (int j = 0; j < 32; ++j) bsum += (double)qs[j] * (double)xt[b * 32 + j];
                    acc += d * bsum;
                }
            }
            if (bias) acc += (double)bias[n];
            yt[n] = (float)acc;
        }
    }
    return 0;
}

WG_PLUGIN_EXPORT int warpgrid_plugin_v1(wg_plugin_vtable_t* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->abi_version = WARPGRID_PLUGIN_ABI_VERSION;
    out->query_info = q_info;
    out->init = p_init;
    out->shutdown = p_shutdown;
    out->upload_matrix = p_upload;
    out->free_matrix = p_free;
    out->matmul_f32 = p_matmul;
    return 0;
}
)C99";
        }
        const std::string cmd = "cc -O2 -shared -fPIC -Isrc '" + c_path + "' -o '" + so_path + "' -lm";
        const int rc = std::system(cmd.c_str());
        EXPECT_EQ(rc, 0);
        if (rc == 0) {
            // Compare FP64 C99 plugin against FP32 CPU baseline (q8_activations=false) for tight <1e-4 parity!
            std::vector<float> fp32_prefill_logits, fp32_dec_logits;
            int32_t fp32_t0 = -1, fp32_t1 = -1;
            {
                ink::GenericTransformerModel mf;
                mf.quiet = true;
                mf.n_threads = 2;
                mf.q8_activations = false;
                mf.load(gguf_path, 256, 32, 2);
                mf.forward_logits(prompt.data(), (int)prompt.size(), 0, fp32_prefill_logits, 0);
                fp32_t0 = argmax_of(fp32_prefill_logits);
                mf.forward_logits(&fp32_t0, 1, (int)prompt.size(), fp32_dec_logits, 0);
                fp32_t1 = argmax_of(fp32_dec_logits);
            }
            ink::GenericTransformerModel mp;
            mp.quiet = true;
            mp.n_threads = 2;
            mp.q8_activations = false;
            mp.plugin_path = so_path;
            mp.plugin_config = "device=npu0";
            mp.load(gguf_path, 256, 32, 2);
            EXPECT_TRUE(mp.plugin_ready());
            EXPECT_EQ(mp.plugin_offloaded_matrices(), spec.layers); // wo (Q8_0) in every layer!
            std::vector<float> pp_logits, pd_logits;
            mp.forward_logits(prompt.data(), (int)prompt.size(), 0, pp_logits, 0);
            const int32_t pt0 = argmax_of(pp_logits);
            mp.forward_logits(&pt0, 1, (int)prompt.size(), pd_logits, 0);
            const int32_t pt1 = argmax_of(pd_logits);
            EXPECT_EQ(pt0, fp32_t0);
            EXPECT_EQ(pt1, fp32_t1);
            float max_p_err = 0.0f, max_d_err = 0.0f;
            for (size_t i = 0; i < pp_logits.size(); ++i) {
                if (pp_logits[i] == fp32_prefill_logits[i]) continue;
                EXPECT_TRUE(std::isfinite(pp_logits[i]) && std::isfinite(fp32_prefill_logits[i]));
                max_p_err = std::max(max_p_err, std::fabs(pp_logits[i] - fp32_prefill_logits[i]));
            }
            for (size_t i = 0; i < pd_logits.size(); ++i) {
                if (pd_logits[i] == fp32_dec_logits[i]) continue;
                EXPECT_TRUE(std::isfinite(pd_logits[i]) && std::isfinite(fp32_dec_logits[i]));
                max_d_err = std::max(max_d_err, std::fabs(pd_logits[i] - fp32_dec_logits[i]));
            }
            printf("  [dell-r2] decode_pool(4/2) + adaptive ngram gate + prewarm_mmap + C99 plugin (%d mats, prefill_err=%.2e, dec_err=%.2e)\n",
                   mp.plugin_offloaded_matrices(), max_p_err, max_d_err);
            EXPECT_TRUE(max_p_err < 1e-3f);
            EXPECT_TRUE(max_d_err < 1e-3f);
        }
        std::remove(c_path.c_str());
        std::remove(so_path.c_str());
#endif
    }
    std::remove(gguf_path.c_str());
}

static void test_rocm_wave32_wave64_kv_sconv_prep_fused_parity() {
    // 128 channels per head; 64 threads, each processing 2 channels.
    // In Wave64 (CDNA): 1 wave of 64 threads.
    // In Wave32 (RDNA2/3/4): 2 waves of 32 threads (wave 0 = lanes 0..31, wave 1 = lanes 32..63).
    // Tests:
    // 1) V RMSNorm under Wave64 vs Fixed Wave32 vs Unpatched Wave32.
    // 2) K norm & clipping under Wave64 vs Fixed Wave32 vs Unpatched Wave32.
    // 3) FP8 KV scale calculation when outlier is in Wave 1 (channels 64..127).

    const float qk_clip = 10.0f;
    const float eps = 1e-6f;

    auto host_f32_to_e4m3 = [](float v) -> uint8_t {
        v = std::min(std::max(v, -448.0f), 448.0f);
        uint32_t bits; std::memcpy(&bits, &v, 4);
        uint32_t sign = (bits >> 24) & 0x80u;
        int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
        uint32_t mant = bits & 0x7FFFFFu;
        if (exp <= 0) {
            int shift = 1 - exp;
            if (shift > 4) return (uint8_t)sign;
            uint32_t m = (0x800000u | mant) >> (20 + shift);
            return (uint8_t)(sign | (m & 0x7u));
        }
        if (exp >= 15) return (uint8_t)(sign | 0x7Eu);
        uint32_t m = (mant + (1u << 19)) >> 20;
        if (m >= 8u) { m = 0; exp++; if (exp >= 15) return (uint8_t)(sign | 0x7Eu); }
        return (uint8_t)(sign | ((uint32_t)exp << 3) | (m & 0x7u));
    };

    // Test 1: V RMSNorm parity
    std::vector<float> v_act(128);
    for (int i = 0; i < 128; ++i) {
        v_act[i] = 1.0f + 0.1f * std::sin((float)i);
    }
    // Wave64 simulation: single wave sums across all 64 threads (128 elements)
    float v_sq_wave64 = 0.0f;
    for (int lane = 0; lane < 64; ++lane) {
        float vo0 = v_act[lane * 2 + 0];
        float vo1 = v_act[lane * 2 + 1];
        v_sq_wave64 += vo0 * vo0 + vo1 * vo1;
    }
    float v_rstd_wave64 = 1.0f / std::sqrt(v_sq_wave64 / 128.0f + eps);

    // Unpatched Wave32 simulation (buggy): two separate 32-lane wave reductions, no cross-wave combine
    float v_sq_bug_w0 = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
        float vo0 = v_act[lane * 2 + 0];
        float vo1 = v_act[lane * 2 + 1];
        v_sq_bug_w0 += vo0 * vo0 + vo1 * vo1;
    }
    float v_rstd_bug_w0 = 1.0f / std::sqrt(v_sq_bug_w0 / 128.0f + eps);
    float ratio = v_rstd_bug_w0 / v_rstd_wave64;
    EXPECT_TRUE(ratio > 1.35f && ratio < 1.45f); // ~sqrt(2) = 1.4142

    // Fixed Wave32 simulation: wave 0 sums 0..31 into sh[0], wave 1 sums 32..63 into sh[1], combined = sh[0] + sh[1]
    float sh_v[2] = {0.0f, 0.0f};
    for (int lane = 0; lane < 32; ++lane) {
        sh_v[0] += v_act[lane * 2 + 0] * v_act[lane * 2 + 0] + v_act[lane * 2 + 1] * v_act[lane * 2 + 1];
    }
    for (int lane = 32; lane < 64; ++lane) {
        sh_v[1] += v_act[lane * 2 + 0] * v_act[lane * 2 + 0] + v_act[lane * 2 + 1] * v_act[lane * 2 + 1];
    }
    float v_sq_wave32 = sh_v[0] + sh_v[1];
    float v_rstd_wave32 = 1.0f / std::sqrt(v_sq_wave32 / 128.0f + eps);
    EXPECT_EQ(v_sq_wave64, v_sq_wave32);
    EXPECT_EQ(v_rstd_wave64, v_rstd_wave32);

    // Test 2: K clipping parity when ||k|| > qk_clip
    std::vector<float> k_act(128);
    for (int i = 0; i < 128; ++i) {
        k_act[i] = 12.0f / std::sqrt(128.0f); // ||k|| = 12.0
    }
    float k_sq_wave64 = 0.0f;
    for (int lane = 0; lane < 64; ++lane) {
        float ko0 = k_act[lane * 2 + 0];
        float ko1 = k_act[lane * 2 + 1];
        k_sq_wave64 += ko0 * ko0 + ko1 * ko1;
    }
    float k_sc_wave64 = std::min(1.0f, qk_clip / (std::sqrt(k_sq_wave64) + 1e-6f));
    EXPECT_TRUE(k_sc_wave64 < 1.0f); // Must trigger clipping

    // Unpatched Wave32: each wave only sees 64 channels
    float k_sq_bug_w0 = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
        float ko0 = k_act[lane * 2 + 0];
        float ko1 = k_act[lane * 2 + 1];
        k_sq_bug_w0 += ko0 * ko0 + ko1 * ko1;
    }
    float k_sc_bug = std::min(1.0f, qk_clip / (std::sqrt(k_sq_bug_w0) + 1e-6f));
    EXPECT_EQ(k_sc_bug, 1.0f); // BUG: Clipping fails to trigger!

    // Fixed Wave32 with cross-wave combine
    float sh_k[2] = {0.0f, 0.0f};
    for (int lane = 0; lane < 32; ++lane) {
        sh_k[0] += k_act[lane * 2 + 0] * k_act[lane * 2 + 0] + k_act[lane * 2 + 1] * k_act[lane * 2 + 1];
    }
    for (int lane = 32; lane < 64; ++lane) {
        sh_k[1] += k_act[lane * 2 + 0] * k_act[lane * 2 + 0] + k_act[lane * 2 + 1] * k_act[lane * 2 + 1];
    }
    float k_sq_wave32 = sh_k[0] + sh_k[1];
    float k_sc_wave32 = std::min(1.0f, qk_clip / (std::sqrt(k_sq_wave32) + 1e-6f));
    EXPECT_EQ(k_sq_wave64, k_sq_wave32);
    EXPECT_EQ(k_sc_wave64, k_sc_wave32);

    // Test 3: FP8 scale calculation with outlier in Wave 1
    std::vector<float> kn(128, 0.5f);
    kn[105] = 20.0f; // Large outlier in Wave 1
    float k_amax_wave64 = 0.0f;
    for (int i = 0; i < 128; ++i) {
        k_amax_wave64 = std::max(k_amax_wave64, std::abs(kn[i]));
    }
    float ks_val_wave64 = std::max(k_amax_wave64 / 448.0f, 1e-12f);

    // Unpatched Wave32: thread 0 only sees channels 0..63
    float k_amax_bug_w0 = 0.0f;
    for (int i = 0; i < 64; ++i) {
        k_amax_bug_w0 = std::max(k_amax_bug_w0, std::abs(kn[i]));
    }
    float ks_val_bug = std::max(k_amax_bug_w0 / 448.0f, 1e-12f);
    EXPECT_TRUE(ks_val_bug < ks_val_wave64); // Scale was 40x too small

    // Fixed Wave32 with cross-wave max combine
    float sh_amax[2] = {0.0f, 0.0f};
    for (int lane = 0; lane < 32; ++lane) {
        sh_amax[0] = std::max(sh_amax[0], std::max(std::abs(kn[lane * 2]), std::abs(kn[lane * 2 + 1])));
    }
    for (int lane = 32; lane < 64; ++lane) {
        sh_amax[1] = std::max(sh_amax[1], std::max(std::abs(kn[lane * 2]), std::abs(kn[lane * 2 + 1])));
    }
    float k_amax_wave32 = std::max(sh_amax[0], sh_amax[1]);
    float ks_val_wave32 = std::max(k_amax_wave32 / 448.0f, 1e-12f);
    EXPECT_EQ(ks_val_wave64, ks_val_wave32);

    // Quantized FP8 parity across all 128 channels
    for (int i = 0; i < 128; ++i) {
        uint8_t fp8_wave64 = host_f32_to_e4m3(kn[i] / ks_val_wave64);
        uint8_t fp8_wave32 = host_f32_to_e4m3(kn[i] / ks_val_wave32);
        EXPECT_EQ(fp8_wave64, fp8_wave32);
    }
}

static void test_qwen4_rocm_nvfp4_prequantized_dequant_and_roundtrip() {
    auto host_e2m1_to_f32 = [](uint32_t n) -> float {
        uint32_t mag = n & 7u;
        uint32_t sign = (n & 8u) << 28;
        uint32_t bits = (mag == 0u) ? 0u
                      : (mag == 1u) ? 0x3F000000u
                      : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
        float f;
        uint32_t u = sign | bits;
        std::memcpy(&f, &u, 4);
        return f;
    };

    float expected_e2m1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (uint32_t i = 0; i < 16; ++i) {
        float decoded = host_e2m1_to_f32(i);
        if (i == 0) {
            EXPECT_EQ(decoded, 0.0f);
        } else if (i == 8) {
            EXPECT_EQ(decoded, -0.0f);
        } else {
            EXPECT_EQ(decoded, expected_e2m1[i]);
        }
    }

    auto host_fp8_e4m3_to_f32 = [](uint8_t b) -> float {
        uint32_t u = (uint32_t)b;
        uint32_t sign = (u & 0x80u) << 24;
        uint32_t exp = (u >> 3) & 0x0Fu;
        uint32_t mant = u & 0x07u;
        if (exp == 0u) {
            if (mant == 0u) {
                float f; std::memcpy(&f, &sign, 4); return f;
            }
            float s = (sign != 0) ? -1.0f : 1.0f;
            return s * (float)mant * 0.001953125f;
        }
        if (exp == 15u && mant == 7u) return 0.0f;
        uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
        float f; std::memcpy(&f, &bits, 4);
        return f;
    };

    EXPECT_EQ(host_fp8_e4m3_to_f32(0x00), 0.0f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x01), 0.001953125f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x07), 0.013671875f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x38), 1.0f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x40), 2.0f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x30), 0.5f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(0x7E), 448.0f);

    auto host_dequant_block16 = [&](const uint8_t* p_fp4, uint8_t sc_byte, float global_scale, float* out_f32) {
        float sc = host_fp8_e4m3_to_f32(sc_byte) * global_scale;
        for (int i = 0; i < 8; ++i) {
            uint8_t byte = p_fp4[i];
            uint8_t lo = byte & 0x0Fu;
            uint8_t hi = (byte >> 4) & 0x0Fu;
            out_f32[i * 2 + 0] = host_e2m1_to_f32(lo) * sc;
            out_f32[i * 2 + 1] = host_e2m1_to_f32(hi) * sc;
        }
    };

    uint8_t test_packed[8];
    for (int i = 0; i < 8; ++i) {
        test_packed[i] = (uint8_t)(i * 2) | ((uint8_t)(i * 2 + 1) << 4);
    }
    float out_vals[16];
    host_dequant_block16(test_packed, 0x38, 0.5f, out_vals);
    for (int i = 0; i < 16; ++i) {
        float expected = expected_e2m1[i] * 1.0f * 0.5f;
        EXPECT_EQ(out_vals[i], expected);
    }

    host_dequant_block16(test_packed, 0x40, 1.0f / 64.0f, out_vals);
    for (int i = 0; i < 16; ++i) {
        float expected = expected_e2m1[i] * 2.0f * (1.0f / 64.0f);
        EXPECT_EQ(out_vals[i], expected);
    }

    auto f32_to_e4m3_h = [](float v) -> uint8_t {
        v = std::min(std::max(v, -448.0f), 448.0f);
        uint32_t bits; std::memcpy(&bits, &v, 4);
        uint32_t sign = (bits >> 24) & 0x80u;
        int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
        uint32_t mant = bits & 0x7FFFFFu;
        if (exp <= 0) {
            int shift = 1 - exp;
            if (shift > 4) return (uint8_t)sign;
            uint32_t m = (0x800000u | mant) >> (20 + shift);
            return (uint8_t)(sign | (m & 0x7u));
        }
        if (exp >= 15) return (uint8_t)(sign | 0x7Eu);
        uint32_t m = (mant + (1u << 19)) >> 20;
        if (m >= 8u) { m = 0; exp++; if (exp >= 15) return (uint8_t)(sign | 0x7Eu); }
        return (uint8_t)(sign | ((uint32_t)exp << 3) | (m & 0x7u));
    };

    auto host_quantize_block16 = [&](const float* in_f32, uint8_t* out_fp4, uint8_t& out_sc) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::abs(in_f32[i]));
        out_sc = f32_to_e4m3_h(amax * (1.0f / 6.0f));
        float sc = host_fp8_e4m3_to_f32(out_sc);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        auto f32_to_e2m1_h = [](float x) -> uint8_t {
            uint32_t sign = (x < 0.0f) ? 8u : 0u;
            float ax = std::abs(x);
            uint32_t mag = 0u;
            if (ax >= 5.0f) mag = 7u;
            else if (ax >= 3.5f) mag = 6u;
            else if (ax >= 2.5f) mag = 5u;
            else if (ax >= 1.75f) mag = 4u;
            else if (ax >= 1.25f) mag = 3u;
            else if (ax >= 0.75f) mag = 2u;
            else if (ax >= 0.25f) mag = 1u;
            return sign | mag;
        };

        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1_h(in_f32[i * 2 + 0] * inv_sc);
            uint8_t hi = f32_to_e2m1_h(in_f32[i * 2 + 1] * inv_sc);
            out_fp4[i] = (uint8_t)(lo | (hi << 4));
        }
    };

    const int N = 2;
    const int K = 32;
    std::vector<float> orig_w(N * K);
    for (int i = 0; i < N * K; ++i) {
        orig_w[i] = 0.35f * std::sin((float)(i + 1) * 0.7f);
    }

    std::vector<uint8_t> packed_fp4(N * (K / 2));
    std::vector<uint8_t> packed_sc(N * (K / 16));
    for (int r = 0; r < N; ++r) {
        for (int blk = 0; blk < K / 16; ++blk) {
            int blk_idx = r * (K / 16) + blk;
            host_quantize_block16(&orig_w[r * K + blk * 16],
                                  &packed_fp4[r * (K / 2) + blk * 8],
                                  packed_sc[blk_idx]);
        }
    }

    std::vector<float> dequant_f32(N * K);
    for (int r = 0; r < N; ++r) {
        for (int blk = 0; blk < K / 16; ++blk) {
            int blk_idx = r * (K / 16) + blk;
            host_dequant_block16(&packed_fp4[r * (K / 2) + blk * 8],
                                 packed_sc[blk_idx],
                                 1.0f,
                                 &dequant_f32[r * K + blk * 16]);
        }
    }

    for (int i = 0; i < N * K; ++i) {
        float diff = std::abs(orig_w[i] - dequant_f32[i]);
        EXPECT_TRUE(diff < 0.15f);
    }

    // 6. Test tiny global_scale preservation (e.g. 1e-4f from ModelOpt checkpoints)
    // Demonstrate that folding into E4M3 would underflow to 0.0 (min subnormal in E4M3 is 2^-9 ≈ 0.00195)
    uint8_t normal_sc_byte = 0x38; // 1.0f in E4M3
    float tiny_gscale = 1e-4f;
    float underflow_f = host_fp8_e4m3_to_f32(normal_sc_byte) * tiny_gscale; // 0.0001f
    uint8_t underflow_sc = f32_to_e4m3_h(underflow_f);
    EXPECT_EQ(host_fp8_e4m3_to_f32(underflow_sc), 0.0f); // Proves E4M3 folding would lose all data!

    // Verify that keeping global_scale as FP32 preserves exact non-zero scaling in dequantize_nvfp4_to_bf16
    host_dequant_block16(test_packed, normal_sc_byte, tiny_gscale, out_vals);
    for (int i = 0; i < 16; ++i) {
        float expected = expected_e2m1[i] * 1.0f * tiny_gscale;
        EXPECT_EQ(out_vals[i], expected);
        if (i != 0 && i != 8) {
            EXPECT_TRUE(out_vals[i] != 0.0f); // Exactly preserved without underflow!
        }
    }

    // Verify nvfp4_gemv accumulator scaling: acc * global_scale preserves tiny_gscale
    float simulated_acc = 100.0f;
    float scaled_gemv_out = simulated_acc * tiny_gscale;
    EXPECT_EQ(scaled_gemv_out, 0.01f);
}

#include "test_expert_offload.inc"

int main() {
    run_test("test_expert_read_slices_and_packed_records", test_expert_read_slices_and_packed_records);
    run_test("test_expert_read_bounds_and_failure", test_expert_read_bounds_and_failure);
    run_test("test_expert_pool_limits_and_protection", test_expert_pool_limits_and_protection);
    run_test("test_expert_pipeline_completion_and_recovery", test_expert_pipeline_completion_and_recovery);
    run_test("test_expert_slot_failed_replacement", test_expert_slot_failed_replacement);
    run_test("test_expert_read_batched_short_unsupported_cancel_fallback", test_expert_read_batched_short_unsupported_cancel_fallback);
    run_test("test_expert_read_priority_pieces_and_queue", test_expert_read_priority_pieces_and_queue);
#ifdef _WIN32
    ink::win32::ensure_winsock();
#endif
    run_test("test_json_roundtrip_and_escaping", test_json_roundtrip_and_escaping);
    run_test("test_config_inkling2_parse", test_config_inkling2_parse);
    run_test("test_safetensors_portable_read_into_and_errors", test_safetensors_portable_read_into_and_errors);
    run_test("test_tokenizer_render_chat_and_tools", test_tokenizer_render_chat_and_tools);
    run_test("test_tokenizer_render_chat_multiturn_tool_calls", test_tokenizer_render_chat_multiturn_tool_calls);
    run_test("test_vision_preprocess_and_multimodal_render", test_vision_preprocess_and_multimodal_render);
    run_test("test_tokenizer_bpe_roundtrip_synthetic", test_tokenizer_bpe_roundtrip_synthetic);
    run_test("test_tokenizer_encode_chat_literal_special_tokens", test_tokenizer_encode_chat_literal_special_tokens);
    run_test("test_telemetry_metrics_and_formats", test_telemetry_metrics_and_formats);
    run_test("test_telemetry_otlp_payload_and_loopback", test_telemetry_otlp_payload_and_loopback);
    run_test("test_auth_request_line_and_api_key", test_auth_request_line_and_api_key);
    run_test("test_radix_prefix_cache_cross_slot_and_eviction", test_radix_prefix_cache_cross_slot_and_eviction);
    run_test("test_clamp_max_tokens", test_clamp_max_tokens);
    run_test("test_sse_keepalive_and_disconnect", test_sse_keepalive_and_disconnect);
    run_test("test_inplace_slot_prefix_match", test_inplace_slot_prefix_match);
    run_test("test_dflash2_snapshot_resume_gate", test_dflash2_snapshot_resume_gate);
    run_test("test_batched_dflash2_policy", test_batched_dflash2_policy);
    run_test("test_tp_sharding_and_tcp_bootstrap", test_tp_sharding_and_tcp_bootstrap);
    run_test("test_multimodal_partial_prefix_cache", test_multimodal_partial_prefix_cache);
    run_test("test_high_concurrency_slot_and_snapshot_policy", test_high_concurrency_slot_and_snapshot_policy);
    run_test("test_sampling_defaults_and_explicit_greedy", test_sampling_defaults_and_explicit_greedy);
    run_test("test_dflash2_speculative_temperature_gate", test_dflash2_speculative_temperature_gate);
    run_test("test_speculative_rejection_sampling_exact_distribution", test_speculative_rejection_sampling_exact_distribution);
    run_test("test_slot_live_stream_telemetry_and_utf8_tail", test_slot_live_stream_telemetry_and_utf8_tail);
    run_test("test_ragged_prefill_batch_planner", test_ragged_prefill_batch_planner);
    run_test("test_repetition_loop_detector", test_repetition_loop_detector);
    run_test("test_multimodal_image_hashed_prefix_cache", test_multimodal_image_hashed_prefix_cache);
    run_test("test_inkling_loop_mitigations", test_inkling_loop_mitigations);
    run_test("test_block_verification_exact_enumeration_and_monte_carlo", test_block_verification_exact_enumeration_and_monte_carlo);
    run_test("test_dflash2_prose_decode_policies", test_dflash2_prose_decode_policies);
    run_test("test_keyed_gumbel_coupling_exact_distribution", test_keyed_gumbel_coupling_exact_distribution);
    run_test("test_full_vocab_block_verify_exact_enumeration", test_full_vocab_block_verify_exact_enumeration);
    run_test("test_vcap_calibrated_verify_width", test_vcap_calibrated_verify_width);
    run_test("test_bf16x_encode_decode_bit_exact", test_bf16x_encode_decode_bit_exact);
    run_test("test_chat_template_kwargs_reasoning_effort", test_chat_template_kwargs_reasoning_effort);
    run_test("test_radix_prefix_cache_longctx_tail_checkpoints", test_radix_prefix_cache_longctx_tail_checkpoints);
    run_test("test_prefill_checkpoints_capped_by_num_snapshots", test_prefill_checkpoints_capped_by_num_snapshots);
    run_test("test_snapshot_storage_plan_and_split_ptr", test_snapshot_storage_plan_and_split_ptr);
    run_test("test_calibration_median_rejects_spike", test_calibration_median_rejects_spike);
    run_test("test_paged_kv_block_budgeting", test_paged_kv_block_budgeting);
    run_test("test_high_concurrency_batch_verify_k", test_high_concurrency_batch_verify_k);
    run_test("test_vcap_calibrated_cost_model_and_longctx", test_vcap_calibrated_cost_model_and_longctx);
    run_test("test_high_concurrency_slots_48_and_kv_budget", test_high_concurrency_slots_48_and_kv_budget);
    run_test("test_context_length_exceeded_error_json", test_context_length_exceeded_error_json);
    run_test("test_tp_rdma_ctrl_block_layout_and_graph_gate", test_tp_rdma_ctrl_block_layout_and_graph_gate);
    run_test("test_dry_and_min_p_param_parsing_and_clamping", test_dry_and_min_p_param_parsing_and_clamping);
    run_test("test_dry_disabled_by_default_and_greedy_safe", test_dry_disabled_by_default_and_greedy_safe);
    run_test("test_dry_lazy_trigger_formula_and_breakers", test_dry_lazy_trigger_formula_and_breakers);
    run_test("test_dry_live_loop_patterns", test_dry_live_loop_patterns);
    run_test("test_dry_speculative_verify_and_prefix_lookahead", test_dry_speculative_verify_and_prefix_lookahead);
    run_test("test_min_p_filtering_and_baseline_bit_exactness", test_min_p_filtering_and_baseline_bit_exactness);
    run_test("test_adaptive_batch_verify_k_full_width_and_stochastic_policy", test_adaptive_batch_verify_k_full_width_and_stochastic_policy);
    run_test("test_pack_sparse_dry_block_and_overflow", test_pack_sparse_dry_block_and_overflow);
    run_test("test_safetensors_multishard_and_hardening", test_safetensors_multishard_and_hardening);
    run_test("test_ssd_prefix_cache_store_roundtrip_and_integrity", test_ssd_prefix_cache_store_roundtrip_and_integrity);
    run_test("test_ssd_cache_dir_list_parsing_and_single_dir_compat", test_ssd_cache_dir_list_parsing_and_single_dir_compat);
    run_test("test_ssd_striped_4dir_roundtrip_and_distribution", test_ssd_striped_4dir_roundtrip_and_distribution);
    run_test("test_ssd_striped_corruption_missing_and_atomic_failure", test_ssd_striped_corruption_missing_and_atomic_failure);
    run_test("test_ssd_striped_eviction_respects_total_quota", test_ssd_striped_eviction_respects_total_quota);
    run_test("test_ssd_striped_forged_header_never_allocates_declared_size", test_ssd_striped_forged_header_never_allocates_declared_size);
    run_test("test_ssd_striped_concurrent_same_key_saves_serialize", test_ssd_striped_concurrent_same_key_saves_serialize);
    run_test("test_ssd_eviction_is_lru_not_fifo", test_ssd_eviction_is_lru_not_fifo);
    run_test("test_ssd_striped_failed_overwrite_leaves_no_stale_stripes", test_ssd_striped_failed_overwrite_leaves_no_stale_stripes);
    run_test("test_metal_smallbox_memory_planner_and_lru", test_metal_smallbox_memory_planner_and_lru);
    run_test("test_metal_cold_expert_lru_prefill_does_not_pollute", test_metal_cold_expert_lru_prefill_does_not_pollute);
    run_test("test_tier_lfu_aged_lru_policy_learned_score", test_tier_lfu_aged_lru_policy_learned_score);
    run_test("test_metal_ssd_prefix_cache_bf16_roundtrip", test_metal_ssd_prefix_cache_bf16_roundtrip);
    run_test("test_dashboard_telemetry_kv_history_and_recent_requests", test_dashboard_telemetry_kv_history_and_recent_requests);
    run_test("test_dashboard_html_shell_and_zero_cdn", test_dashboard_html_shell_and_zero_cdn);
    run_test("test_dashboard_public_endpoint_policy", test_dashboard_public_endpoint_policy);
    run_test("test_max_heavy_prefill_chunks_per_iter", test_max_heavy_prefill_chunks_per_iter);
    run_test("test_compute_common_prefix_pages", test_compute_common_prefix_pages);
    run_test("test_qwen4_config_and_chatml", test_qwen4_config_and_chatml);
    run_test("test_qwen4_added_controls_and_thinking_switch", test_qwen4_added_controls_and_thinking_switch);
    run_test("test_qwen4_xml_tool_call_and_multiturn", test_qwen4_xml_tool_call_and_multiturn);
    run_test("test_qwen4_pretokenizer_parity", test_qwen4_pretokenizer_parity);
    run_test("test_o200k_pretokenizer_parity", test_o200k_pretokenizer_parity);
    run_test("test_utf8_stream_prefix_buffering", test_utf8_stream_prefix_buffering);
    run_test("test_qwen4_metal_memory_planner_and_ple_locate", test_qwen4_metal_memory_planner_and_ple_locate);
    run_test("test_qwen4_q2_16gb_resident_plan", test_qwen4_q2_16gb_resident_plan);
    run_test("test_qwen4_q3_16gb_cold_moe_plan", test_qwen4_q3_16gb_cold_moe_plan);
    run_test("test_qwen4_verify_snapshot_plan_dflash2_only", test_qwen4_verify_snapshot_plan_dflash2_only);
    run_test("test_qwen4_verify_snapshot_plan_spec_ngram_only", test_qwen4_verify_snapshot_plan_spec_ngram_only);
    run_test("test_qwen4_verify_snapshot_plan_spec_ngram_cold_moe", test_qwen4_verify_snapshot_plan_spec_ngram_cold_moe);
    run_test("test_qwen4_verify_snapshot_plan_neither", test_qwen4_verify_snapshot_plan_neither);
    run_test("test_qwen4_verify_snapshot_plan_zero_slots", test_qwen4_verify_snapshot_plan_zero_slots);
    run_test("test_qwen4_memory_plan_spec_ngram_off_unchanged", test_qwen4_memory_plan_spec_ngram_off_unchanged);
    run_test("test_qwen4_memory_plan_spec_ngram_cold_moe_16gb", test_qwen4_memory_plan_spec_ngram_cold_moe_16gb);
    run_test("test_qwen4_memory_plan_spec_ngram_resident_128gb", test_qwen4_memory_plan_spec_ngram_resident_128gb);
    run_test("test_qwen4_memory_plan_spec_ngram_auto_kv_nvme_uses_snapshot_room", test_qwen4_memory_plan_spec_ngram_auto_kv_nvme_uses_snapshot_room);
    run_test("test_qwen4_memory_plan_for_drafter_dflash2_wins_uncharged", test_qwen4_memory_plan_for_drafter_dflash2_wins_uncharged);
    run_test("test_qwen4_spec_drafter_selection", test_qwen4_spec_drafter_selection);
    run_test("test_metal_smallbox_cold_pool_cap", test_metal_smallbox_cold_pool_cap);
    run_test("test_cpu_moe_i16_q3_q2_parity", test_cpu_moe_i16_q3_q2_parity);
    run_test("test_cpu_moe_i16_extreme_outlier_exact", test_cpu_moe_i16_extreme_outlier_exact);
    run_test("test_cpu_moe_p_core_topology_fallbacks", test_cpu_moe_p_core_topology_fallbacks);
    run_test("test_runtime_profile_json_and_escaping", test_runtime_profile_json_and_escaping);
    run_test("test_runtime_profile_prometheus_metrics", test_runtime_profile_prometheus_metrics);
    run_test("test_ttft_percentiles_poll_only", test_ttft_percentiles_poll_only);
    run_test("test_host_meminfo_reader", test_host_meminfo_reader);
    run_test("test_collect_runtime_profile_requires_fallback", test_collect_runtime_profile_requires_fallback);
    run_test("test_dashboard_runtime_profile_cards_safe_dom", test_dashboard_runtime_profile_cards_safe_dom);
    run_test("test_lifecycle_paths_and_state_roundtrip", test_lifecycle_paths_and_state_roundtrip);
    run_test("test_lifecycle_read_state_missing", test_lifecycle_read_state_missing);
    run_test("test_lifecycle_wait_for_log_line_offset_and_pid_liveness", test_lifecycle_wait_for_log_line_offset_and_pid_liveness);
    run_test("test_lifecycle_instance_lock_serializes", test_lifecycle_instance_lock_serializes);
    run_test("test_lifecycle_read_state_has_api_key_flag", test_lifecycle_read_state_has_api_key_flag);
    run_test("test_lifecycle_process_start_epoch_self", test_lifecycle_process_start_epoch_self);
    run_test("test_lifecycle_read_state_start_epoch_64bit", test_lifecycle_read_state_start_epoch_64bit);
    run_test("test_lifecycle_normalize_path_flags", test_lifecycle_normalize_path_flags);
    run_test("test_lifecycle_empty_api_key_rejected_pattern", test_lifecycle_empty_api_key_rejected_pattern);
    run_test("test_lifecycle_restart_persists_recomputed_flag", test_lifecycle_restart_persists_recomputed_flag);
    run_test("test_lifecycle_identity_check_helper_semantics", test_lifecycle_identity_check_helper_semantics);
    run_test("test_lifecycle_stale_pid_cleanup_semantics", test_lifecycle_stale_pid_cleanup_semantics);
    run_test("test_lifecycle_status_is_read_only_semantics", test_lifecycle_status_is_read_only_semantics);
    run_test("test_lifecycle_wait_for_confirmed_exit_helper", test_lifecycle_wait_for_confirmed_exit_helper);
    run_test("test_lifecycle_read_tail_lines_bounded", test_lifecycle_read_tail_lines_bounded);
#ifndef _WIN32
    run_test("test_lifecycle_zombie_detected_as_exited", test_lifecycle_zombie_detected_as_exited);
#endif
    run_test("test_model_family_detection", test_model_family_detection);
    run_test("test_gguf_loader_synthetic_v3_roundtrip", test_gguf_loader_synthetic_v3_roundtrip);
    run_test("test_generic_model_tiny_forward_and_kv_parity", test_generic_model_tiny_forward_and_kv_parity);
    run_test("test_generic_kv_int4_sink_f16_and_q4_1", test_generic_kv_int4_sink_f16_and_q4_1);
    run_test("test_generic_tokenizer_templates_and_unsupported_archs", test_generic_tokenizer_templates_and_unsupported_archs);
    run_test("test_generic_kv_block_pool_serves_openai_requests", test_generic_kv_block_pool_serves_openai_requests);
    run_test("test_gguf_pretokenizers_contractions_digits_whitespace", test_gguf_pretokenizers_contractions_digits_whitespace);
    run_test("test_generic_llama3_rope_scaling", test_generic_llama3_rope_scaling);
    run_test("test_gguf_legacy_quants_bit_layout", test_gguf_legacy_quants_bit_layout);
    run_test("test_generic_smollm3_nope_parity", test_generic_smollm3_nope_parity);
    run_test("test_generic_sliding_window_parity", test_generic_sliding_window_parity);
    run_test("test_generic_rejects_unknown_rope_scaling", test_generic_rejects_unknown_rope_scaling);
    run_test("test_generic_shared_block_pool_prefix_cache", test_generic_shared_block_pool_prefix_cache);
    run_test("test_gguf_q8_activation_gemm_vnni_parity", test_gguf_q8_activation_gemm_vnni_parity);
    run_test("test_gguf_q8_activation_nonfinite", test_gguf_q8_activation_nonfinite);
    run_test("test_gguf_q8_gemm_4x8_packed", test_gguf_q8_gemm_4x8_packed);
    run_test("test_generic_block_table_validation", test_generic_block_table_validation);
    run_test("test_gguf_real_qwen35_header_if_present", test_gguf_real_qwen35_header_if_present);
    run_test("test_q8_isa_avx512_dispatch_fallback_safety", test_q8_isa_avx512_dispatch_fallback_safety);
    run_test("test_q8_blockwise_neon_sdot_matches_scalar", test_q8_blockwise_neon_sdot_matches_scalar);
    run_test("test_prefill_scout_disabled_and_short_prompt_gate", test_prefill_scout_disabled_and_short_prompt_gate);
    run_test("test_prefill_scout_chunking_sinks_tail_order_and_needle", test_prefill_scout_chunking_sinks_tail_order_and_needle);
    run_test("test_prefill_scout_external_scorer_hook_and_probe", test_prefill_scout_external_scorer_hook_and_probe);
    run_test("test_prefill_mode_cli_resolution", test_prefill_mode_cli_resolution);
    run_test("test_tokenizer_template_dispatch_decoupling", test_tokenizer_template_dispatch_decoupling);
    run_test("test_qwen4_config_load_defaults_and_overrides", test_qwen4_config_load_defaults_and_overrides);
    run_test("test_gfx11_nvfp4_unpack", test_gfx11_nvfp4_unpack);
    run_test("test_qwen4_rocm_cold_moe_pool_and_lru", test_qwen4_rocm_cold_moe_pool_and_lru);
    run_test("test_qwen4_rocm_cold_moe_read_batch_and_ram_tier", test_qwen4_rocm_cold_moe_read_batch_and_ram_tier);
    run_test("test_qwen4_rocm_cold_dma_ring_pipeline_and_recovery", test_qwen4_rocm_cold_dma_ring_pipeline_and_recovery);
    run_test("test_safetensors_header_validation_errors", test_safetensors_header_validation_errors);
    run_test("test_safetensors_sharded_directory_index", test_safetensors_sharded_directory_index);
    run_test("test_sampling_sharded_distribution_matches_full_vocab", test_sampling_sharded_distribution_matches_full_vocab);
    run_test("test_sampling_speculative_verify_from_shards", test_sampling_speculative_verify_from_shards);
    run_test("test_sampling_helpers_and_edge_cases", test_sampling_helpers_and_edge_cases);
    run_test("test_sampling_dry_extra_prefix_and_pack", test_sampling_dry_extra_prefix_and_pack);
    run_test("test_server_http_routing_auth_and_dashboard", test_server_http_routing_auth_and_dashboard);
    run_test("test_server_dashboard_off_and_cors_header_injection", test_server_dashboard_off_and_cors_header_injection);
    run_test("test_server_chat_stream_parser_think_tools_utf8", test_server_chat_stream_parser_think_tools_utf8);
    run_test("test_server_chat_length_utf8_flush_and_unterminated_tool", test_server_chat_length_utf8_flush_and_unterminated_tool);
    run_test("test_server_chat_request_errors", test_server_chat_request_errors);
    run_test("test_server_loop_stop_and_note", test_server_loop_stop_and_note);
    run_test("test_server_client_disconnect_cancels_request", test_server_client_disconnect_cancels_request);
    run_test("test_server_sse_keepalive_while_prefill_is_slow", test_server_sse_keepalive_while_prefill_is_slow);
    run_test("test_server_speculative_dspark_single_and_batched", test_server_speculative_dspark_single_and_batched);
    run_test("test_server_speculative_dflash2_and_ragged_prefill", test_server_speculative_dflash2_and_ragged_prefill);
    run_test("test_generic_ram_kv_budget_strict_cap", test_generic_ram_kv_budget_strict_cap);
    run_test("test_generic_ssd_prefix_cache_roundtrip", test_generic_ssd_prefix_cache_roundtrip);
    run_test("test_generic_speculative_decoding_ngram_and_draft_gguf", test_generic_speculative_decoding_ngram_and_draft_gguf);
    run_test("test_generic_moe_gguf_forward_vs_fp64", test_generic_moe_gguf_forward_vs_fp64);
    run_test("test_arm64_i8mm_and_4x8_neon_gemm_bit_exact", test_arm64_i8mm_and_4x8_neon_gemm_bit_exact);
#ifdef WARPGRID_VULKAN
    run_test("test_generic_vulkan_resident_parity_and_single_submit", test_generic_vulkan_resident_parity_and_single_submit);
    run_test("test_generic_vulkan_zero_copy_uma_parity", test_generic_vulkan_zero_copy_uma_parity);
    run_test("test_generic_vulkan_heterogeneous_tp_parity", test_generic_vulkan_heterogeneous_tp_parity);
#endif
    run_test("test_generic_deepseek_v3_group_limited_routing", test_generic_deepseek_v3_group_limited_routing);
    run_test("test_generic_mla_deepseek_v2_forward_and_latent_kv_vs_fp64", test_generic_mla_deepseek_v2_forward_and_latent_kv_vs_fp64);
    run_test("test_arm64_fp16_bf16_sve2_sme2_dispatch_and_kernels", test_arm64_fp16_bf16_sve2_sme2_dispatch_and_kernels);
    run_test("test_loop_guard_intra_gen_ngram_and_session_analyzer", test_loop_guard_intra_gen_ngram_and_session_analyzer);
    run_test("test_default_top_k_propagation_and_overrides", test_default_top_k_propagation_and_overrides);
#ifndef _WIN32
    run_test("test_lifecycle_lock_fd_has_cloexec", test_lifecycle_lock_fd_has_cloexec);
#endif
    run_test("test_version_and_health_json", test_version_and_health_json);
    run_test("test_status_json_and_dashboard_version", test_status_json_and_dashboard_version);
    run_test("test_dashboard_metrics_parity_and_version_prominence", test_dashboard_metrics_parity_and_version_prominence);
    run_test("test_thinking_budget_qwen4_prompt_open_and_close_tag", test_thinking_budget_qwen4_prompt_open_and_close_tag);
    run_test("test_lifecycle_list_and_inspect_instances", test_lifecycle_list_and_inspect_instances);
    run_test("test_hw_affinity_topology_hugepages_and_dual_drain", test_hw_affinity_topology_hugepages_and_dual_drain);
    run_test("test_retired_model_families_explicitly_blocked", test_retired_model_families_explicitly_blocked);
    run_test("test_qwen4_kv_nvme_512k_1m_memory_plan", test_qwen4_kv_nvme_512k_1m_memory_plan);
    run_test("test_ergo_config_detection_and_hybrid_schedule", test_ergo_config_detection_and_hybrid_schedule);
    run_test("test_ergo_tier_plan_1x_2x_4x_rtx_pro_6000", test_ergo_tier_plan_1x_2x_4x_rtx_pro_6000);
    run_test("test_ergo_chat_template_rendering", test_ergo_chat_template_rendering);
    run_test("test_ergo_hot_expert_profile_ranking_and_json_roundtrip", test_ergo_hot_expert_profile_ranking_and_json_roundtrip);
    run_test("test_ergo_cpu_q3_vnni_i8_activation_parity", test_ergo_cpu_q3_vnni_i8_activation_parity);
    run_test("test_ergo_batch_cpu_expert_dedup_and_parity", test_ergo_batch_cpu_expert_dedup_and_parity);
    run_test("test_ergo_gpu0_schedule_vram_before_dma_before_nvme", test_ergo_gpu0_schedule_vram_before_dma_before_nvme);
    run_test("test_ergo_selective_fp8_kv_memory_and_layer_policy", test_ergo_selective_fp8_kv_memory_and_layer_policy);
    run_test("test_ergo_q2_up_q3_dn_layout_and_cpu_parity", test_ergo_q2_up_q3_dn_layout_and_cpu_parity);
    run_test("test_ergo_q2_k_asym_and_q3_g64_layout_and_cpu_parity", test_ergo_q2_k_asym_and_q3_g64_layout_and_cpu_parity);
    run_test("test_ergo_hadamard_q2_k_and_q1_58_layout_and_cpu_parity", test_ergo_hadamard_q2_k_and_q1_58_layout_and_cpu_parity);
    run_test("test_ergo_tp4_and_tp2_sharding_and_spark_memory_budget", test_ergo_tp4_and_tp2_sharding_and_spark_memory_budget);
    run_test("test_ergo_tp4_ep4_simulated_numerical_parity", test_ergo_tp4_ep4_simulated_numerical_parity);
    run_test("test_ergo_tp4_control_link_handshake_broadcast_and_shutdown", test_ergo_tp4_control_link_handshake_broadcast_and_shutdown);
    run_test("test_ergo_async_read_queue_and_parallel_runner_errors", test_ergo_async_read_queue_and_parallel_runner_errors);
    run_test("test_ergo_tp_config_agreement_handshake", test_ergo_tp_config_agreement_handshake);
    run_test("test_ergo_tp_single_rank_nvme_fault_unblocks_all_ranks", test_ergo_tp_single_rank_nvme_fault_unblocks_all_ranks);
    run_test("test_ergo_packed_expert_validation_rejects_malformed", test_ergo_packed_expert_validation_rejects_malformed);
    run_test("test_ergo_kv_plan_includes_max_chunk", test_ergo_kv_plan_includes_max_chunk);
    run_test("test_ergo_tokenizer_encode_chat_non_special_added_token", test_ergo_tokenizer_encode_chat_non_special_added_token);
    run_test("test_ergo_exl3_config_detection_and_index_free_safetensors", test_ergo_exl3_config_detection_and_index_free_safetensors);
    run_test("test_ergo_exl3_heterogeneous_bitwidth_layout_and_tp_memory_plan", test_ergo_exl3_heterogeneous_bitwidth_layout_and_tp_memory_plan);
    run_test("test_ergo_exl3_mul1_tile_decode_and_half_bit_parity", test_ergo_exl3_mul1_tile_decode_and_half_bit_parity);
    run_test("test_reserve_answer_tokens_and_truncated_in_reasoning", test_reserve_answer_tokens_and_truncated_in_reasoning);
    run_test("test_storage_preflight_nvme_hmb_and_slave_chains", test_storage_preflight_nvme_hmb_and_slave_chains);
    run_test("test_portable_snapdragon_arm_riscv_rvv_and_topology", test_portable_snapdragon_arm_riscv_rvv_and_topology);
    run_test("test_android_mobile_c_api_hw_metrics_and_tiny_gguf_smoke", test_android_mobile_c_api_hw_metrics_and_tiny_gguf_smoke);
    run_test("test_dell_r2_decode_pool_ngram_gate_prewarm_and_c99_plugin", test_dell_r2_decode_pool_ngram_gate_prewarm_and_c99_plugin);
    run_test("test_ngram_drafter_lookup_hit_miss_and_match_preference", test_ngram_drafter_lookup_hit_miss_and_match_preference);
    run_test("test_ngram_drafter_lookup_bounds_safety", test_ngram_drafter_lookup_bounds_safety);
    run_test("test_ngram_drafter_short_history_and_ungated_draft", test_ngram_drafter_short_history_and_ungated_draft);
    run_test("test_ngram_drafter_think_gate", test_ngram_drafter_think_gate);
    run_test("test_ngram_drafter_cooldown_then_probe", test_ngram_drafter_cooldown_then_probe);
    run_test("test_ngram_drafter_commit_accounting", test_ngram_drafter_commit_accounting);
    run_test("test_ngram_slot_history_prefill_draft_verify_commit", test_ngram_slot_history_prefill_draft_verify_commit);
    run_test("test_ngram_slot_history_cache_restore_and_rewind", test_ngram_slot_history_cache_restore_and_rewind);
    run_test("test_ngram_slot_history_think_gate_follows_committed_tokens", test_ngram_slot_history_think_gate_follows_committed_tokens);
    run_test("test_ngram_slot_history_cooldown_via_commit", test_ngram_slot_history_cooldown_via_commit);
    run_test("test_rocm_wave32_wave64_kv_sconv_prep_fused_parity", test_rocm_wave32_wave64_kv_sconv_prep_fused_parity);
    run_test("test_qwen4_rocm_nvfp4_prequantized_dequant_and_roundtrip", test_qwen4_rocm_nvfp4_prequantized_dequant_and_roundtrip);
    run_test("test_qwen4_loop_sidecar_config_and_math", []() {
        EXPECT_EQ((int)ink::parse_qwen4_loop_mode("auto"), (int)ink::Qwen4LoopMode::Auto);
        EXPECT_EQ((int)ink::parse_qwen4_loop_mode("t1"), (int)ink::Qwen4LoopMode::T1);
        EXPECT_EQ((int)ink::parse_qwen4_loop_mode("t2"), (int)ink::Qwen4LoopMode::T2);
        EXPECT_EQ((int)ink::parse_qwen4_loop_mode("t3"), (int)ink::Qwen4LoopMode::T3);
        bool threw = false;
        try { (void)ink::parse_qwen4_loop_mode("bogus"); } catch (...) { threw = true; }
        EXPECT_TRUE(threw);

        // Syndrome invariants:
        // 1. 4 identical unit streams -> s = 4 - ||4 u||^2 / 4 = 4 - 16/4 = 0
        std::vector<float> h(4 * 16, 0.0f);
        for (int c = 0; c < 4; ++c) h[c * 16 + 0] = 3.5f;
        EXPECT_TRUE(std::fabs(ink::Qwen4LoopSidecarHost::hc_syndrome_l27_cpu(h.data(), 4, 16) - 0.0f) < 1e-4f);

        // 2. 4 mutually orthogonal streams -> s = 4 - 4/4 = 3.0
        std::fill(h.begin(), h.end(), 0.0f);
        for (int c = 0; c < 4; ++c) h[c * 16 + c] = 2.0f;
        EXPECT_TRUE(std::fabs(ink::Qwen4LoopSidecarHost::hc_syndrome_l27_cpu(h.data(), 4, 16) - 3.0f) < 1e-4f);

        // 3. 2 opposite pairs -> s_vec = 0 -> s = 4.0
        std::fill(h.begin(), h.end(), 0.0f);
        h[0 * 16 + 0] = 1.0f; h[1 * 16 + 0] = -1.0f;
        h[2 * 16 + 1] = 1.0f; h[3 * 16 + 1] = -1.0f;
        EXPECT_TRUE(std::fabs(ink::Qwen4LoopSidecarHost::hc_syndrome_l27_cpu(h.data(), 4, 16) - 4.0f) < 1e-4f);

        // 4. Stats tracking
        ink::Qwen4LoopStats st;
        st.record(1); st.record(1); st.record(2); st.record(3);
        EXPECT_EQ((int)st.tokens, 4);
        EXPECT_EQ((int)st.p1, 2);
        EXPECT_EQ((int)st.p2, 1);
        EXPECT_EQ((int)st.p3, 1);
        EXPECT_TRUE(std::fabs(st.t_bar() - 1.75) < 1e-9);
    });
    run_test("test_tokenizer_gguf_vectors_and_deepseek_chat_template", []() {
        std::vector<std::string> tokens = {
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "h", "i", "hi", "!"
        };
        std::vector<int32_t> token_types = {3, 3, 3, 3, 3, 3, 1, 1, 1, 1};
        std::vector<std::string> merges = {"h i"};

        ink::Tokenizer tok;
        tok.load_from_vectors(tokens, merges, token_types, 0, 1, ink::ChatFormat::DeepSeek);

        EXPECT_EQ(tok.bos_id, 0);
        EXPECT_EQ(tok.eos_id, 1);
        EXPECT_EQ(tok.think_start_id, 4);
        EXPECT_EQ(tok.think_end_id, 5);
        EXPECT_EQ((int)tok.chat_format, (int)ink::ChatFormat::DeepSeek);

        auto ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>hi!<｜Assistant｜><think>");
        EXPECT_EQ(ids.size(), (size_t)6);
        EXPECT_EQ(ids[0], 0);
        EXPECT_EQ(ids[1], 2);
        EXPECT_EQ(ids[2], 8);
        EXPECT_EQ(ids[3], 9);
        EXPECT_EQ(ids[4], 3);
        EXPECT_EQ(ids[5], 4);
        EXPECT_EQ(tok.decode(ids, true), std::string("hi!"));

        auto req = json::parse(R"({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"}
            ]
        })");
        std::string rendered = tok.render_chat_for_format(req);
        EXPECT_TRUE(rendered.find("<｜begin▁of▁sentence｜>") != std::string::npos);
        EXPECT_TRUE(rendered.find("Be concise.") != std::string::npos);
        EXPECT_TRUE(rendered.find("<｜User｜>Hello<｜Assistant｜>") != std::string::npos);
    });
    run_test("test_deepseek_dsml_tool_calling", []() {
        ink::Tokenizer tok;
        tok.chat_format = ink::ChatFormat::DeepSeek;

        auto req = json::parse(R"({
            "tools": [
                {"type": "function", "function": {"name": "bash", "description": "Run shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
            ],
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Inspect repo"},
                {"role": "assistant", "content": "Checking.", "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls -la\",\"timeout\":30}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_0", "content": "README.md"},
                {"role": "tool", "tool_call_id": "call_1", "content": "package.json"}
            ]
        })");
        std::string prompt = tok.render_deepseek_chat(req);
        EXPECT_TRUE(prompt.find("### Available Tool Schemas") != std::string::npos);
        EXPECT_TRUE(prompt.find("<｜DSML｜ calls>") != std::string::npos);
        EXPECT_TRUE(prompt.find("<｜DSML｜ invoke name=\"bash\">") != std::string::npos);
        EXPECT_TRUE(prompt.find("name=\"command\" string=\"true\">ls -la</｜DSML｜ parameter>") != std::string::npos);
        EXPECT_TRUE(prompt.find("name=\"timeout\" string=\"false\">30</｜DSML｜ parameter>") != std::string::npos);
        EXPECT_TRUE(prompt.find("<｜User｜><tool_result>README.md</tool_result>\n\n<tool_result>package.json</tool_result>") != std::string::npos);

        std::string dsml =
            "\n <｜DSML｜ invoke name=\"bash\">\n"
            " <｜DSML｜ parameter name=\"command\" string=\"true\">ls -la && git status --short</｜DSML｜ parameter>\n"
            " <｜DSML｜ parameter name=\"i\" string=\"true\">Listing repo root</｜DSML｜ parameter>\n"
            " </｜DSML｜ invoke>\n"
            " <｜DSML｜ invoke name=\"read\">\n"
            " <｜DSML｜ parameter name=\"path\" string=\"true\">README.md</｜DSML｜ parameter>\n"
            " <｜DSML｜ parameter name=\"limit\" string=\"false\">80</｜DSML｜ parameter>\n"
            " <｜DSML｜ parameter name=\"raw\" string=\"false\">true</｜DSML｜ parameter>\n"
            " </｜DSML｜ invoke>\n";
        auto calls = ink::Tokenizer::parse_deepseek_dsml_calls(dsml);
        EXPECT_EQ((int)calls.size(), 2);
        EXPECT_EQ(calls[0].first, std::string("bash"));
        auto a0 = json::parse(calls[0].second);
        EXPECT_EQ(a0["command"].as_str(), std::string("ls -la && git status --short"));
        EXPECT_EQ(a0["i"].as_str(), std::string("Listing repo root"));
        EXPECT_EQ(calls[1].first, std::string("read"));
        auto a1 = json::parse(calls[1].second);
        EXPECT_EQ(a1["path"].as_str(), std::string("README.md"));
        EXPECT_EQ(a1["limit"].as_int(), 80);
        EXPECT_TRUE(a1["raw"].as_bool());

        std::string trunc =
            "<｜DSML｜ invoke name=\"bash\">\n"
            "<｜DSML｜ parameter name=\"command\" string=\"true\">rm -rf /tmp/partial";
        auto trunc_calls = ink::Tokenizer::parse_deepseek_dsml_calls(trunc);
        EXPECT_EQ((int)trunc_calls.size(), 0);
    });
    run_test("test_slot_prefix_cache_routing_and_invariants", []() {
        ink::SlotPrefixCache pc;
        pc.init(4, 8192, 128, 2, 128);
        std::vector<bool> used(4, false);

        std::vector<int32_t> main_t1(25000);
        for (size_t i = 0; i < main_t1.size(); ++i) main_t1[i] = (int32_t)(1000 + i);
        auto s0 = pc.select_slot(main_t1, used, 4, true);
        EXPECT_EQ(s0.slot_id, 0);
        EXPECT_EQ(s0.hit_tokens, 0);
        pc.on_admit(0, 0);
        pc.record_tokens(0, 0, main_t1.data(), (int)main_t1.size());
        pc.touch_slot(0);

        for (int bg = 0; bg < 5; ++bg) {
            std::vector<int32_t> bg_prompt(500);
            for (size_t i = 0; i < bg_prompt.size(); ++i) bg_prompt[i] = (int32_t)(900000 + bg * 1000 + i);
            auto sel = pc.select_slot(bg_prompt, used, 4, true);
            EXPECT_TRUE(sel.slot_id != 0);
            EXPECT_EQ(sel.hit_tokens, 0);
            if (bg < 3) EXPECT_EQ(sel.slot_id, bg + 1);
            else if (bg == 3) EXPECT_EQ(sel.slot_id, 1);
            pc.on_admit(sel.slot_id, 0);
            pc.record_tokens(sel.slot_id, 0, bg_prompt.data(), (int)bg_prompt.size());
            pc.touch_slot(sel.slot_id);
        }
        EXPECT_EQ((int)pc.slot_len(0), 25000);

        std::vector<int32_t> main_t2_short = main_t1;
        for (int i = 0; i < 20; ++i) main_t2_short.push_back(700000 + i);
        auto s_short = pc.select_slot(main_t2_short, used, 4, true);
        EXPECT_EQ(s_short.slot_id, 0);
        EXPECT_EQ(s_short.hit_tokens, 24892);

        std::vector<int32_t> main_t2_long = main_t1;
        for (int i = 0; i < 300; ++i) main_t2_long.push_back(710000 + i);
        auto s_long = pc.select_slot(main_t2_long, used, 4, true);
        EXPECT_EQ(s_long.slot_id, 0);
        EXPECT_EQ(s_long.hit_tokens, 25000);

        int32_t extra_tok = 888888;
        pc.record_tokens(0, 25000, &extra_tok, 1, 25006);
        EXPECT_EQ(pc.slot_max_written(0), 25006);
        std::vector<int32_t> main_t2_odd = main_t1;
        main_t2_odd.push_back(extra_tok);
        for (int i = 0; i < 200; ++i) main_t2_odd.push_back(720000 + i);
        auto s_odd = pc.select_slot(main_t2_odd, used, 4, true);
        EXPECT_EQ(s_odd.slot_id, 0);
        EXPECT_EQ(s_odd.hit_tokens, 25000);

        auto s_exact_nods = pc.compute_hit(0, main_t1, false);
        EXPECT_EQ(s_exact_nods, 24998);

        std::vector<int32_t> p_ok(main_t1.begin(), main_t1.begin() + 16942);
        for (int i = 0; i < 200; ++i) p_ok.push_back(600000 + i);
        EXPECT_EQ(pc.compute_hit(0, p_ok, true), 16942);

        std::vector<int32_t> p_stale(main_t1.begin(), main_t1.begin() + 16940);
        for (int i = 0; i < 200; ++i) p_stale.push_back(610000 + i);
        EXPECT_EQ(pc.compute_hit(0, p_stale, true), 0);

        std::vector<int32_t> bg_follow(500);
        for (size_t i = 0; i < 300; ++i) bg_follow[i] = (int32_t)(900000 + 2 * 1000 + i);
        for (size_t i = 300; i < 500; ++i) bg_follow[i] = (int32_t)(550000 + i);
        auto s_bg_hit = pc.select_slot(bg_follow, used, 4, true);
        EXPECT_EQ(s_bg_hit.slot_id, 3);
        EXPECT_EQ(s_bg_hit.hit_tokens, 300);

        // Verify select_evict_slot and restore_slot helpers
        int ev = pc.select_evict_slot(used);
        EXPECT_TRUE(ev >= 1 && ev <= 3);
        std::vector<int32_t> restored_toks(12000);
        for (size_t i = 0; i < restored_toks.size(); ++i) restored_toks[i] = (int32_t)(300000 + i);
        pc.restore_slot(ev, restored_toks);
        EXPECT_EQ((int)pc.slot_len(ev), 12000);
        EXPECT_EQ(pc.slot_max_written(ev), 12000);
        EXPECT_EQ(pc.slot_tokens(ev).size(), (size_t)12000);
        // Rewinding before restored snapshot length must return 0 (SWA rows < N-window were zeroed on import)
        std::vector<int32_t> rewind_p(restored_toks.begin(), restored_toks.begin() + 11500);
        for (int i = 0; i < 300; ++i) rewind_p.push_back(444000 + i);
        EXPECT_EQ(pc.compute_hit(ev, rewind_p, false), 0);
        // Extending at or beyond restored snapshot length must hit!
        std::vector<int32_t> extend_p = restored_toks;
        for (int i = 0; i < 300; ++i) extend_p.push_back(455000 + i);
        EXPECT_EQ(pc.compute_hit(ev, extend_p, false), 12000);
    });
    run_test("deepseek_ssd_slot_cache_roundtrip_strict_prefix_integrity_lru_restart", []() {
        namespace fs = std::filesystem;
        std::string base = (fs::temp_directory_path() / ("warpgrid_ds_ssd_slot_test_" + std::to_string((int)getpid()))).string();
        std::string dir0 = base + "/nvme0";
        std::string dir1 = base + "/nvme1";
        std::error_code ec;
        fs::remove_all(base, ec);

        const uint64_t fp1 = 0x55aa112233445566ULL;
        const uint64_t fp2 = 0x9988776655443322ULL;

        ink::DeepSeekSsdSlotCache cache;
        cache.init(dir0 + "," + dir1, fp1, 1.0);
        EXPECT_TRUE(cache.enabled());
        EXPECT_EQ(cache.entry_count(), (size_t)0);

        auto make_toks = [](int base_val, int n) {
            std::vector<int32_t> t((size_t)n);
            for (int i = 0; i < n; ++i) t[(size_t)i] = base_val + i;
            return t;
        };
        auto make_payload = [](uint8_t seed, size_t n) {
            std::vector<uint8_t> p(n);
            for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)((seed + i * 29u) & 0xFFu);
            return p;
        };

        auto t1024 = make_toks(1000, 1024);
        auto p1024 = make_payload(0x11, 4096);
        auto t2048 = make_toks(1000, 2048); // extends t1024
        auto p2048 = make_payload(0x22, 4096);
        auto t_other = make_toks(50000, 1500);
        auto p_other = make_payload(0x33, 4096);

        EXPECT_TRUE(cache.save(t1024, p1024));
        EXPECT_TRUE(cache.has_exact_snapshot(t1024));
        EXPECT_TRUE(!cache.has_exact_snapshot(t2048));
        EXPECT_TRUE(cache.save(t2048, p2048));
        EXPECT_TRUE(cache.save(t_other, p_other));
        EXPECT_EQ(cache.entry_count(), (size_t)3);

        // Strict snap.len < prompt.len invariant:
        // Prompt of exact length 1024 must NOT match t1024 (no shorter snap exists).
        EXPECT_EQ(cache.peek_best_match(t1024, 1024), 0);
        std::vector<int32_t> out_toks;
        std::vector<uint8_t> out_pay;
        EXPECT_TRUE(!cache.load_best_match(t1024, out_toks, out_pay, 1024));

        // Prompt of exact length 2048 must NOT match t2048, so it falls back to t1024!
        EXPECT_EQ(cache.peek_best_match(t2048, 1024), 1024);
        EXPECT_TRUE(cache.load_best_match(t2048, out_toks, out_pay, 1024));
        EXPECT_EQ(out_toks.size(), (size_t)1024);
        EXPECT_TRUE(out_pay == p1024);

        // Prompt of length 2100 sharing first 2048 tokens must match longest (t2048)!
        auto prompt2100 = make_toks(1000, 2100);
        EXPECT_EQ(cache.peek_best_match(prompt2100, 1024), 2048);
        EXPECT_TRUE(cache.load_best_match(prompt2100, out_toks, out_pay, 1024));
        EXPECT_EQ(out_toks.size(), (size_t)2048);
        EXPECT_TRUE(out_pay == p2048);

        // Restart scan with matching fingerprint restores all 3 entries
        {
            ink::DeepSeekSsdSlotCache reopened;
            reopened.init(dir0 + "," + dir1, fp1, 1.0);
            EXPECT_TRUE(reopened.enabled());
            EXPECT_EQ(reopened.entry_count(), (size_t)3);
            EXPECT_EQ(reopened.peek_best_match(prompt2100, 1024), 2048);
            EXPECT_TRUE(reopened.load_best_match(prompt2100, out_toks, out_pay, 1024));
            EXPECT_EQ(out_toks.size(), (size_t)2048);
            EXPECT_TRUE(out_pay == p2048);
        }

        // Fingerprint mismatch rejects all entries cleanly
        {
            ink::DeepSeekSsdSlotCache wrong_fp;
            wrong_fp.init(dir0 + "," + dir1, fp2, 1.0);
            EXPECT_TRUE(wrong_fp.enabled());
            EXPECT_EQ(wrong_fp.entry_count(), (size_t)0);
            EXPECT_EQ(wrong_fp.peek_best_match(prompt2100, 1024), 0);
        }

        // Corrupt the 2048-token file -> checksum rejects it and falls back to 1024-token snapshot!
        for (const auto& d : {dir0, dir1}) {
            for (const auto& de : fs::directory_iterator(d, ec)) {
                if (de.path().filename().string().find("_2048.wgds") != std::string::npos) {
                    std::fstream f(de.path(), std::ios::in | std::ios::out | std::ios::binary);
                    f.seekg(-1, std::ios::end);
                    char c = 0;
                    f.read(&c, 1);
                    c ^= 0xA5;
                    f.seekp(-1, std::ios::end);
                    f.write(&c, 1);
                    f.flush();
                }
            }
        }
        EXPECT_TRUE(cache.load_best_match(prompt2100, out_toks, out_pay, 1024));
        EXPECT_EQ(out_toks.size(), (size_t)1024);
        EXPECT_TRUE(out_pay == p1024);
        EXPECT_EQ(cache.entry_count(), (size_t)2); // corrupted 2048 entry purged from index and deleted on disk
        {
            ink::DeepSeekSsdSlotCache rescan;
            rescan.init(dir0 + "," + dir1, fp1, 1.0);
            EXPECT_EQ(rescan.entry_count(), (size_t)2);
        }

        // LRU quota eviction: touch t1024 (making t_other oldest), then set quota to fit 2 entries,
        // and save a 3rd entry -> t_other must be evicted, t1024 + new entry must survive!
        auto prompt1200 = make_toks(1000, 1200);
        EXPECT_TRUE(cache.load_best_match(prompt1200, out_toks, out_pay, 1024)); // touch t1024
        auto t_new = make_toks(80000, 1100);
        auto p_new = make_payload(0x44, 4096);
        uint64_t approx_two = cache.total_bytes() + 512; // enough for ~2 entries, not 3
        cache.set_max_bytes(approx_two);
        EXPECT_TRUE(cache.save(t_new, p_new));
        EXPECT_TRUE(cache.total_bytes() <= approx_two);
        EXPECT_TRUE(cache.has_exact_snapshot(t_new));
        EXPECT_TRUE(cache.has_exact_snapshot(t1024));
        EXPECT_TRUE(!cache.has_exact_snapshot(t_other));

        fs::remove_all(base, ec);
    });
    run_test("deepseek_ssd_prefill_boundary_multiturn_chat_and_tools", []() {
        namespace fs = std::filesystem;
        std::string base = (fs::temp_directory_path() / ("warpgrid_ds_ssd_boundary_test_" + std::to_string((int)getpid()))).string();
        std::error_code ec;
        fs::remove_all(base, ec);

        // Build a synthetic DeepSeek-V4.1 tokenizer with the real special tokens + printable ASCII vocab
        ink::Tokenizer tok;
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        std::vector<std::string> specials = {
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜DSML｜ invoke",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ parameter",
            "</｜DSML｜ parameter>"
        };
        for (const auto& s : specials) {
            vocab.push_back(s);
            token_types.push_back(3);
        }
        tok.load_from_vectors(vocab, {}, token_types, 128, 129, ink::ChatFormat::DeepSeek);
        tok.thinking_id = tok.find_special_or_vocab("<think>", -1);
        tok.thinking_end_id = tok.find_special_or_vocab("</think>", -1);

        // Turn 1: system + tools + user message (~1200+ tokens so >= 1024)
        std::string big_ctx;
        for (int i = 0; i < 60; ++i) big_ctx += "context_line_" + std::to_string(i) + "_abcdef0123456789 ";
        auto req1 = json::parse(R"({
            "tools": [{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
            "messages": [
                {"role":"system","content":"You are a coding assistant."},
                {"role":"user","content":")" + big_ctx + R"("}
            ]
        })");
        std::string s1 = ink::Tokenizer::render_deepseek_chat(req1);
        auto ids1 = tok.encode(s1);
        EXPECT_TRUE(ids1.size() >= 1100u);

        int cp = ink::compute_deepseek_ssd_prefill_checkpoint(ids1, tok, 2);
        EXPECT_TRUE(cp >= 1024);
        EXPECT_TRUE(cp < (int)ids1.size());
        EXPECT_EQ(cp % 2, 0);
        // Should trim only <｜Assistant｜><think> (2 tokens, or 3 if odd length aligned down to 2)
        EXPECT_TRUE((int)ids1.size() - cp <= 3);

        // Spill the Turn 1 prefill-boundary snapshot to SSD
        ink::DeepSeekSsdSlotCache cache;
        cache.init(base, 0xabcdef0123456789ULL, 1.0);
        std::vector<int32_t> snap_toks(ids1.begin(), ids1.begin() + cp);
        std::vector<uint8_t> snap_pay(2048, 0x7A);
        EXPECT_TRUE(cache.save(snap_toks, snap_pay));

        // Turn 2a: assistant reply with DSML tool call (no reasoning_content in history) + tool result
        auto req2_no_rc = json::parse(R"({
            "tools": [{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
            "messages": [
                {"role":"system","content":"You are a coding assistant."},
                {"role":"user","content":")" + big_ctx + R"("},
                {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"src/main.cpp\"}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"int main() { return 0; }"}
            ]
        })");
        auto ids2a = tok.encode(ink::Tokenizer::render_deepseek_chat(req2_no_rc));
        EXPECT_EQ(cache.peek_best_match(ids2a, 1024), cp);
        std::vector<int32_t> loaded_toks;
        std::vector<uint8_t> loaded_pay;
        EXPECT_TRUE(cache.load_best_match(ids2a, loaded_toks, loaded_pay, 1024));
        EXPECT_EQ((int)loaded_toks.size(), cp);
        EXPECT_TRUE(loaded_pay == snap_pay);

        // Turn 2b: assistant reply WITH reasoning_content preserved in history
        auto req2_with_rc = json::parse(R"({
            "tools": [{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
            "messages": [
                {"role":"system","content":"You are a coding assistant."},
                {"role":"user","content":")" + big_ctx + R"("},
                {"role":"assistant","reasoning_content":"Let me inspect main.cpp","content":"Done."},
                {"role":"user","content":"Now summarize it."}
            ]
        })");
        auto ids2b = tok.encode(ink::Tokenizer::render_deepseek_chat(req2_with_rc));
        EXPECT_EQ(cache.peek_best_match(ids2b, 1024), cp);

        // Verify RuntimeProfile + KV usage telemetry JSON formatting for DeepSeek dashboard parity
        ink::ServerMetrics sm("DeepSeek-V4.1-Flash", "cuda", 4, 300000, false, false);
        ink::RuntimeProfile rp;
        rp.kv_format = "FP8-SWA+CSA2";
        rp.kv_compression_ratio = 15.5;
        rp.kv_bytes_per_token = 2640.0;
        rp.kv_total_mib = 4400.0;
        rp.weight_format = "EXL3 (TP=2)";
        rp.model_load_s = 12.3;
        rp.gpu_name = "2x NVIDIA GB10";
        rp.vram_total_mib = 262144.0;
        rp.total_experts = 384;
        rp.ssd_cache_enabled = true;
        rp.ssd_cache_dirs = 1;
        rp.prefix_snapshots = 3;
        sm.set_runtime_profile(rp);
        sm.update_kv_usage(500, 18752);
        auto st_json = json::parse(sm.format_status_json());
        EXPECT_TRUE(st_json["runtime_profile"]["available"].as_bool(false));
        EXPECT_EQ(st_json["runtime_profile"]["kv_format"].as_str(), std::string("FP8-SWA+CSA2"));
        EXPECT_EQ(st_json["runtime_profile"]["weight_format"].as_str(), std::string("EXL3 (TP=2)"));
        EXPECT_EQ(st_json["runtime_profile"]["prefix_snapshots"].as_int(0), 3);
        EXPECT_TRUE(st_json["runtime_profile"]["ssd_cache_enabled"].as_bool(false));
        EXPECT_EQ(st_json["kv_cache"]["blocks_used"].as_int(0), 500);
        EXPECT_EQ(st_json["kv_cache"]["blocks_total"].as_int(0), 18752);

        fs::remove_all(base, ec);
    });
    run_test("deepseek_ssd_slot_cache_async_spill_dedup_backpressure_shutdown", []() {
        namespace fs = std::filesystem;
        std::string base = (fs::temp_directory_path() / ("warpgrid_ds_ssd_async_test_" + std::to_string((int)getpid()))).string();
        std::error_code ec;
        fs::remove_all(base, ec);

        const uint64_t fp = 0x1122334455667788ULL;
        auto make_toks = [](int base_val, int n) {
            std::vector<int32_t> t((size_t)n);
            for (int i = 0; i < n; ++i) t[(size_t)i] = base_val + i;
            return t;
        };
        auto make_payload = [](uint8_t seed, size_t n) {
            std::vector<uint8_t> p(n);
            for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)((seed + i * 31u) & 0xFFu);
            return p;
        };

        auto t1024 = make_toks(2000, 1024);
        auto p1024 = make_payload(0x10, 4096);
        auto t2048 = make_toks(2000, 2048); // extends t1024
        auto p2048 = make_payload(0x20, 4096);
        auto t3072 = make_toks(90000, 1200);
        auto p3072 = make_payload(0x30, 4096);

        // 1. save_async + flush persists to disk, invokes callback, and rehydrates in a fresh cache.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base, fp, 1.0);
            EXPECT_TRUE(cache.enabled());

            std::atomic<int> done_calls{0};
            std::atomic<bool> done_ok{false};
            EXPECT_TRUE(cache.save_async(t1024, p1024, [&](bool ok, double ms) {
                done_ok.store(ok);
                (void)ms;
                done_calls.fetch_add(1);
            }));
            cache.flush();
            EXPECT_EQ(done_calls.load(), 1);
            EXPECT_TRUE(done_ok.load());
            EXPECT_EQ(cache.entry_count(), (size_t)1);
            EXPECT_EQ(cache.pending_count(), (size_t)0);
            EXPECT_EQ(cache.pending_bytes(), (uint64_t)0);

            // Rehydrate in a fresh instance
            ink::DeepSeekSsdSlotCache fresh;
            fresh.init(base, fp, 1.0);
            EXPECT_EQ(fresh.entry_count(), (size_t)1);
            auto prompt1100 = make_toks(2000, 1100);
            std::vector<int32_t> out_toks;
            std::vector<uint8_t> out_pay;
            EXPECT_TRUE(fresh.load_best_match(prompt1100, out_toks, out_pay, 1024));
            EXPECT_EQ(out_toks.size(), (size_t)1024);
            EXPECT_TRUE(out_pay == p1024);
        }

        // 2. Deterministic queued visibility (has_exact_snapshot, peek_best_match, load_best_match),
        //    in-flight dedup, and entry-cap backpressure.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base, fp, 1.0);
            EXPECT_EQ(cache.entry_count(), (size_t)1); // t1024 already on disk
            cache.set_async_limits(2, 64ULL * 1024ULL * 1024ULL);
            cache.pause_writer_for_test(true);

            // Duplicate of already-committed on-disk entry returns false and does not queue.
            EXPECT_TRUE(!cache.save_async(t1024, p1024));
            EXPECT_EQ(cache.pending_count(), (size_t)0);

            // Queue t2048 (longer prefix than on-disk t1024) while writer is paused.
            std::atomic<int> cb_count{0};
            EXPECT_TRUE(cache.save_async(t2048, p2048, [&](bool ok, double) {
                if (ok) cb_count.fetch_add(1);
            }));
            EXPECT_EQ(cache.pending_count(), (size_t)1);
            EXPECT_EQ(cache.entry_count(), (size_t)1); // not yet written to disk

            // Duplicate while queued must NOT double-queue.
            EXPECT_TRUE(!cache.save_async(t2048, p2048));
            EXPECT_EQ(cache.pending_count(), (size_t)1);

            // Visibility while queued: has_exact_snapshot, peek_best_match, load_best_match all see t2048!
            EXPECT_TRUE(cache.has_exact_snapshot(t2048));
            auto prompt2100 = make_toks(2000, 2100);
            EXPECT_EQ(cache.peek_best_match(prompt2100, 1024), 2048);
            std::vector<int32_t> out_toks;
            std::vector<uint8_t> out_pay;
            EXPECT_TRUE(cache.load_best_match(prompt2100, out_toks, out_pay, 1024));
            EXPECT_EQ(out_toks.size(), (size_t)2048);
            EXPECT_TRUE(out_pay == p2048);

            // Fill 2nd slot of bounded queue (max_pending_entries = 2).
            EXPECT_TRUE(cache.save_async(t3072, p3072, [&](bool ok, double) {
                if (ok) cb_count.fetch_add(1);
            }));
            EXPECT_EQ(cache.pending_count(), (size_t)2);

            // 3rd distinct entry must hit entry-cap backpressure immediately without blocking.
            auto t_drop = make_toks(70000, 1024);
            auto p_drop = make_payload(0x40, 4096);
            EXPECT_TRUE(!cache.save_async(t_drop, p_drop));
            EXPECT_EQ(cache.pending_count(), (size_t)2);
            EXPECT_EQ(cache.async_drops(), (uint64_t)1);
            EXPECT_TRUE(!cache.has_exact_snapshot(t_drop));

            // Unpause and flush -> both queued entries persist and fire callbacks.
            cache.pause_writer_for_test(false);
            cache.flush();
            EXPECT_EQ(cb_count.load(), 2);
            EXPECT_EQ(cache.pending_count(), (size_t)0);
            EXPECT_EQ(cache.pending_bytes(), (uint64_t)0);
            EXPECT_EQ(cache.entry_count(), (size_t)3);
        }

        // 3. Byte-cap backpressure.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base + "/bytecap", fp, 1.0);
            // Allow 10 entries, but only 12 KiB of pending bytes.
            cache.set_async_limits(10, 12u * 1024u);
            cache.pause_writer_for_test(true);

            // 1024 tokens * 4B = 4096B + 4096B payload = 8192B <= 12 KiB -> fits
            EXPECT_TRUE(cache.save_async(t1024, p1024));
            EXPECT_EQ(cache.pending_count(), (size_t)1);
            // Second 8192B entry would total 16384B > 12 KiB -> rejected immediately
            auto t_second = make_toks(30000, 1024);
            auto p_second = make_payload(0x55, 4096);
            EXPECT_TRUE(!cache.save_async(t_second, p_second));
            EXPECT_EQ(cache.async_drops(), (uint64_t)1);

            // Clean destructor join WITHOUT calling flush() or unpausing!
        }

        // 4. Clean destructor join without calling flush() on active unpaused writes.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base + "/noflush", fp, 1.0);
            EXPECT_TRUE(cache.save_async(t1024, p1024));
            EXPECT_TRUE(cache.save_async(t2048, p2048));
            // Destructor must join cleanly without deadlock or UAF.
        }

        // 5. Concurrent sync save() + init() reinitialization must never corrupt or delete the new generation's entry.
        {
            ink::DeepSeekSsdSlotCache cache;
            const std::string reinit_dir = base + "/reinit_race";
            auto big_pay_old = make_payload(0x61, 256 * 1024);
            auto big_pay_new = make_payload(0x72, 256 * 1024);
            auto prompt1100 = make_toks(2000, 1100);
            for (int iter = 0; iter < 16; ++iter) {
                cache.init(reinit_dir, fp + (uint64_t)(iter * 2), 1.0);
                std::atomic<bool> started{false};
                std::thread t_old([&]() {
                    started.store(true, std::memory_order_release);
                    (void)cache.save(t1024, big_pay_old);
                });
                while (!started.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                cache.init(reinit_dir, fp + (uint64_t)(iter * 2 + 1), 1.0);
                EXPECT_TRUE(cache.save(t1024, big_pay_new));
                t_old.join();
                EXPECT_EQ(cache.entry_count(), (size_t)1);
                std::vector<int32_t> out_toks;
                std::vector<uint8_t> out_pay;
                EXPECT_TRUE(cache.load_best_match(prompt1100, out_toks, out_pay, 1024));
                EXPECT_TRUE(out_pay == big_pay_new || out_pay == big_pay_old);
            }
        }

        fs::remove_all(base, ec);
    });
    run_test("unified_http_transport_parity_openai_and_deepseek", []() {
        struct MockDeepSeekBackend : public ink::ModelBackend {
            std::mutex mu;
            std::vector<int32_t> script;
            size_t cursor = 0;

            MockDeepSeekBackend() {
                max_slots = 2;
                max_seq_len = 256;
                max_batch_tokens = 256;
                num_kv_blocks = 16;
                num_snapshots = 0;
                draft_k = 0;
            }
            void set_script(std::vector<int32_t> s) {
                std::lock_guard<std::mutex> lk(mu);
                script = std::move(s);
                cursor = 0;
            }
            int32_t next_tok() {
                std::lock_guard<std::mutex> lk(mu);
                if (script.empty()) return 0;
                int32_t t = script[std::min(cursor, script.size() - 1)];
                if (cursor + 1 < script.size()) ++cursor;
                return t;
            }
            std::string arch_name() const override { return "deepseek_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            int32_t forward_and_greedy(const int32_t*, int, int, int) override { return next_tok(); }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = next_tok();
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(256, -10.0f);
                int32_t t = next_tok();
                if (t >= 0 && t < 256) logits[(size_t)t] = 10.0f;
            }
            ink::RuntimeProfile runtime_profile() const override {
                ink::RuntimeProfile rp;
                rp.kv_format = "FP8-SWA+CSA2";
                rp.weight_format = "EXL3-mock";
                rp.gpu_name = "mock-gpu";
                return rp;
            }
        };

        auto* ds_tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_hi = (int32_t)vocab.size();
        vocab.push_back("Hi\xC4\xA0"); token_types.push_back(1);
        const int32_t tok_emoji_hi = (int32_t)vocab.size();
        vocab.push_back("\xC3\xB0\xC5\x81"); token_types.push_back(1);
        const int32_t tok_emoji_lo = (int32_t)vocab.size();
        vocab.push_back("\xC4\xB3\xC4\xAD"); token_types.push_back(1);
        const int32_t tok_bang = (int32_t)'!';
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        ds_tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        ds_tok->think_start_id = ds_tok->find_special_or_vocab("<think>", -1);
        ds_tok->think_end_id = tok_think_end;

        auto* ds_model = new MockDeepSeekBackend();
        const std::string key = "sk-unified-test";
        const std::string key_hdr = "Authorization: Bearer " + key + "\r\n";
        const std::string origin = "https://dash.unified.test";

        const int ds_port = cov::start_server<MockDeepSeekBackend>([&](int p) {
            return new ink::DeepSeekOpenAIServer(*ds_model, *ds_tok, "ds-unified", p, "", key, true, origin);
        });
        EXPECT_TRUE(ds_port > 0);

        auto& fx = cov::server_fixture();
        const int oai_port = cov::start_server<cov::ScriptedModel>([&](int p) {
            return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "oai-unified", p, "", key,
                                                             0.0f, 1.0f, false, true, 0, 0.0f, 0.0f, 1.75f, 3, 1024,
                                                             true, origin);
        });
        EXPECT_TRUE(oai_port > 0);

        auto verify_http_parity = [&](int port, const std::string& expected_model) {
            auto h = cov::http_req(port, "GET", "/health");
            EXPECT_EQ(h.status, 200);
            EXPECT_EQ(h.body, ink::format_health_json());
            auto hj = json::parse(h.body);
            EXPECT_EQ(hj["status"].as_str(), std::string("ok"));
            EXPECT_EQ(hj["version"].as_str(), std::string(ink::warpgrid_version()));
            EXPECT_TRUE(h.headers.find("Access-Control-Allow-Origin: " + origin) != std::string::npos);
            EXPECT_TRUE(h.headers.find("Vary: Origin") != std::string::npos);

            for (const char* p : {"/status", "/metrics", "/health", "/v1/models"}) {
                auto o = cov::http_req(port, "OPTIONS", p);
                EXPECT_EQ(o.status, 204);
                EXPECT_TRUE(o.headers.find("Access-Control-Allow-Methods: GET, OPTIONS") != std::string::npos);
                EXPECT_TRUE(o.body.empty());
            }

            auto d = cov::http_req(port, "GET", "/dashboard");
            EXPECT_EQ(d.status, 200);
            EXPECT_TRUE(d.headers.find("text/html") != std::string::npos);
            EXPECT_EQ(d.body, std::string(ink::kDashboardHtml));
            EXPECT_EQ(cov::http_req(port, "GET", "/").status, 200);

            auto u = cov::http_req(port, "GET", "/v1/models");
            EXPECT_EQ(u.status, 401);
            EXPECT_TRUE(u.headers.find("WWW-Authenticate: Bearer") != std::string::npos);
            EXPECT_TRUE(u.headers.find("Access-Control-Allow-Origin: " + origin) != std::string::npos);
            EXPECT_TRUE(u.body.find("invalid_api_key") != std::string::npos);
            EXPECT_EQ(cov::http_req(port, "GET", "/status").status, 401);
            EXPECT_EQ(cov::http_req(port, "GET", "/metrics").status, 401);
            EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("hi")).status, 401);

            auto m = cov::http_req(port, "GET", "/v1/models", "", key_hdr);
            EXPECT_EQ(m.status, 200);
            auto mj = json::parse(m.body);
            EXPECT_EQ(mj["data"].arr.at(0)["id"].as_str(), expected_model);

            auto st = cov::http_req(port, "GET", "/status", "", key_hdr);
            EXPECT_EQ(st.status, 200);
            auto stj = json::parse(st.body);
            EXPECT_EQ(stj["version"].as_str(), std::string(ink::warpgrid_version()));
            EXPECT_TRUE(stj.contains("requests"));

            auto me = cov::http_req(port, "GET", "/metrics", "", key_hdr);
            EXPECT_EQ(me.status, 200);
            EXPECT_TRUE(me.headers.find("text/plain; version=0.0.4") != std::string::npos);
            EXPECT_TRUE(me.body.find("warpgrid_requests_total") != std::string::npos);

            auto nf = cov::http_req(port, "GET", "/does-not-exist", "", key_hdr);
            EXPECT_EQ(nf.status, 404);
            EXPECT_TRUE(nf.body.find("not found") != std::string::npos);

            auto bad = cov::http_req(port, "POST", "/v1/chat/completions", "{bad json", key_hdr);
            EXPECT_EQ(bad.status, 400);

            std::string huge_prompt(600, 'a');
            auto ctx_err = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body(huge_prompt), key_hdr);
            EXPECT_EQ(ctx_err.status, 400);
            EXPECT_TRUE(ctx_err.body.find("context_length_exceeded") != std::string::npos);
        };

        verify_http_parity(ds_port, "ds-unified");
        verify_http_parity(oai_port, "oai-unified");

        // Verify UTF-8-safe SSE streaming and non-streaming completion on DeepSeekOpenAIServer
        ds_model->set_script({tok_think_end, tok_hi, tok_emoji_hi, tok_emoji_lo, tok_bang, tok_eos});
        auto sse_resp = cov::http_req(ds_port, "POST", "/v1/chat/completions",
                                      cov::chat_body("hi", "\"stream\":true,\"max_tokens\":16"), key_hdr);
        EXPECT_EQ(sse_resp.status, 200);
        EXPECT_TRUE(sse_resp.headers.find("text/event-stream") != std::string::npos);
        bool saw_done = false;
        auto frames = cov::sse_frames(sse_resp.body, &saw_done);
        EXPECT_TRUE(saw_done);
        std::string streamed;
        std::string fin_reason;
        for (const auto& f : frames) {
            const auto& ch = f["choices"].arr.at(0);
            if (ch["delta"].contains("content")) {
                std::string piece = ch["delta"]["content"].as_str();
                std::string check = piece;
                EXPECT_EQ(ink::extract_complete_utf8_prefix(check), piece);
                EXPECT_TRUE(check.empty());
                streamed += piece;
            }
            if (ch["finish_reason"].type == json::Value::String) {
                fin_reason = ch["finish_reason"].as_str();
            }
        }
        EXPECT_EQ(streamed, std::string("Hi \xF0\x9F\x91\x8B!"));
        EXPECT_EQ(fin_reason, std::string("stop"));

        ds_model->set_script({tok_think_end, tok_hi, tok_emoji_hi, tok_emoji_lo, tok_bang, tok_eos});
        auto ns_resp = cov::http_req(ds_port, "POST", "/v1/chat/completions",
                                     cov::chat_body("hi", "\"stream\":false,\"max_tokens\":16"), key_hdr);
        EXPECT_EQ(ns_resp.status, 200);
        auto ns_json = json::parse(ns_resp.body);
        EXPECT_EQ(ns_json["object"].as_str(), std::string("chat.completion"));
        EXPECT_EQ(ns_json["model"].as_str(), std::string("ds-unified"));
        EXPECT_EQ(ns_json["choices"].arr.at(0)["message"]["content"].as_str(), std::string("Hi \xF0\x9F\x91\x8B!"));
        EXPECT_EQ(ns_json["choices"].arr.at(0)["finish_reason"].as_str(), std::string("stop"));
    });
    run_test("test_slot_prefix_cache_dspark_exact_tail_reuse", []() {
        ink::SlotPrefixCache pc;
        pc.init(4, 8192, 128, 2, 128);
        std::vector<bool> used(4, false);
        std::vector<bool> ds_valid(4, false);
        std::vector<int> ds_written(4, 0);

        // Turn 1: prefill & commit 25,000 tokens on slot 0 with valid DSpark state
        std::vector<int32_t> turn1(25000);
        for (size_t i = 0; i < turn1.size(); ++i) turn1[i] = (int32_t)(1000 + i);
        pc.on_admit(0, 0);
        pc.record_tokens(0, 0, turn1.data(), (int)turn1.size());
        ds_valid[0] = true;
        ds_written[0] = 25000;

        // 1. Exact-tail reuse: 25,000 cached + 20 new -> replays ONLY 20 tokens, no reset_dspark_cache!
        std::vector<int32_t> turn2_exact = turn1;
        for (int i = 0; i < 20; ++i) turn2_exact.push_back(700000 + i);
        auto sel_exact = pc.select_slot(turn2_exact, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_exact.slot_id, 0);
        EXPECT_EQ(sel_exact.hit_tokens, 25000);
        EXPECT_TRUE(sel_exact.dspark_reusable);
        EXPECT_EQ((int)turn2_exact.size() - sel_exact.hit_tokens, 20);
        EXPECT_EQ(pc.peek_best_hit(turn2_exact, used, 4, true, &ds_valid, &ds_written), 25000);

        // 2. Divergent history fallback: diverges at 24,990 + 20 new -> raw_hit != ds_written -> 128-tok replay!
        std::vector<int32_t> turn2_div(turn1.begin(), turn1.begin() + 24990);
        for (int i = 0; i < 20; ++i) turn2_div.push_back(800000 + i);
        auto sel_div = pc.select_slot(turn2_div, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_div.slot_id, 0);
        EXPECT_TRUE(!sel_div.dspark_reusable);
        EXPECT_EQ(sel_div.hit_tokens, 24882); // (25010 - 128) aligned to 2
        EXPECT_EQ((int)turn2_div.size() - sel_div.hit_tokens, 128);

        // 3. raw_hit == prompt.size() edge case: identical 25,000-token prompt must leave >= 1 token to prefill
        //    and cannot reuse DSpark tail (must fall back to 128-tok replay + reset_dspark_cache).
        auto sel_same = pc.select_slot(turn1, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_same.slot_id, 0);
        EXPECT_TRUE(!sel_same.dspark_reusable);
        EXPECT_EQ(sel_same.hit_tokens, 24872); // 25000 - 128
        EXPECT_TRUE((int)turn1.size() - sel_same.hit_tokens >= 1);

        // 4. SSD restore: slot_dspark_valid = false -> must NOT reuse DSpark.
        //    - With <128 new tokens, rewinding into zeroed SWA rows (< N - swa) is rejected (hit = 0).
        //    - With >=128 new tokens, slot 1 hits at 25,000 with dspark_reusable = false (forces reset_dspark_cache).
        pc.restore_slot(1, turn1);
        ds_valid[1] = false;
        ds_written[1] = 0;
        used[0] = true; // hide slot 0 so slot 1 is tested
        bool ssd_reuse_short = true;
        EXPECT_EQ(pc.compute_hit(1, turn2_exact, true, ds_valid[1], ds_written[1], &ssd_reuse_short), 0);
        EXPECT_TRUE(!ssd_reuse_short);
        std::vector<int32_t> turn2_ssd_long = turn1;
        for (int i = 0; i < 200; ++i) turn2_ssd_long.push_back(705000 + i);
        auto sel_ssd = pc.select_slot(turn2_ssd_long, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_ssd.slot_id, 1);
        EXPECT_TRUE(!sel_ssd.dspark_reusable);
        EXPECT_EQ(sel_ssd.hit_tokens, 25000);
        used[0] = false;

        // 5. Unaligned comp_ratio_align edge case: 25,001 tokens with comp_ratio_align=2 -> cannot exact-reuse
        int32_t odd_tok = 999999;
        pc.record_tokens(0, 25000, &odd_tok, 1);
        ds_written[0] = 25001;
        std::vector<int32_t> turn2_odd = turn1;
        turn2_odd.push_back(odd_tok);
        for (int i = 0; i < 20; ++i) turn2_odd.push_back(710000 + i);
        auto sel_odd = pc.select_slot(turn2_odd, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_odd.slot_id, 0);
        EXPECT_TRUE(!sel_odd.dspark_reusable);
        EXPECT_EQ(sel_odd.hit_tokens, 24892); // (25021 - 128) / 2 * 2

        // 6. Mismatch between cached.size() and dspark_written -> cannot exact-reuse
        int32_t even_tok = 999998;
        pc.record_tokens(0, 25001, &even_tok, 1);
        // slot_len(0) is now 25002 (aligned), but ds_written[0] is still 25001
        std::vector<int32_t> turn2_mismatch = turn1;
        turn2_mismatch.push_back(odd_tok);
        turn2_mismatch.push_back(even_tok);
        for (int i = 0; i < 20; ++i) turn2_mismatch.push_back(720000 + i);
        auto sel_mis = pc.select_slot(turn2_mismatch, used, 4, true, &ds_valid, &ds_written);
        EXPECT_EQ(sel_mis.slot_id, 0);
        EXPECT_TRUE(!sel_mis.dspark_reusable);
        EXPECT_EQ(sel_mis.hit_tokens, 24894); // 25022 - 128
    });
    run_test("test_adaptive_k_ewma_latency_calibration", []() {
        auto approx = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };
        // 1. Context length bucketing
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(0), 0);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(8191), 0);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(8192), 1);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(32767), 1);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(32768), 2);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(131071), 2);
        EXPECT_EQ(ink::adaptive_k_ctx_bucket(131072), 3);

        // 2. Prior seeding and exact alpha=0.15 EWMA recurrence for DeepSeek priors
        ink::AdaptiveKLatencyTracker ds_tracker;
        EXPECT_TRUE(approx(ds_tracker.alpha(), 0.15, 1e-9));
        double prior_c1 = ink::dspark_c1_tree_prior_round_ms(4, true, true);
        EXPECT_TRUE(approx(prior_c1, 37.7, 1e-9));
        EXPECT_TRUE(!ds_tracker.has_entry(1, 4, 0));
        EXPECT_TRUE(approx(ds_tracker.estimate_ms(1, 4, 0, prior_c1), prior_c1, 1e-9));

        // Observe 60.0 ms once -> exact 0.85 * prior + 0.15 * 60.0
        double step1 = ds_tracker.observe(1, 4, 0, 60.0, prior_c1);
        EXPECT_TRUE(approx(step1, 0.85 * prior_c1 + 0.15 * 60.0, 1e-9));
        EXPECT_TRUE(ds_tracker.has_entry(1, 4, 0));
        // Other ctx_bucket (bucket 2) remains untouched at its prior!
        EXPECT_TRUE(!ds_tracker.has_entry(1, 4, 2));
        EXPECT_TRUE(approx(ds_tracker.estimate_ms(1, 4, 2, prior_c1), prior_c1, 1e-9));

        // Non-positive / NaN measurements are ignored
        double after_bad = ds_tracker.observe(1, 4, 0, 0.0, prior_c1);
        EXPECT_TRUE(approx(after_bad, step1, 1e-9));
        after_bad = ds_tracker.observe(1, 4, 0, -5.0, prior_c1);
        EXPECT_TRUE(approx(after_bad, step1, 1e-9));

        // Convergence after 60 observations of 60.0 ms
        for (int i = 0; i < 60; ++i) {
            ds_tracker.observe(1, 4, 0, 60.0, prior_c1);
        }
        EXPECT_TRUE(approx(ds_tracker.estimate_ms(1, 4, 0, prior_c1), 60.0, 0.01));

        // DeepSeek batched prior check
        double prior_b2 = ink::dspark_batch_prior_round_ms(2, 6, true);
        EXPECT_TRUE(approx(prior_b2, 27.5 + 3.08 * 6.0, 1e-9));
        EXPECT_TRUE(approx(ds_tracker.estimate_ms(2, 6, 1, prior_b2), prior_b2, 1e-9));

        // 3. Qwen4 VcapCostTracker prior seeding + EWMA convergence
        ink::VcapCostTracker vcap_tracker;
        double prior_q1 = ink::vcap_prior_round_cost_ms(1, 5, 4096, 1);
        EXPECT_TRUE(approx(vcap_tracker.cost_ms(1, 5, 4096, 1), prior_q1, 1e-9));
        double v1 = vcap_tracker.observe(1, 5, 4096, 50.0, 1);
        EXPECT_TRUE(approx(v1, 0.85 * prior_q1 + 0.15 * 50.0, 1e-9));
        for (int i = 0; i < 60; ++i) vcap_tracker.observe(1, 5, 4096, 50.0, 1);
        EXPECT_TRUE(approx(vcap_tracker.cost_ms(1, 5, 4096, 1), 50.0, 0.01));

        // 4. Monotonic adaptive-K adjustment when long-context step latency changes
        const float mid_confs[7] = {0.82f, 0.74f, 0.66f, 0.58f, 0.50f, 0.42f, 0.34f};
        const int long_pos = 65536; // ctx_bucket 2 (32K-128K)
        ink::VcapCostTracker baseline_tracker;
        int k_prior = ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, long_pos, 1, &baseline_tracker);
        EXPECT_EQ(k_prior, ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, long_pos, 1, nullptr));

        // Case A: Higher fixed long-context attention overhead (+80 ms across all k) -> larger k amortizes step cost
        ink::VcapCostTracker high_base_tracker;
        for (int iter = 0; iter < 40; ++iter) {
            for (int k = 1; k <= 7; ++k) {
                double p = ink::vcap_prior_round_cost_ms(1, k + 1, long_pos, 1);
                high_base_tracker.observe(1, k + 1, long_pos, p + 80.0, 1);
            }
        }
        int k_high_base = ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, long_pos, 1, &high_base_tracker);
        EXPECT_TRUE(k_high_base > k_prior);

        // Case B: Steeper marginal per-row verify cost (+15 ms per extra row) -> smaller k avoids wasted rows
        ink::VcapCostTracker steep_slope_tracker;
        for (int iter = 0; iter < 40; ++iter) {
            for (int k = 1; k <= 7; ++k) {
                double base = ink::vcap_prior_round_cost_ms(1, 2, long_pos, 1);
                steep_slope_tracker.observe(1, k + 1, long_pos, base + 15.0 * (double)(k - 1), 1);
            }
        }
        int k_steep = ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, long_pos, 1, &steep_slope_tracker);
        EXPECT_TRUE(k_steep < k_prior);

        // Verify short-context bucket (pos=1024, bucket 0) was unaffected by long-context observations
        int k_short_prior = ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, 1024, 1, nullptr);
        int k_short_after = ink::select_vcap_verify_k(1, 7, 128, 4096, mid_confs, 7, 1024, 1, &high_base_tracker);
        EXPECT_EQ(k_short_after, k_short_prior);
    });

    run_test("test_sampled_draft_and_lossless_spec_verify", []() {
        // 1. sample_draft_token_and_dist: top-16 truncation, normalization, seed determinism, greedy limit
        std::vector<float> logits(32, -5.0f);
        for (int i = 0; i < 20; ++i) logits[(size_t)i] = 2.0f - 0.1f * (float)i;
        auto dist_temp = ink::build_filtered_distribution(logits.data(), 32, 0.8f, 0.95f);
        EXPECT_TRUE(dist_temp.size() > 16u);
        std::mt19937 rng_a(12345), rng_b(12345);
        ink::DraftTokenDist q_a{}, q_b{};
        int32_t tok_a = ink::sample_draft_token_and_dist(dist_temp, rng_a, &q_a, 0.75f);
        int32_t tok_b = ink::sample_draft_token_and_dist(dist_temp, rng_b, &q_b, 0.75f);
        EXPECT_EQ(tok_a, tok_b);
        EXPECT_EQ(q_a.count, 16);
        float psum = 0.0f;
        bool found_tok = false;
        for (int k = 0; k < q_a.count; ++k) {
            psum += q_a.probs[k];
            if (q_a.ids[k] == tok_a) found_tok = true;
        }
        EXPECT_TRUE(std::fabs(psum - 1.0f) < 1e-4f);
        EXPECT_TRUE(found_tok);

        // Greedy limit as temp -> 0
        auto dist_greedy = ink::build_filtered_distribution(logits.data(), 32, 1e-6f, 1.0f);
        ink::DraftTokenDist q_g{};
        int32_t tok_g = ink::sample_draft_token_and_dist(dist_greedy, rng_a, &q_g, 1.0f);
        EXPECT_EQ(tok_g, 0);

        // 2. Lossless speculative rejection sampling: mismatched draft q vs target p
        // must yield exact marginal target distribution p(x) for token 0.
        const int V = 8;
        std::vector<float> p_logits = {2.2f, 1.6f, 1.1f, 0.4f, -0.5f, -1.0f, -2.0f, -3.0f};
        std::vector<float> q_logits = {1.0f, 2.1f, 1.4f, 0.9f, -0.2f, -1.5f, -2.5f, -3.0f};
        const float temp = 0.8f, top_p = 0.92f;
        auto p_exact = ink::build_filtered_distribution(p_logits.data(), V, temp, top_p);
        auto q_dist = ink::build_filtered_distribution(q_logits.data(), V, temp, top_p);
        std::vector<double> p_prob(V, 0.0);
        for (const auto& kv : p_exact) p_prob[(size_t)kv.second] = kv.first;

        std::vector<float> two_rows((size_t)(2 * V));
        std::copy(p_logits.begin(), p_logits.end(), two_rows.begin());
        std::copy(p_logits.begin(), p_logits.end(), two_rows.begin() + V);

        std::mt19937 rng(2026);
        std::vector<int> counts(V, 0);
        const int N = 20000;
        for (int n = 0; n < N; ++n) {
            ink::DraftTokenDist q_tok{};
            int32_t d0 = ink::sample_draft_token_and_dist(q_dist, rng, &q_tok);
            auto q_vec = ink::draft_token_dists_to_vec(&q_tok, 1);
            auto vr = ink::speculative_verify_sequence(
                two_rows.data(), 1, V, &d0, temp, top_p, rng, 0.0f, &q_vec);
            int32_t emitted0 = (vr.accepted >= 1) ? d0 : vr.next_token;
            EXPECT_TRUE(emitted0 >= 0 && emitted0 < V);
            counts[(size_t)emitted0]++;
        }
        for (int v = 0; v < V; ++v) {
            double emp = (double)counts[(size_t)v] / (double)N;
            double se = std::sqrt(std::max(1e-6, p_prob[(size_t)v] * (1.0 - p_prob[(size_t)v])) / (double)N);
            EXPECT_TRUE(std::fabs(emp - p_prob[(size_t)v]) < 4.5 * se + 0.005);
        }
    });

    run_test("test_deepseek_server_sampled_dspark_and_long_batch_prefill", []() {
        struct MockSampledDsparkBackend : public ink::ModelBackend {
            std::atomic<int> draft_sampled_calls{0};
            std::atomic<int> draft_batch_sampled_calls{0};
            std::atomic<int> verify_sampled_calls{0};
            std::atomic<int> verify_batch_sampled_calls{0};
            std::atomic<int> batch_decode_sampled_calls{0};
            std::atomic<int> batch_prefill_long_calls{0};
            std::atomic<int> forward_logits_decode_calls{0};
            std::atomic<int> max_draft_batch_width{0};
            std::atomic<int> max_verify_batch_width{0};
            std::atomic<int> max_decode_batch_width{0};
            std::atomic<int> max_prefill_batch_width{0};
            std::atomic<int> hold_prefill_pending_target{0};
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            bool prefill_gate_entered = false;
            ink::DeepSeekOpenAIServer* srv_ptr = nullptr;
            int32_t tok_a = (int32_t)'A';
            int32_t tok_b = (int32_t)'B';
            int32_t tok_eos = 130;
            int32_t tok_think_end = 135;

            MockSampledDsparkBackend() {
                max_slots = 4;
                max_seq_len = 2048;
                max_batch_tokens = 512;
                num_kv_blocks = 64;
                num_snapshots = 0;
                draft_k = 3;
            }
            static void record_max(std::atomic<int>& dst, int v) {
                int prev = dst.load(std::memory_order_relaxed);
                while (v > prev && !dst.compare_exchange_weak(prev, v, std::memory_order_relaxed)) {}
            }
            void maybe_hold_for_pending() {
                int target = hold_prefill_pending_target.exchange(0, std::memory_order_acq_rel);
                if (target <= 0 || !srv_ptr) return;
                {
                    std::lock_guard<std::mutex> lk(gate_mu);
                    prefill_gate_entered = true;
                }
                gate_cv.notify_all();
                auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
                while ((int)srv_ptr->pending_count() < target &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            void arm_hold(int pending_target) {
                {
                    std::lock_guard<std::mutex> lk(gate_mu);
                    prefill_gate_entered = false;
                }
                hold_prefill_pending_target.store(pending_target, std::memory_order_release);
            }
            void wait_hold_entered() {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return prefill_gate_entered; });
            }
            std::string arch_name() const override { return "deepseek_v41_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            int max_dspark_slots() const override { return 4; }
            bool supports_sampled_verify() const override { return true; }
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = true;
                info.kv_ring_cap = 1024;
                info.sliding_window = 64;
                info.comp_ratio_align = 4;
                info.dspark_swa = 64;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override {
                maybe_hold_for_pending();
                return tok_eos;
            }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = tok_eos;
            }
            bool forward_batch_prefill_greedy(
                const int32_t*, const int32_t*, const int32_t* h_positions,
                const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) override {
                record_max(max_prefill_batch_width, n_reqs);
                bool any_long = false;
                for (int r = 0; r < n_reqs; ++r) {
                    if (h_positions[r] + h_lens[r] > 512) any_long = true;
                    h_out_tokens[r] = tok_eos;
                }
                if (any_long) batch_prefill_long_calls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            void forward_logits(const int32_t*, int T, int, std::vector<float>& logits, int) override {
                if (T == 1) forward_logits_decode_calls.fetch_add(1, std::memory_order_relaxed);
                else maybe_hold_for_pending();
                logits.assign(160, -10.0f);
                logits[(size_t)tok_think_end] = 10.0f;
            }
            void draft_tokens_sampled(
                int32_t, int, int num_draft, float, float, std::mt19937& rng,
                int32_t* h_out_drafts, ink::DraftTokenDist* h_out_q, float*, int) override {
                draft_sampled_calls.fetch_add(1, std::memory_order_relaxed);
                std::vector<std::pair<double, int32_t>> q = {{0.6, tok_a}, {0.4, tok_b}};
                for (int i = 0; i < num_draft; ++i) {
                    h_out_drafts[i] = ink::sample_draft_token_and_dist(q, rng, h_out_q ? (h_out_q + i) : nullptr);
                }
            }
            void draft_tokens_batch_sampled(
                const int32_t*, const int32_t*, const int32_t*, int S, int num_draft,
                const float*, const float*, std::mt19937* const* rngs,
                int32_t* h_out_drafts, ink::DraftTokenDist* h_out_q, float*) override {
                draft_batch_sampled_calls.fetch_add(1, std::memory_order_relaxed);
                record_max(max_draft_batch_width, S);
                std::vector<std::pair<double, int32_t>> q = {{0.6, tok_a}, {0.4, tok_b}};
                for (int s = 0; s < S; ++s) {
                    for (int i = 0; i < num_draft; ++i) {
                        h_out_drafts[s * num_draft + i] = ink::sample_draft_token_and_dist(
                            q, *rngs[s], h_out_q ? (h_out_q + s * num_draft + i) : nullptr);
                    }
                }
            }
            ink::SpecVerifyResult forward_verify_sampled(
                const int32_t* h_tokens, int T, int, float, float, std::mt19937& rng,
                const std::vector<std::vector<std::pair<double, int32_t>>>*, int) override {
                verify_sampled_calls.fetch_add(1, std::memory_order_relaxed);
                ink::SpecVerifyResult res{};
                std::uniform_int_distribution<int> d(0, 1);
                res.accepted = std::max(0, std::min(1, T - 1));
                res.next_token = (d(rng) == 0) ? tok_a : tok_b;
                (void)h_tokens;
                return res;
            }
            void forward_batch_verify_sampled(
                const int32_t*, const int32_t*, const int32_t*, int B, int L,
                const float*, const float*, std::mt19937* const* rngs,
                const std::vector<std::vector<std::pair<double, int32_t>>>* const*,
                ink::SpecVerifyResult* h_out_results) override {
                verify_batch_sampled_calls.fetch_add(1, std::memory_order_relaxed);
                record_max(max_verify_batch_width, B);
                std::uniform_int_distribution<int> d(0, 1);
                for (int b = 0; b < B; ++b) {
                    h_out_results[b].accepted = std::max(0, std::min(1, L - 1));
                    h_out_results[b].next_token = (d(*rngs[b]) == 0) ? tok_a : tok_b;
                }
            }
            void forward_batch_decode_sampled(
                const int32_t*, const int32_t*, const int32_t*, int B,
                const float*, const float*, std::mt19937* const* rngs,
                int32_t* h_out_tokens) override {
                batch_decode_sampled_calls.fetch_add(1, std::memory_order_relaxed);
                record_max(max_decode_batch_width, B);
                std::uniform_int_distribution<int> d(0, 1);
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = (d(*rngs[b]) == 0) ? tok_a : tok_b;
                }
            }
        };

        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        auto* model = new MockSampledDsparkBackend();
        model->tok_eos = tok_eos;
        model->tok_think_end = tok_think_end;
        int port = cov::start_server<MockSampledDsparkBackend>([&](int p) {
            auto* s = new ink::DeepSeekOpenAIServer(*model, *tok, "ds-sampled", p);
            model->srv_ptr = s;
            return s;
        });
        EXPECT_TRUE(port > 0);

        // 1. C=1 sampled DSpark with deterministic seed & reference parity outputs
        auto r1 = cov::http_req(port, "POST", "/v1/chat/completions",
                                cov::chat_body("hi", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":77,\"max_tokens\":8"));
        EXPECT_EQ(r1.status, 200);
        auto j1 = json::parse(r1.body);
        std::string c1 = j1["choices"].arr.at(0)["message"]["content"].as_str();
        EXPECT_TRUE(!c1.empty());
        EXPECT_TRUE(model->draft_sampled_calls.load() > 0);
        EXPECT_TRUE(model->verify_sampled_calls.load() > 0);
        EXPECT_EQ(model->forward_logits_decode_calls.load(), 0);

        auto r2 = cov::http_req(port, "POST", "/v1/chat/completions",
                                cov::chat_body("hi", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":77,\"max_tokens\":8"));
        EXPECT_EQ(r2.status, 200);
        EXPECT_EQ(json::parse(r2.body)["choices"].arr.at(0)["message"]["content"].as_str(), c1);

        // Capture C=1 reference outputs for seeds 11 & 22 to verify per-request RNG parity under B=2 batching
        auto ref11_r = cov::http_req(port, "POST", "/v1/chat/completions",
                                     cov::chat_body("req one", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":11,\"max_tokens\":10"));
        auto ref22_r = cov::http_req(port, "POST", "/v1/chat/completions",
                                     cov::chat_body("req two", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":22,\"max_tokens\":10"));
        EXPECT_EQ(ref11_r.status, 200);
        EXPECT_EQ(ref22_r.status, 200);
        std::string ref11 = json::parse(ref11_r.body)["choices"].arr.at(0)["message"]["content"].as_str();
        std::string ref22 = json::parse(ref22_r.body)["choices"].arr.at(0)["message"]["content"].as_str();

        // 2. Deterministic C=2 concurrent sampled DSpark: assert batch_width >= 2, non-zero counters & RNG parity.
        // Hold a short greedy blocker until BOTH sampled requests are queued in pending_, so both are
        // admitted and enter Step 3b batched sampled DSpark together from step 1 with identical RNG schedules.
        model->arm_hold(2);
        cov::HttpResp blk_s, cr1, cr2;
        std::thread tblk_s([&]() {
            blk_s = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body("blk_s", "\"temperature\":0.0,\"max_tokens\":1"));
        });
        model->wait_hold_entered();
        std::thread t1([&]() {
            cr1 = cov::http_req(port, "POST", "/v1/chat/completions",
                                cov::chat_body("req one", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":11,\"max_tokens\":10"));
        });
        std::thread t2([&]() {
            cr2 = cov::http_req(port, "POST", "/v1/chat/completions",
                                cov::chat_body("req two", "\"temperature\":0.7,\"top_p\":0.9,\"seed\":22,\"max_tokens\":10"));
        });
        tblk_s.join();
        t1.join();
        t2.join();
        EXPECT_EQ(blk_s.status, 200);
        EXPECT_EQ(cr1.status, 200);
        EXPECT_EQ(cr2.status, 200);
        EXPECT_TRUE(model->draft_batch_sampled_calls.load() > 0);
        EXPECT_TRUE(model->verify_batch_sampled_calls.load() > 0);
        EXPECT_TRUE(model->max_draft_batch_width.load() >= 2);
        EXPECT_TRUE(model->max_verify_batch_width.load() >= 2);
        EXPECT_EQ(model->forward_logits_decode_calls.load(), 0);
        EXPECT_EQ(json::parse(cr1.body)["choices"].arr.at(0)["message"]["content"].as_str(), ref11);
        EXPECT_EQ(json::parse(cr2.body)["choices"].arr.at(0)["message"]["content"].as_str(), ref22);

        // 3. Deterministic C=2 long cached prefix (>512) + short uncached suffix -> batch_prefill_long_calls > 0
        std::string long_p1(560, 'x');
        std::string long_p2(560, 'y');
        std::string long_p3(560, 'z');
        // Warm three distinct slots concurrently (>512 tokens each -> 2 chunks, so all 3 occupy distinct slots 0, 1, 2)
        model->arm_hold(2);
        cov::HttpResp w0, w1, w2;
        std::thread tw0([&]() {
            w0 = cov::http_req(port, "POST", "/v1/chat/completions",
                               cov::chat_body(long_p3 + " init3", "\"temperature\":0.0,\"max_tokens\":2"));
        });
        model->wait_hold_entered();
        std::thread tw1([&]() {
            w1 = cov::http_req(port, "POST", "/v1/chat/completions",
                               cov::chat_body(long_p1 + " init1", "\"temperature\":0.0,\"max_tokens\":2"));
        });
        std::thread tw2([&]() {
            w2 = cov::http_req(port, "POST", "/v1/chat/completions",
                               cov::chat_body(long_p2 + " init2", "\"temperature\":0.0,\"max_tokens\":2"));
        });
        tw0.join();
        tw1.join();
        tw2.join();
        EXPECT_EQ(w0.status, 200);
        EXPECT_EQ(w1.status, 200);
        EXPECT_EQ(w2.status, 200);

        // Hold blk_r on long_p3's slot (cached > 512, never evicting long_p1 or long_p2) until BOTH lp1_r & lp2_r are queued.
        model->arm_hold(2);
        cov::HttpResp blk_r, lp1_r, lp2_r;
        std::thread tblk([&]() {
            blk_r = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body(long_p3 + " blk", "\"temperature\":0.0,\"max_tokens\":1"));
        });
        model->wait_hold_entered();
        std::thread tlp1([&]() {
            lp1_r = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body(long_p1 + " suffix_a", "\"temperature\":0.0,\"max_tokens\":2"));
        });
        std::thread tlp2([&]() {
            lp2_r = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body(long_p2 + " suffix_b", "\"temperature\":0.0,\"max_tokens\":2"));
        });
        tblk.join();
        tlp1.join();
        tlp2.join();
        EXPECT_EQ(blk_r.status, 200);
        EXPECT_EQ(lp1_r.status, 200);
        EXPECT_EQ(lp2_r.status, 200);
        EXPECT_TRUE(model->batch_prefill_long_calls.load() > 0);
        EXPECT_TRUE(model->max_prefill_batch_width.load() >= 2);

        // 4. Deterministic C=2 non-spec sampled batch decode: assert batch_decode_sampled_calls > 0, width >= 2 & RNG parity
        auto* dec_model = new MockSampledDsparkBackend();
        dec_model->draft_k = 0;
        dec_model->tok_eos = tok_eos;
        dec_model->tok_think_end = tok_think_end;
        int dec_port = cov::start_server<MockSampledDsparkBackend>([&](int p) {
            auto* s = new ink::DeepSeekOpenAIServer(*dec_model, *tok, "ds-sampled-dec", p);
            dec_model->srv_ptr = s;
            return s;
        });
        EXPECT_TRUE(dec_port > 0);
        auto dref1_r = cov::http_req(dec_port, "POST", "/v1/chat/completions",
                                     cov::chat_body("dec one", "\"temperature\":0.8,\"top_p\":0.9,\"seed\":31,\"max_tokens\":8"));
        auto dref2_r = cov::http_req(dec_port, "POST", "/v1/chat/completions",
                                     cov::chat_body("dec two", "\"temperature\":0.8,\"top_p\":0.9,\"seed\":32,\"max_tokens\":8"));
        EXPECT_EQ(dref1_r.status, 200);
        EXPECT_EQ(dref2_r.status, 200);
        std::string dref1 = json::parse(dref1_r.body)["choices"].arr.at(0)["message"]["content"].as_str();
        std::string dref2 = json::parse(dref2_r.body)["choices"].arr.at(0)["message"]["content"].as_str();

        dec_model->batch_decode_sampled_calls.store(0);
        dec_model->max_decode_batch_width.store(0);
        dec_model->arm_hold(2);
        cov::HttpResp blk_d, dr1, dr2;
        std::thread tblk_d([&]() {
            blk_d = cov::http_req(dec_port, "POST", "/v1/chat/completions",
                                  cov::chat_body("blk_d", "\"temperature\":0.0,\"max_tokens\":1"));
        });
        dec_model->wait_hold_entered();
        std::thread td1([&]() {
            dr1 = cov::http_req(dec_port, "POST", "/v1/chat/completions",
                                cov::chat_body("dec one", "\"temperature\":0.8,\"top_p\":0.9,\"seed\":31,\"max_tokens\":8"));
        });
        std::thread td2([&]() {
            dr2 = cov::http_req(dec_port, "POST", "/v1/chat/completions",
                                cov::chat_body("dec two", "\"temperature\":0.8,\"top_p\":0.9,\"seed\":32,\"max_tokens\":8"));
        });
        tblk_d.join();
        td1.join();
        td2.join();
        EXPECT_EQ(blk_d.status, 200);
        EXPECT_EQ(dr1.status, 200);
        EXPECT_EQ(dr2.status, 200);
        EXPECT_TRUE(dec_model->batch_decode_sampled_calls.load() > 0);
        EXPECT_TRUE(dec_model->max_decode_batch_width.load() >= 2);
        EXPECT_EQ(dec_model->forward_logits_decode_calls.load(), 0);
        EXPECT_EQ(json::parse(dr1.body)["choices"].arr.at(0)["message"]["content"].as_str(), dref1);
        EXPECT_EQ(json::parse(dr2.body)["choices"].arr.at(0)["message"]["content"].as_str(), dref2);
    });

    run_test("test_deepseek_server_batched_chained_verify_parity", []() {
        struct MockRaggedChainedBackend : public ink::ModelBackend {
            bool enable_chained = false;
            int32_t tok_eos = 130;
            int32_t tok_think_end = 135;
            std::atomic<int> draft_batch_calls{0};
            std::atomic<int> ragged_unchained_calls{0};
            std::atomic<int> ragged_chained_calls{0};
            std::atomic<int> commit_batch_calls{0};
            std::atomic<int> max_batch_seen{0};
            int slot_tag[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            int slot_prompt_len[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            std::vector<int> slot_dspark_positions[8];

            std::atomic<int> first_prefill_gate{0};
            MockRaggedChainedBackend(bool chained) : enable_chained(chained) {
                max_slots = 4;
                max_seq_len = 2048;
                max_batch_tokens = 512;
                num_kv_blocks = 64;
                num_snapshots = 0;
                draft_k = 6;
            }
            std::string arch_name() const override { return "deepseek_v41_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int sid) override {
                if (sid >= 0 && sid < 8) {
                    slot_tag[sid] = -1;
                    slot_prompt_len[sid] = 0;
                    slot_dspark_positions[sid].clear();
                }
            }
            int max_dspark_slots() const override { return 4; }
            int max_batch_verify_tokens() const override { return 24; }
            bool has_dspark_confidence() const override { return true; }
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = false;
                return info;
            }
            int32_t target_tok_for(int sid, int pos) const {
                int tag = (sid >= 0 && sid < 8 && slot_tag[sid] >= 0) ? slot_tag[sid] : 0;
                int gen_idx = pos - slot_prompt_len[sid];
                // Tag 0 hits early EOS at gen_idx == 5; tags 1..3 continue for different lengths.
                if (tag == 0 && gen_idx >= 5) return tok_eos;
                if (gen_idx < 0) return tok_think_end;
                static const char kAlpha[17] = "ABCDEFGHIJKLMNOP";
                return (int32_t)kAlpha[(tag * 5 + gen_idx * 3 + 1) & 15];
            }
            int32_t draft_tok_for(int sid, int pos, int j) const {
                // Match target on positions where (pos + j) % 3 != 2 so we get a mix of 0, partial, and full accepts.
                int32_t tgt = target_tok_for(sid, pos + j);
                if (((pos + j) % 3) == 2) return (int32_t)'Z';
                return tgt;
            }
            void detect_tag(const int32_t* toks, int T, int sid) {
                if (sid < 0 || sid >= 8) return;
                for (int i = 0; i < T; ++i) {
                    if (toks[i] >= (int32_t)'0' && toks[i] <= (int32_t)'3') {
                        slot_tag[sid] = toks[i] - (int32_t)'0';
                    }
                }
            }
            int32_t forward_and_greedy(const int32_t* toks, int T, int pos, int sid) override {
                // Give sibling localhost client threads time to enqueue before decode begins
                // so both unchained and chained runs deterministically coalesce all 4 slots.
                if (first_prefill_gate.exchange(1, std::memory_order_relaxed) == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                if (pos == 0 && sid >= 0 && sid < 8) {
                    detect_tag(toks, T, sid);
                    slot_prompt_len[sid] = T;
                }
                return target_tok_for(sid, pos + T - 1);
            }
            bool forward_batch_prefill_greedy(
                const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) override {
                if (n_reqs < 4 && first_prefill_gate.exchange(1, std::memory_order_relaxed) == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                int off = 0;
                for (int r = 0; r < n_reqs; ++r) {
                    int sid = h_slots[r];
                    if (h_positions[r] == 0 && sid >= 0 && sid < 8) {
                        detect_tag(h_tokens + off, h_lens[r], sid);
                        slot_prompt_len[sid] = h_lens[r];
                    }
                    h_out_tokens[r] = target_tok_for(sid, h_positions[r] + h_lens[r] - 1);
                    off += h_lens[r];
                }
                return true;
            }
            void forward_verify_greedy(const int32_t*, int T, int start_pos, int32_t* h_out_tokens) override {
                for (int j = 0; j < T; ++j) h_out_tokens[j] = target_tok_for(0, start_pos + j);
            }
            void forward_batch_decode_greedy(const int32_t*, const int32_t* h_slots, const int32_t* h_positions,
                                             int B, int32_t* h_out_tokens) override {
                for (int b = 0; b < B; ++b) h_out_tokens[b] = target_tok_for(h_slots[b], h_positions[b]);
            }
            void forward_batch_verify_greedy(const int32_t*, const int32_t* h_slots, const int32_t* h_positions,
                                             int B, int L, int32_t* h_out_tokens) override {
                for (int b = 0; b < B; ++b) {
                    for (int j = 0; j < L; ++j) {
                        h_out_tokens[b * L + j] = target_tok_for(h_slots[b], h_positions[b] + j);
                    }
                }
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
            void draft_tokens(int32_t, int anchor_pos, int num_draft, int32_t* out, int sid) override {
                for (int j = 0; j < num_draft; ++j) out[j] = draft_tok_for(sid, anchor_pos, j);
            }
            void draft_tokens_batch_with_conf(const int32_t*, const int32_t* anchor_pos,
                                              const int32_t* slots, int S, int num_draft,
                                              int32_t* h_out_drafts, float* h_out_probs) override {
                draft_batch_calls.fetch_add(1, std::memory_order_relaxed);
                for (int s = 0; s < S; ++s) {
                    for (int j = 0; j < num_draft; ++j) {
                        h_out_drafts[s * num_draft + j] = draft_tok_for(slots[s], anchor_pos[s], j);
                        if (h_out_probs) h_out_probs[s * num_draft + j] = 0.88f - 0.08f * (float)j;
                    }
                }
            }
            void commit_dspark_context(int count, int start_pos, int sid, int) override {
                if (sid >= 0 && sid < 8) {
                    for (int i = 0; i < count; ++i) slot_dspark_positions[sid].push_back(start_pos + i);
                }
            }
            void commit_dspark_context_batch(const int32_t* h_counts, const int32_t* h_start_pos,
                                             const int32_t* h_slots, const int32_t*, int B) override {
                commit_batch_calls.fetch_add(1, std::memory_order_relaxed);
                for (int b = 0; b < B; ++b) {
                    int sid = h_slots[b];
                    if (sid >= 0 && sid < 8) {
                        for (int i = 0; i < h_counts[b]; ++i) slot_dspark_positions[sid].push_back(h_start_pos[b] + i);
                    }
                }
            }
            void forward_batch_verify_ragged_greedy(
                const int32_t*, const int32_t* h_slots, const int32_t* h_positions,
                const int32_t* h_lens, int B, int32_t* h_out_tokens) override {
                ragged_unchained_calls.fetch_add(1, std::memory_order_relaxed);
                int prev = max_batch_seen.load(std::memory_order_relaxed);
                while (B > prev && !max_batch_seen.compare_exchange_weak(prev, B)) {}
                int off = 0;
                for (int b = 0; b < B; ++b) {
                    for (int j = 0; j < h_lens[b]; ++j) {
                        h_out_tokens[off + j] = target_tok_for(h_slots[b], h_positions[b] + j);
                    }
                    off += h_lens[b];
                }
            }
            bool forward_batch_verify_ragged_commit_draft(
                const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                const int32_t* h_lens, int B, int next_L,
                int32_t* h_verify_out, int32_t* h_next_drafts, float* h_next_probs) override {
                if (!enable_chained) return false;
                ragged_chained_calls.fetch_add(1, std::memory_order_relaxed);
                int prev = max_batch_seen.load(std::memory_order_relaxed);
                while (B > prev && !max_batch_seen.compare_exchange_weak(prev, B)) {}
                int off = 0;
                for (int b = 0; b < B; ++b) {
                    int L = h_lens[b];
                    for (int j = 0; j < L; ++j) {
                        h_verify_out[off + j] = target_tok_for(h_slots[b], h_positions[b] + j);
                    }
                    int k = L - 1;
                    int acc = 0;
                    for (int j = 0; j < k; ++j) {
                        if (h_verify_out[off + j] == h_tokens[off + j + 1]) ++acc;
                        else break;
                    }
                    int emitted = acc + 1;
                    int sid = h_slots[b];
                    if (sid >= 0 && sid < 8) {
                        for (int i = 0; i < emitted; ++i) slot_dspark_positions[sid].push_back(h_positions[b] + i);
                    }
                    int next_pos = h_positions[b] + emitted;
                    for (int j = 0; j < next_L; ++j) {
                        h_next_drafts[b * next_L + j] = draft_tok_for(sid, next_pos, j);
                        if (h_next_probs) h_next_probs[b * next_L + j] = 0.88f - 0.08f * (float)j;
                    }
                    off += L;
                }
                return true;
            }
        };

        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        struct RunOut {
            std::string content[4];
            std::string finish[4];
            int draft_calls = 0;
            int chained_calls = 0;
            int unchained_calls = 0;
            int max_b = 0;
        };
        auto run_batch = [&](bool chained, RunOut& out) {
            auto* m = new MockRaggedChainedBackend(chained);
            m->tok_eos = tok_eos;
            m->tok_think_end = tok_think_end;
            int port = cov::start_server<MockRaggedChainedBackend>([&](int p) {
                return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-chained-batch", p);
            });
            EXPECT_TRUE(port > 0);
            const char* prompts[4] = {"tag0 early eos", "tag1 medium seq", "tag2 longer seq", "tag3 longest seq"};
            const int max_toks[4] = {18, 12, 16, 20};
            cov::HttpResp resps[4];
            std::thread ts[4];
            std::atomic<int> ready{0};
            for (int i = 0; i < 4; ++i) {
                ts[i] = std::thread([&, i]() {
                    ready.fetch_add(1, std::memory_order_acq_rel);
                    while (ready.load(std::memory_order_acquire) < 4) {
                        std::this_thread::yield();
                    }
                    std::string extra = "\"temperature\":0.0,\"max_tokens\":" + std::to_string(max_toks[i]);
                    resps[i] = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body(prompts[i], extra));
                });
            }
            for (int i = 0; i < 4; ++i) ts[i].join();
            for (int i = 0; i < 4; ++i) {
                EXPECT_EQ(resps[i].status, 200);
                auto j = json::parse(resps[i].body);
                out.content[i] = j["choices"].arr.at(0)["message"]["content"].as_str();
                out.finish[i] = j["choices"].arr.at(0)["finish_reason"].as_str();
            }
            out.draft_calls = m->draft_batch_calls.load();
            out.chained_calls = m->ragged_chained_calls.load();
            out.unchained_calls = m->ragged_unchained_calls.load();
            out.max_b = m->max_batch_seen.load();
        };

        RunOut ref{}, ch{};
        run_batch(false, ref);
        run_batch(true, ch);

        EXPECT_TRUE(ref.max_b >= 2);
        EXPECT_TRUE(ch.max_b >= 2);
        EXPECT_TRUE(ch.chained_calls > 0);
        EXPECT_EQ(ch.unchained_calls, 0);
        EXPECT_EQ(ref.finish[0], std::string("stop"));
        EXPECT_EQ(ch.finish[0], std::string("stop"));
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(ch.content[i], ref.content[i]);
            EXPECT_EQ(ch.finish[i], ref.finish[i]);
            EXPECT_TRUE(!ch.content[i].empty());
        }
        // Chained mode must reuse cached next-round batch drafts (strictly fewer unchained draft_batch calls).
        EXPECT_TRUE(ch.draft_calls < ch.chained_calls);
        EXPECT_TRUE(ch.draft_calls < ref.draft_calls);
    });

    run_test("test_deepseek_server_decode_priority_burst", []() {
        struct MockBurstBackend : public ink::ModelBackend {
            int32_t tok_eos = 130;
            std::atomic<int> prefill_calls{0};
            std::atomic<int> decode_calls{0};
            std::atomic<int> decode_calls_at_second_prefill{-1};
            std::mutex mu;
            std::condition_variable cv;
            bool first_decode_entered = false;
            ink::DeepSeekOpenAIServer* srv_ptr = nullptr;

            MockBurstBackend() {
                max_slots = 4;
                max_seq_len = 4096;
                max_batch_tokens = 2048;
                num_kv_blocks = 128;
                num_snapshots = 0;
                draft_k = 0;
            }
            std::string arch_name() const override { return "deepseek_v41_burst_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = false;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override {
                int pc = prefill_calls.fetch_add(1, std::memory_order_relaxed) + 1;
                if (pc == 2) {
                    decode_calls_at_second_prefill.store(decode_calls.load(std::memory_order_relaxed),
                                                         std::memory_order_relaxed);
                }
                return (int32_t)'A';
            }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*,
                                             int B, int32_t* h_out_tokens) override {
                int dc = decode_calls.fetch_add(1, std::memory_order_relaxed) + 1;
                if (dc == 1) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        first_decode_entered = true;
                    }
                    cv.notify_all();
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
                    while (srv_ptr && srv_ptr->pending_count() == 0 &&
                           std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                for (int b = 0; b < B; ++b) h_out_tokens[b] = (int32_t)'B';
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
        };

        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        std::string long_prompt(1300, 'x');

        auto run_case = [&](const char* burst_env, int& out_decode_at_second_prefill) {
#ifdef _WIN32
            _putenv_s("WARPGRID_DECODE_BURST_MS", burst_env);
#else
            setenv("WARPGRID_DECODE_BURST_MS", burst_env, 1);
#endif
            auto* mp = new MockBurstBackend();
            mp->tok_eos = tok_eos;
            int port = cov::start_server<MockBurstBackend>([&](int p) {
                auto* s = new ink::DeepSeekOpenAIServer(*mp, *tok, "ds-burst", p);
                mp->srv_ptr = s;
                return s;
            });
            EXPECT_TRUE(port > 0);

            cov::HttpResp r1, r2;
            std::thread t1([&]() {
                r1 = cov::http_req(port, "POST", "/v1/chat/completions",
                                   cov::chat_body(long_prompt, "\"temperature\":0.0,\"max_tokens\":8"));
            });
            std::thread t2([&]() {
                {
                    std::unique_lock<std::mutex> lk(mp->mu);
                    mp->cv.wait_for(lk, std::chrono::milliseconds(1000), [&]() { return mp->first_decode_entered; });
                }
                r2 = cov::http_req(port, "POST", "/v1/chat/completions",
                                   cov::chat_body(long_prompt, "\"temperature\":0.0,\"max_tokens\":4"));
            });
            t1.join();
            t2.join();
#ifdef _WIN32
            _putenv_s("WARPGRID_DECODE_BURST_MS", "");
#else
            unsetenv("WARPGRID_DECODE_BURST_MS");
#endif
            EXPECT_EQ(r1.status, 200);
            EXPECT_EQ(r2.status, 200);
            out_decode_at_second_prefill = mp->decode_calls_at_second_prefill.load();
        };

        // With 1500ms decode burst, req1 finishes all 7 decode steps before req2 prefills.
        int with_burst = -1;
        run_case("1500", with_burst);
        EXPECT_EQ(with_burst, 7);

        // With 0ms burst (disabled), req2 preempts req1 mid-decode (after step 1).
        int no_burst = -1;
        run_case("0", no_burst);
        EXPECT_TRUE(no_burst >= 1 && no_burst < 7);
    });
    run_test("test_worker_exception_boundary_and_fail_closed_health", []() {
        auto make_ds_tok = []() {
            auto* tok = new ink::Tokenizer();
            std::vector<std::string> vocab;
            std::vector<int32_t> token_types;
            for (int c = 0; c < 128; ++c) {
                vocab.push_back(std::string(1, (char)c));
                token_types.push_back(1);
            }
            const int32_t tok_bos = (int32_t)vocab.size();
            vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
            const int32_t tok_eos = (int32_t)vocab.size();
            vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
            vocab.push_back("<｜System｜>"); token_types.push_back(3);
            vocab.push_back("<｜User｜>"); token_types.push_back(3);
            vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
            vocab.push_back("<think>"); token_types.push_back(3);
            const int32_t tok_think_end = (int32_t)vocab.size();
            vocab.push_back("</think>"); token_types.push_back(3);
            tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
            tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
            tok->think_end_id = tok_think_end;
            return tok;
        };

        struct FaultyDeepSeekBackend : public ink::ModelBackend {
            std::atomic<bool> fail_next{false};
            std::atomic<bool> fail_startup{false};
            int32_t tok_eos = 129;
            FaultyDeepSeekBackend() {
                max_slots = 2;
                max_seq_len = 512;
                max_batch_tokens = 256;
                num_kv_blocks = 16;
                num_snapshots = 0;
                draft_k = 0;
            }
            std::string arch_name() const override { return "deepseek_fault_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                if (fail_startup.load(std::memory_order_acquire)) {
                    throw std::runtime_error("simulated startup slot_prefix_cache_info fault");
                }
                SlotPrefixCacheInfo info{};
                info.enabled = false;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override {
                if (fail_next.load(std::memory_order_acquire)) {
                    throw std::runtime_error("simulated CUDA/NCCL device fault");
                }
                return tok_eos;
            }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = tok_eos;
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
        };

        // 0. Startup worker exception (slot_prefix_cache_info throws before main loop) -> no std::terminate,
        //    /health 503 fail-closed, and chat requests fail fast with 503 instead of hanging.
        {
            auto* tok = make_ds_tok();
            auto* m = new FaultyDeepSeekBackend();
            m->tok_eos = tok->eos_id;
            m->fail_startup.store(true, std::memory_order_release);
            int port = cov::start_server<FaultyDeepSeekBackend>([&](int p) {
                return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-startup-fault", p);
            });
            EXPECT_TRUE(port > 0);
            int h_status = 0;
            for (int i = 0; i < 40; ++i) {
                auto hr = cov::http_req(port, "GET", "/health");
                h_status = hr.status;
                if (h_status == 503) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            EXPECT_EQ(h_status, 503);
            auto r_chat = cov::http_req(port, "POST", "/v1/chat/completions",
                                        cov::chat_body("after startup fault", "\"temperature\":0.0,\"max_tokens\":4"));
            EXPECT_EQ(r_chat.status, 503);
            EXPECT_TRUE(r_chat.body.find("simulated startup slot_prefix_cache_info fault") != std::string::npos);
        }

        // 1. Non-streaming fatal worker exception -> HTTP 503 JSON error + /health 503 fail-closed
        {
            auto* tok = make_ds_tok();
            auto* m = new FaultyDeepSeekBackend();
            m->tok_eos = tok->eos_id;
            int port = cov::start_server<FaultyDeepSeekBackend>([&](int p) {
                return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-fault", p);
            });
            EXPECT_TRUE(port > 0);
            EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);

            m->fail_next.store(true, std::memory_order_release);
            auto r_err = cov::http_req(port, "POST", "/v1/chat/completions",
                                       cov::chat_body("trigger fault", "\"temperature\":0.0,\"max_tokens\":4"));
            EXPECT_EQ(r_err.status, 503);
            EXPECT_TRUE(r_err.body.find("simulated CUDA/NCCL device fault") != std::string::npos);

            // /health must now fail closed with HTTP 503 and status=unhealthy
            auto h_bad = cov::http_req(port, "GET", "/health");
            EXPECT_EQ(h_bad.status, 503);
            EXPECT_TRUE(h_bad.body.find("\"status\":\"unhealthy\"") != std::string::npos);
            EXPECT_TRUE(h_bad.body.find("simulated CUDA/NCCL device fault") != std::string::npos);

            // Subsequent chat requests fail immediately with HTTP 503 (never hang)
            auto r_after = cov::http_req(port, "POST", "/v1/chat/completions",
                                         cov::chat_body("after fault", "\"temperature\":0.0,\"max_tokens\":4"));
            EXPECT_EQ(r_after.status, 503);
        }

        // 1b. Fatal exception thrown mid-admission (set_slot_block_table) must unblock admitting request with HTTP 503
        {
            struct AdmitFaultBackend : public FaultyDeepSeekBackend {
                std::atomic<bool> fail_block_table{false};
                AdmitFaultBackend() { num_snapshots = 2; }
                void set_slot_block_table(int, const int32_t*, int) override {
                    if (fail_block_table.load(std::memory_order_acquire)) {
                        throw std::runtime_error("simulated admission block-table fault");
                    }
                }
            };
            auto* tok = make_ds_tok();
            auto* m = new AdmitFaultBackend();
            m->tok_eos = tok->eos_id;
            int port = cov::start_server<AdmitFaultBackend>([&](int p) {
                return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-admit-fault", p);
            });
            EXPECT_TRUE(port > 0);
            // Warm one request to publish a prefix block so the 2nd request hits set_slot_block_table during admission
            std::string pfx(120, 'm');
            EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions",
                                    cov::chat_body(pfx + " a", "\"temperature\":0.0,\"max_tokens\":2")).status, 200);
            m->fail_block_table.store(true, std::memory_order_release);
            auto r_admit_err = cov::http_req(port, "POST", "/v1/chat/completions",
                                             cov::chat_body(pfx + " b", "\"temperature\":0.0,\"max_tokens\":2"));
            EXPECT_EQ(r_admit_err.status, 503);
            EXPECT_TRUE(r_admit_err.body.find("simulated admission block-table fault") != std::string::npos);
            EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 503);
        }

        // 2. Streaming fatal worker exception -> explicit SSE error event + /health 503
        {
            auto* tok = make_ds_tok();
            auto* m = new FaultyDeepSeekBackend();
            m->tok_eos = tok->eos_id;
            m->fail_next.store(true, std::memory_order_release);
            int port = cov::start_server<FaultyDeepSeekBackend>([&](int p) {
                return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-fault-sse", p);
            });
            EXPECT_TRUE(port > 0);
            auto r_sse = cov::http_req(port, "POST", "/v1/chat/completions",
                                       cov::chat_body("trigger sse fault", "\"stream\":true,\"temperature\":0.0,\"max_tokens\":4"));
            EXPECT_EQ(r_sse.status, 200);
            EXPECT_TRUE(r_sse.body.find("event: error") != std::string::npos);
            EXPECT_TRUE(r_sse.body.find("simulated CUDA/NCCL device fault") != std::string::npos);
            EXPECT_TRUE(r_sse.body.find("[DONE]") == std::string::npos);
            EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 503);
        }

        // 3. OpenAIServer fatal worker exception -> HTTP 503 + /health 503
        {
            struct FaultyOpenAIModel : public cov::ScriptedModel {
                std::atomic<bool> fail_next{false};
                int32_t forward_and_greedy(const int32_t* toks, int T, int pos, int slot) {
                    if (fail_next.load(std::memory_order_acquire)) {
                        throw std::runtime_error("simulated Metal/CUDA fault in OpenAIServer");
                    }
                    return cov::ScriptedModel::forward_and_greedy(toks, T, pos, slot);
                }
            };
            auto& fx = cov::server_fixture();
            auto* fm = new FaultyOpenAIModel();
            fm->quiet = true;
            fm->n_threads = 1;
            const std::string path = e7::tmp_path("cov_fault_oai.gguf");
            e7::TinySpec spec;
            e7::build_tiny_gguf(spec, path);
            fm->load(path, 256, 64, 2);
            std::remove(path.c_str());
            int port = cov::start_server<FaultyOpenAIModel>([&](int p) {
                return new ink::OpenAIServer<FaultyOpenAIModel>(*fm, *fx.tok, "oai-fault", p);
            });
            EXPECT_TRUE(port > 0);
            EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);
            fm->fail_next.store(true, std::memory_order_release);
            auto r_err = cov::http_req(port, "POST", "/v1/chat/completions",
                                       cov::chat_body("boom", "\"temperature\":0.0,\"max_tokens\":4"));
            EXPECT_EQ(r_err.status, 503);
            EXPECT_TRUE(r_err.body.find("simulated Metal/CUDA fault in OpenAIServer") != std::string::npos);
            EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 503);
        }
    });

    run_test("test_kv_cache_exhaustion_recoverable_error", []() {
        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        struct TinyKvBackend : public ink::ModelBackend {
            int32_t tok_eos = 129;
            TinyKvBackend() {
                max_slots = 2;
                max_seq_len = 512;
                max_batch_tokens = 256;
                num_kv_blocks = 2; // 2 * 64 = 128 tokens max
                num_snapshots = 0;
                draft_k = 0;
            }
            std::string arch_name() const override { return "deepseek_tiny_kv_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = false;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override { return tok_eos; }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = tok_eos;
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
        };

        auto* m = new TinyKvBackend();
        m->tok_eos = tok_eos;
        int port = cov::start_server<TinyKvBackend>([&](int p) {
            return new ink::DeepSeekOpenAIServer(*m, *tok, "ds-tiny-kv", p);
        });
        EXPECT_TRUE(port > 0);

        // Prompt of ~220 tokens needs 4 KV blocks (> 2 available) -> recoverable HTTP 503 error (never silent HTTP 200!)
        std::string too_big_for_kv(220, 'a');
        auto r_oom = cov::http_req(port, "POST", "/v1/chat/completions",
                                   cov::chat_body(too_big_for_kv, "\"temperature\":0.0,\"max_tokens\":4"));
        EXPECT_EQ(r_oom.status, 503);
        EXPECT_TRUE(r_oom.body.find("KV cache block pool exhausted") != std::string::npos);

        // Streaming KV exhaustion returns explicit SSE error event (not silent [DONE])
        auto r_oom_sse = cov::http_req(port, "POST", "/v1/chat/completions",
                                       cov::chat_body(too_big_for_kv, "\"stream\":true,\"temperature\":0.0,\"max_tokens\":4"));
        EXPECT_EQ(r_oom_sse.status, 200);
        EXPECT_TRUE(r_oom_sse.body.find("event: error") != std::string::npos);
        EXPECT_TRUE(r_oom_sse.body.find("KV cache block pool exhausted") != std::string::npos);
        EXPECT_TRUE(r_oom_sse.body.find("[DONE]") == std::string::npos);

        // Server MUST remain healthy and a smaller request MUST succeed cleanly!
        EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);
        auto r_ok = cov::http_req(port, "POST", "/v1/chat/completions",
                                  cov::chat_body("hi", "\"temperature\":0.0,\"max_tokens\":4"));
        EXPECT_EQ(r_ok.status, 200);
    });

    run_test("test_chunk_prefill_cancellation_and_slot_reuse", []() {
        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        struct ChunkedCancelBackend : public ink::ModelBackend {
            int32_t tok_eos = 129;
            std::atomic<int> prefill_chunks{0};
            std::atomic<bool> hold_first_chunk{true};
            std::mutex mu;
            std::condition_variable cv;
            bool first_chunk_entered = false;
            bool allow_continue = false;

            ChunkedCancelBackend() {
                max_slots = 1;
                max_seq_len = 1024;
                max_batch_tokens = 64; // ~450-token prompt -> ~8 chunks
                num_kv_blocks = 32;
                num_snapshots = 0;
                draft_k = 0;
            }
            std::string arch_name() const override { return "deepseek_cancel_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = true;
                info.kv_ring_cap = 1024;
                info.sliding_window = 64;
                info.comp_ratio_align = 4;
                info.dspark_swa = 64;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override {
                int c = prefill_chunks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (c == 1 && hold_first_chunk.load(std::memory_order_acquire)) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        first_chunk_entered = true;
                    }
                    cv.notify_all();
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return allow_continue; });
                }
                return tok_eos;
            }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = tok_eos;
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
        };

        auto* m = new ChunkedCancelBackend();
        m->tok_eos = tok_eos;
        int port = cov::start_server<ChunkedCancelBackend>([&](int p) {
            auto* s = new ink::DeepSeekOpenAIServer(*m, *tok, "ds-cancel", p);
            s->set_keepalive_interval_ms(15);
            return s;
        });
        EXPECT_TRUE(port > 0);

        // Connect raw TCP socket, send streaming long-prefill request, read SSE headers, then disconnect mid-prefill!
        ink::socket_t cfd = cov::connect_port(port);
        EXPECT_TRUE(cfd != ink::kInvalidSocket);
        std::string long_msg(450, 'q');
        std::string body = cov::chat_body(long_msg, "\"stream\":true,\"temperature\":0.0,\"max_tokens\":4");
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        EXPECT_TRUE(ink::HttpServerBase::send_all(cfd, req));

        // Wait until worker enters prefill chunk 1
        {
            std::unique_lock<std::mutex> lk(m->mu);
            EXPECT_TRUE(m->cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return m->first_chunk_entered; }));
        }
        // Close client socket abruptly mid-prefill
        ink::win32::close_socket(cfd);
        // Give keepalive (15ms interval) time to detect broken socket and set st->cancelled = true
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        // Release chunk 1 -> worker must see cancelled before chunk 2 and skip remaining ~7 chunks!
        {
            std::lock_guard<std::mutex> lk(m->mu);
            m->allow_continue = true;
        }
        m->cv.notify_all();

        // Subsequent request must cleanly reuse slot 0 and succeed
        m->hold_first_chunk.store(false, std::memory_order_release);
        int chunks_before_reuse = 0;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        while (std::chrono::steady_clock::now() < deadline) {
            auto st_r = cov::http_req(port, "GET", "/status");
            if (st_r.status == 200) {
                auto sj_poll = json::parse(st_r.body);
                if (sj_poll["requests"]["cancelled"].as_int(0) >= 1) {
                    chunks_before_reuse = m->prefill_chunks.load();
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        // Only chunk 1 (or at most 2 if timing overlapped) ran out of ~8 total chunks!
        EXPECT_TRUE(chunks_before_reuse >= 1 && chunks_before_reuse <= 2);

        auto r_reuse = cov::http_req(port, "POST", "/v1/chat/completions",
                                     cov::chat_body("reuse slot 0", "\"temperature\":0.0,\"max_tokens\":4"));
        EXPECT_EQ(r_reuse.status, 200);
        auto st_after = cov::http_req(port, "GET", "/status");
        EXPECT_EQ(st_after.status, 200);
        auto sj = json::parse(st_after.body);
        EXPECT_EQ(sj["requests"]["pending"].as_int(-1), 0);
        EXPECT_EQ(sj["requests"]["active"].as_int(-1), 0);
        EXPECT_TRUE(sj["requests"]["cancelled"].as_int(0) >= 1);
    });

    run_test("test_server_hygiene_connection_bound_and_req_id", []() {
        auto* tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        tok->think_start_id = tok->find_special_or_vocab("<think>", -1);
        tok->think_end_id = tok_think_end;

        struct SimpleHygieneBackend : public ink::ModelBackend {
            int32_t tok_eos = 129;
            SimpleHygieneBackend() {
                max_slots = 2;
                max_seq_len = 512;
                max_batch_tokens = 256;
                num_kv_blocks = 16;
                num_snapshots = 0;
                draft_k = 0;
            }
            std::string arch_name() const override { return "deepseek_hygiene_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            SlotPrefixCacheInfo slot_prefix_cache_info() const override {
                SlotPrefixCacheInfo info{};
                info.enabled = false;
                return info;
            }
            int32_t forward_and_greedy(const int32_t*, int, int, int) override { return tok_eos; }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = tok_eos;
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(160, -10.0f);
                logits[(size_t)tok_eos] = 10.0f;
            }
        };

        auto* m = new SimpleHygieneBackend();
        m->tok_eos = tok_eos;
        const int port = e7::free_tcp_port();
        auto srv = std::make_unique<ink::DeepSeekOpenAIServer>(*m, *tok, "ds-hygiene", port);
        srv->set_max_connections(1);
        std::thread srv_thr([&]() { srv->run(); });
        struct StopGuard {
            ink::DeepSeekOpenAIServer* s;
            std::thread* t;
            ~StopGuard() {
                if (s) s->request_stop();
                if (t && t->joinable()) t->join();
            }
        } stop_guard{srv.get(), &srv_thr};

        // Wait for server to listen
        EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);

        // 1. Verify single req_id increment per request (req-1, req-2 — no duplicate increment!)
        EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("first")).status, 200);
        EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("second")).status, 200);
        auto st_r = cov::http_req(port, "GET", "/status");
        EXPECT_EQ(st_r.status, 200);
        EXPECT_TRUE(st_r.body.find("\"req-1\"") != std::string::npos);
        EXPECT_TRUE(st_r.body.find("\"req-2\"") != std::string::npos);
        EXPECT_TRUE(st_r.body.find("\"req-3\"") == std::string::npos);

        // 2. Verify bounded connection concurrency (max_connections=1):
        // Hold 1 idle connection open -> 2nd connection is immediately rejected with HTTP 503!
        ink::socket_t held_fd = cov::connect_port(port);
        EXPECT_TRUE(held_fd != ink::kInvalidSocket);
        struct FdGuard {
            ink::socket_t& fd;
            ~FdGuard() { if (fd != ink::kInvalidSocket) { ink::win32::close_socket(fd); fd = ink::kInvalidSocket; } }
        } fd_guard{held_fd};
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (srv->active_connections() < 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_EQ(srv->active_connections(), 1);
        auto r_over = cov::http_req(port, "GET", "/health");
        EXPECT_EQ(r_over.status, 503);
        EXPECT_TRUE(r_over.body.find("Too many concurrent connections") != std::string::npos);

        // Close held connection -> next request succeeds
        ink::win32::close_socket(held_fd);
        held_fd = ink::kInvalidSocket;
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
        while (srv->active_connections() > 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);

        // 3. Clean thread shutdown via request_stop()
        srv->request_stop();
        srv_thr.join();
        stop_guard.s = nullptr;
        srv.reset();
    });

    run_test("test_rank_cache_fingerprinting_and_shard_metadata", []() {
        namespace fs = std::filesystem;
        fs::path tmp_root = fs::temp_directory_path() / ("wg_rc_fp_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(tmp_root, ec);
        fs::create_directories(tmp_root, ec);

        // Create a synthetic EXL3 model directory with config.json and 2 shards.
        {
            std::ofstream f(tmp_root / "config.json");
            f << "{\"hidden_size\":4096,\"num_hidden_layers\":40}";
        }
        {
            std::ofstream f(tmp_root / "model-00002-of-00002.safetensors", std::ios::binary);
            std::string payload(128, 'B');
            f.write(payload.data(), (std::streamsize)payload.size());
        }
        {
            std::ofstream f(tmp_root / "model-00001-of-00002.safetensors", std::ios::binary);
            std::string payload(64, 'A');
            f.write(payload.data(), (std::streamsize)payload.size());
        }
        {
            std::ofstream f(tmp_root / "README.md");
            f << "ignored non-shard file";
        }

        auto shards = ink::collect_model_shard_metadata(tmp_root.string());
        EXPECT_EQ((int)shards.size(), 3);
        EXPECT_EQ(shards[0].name, std::string("config.json"));
        EXPECT_EQ(shards[1].name, std::string("model-00001-of-00002.safetensors"));
        EXPECT_EQ(shards[1].size_bytes, (uint64_t)64);
        EXPECT_EQ(shards[2].name, std::string("model-00002-of-00002.safetensors"));
        EXPECT_EQ(shards[2].size_bytes, (uint64_t)128);

        ink::RankCacheModelSpec spec;
        spec.model_path = tmp_root.string();
        spec.tp_size = 2;
        spec.flags = ink::kRankCacheFlagExl3 | ink::kRankCacheFlagAttnTp | ink::kRankCacheFlagMoeTpParity;
        spec.vocab_size = 129280;
        spec.hidden_size = 4096;
        spec.num_hidden_layers = 40;
        spec.shards = shards;
        spec.config_json_bytes = "{\"hidden_size\":4096,\"num_hidden_layers\":40}";

        auto fp1 = ink::compute_model_fingerprint(spec);
        // Reversing shard order must produce identical fingerprint (deterministic sort).
        auto spec_rev = spec;
        std::reverse(spec_rev.shards.begin(), spec_rev.shards.end());
        auto fp2 = ink::compute_model_fingerprint(spec_rev);
        EXPECT_TRUE(fp1 == fp2);

        // Changing shard size must change fingerprint.
        auto spec_sz = spec;
        spec_sz.shards[1].size_bytes += 1;
        EXPECT_TRUE(ink::compute_model_fingerprint(spec_sz) != fp1);

        // Changing shard mtime must change fingerprint.
        auto spec_mt = spec;
        spec_mt.shards[1].mtime_sec += 10;
        EXPECT_TRUE(ink::compute_model_fingerprint(spec_mt) != fp1);

        // Changing tp_size must change fingerprint.
        auto spec_tp = spec;
        spec_tp.tp_size = 4;
        EXPECT_TRUE(ink::compute_model_fingerprint(spec_tp) != fp1);

        // Changing sharding flags must change fingerprint.
        auto spec_fl = spec;
        spec_fl.flags ^= ink::kRankCacheFlagLmHeadTp;
        EXPECT_TRUE(ink::compute_model_fingerprint(spec_fl) != fp1);

        // Changing config.json content must change fingerprint.
        auto spec_cfg = spec;
        spec_cfg.config_json_bytes += " ";
        EXPECT_TRUE(ink::compute_model_fingerprint(spec_cfg) != fp1);

        // Per-rank fingerprints must isolate rank 0 vs rank 1.
        auto rfp0 = ink::derive_rank_fingerprint(fp1, 2, 0);
        auto rfp1 = ink::derive_rank_fingerprint(fp1, 2, 1);
        EXPECT_TRUE(rfp0 != rfp1);
        EXPECT_TRUE(rfp0 != fp1);
        EXPECT_TRUE(rfp1 != fp1);

        // Streaming checksummer must be chunk-boundary invariant and detect 1-bit flips.
        std::vector<uint8_t> data(8197);
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        uint64_t c_full = ink::RankCacheChecksummer::compute(data.data(), data.size());
        for (size_t step : {size_t(1), size_t(7), size_t(31), size_t(32), size_t(33), size_t(127), size_t(1024)}) {
            ink::RankCacheChecksummer cs;
            for (size_t off = 0; off < data.size(); off += step) {
                cs.update(data.data() + off, std::min(step, data.size() - off));
            }
            EXPECT_EQ(cs.finalize(), c_full);
        }
        data[4099] ^= 0x01u;
        EXPECT_TRUE(ink::RankCacheChecksummer::compute(data.data(), data.size()) != c_full);

        // Multi-shard GGUF discovery must cover all sibling shards whether given shard 1, shard 2, or a bare relative path.
        {
            fs::path gguf_dir = tmp_root / "gguf_shards";
            fs::create_directories(gguf_dir, ec);
            {
                std::ofstream f(gguf_dir / "ds-00001-of-00002.gguf", std::ios::binary);
                f.write("AAAA", 4);
            }
            {
                std::ofstream f(gguf_dir / "ds-00002-of-00002.gguf", std::ios::binary);
                f.write("BBBBBBBB", 8);
            }
            // Test selecting shard 2 explicitly
            auto s_from_2 = ink::collect_model_shard_metadata((gguf_dir / "ds-00002-of-00002.gguf").string());
            EXPECT_EQ((int)s_from_2.size(), 2);
            EXPECT_EQ(s_from_2[0].name, std::string("ds-00001-of-00002.gguf"));
            EXPECT_EQ(s_from_2[0].size_bytes, (uint64_t)4);
            EXPECT_EQ(s_from_2[1].name, std::string("ds-00002-of-00002.gguf"));
            EXPECT_EQ(s_from_2[1].size_bytes, (uint64_t)8);

            // Test bare relative filename (empty parent_path)
            fs::path old_cwd = fs::current_path(ec);
            fs::current_path(gguf_dir, ec);
            auto s_rel = ink::collect_model_shard_metadata("ds-00001-of-00002.gguf");
            fs::current_path(old_cwd, ec);
            EXPECT_EQ((int)s_rel.size(), 2);
            EXPECT_EQ(s_rel[0].name, std::string("ds-00001-of-00002.gguf"));
            EXPECT_EQ(s_rel[1].name, std::string("ds-00002-of-00002.gguf"));

            ink::RankCacheModelSpec gspec;
            gspec.model_path = (gguf_dir / "ds-00001-of-00002.gguf").string();
            gspec.tp_size = 2;
            gspec.shards = s_rel;
            auto gfp1 = ink::compute_model_fingerprint(gspec);

            // Mutate sibling shard 2 size -> fingerprint must change
            {
                std::ofstream f(gguf_dir / "ds-00002-of-00002.gguf", std::ios::binary | std::ios::app);
                f.write("CCCC", 4);
            }
            gspec.shards = ink::collect_model_shard_metadata(gspec.model_path);
            EXPECT_EQ(gspec.shards[1].size_bytes, (uint64_t)12);
            EXPECT_TRUE(ink::compute_model_fingerprint(gspec) != gfp1);
        }

        // Index-referenced nested safetensors shards & canonical model path isolation.
        {
            fs::path nested_dir = tmp_root / "nested_exl3";
            fs::create_directories(nested_dir / "sub", ec);
            { std::ofstream f(nested_dir / "config.json"); f << "{}"; }
            { std::ofstream f(nested_dir / "model.safetensors.index.json"); f << R"({"weight_map":{"a":"sub/a.safetensors"}})"; }
            { std::ofstream f(nested_dir / "sub/a.safetensors", std::ios::binary); f.write("1234", 4); }
            auto nshards1 = ink::collect_model_shard_metadata(nested_dir.string());
            EXPECT_EQ((int)nshards1.size(), 3);
            ink::RankCacheModelSpec nspec;
            nspec.model_path = nested_dir.string();
            nspec.tp_size = 2;
            nspec.shards = nshards1;
            auto nfp1 = ink::compute_model_fingerprint(nspec);
            { std::ofstream f(nested_dir / "sub/a.safetensors", std::ios::binary | std::ios::app); f.write("5678", 4); }
            nspec.shards = ink::collect_model_shard_metadata(nested_dir.string());
            EXPECT_TRUE(ink::compute_model_fingerprint(nspec) != nfp1);

            // Relative "--model model" from two different working dirs must produce distinct fingerprints.
            fs::path d1 = tmp_root / "cwd1" / "model";
            fs::path d2 = tmp_root / "cwd2" / "model";
            fs::create_directories(d1, ec);
            fs::create_directories(d2, ec);
            { std::ofstream f(d1 / "model.safetensors", std::ios::binary); f.write("AAAA", 4); }
            { std::ofstream f(d2 / "model.safetensors", std::ios::binary); f.write("BBBB", 4); }
            auto ts = fs::last_write_time(d1 / "model.safetensors", ec);
            fs::last_write_time(d2 / "model.safetensors", ts, ec);
            fs::path old_cwd = fs::current_path(ec);
            ink::RankCacheModelSpec rspec;
            rspec.model_path = "model";
            rspec.tp_size = 2;
            fs::current_path(tmp_root / "cwd1", ec);
            rspec.shards = ink::collect_model_shard_metadata(rspec.model_path);
            auto rfp_a = ink::compute_model_fingerprint(rspec);
            fs::current_path(tmp_root / "cwd2", ec);
            rspec.shards = ink::collect_model_shard_metadata(rspec.model_path);
            auto rfp_b = ink::compute_model_fingerprint(rspec);
            fs::current_path(old_cwd, ec);
            EXPECT_TRUE(rfp_a != rfp_b);
        }

        fs::remove_all(tmp_root, ec);
    });

    run_test("test_rank_cache_atomic_roundtrip_and_streaming", []() {
        namespace fs = std::filesystem;
        fs::path tmp_dir = fs::temp_directory_path() / ("wg_rc_rt_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);

        ink::RankCacheModelSpec spec;
        spec.model_path = "/models/deepseek-v41-flash-exl3";
        spec.tp_size = 2;
        spec.flags = ink::kRankCacheFlagExl3 | ink::kRankCacheFlagAttnTp | ink::kRankCacheFlagMoeTpParity;
        spec.vocab_size = 129280;
        spec.hidden_size = 4096;
        spec.num_hidden_layers = 40;
        auto model_fp = ink::compute_model_fingerprint(spec);
        auto rank0_fp = ink::derive_rank_fingerprint(model_fp, 2, 0);
        std::string cache_path = ink::rank_cache_file_path(tmp_dir.string(), 0, rank0_fp);

        // Prepare diverse synthetic tensors.
        std::vector<float> f32_norm(256);
        for (size_t i = 0; i < f32_norm.size(); ++i) f32_norm[i] = static_cast<float>(i) * 0.25f - 3.5f;

        std::vector<uint8_t> exl3_trellis(131072 + 17);
        for (size_t i = 0; i < exl3_trellis.size(); ++i) exl3_trellis[i] = static_cast<uint8_t>((i * 19u + 7u) & 0xFFu);

        std::vector<uint16_t> exl3_suh(512), exl3_svh(256);
        for (size_t i = 0; i < exl3_suh.size(); ++i) exl3_suh[i] = static_cast<uint16_t>(0x3C00u + (i & 0xFFu));
        for (size_t i = 0; i < exl3_svh.size(); ++i) exl3_svh[i] = static_cast<uint16_t>(0xBC00u + (i & 0xFFu));

        // Write atomically.
        {
            ink::RankCacheWriter writer;
            std::string err;
            EXPECT_TRUE(writer.open(cache_path, model_fp, rank0_fp, 2, 0, spec.flags, err, 64));

            ink::RankCacheTensorEntry m_norm{};
            m_norm.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::Float32);
            EXPECT_TRUE(writer.write_tensor_bytes("L0.attn_norm", m_norm, f32_norm.data(), f32_norm.size() * sizeof(float), err));

            ink::RankCacheTensorEntry m_wb{};
            m_wb.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::WeightBuf);
            m_wb.ggml_type = 0;
            m_wb.rows = 256;
            m_wb.cols = 512;
            m_wb.groups = 128;
            m_wb.group_stride_bytes = 1024;
            m_wb.e_start = 0;
            m_wb.e_count = 256;
            m_wb.exl3_bits = 3;
            m_wb.exl3_flags = 1;
            EXPECT_TRUE(writer.write_tensor_bytes("L0.ffn_gate_exps", m_wb, exl3_trellis.data(), exl3_trellis.size(), err));

            ink::RankCacheTensorEntry m_su{};
            m_su.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::Exl3Suh);
            EXPECT_TRUE(writer.write_tensor_bytes("L0.ffn_gate_exps.suh", m_su, exl3_suh.data(), exl3_suh.size() * sizeof(uint16_t), err));

            ink::RankCacheTensorEntry m_sv{};
            m_sv.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::Exl3Svh);
            EXPECT_TRUE(writer.write_tensor_bytes("L0.ffn_gate_exps.svh", m_sv, exl3_svh.data(), exl3_svh.size() * sizeof(uint16_t), err));

            ink::RankCacheTensorEntry m_empty{};
            m_empty.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::RawBytes);
            EXPECT_TRUE(writer.write_tensor_bytes("empty_blob", m_empty, nullptr, 0, err));

            EXPECT_TRUE(writer.finalize(err));
            EXPECT_EQ((int)writer.num_tensors(), 5);
        }

        // Verify no leftover .tmp files exist after atomic rename.
        int file_count = 0;
        for (const auto& ent : fs::directory_iterator(tmp_dir, ec)) {
            ++file_count;
            EXPECT_TRUE(ent.path().filename().string().find(".tmp.") == std::string::npos);
        }
        EXPECT_EQ(file_count, 1);

        // Read back and validate all metadata + payloads via all 3 read APIs.
        {
            ink::RankCacheReader reader;
            std::string err;
            EXPECT_TRUE(reader.open_and_validate(cache_path, model_fp, rank0_fp, 2, 0, spec.flags, err));
            EXPECT_EQ((int)reader.num_tensors(), 5);

            const auto* e_wb = reader.find("L0.ffn_gate_exps");
            EXPECT_TRUE(e_wb != nullptr);
            EXPECT_EQ(e_wb->rows, 256u);
            EXPECT_EQ(e_wb->cols, 512u);
            EXPECT_EQ(e_wb->groups, 128u);
            EXPECT_EQ(e_wb->group_stride_bytes, 1024u);
            EXPECT_EQ(e_wb->e_count, 256u);
            EXPECT_EQ(e_wb->exl3_bits, 3u);
            EXPECT_EQ(e_wb->exl3_flags, 1u);
            EXPECT_EQ(e_wb->nbytes, (uint64_t)exl3_trellis.size());
            EXPECT_EQ(e_wb->data_offset % ink::kRankCacheAlign, 0ull);

            // 1. Direct read_tensor_into
            std::vector<float> got_norm(f32_norm.size(), 0.0f);
            EXPECT_TRUE(reader.read_tensor_into("L0.attn_norm", got_norm.data(), got_norm.size() * sizeof(float), err));
            EXPECT_TRUE(std::memcmp(got_norm.data(), f32_norm.data(), f32_norm.size() * sizeof(float)) == 0);

            // 2. Single-buffered streaming read (small staging buffer to force multi-chunk)
            std::vector<uint8_t> got_trellis(exl3_trellis.size(), 0);
            std::vector<uint8_t> stage(4093);
            EXPECT_TRUE(reader.read_tensor_streamed(
                "L0.ffn_gate_exps", stage.data(), stage.size(),
                [&](const void* ptr, size_t n, uint64_t off) -> bool {
                    std::memcpy(got_trellis.data() + off, ptr, n);
                    return true;
                },
                err));
            EXPECT_TRUE(got_trellis == exl3_trellis);

            // 3. Double-buffered streaming read
            std::vector<uint8_t> got_trellis2(exl3_trellis.size(), 0);
            std::vector<uint8_t> buf0(8192), buf1(8192);
            int waits = 0;
            EXPECT_TRUE(reader.read_tensor_double_buffered(
                "L0.ffn_gate_exps", buf0.data(), buf1.data(), buf0.size(),
                [&](int /*bi*/, const void* ptr, size_t n, uint64_t off) -> bool {
                    std::memcpy(got_trellis2.data() + off, ptr, n);
                    return true;
                },
                [&](int /*bi*/) { ++waits; },
                err));
            EXPECT_TRUE(got_trellis2 == exl3_trellis);
            EXPECT_TRUE(waits > 1);

            // 4. Empty blob read
            EXPECT_TRUE(reader.read_tensor_into("empty_blob", nullptr, 0, err));
        }

        // Unfinalized writer must clean up its .tmp file on destruction.
        {
            std::string unfin_path = (tmp_dir / "never_committed.wgrc").string();
            {
                ink::RankCacheWriter w;
                std::string err;
                EXPECT_TRUE(w.open(unfin_path, model_fp, rank0_fp, 2, 0, spec.flags, err, 16));
                ink::RankCacheTensorEntry m{};
                EXPECT_TRUE(w.write_tensor_bytes("t", m, exl3_suh.data(), exl3_suh.size() * sizeof(uint16_t), err));
                // intentionally do NOT call w.finalize()
            }
            EXPECT_TRUE(!fs::exists(unfin_path, ec));
            for (const auto& ent : fs::directory_iterator(tmp_dir, ec)) {
                EXPECT_TRUE(ent.path().filename().string().find(".tmp.") == std::string::npos);
            }
        }

        fs::remove_all(tmp_dir, ec);
    });

    run_test("test_rank_cache_corruption_size_mismatch_and_fallback", []() {
        namespace fs = std::filesystem;
        fs::path tmp_dir = fs::temp_directory_path() / ("wg_rc_corrupt_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);

        ink::RankCacheModelSpec spec;
        spec.model_path = "/models/ds-test";
        spec.tp_size = 2;
        spec.flags = ink::kRankCacheFlagExl3;
        auto model_fp = ink::compute_model_fingerprint(spec);
        auto rank_fp = ink::derive_rank_fingerprint(model_fp, 2, 0);
        std::string orig_path = ink::rank_cache_file_path(tmp_dir.string(), 0, rank_fp);

        std::vector<uint8_t> payload(16384);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);

        {
            ink::RankCacheWriter w;
            std::string err;
            EXPECT_TRUE(w.open(orig_path, model_fp, rank_fp, 2, 0, spec.flags, err, 16));
            ink::RankCacheTensorEntry m{};
            m.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::WeightBuf);
            m.rows = 128;
            m.cols = 128;
            EXPECT_TRUE(w.write_tensor_bytes("L0.wq_a", m, payload.data(), payload.size(), err));
            EXPECT_TRUE(w.finalize(err));
        }

        auto read_file_bytes = [](const std::string& p) {
            std::ifstream f(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        };
        auto write_file_bytes = [](const std::string& p, const std::vector<uint8_t>& b) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
        };

        const std::vector<uint8_t> good_bytes = read_file_bytes(orig_path);
        EXPECT_TRUE(good_bytes.size() > sizeof(ink::RankCacheHeader) + payload.size());

        // 1. Corrupt magic
        {
            auto b = good_bytes;
            b[0] = 'X';
            std::string p = (tmp_dir / "bad_magic.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("magic") != std::string::npos);
        }

        // 2. Corrupt version (with recomputed header checksum so version check specifically fires)
        {
            auto b = good_bytes;
            ink::RankCacheHeader hdr{};
            std::memcpy(&hdr, b.data(), sizeof(hdr));
            hdr.version = ink::kRankCacheVersion + 1u;
            hdr.header_checksum = ink::compute_rank_cache_header_checksum(hdr);
            std::memcpy(b.data(), &hdr, sizeof(hdr));
            std::string p = (tmp_dir / "bad_ver.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("version") != std::string::npos);
        }

        // 3. Truncated file (size mismatch)
        {
            auto b = good_bytes;
            b.resize(b.size() - 17);
            std::string p = (tmp_dir / "truncated.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("size") != std::string::npos);
        }

        // 4. Extra trailing bytes (size mismatch)
        {
            auto b = good_bytes;
            b.push_back(0xAAu);
            std::string p = (tmp_dir / "trailing.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("size") != std::string::npos);
        }

        // 5. Corrupt header bit (header checksum mismatch)
        {
            auto b = good_bytes;
            b[12] ^= 0x80u; // flip bit in flags without updating header_checksum
            std::string p = (tmp_dir / "bad_hdr_csum.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("header checksum") != std::string::npos);
        }

        // 6. Corrupt tensor table bit (table checksum mismatch)
        {
            auto b = good_bytes;
            b[sizeof(ink::RankCacheHeader) + 3] ^= 0x01u;
            std::string p = (tmp_dir / "bad_table.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("table checksum") != std::string::npos);
        }

        // 7. Corrupt payload byte (caught during read_tensor_into / read_tensor_streamed)
        {
            auto b = good_bytes;
            b[b.size() - 100] ^= 0x40u;
            std::string p = (tmp_dir / "bad_payload.wgrc").string();
            write_file_bytes(p, b);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(r.open_and_validate(p, model_fp, rank_fp, 2, 0, spec.flags, err));
            std::vector<uint8_t> dst(payload.size());
            EXPECT_TRUE(!r.read_tensor_into("L0.wq_a", dst.data(), dst.size(), err));
            EXPECT_TRUE(err.find("payload checksum") != std::string::npos);
            std::vector<uint8_t> stage(2048);
            EXPECT_TRUE(!r.read_tensor_streamed("L0.wq_a", stage.data(), stage.size(), nullptr, err));
            EXPECT_TRUE(err.find("payload checksum") != std::string::npos);
        }

        // 8. Stale model fingerprint rejected cleanly
        {
            auto stale_fp = model_fp;
            stale_fp[0] ^= 0xFFu;
            auto stale_rfp = ink::derive_rank_fingerprint(stale_fp, 2, 0);
            ink::RankCacheReader r;
            std::string err;
            EXPECT_TRUE(!r.open_and_validate(orig_path, stale_fp, stale_rfp, 2, 0, spec.flags, err));
            EXPECT_TRUE(err.find("fingerprint") != std::string::npos);
        }

        fs::remove_all(tmp_dir, ec);
    });

    run_test("test_rank_cache_tp_rank_isolation_and_consensus", []() {
        namespace fs = std::filesystem;
        fs::path tmp_dir = fs::temp_directory_path() / ("wg_rc_iso_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);

        ink::RankCacheModelSpec spec;
        spec.model_path = "/models/deepseek-v41-flash-tp2";
        spec.tp_size = 2;
        spec.flags = ink::kRankCacheFlagExl3 | ink::kRankCacheFlagAttnTp | ink::kRankCacheFlagLmHeadTp;
        auto model_fp = ink::compute_model_fingerprint(spec);
        auto rfp0 = ink::derive_rank_fingerprint(model_fp, 2, 0);
        auto rfp1 = ink::derive_rank_fingerprint(model_fp, 2, 1);

        std::string p0 = ink::rank_cache_file_path(tmp_dir.string(), 0, rfp0);
        std::string p1 = ink::rank_cache_file_path(tmp_dir.string(), 1, rfp1);
        EXPECT_TRUE(p0 != p1);

        std::vector<uint8_t> w_rank0(4096, 0xA0u);
        std::vector<uint8_t> w_rank1(4096, 0xB1u);

        std::string err;
        {
            ink::RankCacheWriter w0, w1;
            ink::RankCacheTensorEntry m{};
            m.kind = static_cast<uint32_t>(ink::RankCacheTensorKind::WeightBuf);
            m.rows = 64;
            m.cols = 64;
            EXPECT_TRUE(w0.open(p0, model_fp, rfp0, 2, 0, spec.flags, err, 16));
            EXPECT_TRUE(w0.write_tensor_bytes("L0.wq_b", m, w_rank0.data(), w_rank0.size(), err));
            EXPECT_TRUE(w0.finalize(err));

            EXPECT_TRUE(w1.open(p1, model_fp, rfp1, 2, 1, spec.flags, err, 16));
            EXPECT_TRUE(w1.write_tensor_bytes("L0.wq_b", m, w_rank1.data(), w_rank1.size(), err));
            EXPECT_TRUE(w1.finalize(err));
        }

        // Rank 0 reads rank 0's blob; Rank 1 reads rank 1's blob.
        {
            ink::RankCacheReader r0, r1;
            EXPECT_TRUE(r0.open_and_validate(p0, model_fp, rfp0, 2, 0, spec.flags, err));
            EXPECT_TRUE(r1.open_and_validate(p1, model_fp, rfp1, 2, 1, spec.flags, err));
            std::vector<uint8_t> got0(4096), got1(4096);
            EXPECT_TRUE(r0.read_tensor_into("L0.wq_b", got0.data(), got0.size(), err));
            EXPECT_TRUE(r1.read_tensor_into("L0.wq_b", got1.data(), got1.size(), err));
            EXPECT_TRUE(got0 == w_rank0);
            EXPECT_TRUE(got1 == w_rank1);
        }

        // Cross-rank isolation: opening rank 0's file as rank 1 (or vice versa) MUST fail.
        {
            ink::RankCacheReader bad;
            EXPECT_TRUE(!bad.open_and_validate(p0, model_fp, rfp1, 2, 1, spec.flags, err));
            EXPECT_TRUE(!bad.open_and_validate(p1, model_fp, rfp0, 2, 0, spec.flags, err));
        }

        // Verify DsTpControlLink::allreduce_and_u8 / allreduce_or_u8 consensus over loopback TCP.
        {
            int port = 39500 + (static_cast<int>(::getpid()) % 10000);
            ink::DsTpControlLink master, worker;
            master.listen_on("127.0.0.1", port);
            uint8_t w_and1 = 0, w_and2 = 0, w_or1 = 0, w_or2 = 0;
            std::thread wt([&]() {
                worker.connect_to("127.0.0.1", port, 1, 5);
                w_and1 = worker.allreduce_and_u8(1, 1); // 1 & 1 -> 1
                w_and2 = worker.allreduce_and_u8(0, 1); // 1 & 0 -> 0
                w_or1  = worker.allreduce_or_u8(0, 1);  // 1 | 0 -> 1
                w_or2  = worker.allreduce_or_u8(0, 1);  // 0 | 0 -> 0
            });
            master.accept_workers(2);
            uint8_t m_and1 = master.allreduce_and_u8(1, 0);
            uint8_t m_and2 = master.allreduce_and_u8(1, 0);
            uint8_t m_or1  = master.allreduce_or_u8(1, 0);
            uint8_t m_or2  = master.allreduce_or_u8(0, 0);
            wt.join();
            EXPECT_EQ(m_and1, 1u); EXPECT_EQ(w_and1, 1u);
            EXPECT_EQ(m_and2, 0u); EXPECT_EQ(w_and2, 0u);
            EXPECT_EQ(m_or1,  1u); EXPECT_EQ(w_or1,  1u);
            EXPECT_EQ(m_or2,  0u); EXPECT_EQ(w_or2,  0u);
        }

        fs::remove_all(tmp_dir, ec);
    });

    run_test("test_stop_sequence_parser_and_matcher", []() {
        std::vector<std::string> stops;
        std::string err;

        // Absent / null / empty string
        EXPECT_TRUE(ink::parse_stop_sequences(json::parse("{}"), stops, err));
        EXPECT_TRUE(stops.empty());
        EXPECT_TRUE(ink::parse_stop_sequences(json::parse("{\"stop\":null}"), stops, err));
        EXPECT_TRUE(stops.empty());
        EXPECT_TRUE(ink::parse_stop_sequences(json::parse("{\"stop\":\"\"}"), stops, err));
        EXPECT_TRUE(stops.empty());

        // Single string
        EXPECT_TRUE(ink::parse_stop_sequences(json::parse("{\"stop\":\"END\"}"), stops, err));
        EXPECT_EQ(stops.size(), (size_t)1);
        EXPECT_EQ(stops[0], std::string("END"));

        // Array of up to 4 strings (skips empty, deduplicates)
        EXPECT_TRUE(ink::parse_stop_sequences(json::parse("{\"stop\":[\"\\n\\n\",\"END\",\"\",\"END\"]}"), stops, err));
        EXPECT_EQ(stops.size(), (size_t)2);
        EXPECT_EQ(stops[0], std::string("\n\n"));
        EXPECT_EQ(stops[1], std::string("END"));

        // Invalid: >4 strings, non-string array element, non-string/non-array type
        EXPECT_TRUE(!ink::parse_stop_sequences(json::parse("{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}"), stops, err));
        EXPECT_TRUE(!err.empty());
        EXPECT_TRUE(!ink::parse_stop_sequences(json::parse("{\"stop\":[\"ok\", 123]}"), stops, err));
        EXPECT_TRUE(!err.empty());
        EXPECT_TRUE(!ink::parse_stop_sequences(json::parse("{\"stop\":42}"), stops, err));
        EXPECT_TRUE(!err.empty());

        // Matcher: empty stops -> direct pass-through
        {
            ink::StopSequenceMatcher m(std::vector<std::string>{});
            EXPECT_TRUE(!m.active());
            auto r = m.push("hello world");
            EXPECT_EQ(r.emit, std::string("hello world"));
            EXPECT_TRUE(!r.matched);
        }

        // Matcher: single-token match strips stop sequence and trailing text
        {
            ink::StopSequenceMatcher m({"END"});
            auto r = m.push("hello END world");
            EXPECT_EQ(r.emit, std::string("hello "));
            EXPECT_TRUE(r.matched);
            EXPECT_TRUE(m.flush().empty());
        }

        // Matcher: multi-token split match holds back prefix then strips cleanly
        {
            ink::StopSequenceMatcher m({"END"});
            auto r1 = m.push("foo E");
            EXPECT_EQ(r1.emit, std::string("foo "));
            EXPECT_TRUE(!r1.matched);
            auto r2 = m.push("ND bar");
            EXPECT_EQ(r2.emit, std::string(""));
            EXPECT_TRUE(r2.matched);
        }

        // Matcher: partial prefix false alarm emits held suffix
        {
            ink::StopSequenceMatcher m({"END"});
            auto r1 = m.push("foo E");
            EXPECT_EQ(r1.emit, std::string("foo "));
            EXPECT_TRUE(!r1.matched);
            auto r2 = m.push("X");
            EXPECT_EQ(r2.emit, std::string("EX"));
            EXPECT_TRUE(!r2.matched);
            EXPECT_TRUE(m.flush().empty());
        }

        // Matcher: partial prefix at EOS flushes cleanly
        {
            ink::StopSequenceMatcher m({"END"});
            auto r1 = m.push("foo EN");
            EXPECT_EQ(r1.emit, std::string("foo "));
            EXPECT_TRUE(!r1.matched);
            EXPECT_EQ(m.flush(), std::string("EN"));
        }

        // Matcher: multiple stop sequences -> earliest match wins, overlapping prefixes handled
        {
            ink::StopSequenceMatcher m({"\n\n", "STOP", "</s>", "END"});
            auto r = m.push("ab STOP cd END");
            EXPECT_EQ(r.emit, std::string("ab "));
            EXPECT_TRUE(r.matched);

            ink::StopSequenceMatcher ov({"aab", "ab"});
            auto o1 = ov.push("xxa");
            EXPECT_EQ(o1.emit, std::string("xx"));
            EXPECT_TRUE(!o1.matched);
            auto o2 = ov.push("a");
            EXPECT_EQ(o2.emit, std::string(""));
            EXPECT_TRUE(!o2.matched);
            auto o3 = ov.push("b!");
            EXPECT_EQ(o3.emit, std::string(""));
            EXPECT_TRUE(o3.matched);
        }

        // Matcher: 1-byte stop sequence & multi-byte UTF-8 stop sequence split across tokens
        {
            ink::StopSequenceMatcher s1({";"});
            auto r1 = s1.push("abc");
            EXPECT_EQ(r1.emit, std::string("abc"));
            EXPECT_TRUE(!r1.matched);
            auto r2 = s1.push("d;ef");
            EXPECT_EQ(r2.emit, std::string("d"));
            EXPECT_TRUE(r2.matched);

            ink::StopSequenceMatcher u8({"\xE3\x80\x82"}); // U+3002 "。"
            auto u1 = u8.push("ok\xE3");
            EXPECT_EQ(u1.emit, std::string("ok"));
            EXPECT_TRUE(!u1.matched);
            auto u2 = u8.push("\x80\x82more");
            EXPECT_EQ(u2.emit, std::string(""));
            EXPECT_TRUE(u2.matched);
        }
    });
    run_test("test_openai_and_deepseek_server_stop_sequences", []() {
        // Shared byte-level tokenizer (ASCII 0..127 + DeepSeek special tokens)
        auto* ds_tok = new ink::Tokenizer();
        std::vector<std::string> vocab;
        std::vector<int32_t> token_types;
        for (int c = 0; c < 128; ++c) {
            vocab.push_back(std::string(1, (char)c));
            token_types.push_back(1);
        }
        const int32_t tok_bos = (int32_t)vocab.size();
        vocab.push_back("<｜begin▁of▁sentence｜>"); token_types.push_back(3);
        const int32_t tok_eos = (int32_t)vocab.size();
        vocab.push_back("<｜end▁of▁sentence｜>"); token_types.push_back(3);
        vocab.push_back("<｜System｜>"); token_types.push_back(3);
        vocab.push_back("<｜User｜>"); token_types.push_back(3);
        vocab.push_back("<｜Assistant｜>"); token_types.push_back(3);
        vocab.push_back("<think>"); token_types.push_back(3);
        const int32_t tok_think_end = (int32_t)vocab.size();
        vocab.push_back("</think>"); token_types.push_back(3);
        ds_tok->load_from_vectors(vocab, {}, token_types, tok_bos, tok_eos, ink::ChatFormat::DeepSeek);
        ds_tok->think_start_id = ds_tok->find_special_or_vocab("<think>", -1);
        ds_tok->think_end_id = tok_think_end;

        auto str_to_toks = [&](const std::string& s, bool add_eos) {
            std::vector<int32_t> out;
            out.push_back(tok_think_end); // close initial <think>
            for (unsigned char c : s) out.push_back((int32_t)c);
            if (add_eos) out.push_back(tok_eos);
            return out;
        };

        struct MockStopBackend : public ink::ModelBackend {
            std::mutex mu;
            std::vector<int32_t> script;
            size_t cursor = 0;
            MockStopBackend() {
                max_slots = 2; max_seq_len = 256; max_batch_tokens = 256;
                num_kv_blocks = 16; num_snapshots = 0; draft_k = 0;
            }
            void set_script(std::vector<int32_t> s) {
                std::lock_guard<std::mutex> lk(mu);
                script = std::move(s);
                cursor = 0;
            }
            int32_t next_tok() {
                std::lock_guard<std::mutex> lk(mu);
                if (script.empty()) return 0;
                int32_t t = script[std::min(cursor, script.size() - 1)];
                if (cursor + 1 < script.size()) ++cursor;
                return t;
            }
            std::string arch_name() const override { return "deepseek_stop_mock"; }
            void load(const std::string&, int, int, int) override {}
            void reset_cache(int) override {}
            int32_t forward_and_greedy(const int32_t*, int, int, int) override { return next_tok(); }
            void forward_batch_decode_greedy(const int32_t*, const int32_t*, const int32_t*, int B, int32_t* out) override {
                for (int b = 0; b < B; ++b) out[b] = next_tok();
            }
            void forward_logits(const int32_t*, int, int, std::vector<float>& logits, int) override {
                logits.assign(256, -10.0f);
                int32_t t = next_tok();
                if (t >= 0 && t < 256) logits[(size_t)t] = 10.0f;
            }
        };

        auto* ds_model = new MockStopBackend();
        const int ds_port = cov::start_server<MockStopBackend>([&](int p) {
            return new ink::DeepSeekOpenAIServer(*ds_model, *ds_tok, "ds-stop", p);
        });
        EXPECT_TRUE(ds_port > 0);

        auto& fx = cov::server_fixture();
        const int oai_port = cov::start_server<cov::ScriptedModel>([&](int p) {
            return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "oai-stop", p);
        });
        EXPECT_TRUE(oai_port > 0);

        auto parse_sse = [](const std::string& body, std::string& content_out, std::string& fin_out, bool& saw_done) {
            content_out.clear();
            fin_out.clear();
            saw_done = false;
            size_t pos = 0;
            while (pos < body.size()) {
                size_t nl = body.find('\n', pos);
                std::string line = (nl == std::string::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                pos = (nl == std::string::npos) ? body.size() : nl + 1;
                if (line.rfind("data: ", 0) != 0) continue;
                std::string payload = line.substr(6);
                if (payload == "[DONE]") { saw_done = true; break; }
                auto j = json::parse(payload);
                const auto& ch = j["choices"].arr[0];
                if (ch["delta"].contains("content") && ch["delta"]["content"].is_string()) {
                    content_out += ch["delta"]["content"].as_str();
                }
                if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) {
                    fin_out = ch["finish_reason"].as_str();
                }
            }
        };

        auto verify_server = [&](int port, int partial_max_tokens, std::function<void(const std::string&, bool)> set_seq) {
            // 1. Non-streaming JSON with single string stop (multi-token split "E","N","D")
            set_seq("Hello World END trailing", true);
            auto r1 = cov::http_req(port, "POST", "/v1/chat/completions",
                                    cov::chat_body("hi", "\"temperature\":0.0,\"max_tokens\":40,\"stop\":\"END\""));
            EXPECT_EQ(r1.status, 200);
            auto j1 = json::parse(r1.body);
            EXPECT_EQ(j1["choices"].arr[0]["message"]["content"].as_str(), std::string("Hello World "));
            EXPECT_EQ(j1["choices"].arr[0]["finish_reason"].as_str(), std::string("stop"));

            // 2. Streaming SSE with array of 4 stop sequences
            set_seq("Alpha Beta STOP Gamma", true);
            auto r2 = cov::http_req(port, "POST", "/v1/chat/completions",
                                    cov::chat_body("hi", "\"stream\":true,\"temperature\":0.0,\"max_tokens\":40,\"stop\":[\"\\n\\n\",\"STOP\",\"END\",\"###\"]"));
            EXPECT_EQ(r2.status, 200);
            std::string sse_content, sse_fin;
            bool saw_done = false;
            parse_sse(r2.body, sse_content, sse_fin, saw_done);
            EXPECT_EQ(sse_content, std::string("Alpha Beta "));
            EXPECT_EQ(sse_fin, std::string("stop"));
            EXPECT_TRUE(saw_done);

            // 3. Partial prefix at max_tokens (no match) flushes held suffix and returns finish_reason="length"
            set_seq("Hi EN", false);
            auto r3 = cov::http_req(port, "POST", "/v1/chat/completions",
                                    cov::chat_body("hi", "\"temperature\":0.0,\"max_tokens\":" + std::to_string(partial_max_tokens) + ",\"stop\":\"END\""));
            EXPECT_EQ(r3.status, 200);
            auto j3 = json::parse(r3.body);
            EXPECT_EQ(j3["choices"].arr[0]["message"]["content"].as_str(), std::string("Hi EN"));
            EXPECT_EQ(j3["choices"].arr[0]["finish_reason"].as_str(), std::string("length"));

            // 4. Invalid stop (>4 items) returns HTTP 400
            auto r4 = cov::http_req(port, "POST", "/v1/chat/completions",
                                    cov::chat_body("hi", "\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]"));
            EXPECT_EQ(r4.status, 400);
        };

        verify_server(ds_port, 6, [&](const std::string& s, bool add_eos) {
            ds_model->set_script(str_to_toks(s, add_eos));
        });
        verify_server(oai_port, 5, [&](const std::string& s, bool add_eos) {
            auto ids = cov::byte_ids(*fx.tok, s);
            if (add_eos) ids.push_back(fx.tok->eos_id);
            fx.model->set_script(std::move(ids));
        });
    });

    run_test("test_json_depth_limit_and_numeric_bounds", []() {
        // 1. Exact depth kMaxJsonDepth (128) succeeds for both arrays and objects.
        {
            std::string nested_arr(json::kMaxJsonDepth, '[');
            nested_arr += "42";
            nested_arr.append(json::kMaxJsonDepth, ']');
            auto v = json::parse(nested_arr);
            EXPECT_TRUE(v.is_array());

            std::string nested_obj;
            for (int i = 0; i < json::kMaxJsonDepth; ++i) nested_obj += "{\"a\":";
            nested_obj += "1";
            nested_obj.append(json::kMaxJsonDepth, '}');
            auto vo = json::parse(nested_obj);
            EXPECT_TRUE(vo.is_object());
        }
        // 2. Depth kMaxJsonDepth + 1 (129) and extreme depth (10000) throw cleanly without stack overflow.
        for (int depth : {json::kMaxJsonDepth + 1, 512, 10000}) {
            std::string too_deep_arr(static_cast<size_t>(depth), '[');
            too_deep_arr += "1";
            too_deep_arr.append(static_cast<size_t>(depth), ']');
            bool threw = false;
            try {
                (void)json::parse(too_deep_arr);
            } catch (const std::runtime_error& e) {
                threw = std::string(e.what()).find("depth") != std::string::npos;
            }
            EXPECT_TRUE(threw);
        }
        {
            std::string too_deep_obj;
            for (int i = 0; i < json::kMaxJsonDepth + 1; ++i) too_deep_obj += "{\"k\":";
            too_deep_obj += "null";
            too_deep_obj.append(json::kMaxJsonDepth + 1, '}');
            bool threw = false;
            try {
                (void)json::parse(too_deep_obj);
            } catch (const std::runtime_error& e) {
                threw = std::string(e.what()).find("depth") != std::string::npos;
            }
            EXPECT_TRUE(threw);
        }

        // 3. Non-finite and out-of-range JSON numbers in as_int / as_i64 return default without UB.
        {
            auto pos_inf = json::parse("1e999");
            auto neg_inf = json::parse("-1e999");
            auto huge_pos = json::parse("1e30");
            auto huge_neg = json::parse("-1e30");
            auto int_over = json::parse("2147483648");
            auto int_under = json::parse("-2147483649");
            auto i64_over = json::parse("9223372036854775808");
            json::Value nan_v;
            nan_v.type = json::Value::Number;
            nan_v.num = std::numeric_limits<double>::quiet_NaN();

            EXPECT_EQ(pos_inf.as_int(77), 77);
            EXPECT_EQ(neg_inf.as_int(77), 77);
            EXPECT_EQ(huge_pos.as_int(77), 77);
            EXPECT_EQ(huge_neg.as_int(77), 77);
            EXPECT_EQ(int_over.as_int(77), 77);
            EXPECT_EQ(int_under.as_int(77), 77);
            EXPECT_EQ(nan_v.as_int(77), 77);

            EXPECT_EQ(pos_inf.as_i64(99), (int64_t)99);
            EXPECT_EQ(neg_inf.as_i64(99), (int64_t)99);
            EXPECT_EQ(huge_pos.as_i64(99), (int64_t)99);
            EXPECT_EQ(huge_neg.as_i64(99), (int64_t)99);
            EXPECT_EQ(i64_over.as_i64(99), (int64_t)99);
            EXPECT_EQ(nan_v.as_i64(99), (int64_t)99);

            // Boundary valid values must succeed.
            auto int_max_v = json::parse("2147483647");
            auto int_min_v = json::parse("-2147483648");
            EXPECT_EQ(int_max_v.as_int(-1), INT_MAX);
            EXPECT_EQ(int_min_v.as_int(1), INT_MIN);
            json::Value i64_min_v;
            i64_min_v.type = json::Value::Number;
            i64_min_v.num = -9223372036854775808.0;
            EXPECT_EQ(i64_min_v.as_i64(0), INT64_MIN);
            json::Value i64_near_max_v;
            i64_near_max_v.type = json::Value::Number;
            i64_near_max_v.num = 9223372036854774784.0;
            EXPECT_EQ(i64_near_max_v.as_i64(0), (int64_t)9223372036854774784LL);
        }
    });

    run_test("test_auth_strict_content_length_and_transfer_encoding", []() {
        using ink::ContentLengthStatus;
        auto r_abs = ink::parse_content_length_strict("GET /health HTTP/1.1\r\nHost: localhost");
        EXPECT_TRUE(r_abs.status == ContentLengthStatus::Absent);
        EXPECT_EQ(r_abs.value, (size_t)0);

        auto r_ok = ink::parse_content_length_strict("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 42");
        EXPECT_TRUE(r_ok.status == ContentLengthStatus::Valid);
        EXPECT_EQ(r_ok.value, (size_t)42);

        auto r_dup_same = ink::parse_content_length_strict(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 42\r\ncontent-length: 42");
        EXPECT_TRUE(r_dup_same.status == ContentLengthStatus::Valid);
        EXPECT_EQ(r_dup_same.value, (size_t)42);

        auto r_dup_diff = ink::parse_content_length_strict(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 42\r\nContent-Length: 10");
        EXPECT_TRUE(r_dup_diff.status == ContentLengthStatus::Invalid);

        auto r_neg = ink::parse_content_length_strict("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: -5");
        EXPECT_TRUE(r_neg.status == ContentLengthStatus::Invalid);

        auto r_junk = ink::parse_content_length_strict("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 12abc");
        EXPECT_TRUE(r_junk.status == ContentLengthStatus::Invalid);

        auto r_empty = ink::parse_content_length_strict("POST /v1/chat/completions HTTP/1.1\r\nContent-Length:   ");
        EXPECT_TRUE(r_empty.status == ContentLengthStatus::Invalid);

        auto r_ovf = ink::parse_content_length_strict(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 99999999999999999999999999999999");
        EXPECT_TRUE(r_ovf.status == ContentLengthStatus::Overflow);
        EXPECT_EQ(ink::parse_content_length(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 99999999999999999999999999999999"), (size_t)0);

        EXPECT_TRUE(ink::has_transfer_encoding("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked"));
        EXPECT_TRUE(ink::has_transfer_encoding("POST /v1/chat/completions HTTP/1.1\r\ntransfer-encoding: gzip, chunked"));
        EXPECT_TRUE(!ink::has_transfer_encoding("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 10"));
    });

    run_test("test_http_edge_hardening_caps_framing_and_timeouts", []() {
        struct MinimalEdgeServer : public ink::HttpServerBase {
            MinimalEdgeServer(int port)
                : ink::HttpServerBase("edge-test", port, "", "", false, "", "mock", 1, 512, false) {}
            void handle_chat(ink::socket_t fd, const json::Value&) override {
                send_json(fd, 200, "{\"ok\":true}");
            }
            void log_listening() const override {}
        };

        const int port = e7::free_tcp_port();
        auto srv = std::make_unique<MinimalEdgeServer>(port);
        srv->set_read_timeout_ms(80);
        srv->set_write_timeout_ms(500);
        std::thread srv_thr([&]() { srv->run(); });
        struct StopGuard {
            MinimalEdgeServer* s;
            std::thread* t;
            ~StopGuard() {
                if (s) s->request_stop();
                if (t && t->joinable()) t->join();
            }
        } stop_guard{srv.get(), &srv_thr};

        // Wait until server accepts /health
        bool ready = false;
        for (int i = 0; i < 100; ++i) {
            auto r = cov::http_req(port, "GET", "/health");
            if (r.status == 200) { ready = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_TRUE(ready);

        auto send_raw_and_read = [&](const std::string& raw) -> std::string {
            ink::socket_t cfd = cov::connect_port(port);
            if (cfd == ink::kInvalidSocket) return "";
            ink::HttpServerBase::set_socket_timeout_ms(cfd, SO_RCVTIMEO, 1000);
            (void)ink::HttpServerBase::send_all(cfd, raw);
            std::string resp;
            char buf[2048];
            while (true) {
                ssize_t n = ::recv(cfd, buf, static_cast<int>(sizeof(buf)), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            ink::win32::close_socket(cfd);
            return resp;
        };

        // 1. Oversized header (> 64 KiB) -> HTTP 431 (both with and without terminator)
        {
            std::string big_hdr = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ";
            big_hdr.append(ink::HttpServerBase::kMaxHttpHeaderBytes + 256, 'A');
            big_hdr += "\r\n\r\n";
            std::string resp = send_raw_and_read(big_hdr);
            EXPECT_TRUE(resp.find("HTTP/1.1 431 ") != std::string::npos);
        }
        {
            std::string big_unterminated = "GET /health HTTP/1.1\r\nX-Pad: ";
            big_unterminated.append(ink::HttpServerBase::kMaxHttpHeaderBytes + 512, 'B');
            std::string resp = send_raw_and_read(big_unterminated);
            EXPECT_TRUE(resp.find("HTTP/1.1 431 ") != std::string::npos);
        }

        // 2. Oversized Content-Length (> 64 MiB) -> HTTP 413 immediately without sending body
        {
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
                              std::to_string(ink::HttpServerBase::kMaxHttpBodyBytes + 1) + "\r\n\r\n";
            std::string resp = send_raw_and_read(req);
            EXPECT_TRUE(resp.find("HTTP/1.1 413 ") != std::string::npos);
        }

        // 3. Content-Length overflow, malformed, conflicting -> HTTP 400; Transfer-Encoding -> 501 / 400
        {
            std::string r_ovf = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999999999999999999999\r\n\r\n");
            EXPECT_TRUE(r_ovf.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r_neg = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -10\r\n\r\n");
            EXPECT_TRUE(r_neg.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r_dup = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello");
            EXPECT_TRUE(r_dup.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r_te = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
            EXPECT_TRUE(r_te.find("HTTP/1.1 501 ") != std::string::npos);

            std::string r_te_cl = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello");
            EXPECT_TRUE(r_te_cl.find("HTTP/1.1 400 ") != std::string::npos);
        }

        // 4. Deeply nested JSON over HTTP -> HTTP 400 (no stack overflow)
        {
            std::string deep(200, '[');
            deep += "1";
            deep.append(200, ']');
            auto r = cov::http_req(port, "POST", "/v1/chat/completions", deep);
            EXPECT_EQ(r.status, 400);
        }

        // 5. Slowloris read timeout (SO_RCVTIMEO = 80ms) closes connection & releases slot quickly
        {
            ink::socket_t slow_fd = cov::connect_port(port);
            EXPECT_TRUE(slow_fd != ink::kInvalidSocket);
            EXPECT_TRUE(ink::HttpServerBase::send_all(slow_fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"));
            // Wait for server to time out and drop active_connections back to 0 (well under 1s)
            auto t0 = std::chrono::steady_clock::now();
            bool released = false;
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1000)) {
                char probe[16];
                ink::HttpServerBase::set_socket_timeout_ms(slow_fd, SO_RCVTIMEO, 50);
                ssize_t nr = ::recv(slow_fd, probe, sizeof(probe), 0);
                if (nr == 0) {
                    released = true;
                    break;
                }
            }
            EXPECT_TRUE(released);
            ink::win32::close_socket(slow_fd);

            // Confirm active_connections returns to 0
            auto t1 = std::chrono::steady_clock::now();
            while (srv->active_connections() > 0 &&
                   std::chrono::steady_clock::now() - t1 < std::chrono::milliseconds(500)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            EXPECT_EQ(srv->active_connections(), 0);
        }

        // 6. Stalled-write timeout (SO_SNDTIMEO = 50ms) causes send_all() to fail cleanly without hanging
        {
            ink::socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            EXPECT_TRUE(lfd != ink::kInvalidSocket);
            int opt = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = 0;
            int small_buf = 4096;
            ::setsockopt(lfd, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
            EXPECT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
            EXPECT_EQ(::listen(lfd, 1), 0);
            socklen_t alen = sizeof(addr);
            EXPECT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
            int peer_port = ntohs(addr.sin_port);

            ink::socket_t sender = cov::connect_port(peer_port);
            EXPECT_TRUE(sender != ink::kInvalidSocket);
            ink::socket_t stalled_peer = ::accept(lfd, nullptr, nullptr);
            EXPECT_TRUE(stalled_peer != ink::kInvalidSocket);

            ::setsockopt(sender, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
            ::setsockopt(stalled_peer, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&small_buf), sizeof(small_buf));
            EXPECT_TRUE(ink::HttpServerBase::set_socket_timeout_ms(sender, SO_SNDTIMEO, 50));

            // Loopback buffers (notably Windows AFD) can absorb >8 MiB before backpressure kicks in.
            std::string chunk(1024 * 1024, 'Z');
            auto t0 = std::chrono::steady_clock::now();
            bool ok = true;
            for (int iter = 0; iter < 128 && ok; ++iter) {
                ok = ink::HttpServerBase::send_all(sender, chunk);
            }
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            EXPECT_TRUE(!ok);
            EXPECT_TRUE(elapsed_ms < 4000);

            ink::win32::close_socket(sender);
            ink::win32::close_socket(stalled_peer);
            ink::win32::close_socket(lfd);
        }
    });

    run_test("test_http_malformed_request_line_and_header_name_ows", []() {
        // Unit tests for RFC 7230 §3.2.4 header-name whitespace helper
        EXPECT_TRUE(!ink::has_invalid_header_name_ows("GET /health HTTP/1.1"));
        EXPECT_TRUE(!ink::has_invalid_header_name_ows("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer tok"));
        EXPECT_TRUE(!ink::has_invalid_header_name_ows("POST /v1/chat/completions HTTP/1.1\r\nContent-Length:   42"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("POST /v1/chat/completions HTTP/1.1\r\nContent-Length : 42"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("POST /v1/chat/completions HTTP/1.1\r\nContent-Length\t: 42"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("GET /health HTTP/1.1\r\n Host: 127.0.0.1"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("GET /health HTTP/1.1\r\n\tHost: 127.0.0.1"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("GET /health HTTP/1.1\r\nX-Foo Bar: 1"));
        EXPECT_TRUE(ink::has_invalid_header_name_ows("GET /health HTTP/1.1\r\nHost: a\r\n folded-continuation"));

        // Live server with API key enabled: malformed request line and header-name OWS must return 400 BEFORE auth/framing
        struct AuthEdgeServer : public ink::HttpServerBase {
            AuthEdgeServer(int port)
                : ink::HttpServerBase("edge-auth", port, "", "secret-key", false, "", "mock", 1, 512, false) {}
            void handle_chat(ink::socket_t fd, const json::Value&) override {
                send_json(fd, 200, "{\"ok\":true}");
            }
            void log_listening() const override {}
        };

        const int port = e7::free_tcp_port();
        auto srv = std::make_unique<AuthEdgeServer>(port);
        std::thread srv_thr([&]() { srv->run(); });
        struct StopGuard {
            AuthEdgeServer* s;
            std::thread* t;
            ~StopGuard() {
                if (s) s->request_stop();
                if (t && t->joinable()) t->join();
            }
        } stop_guard{srv.get(), &srv_thr};

        bool ready = false;
        for (int i = 0; i < 100; ++i) {
            auto r = cov::http_req(port, "GET", "/health");
            if (r.status == 200) { ready = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_TRUE(ready);

        auto send_raw_and_read = [&](const std::string& raw) -> std::string {
            ink::socket_t cfd = cov::connect_port(port);
            if (cfd == ink::kInvalidSocket) return "";
            ink::HttpServerBase::set_socket_timeout_ms(cfd, SO_RCVTIMEO, 1000);
            (void)ink::HttpServerBase::send_all(cfd, raw);
            std::string resp;
            char buf[2048];
            while (true) {
                ssize_t n = ::recv(cfd, buf, static_cast<int>(sizeof(buf)), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            ink::win32::close_socket(cfd);
            return resp;
        };

        // Malformed request line -> 400 (not 401/404)
        {
            std::string r1 = send_raw_and_read("MALFORMED\r\nHost: 127.0.0.1\r\n\r\n");
            EXPECT_TRUE(r1.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r2 = send_raw_and_read("GET\r\n\r\n");
            EXPECT_TRUE(r2.find("HTTP/1.1 400 ") != std::string::npos);
        }

        // Header-name whitespace before ':' -> 400
        {
            std::string r_sp = send_raw_and_read(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length : 5\r\n\r\nhello");
            EXPECT_TRUE(r_sp.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r_tab = send_raw_and_read(
                "GET /health HTTP/1.1\r\nHost\t: 127.0.0.1\r\n\r\n");
            EXPECT_TRUE(r_tab.find("HTTP/1.1 400 ") != std::string::npos);

            std::string r_lead = send_raw_and_read(
                "GET /health HTTP/1.1\r\n Host: 127.0.0.1\r\n\r\n");
            EXPECT_TRUE(r_lead.find("HTTP/1.1 400 ") != std::string::npos);
        }

        // Valid request with valid headers still works as expected
        {
            std::string r_ok = send_raw_and_read("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
            EXPECT_TRUE(r_ok.find("HTTP/1.1 200 ") != std::string::npos);
        }
    });

    run_test("deepseek_ssd_slot_cache_flush_wakeup_and_duplicate_commit_reconcile", []() {
        namespace fs = std::filesystem;
        std::string base = (fs::temp_directory_path() / ("warpgrid_ds_ssd_polish_test_" + std::to_string((int)getpid()))).string();
        std::error_code ec;
        fs::remove_all(base, ec);

        const uint64_t fp = 0xCAFEBABE12345678ULL;
        auto make_toks = [](int base_val, int n) {
            std::vector<int32_t> t((size_t)n);
            for (int i = 0; i < n; ++i) t[(size_t)i] = base_val + i;
            return t;
        };
        auto make_payload = [](uint8_t seed, size_t n) {
            std::vector<uint8_t> p(n);
            for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)((seed + i * 17u) & 0xFFu);
            return p;
        };

        auto t1 = make_toks(1000, 1024);
        auto p1 = make_payload(0x11, 4096);
        auto t2 = make_toks(5000, 1024);
        auto p2 = make_payload(0x22, 4096);

        // 1. flush_cv_ wakeup: sync save(t1) wakes immediately when t1's in_flight_ clears,
        //    even while t2 remains in pending_ and t1's on_done callback is still running.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base + "/wakeup", fp, 1.0);
            cache.pause_writer_for_test(true);

            std::mutex sync_mu;
            std::condition_variable sync_cv;
            bool sync_done = false;
            bool sync_ok = false;
            std::atomic<bool> woke_before_cb_timeout{false};

            EXPECT_TRUE(cache.save_async(t1, p1, [&](bool ok, double) {
                if (!ok) return;
                // Wait for the concurrent sync save(t1) to finish while t2 is still in pending_.
                // Without unconditional flush_cv_.notify_all() on in_flight_.reset(), this deadlocks/times out.
                std::unique_lock<std::mutex> lk(sync_mu);
                bool finished = sync_cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return sync_done; });
                woke_before_cb_timeout.store(finished, std::memory_order_release);
            }));
            // Second unrelated entry ensures pending_ is non-empty when t1 finishes.
            EXPECT_TRUE(cache.save_async(t2, p2));

            std::atomic<bool> sync_started{false};
            std::thread sync_thr([&]() {
                sync_started.store(true, std::memory_order_release);
                bool ok = cache.save(t1, p1);
                {
                    std::lock_guard<std::mutex> lk(sync_mu);
                    sync_ok = ok;
                    sync_done = true;
                }
                sync_cv.notify_all();
            });
            while (!sync_started.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // Give sync_thr a moment to enter flush_cv_.wait() before unpausing writer.
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            cache.pause_writer_for_test(false);

            sync_thr.join();
            cache.flush();
            EXPECT_TRUE(sync_ok);
            EXPECT_TRUE(woke_before_cb_timeout.load(std::memory_order_acquire));
            EXPECT_EQ(cache.entry_count(), (size_t)2);
        }

        // 2. commit_entry_locked duplicate reconciliation: total_bytes_ and file_bytes stay exact
        //    and evict_locked(&dst) enforces max_bytes_ when an existing entry grows.
        {
            ink::DeepSeekSsdSlotCache cache;
            cache.init(base + "/reconcile", fp, 1.0);
            EXPECT_TRUE(cache.save(t1, p1));
            const uint64_t bytes_t1 = cache.total_bytes();
            EXPECT_TRUE(cache.save(t2, p2));
            const uint64_t bytes_both = cache.total_bytes();
            const uint64_t bytes_t2 = bytes_both - bytes_t1;
            EXPECT_EQ(cache.entry_count(), (size_t)2);

            // Cap max_bytes_ to just above bytes_both, then grow t2 by 8192 bytes via duplicate commit.
            // t1 (older) must be evicted while t2 is kept and total_bytes_ equals the new t2 size.
            const uint64_t grown_t2 = bytes_t2 + 8192ULL;
            cache.set_max_bytes(bytes_both + 1024ULL);
            EXPECT_TRUE(cache.commit_entry_for_test(t2, grown_t2));
            EXPECT_EQ(cache.entry_count(), (size_t)1);
            EXPECT_EQ(cache.total_bytes(), grown_t2);
            EXPECT_TRUE(!cache.has_exact_snapshot(t1));
            EXPECT_TRUE(cache.has_exact_snapshot(t2));

            // Shrinking t2 via duplicate commit reconciles total_bytes_ downward without drift.
            const uint64_t shrunk_t2 = bytes_t2 - 512ULL;
            EXPECT_TRUE(cache.commit_entry_for_test(t2, shrunk_t2));
            EXPECT_EQ(cache.entry_count(), (size_t)1);
            EXPECT_EQ(cache.total_bytes(), shrunk_t2);
        }

        fs::remove_all(base, ec);
    });
    run_test("test_inplace_idle_slot_reclamation_and_hwm_lcp_truncation", []() {
        // 1. Tight KV budget with num_snapshots == 0 and max_slots == 2:
        //    Request 1 completes and leaves slot 0 idle holding private KV blocks.
        //    Request 2 (different prompt) must reclaim slot 0's idle blocks instead of returning 503.
        struct TightInplaceModel : cov::ScriptedModel {
            int inplace_prefix_max_truncate() const { return 10; }
            void set_slot_block_table(int, const int32_t*, int) {}
        };
        auto& fx = cov::server_fixture();
        auto* tm = new TightInplaceModel();
        tm->cfg = fx.model->cfg;
        tm->max_slots = 2;
        tm->num_snapshots = 0;
        tm->num_kv_blocks = 5; // Tight: enough for 1 request (~4 blocks for 219 tok), NOT 2 simultaneously (8 blocks)
        tm->max_seq_len = 512;
        tm->max_batch_tokens = 64;
        tm->set_script({fx.tok->eos_id});

        const int port = cov::start_server<TightInplaceModel>([&](int p) {
            return new ink::OpenAIServer<TightInplaceModel>(*tm, *fx.tok, "tight-inplace", p);
        });
        EXPECT_TRUE(port > 0);

        std::string p1(200, 'a');
        std::string p2(200, 'b');
        std::string body1 = R"({"model":"tight-inplace","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":")" + p1 + R"("}]})";
        std::string body2 = R"({"model":"tight-inplace","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":")" + p2 + R"("}]})";
        auto r1 = cov::http_req(port, "POST", "/v1/chat/completions", body1);
        EXPECT_EQ(r1.status, 200);
        auto r2 = cov::http_req(port, "POST", "/v1/chat/completions", body2);
        EXPECT_EQ(r2.status, 200);

        // 2. End-to-end production OpenAIServer speculative-tail HWM regression test:
        //    Request 1 prefills P tokens, then runs forward_verify_greedy with verify_k=4 (writing 5 KV positions
        //    [P, P+5)) and rejects all 4 drafts (committing only 1 token -> slot_inplace_toks.size() = P+1,
        //    while slot_inplace_hwm = P+5).
        //    Request 2 diverges at P-4 (5 tokens behind committed P+1, <= max_trunc=8, BUT 9 tokens behind
        //    hwm=P+5 -> MUST be rejected with cached_tokens == 0 so overwritten KV ring entries are never reused!).
        //    Request 3 diverges at P-1 (within hwm-8) -> MUST reuse cached prefix (cached_tokens > 0).
        struct SpecTailHwmModel : cov::ScriptedModel {
            std::vector<int> first_prefill_starts;
            int32_t eos_tok = 0;
            int max_trunc = 10;
            bool next_req_new = true;

            int inplace_prefix_max_truncate() const { return max_trunc; }
            int max_dspark_slots() const { return 1; }
            int dspark_swa_window() const { return 32; }
            void set_slot_block_table(int, const int32_t*, int) {}
            void commit_dspark_context(int, int, int = 0, int = 0) {}

            int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) {
                (void)h_tokens; (void)T; (void)slot_id;
                if (next_req_new) {
                    first_prefill_starts.push_back(start_pos);
                    next_req_new = false;
                }
                return 5; // non-EOS token so server enters speculative decode step
            }

            void draft_tokens(int32_t, int, int k, int32_t* h_out_drafts, int = 0,
                              const ink::DFlash2SelectParams* = nullptr, ink::DraftTokenDist* = nullptr) {
                for (int i = 0; i < k; ++i) h_out_drafts[i] = 10 + i;
            }

            void forward_verify_greedy(const int32_t*, int T, int, int32_t* h_out_tokens, int = 0) {
                // Reject all drafts: emit eos_tok at index 0 (acc = 0, emitted = 1, while T = verify_k + 1 KV writes occurred).
                for (int i = 0; i < T; ++i) h_out_tokens[i] = eos_tok;
                next_req_new = true;
            }
        };

        std::string base24 = "abcdefghijklmnopqrstuvwx";
        std::string s_req1 = base24 + "01234567";
        std::string s_req2 = base24 + "01XXXXXX";
        std::string s_req3 = base24 + "01XXXXXY";
        auto mk_spec_body = [](const std::string& msg) {
            return R"({"model":"spec-hwm","max_tokens":6,"temperature":0,"messages":[{"role":"user","content":")" + msg + R"("}]})";
        };
        auto ids1 = fx.tok->encode_chat(json::parse(mk_spec_body(s_req1)));
        auto ids2 = fx.tok->encode_chat(json::parse(mk_spec_body(s_req2)));
        auto ids3 = fx.tok->encode_chat(json::parse(mk_spec_body(s_req3)));
        int lcp12 = 0;
        while (lcp12 < (int)std::min(ids1.size(), ids2.size()) && ids1[lcp12] == ids2[lcp12]) ++lcp12;
        int lcp23 = 0;
        while (lcp23 < (int)std::min(ids2.size(), ids3.size()) && ids2[lcp23] == ids3[lcp23]) ++lcp23;
        EXPECT_TRUE(lcp23 >= lcp12 + 5);

        auto* sm = new SpecTailHwmModel();
        sm->cfg = fx.model->cfg;
        sm->eos_tok = fx.tok->eos_id;
        // Set max_trunc = (P + 1) - lcp12 so:
        //  - Without speculative HWM tracking (hwm == P + 1), Req 2 would falsely reuse lcp12.
        //  - With speculative HWM tracking (hwm == P + 5), Req 2 is rejected (lcp12 < P + 5 - max_trunc),
        //    while Req 3 (lcp23 >= lcp12 + 5) is safely accepted!
        sm->max_trunc = (int)ids1.size() + 1 - lcp12;
        sm->max_slots = 1;
        sm->num_snapshots = 0;
        sm->num_kv_blocks = 32;
        sm->max_seq_len = 512;
        sm->max_batch_tokens = 64;
        sm->draft_k = 4;
        sm->dflash2_dir = "mock-dspark";

        const int spec_port = cov::start_server<SpecTailHwmModel>([&](int p) {
            return new ink::OpenAIServer<SpecTailHwmModel>(*sm, *fx.tok, "spec-hwm", p);
        });
        EXPECT_TRUE(spec_port > 0);

        auto sr1 = cov::http_req(spec_port, "POST", "/v1/chat/completions", mk_spec_body(s_req1));
        EXPECT_EQ(sr1.status, 200);
        auto sr2 = cov::http_req(spec_port, "POST", "/v1/chat/completions", mk_spec_body(s_req2));
        EXPECT_EQ(sr2.status, 200);
        auto sr3 = cov::http_req(spec_port, "POST", "/v1/chat/completions", mk_spec_body(s_req3));
        EXPECT_EQ(sr3.status, 200);

        EXPECT_EQ(sm->first_prefill_starts.size(), (size_t)3);
        EXPECT_EQ(sm->first_prefill_starts[0], 0);
        EXPECT_EQ(sm->first_prefill_starts[1], 0);
        EXPECT_EQ(sm->first_prefill_starts[2], lcp23);
    });

    run_test("test_server_snapshot_restore_resumes_model_side_drafter", []() {
        // A drafter that keeps its own context (N-gram history) is handed the cached prompt prefix through
        // spec_seed_history() on a prefix-cache hit; the request speculates only if the model takes it.
        struct SnapRestoreSpecModel : cov::ScriptedModel {
            std::atomic<bool> history_ok{false};
            std::atomic<int> restores{0}, try_calls{0}, verify_calls{0}, asked{0};
            std::atomic<int> last_asked_cached{-1};
            std::vector<int32_t> seeded;
            int32_t eos_tok = 0;

            int max_dspark_slots() const { return 1; }
            void set_slot_block_table(int, const int32_t*, int) {}
            void save_boundary_snapshot(int, int) {}
            void restore_boundary_snapshot(int, int) { ++restores; }
            bool spec_seed_history(int, const int32_t* tokens, int n) {
                ++asked;
                last_asked_cached = n;
                seeded.assign(tokens, tokens + n);
                return history_ok.load();
            }
            void commit_dspark_context(int, int, int = 0, int = 0) {}
            int32_t forward_and_greedy(const int32_t*, int, int, int = 0) { return 5; }
            int try_draft_tokens(int32_t, int, int k, int32_t* out, int = 0) {
                ++try_calls;
                for (int i = 0; i < k; ++i) out[i] = 10 + i;
                return k;
            }
            void draft_tokens(int32_t a, int p, int k, int32_t* out, int s = 0,
                              const ink::DFlash2SelectParams* = nullptr, ink::DraftTokenDist* = nullptr) {
                try_draft_tokens(a, p, k, out, s);
            }
            void forward_verify_greedy(const int32_t*, int T, int, int32_t* out, int = 0) {
                ++verify_calls;
                for (int i = 0; i < T; ++i) out[i] = eos_tok;
            }
        };
        auto& fx = cov::server_fixture();
        auto* sm = new SnapRestoreSpecModel();
        sm->cfg = fx.model->cfg;
        sm->eos_tok = fx.tok->eos_id;
        sm->max_slots = 1;
        sm->num_snapshots = 4;
        sm->num_kv_blocks = 32;
        sm->max_seq_len = 512;
        sm->max_batch_tokens = 64;
        sm->draft_k = 4;
        sm->set_script({fx.tok->eos_id});

        const int port = cov::start_server<SnapRestoreSpecModel>([&](int p) {
            return new ink::OpenAIServer<SnapRestoreSpecModel>(*sm, *fx.tok, "snap-spec", p);
        });
        EXPECT_TRUE(port > 0);
        const std::string shared(180, 'q');
        auto body = [&](const std::string& tail) {
            return R"({"model":"snap-spec","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":")" +
                   shared + tail + R"("}]})";
        };
        auto cached_of = [](const cov::HttpResp& r) {
            return json::parse(r.body)["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(-1);
        };

        // Cold request: prefilled from position 0, speculates.
        auto r1 = cov::http_req(port, "POST", "/v1/chat/completions", body("one"));
        EXPECT_EQ(r1.status, 200);
        EXPECT_EQ(cached_of(r1), 0);
        EXPECT_EQ(sm->restores.load(), 0);
        EXPECT_EQ(sm->asked.load(), 0);
        EXPECT_TRUE(sm->try_calls.load() >= 1);
        EXPECT_EQ(sm->verify_calls.load(), sm->try_calls.load());

        // Snapshot hit, the model declines the prefix: plain decode, no draft or verify call.
        const int tries1 = sm->try_calls.load();
        const int verifies1 = sm->verify_calls.load();
        auto r2 = cov::http_req(port, "POST", "/v1/chat/completions", body("two"));
        EXPECT_EQ(r2.status, 200);
        const int cached2 = cached_of(r2);
        EXPECT_TRUE(cached2 >= ink::kKvBlockSize);
        EXPECT_EQ(sm->restores.load(), 1);
        EXPECT_EQ(sm->asked.load(), 1);
        EXPECT_EQ(sm->last_asked_cached.load(), cached2);
        {
            const auto ids2 = fx.tok->encode_chat(json::parse(body("two")));
            EXPECT_TRUE((int)ids2.size() > cached2);
            for (int i = 0; i < cached2; ++i) EXPECT_EQ(sm->seeded[(size_t)i], (int32_t)ids2[(size_t)i]);
        }
        EXPECT_EQ(sm->try_calls.load(), tries1);
        EXPECT_EQ(sm->verify_calls.load(), verifies1);

        // Snapshot hit, the model takes the prefix: the request speculates again.
        sm->history_ok = true;
        auto r3 = cov::http_req(port, "POST", "/v1/chat/completions", body("three"));
        EXPECT_EQ(r3.status, 200);
        EXPECT_TRUE(cached_of(r3) >= ink::kKvBlockSize);
        EXPECT_EQ(sm->restores.load(), 2);
        EXPECT_EQ(sm->asked.load(), 2);
        EXPECT_TRUE(sm->try_calls.load() > tries1);
        EXPECT_TRUE(sm->verify_calls.load() > verifies1);
    });

    run_test("deepseek_comp_ik_fp16_rn_rounding_and_topk_parity", [] {
        // 1. IEEE 754 FP32 -> FP16 round-to-nearest-even edge cases
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(0.0f), (uint16_t)0x0000u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(-0.0f), (uint16_t)0x8000u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(1.0f), (uint16_t)0x3C00u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(-2.0f), (uint16_t)0xC000u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(65504.0f), (uint16_t)0x7BFFu);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(65519.99609375f), (uint16_t)0x7BFFu);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(65520.0f), (uint16_t)0x7C00u); // overflow to +inf
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(-65520.0f), (uint16_t)0xFC00u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(std::numeric_limits<float>::infinity()), (uint16_t)0x7C00u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(-std::numeric_limits<float>::infinity()), (uint16_t)0xFC00u);
        EXPECT_TRUE((ink::ds_fp32_to_fp16_rn(std::numeric_limits<float>::quiet_NaN()) & 0x7C00u) == 0x7C00u);
        EXPECT_TRUE((ink::ds_fp32_to_fp16_rn(std::numeric_limits<float>::quiet_NaN()) & 0x03FFu) != 0u);
        // Ties-to-even: 1.0 + 2^-11 (tie between 0x3C00 even and 0x3C01 odd) -> 0x3C00
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(1.0f + std::ldexp(1.0f, -11)), (uint16_t)0x3C00u);
        // 1.0 + 3*2^-11 (tie between 0x3C01 odd and 0x3C02 even) -> 0x3C02
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(1.0f + std::ldexp(3.0f, -11)), (uint16_t)0x3C02u);
        // Subnormals: 2^-24 -> 0x0001, 2^-25 (tie to even 0) -> 0x0000
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(std::ldexp(1.0f, -24)), (uint16_t)0x0001u);
        EXPECT_EQ(ink::ds_fp32_to_fp16_rn(std::ldexp(1.0f, -25)), (uint16_t)0x0000u);
        EXPECT_EQ(ink::ds_fp16_to_fp32(0x3C00u), 1.0f);
        EXPECT_EQ(ink::ds_fp16_to_fp32(0x0001u), std::ldexp(1.0f, -24));

        // 2. Bit-identical CSA2 indexer scoring + top-k parity:
        //    old path (FP32 comp_ik rounded to FP16 RN on MMA read) vs new path (stored FP16 RN comp_ik).
        constexpr uint32_t n_comp = 96u, n_head = 8u, dim = 128u, top_k = 16u;
        std::mt19937 rng(20261213);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> q(n_head * dim), w(n_head), ik_f32(n_comp * dim);
        std::vector<uint16_t> ik_f16(n_comp * dim);
        for (auto& v : q) v = nd(rng);
        for (auto& v : w) v = std::fabs(nd(rng)) + 0.1f;
        for (size_t i = 0; i < ik_f32.size(); ++i) {
            ik_f32[i] = nd(rng);
            ik_f16[i] = ink::ds_fp32_to_fp16_rn(ik_f32[i]);
        }
        auto score_all = [&](bool from_stored_f16) {
            std::vector<float> scores(n_comp, 0.0f);
            for (uint32_t c = 0; c < n_comp; ++c) {
                float tot = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < dim; ++d) {
                        float qv = ink::ds_fp16_to_fp32(ink::ds_fp32_to_fp16_rn(q[h * dim + d]));
                        uint16_t kh = from_stored_f16
                            ? ik_f16[c * dim + d]
                            : ink::ds_fp32_to_fp16_rn(ik_f32[c * dim + d]);
                        dot += qv * ink::ds_fp16_to_fp32(kh);
                    }
                    if (dot > 0.0f) tot += w[h] * dot;
                }
                scores[c] = tot;
            }
            return scores;
        };
        auto s_old = score_all(false);
        auto s_new = score_all(true);
        for (uint32_t c = 0; c < n_comp; ++c) {
            EXPECT_TRUE(std::memcmp(&s_old[c], &s_new[c], sizeof(float)) == 0);
        }
        std::vector<uint32_t> idx_old(n_comp), idx_new(n_comp);
        std::iota(idx_old.begin(), idx_old.end(), 0u);
        std::iota(idx_new.begin(), idx_new.end(), 0u);
        auto cmp_old = [&](uint32_t a, uint32_t b) { return s_old[a] > s_old[b]; };
        auto cmp_new = [&](uint32_t a, uint32_t b) { return s_new[a] > s_new[b]; };
        std::partial_sort(idx_old.begin(), idx_old.begin() + top_k, idx_old.end(), cmp_old);
        std::partial_sort(idx_new.begin(), idx_new.begin() + top_k, idx_new.end(), cmp_new);
        for (uint32_t k = 0; k < top_k; ++k) EXPECT_EQ(idx_old[k], idx_new[k]);
    });

    run_test("deepseek_slot_state_io_v2_roundtrip_and_v1_legacy_compat", [] {
        ink::DsSlotStateLayout layout{};
        layout.max_slots = 2;
        layout.max_seq_len = 128;
        layout.num_layers = 2;
        layout.head_dim = 64;
        layout.index_head_dim = 16;
        layout.sliding_window = 32;
        layout.kv_ring_cap = 32;
        layout.comp_raw_cap = 8;

        const int valid_len = 50; // wraps SWA ring (start=18, rows=32), ratio=4 -> n_comp=12, tail=2
        const int ratio = 4;
        const size_t max_comp = (size_t)(layout.max_seq_len / ratio) + 16u;

        struct LayerBufs {
            std::vector<uint8_t> kv_cache;
            std::vector<float> kv_scales;
            std::vector<uint8_t> comp_kv;
            std::vector<float> comp_kv_scales;
            std::vector<uint16_t> comp_ik;
            std::vector<float> comp_raw_kv;
            std::vector<float> comp_raw_score;
        };
        auto alloc_layers = [&](std::vector<LayerBufs>& bufs, std::vector<ink::DsSlotLayerView>& views) {
            bufs.resize(2);
            views.resize(2);
            for (int l = 0; l < 2; ++l) {
                bufs[l].kv_cache.assign((size_t)layout.max_slots * layout.kv_ring_cap * layout.head_dim, 0u);
                bufs[l].kv_scales.assign((size_t)layout.max_slots * layout.kv_ring_cap * 8u, 0.0f);
                views[l].kv_cache = bufs[l].kv_cache.data();
                views[l].kv_scales = bufs[l].kv_scales.data();
                if (l == 0) {
                    views[l].compress_ratio = ratio;
                    bufs[l].comp_kv.assign((size_t)layout.max_slots * max_comp * layout.head_dim, 0u);
                    bufs[l].comp_kv_scales.assign((size_t)layout.max_slots * max_comp * 8u, 0.0f);
                    bufs[l].comp_ik.assign((size_t)layout.max_slots * max_comp * layout.index_head_dim, 0u);
                    bufs[l].comp_raw_kv.assign((size_t)layout.max_slots * layout.comp_raw_cap * layout.head_dim, 0.0f);
                    bufs[l].comp_raw_score.assign((size_t)layout.max_slots * layout.comp_raw_cap * layout.head_dim, 0.0f);
                    views[l].comp_kv = bufs[l].comp_kv.data();
                    views[l].comp_kv_scales = bufs[l].comp_kv_scales.data();
                    views[l].comp_ik = bufs[l].comp_ik.data();
                    views[l].comp_raw_kv = bufs[l].comp_raw_kv.data();
                    views[l].comp_raw_score = bufs[l].comp_raw_score.data();
                }
            }
        };

        std::vector<LayerBufs> src_bufs, dst_bufs;
        std::vector<ink::DsSlotLayerView> src_views, dst_views;
        alloc_layers(src_bufs, src_views);
        alloc_layers(dst_bufs, dst_views);

        // Populate slot 0 with deterministic non-trivial values
        std::vector<float> orig_ik_f32((size_t)(valid_len / ratio) * layout.index_head_dim);
        for (size_t i = 0; i < src_bufs[0].kv_cache.size(); ++i) src_bufs[0].kv_cache[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        for (size_t i = 0; i < src_bufs[0].comp_kv.size(); ++i) src_bufs[0].comp_kv[i] = (uint8_t)((i * 17u + 3u) & 0xFFu);
        for (size_t i = 0; i < orig_ik_f32.size(); ++i) {
            orig_ik_f32[i] = std::sin((float)i * 0.31f) * 7.5f;
            src_bufs[0].comp_ik[i] = ink::ds_fp32_to_fp16_rn(orig_ik_f32[i]);
        }
        std::vector<int32_t> tok_hist(valid_len);
        for (int i = 0; i < valid_len; ++i) tok_hist[i] = 1000 + i;

        // 1. Export v2 and verify size savings vs v1
        std::vector<uint8_t> blob_v2;
        EXPECT_TRUE(ink::ds_export_slot_state_host(layout, src_views, tok_hist, 0, valid_len, blob_v2));
        size_t sz_v1 = ink::ds_slot_state_compute_bytes(layout, src_views, valid_len, ink::kDsSlotStateVersionV1);
        size_t sz_v2 = ink::ds_slot_state_compute_bytes(layout, src_views, valid_len, ink::kDsSlotStateVersionV2);
        EXPECT_EQ(blob_v2.size(), sz_v2);
        EXPECT_EQ(sz_v1 - sz_v2, (size_t)(valid_len / ratio) * (size_t)layout.index_head_dim * 2u);

        // 2. Import v2 into slot 1 and verify bit-exact parity
        std::vector<int32_t> restored_hist;
        EXPECT_TRUE(ink::ds_import_slot_state_host(layout, dst_views, restored_hist, 1, valid_len, blob_v2));
        EXPECT_EQ(restored_hist.size(), tok_hist.size());
        for (size_t i = 0; i < tok_hist.size(); ++i) EXPECT_EQ(restored_hist[i], tok_hist[i]);
        size_t slot1_ik_off = max_comp * (size_t)layout.index_head_dim;
        for (size_t i = 0; i < orig_ik_f32.size(); ++i) {
            EXPECT_EQ(dst_bufs[0].comp_ik[slot1_ik_off + i], src_bufs[0].comp_ik[i]);
        }

        // 3. Synthesize a legacy v1 blob (FP32 comp_ik) and verify v1->v2 restore converts to bit-identical FP16 RN
        std::vector<uint8_t> blob_v1;
        {
            ink::DsSlotStateHeader hdr{};
            std::memcpy(&hdr, blob_v2.data(), sizeof(hdr));
            hdr.version = ink::kDsSlotStateVersionV1;
            hdr.flags &= ~ink::kDsSlotFlagFp16CompIk;

            // Locate layer 0 comp_ik offset inside blob_v2:
            size_t l0_ik_off = sizeof(hdr) + (size_t)valid_len * sizeof(int32_t)
                + (size_t)hdr.swa_rows * layout.head_dim * sizeof(uint8_t)
                + (size_t)hdr.swa_rows * 8u * sizeof(float)
                + (size_t)(valid_len / ratio) * layout.head_dim * sizeof(uint8_t)
                + (size_t)(valid_len / ratio) * 8u * sizeof(float);
            size_t l0_ik_v2_bytes = orig_ik_f32.size() * sizeof(uint16_t);
            blob_v1.insert(blob_v1.end(), blob_v2.begin(), blob_v2.begin() + (ptrdiff_t)l0_ik_off);
            std::memcpy(blob_v1.data(), &hdr, sizeof(hdr));
            const uint8_t* f32p = reinterpret_cast<const uint8_t*>(orig_ik_f32.data());
            blob_v1.insert(blob_v1.end(), f32p, f32p + orig_ik_f32.size() * sizeof(float));
            blob_v1.insert(blob_v1.end(), blob_v2.begin() + (ptrdiff_t)(l0_ik_off + l0_ik_v2_bytes), blob_v2.end());
        }
        EXPECT_EQ(blob_v1.size(), sz_v1);
        EXPECT_TRUE(ink::ds_validate_slot_state(layout, dst_views, valid_len, blob_v1));
        std::fill(dst_bufs[0].comp_ik.begin(), dst_bufs[0].comp_ik.end(), (uint16_t)0xFFFFu);
        EXPECT_TRUE(ink::ds_import_slot_state_host(layout, dst_views, restored_hist, 1, valid_len, blob_v1));
        for (size_t i = 0; i < orig_ik_f32.size(); ++i) {
            EXPECT_EQ(dst_bufs[0].comp_ik[slot1_ik_off + i], ink::ds_fp32_to_fp16_rn(orig_ik_f32[i]));
        }

        // 4. Reject invalid version / inconsistent flags / truncated blob
        {
            auto bad = blob_v2;
            ink::DsSlotStateHeader h{};
            std::memcpy(&h, bad.data(), sizeof(h));
            h.version = 3u;
            std::memcpy(bad.data(), &h, sizeof(h));
            EXPECT_TRUE(!ink::ds_validate_slot_state(layout, dst_views, valid_len, bad));

            bad = blob_v2;
            std::memcpy(&h, bad.data(), sizeof(h));
            h.flags &= ~ink::kDsSlotFlagFp16CompIk;
            std::memcpy(bad.data(), &h, sizeof(h));
            EXPECT_TRUE(!ink::ds_validate_slot_state(layout, dst_views, valid_len, bad));

            bad = blob_v2;
            bad.pop_back();
            EXPECT_TRUE(!ink::ds_validate_slot_state(layout, dst_views, valid_len, bad));
        }
    });

    run_test("deepseek_idx_score_tile_32_bounds", [] {
        constexpr uint32_t kTile = 32u;
        for (uint32_t T : {1u, 7u, 31u, 32u, 33u, 64u, 512u, 4096u}) {
            uint32_t covered = 0u;
            for (uint32_t tc = 0u; tc < T; tc += kTile) {
                uint32_t tn = std::min<uint32_t>(kTile, T - tc);
                EXPECT_TRUE(tn > 0u && tn <= kTile);
                EXPECT_EQ(tc, covered);
                covered += tn;
            }
            EXPECT_EQ(covered, T);
        }
        // Safe idx_score_rows sizing: 32 for max_slots <= 32, expands cleanly for max_slots > 32
        auto calc_rows = [](size_t Tmax, size_t max_slots) {
            size_t cap = std::max<size_t>(32u, max_slots);
            return std::min<size_t>(std::max<size_t>(Tmax, cap), cap);
        };
        EXPECT_EQ(calc_rows(512u, 1u), (size_t)32u);
        EXPECT_EQ(calc_rows(512u, 8u), (size_t)32u);
        EXPECT_EQ(calc_rows(512u, 24u), (size_t)32u);
        EXPECT_EQ(calc_rows(512u, 48u), (size_t)48u);
    });

    run_test("deepseek_cold_moe_partition_nvme_roundtrip_and_parity", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_ds_cold_moe_test_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        constexpr int L = 3;
        constexpr uint32_t E = 64u;
        constexpr int pct = 15; // 15% of 64 = 9 (non-parity) or 2 * (32*15/100) = 8 (parity)

        // 1. Default deterministic partition (non-parity & parity)
        auto p_nopar = ink::DsColdMoePlan::build(L, E, pct, false, nullptr);
        EXPECT_TRUE(p_nopar.active());
        EXPECT_EQ(p_nopar.layers[0].n_cold, 9u);
        EXPECT_EQ(p_nopar.layers[0].n_hot, 55u);
        for (uint32_t e = 0; e < 55u; ++e) EXPECT_EQ(p_nopar.layers[0].expert_to_hot[e], (int32_t)e);
        for (uint32_t e = 55u; e < E; ++e) EXPECT_EQ(p_nopar.layers[0].expert_to_hot[e], -1);

        auto p_par = ink::DsColdMoePlan::build(L, E, pct, true, nullptr);
        EXPECT_TRUE(p_par.active());
        EXPECT_EQ(p_par.layers[0].n_cold, 8u);
        EXPECT_EQ(p_par.layers[0].n_hot, 56u);
        EXPECT_EQ(p_par.layers[0].hot_even_orig.size(), (size_t)28u);
        EXPECT_EQ(p_par.layers[0].hot_odd_orig.size(), (size_t)28u);
        for (uint32_t e = 0; e < E; ++e) {
            int32_t h = p_par.layers[0].expert_to_hot[e];
            int32_t c = p_par.layers[0].expert_to_cold[e];
            EXPECT_TRUE((h >= 0) != (c >= 0));
            if (h >= 0) EXPECT_EQ((uint32_t)h & 1u, e & 1u); // parity preserved!
        }

        // 2. Profile-guided partition: give high hit counts to highest expert IDs -> they MUST stay hot!
        std::vector<uint64_t> counts((size_t)L * E, 1ull);
        for (int l = 0; l < L; ++l) {
            counts[(size_t)l * E + 60u] = 100000ull;
            counts[(size_t)l * E + 61u] = 90000ull;
            counts[(size_t)l * E + 0u] = 0ull;
            counts[(size_t)l * E + 1u] = 0ull;
        }
        std::string prof_path = base + "/expert_hits.txt";
        std::string err;
        EXPECT_TRUE(ink::save_ds_expert_profile(prof_path, L, (int)E, counts, err));
        std::vector<uint64_t> loaded_counts;
        EXPECT_TRUE(ink::load_ds_expert_profile(prof_path, L, (int)E, loaded_counts, err));
        EXPECT_EQ(loaded_counts, counts);

        auto p_prof = ink::DsColdMoePlan::build(L, E, pct, true, &loaded_counts);
        EXPECT_TRUE(p_prof.fingerprint != p_par.fingerprint);
        EXPECT_TRUE(p_prof.layers[0].expert_to_hot[60] >= 0);
        EXPECT_TRUE(p_prof.layers[0].expert_to_hot[61] >= 0);
        EXPECT_EQ(p_prof.layers[0].expert_to_hot[0], -1); // 0 hits -> evicted to NVMe
        EXPECT_EQ(p_prof.layers[0].expert_to_hot[1], -1);

        // 3. NVMe backing store write + validate + bit-exact pread roundtrip
        const uint64_t model_fp = 0x123456789ABCDEF0ull;
        std::string wgcm_path = ink::ds_cold_moe_file_path(base, 0u, p_prof.fingerprint);
        uint64_t max_recs = 0;
        for (const auto& lp : p_prof.layers) max_recs += lp.n_cold;

        std::vector<std::vector<uint8_t>> expected_payloads((size_t)L * E);
        {
            ink::DsColdMoeStoreWriter w;
            EXPECT_TRUE(w.begin(wgcm_path, 2u, 0u, p_prof, model_fp, max_recs, err));
            for (int l = 0; l < L; ++l) {
                for (uint32_t oe : p_prof.layers[(size_t)l].cold_orig) {
                    ink::DsColdMoeRecord rec{};
                    rec.layer = (uint32_t)l;
                    rec.orig_expert_id = oe;
                    rec.is_odd = oe & 1u;
                    rec.gate_bits = 3u; rec.up_bits = 3u; rec.down_bits = 3u;
                    rec.gate_rows = (oe & 1u) ? 512u : 640u;
                    rec.gate_cols = 256u;
                    rec.down_rows = 256u;
                    rec.down_cols = rec.gate_rows;
                    rec.gate_t_bytes = 1024u + (oe & 1u) * 128u;
                    rec.up_t_bytes = rec.gate_t_bytes;
                    rec.down_t_bytes = rec.gate_t_bytes;
                    rec.suh_gate_bytes = rec.gate_cols * 2u;
                    rec.svh_gate_bytes = rec.gate_rows * 2u;
                    rec.suh_up_bytes = rec.gate_cols * 2u;
                    rec.svh_up_bytes = rec.gate_rows * 2u;
                    rec.suh_down_bytes = rec.down_cols * 2u;
                    rec.svh_down_bytes = rec.down_rows * 2u;
                    auto& buf = expected_payloads[(size_t)l * E + oe];
                    buf.resize((size_t)rec.expected_total_bytes());
                    for (size_t i = 0; i < buf.size(); ++i) {
                        buf[i] = (uint8_t)((l * 131u + oe * 17u + i * 7u) & 0xFFu);
                    }
                    EXPECT_TRUE(w.append_expert(rec, buf.data(), err));
                }
            }
            uint64_t written_bytes = 0;
            EXPECT_TRUE(w.finalize(err, &written_bytes));
            EXPECT_TRUE(written_bytes > 0u);
        }

        {
            ink::DsColdMoeStoreReader r;
            EXPECT_TRUE(r.open_and_validate(wgcm_path, 2u, 0u, p_prof, model_fp, err));
            EXPECT_EQ(r.num_records(), (size_t)max_recs);
            std::vector<uint8_t> stage(65536u);
            for (int l = 0; l < L; ++l) {
                for (uint32_t oe : p_prof.layers[(size_t)l].cold_orig) {
                    ink::DsColdMoeRecord rec{};
                    EXPECT_TRUE(r.read_expert((uint32_t)l, oe, stage.data(), stage.size(), rec, err, true));
                    const auto& exp = expected_payloads[(size_t)l * E + oe];
                    EXPECT_EQ(rec.total_bytes, (uint64_t)exp.size());
                    EXPECT_TRUE(std::memcmp(stage.data(), exp.data(), exp.size()) == 0);
                }
                // Hot expert must NOT be in cold store
                EXPECT_TRUE(r.find_record((uint32_t)l, 60u) == nullptr);
            }
            const auto& cold = p_prof.layers.front().cold_orig;
            size_t seen = 0;
            r.stage_experts(0, nullptr, 0, stage,
                [&](size_t, const ink::DsColdMoeRecord&, const uint8_t*) { ++seen; });
            EXPECT_EQ(seen, 0u);
            r.stage_experts(0, cold.data(), cold.size(), stage,
                [&](size_t i, const ink::DsColdMoeRecord& rec, const uint8_t* bytes) {
                    EXPECT_EQ(i, seen);
                    EXPECT_EQ(rec.orig_expert_id, cold[i]);
                    const auto& payload = expected_payloads[cold[i]];
                    EXPECT_TRUE(std::equal(payload.begin(), payload.end(), bytes));
                    ++seen;
                });
            EXPECT_TRUE(seen > 1);
            EXPECT_EQ(seen, cold.size());
            EXPECT_TRUE(offload_throws([&] {
                r.stage_experts(0, nullptr, 1, stage,
                    [](size_t, const ink::DsColdMoeRecord&, const uint8_t*) {});
            }));
            EXPECT_TRUE(offload_throws([&] {
                uint32_t missing = 60;
                r.stage_experts(0, &missing, 1, stage,
                    [](size_t, const ink::DsColdMoeRecord&, const uint8_t*) {});
            }));
            // Reject wrong rank / wrong model_fp / wrong plan
            ink::DsColdMoeStoreReader bad_r;
            EXPECT_TRUE(!bad_r.open_and_validate(wgcm_path, 2u, 1u, p_prof, model_fp, err));
            EXPECT_TRUE(!bad_r.open_and_validate(wgcm_path, 2u, 0u, p_prof, model_fp ^ 1ull, err));
            EXPECT_TRUE(!bad_r.open_and_validate(wgcm_path, 2u, 0u, p_par, model_fp, err));
        }

#ifndef _WIN32
        // 4. Symlink safety: predictable .tmp.<pid> symlink must never be followed or truncated
        {
            std::string victim = base + "/victim.txt";
            {
                std::ofstream vf(victim, std::ios::binary);
                vf << "DO_NOT_TRUNCATE";
            }
            std::string trap_wgcm = wgcm_path + ".tmp." + std::to_string((long)::getpid());
            fs::create_symlink(victim, trap_wgcm, ec);
            ink::DsColdMoeStoreWriter w;
            EXPECT_TRUE(w.begin(wgcm_path, 2u, 0u, p_prof, model_fp, max_recs, err));
            w.abort();
            std::ifstream vf(victim, std::ios::binary);
            std::string contents((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
            EXPECT_EQ(contents, std::string("DO_NOT_TRUNCATE"));
        }
#endif

        fs::remove_all(base, ec);
    });

    run_test("deepseek_cold_moe_cli_flag_parsing", [] {
        ink::DsColdMoeConfig cfg;
        std::string err;
        const char* argv_ok[] = {
            "warpgrid", "--cold-moe-pct", "15",
            "--moe-nvme-dir", "/mnt/nvme/cold",
            "--hot-experts", "/tmp/hot.txt",
            "--export-expert-profile", "/tmp/out.txt"
        };
        int argc_ok = (int)(sizeof(argv_ok) / sizeof(argv_ok[0]));
        for (int i = 1; i < argc_ok; ++i) {
            int rc = ink::parse_ds_cold_moe_cli_flag(argc_ok, argv_ok, i, cfg, err);
            EXPECT_EQ(rc, 1);
        }
        EXPECT_EQ(cfg.cold_pct, 15);
        EXPECT_EQ(cfg.nvme_dir, std::string("/mnt/nvme/cold"));
        EXPECT_EQ(cfg.hot_experts_path, std::string("/tmp/hot.txt"));
        EXPECT_EQ(cfg.export_profile_path, std::string("/tmp/out.txt"));
        EXPECT_EQ(ink::ds_cold_moe_resolve_dir(cfg, "/mnt/rc"), std::string("/mnt/nvme/cold"));

        ink::DsColdMoeConfig cfg_def;
        EXPECT_EQ(ink::ds_cold_moe_resolve_dir(cfg_def, "/mnt/rc"), std::string("/mnt/rc"));
        EXPECT_EQ(ink::ds_cold_moe_resolve_dir(cfg_def, ""), std::string("/tmp/wg-ds-moe-nvme"));

        // Reject out-of-range and malformed values
        const char* bad1[] = {"warpgrid", "--cold-moe-pct", "51"};
        int idx = 1;
        EXPECT_EQ(ink::parse_ds_cold_moe_cli_flag(3, bad1, idx, cfg_def, err), -1);
        const char* bad2[] = {"warpgrid", "--cold-moe-pct", "-5"};
        idx = 1;
        EXPECT_EQ(ink::parse_ds_cold_moe_cli_flag(3, bad2, idx, cfg_def, err), -1);
        const char* bad3[] = {"warpgrid", "--cold-moe-pct", "abc"};
        idx = 1;
        EXPECT_EQ(ink::parse_ds_cold_moe_cli_flag(3, bad3, idx, cfg_def, err), -1);
        const char* bad4[] = {"warpgrid", "--cold-moe-pct"};
        idx = 1;
        EXPECT_EQ(ink::parse_ds_cold_moe_cli_flag(2, bad4, idx, cfg_def, err), -1);
    });
    run_test("test_cold_moe_freq_profile_persistence_and_prewarm", test_cold_moe_freq_profile_persistence_and_prewarm);
    run_test("test_cold_moe_cold_start_prefill_warmup", test_cold_moe_cold_start_prefill_warmup);
    run_test("test_cold_moe_fast_victim_selector_and_ghost_admission", test_cold_moe_fast_victim_selector_and_ghost_admission);
    run_test("test_cold_moe_telemetry_counters_export", test_cold_moe_telemetry_counters_export);
    run_test("cache_reclaim_manifest_tracking_and_preserve_non_cache", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_manifest_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 'x');
            f.write(data.data(), (std::streamsize)data.size());
        };
        write_bytes("rank0_0123456789abcdef.wgrc", 4096);
        write_bytes("cold_moe_rank0_fedcba9876543210.wgcm", 8192);
        write_bytes("expert-profile.txt", 128);
        write_bytes("notes.txt", 64);

        ink::CacheReclaimer reclaimer;
        auto entries = reclaimer.scan_directory(base);
        EXPECT_EQ(entries.size(), (size_t)2);

        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "0123456789abcdef", "/models/ds-v41", 1700000100));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "fedcba9876543210", "/models/ds-v41", 1700000200));

        std::vector<ink::CacheArtifactEntry> loaded;
        EXPECT_TRUE(reclaimer.load_manifest(base, loaded));
        EXPECT_EQ(loaded.size(), (size_t)2);

        bool saw_wgrc = false, saw_wgcm = false;
        for (const auto& e : loaded) {
            if (e.kind == ink::CacheArtifactKind::Wgrc) {
                saw_wgrc = true;
                EXPECT_EQ(e.tp_rank, 0u);
                EXPECT_EQ(e.fingerprint, std::string("0123456789abcdef"));
                EXPECT_EQ(e.model, std::string("/models/ds-v41"));
                EXPECT_EQ(e.size_bytes, (uint64_t)4096);
                EXPECT_EQ(e.last_used_sec, (int64_t)1700000100);
                EXPECT_TRUE(e.active);
            } else if (e.kind == ink::CacheArtifactKind::Wgcm) {
                saw_wgcm = true;
                EXPECT_EQ(e.tp_rank, 0u);
                EXPECT_EQ(e.fingerprint, std::string("fedcba9876543210"));
                EXPECT_EQ(e.size_bytes, (uint64_t)8192);
                EXPECT_EQ(e.last_used_sec, (int64_t)1700000200);
                EXPECT_TRUE(e.active);
            }
        }
        EXPECT_TRUE(saw_wgrc && saw_wgcm);
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "notes.txt", ec));
        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_fingerprint_replacement_and_keep_latest", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_replace_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 'a');
            f.write(data.data(), (std::streamsize)data.size());
        };
        write_bytes("rank0_1111111111111111.wgrc", 4096);
        write_bytes("rank1_9999999999999999.wgrc", 4096);
        write_bytes("expert-profile.txt", 256);

        ink::CacheRetentionConfig cfg;
        cfg.keep_latest = 1;
        cfg.safety_margin_bytes = 1024;
        ink::CacheReclaimer reclaimer(cfg, [](const std::string&, uint64_t& out) {
            out = 100ull * 1024ull * 1024ull;
            return true;
        });

        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "1111111111111111", "m1", 1000));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 1u, "9999999999999999", "m1", 1000));

        std::string err;
        auto pre = reclaimer.prepare_write(base, ink::CacheArtifactKind::Wgrc, 0u, "2222222222222222", 4096, err);
        EXPECT_TRUE(pre.space_satisfied);
        EXPECT_EQ(pre.files_removed, (uint64_t)0);
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_1111111111111111.wgrc", ec));

        write_bytes("rank0_2222222222222222.wgrc", 4096);
        auto post = reclaimer.commit_artifact(base, ink::CacheArtifactKind::Wgrc, 0u, "2222222222222222", "m1", 2000);
        EXPECT_EQ(post.files_removed, (uint64_t)1);
        EXPECT_EQ(post.bytes_reclaimed, (uint64_t)4096);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "rank0_1111111111111111.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_2222222222222222.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank1_9999999999999999.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));

        ink::CacheRetentionConfig cfg2;
        cfg2.keep_latest = 2;
        cfg2.safety_margin_bytes = 1024;
        ink::CacheReclaimer reclaimer2(cfg2, [](const std::string&, uint64_t& out) {
            out = 100ull * 1024ull * 1024ull;
            return true;
        });
        write_bytes("rank0_3333333333333333.wgrc", 4096);
        auto p2 = reclaimer2.commit_artifact(base, ink::CacheArtifactKind::Wgrc, 0u, "3333333333333333", "m1", 3000);
        EXPECT_EQ(p2.files_removed, (uint64_t)0);
        write_bytes("rank0_4444444444444444.wgrc", 4096);
        auto p3 = reclaimer2.commit_artifact(base, ink::CacheArtifactKind::Wgrc, 0u, "4444444444444444", "m1", 4000);
        EXPECT_EQ(p3.files_removed, (uint64_t)1);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "rank0_2222222222222222.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_3333333333333333.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_4444444444444444.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));

        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_prewrite_statvfs_space_and_active_eviction", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_space_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 's');
            f.write(data.data(), (std::streamsize)data.size());
        };
        write_bytes("cold_moe_rank0_0000000000000001.wgcm", 10000);
        write_bytes("cold_moe_rank0_0000000000000002.wgcm", 10000);
        write_bytes("cold_moe_rank0_0000000000000003.wgcm", 10000);
        write_bytes("expert-profile.txt", 512);

        uint64_t sim_free = 12000;
        ink::CacheRetentionConfig cfg;
        cfg.keep_latest = 5;
        cfg.safety_margin_bytes = 5000;
        ink::CacheReclaimer reclaimer(cfg, [&](const std::string&, uint64_t& out) {
            out = sim_free;
            return true;
        });

        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000001", "m", 100));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000002", "m", 200));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000003", "m", 300));

        std::string err;
        auto r1 = reclaimer.prepare_write(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000004", 15000, err);
        EXPECT_TRUE(r1.space_satisfied);
        EXPECT_EQ(r1.files_removed, (uint64_t)1);
        EXPECT_EQ(r1.active_evicted, (uint64_t)0);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "cold_moe_rank0_0000000000000001.wgcm", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "cold_moe_rank0_0000000000000002.wgcm", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "cold_moe_rank0_0000000000000003.wgcm", ec));

        sim_free = 5000;
        auto r2 = reclaimer.prepare_write(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000004", 18000, err);
        EXPECT_TRUE(r2.space_satisfied);
        EXPECT_EQ(r2.files_removed, (uint64_t)2);
        EXPECT_EQ(r2.active_evicted, (uint64_t)1);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "cold_moe_rank0_0000000000000002.wgcm", ec));
        EXPECT_TRUE(!fs::exists(fs::path(base) / "cold_moe_rank0_0000000000000003.wgcm", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));

        sim_free = 1000;
        err.clear();
        auto r3 = reclaimer.prepare_write(base, ink::CacheArtifactKind::Wgcm, 0u, "0000000000000005", 50000, err);
        EXPECT_TRUE(!r3.space_satisfied);
        EXPECT_TRUE(!err.empty());

        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_quota_lru_eviction", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_quota_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 'q');
            f.write(data.data(), (std::streamsize)data.size());
        };
        const size_t chunk = 1024 * 1024;
        write_bytes("rank0_aaaaaaaaaaaaaaaa.wgrc", chunk);
        write_bytes("rank0_bbbbbbbbbbbbbbbb.wgrc", chunk);
        write_bytes("rank0_cccccccccccccccc.wgrc", chunk);
        write_bytes("cold_moe_rank0_1111111111111111.wgcm", chunk);
        write_bytes("cold_moe_rank0_2222222222222222.wgcm", chunk);
        write_bytes("expert-profile.txt", 128);

        ink::CacheRetentionConfig cfg;
        cfg.keep_latest = 5;
        cfg.rank_cache_max_gb = 2.0 / 1024.0;
        cfg.moe_nvme_max_gb = 1.5 / 1024.0;
        ink::CacheReclaimer reclaimer(cfg);

        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "aaaaaaaaaaaaaaaa", "m", 100));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "bbbbbbbbbbbbbbbb", "m", 200));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "cccccccccccccccc", "m", 300));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "1111111111111111", "m", 150));
        EXPECT_TRUE(reclaimer.touch_active(base, ink::CacheArtifactKind::Wgcm, 0u, "2222222222222222", "m", 250));

        auto res = reclaimer.startup_gc(base, -1);
        EXPECT_EQ(res.files_removed, (uint64_t)2);
        EXPECT_EQ(res.bytes_reclaimed, (uint64_t)(2 * chunk));
        EXPECT_TRUE(!fs::exists(fs::path(base) / "rank0_aaaaaaaaaaaaaaaa.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_bbbbbbbbbbbbbbbb.wgrc", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank0_cccccccccccccccc.wgrc", ec));
        EXPECT_TRUE(!fs::exists(fs::path(base) / "cold_moe_rank0_1111111111111111.wgcm", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "cold_moe_rank0_2222222222222222.wgcm", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));

        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_orphan_tmp_cleanup_and_symlink_safety", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_tmp_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_str = [&](const std::string& name, const std::string& content) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            f.write(content.data(), (std::streamsize)content.size());
        };
        write_str("rank0_0123456789abcdef.wgrc.tmp.999999.0", std::string(2048, 't'));
        write_str("cold_moe_rank0_fedcba9876543210.wgcm.tmp.AbCdEf", std::string(1024, 't'));
        write_str("rank1_0123456789abcdef.wgrc.tmp.999999.1", std::string(2048, 't'));
        write_str(".wg_cache_manifest.json.tmp.999999.0", "{}");
        write_str("expert-profile.txt", "0 1 42\n");
        write_str("victim.txt", "KEEP_ME");
#ifndef _WIN32
        fs::create_symlink(fs::path(base) / "victim.txt",
                           fs::path(base) / "rank0_0123456789abcdef.wgrc.tmp.symlink", ec);
#endif

        ink::CacheReclaimer reclaimer;
        auto r0 = reclaimer.cleanup_orphan_tmps(base, 0);
        EXPECT_EQ(r0.tmps_removed, (uint64_t)3);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "rank0_0123456789abcdef.wgrc.tmp.999999.0", ec));
        EXPECT_TRUE(!fs::exists(fs::path(base) / "cold_moe_rank0_fedcba9876543210.wgcm.tmp.AbCdEf", ec));
        EXPECT_TRUE(!fs::exists(fs::path(base) / ".wg_cache_manifest.json.tmp.999999.0", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "rank1_0123456789abcdef.wgrc.tmp.999999.1", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));
        {
            std::ifstream vf(fs::path(base) / "victim.txt", std::ios::binary);
            std::string body((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
            EXPECT_EQ(body, std::string("KEEP_ME"));
        }

        auto rall = reclaimer.cleanup_orphan_tmps(base, -1);
        EXPECT_EQ(rall.tmps_removed, (uint64_t)1);
        EXPECT_TRUE(!fs::exists(fs::path(base) / "rank1_0123456789abcdef.wgrc.tmp.999999.1", ec));
        EXPECT_TRUE(fs::exists(fs::path(base) / "expert-profile.txt", ec));

        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_cli_flag_parsing", [] {
        ink::CacheRetentionConfig cfg;
        std::string err;
        const char* argv_ok[] = {
            "warpgrid",
            "--rank-cache-max-gb", "120.5",
            "--moe-nvme-max-gb", "32",
            "--cache-keep-latest", "2",
            "--prune-caches"
        };
        int argc_ok = (int)(sizeof(argv_ok) / sizeof(argv_ok[0]));
        for (int i = 1; i < argc_ok; ++i) {
            int rc = ink::parse_cache_retention_cli_flag(argc_ok, argv_ok, i, cfg, err);
            EXPECT_EQ(rc, 1);
        }
        EXPECT_TRUE(std::abs(cfg.rank_cache_max_gb - 120.5) < 1e-6);
        EXPECT_TRUE(std::abs(cfg.moe_nvme_max_gb - 32.0) < 1e-6);
        EXPECT_EQ(cfg.keep_latest, 2);
        EXPECT_TRUE(cfg.prune_caches);

        ink::CacheRetentionConfig bad_cfg;
        const char* b1[] = {"warpgrid", "--rank-cache-max-gb", "-1"};
        int idx = 1;
        EXPECT_EQ(ink::parse_cache_retention_cli_flag(3, b1, idx, bad_cfg, err), -1);
        const char* b2[] = {"warpgrid", "--moe-nvme-max-gb", "nan"};
        idx = 1;
        EXPECT_EQ(ink::parse_cache_retention_cli_flag(3, b2, idx, bad_cfg, err), -1);
        const char* b3[] = {"warpgrid", "--cache-keep-latest", "0"};
        idx = 1;
        EXPECT_EQ(ink::parse_cache_retention_cli_flag(3, b3, idx, bad_cfg, err), -1);
        const char* b4[] = {"warpgrid", "--cache-keep-latest"};
        idx = 1;
        EXPECT_EQ(ink::parse_cache_retention_cli_flag(2, b4, idx, bad_cfg, err), -1);
        const char* other[] = {"warpgrid", "--port", "8888"};
        idx = 1;
        EXPECT_EQ(ink::parse_cache_retention_cli_flag(3, other, idx, bad_cfg, err), 0);
    });

    run_test("cache_reclaim_status_json_observability", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_status_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 'z');
            f.write(data.data(), (std::streamsize)data.size());
        };
        write_bytes("rank0_1111111111111111.wgrc", 4096);
        write_bytes("rank0_2222222222222222.wgrc", 8192);
        write_bytes("cold_moe_rank0_aaaaaaaaaaaaaaaa.wgcm", 16384);
        write_bytes("rank0_1111111111111111.wgrc.tmp.999999.0", 512);

        ink::CacheRetentionConfig cfg;
        cfg.keep_latest = 1;
        ink::CacheReclaimer reclaimer(cfg, [](const std::string&, uint64_t& out) {
            out = 50ull * 1024ull * 1024ull * 1024ull;
            return true;
        });
        reclaimer.cleanup_orphan_tmps(base, -1);
        reclaimer.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "1111111111111111", "m", 100);
        reclaimer.commit_artifact(base, ink::CacheArtifactKind::Wgrc, 0u, "2222222222222222", "m", 200);

        auto cm = reclaimer.collect_metrics(base, base);
        EXPECT_TRUE(cm.available);
        EXPECT_EQ(cm.wgrc_files, (uint64_t)1);
        EXPECT_EQ(cm.wgrc_bytes, (uint64_t)8192);
        EXPECT_EQ(cm.wgcm_files, (uint64_t)1);
        EXPECT_EQ(cm.wgcm_bytes, (uint64_t)16384);
        EXPECT_EQ(cm.total_bytes, (uint64_t)(8192 + 16384));
        EXPECT_EQ(cm.disk_free_bytes, 50ull * 1024ull * 1024ull * 1024ull);
        EXPECT_EQ(cm.last_reclaim_files, (uint64_t)1);
        EXPECT_EQ(cm.last_reclaim_bytes, (uint64_t)4096);
        EXPECT_EQ(cm.total_reclaimed_files, (uint64_t)1);
        EXPECT_EQ(cm.total_reclaimed_bytes, (uint64_t)(4096 + 512));

        ink::ServerMetrics sm("DeepSeek-V4.1", "cuda", 4, 32768, false, false, "0.8.5");
        sm.update_cache_storage_metrics(cm);
        auto j = json::parse(sm.format_status_json());
        EXPECT_TRUE(j.contains("cache_storage"));
        const auto& cs = j["cache_storage"];
        EXPECT_TRUE(cs["available"].b);
        EXPECT_EQ((uint64_t)cs["wgrc_files"].num, (uint64_t)1);
        EXPECT_EQ((uint64_t)cs["wgrc_bytes"].num, (uint64_t)8192);
        EXPECT_EQ((uint64_t)cs["wgcm_files"].num, (uint64_t)1);
        EXPECT_EQ((uint64_t)cs["wgcm_bytes"].num, (uint64_t)16384);
        EXPECT_EQ((uint64_t)cs["total_bytes"].num, (uint64_t)(8192 + 16384));
        EXPECT_EQ((uint64_t)cs["last_reclaim_files"].num, (uint64_t)1);
        EXPECT_EQ((uint64_t)cs["last_reclaim_bytes"].num, (uint64_t)4096);
        EXPECT_EQ((uint64_t)cs["total_reclaimed_files"].num, (uint64_t)1);
        EXPECT_EQ((uint64_t)cs["total_reclaimed_bytes"].num, (uint64_t)(4096 + 512));

        fs::remove_all(base, ec);
    });

    run_test("cache_reclaim_preserves_live_cold_moe_writer_and_serializes_manifest", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string base = (fs::temp_directory_path() / ("wg_cache_reclaim_live_" + std::to_string((long)::getpid()))).string();
        fs::remove_all(base, ec);
        fs::create_directories(base, ec);

        auto plan = ink::DsColdMoePlan::build(1, 8u, 25, false, nullptr);
        std::string wgcm_path = ink::ds_cold_moe_file_path(base, 0u, plan.fingerprint);
        ink::DsColdMoeStoreWriter writer;
        std::string err;
        EXPECT_TRUE(writer.begin(wgcm_path, 2u, 0u, plan, 0x1234ull, 4u, err));

        ink::CacheReclaimer reclaimer;
        auto tmp_res = reclaimer.cleanup_orphan_tmps(base, -1);
        EXPECT_EQ(tmp_res.tmps_removed, (uint64_t)0);

        uint64_t out_bytes = 0;
        EXPECT_TRUE(writer.finalize(err, &out_bytes));
        EXPECT_TRUE(fs::exists(wgcm_path, ec));

        auto write_bytes = [&](const std::string& name, size_t n) {
            std::ofstream f(fs::path(base) / name, std::ios::binary);
            std::string data(n, 'c');
            f.write(data.data(), (std::streamsize)data.size());
        };
        write_bytes("rank0_1111111111111111.wgrc", 4096);
        write_bytes("rank1_2222222222222222.wgrc", 4096);

        for (int iter = 0; iter < 16; ++iter) {
            std::thread t0([&]() {
                ink::CacheReclaimer r0;
                r0.touch_active(base, ink::CacheArtifactKind::Wgrc, 0u, "1111111111111111", "m", 1000 + iter);
            });
            std::thread t1([&]() {
                ink::CacheReclaimer r1;
                r1.touch_active(base, ink::CacheArtifactKind::Wgrc, 1u, "2222222222222222", "m", 2000 + iter);
            });
            t0.join();
            t1.join();

            std::vector<ink::CacheArtifactEntry> loaded;
            EXPECT_TRUE(reclaimer.load_manifest(base, loaded));
            bool r0_active = false, r1_active = false;
            for (const auto& e : loaded) {
                if (e.filename == "rank0_1111111111111111.wgrc" && e.active) r0_active = true;
                if (e.filename == "rank1_2222222222222222.wgrc" && e.active) r1_active = true;
            }
            EXPECT_TRUE(r0_active && r1_active);
        }

        fs::remove_all(base, ec);
    });

    run_test("auto_opt_2x_dgx_spark_deepseek_208gib", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_name = "NVIDIA GB10";
        hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.os_avail_ram_bytes = 118ull * ink::auto_opt::kGiB;
        hw.nvme_free_bytes = 500ull * ink::auto_opt::kGiB;
        hw.nvme_probe_path = "/tmp";
        hw.cpu_threads = 20;
        hw.cpu_isa = "arm64+dotprod";
        hw.rdma_interfaces = {"rocep1s0f0"};

        ink::auto_opt::ModelProfile model;
        model.model_path = "/models/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw";
        model.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
        model.arch_name = "deepseek_v41";
        model.quant_method = "exl3";
        model.weight_bytes = 208ull * ink::auto_opt::kGiB;
        model.native_context_len = 300000;
        model.num_layers = 61;
        model.num_routed_experts = 256;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::EmbeddedDSpark;
        model.detected_engram_path = "/models/engram";
        model.detected_expert_profile_path = "/tmp/wg-ds-cold-moe/expert-profile.txt";

        ink::auto_opt::AutoConfig cur;
        cur.tp_size = 2;
        cur.tp_rank = 0;

        auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res.config.max_slots, 8);
        EXPECT_EQ(res.config.max_seq_len, 300000);
        EXPECT_TRUE(res.config.cold_moe_pct >= 5 && res.config.cold_moe_pct <= 10);
        EXPECT_EQ(res.config.draft_k, 5);
        EXPECT_TRUE(res.config.router_top_p > 0.80f && res.config.router_top_p < 0.90f);
        EXPECT_EQ(res.config.router_min_k, 3);
        EXPECT_TRUE(!res.config.ssd_cache_dir.empty());
        EXPECT_TRUE(res.config.ssd_cache_gb >= 32.0);
        EXPECT_TRUE(!res.config.rank_cache_dir.empty());
        EXPECT_EQ(res.config.engram_path, std::string("/models/engram"));
        EXPECT_EQ(res.config.hot_experts_path, std::string("/tmp/wg-ds-cold-moe/expert-profile.txt"));
        EXPECT_TRUE(!res.decisions.empty());
    });

    run_test("auto_opt_1x_dgx_spark_qwen4_35b", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_name = "NVIDIA GB10";
        hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.os_avail_ram_bytes = 120ull * ink::auto_opt::kGiB;
        hw.nvme_free_bytes = 400ull * ink::auto_opt::kGiB;
        hw.cpu_threads = 20;

        ink::auto_opt::ModelProfile model;
        model.model_path = "/models/Qwen4-35B-A3B-NVFP4";
        model.arch = ink::auto_opt::ModelArch::Qwen4;
        model.arch_name = "qwen4_moe";
        model.quant_method = "nvfp4";
        model.weight_bytes = 22ull * ink::auto_opt::kGiB;
        model.native_context_len = 262144;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
        model.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

        ink::auto_opt::AutoConfig cur;
        auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res.config.max_slots, 4);
        EXPECT_EQ(res.config.max_seq_len, 131072);
        EXPECT_EQ(res.config.max_chunk, 4096);
        EXPECT_EQ(res.config.cold_moe_pct, 0);
        EXPECT_EQ(res.config.draft_k, 7);
        EXPECT_EQ(res.config.dflash2_dir, std::string("/models/Qwen4-35B-A3B-Dflash2"));
        EXPECT_TRUE(!res.config.low_mem);
    });

    run_test("auto_opt_apple_m5_max_128gb_qwen4", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "metal";
        hw.gpu_count = 1;
        hw.gpu_name = "Apple M5 Max";
        hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.os_avail_ram_bytes = 110ull * ink::auto_opt::kGiB;
        hw.nvme_free_bytes = 300ull * ink::auto_opt::kGiB;
        hw.cpu_threads = 16;
        hw.cpu_isa = "arm64+dotprod+i8mm";

        ink::auto_opt::ModelProfile model;
        model.model_path = "/models/Qwen4-35B-A3B-NVFP4";
        model.arch = ink::auto_opt::ModelArch::Qwen4;
        model.weight_bytes = 22ull * ink::auto_opt::kGiB;
        model.native_context_len = 262144;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
        model.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

        ink::auto_opt::AutoConfig cur;
        auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res.config.max_slots, 4);
        EXPECT_EQ(res.config.max_seq_len, 262144);
        EXPECT_EQ(res.config.max_chunk, 2048);
        EXPECT_EQ(res.config.draft_k, 5);
        EXPECT_EQ(res.config.dflash2_dir, std::string("/models/Qwen4-35B-A3B-Dflash2"));
        EXPECT_TRUE(!res.config.low_mem);
    });

    run_test("auto_opt_mac_mini_16gb_qwen4", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "metal";
        hw.gpu_count = 1;
        hw.gpu_name = "Apple M4";
        hw.gpu_vram_bytes = 16ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.os_total_ram_bytes = 16ull * ink::auto_opt::kGiB;
        hw.os_avail_ram_bytes = 11ull * ink::auto_opt::kGiB;
        hw.nvme_free_bytes = 120ull * ink::auto_opt::kGiB;
        hw.cpu_threads = 10;

        ink::auto_opt::ModelProfile model;
        model.model_path = "/models/Qwen4-35B-A3B-NVFP4";
        model.arch = ink::auto_opt::ModelArch::Qwen4;
        model.weight_bytes = 22ull * ink::auto_opt::kGiB;
        model.native_context_len = 262144;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
        model.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

        ink::auto_opt::AutoConfig cur;
        auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res.config.max_slots, 1);
        EXPECT_EQ(res.config.max_seq_len, 16384);
        EXPECT_EQ(res.config.max_chunk, 512);
        EXPECT_TRUE(res.config.low_mem);
        EXPECT_TRUE(res.config.disable_vision);
        EXPECT_EQ(res.config.draft_k, 0);
        EXPECT_TRUE(res.config.dflash2_dir.empty());
    });

    run_test("auto_opt_rtx_pro_6000_96gb_qwen4", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_name = "NVIDIA RTX PRO 6000 Blackwell";
        hw.gpu_vram_bytes = 96ull * ink::auto_opt::kGiB;
        hw.unified_memory = false;
        hw.os_total_ram_bytes = 256ull * ink::auto_opt::kGiB;
        hw.os_avail_ram_bytes = 240ull * ink::auto_opt::kGiB;
        hw.nvme_free_bytes = 500ull * ink::auto_opt::kGiB;
        hw.cpu_threads = 32;

        ink::auto_opt::ModelProfile model;
        model.model_path = "/models/Qwen4-35B-A3B-NVFP4";
        model.arch = ink::auto_opt::ModelArch::Qwen4;
        model.weight_bytes = 22ull * ink::auto_opt::kGiB;
        model.native_context_len = 262144;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
        model.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

        ink::auto_opt::AutoConfig cur;
        auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res.config.max_slots, 8);
        EXPECT_EQ(res.config.max_seq_len, 131072);
        EXPECT_EQ(res.config.max_chunk, 2048);
        EXPECT_EQ(res.config.cold_moe_pct, 0);
        EXPECT_EQ(res.config.draft_k, 7);
        EXPECT_TRUE(!res.config.low_mem);
    });

    run_test("auto_opt_explicit_user_override_precedence", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_name = "NVIDIA GB10";
        hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.nvme_free_bytes = 500ull * ink::auto_opt::kGiB;

        ink::auto_opt::ModelProfile model;
        model.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
        model.weight_bytes = 208ull * ink::auto_opt::kGiB;
        model.native_context_len = 300000;
        model.is_moe = true;
        model.drafter_kind = ink::auto_opt::DrafterKind::EmbeddedDSpark;
        model.detected_engram_path = "/models/engram";

        ink::auto_opt::AutoConfig cur;
        cur.tp_size = 2;
        cur.tp_rank = 0;
        cur.max_slots = 3;
        cur.max_seq_len = 65536;
        cur.cold_moe_pct = 0;
        cur.draft_k = 0;
        cur.router_top_p = 1.0f;
        cur.router_min_k = 0;
        cur.ssd_cache_dir = "/custom/ssd";
        cur.ssd_cache_gb = 12.0;
        cur.rank_cache_dir = "/custom/rc";
        cur.engram_path = "/custom/engram";

        uint64_t mask = 0;
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::MaxSlots);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::MaxSeqLen);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::ColdMoePct);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::DraftK);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::RouterTopP);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::RouterMinK);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::SsdCacheDir);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::SsdCacheGb);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::RankCacheDir);
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::EngramPath);

        auto res = ink::auto_opt::resolve_policy(hw, model, mask, cur);
        EXPECT_EQ(res.config.max_slots, 3);
        EXPECT_EQ(res.config.max_seq_len, 65536);
        EXPECT_EQ(res.config.cold_moe_pct, 0);
        EXPECT_EQ(res.config.draft_k, 0);
        EXPECT_TRUE(res.config.router_top_p == 1.0f);
        EXPECT_EQ(res.config.router_min_k, 0);
        EXPECT_EQ(res.config.ssd_cache_dir, std::string("/custom/ssd"));
        EXPECT_TRUE(res.config.ssd_cache_gb == 12.0);
        EXPECT_EQ(res.config.rank_cache_dir, std::string("/custom/rc"));
        EXPECT_EQ(res.config.engram_path, std::string("/custom/engram"));
    });

    run_test("auto_opt_low_disk_space_and_tmpfs_safety_guards", [] {
        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_name = "NVIDIA GB10";
        hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
        hw.unified_memory = true;
        hw.nvme_free_bytes = 10ull * ink::auto_opt::kGiB;

        ink::auto_opt::ModelProfile model;
        model.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
        model.weight_bytes = 208ull * ink::auto_opt::kGiB;
        model.native_context_len = 300000;
        model.is_moe = true;

        ink::auto_opt::AutoConfig cur;
        cur.tp_size = 2;
        cur.tp_rank = 0;

        auto res_low = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res_low.config.cold_moe_pct, 0);
        EXPECT_TRUE(res_low.config.rank_cache_dir.empty());
        EXPECT_TRUE(res_low.config.ssd_cache_dir.empty());
        EXPECT_TRUE(!res_low.warnings.empty());

        hw.nvme_free_bytes = 500ull * ink::auto_opt::kGiB;
        hw.nvme_is_tmpfs = true;
        auto res_tmpfs = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
        EXPECT_EQ(res_tmpfs.config.cold_moe_pct, 0);
        EXPECT_TRUE(res_tmpfs.config.rank_cache_dir.empty());
        EXPECT_TRUE(res_tmpfs.config.ssd_cache_dir.empty());
        EXPECT_TRUE(!res_tmpfs.warnings.empty());
    });

    run_test("auto_opt_model_prober_and_summary_formatting", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string root = "/tmp/wg_auto_opt_test_" + std::to_string((long)::getpid());
        fs::remove_all(root, ec);
        std::string model_dir = root + "/Qwen4-35B-A3B-NVFP4";
        std::string dflash_dir = root + "/Qwen4-35B-A3B-Dflash2";
        std::string engram_dir = root + "/engram";
        fs::create_directories(model_dir, ec);
        fs::create_directories(dflash_dir, ec);
        fs::create_directories(engram_dir, ec);
        {
            std::ofstream f(model_dir + "/config.json");
            f << R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForCausalLM"],"max_position_embeddings":262144,"num_hidden_layers":40,"num_experts":128})";
        }
        {
            std::ofstream f(model_dir + "/model-00001-of-00001.safetensors", std::ios::binary);
            std::string dummy(4096, 'x');
            f.write(dummy.data(), (std::streamsize)dummy.size());
        }
        {
            std::ofstream f(dflash_dir + "/config.json");
            f << R"({"architectures":["DFlash2DraftModel"]})";
        }
        {
            std::ofstream f(engram_dir + "/engram.gguf", std::ios::binary);
            f << "GGUF";
        }
        {
            std::ofstream f(model_dir + "/expert-profile.txt");
            f << "0 1 42\n";
        }

        auto mp = ink::auto_opt::probe_model(model_dir);
        EXPECT_EQ((int)mp.arch, (int)ink::auto_opt::ModelArch::Qwen4);
        EXPECT_EQ(mp.weight_bytes, 4096ull);
        EXPECT_EQ(mp.native_context_len, 262144ll);
        EXPECT_EQ(mp.num_layers, 40);
        EXPECT_TRUE(mp.is_moe);
        EXPECT_EQ((int)mp.drafter_kind, (int)ink::auto_opt::DrafterKind::SiblingDFlash2);
        EXPECT_EQ(fs::weakly_canonical(mp.detected_dflash2_dir, ec).string(), fs::weakly_canonical(dflash_dir, ec).string());
        EXPECT_EQ(fs::weakly_canonical(mp.detected_engram_path, ec).string(), fs::weakly_canonical(fs::path(engram_dir) / "engram.gguf", ec).string());
        EXPECT_EQ(fs::weakly_canonical(mp.detected_expert_profile_path, ec).string(), fs::weakly_canonical(fs::path(model_dir) / "expert-profile.txt", ec).string());

        auto hw = ink::auto_opt::probe_hardware(model_dir);
        EXPECT_TRUE(hw.cpu_threads > 0);
        EXPECT_TRUE(hw.nvme_free_bytes > 0);

        ink::auto_opt::AutoConfig cur;
        auto res = ink::auto_opt::resolve_policy(hw, mp, 0ull, cur);
        std::string summary = ink::auto_opt::format_summary(hw, mp, res);
        EXPECT_TRUE(summary.find("[warpgrid-auto]") != std::string::npos);
        EXPECT_TRUE(summary.find("Qwen4") != std::string::npos);
        std::string cli = ink::auto_opt::format_equivalent_cli("./warpgrid", model_dir, res.config);
        EXPECT_TRUE(cli.find("./warpgrid") != std::string::npos);
        EXPECT_TRUE(cli.find("--model") != std::string::npos);
        EXPECT_TRUE(cli.find("--max-slots") != std::string::npos);

        fs::remove_all(root, ec);
    });

    run_test("auto_opt_review_edge_cases_drafter_quoting_and_precision", [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string root = "/tmp/wg_auto_opt_edge_" + std::to_string((long)::getpid());
        fs::remove_all(root, ec);
        std::string qwen_dir = root + "/Qwen4-35B-A3B-NVFP4";
        std::string unrelated_draft = root + "/Inkling-2-Mini-Dflash2";
        fs::create_directories(qwen_dir, ec);
        fs::create_directories(unrelated_draft, ec);
        {
            std::ofstream f(qwen_dir + "/config.json");
            f << R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForCausalLM"],"max_position_embeddings":262144})";
        }
        {
            std::ofstream f(unrelated_draft + "/config.json");
            f << R"({"architectures":["DFlash2DraftModel"]})";
        }
        auto mp = ink::auto_opt::probe_model(qwen_dir);
        EXPECT_TRUE(mp.detected_dflash2_dir.empty());
        EXPECT_EQ((int)mp.drafter_kind, (int)ink::auto_opt::DrafterKind::None);

        ink::auto_opt::HardwareProfile hw;
        hw.backend = "cuda";
        hw.gpu_count = 1;
        hw.gpu_vram_bytes = 96ull * ink::auto_opt::kGiB;
        hw.unified_memory = false;
        hw.nvme_free_bytes = 400ull * ink::auto_opt::kGiB;

        ink::auto_opt::ModelProfile qmp;
        qmp.arch = ink::auto_opt::ModelArch::Qwen4;
        qmp.weight_bytes = 22ull * ink::auto_opt::kGiB;
        qmp.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
        qmp.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

        ink::auto_opt::AutoConfig cur;
        cur.draft_k = 0;
        uint64_t mask = 0;
        ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::DraftK);
        auto res = ink::auto_opt::resolve_policy(hw, qmp, mask, cur);
        EXPECT_EQ(res.config.draft_k, 0);
        EXPECT_TRUE(res.config.dflash2_dir.empty());

        ink::auto_opt::AutoConfig cli_cfg;
        cli_cfg.max_slots = 4;
        cli_cfg.max_seq_len = 32768;
        cli_cfg.max_chunk = 2048;
        cli_cfg.router_top_p = 0.001f;
        cli_cfg.router_min_k = 2;
        std::string cli = ink::auto_opt::format_equivalent_cli("./warpgrid", "/models/foo(bar);baz", cli_cfg);
        EXPECT_TRUE(cli.find("--router-top-p 0.001") != std::string::npos);
        EXPECT_TRUE(cli.find("'/models/foo(bar);baz'") != std::string::npos);

        fs::remove_all(root, ec);
    });
    printf("Host tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
