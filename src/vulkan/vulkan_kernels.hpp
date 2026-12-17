// WarpGrid portable Vulkan LLM kernels: the 12 SPIR-V compute pipelines (built at runtime in pure
// C++20 by spv_builder.hpp), repacked Q4_0 and native GGUF Q4_0 / Q4_1 / Q8_0 / Q4_K / Q6_K GEMV and
// batched multi-token GEMM, double-precision CPU golden references and a single-token transformer-block
// benchmark.
#pragma once

#include "spv_builder.hpp"
#include "vulkan_mobile_plan.hpp"
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace warpgrid::vulkan {

using spirv::Kernel;

// ---------------------------------------------------------------------------
// Q4_0 (block of 32 weights = f32 scale + 16 bytes of nibbles = 5 u32 words)
// Element j < 16 is the low nibble of byte j, element j + 16 the high nibble;
// value = (nibble - 8) * d. Same nibble order as llama.cpp Q4_0 (f32 instead of f16 d).
// ---------------------------------------------------------------------------
constexpr uint32_t kQ4Block = spirv::kQ4_0BlockElems;
constexpr uint32_t kQ4Words = spirv::kQ4_0BlockWords;

inline size_t q4_0_words(size_t M, size_t K) { return M * (K / kQ4Block) * kQ4Words; }

inline std::vector<uint32_t> quantize_q4_0(const float* w, size_t M, size_t K) {
    if (K % kQ4Block) throw std::invalid_argument("quantize_q4_0: K must be a multiple of 32");
    const size_t nb = K / kQ4Block;
    std::vector<uint32_t> out(q4_0_words(M, K));
    for (size_t r = 0; r < M; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const float* x = w + r * K + b * kQ4Block;
            float amax = 0.0f, maxv = 0.0f;
            for (uint32_t j = 0; j < kQ4Block; ++j) {
                if (std::fabs(x[j]) > amax) {
                    amax = std::fabs(x[j]);
                    maxv = x[j];
                }
            }
            const float d = maxv / -8.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t qs[16];
            for (uint32_t j = 0; j < 16; ++j) {
                int q0 = std::min(15, static_cast<int>(x[j] * id + 8.5f));
                int q1 = std::min(15, static_cast<int>(x[j + 16] * id + 8.5f));
                q0 = std::max(0, q0);
                q1 = std::max(0, q1);
                qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
            uint32_t* blk = out.data() + (r * nb + b) * kQ4Words;
            std::memcpy(&blk[0], &d, 4);
            std::memcpy(&blk[1], qs, 16);  // little-endian: byte j -> word 1 + j/4, bits 8*(j%4)
        }
    }
    return out;
}

inline void dequantize_q4_0(const uint32_t* q, size_t M, size_t K, float* out) {
    const size_t nb = K / kQ4Block;
    for (size_t r = 0; r < M; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const uint32_t* blk = q + (r * nb + b) * kQ4Words;
            float d;
            std::memcpy(&d, &blk[0], 4);
            uint8_t qs[16];
            std::memcpy(qs, &blk[1], 16);
            float* y = out + r * K + b * kQ4Block;
            for (uint32_t j = 0; j < 16; ++j) {
                y[j] = static_cast<float>((qs[j] & 15) - 8) * d;
                y[j + 16] = static_cast<float>((qs[j] >> 4) - 8) * d;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Native GGUF / ggml Q4 blocks (byte-exact with src/gguf_loader.hpp kQ4_0Bytes / kQ4_1Bytes):
//   Q4_0: 18 B = fp16 d | qs[16]           w = (q - 8) * d
//   Q4_1: 20 B = fp16 d | fp16 m | qs[16]  w = q * d + m
// Element j < 16 is the low nibble of qs[j], element j + 16 the high nibble. A row of K weights is K/32
// consecutive blocks; rows are consecutive. The Vulkan kernels read a mmap'd GGUF tensor as-is (no
// requantization); its device buffer only needs to be padded to a multiple of 4 bytes, because the
// shader reads the 18-byte blocks with 32-bit aligned loads.
// ---------------------------------------------------------------------------
enum class GgufQ4 { Q4_0, Q4_1 };

constexpr uint32_t gguf_block_bytes(GgufQ4 f) {
    return f == GgufQ4::Q4_0 ? spirv::kGgufQ4_0BlockBytes : spirv::kGgufQ4_1BlockBytes;
}
inline size_t gguf_q4_bytes(GgufQ4 f, size_t M, size_t K) { return M * (K / kQ4Block) * gguf_block_bytes(f); }
inline size_t pad4(size_t bytes) { return (bytes + 3) & ~size_t(3); }

// IEEE fp16 <-> fp32. fp32 -> fp16 rounds to nearest even (same bit trick as ggml's reference
// GGML_FP32_TO_FP16); fp16 -> fp32 is exact.
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float f;
    if (e == 0) {
        f = std::ldexp(static_cast<float>(m), -24);  // zero / subnormal
        return sign ? -f : f;
    }
    const uint32_t bits = sign | (e == 31 ? 0x7F800000u | (m << 13) : ((e + 112u) << 23) | (m << 13));
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint16_t f32_to_fp16(float f) {
    auto bits_of = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; };
    auto from_bits = [](uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; };
    float base = (std::fabs(f) * 0x1.0p+112f) * 0x1.0p-110f;
    const uint32_t w = bits_of(f), shl1_w = w + w, sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    base = from_bits((bias >> 1) + 0x07800000u) + base;
    const uint32_t bits = bits_of(base);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return static_cast<uint16_t>((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

// llama.cpp quantize_row_q4_0_ref / quantize_row_q4_1_ref, written to a buffer padded to 4 bytes.
inline std::vector<uint8_t> quantize_gguf_q4(GgufQ4 f, const float* w, size_t M, size_t K) {
    if (K % kQ4Block) throw std::invalid_argument("quantize_gguf_q4: K must be a multiple of 32");
    const size_t nb = K / kQ4Block, bb = gguf_block_bytes(f);
    std::vector<uint8_t> out(pad4(gguf_q4_bytes(f, M, K)), 0);
    for (size_t r = 0; r < M; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const float* x = w + r * K + b * kQ4Block;
            uint8_t* blk = out.data() + (r * nb + b) * bb;
            uint8_t* qs = blk + (f == GgufQ4::Q4_0 ? 2 : 4);
            if (f == GgufQ4::Q4_0) {
                float amax = 0.0f, maxv = 0.0f;
                for (uint32_t j = 0; j < kQ4Block; ++j)
                    if (std::fabs(x[j]) > amax) amax = std::fabs(x[j]), maxv = x[j];
                const float d = maxv / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                const uint16_t dh = f32_to_fp16(d);
                std::memcpy(blk, &dh, 2);
                for (uint32_t j = 0; j < 16; ++j) {
                    const int q0 = std::clamp(static_cast<int>(x[j] * id + 8.5f), 0, 15);
                    const int q1 = std::clamp(static_cast<int>(x[j + 16] * id + 8.5f), 0, 15);
                    qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            } else {
                float mn = FLT_MAX, mx = -FLT_MAX;
                for (uint32_t j = 0; j < kQ4Block; ++j) mn = std::min(mn, x[j]), mx = std::max(mx, x[j]);
                const float d = (mx - mn) / 15.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                const uint16_t dh = f32_to_fp16(d), mh = f32_to_fp16(mn);
                std::memcpy(blk, &dh, 2);
                std::memcpy(blk + 2, &mh, 2);
                for (uint32_t j = 0; j < 16; ++j) {
                    const int q0 = std::clamp(static_cast<int>((x[j] - mn) * id + 0.5f), 0, 15);
                    const int q1 = std::clamp(static_cast<int>((x[j + 16] - mn) * id + 0.5f), 0, 15);
                    qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
        }
    }
    return out;
}

// Same arithmetic as src/gguf_loader.hpp dequant_block_q4_0 / dequant_block_q4_1.
inline void dequantize_gguf_q4(GgufQ4 f, const uint8_t* q, size_t M, size_t K, float* out) {
    const size_t nb = K / kQ4Block, bb = gguf_block_bytes(f);
    for (size_t g = 0; g < M * nb; ++g) {
        const uint8_t* blk = q + g * bb;
        uint16_t dh, mh = 0;
        std::memcpy(&dh, blk, 2);
        if (f == GgufQ4::Q4_1) std::memcpy(&mh, blk + 2, 2);
        const float d = fp16_to_f32(dh), m = fp16_to_f32(mh);
        const uint8_t* qs = blk + (f == GgufQ4::Q4_0 ? 2 : 4);
        float* y = out + g * kQ4Block;
        for (uint32_t j = 0; j < 16; ++j) {
            if (f == GgufQ4::Q4_0) {
                y[j] = d * static_cast<float>(static_cast<int>(qs[j] & 0xF) - 8);
                y[j + 16] = d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
            } else {
                y[j] = static_cast<float>(qs[j] & 0xF) * d + m;
                y[j + 16] = static_cast<float>(qs[j] >> 4) * d + m;
            }
        }
    }
}

// Every native GGUF weight format the Vulkan GEMV/GEMM kernels read verbatim (byte-exact with ggml).
enum class GgufFmt { Q4_0, Q4_1, Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, F16 };

constexpr uint32_t gguf_fmt_block_elems(GgufFmt f) {
    if (f == GgufFmt::F16) return 16;
    return (f == GgufFmt::Q2_K || f == GgufFmt::Q4_K || f == GgufFmt::Q5_K || f == GgufFmt::Q6_K) ? spirv::kGgufQK_K : kQ4Block;
}
constexpr uint32_t gguf_fmt_block_bytes(GgufFmt f) {
    switch (f) {
        case GgufFmt::Q4_0: return spirv::kGgufQ4_0BlockBytes;
        case GgufFmt::Q4_1: return spirv::kGgufQ4_1BlockBytes;
        case GgufFmt::Q8_0: return spirv::kGgufQ8_0BlockBytes;
        case GgufFmt::Q2_K: return 84u;
        case GgufFmt::Q4_K: return spirv::kGgufQ4_KBlockBytes;
        case GgufFmt::Q5_K: return spirv::kGgufQ5_KBlockBytes;
        case GgufFmt::F16: return 32u;
        default: return spirv::kGgufQ6_KBlockBytes;
    }
}
constexpr const char* gguf_fmt_name(GgufFmt f) {
    switch (f) {
        case GgufFmt::Q4_0: return "Q4_0";
        case GgufFmt::Q4_1: return "Q4_1";
        case GgufFmt::Q8_0: return "Q8_0";
        case GgufFmt::Q2_K: return "Q2_K";
        case GgufFmt::Q4_K: return "Q4_K";
        case GgufFmt::Q5_K: return "Q5_K";
        case GgufFmt::F16: return "F16";
        default: return "Q6_K";
    }
}
inline size_t gguf_fmt_bytes(GgufFmt f, size_t M, size_t K) {
    if (f == GgufFmt::F16) return M * K * 2u;
    return M * (K / gguf_fmt_block_elems(f)) * gguf_fmt_block_bytes(f);
}

// Device buffer holding a raw GGUF Q4 tensor exactly as stored in the file (e.g. a pointer into the
// mmap'd model): copied verbatim, zero requantization, size padded to a multiple of 4 bytes.
inline VkBuf make_gguf_weight_buffer(VkContext& ctx, const void* raw, size_t bytes) {
    VkBuf b(ctx, pad4(bytes));
    b.upload(raw, bytes);
    return b;
}

// ---------------------------------------------------------------------------
// Push-constant blocks (must match spv_builder.hpp; all members 4 bytes)
// ---------------------------------------------------------------------------
struct PcRmsNorm { uint32_t n; float eps; };
struct PcN { uint32_t n; };
struct PcRope { uint32_t pos, head_dim, num_heads; };
struct PcRopeBatch { uint32_t pos0, head_dim, num_heads, rope_dim, mode; float mscale; };
struct PcKvWrite { uint32_t start_pos, kv_dim, T; };
struct PcGemv { uint32_t M, K, accumulate; };
struct PcGemm { uint32_t M, K, T, accumulate; };
struct PcGemvMt { uint32_t M, K, T, accumulate, y_stride, y_row0; };
struct PcAttn { uint32_t seq_len, n_heads, n_kv_heads, head_dim; float scale; };
struct PcAttnCausal { uint32_t start_pos, n_heads, n_kv_heads, head_dim, window; float scale; };
struct PcAttnCausalQ4 { uint32_t start_pos, n_heads, n_kv_heads, head_dim, window; float scale; uint32_t kv_ring; };
struct PcAttnPaged { uint32_t start_pos, n_heads, n_kv_heads, head_dim, window, block_size; float scale; };
static_assert(sizeof(PcRmsNorm) == 8 && sizeof(PcRope) == 12 && sizeof(PcRopeBatch) == 24 &&
              sizeof(PcKvWrite) == 12 && sizeof(PcGemv) == 12 && sizeof(PcGemm) == 16 &&
              sizeof(PcAttn) == 20 && sizeof(PcAttnCausal) == 24 && sizeof(PcAttnPaged) == 28);

// Bytes a binding exposes to the shader (range, or the rest of the buffer for VK_WHOLE_SIZE).
inline uint64_t bound_bytes(const BufView& v) {
    if (!v.buf) return 0;
    return v.range != VK_WHOLE_SIZE ? v.range : v.buf->size() - std::min<uint64_t>(v.offset, v.buf->size());
}

// Compressed Vulkan resident KV cache formats (word-aligned, pure SPIR-V 1.0, 32 elems/block):
//   F32: 128 B / 32 elems (1.00x)
//   Q8:   36 B / 32 elems (3.56x vs FP32) — f32 d + 32 biased uint8, cos > 0.99995
//   Q4:   24 B / 32 elems (5.33x vs FP32) — f32 mn + f32 d + 32 asymmetric 4-bit nibbles
enum class VkKvFmt : uint8_t { F32 = 0, Q8 = 1, Q4 = 2, F16 = 3 };

constexpr const char* kv_fmt_name(VkKvFmt f) {
    return f == VkKvFmt::Q4 ? "Q4" : (f == VkKvFmt::Q8 ? "Q8" : (f == VkKvFmt::F16 ? "F16" : "F32"));
}
constexpr uint64_t kv_token_bytes(VkKvFmt f, uint64_t kv_dim) {
    if (f == VkKvFmt::Q8) return (kv_dim / spirv::kKvQuantBlockElems) * spirv::kKvQ8BlockWords * 4ull;
    if (f == VkKvFmt::Q4) return (kv_dim / spirv::kKvQuantBlockElems) * spirv::kKvQ4BlockWords * 4ull;
    if (f == VkKvFmt::F16) return kv_dim * 2ull;
    return kv_dim * 4ull;
}

inline void quantize_kv_q8(const float* src, uint64_t n, uint32_t* dst) {
    if (n % spirv::kKvQuantBlockElems) throw std::invalid_argument("quantize_kv_q8: n must be a multiple of 32");
    const uint64_t nb = n / spirv::kKvQuantBlockElems;
    for (uint64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        uint32_t* out = dst + b * spirv::kKvQ8BlockWords;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? 127.0f / std::max(amax, 1e-30f) : 0.0f;
        std::memcpy(&out[0], &d, 4);
        for (uint32_t j = 0; j < 8; ++j) {
            uint32_t pk = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const float qf = std::floor(x[j * 4 + k] * inv_d + 128.5f);
                const uint32_t u = static_cast<uint32_t>(std::clamp(qf, 1.0f, 255.0f));
                pk |= (u << (k * 8u));
            }
            out[1 + j] = pk;
        }
    }
}

inline void dequantize_kv_q8(const uint32_t* src, uint64_t n, float* dst) {
    if (n % spirv::kKvQuantBlockElems) throw std::invalid_argument("dequantize_kv_q8: n must be a multiple of 32");
    const uint64_t nb = n / spirv::kKvQuantBlockElems;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint32_t* in = src + b * spirv::kKvQ8BlockWords;
        float* y = dst + b * 32;
        float d;
        std::memcpy(&d, &in[0], 4);
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t w = in[1 + j];
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t u = (w >> (k * 8u)) & 255u;
                y[j * 4 + k] = (static_cast<float>(u) - 128.0f) * d;
            }
        }
    }
}

inline void quantize_kv_q4(const float* src, uint64_t n, uint32_t* dst) {
    if (n % spirv::kKvQuantBlockElems) throw std::invalid_argument("quantize_kv_q4: n must be a multiple of 32");
    const uint64_t nb = n / spirv::kKvQuantBlockElems;
    for (uint64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        uint32_t* out = dst + b * spirv::kKvQ4BlockWords;
        float mn = x[0], mx = x[0];
        for (uint32_t i = 1; i < 32; ++i) mn = std::min(mn, x[i]), mx = std::max(mx, x[i]);
        const float span = mx - mn;
        const float d = span * (1.0f / 15.0f);
        const float inv_d = span > 0.0f ? 15.0f / std::max(span, 1e-30f) : 0.0f;
        std::memcpy(&out[0], &mn, 4);
        std::memcpy(&out[1], &d, 4);
        for (uint32_t j = 0; j < 4; ++j) {
            uint32_t pk = 0;
            for (uint32_t k = 0; k < 8; ++k) {
                const float qf = std::floor((x[j * 8 + k] - mn) * inv_d + 0.5f);
                const uint32_t u = static_cast<uint32_t>(std::clamp(qf, 0.0f, 15.0f));
                pk |= (u << (k * 4u));
            }
            out[2 + j] = pk;
        }
    }
}

inline void dequantize_kv_q4(const uint32_t* src, uint64_t n, float* dst) {
    if (n % spirv::kKvQuantBlockElems) throw std::invalid_argument("dequantize_kv_q4: n must be a multiple of 32");
    const uint64_t nb = n / spirv::kKvQuantBlockElems;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint32_t* in = src + b * spirv::kKvQ4BlockWords;
        float* y = dst + b * 32;
        float mn, d;
        std::memcpy(&mn, &in[0], 4);
        std::memcpy(&d, &in[1], 4);
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t w = in[2 + j];
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t q = (w >> (k * 4u)) & 15u;
                y[j * 8 + k] = mn + static_cast<float>(q) * d;
            }
        }
    }
}

class VkKernels {
public:
    static bool prefers_wide_subgroup(Kernel k) {
        switch (k) {
            case Kernel::rmsnorm_f32:
            case Kernel::gemv_f32:
            case Kernel::softmax_f32:
            case Kernel::attn_decode_f32:
            case Kernel::attn_causal_f32:
            case Kernel::attn_causal_f16kv:
            case Kernel::attn_causal_q8:
            case Kernel::attn_causal_q4:
            case Kernel::gemv_f16_gguf:
            case Kernel::attn_paged_f32:
                return true;
            default:
                return false;
        }
    }

    explicit VkKernels(VkContext& ctx, bool force_no_subgroups = false, uint32_t force_subgroup_size = 0)
        : ctx_(&ctx) {
        static_assert(static_cast<uint32_t>(Kernel::count) == 45);
        const DeviceInfo& di = ctx.info();
        const bool can_ssc = ctx.has_subgroup_size_control() && di.required_subgroup_size_compute;
        const SubgroupPolicy pol = select_mobile_subgroup_policy(
            di.vendor_id, di.subgroup_size, di.min_subgroup_size, di.max_subgroup_size,
            di.subgroup_arith_compute, can_ssc);
        if (force_no_subgroups) {
            use_subgroups_ = false;
        } else if (force_subgroup_size >= 8) {
            use_subgroups_ = di.subgroup_arith_compute && di.subgroup_size >= 8;
        } else {
            use_subgroups_ = pol.use_subgroups;
        }
        const bool can_pin = use_subgroups_ && can_ssc;
        uint32_t forced_sg = 0;
        if (can_pin && force_subgroup_size > 0 && force_subgroup_size >= di.min_subgroup_size &&
            force_subgroup_size <= di.max_subgroup_size && (spirv::kLocalSize % force_subgroup_size) == 0) {
            forced_sg = force_subgroup_size;
        }
        const uint32_t auto_wide_sg = can_pin ? pol.pinned_subgroup_size : 0u;
        required_subgroup_size_ = forced_sg ? forced_sg : auto_wide_sg;
        const auto& shaders = spirv::shaders(use_subgroups_);  // built once per process, < 2 ms
        const PushSize push[] = {{Kernel::rmsnorm_f32, sizeof(PcRmsNorm)},   {Kernel::silu_mul_f32, sizeof(PcN)},
                                 {Kernel::rope_f32, sizeof(PcRope)},         {Kernel::gemv_f32, sizeof(PcGemv)},
                                 {Kernel::gemv_q4_0, sizeof(PcGemv)},        {Kernel::softmax_f32, sizeof(PcN)},
                                 {Kernel::attn_decode_f32, sizeof(PcAttn)},  {Kernel::gemv_q4_0_gguf, sizeof(PcGemv)},
                                 {Kernel::gemv_q4_1_gguf, sizeof(PcGemv)},   {Kernel::gemv_q8_0_gguf, sizeof(PcGemv)},
                                 {Kernel::gemv_q4_k_gguf, sizeof(PcGemv)},   {Kernel::gemv_q6_k_gguf, sizeof(PcGemv)},
                                 {Kernel::gemv_q5_k_gguf, sizeof(PcGemv)},   {Kernel::rope_batch_f32, sizeof(PcRopeBatch)},
                                 {Kernel::add_bias_f32, sizeof(PcN)},        {Kernel::kv_write_f32, sizeof(PcKvWrite)},
                                 {Kernel::attn_causal_f32, sizeof(PcAttnCausal)},
                                 {Kernel::gemm_f32, sizeof(PcGemm)},         {Kernel::gemm_q4_0_gguf, sizeof(PcGemm)},
                                 {Kernel::gemm_q4_1_gguf, sizeof(PcGemm)},   {Kernel::gemm_q8_0_gguf, sizeof(PcGemm)},
                                 {Kernel::gemm_q4_k_gguf, sizeof(PcGemm)},   {Kernel::gemm_q5_k_gguf, sizeof(PcGemm)},
                                 {Kernel::gemm_q6_k_gguf, sizeof(PcGemm)},   {Kernel::kv_write_q8, sizeof(PcKvWrite)},
                                 {Kernel::kv_write_q4, 16u},                 {Kernel::attn_causal_q8, sizeof(PcAttnCausal)},
                                 {Kernel::attn_causal_q4, sizeof(PcAttnCausalQ4)},
                                 {Kernel::kv_write_f16, sizeof(PcKvWrite)},  {Kernel::attn_causal_f16kv, sizeof(PcAttnCausal)},
                                 {Kernel::gelu_mul_f32, sizeof(PcN)},        {Kernel::gemv_f16_gguf, sizeof(PcGemv)},
                                 {Kernel::gemm_f16_gguf, sizeof(PcGemm)},    {Kernel::attn_paged_f32, sizeof(PcAttnPaged)},
                                 {Kernel::add_scale_f32, 8u},                {Kernel::softcap_f32, 8u},
                                 {Kernel::moe_topk_softmax_f32, 8u},         {Kernel::gemv_moe_q4_0_gate_up_gelu, 16u},
                                 {Kernel::gemv_moe_q4_0_down_acc, 16u},      {Kernel::gemv_q2_k_gguf, sizeof(PcGemv)},
                                 {Kernel::gemv_moe_q2_k_gate_up_gelu, 16u},  {Kernel::gemm_q2_k_gguf, sizeof(PcGemm)},
                                 {Kernel::gemv_q4_k_gguf_mt, sizeof(PcGemvMt)}, {Kernel::gemv_q6_k_gguf_mt, sizeof(PcGemvMt)},
                                 {Kernel::gemv_q4_0_gguf_mt, sizeof(PcGemvMt)}};
        for (const auto& p : push) {
            const auto& s = shaders[static_cast<uint32_t>(p.k)];
            if (s.push_constant_bytes != p.bytes)
                throw std::logic_error(std::string(s.name) + ": host push-constant struct out of sync with SPIR-V");
        }
        if (ctx.info().max_wg_invocations < spirv::kLocalSize || ctx.info().max_wg_size[0] < spirv::kLocalSize)
            throw std::runtime_error("device cannot run workgroups of " + std::to_string(spirv::kLocalSize));
        const bool pin_all_kernels = (di.vendor == Vendor::Imagination && pol.pinned_subgroup_size > 0);
        for (uint32_t i = 0; i < static_cast<uint32_t>(Kernel::count); ++i) {
            const auto& s = shaders[i];
            if (s.num_bindings > ctx.info().max_per_stage_storage_buffers) continue;
            const uint32_t k_sg = forced_sg ? forced_sg
                                : ((pin_all_kernels || prefers_wide_subgroup(static_cast<Kernel>(i))) ? auto_wide_sg : 0u);
            pipes_[i] = std::make_unique<VkComputePipeline>(ctx, s.name, s.code.data(), s.code.size(), s.num_bindings,
                                                            s.push_constant_bytes, k_sg);
        }
    }

    bool using_subgroups() const { return use_subgroups_; }
    uint32_t required_subgroup_size() const { return required_subgroup_size_; }

    bool has_pipeline(Kernel k) const { return pipes_[static_cast<uint32_t>(k)] != nullptr; }
    const VkComputePipeline& pipeline(Kernel k) const { return *pipes_[static_cast<uint32_t>(k)]; }
    VkContext& context() const { return *ctx_; }

    // y[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * w   (rows <= maxComputeWorkGroupCount.x)
    void rmsnorm(VkBatch& b, BufView x, BufView w, BufView y, uint32_t rows, uint32_t n, float eps) const {
        PcRmsNorm pc{n, eps};
        b.dispatch(pipeline(Kernel::rmsnorm_f32), {x, w, y}, &pc, rows);
    }
    // out = silu(gate) * up
    void silu_mul(VkBatch& b, BufView gate, BufView up, BufView out, uint32_t n) const {
        PcN pc{n};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::silu_mul_f32), {gate, up, out}, &pc, g.first, g.second);
    }
    void gelu_mul(VkBatch& b, BufView gate, BufView up, BufView out, uint32_t n) const {
        PcN pc{n};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::gelu_mul_f32), {gate, up, out}, &pc, g.first, g.second);
    }
    void add_scale(VkBatch& b, BufView a, BufView bx, BufView out, uint32_t n, float scale) const {
        struct { uint32_t n; float scale; } pc{n, scale};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::add_scale_f32), {a, bx, out}, &pc, g.first, g.second);
    }
    void softcap(VkBatch& b, BufView x, uint32_t n, float cap) const {
        struct { uint32_t n; float cap; } pc{n, cap};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::softcap_f32), {x}, &pc, g.first, g.second);
    }
    void moe_topk_softmax(VkBatch& b, BufView logits, BufView down_scale, BufView out_ids, BufView out_w,
                          uint32_t E, uint32_t K_top, uint32_t T = 1) const {
        struct { uint32_t E, K_top; } pc{E, K_top};
        b.dispatch(pipeline(Kernel::moe_topk_softmax_f32), {logits, down_scale, out_ids, out_w}, &pc, T, 1, 1);
    }
    void gemv_moe_q4_0_gate_up_gelu(VkBatch& b, BufView w0, BufView w1, BufView w2, BufView w3,
                                    BufView x, BufView topk_ids, BufView out,
                                    uint32_t Ie, uint32_t K, uint32_t K_top, uint32_t exp_per_bank, uint32_t T = 1) const {
        struct { uint32_t Ie, K, K_top, exp_per_bank; } pc{Ie, K, K_top, exp_per_bank};
        b.dispatch(pipeline(Kernel::gemv_moe_q4_0_gate_up_gelu), {w0, w1, w2, w3, x, topk_ids, out}, &pc, (Ie + 3u) / 4u, K_top, T);
    }
    void gemv_moe_q2_k_gate_up_gelu(VkBatch& b, BufView w0, BufView w1, BufView w2, BufView w3,
                                    BufView x, BufView topk_ids, BufView out,
                                    uint32_t Ie, uint32_t K, uint32_t K_top, uint32_t exp_per_bank, uint32_t T = 1) const {
        struct { uint32_t Ie, K, K_top, exp_per_bank; } pc{Ie, K, K_top, exp_per_bank};
        b.dispatch(pipeline(Kernel::gemv_moe_q2_k_gate_up_gelu), {w0, w1, w2, w3, x, topk_ids, out}, &pc, (Ie + 3u) / 4u, K_top, T);
    }
    void gemv_moe_q4_0_down_acc(VkBatch& b, BufView w0, BufView w1,
                                BufView act, BufView topk_ids, BufView topk_w, BufView out,
                                uint32_t D, uint32_t Ie, uint32_t K_top, uint32_t exp_per_bank, uint32_t T = 1) const {
        struct { uint32_t D, Ie, K_top, exp_per_bank; } pc{D, Ie, K_top, exp_per_bank};
        b.dispatch(pipeline(Kernel::gemv_moe_q4_0_down_acc), {w0, w1, act, topk_ids, topk_w, out}, &pc, (D + 3u) / 4u, T, 1);
    }
    // NeoX RoPE in place on x[num_heads, head_dim] at position pos (pos < kRopeMaxPos).
    // inv_freq = theta^(-2i/head_dim) is computed once per (head_dim, theta) in double on the host
    // and uploaded as fp32 (hi, lo) pairs; the shader rebuilds the angle in double-float.
    void rope(VkBatch& b, BufView x, uint32_t pos, uint32_t head_dim, uint32_t num_heads, float theta) const {
        if (head_dim % 2 || head_dim == 0) throw std::invalid_argument("rope: head_dim must be even and > 0");
        if (pos >= spirv::kRopeMaxPos) throw std::invalid_argument("rope: pos >= kRopeMaxPos (2^21)");
        PcRope pc{pos, head_dim, num_heads};
        const uint64_t pairs = static_cast<uint64_t>(num_heads) * (head_dim / 2);
        auto g = grid_2d((pairs + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::rope_f32), {x, rope_freqs(head_dim, theta)}, &pc, g.first, g.second);
    }
    // y[t, M] (+)= W[M, K] x[t, K] for t < T   (K % 4 == 0; T = 1 is the single-token GEMV;
    // T >= prefill_min_t() with K % 16 == 0 dispatches the 2D 64x64x16 shared-memory tiled prefill GEMM).
    uint32_t effective_prefill_min_t() const {
        if (prefill_min_t > 0) return prefill_min_t;
        if (ctx_ && (ctx_->info().type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || ctx_->info().unified_memory) &&
            ctx_->info().vendor != Vendor::Imagination)
            return 64u;
        return 16u;
    }

    mutable uint32_t prefill_min_t = 0;

    void gemv_f32(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool accumulate = false,
                  uint32_t T = 1) const {
        if (K % 4) throw std::invalid_argument("gemv_f32: K must be a multiple of 4");
        check_tokens("gemv_f32", x, y, M, K, T);
        if (bound_bytes(W) < uint64_t(M) * K * 4) throw std::invalid_argument("gemv_f32: weight binding smaller than M*K floats");
        if (M == 0) return;
        if (T >= effective_prefill_min_t() && (K % spirv::kPrefillTileK) == 0) {
            PcGemm pc{M, K, T, accumulate ? 1u : 0u};
            const uint32_t RM = spirv::kPrefillRowsPerGroup;
            const uint32_t TN = spirv::kPrefillTileT;
            auto g = grid_2d((uint64_t(M) + RM - 1) / RM, ctx_->info().max_wg_count[0]);
            const uint32_t gz = static_cast<uint32_t>((uint64_t(T) + TN - 1) / TN);
            b.dispatch(pipeline(Kernel::gemm_f32), {W, x, y}, &pc, g.first, g.second, gz);
            return;
        }
        PcGemv pc{M, K, accumulate ? 1u : 0u};
        auto g = grid_2d(M, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::gemv_f32), {W, x, y}, &pc, g.first, g.second, T);
    }
    // y[M] (+)= dequant_q4_0(Wq)[M, K] x[K]   (K % 32 == 0)
    void gemv_q4_0(VkBatch& b, BufView Wq, BufView x, BufView y, uint32_t M, uint32_t K, bool accumulate = false) const {
        if (K % kQ4Block) throw std::invalid_argument("gemv_q4_0: K must be a multiple of 32");
        PcGemv pc{M, K, accumulate ? 1u : 0u};
        const uint32_t R = spirv::kQ4_0RowsPerGroup;
        auto g = grid_2d((uint64_t(M) + R - 1) / R, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::gemv_q4_0), {Wq, x, y}, &pc, g.first, g.second);
    }
    // y[M] (+)= dequant(W)[M, K] x[K] straight from a native GGUF Q4_0 (18 B) or Q4_1 (20 B) tensor
    // (K % 32 == 0). The bound range of W must cover pad4(gguf_q4_bytes(fmt, M, K)) bytes.
    void gemv_gguf_q4(VkBatch& b, GgufQ4 fmt, BufView W, BufView x, BufView y, uint32_t M, uint32_t K,
                      bool accumulate = false, uint32_t T = 1) const {
        gemv_gguf(b, fmt == GgufQ4::Q4_0 ? GgufFmt::Q4_0 : GgufFmt::Q4_1, W, x, y, M, K, accumulate, T);
    }
    // y[t, M] (+)= dequant(W)[M, K] x[t, K] for t < T, W the raw GGUF tensor (any GgufFmt) bound as-is;
    // K % block_elems == 0 (32, or 256 for Q4_K / Q5_K / Q6_K). The bound range of W must cover
    // pad4(gguf_fmt_bytes(fmt, M, K)) bytes. T < kPrefillMinT dispatches batched GEMV (z = T);
    // T >= kPrefillMinT dispatches the 2D 64x64x16 shared-memory tiled prefill GEMM (z = ceil(T / 64)).
    void gemv_gguf(VkBatch& b, GgufFmt fmt, BufView W, BufView x, BufView y, uint32_t M, uint32_t K,
                   bool accumulate = false, uint32_t T = 1) const {
        const std::string nm = std::string("gemv_") + gguf_fmt_name(fmt) + "_gguf";
        const uint32_t req_k = (fmt == GgufFmt::F16) ? 4u : gguf_fmt_block_elems(fmt);
        if (K % req_k)
            throw std::invalid_argument(nm + ": K must be a multiple of " + std::to_string(req_k));
        if (!W.buf) throw std::invalid_argument(nm + ": null weight buffer");
        if (bound_bytes(W) < pad4(gguf_fmt_bytes(fmt, M, K)))
            throw std::invalid_argument(nm + ": weight binding smaller than the padded GGUF tensor");
        check_tokens(nm.c_str(), x, y, M, K, T);
        if (M == 0) return;
        const bool can_tiled_gemm = (fmt != GgufFmt::F16) || ((K % spirv::kPrefillTileK) == 0);
        if (T >= effective_prefill_min_t() && can_tiled_gemm) {
            PcGemm pc{M, K, T, accumulate ? 1u : 0u};
            const uint32_t RM = spirv::kPrefillRowsPerGroup;
            const uint32_t TN = spirv::kPrefillTileT;
            auto g = grid_2d((uint64_t(M) + RM - 1) / RM, ctx_->info().max_wg_count[0]);
            const uint32_t gz = static_cast<uint32_t>((uint64_t(T) + TN - 1) / TN);
            b.dispatch(pipeline(prefill_kernel_of(fmt)), {W, x, y}, &pc, g.first, g.second, gz);
            return;
        }
        if (T >= 2 && (fmt == GgufFmt::Q4_K || fmt == GgufFmt::Q6_K || fmt == GgufFmt::Q4_0)) {
            gemv_gguf_mt_strided(b, fmt, W, x, y, M, K, T, accumulate, M, 0u);
            return;
        }
        PcGemv pc{M, K, accumulate ? 1u : 0u};
        const uint32_t R = (fmt == GgufFmt::F16) ? 1u
                         : (fmt == GgufFmt::Q2_K) ? 4u
                         : (fmt == GgufFmt::Q4_K) ? spirv::kQ4KRowsPerGroup
                         : (fmt == GgufFmt::Q6_K) ? spirv::kQ6KRowsPerGroup
                         : spirv::kQ4_0RowsPerGroup;
        auto g = grid_2d((uint64_t(M) + R - 1) / R, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(kernel_of(fmt)), {W, x, y}, &pc, g.first, g.second, T);
    }
    void gemv_gguf_mt_strided(VkBatch& b, GgufFmt fmt, BufView W, BufView x, BufView y, uint32_t M, uint32_t K,
                              uint32_t T, bool accumulate, uint32_t y_stride, uint32_t y_row0) const {
        PcGemvMt pc{M, K, T, accumulate ? 1u : 0u, y_stride, y_row0};
        const uint32_t R = (fmt == GgufFmt::Q6_K) ? spirv::kQ6KRowsPerGroup : 2u;
        const Kernel mk = (fmt == GgufFmt::Q4_K) ? Kernel::gemv_q4_k_gguf_mt
                        : (fmt == GgufFmt::Q6_K) ? Kernel::gemv_q6_k_gguf_mt
                                                 : Kernel::gemv_q4_0_gguf_mt;
        auto g = grid_2d((uint64_t(M) + R - 1) / R, ctx_->info().max_wg_count[0]);
        const uint32_t gz = static_cast<uint32_t>((uint64_t(T) + 3u) / 4u);
        b.dispatch(pipeline(mk), {W, x, y}, &pc, g.first, g.second, gz);
    }
    void gemv_q4_0_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q4_0, W, x, y, M, K, acc, T);
    }
    void gemv_q4_1_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q4_1, W, x, y, M, K, acc, T);
    }
    void gemv_q8_0_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q8_0, W, x, y, M, K, acc, T);
    }
    void gemv_q4_k_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q4_K, W, x, y, M, K, acc, T);
    }
    void gemv_q5_k_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q5_K, W, x, y, M, K, acc, T);
    }
    void gemv_q6_k_gguf(VkBatch& b, BufView W, BufView x, BufView y, uint32_t M, uint32_t K, bool acc = false,
                        uint32_t T = 1) const {
        gemv_gguf(b, GgufFmt::Q6_K, W, x, y, M, K, acc, T);
    }
    static Kernel kernel_of(GgufFmt f) {
        switch (f) {
            case GgufFmt::Q4_0: return Kernel::gemv_q4_0_gguf;
            case GgufFmt::Q4_1: return Kernel::gemv_q4_1_gguf;
            case GgufFmt::Q8_0: return Kernel::gemv_q8_0_gguf;
            case GgufFmt::Q2_K: return Kernel::gemv_q2_k_gguf;
            case GgufFmt::Q4_K: return Kernel::gemv_q4_k_gguf;
            case GgufFmt::Q5_K: return Kernel::gemv_q5_k_gguf;
            case GgufFmt::F16: return Kernel::gemv_f16_gguf;
            default: return Kernel::gemv_q6_k_gguf;
        }
    }
    static Kernel prefill_kernel_of(GgufFmt f) {
        switch (f) {
            case GgufFmt::Q4_0: return Kernel::gemm_q4_0_gguf;
            case GgufFmt::Q4_1: return Kernel::gemm_q4_1_gguf;
            case GgufFmt::Q8_0: return Kernel::gemm_q8_0_gguf;
            case GgufFmt::Q2_K: return Kernel::gemm_q2_k_gguf;
            case GgufFmt::Q4_K: return Kernel::gemm_q4_k_gguf;
            case GgufFmt::Q5_K: return Kernel::gemm_q5_k_gguf;
            case GgufFmt::F16: return Kernel::gemm_f16_gguf;
            default: return Kernel::gemm_q6_k_gguf;
        }
    }
    // Batched RoPE (T consecutive tokens starting at pos0), mode=0 NeoX, mode=1 Llama interleaved.
    void rope_batch(VkBatch& b, BufView x, BufView freqs_buf, uint32_t pos0, uint32_t head_dim, uint32_t num_heads,
                    uint32_t rope_dim, bool neox, float mscale, uint32_t T = 1) const {
        if (T == 0 || rope_dim == 0 || rope_dim % 2 || rope_dim > head_dim)
            throw std::invalid_argument("rope_batch: bad rope_dim or T");
        if (static_cast<uint64_t>(pos0) + T > spirv::kRopeMaxPos)
            throw std::invalid_argument("rope_batch: pos >= kRopeMaxPos");
        if (bound_bytes(x) < static_cast<uint64_t>(T) * num_heads * head_dim * 4ull)
            throw std::invalid_argument("rope_batch: x binding too small");
        if (bound_bytes(freqs_buf) < static_cast<uint64_t>(rope_dim) * 4ull)
            throw std::invalid_argument("rope_batch: freqs_buf binding too small");
        PcRopeBatch pc{pos0, head_dim, num_heads, rope_dim, neox ? 0u : 1u, mscale};
        const uint64_t pairs = static_cast<uint64_t>(num_heads) * (rope_dim / 2);
        auto g = grid_2d((pairs + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::rope_batch_f32), {x, freqs_buf}, &pc, g.first, g.second, T);
    }
    void add_bias(VkBatch& b, BufView y, BufView bias, uint32_t n, uint32_t T = 1) const {
        if (T == 0 || n == 0) throw std::invalid_argument("add_bias: empty dispatch");
        if (bound_bytes(y) < static_cast<uint64_t>(T) * n * 4ull || bound_bytes(bias) < static_cast<uint64_t>(n) * 4ull)
            throw std::invalid_argument("add_bias: binding too small");
        PcN pc{n};
        auto g = grid_2d((n + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        b.dispatch(pipeline(Kernel::add_bias_f32), {y, bias}, &pc, g.first, g.second, T);
    }
    /** Writes T rows of K/V (fp32 in) at start_pos of the cache; f16 selects an fp16 cache (kv_dim even). */
    void kv_write(VkBatch& b, BufView k_in, BufView v_in, BufView k_dst, BufView v_dst,
                  uint32_t start_pos, uint32_t kv_dim, uint32_t T = 1, VkKvFmt fmt = VkKvFmt::F32,
                  uint32_t window = 0) const {
        if (T == 0 || kv_dim == 0) throw std::invalid_argument("kv_write: empty dispatch");
        if (fmt != VkKvFmt::F32 && (kv_dim % spirv::kKvQuantBlockElems) != 0)
            throw std::invalid_argument("kv_write: compressed KV requires kv_dim % 32 == 0");
        if (fmt == VkKvFmt::F16 && kv_dim % 2) throw std::invalid_argument("kv_write: fp16 cache needs an even kv_dim");
        const uint64_t in_bytes = static_cast<uint64_t>(T) * kv_dim * 4ull;
        const uint64_t need_pos = (fmt == VkKvFmt::Q4 && window > 0)
            ? std::min<uint64_t>(static_cast<uint64_t>(start_pos) + T, window)
            : (static_cast<uint64_t>(start_pos) + T);
        const uint64_t end_bytes = need_pos * kv_token_bytes(fmt, kv_dim);
        if (bound_bytes(k_in) < in_bytes || bound_bytes(v_in) < in_bytes ||
            bound_bytes(k_dst) < end_bytes || bound_bytes(v_dst) < end_bytes)
            throw std::invalid_argument("kv_write: binding too small");
        PcKvWrite pc{start_pos, kv_dim, T};
        if (fmt == VkKvFmt::F16) {
            const uint64_t total = static_cast<uint64_t>(T) * kv_dim / 2u;
            auto g = grid_2d((total + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
            b.dispatch(pipeline(Kernel::kv_write_f16), {k_in, v_in, k_dst, v_dst}, &pc, g.first, g.second);
            return;
        }
        if (fmt == VkKvFmt::F32) {
            const uint64_t total = static_cast<uint64_t>(T) * kv_dim;
            auto g = grid_2d((total + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
            b.dispatch(pipeline(Kernel::kv_write_f32), {k_in, v_in, k_dst, v_dst}, &pc, g.first, g.second);
            return;
        }
        const uint64_t total_blks = static_cast<uint64_t>(T) * (kv_dim / spirv::kKvQuantBlockElems);
        auto g = grid_2d((total_blks + spirv::kLocalSize - 1) / spirv::kLocalSize, ctx_->info().max_wg_count[0]);
        if (fmt == VkKvFmt::Q4) {
            struct { uint32_t start_pos, kv_dim, T, window; } pc4{start_pos, kv_dim, T, window};
            b.dispatch(pipeline(Kernel::kv_write_q4), {k_in, v_in, k_dst, v_dst}, &pc4, g.first, g.second);
        } else {
            b.dispatch(pipeline(Kernel::kv_write_q8), {k_in, v_in, k_dst, v_dst}, &pc, g.first, g.second);
        }
    }
    void attn_causal(VkBatch& b, BufView q, BufView K, BufView V, BufView O, uint32_t start_pos,
                     uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t window,
                     float scale, uint32_t T = 1, VkKvFmt fmt = VkKvFmt::F32, uint32_t kv_ring = 0) const {
        if (T == 0) throw std::invalid_argument("attn_causal: T == 0");
        const uint32_t max_hd = (fmt == VkKvFmt::Q4) ? spirv::kAttnMaxHeadDim : 256u;
        if (head_dim == 0 || head_dim % 4 || head_dim > max_hd)
            throw std::invalid_argument("attn_causal: head_dim must be a positive multiple of 4 and <= max_hd");
        if (fmt != VkKvFmt::F32 && (head_dim % spirv::kKvQuantBlockElems) != 0)
            throw std::invalid_argument("attn_causal: compressed KV requires head_dim % 32 == 0");
        if (n_kv_heads == 0 || n_heads % n_kv_heads) throw std::invalid_argument("attn_causal: bad GQA ratio");
        const uint64_t q_bytes = static_cast<uint64_t>(T) * n_heads * head_dim * 4ull;
        const uint64_t kv_pos = (fmt == VkKvFmt::Q4 && kv_ring > 0)
            ? std::min<uint64_t>(static_cast<uint64_t>(start_pos) + T, kv_ring)
            : (static_cast<uint64_t>(start_pos) + T);
        const uint64_t kv_bytes = kv_pos * kv_token_bytes(fmt, uint64_t(n_kv_heads) * head_dim);
        if (bound_bytes(q) < q_bytes || bound_bytes(O) < q_bytes ||
            bound_bytes(K) < kv_bytes || bound_bytes(V) < kv_bytes)
            throw std::invalid_argument("attn_causal: binding too small");
        if (fmt == VkKvFmt::Q4) {
            PcAttnCausalQ4 pc4{start_pos, n_heads, n_kv_heads, head_dim, window, scale, kv_ring};
            b.dispatch(pipeline(Kernel::attn_causal_q4), {q, K, V, O}, &pc4, n_heads, T);
            return;
        }
        PcAttnCausal pc{start_pos, n_heads, n_kv_heads, head_dim, window, scale};
        const Kernel kk = fmt == VkKvFmt::Q8 ? Kernel::attn_causal_q8
                        : (fmt == VkKvFmt::F16 ? Kernel::attn_causal_f16kv : Kernel::attn_causal_f32);
        b.dispatch(pipeline(kk), {q, K, V, O}, &pc, n_heads, T);
    }
    void attn_paged(VkBatch& b, BufView q, BufView K, BufView V, BufView O, BufView page_table, uint32_t start_pos,
                    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t window, uint32_t block_size,
                    float scale, uint32_t T = 1) const {
        if (!pipes_[static_cast<uint32_t>(Kernel::attn_paged_f32)])
            throw std::runtime_error("attn_paged: device maxPerStageDescriptorStorageBuffers < 5");
        if (T == 0 || block_size == 0) throw std::invalid_argument("attn_paged: invalid T or block_size");
        if (head_dim == 0 || head_dim % 4 || head_dim > spirv::kAttnMaxHeadDim)
            throw std::invalid_argument("attn_paged: head_dim must be a positive multiple of 4 and <= 256");
        if (n_kv_heads == 0 || n_heads % n_kv_heads) throw std::invalid_argument("attn_paged: bad GQA ratio");
        const uint64_t q_bytes = static_cast<uint64_t>(T) * n_heads * head_dim * 4ull;
        const uint64_t need_blocks = ((static_cast<uint64_t>(start_pos) + T) + block_size - 1ull) / block_size;
        if (bound_bytes(q) < q_bytes || bound_bytes(O) < q_bytes || bound_bytes(page_table) < need_blocks * 4ull)
            throw std::invalid_argument("attn_paged: binding too small");
        PcAttnPaged pc{start_pos, n_heads, n_kv_heads, head_dim, window, block_size, scale};
        b.dispatch(pipeline(Kernel::attn_paged_f32), {q, K, V, O, page_table}, &pc, n_heads, T);
    }
    // y[r, :] = softmax(x[r, :])
    void softmax(VkBatch& b, BufView x, BufView y, uint32_t rows, uint32_t ncols) const {
        PcN pc{ncols};
        b.dispatch(pipeline(Kernel::softmax_f32), {x, y}, &pc, rows);
    }
    // O[h] = softmax(scale * Q[h] . K[:, kvh]) V[:, kvh]  with kvh = h / (n_heads / n_kv_heads)
    void attn_decode(VkBatch& b, BufView q, BufView K, BufView V, BufView O, uint32_t seq_len, uint32_t n_heads,
                     uint32_t n_kv_heads, uint32_t head_dim, float scale) const {
        if (head_dim % 4 || head_dim > spirv::kAttnMaxHeadDim)
            throw std::invalid_argument("attn_decode: head_dim must be a multiple of 4 and <= 256");
        if (n_kv_heads == 0 || n_heads % n_kv_heads) throw std::invalid_argument("attn_decode: n_heads % n_kv_heads != 0");
        if (seq_len == 0) throw std::invalid_argument("attn_decode: seq_len == 0");
        PcAttn pc{seq_len, n_heads, n_kv_heads, head_dim, scale};
        b.dispatch(pipeline(Kernel::attn_decode_f32), {q, K, V, O}, &pc, n_heads);
    }

    // fp32 (hi, lo) split of the double inv_freq table; cached, uploaded on first use.
    static std::vector<float> rope_freq_table(uint32_t head_dim, float theta) {
        std::vector<float> t(head_dim);
        for (uint32_t i = 0; i < head_dim / 2; ++i) {
            const double f = std::pow(static_cast<double>(theta), -2.0 * i / static_cast<double>(head_dim));
            t[2 * i] = static_cast<float>(f);
            t[2 * i + 1] = static_cast<float>(f - static_cast<double>(t[2 * i]));
        }
        return t;
    }
    // Thread-safe: the cache is guarded by rope_mu_; map nodes (and the VkBuf behind each unique_ptr) are
    // never moved or erased, so the returned reference stays valid for the lifetime of VkKernels.
    const VkBuf& rope_freqs(uint32_t head_dim, float theta) const {
        uint32_t tbits;
        std::memcpy(&tbits, &theta, 4);
        const uint64_t key = (static_cast<uint64_t>(head_dim) << 32) | tbits;
        std::lock_guard<std::mutex> lk(rope_mu_);
        auto it = rope_freqs_.find(key);
        if (it == rope_freqs_.end()) {
            auto buf = std::make_unique<VkBuf>(*ctx_, head_dim * sizeof(float));
            buf->upload(rope_freq_table(head_dim, theta));
            it = rope_freqs_.emplace(key, std::move(buf)).first;
        }
        return *it->second;
    }

private:
    struct PushSize {
        Kernel k;
        uint32_t bytes;
    };
    // T tokens: x[T, K] and y[T, M] must be bound in full; T rides on the z grid dimension.
    void check_tokens(const std::string& nm, const BufView& x, const BufView& y, uint32_t M, uint32_t K, uint32_t T) const {
        if (T == 0) throw std::invalid_argument(nm + ": T must be >= 1");
        if (T > ctx_->info().max_wg_count[2])
            throw std::invalid_argument(nm + ": T exceeds maxComputeWorkGroupCount[2]; split the batch");
        if (bound_bytes(x) < uint64_t(T) * K * 4) throw std::invalid_argument(nm + ": x binding smaller than T*K floats");
        if (bound_bytes(y) < uint64_t(T) * M * 4) throw std::invalid_argument(nm + ": y binding smaller than T*M floats");
    }
    VkContext* ctx_;
    bool use_subgroups_ = false;
    uint32_t required_subgroup_size_ = 0;
    std::array<std::unique_ptr<VkComputePipeline>, static_cast<size_t>(Kernel::count)> pipes_;
    mutable std::mutex rope_mu_;  // guards rope_freqs_ (lazily filled from const methods)
    mutable std::map<uint64_t, std::unique_ptr<VkBuf>> rope_freqs_;
};

// ---------------------------------------------------------------------------
// CPU golden references (double accumulation, FP32 inputs/outputs)
// ---------------------------------------------------------------------------
namespace ref {

inline void rmsnorm(const float* x, const float* w, float* y, size_t rows, size_t n, float eps) {
    for (size_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[r * n + i]) * x[r * n + i];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        for (size_t i = 0; i < n; ++i) y[r * n + i] = static_cast<float>(x[r * n + i] * inv * w[i]);
    }
}

inline void silu_mul(const float* g, const float* u, float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(g[i] / (1.0 + std::exp(-static_cast<double>(g[i]))) * u[i]);
}

inline void gelu_mul(const float* g, const float* u, float* out, size_t n) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(g[i]);
        const double t = std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x));
        out[i] = static_cast<float>(0.5 * x * (1.0 + t) * static_cast<double>(u[i]));
    }
}

// Exact golden: angle = pos * theta^(-2i/hd) entirely in double.
inline void rope(float* x, size_t pos, size_t head_dim, size_t num_heads, float theta) {
    const size_t half = head_dim / 2;
    for (size_t h = 0; h < num_heads; ++h) {
        for (size_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(pos) *
                               std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
            const double c = std::cos(ang), s = std::sin(ang);
            float* p = x + h * head_dim;
            const double x0 = p[i], x1 = p[i + half];
            p[i] = static_cast<float>(x0 * c - x1 * s);
            p[i + half] = static_cast<float>(x0 * s + x1 * c);
        }
    }
}

inline void gemv(const float* W, const float* x, float* y, size_t M, size_t K, bool accumulate = false) {
    for (size_t r = 0; r < M; ++r) {
        double acc = 0.0;
        const float* w = W + r * K;
        for (size_t k = 0; k < K; ++k) acc += static_cast<double>(w[k]) * x[k];
        y[r] = static_cast<float>(acc + (accumulate ? y[r] : 0.0));
    }
}

// Exact golden straight from the raw GGUF Q4 bytes: every weight ((q - 8) * d or q * d + m with the
// fp16 d/m decoded exactly) and every product/sum in double.
inline void gemv_gguf_q4(GgufQ4 f, const uint8_t* q, const float* x, float* y, size_t M, size_t K,
                         bool accumulate = false) {
    const size_t nb = K / kQ4Block, bb = gguf_block_bytes(f);
    for (size_t r = 0; r < M; ++r) {
        double acc = 0.0;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = q + (r * nb + b) * bb;
            uint16_t dh, mh = 0;
            std::memcpy(&dh, blk, 2);
            if (f == GgufQ4::Q4_1) std::memcpy(&mh, blk + 2, 2);
            const double d = fp16_to_f32(dh), m = fp16_to_f32(mh);
            const uint8_t* qs = blk + (f == GgufQ4::Q4_0 ? 2 : 4);
            const float* xb = x + b * kQ4Block;
            for (uint32_t j = 0; j < 16; ++j) {
                const double q0 = qs[j] & 0xF, q1 = qs[j] >> 4;
                const double w0 = f == GgufQ4::Q4_0 ? (q0 - 8.0) * d : q0 * d + m;
                const double w1 = f == GgufQ4::Q4_0 ? (q1 - 8.0) * d : q1 * d + m;
                acc += w0 * xb[j] + w1 * xb[j + 16];
            }
        }
        y[r] = static_cast<float>(acc + (accumulate ? y[r] : 0.0));
    }
}

inline void softmax(const float* x, float* y, size_t rows, size_t n) {
    for (size_t r = 0; r < rows; ++r) {
        double mx = -1e300;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(x[r * n + i]));
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) s += std::exp(x[r * n + i] - mx);
        for (size_t i = 0; i < n; ++i) y[r * n + i] = static_cast<float>(std::exp(x[r * n + i] - mx) / s);
    }
}

inline void attn_decode(const float* q, const float* K, const float* V, float* O, size_t seq_len, size_t n_heads,
                        size_t n_kv, size_t D, float scale) {
    const size_t group = n_heads / n_kv;
    std::vector<double> sc(seq_len);
    for (size_t h = 0; h < n_heads; ++h) {
        const size_t kvh = h / group;
        double mx = -1e300;
        for (size_t s = 0; s < seq_len; ++s) {
            double d = 0.0;
            const float* k = K + (s * n_kv + kvh) * D;
            for (size_t i = 0; i < D; ++i) d += static_cast<double>(q[h * D + i]) * scale * k[i];
            sc[s] = d;
            mx = std::max(mx, d);
        }
        double l = 0.0;
        for (size_t s = 0; s < seq_len; ++s) {
            sc[s] = std::exp(sc[s] - mx);
            l += sc[s];
        }
        for (size_t i = 0; i < D; ++i) {
            double acc = 0.0;
            for (size_t s = 0; s < seq_len; ++s) acc += sc[s] * V[(s * n_kv + kvh) * D + i];
            O[h * D + i] = static_cast<float>(acc / l);
        }
    }
}

}  // namespace ref

// Error metric used by all parity checks: |got - ref| / max(1, |ref|)
// (absolute error for |ref| <= 1, relative error above). NaN/Inf count as +inf.
inline double max_err(const float* got, const float* want, size_t n, size_t* worst = nullptr) {
    double m = 0.0;
    size_t wi = 0;
    for (size_t i = 0; i < n; ++i) {
        double e = std::isfinite(got[i]) ? std::fabs(static_cast<double>(got[i]) - want[i]) / std::max(1.0, std::fabs(static_cast<double>(want[i])))
                                         : INFINITY;
        if (e > m || (std::isinf(e) && !std::isinf(m))) {
            m = e;
            wi = i;
        }
    }
    if (worst) *worst = wi;
    return m;
}

// Tiny deterministic PRNG (splitmix64 -> uniform floats); fast enough for ~10^8 weights.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    void fill(std::vector<float>& v, float lo, float hi) {
        for (auto& x : v) x = uniform(lo, hi);
    }
};

// ---------------------------------------------------------------------------
// Single-token decoder block benchmark
// ---------------------------------------------------------------------------
struct BlockShape {
    std::string name;
    uint32_t hidden, n_heads, n_kv_heads, head_dim, ffn, ctx;
    float eps = 1e-5f, theta = 500000.0f;

    static BlockShape llama_1b() { return {"llama-1b", 2048, 32, 8, 64, 8192, 1024}; }    // Llama-3.2-1B dims
    static BlockShape llama_8b() { return {"llama-8b", 4096, 32, 8, 128, 14336, 1024}; }  // Llama-3-8B dims
    static BlockShape tiny() { return {"tiny", 256, 8, 2, 32, 512, 64}; }

    uint64_t q_dim() const { return uint64_t(n_heads) * head_dim; }
    uint64_t kv_dim() const { return uint64_t(n_kv_heads) * head_dim; }
    uint64_t weight_elems() const {
        return q_dim() * hidden + 2 * kv_dim() * hidden + hidden * q_dim() + 3ull * ffn * hidden;
    }
    uint64_t largest_matrix_bytes() const { return uint64_t(ffn) * hidden * 4; }
};

// Weight storage of the benchmarked block: FP32, repacked Q4_0 (f32 scale, 20 B), or native GGUF
// Q4_0 (18 B) / Q4_1 (20 B) tensors consumed as-is.
enum class WeightFormat { F32, Q4_0, GGUF_Q4_0, GGUF_Q4_1 };

inline const char* weight_format_name(WeightFormat f) {
    switch (f) {
        case WeightFormat::F32: return "FP32";
        case WeightFormat::Q4_0: return "Q4_0";
        case WeightFormat::GGUF_Q4_0: return "GGUF-Q4_0(18B)";
        default: return "GGUF-Q4_1(20B)";
    }
}

struct BlockResult {
    WeightFormat fmt = WeightFormat::F32;
    bool verified = false;
    double max_err = 0.0;          // GPU block output vs CPU golden (dequantized weights for Q4 formats)
    double ms_gpu = -1.0;          // per layer, GPU timestamps (median)
    double ms_wall = 0.0;          // per layer, host wall clock incl. submit (median)
    double bytes = 0.0;            // bytes streamed per layer (weights + KV cache + activations)
    double gbps = 0.0;             // bytes / best-available time
    uint32_t dispatches = 0;       // dispatches per layer
};

// Runs RMSNorm -> Q/K/V GEMV (K,V written straight into the KV-cache slot) -> RoPE(q,k) -> GQA decode
// attention over ctx positions -> O-proj (+residual) -> RMSNorm -> gate/up GEMV -> SiLU*up -> down GEMV
// (+residual), with `fmt` weights. Verifies one layer against the CPU golden reference, then times
// `layers_per_submit` layers per command buffer over `iters` submissions.
inline BlockResult bench_transformer_block(VkContext& ctx, const VkKernels& k, const BlockShape& S, WeightFormat fmt,
                                           int iters, uint32_t layers_per_submit = 8, uint64_t seed = 1234) {
    const DeviceInfo& di = ctx.info();
    const uint64_t H = S.hidden, QD = S.q_dim(), KVD = S.kv_dim(), F = S.ffn;
    const uint32_t pos = S.ctx - 1;
    if ((KVD * 4 * pos) % di.min_storage_offset_align) throw std::runtime_error("KV slot offset misaligned for device");
    BlockResult res;
    res.fmt = fmt;
    Rng rng(seed);

    struct Mat {
        uint64_t M, K;
        float scale;
        std::vector<float> w;
        VkBuf buf;
    };
    // Residual-branch projections are down-scaled (as in real checkpoints) to keep the stream bounded.
    Mat mats[7] = {{QD, H, 1.0f, {}, {}}, {KVD, H, 1.0f, {}, {}}, {KVD, H, 1.0f, {}, {}}, {H, QD, 0.25f, {}, {}},
                   {F, H, 1.0f, {}, {}},  {F, H, 1.0f, {}, {}},   {H, F, 0.25f, {}, {}}};
    enum { WQ, WK, WV, WO, WG, WU, WD };
    double weight_bytes = 0.0;
    for (auto& m : mats) {
        m.w.resize(m.M * m.K);
        const float a = m.scale * std::sqrt(3.0f / static_cast<float>(m.K));
        rng.fill(m.w, -a, a);
        if (fmt == WeightFormat::Q4_0) {
            std::vector<uint32_t> qw = quantize_q4_0(m.w.data(), m.M, m.K);
            dequantize_q4_0(qw.data(), m.M, m.K, m.w.data());  // CPU golden uses exactly the GPU's weights
            m.buf = VkBuf(ctx, qw.size() * 4);
            m.buf.upload(qw);
            weight_bytes += static_cast<double>(qw.size()) * 4;
        } else if (fmt == WeightFormat::GGUF_Q4_0 || fmt == WeightFormat::GGUF_Q4_1) {
            const GgufQ4 gf = fmt == WeightFormat::GGUF_Q4_0 ? GgufQ4::Q4_0 : GgufQ4::Q4_1;
            std::vector<uint8_t> qb = quantize_gguf_q4(gf, m.w.data(), m.M, m.K);
            dequantize_gguf_q4(gf, qb.data(), m.M, m.K, m.w.data());  // golden = exact GPU weights
            const size_t raw = gguf_q4_bytes(gf, m.M, m.K);
            m.buf = make_gguf_weight_buffer(ctx, qb.data(), raw);
            weight_bytes += static_cast<double>(raw);
        } else {
            m.buf = VkBuf(ctx, m.w.size() * 4);
            m.buf.upload(m.w);
            weight_bytes += static_cast<double>(m.w.size()) * 4;
        }
    }
    std::vector<float> attn_norm(H), ffn_norm(H), hidden0(H), Kc(uint64_t(S.ctx) * KVD), Vc(uint64_t(S.ctx) * KVD);
    rng.fill(attn_norm, 0.8f, 1.2f);
    rng.fill(ffn_norm, 0.8f, 1.2f);
    rng.fill(hidden0, -1.0f, 1.0f);
    rng.fill(Kc, -1.0f, 1.0f);
    rng.fill(Vc, -1.0f, 1.0f);

    VkBuf b_attn_norm(ctx, H * 4), b_ffn_norm(ctx, H * 4), b_hidden0(ctx, H * 4), b_hidden(ctx, H * 4), b_xn(ctx, H * 4),
        b_q(ctx, QD * 4), b_K(ctx, Kc.size() * 4), b_V(ctx, Vc.size() * 4), b_attn(ctx, QD * 4), b_g(ctx, F * 4),
        b_u(ctx, F * 4), b_act(ctx, F * 4);
    b_attn_norm.upload(attn_norm);
    b_ffn_norm.upload(ffn_norm);
    b_hidden0.upload(hidden0);
    b_K.upload(Kc);
    b_V.upload(Vc);
    const BufView kslot(b_K, uint64_t(pos) * KVD * 4, KVD * 4), vslot(b_V, uint64_t(pos) * KVD * 4, KVD * 4);
    const float scale = 1.0f / std::sqrt(static_cast<float>(S.head_dim));

    auto gemv = [&](VkBatch& b, const Mat& m, BufView x, BufView y, bool acc) {
        switch (fmt) {
            case WeightFormat::Q4_0: k.gemv_q4_0(b, m.buf, x, y, m.M, m.K, acc); break;
            case WeightFormat::GGUF_Q4_0: k.gemv_q4_0_gguf(b, m.buf, x, y, m.M, m.K, acc); break;
            case WeightFormat::GGUF_Q4_1: k.gemv_q4_1_gguf(b, m.buf, x, y, m.M, m.K, acc); break;
            default: k.gemv_f32(b, m.buf, x, y, m.M, m.K, acc);
        }
    };
    auto record_layer = [&](VkBatch& b) {
        k.rmsnorm(b, b_hidden, b_attn_norm, b_xn, 1, H, S.eps);
        b.barrier();
        gemv(b, mats[WQ], b_xn, b_q, false);
        gemv(b, mats[WK], b_xn, kslot, false);
        gemv(b, mats[WV], b_xn, vslot, false);
        b.barrier();
        k.rope(b, b_q, pos, S.head_dim, S.n_heads, S.theta);
        k.rope(b, kslot, pos, S.head_dim, S.n_kv_heads, S.theta);
        b.barrier();
        k.attn_decode(b, b_q, b_K, b_V, b_attn, S.ctx, S.n_heads, S.n_kv_heads, S.head_dim, scale);
        b.barrier();
        gemv(b, mats[WO], b_attn, b_hidden, true);
        b.barrier();
        k.rmsnorm(b, b_hidden, b_ffn_norm, b_xn, 1, H, S.eps);
        b.barrier();
        gemv(b, mats[WG], b_xn, b_g, false);
        gemv(b, mats[WU], b_xn, b_u, false);
        b.barrier();
        k.silu_mul(b, b_g, b_u, b_act, F);
        b.barrier();
        gemv(b, mats[WD], b_act, b_hidden, true);
        b.barrier();
    };
    auto reset_hidden = [&](VkBatch& b) { b.copy(b_hidden0, b_hidden, H * 4); };

    // ---- 1 layer: GPU vs CPU golden ----
    {
        VkBatch b(ctx, 64);
        b.begin();
        reset_hidden(b);
        record_layer(b);
        res.dispatches = b.dispatches();
        b.end();
        b.submit_wait();
        std::vector<float> got = b_hidden.download_vec<float>(H);

        std::vector<float> h = hidden0, xn(H), q(QD), att(QD), g(F), u(F), act(F);
        std::vector<float> Kr = Kc, Vr = Vc;
        ref::rmsnorm(h.data(), attn_norm.data(), xn.data(), 1, H, S.eps);
        ref::gemv(mats[WQ].w.data(), xn.data(), q.data(), QD, H);
        ref::gemv(mats[WK].w.data(), xn.data(), Kr.data() + uint64_t(pos) * KVD, KVD, H);
        ref::gemv(mats[WV].w.data(), xn.data(), Vr.data() + uint64_t(pos) * KVD, KVD, H);
        ref::rope(q.data(), pos, S.head_dim, S.n_heads, S.theta);
        ref::rope(Kr.data() + uint64_t(pos) * KVD, pos, S.head_dim, S.n_kv_heads, S.theta);
        ref::attn_decode(q.data(), Kr.data(), Vr.data(), att.data(), S.ctx, S.n_heads, S.n_kv_heads, S.head_dim, scale);
        ref::gemv(mats[WO].w.data(), att.data(), h.data(), H, QD, true);
        ref::rmsnorm(h.data(), ffn_norm.data(), xn.data(), 1, H, S.eps);
        ref::gemv(mats[WG].w.data(), xn.data(), g.data(), F, H);
        ref::gemv(mats[WU].w.data(), xn.data(), u.data(), F, H);
        ref::silu_mul(g.data(), u.data(), act.data(), F);
        ref::gemv(mats[WD].w.data(), act.data(), h.data(), H, F, true);
        res.max_err = max_err(got.data(), h.data(), H);
        res.verified = true;
    }
    for (auto& m : mats) std::vector<float>().swap(m.w);  // free host weights before timing

    // ---- timing: layers_per_submit layers per command buffer ----
    VkBatch b(ctx, 32 * layers_per_submit + 8);
    b.begin();
    reset_hidden(b);
    for (uint32_t l = 0; l < layers_per_submit; ++l) record_layer(b);
    b.end();
    for (int w = 0; w < 2; ++w) b.submit_wait();
    std::vector<double> wall, gpu;
    for (int it = 0; it < std::max(1, iters); ++it) {
        wall.push_back(b.submit_wait());
        if (b.last_gpu_ms() >= 0) gpu.push_back(b.last_gpu_ms());
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    res.ms_wall = median(wall) / layers_per_submit;
    if (!gpu.empty()) res.ms_gpu = median(gpu) / layers_per_submit;
    const double kv_bytes = 2.0 * S.ctx * KVD * 4;
    const double act_bytes = 4.0 * (8 * H + 4 * QD + 4 * F + 4 * KVD);
    res.bytes = weight_bytes + kv_bytes + act_bytes;
    const double t = res.ms_gpu > 0 ? res.ms_gpu : res.ms_wall;
    res.gbps = res.bytes / (t * 1e-3) / 1e9;
    return res;
}

}  // namespace warpgrid::vulkan
