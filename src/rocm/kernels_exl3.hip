#include "rocm/kernels_exl3.hpp"
#include "exl3_math.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {
namespace rocm_exl3 {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define EXL3_IS_GFX11_RDNA3 1
#else
#define EXL3_IS_GFX11_RDNA3 0
#endif

namespace {

typedef _Float16 exl3_f16x16_t __attribute__((ext_vector_type(16)));
typedef float exl3_f32x8_t __attribute__((ext_vector_type(8)));

static constexpr float kInvSqrt128 = 0.08838834764831845f;

static inline void check_hip(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + ctx + ": " + hipGetErrorString(e));
    }
}

static inline void check_hipblas(hipblasStatus_t s, const char* ctx) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("hipBLAS error in ") + ctx + " code=" + std::to_string((int)s));
    }
}

static inline void exl3_hip_alloc(void** ptr, size_t bytes, const char* ctx) {
    int dev = 0;
    int integrated = 0;
    bool is_integrated = (hipGetDevice(&dev) == hipSuccess &&
                          hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess &&
                          integrated != 0);
    if (is_integrated) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            (free_b < bytes || (free_b - bytes) < (1ull << 30))) {
            if (hipMallocManaged(ptr, bytes) == hipSuccess) {
                return;
            }
            *ptr = nullptr;
        }
    }
    hipError_t e = hipMalloc(ptr, bytes);
    if (e != hipSuccess && is_integrated) {
        e = hipMallocManaged(ptr, bytes);
    }
    check_hip(e, ctx);
}

struct Exl3Scratch {
    hipblasHandle_t blas = nullptr;
    uint16_t* w_f16 = nullptr;
    size_t w_f16_elems = 0;
    float* yh_f32 = nullptr;
    size_t yh_f32_elems = 0;
    uint16_t* xh_f16 = nullptr;
    size_t xh_f16_elems = 0;
    float* moe_tmp = nullptr;
    size_t moe_tmp_elems = 0;
    float* splitk_buf = nullptr;
    size_t splitk_elems = 0;
    uint32_t* slot_idx_buf = nullptr;
    size_t slot_idx_elems = 0;
    float* moe_batch_buf = nullptr;
    size_t moe_batch_elems = 0;
    int32_t* moe_active_experts = nullptr;
    size_t moe_active_experts_elems = 0;
    int32_t* moe_active_offsets = nullptr;
    size_t moe_active_offsets_elems = 0;
    int32_t* moe_sorted_slots = nullptr;
    size_t moe_sorted_slots_elems = 0;
    int32_t* moe_sorted_experts = nullptr;
    size_t moe_sorted_experts_elems = 0;
    int32_t* moe_tile_expert = nullptr;
    size_t moe_tile_expert_elems = 0;
    int32_t* moe_tile_start = nullptr;
    size_t moe_tile_start_elems = 0;
    int32_t* moe_tile_count = nullptr;
    size_t moe_tile_count_elems = 0;
    int32_t* moe_tile_meta = nullptr;
    int32_t* moe_num_active = nullptr;
    uint32_t last_compact_kind = 0u;
    const int32_t* last_compact_topk_ids = nullptr;
    uint32_t last_compact_slots = 0u;
    uint32_t last_compact_e_start = 0u;
    uint32_t last_compact_e_count = 0u;
    hipStream_t last_compact_stream = nullptr;
    uint32_t cu_count = 0u;
    int gfx11_wmma = -1;
    uint64_t generation = 1ull;

    void ensure_blas() {
        if (!blas) check_hipblas(hipblasCreate(&blas), "exl3_hipblasCreate");
    }

    uint16_t* ensure_w_f16(size_t elems) {
        if (elems > w_f16_elems) {
            if (w_f16) (void)hipFree(w_f16);
            exl3_hip_alloc(reinterpret_cast<void**>(&w_f16), elems * sizeof(uint16_t), "exl3_w_f16");
            w_f16_elems = elems;
            ++generation;
        }
        return w_f16;
    }

    float* ensure_yh_f32(size_t elems) {
        if (elems > yh_f32_elems) {
            if (yh_f32) (void)hipFree(yh_f32);
            exl3_hip_alloc(reinterpret_cast<void**>(&yh_f32), elems * sizeof(float), "exl3_yh_f32");
            yh_f32_elems = elems;
            ++generation;
        }
        return yh_f32;
    }

    uint16_t* ensure_xh_f16(size_t elems) {
        if (elems > xh_f16_elems) {
            if (xh_f16) (void)hipFree(xh_f16);
            exl3_hip_alloc(reinterpret_cast<void**>(&xh_f16), elems * sizeof(uint16_t), "exl3_xh_f16");
            xh_f16_elems = elems;
            ++generation;
        }
        return xh_f16;
    }

    float* ensure_moe_tmp(size_t elems) {
        if (elems > moe_tmp_elems) {
            if (moe_tmp) (void)hipFree(moe_tmp);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_tmp), elems * sizeof(float), "exl3_moe_tmp");
            moe_tmp_elems = elems;
            ++generation;
        }
        return moe_tmp;
    }

    float* ensure_splitk(size_t elems) {
        if (elems > splitk_elems) {
            if (splitk_buf) (void)hipFree(splitk_buf);
            exl3_hip_alloc(reinterpret_cast<void**>(&splitk_buf), elems * sizeof(float), "exl3_splitk");
            splitk_elems = elems;
            ++generation;
        }
        return splitk_buf;
    }

    uint32_t* ensure_slot_idx(size_t elems) {
        if (elems > slot_idx_elems) {
            if (slot_idx_buf) (void)hipFree(slot_idx_buf);
            exl3_hip_alloc(reinterpret_cast<void**>(&slot_idx_buf), elems * sizeof(uint32_t), "exl3_slot_idx");
            slot_idx_elems = elems;
            ++generation;
        }
        return slot_idx_buf;
    }

    float* ensure_moe_batch(size_t elems) {
        if (elems > moe_batch_elems) {
            if (moe_batch_buf) (void)hipFree(moe_batch_buf);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_batch_buf), elems * sizeof(float), "exl3_moe_batch");
            moe_batch_elems = elems;
            ++generation;
        }
        return moe_batch_buf;
    }

    void ensure_moe_compact(size_t e_count, size_t slots) {
        bool grew = false;
        if (e_count > moe_active_experts_elems) {
            if (moe_active_experts) (void)hipFree(moe_active_experts);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_active_experts), e_count * sizeof(int32_t), "exl3_moe_active_experts");
            moe_active_experts_elems = e_count;
            ++generation;
            grew = true;
        }
        if (e_count + 1u > moe_active_offsets_elems) {
            if (moe_active_offsets) (void)hipFree(moe_active_offsets);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_active_offsets), (e_count + 1u) * sizeof(int32_t), "exl3_moe_active_offsets");
            moe_active_offsets_elems = e_count + 1u;
            ++generation;
            grew = true;
        }
        if (slots > moe_sorted_slots_elems) {
            if (moe_sorted_slots) (void)hipFree(moe_sorted_slots);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_sorted_slots), slots * sizeof(int32_t), "exl3_moe_sorted_slots");
            moe_sorted_slots_elems = slots;
            ++generation;
            grew = true;
        }
        if (!moe_num_active) {
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_num_active), sizeof(int32_t), "exl3_moe_num_active");
            ++generation;
            grew = true;
        }
        if (grew) last_compact_kind = 0u;
    }

    void ensure_moe_tiles(size_t slots, size_t max_tiles) {
        bool grew = false;
        if (slots > moe_sorted_slots_elems) {
            if (moe_sorted_slots) (void)hipFree(moe_sorted_slots);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_sorted_slots), slots * sizeof(int32_t), "exl3_moe_sorted_slots");
            moe_sorted_slots_elems = slots;
            ++generation;
            grew = true;
        }
        if (slots > moe_sorted_experts_elems) {
            if (moe_sorted_experts) (void)hipFree(moe_sorted_experts);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_sorted_experts), slots * sizeof(int32_t), "exl3_moe_sorted_experts");
            moe_sorted_experts_elems = slots;
            ++generation;
            grew = true;
        }
        if (max_tiles > moe_tile_expert_elems) {
            if (moe_tile_expert) (void)hipFree(moe_tile_expert);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_tile_expert), max_tiles * sizeof(int32_t), "exl3_moe_tile_expert");
            moe_tile_expert_elems = max_tiles;
            ++generation;
            grew = true;
        }
        if (max_tiles > moe_tile_start_elems) {
            if (moe_tile_start) (void)hipFree(moe_tile_start);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_tile_start), max_tiles * sizeof(int32_t), "exl3_moe_tile_start");
            moe_tile_start_elems = max_tiles;
            ++generation;
            grew = true;
        }
        if (max_tiles > moe_tile_count_elems) {
            if (moe_tile_count) (void)hipFree(moe_tile_count);
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_tile_count), max_tiles * sizeof(int32_t), "exl3_moe_tile_count");
            moe_tile_count_elems = max_tiles;
            ++generation;
            grew = true;
        }
        if (!moe_tile_meta) {
            exl3_hip_alloc(reinterpret_cast<void**>(&moe_tile_meta), 2u * sizeof(int32_t), "exl3_moe_tile_meta");
            ++generation;
            grew = true;
        }
        if (grew) last_compact_kind = 0u;
    }

    uint32_t get_cu_count(int dev) {
        if (cu_count == 0u) {
            int cu = 0;
            if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cu > 0) {
                cu_count = (uint32_t)cu;
            }
        }
        return cu_count;
    }

    bool is_gfx11_wmma(int dev) {
        if (gfx11_wmma < 0) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                gfx11_wmma = (prop.warpSize == 32 &&
                              prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
                              prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
                              prop.gcnArchName[4] == '1') ? 1 : 0;
            } else {
                gfx11_wmma = 0;
            }
        }
        return gfx11_wmma == 1;
    }

    void release() {
        if (w_f16) { (void)hipFree(w_f16); w_f16 = nullptr; w_f16_elems = 0; }
        if (yh_f32) { (void)hipFree(yh_f32); yh_f32 = nullptr; yh_f32_elems = 0; }
        if (xh_f16) { (void)hipFree(xh_f16); xh_f16 = nullptr; xh_f16_elems = 0; }
        if (moe_tmp) { (void)hipFree(moe_tmp); moe_tmp = nullptr; moe_tmp_elems = 0; }
        if (splitk_buf) { (void)hipFree(splitk_buf); splitk_buf = nullptr; splitk_elems = 0; }
        if (slot_idx_buf) { (void)hipFree(slot_idx_buf); slot_idx_buf = nullptr; slot_idx_elems = 0; }
        if (moe_batch_buf) { (void)hipFree(moe_batch_buf); moe_batch_buf = nullptr; moe_batch_elems = 0; }
        if (moe_active_experts) { (void)hipFree(moe_active_experts); moe_active_experts = nullptr; moe_active_experts_elems = 0; }
        if (moe_active_offsets) { (void)hipFree(moe_active_offsets); moe_active_offsets = nullptr; moe_active_offsets_elems = 0; }
        if (moe_sorted_slots) { (void)hipFree(moe_sorted_slots); moe_sorted_slots = nullptr; moe_sorted_slots_elems = 0; }
        if (moe_sorted_experts) { (void)hipFree(moe_sorted_experts); moe_sorted_experts = nullptr; moe_sorted_experts_elems = 0; }
        if (moe_tile_expert) { (void)hipFree(moe_tile_expert); moe_tile_expert = nullptr; moe_tile_expert_elems = 0; }
        if (moe_tile_start) { (void)hipFree(moe_tile_start); moe_tile_start = nullptr; moe_tile_start_elems = 0; }
        if (moe_tile_count) { (void)hipFree(moe_tile_count); moe_tile_count = nullptr; moe_tile_count_elems = 0; }
        if (moe_tile_meta) { (void)hipFree(moe_tile_meta); moe_tile_meta = nullptr; }
        if (moe_num_active) { (void)hipFree(moe_num_active); moe_num_active = nullptr; }
        if (blas) { (void)hipblasDestroy(blas); blas = nullptr; }
        last_compact_kind = 0u;
        last_compact_topk_ids = nullptr;
        last_compact_slots = 0u;
        last_compact_e_start = 0u;
        last_compact_e_count = 0u;
        last_compact_stream = nullptr;
        cu_count = 0u;
        gfx11_wmma = -1;
        ++generation;
    }
};

static std::mutex g_scratch_mu;
static std::unordered_map<int, Exl3Scratch> g_scratch_by_dev;

static Exl3Scratch& get_scratch(int* out_dev = nullptr) {
    int dev = 0;
    (void)hipGetDevice(&dev);
    if (out_dev) *out_dev = dev;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    return g_scratch_by_dev[dev];
}

static inline uint32_t choose_split_k(uint32_t base_blocks, uint32_t tiles_k, uint32_t cu_count) {
    return exl3_choose_rocm_split_k(base_blocks, tiles_k, cu_count);
}

__device__ __forceinline__ void subwarp_fwht128_f4(float& v0, float& v1, float& v2, float& v3, int lane32) {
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
        float p0 = __shfl_xor(v0, s, 32);
        float p1 = __shfl_xor(v1, s, 32);
        float p2 = __shfl_xor(v2, s, 32);
        float p3 = __shfl_xor(v3, s, 32);
        bool neg = (lane32 & s) != 0;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ __half2 decode_mul1_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t sum0, sum1;
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(sum0) : "v"(x0), "s"(0x6400u));
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(sum1) : "v"(x1), "s"(0x6400u));
#else
    uint32_t sum0 = (x0 & 0xffu) + ((x0 >> 8) & 0xffu) + ((x0 >> 16) & 0xffu) + (x0 >> 24) + 0x6400u;
    uint32_t sum1 = (x1 & 0xffu) + ((x1 >> 8) & 0xffu) + ((x1 >> 16) & 0xffu) + (x1 >> 24) + 0x6400u;
#endif
    __half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    __half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    return __hfma2(__halves2half2(__ushort_as_half((uint16_t)sum0), __ushort_as_half((uint16_t)sum1)), k_inv, k_bias);
}

template <int OFF>
__device__ __forceinline__ uint32_t exl3_ext_const_bit(uint32_t u0, uint32_t u1, uint32_t u2) {
    if constexpr (OFF == 0) {
        return u0 >> 16;
    } else if constexpr (OFF <= 16) {
        return (u0 >> (16 - OFF)) & 0xffffu;
    } else if constexpr (OFF < 32) {
        return ((u0 << (OFF - 16)) | (u1 >> (48 - OFF))) & 0xffffu;
    } else if constexpr (OFF == 32) {
        return u1 >> 16;
    } else if constexpr (OFF <= 48) {
        return (u1 >> (48 - OFF)) & 0xffffu;
    } else if constexpr (OFF < 64) {
        return ((u1 << (OFF - 48)) | (u2 >> (80 - OFF))) & 0xffffu;
    } else {
        return (u2 >> (80 - OFF)) & 0xffffu;
    }
}

template <int BITS_X2>
struct Dq8Plan {
    static constexpr uint32_t kNWords = (uint32_t)(BITS_X2 * 4);
    static constexpr int kBaseOff = (257 * BITS_X2) >> 1;
    static constexpr int kO1 = ((258 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO2 = ((259 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO3 = ((260 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO4 = ((261 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO5 = ((262 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO6 = ((263 * BITS_X2) >> 1) - kBaseOff;
    static constexpr int kO7 = ((264 * BITS_X2) >> 1) - kBaseOff;

    uint32_t align;
    uint32_t inv;
    uint32_t w0i;
    uint32_t w1i;
    uint32_t w2i;
    uint32_t w3i;

    __device__ __forceinline__ explicit Dq8Plan(uint32_t lane) {
        uint32_t b0 = (((lane * 8u + 257u) * (uint32_t)BITS_X2) >> 1) - 16u;
        uint32_t i0 = b0 >> 5;
        align = b0 & 31u;
        inv = (32u - align) & 31u;
        w0i = i0 % kNWords;
        w1i = (i0 + 1u) % kNWords;
        w2i = (i0 + 2u) % kNWords;
        w3i = (i0 + 3u) % kNWords;
    }

    __device__ __forceinline__ void load_aligned_u96(const uint32_t* __restrict__ ptr, uint32_t lane,
                                                     uint32_t& u0, uint32_t& u1, uint32_t& u2) const {
        uint32_t a0, a1, a2, a3;
        if constexpr (BITS_X2 <= 8) {
            uint32_t rw0 = (lane < kNWords) ? ptr[lane] : 0u;
            a0 = __shfl(rw0, (int)w0i, 32);
            a1 = __shfl(rw0, (int)w1i, 32);
            a2 = __shfl(rw0, (int)w2i, 32);
            a3 = 0u;
        } else if constexpr (BITS_X2 <= 13) {
            uint32_t rw0 = ptr[lane];
            uint32_t rw1 = (lane + 32u < kNWords) ? ptr[lane + 32u] : 0u;
            uint32_t lo0 = __shfl(rw0, (int)(w0i & 31u), 32);
            uint32_t hi0 = __shfl(rw1, (int)(w0i & 31u), 32);
            uint32_t lo1 = __shfl(rw0, (int)(w1i & 31u), 32);
            uint32_t hi1 = __shfl(rw1, (int)(w1i & 31u), 32);
            uint32_t lo2 = __shfl(rw0, (int)(w2i & 31u), 32);
            uint32_t hi2 = __shfl(rw1, (int)(w2i & 31u), 32);
            a0 = (w0i < 32u) ? lo0 : hi0;
            a1 = (w1i < 32u) ? lo1 : hi1;
            a2 = (w2i < 32u) ? lo2 : hi2;
            a3 = 0u;
        } else {
            uint32_t rw0 = ptr[lane];
            uint32_t rw1 = (lane + 32u < kNWords) ? ptr[lane + 32u] : 0u;
            uint32_t lo0 = __shfl(rw0, (int)(w0i & 31u), 32);
            uint32_t hi0 = __shfl(rw1, (int)(w0i & 31u), 32);
            uint32_t lo1 = __shfl(rw0, (int)(w1i & 31u), 32);
            uint32_t hi1 = __shfl(rw1, (int)(w1i & 31u), 32);
            uint32_t lo2 = __shfl(rw0, (int)(w2i & 31u), 32);
            uint32_t hi2 = __shfl(rw1, (int)(w2i & 31u), 32);
            uint32_t lo3 = __shfl(rw0, (int)(w3i & 31u), 32);
            uint32_t hi3 = __shfl(rw1, (int)(w3i & 31u), 32);
            a0 = (w0i < 32u) ? lo0 : hi0;
            a1 = (w1i < 32u) ? lo1 : hi1;
            a2 = (w2i < 32u) ? lo2 : hi2;
            a3 = (w3i < 32u) ? lo3 : hi3;
        }
        u0 = (align == 0u) ? a0 : ((a0 << align) | (a1 >> inv));
        u1 = (align == 0u) ? a1 : ((a1 << align) | (a2 >> inv));
        u2 = 0u;
        if constexpr (BITS_X2 >= 14) {
            u2 = (align == 0u) ? a2 : ((a2 << align) | (a3 >> inv));
        }
    }

    __device__ __forceinline__ void decode_h2(const uint32_t* __restrict__ ptr, uint32_t lane,
                                              __half2& h01, __half2& h23,
                                              __half2& h45, __half2& h67) const {
        uint32_t u0, u1, u2;
        load_aligned_u96(ptr, lane, u0, u1, u2);
        h01 = decode_mul1_pair(u0 >> 16, exl3_ext_const_bit<kO1>(u0, u1, u2));
        h23 = decode_mul1_pair(exl3_ext_const_bit<kO2>(u0, u1, u2), exl3_ext_const_bit<kO3>(u0, u1, u2));
        h45 = decode_mul1_pair(exl3_ext_const_bit<kO4>(u0, u1, u2), exl3_ext_const_bit<kO5>(u0, u1, u2));
        h67 = decode_mul1_pair(exl3_ext_const_bit<kO6>(u0, u1, u2), exl3_ext_const_bit<kO7>(u0, u1, u2));
    }

    __device__ __forceinline__ void decode_dot_f4(const uint32_t* __restrict__ ptr, uint32_t lane,
                                                  float2 x01, float2 x23,
                                                  float& acc0, float& acc1) const {
        uint32_t u0, u1, u2;
        load_aligned_u96(ptr, lane, u0, u1, u2);
        float2 f01 = __half22float2(decode_mul1_pair(u0 >> 16, exl3_ext_const_bit<kO1>(u0, u1, u2)));
        float2 f23 = __half22float2(decode_mul1_pair(exl3_ext_const_bit<kO2>(u0, u1, u2), exl3_ext_const_bit<kO3>(u0, u1, u2)));
        acc0 = fmaf(x01.x, f01.x, acc0);
        acc0 = fmaf(x01.y, f01.y, acc0);
        acc0 = fmaf(x23.x, f23.x, acc0);
        acc0 = fmaf(x23.y, f23.y, acc0);

        f01 = __half22float2(decode_mul1_pair(exl3_ext_const_bit<kO4>(u0, u1, u2), exl3_ext_const_bit<kO5>(u0, u1, u2)));
        f23 = __half22float2(decode_mul1_pair(exl3_ext_const_bit<kO6>(u0, u1, u2), exl3_ext_const_bit<kO7>(u0, u1, u2)));
        acc1 = fmaf(x01.x, f01.x, acc1);
        acc1 = fmaf(x01.y, f01.y, acc1);
        acc1 = fmaf(x23.x, f23.x, acc1);
        acc1 = fmaf(x23.y, f23.y, acc1);
    }

    __device__ __forceinline__ void decode_f4(const uint32_t* __restrict__ ptr, uint32_t lane,
                                              float& d0, float& d1, float& d2, float& d3,
                                              float& e0, float& e1, float& e2, float& e3) const {
        __half2 h01, h23, h45, h67;
        decode_h2(ptr, lane, h01, h23, h45, h67);
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        float2 f45 = __half22float2(h45);
        float2 f67 = __half22float2(h67);
        d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
        e0 = f45.x; e1 = f45.y; e2 = f67.x; e3 = f67.y;
    }
};

__device__ __forceinline__ float4 load_h4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f4_as_h4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_2(float a, float b) {
    return (uint32_t)f32_to_bf16_rn_bits(a) | ((uint32_t)f32_to_bf16_rn_bits(b) << 16);
}

__device__ __forceinline__ void store_f4_as_bf16_4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    uint2 packed;
    packed.x = pack_bf16_2(v0, v1);
    packed.y = pack_bf16_2(v2, v3);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ float4 load_bf16_4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float((raw.x & 0xFFFFu) << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

__device__ __forceinline__ float exl3_clamped_relu2_f32(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    if (scale <= 0.0f) return x * x;
    float c = scale * tanhf(fminf(x / scale, 20.0f));
    uint16_t cb_bits = f32_to_bf16_rn_bits(c);
    float cb = __uint_as_float((uint32_t)cb_bits << 16);
    return cb * cb;
}

template <typename Fn>
static inline void dispatch_bits_x2(uint32_t bits_x2, Fn&& fn) {
    switch (bits_x2) {
        case 2u:  fn.template operator()<2>();  break;
        case 3u:  fn.template operator()<3>();  break;
        case 4u:  fn.template operator()<4>();  break;
        case 5u:  fn.template operator()<5>();  break;
        case 6u:  fn.template operator()<6>();  break;
        case 7u:  fn.template operator()<7>();  break;
        case 8u:  fn.template operator()<8>();  break;
        case 9u:  fn.template operator()<9>();  break;
        case 10u: fn.template operator()<10>(); break;
        case 11u: fn.template operator()<11>(); break;
        case 12u: fn.template operator()<12>(); break;
        case 13u: fn.template operator()<13>(); break;
        case 14u: fn.template operator()<14>(); break;
        case 15u: fn.template operator()<15>(); break;
        case 16u: fn.template operator()<16>(); break;
        default:
            throw std::runtime_error("Unsupported ROCm EXL3 bits_x2=" + std::to_string(bits_x2));
    }
}

__global__ void k_hadamard128_pre_f32(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                      float* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + (size_t)m * K + k0) = make_float4(v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_f16(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                      uint16_t* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_dual_f16(const float* __restrict__ x,
                                           const uint16_t* __restrict__ suh_a,
                                           const uint16_t* __restrict__ suh_b,
                                           uint16_t* __restrict__ xh_a,
                                           uint16_t* __restrict__ xh_b,
                                           uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sa = load_h4_as_f4(suh_a + k0);
    float a0 = xv.x * sa.x, a1 = xv.y * sa.y, a2 = xv.z * sa.z, a3 = xv.w * sa.w;
    subwarp_fwht128_f4(a0, a1, a2, a3, (int)lane);
    store_f4_as_h4(xh_a + (size_t)m * K + k0, a0, a1, a2, a3);

    float4 sb = load_h4_as_f4(suh_b + k0);
    float b0 = xv.x * sb.x, b1 = xv.y * sb.y, b2 = xv.z * sb.z, b3 = xv.w * sb.w;
    subwarp_fwht128_f4(b0, b1, b2, b3, (int)lane);
    store_f4_as_h4(xh_b + (size_t)m * K + k0, b0, b1, b2, b3);
}

__global__ void k_hadamard128_pre_grouped_f16(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                              uint16_t* __restrict__ xh, uint32_t M, uint32_t groups, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t g = blockIdx.z;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || g >= groups || k0 >= K) return;
    size_t row_off = ((size_t)m * groups + g) * K + k0;
    float4 xv = *reinterpret_cast<const float4*>(x + row_off);
    float4 sv = load_h4_as_f4(suh + (size_t)g * K + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + ((size_t)g * M + m) * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_bf16_to_f16(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ suh,
                                              uint16_t* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

template <bool DUAL>
__global__ void k_rmsnorm_hadamard128_pre_f16(const float* __restrict__ x,
                                              const float* __restrict__ norm_w,
                                              const uint16_t* __restrict__ suh_a,
                                              const uint16_t* __restrict__ suh_b,
                                              uint16_t* __restrict__ xh_a,
                                              uint16_t* __restrict__ xh_b,
                                              float* __restrict__ out_norm,
                                              uint32_t M, uint32_t K, float eps) {
    uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xp = x + (size_t)m * K;
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_sw = blockDim.x >> 5;
    uint32_t n_blks = K >> 7;

    float ss = 0.0f;
    for (uint32_t blk = sw; blk < n_blks; blk += n_sw) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float partials[32];
    if (lane == 0u) partials[sw] = ss;
    __syncthreads();
    if (sw == 0u) {
        float v = (lane < n_sw) ? partials[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0u) partials[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv = partials[0];

    float* yp = out_norm ? (out_norm + (size_t)m * K) : nullptr;
    uint16_t* xha_p = xh_a + (size_t)m * K;
    uint16_t* xhb_p = DUAL ? (xh_b + (size_t)m * K) : nullptr;

    for (uint32_t blk = sw; blk < n_blks; blk += n_sw) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        float y0 = xv.x * inv, y1 = xv.y * inv, y2 = xv.z * inv, y3 = xv.w * inv;
        if (norm_w) {
            float4 wv = *reinterpret_cast<const float4*>(norm_w + k0);
            y0 *= wv.x; y1 *= wv.y; y2 *= wv.z; y3 *= wv.w;
        }
        if (yp) *reinterpret_cast<float4*>(yp + k0) = make_float4(y0, y1, y2, y3);

        float4 sa = load_h4_as_f4(suh_a + k0);
        float a0 = y0 * sa.x, a1 = y1 * sa.y, a2 = y2 * sa.z, a3 = y3 * sa.w;
        subwarp_fwht128_f4(a0, a1, a2, a3, (int)lane);
        store_f4_as_h4(xha_p + k0, a0, a1, a2, a3);

        if constexpr (DUAL) {
            float4 sb = load_h4_as_f4(suh_b + k0);
            float b0 = y0 * sb.x, b1 = y1 * sb.y, b2 = y2 * sb.z, b3 = y3 * sb.w;
            subwarp_fwht128_f4(b0, b1, b2, b3, (int)lane);
            store_f4_as_h4(xhb_p + k0, b0, b1, b2, b3);
        }
    }
}

template <int BITS_X2>
__global__ void k_exl3_dequant_f16_nk(const uint32_t* __restrict__ trellis,
                                      uint16_t* __restrict__ out_w,
                                      uint32_t N, uint32_t K, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t tile_id = blockIdx.x * (blockDim.x >> 5) + sw;
    if (tile_id >= tiles_k * tiles_n) return;

    uint32_t tk = tile_id / tiles_n;
    uint32_t tn = tile_id - tk * tiles_n;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    size_t tidx = n_major
        ? (((size_t)(tn >> 3) * tiles_k + tk) * 8u + (tn & 7u))
        : ((size_t)tk * tiles_n + tn);

    Dq8Plan<BITS_X2> plan(lane);
    __half2 h01, h23, h45, h67;
    plan.decode_h2(trellis + tidx * tile_words, lane, h01, h23, h45, h67);

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    uint32_t k_base = tk * 16u + r0;
    uint32_t n_base = tn * 16u + c0;

    *reinterpret_cast<uint32_t*>(out_w + (size_t)n_base * K + k_base) = *reinterpret_cast<const uint32_t*>(&h01);
    *reinterpret_cast<uint32_t*>(out_w + (size_t)n_base * K + k_base + 8u) = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint32_t*>(out_w + (size_t)(n_base + 8u) * K + k_base) = *reinterpret_cast<const uint32_t*>(&h45);
    *reinterpret_cast<uint32_t*>(out_w + (size_t)(n_base + 8u) * K + k_base + 8u) = *reinterpret_cast<const uint32_t*>(&h67);
}

template <int BITS_X2, bool BETA_ADD = false, bool TO_BF16 = false>
__global__ void k_exl3_gemv_from_xh_f16(const uint16_t* __restrict__ xh_f16,
                                        const uint32_t* __restrict__ trellis,
                                        const uint16_t* __restrict__ svh,
                                        void* __restrict__ y_raw,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        bool n_major, float clamp_scale) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t m = blockIdx.y;
    if (m >= M) return;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    const uint16_t* xm = xh_f16 + (size_t)m * K;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(trellis + tidx * tile_words, lane, x01, x23, acc0, acc1);
        }
    }

    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    __shared__ float smem_y[128];
    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh + n0);
            float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
            if constexpr (TO_BF16) {
                if (clamp_scale > 0.0f) {
                    o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
                    o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
                    o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
                    o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
                }
                uint16_t* dst = reinterpret_cast<uint16_t*>(y_raw) + (size_t)m * N + n0;
                store_f4_as_bf16_4(dst, o0, o1, o2, o3);
            } else {
                float* dst = reinterpret_cast<float*>(y_raw) + (size_t)m * N + n0;
                if constexpr (BETA_ADD) {
                    float4 prev = *reinterpret_cast<const float4*>(dst);
                    o0 += prev.x; o1 += prev.y; o2 += prev.z; o3 += prev.w;
                }
                *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
            }
        }
    }
}

template <int BITS_X2, int MAX_M, bool TO_BF16>
__global__ void k_exl3_gemv_m_fused(const uint16_t* __restrict__ xh_f16,
                                    const uint32_t* __restrict__ trellis,
                                    const uint16_t* __restrict__ svh,
                                    void* __restrict__ y_raw,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    bool n_major, float clamp_scale) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float a0[MAX_M];
    float a1[MAX_M];
    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }

    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            float d0, d1, d2, d3, e0, e1, e2, e3;
            plan.decode_f4(trellis + tidx * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
            uint32_t k0 = tk * 16u + r0;

            #pragma unroll
            for (int i = 0; i < MAX_M; ++i) {
                if ((uint32_t)i < M) {
                    const uint16_t* xm = xh_f16 + (size_t)i * K + k0;
                    uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm);
                    uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + 8u);
                    float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
                    float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
                    a0[i] = fmaf(x01.x, d0, a0[i]); a0[i] = fmaf(x01.y, d1, a0[i]);
                    a0[i] = fmaf(x23.x, d2, a0[i]); a0[i] = fmaf(x23.y, d3, a0[i]);
                    a1[i] = fmaf(x01.x, e0, a1[i]); a1[i] = fmaf(x01.y, e1, a1[i]);
                    a1[i] = fmaf(x23.x, e2, a1[i]); a1[i] = fmaf(x23.y, e3, a1[i]);
                }
            }
        }
    }

    __shared__ float smem_y[MAX_M][128];
    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        if ((uint32_t)i < M) {
            a0[i] += __shfl_xor(a0[i], 1, 32); a0[i] += __shfl_xor(a0[i], 2, 32);
            a1[i] += __shfl_xor(a1[i], 1, 32); a1[i] += __shfl_xor(a1[i], 2, 32);
            if ((lane & 3u) == 0u) {
                smem_y[i][sw * 16u + c0] = a0[i];
                smem_y[i][sw * 16u + c0 + 8u] = a1[i];
            }
        }
    }
    __syncthreads();

    if (sw < M) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[sw][lane * 4u + 0u];
            float v1 = smem_y[sw][lane * 4u + 1u];
            float v2 = smem_y[sw][lane * 4u + 2u];
            float v3 = smem_y[sw][lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh + n0);
            float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
            if constexpr (TO_BF16) {
                if (clamp_scale > 0.0f) {
                    o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
                    o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
                    o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
                    o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
                }
                store_f4_as_bf16_4(reinterpret_cast<uint16_t*>(y_raw) + (size_t)sw * N + n0, o0, o1, o2, o3);
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_raw) + (size_t)sw * N + n0) =
                    make_float4(o0, o1, o2, o3);
            }
        }
    }
}

template <int BITS_X2>
__global__ void k_exl3_grouped_gemv_fused(const uint16_t* __restrict__ xh_f16,
                                          const uint8_t* __restrict__ trellis_base,
                                          uint32_t group_stride_bytes,
                                          const uint16_t* __restrict__ svh_base,
                                          float* __restrict__ y,
                                          uint32_t M, uint32_t groups, uint32_t N, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t mg = blockIdx.y;
    if (mg >= M * groups) return;
    uint32_t m = mg / groups;
    uint32_t g = mg - m * groups;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)g * group_stride_bytes);
    const uint16_t* xm = xh_f16 + ((size_t)g * M + m) * K;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            float d0, d1, d2, d3, e0, e1, e2, e3;
            plan.decode_f4(trellis + ((size_t)tk * tiles_n + tn) * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            acc0 = fmaf(x01.x, d0, acc0);
            acc0 = fmaf(x01.y, d1, acc0);
            acc0 = fmaf(x23.x, d2, acc0);
            acc0 = fmaf(x23.y, d3, acc0);
            acc1 = fmaf(x01.x, e0, acc1);
            acc1 = fmaf(x01.y, e1, acc1);
            acc1 = fmaf(x23.x, e2, acc1);
            acc1 = fmaf(x23.y, e3, acc1);
        }
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    __shared__ float smem_y[128];
    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh_base + (size_t)g * N + n0);
            *reinterpret_cast<float4*>(y + (size_t)mg * N + n0) =
                make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
        }
    }
}

template <int BITS_X2, int MAX_M>
__global__ void k_exl3_gemv_splitk_part_m(const uint16_t* __restrict__ xh_f16,
                                          const uint32_t* __restrict__ trellis,
                                          float* __restrict__ partial_yh,
                                          uint32_t M, uint32_t N, uint32_t K,
                                          uint32_t split_k, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    if (sk >= split_k) return;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_beg = sk * tk_per;
    uint32_t tk_end = min(tiles_k, tk_beg + tk_per);
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float a0[MAX_M];
    float a1[MAX_M];
    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }

    if (tn < tiles_n) {
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            float d0, d1, d2, d3, e0, e1, e2, e3;
            plan.decode_f4(trellis + tidx * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
            uint32_t k0 = tk * 16u + r0;

            #pragma unroll
            for (int i = 0; i < MAX_M; ++i) {
                if ((uint32_t)i < M) {
                    const uint16_t* xm = xh_f16 + (size_t)i * K + k0;
                    uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm);
                    uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + 8u);
                    float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
                    float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
                    a0[i] = fmaf(x01.x, d0, a0[i]); a0[i] = fmaf(x01.y, d1, a0[i]);
                    a0[i] = fmaf(x23.x, d2, a0[i]); a0[i] = fmaf(x23.y, d3, a0[i]);
                    a1[i] = fmaf(x01.x, e0, a1[i]); a1[i] = fmaf(x01.y, e1, a1[i]);
                    a1[i] = fmaf(x23.x, e2, a1[i]); a1[i] = fmaf(x23.y, e3, a1[i]);
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        if ((uint32_t)i < M) {
            a0[i] += __shfl_xor(a0[i], 1, 32); a0[i] += __shfl_xor(a0[i], 2, 32);
            a1[i] += __shfl_xor(a1[i], 1, 32); a1[i] += __shfl_xor(a1[i], 2, 32);
            if ((lane & 3u) == 0u && tn < tiles_n) {
                size_t base = ((size_t)i * split_k + sk) * N + tn * 16u;
                partial_yh[base + c0] = a0[i];
                partial_yh[base + c0 + 8u] = a1[i];
            }
        }
    }
}

template <int BITS_X2>
__global__ void k_exl3_gemv_splitk_part(const uint16_t* __restrict__ xh_f16,
                                        const uint32_t* __restrict__ trellis,
                                        float* __restrict__ partial_yh,
                                        uint32_t M, uint32_t N, uint32_t K,
                                        uint32_t split_k, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t m = blockIdx.z;
    if (m >= M || sk >= split_k) return;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_beg = sk * tk_per;
    uint32_t tk_end = min(tiles_k, tk_beg + tk_per);
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    const uint16_t* xm = xh_f16 + (size_t)m * K;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(trellis + tidx * tile_words, lane, x01, x23, acc0, acc1);
        }
    }

    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    if ((lane & 3u) == 0u && tn < tiles_n) {
        size_t base = ((size_t)m * split_k + sk) * N + tn * 16u;
        partial_yh[base + c0] = acc0;
        partial_yh[base + c0 + 8u] = acc1;
    }
}

__global__ void k_exl3_repack_n_major(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                                      uint32_t tiles_k, uint32_t tiles_n, uint32_t tile_words) {
    uint32_t tn = blockIdx.x;
    uint32_t tk = blockIdx.y;
    if (tn >= tiles_n || tk >= tiles_k) return;
    uint32_t w = threadIdx.x;
    if (w >= tile_words) return;
    uint32_t n_blk = tn >> 3;
    uint32_t sw = tn & 7u;
    size_t src_tidx = (size_t)tk * tiles_n + tn;
    size_t dst_tidx = ((size_t)n_blk * tiles_k + tk) * 8u + sw;
    dst[dst_tidx * tile_words + w] = src[src_tidx * tile_words + w];
}

template <bool TO_BF16>
__global__ void k_splitk_reduce_fwht128_svh_m1(const float* __restrict__ partial_yh,
                                               const uint16_t* __restrict__ svh,
                                               void* __restrict__ y_raw,
                                               uint32_t N, uint32_t split_k,
                                               float clamp_scale) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk = blockIdx.x;
    uint32_t n0 = blk * 128u + lane * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (n0 < N) {
        for (uint32_t sk = sw; sk < split_k; sk += 8u) {
            float4 pv = *reinterpret_cast<const float4*>(partial_yh + (size_t)sk * N + n0);
            v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
        }
    }
    __shared__ float sm[8][128];
    sm[sw][lane * 4u + 0u] = v0;
    sm[sw][lane * 4u + 1u] = v1;
    sm[sw][lane * 4u + 2u] = v2;
    sm[sw][lane * 4u + 3u] = v3;
    __syncthreads();
    if (sw == 0u && n0 < N) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0 += sm[i][lane * 4u + 0u];
            s1 += sm[i][lane * 4u + 1u];
            s2 += sm[i][lane * 4u + 2u];
            s3 += sm[i][lane * 4u + 3u];
        }
        subwarp_fwht128_f4(s0, s1, s2, s3, (int)lane);
        float4 sv = load_h4_as_f4(svh + n0);
        float o0 = s0 * sv.x, o1 = s1 * sv.y, o2 = s2 * sv.z, o3 = s3 * sv.w;
        if constexpr (TO_BF16) {
            if (clamp_scale > 0.0f) {
                o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
                o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
                o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
                o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
            }
            store_f4_as_bf16_4(reinterpret_cast<uint16_t*>(y_raw) + n0, o0, o1, o2, o3);
        } else {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_raw) + n0) = make_float4(o0, o1, o2, o3);
        }
    }
}

template <bool TO_BF16>
__global__ void k_splitk_reduce_fwht128_svh(const float* __restrict__ partial_yh,
                                            const uint16_t* __restrict__ svh,
                                            void* __restrict__ y_raw,
                                            uint32_t M, uint32_t N, uint32_t split_k,
                                            float clamp_scale) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (m >= M || n0 >= N) return;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint32_t sk = 0; sk < split_k; ++sk) {
        float4 pv = *reinterpret_cast<const float4*>(partial_yh + ((size_t)m * split_k + sk) * N + n0);
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + n0);
    float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
    if constexpr (TO_BF16) {
        if (clamp_scale > 0.0f) {
            o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
            o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
            o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
            o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
        }
        store_f4_as_bf16_4(reinterpret_cast<uint16_t*>(y_raw) + (size_t)m * N + n0, o0, o1, o2, o3);
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_raw) + (size_t)m * N + n0) =
            make_float4(o0, o1, o2, o3);
    }
}

template <int BITS_X2, int MAX_M>
__global__ void k_exl3_grouped_gemv_splitk_part_m(const uint16_t* __restrict__ xh_f16,
                                                  const uint8_t* __restrict__ trellis_base,
                                                  uint32_t group_stride_bytes,
                                                  float* __restrict__ partial_yh,
                                                  uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                                  uint32_t split_k, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t g = blockIdx.z;
    if (g >= groups || sk >= split_k) return;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_beg = sk * tk_per;
    uint32_t tk_end = min(tiles_k, tk_beg + tk_per);
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)g * group_stride_bytes);
    const uint16_t* xg = xh_f16 + (size_t)g * M * K;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float a0[MAX_M];
    float a1[MAX_M];
    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }

    if (tn < tiles_n) {
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            float d0, d1, d2, d3, e0, e1, e2, e3;
            plan.decode_f4(trellis + tidx * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
            uint32_t k0 = tk * 16u + r0;

            #pragma unroll
            for (int i = 0; i < MAX_M; ++i) {
                if ((uint32_t)i < M) {
                    const uint16_t* xm = xg + (size_t)i * K + k0;
                    uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm);
                    uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + 8u);
                    float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
                    float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
                    a0[i] = fmaf(x01.x, d0, a0[i]); a0[i] = fmaf(x01.y, d1, a0[i]);
                    a0[i] = fmaf(x23.x, d2, a0[i]); a0[i] = fmaf(x23.y, d3, a0[i]);
                    a1[i] = fmaf(x01.x, e0, a1[i]); a1[i] = fmaf(x01.y, e1, a1[i]);
                    a1[i] = fmaf(x23.x, e2, a1[i]); a1[i] = fmaf(x23.y, e3, a1[i]);
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        if ((uint32_t)i < M) {
            a0[i] += __shfl_xor(a0[i], 1, 32); a0[i] += __shfl_xor(a0[i], 2, 32);
            a1[i] += __shfl_xor(a1[i], 1, 32); a1[i] += __shfl_xor(a1[i], 2, 32);
            if ((lane & 3u) == 0u && tn < tiles_n) {
                uint32_t mg = (uint32_t)i * groups + g;
                size_t base = ((size_t)mg * split_k + sk) * N + tn * 16u;
                partial_yh[base + c0] = a0[i];
                partial_yh[base + c0 + 8u] = a1[i];
            }
        }
    }
}

template <int BITS_X2>
__global__ void k_exl3_grouped_gemv_splitk_part(const uint16_t* __restrict__ xh_f16,
                                                const uint8_t* __restrict__ trellis_base,
                                                uint32_t group_stride_bytes,
                                                float* __restrict__ partial_yh,
                                                uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                                uint32_t split_k, bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t mg = blockIdx.z;
    if (mg >= M * groups || sk >= split_k) return;
    uint32_t m = mg / groups;
    uint32_t g = mg - m * groups;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_beg = sk * tk_per;
    uint32_t tk_end = min(tiles_k, tk_beg + tk_per);
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)g * group_stride_bytes);
    const uint16_t* xm = xh_f16 + ((size_t)g * M + m) * K;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(trellis + tidx * tile_words, lane, x01, x23, acc0, acc1);
        }
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);
    if ((lane & 3u) == 0u && tn < tiles_n) {
        size_t base = ((size_t)mg * split_k + sk) * N + tn * 16u;
        partial_yh[base + c0] = acc0;
        partial_yh[base + c0 + 8u] = acc1;
    }
}

__global__ void k_grouped_splitk_reduce_fwht128_svh(const float* __restrict__ partial_yh,
                                                    const uint16_t* __restrict__ svh,
                                                    float* __restrict__ y,
                                                    uint32_t M, uint32_t groups, uint32_t N, uint32_t split_k) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t mg = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (mg >= M * groups || n0 >= N) return;
    uint32_t g = mg % groups;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint32_t sk = 0; sk < split_k; ++sk) {
        float4 pv = *reinterpret_cast<const float4*>(partial_yh + ((size_t)mg * split_k + sk) * N + n0);
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + (size_t)g * N + n0);
    *reinterpret_cast<float4*>(y + (size_t)mg * N + n0) =
        make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
}

__global__ void k_hadamard128_post_svh_strided(const float* __restrict__ yh,
                                               const uint16_t* __restrict__ svh,
                                               float* __restrict__ out_y,
                                               uint32_t M, uint32_t N,
                                               uint32_t out_row_stride, uint32_t out_col_off) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (m >= M || n0 >= N) return;
    float4 yv = *reinterpret_cast<const float4*>(yh + (size_t)m * N + n0);
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + n0);
    *reinterpret_cast<float4*>(out_y + (size_t)m * out_row_stride + out_col_off + n0) =
        make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
}

template <bool TO_BF16, bool BETA_ADD>
__global__ void k_hadamard128_post_svh(const float* __restrict__ yh,
                                       const uint16_t* __restrict__ svh,
                                       void* __restrict__ out_raw,
                                       uint32_t M, uint32_t N) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (m >= M || n0 >= N) return;
    float4 yv = *reinterpret_cast<const float4*>(yh + (size_t)m * N + n0);
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + n0);
    v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
    if constexpr (TO_BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_raw) + (size_t)m * N + n0;
        if constexpr (BETA_ADD) {
            float4 prev = load_bf16_4_as_f4(dst);
            v0 += prev.x; v1 += prev.y; v2 += prev.z; v3 += prev.w;
        }
        store_f4_as_bf16_4(dst, v0, v1, v2, v3);
    } else {
        float* dst = reinterpret_cast<float*>(out_raw) + (size_t)m * N + n0;
        if constexpr (BETA_ADD) {
            float4 prev = *reinterpret_cast<const float4*>(dst);
            v0 += prev.x; v1 += prev.y; v2 += prev.z; v3 += prev.w;
        }
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

__global__ void k_exl3_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, uint32_t n, float clamp) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_moe_gather_pre_f16(const float* __restrict__ x,
                                     const uint16_t* __restrict__ suh,
                                     const int32_t* __restrict__ topk_ids,
                                     uint16_t* __restrict__ xh_f16,
                                     uint32_t T, uint32_t top_k, uint32_t K,
                                     uint32_t e_start, uint32_t e_count,
                                     bool x_per_slot,
                                     const uint32_t* __restrict__ exp_inter = nullptr,
                                     const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t K_e = exp_inter ? exp_inter[le] : K;
    if (k0 >= K_e) return;
    uint64_t inter_off = exp_inter_offsets ? exp_inter_offsets[le] : ((uint64_t)le * K);
    uint32_t t = slot / top_k;
    const float* xm = x_per_slot ? (x + (size_t)slot * K + k0) : (x + (size_t)t * K + k0);
    float4 xv = *reinterpret_cast<const float4*>(xm);
    float4 sv = load_h4_as_f4(suh + (size_t)inter_off + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh_f16 + (size_t)slot * K + k0, v0, v1, v2, v3);
}

__global__ void k_moe_gather_dual_pre_f16(const float* __restrict__ x,
                                          const uint16_t* __restrict__ gate_suh,
                                          const uint16_t* __restrict__ up_suh,
                                          const int32_t* __restrict__ topk_ids,
                                          uint16_t* __restrict__ xh_g,
                                          uint16_t* __restrict__ xh_u,
                                          uint32_t T, uint32_t top_k, uint32_t K,
                                          uint32_t e_start, uint32_t e_count) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * K + k0);

    float4 sg = load_h4_as_f4(gate_suh + (size_t)le * K + k0);
    float g0 = xv.x * sg.x, g1 = xv.y * sg.y, g2 = xv.z * sg.z, g3 = xv.w * sg.w;
    subwarp_fwht128_f4(g0, g1, g2, g3, (int)lane);
    store_f4_as_h4(xh_g + (size_t)slot * K + k0, g0, g1, g2, g3);

    float4 su = load_h4_as_f4(up_suh + (size_t)le * K + k0);
    float u0 = xv.x * su.x, u1 = xv.y * su.y, u2 = xv.z * su.z, u3 = xv.w * su.w;
    subwarp_fwht128_f4(u0, u1, u2, u3, (int)lane);
    store_f4_as_h4(xh_u + (size_t)slot * K + k0, u0, u1, u2, u3);
}

template <int BITS_X2>
__device__ __forceinline__ void moe_gemv_splitk_body(const uint16_t* __restrict__ xm,
                                                     const uint32_t* __restrict__ trellis,
                                                     float* __restrict__ partial_yh,
                                                     uint32_t slot, uint32_t n_blk, uint32_t sk,
                                                     uint32_t sw, uint32_t lane,
                                                     uint32_t N, uint32_t K, uint32_t split_k,
                                                     bool n_major, uint32_t partial_N_stride = 0u) {
    const uint32_t out_N = (partial_N_stride > 0u) ? partial_N_stride : N;
    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_beg = sk * tk_per;
    uint32_t tk_end = min(tiles_k, tk_beg + tk_per);
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(trellis + tidx * tile_words, lane, x01, x23, acc0, acc1);
        }
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    if ((lane & 3u) == 0u && tn < tiles_n) {
        size_t base = ((size_t)slot * split_k + sk) * out_N + tn * 16u;
        partial_yh[base + c0] = acc0;
        partial_yh[base + c0 + 8u] = acc1;
    }
}

template <int BITS_X2, bool APPLY_RELU2>
__device__ __forceinline__ void moe_gemv_fused_body(const uint16_t* __restrict__ xm,
                                                    const uint32_t* __restrict__ trellis,
                                                    const uint16_t* __restrict__ svh,
                                                    float* __restrict__ y_out,
                                                    float* smem_y,
                                                    uint32_t slot, uint32_t n_blk,
                                                    uint32_t sw, uint32_t lane,
                                                    uint32_t N, uint32_t K,
                                                    bool n_major, float clamp_scale,
                                                    uint32_t out_N_stride = 0u) {
    const uint32_t out_N = (out_N_stride > 0u) ? out_N_stride : N;
    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tn < tiles_n) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            size_t tidx = n_major
                ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                : ((size_t)tk * tiles_n + tn);
            uint32_t k0 = tk * 16u + r0;
            uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm + k0);
            uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + k0 + 8u);
            float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(trellis + tidx * tile_words, lane, x01, x23, acc0, acc1);
        }
    }
    acc0 += __shfl_xor(acc0, 1, 32);
    acc0 += __shfl_xor(acc0, 2, 32);
    acc1 += __shfl_xor(acc1, 1, 32);
    acc1 += __shfl_xor(acc1, 2, 32);

    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float4 sv = load_h4_as_f4(svh + n0);
            float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
            if constexpr (APPLY_RELU2) {
                o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
                o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
                o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
                o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
            }
            *reinterpret_cast<float4*>(y_out + (size_t)slot * out_N + n0) = make_float4(o0, o1, o2, o3);
        }
    }
}

template <int BITS_X2, bool APPLY_RELU2>
__global__ void k_exl3_moe_gemv_fused(const uint16_t* __restrict__ xh_f16,
                                      const uint8_t* __restrict__ trellis_base,
                                      uint32_t expert_stride_bytes,
                                      const uint16_t* __restrict__ svh_base,
                                      const int32_t* __restrict__ topk_ids,
                                      float* __restrict__ y_out,
                                      uint32_t slots, uint32_t N, uint32_t K,
                                      uint32_t e_start, uint32_t e_count,
                                      bool n_major, float clamp_scale) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    __shared__ float smem_y[128];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)le * expert_stride_bytes);
    const uint16_t* xm = xh_f16 + (size_t)slot * K;
    const uint16_t* svh = svh_base + (size_t)le * N;
    moe_gemv_fused_body<BITS_X2, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N, K, n_major, clamp_scale);
}

template <bool APPLY_RELU2>
__global__ void k_exl3_moe_gemv_fused_mixed(const uint16_t* __restrict__ xh_f16,
                                            const uint8_t* __restrict__ trellis_base,
                                            const uint8_t* __restrict__ exp_bits_x2,
                                            const uint64_t* __restrict__ exp_offsets,
                                            const uint16_t* __restrict__ svh_base,
                                            const int32_t* __restrict__ topk_ids,
                                            float* __restrict__ y_out,
                                            uint32_t slots, uint32_t N, uint32_t K,
                                            uint32_t e_start, uint32_t e_count,
                                            bool n_major, float clamp_scale,
                                            const uint32_t* __restrict__ exp_inter = nullptr,
                                            const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    const uint32_t N_e = (APPLY_RELU2 && exp_inter) ? exp_inter[le] : N;
    const uint32_t K_e = (!APPLY_RELU2 && exp_inter) ? exp_inter[le] : K;
    if (n_blk * 128u >= N_e) return;
    __shared__ float smem_y[128];
    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)exp_offsets[le]);
    const uint16_t* xm = xh_f16 + (size_t)slot * K;
    const uint64_t svh_off = (APPLY_RELU2 && exp_inter_offsets) ? exp_inter_offsets[le] : ((uint64_t)le * N);
    const uint16_t* svh = svh_base + (size_t)svh_off;
    switch (bx2) {
        case 2u:  moe_gemv_fused_body<2, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 3u:  moe_gemv_fused_body<3, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 4u:  moe_gemv_fused_body<4, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 5u:  moe_gemv_fused_body<5, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 6u:  moe_gemv_fused_body<6, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 7u:  moe_gemv_fused_body<7, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 8u:  moe_gemv_fused_body<8, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 9u:  moe_gemv_fused_body<9, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N);  break;
        case 10u: moe_gemv_fused_body<10, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 11u: moe_gemv_fused_body<11, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 12u: moe_gemv_fused_body<12, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 13u: moe_gemv_fused_body<13, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 14u: moe_gemv_fused_body<14, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 15u: moe_gemv_fused_body<15, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        case 16u: moe_gemv_fused_body<16, APPLY_RELU2>(xm, trellis, svh, y_out, smem_y, slot, n_blk, sw, lane, N_e, K_e, n_major, clamp_scale, N); break;
        default: break;
    }
}

__global__ void k_exl3_moe_group_compact(const int32_t* __restrict__ topk_ids,
                                         int32_t* __restrict__ active_experts,
                                         int32_t* __restrict__ active_offsets,
                                         int32_t* __restrict__ sorted_slots,
                                         int32_t* __restrict__ num_active,
                                         uint32_t slots, uint32_t e_start, uint32_t e_count) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    for (uint32_t e = threadIdx.x; e < e_count; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            atomicAdd(&s_counts[(uint32_t)e - e_start], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        int32_t acc = 0;
        int32_t na = 0;
        for (uint32_t le = 0; le < e_count; ++le) {
            int32_t c = s_counts[le];
            if (c > 0) {
                active_experts[na] = (int32_t)le;
                active_offsets[na] = acc;
                s_cursor[le] = acc;
                acc += c;
                ++na;
            }
        }
        active_offsets[na] = acc;
        num_active[0] = na;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            int32_t pos = atomicAdd(&s_cursor[(uint32_t)e - e_start], 1);
            sorted_slots[pos] = (int32_t)s;
        }
    }
}

template <int BITS_X2, bool APPLY_RELU2>
__device__ __forceinline__ void moe_grouped_active_body(const uint16_t* __restrict__ xh_f16,
                                                        const int32_t* __restrict__ sorted_slots,
                                                        const uint32_t* __restrict__ trellis,
                                                        const uint16_t* __restrict__ svh,
                                                        float* __restrict__ y_out,
                                                        float* smem_y,
                                                        uint32_t start, uint32_t count,
                                                        uint32_t n_blk, uint32_t sw, uint32_t lane,
                                                        uint32_t N, uint32_t K,
                                                        bool n_major, float clamp_scale,
                                                        uint32_t out_N_stride = 0u,
                                                        uint32_t xh_K_stride = 0u) {
    const uint32_t out_N = (out_N_stride > 0u) ? out_N_stride : N;
    const uint32_t xh_K = (xh_K_stride > 0u) ? xh_K_stride : K;
    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    Dq8Plan<BITS_X2> plan(lane);

    for (uint32_t m_off = 0u; m_off < count; m_off += 4u) {
        uint32_t tile_m = min(4u, count - m_off);
        uint32_t s0 = (uint32_t)sorted_slots[start + m_off + 0u];
        uint32_t s1 = (tile_m > 1u) ? (uint32_t)sorted_slots[start + m_off + 1u] : s0;
        uint32_t s2 = (tile_m > 2u) ? (uint32_t)sorted_slots[start + m_off + 2u] : s0;
        uint32_t s3 = (tile_m > 3u) ? (uint32_t)sorted_slots[start + m_off + 3u] : s0;

        float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

        if (tn < tiles_n) {
            const uint16_t* xm0 = xh_f16 + (size_t)s0 * xh_K + r0;
            if (tile_m == 1u) {
                for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                    size_t tidx = n_major
                        ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                        : ((size_t)tk * tiles_n + tn);
                    float d0, d1, d2, d3, e0, e1, e2, e3;
                    plan.decode_f4(trellis + tidx * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
                    uint32_t kb = tk * 16u;
                    uint32_t rl = *reinterpret_cast<const uint32_t*>(xm0 + kb);
                    uint32_t rh = *reinterpret_cast<const uint32_t*>(xm0 + kb + 8u);
                    float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&rl));
                    float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&rh));
                    lo0 = fmaf(x01.x, d0, lo0); lo0 = fmaf(x01.y, d1, lo0);
                    lo0 = fmaf(x23.x, d2, lo0); lo0 = fmaf(x23.y, d3, lo0);
                    hi0 = fmaf(x01.x, e0, hi0); hi0 = fmaf(x01.y, e1, hi0);
                    hi0 = fmaf(x23.x, e2, hi0); hi0 = fmaf(x23.y, e3, hi0);
                }
            } else {
                const uint16_t* xm1 = xh_f16 + (size_t)s1 * xh_K + r0;
                const uint16_t* xm2 = xh_f16 + (size_t)s2 * xh_K + r0;
                const uint16_t* xm3 = xh_f16 + (size_t)s3 * xh_K + r0;
                for (uint32_t tk = 0; tk < tiles_k; ++tk) {
                    size_t tidx = n_major
                        ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
                        : ((size_t)tk * tiles_n + tn);
                    float d0, d1, d2, d3, e0, e1, e2, e3;
                    plan.decode_f4(trellis + tidx * tile_words, lane, d0, d1, d2, d3, e0, e1, e2, e3);
                    uint32_t kb = tk * 16u;
                    auto acc_slot = [&](const uint16_t* xm, float& rlo, float& rhi) {
                        uint32_t rl = *reinterpret_cast<const uint32_t*>(xm + kb);
                        uint32_t rh = *reinterpret_cast<const uint32_t*>(xm + kb + 8u);
                        float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&rl));
                        float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&rh));
                        rlo = fmaf(x01.x, d0, rlo); rlo = fmaf(x01.y, d1, rlo);
                        rlo = fmaf(x23.x, d2, rlo); rlo = fmaf(x23.y, d3, rlo);
                        rhi = fmaf(x01.x, e0, rhi); rhi = fmaf(x01.y, e1, rhi);
                        rhi = fmaf(x23.x, e2, rhi); rhi = fmaf(x23.y, e3, rhi);
                    };
                    acc_slot(xm0, lo0, hi0);
                    acc_slot(xm1, lo1, hi1);
                    if (tile_m > 2u) acc_slot(xm2, lo2, hi2);
                    if (tile_m > 3u) acc_slot(xm3, lo3, hi3);
                }
            }
        }

        lo0 += __shfl_xor(lo0, 1, 32); lo0 += __shfl_xor(lo0, 2, 32);
        hi0 += __shfl_xor(hi0, 1, 32); hi0 += __shfl_xor(hi0, 2, 32);
        if ((lane & 3u) == 0u) {
            smem_y[0u * 128u + sw * 16u + c0] = lo0;
            smem_y[0u * 128u + sw * 16u + c0 + 8u] = hi0;
        }
        if (tile_m > 1u) {
            lo1 += __shfl_xor(lo1, 1, 32); lo1 += __shfl_xor(lo1, 2, 32);
            hi1 += __shfl_xor(hi1, 1, 32); hi1 += __shfl_xor(hi1, 2, 32);
            if ((lane & 3u) == 0u) {
                smem_y[1u * 128u + sw * 16u + c0] = lo1;
                smem_y[1u * 128u + sw * 16u + c0 + 8u] = hi1;
            }
        }
        if (tile_m > 2u) {
            lo2 += __shfl_xor(lo2, 1, 32); lo2 += __shfl_xor(lo2, 2, 32);
            hi2 += __shfl_xor(hi2, 1, 32); hi2 += __shfl_xor(hi2, 2, 32);
            if ((lane & 3u) == 0u) {
                smem_y[2u * 128u + sw * 16u + c0] = lo2;
                smem_y[2u * 128u + sw * 16u + c0 + 8u] = hi2;
            }
        }
        if (tile_m > 3u) {
            lo3 += __shfl_xor(lo3, 1, 32); lo3 += __shfl_xor(lo3, 2, 32);
            hi3 += __shfl_xor(hi3, 1, 32); hi3 += __shfl_xor(hi3, 2, 32);
            if ((lane & 3u) == 0u) {
                smem_y[3u * 128u + sw * 16u + c0] = lo3;
                smem_y[3u * 128u + sw * 16u + c0 + 8u] = hi3;
            }
        }
        __syncthreads();

        if (sw < tile_m) {
            uint32_t slot_out = (sw == 0u) ? s0 : ((sw == 1u) ? s1 : ((sw == 2u) ? s2 : s3));
            uint32_t n0 = n_blk * 128u + lane * 4u;
            if (n0 < N) {
                float v0 = smem_y[sw * 128u + lane * 4u + 0u];
                float v1 = smem_y[sw * 128u + lane * 4u + 1u];
                float v2 = smem_y[sw * 128u + lane * 4u + 2u];
                float v3 = smem_y[sw * 128u + lane * 4u + 3u];
                subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                float4 sv = load_h4_as_f4(svh + n0);
                float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
                if constexpr (APPLY_RELU2) {
                    o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
                    o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
                    o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
                    o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
                }
                *reinterpret_cast<float4*>(y_out + (size_t)slot_out * out_N + n0) = make_float4(o0, o1, o2, o3);
            }
        }
        if (m_off + 4u < count) {
            __syncthreads();
        }
    }
}

template <int BITS_X2, bool APPLY_RELU2>
__global__ void k_exl3_moe_grouped_active(const uint16_t* __restrict__ xh_f16,
                                          const int32_t* __restrict__ active_experts,
                                          const int32_t* __restrict__ active_offsets,
                                          const int32_t* __restrict__ sorted_slots,
                                          const int32_t* __restrict__ num_active,
                                          const uint8_t* __restrict__ trellis_base,
                                          uint32_t expert_stride_bytes,
                                          const uint16_t* __restrict__ svh_base,
                                          float* __restrict__ y_out,
                                          uint32_t N, uint32_t K,
                                          bool n_major, float clamp_scale) {
    uint32_t aidx = blockIdx.y;
    if ((int32_t)aidx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_experts[aidx];
    uint32_t start = (uint32_t)active_offsets[aidx];
    uint32_t end = (uint32_t)active_offsets[aidx + 1u];
    if (start >= end) return;

    __shared__ float smem_y[512];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)le * expert_stride_bytes);
    const uint16_t* svh = svh_base + (size_t)le * N;
    moe_grouped_active_body<BITS_X2, APPLY_RELU2>(
        xh_f16, sorted_slots, trellis, svh, y_out, smem_y,
        start, end - start, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31u,
        N, K, n_major, clamp_scale);
}

template <bool APPLY_RELU2>
__global__ void k_exl3_moe_grouped_active_mixed(const uint16_t* __restrict__ xh_f16,
                                                const int32_t* __restrict__ active_experts,
                                                const int32_t* __restrict__ active_offsets,
                                                const int32_t* __restrict__ sorted_slots,
                                                const int32_t* __restrict__ num_active,
                                                const uint8_t* __restrict__ trellis_base,
                                                const uint8_t* __restrict__ exp_bits_x2,
                                                const uint64_t* __restrict__ exp_offsets,
                                                const uint16_t* __restrict__ svh_base,
                                                float* __restrict__ y_out,
                                                uint32_t N, uint32_t K,
                                                bool n_major, float clamp_scale,
                                                const uint32_t* __restrict__ exp_inter = nullptr,
                                                const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t aidx = blockIdx.y;
    if ((int32_t)aidx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_experts[aidx];
    uint32_t start = (uint32_t)active_offsets[aidx];
    uint32_t end = (uint32_t)active_offsets[aidx + 1u];
    if (start >= end) return;
    const uint32_t N_e = (APPLY_RELU2 && exp_inter) ? exp_inter[le] : N;
    const uint32_t K_e = (!APPLY_RELU2 && exp_inter) ? exp_inter[le] : K;
    if (blockIdx.x * 128u >= N_e) return;

    __shared__ float smem_y[512];
    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)exp_offsets[le]);
    const uint64_t svh_off = (APPLY_RELU2 && exp_inter_offsets) ? exp_inter_offsets[le] : ((uint64_t)le * N);
    const uint16_t* svh = svh_base + (size_t)svh_off;
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    switch (bx2) {
        case 2u:  moe_grouped_active_body<2, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 3u:  moe_grouped_active_body<3, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 4u:  moe_grouped_active_body<4, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 5u:  moe_grouped_active_body<5, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 6u:  moe_grouped_active_body<6, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 7u:  moe_grouped_active_body<7, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 8u:  moe_grouped_active_body<8, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 9u:  moe_grouped_active_body<9, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 10u: moe_grouped_active_body<10, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 11u: moe_grouped_active_body<11, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 12u: moe_grouped_active_body<12, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 13u: moe_grouped_active_body<13, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 14u: moe_grouped_active_body<14, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 15u: moe_grouped_active_body<15, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 16u: moe_grouped_active_body<16, APPLY_RELU2>(xh_f16, sorted_slots, trellis, svh, y_out, smem_y, start, end - start, blockIdx.x, sw, lane, N_e, K_e, n_major, clamp_scale, N, K); break;
        default: break;
    }
}

template <int BITS_X2>
__global__ void k_exl3_moe_gemv_splitk_part(const uint16_t* __restrict__ xh_f16,
                                            const uint8_t* __restrict__ trellis_base,
                                            uint32_t expert_stride_bytes,
                                            const int32_t* __restrict__ topk_ids,
                                            float* __restrict__ partial_yh,
                                            uint32_t slots, uint32_t N, uint32_t K,
                                            uint32_t split_k, uint32_t e_start, uint32_t e_count,
                                            bool n_major) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t slot = blockIdx.z;
    if (slot >= slots || sk >= split_k) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)le * expert_stride_bytes);
    const uint16_t* xm = xh_f16 + (size_t)slot * K;
    moe_gemv_splitk_body<BITS_X2>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N, K, split_k, n_major);
}

__global__ void k_exl3_moe_gemv_splitk_part_mixed(const uint16_t* __restrict__ xh_f16,
                                                  const uint8_t* __restrict__ trellis_base,
                                                  const uint8_t* __restrict__ exp_bits_x2,
                                                  const uint64_t* __restrict__ exp_offsets,
                                                  const int32_t* __restrict__ topk_ids,
                                                  float* __restrict__ partial_yh,
                                                  uint32_t slots, uint32_t N, uint32_t K,
                                                  uint32_t split_k, uint32_t e_start, uint32_t e_count,
                                                  bool n_major,
                                                  const uint32_t* __restrict__ exp_inter = nullptr,
                                                  bool inter_is_N = false) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t slot = blockIdx.z;
    if (slot >= slots || sk >= split_k) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    const uint32_t N_e = (inter_is_N && exp_inter) ? exp_inter[le] : N;
    const uint32_t K_e = (!inter_is_N && exp_inter) ? exp_inter[le] : K;
    if (n_blk * 128u >= N_e) return;

    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)exp_offsets[le]);
    const uint16_t* xm = xh_f16 + (size_t)slot * K;
    switch (bx2) {
        case 2u:  moe_gemv_splitk_body<2>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 3u:  moe_gemv_splitk_body<3>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 4u:  moe_gemv_splitk_body<4>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 5u:  moe_gemv_splitk_body<5>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 6u:  moe_gemv_splitk_body<6>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 7u:  moe_gemv_splitk_body<7>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 8u:  moe_gemv_splitk_body<8>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 9u:  moe_gemv_splitk_body<9>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N);  break;
        case 10u: moe_gemv_splitk_body<10>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 11u: moe_gemv_splitk_body<11>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 12u: moe_gemv_splitk_body<12>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 13u: moe_gemv_splitk_body<13>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 14u: moe_gemv_splitk_body<14>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 15u: moe_gemv_splitk_body<15>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        case 16u: moe_gemv_splitk_body<16>(xm, trellis, partial_yh, slot, n_blk, sk, sw, lane, N_e, K_e, split_k, n_major, N); break;
        default: break;
    }
}

template <bool APPLY_RELU2 = false>
__global__ void k_moe_splitk_reduce_fwht128_svh(const float* __restrict__ partial_yh,
                                                const uint16_t* __restrict__ svh_base,
                                                const int32_t* __restrict__ topk_ids,
                                                float* __restrict__ y_out,
                                                uint32_t slots, uint32_t N, uint32_t split_k,
                                                uint32_t e_start, uint32_t e_count,
                                                float clamp_scale = 0.0f,
                                                const uint32_t* __restrict__ exp_inter = nullptr,
                                                const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (slot >= slots || n0 >= N) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    if (APPLY_RELU2 && exp_inter && n0 >= exp_inter[le]) return;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint32_t sk = 0; sk < split_k; ++sk) {
        float4 pv = *reinterpret_cast<const float4*>(partial_yh + ((size_t)slot * split_k + sk) * N + n0);
        v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    uint64_t svh_off = (APPLY_RELU2 && exp_inter_offsets) ? exp_inter_offsets[le] : ((uint64_t)le * N);
    float4 sv = load_h4_as_f4(svh_base + (size_t)svh_off + n0);
    float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
    if constexpr (APPLY_RELU2) {
        o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
        o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
        o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
        o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
    }
    *reinterpret_cast<float4*>(y_out + (size_t)slot * N + n0) = make_float4(o0, o1, o2, o3);
}

__global__ void k_moe_weighted_reduce(const float* __restrict__ slot_y,
                                      const int32_t* __restrict__ topk_ids,
                                      const float* __restrict__ topk_w,
                                      float* __restrict__ out_hidden,
                                      uint32_t T, uint32_t top_k, uint32_t N,
                                      uint32_t e_start, uint32_t e_count,
                                      bool overwrite) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = T * N;
    if (idx >= total) return;
    uint32_t t = idx / N;
    uint32_t n = idx - t * N;
    float acc = overwrite ? 0.0f : out_hidden[idx];
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t slot = t * top_k + k;
        int32_t e = topk_ids[slot];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            acc = fmaf(topk_w[slot], slot_y[(size_t)slot * N + n], acc);
        }
    }
    out_hidden[idx] = acc;
}

__global__ void k_moe_gather_f32_rows(const float* __restrict__ src, const uint32_t* __restrict__ slot_idx,
                                      float* __restrict__ dst, uint32_t cnt, uint32_t K,
                                      uint32_t top_k, bool src_per_slot, uint32_t src_stride = 0u) {
    uint32_t i = blockIdx.y;
    uint32_t k = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i >= cnt || k >= K) return;
    uint32_t slot = slot_idx[i];
    uint32_t srow = src_per_slot ? slot : (slot / top_k);
    uint32_t sstride = (src_stride > 0u) ? src_stride : K;
    *reinterpret_cast<float4*>(dst + (size_t)i * K + k) =
        *reinterpret_cast<const float4*>(src + (size_t)srow * sstride + k);
}

__global__ void k_moe_scatter_swiglu_f32(const float* __restrict__ g_e, const float* __restrict__ u_e,
                                         const uint32_t* __restrict__ slot_idx, float* __restrict__ out_act,
                                         uint32_t cnt, uint32_t N, float clamp) {
    uint32_t i = blockIdx.y;
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt || n >= N) return;
    float g = g_e[(size_t)i * N + n];
    float u = u_e[(size_t)i * N + n];
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    out_act[(size_t)slot_idx[i] * N + n] = (g / (1.0f + expf(-g))) * u;
}

__global__ void k_moe_scatter_weighted_accum_f32(const float* __restrict__ y_e,
                                                 const uint32_t* __restrict__ slot_idx,
                                                 const float* __restrict__ topk_w,
                                                 float* __restrict__ out_hidden,
                                                 uint32_t cnt, uint32_t N, uint32_t top_k) {
    uint32_t i = blockIdx.y;
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt || n >= N) return;
    uint32_t slot = slot_idx[i];
    uint32_t t = slot / top_k;
    atomicAdd(out_hidden + (size_t)t * N + n, topk_w[slot] * y_e[(size_t)i * N + n]);
}

__global__ void k_exl3_moe_group_compact_tiled(const int32_t* __restrict__ topk_ids,
                                               int32_t* __restrict__ tile_expert,
                                               int32_t* __restrict__ tile_start,
                                               int32_t* __restrict__ tile_count,
                                               int32_t* __restrict__ sorted_slots,
                                               int32_t* __restrict__ sorted_experts,
                                               int32_t* __restrict__ tile_meta,
                                               uint32_t slots, uint32_t e_start, uint32_t e_count) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    for (uint32_t e = threadIdx.x; e < e_count; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            atomicAdd(&s_counts[(uint32_t)e - e_start], 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        int32_t acc = 0;
        int32_t nt = 0;
        for (uint32_t le = 0; le < e_count; ++le) {
            int32_t c = s_counts[le];
            if (c > 0) {
                s_cursor[le] = acc;
                for (int32_t off = 0; off < c; off += 32) {
                    int32_t len = c - off;
                    if (len > 32) len = 32;
                    tile_expert[nt] = (int32_t)le;
                    tile_start[nt] = acc + off;
                    tile_count[nt] = len;
                    ++nt;
                }
                acc += c;
            }
        }
        tile_meta[0] = nt;
        tile_meta[1] = acc;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            uint32_t le = (uint32_t)e - e_start;
            int32_t pos = atomicAdd(&s_cursor[le], 1);
            sorted_slots[pos] = (int32_t)s;
            sorted_experts[pos] = (int32_t)le;
        }
    }
}

__global__ void k_moe_gather_bf16_pre_f16_sorted(const uint16_t* __restrict__ x_bf16,
                                                 const uint16_t* __restrict__ suh_f16,
                                                 const int32_t* __restrict__ sorted_slots,
                                                 const int32_t* __restrict__ sorted_experts,
                                                 const int32_t* __restrict__ tile_meta,
                                                 uint16_t* __restrict__ xh_sorted_f16,
                                                 uint32_t top_k, uint32_t K) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pos = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if ((int32_t)pos >= tile_meta[1] || k0 >= K) return;
    uint32_t slot = (uint32_t)sorted_slots[pos];
    uint32_t le = (uint32_t)sorted_experts[pos];
    uint32_t t = slot / top_k;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)t * K + k0);
    float4 sv = load_h4_as_f4(suh_f16 + (size_t)le * K + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh_sorted_f16 + (size_t)pos * K + k0, v0, v1, v2, v3);
}

__global__ void k_moe_gather_f32_pre_f16_sorted(const float* __restrict__ x_f32,
                                                const uint16_t* __restrict__ suh_f16,
                                                const int32_t* __restrict__ sorted_slots,
                                                const int32_t* __restrict__ sorted_experts,
                                                const int32_t* __restrict__ tile_meta,
                                                uint16_t* __restrict__ xh_sorted_f16,
                                                uint32_t K,
                                                const uint32_t* __restrict__ exp_inter = nullptr,
                                                const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pos = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if ((int32_t)pos >= tile_meta[1] || k0 >= K) return;
    uint32_t slot = (uint32_t)sorted_slots[pos];
    uint32_t le = (uint32_t)sorted_experts[pos];
    uint32_t K_e = exp_inter ? exp_inter[le] : K;
    if (k0 >= K_e) return;
    uint64_t inter_off = exp_inter_offsets ? exp_inter_offsets[le] : ((uint64_t)le * K);
    float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)slot * K + k0);
    float4 sv = load_h4_as_f4(suh_f16 + (size_t)inter_off + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh_sorted_f16 + (size_t)pos * K + k0, v0, v1, v2, v3);
}

union alignas(32) Exl3WmmaSmem {
    struct {
        uint16_t s_x[2][32][24];
        uint16_t s_w[2][8][16][24];
    } k;
    float y[32][128];
};

template <int BITS_X2, int MODE>
__device__ __forceinline__ void moe_wmma_gfx11_body(const uint16_t* __restrict__ xh_sorted_f16,
                                                    const int32_t* __restrict__ sorted_slots,
                                                    const float* __restrict__ topk_w,
                                                    const uint32_t* __restrict__ trellis,
                                                    const uint16_t* __restrict__ svh,
                                                    float* __restrict__ y_out,
                                                    Exl3WmmaSmem& smem,
                                                    uint32_t m_start, uint32_t m_len,
                                                    uint32_t n_blk, uint32_t sw, uint32_t lane,
                                                    uint32_t top_k, uint32_t N, uint32_t K,
                                                    bool n_major, float clamp_scale,
                                                    uint32_t out_N_stride = 0u,
                                                    uint32_t xh_K_stride = 0u) {
#if EXL3_IS_GFX11_RDNA3
    const uint32_t out_N = (out_N_stride > 0u) ? out_N_stride : N;
    const uint32_t xh_K = (xh_K_stride > 0u) ? xh_K_stride : K;

    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    uint32_t ml = lane & 15u;
    uint32_t half = lane >> 4;
    Dq8Plan<BITS_X2> plan(lane);

    exl3_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    exl3_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t tid = threadIdx.x;
    uint32_t xr = tid >> 1;
    uint32_t xc = (tid & 1u) << 3;
    const uint16_t* x_row_ptr = (tid < 64u && xr < m_len)
        ? (xh_sorted_f16 + (size_t)(m_start + xr) * xh_K + xc)
        : nullptr;

    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        uint32_t buf = tk & 1u;
        if (tid < 64u) {
            uint4 xv = x_row_ptr
                ? *reinterpret_cast<const uint4*>(x_row_ptr + (size_t)tk * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.s_x[buf][xr][xc]) = xv;
        }
        size_t tidx = n_major
            ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
            : ((size_t)tk * tiles_n + tn);
        __half2 h01, h23, h45, h67;
        plan.decode_h2(trellis + tidx * tile_words, lane, h01, h23, h45, h67);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0][r0]) = *reinterpret_cast<const uint32_t*>(&h01);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0][r0 + 8u]) = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0 + 8u][r0]) = *reinterpret_cast<const uint32_t*>(&h45);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0 + 8u][r0 + 8u]) = *reinterpret_cast<const uint32_t*>(&h67);
        __syncthreads();

        struct Exl3Row16 { uint4 lo, hi; };
        const uint4* w_ptr = reinterpret_cast<const uint4*>(&smem.k.s_w[buf][sw][ml][0]);
        const uint4* x0_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][ml][0]);
        exl3_f16x16_t b_frag = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{w_ptr[0], w_ptr[1]});
        exl3_f16x16_t a0 = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{x0_ptr[0], x0_ptr[1]});
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_frag, acc0);
        if (m_len > 16u) {
            const uint4* x1_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][16u + ml][0]);
            exl3_f16x16_t a1 = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{x1_ptr[0], x1_ptr[1]});
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_frag, acc1);
        }
    }
    __syncthreads();

    const float* p0 = reinterpret_cast<const float*>(&acc0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t m = (uint32_t)(2 * j) + half;
        if (m < m_len) {
            smem.y[m][sw * 16u + ml] = p0[j];
        }
    }
    if (m_len > 16u) {
        const float* p1 = reinterpret_cast<const float*>(&acc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t m = 16u + (uint32_t)(2 * j) + half;
            if (m < m_len) {
                smem.y[m][sw * 16u + ml] = p1[j];
            }
        }
    }
    __syncthreads();

    uint32_t n0 = n_blk * 128u + lane * 4u;
    float4 sv = load_h4_as_f4(svh + n0);
    for (uint32_t m = sw; m < m_len; m += 8u) {
        float v0 = smem.y[m][lane * 4u + 0u];
        float v1 = smem.y[m][lane * 4u + 1u];
        float v2 = smem.y[m][lane * 4u + 2u];
        float v3 = smem.y[m][lane * 4u + 3u];
        subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
        uint32_t slot = (uint32_t)sorted_slots[m_start + m];
        if constexpr (MODE == 0) {
            o0 = exl3_clamped_relu2_f32(o0, clamp_scale);
            o1 = exl3_clamped_relu2_f32(o1, clamp_scale);
            o2 = exl3_clamped_relu2_f32(o2, clamp_scale);
            o3 = exl3_clamped_relu2_f32(o3, clamp_scale);
            *reinterpret_cast<float4*>(y_out + (size_t)slot * out_N + n0) = make_float4(o0, o1, o2, o3);
        } else {
            float w = topk_w[slot];
            uint32_t tok = slot / top_k;
            float* dst = y_out + (size_t)tok * out_N + n0;
            atomicAdd(dst + 0u, o0 * w);
            atomicAdd(dst + 1u, o1 * w);
            atomicAdd(dst + 2u, o2 * w);
            atomicAdd(dst + 3u, o3 * w);
        }
    }
#else
    (void)xh_sorted_f16; (void)sorted_slots; (void)topk_w; (void)trellis; (void)svh; (void)y_out;
    (void)smem; (void)m_start; (void)m_len; (void)n_blk; (void)sw; (void)lane;
    (void)top_k; (void)N; (void)K; (void)n_major; (void)clamp_scale;
#endif
}

template <int BITS_X2, int MODE>
__global__ __launch_bounds__(256) void k_exl3_moe_wmma_gfx11(const uint16_t* __restrict__ xh_sorted_f16,
                                                             const int32_t* __restrict__ tile_expert,
                                                             const int32_t* __restrict__ tile_start,
                                                             const int32_t* __restrict__ tile_count,
                                                             const int32_t* __restrict__ sorted_slots,
                                                             const int32_t* __restrict__ tile_meta,
                                                             const float* __restrict__ topk_w,
                                                             const uint8_t* __restrict__ trellis_base,
                                                             uint32_t expert_stride_bytes,
                                                             const uint16_t* __restrict__ svh_base,
                                                             float* __restrict__ y_out,
                                                             uint32_t top_k, uint32_t N, uint32_t K,
                                                             bool n_major, float clamp_scale) {
    __shared__ Exl3WmmaSmem smem;
    uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= tile_meta[0]) return;
    uint32_t le = (uint32_t)tile_expert[tile_idx];
    uint32_t m_start = (uint32_t)tile_start[tile_idx];
    uint32_t m_len = (uint32_t)tile_count[tile_idx];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)le * expert_stride_bytes);
    const uint16_t* svh = svh_base + (size_t)le * N;
    moe_wmma_gfx11_body<BITS_X2, MODE>(
        xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem,
        m_start, m_len, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31u,
        top_k, N, K, n_major, clamp_scale);
}

template <int MODE>
__global__ __launch_bounds__(256) void k_exl3_moe_wmma_gfx11_mixed(const uint16_t* __restrict__ xh_sorted_f16,
                                                                   const int32_t* __restrict__ tile_expert,
                                                                   const int32_t* __restrict__ tile_start,
                                                                   const int32_t* __restrict__ tile_count,
                                                                   const int32_t* __restrict__ sorted_slots,
                                                                   const int32_t* __restrict__ tile_meta,
                                                                   const float* __restrict__ topk_w,
                                                                   const uint8_t* __restrict__ trellis_base,
                                                                   const uint8_t* __restrict__ exp_bits_x2,
                                                                   const uint64_t* __restrict__ exp_offsets,
                                                                   const uint16_t* __restrict__ svh_base,
                                                                   float* __restrict__ y_out,
                                                                   uint32_t top_k, uint32_t N, uint32_t K,
                                                                   bool n_major, float clamp_scale,
                                                                   const uint32_t* __restrict__ exp_inter = nullptr,
                                                                   const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    __shared__ Exl3WmmaSmem smem;
    uint32_t tile_idx = blockIdx.y;
    if ((int32_t)tile_idx >= tile_meta[0]) return;
    uint32_t le = (uint32_t)tile_expert[tile_idx];
    uint32_t m_start = (uint32_t)tile_start[tile_idx];
    uint32_t m_len = (uint32_t)tile_count[tile_idx];
    const uint32_t N_e = (MODE == 0 && exp_inter) ? exp_inter[le] : N;
    const uint32_t K_e = (MODE != 0 && exp_inter) ? exp_inter[le] : K;
    if (blockIdx.x * 128u >= N_e) return;
    uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_base + (size_t)exp_offsets[le]);
    const uint64_t svh_off = (MODE == 0 && exp_inter_offsets) ? exp_inter_offsets[le] : ((uint64_t)le * N);
    const uint16_t* svh = svh_base + (size_t)svh_off;
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    switch (bx2) {
        case 2u:  moe_wmma_gfx11_body<2, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 3u:  moe_wmma_gfx11_body<3, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 4u:  moe_wmma_gfx11_body<4, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 5u:  moe_wmma_gfx11_body<5, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 6u:  moe_wmma_gfx11_body<6, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 7u:  moe_wmma_gfx11_body<7, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 8u:  moe_wmma_gfx11_body<8, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 9u:  moe_wmma_gfx11_body<9, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K);  break;
        case 10u: moe_wmma_gfx11_body<10, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 11u: moe_wmma_gfx11_body<11, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 12u: moe_wmma_gfx11_body<12, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 13u: moe_wmma_gfx11_body<13, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 14u: moe_wmma_gfx11_body<14, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 15u: moe_wmma_gfx11_body<15, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        case 16u: moe_wmma_gfx11_body<16, MODE>(xh_sorted_f16, sorted_slots, topk_w, trellis, svh, y_out, smem, m_start, m_len, blockIdx.x, sw, lane, top_k, N_e, K_e, n_major, clamp_scale, N, K); break;
        default: break;
    }
}

template <int BITS_X2, bool TO_BF16, bool BETA_ADD>
__global__ __launch_bounds__(256) void k_exl3_dense_wmma_gfx11(const uint16_t* __restrict__ xh_f16,
                                                               const uint32_t* __restrict__ trellis,
                                                               const uint16_t* __restrict__ svh,
                                                               void* __restrict__ y_raw,
                                                               uint32_t M, uint32_t N, uint32_t K,
                                                               bool n_major) {
#if EXL3_IS_GFX11_RDNA3
    __shared__ Exl3WmmaSmem smem;
    uint32_t n_blk = blockIdx.x;
    uint32_t m_start = blockIdx.y * 32u;
    if (m_start >= M) return;
    uint32_t m_len = M - m_start;
    if (m_len > 32u) m_len = 32u;

    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + sw;
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    constexpr size_t tile_words = (size_t)BITS_X2 * 4u;
    uint32_t r0 = (lane & 3u) * 2u;
    uint32_t c0 = lane >> 2;
    uint32_t ml = lane & 15u;
    uint32_t half = lane >> 4;
    Dq8Plan<BITS_X2> plan(lane);

    exl3_f32x8_t acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    exl3_f32x8_t acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    uint32_t tid = threadIdx.x;
    uint32_t xr = tid >> 1;
    uint32_t xc = (tid & 1u) << 3;
    const uint16_t* x_row_ptr = (tid < 64u && xr < m_len)
        ? (xh_f16 + (size_t)(m_start + xr) * K + xc)
        : nullptr;

    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        uint32_t buf = tk & 1u;
        if (tid < 64u) {
            uint4 xv = x_row_ptr
                ? *reinterpret_cast<const uint4*>(x_row_ptr + (size_t)tk * 16u)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.s_x[buf][xr][xc]) = xv;
        }
        size_t tidx = n_major
            ? (((size_t)n_blk * tiles_k + tk) * 8u + sw)
            : ((size_t)tk * tiles_n + tn);
        __half2 h01, h23, h45, h67;
        plan.decode_h2(trellis + tidx * tile_words, lane, h01, h23, h45, h67);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0][r0]) = *reinterpret_cast<const uint32_t*>(&h01);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0][r0 + 8u]) = *reinterpret_cast<const uint32_t*>(&h23);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0 + 8u][r0]) = *reinterpret_cast<const uint32_t*>(&h45);
        *reinterpret_cast<uint32_t*>(&smem.k.s_w[buf][sw][c0 + 8u][r0 + 8u]) = *reinterpret_cast<const uint32_t*>(&h67);
        __syncthreads();

        struct Exl3Row16 { uint4 lo, hi; };
        const uint4* w_ptr = reinterpret_cast<const uint4*>(&smem.k.s_w[buf][sw][ml][0]);
        const uint4* x0_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][ml][0]);
        exl3_f16x16_t b_frag = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{w_ptr[0], w_ptr[1]});
        exl3_f16x16_t a0 = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{x0_ptr[0], x0_ptr[1]});
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_frag, acc0);
        if (m_len > 16u) {
            const uint4* x1_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][16u + ml][0]);
            exl3_f16x16_t a1 = __builtin_bit_cast(exl3_f16x16_t, Exl3Row16{x1_ptr[0], x1_ptr[1]});
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_frag, acc1);
        }
    }
    __syncthreads();

    const float* p0 = reinterpret_cast<const float*>(&acc0);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t m = (uint32_t)(2 * j) + half;
        if (m < m_len) {
            smem.y[m][sw * 16u + ml] = p0[j];
        }
    }
    if (m_len > 16u) {
        const float* p1 = reinterpret_cast<const float*>(&acc1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t m = 16u + (uint32_t)(2 * j) + half;
            if (m < m_len) {
                smem.y[m][sw * 16u + ml] = p1[j];
            }
        }
    }
    __syncthreads();

    uint32_t n0 = n_blk * 128u + lane * 4u;
    float4 sv = load_h4_as_f4(svh + n0);
    for (uint32_t m = sw; m < m_len; m += 8u) {
        float v0 = smem.y[m][lane * 4u + 0u];
        float v1 = smem.y[m][lane * 4u + 1u];
        float v2 = smem.y[m][lane * 4u + 2u];
        float v3 = smem.y[m][lane * 4u + 3u];
        subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        float o0 = v0 * sv.x, o1 = v1 * sv.y, o2 = v2 * sv.z, o3 = v3 * sv.w;
        uint32_t row = m_start + m;
        if constexpr (TO_BF16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(y_raw) + (size_t)row * N + n0;
            if constexpr (BETA_ADD) {
                float4 prev = load_bf16_4_as_f4(dst);
                o0 += prev.x; o1 += prev.y; o2 += prev.z; o3 += prev.w;
            }
            store_f4_as_bf16_4(dst, o0, o1, o2, o3);
        } else {
            float* dst = reinterpret_cast<float*>(y_raw) + (size_t)row * N + n0;
            if constexpr (BETA_ADD) {
                float4 prev = *reinterpret_cast<const float4*>(dst);
                o0 += prev.x; o1 += prev.y; o2 += prev.z; o3 += prev.w;
            }
            *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
        }
    }
#else
    (void)xh_f16; (void)trellis; (void)svh; (void)y_raw;
    (void)M; (void)N; (void)K; (void)n_major;
#endif
}

}

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_f32<<<grid, sw * 32u, 0, stream>>>(x, suh_f16, xh, M, K);
}

void launch_hadamard128_pre_f16(const float* x, const uint16_t* suh_f16, uint16_t* xh_f16,
                                uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_f16<<<grid, sw * 32u, 0, stream>>>(x, suh_f16, xh_f16, M, K);
}

void launch_hadamard128_pre_dual_f16(const float* x, const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                     uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                     uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_dual_f16<<<grid, sw * 32u, 0, stream>>>(x, suh_a_f16, suh_b_f16, xh_a_f16, xh_b_f16, M, K);
}

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, K >> 7);
    k_hadamard128_pre_bf16_to_f16<<<grid, sw * 32u, 0, stream>>>(x_bf16, suh_f16, xh_f16, M, K);
}

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t n_sw = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 7));
    k_rmsnorm_hadamard128_pre_f16<false><<<M, n_sw * 32u, 0, stream>>>(
        x, norm_w, suh_f16, nullptr, xh_f16, nullptr, out_norm, M, K, eps);
}

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             hipStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t n_sw = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 7));
    k_rmsnorm_hadamard128_pre_f16<true><<<M, n_sw * 32u, 0, stream>>>(
        x, norm_w, suh_a_f16, suh_b_f16, xh_a_f16, xh_b_f16, out_norm, M, K, eps);
}

void launch_exl3_repack_n_major(const uint8_t* src_k_major, uint8_t* dst_n_major,
                                uint32_t K, uint32_t N, uint32_t bits_x2,
                                hipStream_t stream) {
    uint32_t tiles_k = K >> 4;
    uint32_t tiles_n = N >> 4;
    uint32_t tile_words = bits_x2 * 4u;
    if (tiles_k == 0u || tiles_n == 0u || tile_words == 0u) return;
    dim3 grid(tiles_n, tiles_k);
    k_exl3_repack_n_major<<<grid, 64u, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(src_k_major),
        reinterpret_cast<uint32_t*>(dst_n_major),
        tiles_k, tiles_n, tile_words);
}

void launch_exl3_dequant_f16(const uint8_t* trellis, uint16_t* out_w_nk_f16,
                             uint32_t N, uint32_t K, uint32_t bits_x2,
                             hipStream_t stream, bool n_major) {
    if (N == 0u || K == 0u) return;
    uint32_t n_tiles = (K >> 4) * (N >> 4);
    uint32_t sw = 8u;
    uint32_t blocks = (n_tiles + sw - 1u) / sw;
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    dispatch_bits_x2(bits_x2, [&]<int BX2>() {
        k_exl3_dequant_f16_nk<BX2><<<blocks, sw * 32u, 0, stream>>>(t32, out_w_nk_f16, N, K, n_major);
    });
}

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          hipStream_t stream, bool beta_add, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    if (sc.is_gfx11_wmma(dev) && (N & 127u) == 0u && (K & 127u) == 0u) {
        dim3 grid(N >> 7, (M + 31u) >> 5);
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            if (beta_add) {
                k_exl3_dense_wmma_gfx11<BX2, false, true><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y, M, N, K, n_major);
            } else {
                k_exl3_dense_wmma_gfx11<BX2, false, false><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y, M, N, K, n_major);
            }
        });
        return;
    }
    sc.ensure_blas();
    uint16_t* d_w = sc.ensure_w_f16((size_t)N * K);
    float* d_yh = sc.ensure_yh_f32((size_t)M * N);
    launch_exl3_dequant_f16(trellis, d_w, N, K, bits_x2, stream, n_major);
    check_hipblas(hipblasSetStream(sc.blas, stream), "exl3_setStream");
    float alpha = 1.0f, beta = 0.0f;
    check_hipblas(hipblasGemmEx(
        sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        d_w, HIP_R_16F, (int)K,
        xh_f16, HIP_R_16F, (int)K,
        &beta,
        d_yh, HIP_R_32F, (int)N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "exl3_prefill_gemm");
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, N >> 7);
    if (beta_add) {
        k_hadamard128_post_svh<false, true><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y, M, N);
    } else {
        k_hadamard128_post_svh<false, false><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y, M, N);
    }
}

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                           const uint16_t* svh_f16, uint16_t* y_bf16,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                           hipStream_t stream, bool beta_add, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    if (sc.is_gfx11_wmma(dev) && (N & 127u) == 0u && (K & 127u) == 0u) {
        dim3 grid(N >> 7, (M + 31u) >> 5);
        const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            if (beta_add) {
                k_exl3_dense_wmma_gfx11<BX2, true, true><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y_bf16, M, N, K, n_major);
            } else {
                k_exl3_dense_wmma_gfx11<BX2, true, false><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y_bf16, M, N, K, n_major);
            }
        });
        return;
    }
    sc.ensure_blas();
    uint16_t* d_w = sc.ensure_w_f16((size_t)N * K);
    float* d_yh = sc.ensure_yh_f32((size_t)M * N);
    launch_exl3_dequant_f16(trellis, d_w, N, K, bits_x2, stream, n_major);
    check_hipblas(hipblasSetStream(sc.blas, stream), "exl3_setStream_bf16");
    float alpha = 1.0f, beta = 0.0f;
    check_hipblas(hipblasGemmEx(
        sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)N, (int)M, (int)K,
        &alpha,
        d_w, HIP_R_16F, (int)K,
        xh_f16, HIP_R_16F, (int)K,
        &beta,
        d_yh, HIP_R_32F, (int)N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "exl3_prefill_gemm_bf16");
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 grid((M + sw - 1u) / sw, N >> 7);
    if (beta_add) {
        k_hadamard128_post_svh<true, true><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y_bf16, M, N);
    } else {
        k_hadamard128_post_svh<true, false><<<grid, sw * 32u, 0, stream>>>(d_yh, svh_f16, y_bf16, M, N);
    }
}

template <bool TO_BF16>
static void exl3_gemv_from_xh_f16_impl(const uint16_t* xh_f16, const uint8_t* trellis,
                                       const uint16_t* svh_f16, void* y_raw,
                                       uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                       float clamp_scale, hipStream_t stream,
                                       bool n_major, bool beta_add) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M >= 16u) {
        if constexpr (TO_BF16) {
            uint16_t* y_bf16 = reinterpret_cast<uint16_t*>(y_raw);
            if (clamp_scale > 0.0f) {
                float* tmp = get_scratch().ensure_moe_tmp((size_t)M * N);
                launch_exl3_prefill_dense_f16_to_f32(xh_f16, trellis, svh_f16, tmp, M, N, K, bits_x2, stream, false, n_major);
                launch_exl3_f32_to_bf16_clamped_relu2(tmp, y_bf16, M * N, clamp_scale, stream);
            } else {
                launch_exl3_prefill_dense_f16_to_bf16(xh_f16, trellis, svh_f16, y_bf16, M, N, K, bits_x2, stream, false, n_major);
            }
        } else {
            launch_exl3_prefill_dense_f16_to_f32(
                xh_f16, trellis, svh_f16, reinterpret_cast<float*>(y_raw), M, N, K, bits_x2, stream, beta_add, n_major);
        }
        return;
    }
    int dev = 0;
    auto& sc = get_scratch(&dev);
    uint32_t cu_count = sc.get_cu_count(dev);
    uint32_t n_blks = (N + 127u) >> 7;
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(trellis);
    if (!beta_add && M >= 2u && M <= 8u) {
        uint32_t sk_m = choose_split_k(n_blks, K >> 4, cu_count);
        if (sk_m <= 1u) {
            dispatch_bits_x2(bits_x2, [&]<int BX2>() {
                if (M <= 2u) {
                    k_exl3_gemv_m_fused<BX2, 2, TO_BF16><<<n_blks, 256u, 0, stream>>>(
                        xh_f16, t32, svh_f16, y_raw, M, N, K, n_major, clamp_scale);
                } else if (M <= 4u) {
                    k_exl3_gemv_m_fused<BX2, 4, TO_BF16><<<n_blks, 256u, 0, stream>>>(
                        xh_f16, t32, svh_f16, y_raw, M, N, K, n_major, clamp_scale);
                } else {
                    k_exl3_gemv_m_fused<BX2, 8, TO_BF16><<<n_blks, 256u, 0, stream>>>(
                        xh_f16, t32, svh_f16, y_raw, M, N, K, n_major, clamp_scale);
                }
            });
            return;
        }
        float* partial = sc.ensure_splitk((size_t)M * sk_m * N);
        dim3 grid(n_blks, sk_m);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            if (M <= 2u) {
                k_exl3_gemv_splitk_part_m<BX2, 2><<<grid, 256u, 0, stream>>>(xh_f16, t32, partial, M, N, K, sk_m, n_major);
            } else if (M <= 4u) {
                k_exl3_gemv_splitk_part_m<BX2, 4><<<grid, 256u, 0, stream>>>(xh_f16, t32, partial, M, N, K, sk_m, n_major);
            } else {
                k_exl3_gemv_splitk_part_m<BX2, 8><<<grid, 256u, 0, stream>>>(xh_f16, t32, partial, M, N, K, sk_m, n_major);
            }
        });
        uint32_t sw = std::min<uint32_t>(8u, M);
        dim3 rgrid((M + sw - 1u) / sw, n_blks);
        k_splitk_reduce_fwht128_svh<TO_BF16><<<rgrid, sw * 32u, 0, stream>>>(partial, svh_f16, y_raw, M, N, sk_m, clamp_scale);
        return;
    }
    uint32_t split_k = beta_add ? 1u : choose_split_k(n_blks * M, K >> 4, cu_count);
    if (split_k <= 1u) {
        dim3 grid(n_blks, M);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            if (beta_add && !TO_BF16) {
                k_exl3_gemv_from_xh_f16<BX2, true, false><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y_raw, M, N, K, n_major, 0.0f);
            } else {
                k_exl3_gemv_from_xh_f16<BX2, false, TO_BF16><<<grid, 256u, 0, stream>>>(
                    xh_f16, t32, svh_f16, y_raw, M, N, K, n_major, clamp_scale);
            }
        });
        return;
    }
    float* partial = sc.ensure_splitk((size_t)M * split_k * N);
    dim3 grid(n_blks, split_k, M);
    dispatch_bits_x2(bits_x2, [&]<int BX2>() {
        k_exl3_gemv_splitk_part<BX2><<<grid, 256u, 0, stream>>>(xh_f16, t32, partial, M, N, K, split_k, n_major);
    });
    if (M == 1u && split_k >= 8u) {
        k_splitk_reduce_fwht128_svh_m1<TO_BF16><<<n_blks, 256u, 0, stream>>>(partial, svh_f16, y_raw, N, split_k, clamp_scale);
        return;
    }
    uint32_t sw = std::min<uint32_t>(8u, M);
    dim3 rgrid((M + sw - 1u) / sw, n_blks);
    k_splitk_reduce_fwht128_svh<TO_BF16><<<rgrid, sw * 32u, 0, stream>>>(partial, svh_f16, y_raw, M, N, split_k, clamp_scale);
}

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                  hipStream_t stream, bool n_major, bool beta_add) {
    exl3_gemv_from_xh_f16_impl<false>(xh_f16, trellis, svh_f16, y, M, N, K, bits_x2, 0.0f, stream, n_major, beta_add);
}

void launch_exl3_gemv_from_xh_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, uint16_t* y_bf16,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          float clamp_scale, hipStream_t stream, bool n_major) {
    exl3_gemv_from_xh_f16_impl<true>(xh_f16, trellis, svh_f16, y_bf16, M, N, K, bits_x2, clamp_scale, stream, n_major, false);
}

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                      hipStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : get_scratch().ensure_xh_f16((size_t)M * K);
    launch_hadamard128_pre_f16(x, suh_f16, xh_f16, M, K, stream);
    launch_exl3_gemv_from_xh_f16(xh_f16, trellis, svh_f16, y, M, N, K, bits_x2, stream, n_major);
}

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                              hipStream_t stream, bool n_major) {
    (void)y_f32_scratch;
    if (M == 0u || N == 0u || K == 0u) return;
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : get_scratch().ensure_xh_f16((size_t)M * K);
    launch_hadamard128_pre_f16(x, suh_f16, xh_f16, M, K, stream);
    launch_exl3_gemv_from_xh_f16_to_bf16(xh_f16, trellis, svh_f16, y_bf16, M, N, K, bits_x2, 0.0f, stream, n_major);
}

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, hipStream_t stream) {
    if (n == 0u) return;
    k_exl3_swiglu<<<(n + 255u) / 256u, 256u, 0, stream>>>(gate, up, out, n, clamp);
}

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits_x2,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits_x2,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, hipStream_t stream,
                                      bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    launch_exl3_gemv(x, gate_trellis, gate_suh, gate_svh, xh_scratch, gate_tmp, M, N, K, gate_bits_x2, stream, n_major);
    launch_exl3_gemv(x, up_trellis, up_suh, up_svh, xh_scratch, up_tmp, M, N, K, up_bits_x2, stream, n_major);
    launch_exl3_swiglu(gate_tmp, up_tmp, out_act, M * N, clamp, stream);
}

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits_x2, uint32_t group_stride_bytes,
                              hipStream_t stream, bool n_major) {
    if (M == 0u || groups == 0u || N == 0u || K == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    uint32_t cu_count = sc.get_cu_count(dev);
    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : sc.ensure_xh_f16((size_t)M * groups * K);
    uint32_t sw_pre = std::min<uint32_t>(8u, M);
    dim3 pre_grid((M + sw_pre - 1u) / sw_pre, K >> 7, groups);
    k_hadamard128_pre_grouped_f16<<<pre_grid, sw_pre * 32u, 0, stream>>>(x, suh_f16, xh_f16, M, groups, K);

    if (M >= 16u) {
        sc.ensure_blas();
        uint16_t* d_w = sc.ensure_w_f16((size_t)N * K);
        float* d_yh = sc.ensure_yh_f32((size_t)M * N);
        check_hipblas(hipblasSetStream(sc.blas, stream), "exl3_grp_setStream");
        float alpha = 1.0f, beta = 0.0f;
        uint32_t sw_post = std::min<uint32_t>(8u, M);
        dim3 post_grid((M + sw_post - 1u) / sw_post, N >> 7);
        for (uint32_t g = 0; g < groups; ++g) {
            launch_exl3_dequant_f16(trellis + (size_t)g * group_stride_bytes, d_w, N, K, bits_x2, stream, n_major);
            check_hipblas(hipblasGemmEx(
                sc.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                (int)N, (int)M, (int)K,
                &alpha,
                d_w, HIP_R_16F, (int)K,
                xh_f16 + (size_t)g * M * K, HIP_R_16F, (int)K,
                &beta,
                d_yh, HIP_R_32F, (int)N,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "exl3_grp_gemm");
            k_hadamard128_post_svh_strided<<<post_grid, sw_post * 32u, 0, stream>>>(
                d_yh, svh_f16 + (size_t)g * N, y, M, N, groups * N, g * N);
        }
        return;
    }

    uint32_t n_blks = (N + 127u) >> 7;
    uint32_t mg_total = M * groups;
    if (M >= 2u && M <= 8u) {
        uint32_t sk_m = choose_split_k(n_blks * groups, K >> 4, cu_count);
        if (sk_m < 1u) sk_m = 1u;
        float* partial = sc.ensure_splitk((size_t)mg_total * sk_m * N);
        dim3 ggrid(n_blks, sk_m, groups);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            if (M <= 2u) {
                k_exl3_grouped_gemv_splitk_part_m<BX2, 2><<<ggrid, 256u, 0, stream>>>(
                    xh_f16, trellis, group_stride_bytes, partial, M, groups, N, K, sk_m, n_major);
            } else if (M <= 4u) {
                k_exl3_grouped_gemv_splitk_part_m<BX2, 4><<<ggrid, 256u, 0, stream>>>(
                    xh_f16, trellis, group_stride_bytes, partial, M, groups, N, K, sk_m, n_major);
            } else {
                k_exl3_grouped_gemv_splitk_part_m<BX2, 8><<<ggrid, 256u, 0, stream>>>(
                    xh_f16, trellis, group_stride_bytes, partial, M, groups, N, K, sk_m, n_major);
            }
        });
        uint32_t sw_r = std::min<uint32_t>(8u, mg_total);
        dim3 rgrid((mg_total + sw_r - 1u) / sw_r, n_blks);
        k_grouped_splitk_reduce_fwht128_svh<<<rgrid, sw_r * 32u, 0, stream>>>(
            partial, svh_f16, y, M, groups, N, sk_m);
        return;
    }
    uint32_t split_k = choose_split_k(n_blks * mg_total, K >> 4, cu_count);
    if (split_k <= 1u && !n_major) {
        dim3 ggrid(n_blks, mg_total);
        dispatch_bits_x2(bits_x2, [&]<int BX2>() {
            k_exl3_grouped_gemv_fused<BX2><<<ggrid, 256u, 0, stream>>>(
                xh_f16, trellis, group_stride_bytes, svh_f16, y, M, groups, N, K);
        });
        return;
    }
    if (split_k < 1u) split_k = 1u;
    float* partial = sc.ensure_splitk((size_t)mg_total * split_k * N);
    dim3 ggrid(n_blks, split_k, mg_total);
    dispatch_bits_x2(bits_x2, [&]<int BX2>() {
        k_exl3_grouped_gemv_splitk_part<BX2><<<ggrid, 256u, 0, stream>>>(
            xh_f16, trellis, group_stride_bytes, partial, M, groups, N, K, split_k, n_major);
    });
    uint32_t sw_r = std::min<uint32_t>(8u, mg_total);
    dim3 rgrid((mg_total + sw_r - 1u) / sw_r, n_blks);
    k_grouped_splitk_reduce_fwht128_svh<<<rgrid, sw_r * 32u, 0, stream>>>(
        partial, svh_f16, y, M, groups, N, split_k);
}

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh,
                                    uint32_t gate_bits_x2, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh,
                                    uint32_t up_bits_x2, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    hipStream_t stream,
                                    float* gate_tmp, float* up_tmp,
                                    bool n_major) {
    uint32_t slots = T * top_k;
    if (slots == 0u || N == 0u || K == 0u || e_count == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    sc.last_compact_kind = 0u;
    uint32_t cu_count = sc.get_cu_count(dev);
    (void)xh_scratch;

    if (T >= 64u) {
        std::vector<int32_t> h_ids(slots);
        check_hip(hipMemcpyAsync(h_ids.data(), topk_ids, (size_t)slots * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "moe_gu_ids");
        check_hip(hipStreamSynchronize(stream), "moe_gu_sync");
        std::vector<std::vector<uint32_t>> buckets(e_count);
        for (uint32_t s = 0; s < slots; ++s) {
            int32_t e = h_ids[s];
            if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                buckets[(uint32_t)e - e_start].push_back(s);
            }
        }
        std::vector<uint32_t> flat_idx;
        flat_idx.reserve(slots);
        std::vector<uint32_t> offsets(e_count, 0u);
        uint32_t max_cnt = 0u;
        for (uint32_t le = 0; le < e_count; ++le) {
            offsets[le] = (uint32_t)flat_idx.size();
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt > max_cnt) max_cnt = cnt;
            flat_idx.insert(flat_idx.end(), buckets[le].begin(), buckets[le].end());
        }
        if (max_cnt == 0u) return;
        uint32_t* d_idx = sc.ensure_slot_idx(flat_idx.size());
        check_hip(hipMemcpy(d_idx, flat_idx.data(), flat_idx.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "moe_gu_idx");
        float* batch_buf = sc.ensure_moe_batch((size_t)max_cnt * (K + 2u * N));
        float* x_e = batch_buf;
        float* g_e = x_e + (size_t)max_cnt * K;
        float* u_e = g_e + (size_t)max_cnt * N;
        uint16_t* xh_e = sc.ensure_xh_f16((size_t)max_cnt * K);
        for (uint32_t le = 0; le < e_count; ++le) {
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt == 0u) continue;
            const uint32_t* idx_le = d_idx + offsets[le];
            dim3 ggrid(((K >> 2) + 255u) / 256u, cnt);
            k_moe_gather_f32_rows<<<ggrid, 256u, 0, stream>>>(x, idx_le, x_e, cnt, K, top_k, false);
            const uint8_t* g_tr = gate_trellis + (size_t)le * gate_stride_bytes;
            const uint16_t* g_su = gate_suh + (size_t)le * K;
            const uint16_t* g_sv = gate_svh + (size_t)le * N;
            const uint8_t* u_tr = up_trellis + (size_t)le * up_stride_bytes;
            const uint16_t* u_su = up_suh + (size_t)le * K;
            const uint16_t* u_sv = up_svh + (size_t)le * N;
            if (cnt >= 4u) {
                launch_hadamard128_pre_f16(x_e, g_su, xh_e, cnt, K, stream);
                launch_exl3_prefill_dense_f16_to_f32(xh_e, g_tr, g_sv, g_e, cnt, N, K, gate_bits_x2, stream, false, n_major);
                launch_hadamard128_pre_f16(x_e, u_su, xh_e, cnt, K, stream);
                launch_exl3_prefill_dense_f16_to_f32(xh_e, u_tr, u_sv, u_e, cnt, N, K, up_bits_x2, stream, false, n_major);
            } else {
                launch_hadamard128_pre_f16(x_e, g_su, xh_e, cnt, K, stream);
                launch_exl3_gemv_from_xh_f16(xh_e, g_tr, g_sv, g_e, cnt, N, K, gate_bits_x2, stream, n_major);
                launch_hadamard128_pre_f16(x_e, u_su, xh_e, cnt, K, stream);
                launch_exl3_gemv_from_xh_f16(xh_e, u_tr, u_sv, u_e, cnt, N, K, up_bits_x2, stream, n_major);
            }
            dim3 sgrid((N + 255u) / 256u, cnt);
            k_moe_scatter_swiglu_f32<<<sgrid, 256u, 0, stream>>>(g_e, u_e, idx_le, out_act, cnt, N, clamp);
        }
        return;
    }

    uint16_t* xh_both = sc.ensure_xh_f16(2u * (size_t)slots * K);
    uint16_t* xh_g = xh_both;
    uint16_t* xh_u = xh_both + (size_t)slots * K;
    float* gt = gate_tmp;
    float* ut = up_tmp;
    if (!gt || !ut) {
        float* buf = sc.ensure_moe_tmp(2u * (size_t)slots * N);
        gt = buf;
        ut = buf + (size_t)slots * N;
    }

    uint32_t sw = std::min<uint32_t>(8u, slots);
    dim3 pre_grid((slots + sw - 1u) / sw, K >> 7);
    k_moe_gather_dual_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        x, gate_suh, up_suh, topk_ids, xh_g, xh_u, T, top_k, K, e_start, e_count);

    uint32_t n_blks = (N + 127u) >> 7;
    uint32_t split_k = choose_split_k(n_blks * slots, K >> 4, cu_count);
    float* partial = sc.ensure_splitk((size_t)slots * split_k * N);
    dim3 gemv_grid(n_blks, split_k, slots);
    dim3 red_grid((slots + sw - 1u) / sw, n_blks);

    dispatch_bits_x2(gate_bits_x2, [&]<int BX2>() {
        k_exl3_moe_gemv_splitk_part<BX2><<<gemv_grid, 256u, 0, stream>>>(
            xh_g, gate_trellis, gate_stride_bytes, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major);
    });
    k_moe_splitk_reduce_fwht128_svh<false><<<red_grid, sw * 32u, 0, stream>>>(
        partial, gate_svh, topk_ids, gt, slots, N, split_k, e_start, e_count);

    dispatch_bits_x2(up_bits_x2, [&]<int BX2>() {
        k_exl3_moe_gemv_splitk_part<BX2><<<gemv_grid, 256u, 0, stream>>>(
            xh_u, up_trellis, up_stride_bytes, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major);
    });
    k_moe_splitk_reduce_fwht128_svh<false><<<red_grid, sw * 32u, 0, stream>>>(
        partial, up_svh, topk_ids, ut, slots, N, split_k, e_start, e_count);

    launch_exl3_swiglu(gt, ut, out_act, slots * N, clamp, stream);
}

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits_x2, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                hipStream_t stream, bool n_major, bool overwrite,
                                const uint8_t* d_exp_bits_x2, const uint64_t* d_exp_offsets,
                                const uint8_t* h_exp_bits_x2, const uint64_t* h_exp_offsets,
                                const uint32_t* d_exp_inter, const uint64_t* d_exp_inter_offsets,
                                const uint32_t* h_exp_inter, const uint64_t* h_exp_inter_offsets,
                                bool reuse_compact) {
    uint32_t slots = T * top_k;
    if (slots == 0u || N == 0u || K == 0u || e_count == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    uint32_t cu_count = sc.get_cu_count(dev);
    const bool var_inter = (d_exp_inter != nullptr && d_exp_inter_offsets != nullptr);
    const bool mixed = (d_exp_bits_x2 != nullptr && d_exp_offsets != nullptr) || var_inter;

    if (exl3_rocm_moe_use_gfx11_wmma(sc.is_gfx11_wmma(dev), T, N, K, e_count)) {
        if (overwrite) {
            (void)hipMemsetAsync(out_hidden, 0, (size_t)T * N * sizeof(float), stream);
        }
        uint32_t max_tiles = exl3_rocm_moe_wmma_max_tiles(slots, e_count, 32u);
        sc.ensure_moe_tiles(slots, max_tiles);
        const bool can_reuse = reuse_compact &&
                               sc.last_compact_kind == 2u &&
                               sc.last_compact_topk_ids == topk_ids &&
                               sc.last_compact_slots == slots &&
                               sc.last_compact_e_start == e_start &&
                               sc.last_compact_e_count == e_count &&
                               sc.last_compact_stream == stream;
        if (!can_reuse) {
            k_exl3_moe_group_compact_tiled<<<1u, 256u, 0, stream>>>(
                topk_ids, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
                sc.moe_sorted_slots, sc.moe_sorted_experts, sc.moe_tile_meta,
                slots, e_start, e_count);
        }
        sc.last_compact_kind = 0u;
        uint16_t* xh_sorted = sc.ensure_xh_f16((size_t)slots * K);
        uint32_t sw_pre = std::min<uint32_t>(8u, slots);
        dim3 pre_grid((slots + sw_pre - 1u) / sw_pre, K >> 7);
        k_moe_gather_f32_pre_f16_sorted<<<pre_grid, sw_pre * 32u, 0, stream>>>(
            act, down_suh, sc.moe_sorted_slots, sc.moe_sorted_experts, sc.moe_tile_meta, xh_sorted, K,
            d_exp_inter, d_exp_inter_offsets);
        dim3 wgrid(N >> 7, max_tiles);
        if (mixed) {
            k_exl3_moe_wmma_gfx11_mixed<1><<<wgrid, 256u, 0, stream>>>(
                xh_sorted, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
                sc.moe_sorted_slots, sc.moe_tile_meta, topk_w,
                down_trellis, d_exp_bits_x2, d_exp_offsets, down_svh,
                out_hidden, top_k, N, K, n_major, 0.0f,
                d_exp_inter, d_exp_inter_offsets);
        } else {
            dispatch_bits_x2(down_bits_x2, [&]<int BX2>() {
                k_exl3_moe_wmma_gfx11<BX2, 1><<<wgrid, 256u, 0, stream>>>(
                    xh_sorted, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
                    sc.moe_sorted_slots, sc.moe_tile_meta, topk_w,
                    down_trellis, down_stride_bytes, down_svh,
                    out_hidden, top_k, N, K, n_major, 0.0f);
            });
        }
        return;
    }

    if (T >= 64u) {
        if (overwrite) {
            (void)hipMemsetAsync(out_hidden, 0, (size_t)T * N * sizeof(float), stream);
        }
        std::vector<int32_t> h_ids(slots);
        check_hip(hipMemcpyAsync(h_ids.data(), topk_ids, (size_t)slots * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "moe_dn_ids");
        std::vector<uint8_t> h_bx2_tmp;
        std::vector<uint64_t> h_off_tmp;
        std::vector<uint32_t> h_inter_tmp;
        std::vector<uint64_t> h_ioff_tmp;
        if (mixed && (h_exp_bits_x2 == nullptr || h_exp_offsets == nullptr)) {
            h_bx2_tmp.resize(e_count);
            h_off_tmp.resize(e_count);
            check_hip(hipMemcpyAsync(h_bx2_tmp.data(), d_exp_bits_x2, e_count, hipMemcpyDeviceToHost, stream), "moe_dn_bx2");
            check_hip(hipMemcpyAsync(h_off_tmp.data(), d_exp_offsets, (size_t)e_count * sizeof(uint64_t), hipMemcpyDeviceToHost, stream), "moe_dn_off");
            h_exp_bits_x2 = h_bx2_tmp.data();
            h_exp_offsets = h_off_tmp.data();
        }
        if (var_inter && (h_exp_inter == nullptr || h_exp_inter_offsets == nullptr)) {
            h_inter_tmp.resize(e_count);
            h_ioff_tmp.resize(e_count);
            check_hip(hipMemcpyAsync(h_inter_tmp.data(), d_exp_inter, (size_t)e_count * sizeof(uint32_t), hipMemcpyDeviceToHost, stream), "moe_dn_inter");
            check_hip(hipMemcpyAsync(h_ioff_tmp.data(), d_exp_inter_offsets, (size_t)e_count * sizeof(uint64_t), hipMemcpyDeviceToHost, stream), "moe_dn_ioff");
            h_exp_inter = h_inter_tmp.data();
            h_exp_inter_offsets = h_ioff_tmp.data();
        }
        check_hip(hipStreamSynchronize(stream), "moe_dn_sync");
        std::vector<std::vector<uint32_t>> buckets(e_count);
        for (uint32_t s = 0; s < slots; ++s) {
            int32_t e = h_ids[s];
            if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                buckets[(uint32_t)e - e_start].push_back(s);
            }
        }
        std::vector<uint32_t> flat_idx;
        flat_idx.reserve(slots);
        std::vector<uint32_t> offsets(e_count, 0u);
        uint32_t max_cnt = 0u;
        for (uint32_t le = 0; le < e_count; ++le) {
            offsets[le] = (uint32_t)flat_idx.size();
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt > max_cnt) max_cnt = cnt;
            flat_idx.insert(flat_idx.end(), buckets[le].begin(), buckets[le].end());
        }
        if (max_cnt == 0u) return;
        uint32_t* d_idx = sc.ensure_slot_idx(flat_idx.size());
        check_hip(hipMemcpy(d_idx, flat_idx.data(), flat_idx.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "moe_dn_idx");
        float* batch_buf = sc.ensure_moe_batch((size_t)max_cnt * (K + N));
        float* x_e = batch_buf;
        float* y_e = x_e + (size_t)max_cnt * K;
        uint16_t* xh_e = sc.ensure_xh_f16((size_t)max_cnt * K);
        for (uint32_t le = 0; le < e_count; ++le) {
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt == 0u) continue;
            const uint32_t* idx_le = d_idx + offsets[le];
            const uint32_t K_e = var_inter ? h_exp_inter[le] : K;
            dim3 ggrid(((K_e >> 2) + 255u) / 256u, cnt);
            k_moe_gather_f32_rows<<<ggrid, 256u, 0, stream>>>(act, idx_le, x_e, cnt, K_e, top_k, true, K);
            const uint8_t* d_tr = down_trellis + (mixed ? (size_t)h_exp_offsets[le] : (size_t)le * down_stride_bytes);
            const uint32_t le_bx2 = mixed ? (uint32_t)h_exp_bits_x2[le] : down_bits_x2;
            const uint16_t* d_su = down_suh + (var_inter ? (size_t)h_exp_inter_offsets[le] : (size_t)le * K);
            const uint16_t* d_sv = down_svh + (size_t)le * N;
            launch_hadamard128_pre_f16(x_e, d_su, xh_e, cnt, K_e, stream);
            if (cnt >= 4u) {
                launch_exl3_prefill_dense_f16_to_f32(xh_e, d_tr, d_sv, y_e, cnt, N, K_e, le_bx2, stream, false, n_major);
            } else {
                launch_exl3_gemv_from_xh_f16(xh_e, d_tr, d_sv, y_e, cnt, N, K_e, le_bx2, stream, n_major);
            }
            dim3 sgrid((N + 255u) / 256u, cnt);
            k_moe_scatter_weighted_accum_f32<<<sgrid, 256u, 0, stream>>>(y_e, idx_le, topk_w, out_hidden, cnt, N, top_k);
        }
        return;
    }

    uint16_t* xh_f16 = xh_scratch ? reinterpret_cast<uint16_t*>(xh_scratch)
                                  : sc.ensure_xh_f16((size_t)slots * K);
    float* slot_y = sc.ensure_moe_tmp((size_t)slots * N);

    uint32_t sw = std::min<uint32_t>(8u, slots);
    dim3 pre_grid((slots + sw - 1u) / sw, K >> 7);
    k_moe_gather_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        act, down_suh, topk_ids, xh_f16, T, top_k, K, e_start, e_count, true,
        d_exp_inter, d_exp_inter_offsets);

    uint32_t n_blks = (N + 127u) >> 7;
    if (T >= 2u && e_count <= 512u) {
        sc.ensure_moe_compact(e_count, slots);
        const bool can_reuse = reuse_compact &&
                               sc.last_compact_kind == 1u &&
                               sc.last_compact_topk_ids == topk_ids &&
                               sc.last_compact_slots == slots &&
                               sc.last_compact_e_start == e_start &&
                               sc.last_compact_e_count == e_count &&
                               sc.last_compact_stream == stream;
        if (!can_reuse) {
            k_exl3_moe_group_compact<<<1u, 256u, 0, stream>>>(
                topk_ids, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
                slots, e_start, e_count);
        }
        sc.last_compact_kind = 0u;
        uint32_t max_active = std::min<uint32_t>(slots, e_count);
        dim3 ggrid(n_blks, max_active);
        if (mixed) {
            k_exl3_moe_grouped_active_mixed<false><<<ggrid, 256u, 0, stream>>>(
                xh_f16, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
                down_trellis, d_exp_bits_x2, d_exp_offsets, down_svh, slot_y, N, K, n_major, 0.0f,
                d_exp_inter, d_exp_inter_offsets);
        } else {
            dispatch_bits_x2(down_bits_x2, [&]<int BX2>() {
                k_exl3_moe_grouped_active<BX2, false><<<ggrid, 256u, 0, stream>>>(
                    xh_f16, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
                    down_trellis, down_stride_bytes, down_svh, slot_y, N, K, n_major, 0.0f);
            });
        }
    } else {
        uint32_t split_k = choose_split_k(n_blks * slots, K >> 4, cu_count);
        if (split_k <= 1u) {
            dim3 fgrid(n_blks, slots);
            if (mixed) {
                k_exl3_moe_gemv_fused_mixed<false><<<fgrid, 256u, 0, stream>>>(
                    xh_f16, down_trellis, d_exp_bits_x2, d_exp_offsets, down_svh, topk_ids,
                    slot_y, slots, N, K, e_start, e_count, n_major, 0.0f,
                    d_exp_inter, d_exp_inter_offsets);
            } else {
                dispatch_bits_x2(down_bits_x2, [&]<int BX2>() {
                    k_exl3_moe_gemv_fused<BX2, false><<<fgrid, 256u, 0, stream>>>(
                        xh_f16, down_trellis, down_stride_bytes, down_svh, topk_ids,
                        slot_y, slots, N, K, e_start, e_count, n_major, 0.0f);
                });
            }
        } else {
            float* partial = sc.ensure_splitk((size_t)slots * split_k * N);
            dim3 gemv_grid(n_blks, split_k, slots);
            dim3 red_grid((slots + sw - 1u) / sw, n_blks);
            if (mixed) {
                k_exl3_moe_gemv_splitk_part_mixed<<<gemv_grid, 256u, 0, stream>>>(
                    xh_f16, down_trellis, d_exp_bits_x2, d_exp_offsets, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major,
                    d_exp_inter, false);
            } else {
                dispatch_bits_x2(down_bits_x2, [&]<int BX2>() {
                    k_exl3_moe_gemv_splitk_part<BX2><<<gemv_grid, 256u, 0, stream>>>(
                        xh_f16, down_trellis, down_stride_bytes, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major);
                });
            }
            k_moe_splitk_reduce_fwht128_svh<false><<<red_grid, sw * 32u, 0, stream>>>(
                partial, down_svh, topk_ids, slot_y, slots, N, split_k, e_start, e_count);
        }
    }

    uint32_t total = T * N;
    k_moe_weighted_reduce<<<(total + 255u) / 256u, 256u, 0, stream>>>(
        slot_y, topk_ids, topk_w, out_hidden, T, top_k, N, e_start, e_count, overwrite);
}

__global__ void k_moe_gather_bf16_pre_f16(const uint16_t* __restrict__ x_bf16,
                                          const uint16_t* __restrict__ suh_f16,
                                          const int32_t* __restrict__ topk_ids,
                                          uint16_t* __restrict__ xh_f16,
                                          uint32_t T, uint32_t top_k, uint32_t K,
                                          uint32_t e_start, uint32_t e_count) {
    uint32_t sw = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + sw;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)t * K + k0);
    float4 sv = load_h4_as_f4(suh_f16 + (size_t)le * K + k0);
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
    subwarp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh_f16 + (size_t)slot * K + k0, v0, v1, v2, v3);
}

__global__ void k_moe_gather_bf16_rows_to_f32(const uint16_t* __restrict__ x_bf16,
                                              const uint32_t* __restrict__ slot_idx,
                                              float* __restrict__ out,
                                              uint32_t cnt, uint32_t K, uint32_t top_k) {
    uint32_t r = blockIdx.y;
    uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k0 = c4 << 2;
    if (r >= cnt || k0 >= K) return;
    uint32_t t = slot_idx[r] / top_k;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)t * K + k0);
    *reinterpret_cast<float4*>(out + (size_t)r * K + k0) = xv;
}

__global__ void k_moe_scatter_clamped_relu2_f32(const float* __restrict__ in_e,
                                                const uint32_t* __restrict__ slot_idx,
                                                float* __restrict__ out_act,
                                                uint32_t cnt, uint32_t N, float clamp_scale,
                                                uint32_t out_stride = 0u) {
    uint32_t r = blockIdx.y;
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cnt || n >= N) return;
    uint32_t slot = slot_idx[r];
    uint32_t stride = (out_stride > 0u) ? out_stride : N;
    out_act[(size_t)slot * stride + n] = exl3_clamped_relu2_f32(in_e[(size_t)r * N + n], clamp_scale);
}

__global__ void k_exl3_f32_to_bf16_clamped_relu2(const float* __restrict__ src,
                                                 uint16_t* __restrict__ dst_bf16,
                                                 uint32_t n, float clamp_scale) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = src[i];
    if (clamp_scale > 0.0f) v = exl3_clamped_relu2_f32(v, clamp_scale);
    dst_bf16[i] = f32_to_bf16_rn_bits(v);
}

void launch_exl3_f32_to_bf16_clamped_relu2(const float* src, uint16_t* dst_bf16,
                                           uint32_t n, float clamp_scale, hipStream_t stream) {
    if (n == 0u) return;
    k_exl3_f32_to_bf16_clamped_relu2<<<(n + 255u) / 256u, 256u, 0, stream>>>(src, dst_bf16, n, clamp_scale);
}

void launch_exl3_moe_w1_clamped_relu2(const uint16_t* x_bf16,
                                      const uint8_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
                                      uint32_t w1_bits_x2, uint32_t w1_stride_bytes,
                                      const int32_t* topk_ids,
                                      float* xh_scratch, float* out_act,
                                      uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                      uint32_t e_start, uint32_t e_count, float clamp_scale,
                                      hipStream_t stream, bool n_major,
                                      const uint8_t* d_exp_bits_x2, const uint64_t* d_exp_offsets,
                                      const uint8_t* h_exp_bits_x2, const uint64_t* h_exp_offsets,
                                      const uint32_t* d_exp_inter, const uint64_t* d_exp_inter_offsets,
                                      const uint32_t* h_exp_inter, const uint64_t* h_exp_inter_offsets) {
    uint32_t slots = T * top_k;
    if (slots == 0u || N == 0u || K == 0u || e_count == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    sc.last_compact_kind = 0u;
    uint32_t cu_count = sc.get_cu_count(dev);
    (void)xh_scratch;
    const bool var_inter = (d_exp_inter != nullptr && d_exp_inter_offsets != nullptr);
    const bool mixed = (d_exp_bits_x2 != nullptr && d_exp_offsets != nullptr) || var_inter;

    if (exl3_rocm_moe_use_gfx11_wmma(sc.is_gfx11_wmma(dev), T, N, K, e_count)) {
        uint32_t max_tiles = exl3_rocm_moe_wmma_max_tiles(slots, e_count, 32u);
        sc.ensure_moe_tiles(slots, max_tiles);
        k_exl3_moe_group_compact_tiled<<<1u, 256u, 0, stream>>>(
            topk_ids, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
            sc.moe_sorted_slots, sc.moe_sorted_experts, sc.moe_tile_meta,
            slots, e_start, e_count);
        sc.last_compact_kind = 2u;
        sc.last_compact_topk_ids = topk_ids;
        sc.last_compact_slots = slots;
        sc.last_compact_e_start = e_start;
        sc.last_compact_e_count = e_count;
        sc.last_compact_stream = stream;
        uint16_t* xh_sorted = sc.ensure_xh_f16((size_t)slots * K);
        uint32_t sw_pre = std::min<uint32_t>(8u, slots);
        dim3 pre_grid((slots + sw_pre - 1u) / sw_pre, K >> 7);
        k_moe_gather_bf16_pre_f16_sorted<<<pre_grid, sw_pre * 32u, 0, stream>>>(
            x_bf16, w1_suh, sc.moe_sorted_slots, sc.moe_sorted_experts, sc.moe_tile_meta, xh_sorted, top_k, K);
        dim3 wgrid(N >> 7, max_tiles);
        if (mixed) {
            k_exl3_moe_wmma_gfx11_mixed<0><<<wgrid, 256u, 0, stream>>>(
                xh_sorted, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
                sc.moe_sorted_slots, sc.moe_tile_meta, nullptr,
                w1_trellis, d_exp_bits_x2, d_exp_offsets, w1_svh,
                out_act, top_k, N, K, n_major, clamp_scale,
                d_exp_inter, d_exp_inter_offsets);
        } else {
            dispatch_bits_x2(w1_bits_x2, [&]<int BX2>() {
                k_exl3_moe_wmma_gfx11<BX2, 0><<<wgrid, 256u, 0, stream>>>(
                    xh_sorted, sc.moe_tile_expert, sc.moe_tile_start, sc.moe_tile_count,
                    sc.moe_sorted_slots, sc.moe_tile_meta, nullptr,
                    w1_trellis, w1_stride_bytes, w1_svh,
                    out_act, top_k, N, K, n_major, clamp_scale);
            });
        }
        return;
    }

    if (T >= 16u) {
        std::vector<int32_t> h_ids(slots);
        check_hip(hipMemcpyAsync(h_ids.data(), topk_ids, (size_t)slots * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "moe_w1_ids");
        std::vector<uint8_t> h_bx2_tmp;
        std::vector<uint64_t> h_off_tmp;
        std::vector<uint32_t> h_inter_tmp;
        std::vector<uint64_t> h_ioff_tmp;
        if (mixed && (h_exp_bits_x2 == nullptr || h_exp_offsets == nullptr)) {
            h_bx2_tmp.resize(e_count);
            h_off_tmp.resize(e_count);
            check_hip(hipMemcpyAsync(h_bx2_tmp.data(), d_exp_bits_x2, e_count, hipMemcpyDeviceToHost, stream), "moe_w1_bx2");
            check_hip(hipMemcpyAsync(h_off_tmp.data(), d_exp_offsets, (size_t)e_count * sizeof(uint64_t), hipMemcpyDeviceToHost, stream), "moe_w1_off");
            h_exp_bits_x2 = h_bx2_tmp.data();
            h_exp_offsets = h_off_tmp.data();
        }
        if (var_inter && (h_exp_inter == nullptr || h_exp_inter_offsets == nullptr)) {
            h_inter_tmp.resize(e_count);
            h_ioff_tmp.resize(e_count);
            check_hip(hipMemcpyAsync(h_inter_tmp.data(), d_exp_inter, (size_t)e_count * sizeof(uint32_t), hipMemcpyDeviceToHost, stream), "moe_w1_inter");
            check_hip(hipMemcpyAsync(h_ioff_tmp.data(), d_exp_inter_offsets, (size_t)e_count * sizeof(uint64_t), hipMemcpyDeviceToHost, stream), "moe_w1_ioff");
            h_exp_inter = h_inter_tmp.data();
            h_exp_inter_offsets = h_ioff_tmp.data();
        }
        check_hip(hipStreamSynchronize(stream), "moe_w1_sync");
        std::vector<std::vector<uint32_t>> buckets(e_count);
        for (uint32_t s = 0; s < slots; ++s) {
            int32_t e = h_ids[s];
            if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                buckets[(uint32_t)e - e_start].push_back(s);
            }
        }
        std::vector<uint32_t> flat_idx;
        flat_idx.reserve(slots);
        std::vector<uint32_t> offsets(e_count, 0u);
        uint32_t max_cnt = 0u;
        for (uint32_t le = 0; le < e_count; ++le) {
            offsets[le] = (uint32_t)flat_idx.size();
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt > max_cnt) max_cnt = cnt;
            flat_idx.insert(flat_idx.end(), buckets[le].begin(), buckets[le].end());
        }
        if (max_cnt == 0u) return;
        uint32_t* d_idx = sc.ensure_slot_idx(flat_idx.size());
        check_hip(hipMemcpy(d_idx, flat_idx.data(), flat_idx.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "moe_w1_idx");
        float* batch_buf = sc.ensure_moe_batch((size_t)max_cnt * (K + N));
        float* x_e = batch_buf;
        float* y_e = x_e + (size_t)max_cnt * K;
        uint16_t* xh_e = sc.ensure_xh_f16((size_t)max_cnt * K);
        for (uint32_t le = 0; le < e_count; ++le) {
            uint32_t cnt = (uint32_t)buckets[le].size();
            if (cnt == 0u) continue;
            const uint32_t* idx_le = d_idx + offsets[le];
            const uint32_t N_e = var_inter ? h_exp_inter[le] : N;
            dim3 ggrid(((K >> 2) + 255u) / 256u, cnt);
            k_moe_gather_bf16_rows_to_f32<<<ggrid, 256u, 0, stream>>>(x_bf16, idx_le, x_e, cnt, K, top_k);
            const uint8_t* w_tr = w1_trellis + (mixed ? (size_t)h_exp_offsets[le] : (size_t)le * w1_stride_bytes);
            const uint32_t le_bx2 = mixed ? (uint32_t)h_exp_bits_x2[le] : w1_bits_x2;
            const uint16_t* w_su = w1_suh + (size_t)le * K;
            const uint16_t* w_sv = w1_svh + (var_inter ? (size_t)h_exp_inter_offsets[le] : (size_t)le * N);
            launch_hadamard128_pre_f16(x_e, w_su, xh_e, cnt, K, stream);
            if (cnt >= 4u) {
                launch_exl3_prefill_dense_f16_to_f32(xh_e, w_tr, w_sv, y_e, cnt, N_e, K, le_bx2, stream, false, n_major);
            } else {
                launch_exl3_gemv_from_xh_f16(xh_e, w_tr, w_sv, y_e, cnt, N_e, K, le_bx2, stream, n_major);
            }
            dim3 sgrid((N_e + 255u) / 256u, cnt);
            k_moe_scatter_clamped_relu2_f32<<<sgrid, 256u, 0, stream>>>(y_e, idx_le, out_act, cnt, N_e, clamp_scale, N);
        }
        return;
    }

    uint16_t* xh = sc.ensure_xh_f16((size_t)slots * K);
    uint32_t sw = std::min<uint32_t>(8u, slots);
    dim3 pre_grid((slots + sw - 1u) / sw, K >> 7);
    k_moe_gather_bf16_pre_f16<<<pre_grid, sw * 32u, 0, stream>>>(
        x_bf16, w1_suh, topk_ids, xh, T, top_k, K, e_start, e_count);

    uint32_t n_blks = (N + 127u) >> 7;
    if (T >= 2u && e_count <= 512u) {
        sc.ensure_moe_compact(e_count, slots);
        k_exl3_moe_group_compact<<<1u, 256u, 0, stream>>>(
            topk_ids, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
            slots, e_start, e_count);
        sc.last_compact_kind = 1u;
        sc.last_compact_topk_ids = topk_ids;
        sc.last_compact_slots = slots;
        sc.last_compact_e_start = e_start;
        sc.last_compact_e_count = e_count;
        sc.last_compact_stream = stream;
        uint32_t max_active = std::min<uint32_t>(slots, e_count);
        dim3 ggrid(n_blks, max_active);
        if (mixed) {
            k_exl3_moe_grouped_active_mixed<true><<<ggrid, 256u, 0, stream>>>(
                xh, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
                w1_trellis, d_exp_bits_x2, d_exp_offsets, w1_svh, out_act, N, K, n_major, clamp_scale,
                d_exp_inter, d_exp_inter_offsets);
        } else {
            dispatch_bits_x2(w1_bits_x2, [&]<int BX2>() {
                k_exl3_moe_grouped_active<BX2, true><<<ggrid, 256u, 0, stream>>>(
                    xh, sc.moe_active_experts, sc.moe_active_offsets, sc.moe_sorted_slots, sc.moe_num_active,
                    w1_trellis, w1_stride_bytes, w1_svh, out_act, N, K, n_major, clamp_scale);
            });
        }
        return;
    }
    uint32_t split_k = choose_split_k(n_blks * slots, K >> 4, cu_count);
    if (split_k <= 1u) {
        dim3 fgrid(n_blks, slots);
        if (mixed) {
            k_exl3_moe_gemv_fused_mixed<true><<<fgrid, 256u, 0, stream>>>(
                xh, w1_trellis, d_exp_bits_x2, d_exp_offsets, w1_svh, topk_ids,
                out_act, slots, N, K, e_start, e_count, n_major, clamp_scale,
                d_exp_inter, d_exp_inter_offsets);
        } else {
            dispatch_bits_x2(w1_bits_x2, [&]<int BX2>() {
                k_exl3_moe_gemv_fused<BX2, true><<<fgrid, 256u, 0, stream>>>(
                    xh, w1_trellis, w1_stride_bytes, w1_svh, topk_ids,
                    out_act, slots, N, K, e_start, e_count, n_major, clamp_scale);
            });
        }
        return;
    }
    float* partial = sc.ensure_splitk((size_t)slots * split_k * N);
    dim3 gemv_grid(n_blks, split_k, slots);
    dim3 red_grid((slots + sw - 1u) / sw, n_blks);
    if (mixed) {
        k_exl3_moe_gemv_splitk_part_mixed<<<gemv_grid, 256u, 0, stream>>>(
            xh, w1_trellis, d_exp_bits_x2, d_exp_offsets, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major,
            d_exp_inter, true);
    } else {
        dispatch_bits_x2(w1_bits_x2, [&]<int BX2>() {
            k_exl3_moe_gemv_splitk_part<BX2><<<gemv_grid, 256u, 0, stream>>>(
                xh, w1_trellis, w1_stride_bytes, topk_ids, partial, slots, N, K, split_k, e_start, e_count, n_major);
        });
    }
    k_moe_splitk_reduce_fwht128_svh<true><<<red_grid, sw * 32u, 0, stream>>>(
        partial, w1_svh, topk_ids, out_act, slots, N, split_k, e_start, e_count, clamp_scale,
        d_exp_inter, d_exp_inter_offsets);
}

void preallocate_exl3_gemv_scratch(uint32_t max_M, uint32_t max_N, uint32_t max_K) {
    if (max_M == 0u || max_N == 0u || max_K == 0u) return;
    int dev = 0;
    auto& sc = get_scratch(&dev);
    uint32_t cu_count = sc.get_cu_count(dev);
    uint32_t n_blks = (max_N + 127u) >> 7;
    if (max_M >= 16u) {
        sc.ensure_blas();
        sc.ensure_w_f16((size_t)max_N * max_K);
        sc.ensure_yh_f32((size_t)max_M * max_N);
    }
    uint32_t small_m = std::min<uint32_t>(max_M, 15u);
    size_t max_splitk_elems = 0u;
    for (uint32_t m = 1u; m <= small_m; ++m) {
        uint32_t sk = (m >= 2u && m <= 8u)
            ? choose_split_k(n_blks, max_K >> 4, cu_count)
            : choose_split_k(n_blks * m, max_K >> 4, cu_count);
        if (sk > 1u) {
            size_t elems = (size_t)m * sk * max_N;
            if (elems > max_splitk_elems) max_splitk_elems = elems;
        }
    }
    if (max_splitk_elems > 0u) {
        sc.ensure_splitk(max_splitk_elems);
    }
}

uint64_t get_exl3_rocm_scratch_generation() {
    return get_scratch().generation;
}

void release_exl3_rocm_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    for (auto& kv : g_scratch_by_dev) kv.second.release();
    g_scratch_by_dev.clear();
}

}
}
