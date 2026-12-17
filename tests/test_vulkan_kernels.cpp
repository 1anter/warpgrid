// WarpGrid portable Vulkan backend: device probe, kernel parity vs CPU golden, bandwidth and
// single-token transformer-block benchmark on every selected Vulkan device.
//
//   make VULKAN=1 tests/test_vulkan_kernels
//   ./tests/test_vulkan_kernels --list-devices
//   ./tests/test_vulkan_kernels --device all            # every device (Intel ANV, NVIDIA, RADV, lavapipe...)
//   ./tests/test_vulkan_kernels --device intel,nvidia --shape llama-8b
//   ./tests/test_vulkan_kernels --device auto --no-bench
//
// Exit code: 0 if every host test and every kernel/block check on every selected device passed.
// With no Vulkan device at all, host tests still run; pass --require-device to make that a failure.
// Built with -DWARPGRID_VULKAN: each device also runs GenericTransformerModel --vulkan vs the CPU engine
// end to end on a tiny synthetic GGUF (Q4_0/Q4_1/Q8_0/Q4_K/Q6_K/F32 projections).
#include "../src/vulkan/vulkan_kernels.hpp"
#include "../src/gguf_loader.hpp"
#include "../src/generic_model.hpp"
#include "../src/vulkan/vk_device_pool.hpp"
#include "../src/vulkan/vk_gguf_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <fstream>
#include <fcntl.h>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <utility>
#include <vector>

using namespace warpgrid::vulkan;

namespace {

int g_passed = 0;
int g_failed = 0;

void report(bool ok, const std::string& what) {
    (ok ? g_passed : g_failed)++;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
}

constexpr double kTol = 1e-4;  // |got - ref| / max(1, |ref|) vs double-accumulated CPU golden

void parity(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double tol = kTol) {
    size_t worst = 0;
    const double e = max_err(got.data(), want.data(), got.size(), &worst);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%-44s max_err=%.2e (tol %.0e) worst[%zu] got=%.6g ref=%.6g", what.c_str(), e, tol,
                  worst, static_cast<double>(got[worst]), static_cast<double>(want[worst]));
    report(e <= tol && got.size() == want.size(), buf);
}

// ---------------------------------------------------------------------------
// Host-only tests (no GPU needed)
// ---------------------------------------------------------------------------
uint64_t fnv1a(const std::vector<uint32_t>& w) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t v : w)
        for (int b = 0; b < 4; ++b) h = (h ^ ((v >> (8 * b)) & 0xFF)) * 1099511628211ull;
    return h;
}

double g_spirv_cold_ms = -1, g_spirv_warm_ms = -1;

void host_tests() {
    std::printf("== host tests ==\n");
    // Runtime SPIR-V codegen: first (cold) build of all kernels = the startup cost, then the median of
    // warm rebuilds. Measured before anything else touches the builder.
    {
        auto t0 = std::chrono::steady_clock::now();
        auto cold = spirv::build_all();
        auto t1 = std::chrono::steady_clock::now();
        g_spirv_cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<double> warm;
        for (int i = 0; i < 25; ++i) {
            auto a = std::chrono::steady_clock::now();
            auto s = spirv::build_all();
            auto z = std::chrono::steady_clock::now();
            warm.push_back(std::chrono::duration<double, std::milli>(z - a).count());
        }
        std::sort(warm.begin(), warm.end());
        g_spirv_warm_ms = warm[warm.size() / 2];
        size_t words = 0;
        for (const auto& s : cold) words += s.code.size();
        char nm[160];
        const double limit_ms =
#if defined(__ANDROID__)
            25.0;
#else
            5.0;
#endif
        std::snprintf(nm, sizeof(nm), "runtime SPIR-V codegen: %zu kernels, %zu words in %.3f ms cold / %.3f ms warm (< %.0f ms)",
                      cold.size(), words, g_spirv_cold_ms, g_spirv_warm_ms, limit_ms);
        report(g_spirv_cold_ms < limit_ms && g_spirv_warm_ms < limit_ms, nm);
    }
    // SPIR-V table sanity + structural validation of every module (both SPIR-V 1.0 and SPIR-V 1.3 subgroup variants)
    for (bool sg : {false, true}) {
        const auto& shs = spirv::shaders(sg);
        report(shs.size() == static_cast<size_t>(Kernel::count),
               std::string("SPIR-V ") + (sg ? "1.3-subgroup" : "1.0") + " table size == Kernel::count");
        bool all_ok = true;
        std::string first_err;
        for (const auto& s : shs) {
            std::string e = spirv::validate(s.code);
            if (!e.empty()) {
                all_ok = false;
                if (first_err.empty()) first_err = std::string(s.name) + ": " + e;
            }
        }
        report(all_ok, std::string("SPIR-V ") + (sg ? "1.3-subgroup" : "1.0") + " structural validation" +
                           (first_err.empty() ? "" : (" (" + first_err + ")")));
    }
    const auto& shaders = spirv::shaders();
    bool ok = static_cast<uint32_t>(Kernel::count) == 45 && shaders.size() == 45;
    std::string why;
    for (const auto& s : shaders) {
        ok = ok && s.code.size() > 5 && s.code[0] == 0x07230203u && s.code[1] == 0x00010000u && s.code[4] == 0 &&
             s.num_bindings >= 1 && s.num_bindings <= 8 && s.push_constant_bytes % 4 == 0 &&
             s.push_constant_bytes <= 128;  // 128 B is the guaranteed maxPushConstantsSize
        const std::string v = spirv::validate(s.code);
        if (!v.empty()) why += std::string(" ") + s.name + ": " + v;
    }
    report(ok && why.empty(), "45 SPIR-V 1.0 modules: magic, version, schema, ids, layout, bindings, push <= 128 B" + why);
    // 6 of the 7 Loop-3A kernels are bit-identical to the SPIR-V that shipped before the C++ builder
    // (FNV-1a 64 of the words of the former generated header). gemv_f32 (was 999 words,
    // 0xad743f6d5a3229e6) changed on purpose in M2B: it gained the batched token dimension (WorkgroupId.z).
    {
        struct Golden { Kernel k; size_t words; uint64_t h; };
        const Golden gold[] = {{Kernel::rmsnorm_f32, 967, 0xb9c72dd324048540ull},
                               {Kernel::silu_mul_f32, 332, 0x6b126627006c237full},
                               {Kernel::rope_f32, 828, 0xf817fe289e30530eull},
                               {Kernel::gemv_q4_0, 3243, 0x96fa3f863fdebe2bull},
                               {Kernel::softmax_f32, 1462, 0x16d11f0095d0bd46ull},
                               {Kernel::attn_decode_f32, 2070, 0x37aad6d370238814ull}};
        bool same = true;
        for (const auto& g : gold) {
            const auto& s = shaders[static_cast<uint32_t>(g.k)];
            same = same && s.code.size() == g.words && fnv1a(s.code) == g.h;
        }
        report(same, "6 unbatched Loop-3A kernels bit-identical to the pre-builder SPIR-V (FNV-1a 64)");
    }

    // Q4_0 round trip: |w - dq(q(w))| <= |d|/2 except the clamped side (nibble 15 instead of 16,
    // error up to |d|, same as llama.cpp), exact zero block, nibble order
    {
        Rng rng(7);
        const size_t M = 5, K = 96;
        std::vector<float> w(M * K), back(M * K);
        rng.fill(w, -2.0f, 2.0f);
        for (size_t i = 0; i < 32; ++i) w[i] = 0.0f;  // first block all-zero
        auto q = quantize_q4_0(w.data(), M, K);
        dequantize_q4_0(q.data(), M, K, back.data());
        bool rt = q.size() == M * (K / 32) * 5;
        for (size_t r = 0; r < M && rt; ++r)
            for (size_t b = 0; b < K / 32; ++b) {
                float d;
                std::memcpy(&d, &q[(r * (K / 32) + b) * 5], 4);
                for (size_t j = 0; j < 32; ++j) {
                    const size_t i = r * K + b * 32 + j;
                    const bool clamped = d != 0.0f && w[i] / d + 8.5f >= 16.0f;
                    const float bound = std::fabs(d) * (clamped ? 1.0f : 0.5f) + 1e-6f;
                    if (std::fabs(w[i] - back[i]) > bound) rt = false;
                }
            }
        for (size_t i = 0; i < 32; ++i) rt = rt && back[i] == 0.0f;
        report(rt, "Q4_0 round trip within |d|/2 (|d| on the clamped side), zero block exact");

        std::vector<float> one(32, 0.0f);
        one[0] = -8.0f;   // d = 1 -> nibble 0 at element 0 (low nibble, byte 0)
        one[16] = 7.0f;   // element 16 -> high nibble of byte 0 = 15
        auto q1 = quantize_q4_0(one.data(), 1, 32);
        float d1;
        std::memcpy(&d1, &q1[0], 4);
        report(d1 == 1.0f && (q1[1] & 0xFF) == 0xF0, "Q4_0 layout: f32 d, elem j = low nibble, elem j+16 = high nibble");
    }

    // fp16 helpers (exact decode, round-to-nearest-even encode)
    {
        bool h = f32_to_fp16(1.0f) == 0x3C00 && f32_to_fp16(-2.0f) == 0xC000 && f32_to_fp16(65504.0f) == 0x7BFF &&
                 f32_to_fp16(65520.0f) == 0x7C00 && f32_to_fp16(0.0f) == 0 && f32_to_fp16(std::ldexp(1.0f, -24)) == 1 &&
                 f32_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00 &&                     // tie -> even
                 f32_to_fp16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3C02 &&                 // tie -> even (up)
                 fp16_to_f32(0x3555) == 0x1.554p-2f && fp16_to_f32(0x0001) == std::ldexp(1.0f, -24) &&
                 fp16_to_f32(0x8400) == -std::ldexp(1.0f, -14) && std::isinf(fp16_to_f32(0x7C00));
        for (uint32_t v = 0; v < 0x7C00 && h; ++v)  // every finite half round-trips exactly
            h = f32_to_fp16(fp16_to_f32(static_cast<uint16_t>(v))) == v &&
                f32_to_fp16(fp16_to_f32(static_cast<uint16_t>(v | 0x8000))) == (v | 0x8000);
        report(h, "fp16 <-> fp32: exact decode, RNE encode, all 63488 finite halves round-trip");
    }

    // Native GGUF Q4_0 (18 B) / Q4_1 (20 B): byte layout identical to ggml block_q4_0 / block_q4_1
    {
        std::vector<float> one(32, 0.0f);
        one[0] = -8.0f;  // d = 1 -> nibble 0 at element 0 (low nibble, byte 2)
        one[16] = 7.0f;  // element 16 -> high nibble of qs[0] = 15
        auto q0 = quantize_gguf_q4(GgufQ4::Q4_0, one.data(), 1, 32);
        uint16_t dh;
        std::memcpy(&dh, q0.data(), 2);
        bool l0 = q0.size() == 20 && gguf_q4_bytes(GgufQ4::Q4_0, 1, 32) == 18 && dh == 0x3C00 && q0[2] == 0xF0 && q0[3] == 0x88;
        std::vector<float> ramp(32);
        for (int j = 0; j < 32; ++j) ramp[j] = 0.5f * static_cast<float>(j) - 3.0f;  // min -3, d = 15.5/15
        auto q1 = quantize_gguf_q4(GgufQ4::Q4_1, ramp.data(), 1, 32);
        uint16_t d1, m1;
        std::memcpy(&d1, q1.data(), 2);
        std::memcpy(&m1, q1.data() + 2, 2);
        bool l1 = q1.size() == 20 && d1 == f32_to_fp16(15.5f / 15.0f) && m1 == f32_to_fp16(-3.0f) && (q1[4] & 0xF) == 0 &&
                  (q1[4 + 15] >> 4) == 15;
        report(l0 && l1 && gguf_block_bytes(GgufQ4::Q4_0) == 18 && gguf_block_bytes(GgufQ4::Q4_1) == 20,
               "GGUF layout: Q4_0 = fp16 d | qs[16] (18 B), Q4_1 = fp16 d | fp16 m | qs[16] (20 B), ggml nibble order");

        // Round trip within half a step (+ fp16 rounding of d/m) for random rows, odd block counts.
        Rng rng(11);
        const size_t M = 3, K = 96;  // nb = 3 -> blocks alternate 4-byte / 2-byte alignment
        std::vector<float> w(M * K), back(M * K);
        rng.fill(w, -2.0f, 2.0f);
        bool rt = true;
        for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
            auto q = quantize_gguf_q4(f, w.data(), M, K);
            dequantize_gguf_q4(f, q.data(), M, K, back.data());
            rt = rt && q.size() == pad4(gguf_q4_bytes(f, M, K));
            for (size_t g = 0; g < M * K / 32; ++g) {
                uint16_t h16;
                std::memcpy(&h16, q.data() + g * gguf_block_bytes(f), 2);
                const float d = std::fabs(fp16_to_f32(h16));
                for (size_t j = 0; j < 32; ++j) {
                    const size_t i = g * 32 + j;
                    // clamped side of Q4_0 (nibble 15 for +8 d) may be off by a full step, like llama.cpp
                    const float bound = d * (f == GgufQ4::Q4_0 ? 1.0f : 0.5f) + 4e-3f * std::fabs(w[i]) + 2e-3f;
                    if (std::fabs(w[i] - back[i]) > bound) rt = false;
                }
            }
            // double golden from raw bytes == double gemv over the float dequantization (to fp32 rounding)
            std::vector<float> x(K), y1(M), y2(M);
            rng.fill(x, -1.0f, 1.0f);
            ref::gemv_gguf_q4(f, q.data(), x.data(), y1.data(), M, K);
            ref::gemv(back.data(), x.data(), y2.data(), M, K);
            rt = rt && max_err(y1.data(), y2.data(), M) < 1e-6;
        }
        report(rt, "GGUF Q4_0/Q4_1 round trip (odd nb), raw-byte double golden == dequantized golden");
    }

    // grid_2d covers every group exactly once-or-more and respects max_x
    {
        bool g = true;
        for (uint64_t groups : {1ull, 1000ull, 65535ull, 65536ull, 200001ull}) {
            auto [x, y] = grid_2d(groups, 65535);
            g = g && x <= 65535 && uint64_t(x) * y >= groups && uint64_t(x) * (y - 1) < groups;
        }
        report(g, "grid_2d splits >65535 workgroups into (x, y) without overflow");
    }

    // --device parsing on a synthetic device list
    {
        std::vector<DeviceInfo> devs(4);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel;    devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA;   devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[2].index = 2; devs[2].vendor = Vendor::Software; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[3].index = 3; devs[3].vendor = Vendor::AMD;      devs[3].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[3].device_local_bytes = 16ull << 30;
        devs[1].device_local_bytes = 6ull << 30;
        bool p = select_devices(devs, "all") == std::vector<uint32_t>{0, 1, 2, 3} &&
                 select_devices(devs, "auto") == std::vector<uint32_t>{3} &&
                 select_devices(devs, "intel") == std::vector<uint32_t>{0} &&
                 select_devices(devs, "NVIDIA,intel") == std::vector<uint32_t>{1, 0} &&
                 select_devices(devs, "cpu") == std::vector<uint32_t>{2} &&
                 select_devices(devs, "2,2,0") == std::vector<uint32_t>{2, 0} &&
                 select_devices(devs, "apple").empty();
        bool threw_bad = false, threw_range = false;
        try { select_devices(devs, "geforce"); } catch (const std::invalid_argument&) { threw_bad = true; }
        try { select_devices(devs, "9"); } catch (const std::invalid_argument&) { threw_range = true; }
        report(p && threw_bad && threw_range, "--device all|auto|vendor|index parsing (auto prefers discrete, then VRAM)");
        report(classify_vendor(0x8086, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Intel &&
                   classify_vendor(0x1002, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::AMD &&
                   classify_vendor(0x10DE, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::NVIDIA &&
                   classify_vendor(0x106B, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Apple &&
                   classify_vendor(0x10005, VK_PHYSICAL_DEVICE_TYPE_CPU) == Vendor::Software,
               "vendor classification (Intel/AMD/NVIDIA/Apple/Software)");
    }

    // VkGgufBackend --vulkan-device resolution and weight budget (synthetic devices)
    {
        std::vector<DeviceInfo> devs(3);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel; devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[0].name = "Intel(R) UHD Graphics (ADL-S GT1)"; devs[0].device_local_bytes = 16ull << 30; devs[0].unified_memory = true;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA; devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[1].name = "NVIDIA GeForce RTX 4050 Laptop GPU"; devs[1].device_local_bytes = 6ull << 30;
        devs[2].index = 2; devs[2].vendor = Vendor::Software; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[2].name = "llvmpipe (LLVM 20.1.2, 256 bits)"; devs[2].device_local_bytes = 32ull << 30;
        auto throws = [&](const std::vector<DeviceInfo>& d, const char* spec) {
            try { ink::vkb::pick_device(d, spec); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const std::vector<DeviceInfo> sw_only{devs[2]}, igpu_sw{devs[0], devs[2]};
        bool p = ink::vkb::pick_device(devs, "") == 1 && ink::vkb::pick_device(devs, "auto") == 1 &&
                 ink::vkb::pick_device(devs, "intel") == 0 && ink::vkb::pick_device(devs, "UHD") == 0 &&
                 ink::vkb::pick_device(devs, "rtx") == 1 && ink::vkb::pick_device(devs, "NVIDIA") == 1 &&
                 ink::vkb::pick_device(devs, "llvmpipe") == 2 && ink::vkb::pick_device(devs, "lavapipe") == 2 &&
                 ink::vkb::pick_device(devs, "2") == 2 && ink::vkb::pick_device(igpu_sw, "") == 0 &&
                 throws(devs, "amd") && throws(devs, "7") && throws(sw_only, "") &&
                 ink::vkb::pick_device(sw_only, "llvmpipe") == 2;
        report(p, "--vulkan-device: auto = discrete > integrated (never llvmpipe), index, name/vendor substring");
        const uint64_t G = 1000000000ull;
        DeviceInfo nv = devs[1];
        bool b = ink::vkb::weight_budget_bytes(nv, 0.0, 64 * G) == (6ull << 30) / 10 * 7 &&
                 ink::vkb::weight_budget_bytes(nv, 3.0, 64 * G) == 3 * G;
        nv.device_local_budget = 2ull << 30;  // VK_EXT_memory_budget says only 2 GiB are free
        b = b && ink::vkb::weight_budget_bytes(nv, 0.0, 64 * G) == (2ull << 30) / 10 * 9;
        b = b && ink::vkb::weight_budget_bytes(devs[0], 0.0, 64 * G) == (16ull << 30) / 10 * 7 &&
            ink::vkb::weight_budget_bytes(devs[0], 0.0, 16 * G) == 8 * G &&
            ink::vkb::weight_budget_bytes(devs[0], 14.0, 16 * G) == 8 * G &&
            ink::vkb::weight_budget_bytes(devs[0], 0.0, 4 * G) == 2 * G &&
            ink::vkb::weight_budget_bytes(devs[0], 0.0, 16 * G, true) == (16 * G * 17ull) / 20ull;
        report(b, "Vulkan weight budget: --vram-budget, 70% heap, 90% EXT budget, iGPU 50% copy / 85% zero-copy UMA");

        const uint64_t MiB = 1ull << 20;
        bool c = ink::vkb::resident_kv_cap_bytes(false, 4000 * MiB, 1000 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 1000 * MiB) == 4000 * MiB - 1000 * MiB - 4000 * MiB / 16 &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 3500 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 5000 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 0, 0) == 0;
        report(c, "resident KV cap: discrete 25% of budget; shared RAM gets the budget the dense weights leave");

        using F = warpgrid::vulkan::VkKvFmt;
        using FV = std::vector<F>;
        bool kc = ink::vkb::resident_kv_candidates(true, false, false, false, true) == FV{F::F32, F::F16, F::Q8, F::Q4} &&
                  ink::vkb::resident_kv_candidates(true, false, false, true, true) == FV{F::F16, F::Q8, F::Q4} &&
                  ink::vkb::resident_kv_candidates(true, true, false, false, true) == FV{F::Q4} &&
                  ink::vkb::resident_kv_candidates(true, false, true, true, true) == FV{F::Q8, F::Q4} &&
                  ink::vkb::resident_kv_candidates(false, true, false, false, true) == FV{F::F32} &&
                  ink::vkb::resident_kv_candidates(false, false, false, true, true) == FV{F::F32} &&
                  ink::vkb::resident_kv_candidates(true, false, false, true, false) == FV{F::Q8, F::Q4} &&
                  ink::vkb::resident_kv_candidates(false, false, false, false, false) == FV{F::F32} &&
                  ink::vkb::resident_kv_candidates(false, false, false, true, false) == FV{F::F32};
        report(kc, "resident KV candidates: F32, F16, Q8, Q4 by default; --kv-int4/--kv-q8 and --vulkan-kv-fp16 narrow them");

        const uint64_t big = 1ull << 40;
        bool kb = ink::vkb::resident_kv_budget(F::F32, false, 4000 * MiB, big, 1000 * MiB) == 1000 * MiB &&
                  ink::vkb::resident_kv_budget(F::F16, false, 4000 * MiB, big, 1000 * MiB) == 1000 * MiB &&
                  ink::vkb::resident_kv_budget(F::Q8, false, 3000 * MiB, big, 1000 * MiB) == 1000 * MiB &&
                  ink::vkb::resident_kv_budget(F::Q4, false, 5000 * MiB, big, 1000 * MiB) == 2000 * MiB &&
                  ink::vkb::resident_kv_budget(F::F16, true, 4000 * MiB, big, 1000 * MiB) ==
                      4000 * MiB - 1000 * MiB - 4000 * MiB / 16 &&
                  ink::vkb::resident_kv_budget(F::Q4, true, 5000 * MiB, big, 4000 * MiB) == 2000 * MiB &&
                  ink::vkb::resident_kv_budget(F::F16, true, 4000 * MiB, 700 * MiB, 1000 * MiB) == 700 * MiB;
        report(kb, "resident KV budget: format share of the budget, more on shared RAM, never past the headroom");
    }

    // SPEC-04 Marco PC-1: partition_units, resolve_vulkan_devices, and heterogeneous TP anti-straggler planner
    {
        // 1) Proportional sharding (50/50, 42/58, 90/10, K-quant align=256, minimal units)
        auto s50 = partition_units(4096, {0.5, 0.5}, 1);
        auto s42 = partition_units(1000, {456.0, 640.0}, 1);
        auto skq = partition_units(4096, {0.88, 0.12}, 256);
        auto s1u = partition_units(256, {0.88, 0.12}, 256);
        auto s2u = partition_units(512, {0.95, 0.05}, 256);
        // Regression test (H2): zero-bumped shards must NOT receive a second unit over higher-quota shards
        auto sh2 = partition_units(7, {0.46, 0.26, 0.14, 0.14}, 1);
        bool ok_part = s50.size() == 2 && s50[0].offset == 0 && s50[0].count == 2048 && s50[1].offset == 2048 && s50[1].count == 2048 &&
                       s42.size() == 2 && s42[0].count + s42[1].count == 1000 && s42[0].count == 416 && s42[1].count == 584 &&
                       skq.size() == 2 && skq[0].count % 256 == 0 && skq[1].count % 256 == 0 && skq[0].count + skq[1].count == 4096 &&
                       skq[0].count == 3584 && skq[1].count == 512 &&
                       s1u[0].count == 256 && s1u[1].count == 0 &&
                       s2u[0].count == 256 && s2u[1].count == 256 &&
                       sh2[0].count == 3 && sh2[1].count == 2 && sh2[2].count == 1 && sh2[3].count == 1;
        report(ok_part, "PC-1 partition_units: 50/50, 42/58, K-quant 256-align, zero-bump remainder guard");

        // 2) resolve_vulkan_devices
        std::vector<DeviceInfo> devs(4);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel; devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[0].name = "Intel UHD"; devs[0].device_local_bytes = 16ull << 30; devs[0].unified_memory = true;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA; devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[1].name = "NVIDIA RTX 4050"; devs[1].device_local_bytes = 6ull << 30;
        devs[2].index = 2; devs[2].vendor = Vendor::AMD; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[2].name = "AMD Radeon RX 9070"; devs[2].device_local_bytes = 16ull << 30;
        devs[3].index = 3; devs[3].vendor = Vendor::Software; devs[3].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[3].name = "llvmpipe"; devs[3].device_local_bytes = 32ull << 30;
        bool ok_res = resolve_vulkan_devices(devs, "auto") == std::vector<uint32_t>{2, 1, 0} &&
                      resolve_vulkan_devices(devs, "all") == std::vector<uint32_t>{2, 1, 0} &&
                      resolve_vulkan_devices(devs, "nvidia,intel") == std::vector<uint32_t>{1, 0} &&
                      resolve_vulkan_devices(devs, "2,1,2") == std::vector<uint32_t>{2, 1};
        bool bad_threw = false;
        try { resolve_vulkan_devices(devs, "99"); } catch (const std::invalid_argument&) { bad_threw = true; }
        report(ok_res && bad_threw, "PC-1 resolve_vulkan_devices: auto/all excludes sw, discrete-first, dedup");

        // 3) plan_heterogeneous_tp: symmetric 2x Arc B580 (50/50), asymmetric Arc B580 + RX 9070 (42/58),
        //    anti-straggler RTX 4050 + Intel UHD UMA (auto vs --tp-force), and slow chipset dGPU guard
        auto mk = [](uint32_t idx, const char* name, Vendor v, bool uma, double bw, double link, double lat_us, uint64_t vram) {
            GpuTopologyEntry e;
            e.info.index = idx; e.info.name = name; e.info.vendor = v;
            e.info.type = uma ? VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU : VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            e.info.device_local_bytes = vram;
            e.is_uma = uma;
            e.has_rebar = !uma;
            e.bw_vram_gbps = bw;
            e.bw_h2d_gbps = link;
            e.bw_d2h_gbps = link;
            e.sync_lat_us = lat_us;
            return e;
        };
        // Case A: 2x Intel Arc B580 (12 GB, 456 GB/s each) -> 50/50 TP
        std::vector<GpuTopologyEntry> pair_b580 = {
            mk(0, "Intel Arc B580 #0", Vendor::Intel, false, 456.0, 24.0, 12.0, 12ull << 30),
            mk(1, "Intel Arc B580 #1", Vendor::Intel, false, 456.0, 24.0, 12.0, 12ull << 30),
        };
        auto plan_a = plan_heterogeneous_tp(pair_b580, false, 16'000'000'000ull, 32, 4096);
        bool ok_a = plan_a.tp_entry_indices.size() == 2 && !plan_a.anti_straggler_triggered &&
                    std::fabs(plan_a.tp_weights[0] - 0.5) < 1e-6 && std::fabs(plan_a.tp_weights[1] - 0.5) < 1e-6 &&
                    plan_a.tp_est_step_ms < plan_a.single_best_step_ms;

        // Case B: Intel Arc B580 (456 GB/s) + AMD RX 9070 (640 GB/s) -> 41.6%/58.4% heterogeneous TP
        std::vector<GpuTopologyEntry> het_amd_intel = {
            mk(0, "Intel Arc B580", Vendor::Intel, false, 456.0, 24.0, 14.0, 12ull << 30),
            mk(1, "AMD RX 9070", Vendor::AMD, false, 640.0, 26.0, 14.0, 16ull << 30),
        };
        auto plan_b = plan_heterogeneous_tp(het_amd_intel, false, 16'000'000'000ull, 32, 4096);
        bool ok_b = plan_b.tp_entry_indices.size() == 2 && !plan_b.anti_straggler_triggered &&
                    std::fabs(plan_b.tp_weights[0] - 640.0 / (640.0 + 456.0)) < 1e-3 &&
                    std::fabs(plan_b.tp_weights[1] - 456.0 / (640.0 + 456.0)) < 1e-3 &&
                    plan_b.tp_est_step_ms < plan_b.single_best_step_ms;

        // Case C: RTX 4050 (192 GB/s) + Intel UHD iGPU (25 GB/s UMA) -> auto excludes iGPU; --tp-force enables 2-GPU TP
        std::vector<GpuTopologyEntry> rtx_uhd = {
            mk(0, "NVIDIA RTX 4050", Vendor::NVIDIA, false, 192.0, 12.0, 18.0, 6ull << 30),
            mk(1, "Intel UHD UMA", Vendor::Intel, true, 25.0, 20.0, 40.0, 16ull << 30),
        };
        auto plan_c_auto = plan_heterogeneous_tp(rtx_uhd, false, 5'000'000'000ull, 32, 4096);
        bool ok_c_auto = plan_c_auto.tp_entry_indices.size() == 1 && plan_c_auto.tp_entry_indices[0] == 0 &&
                         plan_c_auto.anti_straggler_triggered && rtx_uhd[1].role == GpuRole::Auxiliary;
        auto plan_c_force = plan_heterogeneous_tp(rtx_uhd, true, 5'000'000'000ull, 32, 4096);
        bool ok_c_force = plan_c_force.tp_entry_indices.size() == 2 && plan_c_force.forced &&
                          plan_c_force.tp_weights[0] > 0.85 && plan_c_force.tp_weights[1] > 0.10;

        // Case D: Fast dGPU + very slow high-latency chipset dGPU -> anti-straggler holds slow dGPU as ExpertOrPipeline
        std::vector<GpuTopologyEntry> fast_slow = {
            mk(0, "AMD RX 9070", Vendor::AMD, false, 640.0, 26.0, 12.0, 16ull << 30),
            mk(1, "Slow Chipset GPU", Vendor::Intel, false, 35.0, 2.0, 450.0, 4ull << 30),
        };
        auto plan_d = plan_heterogeneous_tp(fast_slow, false, 5'000'000'000ull, 32, 4096);
        bool ok_d = plan_d.tp_entry_indices.size() == 1 && plan_d.anti_straggler_triggered &&
                    fast_slow[1].role == GpuRole::ExpertOrPipeline;

        report(ok_a && ok_b && ok_c_auto && ok_c_force && ok_d,
               "PC-1 plan_heterogeneous_tp: 2xB580 (50/50), B580+RX9070 (42/58), RTX+UHD anti-straggler + --tp-force");
    }
}

// ---------------------------------------------------------------------------
// Device kernel parity
// ---------------------------------------------------------------------------
std::vector<float> rand_vec(Rng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    rng.fill(v, lo, hi);
    return v;
}

void run_one(VkContext& ctx, const std::function<void(VkBatch&)>& rec) {
    VkBatch b(ctx, 16);
    b.begin();
    rec(b);
    b.end();
    b.submit_wait();
}

uint32_t ggml_type_of(GgufFmt f) {
    switch (f) {
        case GgufFmt::Q4_0: return ink::gguf::GGML_Q4_0;
        case GgufFmt::Q4_1: return ink::gguf::GGML_Q4_1;
        case GgufFmt::Q8_0: return ink::gguf::GGML_Q8_0;
        case GgufFmt::Q4_K: return ink::gguf::GGML_Q4_K;
        case GgufFmt::Q5_K: return ink::gguf::GGML_Q5_K;
        default: return ink::gguf::GGML_Q6_K;
    }
}

// Native GGUF Q8_0 (34 B) / Q4_K (144 B) / Q5_K (176 B) / Q6_K (210 B) GEMV (T = 1) and batched GEMM (T = 4)
void gguf_kquant_parity(VkContext& ctx, const VkKernels& k, Rng& rng) {
    using Shape = std::pair<uint32_t, uint32_t>;
    const std::vector<Shape> s32 = {{513, 2048}, {77, 4128}, {1, 32}, {3, 96}, {9, 352}};
    const std::vector<Shape> s256 = {{513, 2048}, {77, 768}, {1, 256}, {9, 1280}, {130, 4352}};
    for (GgufFmt f : {GgufFmt::Q8_0, GgufFmt::Q4_K, GgufFmt::Q5_K, GgufFmt::Q6_K, GgufFmt::Q4_0, GgufFmt::Q4_1}) {
        const bool fresh = f == GgufFmt::Q8_0 || f == GgufFmt::Q4_K || f == GgufFmt::Q5_K || f == GgufFmt::Q6_K;
        const auto& shapes = gguf_fmt_block_elems(f) == 32 ? s32 : s256;
        const uint32_t type = ggml_type_of(f);
        char fname[48];
        std::snprintf(fname, sizeof(fname), "gemv_%s_gguf(%uB)", gguf_fmt_name(f), gguf_fmt_block_bytes(f));
        for (auto [M, K] : shapes) {
            if (!fresh && M != 77) continue;  // Q4_0 / Q4_1 single-token paths are covered above; batch one shape
            const size_t rb = ink::gguf::row_bytes(type, K), raw = size_t(M) * rb;
            if (raw != gguf_fmt_bytes(f, M, K)) {
                report(false, std::string(fname) + " row size disagrees with gguf_loader");
                continue;
            }
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f);
            std::vector<uint8_t> q(pad4(raw), 0);
            std::vector<float> deq(size_t(M) * K);
            for (uint32_t r = 0; r < M; ++r) {
                ink::gguf::quantize_row(type, W.data() + size_t(r) * K, q.data() + size_t(r) * rb, K);
                ink::gguf::dequant_row(type, q.data() + size_t(r) * rb, deq.data() + size_t(r) * K, K);
            }
            VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw);
            for (uint32_t T : {1u, 4u}) {
                if (!fresh && T == 1) continue;
                auto x = rand_vec(rng, size_t(T) * K, -1.0f, 1.0f), y0 = rand_vec(rng, size_t(T) * M, -1.0f, 1.0f);
                VkBuf bx(ctx, x.size() * 4), by(ctx, y0.size() * 4);
                bx.upload(x);
                for (bool acc : {false, true}) {
                    std::vector<float> want = y0;
                    for (uint32_t t = 0; t < T; ++t)
                        ref::gemv(deq.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K, acc);
                    by.upload(y0);
                    run_one(ctx, [&](VkBatch& b) { k.gemv_gguf(b, f, bW, bx, by, M, K, acc, T); });
                    char nm[128];
                    std::snprintf(nm, sizeof(nm), "%s M=%u K=%u T=%u%s%s", fname, M, K, T, acc ? " +=" : "",
                                  rb % 4 ? " (row 2 mod 4 B)" : "");
                    parity(nm, by.download_vec<float>(y0.size()), want);
                }
            }
        }
    }
    // gemv_f32 batched
    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{130, 1024}, {3, 4}}) {
        const uint32_t T = 4;
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, size_t(T) * K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, size_t(T) * M, -1.0f, 1.0f);
        VkBuf bW(ctx, W.size() * 4), bx(ctx, x.size() * 4), by(ctx, y0.size() * 4);
        bW.upload(W);
        bx.upload(x);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            for (uint32_t t = 0; t < T; ++t) ref::gemv(W.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K, acc);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bW, bx, by, M, K, acc, T); });
            parity("gemv_f32 M=" + std::to_string(M) + " K=" + std::to_string(K) + " T=4" + (acc ? " +=" : ""),
                   by.download_vec<float>(y0.size()), want);
        }
    }
    // T < k.effective_prefill_min_t() uses batched GEMV (bit-exact with T=1); T >= k.effective_prefill_min_t() uses 2D 64x64x16 tiled GEMM
    {
        const uint32_t M = 67, K = 512;
        const uint32_t t_min = k.effective_prefill_min_t();
        const uint32_t t_big = std::max(67u, t_min + 3);  // crosses BN=64 tile boundary and BM=64 row boundary
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, size_t(t_big) * K, -1.0f, 1.0f);
        std::vector<uint8_t> q(pad4(gguf_fmt_bytes(GgufFmt::Q6_K, M, K)), 0);
        const size_t rb = ink::gguf::row_bytes(ink::gguf::GGML_Q6_K, K);
        for (uint32_t r = 0; r < M; ++r) ink::gguf::quantize_row(ink::gguf::GGML_Q6_K, W.data() + size_t(r) * K, q.data() + r * rb, K);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), size_t(M) * rb), bx(ctx, x.size() * 4);
        VkBuf b1(ctx, M * 4), b3(ctx, 3 * M * 4), btmin(ctx, size_t(t_min) * M * 4), bbig(ctx, size_t(t_big) * M * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) {
            k.gemv_q6_k_gguf(b, bW, bx, b1, M, K, false, 1);
            k.gemv_q6_k_gguf(b, bW, bx, b3, M, K, false, 3);
            k.gemv_q6_k_gguf(b, bW, bx, btmin, M, K, false, t_min);
            k.gemv_q6_k_gguf(b, bW, bx, bbig, M, K, false, t_big);
        });
        const auto y1 = b1.download_vec<float>(M), y3 = b3.download_vec<float>(3 * M);
        const auto ytmin = btmin.download_vec<float>(size_t(t_min) * M), ybig = bbig.download_vec<float>(size_t(t_big) * M);
        report(std::memcmp(y1.data(), y3.data(), M * 4) == 0, "gemv_q6_k_gguf T=1 == token 0 of T=3 (bit-exact)");
        report(std::memcmp(ytmin.data(), ybig.data(), size_t(t_min) * M * 4) == 0,
               "gemm_q6_k_gguf T=kPrefillMinT == tokens 0..kPrefillMinT-1 of T=67 (bit-exact)");
        std::vector<float> ybig_tok0(ybig.begin(), ybig.begin() + M);
        parity("gemm_q6_k_gguf T=67 tok 0 vs T=1 GEMV", ybig_tok0, y1, 1e-4);
    }
    // 2D 64x64x16 tiled prefill GEMM parity across ALL 7 formats (non-multiple M=137, T=67, acc=false/true)
    {
        const uint32_t M = 137, K = 512, T = 67;  // > 2*BM, > BN, exercises full + partial row & token tiles
        auto x = rand_vec(rng, size_t(T) * K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, size_t(T) * M, -1.0f, 1.0f);
        VkBuf bx(ctx, x.size() * 4), by(ctx, y0.size() * 4);
        bx.upload(x);
        // F32 tiled GEMM (including K=48 which is multiple of 16 but not 32)
        for (uint32_t Kf : {48u, 512u}) {
            auto Wf = rand_vec(rng, size_t(M) * Kf, -1.0f, 1.0f);
            auto xf = rand_vec(rng, size_t(T) * Kf, -1.0f, 1.0f);
            VkBuf bWf(ctx, Wf.size() * 4), bxf(ctx, xf.size() * 4);
            bWf.upload(Wf);
            bxf.upload(xf);
            for (bool acc : {false, true}) {
                std::vector<float> want = y0;
                for (uint32_t t = 0; t < T; ++t)
                    ref::gemv(Wf.data(), xf.data() + size_t(t) * Kf, want.data() + size_t(t) * M, M, Kf, acc);
                by.upload(y0);
                run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bWf, bxf, by, M, Kf, acc, T); });
                parity("gemm_f32 2D M=137 K=" + std::to_string(Kf) + " T=67" + (acc ? " +=" : ""),
                       by.download_vec<float>(y0.size()), want);
            }
        }
        // All 6 native GGUF formats on 2D tiled GEMM
        for (GgufFmt fmt : {GgufFmt::Q4_0, GgufFmt::Q4_1, GgufFmt::Q8_0, GgufFmt::Q4_K, GgufFmt::Q5_K, GgufFmt::Q6_K}) {
            const uint32_t gtype = ggml_type_of(fmt);
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f);
            const size_t rb = ink::gguf::row_bytes(gtype, K);
            std::vector<uint8_t> q(pad4(size_t(M) * rb), 0);
            std::vector<float> Wdq(size_t(M) * K);
            for (uint32_t r = 0; r < M; ++r) {
                ink::gguf::quantize_row(gtype, W.data() + size_t(r) * K, q.data() + r * rb, K);
                ink::gguf::dequant_row(gtype, q.data() + r * rb, Wdq.data() + size_t(r) * K, K);
            }
            VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), size_t(M) * rb);
            for (bool acc : {false, true}) {
                std::vector<float> want = y0;
                for (uint32_t t = 0; t < T; ++t)
                    ref::gemv(Wdq.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K, acc);
                by.upload(y0);
                run_one(ctx, [&](VkBatch& b) { k.gemv_gguf(b, fmt, bW, bx, by, M, K, acc, T); });
                parity(std::string("gemm_") + gguf_fmt_name(fmt) + "_gguf 2D M=137 K=512 T=67" + (acc ? " +=" : ""),
                       by.download_vec<float>(y0.size()), want, 1e-4);
            }
        }
        // Boundary shapes: M=1 (heavy row clamping), exact tile M=64 T=64, and M=0 safe no-op
        for (auto [Mb, Tb] : {std::pair<uint32_t, uint32_t>{1u, spirv::kPrefillMinT}, {64u, 64u}}) {
            const uint32_t Kb = 256;
            auto Wb = rand_vec(rng, size_t(Mb) * Kb, -1.0f, 1.0f);
            auto xb = rand_vec(rng, size_t(Tb) * Kb, -1.0f, 1.0f);
            const size_t rb = ink::gguf::row_bytes(ink::gguf::GGML_Q4_K, Kb);
            std::vector<uint8_t> qb(pad4(size_t(Mb) * rb), 0);
            std::vector<float> Wdq(size_t(Mb) * Kb);
            for (uint32_t r = 0; r < Mb; ++r) {
                ink::gguf::quantize_row(ink::gguf::GGML_Q4_K, Wb.data() + size_t(r) * Kb, qb.data() + r * rb, Kb);
                ink::gguf::dequant_row(ink::gguf::GGML_Q4_K, qb.data() + r * rb, Wdq.data() + size_t(r) * Kb, Kb);
            }
            VkBuf bWb = make_gguf_weight_buffer(ctx, qb.data(), size_t(Mb) * rb);
            VkBuf bxb(ctx, xb.size() * 4), byb(ctx, size_t(Tb) * Mb * 4);
            bxb.upload(xb);
            std::vector<float> want(size_t(Tb) * Mb, 0.0f);
            for (uint32_t t = 0; t < Tb; ++t)
                ref::gemv(Wdq.data(), xb.data() + size_t(t) * Kb, want.data() + size_t(t) * Mb, Mb, Kb, false);
            run_one(ctx, [&](VkBatch& b) {
                k.gemv_q4_k_gguf(b, bWb, bxb, byb, 0, Kb, false, Tb);  // M=0 no-op
                k.gemv_q4_k_gguf(b, bWb, bxb, byb, Mb, Kb, false, Tb);
            });
            parity("gemm_Q4_K_gguf 2D boundary M=" + std::to_string(Mb) + " K=256 T=" + std::to_string(Tb),
                   byb.download_vec<float>(want.size()), want, 1e-4);
        }
        // Odd total block count G (2-byte pad4 tail) on half-word-aligned formats + NaN overwrite (acc=false)
        for (auto [fmt, Ko] : {std::pair<GgufFmt, uint32_t>{GgufFmt::Q4_0, 32u}, {GgufFmt::Q8_0, 32u}, {GgufFmt::Q6_K, 256u}}) {
            const uint32_t Mo = 1, To = spirv::kPrefillMinT;
            const uint32_t gtype = ggml_type_of(fmt);
            auto Wo = rand_vec(rng, Ko, -1.0f, 1.0f);
            auto xo = rand_vec(rng, size_t(To) * Ko, -1.0f, 1.0f);
            const size_t rb = ink::gguf::row_bytes(gtype, Ko);
            std::vector<uint8_t> qo(pad4(rb), 0);
            std::vector<float> Wdq(Ko);
            ink::gguf::quantize_row(gtype, Wo.data(), qo.data(), Ko);
            ink::gguf::dequant_row(gtype, qo.data(), Wdq.data(), Ko);
            VkBuf bWo = make_gguf_weight_buffer(ctx, qo.data(), rb);
            VkBuf bxo(ctx, xo.size() * 4), byo(ctx, size_t(To) * Mo * 4);
            bxo.upload(xo);
            std::vector<float> nans(size_t(To) * Mo, std::numeric_limits<float>::quiet_NaN());
            byo.upload(nans);
            std::vector<float> want(size_t(To) * Mo, 0.0f);
            for (uint32_t t = 0; t < To; ++t)
                ref::gemv(Wdq.data(), xo.data() + size_t(t) * Ko, want.data() + size_t(t) * Mo, Mo, Ko, false);
            run_one(ctx, [&](VkBatch& b) { k.gemv_gguf(b, fmt, bWo, bxo, byo, Mo, Ko, false, To); });
            parity(std::string("gemm_") + gguf_fmt_name(fmt) + "_gguf 2D odd-G M=1 K=" + std::to_string(Ko) + " NaN-safe",
                   byo.download_vec<float>(want.size()), want, 1e-4);
        }
        // gemv_f32 fallback when T >= kPrefillMinT but K % 16 != 0
        {
            const uint32_t Mf = 7, Kf = 20, Tf = spirv::kPrefillMinT;
            auto Wf = rand_vec(rng, size_t(Mf) * Kf, -1.0f, 1.0f);
            auto xf = rand_vec(rng, size_t(Tf) * Kf, -1.0f, 1.0f);
            VkBuf bWf(ctx, Wf.size() * 4), bxf(ctx, xf.size() * 4), byf(ctx, size_t(Tf) * Mf * 4);
            bWf.upload(Wf);
            bxf.upload(xf);
            std::vector<float> want(size_t(Tf) * Mf, 0.0f);
            for (uint32_t t = 0; t < Tf; ++t)
                ref::gemv(Wf.data(), xf.data() + size_t(t) * Kf, want.data() + size_t(t) * Mf, Mf, Kf, false);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bWf, bxf, byf, Mf, Kf, false, Tf); });
            parity("gemv_f32 fallback K=20 (K%16!=0) T=16", byf.download_vec<float>(want.size()), want);
        }
    }
    // argument checks
    {
        const uint32_t M = 8, K = 256;
        std::vector<uint8_t> q(pad4(gguf_fmt_bytes(GgufFmt::Q4_K, M, K)), 0);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), q.size()), bx(ctx, K * 4), by(ctx, 4 * M * 4);
        auto throws = [&](auto&& fn) {
            try { run_one(ctx, fn); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const uint32_t zmax = ctx.info().max_wg_count[2];
        report(throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, 2); }) &&    // x holds 1 token
                   throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, 160, false, 1); }) &&  // K % 256
                   throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, 0); }) &&
                   (zmax == UINT32_MAX || throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, zmax + 1); })),
               "batched GGUF GEMM rejects short x/y bindings, K % block != 0, T = 0, T > maxWorkGroupCount.z");
    }
}

void kernel_parity(VkContext& ctx, const VkKernels& k) {
    Rng rng(42);

    for (auto [rows, n] : {std::pair<uint32_t, uint32_t>{3, 1000}, {2, 4096}, {1, 7}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -3.0f, 3.0f), w = rand_vec(rng, n, 0.5f, 1.5f);
        std::vector<float> want(x.size());
        ref::rmsnorm(x.data(), w.data(), want.data(), rows, n, 1e-6f);
        VkBuf bx(ctx, x.size() * 4), bw(ctx, w.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        bw.upload(w);
        run_one(ctx, [&](VkBatch& b) { k.rmsnorm(b, bx, bw, by, rows, n, 1e-6f); });
        parity("rmsnorm_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), by.download_vec<float>(x.size()), want);
    }

    for (uint32_t n : {1u, 1000u, 100003u}) {
        auto g = rand_vec(rng, n, -12.0f, 12.0f), u = rand_vec(rng, n, -2.0f, 2.0f);
        std::vector<float> want(n);
        ref::silu_mul(g.data(), u.data(), want.data(), n);
        VkBuf bg(ctx, n * 4), bu(ctx, n * 4), bo(ctx, n * 4);
        bg.upload(g);
        bu.upload(u);
        run_one(ctx, [&](VkBatch& b) { k.silu_mul(b, bg, bu, bo, n); });
        parity("silu_mul_f32 n=" + std::to_string(n), bo.download_vec<float>(n), want);
    }

    for (uint32_t n : {1u, 1000u, 16384u}) {
        auto g = rand_vec(rng, n, -6.0f, 6.0f), u = rand_vec(rng, n, -2.0f, 2.0f);
        std::vector<float> want(n);
        ref::gelu_mul(g.data(), u.data(), want.data(), n);
        VkBuf bg(ctx, n * 4), bu(ctx, n * 4), bo(ctx, n * 4);
        bg.upload(g);
        bu.upload(u);
        run_one(ctx, [&](VkBatch& b) { k.gelu_mul(b, bg, bu, bo, n); });
        parity("gelu_mul_f32 n=" + std::to_string(n), bo.download_vec<float>(n), want);
    }

    for (uint32_t T : {1u, 32u}) {
        const uint32_t M = 96, K = 128;
        auto wf = rand_vec(rng, M * K, -1.0f, 1.0f);
        auto xf = rand_vec(rng, T * K, -1.0f, 1.0f);
        std::vector<uint16_t> wh(M * K);
        std::vector<float> wd(M * K);
        for (size_t i = 0; i < wf.size(); ++i) {
            wh[i] = f32_to_fp16(wf[i]);
            wd[i] = fp16_to_f32(wh[i]);
        }
        std::vector<float> want(T * M, 0.0f);
        for (uint32_t t = 0; t < T; ++t)
            ref::gemv(wd.data(), xf.data() + t * K, want.data() + t * M, M, K, false);
        VkBuf bw = make_gguf_weight_buffer(ctx, wh.data(), wh.size() * 2);
        VkBuf bx(ctx, xf.size() * 4), by(ctx, want.size() * 4);
        bx.upload(xf);
        run_one(ctx, [&](VkBatch& b) { k.gemv_gguf(b, GgufFmt::F16, bw, bx, by, M, K, false, T); });
        parity("gemv_f16_gguf T=" + std::to_string(T), by.download_vec<float>(want.size()), want, 1e-3);
    }

    {
        const uint32_t blk_sz = 64, n_blocks = 4, seq = 150, nh = 4, nkv = 2, hd = 64, T = 4;
        const uint32_t start_pos = seq - T;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const std::vector<uint32_t> pt = {3u, 1u, 0u, 2u};
        auto q = rand_vec(rng, T * nh * hd, -1.0f, 1.0f);
        auto k_lin = rand_vec(rng, seq * nkv * hd, -1.0f, 1.0f);
        auto v_lin = rand_vec(rng, seq * nkv * hd, -1.0f, 1.0f);
        std::vector<float> k_paged(n_blocks * blk_sz * nkv * hd, 0.0f);
        std::vector<float> v_paged(n_blocks * blk_sz * nkv * hd, 0.0f);
        for (uint32_t s = 0; s < seq; ++s) {
            const uint32_t ps = pt[s / blk_sz] * blk_sz + (s % blk_sz);
            std::memcpy(&k_paged[ps * nkv * hd], &k_lin[s * nkv * hd], nkv * hd * sizeof(float));
            std::memcpy(&v_paged[ps * nkv * hd], &v_lin[s * nkv * hd], nkv * hd * sizeof(float));
        }
        std::vector<float> want(T * nh * hd, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            ref::attn_decode(&q[t * nh * hd], k_lin.data(), v_lin.data(), &want[t * nh * hd],
                             start_pos + t + 1, nh, nkv, hd, scale);
        }
        VkBuf bq(ctx, q.size() * 4), bk(ctx, k_paged.size() * 4), bv(ctx, v_paged.size() * 4);
        VkBuf bo(ctx, want.size() * 4), bpt(ctx, pt.size() * 4);
        bq.upload(q);
        bk.upload(k_paged);
        bv.upload(v_paged);
        bpt.upload(pt);
        run_one(ctx, [&](VkBatch& b) {
            k.attn_paged(b, bq, bk, bv, bo, bpt, start_pos, nh, nkv, hd, 0, blk_sz, scale, T);
        });
        parity("attn_paged_f32 shuffled page_table T=4 seq=150", bo.download_vec<float>(want.size()), want);
    }

    struct RopeCase { uint32_t pos, hd, heads; float theta; };
    for (auto c : {RopeCase{0, 64, 4, 10000.0f}, RopeCase{7, 128, 8, 10000.0f}, RopeCase{123, 64, 32, 500000.0f},
                   RopeCase{1023, 128, 8, 500000.0f}, RopeCase{32767, 128, 2, 1000000.0f},
                   RopeCase{131071, 128, 4, 10000000.0f}, RopeCase{spirv::kRopeMaxPos - 1, 64, 2, 10000.0f},
                   // fp32 floor(ph/2pi + 0.5) picks the adjacent period here (r = -3.1698 before the wrap fix)
                   RopeCase{1647492, 128, 4, 10000.0f}, RopeCase{1647492, 128, 4, 500000.0f}}) {
        auto x = rand_vec(rng, size_t(c.heads) * c.hd, -2.0f, 2.0f);
        auto want = x;
        ref::rope(want.data(), c.pos, c.hd, c.heads, c.theta);
        VkBuf bx(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.rope(b, bx, c.pos, c.hd, c.heads, c.theta); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "rope_f32 pos=%u hd=%u heads=%u theta=%.0f", c.pos, c.hd, c.heads, c.theta);
        parity(nm, bx.download_vec<float>(x.size()), want);
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 1024}, {64, 4096}, {3, 4}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, W.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(W);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bW, bx, by, M, K, acc); });
            parity("gemv_f32 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 2048}, {128, 14336}, {1, 32}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto q = quantize_q4_0(W.data(), M, K);
        dequantize_q4_0(q.data(), M, K, W.data());  // golden = exact GPU weights
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, q.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(q);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_q4_0(b, bW, bx, by, M, K, acc); });
            parity("gemv_q4_0 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    // Native GGUF Q4_0 (18 B) / Q4_1 (20 B) straight from the raw tensor bytes vs the exact double golden.
    // nb odd (K = 96, 4128) makes consecutive blocks alternate between 4-byte and 2-byte alignment and
    // leaves M*nb*18 = 2 mod 4 (padded tail); M % 8 != 0 exercises the tail rows of the row tile.
    for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
        const char* fname = f == GgufQ4::Q4_0 ? "gemv_q4_0_gguf(18B)" : "gemv_q4_1_gguf(20B)";
        for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 2048}, {128, 14336}, {1, 32}, {3, 96}, {77, 4128},
                            {2048, 8192}}) {
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
            auto q = quantize_gguf_q4(f, W.data(), M, K);
            auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
            const size_t raw = gguf_q4_bytes(f, M, K);
            VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw), bx(ctx, K * 4), by(ctx, M * 4);
            bx.upload(x);
            for (bool acc : {false, true}) {
                std::vector<float> want = y0;
                ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K, acc);
                by.upload(y0);
                run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, bW, bx, by, M, K, acc); });
                parity(std::string(fname) + " M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                       by.download_vec<float>(M), want);
            }
        }
        // Tensor living inside a bigger "mmap'd file" buffer: bound at an aligned offset, no copy/requant.
        {
            const uint32_t M = 33, K = 160;  // nb = 5 (odd)
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
            auto q = quantize_gguf_q4(f, W.data(), M, K);
            const uint64_t align = std::max<uint64_t>(32, ctx.info().min_storage_offset_align);
            const uint64_t off = ((1000 + align - 1) / align) * align, raw = gguf_q4_bytes(f, M, K);
            std::vector<uint8_t> file(off + pad4(raw), 0xA5);  // junk before and after the tensor
            std::memcpy(file.data() + off, q.data(), raw);
            VkBuf bfile(ctx, file.size()), bx(ctx, K * 4), by(ctx, M * 4);
            bfile.upload(file.data(), file.size());
            bx.upload(x);
            std::vector<float> want(M);
            ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K);
            run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, BufView(bfile, off, pad4(raw)), bx, by, M, K); });
            parity(std::string(fname) + " tensor @offset " + std::to_string(off) + " of a file buffer",
                   by.download_vec<float>(M), want);
            bool threw = false;
            try {
                run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, BufView(bfile, off, raw - 4), bx, by, M, K); });
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            report(threw, std::string(fname) + " rejects a weight binding shorter than the padded tensor");
        }
    }

    // fp16 subnormal d/m scales must decode exactly (GLSL UnpackHalf2x16 may flush them to zero). One
    // row per scale pattern; nibbles and x are chosen so every product in a row has the same sign (no
    // cancellation), and x ~ 2^24 so the outputs are O(1): a flushed scale gives a relative error of 1
    // (parity()'s max(1, |ref|) floor would hide it), so the check is relative per row and got != 0.
    // nb = 3 (odd) puts Q4_0 blocks on both 4-byte and 2-byte offsets.
    for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
        const char* fname = f == GgufQ4::Q4_0 ? "gemv_q4_0_gguf(18B)" : "gemv_q4_1_gguf(20B)";
        // {d, m}: subnormals of both signs (min, max, mid), signed zero m, normal controls.
        const std::vector<std::pair<uint16_t, uint16_t>> scales = {
            {0x0001, 0x0001}, {0x03FF, 0x0200}, {0x8001, 0x8001}, {0x83FF, 0x8000}, {0x0200, 0x03FF},
            {0x0001, 0x0000}, {0x8200, 0x83FF}, {0x0400, 0x0001}, {0x3C00, 0x0002}};
        const uint32_t M = static_cast<uint32_t>(scales.size()), K = 96, nb = K / 32;  // M = 9: tail rows
        const size_t bb = gguf_block_bytes(f), raw = gguf_q4_bytes(f, M, K);
        Rng srng(f == GgufQ4::Q4_0 ? 401 : 402);  // own stream: leaves the shared rng sequence untouched
        std::vector<uint8_t> q(raw);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t b = 0; b < nb; ++b) {
                uint8_t* blk = q.data() + (size_t(r) * nb + b) * bb;
                std::memcpy(blk, &scales[r].first, 2);
                if (f == GgufQ4::Q4_1) std::memcpy(blk + 2, &scales[r].second, 2);
                // Q4_0: nibbles 9..15 (q - 8 > 0); Q4_1: 1..15 (d and m share a sign).
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t lo = f == GgufQ4::Q4_0 ? 9 + srng.next() % 7 : 1 + srng.next() % 15;
                    const uint32_t hi = f == GgufQ4::Q4_0 ? 9 + srng.next() % 7 : 1 + srng.next() % 15;
                    blk[(f == GgufQ4::Q4_0 ? 2 : 4) + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        auto x = rand_vec(srng, K, 0.5f, 1.0f);
        for (float& v : x) v *= 0x1.0p24f;
        std::vector<float> want(M);
        ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw), bx(ctx, K * 4), by(ctx, M * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, bW, bx, by, M, K); });
        const auto got = by.download_vec<float>(M);
        bool ok = true;
        double worst = 0;
        size_t wi = 0;
        for (uint32_t r = 0; r < M; ++r) {
            const double rel = std::fabs(double(got[r]) - want[r]) / std::fabs(double(want[r]));
            if (!(rel <= worst)) worst = rel, wi = r;
            ok = ok && want[r] != 0.0f && got[r] != 0.0f && rel <= 1e-5;
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s fp16 subnormal d/m exact (no flush) rel_err=%.2e worst d=0x%04X got=%.6g ref=%.6g",
                      fname, worst, scales[wi].first, double(got[wi]), double(want[wi]));
        report(ok, buf);
    }

    gguf_kquant_parity(ctx, k, rng);

    for (auto [rows, n, amp] : {std::tuple<uint32_t, uint32_t, float>{4, 1000, 20.0f}, {1, 151936, 30.0f}, {2, 1, 5.0f}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -amp, amp);
        std::vector<float> want(x.size());
        ref::softmax(x.data(), want.data(), rows, n);
        VkBuf bx(ctx, x.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.softmax(b, bx, by, rows, n); });
        auto got = by.download_vec<float>(x.size());
        parity("softmax_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), got, want);
        double s = 0;
        for (uint32_t i = 0; i < n; ++i) s += got[i];
        report(std::fabs(s - 1.0) < 1e-4, "softmax_f32 row sums to 1 (n=" + std::to_string(n) + ")");
    }

    struct AttnCase { uint32_t seq, heads, kv, D; };
    for (auto c : {AttnCase{1, 8, 2, 64}, AttnCase{77, 8, 2, 64}, AttnCase{300, 32, 8, 128}, AttnCase{1024, 16, 4, 128},
                   AttnCase{129, 4, 4, 256}, AttnCase{4096, 8, 1, 64}}) {
        auto q = rand_vec(rng, size_t(c.heads) * c.D, -1.0f, 1.0f);
        auto Kc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        auto Vc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        // Sharpen some rows so the online-softmax rescaling path is exercised with large score gaps.
        for (size_t i = 0; i < q.size(); i += 3) q[i] *= 4.0f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
        std::vector<float> want(q.size());
        ref::attn_decode(q.data(), Kc.data(), Vc.data(), want.data(), c.seq, c.heads, c.kv, c.D, scale);
        VkBuf bq(ctx, q.size() * 4), bK(ctx, Kc.size() * 4), bV(ctx, Vc.size() * 4), bO(ctx, q.size() * 4);
        bq.upload(q);
        bK.upload(Kc);
        bV.upload(Vc);
        run_one(ctx, [&](VkBatch& b) { k.attn_decode(b, bq, bK, bV, bO, c.seq, c.heads, c.kv, c.D, scale); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "attn_decode_f32 seq=%u heads=%u kv=%u D=%u", c.seq, c.heads, c.kv, c.D);
        parity(nm, bO.download_vec<float>(q.size()), want);
    }
}

// Several threads share one VkContext + VkKernels: each records its own batches, fills the RoPE
// frequency cache with a fresh (head_dim, theta) and submits on the shared queue; staging uploads /
// downloads go through the shared command pool. Exercises the queue / pool / RoPE-cache mutexes.
void backend_file_upload_test(const DeviceInfo& di) {
    const std::string path = (std::filesystem::temp_directory_path() / ("warpgrid_vk_upload_" + std::to_string((int)getpid()) + ".bin")).string();
    const uint32_t K = 256, N = 96, head = 37;
    Rng rng(4321);
    auto W = rand_vec(rng, size_t(N) * K, -1.0f, 1.0f);
    auto x = rand_vec(rng, size_t(2) * K, -1.0f, 1.0f);
    const size_t q4k_row = ink::gguf::row_bytes(ink::gguf::GGML_Q4_K, K);
    std::vector<uint8_t> Wq(q4k_row * N);
    for (uint32_t r = 0; r < N; ++r)
        ink::gguf::quantize_row(ink::gguf::GGML_Q4_K, W.data() + size_t(r) * K, Wq.data() + r * q4k_row, K);
    const size_t q4k_at = size_t(head) + W.size() * 4;
    {
        std::ofstream f(path, std::ios::binary);
        std::vector<char> pad(head, 7);
        f.write(pad.data(), (std::streamsize)pad.size());
        f.write(reinterpret_cast<const char*>(W.data()), (std::streamsize)(W.size() * 4));
        f.write(reinterpret_cast<const char*>(Wq.data()), (std::streamsize)Wq.size());
        f.write(pad.data(), 11);
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    const size_t len = q4k_at + Wq.size() + 11;
    void* map = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    bool ok = map != MAP_FAILED;
    if (ok) {
        const uint8_t* base = static_cast<const uint8_t*>(map);
        ink::VkGgufBackend file_be, heap_be;
        file_be.init(std::to_string(di.index), 0.0);
        heap_be.init(std::to_string(di.index), 0.0);
        file_be.set_weight_source(path, base, len);
        const int idf = file_be.upload(ink::gguf::GGML_F32, base + head, K, N);
        const uint64_t after_mapped = file_be.file_upload_bytes();
        const int idh = heap_be.upload(ink::gguf::GGML_F32, reinterpret_cast<const uint8_t*>(W.data()), K, N);
        const int idx = file_be.upload(ink::gguf::GGML_F32, reinterpret_cast<const uint8_t*>(W.data()), K, N);
        std::vector<float> yf(size_t(2) * N), yh(size_t(2) * N), yx(size_t(2) * N);
        ok = idf >= 0 && idh >= 0 && idx >= 0 && after_mapped == uint64_t(W.size()) * 4 &&
             file_be.file_upload_bytes() == after_mapped && heap_be.file_upload_bytes() == 0;
        if (ok) {
            file_be.matmul(idf, x.data(), 2, yf.data());
            heap_be.matmul(idh, x.data(), 2, yh.data());
            file_be.matmul(idx, x.data(), 2, yx.data());
            ok = yf == yh && yx == yh;
        }
        if (ok) {
            const uint64_t before_q4k = file_be.file_upload_bytes();
            const int iqf = file_be.upload(ink::gguf::GGML_Q4_K, base + q4k_at, K, N);
            const int iqh = heap_be.upload(ink::gguf::GGML_Q4_K, Wq.data(), K, N);
            std::vector<float> qf(size_t(2) * N), qh(size_t(2) * N);
            ok = iqf >= 0 && iqh >= 0 && file_be.file_upload_bytes() == before_q4k + Wq.size();
            if (ok) {
                file_be.matmul(iqf, x.data(), 2, qf.data());
                heap_be.matmul(iqh, x.data(), 2, qh.data());
                ok = qf == qh;
            }
        }
        ::munmap(map, len);
    }
    ::unlink(path.c_str());
    report(ok, "VkGgufBackend uploads F32 and Q4_K weights inside the registered GGUF mapping by file read, bit-identical to a memory upload");
}

void test_vulkan_vs_cpu_fp32_transformer_layer_parity(VkContext& ctx, const VkKernels& k) {
    Rng rng(4242);
    const uint32_t T = 4;
    const uint32_t D = 64;
    const uint32_t I = 128;
    const uint32_t Hq = 4;
    const uint32_t Hkv = 2;
    const uint32_t hd = 16;
    const uint32_t qd = Hq * hd;
    const uint32_t kvd = Hkv * hd;
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float theta = 10000.0f;

    auto x_in = rand_vec(rng, size_t(T) * D, -1.0f, 1.0f);
    auto w_attn_norm = rand_vec(rng, D, 0.5f, 1.5f);
    auto w_ffn_norm = rand_vec(rng, D, 0.5f, 1.5f);
    auto wq = rand_vec(rng, size_t(qd) * D, -0.2f, 0.2f);
    auto wk = rand_vec(rng, size_t(kvd) * D, -0.2f, 0.2f);
    auto wv = rand_vec(rng, size_t(kvd) * D, -0.2f, 0.2f);
    auto wo = rand_vec(rng, size_t(D) * qd, -0.2f, 0.2f);
    auto wg = rand_vec(rng, size_t(I) * D, -0.2f, 0.2f);
    auto wu = rand_vec(rng, size_t(I) * D, -0.2f, 0.2f);
    auto wd = rand_vec(rng, size_t(D) * I, -0.2f, 0.2f);

    // Run on Vulkan GPU using VkKernels step-by-step
    VkBuf bx(ctx, x_in.size() * 4), bxn(ctx, x_in.size() * 4);
    VkBuf bq(ctx, size_t(T) * qd * 4), bk(ctx, size_t(T) * kvd * 4), bv(ctx, size_t(T) * kvd * 4);
    VkBuf bK_pool(ctx, size_t(T) * kvd * 4), bV_pool(ctx, size_t(T) * kvd * 4);
    VkBuf batt(ctx, size_t(T) * qd * 4);
    VkBuf bg(ctx, size_t(T) * I * 4), bu(ctx, size_t(T) * I * 4), bact(ctx, size_t(T) * I * 4);

    VkBuf bw_attn_norm(ctx, D * 4), bw_ffn_norm(ctx, D * 4);
    VkBuf bwq(ctx, wq.size() * 4), bwk(ctx, wk.size() * 4), bwv(ctx, wv.size() * 4), bwo(ctx, wo.size() * 4);
    VkBuf bwg(ctx, wg.size() * 4), bwu(ctx, wu.size() * 4), bwd(ctx, wd.size() * 4);

    bx.upload(x_in);
    bw_attn_norm.upload(w_attn_norm);
    bw_ffn_norm.upload(w_ffn_norm);
    bwq.upload(wq);
    bwk.upload(wk);
    bwv.upload(wv);
    bwo.upload(wo);
    bwg.upload(wg);
    bwu.upload(wu);
    bwd.upload(wd);

    auto fr = VkKernels::rope_freq_table(hd, theta);
    VkBuf bfr(ctx, fr.size() * 4);
    bfr.upload(fr);

    VkBatch batch(ctx, 32);
    batch.begin();
    // 1. Attention RMSNorm
    k.rmsnorm(batch, bx, bw_attn_norm, bxn, T, D, eps);
    batch.barrier();
    // 2. Q, K, V projections
    k.gemv_f32(batch, bwq, bxn, bq, qd, D, false, T);
    k.gemv_f32(batch, bwk, bxn, bk, kvd, D, false, T);
    k.gemv_f32(batch, bwv, bxn, bv, kvd, D, false, T);
    batch.barrier();
    // 3. RoPE on Q & K (NeoX split-half convention)
    k.rope_batch(batch, bq, bfr, 0, hd, Hq, hd, true, 1.0f, T);
    k.rope_batch(batch, bk, bfr, 0, hd, Hkv, hd, true, 1.0f, T);
    batch.barrier();
    // 4. KV write & Attention causal
    k.kv_write(batch, bk, bv, bK_pool, bV_pool, 0, kvd, T, VkKvFmt::F32);
    batch.barrier();
    k.attn_causal(batch, bq, bK_pool, bV_pool, batt, 0, Hq, Hkv, hd, 0, scale, T, VkKvFmt::F32);
    batch.barrier();
    // 5. Wo projection (accumulate directly onto bx for residual add x = x + attn_out!)
    k.gemv_f32(batch, bwo, batt, bx, D, qd, true, T);
    batch.barrier();
    // 6. FFN RMSNorm
    k.rmsnorm(batch, bx, bw_ffn_norm, bxn, T, D, eps);
    batch.barrier();
    // 7. Gate, Up, SiLU-Mul, Down (accumulate directly onto bx for residual add!)
    k.gemv_f32(batch, bwg, bxn, bg, I, D, false, T);
    k.gemv_f32(batch, bwu, bxn, bu, I, D, false, T);
    batch.barrier();
    k.silu_mul(batch, bg, bu, bact, T * I);
    batch.barrier();
    k.gemv_f32(batch, bwd, bact, bx, D, I, true, T);
    batch.end();
    batch.submit_wait();

    auto got = bx.download_vec<float>(x_in.size());

    // Compute CPU FP32 reference (q8_activations = false)
    std::vector<float> want_x = x_in;
    // 1. RMSNorm
    std::vector<float> ref_xn(T * D);
    ref::rmsnorm(want_x.data(), w_attn_norm.data(), ref_xn.data(), T, D, eps);
    // 2. Q, K, V
    std::vector<float> ref_q(T * qd, 0.0f), ref_k(T * kvd, 0.0f), ref_v(T * kvd, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        ref::gemv(wq.data(), ref_xn.data() + size_t(t) * D, ref_q.data() + size_t(t) * qd, qd, D);
        ref::gemv(wk.data(), ref_xn.data() + size_t(t) * D, ref_k.data() + size_t(t) * kvd, kvd, D);
        ref::gemv(wv.data(), ref_xn.data() + size_t(t) * D, ref_v.data() + size_t(t) * kvd, kvd, D);
    }
    // 3. RoPE
    for (uint32_t t = 0; t < T; ++t) {
        ref::rope(ref_q.data() + size_t(t) * qd, t, hd, Hq, theta);
        ref::rope(ref_k.data() + size_t(t) * kvd, t, hd, Hkv, theta);
    }
    // 4. Attn causal
    std::vector<float> ref_att(T * qd, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        ref::attn_decode(ref_q.data() + size_t(t) * qd, ref_k.data(), ref_v.data(),
                         ref_att.data() + size_t(t) * qd, t + 1, Hq, Hkv, hd, scale);
    }
    // 5. Wo + residual
    for (uint32_t t = 0; t < T; ++t) {
        ref::gemv(wo.data(), ref_att.data() + size_t(t) * qd, want_x.data() + size_t(t) * D, D, qd, true);
    }
    // 6. FFN RMSNorm
    ref::rmsnorm(want_x.data(), w_ffn_norm.data(), ref_xn.data(), T, D, eps);
    // 7. Gate, Up, SiLU, Down
    std::vector<float> ref_g(T * I, 0.0f), ref_u(T * I, 0.0f), ref_act(T * I, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        ref::gemv(wg.data(), ref_xn.data() + size_t(t) * D, ref_g.data() + size_t(t) * I, I, D);
        ref::gemv(wu.data(), ref_xn.data() + size_t(t) * D, ref_u.data() + size_t(t) * I, I, D);
    }
    ref::silu_mul(ref_g.data(), ref_u.data(), ref_act.data(), T * I);
    for (uint32_t t = 0; t < T; ++t) {
        ref::gemv(wd.data(), ref_act.data() + size_t(t) * I, want_x.data() + size_t(t) * D, D, I, true);
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        max_err = std::max(max_err, std::fabs(got[i] - want_x[i]));
    }
    char pmsg[160];
    std::snprintf(pmsg, sizeof(pmsg), "Vulkan full-layer transformer forward vs CPU FP32 parity (T=%u D=%u, max_err=%.2e <= 1e-4)",
                  T, D, max_err);
    parity(pmsg, got, want_x, 1e-4);
}

void concurrency_test(VkContext& ctx, const VkKernels& k) {
    constexpr int kThreads = 4, kIters = 6;
    std::vector<int> bad(kThreads, 0);
    std::vector<std::string> err(kThreads);
    std::vector<std::thread> th;
    for (int t = 0; t < kThreads; ++t) {
        th.emplace_back([&, t] {
            try {
                Rng rng(1000 + t);
                for (int it = 0; it < kIters; ++it) {
                    const uint32_t hd = 64, heads = 4, pos = 77 + 13 * it;
                    const float theta = 10000.0f + 1000.0f * (t * kIters + it);  // new cache entry every time
                    auto x = rand_vec(rng, size_t(heads) * hd, -2.0f, 2.0f);
                    auto want = x;
                    ref::rope(want.data(), pos, hd, heads, theta);
                    VkBuf bx(ctx, x.size() * 4);
                    bx.upload(x);
                    run_one(ctx, [&](VkBatch& b) { k.rope(b, bx, pos, hd, heads, theta); });
                    auto got = bx.download_vec<float>(x.size());
                    if (max_err(got.data(), want.data(), got.size()) > kTol) ++bad[t];
                }
            } catch (const std::exception& e) {
                err[t] = e.what();
                ++bad[t];
            }
        });
    }
    for (auto& t : th) t.join();
    int total_bad = 0;
    std::string msg;
    for (int t = 0; t < kThreads; ++t) {
        total_bad += bad[t];
        if (!err[t].empty()) msg += " [" + err[t] + "]";
    }
    report(total_bad == 0, std::to_string(kThreads) + " threads x " + std::to_string(kIters) +
                               " concurrent rope+submit on one context (queue/pool/RoPE-cache mutexes)" + msg);
}

// V1: Zero-Copy UMA via VK_EXT_external_memory_host (direct read-only mmap import on unified memory).
void zero_copy_uma_test_and_bench(VkContext& ctx, const VkKernels& k, bool do_bench) {
    const DeviceInfo& di = ctx.info();
    if (!di.unified_memory || !ctx.has_ext_memory_host()) return;

    const uint64_t align = std::max<uint64_t>(4096ull, di.min_imported_host_ptr_align);
    const uint32_t M = 256, K = 512;
    Rng rng(314159);
    auto wf = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f);
    auto x = rand_vec(rng, K, -1.0f, 1.0f);
    auto q4 = quantize_gguf_q4(GgufQ4::Q4_0, wf.data(), M, K);
    std::vector<float> want(M);
    ref::gemv_gguf_q4(GgufQ4::Q4_0, q4.data(), x.data(), want.data(), M, K);

    // 1) File-backed PROT_READ MAP_PRIVATE mmap import parity (exact path used by GgufFile).
    const size_t file_sz = ((q4.size() + 64 + align - 1) / align) * align;
    std::string tmp_path = "/tmp/wg_vk_zerocopy_" + std::to_string(::getpid()) + "_" + std::to_string(di.index) + ".bin";
    int fd = ::open(tmp_path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) {
        report(false, "V1 zero-copy UMA: failed to create temp mmap file");
        return;
    }
    std::vector<uint8_t> disk(file_sz, 0);
    // Put matrix at a non-zero GGUF-like offset (aligned to min_storage_offset_align, e.g. 64 bytes).
    const size_t off = std::max<size_t>(64, di.min_storage_offset_align);
    std::memcpy(disk.data() + off, q4.data(), q4.size());
    const ssize_t wr = ::write(fd, disk.data(), disk.size());
    (void)wr;
    void* mapped = ::mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    ::unlink(tmp_path.c_str());
    if (mapped == MAP_FAILED) {
        report(false, "V1 zero-copy UMA: mmap failed");
        return;
    }
    if (::mprotect(mapped, file_sz, PROT_READ | PROT_WRITE) != 0) {
        ::munmap(mapped, file_sz);
        report(false, "V1 zero-copy UMA: mprotect(PROT_READ|PROT_WRITE) failed");
        return;
    }
    try {
        VkBuf zbuf = VkBuf::import_host_readonly(ctx, mapped, file_sz);
        VkBuf bx(ctx, size_t(K) * 4), by(ctx, size_t(M) * 4);
        bx.upload(x);
        BufView wv(zbuf, off, pad4(gguf_q4_bytes(GgufQ4::Q4_0, M, K)));
        run_one(ctx, [&](VkBatch& b) { k.gemv_q4_0_gguf(b, wv, bx, by, M, K); });
        auto got = by.download_vec<float>(M);
        parity("V1 zero-copy UMA file mmap PROT_READ gemv_q4_0_gguf (offset=" + std::to_string(off) + ")", got, want);
        report(zbuf.is_imported_host() && !zbuf.host_mapped(), "V1 VkBuf::import_host_readonly flags & lifecycle");

        // 2) VkGgufBackend budget expansion & zero-copy matrix binding check.
        const uint64_t fake_env = 16ull << 30;
        const uint64_t b_copy = ink::vkb::weight_budget_bytes(di, 0.0, fake_env, false);
        const uint64_t b_zc = ink::vkb::weight_budget_bytes(di, 0.0, fake_env, true);
        report(b_zc > b_copy, "V1 UMA weight budget expands with zero-copy (" +
                                  std::to_string(b_copy >> 20) + " MiB -> " + std::to_string(b_zc >> 20) + " MiB)");

        ink::VkGgufBackend vkb;
        vkb.init(std::to_string(di.index), 0.0, fake_env);
        const bool attached = vkb.attach_host_mapping(static_cast<const uint8_t*>(mapped), file_sz, true);
        const int mid = vkb.upload(ink::gguf::GGML_Q4_0, static_cast<const uint8_t*>(mapped) + off, K, M);
        std::vector<float> y_vkb(M, 0.0f);
        if (mid >= 0) vkb.matmul(mid, x.data(), 1, y_vkb.data());
        report(attached && vkb.zero_copy_uma() && mid >= 0 && vkb.zero_copy_matrices() == 1 &&
                   vkb.allocated_bytes() == 0 && vkb.zero_copy_bytes() == pad4(gguf_q4_bytes(GgufQ4::Q4_0, M, K)),
               "V1 VkGgufBackend zero-copy attach + 0-byte alloc matmul");
        parity("V1 VkGgufBackend zero-copy matmul parity", y_vkb, want);
    } catch (const std::exception& e) {
        report(false, std::string("V1 zero-copy UMA exception: ") + e.what());
    }
    ::munmap(mapped, file_sz);

    // 3) Real hardware A/B benchmark (Copy vs Zero-Copy UMA) on 128 MiB of GGUF Q4_0 weights.
    if (do_bench && di.is_gpu() && (128ull << 20) <= di.max_storage_buffer_range) {
        const uint32_t BM = 16384, BK = 14336;  // 16384 * (14336/32) * 18 = 132.1 MB (~126 MiB)
        const size_t raw_bytes = gguf_q4_bytes(GgufQ4::Q4_0, BM, BK);
        const size_t map_bytes = ((pad4(raw_bytes) + align - 1) / align) * align;
        void* host_mem = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (host_mem != MAP_FAILED) {
            // Touch every page once so page faults are excluded from both Copy and Zero-Copy timings.
            auto* u32 = static_cast<uint32_t*>(host_mem);
            for (size_t i = 0; i < map_bytes / 4; ++i) u32[i] = 0x38003800u;

            VkBuf bx(ctx, size_t(BK) * 4), by(ctx, size_t(BM) * 4);
            bx.upload(rand_vec(rng, BK, -1.0f, 1.0f));

            auto t0 = std::chrono::steady_clock::now();
            VkBuf b_copy(ctx, pad4(raw_bytes));
            b_copy.upload(host_mem, raw_bytes);
            auto t1 = std::chrono::steady_clock::now();
            const double copy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            auto run_gemv_gbps = [&](BufView wv) {
                VkBatch b(ctx, 8);
                b.begin();
                for (int r = 0; r < 5; ++r) {
                    k.gemv_q4_0_gguf(b, wv, bx, by, BM, BK);
                    b.barrier();
                }
                b.end();
                b.submit_wait();
                double best = 1e9;
                for (int it = 0; it < 5; ++it) {
                    double w = b.submit_wait();
                    best = std::min(best, b.last_gpu_ms() > 0 ? b.last_gpu_ms() : w);
                }
                return (double(raw_bytes) + BK * 4.0 + BM * 4.0) / ((best / 5.0) * 1e-3) / 1e9;
            };
            const double copy_gbps = run_gemv_gbps(b_copy);
            b_copy.reset();

            auto t2 = std::chrono::steady_clock::now();
            VkBuf b_zc = VkBuf::import_host_readonly(ctx, host_mem, map_bytes);
            auto t3 = std::chrono::steady_clock::now();
            const double zc_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
            const double zc_gbps = run_gemv_gbps(BufView(b_zc, 0, pad4(raw_bytes)));
            b_zc.reset();

            std::printf("  [V1 A/B 126 MiB GGUF-Q4_0 UMA] Copy: load=%.2f ms, extra_ram=%.1f MiB, gemv=%.1f GB/s | "
                        "Zero-Copy: load=%.3f ms (%.0fx faster), extra_ram=0.0 MiB, gemv=%.1f GB/s\n",
                        copy_ms, raw_bytes / 1048576.0, copy_gbps,
                        zc_ms, copy_ms / std::max(0.001, zc_ms), zc_gbps);
            ::munmap(host_mem, map_bytes);
        }
    }
}

// ---------------------------------------------------------------------------
// Bandwidth + transformer block benchmark
// ---------------------------------------------------------------------------
constexpr WeightFormat kFormats[] = {WeightFormat::F32, WeightFormat::Q4_0, WeightFormat::GGUF_Q4_0,
                                     WeightFormat::GGUF_Q4_1};

struct DeviceSummary {
    std::string name;
    int passed = 0, failed = 0;
    double gemv_gbps[4] = {0, 0, 0, 0};             // per WeightFormat
    double block_ms[4] = {-1, -1, -1, -1}, block_gbps[4] = {0, 0, 0, 0};
    double l1b_gguf_ms = -1, l1b_gguf_gbps = 0;     // llama-1b GGUF Q4_0 (18 B) layer, every device
    uint32_t layers = 0;
    std::string shape;
    std::string error;
};

size_t weight_bytes_of(WeightFormat f, uint32_t M, uint32_t K) {
    switch (f) {
        case WeightFormat::Q4_0: return q4_0_words(M, K) * 4;
        case WeightFormat::GGUF_Q4_0: return gguf_q4_bytes(GgufQ4::Q4_0, M, K);
        case WeightFormat::GGUF_Q4_1: return gguf_q4_bytes(GgufQ4::Q4_1, M, K);
        default: return size_t(M) * K * 4;
    }
}

double gemv_bandwidth(VkContext& ctx, const VkKernels& k, WeightFormat f, uint32_t M, uint32_t K, int iters) {
    Rng rng(99);
    const size_t wbytes = weight_bytes_of(f, M, K);
    VkBuf bW(ctx, pad4(wbytes)), bx(ctx, K * 4), by(ctx, M * 4);
    {
        // Content does not matter for bandwidth; fill in 64 MiB chunks to bound host memory.
        // Masks keep f32 values / f32 scales finite and fp16 scales (GGUF) finite and < 1.
        const uint32_t mask = f == WeightFormat::GGUF_Q4_0 || f == WeightFormat::GGUF_Q4_1 ? 0x3B7F3B7Fu : 0x3F7F7F7Fu;
        std::vector<uint32_t> chunk(std::min<size_t>(pad4(wbytes) / 4, 16u << 20));
        for (auto& v : chunk) v = static_cast<uint32_t>(rng.next()) & mask;
        for (size_t off = 0; off < pad4(wbytes); off += chunk.size() * 4)
            bW.upload(chunk.data(), std::min<size_t>(chunk.size() * 4, pad4(wbytes) - off), off);
        bx.upload(rand_vec(rng, K, -1.0f, 1.0f));
    }
    const int reps = 10;
    VkBatch b(ctx, reps + 2);
    b.begin();
    for (int r = 0; r < reps; ++r) {
        switch (f) {
            case WeightFormat::Q4_0: k.gemv_q4_0(b, bW, bx, by, M, K); break;
            case WeightFormat::GGUF_Q4_0: k.gemv_q4_0_gguf(b, bW, bx, by, M, K); break;
            case WeightFormat::GGUF_Q4_1: k.gemv_q4_1_gguf(b, bW, bx, by, M, K); break;
            default: k.gemv_f32(b, bW, bx, by, M, K);
        }
        b.barrier();
    }
    b.end();
    b.submit_wait();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
        double w = b.submit_wait();
        t.push_back(b.last_gpu_ms() > 0 ? b.last_gpu_ms() : w);
    }
    std::sort(t.begin(), t.end());
    const double ms = t[t.size() / 2] / reps;
    return (static_cast<double>(wbytes) + K * 4.0 + M * 4.0) / (ms * 1e-3) / 1e9;
}

struct Options {
    std::string device = "all";
    std::string shape = "auto";
    bool list_only = false;
    bool bench = true;
    bool require_device = false;
    int iters = 10;
};

uint32_t layers_of(const std::string& shape) { return shape == "llama-8b" ? 32 : shape == "llama-1b" ? 16 : 1; }

DeviceSummary run_device(const Instance& inst, const DeviceInfo& di, const Options& opt) {
    DeviceSummary s;
    s.name = di.name;
    const int p0 = g_passed, f0 = g_failed;
    std::printf("\n== device [%u] %s (%s, %s) ==\n", di.index, di.name.c_str(), vendor_name(di.vendor),
                device_type_name(di.type));
    try {
        VkContext ctx(inst, di);
        VkKernels k(ctx);
        report(true, std::to_string(spirv::shaders().size()) + " compute pipelines created from runtime-built SPIR-V");
        kernel_parity(ctx, k);
        // Marco A1 full-layer resident kernels parity: rope_batch (NeoX + Llama norm), add_bias, kv_write, attn_causal.
        {
            Rng rrng(7711);
            const uint32_t T = 4, Hq = 8, Hkv = 2, D = 64, pos0 = 137;
            const float theta = 500000.0f, mscale = 1.05f;
            auto fr = VkKernels::rope_freq_table(D, theta);
            VkBuf bfr(ctx, fr.size() * 4);
            bfr.upload(fr);
            for (bool neox : {true, false}) {
                auto x = rand_vec(rrng, size_t(T) * Hq * D, -2.0f, 2.0f);
                auto want = x;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t h = 0; h < Hq; ++h) {
                        float* p = want.data() + (size_t(t) * Hq + h) * D;
                        for (uint32_t i = 0; i < D / 2; ++i) {
                            const double ang = double(pos0 + t) * std::pow(double(theta), -2.0 * i / double(D));
                            const double c = std::cos(ang) * mscale, s = std::sin(ang) * mscale;
                            const uint32_t i0 = neox ? i : 2 * i, i1 = neox ? (i + D / 2) : (2 * i + 1);
                            const double v0 = p[i0], v1 = p[i1];
                            p[i0] = static_cast<float>(v0 * c - v1 * s);
                            p[i1] = static_cast<float>(v0 * s + v1 * c);
                        }
                    }
                }
                VkBuf bx(ctx, x.size() * 4);
                bx.upload(x);
                VkBatch b(ctx, 8);
                b.begin();
                k.rope_batch(b, bx, bfr, pos0, D, Hq, D, neox, mscale, T);
                b.end();
                b.submit_wait();
                auto got = bx.download_vec<float>(x.size());
                parity(neox ? "rope_batch_f32 (NeoX T=4 + mscale)" : "rope_batch_f32 (Llama-norm T=4 + mscale)", got, want);
            }
            // add_bias_f32 (T=4)
            {
                const uint32_t N = 513;
                auto y = rand_vec(rrng, size_t(T) * N, -1.0f, 1.0f), bs = rand_vec(rrng, N, -0.5f, 0.5f);
                auto want = y;
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t i = 0; i < N; ++i) want[size_t(t) * N + i] += bs[i];
                VkBuf by(ctx, y.size() * 4), bb(ctx, bs.size() * 4);
                by.upload(y); bb.upload(bs);
                VkBatch b(ctx, 8);
                b.begin();
                k.add_bias(b, by, bb, N, T);
                b.end();
                b.submit_wait();
                parity("add_bias_f32 (T=4 N=513)", by.download_vec<float>(y.size()), want);
            }
            // kv_write_f32 + attn_causal_f32 (full causal + sliding window)
            {
                const uint32_t S0 = 12, kvd = Hkv * D, qd = Hq * D;
                auto Kfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Vfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Q = rand_vec(rrng, size_t(T) * qd, -1.0f, 1.0f);
                std::vector<float> Knew(Kfull.begin() + S0 * kvd, Kfull.end());
                std::vector<float> Vnew(Vfull.begin() + S0 * kvd, Vfull.end());
                std::vector<float> Kinit = Kfull, Vinit = Vfull;
                for (size_t i = size_t(S0) * kvd; i < Kinit.size(); ++i) { Kinit[i] = 0.0f; Vinit[i] = 0.0f; }
                VkBuf bK(ctx, Kinit.size() * 4), bV(ctx, Vinit.size() * 4), bKn(ctx, Knew.size() * 4),
                      bVn(ctx, Vnew.size() * 4), bQ(ctx, Q.size() * 4), bO(ctx, Q.size() * 4);
                bK.upload(Kinit); bV.upload(Vinit); bKn.upload(Knew); bVn.upload(Vnew); bQ.upload(Q);
                const float scale = 1.0f / std::sqrt(float(D));
                for (uint32_t win : {0u, 6u}) {
                    VkBatch b(ctx, 8);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0, kvd, T);
                    b.barrier();
                    k.attn_causal(b, bQ, bK, bV, bO, S0, Hq, Hkv, D, win, scale, T);
                    b.end();
                    b.submit_wait();
                    std::vector<float> want(size_t(T) * qd);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t end_p = S0 + t + 1;
                        const uint32_t lo = (win > 0 && end_p > win) ? (end_p - win) : 0;
                        ref::attn_decode(Q.data() + size_t(t) * qd, Kfull.data() + size_t(lo) * kvd,
                                         Vfull.data() + size_t(lo) * kvd, want.data() + size_t(t) * qd,
                                         end_p - lo, Hq, Hkv, D, scale);
                    }
                    parity(win == 0 ? "kv_write + attn_causal_f32 (full causal T=4)"
                                    : "kv_write + attn_causal_f32 (sliding window=6 T=4)",
                           bO.download_vec<float>(want.size()), want);
                }
            }
            {
                const uint32_t S0 = 12, kvd = Hkv * D, qd = Hq * D;
                auto Kfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Vfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Q = rand_vec(rrng, size_t(T) * qd, -1.0f, 1.0f);
                std::vector<float> Knew(Kfull.begin() + S0 * kvd, Kfull.end());
                std::vector<float> Vnew(Vfull.begin() + S0 * kvd, Vfull.end());
                std::vector<uint16_t> Kh(Kfull.size()), Vh(Vfull.size());
                std::vector<float> Kr(Kfull.size()), Vr(Vfull.size());
                for (size_t i = 0; i < Kfull.size(); ++i) {
                    Kh[i] = ink::gguf::f32_to_fp16(Kfull[i]);
                    Vh[i] = ink::gguf::f32_to_fp16(Vfull[i]);
                    Kr[i] = ink::gguf::fp16_to_f32(Kh[i]);
                    Vr[i] = ink::gguf::fp16_to_f32(Vh[i]);
                }
                std::vector<uint16_t> Kinit = Kh, Vinit = Vh;
                for (size_t i = size_t(S0) * kvd; i < Kinit.size(); ++i) { Kinit[i] = 0x7E00u; Vinit[i] = 0x7E00u; }
                VkBuf bK(ctx, Kinit.size() * 2), bV(ctx, Vinit.size() * 2), bKn(ctx, Knew.size() * 4),
                      bVn(ctx, Vnew.size() * 4), bQ(ctx, Q.size() * 4), bO(ctx, Q.size() * 4);
                bK.upload(Kinit); bV.upload(Vinit); bKn.upload(Knew); bVn.upload(Vnew); bQ.upload(Q);
                const float scale = 1.0f / std::sqrt(float(D));
                bool written_ok = false;
                for (uint32_t win : {0u, 6u}) {
                    VkBatch b(ctx, 8);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0, kvd, T, VkKvFmt::F16);
                    b.barrier();
                    k.attn_causal(b, bQ, bK, bV, bO, S0, Hq, Hkv, D, win, scale, T, VkKvFmt::F16);
                    b.end();
                    b.submit_wait();
                    std::vector<float> want(size_t(T) * qd);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t end_p = S0 + t + 1;
                        const uint32_t lo = (win > 0 && end_p > win) ? (end_p - win) : 0;
                        ref::attn_decode(Q.data() + size_t(t) * qd, Kr.data() + size_t(lo) * kvd,
                                         Vr.data() + size_t(lo) * kvd, want.data() + size_t(t) * qd,
                                         end_p - lo, Hq, Hkv, D, scale);
                    }
                    parity(win == 0 ? "kv_write_f16 + attn_causal_f16kv (full causal T=4)"
                                    : "kv_write_f16 + attn_causal_f16kv (sliding window=6 T=4)",
                           bO.download_vec<float>(want.size()), want, 2e-3);
                    if (win == 0) {
                        const auto kh = bK.download_vec<uint16_t>(Kh.size());
                        const auto vh = bV.download_vec<uint16_t>(Vh.size());
                        size_t close = 0;
                        for (size_t i = size_t(S0) * kvd; i < Kh.size(); ++i) {
                            const int dk = int(kh[i]) - int(Kh[i]), dv = int(vh[i]) - int(Vh[i]);
                            close += (dk >= -1 && dk <= 1 && dv >= -1 && dv <= 1) ? 1 : 0;
                        }
                        written_ok = close == Kh.size() - size_t(S0) * kvd &&
                                     std::equal(kh.begin(), kh.begin() + size_t(S0) * kvd, Kh.begin());
                    }
                }
                report(written_ok, "kv_write_f16 packs new K/V to fp16 (within 1 ulp) and leaves older positions untouched");
                bool threw = false;
                try {
                    VkBatch b(ctx, 4);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0 + 1, kvd, T, VkKvFmt::F16);
                    b.end();
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                report(threw, "kv_write_f16 rejects a range past the end of the fp16 cache");
            }
            // Compressed Vulkan KV cache parity: Q8 (3.56x) and asymmetric Q4 (5.33x) across D=64 & D=256,
            // multi-tile seq (S0=135 > 128), sliding window, zero/constant blocks, exact dequant golden + cosine vs FP32.
            for (VkKvFmt kfmt : {VkKvFmt::Q8, VkKvFmt::Q4}) {
                for (auto [Dc, S0c, win] : {std::tuple<uint32_t, uint32_t, uint32_t>{64u, 135u, 0u},
                                            std::tuple<uint32_t, uint32_t, uint32_t>{256u, 12u, 0u},
                                            std::tuple<uint32_t, uint32_t, uint32_t>{128u, 20u, 6u}}) {
                    const uint32_t Tc = 4, Hqc = 4, Hkvc = 2;
                    const uint32_t kvdc = Hkvc * Dc, qdc = Hqc * Dc;
                    auto Kfull = rand_vec(rrng, size_t(S0c + Tc) * kvdc, -1.5f, 1.5f);
                    auto Vfull = rand_vec(rrng, size_t(S0c + Tc) * kvdc, -1.5f, 1.5f);
                    auto Qc = rand_vec(rrng, size_t(Tc) * qdc, -1.0f, 1.0f);
                    // Inject all-zero and constant non-zero blocks in BOTH pre-filled CPU KV (pos 0)
                    // AND GPU-written KV (pos S0c) so both host and GPU kv_write amax==0 / span==0 paths are exercised.
                    for (uint32_t i = 0; i < 32; ++i) {
                        Kfull[i] = 0.0f;
                        Vfull[i] = 0.75f;
                        Kfull[size_t(S0c) * kvdc + i] = 0.0f;
                        Vfull[size_t(S0c) * kvdc + i] = -0.625f;
                    }
                    const uint64_t tok_b = kv_token_bytes(kfmt, kvdc);
                    std::vector<uint32_t> Kq_init((size_t(S0c + Tc) * tok_b) / 4, 0);
                    std::vector<uint32_t> Vq_init((size_t(S0c + Tc) * tok_b) / 4, 0);
                    if (kfmt == VkKvFmt::Q8) {
                        quantize_kv_q8(Kfull.data(), size_t(S0c) * kvdc, Kq_init.data());
                        quantize_kv_q8(Vfull.data(), size_t(S0c) * kvdc, Vq_init.data());
                    } else {
                        quantize_kv_q4(Kfull.data(), size_t(S0c) * kvdc, Kq_init.data());
                        quantize_kv_q4(Vfull.data(), size_t(S0c) * kvdc, Vq_init.data());
                    }
                    std::vector<float> Knew(Kfull.begin() + size_t(S0c) * kvdc, Kfull.end());
                    std::vector<float> Vnew(Vfull.begin() + size_t(S0c) * kvdc, Vfull.end());
                    VkBuf bK(ctx, Kq_init.size() * 4), bV(ctx, Vq_init.size() * 4);
                    VkBuf bKn(ctx, Knew.size() * 4), bVn(ctx, Vnew.size() * 4);
                    VkBuf bQ(ctx, Qc.size() * 4), bO(ctx, Qc.size() * 4);
                    bK.upload(Kq_init); bV.upload(Vq_init); bKn.upload(Knew); bVn.upload(Vnew); bQ.upload(Qc);
                    const float scale = 1.0f / std::sqrt(float(Dc));
                    VkBatch b(ctx, 8);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0c, kvdc, Tc, kfmt);
                    b.barrier();
                    k.attn_causal(b, bQ, bK, bV, bO, S0c, Hqc, Hkvc, Dc, win, scale, Tc, kfmt);
                    b.end();
                    b.submit_wait();
                    // Verify GPU kv_write + attn_causal matches CPU dequant golden exactly (<= 1e-4)
                    std::vector<uint32_t> Kq_all((size_t(S0c + Tc) * tok_b) / 4);
                    std::vector<uint32_t> Vq_all((size_t(S0c + Tc) * tok_b) / 4);
                    std::vector<float> Kdq(Kfull.size()), Vdq(Vfull.size());
                    if (kfmt == VkKvFmt::Q8) {
                        quantize_kv_q8(Kfull.data(), Kfull.size(), Kq_all.data());
                        quantize_kv_q8(Vfull.data(), Vfull.size(), Vq_all.data());
                        dequantize_kv_q8(Kq_all.data(), Kfull.size(), Kdq.data());
                        dequantize_kv_q8(Vq_all.data(), Vfull.size(), Vdq.data());
                    } else {
                        quantize_kv_q4(Kfull.data(), Kfull.size(), Kq_all.data());
                        quantize_kv_q4(Vfull.data(), Vfull.size(), Vq_all.data());
                        dequantize_kv_q4(Kq_all.data(), Kfull.size(), Kdq.data());
                        dequantize_kv_q4(Vq_all.data(), Vfull.size(), Vdq.data());
                    }
                    std::vector<float> want_q(size_t(Tc) * qdc), want_f32(size_t(Tc) * qdc);
                    for (uint32_t t = 0; t < Tc; ++t) {
                        const uint32_t end_p = S0c + t + 1;
                        const uint32_t lo = (win > 0 && end_p > win) ? (end_p - win) : 0;
                        ref::attn_decode(Qc.data() + size_t(t) * qdc, Kdq.data() + size_t(lo) * kvdc,
                                         Vdq.data() + size_t(lo) * kvdc, want_q.data() + size_t(t) * qdc,
                                         end_p - lo, Hqc, Hkvc, Dc, scale);
                        ref::attn_decode(Qc.data() + size_t(t) * qdc, Kfull.data() + size_t(lo) * kvdc,
                                         Vfull.data() + size_t(lo) * kvdc, want_f32.data() + size_t(t) * qdc,
                                         end_p - lo, Hqc, Hkvc, Dc, scale);
                    }
                    const auto got = bO.download_vec<float>(want_q.size());
                    double dot_p = 0, na = 0, nb = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        dot_p += double(got[i]) * want_f32[i];
                        na += double(got[i]) * got[i];
                        nb += double(want_f32[i]) * want_f32[i];
                    }
                    const double cos_sim = dot_p / std::sqrt(std::max(1e-30, na * nb));
                    const double cos_floor = (kfmt == VkKvFmt::Q8) ? 0.9999 : 0.995;
                    char nm[160];
                    std::snprintf(nm, sizeof(nm), "kv_write + attn_causal_%s D=%u S0=%u win=%u (cos=%.5f >= %.4f)",
                                  kv_fmt_name(kfmt), Dc, S0c, win, cos_sim, cos_floor);
                    parity(nm, got, want_q, kfmt == VkKvFmt::Q8 ? 2e-4 : 1e-3);
                    report(cos_sim >= cos_floor, std::string(nm) + " cosine quality");
                }
            }
        }
        test_vulkan_vs_cpu_fp32_transformer_layer_parity(ctx, k);
        concurrency_test(ctx, k);
        backend_file_upload_test(di);
        zero_copy_uma_test_and_bench(ctx, k, opt.bench);

        // V2 A/B benchmark: SPIR-V 1.0 vs SPIR-V 1.3 Subgroups (+ subgroup_size_control on Intel)
        if (opt.bench && k.using_subgroups() && di.is_gpu()) {
            VkKernels k_base(ctx, /*force_no_subgroups=*/true, 0);
            const auto bench_attn = [&](const VkKernels& kk) {
                Rng arng(4242);
                const uint32_t seq = 4096, heads = 16, nkv = 4, D = 128;
                VkBuf bq(ctx, size_t(heads) * D * 4), bK(ctx, size_t(seq) * nkv * D * 4),
                      bV(ctx, size_t(seq) * nkv * D * 4), bO(ctx, size_t(heads) * D * 4);
                bq.upload(rand_vec(arng, size_t(heads) * D, -1.0f, 1.0f));
                bK.upload(rand_vec(arng, size_t(seq) * nkv * D, -0.5f, 0.5f));
                bV.upload(rand_vec(arng, size_t(seq) * nkv * D, -0.5f, 0.5f));
                const float sc = 1.0f / std::sqrt(float(D));
                VkBatch b(ctx, 10);
                b.begin();
                for (int r = 0; r < 5; ++r) { kk.attn_decode(b, bq, bK, bV, bO, seq, heads, nkv, D, sc); b.barrier(); }
                b.end();
                b.submit_wait();
                double best = 1e9;
                for (int it = 0; it < 5; ++it) {
                    double w = b.submit_wait();
                    best = std::min(best, b.last_gpu_ms() > 0 ? b.last_gpu_ms() : w);
                }
                return best / 5.0;
            };
            const double attn_v10 = bench_attn(k_base);
            const double attn_v13 = bench_attn(k);
            const double gq4_v10 = gemv_bandwidth(ctx, k_base, WeightFormat::GGUF_Q4_0, 8192, 4096, 5);
            const double gq4_v13 = gemv_bandwidth(ctx, k, WeightFormat::GGUF_Q4_0, 8192, 4096, 5);
            const BlockResult blk_v10 = bench_transformer_block(ctx, k_base, BlockShape::llama_1b(), WeightFormat::GGUF_Q4_0, 5, 8);
            const BlockResult blk_v13 = bench_transformer_block(ctx, k, BlockShape::llama_1b(), WeightFormat::GGUF_Q4_0, 5, 8);
            const double ms10 = blk_v10.ms_gpu > 0 ? blk_v10.ms_gpu : blk_v10.ms_wall;
            const double ms13 = blk_v13.ms_gpu > 0 ? blk_v13.ms_gpu : blk_v13.ms_wall;
            std::printf("  [V2 A/B SPIR-V 1.0 vs 1.3-Subgroups(wide_sg=%u)] attn4k: %.3f -> %.3f ms (%.2fx) | "
                        "gguf_q4_0 gemv: %.1f -> %.1f GB/s | llama-1b layer: %.3f -> %.3f ms (%.2fx)\n",
                        k.required_subgroup_size(), attn_v10, attn_v13, attn_v10 / std::max(1e-4, attn_v13),
                        gq4_v10, gq4_v13, ms10, ms13, ms10 / std::max(1e-4, ms13));
        }

        if (opt.bench) {
            const bool gpu = di.is_gpu();
            // GEMV bandwidth: 128 MiB FP32 matrix on GPUs (well above any LLC), 16 MiB on CPU devices.
            uint32_t M = gpu ? 8192 : 2048, K = 4096;
            const uint64_t maxbytes = std::min<uint64_t>(di.max_storage_buffer_range, di.device_local_bytes / 4);
            while (uint64_t(M) * K * 4 > maxbytes && M > 256) M /= 2;
            std::printf("  gemv %ux%u (weight bytes streamed):", M, K);
            for (WeightFormat f : kFormats) {
                s.gemv_gbps[static_cast<int>(f)] = gemv_bandwidth(ctx, k, f, M, K, opt.iters);
                std::printf("  %s %.1f GB/s", weight_format_name(f), s.gemv_gbps[static_cast<int>(f)]);
            }
            std::printf("\n");
            auto run_block = [&](const BlockShape& S, WeightFormat f, int iters, uint32_t lps, uint32_t layers) {
                BlockResult r = bench_transformer_block(ctx, k, S, f, iters, lps);
                // End-to-end layer (K up to 14336 reductions, 13 dispatches) vs double golden.
                char nm[160];
                std::snprintf(nm, sizeof(nm), "transformer block %s %s (13 dispatches) vs CPU golden max_err=%.2e (tol 1e-4)",
                              S.name.c_str(), weight_format_name(f), r.max_err);
                report(r.verified && r.max_err <= kTol, nm);
                const double ms = r.ms_gpu > 0 ? r.ms_gpu : r.ms_wall;
                std::printf("  block %-8s %-14s: %.3f ms/layer (gpu %s, wall %.3f) %.1f MiB/layer -> %.1f GB/s; "
                            "~%.1f tok/s for %u layers (no lm_head)\n",
                            S.name.c_str(), weight_format_name(f), ms, r.ms_gpu > 0 ? "ts" : "n/a", r.ms_wall,
                            r.bytes / (1 << 20), r.gbps, 1000.0 / (ms * layers), layers);
                return std::pair<double, double>{ms, r.gbps};
            };

            std::string shape = opt.shape;
            if (shape == "auto") shape = gpu ? "llama-1b" : "tiny";
            BlockShape S = shape == "llama-8b" ? BlockShape::llama_8b() : shape == "llama-1b" ? BlockShape::llama_1b()
                                                                                           : BlockShape::tiny();
            s.shape = S.name;
            // Not a failure: e.g. lavapipe caps maxStorageBufferRange at 128 MiB, below one llama-8b FP32 matrix.
            const bool fits = S.largest_matrix_bytes() <= di.max_storage_buffer_range &&
                              S.weight_elems() * 4 <= di.device_local_bytes / 2;
            if (!fits)
                std::printf("  block %s SKIPPED: %.0f MiB matrix vs maxStorageBufferRange %.0f MiB / %.0f MiB memory\n",
                            S.name.c_str(), S.largest_matrix_bytes() / 1048576.0, di.max_storage_buffer_range / 1048576.0,
                            di.device_local_bytes / 1048576.0);
            s.layers = layers_of(S.name);
            const int block_iters = gpu ? opt.iters : 2;
            const uint32_t lps = gpu ? 8 : 1;
            for (WeightFormat f : kFormats) {
                if (!fits) break;
                auto [ms, gbps] = run_block(S, f, block_iters, lps, s.layers);
                s.block_ms[static_cast<int>(f)] = ms;
                s.block_gbps[static_cast<int>(f)] = gbps;
                if (S.name == "llama-1b" && f == WeightFormat::GGUF_Q4_0) s.l1b_gguf_ms = ms, s.l1b_gguf_gbps = gbps;
            }
            // llama-1b with native GGUF Q4_0 (18 B) weights on every device (CPU devices default to `tiny`
            // above; a Q4 llama-1b layer is ~40 MiB, well inside lavapipe's 128 MiB SSBO range).
            if (s.l1b_gguf_ms < 0) {
                const BlockShape L = BlockShape::llama_1b();
                if (uint64_t(L.ffn) * L.hidden / 32 * 18 <= di.max_storage_buffer_range &&
                    L.weight_elems() <= di.device_local_bytes / 2) {
                    auto [ms, gbps] = run_block(L, WeightFormat::GGUF_Q4_0, gpu ? opt.iters : 2, gpu ? 8 : 1,
                                                layers_of(L.name));
                    s.l1b_gguf_ms = ms;
                    s.l1b_gguf_gbps = gbps;
                }
            }
        }
    } catch (const std::exception& e) {
        s.error = e.what();
        report(false, std::string("device error: ") + e.what());
    }
    s.passed = g_passed - p0;
    s.failed = g_failed - f0;
    return s;
}

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--list-devices] [--device all|auto|intel|amd|nvidia|apple|cpu|<idx>[,...]]\n"
        "          [--shape auto|tiny|llama-1b|llama-8b] [--no-bench] [--iters N] [--require-device]\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--list-devices") opt.list_only = true;
        else if (a == "--device") opt.device = next();
        else if (a == "--shape") opt.shape = next();
        else if (a == "--no-bench") opt.bench = false;
        else if (a == "--iters") opt.iters = std::max(1, std::atoi(next().c_str()));
        else if (a == "--require-device") opt.require_device = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { usage(argv[0]); return 2; }
    }
    if (opt.shape != "auto" && opt.shape != "tiny" && opt.shape != "llama-1b" && opt.shape != "llama-8b") {
        usage(argv[0]);
        return 2;
    }

    if (!opt.list_only) host_tests();

    std::unique_ptr<Instance> inst;
    try {
        inst = std::make_unique<Instance>();
    } catch (const std::exception& e) {
        std::printf("\nVulkan unavailable: %s\n", e.what());
    }
    const size_t ndev = inst ? inst->devices().size() : 0;
    std::printf("\n== Vulkan devices (instance api %s) ==\n",
                inst ? (std::to_string(VK_API_VERSION_MAJOR(inst->api_version())) + "." +
                        std::to_string(VK_API_VERSION_MINOR(inst->api_version()))).c_str()
                     : "n/a");
    if (inst)
        for (const auto& d : inst->devices()) print_device(d);
    if (ndev == 0) std::printf("  (none)\n");
    if (opt.list_only) return ndev ? 0 : 1;

    std::vector<DeviceSummary> sums;
    if (ndev) {
        std::vector<uint32_t> sel;
        try {
            sel = select_devices(inst->devices(), opt.device);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
        if (sel.empty()) {
            std::printf("\nno device matches --device %s\n", opt.device.c_str());
            report(!opt.require_device, "--device " + opt.device + " matched at least one device");
        }
        for (uint32_t idx : sel) sums.push_back(run_device(*inst, inst->devices()[idx], opt));

        // SPEC-04 Marco PC-1: Real heterogeneous multi-GPU hardware verification when >= 2 hardware GPUs are present
        if (opt.device == "all" || opt.device.find(',') != std::string::npos) {
            std::vector<uint32_t> hw_gpus;
            try {
                hw_gpus = resolve_vulkan_devices(inst->devices(), "all");
            } catch (...) {}
            if (!hw_gpus.empty()) {
                std::printf("\n== TopologyProbe (%zu HW GPUs) ==\n", hw_gpus.size());
                try {
                    auto tp0 = std::chrono::steady_clock::now();
                    auto probed = probe_gpu_topology(*inst, hw_gpus);
                    auto tp1 = std::chrono::steady_clock::now();
                    const double probe_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    for (const auto& e : probed) {
                        std::printf("  [probe] #%u %s: BW_vram=%.1f GB/s H2D=%.1f D2H=%.1f sync=%.1f us coopmat=%d(fp16:%d,bf16:%d,fp8:%d) rebar=%d uma=%d dmabuf=%d\n",
                                    e.info.index, e.info.name.c_str(), e.bw_vram_gbps, e.bw_h2d_gbps, e.bw_d2h_gbps,
                                    e.sync_lat_us, e.info.has_cooperative_matrix, e.info.coopmat_fp16, e.info.coopmat_bf16, e.info.coopmat_fp8,
                                    e.has_rebar, e.is_uma, e.has_dma_buf);
                    }
                    char pmsg[160];
                    std::snprintf(pmsg, sizeof(pmsg), "TopologyProbe (%zu GPUs) completed in %.1f ms", probed.size(), probe_ms);
                    report(!probed.empty(), pmsg);
                } catch (const std::exception& e) {
                    std::printf("  [probe] failed: %s\n", e.what());
                }
            }
            if (hw_gpus.size() >= 2) {
                std::printf("\n== SPEC-04 PC-1: Heterogeneous Multi-GPU Port Channel (%zu HW GPUs) ==\n", hw_gpus.size());
                try {
                    auto tp0 = std::chrono::steady_clock::now();
                    auto probed = probe_gpu_topology(*inst, hw_gpus);
                    auto tp1 = std::chrono::steady_clock::now();
                    const double probe_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                    bool probe_ok = probed.size() == hw_gpus.size() && probe_ms < 500.0;
                    for (const auto& e : probed) {
                        std::printf("  [probe] #%u %s: BW_vram=%.1f GB/s H2D=%.1f D2H=%.1f sync=%.1f us rebar=%d uma=%d dmabuf=%d\n",
                                    e.info.index, e.info.name.c_str(), e.bw_vram_gbps, e.bw_h2d_gbps, e.bw_d2h_gbps,
                                    e.sync_lat_us, e.has_rebar, e.is_uma, e.has_dma_buf);
                        probe_ok = probe_ok && e.bw_vram_gbps > 0.5 && e.bw_h2d_gbps > 0.1 && e.bw_d2h_gbps > 0.1 && e.sync_lat_us > 0.0;
                    }
                    char pmsg[160];
                    std::snprintf(pmsg, sizeof(pmsg), "PC-1 TopologyProbe (%zu GPUs) completed in %.1f ms", probed.size(), probe_ms);
                    report(probe_ok, pmsg);

                    // Verify --vulkan-devices auto anti-straggler when discrete + UMA are both present
                    bool has_disc = false, has_uma = false;
                    for (const auto& e : probed) {
                        if (e.is_uma) has_uma = true; else has_disc = true;
                    }
                    if (has_disc && has_uma) {
                        ink::VkDevicePool pool_auto;
                        pool_auto.init("auto", 0.0, 0, /*tp_force=*/false);
                        bool no_uma_in_tp = true;
                        for (uint32_t pi : pool_auto.plan().tp_entry_indices) {
                            if (pool_auto.probed_topology()[pi].is_uma) no_uma_in_tp = false;
                        }
                        report(pool_auto.num_tp_gpus() >= 1 && pool_auto.plan().anti_straggler_triggered && no_uma_in_tp,
                               "PC-1 auto anti-straggler excludes UMA iGPU when discrete GPU(s) are present");
                    }

                    // Activate heterogeneous multi-GPU TP across first 2 HW GPUs via tp_force=true
                    std::string spec2 = std::to_string(hw_gpus[0]) + "," + std::to_string(hw_gpus[1]);
                    ink::VkDevicePool pool;
                    pool.init(spec2, 0.0, 0, /*tp_force=*/true);
                    report(pool.num_tp_gpus() == 2, "PC-1 VkDevicePool initialized 2 heterogeneous HW GPUs: " + pool.plan().summary);

                    Rng mrng(40501);
                    const uint32_t M = 384, K = 512;
                    std::vector<float> w_f32(size_t(M) * K), bias(M);
                    mrng.fill(w_f32, -1.0f, 1.0f);
                    mrng.fill(bias, -0.5f, 0.5f);
                    // Build valid Q4_K & Q6_K raw GGUF buffers via ink::gguf::quantize_row
                    auto make_gguf_mat = [&](uint32_t gtype) {
                        const size_t rb = ink::gguf::row_bytes(gtype, static_cast<int>(K));
                        std::vector<uint8_t> raw(size_t(M) * rb);
                        std::vector<float> deq(size_t(M) * K);
                        for (uint32_t r = 0; r < M; ++r) {
                            ink::gguf::quantize_row(gtype, w_f32.data() + size_t(r) * K, raw.data() + size_t(r) * rb, static_cast<int>(K));
                            ink::gguf::dequant_row(gtype, raw.data() + size_t(r) * rb, deq.data() + size_t(r) * K, static_cast<int>(K));
                        }
                        return std::make_pair(std::move(raw), std::move(deq));
                    };
                    auto [q4k_raw, q4k_deq] = make_gguf_mat(ink::gguf::GGML_Q4_K);
                    auto [q6k_raw, q6k_deq] = make_gguf_mat(ink::gguf::GGML_Q6_K);

                    int id_f32_r = pool.upload_row_sharded(ink::gguf::GGML_F32, w_f32.data(), K, M);
                    int id_f32_c = pool.upload_col_sharded(ink::gguf::GGML_F32, w_f32.data(), K, M);
                    int id_q4k_r = pool.upload_row_sharded(ink::gguf::GGML_Q4_K, q4k_raw.data(), K, M);
                    int id_q4k_c = pool.upload_col_sharded(ink::gguf::GGML_Q4_K, q4k_raw.data(), K, M);
                    int id_q6k_r = pool.upload_row_sharded(ink::gguf::GGML_Q6_K, q6k_raw.data(), K, M);
                    int id_q6k_c = pool.upload_col_sharded(ink::gguf::GGML_Q6_K, q6k_raw.data(), K, M);
                    report(id_f32_r >= 0 && id_f32_c >= 0 && id_q4k_r >= 0 && id_q4k_c >= 0 && id_q6k_r >= 0 && id_q6k_c >= 0,
                           "PC-1 zero-requant RowSharded & ColSharded uploads (F32, Q4_K, Q6_K) across 2 HW GPUs");

                    auto check_mat = [&](const std::string& label, int mid, const std::vector<float>& ref_w, uint32_t T, bool use_bias) {
                        auto x = rand_vec(mrng, size_t(T) * K, -1.0f, 1.0f);
                        std::vector<float> got(size_t(T) * M, 0.0f), want(size_t(T) * M, 0.0f);
                        for (uint32_t t = 0; t < T; ++t) {
                            ref::gemv(ref_w.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K);
                            if (use_bias)
                                for (uint32_t r = 0; r < M; ++r) want[size_t(t) * M + r] += bias[r];
                        }
                        pool.matmul(mid, x.data(), static_cast<int>(T), got.data(), use_bias ? &bias : nullptr);
                        parity(label, got, want, 1e-4);
                    };
                    for (uint32_t T : {1u, 20u}) {
                        const std::string ts = " T=" + std::to_string(T);
                        check_mat("PC-1 2-GPU RowSharded F32" + ts, id_f32_r, w_f32, T, true);
                        check_mat("PC-1 2-GPU ColSharded F32 AllReduce" + ts, id_f32_c, w_f32, T, true);
                        check_mat("PC-1 2-GPU RowSharded Q4_K" + ts, id_q4k_r, q4k_deq, T, false);
                        check_mat("PC-1 2-GPU ColSharded Q4_K AllReduce" + ts, id_q4k_c, q4k_deq, T, true);
                        check_mat("PC-1 2-GPU RowSharded Q6_K" + ts, id_q6k_r, q6k_deq, T, false);
                        check_mat("PC-1 2-GPU ColSharded Q6_K AllReduce" + ts, id_q6k_c, q6k_deq, T, true);
                    }

                    // Per-GPU --vram-budget rejection check (10 KiB budget refuses a 768 KiB upload cleanly)
                    {
                        ink::VkDevicePool tiny_pool;
                        tiny_pool.init(spec2, 0.00001, 0, /*tp_force=*/true);
                        int rej = tiny_pool.upload_row_sharded(ink::gguf::GGML_F32, w_f32.data(), K, M);
                        report(rej < 0 && tiny_pool.total_resident_bytes() == 0,
                               "PC-1 per-GPU --vram-budget rejects oversubscribed shard cleanly with 0 leaked bytes");
                    }

                    // AllReduce 10 KiB microbenchmark (SPEC-04 PC-1: ring reduce+ReBAR WC bcast < 35 us + full GPU barrier reported)
                    const auto ar = pool.bench_allreduce_10kib_us(100);
                    char armsg[220];
                    std::snprintf(armsg, sizeof(armsg),
                                  "PC-1 AllReduce 10 KiB across 2 HW GPUs: ring=%.2f us (< 35 us), full GPU fence=%.1f us",
                                  ar.ring_reduce_bcast_us, ar.full_gpu_barrier_us);
                    report(ar.ring_reduce_bcast_us > 0.0 && ar.ring_reduce_bcast_us < 35.0 && ar.full_gpu_barrier_us > 0.0, armsg);

                    // Regression test (C1): safe re-init() destroys old mats -> slots -> instance in reverse order
                    pool.init(spec2, 0.0, 0, /*tp_force=*/true);
                    report(pool.num_tp_gpus() == 2 && pool.total_resident_bytes() == 0,
                           "PC-1 VkDevicePool safe re-init() teardown without UAF");
                } catch (const std::exception& e) {
                    report(false, std::string("PC-1 multi-GPU test error: ") + e.what());
                }
            }
        }
    } else {
        report(!opt.require_device, "at least one Vulkan device present (--require-device)");
    }

    std::printf("\n== summary ==\n");
    for (const auto& s : sums) {
        std::printf("  %-40s %3d pass %2d fail", s.name.c_str(), s.passed, s.failed);
        if (s.gemv_gbps[0] > 0) {
            std::printf("\n      gemv GB/s: f32 %.1f | q4_0 %.1f | gguf-q4_0(18B) %.1f | gguf-q4_1(20B) %.1f", s.gemv_gbps[0],
                        s.gemv_gbps[1], s.gemv_gbps[2], s.gemv_gbps[3]);
            std::printf("\n      %s layer ms: f32 %.3f | q4_0 %.3f | gguf-q4_0 %.3f | gguf-q4_1 %.3f", s.shape.c_str(),
                        s.block_ms[0], s.block_ms[1], s.block_ms[2], s.block_ms[3]);
            if (s.l1b_gguf_ms > 0)
                std::printf("\n      llama-1b GGUF Q4_0(18B) layer: %.3f ms (%.1f GB/s)", s.l1b_gguf_ms, s.l1b_gguf_gbps);
        }
        std::printf("\n");
    }
    std::printf("SPIR-V codegen: %.3f ms cold, %.3f ms warm (%zu kernels, pure C++20)\n", g_spirv_cold_ms, g_spirv_warm_ms,
                warpgrid::vulkan::spirv::shaders().size());
    std::printf("TOTAL: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
