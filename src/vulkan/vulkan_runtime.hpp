// WarpGrid portable Vulkan compute runtime (header-only).
//
// Dependencies: the system <vulkan/vulkan.h> and the Vulkan loader (-lvulkan). Nothing else:
// no Vulkan SDK, no shaderc/glslang, no VMA. Shaders are SPIR-V 1.0 modules built at runtime in
// pure C++20 by src/vulkan/spv_builder.hpp (well under 1 ms for every kernel).
//
// Threading: one VkContext may be shared by several threads. Queue submissions and the context's
// command pool are guarded by internal mutexes (Vulkan requires external synchronisation for both);
// every VkBatch owns its own command and descriptor pools, so batches record concurrently without
// locks. A single VkBatch (or VkBuf) object must still be used by one thread at a time.
//
// Targets every Vulkan 1.1+ compute device: Intel ANV (UHD/Iris Xe/Arc), AMD RADV/AMDVLK,
// NVIDIA proprietary, Apple MoltenVK and Mesa Lavapipe (CPU).
//
// Building blocks:
//   Instance          - VkInstance + physical-device discovery (DeviceInfo per GPU)
//   select_devices()  - "--device all|auto|intel|amd|nvidia|apple|cpu|<index>[,...]"
//   VkContext         - logical device + compute queue + command pool for one DeviceInfo
//   VkBuf             - storage buffer (device-local; persistently mapped on unified memory)
//   VkComputePipeline - shader module + descriptor/pipeline layout + compute pipeline
//   VkBatch           - recorded command buffer of dispatches, submit/wait, wall + GPU timing
#pragma once

#if defined(_WIN32) && defined(WARPGRID_WIN32_DLOPEN_VULKAN)
#include "vulkan_win32_loader.hpp"
#elif !defined(_WIN32) && defined(WARPGRID_DLOPEN_VULKAN)
#include "vulkan_dlopen_loader.hpp"
#else
#include <vulkan/vulkan.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace warpgrid::vulkan {

class VkError : public std::runtime_error {
public:
    VkError(VkResult r, const std::string& what)
        : std::runtime_error(what + " failed: " + result_name(r)), result(r) {}
    VkResult result;

    static const char* result_name(VkResult r) {
        switch (r) {
            case VK_SUCCESS: return "VK_SUCCESS";
            case VK_NOT_READY: return "VK_NOT_READY";
            case VK_TIMEOUT: return "VK_TIMEOUT";
            case VK_INCOMPLETE: return "VK_INCOMPLETE";
            case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
            case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
            case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
            case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
            case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
            case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
            case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
            case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
            case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
            case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
            case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
            case VK_ERROR_INVALID_SHADER_NV: return "VK_ERROR_INVALID_SHADER_NV";
            default: return "VK_ERROR_UNKNOWN";
        }
    }
};

inline bool vulkan_loader_available() {
#if !defined(_WIN32) && defined(WARPGRID_DLOPEN_VULKAN)
    return posix_vk::loader_available();
#else
    return true;
#endif
}

inline void vk_check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw VkError(r, what);
}

// ---------------------------------------------------------------------------
// Device discovery
// ---------------------------------------------------------------------------
enum class Vendor { Intel, AMD, NVIDIA, Apple, Qualcomm, ARM, Imagination, Software, Other };

inline const char* vendor_name(Vendor v) {
    switch (v) {
        case Vendor::Intel: return "Intel";
        case Vendor::AMD: return "AMD";
        case Vendor::NVIDIA: return "NVIDIA";
        case Vendor::Apple: return "Apple";
        case Vendor::Qualcomm: return "Qualcomm";
        case Vendor::ARM: return "ARM";
        case Vendor::Imagination: return "Imagination";
        case Vendor::Software: return "Software";
        default: return "Other";
    }
}

inline const char* device_type_name(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
        default: return "other";
    }
}

inline Vendor classify_vendor(uint32_t vendor_id, VkPhysicalDeviceType type) {
    if (type == VK_PHYSICAL_DEVICE_TYPE_CPU) return Vendor::Software;  // lavapipe / SwiftShader
    switch (vendor_id) {
        case 0x8086: return Vendor::Intel;
        case 0x1002: case 0x1022: return Vendor::AMD;
        case 0x10DE: return Vendor::NVIDIA;
        case 0x106B: return Vendor::Apple;
        case 0x5143: return Vendor::Qualcomm;      // Snapdragon Adreno (Windows/Android/Turnip)
        case 0x13B5: return Vendor::ARM;           // ARM Mali / Immortalis (Panthor/Bifrost/Valhall)
        case 0x1010: return Vendor::Imagination;   // PowerVR (RISC-V JH7110 / SpacemiT K1)
        case 0x10005: return Vendor::Software;     // VK_VENDOR_ID_MESA (lavapipe)
        default: return Vendor::Other;
    }
}

struct DeviceInfo {
    uint32_t index = 0;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    std::string name;
    std::string driver_name;   // e.g. "Intel open-source Mesa driver" (Vulkan 1.2+ drivers)
    std::string driver_info;   // e.g. "Mesa 25.2.3"
    Vendor vendor = Vendor::Other;
    VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    uint32_t vendor_id = 0, device_id = 0, api_version = 0, driver_version = 0;
    uint64_t device_local_bytes = 0;      // largest DEVICE_LOCAL heap
    uint64_t device_local_budget = 0;     // VK_EXT_memory_budget (0 if unavailable)
    uint64_t host_visible_device_local_bytes = 0;  // largest heap with a DEVICE_LOCAL|HOST_VISIBLE type
    bool memory_budget_ext = false;
    bool ext_memory_host = false;         // VK_EXT_external_memory_host (zero-copy mmap import on UMA)
    uint64_t min_imported_host_ptr_align = 0;
    bool unified_memory = false;          // iGPU/CPU: device-local memory is host-coherent system RAM
    uint32_t subgroup_size = 0;
    bool subgroup_arith_compute = false;
    bool subgroup_size_control = false;
    bool compute_full_subgroups = false;
    uint32_t min_subgroup_size = 0;
    uint32_t max_subgroup_size = 0;
    bool required_subgroup_size_compute = false;
    uint32_t max_wg_invocations = 0;
    uint32_t max_wg_size[3] = {0, 0, 0};
    uint32_t max_wg_count[3] = {0, 0, 0};
    uint32_t max_shared_bytes = 0;
    uint32_t max_push_constant_bytes = 0;
    uint64_t max_storage_buffer_range = 0;
    uint64_t min_storage_offset_align = 0;
    uint32_t max_bound_descriptor_sets = 0;
    uint32_t max_per_stage_storage_buffers = 4;
    float timestamp_period_ns = 0.0f;
    uint32_t compute_queue_family = UINT32_MAX;
    uint32_t timestamp_valid_bits = 0;
    bool has_cooperative_matrix = false;
    bool coopmat_fp16 = false;
    bool coopmat_bf16 = false;
    bool coopmat_fp8 = false;
    bool has_subgroup_size_control = false;
    bool has_external_memory_host = false;
    bool has_external_memory_dma_buf = false;

    bool is_gpu() const { return type != VK_PHYSICAL_DEVICE_TYPE_CPU && vendor != Vendor::Software; }
    bool is_mobile_tile_gpu() const {
        return vendor == Vendor::Qualcomm || vendor == Vendor::ARM || vendor == Vendor::Imagination;
    }
    bool has_rebar() const {
        return type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !unified_memory &&
               host_visible_device_local_bytes > (256ull << 20);
    }

    std::string api_string() const {
        return std::to_string(VK_API_VERSION_MAJOR(api_version)) + "." +
               std::to_string(VK_API_VERSION_MINOR(api_version)) + "." +
               std::to_string(VK_API_VERSION_PATCH(api_version));
    }
};

using VulkanDeviceInfo = DeviceInfo;

class Instance {
public:
    explicit Instance(const char* app_name = "warpgrid-vulkan") {
        uint32_t loader_ver = VK_API_VERSION_1_0;
        auto enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        if (enum_ver) enum_ver(&loader_ver);
        if (loader_ver < VK_API_VERSION_1_1)
            throw std::runtime_error("Vulkan loader is 1.0; WarpGrid needs Vulkan 1.1+");
        loader_version_ = loader_ver;
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = app_name;
        app.applicationVersion = 1;
        app.pEngineName = "warpgrid";
        app.engineVersion = 1;
#ifdef VK_API_VERSION_1_3
        app.apiVersion = loader_ver >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3
                       : (loader_ver >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1);
#else
        app.apiVersion = loader_ver >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
#endif
        api_ = app.apiVersion;

        std::vector<const char*> exts;
        uint32_t n_ext = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> avail(n_ext);
        vkEnumerateInstanceExtensionProperties(nullptr, &n_ext, avail.data());
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
#ifdef VK_KHR_portability_enumeration
        for (auto& e : avail) {  // MoltenVK is a portability driver; enumerate it too
            if (std::strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
                exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            }
        }
#endif
        std::vector<const char*> layers;
        const char* want_validation = std::getenv("WARPGRID_VK_VALIDATION");
        if (want_validation && *want_validation == '1') {
            uint32_t n_layers = 0;
            vkEnumerateInstanceLayerProperties(&n_layers, nullptr);
            std::vector<VkLayerProperties> lp(n_layers);
            vkEnumerateInstanceLayerProperties(&n_layers, lp.data());
            for (auto& l : lp)
                if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
                    layers.push_back("VK_LAYER_KHRONOS_validation");
            if (layers.empty()) std::fprintf(stderr, "[vulkan] WARPGRID_VK_VALIDATION=1 but layer not installed\n");
        }
        ci.pApplicationInfo = &app;
        ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        ci.ppEnabledExtensionNames = exts.data();
        ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
        ci.ppEnabledLayerNames = layers.data();
        vk_check(vkCreateInstance(&ci, nullptr, &inst_), "vkCreateInstance");
        enumerate();
    }
    ~Instance() {
        if (inst_) vkDestroyInstance(inst_, nullptr);
    }
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    VkInstance handle() const { return inst_; }
    uint32_t api_version() const { return api_; }
    uint32_t loader_version() const { return loader_version_; }
    const std::vector<DeviceInfo>& devices() const { return devices_; }

private:
    static bool has_ext(const std::vector<VkExtensionProperties>& v, const char* name) {
        for (auto& e : v)
            if (std::strcmp(e.extensionName, name) == 0) return true;
        return false;
    }

    void enumerate() {
        uint32_t n = 0;
        VkResult r = vkEnumeratePhysicalDevices(inst_, &n, nullptr);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) vk_check(r, "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> pds(n);
        if (n) vkEnumeratePhysicalDevices(inst_, &n, pds.data());
        for (uint32_t i = 0; i < n; ++i) devices_.push_back(describe(pds[i], i));
    }

    DeviceInfo describe(VkPhysicalDevice pd, uint32_t index) const {
        DeviceInfo d;
        d.index = index;
        d.pd = pd;
        VkPhysicalDeviceProperties base{};
        vkGetPhysicalDeviceProperties(pd, &base);
        d.api_version = base.apiVersion;
        d.driver_version = base.driverVersion;
        d.vendor_id = base.vendorID;
        d.device_id = base.deviceID;
        d.type = base.deviceType;
        d.name = base.deviceName;
        d.vendor = classify_vendor(base.vendorID, base.deviceType);
        const VkPhysicalDeviceLimits& lim = base.limits;
        d.max_wg_invocations = lim.maxComputeWorkGroupInvocations;
        for (int k = 0; k < 3; ++k) {
            d.max_wg_size[k] = lim.maxComputeWorkGroupSize[k];
            d.max_wg_count[k] = lim.maxComputeWorkGroupCount[k];
        }
        d.max_shared_bytes = lim.maxComputeSharedMemorySize;
        d.max_push_constant_bytes = lim.maxPushConstantsSize;
        d.max_storage_buffer_range = lim.maxStorageBufferRange;
        d.min_storage_offset_align = lim.minStorageBufferOffsetAlignment;
        d.max_bound_descriptor_sets = lim.maxBoundDescriptorSets;
        d.max_per_stage_storage_buffers = lim.maxPerStageDescriptorStorageBuffers;
        d.timestamp_period_ns = lim.timestampPeriod;

        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &n_ext, exts.data());
        d.memory_budget_ext = has_ext(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        d.ext_memory_host = has_ext(exts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#endif

        // Hardware feature & extension probing: cooperative matrix, subgroup size control, external memory
#ifndef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
#endif
#ifndef VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME
#define VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME "VK_EXT_external_memory_dma_buf"
#endif
        d.has_cooperative_matrix = has_ext(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        d.has_subgroup_size_control = has_ext(exts, "VK_EXT_subgroup_size_control");
        d.has_external_memory_host = has_ext(exts, "VK_EXT_external_memory_host");
        d.has_external_memory_dma_buf = has_ext(exts, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
        if (d.has_cooperative_matrix) {
#ifndef VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR static_cast<VkStructureType>(1000506001)
#endif
            struct CoopMatProp {
                VkStructureType sType;
                void* pNext;
                uint32_t MSize;
                uint32_t NSize;
                uint32_t KSize;
                uint32_t AType;
                uint32_t BType;
                uint32_t CType;
                uint32_t ResultType;
                VkBool32 saturatingAccumulation;
                uint32_t scope;
            };
            typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR_t)(
                VkPhysicalDevice physicalDevice, uint32_t* pPropertyCount, void* pProperties);
            auto fn_coop = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR_t>(
                vkGetInstanceProcAddr(inst_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (fn_coop) {
                uint32_t num_props = 0;
                if (fn_coop(pd, &num_props, nullptr) == VK_SUCCESS && num_props > 0) {
                    std::vector<CoopMatProp> props(num_props);
                    for (auto& p : props) {
                        p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                        p.pNext = nullptr;
                    }
                    if (fn_coop(pd, &num_props, props.data()) == VK_SUCCESS) {
                        for (uint32_t i = 0; i < num_props; ++i) {
                            const uint32_t atype = props[i].AType;
                            const uint32_t btype = props[i].BType;
                            const uint32_t scope = props[i].scope;
                            // Require subgroup scope (VK_SCOPE_SUBGROUP_KHR = 3) and matching AType == BType
                            if (scope == 3u && atype == btype) {
                                if (atype == 0) d.coopmat_fp16 = true;
                                if (atype == 1000141000u) d.coopmat_bf16 = true;
                                if (atype == 1000491002u || atype == 1000491003u) d.coopmat_fp8 = true;
                            }
                        }
                    }
                }
            }
        }

        // Subgroup + driver + subgroup-size-control + external-memory-host properties (core 1.1 / 1.2 / 1.3)
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
#if defined(VK_API_VERSION_1_3) && defined(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
        const bool has_ssc_ext = base.apiVersion >= VK_API_VERSION_1_3 ||
                                 has_ext(exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        VkPhysicalDeviceSubgroupSizeControlProperties ssc_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
#endif
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
#endif
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        void** tail_next = &p2.pNext;
        *tail_next = &sg;
        tail_next = &sg.pNext;
        const bool driver_props = base.apiVersion >= VK_API_VERSION_1_2 ||
                                  has_ext(exts, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
        if (driver_props) {
            *tail_next = &drv;
            tail_next = &drv.pNext;
        }
#if defined(VK_API_VERSION_1_3) && defined(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
        if (has_ssc_ext) {
            *tail_next = &ssc_props;
            tail_next = &ssc_props.pNext;
        }
#endif
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (d.ext_memory_host) {
            *tail_next = &ext_host;
            tail_next = &ext_host.pNext;
        }
#endif
        vkGetPhysicalDeviceProperties2(pd, &p2);
        d.subgroup_size = sg.subgroupSize;
        d.subgroup_arith_compute = (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                   (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        if (driver_props) {
            d.driver_name = drv.driverName;
            d.driver_info = drv.driverInfo;
        }
#if defined(VK_API_VERSION_1_3) && defined(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
        if (has_ssc_ext) {
            VkPhysicalDeviceSubgroupSizeControlFeatures ssc_feat{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &ssc_feat;
            vkGetPhysicalDeviceFeatures2(pd, &f2);
            d.subgroup_size_control = ssc_feat.subgroupSizeControl == VK_TRUE;
            d.compute_full_subgroups = ssc_feat.computeFullSubgroups == VK_TRUE;
            d.min_subgroup_size = ssc_props.minSubgroupSize;
            d.max_subgroup_size = ssc_props.maxSubgroupSize;
            d.required_subgroup_size_compute =
                (ssc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
        }
#endif
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (d.ext_memory_host) {
            d.min_imported_host_ptr_align = ext_host.minImportedHostPointerAlignment;
        }
#endif

        // Memory heaps / budget / unified-memory detection
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        if (d.memory_budget_ext) mp2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);
        const VkPhysicalDeviceMemoryProperties& mp = mp2.memoryProperties;
        int best_heap = -1;
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
            if (!(mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            if (mp.memoryHeaps[h].size > d.device_local_bytes) {
                d.device_local_bytes = mp.memoryHeaps[h].size;
                best_heap = static_cast<int>(h);
            }
        }
        if (d.memory_budget_ext && best_heap >= 0) d.device_local_budget = budget.heapBudget[best_heap];
        const VkMemoryPropertyFlags dlhv = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t) {
            if ((mp.memoryTypes[t].propertyFlags & dlhv) == dlhv) {
                uint64_t sz = mp.memoryHeaps[mp.memoryTypes[t].heapIndex].size;
                d.host_visible_device_local_bytes = std::max(d.host_visible_device_local_bytes, sz);
            }
        }
        // Unified: integrated/CPU device whose biggest device-local heap is host-visible+coherent.
        // (A dGPU's 256 MiB ReBAR window is device-local+host-visible but is *not* unified memory.)
        d.unified_memory = (d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || d.type == VK_PHYSICAL_DEVICE_TYPE_CPU) &&
                           d.host_visible_device_local_bytes > 0 &&
                           d.host_visible_device_local_bytes == d.device_local_bytes;

        // Compute queue family: prefer a dedicated compute (async) family, else any with COMPUTE.
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        for (uint32_t q = 0; q < nq; ++q) {
            if (!(qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            const bool dedicated = !(qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT);
            if (d.compute_queue_family == UINT32_MAX || (dedicated && (qf[d.compute_queue_family].queueFlags & VK_QUEUE_GRAPHICS_BIT))) {
                d.compute_queue_family = q;
                d.timestamp_valid_bits = qf[q].timestampValidBits;
            }
        }
        return d;
    }

    VkInstance inst_ = VK_NULL_HANDLE;
    uint32_t api_ = 0;
    uint32_t loader_version_ = 0;
    std::vector<DeviceInfo> devices_;
};

inline void print_device(const DeviceInfo& d, FILE* f = stdout) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::fprintf(f, "  [%u] %s\n", d.index, d.name.c_str());
    std::fprintf(f, "      vendor=%s (0x%04x) device=0x%04x type=%s api=%s\n", vendor_name(d.vendor), d.vendor_id,
                 d.device_id, device_type_name(d.type), d.api_string().c_str());
    std::fprintf(f, "      driver=%s %s\n", d.driver_name.empty() ? "?" : d.driver_name.c_str(), d.driver_info.c_str());
    std::fprintf(f, "      device-local heap=%.2f GiB budget=%s unified-memory=%s host-visible-device-local=%.2f GiB\n",
                 d.device_local_bytes / gib,
                 d.device_local_budget ? (std::to_string(d.device_local_budget / gib).substr(0, 5) + " GiB").c_str() : "n/a",
                 d.unified_memory ? "yes" : "no", d.host_visible_device_local_bytes / gib);
    std::fprintf(f, "      subgroup=%u (arith=%s, ctrl=%s[%u..%u]) max-wg-invocations=%u max-wg-size=[%u,%u,%u] shared=%u KiB "
                    "max-ssbo-range=%.2f GiB ssbo-align=%llu ts-period=%.2f ns ext-host-mem=%s(align=%llu)\n",
                 d.subgroup_size, d.subgroup_arith_compute ? "yes" : "no",
                 d.subgroup_size_control ? "yes" : "no", d.min_subgroup_size, d.max_subgroup_size,
                 d.max_wg_invocations, d.max_wg_size[0],
                 d.max_wg_size[1], d.max_wg_size[2], d.max_shared_bytes / 1024,
                 d.max_storage_buffer_range / gib, static_cast<unsigned long long>(d.min_storage_offset_align),
                 d.timestamp_period_ns, d.ext_memory_host ? "yes" : "no",
                 static_cast<unsigned long long>(d.min_imported_host_ptr_align));
    std::fprintf(f, "      features=coopmat:%s(fp16:%s,bf16:%s,fp8:%s) subgroup_size_control:%s ext_mem_host:%s ext_mem_dma_buf:%s\n",
                 d.has_cooperative_matrix ? "yes" : "no",
                 d.coopmat_fp16 ? "yes" : "no",
                 d.coopmat_bf16 ? "yes" : "no",
                 d.coopmat_fp8 ? "yes" : "no",
                 d.has_subgroup_size_control ? "yes" : "no",
                 d.has_external_memory_host ? "yes" : "no",
                 d.has_external_memory_dma_buf ? "yes" : "no");
}

// Parses "--device" specs: all | auto | intel | amd | nvidia | apple | cpu|lavapipe|software | <index>,
// comma separated combinations allowed ("intel,nvidia", "0,2"). Unknown tokens throw.
inline std::vector<uint32_t> select_devices(const std::vector<DeviceInfo>& devs, const std::string& spec) {
    std::vector<uint32_t> out;
    auto add = [&](uint32_t i) {
        if (std::find(out.begin(), out.end(), i) == out.end()) out.push_back(i);
    };
    size_t start = 0;
    while (start <= spec.size()) {
        size_t comma = spec.find(',', start);
        std::string tok = spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        std::transform(tok.begin(), tok.end(), tok.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (tok.empty() || tok == "all") {
            for (auto& d : devs) add(d.index);
        } else if (tok == "auto") {
            // discrete > integrated > virtual > cpu; ties broken by device-local memory
            auto rank = [](const DeviceInfo& d) {
                switch (d.type) {
                    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
                    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
                    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
                    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
                    default: return 0;
                }
            };
            const DeviceInfo* best = nullptr;
            for (auto& d : devs)
                if (!best || rank(d) > rank(*best) || (rank(d) == rank(*best) && d.device_local_bytes > best->device_local_bytes))
                    best = &d;
            if (best) add(best->index);
        } else if (tok == "intel" || tok == "amd" || tok == "nvidia" || tok == "apple" || tok == "cpu" ||
                   tok == "lavapipe" || tok == "software" || tok == "powervr" || tok == "imagination" ||
                   tok == "qualcomm" || tok == "adreno" || tok == "arm" || tok == "mali") {
            Vendor want = tok == "intel" ? Vendor::Intel
                        : tok == "amd" ? Vendor::AMD
                        : tok == "nvidia" ? Vendor::NVIDIA
                        : tok == "apple" ? Vendor::Apple
                        : (tok == "powervr" || tok == "imagination") ? Vendor::Imagination
                        : (tok == "qualcomm" || tok == "adreno") ? Vendor::Qualcomm
                        : (tok == "arm" || tok == "mali") ? Vendor::ARM
                        : Vendor::Software;
            for (auto& d : devs)
                if (d.vendor == want) add(d.index);
        } else {
            char* end = nullptr;
            unsigned long v = std::strtoul(tok.c_str(), &end, 10);
            if (!end || *end != '\0') throw std::invalid_argument("unknown --device token '" + tok + "'");
            if (v >= devs.size()) throw std::invalid_argument("--device index " + tok + " out of range");
            add(static_cast<uint32_t>(v));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Logical device context
// ---------------------------------------------------------------------------
class VkContext {
public:
    VkContext(const Instance& inst, const DeviceInfo& info) : info_(info) {
        if (info.compute_queue_family == UINT32_MAX) throw std::runtime_error(info.name + ": no compute queue");
        qfam_ = info.compute_queue_family;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        std::vector<const char*> exts;
#ifdef VK_KHR_portability_subset
        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties(info.pd, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> avail(n_ext);
        vkEnumerateDeviceExtensionProperties(info.pd, nullptr, &n_ext, avail.data());
        for (auto& e : avail)
            if (std::strcmp(e.extensionName, VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) == 0)
                exts.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);  // required on MoltenVK
#endif
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (info.ext_memory_host && info.min_imported_host_ptr_align > 0) {
            exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        }
#endif
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
#if defined(VK_API_VERSION_1_3) && defined(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
        VkPhysicalDeviceSubgroupSizeControlFeatures ssc_feat{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
        if (info.subgroup_size_control) {
            if (info.api_version < VK_API_VERSION_1_3) {
                exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            }
            ssc_feat.subgroupSizeControl = VK_TRUE;
            ssc_feat.computeFullSubgroups = info.compute_full_subgroups ? VK_TRUE : VK_FALSE;
            dci.pNext = &ssc_feat;
            subgroup_size_control_ = true;
        }
#endif
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.data();
        vk_check(vkCreateDevice(info.pd, &dci, nullptr, &dev_), "vkCreateDevice");
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (info.ext_memory_host && info.min_imported_host_ptr_align > 0) {
            pfn_get_host_ptr_props_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(dev_, "vkGetMemoryHostPointerPropertiesEXT"));
        }
#endif
        vkGetDeviceQueue(dev_, qfam_, 0, &queue_);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = qfam_;
        vk_check(vkCreateCommandPool(dev_, &pci, nullptr, &cmd_pool_), "vkCreateCommandPool");
        vkGetPhysicalDeviceMemoryProperties(info.pd, &mem_props_);
        (void)inst;
    }
    ~VkContext() {
        if (dev_) {
            vkDeviceWaitIdle(dev_);
            if (cmd_pool_) vkDestroyCommandPool(dev_, cmd_pool_, nullptr);
            vkDestroyDevice(dev_, nullptr);
        }
    }
    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    VkDevice device() const { return dev_; }
    // Raw queue / pool handles: callers must hold queue_mutex() / pool_mutex() while using them.
    VkQueue queue() const { return queue_; }
    uint32_t queue_family() const { return qfam_; }
    VkCommandPool command_pool() const { return cmd_pool_; }
    std::mutex& queue_mutex() const { return queue_mu_; }
    std::mutex& pool_mutex() const { return pool_mu_; }
    const DeviceInfo& info() const { return info_; }
    bool has_subgroup_size_control() const { return subgroup_size_control_; }
    bool has_ext_memory_host() const {
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        return pfn_get_host_ptr_props_ != nullptr && info_.min_imported_host_ptr_align > 0;
#else
        return false;
#endif
    }
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    VkResult get_memory_host_pointer_properties(const void* ptr, VkMemoryHostPointerPropertiesEXT& out) const {
        if (!pfn_get_host_ptr_props_) return VK_ERROR_EXTENSION_NOT_PRESENT;
        out = VkMemoryHostPointerPropertiesEXT{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        return pfn_get_host_ptr_props_(dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &out);
    }
#endif

    // Thread-safe vkQueueSubmit (VkQueue requires external synchronisation).
    VkResult submit(const VkSubmitInfo& si, VkFence fence) const {
        std::lock_guard<std::mutex> lk(queue_mu_);
        return vkQueueSubmit(queue_, 1, &si, fence);
    }

    // Picks a memory type: all `required` flags, prefer `preferred` flags as well.
    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const {
        uint32_t fallback = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if (!(type_bits & (1u << i))) continue;
            VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if ((f & required) != required) continue;
            if ((f & preferred) == preferred) return i;
            if (fallback == UINT32_MAX) fallback = i;
        }
        return fallback;
    }
    VkMemoryPropertyFlags memory_flags(uint32_t type) const { return mem_props_.memoryTypes[type].propertyFlags; }

    // One-shot command buffer helper (upload/download copies). Thread-safe: the shared command pool
    // is held while the buffer is allocated/recorded/freed, the queue only for the submit itself;
    // the fence wait runs unlocked. `record` must only record commands (no nested run_once).
    template <class F>
    void run_once(F&& record) {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        auto free_cb = [&] {
            std::lock_guard<std::mutex> lk(pool_mu_);
            vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cb);
        };
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = cmd_pool_;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            vk_check(vkAllocateCommandBuffers(dev_, &ai, &cb), "vkAllocateCommandBuffers");
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VkResult r = vkBeginCommandBuffer(cb, &bi);
            if (r == VK_SUCCESS) {
                record(cb);
                r = vkEndCommandBuffer(cb);
            }
            if (r != VK_SUCCESS) {
                vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cb);
                vk_check(r, "one-shot record");
            }
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkResult r = vkCreateFence(dev_, &fci, nullptr, &fence);
        if (r != VK_SUCCESS) {
            free_cb();
            vk_check(r, "vkCreateFence");
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        r = submit(si, fence);
        if (r == VK_SUCCESS) r = vkWaitForFences(dev_, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(dev_, fence, nullptr);
        free_cb();
        vk_check(r, "one-shot submit");
    }

private:
    DeviceInfo info_;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfam_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    bool subgroup_size_control_ = false;
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
    PFN_vkGetMemoryHostPointerPropertiesEXT pfn_get_host_ptr_props_ = nullptr;
#endif
    mutable std::mutex queue_mu_;  // guards queue_ (vkQueueSubmit)
    mutable std::mutex pool_mu_;   // guards cmd_pool_ and command buffers allocated from it
};

// Global memory barrier helper: make prior writes in src stages visible to dst stages.
inline void cmd_memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                               VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------
class VkBuf {
public:
    VkBuf() = default;
    // Device-local storage buffer. On unified-memory devices (iGPU / lavapipe), or discrete ReBAR devices
    // when prefer_rebar is true, the memory is also host-visible+coherent and persistently mapped (zero staging).
    VkBuf(VkContext& ctx, VkDeviceSize bytes, bool force_host_visible = false, bool prefer_rebar = false)
        : ctx_(&ctx), size_(bytes) {
        if (bytes == 0) bytes = 4;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkDevice dev = ctx.device();
        vk_check(vkCreateBuffer(dev, &bci, nullptr, &buf_), "vkCreateBuffer");
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf_, &req);
        const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = UINT32_MAX;
        if (force_host_visible) {
            type = ctx.find_memory_type(req.memoryTypeBits, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (type == UINT32_MAX) {
                vkDestroyBuffer(dev, buf_, nullptr);
                buf_ = VK_NULL_HANDLE;
                throw std::runtime_error("no HOST_VISIBLE|HOST_COHERENT memory type for staging buffer");
            }
        } else if (ctx.info().unified_memory || (prefer_rebar && ctx.info().has_rebar())) {
            type = ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv);
        }
        if (type == UINT32_MAX) type = ctx.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) type = ctx.find_memory_type(req.memoryTypeBits, 0);
        if (type == UINT32_MAX) throw std::runtime_error("no memory type for buffer");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VkResult r = vkAllocateMemory(dev, &mai, nullptr, &mem_);
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(dev, buf_, nullptr);
            buf_ = VK_NULL_HANDLE;
            vk_check(r, "vkAllocateMemory");
        }
        vk_check(vkBindBufferMemory(dev, buf_, mem_, 0), "vkBindBufferMemory");
        if ((ctx.memory_flags(type) & hv) == hv) vk_check(vkMapMemory(dev, mem_, 0, VK_WHOLE_SIZE, 0, &mapped_), "vkMapMemory");
    }
    ~VkBuf() { reset(); }
    VkBuf(const VkBuf&) = delete;
    VkBuf& operator=(const VkBuf&) = delete;
    VkBuf(VkBuf&& o) noexcept { *this = std::move(o); }
    VkBuf& operator=(VkBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ctx_ = o.ctx_;
            buf_ = std::exchange(o.buf_, VK_NULL_HANDLE);
            mem_ = std::exchange(o.mem_, VK_NULL_HANDLE);
            mapped_ = std::exchange(o.mapped_, nullptr);
            size_ = std::exchange(o.size_, 0);
            imported_host_ = std::exchange(o.imported_host_, false);
        }
        return *this;
    }

    // Zero-copy import of an existing host-owned memory range (e.g. an mmap'd GGUF file on UMA iGPU)
    // via VK_EXT_external_memory_host. Both host_ptr and bytes must be aligned to
    // ctx.info().min_imported_host_ptr_align and bytes <= ctx.info().max_storage_buffer_range.
    // Caller must keep the backing host memory alive longer than the returned VkBuf.
    static VkBuf import_host_readonly(VkContext& ctx, const void* host_ptr, VkDeviceSize bytes) {
#ifdef VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME
        if (!ctx.has_ext_memory_host())
            throw std::runtime_error("VkBuf::import_host_readonly: VK_EXT_external_memory_host unavailable");
        const uint64_t align = ctx.info().min_imported_host_ptr_align;
        if (!host_ptr || bytes == 0 || align == 0)
            throw std::invalid_argument("VkBuf::import_host_readonly: null pointer or zero size");
        if ((reinterpret_cast<uintptr_t>(host_ptr) % align) != 0 || (bytes % align) != 0)
            throw std::invalid_argument("VkBuf::import_host_readonly: pointer/size not aligned to minImportedHostPointerAlignment");
        if (bytes > ctx.info().max_storage_buffer_range)
            throw std::invalid_argument("VkBuf::import_host_readonly: range exceeds maxStorageBufferRange");

        VkMemoryHostPointerPropertiesEXT hpp{};
        vk_check(ctx.get_memory_host_pointer_properties(host_ptr, hpp), "vkGetMemoryHostPointerPropertiesEXT");

        VkExternalMemoryBufferCreateInfo embci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.pNext = &embci;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkDevice dev = ctx.device();
        VkBuf out;
        out.ctx_ = &ctx;
        out.size_ = bytes;
        out.imported_host_ = true;
        vk_check(vkCreateBuffer(dev, &bci, nullptr, &out.buf_), "vkCreateBuffer(ext_host)");

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, out.buf_, &req);
        if (req.size > bytes) {
            out.reset();
            throw std::runtime_error("VkBuf::import_host_readonly: buffer memory requirement exceeds host slice");
        }
        const uint32_t valid_bits = req.memoryTypeBits & hpp.memoryTypeBits;
        uint32_t type = ctx.find_memory_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) type = ctx.find_memory_type(valid_bits, 0);
        if (type == UINT32_MAX) {
            out.reset();
            throw std::runtime_error("VkBuf::import_host_readonly: no compatible memory type");
        }

        VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        imp.pHostPointer = const_cast<void*>(host_ptr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.pNext = &imp;
        mai.allocationSize = bytes;
        mai.memoryTypeIndex = type;
        VkResult r = vkAllocateMemory(dev, &mai, nullptr, &out.mem_);
        if (r != VK_SUCCESS) {
            out.reset();
            vk_check(r, "vkAllocateMemory(import_host)");
        }
        r = vkBindBufferMemory(dev, out.buf_, out.mem_, 0);
        if (r != VK_SUCCESS) {
            out.reset();
            vk_check(r, "vkBindBufferMemory(import_host)");
        }
        return out;
#else
        (void)ctx; (void)host_ptr; (void)bytes;
        throw std::runtime_error("VkBuf::import_host_readonly: built without VK_EXT_external_memory_host");
#endif
    }

    void reset() {
        if (ctx_ && ctx_->device()) {
            if (!imported_host_ && mapped_) vkUnmapMemory(ctx_->device(), mem_);
            if (buf_) vkDestroyBuffer(ctx_->device(), buf_, nullptr);
            if (mem_) vkFreeMemory(ctx_->device(), mem_, nullptr);
        }
        buf_ = VK_NULL_HANDLE;
        mem_ = VK_NULL_HANDLE;
        mapped_ = nullptr;
        size_ = 0;
        imported_host_ = false;
    }

    VkBuffer handle() const { return buf_; }
    VkDeviceSize size() const { return size_; }
    bool host_mapped() const { return mapped_ != nullptr; }
    bool is_imported_host() const { return imported_host_; }
    void* mapped() const { return mapped_; }

    void upload(const void* src, VkDeviceSize bytes, VkDeviceSize offset = 0) {
        if (imported_host_) throw std::logic_error("VkBuf::upload called on read-only imported host buffer");
        if (offset + bytes > size_) throw std::out_of_range("VkBuf::upload out of range");
        // Vulkan requires VkBufferCopy::size (and dstOffset) to be a multiple of 4 when copying
        // to storage buffers (e.g. GGUF Q8_0 / Q6_K tensors with raw byte length == 2 mod 4).
        // Buffers allocated with pad4(raw) always have room for the 0..3 zero-padded tail bytes.
        const VkDeviceSize copy_bytes = (bytes + 3) & ~VkDeviceSize(3);
        const VkDeviceSize pad = copy_bytes - bytes;
        if (pad > 0 && (offset + copy_bytes > size_ || (offset & 3) != 0)) {
            throw std::invalid_argument("VkBuf::upload: unaligned size requires 4-byte aligned offset and padded buffer");
        }
        if (mapped_) {
            std::memcpy(static_cast<char*>(mapped_) + offset, src, bytes);
            if (pad > 0) std::memset(static_cast<char*>(mapped_) + offset + bytes, 0, pad);
            return;
        }
        VkBuf staging(*ctx_, copy_bytes, /*force_host_visible=*/true);
        std::memcpy(staging.mapped(), src, bytes);
        if (pad > 0) std::memset(static_cast<char*>(staging.mapped()) + bytes, 0, pad);
        ctx_->run_once([&](VkCommandBuffer cb) {
            VkBufferCopy c{0, offset, copy_bytes};
            vkCmdCopyBuffer(cb, staging.handle(), buf_, 1, &c);
            cmd_memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        });
    }
    void download(void* dst, VkDeviceSize bytes, VkDeviceSize offset = 0) {
        if (offset + bytes > size_) throw std::out_of_range("VkBuf::download out of range");
        if (mapped_) {
            std::memcpy(dst, static_cast<const char*>(mapped_) + offset, bytes);
            return;
        }
        VkBuf staging(*ctx_, bytes, /*force_host_visible=*/true);
        ctx_->run_once([&](VkCommandBuffer cb) {
            cmd_memory_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy c{offset, 0, bytes};
            vkCmdCopyBuffer(cb, buf_, staging.handle(), 1, &c);
            cmd_memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                               VK_ACCESS_HOST_READ_BIT);
        });
        std::memcpy(dst, staging.mapped(), bytes);
    }
    template <class T>
    void upload(const std::vector<T>& v) { upload(v.data(), v.size() * sizeof(T)); }
    template <class T>
    std::vector<T> download_vec(size_t n) {
        std::vector<T> v(n);
        download(v.data(), n * sizeof(T));
        return v;
    }

private:
    VkContext* ctx_ = nullptr;
    VkBuffer buf_ = VK_NULL_HANDLE;
    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkDeviceSize size_ = 0;
    bool imported_host_ = false;
};

// A (buffer, offset, range) storage-buffer binding.
struct BufView {
    const VkBuf* buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize range = VK_WHOLE_SIZE;
    BufView() = default;
    BufView(const VkBuf& b) : buf(&b) {}  // NOLINT(google-explicit-constructor)
    BufView(const VkBuf& b, VkDeviceSize off, VkDeviceSize rng = VK_WHOLE_SIZE) : buf(&b), offset(off), range(rng) {}
};

// ---------------------------------------------------------------------------
// Compute pipeline
// ---------------------------------------------------------------------------
class VkComputePipeline {
public:
    VkComputePipeline(VkContext& ctx, const char* name, const uint32_t* code, size_t words, uint32_t num_bindings,
                      uint32_t push_bytes, uint32_t required_subgroup_size = 0)
        : ctx_(&ctx), name_(name), num_bindings_(num_bindings), push_bytes_(push_bytes) {
        VkDevice dev = ctx.device();
        if (push_bytes > ctx.info().max_push_constant_bytes)
            throw std::runtime_error(std::string(name) + ": push constants exceed device limit");
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = words * sizeof(uint32_t);
        smci.pCode = code;
        vk_check(vkCreateShaderModule(dev, &smci, nullptr, &module_), (std::string("vkCreateShaderModule ") + name).c_str());
        std::vector<VkDescriptorSetLayoutBinding> b(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = num_bindings;
        dl.pBindings = b.data();
        vk_check(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &dsl_), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &dsl_;
        pl.pushConstantRangeCount = push_bytes ? 1 : 0;
        pl.pPushConstantRanges = push_bytes ? &pcr : nullptr;
        vk_check(vkCreatePipelineLayout(dev, &pl, nullptr, &layout_), "vkCreatePipelineLayout");
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = module_;
        cp.stage.pName = "main";
#if defined(VK_API_VERSION_1_3) && defined(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        if (required_subgroup_size > 0 && ctx.has_subgroup_size_control() &&
            ctx.info().required_subgroup_size_compute &&
            required_subgroup_size >= ctx.info().min_subgroup_size &&
            required_subgroup_size <= ctx.info().max_subgroup_size) {
            req_sg.requiredSubgroupSize = required_subgroup_size;
            cp.stage.pNext = &req_sg;
            if (ctx.info().compute_full_subgroups) {
                cp.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
        }
#else
        (void)required_subgroup_size;
#endif
        cp.layout = layout_;
        vk_check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe_),
                 (std::string("vkCreateComputePipelines ") + name).c_str());
    }
    ~VkComputePipeline() {
        VkDevice dev = ctx_->device();
        if (pipe_) vkDestroyPipeline(dev, pipe_, nullptr);
        if (layout_) vkDestroyPipelineLayout(dev, layout_, nullptr);
        if (dsl_) vkDestroyDescriptorSetLayout(dev, dsl_, nullptr);
        if (module_) vkDestroyShaderModule(dev, module_, nullptr);
    }
    VkComputePipeline(const VkComputePipeline&) = delete;
    VkComputePipeline& operator=(const VkComputePipeline&) = delete;

    VkPipeline handle() const { return pipe_; }
    VkPipelineLayout layout() const { return layout_; }
    VkDescriptorSetLayout set_layout() const { return dsl_; }
    uint32_t num_bindings() const { return num_bindings_; }
    uint32_t push_bytes() const { return push_bytes_; }
    const std::string& name() const { return name_; }

private:
    VkContext* ctx_;
    std::string name_;
    uint32_t num_bindings_;
    uint32_t push_bytes_;
    VkShaderModule module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_ = VK_NULL_HANDLE;
};

// ---------------------------------------------------------------------------
// Batch: a re-submittable command buffer of compute dispatches
// ---------------------------------------------------------------------------
class VkBatch {
public:
    explicit VkBatch(VkContext& ctx, uint32_t max_dispatches = 1024) : ctx_(&ctx), max_sets_(max_dispatches) {
        VkDevice dev = ctx.device();
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_dispatches * 4};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = max_dispatches;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        vk_check(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool_), "vkCreateDescriptorPool");
        // Private command pool: recording into it never contends with other batches or threads.
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = ctx.queue_family();
        vk_check(vkCreateCommandPool(dev, &pci, nullptr, &cmd_pool_), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = cmd_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vk_check(vkAllocateCommandBuffers(dev, &ai, &cb_), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk_check(vkCreateFence(dev, &fci, nullptr, &fence_), "vkCreateFence");
        timestamps_ = ctx.info().timestamp_valid_bits > 0 && ctx.info().timestamp_period_ns > 0.0f;
        if (timestamps_) {
            VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            q.queryType = VK_QUERY_TYPE_TIMESTAMP;
            q.queryCount = 2;
            if (vkCreateQueryPool(dev, &q, nullptr, &qpool_) != VK_SUCCESS) timestamps_ = false;
        }
    }
    ~VkBatch() {
        VkDevice dev = ctx_->device();
        if (in_flight_ && fence_) {
            (void)vkWaitForFences(dev, 1, &fence_, VK_TRUE, UINT64_MAX);
            in_flight_ = false;
        }
        if (qpool_) vkDestroyQueryPool(dev, qpool_, nullptr);
        if (fence_) vkDestroyFence(dev, fence_, nullptr);
        if (cb_) vkFreeCommandBuffers(dev, cmd_pool_, 1, &cb_);
        if (cmd_pool_) vkDestroyCommandPool(dev, cmd_pool_, nullptr);
        if (pool_) vkDestroyDescriptorPool(dev, pool_, nullptr);
    }
    VkBatch(const VkBatch&) = delete;
    VkBatch& operator=(const VkBatch&) = delete;

    void begin() {
        if (in_flight_) throw std::logic_error("VkBatch::begin while previous async submission is still in flight");
        vk_check(vkResetDescriptorPool(ctx_->device(), pool_, 0), "vkResetDescriptorPool");
        vk_check(vkResetCommandBuffer(cb_, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk_check(vkBeginCommandBuffer(cb_, &bi), "vkBeginCommandBuffer");
        dispatches_ = 0;
        if (timestamps_) {
            vkCmdResetQueryPool(cb_, qpool_, 0, 2);
            vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool_, 0);
        }
        // Make host writes / earlier transfers and submissions visible to this batch.
        cmd_memory_barrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        recording_ = true;
    }

    // Records one dispatch. `push` must point to pipeline.push_bytes() bytes.
    void dispatch(const VkComputePipeline& p, std::initializer_list<BufView> bindings, const void* push, uint32_t gx,
                  uint32_t gy = 1, uint32_t gz = 1) {
        if (!recording_) throw std::logic_error("VkBatch::dispatch outside begin()/end()");
        if (bindings.size() != p.num_bindings())
            throw std::invalid_argument(p.name() + ": expected " + std::to_string(p.num_bindings()) + " bindings");
        if (dispatches_ >= max_sets_) throw std::length_error("VkBatch: too many dispatches; raise max_dispatches");
        const DeviceInfo& di = ctx_->info();
        if (gx > di.max_wg_count[0] || gy > di.max_wg_count[1] || gz > di.max_wg_count[2])
            throw std::invalid_argument(p.name() + ": workgroup count exceeds device limit");
        VkDescriptorSetLayout dsl = p.set_layout();
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        vk_check(vkAllocateDescriptorSets(ctx_->device(), &ai, &set), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo infos[8];
        VkWriteDescriptorSet writes[8];
        uint32_t i = 0;
        for (const BufView& bv : bindings) {
            if (bv.offset % di.min_storage_offset_align != 0)
                throw std::invalid_argument(p.name() + ": binding offset not aligned to minStorageBufferOffsetAlignment");
            infos[i] = VkDescriptorBufferInfo{bv.buf->handle(), bv.offset, bv.range};
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
            ++i;
        }
        vkUpdateDescriptorSets(ctx_->device(), i, writes, 0, nullptr);
        vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
        vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout(), 0, 1, &set, 0, nullptr);
        if (p.push_bytes()) vkCmdPushConstants(cb_, p.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_bytes(), push);
        vkCmdDispatch(cb_, gx, gy, gz);
        ++dispatches_;
    }

    // Compute->compute RAW/WAR/WAW barrier between dependent dispatches.
    void barrier() {
        cmd_memory_barrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    // Device-side buffer copy inside the batch, ordered against surrounding dispatches.
    void copy(const VkBuf& src, const VkBuf& dst, VkDeviceSize bytes, VkDeviceSize src_off = 0, VkDeviceSize dst_off = 0) {
        if (!recording_) throw std::logic_error("VkBatch::copy outside begin()/end()");
        // Prior dispatches AND prior copies in this batch (back-to-back copy() calls) -> this copy.
        cmd_memory_barrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy c{src_off, dst_off, bytes};
        vkCmdCopyBuffer(cb_, src.handle(), dst.handle(), 1, &c);
        // This copy -> later dispatches and later copies.
        cmd_memory_barrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                               VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    void end() {
        // Shader and copy() writes -> host reads after the fence (a fence alone does not make device writes
        // visible to the host) and transfers of later submissions.
        cmd_memory_barrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (timestamps_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool_, 1);
        vk_check(vkEndCommandBuffer(cb_), "vkEndCommandBuffer");
        recording_ = false;
    }

    // Non-blocking submit (pair with wait() for concurrent multi-GPU execution without thread-spawn overhead).
    void submit_async() {
        if (recording_) throw std::logic_error("VkBatch::submit_async before end()");
        if (in_flight_) throw std::logic_error("VkBatch::submit_async while previous submission is still in flight");
        VkDevice dev = ctx_->device();
        vk_check(vkResetFences(dev, 1, &fence_), "vkResetFences");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_;
        submit_t0_ = std::chrono::steady_clock::now();
        vk_check(ctx_->submit(si, fence_), "vkQueueSubmit");
        in_flight_ = true;
    }

    // Waits for the fence armed by submit_async() and updates GPU timestamps. Returns host wall-clock ms.
    double wait() {
        if (!in_flight_) return 0.0;
        VkDevice dev = ctx_->device();
        VkResult r = vkWaitForFences(dev, 1, &fence_, VK_TRUE, UINT64_MAX);
        in_flight_ = false;
        vk_check(r, "vkWaitForFences");
        auto t1 = std::chrono::steady_clock::now();
        last_gpu_ms_ = -1.0;
        if (timestamps_) {
            uint64_t ts[2] = {0, 0};
            if (vkGetQueryPoolResults(dev, qpool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const uint32_t bits = ctx_->info().timestamp_valid_bits;
                const uint64_t mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
                last_gpu_ms_ = static_cast<double>((ts[1] - ts[0]) & mask) * ctx_->info().timestamp_period_ns * 1e-6;
            }
        }
        return std::chrono::duration<double, std::milli>(t1 - submit_t0_).count();
    }

    bool in_flight() const { return in_flight_; }

    // Submits the recorded command buffer and blocks. Returns host wall-clock milliseconds.
    // The batch can be re-submitted any number of times without re-recording.
    double submit_wait() {
        submit_async();
        return wait();
    }

    double last_gpu_ms() const { return last_gpu_ms_; }
    bool has_timestamps() const { return timestamps_; }
    uint32_t dispatches() const { return dispatches_; }

private:
    VkContext* ctx_;
    uint32_t max_sets_;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    bool timestamps_ = false;
    bool recording_ = false;
    bool in_flight_ = false;
    uint32_t dispatches_ = 0;
    double last_gpu_ms_ = -1.0;
    std::chrono::steady_clock::time_point submit_t0_{};
};

// Splits a 1D workgroup count into (x, y) respecting maxComputeWorkGroupCount[0].
// Shaders reconstruct the linear id as wg.x + wg.y * numWorkgroups.x.
inline std::pair<uint32_t, uint32_t> grid_2d(uint64_t groups, uint32_t max_x) {
    if (groups == 0) return {0, 1};
    if (groups <= max_x) return {static_cast<uint32_t>(groups), 1};
    uint64_t y = (groups + max_x - 1) / max_x;
    uint64_t x = (groups + y - 1) / y;
    return {static_cast<uint32_t>(x), static_cast<uint32_t>(y)};
}

}  // namespace warpgrid::vulkan
