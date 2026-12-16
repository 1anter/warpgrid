#pragma once

#if !defined(_WIN32) && defined(WARPGRID_DLOPEN_VULKAN)

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <dlfcn.h>
#include <vulkan/vulkan.h>
#include <cstring>
#include <stdexcept>
#include <string>

namespace warpgrid::vulkan::posix_vk {

#define WG_POSIX_VK_SYM_LIST(X) \
    X(vkAllocateCommandBuffers) \
    X(vkAllocateDescriptorSets) \
    X(vkAllocateMemory) \
    X(vkBeginCommandBuffer) \
    X(vkBindBufferMemory) \
    X(vkCmdBindDescriptorSets) \
    X(vkCmdBindPipeline) \
    X(vkCmdCopyBuffer) \
    X(vkCmdDispatch) \
    X(vkCmdPipelineBarrier) \
    X(vkCmdPushConstants) \
    X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) \
    X(vkCreateBuffer) \
    X(vkCreateCommandPool) \
    X(vkCreateComputePipelines) \
    X(vkCreateDescriptorPool) \
    X(vkCreateDescriptorSetLayout) \
    X(vkCreateDevice) \
    X(vkCreateFence) \
    X(vkCreateInstance) \
    X(vkCreatePipelineLayout) \
    X(vkCreateQueryPool) \
    X(vkCreateShaderModule) \
    X(vkDestroyBuffer) \
    X(vkDestroyCommandPool) \
    X(vkDestroyDescriptorPool) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkDestroyDevice) \
    X(vkDestroyFence) \
    X(vkDestroyInstance) \
    X(vkDestroyPipeline) \
    X(vkDestroyPipelineLayout) \
    X(vkDestroyQueryPool) \
    X(vkDestroyShaderModule) \
    X(vkDeviceWaitIdle) \
    X(vkEndCommandBuffer) \
    X(vkEnumerateDeviceExtensionProperties) \
    X(vkEnumerateInstanceExtensionProperties) \
    X(vkEnumerateInstanceLayerProperties) \
    X(vkEnumerateInstanceVersion) \
    X(vkEnumeratePhysicalDevices) \
    X(vkFreeCommandBuffers) \
    X(vkFreeMemory) \
    X(vkGetBufferMemoryRequirements) \
    X(vkGetDeviceProcAddr) \
    X(vkGetDeviceQueue) \
    X(vkGetInstanceProcAddr) \
    X(vkGetPhysicalDeviceFeatures2) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceMemoryProperties2) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetQueryPoolResults) \
    X(vkMapMemory) \
    X(vkQueueSubmit) \
    X(vkQueueWaitIdle) \
    X(vkResetCommandBuffer) \
    X(vkResetDescriptorPool) \
    X(vkResetFences) \
    X(vkUnmapMemory) \
    X(vkUpdateDescriptorSets) \
    X(vkWaitForFences)

inline void* open_vulkan_library() {
#if defined(__ANDROID__)
    static constexpr const char* kCandidates[] = {"libvulkan.so"};
#elif defined(__APPLE__)
    static constexpr const char* kCandidates[] = {
        "libvulkan.1.dylib",
        "libvulkan.dylib",
        "libMoltenVK.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/usr/local/lib/libMoltenVK.dylib"
    };
#else
    static constexpr const char* kCandidates[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    for (const char* path : kCandidates) {
        void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return nullptr;
}

struct Table {
#define WG_P_DECL(fn) PFN_##fn p_##fn = nullptr;
    WG_POSIX_VK_SYM_LIST(WG_P_DECL)
#undef WG_P_DECL
    void* lib = nullptr;

    Table() {
        lib = open_vulkan_library();
        if (!lib) {
            throw std::runtime_error("WarpGrid Vulkan: failed to dlopen Vulkan loader (libvulkan/MoltenVK)");
        }
#define WG_P_LOAD(fn) p_##fn = reinterpret_cast<PFN_##fn>(dlsym(lib, #fn));
        WG_POSIX_VK_SYM_LIST(WG_P_LOAD)
#undef WG_P_LOAD
        if (p_vkGetInstanceProcAddr) {
#define WG_P_FALLBACK(fn) \
            if (!p_##fn) p_##fn = reinterpret_cast<PFN_##fn>(p_vkGetInstanceProcAddr(VK_NULL_HANDLE, #fn));
            WG_POSIX_VK_SYM_LIST(WG_P_FALLBACK)
#undef WG_P_FALLBACK
        }
#define WG_P_CHECK(fn) \
        if (std::strcmp(#fn, "vkEnumerateInstanceVersion") != 0 && !p_##fn) { \
            std::string sym = #fn; \
            dlclose(lib); \
            lib = nullptr; \
            throw std::runtime_error("WarpGrid Vulkan: Vulkan loader missing required symbol " + sym); \
        }
        WG_POSIX_VK_SYM_LIST(WG_P_CHECK)
#undef WG_P_CHECK
    }
};

inline Table& table() {
    static Table t;
    return t;
}

inline bool loader_available() {
    try {
        (void)table();
        return true;
    } catch (...) {
        return false;
    }
}

}

#define vkAllocateCommandBuffers warpgrid::vulkan::posix_vk::table().p_vkAllocateCommandBuffers
#define vkAllocateDescriptorSets warpgrid::vulkan::posix_vk::table().p_vkAllocateDescriptorSets
#define vkAllocateMemory warpgrid::vulkan::posix_vk::table().p_vkAllocateMemory
#define vkBeginCommandBuffer warpgrid::vulkan::posix_vk::table().p_vkBeginCommandBuffer
#define vkBindBufferMemory warpgrid::vulkan::posix_vk::table().p_vkBindBufferMemory
#define vkCmdBindDescriptorSets warpgrid::vulkan::posix_vk::table().p_vkCmdBindDescriptorSets
#define vkCmdBindPipeline warpgrid::vulkan::posix_vk::table().p_vkCmdBindPipeline
#define vkCmdCopyBuffer warpgrid::vulkan::posix_vk::table().p_vkCmdCopyBuffer
#define vkCmdDispatch warpgrid::vulkan::posix_vk::table().p_vkCmdDispatch
#define vkCmdPipelineBarrier warpgrid::vulkan::posix_vk::table().p_vkCmdPipelineBarrier
#define vkCmdPushConstants warpgrid::vulkan::posix_vk::table().p_vkCmdPushConstants
#define vkCmdResetQueryPool warpgrid::vulkan::posix_vk::table().p_vkCmdResetQueryPool
#define vkCmdWriteTimestamp warpgrid::vulkan::posix_vk::table().p_vkCmdWriteTimestamp
#define vkCreateBuffer warpgrid::vulkan::posix_vk::table().p_vkCreateBuffer
#define vkCreateCommandPool warpgrid::vulkan::posix_vk::table().p_vkCreateCommandPool
#define vkCreateComputePipelines warpgrid::vulkan::posix_vk::table().p_vkCreateComputePipelines
#define vkCreateDescriptorPool warpgrid::vulkan::posix_vk::table().p_vkCreateDescriptorPool
#define vkCreateDescriptorSetLayout warpgrid::vulkan::posix_vk::table().p_vkCreateDescriptorSetLayout
#define vkCreateDevice warpgrid::vulkan::posix_vk::table().p_vkCreateDevice
#define vkCreateFence warpgrid::vulkan::posix_vk::table().p_vkCreateFence
#define vkCreateInstance warpgrid::vulkan::posix_vk::table().p_vkCreateInstance
#define vkCreatePipelineLayout warpgrid::vulkan::posix_vk::table().p_vkCreatePipelineLayout
#define vkCreateQueryPool warpgrid::vulkan::posix_vk::table().p_vkCreateQueryPool
#define vkCreateShaderModule warpgrid::vulkan::posix_vk::table().p_vkCreateShaderModule
#define vkDestroyBuffer warpgrid::vulkan::posix_vk::table().p_vkDestroyBuffer
#define vkDestroyCommandPool warpgrid::vulkan::posix_vk::table().p_vkDestroyCommandPool
#define vkDestroyDescriptorPool warpgrid::vulkan::posix_vk::table().p_vkDestroyDescriptorPool
#define vkDestroyDescriptorSetLayout warpgrid::vulkan::posix_vk::table().p_vkDestroyDescriptorSetLayout
#define vkDestroyDevice warpgrid::vulkan::posix_vk::table().p_vkDestroyDevice
#define vkDestroyFence warpgrid::vulkan::posix_vk::table().p_vkDestroyFence
#define vkDestroyInstance warpgrid::vulkan::posix_vk::table().p_vkDestroyInstance
#define vkDestroyPipeline warpgrid::vulkan::posix_vk::table().p_vkDestroyPipeline
#define vkDestroyPipelineLayout warpgrid::vulkan::posix_vk::table().p_vkDestroyPipelineLayout
#define vkDestroyQueryPool warpgrid::vulkan::posix_vk::table().p_vkDestroyQueryPool
#define vkDestroyShaderModule warpgrid::vulkan::posix_vk::table().p_vkDestroyShaderModule
#define vkDeviceWaitIdle warpgrid::vulkan::posix_vk::table().p_vkDeviceWaitIdle
#define vkEndCommandBuffer warpgrid::vulkan::posix_vk::table().p_vkEndCommandBuffer
#define vkEnumerateDeviceExtensionProperties warpgrid::vulkan::posix_vk::table().p_vkEnumerateDeviceExtensionProperties
#define vkEnumerateInstanceExtensionProperties warpgrid::vulkan::posix_vk::table().p_vkEnumerateInstanceExtensionProperties
#define vkEnumerateInstanceLayerProperties warpgrid::vulkan::posix_vk::table().p_vkEnumerateInstanceLayerProperties
#define vkEnumerateInstanceVersion warpgrid::vulkan::posix_vk::table().p_vkEnumerateInstanceVersion
#define vkEnumeratePhysicalDevices warpgrid::vulkan::posix_vk::table().p_vkEnumeratePhysicalDevices
#define vkFreeCommandBuffers warpgrid::vulkan::posix_vk::table().p_vkFreeCommandBuffers
#define vkFreeMemory warpgrid::vulkan::posix_vk::table().p_vkFreeMemory
#define vkGetBufferMemoryRequirements warpgrid::vulkan::posix_vk::table().p_vkGetBufferMemoryRequirements
#define vkGetDeviceProcAddr warpgrid::vulkan::posix_vk::table().p_vkGetDeviceProcAddr
#define vkGetDeviceQueue warpgrid::vulkan::posix_vk::table().p_vkGetDeviceQueue
#define vkGetInstanceProcAddr warpgrid::vulkan::posix_vk::table().p_vkGetInstanceProcAddr
#define vkGetPhysicalDeviceFeatures2 warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceFeatures2
#define vkGetPhysicalDeviceMemoryProperties warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceMemoryProperties
#define vkGetPhysicalDeviceMemoryProperties2 warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceMemoryProperties2
#define vkGetPhysicalDeviceProperties warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceProperties
#define vkGetPhysicalDeviceProperties2 warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceProperties2
#define vkGetPhysicalDeviceQueueFamilyProperties warpgrid::vulkan::posix_vk::table().p_vkGetPhysicalDeviceQueueFamilyProperties
#define vkGetQueryPoolResults warpgrid::vulkan::posix_vk::table().p_vkGetQueryPoolResults
#define vkMapMemory warpgrid::vulkan::posix_vk::table().p_vkMapMemory
#define vkQueueSubmit warpgrid::vulkan::posix_vk::table().p_vkQueueSubmit
#define vkQueueWaitIdle warpgrid::vulkan::posix_vk::table().p_vkQueueWaitIdle
#define vkResetCommandBuffer warpgrid::vulkan::posix_vk::table().p_vkResetCommandBuffer
#define vkResetDescriptorPool warpgrid::vulkan::posix_vk::table().p_vkResetDescriptorPool
#define vkResetFences warpgrid::vulkan::posix_vk::table().p_vkResetFences
#define vkUnmapMemory warpgrid::vulkan::posix_vk::table().p_vkUnmapMemory
#define vkUpdateDescriptorSets warpgrid::vulkan::posix_vk::table().p_vkUpdateDescriptorSets
#define vkWaitForFences warpgrid::vulkan::posix_vk::table().p_vkWaitForFences

#endif
