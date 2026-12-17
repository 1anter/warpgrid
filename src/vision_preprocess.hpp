#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#endif
#ifndef STB_IMAGE_STATIC
#define STB_IMAGE_STATIC
#endif
#ifndef STBI_NO_STDIO
#define STBI_NO_STDIO
#endif
#ifdef __CUDACC__
#ifndef STBI_NO_SIMD
#define STBI_NO_SIMD
#endif
#endif
#include "../third_party/stb_image.h"

namespace ink {

struct PreprocessedImage {
    int grid_h = 0;
    int grid_w = 0;
    int vit_grid_h = 0;
    int vit_grid_w = 0;
    int total_tokens = 0;
    uint64_t content_hash = 0;
    std::vector<float> patches_f32;

    int num_tokens() const { return total_tokens > 0 ? total_tokens : (grid_h * grid_w); }
    int num_native_patches() const {
        return (vit_grid_h > 0 && vit_grid_w > 0) ? (vit_grid_h * vit_grid_w) : (grid_h * grid_w * 4);
    }
};

struct DeepSeekVisionPreprocessSpec {
    int patch_size = 14;
    int downsample_ratio = 3;
    int max_image_tokens = 1024;
    int min_pixels = 295936;
    int max_wh_ratio = 0;
};

inline bool base64_decode(const std::string& b64, std::vector<uint8_t>& out, size_t max_bytes = 32u * 1024u * 1024u) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve(std::min(max_bytes, (b64.size() * 3) / 4 + 4));
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : b64) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int8_t d = kDec[c];
        if (d == -2) break;
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            if (out.size() >= max_bytes) return false;
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

inline bool parse_data_url(const std::string& url, std::vector<uint8_t>& out_bytes) {
    const std::string prefix = "data:image/";
    if (url.size() <= prefix.size() || url.compare(0, prefix.size(), prefix) != 0) return false;
    auto comma = url.find(',');
    if (comma == std::string::npos) return false;
    std::string meta = url.substr(prefix.size(), comma - prefix.size());
    if (meta.find(";base64") == std::string::npos) return false;
    return base64_decode(url.substr(comma + 1), out_bytes);
}

inline uint64_t hash_image_content(int gh, int gw, const std::vector<uint8_t>& encoded) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix_u64(static_cast<uint64_t>(gh));
    mix_u64(static_cast<uint64_t>(gw));
    mix_u64(static_cast<uint64_t>(encoded.size()));
    for (uint8_t b : encoded) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return (h == 0) ? 1ULL : h;
}

inline bool vision_dims_valid(int w, int h) {
    return w > 0 && h > 0 && w <= 16384 && h <= 16384 &&
           static_cast<int64_t>(w) * static_cast<int64_t>(h) <= 64LL * 1024LL * 1024LL;
}

inline uint32_t webp_read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline bool is_webp_bytes(const uint8_t* data, size_t size) {
    return data != nullptr && size >= 12u &&
           std::memcmp(data, "RIFF", 4) == 0 &&
           std::memcmp(data + 8, "WEBP", 4) == 0;
}

inline bool webp_parse_header(const uint8_t* data, size_t size, int& out_w, int& out_h) {
    out_w = 0;
    out_h = 0;
    if (!is_webp_bytes(data, size) || size < 20u || size > 32u * 1024u * 1024u) return false;
    uint32_t riff_size = webp_read_le32(data + 4);
    if (riff_size < 12u || static_cast<uint64_t>(riff_size) + 8u > size) return false;
    uint32_t chunk_size = webp_read_le32(data + 16);
    if (20u + static_cast<uint64_t>(chunk_size) > size) return false;
    int w = 0, h = 0;
    if (std::memcmp(data + 12, "VP8 ", 4) == 0) {
        if (chunk_size < 10u || size < 30u) return false;
        if ((data[20] & 1u) != 0u) return false;
        if (data[23] != 0x9du || data[24] != 0x01u || data[25] != 0x2au) return false;
        w = static_cast<int>((static_cast<uint32_t>(data[26]) | (static_cast<uint32_t>(data[27]) << 8)) & 0x3fffu);
        h = static_cast<int>((static_cast<uint32_t>(data[28]) | (static_cast<uint32_t>(data[29]) << 8)) & 0x3fffu);
    } else if (std::memcmp(data + 12, "VP8L", 4) == 0) {
        if (chunk_size < 5u || size < 25u) return false;
        if (data[20] != 0x2fu) return false;
        uint32_t bits = webp_read_le32(data + 21);
        if (((bits >> 29) & 7u) != 0u) return false;
        w = static_cast<int>(bits & 0x3fffu) + 1;
        h = static_cast<int>((bits >> 14) & 0x3fffu) + 1;
    } else if (std::memcmp(data + 12, "VP8X", 4) == 0) {
        if (chunk_size < 10u || size < 30u) return false;
        w = 1 + static_cast<int>(static_cast<uint32_t>(data[24]) |
                                 (static_cast<uint32_t>(data[25]) << 8) |
                                 (static_cast<uint32_t>(data[26]) << 16));
        h = 1 + static_cast<int>(static_cast<uint32_t>(data[27]) |
                                 (static_cast<uint32_t>(data[28]) << 8) |
                                 (static_cast<uint32_t>(data[29]) << 16));
    } else {
        return false;
    }
    if (!vision_dims_valid(w, h)) return false;
    out_w = w;
    out_h = h;
    return true;
}

struct WebPLibApi {
    using FnGetInfo = int (*)(const uint8_t*, size_t, int*, int*);
    using FnDecodeRGBInto = uint8_t* (*)(const uint8_t*, size_t, uint8_t*, size_t, int);
    FnGetInfo get_info = nullptr;
    FnDecodeRGBInto decode_rgb_into = nullptr;

    WebPLibApi() {
#ifdef _WIN32
        static const char* kNames[] = {"libwebp-7.dll", "libwebp.dll", "webp.dll"};
        for (const char* name : kNames) {
            HMODULE h = LoadLibraryA(name);
            if (!h) continue;
            auto gi = reinterpret_cast<FnGetInfo>(GetProcAddress(h, "WebPGetInfo"));
            auto dr = reinterpret_cast<FnDecodeRGBInto>(GetProcAddress(h, "WebPDecodeRGBInto"));
            if (gi && dr) {
                get_info = gi;
                decode_rgb_into = dr;
                break;
            }
            FreeLibrary(h);
        }
#else
#ifdef __APPLE__
        static const char* kNames[] = {
            "/opt/homebrew/lib/libwebp.7.dylib",
            "/opt/homebrew/lib/libwebp.dylib",
            "/usr/local/lib/libwebp.7.dylib",
            "/usr/local/lib/libwebp.dylib",
            "libwebp.7.dylib",
            "libwebp.dylib"
        };
#else
        static const char* kNames[] = {
            "libwebp.so.7",
            "libwebp.so.6",
            "libwebp.so",
            "libwebpdecoder.so.3",
            "libwebpdecoder.so"
        };
#endif
        for (const char* name : kNames) {
            void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            auto gi = reinterpret_cast<FnGetInfo>(dlsym(h, "WebPGetInfo"));
            auto dr = reinterpret_cast<FnDecodeRGBInto>(dlsym(h, "WebPDecodeRGBInto"));
            if (gi && dr) {
                get_info = gi;
                decode_rgb_into = dr;
                break;
            }
            dlclose(h);
        }
#endif
    }
};

inline const WebPLibApi& webp_lib_api() {
    static const WebPLibApi api;
    return api;
}

inline bool decode_webp_via_libwebp(
    const uint8_t* data,
    size_t size,
    std::vector<uint8_t>& rgb,
    int& out_w,
    int& out_h)
{
    int hdr_w = 0, hdr_h = 0;
    if (!webp_parse_header(data, size, hdr_w, hdr_h)) return false;
    const auto& api = webp_lib_api();
    if (!api.get_info || !api.decode_rgb_into) return false;
    int w = 0, h = 0;
    if (!api.get_info(data, size, &w, &h) || !vision_dims_valid(w, h)) return false;
    const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    rgb.resize(total);
    if (!api.decode_rgb_into(data, size, rgb.data(), total, w * 3)) {
        rgb.clear();
        return false;
    }
    out_w = w;
    out_h = h;
    return true;
}

#ifdef __APPLE__
struct AppleImageIOApi {
#if defined(__LP64__) && __LP64__
    using CGFloatType = double;
#else
    using CGFloatType = float;
#endif
    struct CGRectType {
        CGFloatType x;
        CGFloatType y;
        CGFloatType w;
        CGFloatType h;
    };
    using FnCFDataCreate = const void* (*)(const void*, const uint8_t*, long);
    using FnCFRelease = void (*)(const void*);
    using FnCGImageSourceCreateWithData = const void* (*)(const void*, const void*);
    using FnCGImageSourceCreateImageAtIndex = void* (*)(const void*, size_t, const void*);
    using FnCGImageSourceGetStatusAtIndex = int32_t (*)(const void*, size_t);
    using FnCGImageGetWidth = size_t (*)(void*);
    using FnCGImageGetHeight = size_t (*)(void*);
    using FnCGColorSpaceCreateDeviceRGB = void* (*)();
    using FnCGBitmapContextCreate = void* (*)(void*, size_t, size_t, size_t, size_t, void*, uint32_t);
    using FnCGContextDrawImage = void (*)(void*, CGRectType, void*);
    using FnCGContextRelease = void (*)(void*);
    using FnCGColorSpaceRelease = void (*)(void*);
    using FnCGImageRelease = void (*)(void*);

    FnCFDataCreate cf_data_create = nullptr;
    FnCFRelease cf_release = nullptr;
    FnCGImageSourceCreateWithData img_src_create = nullptr;
    FnCGImageSourceCreateImageAtIndex img_src_create_img = nullptr;
    FnCGImageSourceGetStatusAtIndex img_src_status = nullptr;
    FnCGImageGetWidth img_get_width = nullptr;
    FnCGImageGetHeight img_get_height = nullptr;
    FnCGColorSpaceCreateDeviceRGB cs_create_rgb = nullptr;
    FnCGBitmapContextCreate bmp_ctx_create = nullptr;
    FnCGContextDrawImage ctx_draw_image = nullptr;
    FnCGContextRelease ctx_release = nullptr;
    FnCGColorSpaceRelease cs_release = nullptr;
    FnCGImageRelease img_release = nullptr;

    AppleImageIOApi() {
        void* cf = dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", RTLD_LAZY | RTLD_LOCAL);
        void* cg = dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY | RTLD_LOCAL);
        void* io = dlopen("/System/Library/Frameworks/ImageIO.framework/ImageIO", RTLD_LAZY | RTLD_LOCAL);
        if (!cf || !cg || !io) return;
        cf_data_create = reinterpret_cast<FnCFDataCreate>(dlsym(cf, "CFDataCreate"));
        cf_release = reinterpret_cast<FnCFRelease>(dlsym(cf, "CFRelease"));
        img_src_create = reinterpret_cast<FnCGImageSourceCreateWithData>(dlsym(io, "CGImageSourceCreateWithData"));
        img_src_create_img = reinterpret_cast<FnCGImageSourceCreateImageAtIndex>(dlsym(io, "CGImageSourceCreateImageAtIndex"));
        img_src_status = reinterpret_cast<FnCGImageSourceGetStatusAtIndex>(dlsym(io, "CGImageSourceGetStatusAtIndex"));
        img_get_width = reinterpret_cast<FnCGImageGetWidth>(dlsym(cg, "CGImageGetWidth"));
        img_get_height = reinterpret_cast<FnCGImageGetHeight>(dlsym(cg, "CGImageGetHeight"));
        cs_create_rgb = reinterpret_cast<FnCGColorSpaceCreateDeviceRGB>(dlsym(cg, "CGColorSpaceCreateDeviceRGB"));
        bmp_ctx_create = reinterpret_cast<FnCGBitmapContextCreate>(dlsym(cg, "CGBitmapContextCreate"));
        ctx_draw_image = reinterpret_cast<FnCGContextDrawImage>(dlsym(cg, "CGContextDrawImage"));
        ctx_release = reinterpret_cast<FnCGContextRelease>(dlsym(cg, "CGContextRelease"));
        cs_release = reinterpret_cast<FnCGColorSpaceRelease>(dlsym(cg, "CGColorSpaceRelease"));
        img_release = reinterpret_cast<FnCGImageRelease>(dlsym(cg, "CGImageRelease"));
    }

    bool ready() const {
        return cf_data_create && cf_release && img_src_create && img_src_create_img &&
               img_get_width && img_get_height && cs_create_rgb && bmp_ctx_create &&
               ctx_draw_image && ctx_release && cs_release && img_release;
    }
};

inline const AppleImageIOApi& apple_imageio_api() {
    static const AppleImageIOApi api;
    return api;
}

inline bool decode_webp_via_imageio(
    const uint8_t* data,
    size_t size,
    std::vector<uint8_t>& rgb,
    int& out_w,
    int& out_h)
{
    int hdr_w = 0, hdr_h = 0;
    if (!webp_parse_header(data, size, hdr_w, hdr_h)) return false;
    const auto& api = apple_imageio_api();
    if (!api.ready()) return false;
    const void* cf_data = api.cf_data_create(nullptr, data, static_cast<long>(size));
    if (!cf_data) return false;
    const void* src = api.img_src_create(cf_data, nullptr);
    api.cf_release(cf_data);
    if (!src) return false;
    void* img = api.img_src_create_img(src, 0, nullptr);
    const int32_t status = api.img_src_status ? api.img_src_status(src, 0) : 0;
    api.cf_release(src);
    if (!img || status != 0) {
        if (img) api.img_release(img);
        return false;
    }
    const size_t uw = api.img_get_width(img);
    const size_t uh = api.img_get_height(img);
    if (uw > 16384u || uh > 16384u || !vision_dims_valid(static_cast<int>(uw), static_cast<int>(uh))) {
        api.img_release(img);
        return false;
    }
    const int w = static_cast<int>(uw);
    const int h = static_cast<int>(uh);
    void* cs = api.cs_create_rgb();
    if (!cs) {
        api.img_release(img);
        return false;
    }
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0);
    void* ctx = api.bmp_ctx_create(rgba.data(), uw, uh, 8u, uw * 4u, cs, 1u);
    api.cs_release(cs);
    if (!ctx) {
        api.img_release(img);
        return false;
    }
    AppleImageIOApi::CGRectType rect{
        static_cast<AppleImageIOApi::CGFloatType>(0),
        static_cast<AppleImageIOApi::CGFloatType>(0),
        static_cast<AppleImageIOApi::CGFloatType>(uw),
        static_cast<AppleImageIOApi::CGFloatType>(uh)
    };
    api.ctx_draw_image(ctx, rect, img);
    api.ctx_release(ctx);
    api.img_release(img);
    rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    const size_t n_pix = static_cast<size_t>(w) * static_cast<size_t>(h);
    for (size_t i = 0; i < n_pix; ++i) {
        uint32_t a = rgba[i * 4u + 3u];
        if (a > 0u && a < 255u) {
            for (size_t c = 0; c < 3u; ++c) {
                uint32_t v = (static_cast<uint32_t>(rgba[i * 4u + c]) * 255u + (a >> 1)) / a;
                rgb[i * 3u + c] = static_cast<uint8_t>(v > 255u ? 255u : v);
            }
        } else {
            rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
            rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
            rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
        }
    }
    out_w = w;
    out_h = h;
    return true;
}
#endif

inline bool webp_has_full_decoder() {
    const auto& api = webp_lib_api();
    if (api.get_info && api.decode_rgb_into) return true;
#ifdef __APPLE__
    if (apple_imageio_api().ready()) return true;
#endif
    return false;
}

namespace vp8l_detail {

struct BitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t byte_pos = 0;
    uint64_t bit_buf = 0;
    int bit_count = 0;
    bool error = false;

    void fill() {
        while (bit_count <= 56 && byte_pos < size) {
            bit_buf |= static_cast<uint64_t>(data[byte_pos++]) << bit_count;
            bit_count += 8;
        }
    }

    uint32_t read_bits(int n) {
        if (n <= 0) return 0;
        if (bit_count < n) fill();
        if (bit_count < n) {
            error = true;
            return 0;
        }
        uint32_t v = static_cast<uint32_t>(bit_buf & ((1ULL << n) - 1ULL));
        bit_buf >>= n;
        bit_count -= n;
        return v;
    }
};

struct HuffTree {
    struct Node {
        int left = -1;
        int right = -1;
        int sym = -1;
    };
    std::vector<Node> nodes;
    int single_sym = -1;

    bool build(const std::vector<int>& lengths) {
        nodes.clear();
        single_sym = -1;
        int max_len = 0;
        int non_zero = 0;
        int last_sym = -1;
        for (size_t i = 0; i < lengths.size(); ++i) {
            if (lengths[i] < 0 || lengths[i] > 15) return false;
            if (lengths[i] > 0) {
                if (lengths[i] > max_len) max_len = lengths[i];
                ++non_zero;
                last_sym = static_cast<int>(i);
            }
        }
        if (non_zero == 0) return false;
        if (non_zero == 1) {
            single_sym = last_sym;
            return true;
        }
        int counts[16] = {};
        for (int len : lengths) {
            if (len > 0) counts[len]++;
        }
        uint32_t next_code[16] = {};
        uint32_t code = 0;
        for (int b = 1; b <= max_len; ++b) {
            code = (code + static_cast<uint32_t>(counts[b - 1])) << 1;
            next_code[b] = code;
        }
        nodes.push_back(Node{});
        for (size_t sym = 0; sym < lengths.size(); ++sym) {
            int len = lengths[sym];
            if (len == 0) continue;
            uint32_t c = next_code[len]++;
            int cur = 0;
            for (int b = len - 1; b >= 0; --b) {
                uint32_t bit = (c >> b) & 1u;
                int nxt = bit ? nodes[cur].right : nodes[cur].left;
                if (nxt < 0) {
                    nxt = static_cast<int>(nodes.size());
                    if (bit) nodes[cur].right = nxt;
                    else nodes[cur].left = nxt;
                    nodes.push_back(Node{});
                }
                cur = nxt;
            }
            if (nodes[cur].sym >= 0) return false;
            nodes[cur].sym = static_cast<int>(sym);
        }
        return true;
    }

    int decode(BitReader& br) const {
        if (single_sym >= 0) return single_sym;
        int cur = 0;
        while (cur >= 0 && cur < static_cast<int>(nodes.size())) {
            if (nodes[cur].sym >= 0) return nodes[cur].sym;
            uint32_t bit = br.read_bits(1);
            if (br.error) return -1;
            cur = bit ? nodes[cur].right : nodes[cur].left;
        }
        br.error = true;
        return -1;
    }
};

inline bool read_huff_tree(BitReader& br, int alphabet_size, HuffTree& out) {
    uint32_t is_simple = br.read_bits(1);
    if (br.error) return false;
    std::vector<int> lengths(static_cast<size_t>(alphabet_size), 0);
    if (is_simple) {
        uint32_t num_symbols = br.read_bits(1) + 1u;
        uint32_t is_first_8bits = br.read_bits(1);
        uint32_t sym0 = br.read_bits(is_first_8bits ? 8 : 1);
        if (br.error || static_cast<int>(sym0) >= alphabet_size) return false;
        if (num_symbols == 1u) {
            out.nodes.clear();
            out.single_sym = static_cast<int>(sym0);
            return true;
        }
        uint32_t sym1 = br.read_bits(8);
        if (br.error || static_cast<int>(sym1) >= alphabet_size || sym1 == sym0) return false;
        if (sym0 > sym1) std::swap(sym0, sym1);
        out.single_sym = -1;
        out.nodes.assign(3, HuffTree::Node{});
        out.nodes[0].left = 1;
        out.nodes[0].right = 2;
        out.nodes[1].sym = static_cast<int>(sym0);
        out.nodes[2].sym = static_cast<int>(sym1);
        return true;
    }
    static const int kCodeOrder[19] = {
        17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    };
    uint32_t num_cl = br.read_bits(4) + 4u;
    if (br.error || num_cl > 19u) return false;
    std::vector<int> cl_lengths(19, 0);
    for (uint32_t i = 0; i < num_cl; ++i) {
        cl_lengths[kCodeOrder[i]] = static_cast<int>(br.read_bits(3));
        if (br.error) return false;
    }
    HuffTree cl_tree;
    if (!cl_tree.build(cl_lengths)) return false;
    int max_sym = alphabet_size;
    if (br.read_bits(1)) {
        int len_bits = 2 + 2 * static_cast<int>(br.read_bits(3));
        max_sym = 2 + static_cast<int>(br.read_bits(len_bits));
        if (br.error || max_sym > alphabet_size) return false;
    }
    int prev_len = 8;
    int sym = 0;
    while (sym < alphabet_size && max_sym > 0) {
        int code = cl_tree.decode(br);
        if (br.error || code < 0) return false;
        --max_sym;
        if (code < 16) {
            lengths[sym++] = code;
            if (code != 0) prev_len = code;
        } else if (code == 16) {
            int rep = 3 + static_cast<int>(br.read_bits(2));
            if (br.error || sym + rep > alphabet_size) return false;
            for (int r = 0; r < rep; ++r) lengths[sym++] = prev_len;
        } else if (code == 17) {
            int rep = 3 + static_cast<int>(br.read_bits(3));
            if (br.error || sym + rep > alphabet_size) return false;
            sym += rep;
        } else if (code == 18) {
            int rep = 11 + static_cast<int>(br.read_bits(7));
            if (br.error || sym + rep > alphabet_size) return false;
            sym += rep;
        } else {
            return false;
        }
    }
    return out.build(lengths);
}

inline int decode_prefix_val(BitReader& br, int sym) {
    if (sym < 4) return sym + 1;
    int extra = (sym - 2) >> 1;
    int offset = (2 + (sym & 1)) << extra;
    int v = offset + static_cast<int>(br.read_bits(extra)) + 1;
    return br.error ? -1 : v;
}

inline int map_distance(int dist_code, int width) {
    static const int8_t kDistMap[120][2] = {
        {0,1},{1,0},{1,1},{-1,1},{0,2},{2,0},{1,2},{-1,2},{2,1},{-2,1},{2,2},{-2,2},
        {0,3},{3,0},{1,3},{-1,3},{3,1},{-3,1},{2,3},{-2,3},{3,2},{-3,2},{0,4},{4,0},
        {1,4},{-1,4},{4,1},{-4,1},{3,3},{-3,3},{2,4},{-2,4},{4,2},{-4,2},{0,5},{3,4},
        {-3,4},{4,3},{-4,3},{5,0},{1,5},{-1,5},{5,1},{-5,1},{2,5},{-2,5},{5,2},{-5,2},
        {4,4},{-4,4},{3,5},{-3,5},{5,3},{-5,3},{0,6},{6,0},{1,6},{-1,6},{6,1},{-6,1},
        {2,6},{-2,6},{6,2},{-6,2},{4,5},{-4,5},{5,4},{-5,4},{3,6},{-3,6},{6,3},{-6,3},
        {0,7},{7,0},{1,7},{-1,7},{5,5},{-5,5},{7,1},{-7,1},{4,6},{-4,6},{6,4},{-6,4},
        {2,7},{-2,7},{7,2},{-7,2},{3,7},{-3,7},{7,3},{-7,3},{5,6},{-5,6},{6,5},{-6,5},
        {8,0},{4,7},{-4,7},{7,4},{-7,4},{8,1},{8,2},{6,6},{-6,6},{8,3},{5,7},{-5,7},
        {7,5},{-7,5},{8,4},{6,7},{-6,7},{7,6},{-7,6},{8,5},{7,7},{-7,7},{8,6},{8,7}
    };
    if (dist_code > 120) return dist_code - 120;
    int xi = kDistMap[dist_code - 1][0];
    int yi = kDistMap[dist_code - 1][1];
    int dist = xi + yi * width;
    return dist < 1 ? 1 : dist;
}

inline bool decode_image_stream(
    BitReader& br,
    int width,
    int height,
    bool is_top_level,
    std::vector<uint32_t>& out_argb)
{
    if (!vision_dims_valid(width, height)) return false;
    int cc_bits = 0;
    if (br.read_bits(1)) {
        cc_bits = static_cast<int>(br.read_bits(4));
        if (br.error || cc_bits < 1 || cc_bits > 11) return false;
    }
    int huff_bits = 0;
    int huff_w = 0;
    std::vector<uint32_t> huff_img;
    int num_groups = 1;
    if (is_top_level && br.read_bits(1)) {
        huff_bits = static_cast<int>(br.read_bits(3)) + 2;
        if (br.error) return false;
        huff_w = (width + (1 << huff_bits) - 1) >> huff_bits;
        int huff_h = (height + (1 << huff_bits) - 1) >> huff_bits;
        if (!decode_image_stream(br, huff_w, huff_h, false, huff_img)) return false;
        for (uint32_t p : huff_img) {
            int g = static_cast<int>((p >> 8) & 0xffffu);
            if (g + 1 > num_groups) num_groups = g + 1;
        }
        if (num_groups > 65536) return false;
    }
    struct Group {
        HuffTree g, r, b, a, d;
    };
    std::vector<Group> groups(static_cast<size_t>(num_groups));
    const int green_alphabet = 256 + 24 + (cc_bits > 0 ? (1 << cc_bits) : 0);
    for (int i = 0; i < num_groups; ++i) {
        if (!read_huff_tree(br, green_alphabet, groups[i].g)) return false;
        if (!read_huff_tree(br, 256, groups[i].r)) return false;
        if (!read_huff_tree(br, 256, groups[i].b)) return false;
        if (!read_huff_tree(br, 256, groups[i].a)) return false;
        if (!read_huff_tree(br, 40, groups[i].d)) return false;
    }
    std::vector<uint32_t> color_cache(cc_bits > 0 ? (1u << cc_bits) : 0u, 0u);
    const size_t n_pix = static_cast<size_t>(width) * static_cast<size_t>(height);
    out_argb.assign(n_pix, 0u);
    size_t pos = 0;
    while (pos < n_pix) {
        int grp_idx = 0;
        if (!huff_img.empty()) {
            int x = static_cast<int>(pos % static_cast<size_t>(width));
            int y = static_cast<int>(pos / static_cast<size_t>(width));
            size_t hi = static_cast<size_t>(y >> huff_bits) * static_cast<size_t>(huff_w) +
                        static_cast<size_t>(x >> huff_bits);
            grp_idx = static_cast<int>((huff_img[hi] >> 8) & 0xffffu);
        }
        const Group& grp = groups[static_cast<size_t>(grp_idx)];
        int sym = grp.g.decode(br);
        if (br.error || sym < 0) return false;
        if (sym < 256) {
            int r = grp.r.decode(br);
            int b = grp.b.decode(br);
            int a = grp.a.decode(br);
            if (br.error || r < 0 || b < 0 || a < 0) return false;
            uint32_t px = (static_cast<uint32_t>(a) << 24) |
                          (static_cast<uint32_t>(r) << 16) |
                          (static_cast<uint32_t>(sym) << 8) |
                          static_cast<uint32_t>(b);
            out_argb[pos++] = px;
            if (cc_bits > 0) {
                color_cache[(0x1e35a7bdu * px) >> (32 - cc_bits)] = px;
            }
        } else if (sym < 256 + 24) {
            int len = decode_prefix_val(br, sym - 256);
            int dsym = grp.d.decode(br);
            if (br.error || len <= 0 || dsym < 0) return false;
            int dcode = decode_prefix_val(br, dsym);
            if (br.error || dcode <= 0) return false;
            int dist = map_distance(dcode, width);
            if (static_cast<size_t>(dist) > pos || pos + static_cast<size_t>(len) > n_pix) return false;
            for (int k = 0; k < len; ++k) {
                uint32_t px = out_argb[pos - static_cast<size_t>(dist)];
                out_argb[pos++] = px;
                if (cc_bits > 0) {
                    color_cache[(0x1e35a7bdu * px) >> (32 - cc_bits)] = px;
                }
            }
        } else {
            int cidx = sym - 256 - 24;
            if (cc_bits == 0 || cidx < 0 || static_cast<size_t>(cidx) >= color_cache.size()) return false;
            uint32_t px = color_cache[static_cast<size_t>(cidx)];
            out_argb[pos++] = px;
        }
    }
    return true;
}

struct Transform {
    int type = 0;
    int bits = 0;
    int width = 0;
    std::vector<uint32_t> data;
};

inline uint32_t add_pixels(uint32_t a, uint32_t b) {
    uint32_t r = (((a >> 16) & 0xffu) + ((b >> 16) & 0xffu)) & 0xffu;
    uint32_t g = (((a >> 8) & 0xffu) + ((b >> 8) & 0xffu)) & 0xffu;
    uint32_t bl = ((a & 0xffu) + (b & 0xffu)) & 0xffu;
    uint32_t al = (((a >> 24) & 0xffu) + ((b >> 24) & 0xffu)) & 0xffu;
    return (al << 24) | (r << 16) | (g << 8) | bl;
}

inline uint32_t avg2(uint32_t a, uint32_t b) {
    return (((a ^ b) & 0xfefefefeu) >> 1) + (a & b);
}

inline uint32_t clamp_add_sub_full(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out = 0;
    for (int s = 0; s < 32; s += 8) {
        int v = static_cast<int>((a >> s) & 0xffu) + static_cast<int>((b >> s) & 0xffu) -
                static_cast<int>((c >> s) & 0xffu);
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        out |= static_cast<uint32_t>(v) << s;
    }
    return out;
}

inline uint32_t clamp_add_sub_half(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int s = 0; s < 32; s += 8) {
        int va = static_cast<int>((a >> s) & 0xffu);
        int vb = static_cast<int>((b >> s) & 0xffu);
        int v = va + (va - vb) / 2;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        out |= static_cast<uint32_t>(v) << s;
    }
    return out;
}

inline uint32_t select_pred(uint32_t l, uint32_t t, uint32_t tl) {
    int pl = 0, pt = 0;
    for (int s = 0; s < 32; s += 8) {
        int vl = static_cast<int>((l >> s) & 0xffu);
        int vt = static_cast<int>((t >> s) & 0xffu);
        int vtl = static_cast<int>((tl >> s) & 0xffu);
        int p = vl + vt - vtl;
        pl += std::abs(p - vl);
        pt += std::abs(p - vt);
    }
    return pl < pt ? l : t;
}

}

inline bool decode_webp_vp8l_pure(
    const uint8_t* data,
    size_t size,
    std::vector<uint8_t>& rgb,
    int& out_w,
    int& out_h)
{
    int hdr_w = 0, hdr_h = 0;
    if (!webp_parse_header(data, size, hdr_w, hdr_h)) return false;
    const uint8_t* payload = nullptr;
    size_t payload_size = 0;
    size_t off = 12u;
    while (off + 8u <= size) {
        uint32_t csz = webp_read_le32(data + off + 4u);
        if (off + 8u + static_cast<uint64_t>(csz) > size) return false;
        if (std::memcmp(data + off, "VP8L", 4) == 0) {
            payload = data + off + 8u;
            payload_size = csz;
            break;
        }
        off += 8u + static_cast<size_t>(csz) + (csz & 1u);
    }
    if (!payload || payload_size < 5u || payload[0] != 0x2fu) return false;
    uint32_t bits = webp_read_le32(payload + 1u);
    if (((bits >> 29) & 7u) != 0u) return false;
    int orig_w = static_cast<int>(bits & 0x3fffu) + 1;
    int orig_h = static_cast<int>((bits >> 14) & 0x3fffu) + 1;
    if (!vision_dims_valid(orig_w, orig_h)) return false;

    vp8l_detail::BitReader br{payload + 5u, payload_size - 5u, 0, 0, 0, false};
    std::vector<vp8l_detail::Transform> transforms;
    uint32_t seen_mask = 0;
    int cur_w = orig_w;
    while (br.read_bits(1)) {
        if (br.error) return false;
        int ttype = static_cast<int>(br.read_bits(2));
        if (br.error || (seen_mask & (1u << ttype))) return false;
        seen_mask |= (1u << ttype);
        vp8l_detail::Transform tr;
        tr.type = ttype;
        if (ttype == 0 || ttype == 1) {
            tr.bits = static_cast<int>(br.read_bits(3)) + 2;
            if (br.error) return false;
            int tw = (cur_w + (1 << tr.bits) - 1) >> tr.bits;
            int th = (orig_h + (1 << tr.bits) - 1) >> tr.bits;
            tr.width = tw;
            if (!vp8l_detail::decode_image_stream(br, tw, th, false, tr.data)) return false;
        } else if (ttype == 3) {
            int pal_size = static_cast<int>(br.read_bits(8)) + 1;
            if (br.error) return false;
            if (!vp8l_detail::decode_image_stream(br, pal_size, 1, false, tr.data)) return false;
            for (int i = 1; i < pal_size; ++i) {
                tr.data[static_cast<size_t>(i)] =
                    vp8l_detail::add_pixels(tr.data[static_cast<size_t>(i)], tr.data[static_cast<size_t>(i - 1)]);
            }
            tr.width = cur_w;
            if (pal_size <= 2) tr.bits = 3;
            else if (pal_size <= 4) tr.bits = 2;
            else if (pal_size <= 16) tr.bits = 1;
            else tr.bits = 0;
            cur_w = (cur_w + (1 << tr.bits) - 1) >> tr.bits;
        }
        transforms.push_back(std::move(tr));
    }
    if (br.error) return false;

    std::vector<uint32_t> argb;
    if (!vp8l_detail::decode_image_stream(br, cur_w, orig_h, true, argb)) return false;

    for (auto it = transforms.rbegin(); it != transforms.rend(); ++it) {
        const auto& tr = *it;
        if (tr.type == 2) {
            for (uint32_t& px : argb) {
                uint32_t g = (px >> 8) & 0xffu;
                uint32_t r = (((px >> 16) & 0xffu) + g) & 0xffu;
                uint32_t b = ((px & 0xffu) + g) & 0xffu;
                px = (px & 0xff00ff00u) | (r << 16) | b;
            }
        } else if (tr.type == 3) {
            int dst_w = tr.width;
            std::vector<uint32_t> unpacked(static_cast<size_t>(dst_w) * static_cast<size_t>(orig_h), 0u);
            int bits_per_pix = 8 >> tr.bits;
            uint32_t mask = (1u << bits_per_pix) - 1u;
            for (int y = 0; y < orig_h; ++y) {
                for (int x = 0; x < dst_w; ++x) {
                    uint32_t packed = argb[static_cast<size_t>(y) * static_cast<size_t>(cur_w) +
                                           static_cast<size_t>(x >> tr.bits)];
                    uint32_t idx = ((packed >> 8) >> ((x & ((1 << tr.bits) - 1)) * bits_per_pix)) & mask;
                    unpacked[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] =
                        (idx < tr.data.size()) ? tr.data[idx] : 0u;
                }
            }
            argb.swap(unpacked);
            cur_w = dst_w;
        } else if (tr.type == 1) {
            for (int y = 0; y < orig_h; ++y) {
                for (int x = 0; x < cur_w; ++x) {
                    uint32_t ct = tr.data[static_cast<size_t>(y >> tr.bits) * static_cast<size_t>(tr.width) +
                                          static_cast<size_t>(x >> tr.bits)];
                    int8_t g2r = static_cast<int8_t>(ct & 0xffu);
                    int8_t g2b = static_cast<int8_t>((ct >> 8) & 0xffu);
                    int8_t r2b = static_cast<int8_t>((ct >> 16) & 0xffu);
                    uint32_t& px = argb[static_cast<size_t>(y) * static_cast<size_t>(cur_w) + static_cast<size_t>(x)];
                    int8_t g = static_cast<int8_t>((px >> 8) & 0xffu);
                    uint32_t r = (((px >> 16) & 0xffu) + static_cast<uint32_t>((g2r * g) >> 5)) & 0xffu;
                    int8_t sr = static_cast<int8_t>(r);
                    uint32_t b = ((px & 0xffu) + static_cast<uint32_t>((g2b * g) >> 5) +
                                  static_cast<uint32_t>((r2b * sr) >> 5)) & 0xffu;
                    px = (px & 0xff00ff00u) | (r << 16) | b;
                }
            }
        } else if (tr.type == 0) {
            for (int y = 0; y < orig_h; ++y) {
                for (int x = 0; x < cur_w; ++x) {
                    size_t idx = static_cast<size_t>(y) * static_cast<size_t>(cur_w) + static_cast<size_t>(x);
                    uint32_t pred = 0xff000000u;
                    if (y == 0 && x == 0) {
                        pred = 0xff000000u;
                    } else if (y == 0) {
                        pred = argb[idx - 1u];
                    } else if (x == 0) {
                        pred = argb[idx - static_cast<size_t>(cur_w)];
                    } else {
                        uint32_t mode = (tr.data[static_cast<size_t>(y >> tr.bits) * static_cast<size_t>(tr.width) +
                                                 static_cast<size_t>(x >> tr.bits)] >> 8) & 0xffu;
                        uint32_t l = argb[idx - 1u];
                        uint32_t t = argb[idx - static_cast<size_t>(cur_w)];
                        uint32_t tl = argb[idx - static_cast<size_t>(cur_w) - 1u];
                        uint32_t trp = argb[idx - static_cast<size_t>(cur_w) + 1u];
                        switch (mode) {
                            case 0: pred = 0xff000000u; break;
                            case 1: pred = l; break;
                            case 2: pred = t; break;
                            case 3: pred = trp; break;
                            case 4: pred = tl; break;
                            case 5: pred = vp8l_detail::avg2(vp8l_detail::avg2(l, trp), t); break;
                            case 6: pred = vp8l_detail::avg2(l, tl); break;
                            case 7: pred = vp8l_detail::avg2(l, t); break;
                            case 8: pred = vp8l_detail::avg2(tl, t); break;
                            case 9: pred = vp8l_detail::avg2(t, trp); break;
                            case 10: pred = vp8l_detail::avg2(vp8l_detail::avg2(l, tl), vp8l_detail::avg2(t, trp)); break;
                            case 11: pred = vp8l_detail::select_pred(l, t, tl); break;
                            case 12: pred = vp8l_detail::clamp_add_sub_full(l, t, tl); break;
                            case 13: pred = vp8l_detail::clamp_add_sub_half(vp8l_detail::avg2(l, t), tl); break;
                            default: return false;
                        }
                    }
                    argb[idx] = vp8l_detail::add_pixels(argb[idx], pred);
                }
            }
        }
    }

    if (cur_w != orig_w) return false;
    rgb.resize(static_cast<size_t>(orig_w) * static_cast<size_t>(orig_h) * 3u);
    for (size_t i = 0; i < argb.size(); ++i) {
        rgb[i * 3u + 0u] = static_cast<uint8_t>((argb[i] >> 16) & 0xffu);
        rgb[i * 3u + 1u] = static_cast<uint8_t>((argb[i] >> 8) & 0xffu);
        rgb[i * 3u + 2u] = static_cast<uint8_t>(argb[i] & 0xffu);
    }
    out_w = orig_w;
    out_h = orig_h;
    return true;
}

inline bool decode_webp_rgb(
    const uint8_t* data,
    size_t size,
    std::vector<uint8_t>& rgb,
    int& out_w,
    int& out_h)
{
    const auto& api = webp_lib_api();
    if (api.get_info && api.decode_rgb_into) {
        return decode_webp_via_libwebp(data, size, rgb, out_w, out_h);
    }
#ifdef __APPLE__
    if (apple_imageio_api().ready()) {
        return decode_webp_via_imageio(data, size, rgb, out_w, out_h);
    }
#endif
    return decode_webp_vp8l_pure(data, size, rgb, out_w, out_h);
}

inline bool decode_data_url_rgb(
    const std::string& data_url,
    std::vector<uint8_t>& encoded,
    std::vector<uint8_t>& rgb,
    int& src_w,
    int& src_h)
{
    rgb.clear();
    src_w = 0;
    src_h = 0;
    if (!parse_data_url(data_url, encoded)) return false;

    if (is_webp_bytes(encoded.data(), encoded.size())) {
        return decode_webp_rgb(encoded.data(), encoded.size(), rgb, src_w, src_h);
    }

    int src_c = 0;
    if (!stbi_info_from_memory(
            encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c)) {
        return false;
    }
    if (!vision_dims_valid(src_w, src_h)) {
        return false;
    }
    unsigned char* stbi_rgb = stbi_load_from_memory(
        encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c, 3);
    if (!stbi_rgb || !vision_dims_valid(src_w, src_h)) {
        if (stbi_rgb) stbi_image_free(stbi_rgb);
        return false;
    }
    const size_t total = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u;
    rgb.assign(stbi_rgb, stbi_rgb + total);
    stbi_image_free(stbi_rgb);
    return true;
}

inline bool extract_openai_image_urls(
    const json::Value& req,
    std::vector<std::string>& urls)
{
    urls.clear();
    if (!req.contains("messages") || !req["messages"].is_array()) return true;
    for (const auto& m : req["messages"].arr) {
        if (!m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& part : m["content"].arr) {
            if (!part.is_object() || !part.contains("type") || !part["type"].is_string()) continue;
            const std::string& ptype = part["type"].as_str();
            if (ptype != "image_url" && ptype != "input_image" && ptype != "image") continue;
            std::string url;
            if (part.contains("image_url")) {
                if (part["image_url"].is_string()) url = part["image_url"].as_str();
                else if (part["image_url"].is_object() && part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
                    url = part["image_url"]["url"].as_str();
                }
            } else if (part.contains("url") && part["url"].is_string()) {
                url = part["url"].as_str();
            }
            if (url.empty()) return false;
            urls.push_back(std::move(url));
        }
    }
    return true;
}

inline bool decode_and_preprocess_image(
    const std::string& data_url,
    PreprocessedImage& out,
    int max_merged_tokens = 576,
    int patch_size = 20,
    int merge_size = 2)
{
    std::vector<uint8_t> encoded;
    std::vector<uint8_t> rgb;
    int src_w = 0, src_h = 0;
    if (!decode_data_url_rgb(data_url, encoded, rgb, src_w, src_h)) return false;

    const int patch = std::max(1, patch_size);
    const int merge = std::max(1, merge_size);
    const int side = patch * merge;

    int gh = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_h) / side)));
    int gw = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_w) / side)));
    if (gh * gw > max_merged_tokens) {
        double scale = std::sqrt(static_cast<double>(max_merged_tokens) / static_cast<double>(gh * gw));
        gh = std::max(1, static_cast<int>(std::floor(gh * scale)));
        gw = std::max(1, static_cast<int>(std::floor(gw * scale)));
        while (gh * gw > max_merged_tokens) {
            if (gh >= gw && gh > 1) gh--;
            else if (gw > 1) gw--;
            else break;
        }
    }

    int dst_h = gh * side;
    int dst_w = gw * side;
    std::vector<float> resized(static_cast<size_t>(dst_h) * dst_w * 3);
    float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);

    for (int y = 0; y < dst_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(sy, static_cast<float>(src_h - 1)));
        int y0 = static_cast<int>(std::floor(sy));
        int y1 = std::min(y0 + 1, src_h - 1);
        float wy1 = sy - static_cast<float>(y0);
        float wy0 = 1.0f - wy1;
        for (int x = 0; x < dst_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(sx, static_cast<float>(src_w - 1)));
            int x0 = static_cast<int>(std::floor(sx));
            int x1 = std::min(x0 + 1, src_w - 1);
            float wx1 = sx - static_cast<float>(x0);
            float wx0 = 1.0f - wx1;

            const unsigned char* p00 = rgb.data() + (static_cast<size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = rgb.data() + (static_cast<size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = rgb.data() + (static_cast<size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = rgb.data() + (static_cast<size_t>(y1) * src_w + x1) * 3;
            float* dst = resized.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                dst[c] = (v * (2.0f / 255.0f)) - 1.0f;
            }
        }
    }

    int hp = gh * merge;
    int wp = gw * merge;
    int feat = patch * patch * 3;
    out.grid_h = gh;
    out.grid_w = gw;
    out.vit_grid_h = hp;
    out.vit_grid_w = wp;
    out.total_tokens = gh * gw;
    out.content_hash = hash_image_content(gh, gw, encoded);
    out.patches_f32.resize(static_cast<size_t>(hp) * wp * feat);
    for (int py = 0; py < hp; ++py) {
        for (int px = 0; px < wp; ++px) {
            float* dst = out.patches_f32.data() + (static_cast<size_t>(py) * wp + px) * feat;
            for (int dy = 0; dy < patch; ++dy) {
                int iy = py * patch + dy;
                const float* src_row = resized.data() + (static_cast<size_t>(iy) * dst_w + px * patch) * 3;
                float* dst_row = dst + static_cast<size_t>(dy) * patch * 3;
                std::copy(src_row, src_row + patch * 3, dst_row);
            }
        }
    }
    return true;
}

inline int deepseek_num_image_tokens(int n_llm_h, int n_llm_w) {
    return n_llm_h * (n_llm_w + 1) + 2;
}

inline void deepseek_plan_image_grid(
    int width,
    int height,
    const DeepSeekVisionPreprocessSpec& spec,
    int& n_llm_h,
    int& n_llm_w,
    int& best_h,
    int& best_w)
{
    int p = std::max(1, spec.patch_size);
    int r_ds = std::max(1, spec.downsample_ratio);
    int max_tok = std::max(4, spec.max_image_tokens);
    int w = std::max(1, width);
    int h = std::max(1, height);

    if (spec.max_wh_ratio > 0 && w > h * spec.max_wh_ratio) {
        w = h * spec.max_wh_ratio;
    }
    if (spec.min_pixels > 0 && static_cast<int64_t>(w) * static_cast<int64_t>(h) < spec.min_pixels) {
        double ratio = std::sqrt(static_cast<double>(spec.min_pixels) / (static_cast<double>(w) * static_cast<double>(h)));
        w = std::max(1, static_cast<int>(w * ratio));
        h = std::max(1, static_cast<int>(h * ratio));
    }

    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    best_w = ceil_div(w, p) * p;
    best_h = ceil_div(h, p) * p;
    n_llm_h = ceil_div(best_h / p, r_ds);
    n_llm_w = ceil_div(best_w / p, r_ds);

    if (deepseek_num_image_tokens(n_llm_h, n_llm_w) > max_tok) {
        double aspect = static_cast<double>(h) / static_cast<double>(w);
        double max_w_f = std::sqrt(static_cast<double>(max_tok - 2) / aspect + 0.25) - 0.5;
        double max_h_f = max_w_f * aspect;
        int cell = p * r_ds;
        if (max_w_f < 1.0) {
            best_h = std::max(1, (max_tok - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = std::max(1, max_tok - 3) * cell;
        } else {
            double beta = std::min(
                std::floor(max_w_f) * static_cast<double>(cell) / static_cast<double>(w),
                std::floor(max_h_f) * static_cast<double>(cell) / static_cast<double>(h));
            best_h = std::max(1, static_cast<int>(std::floor(static_cast<double>(h) * beta / p))) * p;
            best_w = std::max(1, static_cast<int>(std::floor(static_cast<double>(w) * beta / p))) * p;
        }
        n_llm_h = ceil_div(best_h / p, r_ds);
        n_llm_w = ceil_div(best_w / p, r_ds);
    }
}

inline bool decode_and_preprocess_deepseek_image(
    const std::string& data_url,
    PreprocessedImage& out,
    const DeepSeekVisionPreprocessSpec& spec = {})
{
    std::vector<uint8_t> encoded;
    std::vector<uint8_t> rgb;
    int src_w = 0, src_h = 0;
    if (!decode_data_url_rgb(data_url, encoded, rgb, src_w, src_h)) return false;

    int n_llm_h = 0, n_llm_w = 0, dst_h = 0, dst_w = 0;
    deepseek_plan_image_grid(src_w, src_h, spec, n_llm_h, n_llm_w, dst_h, dst_w);

    const int p = std::max(1, spec.patch_size);
    const int n_vit_h = dst_h / p;
    const int n_vit_w = dst_w / p;
    const float pad_val = (127.0f * (2.0f / 255.0f)) - 1.0f;
    std::vector<float> canvas(static_cast<size_t>(dst_h) * dst_w * 3, pad_val);

    bool stretch = (spec.max_wh_ratio > 0 && src_w >= spec.max_wh_ratio * src_h);
    int fit_w = dst_w;
    int fit_h = dst_h;
    int off_x = 0;
    int off_y = 0;
    if (!stretch) {
        double scale = std::min(static_cast<double>(dst_w) / src_w, static_cast<double>(dst_h) / src_h);
        fit_w = std::max(1, std::min(dst_w, static_cast<int>(std::lround(src_w * scale))));
        fit_h = std::max(1, std::min(dst_h, static_cast<int>(std::lround(src_h * scale))));
        off_x = (dst_w - fit_w) / 2;
        off_y = (dst_h - fit_h) / 2;
    }

    float scale_y = static_cast<float>(src_h) / static_cast<float>(fit_h);
    float scale_x = static_cast<float>(src_w) / static_cast<float>(fit_w);
    for (int y = 0; y < fit_h; ++y) {
        float sy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        sy = std::max(0.0f, std::min(sy, static_cast<float>(src_h - 1)));
        int y0 = static_cast<int>(std::floor(sy));
        int y1 = std::min(y0 + 1, src_h - 1);
        float wy1 = sy - static_cast<float>(y0);
        float wy0 = 1.0f - wy1;
        for (int x = 0; x < fit_w; ++x) {
            float sx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            sx = std::max(0.0f, std::min(sx, static_cast<float>(src_w - 1)));
            int x0 = static_cast<int>(std::floor(sx));
            int x1 = std::min(x0 + 1, src_w - 1);
            float wx1 = sx - static_cast<float>(x0);
            float wx0 = 1.0f - wx1;

            const unsigned char* p00 = rgb.data() + (static_cast<size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = rgb.data() + (static_cast<size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = rgb.data() + (static_cast<size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = rgb.data() + (static_cast<size_t>(y1) * src_w + x1) * 3;
            float* dst = canvas.data() + (static_cast<size_t>(y + off_y) * dst_w + (x + off_x)) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                dst[c] = (v * (2.0f / 255.0f)) - 1.0f;
            }
        }
    }

    const int feat = 3 * p * p;
    out.grid_h = n_llm_h;
    out.grid_w = n_llm_w;
    out.vit_grid_h = n_vit_h;
    out.vit_grid_w = n_vit_w;
    out.total_tokens = deepseek_num_image_tokens(n_llm_h, n_llm_w);
    out.content_hash = hash_image_content(n_llm_h, n_llm_w, encoded);
    out.patches_f32.resize(static_cast<size_t>(n_vit_h) * n_vit_w * feat);
    for (int py = 0; py < n_vit_h; ++py) {
        for (int px = 0; px < n_vit_w; ++px) {
            float* dst = out.patches_f32.data() + (static_cast<size_t>(py) * n_vit_w + px) * feat;
            for (int c = 0; c < 3; ++c) {
                float* dst_c = dst + static_cast<size_t>(c) * p * p;
                for (int dy = 0; dy < p; ++dy) {
                    int iy = py * p + dy;
                    for (int dx = 0; dx < p; ++dx) {
                        int ix = px * p + dx;
                        dst_c[dy * p + dx] = canvas[(static_cast<size_t>(iy) * dst_w + ix) * 3 + c];
                    }
                }
            }
        }
    }
    return true;
}

inline std::vector<uint16_t> fold_conv3d_patch_embed_to_hwc_bf16(
    const uint16_t* src,
    int out_ch,
    int in_ch,
    int temporal,
    int patch)
{
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    std::vector<uint16_t> dst(static_cast<size_t>(out_ch) * patch * patch * in_ch);
    for (int o = 0; o < out_ch; ++o) {
        for (int dy = 0; dy < patch; ++dy) {
            for (int dx = 0; dx < patch; ++dx) {
                for (int c = 0; c < in_ch; ++c) {
                    float sum = 0.0f;
                    for (int t = 0; t < temporal; ++t) {
                        size_t src_idx = ((((static_cast<size_t>(o) * in_ch + c) * temporal + t) * patch + dy) * patch) + dx;
                        sum += bf16_to_f32(src[src_idx]);
                    }
                    size_t dst_idx = (((static_cast<size_t>(o) * patch + dy) * patch + dx) * in_ch) + c;
                    dst[dst_idx] = f32_to_bf16(sum);
                }
            }
        }
    }
    return dst;
}

struct Qwen4MRoPEPositions {
    std::vector<int32_t> pos_thw;
    int prompt_len = 0;
    int mrope_delta = 0;
};

inline Qwen4MRoPEPositions build_qwen4_mrope_positions(
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    Qwen4MRoPEPositions out;
    int L = static_cast<int>(prompt_ids.size());
    out.prompt_len = L;
    out.pos_thw.assign(static_cast<size_t>(L) * 3u, 0);
    int cur_pos = 0;
    size_t img_idx = 0;
    for (int p = 0; p < L; ++p) {
        if (prompt_ids[static_cast<size_t>(p)] == image_token_id && img_idx < images.size()) {
            int gh = std::max(1, images[img_idx].grid_h);
            int gw = std::max(1, images[img_idx].grid_w);
            int n_tok = gh * gw;
            int actual = 0;
            for (int k = 0; k < n_tok && (p + k) < L && prompt_ids[static_cast<size_t>(p + k)] == image_token_id; ++k) {
                int gy = k / gw;
                int gx = k - gy * gw;
                size_t base = static_cast<size_t>(p + k) * 3u;
                out.pos_thw[base + 0u] = cur_pos;
                out.pos_thw[base + 1u] = cur_pos + gy;
                out.pos_thw[base + 2u] = cur_pos + gx;
                ++actual;
            }
            cur_pos += std::max(gh, gw);
            p += std::max(0, actual - 1);
            ++img_idx;
        } else {
            size_t base = static_cast<size_t>(p) * 3u;
            out.pos_thw[base + 0u] = cur_pos;
            out.pos_thw[base + 1u] = cur_pos;
            out.pos_thw[base + 2u] = cur_pos;
            ++cur_pos;
        }
    }
    out.mrope_delta = cur_pos - L;
    return out;
}

inline bool extract_and_preprocess_images(
    const json::Value& req,
    std::vector<PreprocessedImage>& images,
    int max_merged_tokens = 576,
    int patch_size = 20,
    int merge_size = 2)
{
    images.clear();
    std::vector<std::string> urls;
    if (!extract_openai_image_urls(req, urls)) return false;
    images.reserve(urls.size());
    for (const auto& url : urls) {
        PreprocessedImage img;
        if (!decode_and_preprocess_image(url, img, max_merged_tokens, patch_size, merge_size)) return false;
        images.push_back(std::move(img));
    }
    return true;
}

inline bool extract_and_preprocess_deepseek_images(
    const json::Value& req,
    std::vector<PreprocessedImage>& images,
    const DeepSeekVisionPreprocessSpec& spec = {})
{
    images.clear();
    std::vector<std::string> urls;
    if (!extract_openai_image_urls(req, urls)) return false;
    images.reserve(urls.size());
    for (const auto& url : urls) {
        PreprocessedImage img;
        if (!decode_and_preprocess_deepseek_image(url, img, spec)) return false;
        images.push_back(std::move(img));
    }
    return true;
}

}
