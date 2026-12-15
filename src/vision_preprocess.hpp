#pragma once
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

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

inline bool decode_data_url_rgb(
    const std::string& data_url,
    std::vector<uint8_t>& encoded,
    unsigned char*& rgb,
    int& src_w,
    int& src_h)
{
    rgb = nullptr;
    src_w = 0;
    src_h = 0;
    if (!parse_data_url(data_url, encoded)) return false;

    int src_c = 0;
    if (!stbi_info_from_memory(
            encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c)) {
        return false;
    }
    if (src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384 ||
        static_cast<int64_t>(src_w) * static_cast<int64_t>(src_h) > 64LL * 1024LL * 1024LL) {
        return false;
    }
    rgb = stbi_load_from_memory(
        encoded.data(), static_cast<int>(encoded.size()), &src_w, &src_h, &src_c, 3);
    if (!rgb || src_w <= 0 || src_h <= 0 || src_w > 16384 || src_h > 16384) {
        if (rgb) stbi_image_free(rgb);
        rgb = nullptr;
        return false;
    }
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
    unsigned char* rgb = nullptr;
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

            const unsigned char* p00 = rgb + (static_cast<size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = rgb + (static_cast<size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = rgb + (static_cast<size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = rgb + (static_cast<size_t>(y1) * src_w + x1) * 3;
            float* dst = resized.data() + (static_cast<size_t>(y) * dst_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                dst[c] = (v * (2.0f / 255.0f)) - 1.0f;
            }
        }
    }
    stbi_image_free(rgb);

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
    unsigned char* rgb = nullptr;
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

            const unsigned char* p00 = rgb + (static_cast<size_t>(y0) * src_w + x0) * 3;
            const unsigned char* p01 = rgb + (static_cast<size_t>(y0) * src_w + x1) * 3;
            const unsigned char* p10 = rgb + (static_cast<size_t>(y1) * src_w + x0) * 3;
            const unsigned char* p11 = rgb + (static_cast<size_t>(y1) * src_w + x1) * 3;
            float* dst = canvas.data() + (static_cast<size_t>(y + off_y) * dst_w + (x + off_x)) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                dst[c] = (v * (2.0f / 255.0f)) - 1.0f;
            }
        }
    }
    stbi_image_free(rgb);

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
