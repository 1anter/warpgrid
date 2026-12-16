#pragma once
#include "models/inkling/config.hpp"
#include "models/qwen4/config.hpp"
#include "safetensors.hpp"
#include "vision_preprocess.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace ink {

void launch_vision_layernorm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
    __nv_bfloat16* out, int S, int D, float eps, cudaStream_t stream);

void launch_vision_bidir_attn(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* out, int S, int n_heads, int head_dim, cudaStream_t stream);

void launch_vision_spatial_merge(
    const __nv_bfloat16* hidden, __nv_bfloat16* merged,
    int gh, int gw, int D, cudaStream_t stream, int cls_offset = 1);

void launch_vision_scatter_embeds(
    __nv_bfloat16* stack, const __nv_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, cudaStream_t stream);

struct VisionLayerWeightsCuda {
    __nv_bfloat16* ln1_w = nullptr;
    __nv_bfloat16* ln1_b = nullptr;
    __nv_bfloat16* ln2_w = nullptr;
    __nv_bfloat16* ln2_b = nullptr;
    __nv_bfloat16* ls1_g = nullptr;
    __nv_bfloat16* ls2_g = nullptr;
    __nv_bfloat16* q_w = nullptr;
    __nv_bfloat16* q_b = nullptr;
    __nv_bfloat16* k_w = nullptr;
    __nv_bfloat16* k_b = nullptr;
    __nv_bfloat16* v_w = nullptr;
    __nv_bfloat16* v_b = nullptr;
    __nv_bfloat16* o_w = nullptr;
    __nv_bfloat16* o_b = nullptr;
    __nv_bfloat16* fc1_w = nullptr;
    __nv_bfloat16* fc1_b = nullptr;
    __nv_bfloat16* fc2_w = nullptr;
    __nv_bfloat16* fc2_b = nullptr;
};

class Inkling2VisionCuda {
public:
    bool loaded = false;
    int hidden_size = 1024;
    int num_layers = 23;
    int num_heads = 16;
    int head_dim = 64;
    int inter_size = 4096;
    int patch_size = 20;
    int merge_size = 2;
    int proj_hidden = 4096;
    int text_hidden = 2304;
    int posemb_grid = 32;
    float ln_eps = 1e-5f;
    float rope_theta = 10000.0f;

    __nv_bfloat16* patch_emb_w = nullptr;
    __nv_bfloat16* pos_emb = nullptr;
    __nv_bfloat16* cls_emb = nullptr;
    __nv_bfloat16* cls_pos_emb = nullptr;
    __nv_bfloat16* ln_pre_w = nullptr;
    __nv_bfloat16* ln_pre_b = nullptr;
    std::vector<VisionLayerWeightsCuda> layers;
    __nv_bfloat16* proj_in_w = nullptr;
    __nv_bfloat16* proj_out_w = nullptr;

    std::vector<void*> allocs;

    ~Inkling2VisionCuda();
    bool try_load(SafetensorsFile& st, const InklingConfig& cfg, std::vector<uint8_t>& scratch);
    void encode_image(
        const PreprocessedImage& img,
        __nv_bfloat16* d_out_embeds,
        cublasHandle_t cublas,
        cudaStream_t stream);
};

struct Qwen4VisionLayerWeightsCuda {
    __nv_bfloat16* norm1_w = nullptr;
    __nv_bfloat16* norm1_b = nullptr;
    __nv_bfloat16* norm2_w = nullptr;
    __nv_bfloat16* norm2_b = nullptr;
    __nv_bfloat16* qkv_w = nullptr;
    __nv_bfloat16* qkv_b = nullptr;
    __nv_bfloat16* proj_w = nullptr;
    __nv_bfloat16* proj_b = nullptr;
    __nv_bfloat16* fc1_w = nullptr;
    __nv_bfloat16* fc1_b = nullptr;
    __nv_bfloat16* fc2_w = nullptr;
    __nv_bfloat16* fc2_b = nullptr;
};

class Qwen4VisionCuda {
public:
    bool loaded = false;
    int hidden_size = 1152;
    int num_layers = 27;
    int num_heads = 16;
    int head_dim = 72;
    int inter_size = 4304;
    int patch_size = 16;
    int merge_size = 2;
    int temporal_patch_size = 2;
    int in_channels = 3;
    int text_hidden = 2048;
    int posemb_grid = 48;
    float ln_eps = 1e-6f;
    float rope_theta = 10000.0f;

    __nv_bfloat16* patch_emb_w = nullptr;
    __nv_bfloat16* patch_emb_b = nullptr;
    __nv_bfloat16* pos_emb = nullptr;
    std::vector<Qwen4VisionLayerWeightsCuda> layers;
    __nv_bfloat16* merger_norm_w = nullptr;
    __nv_bfloat16* merger_norm_b = nullptr;
    __nv_bfloat16* merger_fc1_w = nullptr;
    __nv_bfloat16* merger_fc1_b = nullptr;
    __nv_bfloat16* merger_fc2_w = nullptr;
    __nv_bfloat16* merger_fc2_b = nullptr;

    std::vector<void*> allocs;

    ~Qwen4VisionCuda();
    bool try_load(SafetensorsFile& st, const Qwen4Config& cfg, std::vector<uint8_t>& scratch);
    void encode_image(
        const PreprocessedImage& img,
        __nv_bfloat16* d_out_embeds,
        cublasHandle_t cublas,
        cudaStream_t stream);
};

}
