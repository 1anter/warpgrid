#pragma once
#include "json.hpp"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct Qwen4Config {
    int vocab_size = 248320;
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    float rms_norm_eps = 1e-6f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    int bos_token_id = 248044;
    int eos_token_id = 248044;
    int im_end_token_id = 248046;

    // Hyper-Connections (Qwen4MoeTextGatedResidual)
    int hc_count = 4;
    int hc_lowrank = 256;

    // Layer schedule: true = linear_attention (Gated DeltaNet), false = full_attention (QSA)
    std::vector<bool> is_linear_layer;

    // Gated DeltaNet (linear_attention)
    int linear_conv_kernel_dim = 4;
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    std::string output_gate_type = "sigmoid";

    // Full Attention + QSA Indexer
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    int rotary_dim = 64; // head_dim * partial_rotary_factor

    int indexer_budget = 2048;
    int indexer_compress_ratio = 4;
    int indexer_head_dim = 128;
    int indexer_kv_heads = 1;
    int indexer_n_heads = 4;

    // MoE
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Per-Layer N-gram Embedding (PLE)
    std::vector<int> ple_layer_ids; // 1-indexed in config.json (e.g. [2] -> layer_idx = 1)
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 10000000;
    int make_ngram_vocab_size_divisible_by = 512;
    int split_ngram_parts = 128;
    int seed = 1234;

    // MTP
    int mtp_num_hidden_layers = 1;
    bool mtp_hybrid = true;

    bool has_vision = false;
    int vision_depth = 27;
    int vision_hidden_size = 1152;
    int vision_intermediate_size = 4304;
    int vision_num_heads = 16;
    int vision_in_channels = 3;
    int vision_patch_size = 16;
    int vision_spatial_merge_size = 2;
    int vision_temporal_patch_size = 2;
    int vision_num_position_embeddings = 2304;
    int vision_out_hidden_size = 2048;
    float vision_layer_norm_eps = 1e-6f;
    float vision_rope_theta = 10000.0f;
    int image_token_id = 248056;
    int vision_start_token_id = 248053;
    int vision_end_token_id = 248054;

    // Compatibility fields for OpenAIServer<ModelT>
    int unpadded_vocab_size = 248320;
    int sliding_window_size = 2048;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    bool is_linear(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < (int)is_linear_layer.size() && is_linear_layer[layer_idx];
    }

    int ple_index_for_layer(int layer_idx) const {
        for (size_t i = 0; i < ple_layer_ids.size(); ++i) {
            if (ple_layer_ids[i] == layer_idx + 1) return (int)i;
        }
        return -1;
    }

    int num_linear_layers() const {
        int n = 0;
        for (bool b : is_linear_layer) if (b) ++n;
        return n;
    }

    int num_full_layers() const {
        return num_hidden_layers - num_linear_layers();
    }

    static bool is_prime(int64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2) {
            if (v % d == 0) return false;
        }
        return true;
    }

    static int64_t find_nth_prime_after(int64_t start, int count) {
        int64_t p = start;
        for (int i = 0; i < count; ++i) {
            ++p;
            while (!is_prime(p)) ++p;
        }
        return p;
    }

    static bool is_qwen4_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (root.contains("model_type") && root["model_type"].is_string()) {
                const std::string& mt = root["model_type"].as_str();
                if (mt == "qwen4_moe" || mt == "qwen4_moe_text") return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str().find("Qwen4Moe") != std::string::npos) return true;
                }
            }
        } catch (...) {}
        return false;
    }

    static Qwen4Config load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open Qwen4 config.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());
        const auto& tc = root.contains("text_config") ? root["text_config"] : root;

        Qwen4Config c;
        c.vocab_size = tc["vocab_size"].as_int(c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = tc["hidden_size"].as_int(c.hidden_size);
        c.num_hidden_layers = tc["num_hidden_layers"].as_int(c.num_hidden_layers);
        c.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(c.rms_norm_eps);
        c.max_position_embeddings = tc["max_position_embeddings"].as_int(c.max_position_embeddings);
        if (tc.contains("tie_word_embeddings")) c.tie_word_embeddings = tc["tie_word_embeddings"].as_bool(false);
        if (tc.contains("bos_token_id")) c.bos_token_id = tc["bos_token_id"].as_int(c.bos_token_id);
        if (tc.contains("eos_token_id")) {
            if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].arr.empty())
                c.eos_token_id = tc["eos_token_id"].arr[0].as_int(c.eos_token_id);
            else
                c.eos_token_id = tc["eos_token_id"].as_int(c.eos_token_id);
        }

        c.hc_count = tc["hc_count"].as_int(c.hc_count);
        c.hc_lowrank = tc["hc_lowrank"].as_int(c.hc_lowrank);

        c.is_linear_layer.assign(c.num_hidden_layers, false);
        if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
            for (int i = 0; i < c.num_hidden_layers && i < (int)tc["layer_types"].arr.size(); ++i) {
                c.is_linear_layer[i] = (tc["layer_types"].arr[i].as_str() == "linear_attention");
            }
        } else {
            int interval = tc.contains("full_attention_interval") ? tc["full_attention_interval"].as_int(4) : 4;
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.is_linear_layer[i] = ((i + 1) % interval != 0);
            }
        }

        c.linear_conv_kernel_dim = tc["linear_conv_kernel_dim"].as_int(c.linear_conv_kernel_dim);
        c.linear_num_key_heads = tc["linear_num_key_heads"].as_int(c.linear_num_key_heads);
        c.linear_key_head_dim = tc["linear_key_head_dim"].as_int(c.linear_key_head_dim);
        c.linear_num_value_heads = tc["linear_num_value_heads"].as_int(c.linear_num_value_heads);
        c.linear_value_head_dim = tc["linear_value_head_dim"].as_int(c.linear_value_head_dim);
        if (tc.contains("output_gate_type") && tc["output_gate_type"].is_string()) {
            c.output_gate_type = tc["output_gate_type"].as_str();
        }

        c.num_attention_heads = tc["num_attention_heads"].as_int(c.num_attention_heads);
        c.num_key_value_heads = tc["num_key_value_heads"].as_int(c.num_key_value_heads);
        c.head_dim = tc["head_dim"].as_int(c.head_dim);
        c.partial_rotary_factor = (float)tc["partial_rotary_factor"].as_double(c.partial_rotary_factor);
        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            c.rope_theta = (float)rp["rope_theta"].as_double(c.rope_theta);
            c.partial_rotary_factor = (float)rp["partial_rotary_factor"].as_double(c.partial_rotary_factor);
        } else if (tc.contains("rope_theta")) {
            c.rope_theta = (float)tc["rope_theta"].as_double(c.rope_theta);
        }
        c.rotary_dim = (int)std::round((double)c.head_dim * (double)c.partial_rotary_factor);

        c.indexer_budget = tc["indexer_budget"].as_int(c.indexer_budget);
        c.indexer_compress_ratio = tc["indexer_compress_ratio"].as_int(c.indexer_compress_ratio);
        c.indexer_head_dim = tc["indexer_head_dim"].as_int(c.indexer_head_dim);
        c.indexer_kv_heads = tc["indexer_kv_heads"].as_int(c.indexer_kv_heads);
        c.indexer_n_heads = tc["indexer_n_heads"].as_int(c.indexer_n_heads);

        c.num_experts = tc["num_experts"].as_int(c.num_experts);
        c.num_experts_per_tok = tc["num_experts_per_tok"].as_int(c.num_experts_per_tok);
        c.moe_intermediate_size = tc["moe_intermediate_size"].as_int(c.moe_intermediate_size);
        c.shared_expert_intermediate_size = tc["shared_expert_intermediate_size"].as_int(c.shared_expert_intermediate_size);
        if (tc.contains("norm_topk_prob")) c.norm_topk_prob = tc["norm_topk_prob"].as_bool(true);

        if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
            for (const auto& x : tc["ple_layer_ids"].arr) {
                c.ple_layer_ids.push_back(x.as_int());
            }
        }
        c.ple_embed_dim = tc["ple_embed_dim"].as_int(c.ple_embed_dim);
        c.ple_conv_kernel_size = tc["ple_conv_kernel_size"].as_int(c.ple_conv_kernel_size);
        c.ngram_size = tc["ngram_size"].as_int(c.ngram_size);
        c.heads_per_ngram = tc["heads_per_ngram"].as_int(c.heads_per_ngram);
        if (tc.contains("ngram_vocab_size_base")) {
            c.ngram_vocab_size_base = tc["ngram_vocab_size_base"].as_i64(c.ngram_vocab_size_base);
        }
        c.make_ngram_vocab_size_divisible_by = tc["make_ngram_vocab_size_divisible_by"].as_int(c.make_ngram_vocab_size_divisible_by);
        c.split_ngram_parts = tc["split_ngram_parts"].as_int(c.split_ngram_parts);
        if (tc.contains("seed")) c.seed = tc["seed"].as_int(c.seed);

        c.mtp_num_hidden_layers = tc["mtp_num_hidden_layers"].as_int(c.mtp_num_hidden_layers);

        if (root.contains("image_token_id")) c.image_token_id = root["image_token_id"].as_int(c.image_token_id);
        if (root.contains("vision_start_token_id")) c.vision_start_token_id = root["vision_start_token_id"].as_int(c.vision_start_token_id);
        if (root.contains("vision_end_token_id")) c.vision_end_token_id = root["vision_end_token_id"].as_int(c.vision_end_token_id);
        bool lm_only = root.contains("language_model_only") && root["language_model_only"].as_bool(false);
        if (!lm_only && root.contains("vision_config") && root["vision_config"].is_object()) {
            const auto& vc = root["vision_config"];
            c.has_vision = true;
            c.vision_depth = vc["depth"].as_int(c.vision_depth);
            c.vision_hidden_size = vc["hidden_size"].as_int(c.vision_hidden_size);
            c.vision_intermediate_size = vc["intermediate_size"].as_int(c.vision_intermediate_size);
            c.vision_num_heads = vc["num_heads"].as_int(c.vision_num_heads);
            c.vision_in_channels = vc["in_channels"].as_int(c.vision_in_channels);
            c.vision_patch_size = vc["patch_size"].as_int(c.vision_patch_size);
            c.vision_spatial_merge_size = vc["spatial_merge_size"].as_int(c.vision_spatial_merge_size);
            c.vision_temporal_patch_size = vc["temporal_patch_size"].as_int(c.vision_temporal_patch_size);
            c.vision_num_position_embeddings = vc["num_position_embeddings"].as_int(c.vision_num_position_embeddings);
            c.vision_out_hidden_size = vc["out_hidden_size"].as_int(c.vision_out_hidden_size);
            if (vc.contains("layer_norm_eps")) {
                c.vision_layer_norm_eps = (float)vc["layer_norm_eps"].as_double(c.vision_layer_norm_eps);
            }
        }
        return c;
    }
};

} // namespace ink
