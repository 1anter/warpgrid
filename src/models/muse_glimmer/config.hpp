#pragma once
#include "json.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct MuseGlimmerConfig {
    int vocab_size = 202048;
    int unpadded_vocab_size = 202048;
    int hidden_size = 6656;
    int intermediate_size = 19968;
    int num_hidden_layers = 52;
    int num_attention_heads = 32;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int sliding_window_size = 2048;
    int max_position_embeddings = 1048576;
    int rel_extent = 0;

    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;

    int bos_token_id = 200000;
    int eos_token_id = 200001;
    int eot_token_id = 200008;
    int pad_token_id = 200018;
    bool tie_word_embeddings = false;

    std::vector<bool> is_sliding_layer;
    std::vector<float> layer_rope_theta;

    bool is_sliding(int layer_idx) const {
        return layer_idx >= 0 && layer_idx < (int)is_sliding_layer.size() && is_sliding_layer[layer_idx];
    }

    float rope_theta_for_layer(int layer_idx) const {
        if (layer_idx >= 0 && layer_idx < (int)layer_rope_theta.size()) {
            return layer_rope_theta[layer_idx];
        }
        return is_sliding(layer_idx) ? rope_theta : 0.0f;
    }

    bool is_nope(int layer_idx) const {
        return rope_theta_for_layer(layer_idx) <= 0.0f;
    }

    int num_sliding_layers() const {
        int n = 0;
        for (bool b : is_sliding_layer) {
            if (b) ++n;
        }
        return n;
    }

    int num_full_layers() const {
        return num_hidden_layers - num_sliding_layers();
    }

    static constexpr int kDefaultSwaSlack = 8192;

    int sliding_kv_cap_for(int max_seq_len, int max_batch_tokens) const {
        return std::min(max_seq_len, sliding_window + std::max(max_batch_tokens, kDefaultSwaSlack));
    }

    int inplace_max_truncate_for(int max_seq_len, int max_batch_tokens) const {
        const int cap = sliding_kv_cap_for(max_seq_len, max_batch_tokens);
        return (cap >= max_seq_len) ? max_seq_len : std::max(0, cap - sliding_window);
    }

    static int dflash2_kv_cap_for(int df2_window) {
        return std::max(df2_window, 2048) + kDefaultSwaSlack;
    }

    static bool is_muse_glimmer_model_dir(const std::string& model_dir) {
        std::ifstream f(model_dir + "/config.json");
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (root.contains("model_type") && root["model_type"].is_string()) {
                const std::string& mt = root["model_type"].as_str();
                if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
            }
            if (root.contains("text_config") && root["text_config"].is_object() &&
                root["text_config"].contains("model_type") && root["text_config"]["model_type"].is_string()) {
                const std::string& mt = root["text_config"]["model_type"].as_str();
                if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
            }
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.is_string() && a.as_str().find("MuseGlimmer") != std::string::npos) return true;
                }
            }
        } catch (...) {
        }
        return false;
    }

    static MuseGlimmerConfig parse(const json::Value& root) {
        const auto& tc = (root.contains("text_config") && root["text_config"].is_object())
                             ? root["text_config"]
                             : root;
        MuseGlimmerConfig c;
        c.vocab_size = tc["vocab_size"].as_int(c.vocab_size);
        c.unpadded_vocab_size = c.vocab_size;
        c.hidden_size = tc["hidden_size"].as_int(c.hidden_size);
        c.intermediate_size = tc["intermediate_size"].as_int(c.intermediate_size);
        c.num_hidden_layers = tc["num_hidden_layers"].as_int(c.num_hidden_layers);
        c.num_attention_heads = tc["num_attention_heads"].as_int(c.num_attention_heads);
        c.num_key_value_heads = tc["num_key_value_heads"].as_int(c.num_key_value_heads);
        c.head_dim = tc["head_dim"].as_int(c.hidden_size / std::max(1, c.num_attention_heads));
        c.sliding_window = tc["sliding_window"].as_int(c.sliding_window);
        c.sliding_window_size = c.sliding_window;
        c.max_position_embeddings = tc["max_position_embeddings"].as_int(c.max_position_embeddings);
        c.rms_norm_eps = (float)tc["rms_norm_eps"].as_double(c.rms_norm_eps);
        c.post_norm_eps = (float)tc["post_norm_eps"].as_double(c.post_norm_eps);
        c.qk_scale_factor = (float)tc["qk_scale_factor"].as_double(c.qk_scale_factor);
        c.output_multiplier = (float)tc["output_multiplier"].as_double(c.output_multiplier);
        c.final_logit_softcapping = (float)tc["final_logit_softcapping"].as_double(c.final_logit_softcapping);
        c.bos_token_id = tc["bos_token_id"].as_int(c.bos_token_id);
        c.eos_token_id = tc["eos_token_id"].as_int(c.eos_token_id);
        c.pad_token_id = tc["pad_token_id"].as_int(c.pad_token_id);
        if (tc.contains("tie_word_embeddings") && tc["tie_word_embeddings"].is_bool()) {
            c.tie_word_embeddings = tc["tie_word_embeddings"].as_bool(false);
        }
        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            c.rope_theta = (float)tc["rope_parameters"]["rope_theta"].as_double(c.rope_theta);
        } else if (tc.contains("rope_theta")) {
            c.rope_theta = (float)tc["rope_theta"].as_double(c.rope_theta);
        }

        c.is_sliding_layer.assign(c.num_hidden_layers, false);
        if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
            const auto& arr = tc["layer_types"].arr;
            for (int i = 0; i < c.num_hidden_layers && i < (int)arr.size(); ++i) {
                c.is_sliding_layer[i] = (arr[i].as_str() == "sliding_attention");
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.is_sliding_layer[i] = ((i % 4) != 3);
            }
        }

        c.layer_rope_theta.assign(c.num_hidden_layers, 0.0f);
        if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array()) {
            const auto& arr = tc["layer_rope_theta"].arr;
            for (int i = 0; i < c.num_hidden_layers && i < (int)arr.size(); ++i) {
                c.layer_rope_theta[i] = (float)arr[i].as_double(0.0);
            }
        } else {
            for (int i = 0; i < c.num_hidden_layers; ++i) {
                c.layer_rope_theta[i] = c.is_sliding_layer[i] ? c.rope_theta : 0.0f;
            }
        }
        return c;
    }

    static MuseGlimmerConfig load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open MuseGlimmer config.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        return parse(json::parse(ss.str()));
    }
};

inline void muse_glimmer_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    if (w) {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * w[i];
    } else {
        for (int i = 0; i < dim; ++i) out[i] = x[i] * inv_rms;
    }
}

inline void muse_glimmer_centered_rmsnorm_cpu(const float* x, const float* w, float* out, int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        double v = (double)x[i];
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt((float)(ss / (double)dim) + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * (1.0f + w[i]);
    }
}

inline void muse_glimmer_normed_embedding_cpu(const float* raw_row, float* out, int dim, float eps) {
    muse_glimmer_rmsnorm_cpu(raw_row, nullptr, out, dim, eps);
}

inline void muse_glimmer_qk_norm_cpu(
    const float* q_in, const float* k_in, float* q_out, float* k_out,
    int n_q_heads, int n_kv_heads, int head_dim, float eps, float qk_scale_factor) {
    for (int h = 0; h < n_q_heads; ++h) {
        const float* src = q_in + h * head_dim;
        float* dst = q_out + h * head_dim;
        muse_glimmer_rmsnorm_cpu(src, nullptr, dst, head_dim, eps);
        for (int d = 0; d < head_dim; ++d) dst[d] *= qk_scale_factor;
    }
    for (int h = 0; h < n_kv_heads; ++h) {
        muse_glimmer_rmsnorm_cpu(k_in + h * head_dim, nullptr, k_out + h * head_dim, head_dim, eps);
    }
}

inline void muse_glimmer_attn_gate_cpu(const float* attn_out, const float* gate_in, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate_in[i]));
        out[i] = attn_out[i] * sig;
    }
}

inline void muse_glimmer_logit_softcap_cpu(float* logits, int vocab, float output_multiplier, float softcap) {
    if (softcap > 0.0f) {
        const float scale = output_multiplier / softcap;
        for (int i = 0; i < vocab; ++i) {
            logits[i] = softcap * std::tanh(logits[i] * scale);
        }
    } else if (output_multiplier != 1.0f) {
        for (int i = 0; i < vocab; ++i) {
            logits[i] *= output_multiplier;
        }
    }
}

inline int muse_glimmer_dflash2_tap_layer_idx(int target_layer_id) {
    return target_layer_id - 1;
}

inline int muse_glimmer_default_draft_k(int requested_k, int block_size) {
    const int max_k = std::max(1, block_size - 1);
    if (requested_k <= 0) return max_k;
    return std::min(requested_k, max_k);
}

inline float muse_glimmer_dflash2_embed_eps() {
    return -1.0f;
}

inline DFlash2SelectParams muse_glimmer_dflash2_resolve_select_params(
    const DFlash2SelectParams* user_sp, float output_multiplier, float target_logit_softcap) {
    DFlash2SelectParams sp{};
    sp.inv_temp = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.softcap = 0.0f;
    sp.min_p = 0.0f;
    if (!user_sp || user_sp->inv_temp <= 0.0f) {
        return sp;
    }
    sp = *user_sp;
    const float mult = (output_multiplier > 0.0f) ? output_multiplier : 1.0f;
    const float eff_cap = (sp.softcap > 0.0f) ? sp.softcap : target_logit_softcap;
    sp.inv_temp = user_sp->inv_temp * mult;
    sp.softcap = (eff_cap > 0.0f) ? (eff_cap / mult) : 0.0f;
    return sp;
}

}
