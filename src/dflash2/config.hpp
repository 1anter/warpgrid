#pragma once
#include "json.hpp"
#include "sampling.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct DFlash2Config {
    int num_layers = 5;
    int hidden_size = 3072;
    int num_heads = 24;
    int num_kv_heads = 8;
    int head_dim = 128;
    int intermediate_size = 12288;
    int vocab_size = 262144;
    int draft_vocab_size = 262144;
    int block_size = 16;
    int mask_token_id = 999;
    int conv_kernel_size = 4;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 32;
    int sliding_window = 4096;
    bool use_sliding_window = true;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    std::string tap_mode = "block_readout";
    std::vector<int> target_layer_ids = {0, 10, 19, 29, 39};
    std::vector<bool> layer_is_sliding;
    std::vector<bool> layer_use_rope;
    bool has_dynamic_conv = true;
    bool has_candidate_selector = true;

    static DFlash2Config nemochonk_defaults() {
        return DFlash2Config{};
    }

    static DFlash2Config qwen4_defaults() {
        DFlash2Config d;
        d.num_layers = 5;
        d.hidden_size = 2048;
        d.num_heads = 16;
        d.num_kv_heads = 2;
        d.head_dim = 128;
        d.intermediate_size = 6144;
        d.vocab_size = 248320;
        d.draft_vocab_size = 65536;
        d.block_size = 8;
        d.mask_token_id = 248077;
        d.conv_kernel_size = 2;
        d.conv_group_size = 16;
        d.selector_rank = 256;
        d.selector_top_k = 16;
        d.sliding_window = 2048;
        d.use_sliding_window = true;
        d.rms_norm_eps = 1e-6f;
        d.rope_theta = 10000000.0f;
        d.tap_mode = "attn_hc_pre_mix";
        d.target_layer_ids = {19, 23, 27, 31, 35};
        return d;
    }

    static DFlash2Config muse_glimmer_defaults() {
        DFlash2Config d;
        d.num_layers = 5;
        d.hidden_size = 6656;
        d.num_heads = 32;
        d.num_kv_heads = 8;
        d.head_dim = 128;
        d.intermediate_size = 19968;
        d.vocab_size = 202048;
        d.draft_vocab_size = 65536;
        d.block_size = 16;
        d.mask_token_id = 201818;
        d.conv_kernel_size = 2;
        d.conv_group_size = 16;
        d.selector_rank = 256;
        d.selector_top_k = 16;
        d.sliding_window = 2048;
        d.use_sliding_window = true;
        d.rms_norm_eps = 1e-5f;
        d.rope_theta = 500000.0f;
        d.tap_mode = "hidden_states";
        d.target_layer_ids = {1, 13, 25, 37, 49};
        return d;
    }

    int dyn_conv_dim() const {
        if (!has_dynamic_conv || conv_kernel_size <= 0) return 0;
        return 2 * conv_kernel_size * (hidden_size / std::max(1, conv_group_size));
    }

    int tap_slot_for_block(int block_idx) const {
        for (size_t i = 0; i < target_layer_ids.size(); ++i) {
            if (target_layer_ids[i] == block_idx) return (int)i;
        }
        return -1;
    }

    bool layer_uses_rope(int layer_idx) const {
        if (layer_idx < 0 || layer_idx >= (int)layer_use_rope.size()) return true;
        return layer_use_rope[(size_t)layer_idx];
    }

    int layer_window(int layer_idx) const {
        if (!use_sliding_window || sliding_window <= 0) return 0;
        if (layer_idx >= 0 && layer_idx < (int)layer_is_sliding.size()) {
            return layer_is_sliding[(size_t)layer_idx] ? sliding_window : 0;
        }
        return sliding_window;
    }

    bool has_full_attention_layer() const {
        for (int l = 0; l < num_layers; ++l) {
            if (layer_window(l) == 0) return true;
        }
        return false;
    }

    static DFlash2Config from_json(const json::Value& root, const DFlash2Config& defaults = nemochonk_defaults()) {
        DFlash2Config c = defaults;
        c.num_layers = root["num_hidden_layers"].as_int(defaults.num_layers);
        c.hidden_size = root["hidden_size"].as_int(defaults.hidden_size);
        c.num_heads = root["num_attention_heads"].as_int(defaults.num_heads);
        c.num_kv_heads = root["num_key_value_heads"].as_int(defaults.num_kv_heads);
        c.head_dim = root["head_dim"].as_int(defaults.head_dim);
        c.intermediate_size = root["intermediate_size"].as_int(defaults.intermediate_size);
        c.vocab_size = root["vocab_size"].as_int(defaults.vocab_size);
        c.draft_vocab_size = root["draft_vocab_size"].as_int(c.vocab_size);
        c.sliding_window = root["sliding_window"].as_int(defaults.sliding_window);
        c.use_sliding_window = root.contains("use_sliding_window")
            ? root["use_sliding_window"].as_bool(defaults.use_sliding_window)
            : (c.sliding_window > 0);
        c.rms_norm_eps = (float)root["rms_norm_eps"].as_double(defaults.rms_norm_eps);
        if (root.contains("rope_parameters") && root["rope_parameters"].is_object()) {
            c.rope_theta = (float)root["rope_parameters"]["rope_theta"].as_double(defaults.rope_theta);
        } else {
            c.rope_theta = (float)root["rope_theta"].as_double(defaults.rope_theta);
        }
        if (root.contains("dflash_config") && root["dflash_config"].is_object()) {
            const auto& dc = root["dflash_config"];
            c.block_size = std::clamp(dc["block_size"].as_int(defaults.block_size), 2, 16);
            c.mask_token_id = dc["mask_token_id"].as_int(defaults.mask_token_id);
            const int raw_conv_k = dc["conv_kernel_size"].as_int(defaults.conv_kernel_size);
            if (raw_conv_k <= 0) {
                c.conv_kernel_size = 0;
                c.has_dynamic_conv = false;
            } else {
                c.conv_kernel_size = std::clamp(raw_conv_k, 1, 8);
                c.has_dynamic_conv = true;
            }
            c.conv_group_size = std::max(1, dc["conv_group_size"].as_int(defaults.conv_group_size));
            const int raw_sel_rank = dc["selector_rank"].as_int(defaults.selector_rank);
            if (raw_sel_rank <= 0) {
                c.selector_rank = 0;
                c.has_candidate_selector = false;
            } else {
                c.selector_rank = raw_sel_rank;
                c.has_candidate_selector = true;
            }
            c.selector_top_k = std::clamp(dc["selector_top_k"].as_int(defaults.selector_top_k), 1, 64);
            if (dc.contains("tap_mode") && dc["tap_mode"].is_string()) {
                c.tap_mode = dc["tap_mode"].as_str();
            }
            if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() && !dc["target_layer_ids"].arr.empty()) {
                c.target_layer_ids.clear();
                for (const auto& v : dc["target_layer_ids"].arr) {
                    c.target_layer_ids.push_back(v.as_int());
                }
            }
        }
        c.layer_is_sliding.assign((size_t)c.num_layers, c.use_sliding_window && c.sliding_window > 0);
        if (root.contains("layer_types") && root["layer_types"].is_array()) {
            for (size_t i = 0; i < root["layer_types"].arr.size() && i < c.layer_is_sliding.size(); ++i) {
                const std::string lt = root["layer_types"].arr[i].as_str();
                if (lt == "full_attention") c.layer_is_sliding[i] = false;
                else if (lt == "sliding_attention") c.layer_is_sliding[i] = true;
            }
        }
        c.layer_use_rope.assign((size_t)c.num_layers, true);
        if (root.contains("no_rope_layers") && root["no_rope_layers"].is_array()) {
            for (const auto& v : root["no_rope_layers"].arr) {
                int idx = v.as_int(-1);
                if (idx >= 0 && idx < c.num_layers) {
                    c.layer_use_rope[(size_t)idx] = false;
                }
            }
        }
        return c;
    }

    static bool is_dflash2_dir(const std::string& df2_dir) {
        if (df2_dir.empty()) return false;
        std::error_code ec;
        const std::string path = df2_dir + "/config.json";
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        try {
            auto root = json::parse(ss.str());
            if (!root.is_object()) return false;
            if (root.contains("dflash_config") && root["dflash_config"].is_object()) return true;
            if (root.contains("architectures") && root["architectures"].is_array()) {
                for (const auto& a : root["architectures"].arr) {
                    if (a.as_str() == "DFlash2DraftModel") return true;
                }
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    static DFlash2Config load_from_dir(const std::string& df2_dir, const DFlash2Config& defaults = nemochonk_defaults()) {
        std::ifstream f(df2_dir + "/config.json");
        if (!f) throw std::runtime_error("Cannot open DFlash2 config.json: " + df2_dir);
        std::stringstream ss;
        ss << f.rdbuf();
        return from_json(json::parse(ss.str()), defaults);
    }
};

inline int dflash2_hot_vocab_size(int target_vocab_size, int requested_hot_vocab) {
    if (requested_hot_vocab <= 0 || requested_hot_vocab >= target_vocab_size) return target_vocab_size;
    return requested_hot_vocab;
}

inline int dflash2_tp_hot_vocab_size(int target_vocab_size, int vocab_local, int requested_hot_vocab) {
    const int cap = std::min(target_vocab_size, std::max(1, vocab_local));
    if (requested_hot_vocab <= 0 || requested_hot_vocab >= cap) return cap;
    return requested_hot_vocab;
}

inline int dflash2_kv_cap(bool is_sliding, int sliding_window, int max_seq_len) {
    const int seq_cap = std::max(1, max_seq_len);
    if (is_sliding && sliding_window > 0) {
        return std::min(seq_cap, sliding_window + 8192);
    }
    return std::min(seq_cap, 65536);
}

inline int dflash2_server_swa_window(const DFlash2Config& cfg) {
    if (cfg.has_full_attention_layer()) return 0;
    return cfg.use_sliding_window ? cfg.sliding_window : 0;
}

inline int dflash2_default_draft_k(int block_size, int requested_k, bool bench_mode) {
    (void)bench_mode;
    const int max_k = std::max(1, block_size - 1);
    if (requested_k > 0) return std::min(requested_k, max_k);
    return std::min(3, max_k);
}

inline std::vector<int32_t> dflash2_build_simple_hot_vocab_map(int vocab_size, int hot_size, int special_start) {
    const int n_hot = std::min(hot_size, vocab_size);
    std::vector<int32_t> ids;
    ids.reserve((size_t)n_hot);
    const int sp_lo = std::max(0, std::min(special_start, vocab_size));
    const int n_sp = vocab_size - sp_lo;
    const int n_base = std::max(0, std::min(sp_lo, n_hot - n_sp));
    for (int i = 0; i < n_base; ++i) ids.push_back(i);
    for (int i = sp_lo; i < vocab_size && (int)ids.size() < n_hot; ++i) ids.push_back(i);
    return ids;
}

struct DFlash2TpPlan {
    int tp_size = 1;
    int tp_rank = 0;
    int n_q_heads_start = 0;
    int n_q_heads_local = 0;
    int n_kv_heads_start = 0;
    int n_kv_heads_local = 0;
    int inter_start = 0;
    int inter_local = 0;
    int q_dim_start = 0;
    int q_dim_local = 0;
    int kv_dim_start = 0;
    int kv_dim_local = 0;

    static DFlash2TpPlan make(const DFlash2Config& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) {
            throw std::runtime_error("DFlash2TpPlan: tp_size must be >= 1");
        }
        if (tp_rank < 0 || tp_rank >= tp_size) {
            throw std::runtime_error("DFlash2TpPlan: tp_rank out of range");
        }
        if (cfg.num_heads <= 0 || (cfg.num_heads % tp_size) != 0) {
            throw std::runtime_error("DFlash2TpPlan: num_heads not divisible by tp_size");
        }
        if (cfg.num_kv_heads <= 0 || (cfg.num_kv_heads % tp_size) != 0) {
            throw std::runtime_error("DFlash2TpPlan: num_kv_heads not divisible by tp_size");
        }
        if ((cfg.num_heads % cfg.num_kv_heads) != 0) {
            throw std::runtime_error("DFlash2TpPlan: num_heads not divisible by num_kv_heads");
        }
        if (cfg.intermediate_size <= 0 || (cfg.intermediate_size % tp_size) != 0) {
            throw std::runtime_error("DFlash2TpPlan: intermediate_size not divisible by tp_size");
        }
        if (cfg.head_dim <= 0) {
            throw std::runtime_error("DFlash2TpPlan: head_dim must be > 0");
        }
        DFlash2TpPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        p.n_q_heads_local = cfg.num_heads / tp_size;
        p.n_q_heads_start = tp_rank * p.n_q_heads_local;
        p.n_kv_heads_local = cfg.num_kv_heads / tp_size;
        p.n_kv_heads_start = tp_rank * p.n_kv_heads_local;
        p.inter_local = cfg.intermediate_size / tp_size;
        p.inter_start = tp_rank * p.inter_local;
        p.q_dim_local = p.n_q_heads_local * cfg.head_dim;
        p.q_dim_start = p.n_q_heads_start * cfg.head_dim;
        p.kv_dim_local = p.n_kv_heads_local * cfg.head_dim;
        p.kv_dim_start = p.n_kv_heads_start * cfg.head_dim;
        return p;
    }
};

inline void dflash2_merge_distributed_topk_host(
    const float* all_rank_vals,
    const int32_t* all_rank_ids,
    int tp_size,
    int M,
    int K,
    float* out_vals,
    int32_t* out_ids) {
    if (tp_size <= 0 || M <= 0 || K <= 0 || !all_rank_vals || !all_rank_ids || !out_vals || !out_ids) return;
    struct Cand {
        float v;
        int32_t id;
    };
    std::vector<Cand> cands((size_t)tp_size * (size_t)K);
    for (int m = 0; m < M; ++m) {
        size_t idx = 0;
        for (int r = 0; r < tp_size; ++r) {
            const size_t base = ((size_t)r * (size_t)M + (size_t)m) * (size_t)K;
            for (int k = 0; k < K; ++k) {
                cands[idx++] = {all_rank_vals[base + (size_t)k], all_rank_ids[base + (size_t)k]};
            }
        }
        std::partial_sort(
            cands.begin(),
            cands.begin() + K,
            cands.end(),
            [](const Cand& a, const Cand& b) {
                if (a.v != b.v) return a.v > b.v;
                return a.id < b.id;
            });
        for (int k = 0; k < K; ++k) {
            out_vals[(size_t)m * (size_t)K + (size_t)k] = cands[(size_t)k].v;
            out_ids[(size_t)m * (size_t)K + (size_t)k] = cands[(size_t)k].id;
        }
    }
}

inline double dflash2_keyed_uniform01_host(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    uint64_t h = x ^ (x >> 31);
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

inline void dflash2_select_path_host(
    int32_t anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const uint16_t* h_sel_bf16,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int nd,
    int sel_rank,
    int top_k,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    std::vector<float>* scratch_pv = nullptr,
    const DFlash2SelectParams* sel_params = nullptr) {
    auto bf16_f32 = [](uint16_t bits) -> float {
        uint32_t u = (uint32_t)bits << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    const bool use_selector = (sel_rank > 0 && h_sel_bf16 != nullptr && pred_cb_bf16 != nullptr && succ_cb_bf16 != nullptr);
    std::vector<float> local_pv;
    std::vector<float>& pv = scratch_pv ? *scratch_pv : local_pv;
    if (use_selector && (int)pv.size() < sel_rank) {
        pv.resize((size_t)sel_rank);
    }
    const int cand_k = std::max(1, top_k);
    std::vector<float> scores((size_t)cand_k, 0.0f);
    std::vector<int32_t> cids((size_t)cand_k, 0);

    const float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    const float top_p = sel_params ? sel_params->top_p : 1.0f;
    const int32_t sp_top_k = sel_params ? sel_params->top_k : 0;
    const float min_p = sel_params ? sel_params->min_p : 0.0f;
    const float softcap = sel_params ? sel_params->softcap : 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_keyed = sel_params && (sel_params->use_keyed_coupling != 0);
    const uint64_t keyed_seed = sel_params ? sel_params->keyed_seed : 0ULL;
    const uint32_t keyed_base_pos = sel_params ? sel_params->keyed_base_pos : 0u;

    int32_t pred_tok = anchor_tok;
    for (int pos = 0; pos < nd; ++pos) {
        const float* tv = top_vals + (size_t)pos * (size_t)cand_k;
        const int32_t* ti = top_ids + (size_t)pos * (size_t)cand_k;
        if (use_selector) {
            const uint16_t* pr = pred_cb_bf16 + (size_t)pred_tok * (size_t)sel_rank;
            const uint16_t* hr = h_sel_bf16 + (size_t)pos * (size_t)sel_rank;
            for (int r = 0; r < sel_rank; ++r) {
                pv[(size_t)r] = bf16_f32(pr[r]) * bf16_f32(hr[r]);
            }
            for (int k = 0; k < cand_k; ++k) {
                const uint16_t* sr = succ_cb_bf16 + (size_t)ti[k] * (size_t)sel_rank;
                float corr = 0.0f;
                for (int r = 0; r < sel_rank; ++r) {
                    corr += pv[(size_t)r] * bf16_f32(sr[r]);
                }
                float raw = tv[k] + corr;
                scores[(size_t)k] = (softcap > 0.0f) ? (std::tanh(raw * inv_cap) * softcap) : raw;
                cids[(size_t)k] = ti[k];
            }
        } else {
            for (int k = 0; k < cand_k; ++k) {
                float raw = tv[k];
                scores[(size_t)k] = (softcap > 0.0f) ? (std::tanh(raw * inv_cap) * softcap) : raw;
                cids[(size_t)k] = ti[k];
            }
        }

        float pre_conf = 0.0f;
        if (out_q) {
            float pre_max = scores[0];
            for (int k = 1; k < cand_k; ++k) {
                if (scores[(size_t)k] > pre_max) pre_max = scores[(size_t)k];
            }
            const float conf_scale = (inv_temp > 0.0f) ? inv_temp : 1.0f;
            float pre_sum = 0.0f;
            for (int k = 0; k < cand_k; ++k) {
                pre_sum += std::exp((scores[(size_t)k] - pre_max) * conf_scale);
            }
            pre_conf = (pre_sum > 0.0f) ? (1.0f / pre_sum) : 0.0f;
        }

        if (inv_temp <= 0.0f) {
            float best_s = scores[0];
            int32_t best_tok = cids[0];
            for (int k = 1; k < cand_k; ++k) {
                if (scores[(size_t)k] > best_s || (scores[(size_t)k] == best_s && cids[(size_t)k] < best_tok)) {
                    best_s = scores[(size_t)k];
                    best_tok = cids[(size_t)k];
                }
            }
            out_drafts[pos] = best_tok;
            if (out_q) {
                out_q[pos].count = 1;
                out_q[pos].ids[0] = best_tok;
                out_q[pos].probs[0] = 1.0f;
                out_q[pos].pre_conf = pre_conf;
            }
            pred_tok = best_tok;
            continue;
        }

        for (int i = 1; i < cand_k; ++i) {
            float kv = scores[(size_t)i];
            int32_t ki = cids[(size_t)i];
            int j = i - 1;
            while (j >= 0 && (scores[(size_t)j] < kv || (scores[(size_t)j] == kv && cids[(size_t)j] > ki))) {
                scores[(size_t)(j + 1)] = scores[(size_t)j];
                cids[(size_t)(j + 1)] = cids[(size_t)j];
                --j;
            }
            scores[(size_t)(j + 1)] = kv;
            cids[(size_t)(j + 1)] = ki;
        }

        int keep = std::min(cand_k, 16);
        if (sp_top_k > 0 && sp_top_k < keep) keep = sp_top_k;
        const float max_s = scores[0];
        float sum_w = 0.0f;
        for (int k = 0; k < keep; ++k) {
            scores[(size_t)k] = std::exp((scores[(size_t)k] - max_s) * inv_temp);
            sum_w += scores[(size_t)k];
        }
        if (min_p > 0.0f && keep > 1) {
            const float thresh = std::min(1.0f, min_p) * scores[0];
            int cut = 1;
            for (int k = 1; k < keep; ++k) {
                if (scores[(size_t)k] >= thresh) cut = k + 1;
                else break;
            }
            keep = cut;
            sum_w = 0.0f;
            for (int k = 0; k < keep; ++k) sum_w += scores[(size_t)k];
        }
        if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
            float cum = 0.0f;
            int cut = keep;
            for (int k = 0; k < keep; ++k) {
                cum += scores[(size_t)k] / sum_w;
                if (cum >= top_p) {
                    cut = k + 1;
                    break;
                }
            }
            keep = cut;
            sum_w = 0.0f;
            for (int k = 0; k < keep; ++k) sum_w += scores[(size_t)k];
        }

        const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
        int32_t chosen = cids[(size_t)(keep - 1)];
        if (use_keyed) {
            double best_g = -1e300;
            bool found = false;
            for (int k = 0; k < keep; ++k) {
                float p = scores[(size_t)k] * inv_sum;
                if (out_q) {
                    out_q[pos].probs[k] = p;
                    out_q[pos].ids[k] = cids[(size_t)k];
                }
                if (p > 0.0f) {
                    double uk = dflash2_keyed_uniform01_host(
                        keyed_seed, keyed_base_pos + static_cast<uint32_t>(pos), static_cast<uint32_t>(cids[(size_t)k]));
                    double g = std::log(static_cast<double>(p)) - std::log(-std::log(uk));
                    if (!found || g > best_g || (g == best_g && cids[(size_t)k] < chosen)) {
                        best_g = g;
                        chosen = cids[(size_t)k];
                        found = true;
                    }
                }
            }
        } else {
            const float u = (pos < 16) ? sel_params->u[pos] : 0.5f;
            float acc = 0.0f;
            bool picked = false;
            for (int k = 0; k < keep; ++k) {
                float p = scores[(size_t)k] * inv_sum;
                if (out_q) {
                    out_q[pos].probs[k] = p;
                    out_q[pos].ids[k] = cids[(size_t)k];
                }
                acc += p;
                if (!picked && u < acc) {
                    chosen = cids[(size_t)k];
                    picked = true;
                }
            }
        }
        if (out_q) {
            out_q[pos].count = keep;
            out_q[pos].pre_conf = pre_conf;
        }
        out_drafts[pos] = chosen;
        pred_tok = chosen;
    }
}

inline void dflash2_select_path_hot_host(
    int32_t anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const int32_t* hot_vocab_map,
    int hot_vocab_size,
    const uint16_t* h_sel_bf16,
    const uint16_t* pred_cb_bf16,
    const uint16_t* succ_cb_bf16,
    int nd,
    int num_draft,
    int sel_rank,
    int top_k,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    std::vector<float>* scratch_pv = nullptr,
    const DFlash2SelectParams* sel_params = nullptr) {
    const int eff_nd = std::max(0, std::min(nd, num_draft));
    const int cand_k = std::max(1, top_k);
    if (eff_nd > 0) {
        if (hot_vocab_map != nullptr && hot_vocab_size > 0) {
            const size_t total = static_cast<size_t>(eff_nd) * static_cast<size_t>(cand_k);
            std::vector<int32_t> mapped_ids(total, 0);
            for (size_t i = 0; i < total; ++i) {
                const int32_t raw_id = top_ids[i];
                mapped_ids[i] = (raw_id >= 0 && raw_id < hot_vocab_size) ? hot_vocab_map[raw_id] : 0;
            }
            dflash2_select_path_host(
                anchor_tok, top_vals, mapped_ids.data(), h_sel_bf16, pred_cb_bf16, succ_cb_bf16,
                eff_nd, sel_rank, cand_k, out_drafts, out_q, scratch_pv, sel_params);
        } else {
            dflash2_select_path_host(
                anchor_tok, top_vals, top_ids, h_sel_bf16, pred_cb_bf16, succ_cb_bf16,
                eff_nd, sel_rank, cand_k, out_drafts, out_q, scratch_pv, sel_params);
        }
    }
    for (int pos = eff_nd; pos < num_draft; ++pos) {
        out_drafts[pos] = anchor_tok;
        if (out_q) {
            out_q[pos].count = 1;
            out_q[pos].ids[0] = anchor_tok;
            out_q[pos].probs[0] = 1.0f;
            out_q[pos].pre_conf = 0.0f;
        }
    }
}

}
