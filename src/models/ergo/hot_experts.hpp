#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace ink {

struct ErgoHotExpertProfile {
    int num_moe_layers = 0;
    int num_experts = 0;
    std::vector<uint64_t> counts;

    ErgoHotExpertProfile() = default;
    ErgoHotExpertProfile(int layers, int experts)
        : num_moe_layers(layers), num_experts(experts),
          counts((size_t)std::max(0, layers) * (size_t)std::max(0, experts), 0ULL) {}

    void reset(int layers, int experts) {
        num_moe_layers = layers;
        num_experts = experts;
        counts.assign((size_t)std::max(0, layers) * (size_t)std::max(0, experts), 0ULL);
    }

    bool empty() const {
        return num_moe_layers <= 0 || num_experts <= 0 || counts.empty();
    }

    void record(int moe_layer, const int32_t* expert_ids, int n) {
        if (moe_layer < 0 || moe_layer >= num_moe_layers || !expert_ids || n <= 0) return;
        size_t base = (size_t)moe_layer * (size_t)num_experts;
        for (int i = 0; i < n; ++i) {
            int e = expert_ids[i];
            if (e >= 0 && e < num_experts) {
                counts[base + (size_t)e] += 1ULL;
            }
        }
    }

    uint64_t count(int moe_layer, int expert) const {
        if (moe_layer < 0 || moe_layer >= num_moe_layers || expert < 0 || expert >= num_experts) return 0ULL;
        return counts[(size_t)moe_layer * (size_t)num_experts + (size_t)expert];
    }

    bool layer_has_counts(int moe_layer) const {
        if (moe_layer < 0 || moe_layer >= num_moe_layers) return false;
        size_t base = (size_t)moe_layer * (size_t)num_experts;
        for (int e = 0; e < num_experts; ++e) {
            if (counts[base + (size_t)e] > 0ULL) return true;
        }
        return false;
    }

    static std::vector<int> select_vram_order(
        int moe_layer, int n_experts,
        const ErgoHotExpertProfile* prof,
        const float* router_bias,
        const uint32_t* expert_bpb_weights = nullptr)
    {
        std::vector<int> order(std::max(0, n_experts));
        std::iota(order.begin(), order.end(), 0);
        const bool use_prof = prof && prof->num_experts == n_experts && prof->layer_has_counts(moe_layer);
        if (!use_prof && !router_bias && !expert_bpb_weights) {
            return order;
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (use_prof) {
                uint64_t ca = prof->count(moe_layer, a);
                uint64_t cb = prof->count(moe_layer, b);
                if (ca != cb) return ca > cb;
            }
            if (router_bias) {
                if (router_bias[a] != router_bias[b]) return router_bias[a] > router_bias[b];
            }
            if (expert_bpb_weights) {
                if (expert_bpb_weights[a] != expert_bpb_weights[b]) {
                    return expert_bpb_weights[a] > expert_bpb_weights[b];
                }
            }
            return a < b;
        });
        return order;
    }

    bool save_json(const std::string& path) const {
        if (empty() || path.empty()) return false;
        const std::string tmp = path + ".tmp";
        std::ofstream out(tmp, std::ios::out | std::ios::trunc);
        if (!out.is_open()) return false;
        out << "{\"num_moe_layers\":" << num_moe_layers
            << ",\"num_experts\":" << num_experts
            << ",\"layers\":[";
        for (int l = 0; l < num_moe_layers; ++l) {
            if (l > 0) out << ',';
            out << '[';
            size_t base = (size_t)l * (size_t)num_experts;
            for (int e = 0; e < num_experts; ++e) {
                if (e > 0) out << ',';
                out << counts[base + (size_t)e];
            }
            out << ']';
        }
        out << "]}\n";
        out.close();
        if (!out) return false;
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    static bool load_json(const std::string& path, ErgoHotExpertProfile& out) {
        if (path.empty()) return false;
        std::ifstream in(path);
        if (!in.is_open()) return false;
        std::ostringstream ss;
        ss << in.rdbuf();
        try {
            auto j = json::parse(ss.str());
            if (!j.is_object() || !j.contains("num_moe_layers") || !j.contains("num_experts") || !j.contains("layers")) {
                return false;
            }
            int nl = j["num_moe_layers"].as_int(0);
            int ne = j["num_experts"].as_int(0);
            const auto& layers = j["layers"];
            if (nl <= 0 || ne <= 0 || !layers.is_array() || (int)layers.arr.size() != nl) {
                return false;
            }
            ErgoHotExpertProfile tmp(nl, ne);
            for (int l = 0; l < nl; ++l) {
                const auto& row = layers.arr[l];
                if (!row.is_array() || (int)row.arr.size() != ne) return false;
                size_t base = (size_t)l * (size_t)ne;
                for (int e = 0; e < ne; ++e) {
                    double v = row.arr[e].as_double(0.0);
                    tmp.counts[base + (size_t)e] = (v > 0.0) ? (uint64_t)v : 0ULL;
                }
            }
            out = std::move(tmp);
            return true;
        } catch (...) {
            return false;
        }
    }
};

}
