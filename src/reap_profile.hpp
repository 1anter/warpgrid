#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ink {

struct ReapProfileBuffer {
    int num_layers = 0;
    int num_experts = 0;
    std::vector<int> layer_block_idx;
    std::vector<uint64_t> hits;
    std::vector<double> mass_sum;
    std::vector<double> reap_sum;

    void init(std::vector<int> block_indices, int n_experts) {
        if (n_experts < 0) throw std::runtime_error("ReapProfileBuffer: negative num_experts");
        num_layers = static_cast<int>(block_indices.size());
        num_experts = n_experts;
        layer_block_idx = std::move(block_indices);
        const size_t total = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
        hits.assign(total, 0ULL);
        mass_sum.assign(total, 0.0);
        reap_sum.assign(total, 0.0);
    }

    void reset() {
        std::fill(hits.begin(), hits.end(), 0ULL);
        std::fill(mass_sum.begin(), mass_sum.end(), 0.0);
        std::fill(reap_sum.begin(), reap_sum.end(), 0.0);
    }

    size_t total_entries() const {
        return static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
    }

    void record_token_expert(int layer_idx, int expert_idx, double weight, const float* expert_out, int dim) {
        if (layer_idx < 0 || layer_idx >= num_layers || expert_idx < 0 || expert_idx >= num_experts) return;
        double sq = 0.0;
        if (expert_out && dim > 0) {
            for (int d = 0; d < dim; ++d) {
                const double v = static_cast<double>(expert_out[d]);
                sq += v * v;
            }
        }
        const double norm2 = std::sqrt(sq);
        const size_t idx = static_cast<size_t>(layer_idx) * static_cast<size_t>(num_experts) + static_cast<size_t>(expert_idx);
        hits[idx] += 1ULL;
        mass_sum[idx] += weight;
        reap_sum[idx] += weight * norm2;
    }

    void merge_from(const ReapProfileBuffer& other) {
        if (other.num_layers != num_layers || other.num_experts != num_experts ||
            other.layer_block_idx != layer_block_idx ||
            other.hits.size() != hits.size() ||
            other.mass_sum.size() != mass_sum.size() ||
            other.reap_sum.size() != reap_sum.size()) {
            throw std::runtime_error("ReapProfileBuffer: shape mismatch on merge");
        }
        for (size_t i = 0; i < hits.size(); ++i) {
            hits[i] += other.hits[i];
            mass_sum[i] += other.mass_sum[i];
            reap_sum[i] += other.reap_sum[i];
        }
    }

    std::string format_tsv() const {
        std::string out;
        out.reserve(64 + hits.size() * 48);
        out += "layer_idx\tblock_idx\texpert_idx\thits\tmass_sum\treap_sum\n";
        char line[160];
        for (int l = 0; l < num_layers; ++l) {
            const int b = layer_block_idx[static_cast<size_t>(l)];
            for (int e = 0; e < num_experts; ++e) {
                const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(num_experts) + static_cast<size_t>(e);
                const int n = std::snprintf(
                    line, sizeof(line), "%d\t%d\t%d\t%llu\t%.12g\t%.12g\n",
                    l, b, e,
                    static_cast<unsigned long long>(hits[idx]),
                    mass_sum[idx],
                    reap_sum[idx]);
                if (n > 0) out.append(line, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(line) - 1))));
            }
        }
        return out;
    }
};

inline bool parse_reap_reset_query(std::string_view query) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string_view part = (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        size_t eq = part.find('=');
        if (eq != std::string_view::npos) {
            std::string_view key = part.substr(0, eq);
            std::string_view val = part.substr(eq + 1);
            if (key == "reset" && (val == "1" || val == "true")) return true;
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return false;
}

inline bool write_reap_tsv_file(const std::string& path, const std::string& tsv) {
    if (path.empty()) return false;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(tsv.data(), static_cast<std::streamsize>(tsv.size()));
    out.flush();
    return static_cast<bool>(out);
}

}
