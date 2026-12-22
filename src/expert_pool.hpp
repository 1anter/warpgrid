#pragma once
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace ink {

static constexpr uint32_t kExpertPoolMagic = 0x57474550u;
static constexpr uint16_t kExpertPoolProtocolVersion = 2u;
static constexpr int kExpertPoolDefaultDeadlineMs = 20;
static constexpr uint32_t kExpertPoolMaxTokens = 4096u;
static constexpr uint32_t kExpertPoolMaxTopK = 64u;
static constexpr uint32_t kExpertPoolMaxHiddenDim = 65536u;
static constexpr uint32_t kExpertPoolFlagStandby = 1u << 0;
static constexpr uint32_t kExpertPoolRpcOpEval = 0u;
static constexpr uint32_t kExpertPoolRpcOpAssignLayers = 1u;
static constexpr uint32_t kExpertPoolDegradedTimeoutThreshold = 3u;

inline int effective_expert_pool_deadline_ms(int base_ms, int T) {
    const int clamped_base = std::max(1, base_ms);
    if (T <= 4) return clamped_base;
    const int extra = std::min(5000, (T + 1) / 2);
    return clamped_base + extra;
}

enum class ExpertPoolBackendId : uint16_t {
    Unknown = 0,
    Metal = 1,
    Cuda = 2,
    Rocm = 3,
    Cpu = 4,
};

inline const char* expert_pool_backend_name(uint16_t backend_id) {
    switch (static_cast<ExpertPoolBackendId>(backend_id)) {
        case ExpertPoolBackendId::Metal: return "metal";
        case ExpertPoolBackendId::Cuda: return "cuda";
        case ExpertPoolBackendId::Rocm: return "rocm";
        case ExpertPoolBackendId::Cpu: return "cpu";
        default: return "unknown";
    }
}

inline uint16_t expert_pool_backend_id_from_name(const std::string& name) {
    std::string low;
    low.reserve(name.size());
    for (char c : name) {
        if (c >= 'A' && c <= 'Z') low.push_back(static_cast<char>(c - 'A' + 'a'));
        else low.push_back(c);
    }
    if (low == "metal") return static_cast<uint16_t>(ExpertPoolBackendId::Metal);
    if (low == "cuda") return static_cast<uint16_t>(ExpertPoolBackendId::Cuda);
    if (low == "rocm" || low == "hip") return static_cast<uint16_t>(ExpertPoolBackendId::Rocm);
    if (low == "cpu") return static_cast<uint16_t>(ExpertPoolBackendId::Cpu);
    return static_cast<uint16_t>(ExpertPoolBackendId::Unknown);
}

enum class ExpertPoolNodeStatus : uint8_t {
    Online = 0,
    Degraded = 1,
    Offline = 2,
};

inline const char* expert_pool_node_status_name(ExpertPoolNodeStatus s) {
    switch (s) {
        case ExpertPoolNodeStatus::Online: return "online";
        case ExpertPoolNodeStatus::Degraded: return "degraded";
        case ExpertPoolNodeStatus::Offline: return "offline";
    }
    return "offline";
}

enum class ExpertPoolStatus : uint32_t {
    Ok = 0,
    InvalidRequest = 1,
    DigestMismatch = 2,
    LayerOutOfRange = 3,
    BackendError = 4,
};

struct ExpertPoolHandshake {
    uint32_t magic = kExpertPoolMagic;
    uint16_t protocol_version = kExpertPoolProtocolVersion;
    uint16_t backend_id = 0;
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    int32_t layer_start = 0;
    int32_t layer_end = 0;
    char quant_format[32] = {};
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t flags = 0;
    uint32_t max_chunk = 0;
    uint32_t reserved3 = 0;
};
static_assert(sizeof(ExpertPoolHandshake) == 96, "ExpertPoolHandshake size mismatch");

struct ExpertPoolRpcRequestHeader {
    uint64_t request_seq = 0;
    int32_t layer_idx = 0;
    uint32_t T = 0;
    uint32_t K = 0;
    uint32_t opcode = 0;
    uint64_t weight_digest_tag = 0;
};
static_assert(sizeof(ExpertPoolRpcRequestHeader) == 32, "ExpertPoolRpcRequestHeader size mismatch");

struct ExpertPoolAssignLayersPayload {
    int32_t layer_start = 0;
    int32_t layer_end = -1;
};
static_assert(sizeof(ExpertPoolAssignLayersPayload) == 8, "ExpertPoolAssignLayersPayload size mismatch");

struct ExpertPoolRpcResponseHeader {
    uint64_t request_seq = 0;
    uint32_t status = 0;
    uint32_t T = 0;
    uint32_t hidden_dim = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(ExpertPoolRpcResponseHeader) == 24, "ExpertPoolRpcResponseHeader size mismatch");

struct ExpertPoolTelemetry {
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolPeerTelemetry {
    std::string address;
    std::string role = "peer";
    uint16_t backend_id = 0;
    ExpertPoolNodeStatus status = ExpertPoolNodeStatus::Offline;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolClusterTotals {
    uint32_t online_peers = 0;
    uint32_t degraded_peers = 0;
    uint32_t offline_peers = 0;
    uint32_t total_peers = 0;
    uint64_t cluster_gpu_mem_used_bytes = 0;
    uint64_t cluster_gpu_mem_total_bytes = 0;
    float cluster_bw_gbps = 0.0f;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolTelemetrySnapshot {
    ExpertPoolClusterTotals totals;
    std::vector<ExpertPoolPeerTelemetry> peers;
};

struct ExpertPoolCapacityNode {
    std::string id;
    double bw_gbps = 0.0;
    uint64_t free_mem_bytes = 0;
};

struct ExpertPoolLayerSplit {
    std::string id;
    int layer_start = 0;
    int layer_end = -1;
    int num_layers = 0;
};

inline std::vector<ExpertPoolLayerSplit> compute_proportional_expert_layer_splits(
    int num_moe_layers,
    uint64_t bytes_per_layer,
    const std::vector<ExpertPoolCapacityNode>& nodes) {
    const size_t n = nodes.size();
    std::vector<ExpertPoolLayerSplit> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i].id = nodes[i].id;
    }
    if (num_moe_layers <= 0 || n == 0) return out;

    std::vector<int> caps(n, num_moe_layers);
    int total_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        if (bytes_per_layer > 0) {
            uint64_t max_l = nodes[i].free_mem_bytes / bytes_per_layer;
            caps[i] = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_moe_layers), max_l));
        }
        total_cap += caps[i];
    }
    int remaining = std::min(num_moe_layers, total_cap);
    if (remaining <= 0) return out;

    std::vector<double> weights(n, 0.0);
    bool any_bw = false;
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] > 0 && nodes[i].bw_gbps > 0.0) any_bw = true;
    }
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] <= 0) continue;
        if (any_bw) {
            weights[i] = std::max(0.0, nodes[i].bw_gbps);
        } else if (nodes[i].free_mem_bytes > 0) {
            weights[i] = static_cast<double>(nodes[i].free_mem_bytes);
        } else {
            weights[i] = 1.0;
        }
    }

    std::vector<int> assigned(n, 0);
    std::vector<bool> capped(n, false);
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] <= 0) capped[i] = true;
    }

    while (remaining > 0) {
        double sum_w = 0.0;
        size_t active_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!capped[i]) {
                sum_w += weights[i];
                ++active_cnt;
            }
        }
        if (active_cnt == 0) break;

        bool clamped_any = false;
        for (size_t i = 0; i < n; ++i) {
            if (capped[i]) continue;
            double share = (sum_w > 0.0)
                ? (static_cast<double>(remaining) * (weights[i] / sum_w))
                : (static_cast<double>(remaining) / static_cast<double>(active_cnt));
            int avail = caps[i] - assigned[i];
            if (share >= static_cast<double>(avail)) {
                assigned[i] = caps[i];
                remaining -= avail;
                capped[i] = true;
                clamped_any = true;
            }
        }
        if (clamped_any) continue;

        struct RemItem {
            size_t idx;
            double frac;
            double w;
        };
        std::vector<RemItem> rems;
        rems.reserve(active_cnt);
        int floor_sum = 0;
        for (size_t i = 0; i < n; ++i) {
            if (capped[i]) continue;
            double share = (sum_w > 0.0)
                ? (static_cast<double>(remaining) * (weights[i] / sum_w))
                : (static_cast<double>(remaining) / static_cast<double>(active_cnt));
            int fl = static_cast<int>(share);
            int avail = caps[i] - assigned[i];
            if (fl > avail) fl = avail;
            assigned[i] += fl;
            floor_sum += fl;
            rems.push_back(RemItem{i, share - static_cast<double>(fl), weights[i]});
        }
        remaining -= floor_sum;
        std::sort(rems.begin(), rems.end(), [](const RemItem& a, const RemItem& b) {
            if (a.frac != b.frac) return a.frac > b.frac;
            if (a.w != b.w) return a.w > b.w;
            return a.idx < b.idx;
        });
        for (const auto& item : rems) {
            if (remaining <= 0) break;
            if (assigned[item.idx] < caps[item.idx]) {
                assigned[item.idx] += 1;
                --remaining;
            }
        }
        break;
    }

    int cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i].num_layers = assigned[i];
        if (assigned[i] > 0) {
            out[i].layer_start = cursor;
            out[i].layer_end = cursor + assigned[i] - 1;
            cursor += assigned[i];
        } else {
            out[i].layer_start = 0;
            out[i].layer_end = -1;
        }
    }
    return out;
}

struct ExpertPoolPeerPlanInput {
    std::string id;
    double bw_gbps = 0.0;
    uint64_t free_mem_bytes = 0;
    bool pinned = false;
    int pinned_layer_start = 0;
    int pinned_layer_end = -1;
};

struct ExpertPoolClusterPlan {
    std::vector<bool> peer_owned_layers;
    std::vector<ExpertPoolLayerSplit> peer_splits;
    int primary_hot_layers = 0;
    int peer_total_layers = 0;
};

inline ExpertPoolClusterPlan compute_primary_first_expert_pool_splits(
    int num_layers,
    uint64_t bytes_per_layer,
    const ExpertPoolCapacityNode& primary,
    const std::vector<ExpertPoolPeerPlanInput>& peers) {
    ExpertPoolClusterPlan plan;
    if (num_layers <= 0) return plan;
    plan.peer_owned_layers.assign(static_cast<size_t>(num_layers), false);
    plan.peer_splits.resize(peers.size());
    for (size_t i = 0; i < peers.size(); ++i) {
        plan.peer_splits[i].id = peers[i].id;
        plan.peer_splits[i].layer_start = 0;
        plan.peer_splits[i].layer_end = -1;
        plan.peer_splits[i].num_layers = 0;
    }

    std::vector<size_t> standby_indices;
    std::vector<ExpertPoolCapacityNode> standby_nodes;
    for (size_t i = 0; i < peers.size(); ++i) {
        if (peers[i].pinned) {
            if (peers[i].pinned_layer_end >= peers[i].pinned_layer_start) {
                int ls = std::clamp(peers[i].pinned_layer_start, 0, num_layers - 1);
                int le = std::clamp(peers[i].pinned_layer_end, 0, num_layers - 1);
                if (le >= ls) {
                    plan.peer_splits[i].layer_start = ls;
                    plan.peer_splits[i].layer_end = le;
                    plan.peer_splits[i].num_layers = le - ls + 1;
                    for (int l = ls; l <= le; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                }
            }
        } else {
            standby_indices.push_back(i);
            standby_nodes.push_back(ExpertPoolCapacityNode{
                peers[i].id, peers[i].bw_gbps, peers[i].free_mem_bytes});
        }
    }

    std::vector<int> unassigned;
    unassigned.reserve(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        if (!plan.peer_owned_layers[static_cast<size_t>(l)]) {
            unassigned.push_back(l);
        }
    }

    int primary_cap = num_layers;
    if (bytes_per_layer > 0) {
        uint64_t max_l = primary.free_mem_bytes / bytes_per_layer;
        primary_cap = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_layers), max_l));
    }
    const int primary_keep = std::min(static_cast<int>(unassigned.size()), std::max(0, primary_cap));
    const int overflow = static_cast<int>(unassigned.size()) - primary_keep;

    if (overflow > 0 && !standby_nodes.empty()) {
        auto rel_splits = compute_proportional_expert_layer_splits(overflow, bytes_per_layer, standby_nodes);
        std::vector<std::pair<int, int>> runs;
        for (int idx = primary_keep; idx < static_cast<int>(unassigned.size()); ++idx) {
            int l = unassigned[static_cast<size_t>(idx)];
            if (runs.empty() || l != runs.back().second + 1) {
                runs.emplace_back(l, l);
            } else {
                runs.back().second = l;
            }
        }
        std::vector<int> want_layers(standby_indices.size(), 0);
        std::vector<int> cap_layers(standby_indices.size(), num_layers);
        for (size_t s = 0; s < standby_indices.size(); ++s) {
            want_layers[s] = rel_splits[s].num_layers;
            if (bytes_per_layer > 0) {
                uint64_t ml = standby_nodes[s].free_mem_bytes / bytes_per_layer;
                cap_layers[s] = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_layers), ml));
            }
        }
        int leftover = 0;
        for (size_t s = 0; s < standby_indices.size(); ++s) {
            int want = want_layers[s] + leftover;
            leftover = 0;
            if (want > cap_layers[s]) {
                leftover = want - cap_layers[s];
                want = cap_layers[s];
            }
            if (want <= 0) continue;
            size_t best_run = runs.size();
            int best_len = 0;
            for (size_t r = 0; r < runs.size(); ++r) {
                int rlen = runs[r].second - runs[r].first + 1;
                if (rlen <= 0) continue;
                if (rlen >= want) {
                    best_run = r;
                    best_len = rlen;
                    break;
                }
                if (rlen > best_len) {
                    best_run = r;
                    best_len = rlen;
                }
            }
            if (best_run >= runs.size() || best_len <= 0) {
                leftover += want;
                continue;
            }
            int take = std::min(want, best_len);
            if (take < want) {
                leftover += (want - take);
            }
            int ls = runs[best_run].first;
            int le = ls + take - 1;
            runs[best_run].first = le + 1;
            size_t pi = standby_indices[s];
            plan.peer_splits[pi].layer_start = ls;
            plan.peer_splits[pi].layer_end = le;
            plan.peer_splits[pi].num_layers = take;
            for (int l = ls; l <= le; ++l) {
                plan.peer_owned_layers[static_cast<size_t>(l)] = true;
            }
        }
        for (auto& run : runs) {
            if (run.first > run.second) continue;
            for (size_t s = 0; s < standby_indices.size() && run.first <= run.second; ++s) {
                size_t pi = standby_indices[s];
                auto& sp = plan.peer_splits[pi];
                if (sp.num_layers <= 0 || sp.num_layers >= cap_layers[s]) continue;
                int spare = cap_layers[s] - sp.num_layers;
                int rlen = run.second - run.first + 1;
                if (sp.layer_end + 1 == run.first) {
                    int add = std::min(spare, rlen);
                    for (int l = run.first; l < run.first + add; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                    sp.layer_end += add;
                    sp.num_layers += add;
                    run.first += add;
                } else if (run.second + 1 == sp.layer_start) {
                    int add = std::min(spare, rlen);
                    for (int l = run.second - add + 1; l <= run.second; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                    sp.layer_start -= add;
                    sp.num_layers += add;
                    run.second -= add;
                }
            }
        }
    }

    int peer_cnt = 0;
    for (bool v : plan.peer_owned_layers) {
        if (v) ++peer_cnt;
    }
    plan.peer_total_layers = peer_cnt;
    plan.primary_hot_layers = num_layers - peer_cnt;
    return plan;
}

using ExpertPoolAssignFn = std::function<bool(int layer_start, int layer_end)>;

struct ExpertPoolServerConfig {
    std::string bind_host = "0.0.0.0";
    uint16_t port = 0;
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    int32_t layer_start = 0;
    int32_t layer_end = 0;
    std::string quant_format;
    uint16_t backend_id = 0;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t max_chunk = 0;
    bool standby_mode = false;
    ExpertPoolAssignFn assign_layers_fn;
    std::function<void(uint64_t& used_bytes, uint64_t& total_bytes)> gpu_mem_sampler;
};

struct ExpertPoolClientConfig {
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    std::string quant_format;
    int default_deadline_ms = kExpertPoolDefaultDeadlineMs;
    int degraded_probe_ms = 5000;
    int connect_timeout_ms = 1000;
    int reconnect_initial_ms = 50;
    int reconnect_max_ms = 2000;
};

using ExpertPoolEvalFn = std::function<bool(
    int layer_idx,
    int T,
    int K,
    const uint16_t* act_bf16,
    const int32_t* ids,
    const float* weights,
    uint16_t* out_bf16)>;

inline bool parse_expert_pool_layer_range(const std::string& spec, int& start_out, int& end_out) {
    if (spec.empty()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long v = std::stoll(s);
            if (v < 0 || v > 100000) return false;
            out = static_cast<int>(v);
            return true;
        } catch (...) {
            return false;
        }
    };
    size_t dash = spec.find('-');
    if (dash == std::string::npos) {
        int v = 0;
        if (!parse_nonneg(spec, v)) return false;
        start_out = v;
        end_out = v;
        return true;
    }
    int a = 0, b = 0;
    if (!parse_nonneg(spec.substr(0, dash), a)) return false;
    if (!parse_nonneg(spec.substr(dash + 1), b)) return false;
    if (a > b) return false;
    start_out = a;
    end_out = b;
    return true;
}

inline uint64_t compute_expert_pool_weight_digest(
    const std::string& model_dir,
    int hidden_dim,
    int num_experts,
    const std::string& quant_format) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&h](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_file = [&mix_bytes](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        char buf[4096];
        while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
            mix_bytes(buf, static_cast<size_t>(f.gcount()));
        }
    };
    uint32_t d = static_cast<uint32_t>(hidden_dim);
    uint32_t e = static_cast<uint32_t>(num_experts);
    mix_bytes(&d, sizeof(d));
    mix_bytes(&e, sizeof(e));
    mix_bytes(quant_format.data(), quant_format.size());
    if (!model_dir.empty()) {
        mix_file(model_dir + "/config.json");
        mix_file(model_dir + "/params.json");
        mix_file(model_dir + "/model.safetensors.index.json");
        mix_file(model_dir + "/consolidated.safetensors.index.json");
        std::error_code ec;
        std::vector<std::pair<std::string, std::string>> shard_paths;
        const std::filesystem::path base_path(model_dir);
        for (const auto& entry : std::filesystem::recursive_directory_iterator(base_path, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            auto p = entry.path();
            if (p.extension() == ".safetensors") {
                std::error_code rec;
                auto rel = std::filesystem::relative(p, base_path, rec);
                std::string rel_s = rec ? p.filename().string() : rel.generic_string();
                shard_paths.emplace_back(std::move(rel_s), p.string());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
        for (const auto& sp_pair : shard_paths) {
            const std::string& fname = sp_pair.first;
            const std::string& sp = sp_pair.second;
            mix_bytes(fname.data(), fname.size());
            std::ifstream sf(sp, std::ios::binary | std::ios::ate);
            if (!sf) continue;
            std::streamoff fsize = sf.tellg();
            if (fsize < 8) continue;
            uint64_t fsize_u64 = static_cast<uint64_t>(fsize);
            mix_bytes(&fsize_u64, sizeof(fsize_u64));
            sf.seekg(0, std::ios::beg);
            uint64_t hdr_len = 0;
            sf.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
            if (sf.gcount() != static_cast<std::streamsize>(sizeof(hdr_len))) continue;
            mix_bytes(&hdr_len, sizeof(hdr_len));
            const uint64_t max_hdr = std::min<uint64_t>(hdr_len, 16ULL * 1024ULL * 1024ULL);
            std::vector<char> chunk(65536);
            uint64_t hdr_rem = max_hdr;
            while (hdr_rem > 0) {
                size_t to_read = static_cast<size_t>(std::min<uint64_t>(hdr_rem, chunk.size()));
                sf.read(chunk.data(), static_cast<std::streamsize>(to_read));
                std::streamsize got = sf.gcount();
                if (got <= 0) break;
                mix_bytes(chunk.data(), static_cast<size_t>(got));
                hdr_rem -= static_cast<uint64_t>(got);
            }
            const uint64_t data_start = 8ULL + hdr_len;
            if (data_start < fsize_u64) {
                const uint64_t data_len = fsize_u64 - data_start;
                const uint64_t sample_offsets[3] = {
                    data_start,
                    data_start + data_len / 2ULL,
                    data_start + (data_len > chunk.size() ? data_len - chunk.size() : 0ULL)
                };
                for (uint64_t off : sample_offsets) {
                    if (off >= fsize_u64) continue;
                    size_t to_read = static_cast<size_t>(std::min<uint64_t>(fsize_u64 - off, chunk.size()));
                    sf.clear();
                    sf.seekg(static_cast<std::streamoff>(off), std::ios::beg);
                    sf.read(chunk.data(), static_cast<std::streamsize>(to_read));
                    if (sf.gcount() > 0) {
                        mix_bytes(chunk.data(), static_cast<size_t>(sf.gcount()));
                    }
                }
            }
        }
    }
    return h == 0u ? 1u : h;
}

namespace expert_pool_detail {

inline void set_socket_opts(socket_t fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
}

inline void shutdown_only(socket_t fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::shutdown(fd, SD_BOTH);
#else
    ::shutdown(fd, SHUT_RDWR);
#endif
}

inline void shutdown_and_close(socket_t fd) {
    if (fd == kInvalidSocket) return;
    shutdown_only(fd);
    ink::win32::close_socket(fd);
}

inline bool parse_host_port(const std::string& host_port, std::string& host_out, uint16_t& port_out) {
    if (host_port.empty()) return false;
    std::string h;
    std::string p_str;
    if (host_port.front() == '[') {
        size_t rb = host_port.find(']');
        if (rb == std::string::npos || rb + 2 > host_port.size() || host_port[rb + 1] != ':') return false;
        h = host_port.substr(1, rb - 1);
        p_str = host_port.substr(rb + 2);
    } else {
        size_t colon = host_port.rfind(':');
        if (colon == std::string::npos) return false;
        h = host_port.substr(0, colon);
        p_str = host_port.substr(colon + 1);
    }
    if (h.empty() || p_str.empty()) return false;
    for (char c : p_str) {
        if (c < '0' || c > '9') return false;
    }
    try {
        long long p = std::stoll(p_str);
        if (p <= 0 || p > 65535) return false;
        host_out = h;
        port_out = static_cast<uint16_t>(p);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool send_all_poll_dynamic(
    socket_t fd,
    const void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    const auto t0 = std::chrono::steady_clock::now();
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (sent < n) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
        int wait_ms = 25;
        if (dynamic_timeout_ms) {
            int cur_timeout = dynamic_timeout_ms->load(std::memory_order_acquire);
            if (cur_timeout >= 0) {
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = cur_timeout - elapsed;
                if (rem <= 0) return false;
                wait_ms = std::min(wait_ms, rem);
            }
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
#ifdef _WIN32
        int pr = ::WSAPoll(&pfd, 1, wait_ms);
#else
        int pr = ::poll(&pfd, 1, wait_ms);
#endif
        if (pr == 0) continue;
        if (pr < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        auto r = ::send(fd, reinterpret_cast<const char*>(p + sent), static_cast<int>(std::min<size_t>(n - sent, 1u << 20)), flags);
        if (r > 0) {
            sent += static_cast<size_t>(r);
            continue;
        }
        if (r < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        return false;
    }
    return true;
}

inline bool send_all(socket_t fd, const void* buf, size_t n, const std::atomic<bool>* stop_flag = nullptr) {
    return send_all_poll_dynamic(fd, buf, n, stop_flag, nullptr);
}

inline bool recv_all_poll_dynamic(
    socket_t fd,
    void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (got < n) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
        int wait_ms = 25;
        if (dynamic_timeout_ms) {
            int cur_timeout = dynamic_timeout_ms->load(std::memory_order_acquire);
            if (cur_timeout >= 0) {
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = cur_timeout - elapsed;
                if (rem <= 0) return false;
                wait_ms = std::min(wait_ms, rem);
            }
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
#ifdef _WIN32
        int pr = ::WSAPoll(&pfd, 1, wait_ms);
#else
        int pr = ::poll(&pfd, 1, wait_ms);
#endif
        if (pr == 0) continue;
        if (pr < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
        auto r = ::recv(fd, reinterpret_cast<char*>(p + got), static_cast<int>(std::min<size_t>(n - got, 1u << 20)), 0);
        if (r > 0) {
            got += static_cast<size_t>(r);
            continue;
        }
        if (r < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        return false;
    }
    return true;
}

inline bool recv_all_poll(
    socket_t fd,
    void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    int total_timeout_ms = -1) {
    if (total_timeout_ms < 0) {
        return recv_all_poll_dynamic(fd, buf, n, stop_flag, nullptr);
    }
    std::atomic<int> fixed_timeout{total_timeout_ms};
    return recv_all_poll_dynamic(fd, buf, n, stop_flag, &fixed_timeout);
}

inline socket_t connect_tcp_with_timeout(
    const std::string& host,
    uint16_t port,
    int timeout_ms,
    const std::atomic<bool>* stop_flag) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || res == nullptr) {
        return kInvalidSocket;
    }

    socket_t out_fd = kInvalidSocket;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
        socket_t fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd == kInvalidSocket) continue;
        set_socket_opts(fd);

#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
        int cr = ::connect(fd, rp->ai_addr, static_cast<int>(rp->ai_addrlen));
        bool in_progress = (cr != 0 && ::WSAGetLastError() == WSAEWOULDBLOCK);
#else
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int cr = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        bool in_progress = (cr != 0 && errno == EINPROGRESS);
#endif
        bool connected = (cr == 0);
        if (in_progress) {
            auto t0 = std::chrono::steady_clock::now();
            while (true) {
                if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = timeout_ms - elapsed;
                if (rem <= 0) break;
                pollfd pfd{};
                pfd.fd = fd;
                pfd.events = POLLOUT;
#ifdef _WIN32
                int pr = ::WSAPoll(&pfd, 1, std::min(25, rem));
#else
                int pr = ::poll(&pfd, 1, std::min(25, rem));
#endif
                if (pr == 0) continue;
                if (pr > 0) {
                    int so_err = 0;
                    socklen_t len = sizeof(so_err);
                    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len) == 0 && so_err == 0) {
                        connected = true;
                    }
                }
                break;
            }
        }

        if (connected) {
#ifdef _WIN32
            u_long blk = 0;
            ::ioctlsocket(fd, FIONBIO, &blk);
#else
            if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
#endif
            out_fd = fd;
            break;
        }
        ink::win32::close_socket(fd);
    }

    ::freeaddrinfo(res);
    return out_fd;
}

}

class ExpertPoolServer {
public:
    ExpertPoolServer(ExpertPoolServerConfig cfg, ExpertPoolEvalFn eval_fn)
        : cfg_(std::move(cfg)), eval_fn_(std::move(eval_fn)) {}

    ~ExpertPoolServer() {
        stop();
    }

    ExpertPoolServer(const ExpertPoolServer&) = delete;
    ExpertPoolServer& operator=(const ExpertPoolServer&) = delete;

    bool start() {
        if (running_.load(std::memory_order_acquire)) return true;
        if (!eval_fn_ || cfg_.hidden_dim == 0 || cfg_.hidden_dim > kExpertPoolMaxHiddenDim ||
            cfg_.num_experts == 0) {
            return false;
        }
        if (cfg_.standby_mode) {
            if (!cfg_.assign_layers_fn) return false;
            std::lock_guard<std::mutex> alk(assign_mu_);
            is_standby_ = true;
            active_layer_start_ = 0;
            active_layer_end_ = -1;
        } else {
            if (cfg_.layer_start < 0 || cfg_.layer_end < cfg_.layer_start) {
                return false;
            }
            std::lock_guard<std::mutex> alk(assign_mu_);
            is_standby_ = false;
            active_layer_start_ = cfg_.layer_start;
            active_layer_end_ = cfg_.layer_end;
        }

        socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd == kInvalidSocket) return false;

        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (cfg_.bind_host.empty() || cfg_.bind_host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, cfg_.bind_host.c_str(), &addr.sin_addr) != 1) {
            ink::win32::close_socket(lfd);
            return false;
        }

        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ink::win32::close_socket(lfd);
            return false;
        }
        if (::listen(lfd, 16) != 0) {
            ink::win32::close_socket(lfd);
            return false;
        }
#ifdef _WIN32
        {
            u_long nb = 1;
            ::ioctlsocket(lfd, FIONBIO, &nb);
        }
#else
        {
            int lflags = ::fcntl(lfd, F_GETFL, 0);
            if (lflags >= 0) ::fcntl(lfd, F_SETFL, lflags | O_NONBLOCK);
        }
#endif

        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port_.store(ntohs(bound.sin_port), std::memory_order_release);
        }

        listen_fd_ = lfd;
        stop_flag_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void stop() {
        bool was_running = running_.exchange(false, std::memory_order_acq_rel);
        stop_flag_.store(true, std::memory_order_release);
        if (listen_fd_ != kInvalidSocket) {
            expert_pool_detail::shutdown_only(listen_fd_);
        }
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            for (socket_t cfd : active_client_fds_) {
                expert_pool_detail::shutdown_only(cfd);
            }
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
        std::vector<ClientWorker> workers;
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            workers.swap(client_workers_);
            active_client_fds_.clear();
        }
        for (auto& cw : workers) {
            if (cw.thread.joinable()) cw.thread.join();
        }
        (void)was_running;
    }

    uint16_t bound_port() const {
        return bound_port_.load(std::memory_order_acquire);
    }

    bool is_running() const {
        return running_.load(std::memory_order_acquire);
    }

private:
    struct ClientWorker {
        std::shared_ptr<std::atomic<bool>> done;
        std::thread thread;
    };

    ExpertPoolServerConfig cfg_;
    ExpertPoolEvalFn eval_fn_;
    socket_t listen_fd_ = kInvalidSocket;
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_flag_{false};
    std::thread accept_thread_;
    std::mutex clients_mu_;
    std::vector<socket_t> active_client_fds_;
    std::vector<ClientWorker> client_workers_;
    mutable std::mutex assign_mu_;
    bool is_standby_ = false;
    int32_t active_layer_start_ = 0;
    int32_t active_layer_end_ = -1;

    void reap_finished_clients() {
        std::vector<ClientWorker> finished;
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            auto it = client_workers_.begin();
            while (it != client_workers_.end()) {
                if (it->done && it->done->load(std::memory_order_acquire)) {
                    finished.push_back(std::move(*it));
                    it = client_workers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& cw : finished) {
            if (cw.thread.joinable()) cw.thread.join();
        }
    }

    void accept_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            reap_finished_clients();
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
#ifdef _WIN32
            int pr = ::WSAPoll(&pfd, 1, 25);
#else
            int pr = ::poll(&pfd, 1, 25);
#endif
            if (pr <= 0) continue;
            if (pfd.revents & (POLLERR | POLLNVAL)) break;
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            socket_t cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd == kInvalidSocket) continue;
#ifdef _WIN32
            {
                u_long blk = 0;
                ::ioctlsocket(cfd, FIONBIO, &blk);
            }
#else
            {
                int cflags = ::fcntl(cfd, F_GETFL, 0);
                if (cflags >= 0 && (cflags & O_NONBLOCK)) ::fcntl(cfd, F_SETFL, cflags & ~O_NONBLOCK);
            }
#endif
            expert_pool_detail::set_socket_opts(cfd);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (stop_flag_.load(std::memory_order_acquire)) {
                expert_pool_detail::shutdown_and_close(cfd);
                break;
            }
            active_client_fds_.push_back(cfd);
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            client_workers_.push_back(ClientWorker{
                done_flag,
                std::thread([this, cfd, done_flag]() {
                    handle_client(cfd);
                    done_flag->store(true, std::memory_order_release);
                })
            });
        }
    }

    void remove_client_fd(socket_t cfd) {
        std::lock_guard<std::mutex> lk(clients_mu_);
        auto it = std::find(active_client_fds_.begin(), active_client_fds_.end(), cfd);
        if (it != active_client_fds_.end()) {
            active_client_fds_.erase(it);
        }
    }

    void handle_client(socket_t cfd) {
        ExpertPoolHandshake hs{};
        hs.magic = kExpertPoolMagic;
        hs.protocol_version = kExpertPoolProtocolVersion;
        hs.backend_id = cfg_.backend_id;
        hs.weight_digest_u64 = cfg_.weight_digest_u64;
        hs.hidden_dim = cfg_.hidden_dim;
        hs.num_experts = cfg_.num_experts;
        {
            std::lock_guard<std::mutex> alk(assign_mu_);
            hs.layer_start = active_layer_start_;
            hs.layer_end = active_layer_end_;
            hs.flags = is_standby_ ? kExpertPoolFlagStandby : 0u;
        }
        std::snprintf(hs.quant_format, sizeof(hs.quant_format), "%s", cfg_.quant_format.c_str());
        uint64_t mem_used = cfg_.gpu_mem_used_bytes;
        uint64_t mem_total = cfg_.gpu_mem_total_bytes;
        if (cfg_.gpu_mem_sampler) {
            cfg_.gpu_mem_sampler(mem_used, mem_total);
        }
        hs.gpu_mem_used_bytes = mem_used;
        hs.gpu_mem_total_bytes = mem_total;
        hs.bw_gbps = cfg_.bw_gbps;
        hs.max_chunk = cfg_.max_chunk;

        if (!expert_pool_detail::send_all(cfd, &hs, sizeof(hs), &stop_flag_)) {
            remove_client_fd(cfd);
            expert_pool_detail::shutdown_and_close(cfd);
            return;
        }

        std::vector<uint16_t> act_buf;
        std::vector<int32_t> ids_buf;
        std::vector<float> wts_buf;
        std::vector<uint16_t> out_buf;

        while (!stop_flag_.load(std::memory_order_acquire)) {
            ExpertPoolRpcRequestHeader req{};
            if (!expert_pool_detail::recv_all_poll(cfd, &req, sizeof(req), &stop_flag_)) break;

            if (req.opcode == kExpertPoolRpcOpAssignLayers) {
                ExpertPoolAssignLayersPayload payload{};
                if (!expert_pool_detail::recv_all_poll(cfd, &payload, sizeof(payload), &stop_flag_)) break;

                ExpertPoolRpcResponseHeader resp{};
                resp.request_seq = req.request_seq;
                resp.T = 0;
                resp.hidden_dim = cfg_.hidden_dim;

                if (req.weight_digest_tag != cfg_.weight_digest_u64) {
                    resp.status = static_cast<uint32_t>(ExpertPoolStatus::DigestMismatch);
                    if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                    continue;
                }
                bool ok = false;
                {
                    std::lock_guard<std::mutex> alk(assign_mu_);
                    if (!cfg_.assign_layers_fn) {
                        resp.status = static_cast<uint32_t>(ExpertPoolStatus::InvalidRequest);
                        if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                        continue;
                    }
                    ok = cfg_.assign_layers_fn(payload.layer_start, payload.layer_end);
                    if (ok) {
                        active_layer_start_ = payload.layer_start;
                        active_layer_end_ = payload.layer_end;
                        is_standby_ = (payload.layer_end < payload.layer_start);
                    }
                }
                resp.status = static_cast<uint32_t>(ok ? ExpertPoolStatus::Ok : ExpertPoolStatus::BackendError);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }

            if (req.opcode != kExpertPoolRpcOpEval) {
                break;
            }

            if (req.T == 0u || req.T > kExpertPoolMaxTokens || req.K == 0u || req.K > kExpertPoolMaxTopK) {
                break;
            }
            const size_t act_elems = static_cast<size_t>(req.T) * static_cast<size_t>(cfg_.hidden_dim);
            const size_t route_elems = static_cast<size_t>(req.T) * static_cast<size_t>(req.K);
            act_buf.resize(act_elems);
            ids_buf.resize(route_elems);
            wts_buf.resize(route_elems);

            if (!expert_pool_detail::recv_all_poll(cfd, act_buf.data(), act_elems * sizeof(uint16_t), &stop_flag_)) break;
            if (!expert_pool_detail::recv_all_poll(cfd, ids_buf.data(), route_elems * sizeof(int32_t), &stop_flag_)) break;
            if (!expert_pool_detail::recv_all_poll(cfd, wts_buf.data(), route_elems * sizeof(float), &stop_flag_)) break;

            ExpertPoolRpcResponseHeader resp{};
            resp.request_seq = req.request_seq;
            resp.T = req.T;
            resp.hidden_dim = cfg_.hidden_dim;

            if (req.weight_digest_tag != cfg_.weight_digest_u64) {
                resp.status = static_cast<uint32_t>(ExpertPoolStatus::DigestMismatch);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }
            int32_t cur_ls = 0;
            int32_t cur_le = -1;
            {
                std::lock_guard<std::mutex> alk(assign_mu_);
                cur_ls = active_layer_start_;
                cur_le = active_layer_end_;
            }
            if (cfg_.max_chunk > 0u && req.T > cfg_.max_chunk) {
                resp.status = static_cast<uint32_t>(ExpertPoolStatus::InvalidRequest);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }
            if (req.layer_idx < cur_ls || req.layer_idx > cur_le) {
                resp.status = static_cast<uint32_t>(ExpertPoolStatus::LayerOutOfRange);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }

            bool ids_ok = true;
            for (int32_t eid : ids_buf) {
                if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.num_experts) {
                    ids_ok = false;
                    break;
                }
            }
            if (!ids_ok) {
                resp.status = static_cast<uint32_t>(ExpertPoolStatus::InvalidRequest);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }

            out_buf.resize(act_elems);
            bool ok = eval_fn_(
                req.layer_idx,
                static_cast<int>(req.T),
                static_cast<int>(req.K),
                act_buf.data(),
                ids_buf.data(),
                wts_buf.data(),
                out_buf.data());

            if (!ok) {
                resp.status = static_cast<uint32_t>(ExpertPoolStatus::BackendError);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
                continue;
            }

            resp.status = static_cast<uint32_t>(ExpertPoolStatus::Ok);
            if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_)) break;
            if (!expert_pool_detail::send_all(cfd, out_buf.data(), act_elems * sizeof(uint16_t), &stop_flag_)) break;
        }

        remove_client_fd(cfd);
        expert_pool_detail::shutdown_and_close(cfd);
    }
};

class ExpertPoolClient {
public:
    explicit ExpertPoolClient(ExpertPoolClientConfig cfg) : cfg_(std::move(cfg)) {}

    ~ExpertPoolClient() {
        stop();
    }

    ExpertPoolClient(const ExpertPoolClient&) = delete;
    ExpertPoolClient& operator=(const ExpertPoolClient&) = delete;

    bool add_peer(const std::string& host_port, bool keep_offline = false) {
        std::string host;
        uint16_t port = 0;
        if (!expert_pool_detail::parse_host_port(host_port, host, port)) return false;

        socket_t fd = expert_pool_detail::connect_tcp_with_timeout(host, port, cfg_.connect_timeout_ms, &stop_flag_);
        if (fd == kInvalidSocket) {
            if (!keep_offline) return false;
            auto peer = std::make_unique<PeerState>();
            peer->host = host;
            peer->port = port;
            peer->address = host_port;
            peer->fd = kInvalidSocket;
            peer->layer_start = 0;
            peer->layer_end = -1;
            peer->connected.store(false, std::memory_order_release);
            peer->degraded.store(false, std::memory_order_release);
            peer->consecutive_timeouts.store(0u, std::memory_order_release);
            PeerState* peer_ptr = peer.get();
            {
                std::lock_guard<std::mutex> lk(peers_mu_);
                peers_.push_back(std::move(peer));
            }
            peer_ptr->worker = std::thread([this, peer_ptr]() { peer_worker_loop(peer_ptr); });
            return false;
        }

        ExpertPoolHandshake hs{};
        if (!read_and_validate_handshake(fd, hs)) {
            expert_pool_detail::shutdown_and_close(fd);
            return false;
        }

        auto peer = std::make_unique<PeerState>();
        peer->host = host;
        peer->port = port;
        peer->address = host_port;
        peer->fd = fd;
        peer->layer_start = hs.layer_start;
        peer->layer_end = hs.layer_end;
        peer->standby = ((hs.flags & kExpertPoolFlagStandby) != 0u);
        peer->max_chunk = hs.max_chunk;
        peer->backend_id = hs.backend_id;
        peer->gpu_mem_used_bytes = hs.gpu_mem_used_bytes;
        peer->gpu_mem_total_bytes = hs.gpu_mem_total_bytes;
        peer->bw_gbps = hs.bw_gbps;
        peer->connected.store(true, std::memory_order_release);
        peer->degraded.store(false, std::memory_order_release);
        peer->consecutive_timeouts.store(0u, std::memory_order_release);

        PeerState* peer_ptr = peer.get();
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            peers_.push_back(std::move(peer));
        }
        peer_ptr->worker = std::thread([this, peer_ptr]() { peer_worker_loop(peer_ptr); });
        return true;
    }

    size_t peer_count() const {
        std::lock_guard<std::mutex> lk(peers_mu_);
        return peers_.size();
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        std::vector<PeerState*> raw_peers;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (auto& p : peers_) raw_peers.push_back(p.get());
        }
        for (PeerState* p : raw_peers) {
            {
                std::lock_guard<std::mutex> lk(p->mu);
                if (p->fd != kInvalidSocket) {
                    expert_pool_detail::shutdown_only(p->fd);
                }
            }
            p->cv.notify_all();
        }
        for (PeerState* p : raw_peers) {
            if (p->worker.joinable()) p->worker.join();
            std::lock_guard<std::mutex> lk(p->mu);
            if (p->fd != kInvalidSocket) {
                ink::win32::close_socket(p->fd);
                p->fd = kInvalidSocket;
            }
        }
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            for (auto& kv : pending_) {
                kv.second->done = true;
                kv.second->ok = false;
            }
        }
        pending_cv_.notify_all();
    }

    bool has_peer_for_layer(int layer_idx, int T = 0) const {
        const int64_t now_ms = steady_now_ms();
        std::lock_guard<std::mutex> lk(peers_mu_);
        for (const auto& p : peers_) {
            if (peer_accepts_request_locked(p.get(), layer_idx, now_ms, T)) {
                return true;
            }
        }
        return false;
    }

    int max_tokens_for_layer(int layer_idx) const {
        const int64_t now_ms = steady_now_ms();
        std::lock_guard<std::mutex> lk(peers_mu_);
        uint32_t best = 0u;
        for (const auto& p : peers_) {
            if (!peer_accepts_request_locked(p.get(), layer_idx, now_ms, 1)) continue;
            const uint32_t cap = (p->max_chunk > 0u)
                ? std::min<uint32_t>(p->max_chunk, kExpertPoolMaxTokens)
                : kExpertPoolMaxTokens;
            if (cap > best) best = cap;
        }
        return static_cast<int>(best);
    }

    std::vector<bool> peer_owned_layer_mask(int num_layers) const {
        std::vector<bool> mask(static_cast<size_t>(std::max(0, num_layers)), false);
        if (num_layers <= 0) return mask;
        std::lock_guard<std::mutex> lk(peers_mu_);
        for (const auto& p : peers_) {
            if (!p->connected.load(std::memory_order_acquire)) continue;
            if (p->layer_end < p->layer_start) continue;
            int ls = std::clamp(static_cast<int>(p->layer_start), 0, num_layers - 1);
            int le = std::clamp(static_cast<int>(p->layer_end), 0, num_layers - 1);
            for (int l = ls; l <= le; ++l) {
                mask[static_cast<size_t>(l)] = true;
            }
        }
        return mask;
    }

    bool assign_standby_peers(
        int num_layers,
        uint64_t bytes_per_layer,
        const ExpertPoolCapacityNode& primary_cap,
        int assign_timeout_ms = 600000,
        uint64_t standby_fixed_reserve_bytes = 0ULL) {
        if (num_layers <= 0) return true;
        std::vector<PeerState*> peer_ptrs;
        std::vector<ExpertPoolPeerPlanInput> inputs;
        bool any_standby = false;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (const auto& p : peers_) {
                if (!p->connected.load(std::memory_order_acquire)) continue;
                peer_ptrs.push_back(p.get());
                ExpertPoolPeerPlanInput in{};
                in.id = p->address;
                in.bw_gbps = static_cast<double>(p->bw_gbps);
                uint64_t raw_free = (p->gpu_mem_total_bytes > p->gpu_mem_used_bytes)
                    ? (p->gpu_mem_total_bytes - p->gpu_mem_used_bytes)
                    : 0ULL;
                if (p->standby && standby_fixed_reserve_bytes > 0ULL) {
                    uint64_t res = std::min<uint64_t>(standby_fixed_reserve_bytes, raw_free / uint64_t{2});
                    raw_free = (raw_free > res) ? (raw_free - res) : 0ULL;
                }
                in.free_mem_bytes = raw_free;
                in.pinned = !p->standby;
                in.pinned_layer_start = p->layer_start;
                in.pinned_layer_end = p->layer_end;
                if (p->standby) any_standby = true;
                inputs.push_back(std::move(in));
            }
        }
        if (!any_standby) return true;

        auto plan = compute_primary_first_expert_pool_splits(num_layers, bytes_per_layer, primary_cap, inputs);

        struct PendingAssign {
            PeerState* peer = nullptr;
            uint64_t seq = 0;
            int32_t ls = 0;
            int32_t le = -1;
            std::shared_ptr<PendingRpc> entry;
        };
        std::vector<PendingAssign> pending_assigns;

        for (size_t i = 0; i < peer_ptrs.size(); ++i) {
            if (inputs[i].pinned) continue;
            PeerState* p = peer_ptrs[i];
            const int32_t ls = static_cast<int32_t>(plan.peer_splits[i].layer_start);
            const int32_t le = static_cast<int32_t>(plan.peer_splits[i].layer_end);
            const uint64_t seq = next_seq_.fetch_add(1u, std::memory_order_relaxed);
            auto entry = std::make_shared<PendingRpc>();
            entry->seq = seq;
            entry->expected_elems = 0;
            entry->T = 0;
            entry->peer = p;
            entry->recv_timeout_ms.store(std::max(1000, assign_timeout_ms), std::memory_order_release);

            PeerJob job{};
            job.seq = seq;
            job.opcode = kExpertPoolRpcOpAssignLayers;
            job.assign_start = ls;
            job.assign_end = le;
            job.pending = entry;

            {
                std::lock_guard<std::mutex> lk(pending_mu_);
                pending_[seq] = entry;
            }
            {
                std::lock_guard<std::mutex> lk(p->mu);
                p->queue.push_back(std::move(job));
            }
            p->cv.notify_one();
            pending_assigns.push_back(PendingAssign{p, seq, ls, le, entry});
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, assign_timeout_ms));
        bool all_ok = true;
        for (auto& pa : pending_assigns) {
            bool ok = false;
            {
                std::unique_lock<std::mutex> lk(pending_mu_);
                bool finished = pending_cv_.wait_until(lk, deadline, [&]() { return pa.entry->done; });
                if (finished) {
                    ok = pa.entry->ok;
                    pending_.erase(pa.seq);
                } else {
                    pa.entry->fenced = true;
                    ok = false;
                }
            }
            if (ok) {
                std::lock_guard<std::mutex> plk(peers_mu_);
                pa.peer->layer_start = pa.ls;
                pa.peer->layer_end = pa.le;
                pa.peer->standby = (pa.le < pa.ls);
            } else {
                all_ok = false;
            }
        }
        return all_ok;
    }

    uint64_t submit_async(
        int layer_idx,
        int T,
        int K,
        const uint16_t* act_bf16,
        const int32_t* ids,
        const float* weights) {
        if (stop_flag_.load(std::memory_order_acquire)) return 0u;
        if (T <= 0 || static_cast<uint32_t>(T) > kExpertPoolMaxTokens ||
            K <= 0 || static_cast<uint32_t>(K) > kExpertPoolMaxTopK ||
            !act_bf16 || !ids || !weights) {
            return 0u;
        }

        const int64_t now_ms = steady_now_ms();
        PeerState* chosen = nullptr;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (const auto& p : peers_) {
                if (peer_accepts_request_locked(p.get(), layer_idx, now_ms, T)) {
                    chosen = p.get();
                    break;
                }
            }
        }
        if (!chosen) return 0u;

        const uint64_t seq = next_seq_.fetch_add(1u, std::memory_order_relaxed);
        const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(cfg_.hidden_dim);
        const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
        const int est_dl = effective_expert_pool_deadline_ms(cfg_.default_deadline_ms, T);

        auto entry = std::make_shared<PendingRpc>();
        entry->seq = seq;
        entry->expected_elems = act_elems;
        entry->T = T;
        entry->peer = chosen;
        entry->recv_timeout_ms.store(std::max(2000, est_dl + 500), std::memory_order_release);

        PeerJob job{};
        job.seq = seq;
        job.opcode = kExpertPoolRpcOpEval;
        job.layer_idx = layer_idx;
        job.T = static_cast<uint32_t>(T);
        job.K = static_cast<uint32_t>(K);
        job.act_bf16.assign(act_bf16, act_bf16 + act_elems);
        job.ids.assign(ids, ids + route_elems);
        job.weights.assign(weights, weights + route_elems);
        job.pending = entry;

        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_[seq] = entry;
        }
        {
            std::lock_guard<std::mutex> lk(chosen->mu);
            chosen->queue.push_back(std::move(job));
        }
        chosen->cv.notify_one();
        return seq;
    }

    bool await_or_fallback(uint64_t seq, uint16_t* out_bf16, int deadline_ms = -1) {
        if (seq == 0u || !out_bf16) {
            local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const int base_deadline = (deadline_ms > 0) ? deadline_ms : cfg_.default_deadline_ms;
        const auto t0 = std::chrono::steady_clock::now();

        std::shared_ptr<PendingRpc> entry;
        {
            std::unique_lock<std::mutex> lk(pending_mu_);
            auto it = pending_.find(seq);
            if (it == pending_.end()) {
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            entry = it->second;
            const int eff_deadline = effective_expert_pool_deadline_ms(base_deadline, entry->T);
            int desired_recv_ms = std::max(2000, eff_deadline + 500);
            int cur_recv_ms = entry->recv_timeout_ms.load(std::memory_order_acquire);
            while (desired_recv_ms > cur_recv_ms &&
                   !entry->recv_timeout_ms.compare_exchange_weak(cur_recv_ms, desired_recv_ms, std::memory_order_acq_rel)) {
            }
            bool finished = pending_cv_.wait_for(
                lk,
                std::chrono::milliseconds(eff_deadline),
                [&]() { return entry->done; });

            double wait_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            update_wait_ema_locked(wait_ms, entry->peer);

            if (!finished) {
                entry->fenced = true;
                if (entry->peer) {
                    uint32_t streak = entry->peer->consecutive_timeouts.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                    if (streak >= kExpertPoolDegradedTimeoutThreshold) {
                        entry->peer->degraded_since_ms.store(steady_now_ms(), std::memory_order_release);
                        entry->peer->degraded.store(true, std::memory_order_release);
                    }
                    entry->peer->timeouts.fetch_add(1u, std::memory_order_relaxed);
                    entry->peer->local_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                }
                timeouts_.fetch_add(1u, std::memory_order_relaxed);
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            pending_.erase(seq);
            if (!entry->ok || entry->out_bf16.size() != entry->expected_elems) {
                if (entry->peer) {
                    entry->peer->local_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                }
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        std::memcpy(out_bf16, entry->out_bf16.data(), entry->expected_elems * sizeof(uint16_t));
        if (entry->peer) {
            entry->peer->consecutive_timeouts.store(0u, std::memory_order_release);
            entry->peer->degraded.store(false, std::memory_order_release);
            entry->peer->remote_hits.fetch_add(1u, std::memory_order_relaxed);
        }
        remote_hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    ExpertPoolTelemetry stats() const {
        ExpertPoolTelemetry t{};
        t.remote_hits = remote_hits_.load(std::memory_order_relaxed);
        t.local_fallbacks = local_fallbacks_.load(std::memory_order_relaxed);
        t.timeouts = timeouts_.load(std::memory_order_relaxed);
        t.reconnects = reconnects_.load(std::memory_order_relaxed);
        t.late_replies_dropped = late_replies_dropped_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            t.exposed_wait_ms_ema = exposed_wait_ms_ema_;
        }
        return t;
    }

    ExpertPoolTelemetrySnapshot snapshot_telemetry() const {
        ExpertPoolTelemetrySnapshot snap{};
        {
            std::lock_guard<std::mutex> plk(peers_mu_);
            std::lock_guard<std::mutex> rlk(pending_mu_);
            snap.peers.reserve(peers_.size());
            snap.totals.total_peers = static_cast<uint32_t>(peers_.size());
            snap.totals.remote_hits = remote_hits_.load(std::memory_order_relaxed);
            snap.totals.local_fallbacks = local_fallbacks_.load(std::memory_order_relaxed);
            snap.totals.timeouts = timeouts_.load(std::memory_order_relaxed);
            snap.totals.reconnects = reconnects_.load(std::memory_order_relaxed);
            snap.totals.late_replies_dropped = late_replies_dropped_.load(std::memory_order_relaxed);
            snap.totals.exposed_wait_ms_ema = exposed_wait_ms_ema_;
            for (const auto& p : peers_) {
                ExpertPoolPeerTelemetry pt{};
                pt.address = p->address;
                pt.role = "peer";
                pt.backend_id = p->backend_id;
                const bool conn = p->connected.load(std::memory_order_acquire);
                const bool deg = p->degraded.load(std::memory_order_acquire);
                if (!conn) {
                    pt.status = ExpertPoolNodeStatus::Offline;
                    snap.totals.offline_peers += 1u;
                } else if (deg) {
                    pt.status = ExpertPoolNodeStatus::Degraded;
                    snap.totals.degraded_peers += 1u;
                } else {
                    pt.status = ExpertPoolNodeStatus::Online;
                    snap.totals.online_peers += 1u;
                    snap.totals.cluster_gpu_mem_used_bytes += p->gpu_mem_used_bytes;
                    snap.totals.cluster_gpu_mem_total_bytes += p->gpu_mem_total_bytes;
                    snap.totals.cluster_bw_gbps += p->bw_gbps;
                }
                pt.layer_start = p->layer_start;
                pt.layer_end = p->layer_end;
                pt.gpu_mem_used_bytes = p->gpu_mem_used_bytes;
                pt.gpu_mem_total_bytes = p->gpu_mem_total_bytes;
                pt.bw_gbps = p->bw_gbps;
                pt.remote_hits = p->remote_hits.load(std::memory_order_relaxed);
                pt.local_fallbacks = p->local_fallbacks.load(std::memory_order_relaxed);
                pt.timeouts = p->timeouts.load(std::memory_order_relaxed);
                pt.reconnects = p->reconnects.load(std::memory_order_relaxed);
                pt.late_replies_dropped = p->late_replies_dropped.load(std::memory_order_relaxed);
                pt.exposed_wait_ms_ema = p->exposed_wait_ms_ema;
                snap.peers.push_back(std::move(pt));
            }
        }
        return snap;
    }

    int default_deadline_ms() const { return cfg_.default_deadline_ms; }

private:
    struct PeerState;

    struct PendingRpc {
        uint64_t seq = 0;
        size_t expected_elems = 0;
        int T = 0;
        PeerState* peer = nullptr;
        std::atomic<int> recv_timeout_ms{2000};
        bool done = false;
        bool ok = false;
        bool fenced = false;
        std::vector<uint16_t> out_bf16;
    };

    struct PeerJob {
        uint64_t seq = 0;
        uint32_t opcode = kExpertPoolRpcOpEval;
        int layer_idx = 0;
        int32_t assign_start = 0;
        int32_t assign_end = -1;
        uint32_t T = 0;
        uint32_t K = 0;
        std::vector<uint16_t> act_bf16;
        std::vector<int32_t> ids;
        std::vector<float> weights;
        std::shared_ptr<PendingRpc> pending;
    };

    struct PeerState {
        std::string host;
        uint16_t port = 0;
        std::string address;
        int32_t layer_start = 0;
        int32_t layer_end = 0;
        bool standby = false;
        uint32_t max_chunk = 0;
        uint16_t backend_id = 0;
        uint64_t gpu_mem_used_bytes = 0;
        uint64_t gpu_mem_total_bytes = 0;
        float bw_gbps = 0.0f;
        socket_t fd = kInvalidSocket;
        std::atomic<bool> connected{false};
        std::atomic<bool> degraded{false};
        std::atomic<uint32_t> consecutive_timeouts{0};
        std::atomic<int64_t> degraded_since_ms{0};
        std::atomic<uint64_t> remote_hits{0};
        std::atomic<uint64_t> local_fallbacks{0};
        std::atomic<uint64_t> timeouts{0};
        std::atomic<uint64_t> reconnects{0};
        std::atomic<uint64_t> late_replies_dropped{0};
        double exposed_wait_ms_ema = 0.0;
        bool ema_initialized = false;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<PeerJob> queue;
        std::thread worker;
    };

    static int64_t steady_now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool peer_accepts_request_locked(const PeerState* p, int layer_idx, int64_t now_ms, int T = 0) const {
        if (!p || !p->connected.load(std::memory_order_acquire)) return false;
        if (layer_idx < p->layer_start || layer_idx > p->layer_end) return false;
        if (T > 0 && p->max_chunk > 0u && static_cast<uint32_t>(T) > p->max_chunk) return false;
        if (!p->degraded.load(std::memory_order_acquire)) return true;
        int64_t since = p->degraded_since_ms.load(std::memory_order_acquire);
        return (now_ms - since) >= static_cast<int64_t>(std::max(1, cfg_.degraded_probe_ms));
    }

    ExpertPoolClientConfig cfg_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> next_seq_{1u};

    mutable std::mutex peers_mu_;
    std::vector<std::unique_ptr<PeerState>> peers_;

    mutable std::mutex pending_mu_;
    std::condition_variable pending_cv_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingRpc>> pending_;
    double exposed_wait_ms_ema_ = 0.0;
    bool ema_initialized_ = false;

    std::atomic<uint64_t> remote_hits_{0};
    std::atomic<uint64_t> local_fallbacks_{0};
    std::atomic<uint64_t> timeouts_{0};
    std::atomic<uint64_t> reconnects_{0};
    std::atomic<uint64_t> late_replies_dropped_{0};

    void update_wait_ema_locked(double ms, PeerState* peer) {
        if (!ema_initialized_) {
            exposed_wait_ms_ema_ = ms;
            ema_initialized_ = true;
        } else {
            exposed_wait_ms_ema_ = 0.2 * ms + 0.8 * exposed_wait_ms_ema_;
        }
        if (peer) {
            if (!peer->ema_initialized) {
                peer->exposed_wait_ms_ema = ms;
                peer->ema_initialized = true;
            } else {
                peer->exposed_wait_ms_ema = 0.2 * ms + 0.8 * peer->exposed_wait_ms_ema;
            }
        }
    }

    bool read_and_validate_handshake(socket_t fd, ExpertPoolHandshake& hs) {
        if (!expert_pool_detail::recv_all_poll(fd, &hs, sizeof(hs), &stop_flag_, cfg_.connect_timeout_ms)) {
            return false;
        }
        if (hs.magic != kExpertPoolMagic || hs.protocol_version != kExpertPoolProtocolVersion) return false;
        if (hs.weight_digest_u64 != cfg_.weight_digest_u64) return false;
        if (hs.hidden_dim != cfg_.hidden_dim || hs.num_experts != cfg_.num_experts) return false;
        if ((hs.flags & kExpertPoolFlagStandby) == 0u) {
            if (hs.layer_start < 0 || hs.layer_end < hs.layer_start) return false;
        }
        if (!cfg_.quant_format.empty()) {
            hs.quant_format[sizeof(hs.quant_format) - 1] = '\0';
            if (cfg_.quant_format != std::string(hs.quant_format)) return false;
        }
        return true;
    }

    void fail_rpc(uint64_t seq) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        auto it = pending_.find(seq);
        if (it == pending_.end()) return;
        if (it->second->fenced) {
            pending_.erase(it);
            return;
        }
        it->second->done = true;
        it->second->ok = false;
        pending_cv_.notify_all();
    }

    void complete_rpc(uint64_t seq, bool ok, std::vector<uint16_t>&& out) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        auto it = pending_.find(seq);
        if (it == pending_.end()) return;
        if (it->second->fenced) {
            late_replies_dropped_.fetch_add(1u, std::memory_order_relaxed);
            if (it->second->peer) {
                it->second->peer->late_replies_dropped.fetch_add(1u, std::memory_order_relaxed);
            }
            pending_.erase(it);
            return;
        }
        it->second->out_bf16 = std::move(out);
        it->second->ok = ok;
        it->second->done = true;
        pending_cv_.notify_all();
    }

    void fail_all_queued(PeerState* peer) {
        std::deque<PeerJob> dropped;
        {
            std::lock_guard<std::mutex> lk(peer->mu);
            dropped.swap(peer->queue);
        }
        for (const auto& j : dropped) {
            fail_rpc(j.seq);
        }
    }

    void sleep_interruptible_ms(int ms) {
        int rem = ms;
        while (rem > 0 && !stop_flag_.load(std::memory_order_acquire)) {
            int step = std::min(rem, 10);
            std::this_thread::sleep_for(std::chrono::milliseconds(step));
            rem -= step;
        }
    }

    void peer_worker_loop(PeerState* peer) {
        int backoff_ms = std::max(10, cfg_.reconnect_initial_ms);

        while (!stop_flag_.load(std::memory_order_acquire)) {
            if (!peer->connected.load(std::memory_order_acquire)) {
                sleep_interruptible_ms(backoff_ms);
                if (stop_flag_.load(std::memory_order_acquire)) break;

                socket_t nfd = expert_pool_detail::connect_tcp_with_timeout(
                    peer->host, peer->port, cfg_.connect_timeout_ms, &stop_flag_);
                if (nfd != kInvalidSocket) {
                    ExpertPoolHandshake hs{};
                    if (read_and_validate_handshake(nfd, hs)) {
                        {
                            std::lock_guard<std::mutex> plk(peers_mu_);
                            peer->layer_start = hs.layer_start;
                            peer->layer_end = hs.layer_end;
                            peer->standby = ((hs.flags & kExpertPoolFlagStandby) != 0u);
                            peer->max_chunk = hs.max_chunk;
                            peer->backend_id = hs.backend_id;
                            peer->gpu_mem_used_bytes = hs.gpu_mem_used_bytes;
                            peer->gpu_mem_total_bytes = hs.gpu_mem_total_bytes;
                            peer->bw_gbps = hs.bw_gbps;
                        }
                        {
                            std::lock_guard<std::mutex> lk(peer->mu);
                            peer->fd = nfd;
                        }
                        peer->consecutive_timeouts.store(0u, std::memory_order_release);
                        peer->degraded.store(false, std::memory_order_release);
                        peer->connected.store(true, std::memory_order_release);
                        peer->reconnects.fetch_add(1u, std::memory_order_relaxed);
                        reconnects_.fetch_add(1u, std::memory_order_relaxed);
                        backoff_ms = std::max(10, cfg_.reconnect_initial_ms);
                        continue;
                    }
                    expert_pool_detail::shutdown_and_close(nfd);
                }
                backoff_ms = std::min(std::max(backoff_ms * 2, 10), std::max(cfg_.reconnect_max_ms, backoff_ms));
                continue;
            }

            PeerJob job{};
            {
                std::unique_lock<std::mutex> lk(peer->mu);
                peer->cv.wait_for(lk, std::chrono::milliseconds(25), [&]() {
                    return stop_flag_.load(std::memory_order_acquire) || !peer->queue.empty();
                });
                if (stop_flag_.load(std::memory_order_acquire)) break;
                if (peer->queue.empty()) continue;
                job = std::move(peer->queue.front());
                peer->queue.pop_front();
            }

            socket_t fd = kInvalidSocket;
            {
                std::lock_guard<std::mutex> lk(peer->mu);
                fd = peer->fd;
            }

            const std::atomic<int>* dyn_timeout = job.pending ? &job.pending->recv_timeout_ms : nullptr;
            if (job.opcode == kExpertPoolRpcOpAssignLayers) {
                ExpertPoolRpcRequestHeader req{};
                req.request_seq = job.seq;
                req.layer_idx = job.assign_start;
                req.T = 0;
                req.K = 0;
                req.opcode = kExpertPoolRpcOpAssignLayers;
                req.weight_digest_tag = cfg_.weight_digest_u64;
                ExpertPoolAssignLayersPayload payload{};
                payload.layer_start = job.assign_start;
                payload.layer_end = job.assign_end;
                bool io_ok = (fd != kInvalidSocket) &&
                             expert_pool_detail::send_all_poll_dynamic(fd, &req, sizeof(req), &stop_flag_, dyn_timeout) &&
                             expert_pool_detail::send_all_poll_dynamic(fd, &payload, sizeof(payload), &stop_flag_, dyn_timeout);
                ExpertPoolRpcResponseHeader resp{};
                if (io_ok) {
                    io_ok = expert_pool_detail::recv_all_poll_dynamic(fd, &resp, sizeof(resp), &stop_flag_, dyn_timeout);
                }
                if (io_ok && resp.request_seq == job.seq) {
                    complete_rpc(job.seq, resp.status == static_cast<uint32_t>(ExpertPoolStatus::Ok), {});
                    continue;
                }
                peer->connected.store(false, std::memory_order_release);
                peer->degraded.store(true, std::memory_order_release);
                peer->consecutive_timeouts.store(0u, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(peer->mu);
                    if (peer->fd != kInvalidSocket) {
                        expert_pool_detail::shutdown_and_close(peer->fd);
                        peer->fd = kInvalidSocket;
                    }
                }
                fail_rpc(job.seq);
                fail_all_queued(peer);
                continue;
            }

            ExpertPoolRpcRequestHeader req{};
            req.request_seq = job.seq;
            req.layer_idx = job.layer_idx;
            req.T = job.T;
            req.K = job.K;
            req.opcode = kExpertPoolRpcOpEval;
            req.weight_digest_tag = cfg_.weight_digest_u64;

            bool io_ok = (fd != kInvalidSocket) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, &req, sizeof(req), &stop_flag_, dyn_timeout) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, job.act_bf16.data(), job.act_bf16.size() * sizeof(uint16_t), &stop_flag_, dyn_timeout) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, job.ids.data(), job.ids.size() * sizeof(int32_t), &stop_flag_, dyn_timeout) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, job.weights.data(), job.weights.size() * sizeof(float), &stop_flag_, dyn_timeout);

            ExpertPoolRpcResponseHeader resp{};
            std::vector<uint16_t> out_buf;
            if (io_ok) {
                io_ok = expert_pool_detail::recv_all_poll_dynamic(fd, &resp, sizeof(resp), &stop_flag_, dyn_timeout);
            }
            if (io_ok) {
                if (resp.request_seq != job.seq) {
                    io_ok = false;
                } else if (resp.status == static_cast<uint32_t>(ExpertPoolStatus::Ok)) {
                    if (resp.T != job.T || resp.hidden_dim != cfg_.hidden_dim) {
                        io_ok = false;
                    } else {
                        out_buf.resize(static_cast<size_t>(resp.T) * static_cast<size_t>(resp.hidden_dim));
                        io_ok = expert_pool_detail::recv_all_poll_dynamic(
                            fd, out_buf.data(), out_buf.size() * sizeof(uint16_t), &stop_flag_, dyn_timeout);
                    }
                } else {
                    complete_rpc(job.seq, false, {});
                    continue;
                }
            }

            if (io_ok) {
                complete_rpc(job.seq, true, std::move(out_buf));
            } else {
                peer->connected.store(false, std::memory_order_release);
                peer->degraded.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(peer->mu);
                    if (peer->fd != kInvalidSocket) {
                        expert_pool_detail::shutdown_and_close(peer->fd);
                        peer->fd = kInvalidSocket;
                    }
                }
                fail_rpc(job.seq);
                fail_all_queued(peer);
            }
        }
    }
};

}
