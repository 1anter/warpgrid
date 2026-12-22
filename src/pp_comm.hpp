#pragma once
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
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

constexpr uint32_t kPpMagic = 0x57475050u;
constexpr uint16_t kPpProtocolVersion = 1u;

constexpr uint32_t kPpActFlagWantLogits = 1u << 0;
constexpr uint32_t kPpActFlagAllLogits = 1u << 1;
constexpr uint32_t kPpActFlagFp16 = 1u << 2;

constexpr int32_t kPpMaxBatchSize = 256;
constexpr uint32_t kPpMaxVocabSize = 1048576u;
constexpr uint64_t kPpMaxPayloadBytes = 0x7FFFFFFFull;

enum class PpRole : uint8_t {
    Disabled = 0,
    Head = 1,
    Worker = 2,
    Tail = 3,
};

enum class PpMsgType : uint16_t {
    PP_MSG_HANDSHAKE = 1,
    PP_MSG_HANDSHAKE_ACK = 2,
    PP_MSG_ACTIVATIONS = 3,
    PP_MSG_TOKEN_RETURN = 4,
    PP_MSG_LOGITS_RETURN = 5,
    PP_MSG_RESET_SLOT = 6,
    PP_MSG_ROLLBACK_SLOT = 7,
    PP_MSG_HEARTBEAT = 8,
    PP_MSG_HEARTBEAT_ACK = 9,
    PP_MSG_SHUTDOWN = 10,
    PP_MSG_BATCH_ACTIVATIONS = 11,
    PP_MSG_BATCH_TOKEN_RETURN = 12,
    PP_MSG_BATCH_LOGITS_RETURN = 13,
};

enum class PpHandshakeStatus : uint32_t {
    Ok = 0,
    BadMagicOrVersion = 1,
    DigestMismatch = 2,
    HiddenDimMismatch = 3,
    NumStreamsMismatch = 4,
    LayerRangeOverlapOrGap = 5,
    InvalidRange = 6,
    VocabMismatch = 7,
    TotalLayersMismatch = 8,
};

struct PpFrameHeader {
    uint32_t magic = kPpMagic;
    uint16_t version = kPpProtocolVersion;
    uint16_t msg_type = 0;
    uint32_t payload_bytes = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpFrameHeader) == 16, "PpFrameHeader must be 16 bytes");

struct PpHandshakeInfo {
    uint32_t magic = kPpMagic;
    uint16_t protocol_version = kPpProtocolVersion;
    uint16_t stage_rank = 0;
    uint16_t world_size = 1;
    uint16_t num_streams = 1;
    uint32_t hidden_dim = 0;
    uint64_t model_digest_u64 = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t num_hidden_layers = 0;
    uint32_t vocab_size = 0;
    uint64_t free_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t flags = 0;
};
static_assert(sizeof(PpHandshakeInfo) == 56, "PpHandshakeInfo must be 56 bytes");

struct PpHandshakeAck {
    uint32_t status = 0;
    int32_t peer_layer_start = 0;
    int32_t peer_layer_end = -1;
    uint32_t peer_stage_rank = 0;
    uint64_t peer_free_mem_bytes = 0;
    float peer_bw_gbps = 0.0f;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpHandshakeAck) == 32, "PpHandshakeAck must be 32 bytes");

struct PpActivationHeader {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t pos = 0;
    int32_t T = 0;
    uint32_t flags = 0;
    uint32_t num_streams = 1;
    uint32_t hidden_dim = 0;
};
static_assert(sizeof(PpActivationHeader) == 32, "PpActivationHeader must be 32 bytes");

struct PpResetSlotMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t reserved = 0;
};
static_assert(sizeof(PpResetSlotMsg) == 16, "PpResetSlotMsg must be 16 bytes");

struct PpRollbackSlotMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t new_pos = 0;
};
static_assert(sizeof(PpRollbackSlotMsg) == 16, "PpRollbackSlotMsg must be 16 bytes");

struct PpTokenReturnMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t token_id = 0;
    int32_t accepted_len = 0;
    int32_t num_tokens = 1;
};
static_assert(sizeof(PpTokenReturnMsg) == 24, "PpTokenReturnMsg must be 24 bytes");

struct PpLogitsReturnHeader {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t num_rows = 0;
    uint32_t vocab_size = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpLogitsReturnHeader) == 24, "PpLogitsReturnHeader must be 24 bytes");

struct PpHeartbeatMsg {
    uint64_t seq = 0;
    uint64_t timestamp_us = 0;
};
static_assert(sizeof(PpHeartbeatMsg) == 16, "PpHeartbeatMsg must be 16 bytes");

struct PpBatchActivationHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t flags = 0;
    uint32_t num_streams = 1;
    uint32_t hidden_dim = 0;
};
static_assert(sizeof(PpBatchActivationHeader) == 24, "PpBatchActivationHeader must be 24 bytes");

struct PpBatchTokenReturnHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpBatchTokenReturnHeader) == 16, "PpBatchTokenReturnHeader must be 16 bytes");

struct PpBatchLogitsReturnHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t vocab_size = 0;
};
static_assert(sizeof(PpBatchLogitsReturnHeader) == 16, "PpBatchLogitsReturnHeader must be 16 bytes");

struct PpBatchActivationMsg {
    PpBatchActivationHeader hdr{};
    std::vector<int32_t> slot_ids;
    std::vector<int32_t> positions;
    std::vector<uint16_t> data;
};

struct PpNodeCapacity {
    uint64_t free_mem_bytes = 0;
    double bw_gbps = 0.0;
};

struct PpLayerSlice {
    int layer_start = 0;
    int layer_end = -1;
    int num_layers() const { return (layer_end >= layer_start) ? (layer_end - layer_start + 1) : 0; }
};

struct PpConfig {
    PpRole role = PpRole::Disabled;
    int layer_start = 0;
    int layer_end = -1;
    std::string next_host;
    int next_port = 0;
    std::string listen_host = "0.0.0.0";
    int listen_port = 0;
    int timeout_ms = 5000;
    bool local_fallback = false;
    uint64_t free_mem_bytes = 0;
    float bw_gbps = 0.0f;

    bool enabled() const { return role != PpRole::Disabled; }
};

struct PpTelemetry {
    std::atomic<uint64_t> handoffs{0};
    std::atomic<uint64_t> activations_sent{0};
    std::atomic<uint64_t> activations_recv{0};
    std::atomic<uint64_t> bytes_sent{0};
    std::atomic<uint64_t> bytes_recv{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> handoff_ms_ema_bits{0};
    std::atomic<uint64_t> rtt_samples{0};
    std::atomic<uint64_t> rtt_ms_ema_bits{0};

    double handoff_ms_ema() const {
        uint64_t bits = handoff_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    double rtt_ms_ema() const {
        uint64_t bits = rtt_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    void record_handoff_ms(double ms) {
        uint64_t count = handoffs.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = handoff_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        handoff_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }

    void record_rtt_ms(double ms) {
        if (ms < 0.0) ms = 0.0;
        uint64_t count = rtt_samples.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = rtt_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        rtt_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }
};

enum class PpBackendId : uint8_t {
    Unknown = 0,
    Cuda = 1,
    Rocm = 2,
    Metal = 3,
    Cpu = 4,
};

inline const char* pp_backend_name(PpBackendId id) {
    switch (id) {
        case PpBackendId::Cuda: return "cuda";
        case PpBackendId::Rocm: return "rocm";
        case PpBackendId::Metal: return "metal";
        case PpBackendId::Cpu: return "cpu";
        default: return "unknown";
    }
}

inline PpBackendId pp_backend_from_flags(uint32_t flags) {
    switch (flags & 0xFu) {
        case 1u: return PpBackendId::Cuda;
        case 2u: return PpBackendId::Rocm;
        case 3u: return PpBackendId::Metal;
        case 4u: return PpBackendId::Cpu;
        default: return PpBackendId::Unknown;
    }
}

inline PpBackendId pp_detect_local_backend() {
#if defined(WARPGRID_METAL)
    return PpBackendId::Metal;
#elif defined(WARPGRID_ROCM)
    return PpBackendId::Rocm;
#elif !defined(WARPGRID_NO_CUDA)
    return PpBackendId::Cuda;
#else
    return PpBackendId::Cpu;
#endif
}

struct PpStageTelemetryNode {
    uint32_t rank = 0;
    std::string role = "head";
    std::string endpoint = "local";
    std::string backend = "unknown";
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t layer_count = 0;
    std::string status = "READY";
    uint64_t handoffs = 0;
    uint64_t bytes_tx = 0;
    uint64_t bytes_rx = 0;
    double rtt_ema_ms = 0.0;
    uint64_t fallbacks = 0;
};

struct PpTelemetryTotals {
    std::string split_mode = "dense";
    uint32_t stage_count = 0;
    uint32_t ready_stages = 0;
    uint32_t fallback_stages = 0;
    uint32_t total_layers = 0;
    uint64_t total_handoffs = 0;
    uint64_t activations_sent = 0;
    uint64_t activations_recv = 0;
    uint64_t total_bytes_tx = 0;
    uint64_t total_bytes_rx = 0;
    uint64_t total_fallbacks = 0;
    double stage_rtt_ema_ms = 0.0;
};

struct PpTelemetrySnapshot {
    PpTelemetryTotals totals;
    std::vector<PpStageTelemetryNode> nodes;
};

inline bool parse_pp_role(const std::string& s, PpRole& out) {
    if (s == "head") {
        out = PpRole::Head;
        return true;
    }
    if (s == "worker") {
        out = PpRole::Worker;
        return true;
    }
    if (s == "tail") {
        out = PpRole::Tail;
        return true;
    }
    return false;
}

inline const char* pp_role_name(PpRole r) {
    switch (r) {
        case PpRole::Disabled: return "disabled";
        case PpRole::Head: return "head";
        case PpRole::Worker: return "worker";
        case PpRole::Tail: return "tail";
    }
    return "unknown";
}

inline bool parse_pp_layer_range(const std::string& s, int& start_out, int& end_out) {
    const size_t dash = s.find('-');
    if (dash == std::string::npos || dash == 0 || dash + 1 >= s.size()) return false;
    if (s.find('-', dash + 1) != std::string::npos) return false;
    auto parse_nonneg = [](const std::string& part, int& v) -> bool {
        if (part.empty()) return false;
        for (char c : part) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long val = std::stoll(part);
            if (val < 0 || val > 1000000) return false;
            v = (int)val;
            return true;
        } catch (...) {
            return false;
        }
    };
    int a = -1, b = -1;
    if (!parse_nonneg(s.substr(0, dash), a) || !parse_nonneg(s.substr(dash + 1), b)) return false;
    if (a > b) return false;
    start_out = a;
    end_out = b;
    return true;
}

inline bool parse_pp_host_port(const std::string& s, std::string& host_out, int& port_out) {
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= s.size()) return false;
    std::string h = s.substr(0, colon);
    std::string p_str = s.substr(colon + 1);
    for (char c : p_str) {
        if (c < '0' || c > '9') return false;
    }
    try {
        long long p = std::stoll(p_str);
        if (p < 1 || p > 65535) return false;
        host_out = std::move(h);
        port_out = (int)p;
        return true;
    } catch (...) {
        return false;
    }
}

inline uint64_t compute_pp_model_digest(
    const std::string& arch_name, int vocab_size, int hidden_size, int intermediate_size,
    int num_hidden_layers, int num_attention_heads, int num_key_value_heads, int head_dim) {
    uint64_t h = 14695981039346656037ull;
    auto mix_bytes = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ull;
        }
    };
    auto mix_i32 = [&](int32_t v) { mix_bytes(&v, sizeof(v)); };
    mix_bytes(arch_name.data(), arch_name.size());
    mix_i32(vocab_size);
    mix_i32(hidden_size);
    mix_i32(intermediate_size);
    mix_i32(num_hidden_layers);
    mix_i32(num_attention_heads);
    mix_i32(num_key_value_heads);
    mix_i32(head_dim);
    return h;
}

inline std::vector<PpLayerSlice> compute_proportional_layer_splits(
    int num_layers, uint64_t bytes_per_layer, const std::vector<PpNodeCapacity>& nodes) {
    if (num_layers <= 0) {
        throw std::runtime_error("compute_proportional_layer_splits: num_layers must be > 0");
    }
    if (nodes.empty()) {
        throw std::runtime_error("compute_proportional_layer_splits: nodes must be non-empty");
    }
    const size_t n = nodes.size();
    std::vector<int> cap(n, num_layers);
    int64_t total_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        if (bytes_per_layer > 0) {
            uint64_t c = nodes[i].free_mem_bytes / bytes_per_layer;
            cap[i] = (int)std::min<uint64_t>((uint64_t)num_layers, c);
        }
        total_cap += cap[i];
    }
    if (total_cap < num_layers) {
        throw std::runtime_error("compute_proportional_layer_splits: insufficient aggregate memory");
    }

    std::vector<double> weight(n, 0.0);
    double sum_bw = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (nodes[i].bw_gbps > 0.0) {
            weight[i] = nodes[i].bw_gbps;
            sum_bw += nodes[i].bw_gbps;
        }
    }
    if (sum_bw <= 0.0) {
        for (size_t i = 0; i < n; ++i) weight[i] = (double)std::max(1, cap[i]);
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (weight[i] <= 0.0) weight[i] = 1e-6;
        }
    }

    std::vector<int> assigned(n, 0);
    std::vector<bool> active(n, true);
    for (size_t i = 0; i < n; ++i) {
        if (cap[i] <= 0) active[i] = false;
    }

    int remaining = num_layers;
    std::vector<double> exact(n, 0.0);
    while (remaining > 0) {
        double wsum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (active[i]) wsum += weight[i];
        }
        if (wsum <= 0.0) break;

        bool clamped_any = false;
        for (size_t i = 0; i < n; ++i) {
            if (!active[i]) continue;
            exact[i] = (double)remaining * (weight[i] / wsum);
            if (exact[i] >= (double)cap[i]) {
                assigned[i] = cap[i];
                remaining -= cap[i];
                active[i] = false;
                clamped_any = true;
            }
        }
        if (!clamped_any) {
            std::vector<std::pair<double, size_t>> rems;
            int floor_sum = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!active[i]) continue;
                int fl = std::min(cap[i], (int)std::floor(exact[i]));
                assigned[i] = fl;
                floor_sum += fl;
                if (fl < cap[i]) {
                    rems.push_back({exact[i] - (double)fl, i});
                }
            }
            remaining -= floor_sum;
            std::stable_sort(rems.begin(), rems.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (size_t k = 0; k < rems.size() && remaining > 0; ++k) {
                size_t idx = rems[k].second;
                if (assigned[idx] < cap[idx]) {
                    assigned[idx] += 1;
                    --remaining;
                }
            }
            break;
        }
    }

    for (size_t i = 0; i < n && remaining > 0; ++i) {
        int room = cap[i] - assigned[i];
        if (room > 0) {
            int take = std::min(room, remaining);
            assigned[i] += take;
            remaining -= take;
        }
    }

    std::vector<PpLayerSlice> out(n);
    int cur = 0;
    for (size_t i = 0; i < n; ++i) {
        if (assigned[i] > 0) {
            out[i].layer_start = cur;
            out[i].layer_end = cur + assigned[i] - 1;
            cur += assigned[i];
        } else {
            out[i].layer_start = cur;
            out[i].layer_end = cur - 1;
        }
    }
    return out;
}

inline PpHandshakeStatus validate_pp_adjacent_handshake(
    const PpHandshakeInfo& upstream, const PpHandshakeInfo& downstream) {
    if (upstream.magic != kPpMagic || downstream.magic != kPpMagic ||
        upstream.protocol_version != kPpProtocolVersion ||
        downstream.protocol_version != kPpProtocolVersion) {
        return PpHandshakeStatus::BadMagicOrVersion;
    }
    if (upstream.model_digest_u64 != downstream.model_digest_u64) {
        return PpHandshakeStatus::DigestMismatch;
    }
    if (upstream.hidden_dim == 0 || upstream.hidden_dim != downstream.hidden_dim) {
        return PpHandshakeStatus::HiddenDimMismatch;
    }
    if (upstream.num_streams == 0 || upstream.num_streams != downstream.num_streams) {
        return PpHandshakeStatus::NumStreamsMismatch;
    }
    if (upstream.vocab_size != downstream.vocab_size) {
        return PpHandshakeStatus::VocabMismatch;
    }
    if (upstream.num_hidden_layers <= 0 || upstream.num_hidden_layers != downstream.num_hidden_layers) {
        return PpHandshakeStatus::TotalLayersMismatch;
    }
    if (upstream.layer_start < 0 || upstream.layer_end < upstream.layer_start ||
        upstream.layer_end >= upstream.num_hidden_layers ||
        downstream.layer_start < 0 || downstream.layer_end < downstream.layer_start ||
        downstream.layer_end >= downstream.num_hidden_layers) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (downstream.layer_start != upstream.layer_end + 1) {
        return PpHandshakeStatus::LayerRangeOverlapOrGap;
    }
    return PpHandshakeStatus::Ok;
}

inline const char* pp_handshake_status_str(PpHandshakeStatus st) {
    switch (st) {
        case PpHandshakeStatus::Ok: return "OK";
        case PpHandshakeStatus::BadMagicOrVersion: return "bad magic or protocol version";
        case PpHandshakeStatus::DigestMismatch: return "model digest mismatch";
        case PpHandshakeStatus::HiddenDimMismatch: return "hidden_dim mismatch";
        case PpHandshakeStatus::NumStreamsMismatch: return "num_streams mismatch";
        case PpHandshakeStatus::LayerRangeOverlapOrGap: return "layer range overlap or gap";
        case PpHandshakeStatus::InvalidRange: return "invalid layer range";
        case PpHandshakeStatus::VocabMismatch: return "vocab_size mismatch";
        case PpHandshakeStatus::TotalLayersMismatch: return "num_hidden_layers mismatch";
    }
    return "unknown";
}

class PpComm {
public:
    explicit PpComm(const PpConfig& cfg) : cfg_(cfg) {}
    ~PpComm() { close_all(); }

    PpComm(const PpComm&) = delete;
    PpComm& operator=(const PpComm&) = delete;

    const PpConfig& config() const { return cfg_; }
    const PpTelemetry& telemetry() const { return telemetry_; }
    bool is_failed_over() const { return failed_over_.load(std::memory_order_acquire); }
    uint64_t peer_downstream_free_mem_bytes() const { return peer_downstream_free_mem_; }
    float peer_downstream_bw_gbps() const { return peer_downstream_bw_gbps_; }
    uint64_t peer_upstream_free_mem_bytes() const { return peer_upstream_free_mem_; }
    float peer_upstream_bw_gbps() const { return peer_upstream_bw_gbps_; }
    const PpHandshakeInfo& local_info() const { return local_info_; }

    void mark_failed_over() {
        const bool was_failed = failed_over_.exchange(true, std::memory_order_acq_rel);
        if (!was_failed) {
            telemetry_.fallbacks.fetch_add(1u, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            downstream_peer_.connected = false;
        }
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
    }

    PpTelemetrySnapshot snapshot_telemetry() const {
        PpTelemetrySnapshot snap;
        PpHandshakeInfo local_hs{};
        PeerStageInfo up_peer{};
        PeerStageInfo down_peer{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_hs = local_info_;
            up_peer = upstream_peer_;
            down_peer = downstream_peer_;
        }

        const bool failed_over = failed_over_.load(std::memory_order_acquire);
        const uint64_t sent_acts = telemetry_.activations_sent.load(std::memory_order_relaxed);
        const uint64_t recv_acts = telemetry_.activations_recv.load(std::memory_order_relaxed);
        const uint64_t handoffs = telemetry_.handoffs.load(std::memory_order_relaxed);
        const uint64_t bytes_tx = telemetry_.bytes_sent.load(std::memory_order_relaxed);
        const uint64_t bytes_rx = telemetry_.bytes_recv.load(std::memory_order_relaxed);
        const uint64_t errors = telemetry_.errors.load(std::memory_order_relaxed);
        const uint64_t fallbacks = telemetry_.fallbacks.load(std::memory_order_relaxed);
        const double rtt_ema = (telemetry_.rtt_samples.load(std::memory_order_relaxed) > 0u)
            ? telemetry_.rtt_ms_ema()
            : telemetry_.handoff_ms_ema();

        auto calc_layer_count = [](int32_t s, int32_t e) -> int32_t {
            return (e >= s && s >= 0) ? (e - s + 1) : 0;
        };
        auto role_label = [](PpRole r) -> std::string {
            switch (r) {
                case PpRole::Head: return "head";
                case PpRole::Worker: return "middle";
                case PpRole::Tail: return "tail";
                default: return "head";
            }
        };

        if (up_peer.known) {
            PpStageTelemetryNode un;
            un.rank = up_peer.stage_rank;
            un.role = (up_peer.layer_start == 0) ? "head" : "middle";
            un.endpoint = up_peer.endpoint.empty() ? "upstream" : up_peer.endpoint;
            un.backend = pp_backend_name(up_peer.backend);
            un.layer_start = up_peer.layer_start;
            un.layer_end = up_peer.layer_end;
            un.layer_count = calc_layer_count(up_peer.layer_start, up_peer.layer_end);
            un.status = up_peer.connected ? (errors > 0u ? "DEGRADED" : "READY") : "DEGRADED";
            un.handoffs = recv_acts;
            un.bytes_tx = bytes_rx;
            un.bytes_rx = bytes_tx;
            un.rtt_ema_ms = rtt_ema;
            un.fallbacks = 0u;
            snap.nodes.push_back(std::move(un));
        }

        PpStageTelemetryNode local_node;
        const int32_t loc_start = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_start : cfg_.layer_start;
        const int32_t loc_end = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_end : cfg_.layer_end;
        local_node.rank = local_hs.stage_rank;
        local_node.role = role_label(cfg_.role);
        local_node.endpoint = "local";
        PpBackendId loc_be = pp_backend_from_flags(local_hs.flags);
        if (loc_be == PpBackendId::Unknown) loc_be = pp_detect_local_backend();
        local_node.backend = pp_backend_name(loc_be);
        local_node.layer_start = loc_start;
        local_node.layer_end = loc_end;
        local_node.layer_count = calc_layer_count(loc_start, loc_end);
        local_node.status = "READY";
        local_node.handoffs = (handoffs > 0u) ? handoffs : recv_acts;
        local_node.bytes_tx = bytes_tx;
        local_node.bytes_rx = bytes_rx;
        local_node.rtt_ema_ms = rtt_ema;
        local_node.fallbacks = 0u;
        snap.nodes.push_back(std::move(local_node));

        if (down_peer.known || (!cfg_.next_host.empty() && cfg_.next_port > 0)) {
            PpStageTelemetryNode dn;
            dn.rank = down_peer.known ? down_peer.stage_rank : (local_hs.stage_rank + 1u);
            const int32_t d_start = down_peer.known ? down_peer.layer_start : (loc_end >= 0 ? loc_end + 1 : 0);
            const int32_t d_end = down_peer.known ? down_peer.layer_end : (local_hs.num_hidden_layers > 0 ? local_hs.num_hidden_layers - 1 : -1);
            const bool has_remaining_after_down =
                (local_hs.num_hidden_layers > 0 && d_end >= 0 && d_end + 1 < local_hs.num_hidden_layers);
            const bool is_tail = !has_remaining_after_down &&
                                 ((local_hs.num_hidden_layers > 0 && d_end >= local_hs.num_hidden_layers - 1) ||
                                  (cfg_.role == PpRole::Worker) ||
                                  (local_hs.world_size <= 2u));
            dn.role = is_tail ? "tail" : "middle";
            dn.endpoint = !down_peer.endpoint.empty()
                ? down_peer.endpoint
                : (cfg_.next_host + ":" + std::to_string(cfg_.next_port));
            dn.backend = pp_backend_name(down_peer.backend);
            dn.layer_start = d_start;
            dn.layer_end = d_end;
            dn.layer_count = calc_layer_count(d_start, d_end);
            if (failed_over) {
                dn.status = "FAILOVER";
            } else if (!down_peer.connected || errors > 0u) {
                dn.status = "DEGRADED";
            } else {
                dn.status = "READY";
            }
            dn.handoffs = handoffs;
            dn.bytes_tx = bytes_rx;
            dn.bytes_rx = bytes_tx;
            dn.rtt_ema_ms = rtt_ema;
            dn.fallbacks = fallbacks;
            snap.nodes.push_back(std::move(dn));

            if (down_peer.known && local_hs.num_hidden_layers > 0 &&
                down_peer.layer_end >= 0 && down_peer.layer_end + 1 < local_hs.num_hidden_layers) {
                PpStageTelemetryNode tail_inferred;
                tail_inferred.rank = down_peer.stage_rank + 1u;
                tail_inferred.role = "tail";
                tail_inferred.endpoint = "downstream";
                tail_inferred.backend = "unknown";
                tail_inferred.layer_start = down_peer.layer_end + 1;
                tail_inferred.layer_end = local_hs.num_hidden_layers - 1;
                tail_inferred.layer_count = calc_layer_count(tail_inferred.layer_start, tail_inferred.layer_end);
                tail_inferred.status = failed_over
                    ? "FAILOVER"
                    : ((!down_peer.connected || errors > 0u) ? "DEGRADED" : "READY");
                tail_inferred.handoffs = handoffs;
                tail_inferred.rtt_ema_ms = rtt_ema;
                tail_inferred.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(tail_inferred));
            }
        }

        snap.totals.split_mode = "dense";
        snap.totals.stage_count = static_cast<uint32_t>(snap.nodes.size());
        uint32_t sum_layers = 0u;
        for (const auto& n : snap.nodes) {
            if (n.status == "READY") ++snap.totals.ready_stages;
            else if (n.status == "FAILOVER") ++snap.totals.fallback_stages;
            if (n.layer_count > 0) sum_layers += static_cast<uint32_t>(n.layer_count);
        }
        snap.totals.total_layers = (local_hs.num_hidden_layers > 0 &&
                                    static_cast<uint32_t>(local_hs.num_hidden_layers) > sum_layers)
            ? static_cast<uint32_t>(local_hs.num_hidden_layers)
            : sum_layers;
        snap.totals.total_handoffs = (handoffs > 0u) ? handoffs : recv_acts;
        snap.totals.activations_sent = sent_acts;
        snap.totals.activations_recv = recv_acts;
        snap.totals.total_bytes_tx = bytes_tx;
        snap.totals.total_bytes_rx = bytes_rx;
        snap.totals.total_fallbacks = fallbacks;
        snap.totals.stage_rtt_ema_ms = rtt_ema;
        return snap;
    }

    void close_all() {
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
        if (upstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(upstream_fd_);
            upstream_fd_ = kInvalidSocket;
        }
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
    }

    int bind_listener() {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kInvalidSocket) {
            throw std::runtime_error("PpComm: socket() failed");
        }
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.listen_port));
        if (cfg_.listen_host.empty() || cfg_.listen_host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg_.listen_host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("PpComm: invalid listen_host: " + cfg_.listen_host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("PpComm: bind() failed on port " + std::to_string(cfg_.listen_port));
        }
        if (::listen(listen_fd_, 8) != 0) {
            throw std::runtime_error("PpComm: listen() failed");
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("PpComm: getsockname() failed");
        }
        return (int)ntohs(addr.sin_port);
    }

    void accept_upstream(const PpHandshakeInfo& local_hs) {
        if (listen_fd_ == kInvalidSocket) {
            (void)bind_listener();
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_ = local_hs;
            local_info_.magic = kPpMagic;
            local_info_.protocol_version = kPpProtocolVersion;
            if ((local_info_.flags & 0xFu) == 0u) {
                local_info_.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
        }

        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(100, cfg_.timeout_ms * 6));
        while (true) {
            int rem_ms = remaining_ms(deadline);
            if (rem_ms <= 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                throw std::runtime_error("PpComm: timed out waiting for upstream peer");
            }
            if (!wait_fd(listen_fd_, false, rem_ms)) continue;
            socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd == kInvalidSocket) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                throw std::runtime_error("PpComm: accept() failed");
            }
            set_socket_opts(fd);
            upstream_fd_ = fd;
            break;
        }

        PpFrameHeader fh{};
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE ||
            fh.payload_bytes != sizeof(PpHandshakeInfo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            throw std::runtime_error("PpComm: invalid upstream handshake frame");
        }
        PpHandshakeInfo up_hs{};
        if (!recv_exact_timeout(upstream_fd_, &up_hs, sizeof(up_hs), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            throw std::runtime_error("PpComm: failed reading upstream handshake payload");
        }

        PpHandshakeStatus st = validate_pp_adjacent_handshake(up_hs, local_info_);
        PpHandshakeAck ack{};
        ack.status = (uint32_t)st;
        ack.peer_layer_start = local_info_.layer_start;
        ack.peer_layer_end = local_info_.layer_end;
        ack.peer_stage_rank = local_info_.stage_rank;
        ack.peer_free_mem_bytes = local_info_.free_mem_bytes;
        ack.peer_bw_gbps = local_info_.bw_gbps;
        ack.reserved = (local_info_.flags & 0xFu);
        (void)send_frame(upstream_fd_, PpMsgType::PP_MSG_HANDSHAKE_ACK, &ack, sizeof(ack), cfg_.timeout_ms);

        if (st != PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            throw std::runtime_error(std::string("PpComm: upstream handshake rejected: ") +
                                     pp_handshake_status_str(st));
        }
        peer_upstream_free_mem_ = up_hs.free_mem_bytes;
        peer_upstream_bw_gbps_ = up_hs.bw_gbps;
        {
            std::string ep = format_peer_endpoint(upstream_fd_);
            std::lock_guard<std::mutex> lk(peer_mu_);
            upstream_peer_.known = true;
            upstream_peer_.connected = true;
            upstream_peer_.stage_rank = up_hs.stage_rank;
            upstream_peer_.layer_start = up_hs.layer_start;
            upstream_peer_.layer_end = up_hs.layer_end;
            upstream_peer_.backend = pp_backend_from_flags(up_hs.flags);
            upstream_peer_.endpoint = ep.empty() ? "upstream" : std::move(ep);
        }
    }

    void connect_downstream(const PpHandshakeInfo& local_hs) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_ = local_hs;
            local_info_.magic = kPpMagic;
            local_info_.protocol_version = kPpProtocolVersion;
            if ((local_info_.flags & 0xFu) == 0u) {
                local_info_.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
        }

        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(100, cfg_.timeout_ms));
        socket_t fd = kInvalidSocket;
        while (true) {
            fd = try_connect_once(cfg_.next_host, cfg_.next_port);
            if (fd != kInvalidSocket) break;
            if (remaining_ms(deadline) <= 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                throw std::runtime_error("PpComm: failed to connect to downstream " +
                                         cfg_.next_host + ":" + std::to_string(cfg_.next_port));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        set_socket_opts(fd);
        downstream_fd_ = fd;

        if (!send_frame(downstream_fd_, PpMsgType::PP_MSG_HANDSHAKE, &local_info_, sizeof(local_info_), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed sending downstream handshake");
        }

        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE_ACK ||
            fh.payload_bytes != sizeof(PpHandshakeAck)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: invalid downstream handshake ack");
        }
        PpHandshakeAck ack{};
        if (!recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed reading downstream handshake ack");
        }
        if (ack.status != (uint32_t)PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error(std::string("PpComm: downstream handshake rejected: ") +
                                     pp_handshake_status_str(static_cast<PpHandshakeStatus>(ack.status)));
        }
        if (ack.peer_layer_start != local_info_.layer_end + 1) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: downstream layer range not adjacent");
        }
        peer_downstream_free_mem_ = ack.peer_free_mem_bytes;
        peer_downstream_bw_gbps_ = ack.peer_bw_gbps;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            downstream_peer_.known = true;
            downstream_peer_.connected = true;
            downstream_peer_.stage_rank = ack.peer_stage_rank;
            downstream_peer_.layer_start = ack.peer_layer_start;
            downstream_peer_.layer_end = ack.peer_layer_end;
            downstream_peer_.backend = pp_backend_from_flags(ack.reserved);
            downstream_peer_.endpoint = cfg_.next_host + ":" + std::to_string(cfg_.next_port);
        }
    }

    bool send_activations(uint64_t req_seq, int32_t slot_id, int32_t pos, int32_t T,
                          uint32_t flags, const uint16_t* data) {
        if (downstream_fd_ == kInvalidSocket || T <= 0 || !data) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t elems = (uint64_t)T * (uint64_t)local_info_.num_streams * (uint64_t)local_info_.hidden_dim;
        const uint64_t data_bytes = elems * sizeof(uint16_t);
        if (data_bytes > 0x7FFFFFFFull - sizeof(PpActivationHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpActivationHeader ah{};
        ah.req_seq = req_seq;
        ah.slot_id = slot_id;
        ah.pos = pos;
        ah.T = T;
        ah.flags = flags;
        ah.num_streams = local_info_.num_streams;
        ah.hidden_dim = local_info_.hidden_dim;

        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_ACTIVATIONS;
        fh.payload_bytes = (uint32_t)(sizeof(PpActivationHeader) + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        last_act_send_ns_.store(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count()),
            std::memory_order_relaxed);
        bool ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, &ah, sizeof(ah), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, data, (size_t)data_bytes, cfg_.timeout_ms);
        if (!ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        telemetry_.activations_sent.fetch_add(1u, std::memory_order_relaxed);
        telemetry_.record_handoff_ms(ms);
        return true;
    }

    bool send_token_return(uint64_t req_seq, int32_t slot_id, int32_t token_id, int32_t accepted_len,
                           const int32_t* extra_tokens = nullptr, int32_t num_tokens = 1) {
        if (upstream_fd_ == kInvalidSocket || num_tokens < 1) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpTokenReturnMsg tr{};
        tr.req_seq = req_seq;
        tr.slot_id = slot_id;
        tr.token_id = token_id;
        tr.accepted_len = accepted_len;
        tr.num_tokens = num_tokens;
        const size_t extra_bytes = (num_tokens > 1 && extra_tokens) ? ((size_t)num_tokens * sizeof(int32_t)) : 0u;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_TOKEN_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(tr) + extra_bytes);
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &tr, sizeof(tr), cfg_.timeout_ms) &&
                  (extra_bytes == 0 || send_exact_timeout(upstream_fd_, extra_tokens, extra_bytes, cfg_.timeout_ms));
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_token_return(PpTokenReturnMsg& out_msg, std::vector<int32_t>* out_extra_tokens = nullptr) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_TOKEN_RETURN ||
            fh.payload_bytes < sizeof(PpTokenReturnMsg)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_msg, sizeof(out_msg), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t extra_bytes = fh.payload_bytes - sizeof(PpTokenReturnMsg);
        if (extra_bytes > 0) {
            if (extra_bytes % sizeof(int32_t) != 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::vector<int32_t> tmp(extra_bytes / sizeof(int32_t));
            if (!recv_exact_timeout(downstream_fd_, tmp.data(), extra_bytes, cfg_.timeout_ms)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (out_extra_tokens) *out_extra_tokens = std::move(tmp);
        } else if (out_extra_tokens) {
            out_extra_tokens->clear();
        }
        record_roundtrip_if_armed();
        return true;
    }

    bool send_logits_return(uint64_t req_seq, int32_t slot_id, int32_t num_rows, uint32_t vocab_size,
                            const float* logits) {
        if (upstream_fd_ == kInvalidSocket || num_rows <= 0 || vocab_size == 0 || !logits) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t bytes = (uint64_t)num_rows * (uint64_t)vocab_size * sizeof(float);
        if (bytes > 0x7FFFFFFFull - sizeof(PpLogitsReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpLogitsReturnHeader lh{};
        lh.req_seq = req_seq;
        lh.slot_id = slot_id;
        lh.num_rows = num_rows;
        lh.vocab_size = vocab_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_LOGITS_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(lh) + bytes);
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &lh, sizeof(lh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, logits, (size_t)bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_logits_return(PpLogitsReturnHeader& out_hdr, std::vector<float>& out_logits) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_LOGITS_RETURN ||
            fh.payload_bytes < sizeof(PpLogitsReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)std::max(0, out_hdr.num_rows) *
                                        (uint64_t)out_hdr.vocab_size * sizeof(float);
        if (fh.payload_bytes - sizeof(PpLogitsReturnHeader) != expected_bytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_logits.resize((size_t)out_hdr.num_rows * (size_t)out_hdr.vocab_size);
        if (expected_bytes > 0 &&
            !recv_exact_timeout(downstream_fd_, out_logits.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        record_roundtrip_if_armed();
        return true;
    }

    bool send_batch_activations(uint64_t req_seq, int32_t batch_size, const int32_t* slot_ids,
                                const int32_t* positions, uint32_t flags, const uint16_t* data) {
        if (downstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize ||
            !slot_ids || !positions || !data ||
            local_info_.num_streams == 0u || local_info_.hidden_dim == 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t meta_bytes = (uint64_t)batch_size * 2ull * sizeof(int32_t);
        const uint64_t max_act_bytes = kPpMaxPayloadBytes - sizeof(PpBatchActivationHeader) - meta_bytes;
        const uint64_t max_act_elems = max_act_bytes / sizeof(uint16_t);
        const uint64_t b_streams = (uint64_t)batch_size * (uint64_t)local_info_.num_streams;
        if (b_streams == 0u || (uint64_t)local_info_.hidden_dim > max_act_elems / b_streams) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t data_bytes = b_streams * (uint64_t)local_info_.hidden_dim * sizeof(uint16_t);

        PpBatchActivationHeader bh{};
        bh.req_seq = req_seq;
        bh.batch_size = batch_size;
        bh.flags = flags;
        bh.num_streams = local_info_.num_streams;
        bh.hidden_dim = local_info_.hidden_dim;

        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_ACTIVATIONS;
        fh.payload_bytes = (uint32_t)(sizeof(PpBatchActivationHeader) + meta_bytes + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        const size_t idx_bytes = (size_t)batch_size * sizeof(int32_t);
        bool ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, &bh, sizeof(bh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, slot_ids, idx_bytes, cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, positions, idx_bytes, cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, data, (size_t)data_bytes, cfg_.timeout_ms);
        if (!ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        telemetry_.record_handoff_ms(ms);
        return true;
    }

    bool send_batch_token_return(uint64_t req_seq, int32_t batch_size, const int32_t* token_ids) {
        if (upstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize || !token_ids) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t tok_bytes = (uint64_t)batch_size * sizeof(int32_t);
        PpBatchTokenReturnHeader th{};
        th.req_seq = req_seq;
        th.batch_size = batch_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_TOKEN_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(th) + tok_bytes);
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &th, sizeof(th), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, token_ids, (size_t)tok_bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_batch_token_return(PpBatchTokenReturnHeader& out_hdr, std::vector<int32_t>& out_tokens) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_TOKEN_RETURN ||
            fh.payload_bytes < sizeof(PpBatchTokenReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (out_hdr.batch_size < 1 || out_hdr.batch_size > kPpMaxBatchSize) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)out_hdr.batch_size * sizeof(int32_t);
        if (fh.payload_bytes - sizeof(PpBatchTokenReturnHeader) != expected_bytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_tokens.resize((size_t)out_hdr.batch_size);
        if (!recv_exact_timeout(downstream_fd_, out_tokens.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool send_batch_logits_return(uint64_t req_seq, int32_t batch_size, uint32_t vocab_size, const float* logits) {
        if (upstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize ||
            vocab_size == 0u || vocab_size > kPpMaxVocabSize || !logits) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_bytes = kPpMaxPayloadBytes - sizeof(PpBatchLogitsReturnHeader);
        if ((uint64_t)vocab_size > (max_bytes / sizeof(float)) / (uint64_t)batch_size) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t bytes = (uint64_t)batch_size * (uint64_t)vocab_size * sizeof(float);
        PpBatchLogitsReturnHeader lh{};
        lh.req_seq = req_seq;
        lh.batch_size = batch_size;
        lh.vocab_size = vocab_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_LOGITS_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(lh) + bytes);
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &lh, sizeof(lh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, logits, (size_t)bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_batch_logits_return(PpBatchLogitsReturnHeader& out_hdr, std::vector<float>& out_logits) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_LOGITS_RETURN ||
            fh.payload_bytes < sizeof(PpBatchLogitsReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (out_hdr.batch_size < 1 || out_hdr.batch_size > kPpMaxBatchSize ||
            out_hdr.vocab_size == 0u || out_hdr.vocab_size > kPpMaxVocabSize) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_bytes = kPpMaxPayloadBytes - sizeof(PpBatchLogitsReturnHeader);
        if ((uint64_t)out_hdr.vocab_size > (max_bytes / sizeof(float)) / (uint64_t)out_hdr.batch_size) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)out_hdr.batch_size * (uint64_t)out_hdr.vocab_size * sizeof(float);
        if (fh.payload_bytes - sizeof(PpBatchLogitsReturnHeader) != expected_bytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_logits.resize((size_t)out_hdr.batch_size * (size_t)out_hdr.vocab_size);
        if (!recv_exact_timeout(downstream_fd_, out_logits.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool send_reset_slot(int32_t slot_id, uint64_t req_seq = 0) {
        if (downstream_fd_ == kInvalidSocket) return false;
        PpResetSlotMsg m{};
        m.req_seq = req_seq;
        m.slot_id = slot_id;
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_RESET_SLOT, &m, sizeof(m), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_rollback_slot(int32_t slot_id, int32_t new_pos, uint64_t req_seq = 0) {
        if (downstream_fd_ == kInvalidSocket) return false;
        PpRollbackSlotMsg m{};
        m.req_seq = req_seq;
        m.slot_id = slot_id;
        m.new_pos = new_pos;
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_ROLLBACK_SLOT, &m, sizeof(m), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_heartbeat_and_wait(uint64_t seq, int timeout_ms_override = -1) {
        if (downstream_fd_ == kInvalidSocket) return false;
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : cfg_.timeout_ms;
        PpHeartbeatMsg hb{};
        hb.seq = seq;
        hb.timestamp_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
        if (!send_frame(downstream_fd_, PpMsgType::PP_MSG_HEARTBEAT, &hb, sizeof(hb), tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        PpHeartbeatMsg ack{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HEARTBEAT_ACK ||
            fh.payload_bytes != sizeof(ack) ||
            !recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), tmo) ||
            ack.seq != seq) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool send_heartbeat_ack(uint64_t seq) {
        if (upstream_fd_ == kInvalidSocket) return false;
        PpHeartbeatMsg ack{};
        ack.seq = seq;
        ack.timestamp_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        return send_frame(upstream_fd_, PpMsgType::PP_MSG_HEARTBEAT_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
    }

    bool send_shutdown() {
        if (downstream_fd_ == kInvalidSocket) return false;
        return send_frame(downstream_fd_, PpMsgType::PP_MSG_SHUTDOWN, nullptr, 0, cfg_.timeout_ms);
    }

    bool recv_next_upstream_message(
        PpMsgType& out_type,
        PpActivationHeader* out_act_hdr,
        std::vector<uint16_t>* out_act_data,
        PpResetSlotMsg* out_reset,
        PpRollbackSlotMsg* out_rollback,
        PpHeartbeatMsg* out_hb,
        PpBatchActivationMsg* out_batch_act = nullptr,
        int wait_timeout_ms = -1) {
        if (upstream_fd_ == kInvalidSocket) return false;
        PpFrameHeader fh{};
        const int first_tmo = (wait_timeout_ms > 0) ? wait_timeout_ms : 0;
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), first_tmo)) {
            return false;
        }
        if (fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_type = static_cast<PpMsgType>(fh.msg_type);
        switch (out_type) {
            case PpMsgType::PP_MSG_ACTIVATIONS: {
                if (fh.payload_bytes < sizeof(PpActivationHeader)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                PpActivationHeader ah{};
                if (!recv_exact_timeout(upstream_fd_, &ah, sizeof(ah), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t expected = (uint64_t)std::max(0, ah.T) * (uint64_t)ah.num_streams *
                                          (uint64_t)ah.hidden_dim * sizeof(uint16_t);
                if (fh.payload_bytes - sizeof(PpActivationHeader) != expected) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                std::vector<uint16_t> buf((size_t)(expected / sizeof(uint16_t)));
                if (expected > 0 && !recv_exact_timeout(upstream_fd_, buf.data(), (size_t)expected, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_act_hdr) *out_act_hdr = ah;
                if (out_act_data) *out_act_data = std::move(buf);
                telemetry_.activations_recv.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            case PpMsgType::PP_MSG_BATCH_ACTIVATIONS: {
                if (fh.payload_bytes < sizeof(PpBatchActivationHeader)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                PpBatchActivationHeader bh{};
                if (!recv_exact_timeout(upstream_fd_, &bh, sizeof(bh), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (bh.batch_size < 1 || bh.batch_size > kPpMaxBatchSize ||
                    bh.num_streams == 0u || bh.hidden_dim == 0u) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t meta_bytes = (uint64_t)bh.batch_size * 2ull * sizeof(int32_t);
                if (fh.payload_bytes - sizeof(PpBatchActivationHeader) < meta_bytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t max_act_bytes = kPpMaxPayloadBytes - sizeof(PpBatchActivationHeader) - meta_bytes;
                const uint64_t max_act_elems = max_act_bytes / sizeof(uint16_t);
                const uint64_t b_streams = (uint64_t)bh.batch_size * (uint64_t)bh.num_streams;
                if ((uint64_t)bh.hidden_dim > max_act_elems / b_streams) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t act_elems = b_streams * (uint64_t)bh.hidden_dim;
                const uint64_t act_bytes = act_elems * sizeof(uint16_t);
                if (fh.payload_bytes - sizeof(PpBatchActivationHeader) != meta_bytes + act_bytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                std::vector<int32_t> slot_ids((size_t)bh.batch_size);
                std::vector<int32_t> positions((size_t)bh.batch_size);
                std::vector<uint16_t> buf((size_t)act_elems);
                const size_t idx_bytes = (size_t)bh.batch_size * sizeof(int32_t);
                if (!recv_exact_timeout(upstream_fd_, slot_ids.data(), idx_bytes, cfg_.timeout_ms) ||
                    !recv_exact_timeout(upstream_fd_, positions.data(), idx_bytes, cfg_.timeout_ms) ||
                    !recv_exact_timeout(upstream_fd_, buf.data(), (size_t)act_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_batch_act) {
                    out_batch_act->hdr = bh;
                    out_batch_act->slot_ids = std::move(slot_ids);
                    out_batch_act->positions = std::move(positions);
                    out_batch_act->data = std::move(buf);
                }
                return true;
            }
            case PpMsgType::PP_MSG_RESET_SLOT: {
                PpResetSlotMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_reset) *out_reset = m;
                return true;
            }
            case PpMsgType::PP_MSG_ROLLBACK_SLOT: {
                PpRollbackSlotMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_rollback) *out_rollback = m;
                return true;
            }
            case PpMsgType::PP_MSG_HEARTBEAT: {
                PpHeartbeatMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_hb) *out_hb = m;
                return true;
            }
            case PpMsgType::PP_MSG_SHUTDOWN: {
                return fh.payload_bytes == 0;
            }
            default: {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
    }

private:
    struct PeerStageInfo {
        bool known = false;
        bool connected = false;
        uint32_t stage_rank = 0;
        int32_t layer_start = 0;
        int32_t layer_end = -1;
        PpBackendId backend = PpBackendId::Unknown;
        std::string endpoint;
    };

    PpConfig cfg_;
    PpHandshakeInfo local_info_{};
    PpTelemetry telemetry_;
    std::atomic<bool> failed_over_{false};
    std::atomic<uint64_t> last_act_send_ns_{0};
    mutable std::mutex peer_mu_;
    PeerStageInfo upstream_peer_{};
    PeerStageInfo downstream_peer_{};

    socket_t listen_fd_ = kInvalidSocket;
    socket_t upstream_fd_ = kInvalidSocket;
    socket_t downstream_fd_ = kInvalidSocket;

    uint64_t peer_downstream_free_mem_ = 0;
    float peer_downstream_bw_gbps_ = 0.0f;
    uint64_t peer_upstream_free_mem_ = 0;
    float peer_upstream_bw_gbps_ = 0.0f;

    void record_roundtrip_if_armed() {
        const uint64_t start_ns = last_act_send_ns_.exchange(0u, std::memory_order_relaxed);
        if (start_ns == 0u) return;
        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        if (now_ns >= start_ns) {
            telemetry_.record_rtt_ms(static_cast<double>(now_ns - start_ns) / 1e6);
        }
    }

    static std::string format_peer_endpoint(socket_t fd) {
        sockaddr_in addr{};
        socklen_t len = sizeof(addr);
        if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return {};
        char ip[INET_ADDRSTRLEN] = {0};
        if (!::inet_ntop(AF_INET, &addr.sin_addr, ip, sizeof(ip))) return {};
        return std::string(ip) + ":" + std::to_string(ntohs(addr.sin_port));
    }

    void close_upstream() {
        if (upstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(upstream_fd_);
            upstream_fd_ = kInvalidSocket;
        }
    }

    void close_downstream() {
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
    }

    static int remaining_ms(std::chrono::steady_clock::time_point deadline) {
        auto d = std::chrono::duration_cast<std::chrono::milliseconds>(
                     deadline - std::chrono::steady_clock::now())
                     .count();
        return (d > 0) ? (int)d : 0;
    }

    static void set_socket_opts(socket_t fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
#else
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) {
            (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
#endif
    }

    static bool wait_fd(socket_t fd, bool for_write, int timeout_ms) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd = fd;
        pfd.events = for_write ? POLLWRNORM : POLLRDNORM;
        int r = ::WSAPoll(&pfd, 1, timeout_ms);
        return r > 0 && ((pfd.revents & (for_write ? POLLWRNORM : POLLRDNORM)) ||
                         (pfd.revents & (POLLHUP | POLLERR)));
#else
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = for_write ? POLLOUT : POLLIN;
        for (;;) {
            int r = ::poll(&pfd, 1, timeout_ms);
            if (r < 0 && errno == EINTR) continue;
            return r > 0 && ((pfd.revents & (for_write ? POLLOUT : POLLIN)) ||
                             (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)));
        }
#endif
    }

    static socket_t try_connect_once(const std::string& host, int port) {
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        const std::string port_s = std::to_string(port);
        if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            return kInvalidSocket;
        }
        socket_t fd = kInvalidSocket;
        for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd == kInvalidSocket) continue;
            if (::connect(fd, rp->ai_addr, (int)rp->ai_addrlen) == 0) {
                break;
            }
            ink::win32::close_socket(fd);
            fd = kInvalidSocket;
        }
        ::freeaddrinfo(res);
        return fd;
    }

    bool send_exact_timeout(socket_t fd, const void* buf, size_t n, int timeout_ms) {
        const auto* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        while (sent < n) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(n - sent, 0x7FFFFFFFull);
            int r = ::send(fd, reinterpret_cast<const char*>(p + sent), chunk, flags);
            if (r < 0) {
                int err = WSAGetLastError();
                if (err == WSAEINTR) continue;
                if (err == WSAEWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, true, rem)) return false;
                    continue;
                }
                return false;
            }
#else
            ssize_t r = ::send(fd, p + sent, n - sent, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, true, rem)) return false;
                    continue;
                }
                return false;
            }
#endif
            if (r == 0) return false;
            sent += (size_t)r;
            telemetry_.bytes_sent.fetch_add((uint64_t)r, std::memory_order_relaxed);
        }
        return true;
    }

    bool recv_exact_timeout(socket_t fd, void* buf, size_t n, int timeout_ms) {
        auto* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        while (got < n) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(n - got, 0x7FFFFFFFull);
            int r = ::recv(fd, reinterpret_cast<char*>(p + got), chunk, 0);
            if (r < 0) {
                int err = WSAGetLastError();
                if (err == WSAEINTR) continue;
                if (err == WSAEWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, false, rem)) return false;
                    continue;
                }
                return false;
            }
#else
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, false, rem)) return false;
                    continue;
                }
                return false;
            }
#endif
            if (r == 0) return false;
            got += (size_t)r;
            telemetry_.bytes_recv.fetch_add((uint64_t)r, std::memory_order_relaxed);
        }
        return true;
    }

    bool send_frame(socket_t fd, PpMsgType type, const void* payload, uint32_t payload_bytes, int timeout_ms) {
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)type;
        fh.payload_bytes = payload_bytes;
        if (!send_exact_timeout(fd, &fh, sizeof(fh), timeout_ms)) return false;
        if (payload_bytes > 0 && payload) {
            if (!send_exact_timeout(fd, payload, payload_bytes, timeout_ms)) return false;
        }
        return true;
    }
};

}
