#pragma once
#include "sampling.hpp"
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
constexpr uint16_t kPpProtocolVersion = 2u;

constexpr uint32_t kPpActFlagWantLogits = 1u << 0;
constexpr uint32_t kPpActFlagAllLogits = 1u << 1;
constexpr uint32_t kPpActFlagFp16 = 1u << 2;
constexpr uint32_t kPpActFlagTailSample = 1u << 3;

constexpr uint32_t kPpAssignFlagRebalance = 1u << 0;
constexpr uint32_t kPpAssignFlagPromoteToTail = 1u << 1;

constexpr int32_t kPpMaxBatchSize = 256;
constexpr uint32_t kPpMaxVocabSize = 1048576u;
constexpr uint64_t kPpMaxPayloadBytes = 0x7FFFFFFFull;

constexpr uint32_t kPpHandshakeFlagStandby = 1u << 4;
constexpr uint32_t kPpHandshakeFlagAckChain = 1u << 5;
constexpr uint32_t kPpHandshakeFlagRebalanceBypass = 1u << 6;
constexpr uint32_t kPpHandshakeTpSizeShift = 8u;
constexpr uint32_t kPpHandshakeTpSizeMask = 0xFFu;
constexpr uint32_t kPpHandshakeTotalMemShift = 16u;
constexpr uint64_t kPpHandshakeTotalMemUnitBytes = 128ull * 1024ull * 1024ull;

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
    PP_MSG_ASSIGN_LAYERS = 14,
    PP_MSG_ASSIGN_LAYERS_ACK = 15,
    PP_MSG_DOWNSTREAM_FAILED = 16,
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

struct PpStageMemReport {
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
};
static_assert(sizeof(PpStageMemReport) == 16, "PpStageMemReport must be 16 bytes");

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

struct PpSamplingParams {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    uint64_t seed = 0;
};
static_assert(sizeof(PpSamplingParams) == 24, "PpSamplingParams must be 24 bytes");

inline uint64_t draw_pp_step_seed(std::mt19937& rng) {
    const uint64_t lo = static_cast<uint64_t>(rng());
    const uint64_t hi = static_cast<uint64_t>(rng());
    return (hi << 32) | lo;
}

inline int32_t pp_sample_token(
    const float* logits, int vocab_size, const PpSamplingParams& params, float softcap = 0.0f) {
    if (params.temp <= 0.0f) {
        return argmax_token(logits, vocab_size);
    }
    std::mt19937 step_rng(static_cast<uint32_t>(params.seed ^ (params.seed >> 32)));
    return sample_token(logits, vocab_size, params.temp, params.top_p, step_rng,
                        softcap, -1, 0.0f, params.top_k, params.min_p, nullptr);
}

struct PpBatchActivationMsg {
    PpBatchActivationHeader hdr{};
    std::vector<int32_t> slot_ids;
    std::vector<int32_t> positions;
    std::vector<PpSamplingParams> sample_params;
    std::vector<uint16_t> data;
};

struct PpAssignLayersHeader {
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint16_t world_size = 1;
    uint16_t stage_rank = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(PpAssignLayersHeader) == 16, "PpAssignLayersHeader must be 16 bytes");

struct PpAssignLayersAckHeader {
    uint32_t status = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint32_t reserved = 0;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
};
static_assert(sizeof(PpAssignLayersAckHeader) == 32, "PpAssignLayersAckHeader must be 32 bytes");

struct PpDownstreamFailedHeader {
    uint64_t req_seq = 0;
    uint32_t failed_stage_rank = 0;
    uint32_t surviving_stages = 0;
};
static_assert(sizeof(PpDownstreamFailedHeader) == 16, "PpDownstreamFailedHeader must be 16 bytes");

struct PpStageCapacityInfo {
    uint32_t stage_rank = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint32_t flags = 0;
    uint64_t free_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint16_t listen_port = 0;
    uint16_t reserved = 0;
    char listen_host[256] = {};
};
static_assert(sizeof(PpStageCapacityInfo) == 288, "PpStageCapacityInfo must be 288 bytes");

struct PpNodeCapacity {
    uint64_t free_mem_bytes = 0;
    double bw_gbps = 0.0;
    int32_t pinned_start = -1;
    int32_t pinned_end = -1;
    uint32_t tp_size = 1;
};

inline PpNodeCapacity aggregate_tp_stage_capacity(const std::vector<PpNodeCapacity>& rank_caps) {
    PpNodeCapacity agg{};
    if (rank_caps.empty()) {
        agg.tp_size = 1u;
        return agg;
    }
    agg.tp_size = static_cast<uint32_t>(rank_caps.size());
    uint64_t min_free = rank_caps[0].free_mem_bytes;
    for (const auto& c : rank_caps) {
        if (c.free_mem_bytes < min_free) min_free = c.free_mem_bytes;
        agg.bw_gbps += c.bw_gbps;
    }
    const uint64_t tp_u64 = static_cast<uint64_t>(agg.tp_size);
    agg.free_mem_bytes = (min_free > UINT64_MAX / tp_u64) ? UINT64_MAX : (min_free * tp_u64);
    agg.pinned_start = rank_caps[0].pinned_start;
    agg.pinned_end = rank_caps[0].pinned_end;
    return agg;
}

struct PpLayerSlice {
    int layer_start = 0;
    int layer_end = -1;
    int num_layers() const { return (layer_end >= layer_start) ? (layer_end - layer_start + 1) : 0; }
};

struct PpConfig {
    PpRole role = PpRole::Disabled;
    int layer_start = 0;
    int layer_end = -1;
    bool auto_layers = false;
    std::string next_host;
    int next_port = 0;
    std::string listen_host = "0.0.0.0";
    int listen_port = 0;
    int timeout_ms = 5000;
    bool local_fallback = false;
    uint64_t free_mem_bytes = 0;
    uint64_t total_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t tp_size = 1u;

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

inline uint32_t pp_encode_handshake_flags(
    PpBackendId backend, bool standby, uint32_t tp_size = 1u, uint64_t total_mem_bytes = 0u) {
    uint32_t f = (static_cast<uint32_t>(backend) & 0xFu) | kPpHandshakeFlagAckChain;
    if (standby) f |= kPpHandshakeFlagStandby;
    const uint32_t clamped_tp = std::min<uint32_t>(std::max<uint32_t>(1u, tp_size), 255u);
    f |= (clamped_tp & kPpHandshakeTpSizeMask) << kPpHandshakeTpSizeShift;
    const uint64_t units = (total_mem_bytes + kPpHandshakeTotalMemUnitBytes - 1u) / kPpHandshakeTotalMemUnitBytes;
    const uint32_t clamped_units = static_cast<uint32_t>(std::min<uint64_t>(units, 0xFFFFull));
    f |= (clamped_units & 0xFFFFu) << kPpHandshakeTotalMemShift;
    return f;
}

inline bool pp_handshake_is_standby(uint32_t flags) {
    return (flags & kPpHandshakeFlagStandby) != 0u;
}

inline uint32_t pp_handshake_tp_size(uint32_t flags) {
    const uint32_t tp = (flags >> kPpHandshakeTpSizeShift) & kPpHandshakeTpSizeMask;
    return tp > 0u ? tp : 1u;
}

inline uint64_t pp_handshake_total_mem_bytes(uint32_t flags) {
    const uint64_t units = static_cast<uint64_t>((flags >> kPpHandshakeTotalMemShift) & 0xFFFFu);
    return units * kPpHandshakeTotalMemUnitBytes;
}

struct PpStageTelemetryNode {
    uint32_t rank = 0;
    std::string role = "head";
    std::string endpoint = "local";
    std::string backend = "unknown";
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t layer_count = 0;
    uint32_t tp_size = 1;
    std::string status = "READY";
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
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
    uint64_t cluster_gpu_mem_used_bytes = 0;
    uint64_t cluster_gpu_mem_total_bytes = 0;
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

inline bool parse_pp_layer_spec(const std::string& s, int& start_out, int& end_out, bool& auto_out) {
    if (s == "auto") {
        auto_out = true;
        start_out = 0;
        end_out = -1;
        return true;
    }
    auto_out = false;
    return parse_pp_layer_range(s, start_out, end_out);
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

inline bool parse_pp_listen_spec(const std::string& s, std::string& host_out, int& port_out) {
    if (s.empty()) return false;
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos) {
        for (char c : s) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long p = std::stoll(s);
            if (p < 1 || p > 65535) return false;
            host_out.clear();
            port_out = (int)p;
            return true;
        } catch (...) {
            return false;
        }
    }
    return parse_pp_host_port(s, host_out, port_out);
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

inline std::vector<PpLayerSlice> compute_proportional_layer_splits_unpinned(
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

inline std::vector<PpLayerSlice> compute_proportional_layer_splits(
    int num_layers, uint64_t bytes_per_layer, const std::vector<PpNodeCapacity>& nodes) {
    if (num_layers <= 0) {
        throw std::runtime_error("compute_proportional_layer_splits: num_layers must be > 0");
    }
    if (nodes.empty()) {
        throw std::runtime_error("compute_proportional_layer_splits: nodes must be non-empty");
    }
    bool any_pinned = false;
    for (const auto& nd : nodes) {
        if (nd.pinned_start >= 0 || nd.pinned_end >= 0) {
            any_pinned = true;
            break;
        }
    }
    if (!any_pinned) {
        return compute_proportional_layer_splits_unpinned(num_layers, bytes_per_layer, nodes);
    }

    const size_t n = nodes.size();
    std::vector<PpLayerSlice> out(n);
    int prev_end = -1;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n && nodes[j].pinned_start < 0 && nodes[j].pinned_end < 0) {
            ++j;
        }
        if (j < n) {
            const int ps = nodes[j].pinned_start;
            const int pe = nodes[j].pinned_end;
            if (ps < 0 || pe < ps || pe >= num_layers) {
                throw std::runtime_error("compute_proportional_layer_splits: invalid pinned layer range");
            }
            if (j == 0 && ps != 0) {
                throw std::runtime_error("compute_proportional_layer_splits: pinned head stage must start at 0");
            }
            if (j + 1 == n && pe != num_layers - 1) {
                throw std::runtime_error("compute_proportional_layer_splits: pinned tail stage must end at last layer");
            }
            if (ps <= prev_end) {
                throw std::runtime_error("compute_proportional_layer_splits: overlapping pinned layer ranges");
            }
            const int gap_start = prev_end + 1;
            const int gap_layers = ps - gap_start;
            if (j > i) {
                if (gap_layers <= 0) {
                    throw std::runtime_error("compute_proportional_layer_splits: no layers left for standby stages");
                }
                std::vector<PpNodeCapacity> sub(nodes.begin() + (ptrdiff_t)i, nodes.begin() + (ptrdiff_t)j);
                auto sub_splits = compute_proportional_layer_splits_unpinned(gap_layers, bytes_per_layer, sub);
                for (size_t k = 0; k < sub_splits.size(); ++k) {
                    out[i + k].layer_start = gap_start + sub_splits[k].layer_start;
                    out[i + k].layer_end = gap_start + sub_splits[k].layer_end;
                }
            } else if (gap_layers != 0) {
                throw std::runtime_error("compute_proportional_layer_splits: gap between adjacent pinned stages");
            }
            out[j].layer_start = ps;
            out[j].layer_end = pe;
            prev_end = pe;
            i = j + 1;
        } else {
            const int gap_start = prev_end + 1;
            const int gap_layers = num_layers - gap_start;
            if (gap_layers <= 0) {
                throw std::runtime_error("compute_proportional_layer_splits: no trailing layers for standby stages");
            }
            std::vector<PpNodeCapacity> sub(nodes.begin() + (ptrdiff_t)i, nodes.end());
            auto sub_splits = compute_proportional_layer_splits_unpinned(gap_layers, bytes_per_layer, sub);
            for (size_t k = 0; k < sub_splits.size(); ++k) {
                out[i + k].layer_start = gap_start + sub_splits[k].layer_start;
                out[i + k].layer_end = gap_start + sub_splits[k].layer_end;
            }
            prev_end = num_layers - 1;
            i = n;
        }
    }
    if (prev_end != num_layers - 1) {
        throw std::runtime_error("compute_proportional_layer_splits: pinned ranges do not cover all layers");
    }
    return out;
}

inline PpHandshakeStatus validate_pp_assign_layers(
    const PpAssignLayersHeader& hdr, int num_hidden_layers, PpRole role) {
    if (num_hidden_layers <= 0) return PpHandshakeStatus::TotalLayersMismatch;
    if (hdr.layer_start < 0 || hdr.layer_end < hdr.layer_start || hdr.layer_end >= num_hidden_layers) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (hdr.world_size == 0 || hdr.stage_rank >= hdr.world_size) {
        return PpHandshakeStatus::InvalidRange;
    }
    const PpRole effective_role =
        ((hdr.flags & kPpAssignFlagPromoteToTail) != 0u) ? PpRole::Tail : role;
    if (effective_role == PpRole::Head && hdr.layer_start != 0) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (effective_role == PpRole::Tail && hdr.layer_end != num_hidden_layers - 1) {
        return PpHandshakeStatus::InvalidRange;
    }
    return PpHandshakeStatus::Ok;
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
    const bool up_standby = pp_handshake_is_standby(upstream.flags);
    const bool dn_standby = pp_handshake_is_standby(downstream.flags);
    if (!up_standby &&
        (upstream.layer_start < 0 || upstream.layer_end < upstream.layer_start ||
         upstream.layer_end >= upstream.num_hidden_layers)) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (!dn_standby &&
        (downstream.layer_start < 0 || downstream.layer_end < downstream.layer_start ||
         downstream.layer_end >= downstream.num_hidden_layers)) {
        return PpHandshakeStatus::InvalidRange;
    }
    const bool bypass_rebalance =
        ((upstream.flags | downstream.flags) & kPpHandshakeFlagRebalanceBypass) != 0u;
    if (!up_standby && !dn_standby && !bypass_rebalance && downstream.layer_start != upstream.layer_end + 1) {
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
    ~PpComm() {
        if (cfg_.role == PpRole::Head && !is_failed_over() && !shutdown_sent_ &&
            downstream_fd_ != kInvalidSocket) {
            (void)send_shutdown();
        }
        close_all();
    }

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

    uint32_t active_stage_count() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        uint32_t count = 1u;
        for (const auto& dc : downstream_chain_) {
            if (!dc.failed_over) ++count;
        }
        return count;
    }

    uint32_t max_world_size() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return static_cast<uint32_t>(1u + downstream_chain_.size());
    }

    bool can_rebalance() const {
        return cfg_.role == PpRole::Head && !is_failed_over() &&
               downstream_fd_ != kInvalidSocket && active_stage_count() >= 3u;
    }

    uint32_t downstream_stage_rank() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return downstream_peer_.known ? downstream_peer_.stage_rank : (local_info_.stage_rank + 1u);
    }

    bool is_upstream_connected() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return upstream_fd_ != kInvalidSocket && upstream_peer_.connected;
    }

    bool bypass_direct_downstream_on_failure() {
        size_t dead_idx = static_cast<size_t>(-1);
        size_t next_idx = static_cast<size_t>(-1);
        std::string target_host;
        int target_port = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                if (downstream_chain_[i].failed_over) continue;
                if (dead_idx == static_cast<size_t>(-1)) {
                    dead_idx = i;
                } else {
                    next_idx = i;
                    target_host = downstream_chain_[i].dial_host;
                    target_port = downstream_chain_[i].dial_port;
                    break;
                }
            }
        }
        if (next_idx == static_cast<size_t>(-1) || target_host.empty() || target_port <= 0) {
            close_downstream_on_failure();
            return false;
        }
        if (!connect_downstream_bypass(target_host, target_port)) {
            close_downstream_on_failure();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (dead_idx < downstream_chain_.size()) {
                downstream_chain_[dead_idx].connected = false;
                downstream_chain_[dead_idx].failed_over = true;
                downstream_chain_[dead_idx].layer_start = 0;
                downstream_chain_[dead_idx].layer_end = -1;
            }
            if (next_idx < downstream_chain_.size()) {
                downstream_chain_[next_idx].connected = true;
                downstream_chain_[next_idx].failed_over = false;
                downstream_peer_ = downstream_chain_[next_idx];
            }
            cfg_.next_host = target_host;
            cfg_.next_port = target_port;
        }
        return true;
    }

    void close_downstream_on_failure() {
        close_downstream();
        std::lock_guard<std::mutex> lk(peer_mu_);
        downstream_peer_.connected = false;
        for (auto& dc : downstream_chain_) {
            dc.connected = false;
            dc.failed_over = true;
            dc.layer_start = 0;
            dc.layer_end = -1;
        }
    }

    bool send_downstream_failed(uint64_t req_seq, uint32_t failed_stage_rank, uint32_t surviving_stages) {
        if (upstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpDownstreamFailedHeader df{};
        df.req_seq = req_seq;
        df.failed_stage_rank = failed_stage_rank;
        df.surviving_stages = surviving_stages;
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_DOWNSTREAM_FAILED, &df, sizeof(df), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool consume_downstream_failed(PpDownstreamFailedHeader& out) {
        if (!has_downstream_failed_) return false;
        out = last_downstream_failed_;
        has_downstream_failed_ = false;
        last_downstream_failed_ = PpDownstreamFailedHeader{};
        if (cfg_.role != PpRole::Head && out.failed_stage_rank > local_info_.stage_rank) {
            const bool truncate_beyond = (out.surviving_stages <= out.failed_stage_rank);
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                const bool is_dead = (dc.stage_rank == out.failed_stage_rank) ||
                                     (truncate_beyond && dc.stage_rank > out.failed_stage_rank);
                if (is_dead) {
                    dc.connected = false;
                    dc.failed_over = true;
                    dc.layer_start = 0;
                    dc.layer_end = -1;
                }
            }
        }
        return true;
    }

    bool wait_for_downstream_failed(PpDownstreamFailedHeader& out, int wait_ms = -1) {
        if (consume_downstream_failed(out)) return true;
        if (cfg_.role != PpRole::Head || is_failed_over() || downstream_fd_ == kInvalidSocket) {
            return false;
        }
        const uint32_t active = active_stage_count();
        if (active < 3u) return false;
        const int tmo = (wait_ms > 0)
            ? wait_ms
            : std::max(cfg_.timeout_ms, 500) * static_cast<int>(active - 1u);
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED ||
            fh.payload_bytes != sizeof(PpDownstreamFailedHeader)) {
            return false;
        }
        return recv_exact_timeout(downstream_fd_, &out, sizeof(out), cfg_.timeout_ms);
    }

    bool rebalance_surviving_stages(
        int total_layers, uint64_t bytes_per_layer, int dead_stage_rank,
        int& new_local_start, int& new_local_end, bool truncate_beyond_dead = false) {
        if (cfg_.role != PpRole::Head || total_layers <= 0 || dead_stage_rank < 1) {
            return false;
        }
        std::vector<PpNodeCapacity> surviving_nodes;
        std::vector<size_t> surviving_chain_indices;
        std::string bypass_host;
        int bypass_port = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            PpNodeCapacity head_cap{};
            head_cap.free_mem_bytes = local_info_.free_mem_bytes;
            head_cap.bw_gbps = static_cast<double>(local_info_.bw_gbps);
            head_cap.tp_size = pp_handshake_tp_size(local_info_.flags);
            surviving_nodes.push_back(head_cap);
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                const auto& dc = downstream_chain_[i];
                if (dc.failed_over || dc.stage_rank == static_cast<uint32_t>(dead_stage_rank)) {
                    continue;
                }
                if (truncate_beyond_dead && dead_stage_rank > 1 &&
                    dc.stage_rank > static_cast<uint32_t>(dead_stage_rank)) {
                    continue;
                }
                PpNodeCapacity c{};
                c.free_mem_bytes = dc.free_mem_bytes;
                c.bw_gbps = static_cast<double>(dc.bw_gbps);
                c.tp_size = dc.tp_size;
                surviving_nodes.push_back(c);
                surviving_chain_indices.push_back(i);
                if (dead_stage_rank == 1 && bypass_host.empty()) {
                    bypass_host = dc.dial_host;
                    bypass_port = dc.dial_port;
                }
            }
        }

        if (surviving_nodes.size() == 1u) {
            if (!cfg_.local_fallback) return false;
            if (bytes_per_layer > 0u &&
                surviving_nodes[0].free_mem_bytes / bytes_per_layer < static_cast<uint64_t>(total_layers)) {
                return false;
            }
            mark_failed_over();
            {
                std::lock_guard<std::mutex> lk(peer_mu_);
                cfg_.layer_start = 0;
                cfg_.layer_end = total_layers - 1;
                local_info_.layer_start = 0;
                local_info_.layer_end = total_layers - 1;
                if (local_info_.num_hidden_layers <= 0) {
                    local_info_.num_hidden_layers = total_layers;
                }
                local_info_.world_size = 1u;
            }
            new_local_start = 0;
            new_local_end = total_layers - 1;
            return true;
        }

        if (dead_stage_rank == 1) {
            if (bypass_host.empty() || bypass_port <= 0) return false;
        } else if (downstream_fd_ == kInvalidSocket) {
            return false;
        }

        std::vector<PpLayerSlice> splits;
        try {
            splits = compute_proportional_layer_splits(total_layers, bytes_per_layer, surviving_nodes);
        } catch (...) {
            return false;
        }
        if (splits.size() != surviving_nodes.size()) return false;

        const uint16_t new_world = static_cast<uint16_t>(splits.size());
        PpAssignLayersHeader head_check{};
        head_check.layer_start = splits[0].layer_start;
        head_check.layer_end = splits[0].layer_end;
        head_check.world_size = new_world;
        head_check.stage_rank = 0u;
        head_check.flags = kPpAssignFlagRebalance;
        if (validate_pp_assign_layers(head_check, total_layers, PpRole::Head) != PpHandshakeStatus::Ok) {
            return false;
        }

        std::vector<PpAssignLayersHeader> down_assigns;
        down_assigns.reserve(splits.size() - 1u);
        for (size_t i = 1; i < splits.size(); ++i) {
            PpAssignLayersHeader h{};
            h.layer_start = splits[i].layer_start;
            h.layer_end = splits[i].layer_end;
            h.world_size = new_world;
            h.stage_rank = static_cast<uint16_t>(i);
            h.flags = kPpAssignFlagRebalance;
            const bool is_new_tail = (i + 1u == splits.size());
            if (is_new_tail) {
                h.flags |= kPpAssignFlagPromoteToTail;
            }
            const PpRole r = is_new_tail ? PpRole::Tail : PpRole::Worker;
            if (validate_pp_assign_layers(h, total_layers, r) != PpHandshakeStatus::Ok) {
                return false;
            }
            down_assigns.push_back(h);
        }

        if (dead_stage_rank == 1) {
            if (!connect_downstream_bypass(bypass_host, bypass_port)) {
                return false;
            }
        }

        if (!send_assign_layers(down_assigns)) return false;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (!recv_assign_layers_ack_chain(down_acks) || down_acks.empty() ||
            down_acks[0].status != static_cast<uint32_t>(PpHandshakeStatus::Ok)) {
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = splits[0].layer_start;
            cfg_.layer_end = splits[0].layer_end;
            local_info_.layer_start = splits[0].layer_start;
            local_info_.layer_end = splits[0].layer_end;
            local_info_.world_size = new_world;
            local_info_.stage_rank = 0u;
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                const bool is_dead = (dc.stage_rank == static_cast<uint32_t>(dead_stage_rank)) ||
                                     (truncate_beyond_dead && dead_stage_rank > 1 &&
                                      dc.stage_rank > static_cast<uint32_t>(dead_stage_rank));
                if (is_dead) {
                    dc.connected = false;
                    dc.failed_over = true;
                    dc.layer_start = 0;
                    dc.layer_end = -1;
                }
            }
            for (size_t k = 0; k < surviving_chain_indices.size() && k < down_assigns.size(); ++k) {
                auto& dc = downstream_chain_[surviving_chain_indices[k]];
                dc.stage_rank = down_assigns[k].stage_rank;
                dc.layer_start = down_assigns[k].layer_start;
                dc.layer_end = down_assigns[k].layer_end;
                dc.connected = true;
                dc.failed_over = false;
                if (k < down_acks.size() && down_acks[k].gpu_mem_total_bytes > 0u) {
                    dc.gpu_mem_used_bytes = down_acks[k].gpu_mem_used_bytes;
                    dc.gpu_mem_total_bytes = down_acks[k].gpu_mem_total_bytes;
                }
            }
            if (!surviving_chain_indices.empty()) {
                const auto& first = downstream_chain_[surviving_chain_indices[0]];
                downstream_peer_ = first;
                if (dead_stage_rank == 1 && !first.dial_host.empty() && first.dial_port > 0) {
                    cfg_.next_host = first.dial_host;
                    cfg_.next_port = first.dial_port;
                }
            }
        }
        telemetry_.fallbacks.fetch_add(1u, std::memory_order_relaxed);
        errors_baseline_.store(telemetry_.errors.load(std::memory_order_relaxed), std::memory_order_relaxed);
        new_local_start = splits[0].layer_start;
        new_local_end = splits[0].layer_end;
        return true;
    }

    template <typename LoaderFn>
    bool apply_rebalance_assignment(
        const std::vector<PpAssignLayersHeader>& chain,
        PpAssignLayersHeader& out_local_assign,
        LoaderFn&& loader) {
        if (upstream_fd_ == kInvalidSocket || chain.empty()) return false;
        const PpAssignLayersHeader& mine = chain[0];
        const int num_layers = local_info_.num_hidden_layers;
        const PpHandshakeStatus st = validate_pp_assign_layers(mine, num_layers, cfg_.role);
        if (st != PpHandshakeStatus::Ok) {
            PpAssignLayersAckHeader nack{};
            nack.status = static_cast<uint32_t>(st);
            nack.layer_start = mine.layer_start;
            nack.layer_end = mine.layer_end;
            (void)send_assign_layers_ack(nack);
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const bool promote_to_tail = (mine.flags & kPpAssignFlagPromoteToTail) != 0u;
        bool forwarded = false;
        if (promote_to_tail) {
            close_downstream_on_failure();
        } else if (cfg_.role == PpRole::Worker && chain.size() > 1u) {
            std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
            if (!send_assign_layers(rest)) {
                PpAssignLayersAckHeader nack{};
                nack.status = static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                (void)send_assign_layers_ack(nack);
                return false;
            }
            forwarded = true;
        }

        out_local_assign = mine;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (promote_to_tail) {
                cfg_.role = PpRole::Tail;
            }
            cfg_.layer_start = mine.layer_start;
            cfg_.layer_end = mine.layer_end;
            local_info_.layer_start = mine.layer_start;
            local_info_.layer_end = mine.layer_end;
            local_info_.world_size = mine.world_size;
            local_info_.stage_rank = mine.stage_rank;
            if (upstream_peer_.known) {
                upstream_peer_.layer_end = mine.layer_start - 1;
                if (upstream_peer_.stage_rank == 0u) upstream_peer_.layer_start = 0;
            }
            if (!promote_to_tail) {
                size_t assign_idx = 1u;
                for (auto& dc : downstream_chain_) {
                    if (dc.failed_over) continue;
                    if (assign_idx < chain.size()) {
                        dc.stage_rank = chain[assign_idx].stage_rank;
                        dc.layer_start = chain[assign_idx].layer_start;
                        dc.layer_end = chain[assign_idx].layer_end;
                        dc.connected = true;
                        dc.failed_over = false;
                        if (assign_idx == 1u) {
                            downstream_peer_.stage_rank = dc.stage_rank;
                            downstream_peer_.layer_start = dc.layer_start;
                            downstream_peer_.layer_end = dc.layer_end;
                        }
                        ++assign_idx;
                    } else {
                        dc.connected = false;
                        dc.failed_over = true;
                        dc.layer_start = 0;
                        dc.layer_end = -1;
                    }
                }
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(mine.layer_start, mine.layer_end, promote_to_tail, mem_used, mem_total);

        bool down_ok = true;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (forwarded) {
            down_ok = recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                      down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        }
        bool up_supports_ack_chain = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (forwarded && down_ok) {
                apply_downstream_mem_acks_locked(down_acks);
            }
        }

        PpAssignLayersAckHeader ack{};
        ack.status = (local_ok && down_ok)
            ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
            : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
        ack.layer_start = mine.layer_start;
        ack.layer_end = mine.layer_end;
        ack.gpu_mem_used_bytes = mem_used;
        ack.gpu_mem_total_bytes = mem_total;
        std::vector<PpAssignLayersAckHeader> ack_chain;
        ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
        ack_chain.push_back(ack);
        if (up_supports_ack_chain && forwarded && down_ok) {
            ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
        }
        if (!send_assign_layers_ack_chain(ack_chain)) return false;
        if (local_ok && down_ok) {
            errors_baseline_.store(telemetry_.errors.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return local_ok && down_ok;
    }

    void mark_failed_over() {
        bool was_failed = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            const int32_t total_layers = infer_total_layers_locked();
            if (cfg_.role == PpRole::Head) {
                if (total_layers > 0) {
                    cfg_.layer_start = 0;
                    cfg_.layer_end = total_layers - 1;
                    local_info_.layer_start = 0;
                    local_info_.layer_end = total_layers - 1;
                    if (local_info_.num_hidden_layers <= 0) {
                        local_info_.num_hidden_layers = total_layers;
                    }
                }
                local_info_.world_size = 1u;
            }
            downstream_peer_.connected = false;
            downstream_peer_.failed_over = true;
            downstream_peer_.layer_start = 0;
            downstream_peer_.layer_end = -1;
            for (auto& dc : downstream_chain_) {
                dc.connected = false;
                dc.failed_over = true;
                dc.layer_start = 0;
                dc.layer_end = -1;
            }
            was_failed = failed_over_.exchange(true, std::memory_order_acq_rel);
        }
        if (!was_failed) {
            telemetry_.fallbacks.fetch_add(1u, std::memory_order_relaxed);
        }
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
    }

    bool local_fallback_enabled() const noexcept {
        return cfg_.local_fallback;
    }

    bool try_local_fallback_after_replay_failure(int total_layers, int& out_layer_start, int& out_layer_end) {
        if (cfg_.role != PpRole::Head || !cfg_.local_fallback || total_layers <= 0) {
            return false;
        }
        mark_failed_over();
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = 0;
            cfg_.layer_end = total_layers - 1;
            local_info_.layer_start = 0;
            local_info_.layer_end = total_layers - 1;
            if (local_info_.num_hidden_layers <= 0) {
                local_info_.num_hidden_layers = total_layers;
            }
            local_info_.world_size = 1u;
        }
        out_layer_start = 0;
        out_layer_end = total_layers - 1;
        return true;
    }

    void set_local_gpu_mem(uint64_t used_bytes, uint64_t total_bytes) {
        std::lock_guard<std::mutex> lk(peer_mu_);
        local_gpu_mem_used_bytes_ = used_bytes;
        local_gpu_mem_total_bytes_ = total_bytes;
    }

    PpTelemetrySnapshot snapshot_telemetry() const {
        PpTelemetrySnapshot snap;
        PpHandshakeInfo local_hs{};
        PeerStageInfo up_peer{};
        PeerStageInfo down_peer{};
        std::vector<PeerStageInfo> down_chain;
        uint64_t local_mem_used = 0u;
        uint64_t local_mem_total = 0u;
        PpRole cfg_role = PpRole::Disabled;
        int32_t cfg_layer_start = 0;
        int32_t cfg_layer_end = -1;
        bool failed_over = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_hs = local_info_;
            up_peer = upstream_peer_;
            down_peer = downstream_peer_;
            down_chain = downstream_chain_;
            local_mem_used = local_gpu_mem_used_bytes_;
            local_mem_total = local_gpu_mem_total_bytes_;
            cfg_role = cfg_.role;
            cfg_layer_start = cfg_.layer_start;
            cfg_layer_end = cfg_.layer_end;
            failed_over = failed_over_.load(std::memory_order_acquire);
        }

        const uint64_t sent_acts = telemetry_.activations_sent.load(std::memory_order_relaxed);
        const uint64_t recv_acts = telemetry_.activations_recv.load(std::memory_order_relaxed);
        const uint64_t handoffs = telemetry_.handoffs.load(std::memory_order_relaxed);
        const uint64_t bytes_tx = telemetry_.bytes_sent.load(std::memory_order_relaxed);
        const uint64_t bytes_rx = telemetry_.bytes_recv.load(std::memory_order_relaxed);
        const uint64_t errors = telemetry_.errors.load(std::memory_order_relaxed);
        const bool has_active_errors = (errors > errors_baseline_.load(std::memory_order_relaxed));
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
            un.tp_size = up_peer.tp_size > 0u ? up_peer.tp_size : 1u;
            un.status = up_peer.connected ? (has_active_errors ? "DEGRADED" : "READY") : "DEGRADED";
            un.gpu_mem_used_bytes = up_peer.gpu_mem_used_bytes;
            un.gpu_mem_total_bytes = up_peer.gpu_mem_total_bytes;
            un.handoffs = recv_acts;
            un.bytes_tx = bytes_rx;
            un.bytes_rx = bytes_tx;
            un.rtt_ema_ms = rtt_ema;
            un.fallbacks = 0u;
            snap.nodes.push_back(std::move(un));
        }

        PpStageTelemetryNode local_node;
        int32_t loc_start = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_start : cfg_layer_start;
        int32_t loc_end = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_end : cfg_layer_end;
        if (failed_over && cfg_role == PpRole::Head && local_hs.num_hidden_layers > 0) {
            loc_start = 0;
            loc_end = local_hs.num_hidden_layers - 1;
        }
        local_node.rank = local_hs.stage_rank;
        local_node.role = role_label(cfg_role);
        local_node.endpoint = "local";
        PpBackendId loc_be = pp_backend_from_flags(local_hs.flags);
        if (loc_be == PpBackendId::Unknown) loc_be = pp_detect_local_backend();
        local_node.backend = pp_backend_name(loc_be);
        local_node.layer_start = loc_start;
        local_node.layer_end = loc_end;
        local_node.layer_count = calc_layer_count(loc_start, loc_end);
        local_node.tp_size = (cfg_.tp_size > 1u) ? cfg_.tp_size : pp_handshake_tp_size(local_hs.flags);
        local_node.status = "READY";
        if (local_mem_total > 0u) {
            local_node.gpu_mem_used_bytes = local_mem_used;
            local_node.gpu_mem_total_bytes = local_mem_total;
        } else {
            uint64_t hs_total = pp_handshake_total_mem_bytes(local_hs.flags);
            if (hs_total == 0u) hs_total = cfg_.total_mem_bytes;
            const uint64_t hs_free = (local_hs.free_mem_bytes > 0u) ? local_hs.free_mem_bytes : cfg_.free_mem_bytes;
            compute_mem_from_capacity(hs_total, hs_free, local_node.gpu_mem_used_bytes, local_node.gpu_mem_total_bytes);
        }
        local_node.handoffs = (handoffs > 0u) ? handoffs : recv_acts;
        local_node.bytes_tx = bytes_tx;
        local_node.bytes_rx = bytes_rx;
        local_node.rtt_ema_ms = rtt_ema;
        local_node.fallbacks = 0u;
        snap.nodes.push_back(std::move(local_node));

        if (!down_chain.empty()) {
            bool assigned_direct_bytes = false;
            for (size_t idx = 0; idx < down_chain.size(); ++idx) {
                const auto& dc = down_chain[idx];
                PpStageTelemetryNode dn;
                dn.rank = dc.stage_rank;
                const bool is_last = (idx + 1 == down_chain.size());
                const bool stage_failed = failed_over || dc.failed_over;
                const bool has_more =
                    (!stage_failed && local_hs.num_hidden_layers > 0 && dc.layer_end >= 0 &&
                     dc.layer_end + 1 < local_hs.num_hidden_layers);
                const bool reaches_last_layer =
                    (!stage_failed && local_hs.num_hidden_layers > 0 &&
                     dc.layer_end == local_hs.num_hidden_layers - 1);
                dn.role = (reaches_last_layer || (is_last && !has_more)) ? "tail" : "middle";
                dn.endpoint = !dc.endpoint.empty()
                    ? dc.endpoint
                    : (idx == 0 ? (cfg_.next_host + ":" + std::to_string(cfg_.next_port)) : "downstream");
                dn.backend = pp_backend_name(dc.backend);
                dn.layer_start = stage_failed ? 0 : dc.layer_start;
                dn.layer_end = stage_failed ? -1 : dc.layer_end;
                dn.layer_count = stage_failed ? 0 : calc_layer_count(dc.layer_start, dc.layer_end);
                dn.tp_size = dc.tp_size > 0u ? dc.tp_size : 1u;
                if (stage_failed) {
                    dn.status = "FAILOVER";
                } else if (!down_peer.connected || !dc.connected || has_active_errors) {
                    dn.status = "DEGRADED";
                } else {
                    dn.status = "READY";
                }
                dn.gpu_mem_used_bytes = dc.gpu_mem_used_bytes;
                dn.gpu_mem_total_bytes = dc.gpu_mem_total_bytes;
                dn.handoffs = handoffs;
                if (!stage_failed && !assigned_direct_bytes) {
                    dn.bytes_tx = bytes_rx;
                    dn.bytes_rx = bytes_tx;
                    assigned_direct_bytes = true;
                }
                dn.rtt_ema_ms = rtt_ema;
                dn.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(dn));
            }
            const auto& last_dc = down_chain.back();
            if (!failed_over && !last_dc.failed_over && local_hs.num_hidden_layers > 0 &&
                last_dc.layer_end >= 0 && last_dc.layer_end + 1 < local_hs.num_hidden_layers) {
                PpStageTelemetryNode tail_inferred;
                tail_inferred.rank = last_dc.stage_rank + 1u;
                tail_inferred.role = "tail";
                tail_inferred.endpoint = "downstream";
                tail_inferred.backend = "unknown";
                tail_inferred.layer_start = last_dc.layer_end + 1;
                tail_inferred.layer_end = local_hs.num_hidden_layers - 1;
                tail_inferred.layer_count = calc_layer_count(tail_inferred.layer_start, tail_inferred.layer_end);
                tail_inferred.tp_size = 1u;
                tail_inferred.status = failed_over
                    ? "FAILOVER"
                    : ((!down_peer.connected || has_active_errors) ? "DEGRADED" : "READY");
                tail_inferred.handoffs = handoffs;
                tail_inferred.rtt_ema_ms = rtt_ema;
                tail_inferred.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(tail_inferred));
            }
        } else if (down_peer.known || (!cfg_.next_host.empty() && cfg_.next_port > 0)) {
            PpStageTelemetryNode dn;
            const bool stage_failed = failed_over || down_peer.failed_over;
            dn.rank = down_peer.known ? down_peer.stage_rank : (local_hs.stage_rank + 1u);
            const int32_t d_start = down_peer.known ? down_peer.layer_start : (loc_end >= 0 ? loc_end + 1 : 0);
            const int32_t d_end = down_peer.known ? down_peer.layer_end : (local_hs.num_hidden_layers > 0 ? local_hs.num_hidden_layers - 1 : -1);
            const bool has_remaining_after_down =
                (!stage_failed && local_hs.num_hidden_layers > 0 && d_end >= 0 && d_end + 1 < local_hs.num_hidden_layers);
            const bool is_tail = !has_remaining_after_down &&
                                 ((local_hs.num_hidden_layers > 0 && d_end >= local_hs.num_hidden_layers - 1) ||
                                  (cfg_role == PpRole::Worker) ||
                                  (local_hs.world_size <= 2u));
            dn.role = is_tail ? "tail" : "middle";
            dn.endpoint = !down_peer.endpoint.empty()
                ? down_peer.endpoint
                : (cfg_.next_host + ":" + std::to_string(cfg_.next_port));
            dn.backend = pp_backend_name(down_peer.backend);
            dn.layer_start = stage_failed ? 0 : d_start;
            dn.layer_end = stage_failed ? -1 : d_end;
            dn.layer_count = stage_failed ? 0 : calc_layer_count(d_start, d_end);
            dn.tp_size = down_peer.known && down_peer.tp_size > 0u ? down_peer.tp_size : 1u;
            if (stage_failed) {
                dn.status = "FAILOVER";
            } else if (!down_peer.connected || has_active_errors) {
                dn.status = "DEGRADED";
            } else {
                dn.status = "READY";
            }
            dn.gpu_mem_used_bytes = down_peer.gpu_mem_used_bytes;
            dn.gpu_mem_total_bytes = down_peer.gpu_mem_total_bytes;
            dn.handoffs = handoffs;
            dn.bytes_tx = bytes_rx;
            dn.bytes_rx = bytes_tx;
            dn.rtt_ema_ms = rtt_ema;
            dn.fallbacks = fallbacks;
            snap.nodes.push_back(std::move(dn));

            if (!stage_failed && down_peer.known && local_hs.num_hidden_layers > 0 &&
                down_peer.layer_end >= 0 && down_peer.layer_end + 1 < local_hs.num_hidden_layers) {
                PpStageTelemetryNode tail_inferred;
                tail_inferred.rank = down_peer.stage_rank + 1u;
                tail_inferred.role = "tail";
                tail_inferred.endpoint = "downstream";
                tail_inferred.backend = "unknown";
                tail_inferred.layer_start = down_peer.layer_end + 1;
                tail_inferred.layer_end = local_hs.num_hidden_layers - 1;
                tail_inferred.layer_count = calc_layer_count(tail_inferred.layer_start, tail_inferred.layer_end);
                tail_inferred.tp_size = 1u;
                tail_inferred.status = failed_over
                    ? "FAILOVER"
                    : ((!down_peer.connected || has_active_errors) ? "DEGRADED" : "READY");
                tail_inferred.handoffs = handoffs;
                tail_inferred.rtt_ema_ms = rtt_ema;
                tail_inferred.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(tail_inferred));
            }
        }

        if (!snap.nodes.empty()) {
            if (snap.nodes[0].role == "head") {
                for (size_t i = 0; i < snap.nodes.size(); ++i) {
                    snap.nodes[i].rank = static_cast<uint32_t>(i);
                }
            } else {
                for (size_t i = 1; i < snap.nodes.size(); ++i) {
                    snap.nodes[i].rank = snap.nodes[i - 1].rank + 1u;
                }
            }
        }

        snap.totals.split_mode = "dense";
        snap.totals.stage_count = static_cast<uint32_t>(snap.nodes.size());
        uint32_t sum_layers = 0u;
        for (const auto& n : snap.nodes) {
            if (n.status == "READY") {
                ++snap.totals.ready_stages;
                snap.totals.cluster_gpu_mem_used_bytes += n.gpu_mem_used_bytes;
                snap.totals.cluster_gpu_mem_total_bytes += n.gpu_mem_total_bytes;
            } else if (n.status == "FAILOVER") {
                ++snap.totals.fallback_stages;
            }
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
        auto shutdown_and_close = [](socket_t& fd) {
            if (fd != kInvalidSocket) {
                socket_t s = fd;
                fd = kInvalidSocket;
#ifdef _WIN32
                ::shutdown(s, SD_BOTH);
#else
                ::shutdown(s, SHUT_RDWR);
#endif
                ink::win32::close_socket(s);
            }
        };
        shutdown_and_close(downstream_fd_);
        shutdown_and_close(upstream_fd_);
        shutdown_and_close(listen_fd_);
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
            local_info_.flags |= kPpHandshakeFlagAckChain;
        }
        std::string err;
        if (!accept_upstream_impl(std::max(100, cfg_.timeout_ms * 6), err)) {
            throw std::runtime_error(err.empty() ? "PpComm: accept_upstream failed" : err);
        }
    }

    bool accept_upstream_reconnection(int wait_timeout_ms = -1) {
        close_upstream();
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            upstream_peer_.connected = false;
        }
        if (listen_fd_ == kInvalidSocket) {
            return false;
        }
        std::string err;
        return accept_upstream_impl(wait_timeout_ms, err);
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
            local_info_.flags |= kPpHandshakeFlagAckChain;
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
        shutdown_sent_ = false;

        if (!send_frame(downstream_fd_, PpMsgType::PP_MSG_HANDSHAKE, &local_info_, sizeof(local_info_), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed sending downstream handshake");
        }

        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE_ACK ||
            fh.payload_bytes < sizeof(PpHandshakeAck) ||
            ((fh.payload_bytes - sizeof(PpHandshakeAck)) % sizeof(PpStageCapacityInfo)) != 0u) {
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
        const size_t extra_count = (fh.payload_bytes - sizeof(PpHandshakeAck)) / sizeof(PpStageCapacityInfo);
        std::vector<PpStageCapacityInfo> extra_caps(extra_count);
        if (extra_count > 0 &&
            !recv_exact_timeout(downstream_fd_, extra_caps.data(),
                                extra_count * sizeof(PpStageCapacityInfo), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed reading downstream capacity chain");
        }
        if (ack.status != (uint32_t)PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error(std::string("PpComm: downstream handshake rejected: ") +
                                     pp_handshake_status_str(static_cast<PpHandshakeStatus>(ack.status)));
        }
        const bool any_standby =
            pp_handshake_is_standby(local_info_.flags) || pp_handshake_is_standby(ack.reserved);
        if (!any_standby && ack.peer_layer_start != local_info_.layer_end + 1) {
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
            downstream_peer_.tp_size = pp_handshake_tp_size(ack.reserved);
            downstream_peer_.flags = ack.reserved;
            downstream_peer_.free_mem_bytes = ack.peer_free_mem_bytes;
            compute_mem_from_capacity(
                pp_handshake_total_mem_bytes(ack.reserved),
                ack.peer_free_mem_bytes,
                downstream_peer_.gpu_mem_used_bytes,
                downstream_peer_.gpu_mem_total_bytes);
            downstream_peer_.bw_gbps = ack.peer_bw_gbps;
            downstream_peer_.dial_host = cfg_.next_host;
            downstream_peer_.dial_port = cfg_.next_port;
            downstream_peer_.endpoint = cfg_.next_host + ":" + std::to_string(cfg_.next_port);

            downstream_chain_.clear();
            downstream_chain_.push_back(downstream_peer_);
            for (const auto& ci : extra_caps) {
                PeerStageInfo pi{};
                pi.known = true;
                pi.connected = true;
                pi.stage_rank = ci.stage_rank;
                pi.layer_start = ci.layer_start;
                pi.layer_end = ci.layer_end;
                pi.backend = pp_backend_from_flags(ci.flags);
                pi.tp_size = pp_handshake_tp_size(ci.flags);
                pi.flags = ci.flags;
                pi.free_mem_bytes = ci.free_mem_bytes;
                compute_mem_from_capacity(
                    pp_handshake_total_mem_bytes(ci.flags),
                    ci.free_mem_bytes,
                    pi.gpu_mem_used_bytes,
                    pi.gpu_mem_total_bytes);
                pi.bw_gbps = ci.bw_gbps;
                const size_t host_len = ::strnlen(ci.listen_host, sizeof(ci.listen_host));
                if (host_len > 0u && ci.listen_port > 0u) {
                    pi.dial_host.assign(ci.listen_host, host_len);
                    pi.dial_port = static_cast<int>(ci.listen_port);
                    pi.endpoint = pi.dial_host + ":" + std::to_string(pi.dial_port);
                } else {
                    pi.endpoint = "downstream";
                }
                downstream_chain_.push_back(std::move(pi));
            }
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                downstream_chain_[i].stage_rank = static_cast<uint32_t>(local_info_.stage_rank + 1u + i);
            }
            if (!downstream_chain_.empty()) {
                downstream_peer_.stage_rank = downstream_chain_[0].stage_rank;
            }
            if (cfg_.role == PpRole::Head) {
                local_info_.world_size = static_cast<uint16_t>(1u + downstream_chain_.size());
            }
        }
    }

    bool has_standby_stage() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        if (pp_handshake_is_standby(local_info_.flags)) return true;
        if (upstream_peer_.known && pp_handshake_is_standby(upstream_peer_.flags)) return true;
        for (const auto& dc : downstream_chain_) {
            if (pp_handshake_is_standby(dc.flags)) return true;
        }
        return false;
    }

    bool send_assign_layers(const std::vector<PpAssignLayersHeader>& chain) {
        if (downstream_fd_ == kInvalidSocket || chain.empty()) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t bytes = static_cast<uint32_t>(chain.size() * sizeof(PpAssignLayersHeader));
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS, chain.data(), bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_assign_layers_ack_chain(std::vector<PpAssignLayersAckHeader>& out_acks, int timeout_ms_override = -1) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : std::max(cfg_.timeout_ms * 12, 30000);
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK ||
            fh.payload_bytes < sizeof(PpAssignLayersAckHeader) ||
            fh.payload_bytes > kPpMaxPayloadBytes ||
            (fh.payload_bytes % sizeof(PpAssignLayersAckHeader)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t count = fh.payload_bytes / sizeof(PpAssignLayersAckHeader);
        out_acks.resize(count);
        if (!recv_exact_timeout(downstream_fd_, out_acks.data(), fh.payload_bytes, tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool recv_assign_layers_ack(PpAssignLayersAckHeader& out_ack, int timeout_ms_override = -1) {
        std::vector<PpAssignLayersAckHeader> acks;
        if (!recv_assign_layers_ack_chain(acks, timeout_ms_override) || acks.empty()) {
            return false;
        }
        out_ack = acks[0];
        return true;
    }

    bool send_assign_layers_ack_chain(const std::vector<PpAssignLayersAckHeader>& acks) {
        if (upstream_fd_ == kInvalidSocket || acks.empty()) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t bytes = static_cast<uint32_t>(acks.size() * sizeof(PpAssignLayersAckHeader));
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK, acks.data(), bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_assign_layers_ack(const PpAssignLayersAckHeader& ack) {
        if (upstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    template <typename LoaderFn>
    bool negotiate_auto_layer_assignment(
        uint64_t bytes_per_layer,
        PpAssignLayersHeader& out_local_assign,
        LoaderFn&& loader) {
        if (cfg_.role != PpRole::Head || downstream_fd_ == kInvalidSocket) return false;
        std::vector<PpNodeCapacity> nodes;
        int num_layers = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            num_layers = local_info_.num_hidden_layers;
            PpNodeCapacity head_cap{};
            head_cap.free_mem_bytes = local_info_.free_mem_bytes;
            head_cap.bw_gbps = static_cast<double>(local_info_.bw_gbps);
            head_cap.tp_size = pp_handshake_tp_size(local_info_.flags);
            if (!pp_handshake_is_standby(local_info_.flags)) {
                head_cap.pinned_start = local_info_.layer_start;
                head_cap.pinned_end = local_info_.layer_end;
            }
            nodes.push_back(head_cap);
            for (const auto& dc : downstream_chain_) {
                PpNodeCapacity c{};
                c.free_mem_bytes = dc.free_mem_bytes;
                c.bw_gbps = static_cast<double>(dc.bw_gbps);
                c.tp_size = dc.tp_size;
                if (!pp_handshake_is_standby(dc.flags)) {
                    c.pinned_start = dc.layer_start;
                    c.pinned_end = dc.layer_end;
                }
                nodes.push_back(c);
            }
        }
        if (nodes.size() < 2u || num_layers <= 0) return false;

        const auto splits = compute_proportional_layer_splits(num_layers, bytes_per_layer, nodes);
        const uint16_t world_size = static_cast<uint16_t>(splits.size());

        out_local_assign.layer_start = splits[0].layer_start;
        out_local_assign.layer_end = splits[0].layer_end;
        out_local_assign.world_size = world_size;
        out_local_assign.stage_rank = 0u;
        out_local_assign.flags = 0u;
        if (validate_pp_assign_layers(out_local_assign, num_layers, PpRole::Head) != PpHandshakeStatus::Ok) {
            return false;
        }

        std::vector<PpAssignLayersHeader> down_assigns;
        down_assigns.reserve(splits.size() - 1u);
        for (size_t i = 1; i < splits.size(); ++i) {
            PpAssignLayersHeader h{};
            h.layer_start = splits[i].layer_start;
            h.layer_end = splits[i].layer_end;
            h.world_size = world_size;
            h.stage_rank = static_cast<uint16_t>(i);
            h.flags = 0u;
            const PpRole r = (i + 1 == splits.size()) ? PpRole::Tail : PpRole::Worker;
            if (validate_pp_assign_layers(h, num_layers, r) != PpHandshakeStatus::Ok) {
                return false;
            }
            down_assigns.push_back(h);
        }

        if (!send_assign_layers(down_assigns)) return false;

        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = out_local_assign.layer_start;
            cfg_.layer_end = out_local_assign.layer_end;
            local_info_.layer_start = out_local_assign.layer_start;
            local_info_.layer_end = out_local_assign.layer_end;
            local_info_.world_size = world_size;
            local_info_.stage_rank = 0u;
            local_info_.flags &= ~kPpHandshakeFlagStandby;
            for (size_t i = 0; i < downstream_chain_.size() && i < down_assigns.size(); ++i) {
                downstream_chain_[i].stage_rank = down_assigns[i].stage_rank;
                downstream_chain_[i].layer_start = down_assigns[i].layer_start;
                downstream_chain_[i].layer_end = down_assigns[i].layer_end;
                downstream_chain_[i].flags &= ~kPpHandshakeFlagStandby;
            }
            if (!downstream_chain_.empty()) {
                downstream_peer_.stage_rank = downstream_chain_[0].stage_rank;
                downstream_peer_.layer_start = downstream_chain_[0].layer_start;
                downstream_peer_.layer_end = downstream_chain_[0].layer_end;
                downstream_peer_.flags = downstream_chain_[0].flags;
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(out_local_assign.layer_start, out_local_assign.layer_end, mem_used, mem_total);
        std::vector<PpAssignLayersAckHeader> acks;
        const bool ack_ok = recv_assign_layers_ack_chain(acks) && !acks.empty();
        const bool status_ok = ack_ok && acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (status_ok) {
                apply_downstream_mem_acks_locked(acks);
            }
        }
        return local_ok && status_ok;
    }

    template <typename LoaderFn>
    bool wait_and_apply_layer_assignment(PpAssignLayersHeader& out_local_assign, LoaderFn&& loader) {
        if (upstream_fd_ == kInvalidSocket) return false;
        const int wait_tmo = std::max(cfg_.timeout_ms * 12, 30000);
        PpFrameHeader fh{};
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), wait_tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_ASSIGN_LAYERS ||
            fh.payload_bytes < sizeof(PpAssignLayersHeader) ||
            (fh.payload_bytes % sizeof(PpAssignLayersHeader)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t count = fh.payload_bytes / sizeof(PpAssignLayersHeader);
        std::vector<PpAssignLayersHeader> chain(count);
        if (!recv_exact_timeout(upstream_fd_, chain.data(), fh.payload_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const PpAssignLayersHeader& mine = chain[0];
        const int num_layers = local_info_.num_hidden_layers;
        const PpHandshakeStatus st = validate_pp_assign_layers(mine, num_layers, cfg_.role);
        if (st != PpHandshakeStatus::Ok) {
            PpAssignLayersAckHeader nack{};
            nack.status = static_cast<uint32_t>(st);
            nack.layer_start = mine.layer_start;
            nack.layer_end = mine.layer_end;
            (void)send_assign_layers_ack(nack);
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        bool forwarded = false;
        if (cfg_.role == PpRole::Worker && chain.size() > 1u) {
            std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
            if (!send_assign_layers(rest)) {
                PpAssignLayersAckHeader nack{};
                nack.status = static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                (void)send_assign_layers_ack(nack);
                return false;
            }
            forwarded = true;
        }

        out_local_assign = mine;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = mine.layer_start;
            cfg_.layer_end = mine.layer_end;
            local_info_.layer_start = mine.layer_start;
            local_info_.layer_end = mine.layer_end;
            local_info_.world_size = mine.world_size;
            local_info_.stage_rank = mine.stage_rank;
            local_info_.flags &= ~kPpHandshakeFlagStandby;
            if (upstream_peer_.known && pp_handshake_is_standby(upstream_peer_.flags)) {
                upstream_peer_.layer_end = mine.layer_start - 1;
                if (upstream_peer_.stage_rank == 0u) upstream_peer_.layer_start = 0;
                upstream_peer_.flags &= ~kPpHandshakeFlagStandby;
            }
            for (size_t i = 0; i < downstream_chain_.size() && (i + 1u) < chain.size(); ++i) {
                downstream_chain_[i].stage_rank = chain[i + 1u].stage_rank;
                downstream_chain_[i].layer_start = chain[i + 1u].layer_start;
                downstream_chain_[i].layer_end = chain[i + 1u].layer_end;
                downstream_chain_[i].flags &= ~kPpHandshakeFlagStandby;
            }
            if (!downstream_chain_.empty() && chain.size() > 1u) {
                downstream_peer_.stage_rank = chain[1].stage_rank;
                downstream_peer_.layer_start = chain[1].layer_start;
                downstream_peer_.layer_end = chain[1].layer_end;
                downstream_peer_.flags &= ~kPpHandshakeFlagStandby;
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(mine.layer_start, mine.layer_end, mem_used, mem_total);

        bool down_ok = true;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (forwarded) {
            down_ok = recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                      down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        }
        bool up_supports_ack_chain = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (forwarded && down_ok) {
                apply_downstream_mem_acks_locked(down_acks);
            }
        }

        PpAssignLayersAckHeader ack{};
        ack.status = (local_ok && down_ok)
            ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
            : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
        ack.layer_start = mine.layer_start;
        ack.layer_end = mine.layer_end;
        ack.gpu_mem_used_bytes = mem_used;
        ack.gpu_mem_total_bytes = mem_total;
        std::vector<PpAssignLayersAckHeader> ack_chain;
        ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
        ack_chain.push_back(ack);
        if (up_supports_ack_chain && forwarded && down_ok) {
            ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
        }
        if (!send_assign_layers_ack_chain(ack_chain)) return false;
        return local_ok && down_ok;
    }

    bool sync_ready_barrier(int timeout_ms_override = -1) {
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : std::max(cfg_.timeout_ms * 12, 30000);
        if (cfg_.role == PpRole::Head) {
            return send_heartbeat_and_wait(0u, tmo);
        }
        if (cfg_.role == PpRole::Worker) {
            if (!send_heartbeat_and_wait(0u, tmo)) return false;
        }
        if (cfg_.role == PpRole::Worker || cfg_.role == PpRole::Tail) {
            PpFrameHeader fh{};
            PpHeartbeatMsg hb{};
            if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), tmo) ||
                fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
                fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HEARTBEAT ||
                fh.payload_bytes != sizeof(hb) ||
                !recv_exact_timeout(upstream_fd_, &hb, sizeof(hb), tmo)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            return send_heartbeat_ack(hb.seq);
        }
        return true;
    }

    bool send_activations(uint64_t req_seq, int32_t slot_id, int32_t pos, int32_t T,
                          uint32_t flags, const uint16_t* data,
                          const PpSamplingParams* sample_params = nullptr) {
        if (downstream_fd_ == kInvalidSocket || T <= 0 || !data) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool tail_sample = (flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (!sample_params || (flags & kPpActFlagWantLogits) != 0u)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t sample_bytes = tail_sample ? sizeof(PpSamplingParams) : 0ull;
        const uint64_t elems = (uint64_t)T * (uint64_t)local_info_.num_streams * (uint64_t)local_info_.hidden_dim;
        const uint64_t data_bytes = elems * sizeof(uint16_t);
        if (data_bytes > 0x7FFFFFFFull - sizeof(PpActivationHeader) - sample_bytes) {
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
        fh.payload_bytes = (uint32_t)(sizeof(PpActivationHeader) + sample_bytes + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        last_act_send_ns_.store(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count()),
            std::memory_order_relaxed);
        bool ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, &ah, sizeof(ah), cfg_.timeout_ms) &&
                  (!tail_sample || send_exact_timeout(downstream_fd_, sample_params, sizeof(PpSamplingParams), cfg_.timeout_ms)) &&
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
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_TOKEN_RETURN ||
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
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_LOGITS_RETURN ||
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
                                const int32_t* positions, uint32_t flags, const uint16_t* data,
                                const PpSamplingParams* sample_params = nullptr) {
        if (downstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize ||
            !slot_ids || !positions || !data ||
            local_info_.num_streams == 0u || local_info_.hidden_dim == 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool tail_sample = (flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (!sample_params || (flags & kPpActFlagWantLogits) != 0u)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t meta_bytes = (uint64_t)batch_size * 2ull * sizeof(int32_t);
        const uint64_t sample_bytes = tail_sample ? ((uint64_t)batch_size * sizeof(PpSamplingParams)) : 0ull;
        const uint64_t max_act_bytes = kPpMaxPayloadBytes - sizeof(PpBatchActivationHeader) - meta_bytes - sample_bytes;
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
        fh.payload_bytes = (uint32_t)(sizeof(PpBatchActivationHeader) + meta_bytes + sample_bytes + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        const size_t idx_bytes = (size_t)batch_size * sizeof(int32_t);
        bool ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, &bh, sizeof(bh), cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, slot_ids, idx_bytes, cfg_.timeout_ms) &&
                  send_exact_timeout(downstream_fd_, positions, idx_bytes, cfg_.timeout_ms) &&
                  (!tail_sample || send_exact_timeout(downstream_fd_, sample_params, (size_t)sample_bytes, cfg_.timeout_ms)) &&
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
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_TOKEN_RETURN ||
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
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_LOGITS_RETURN ||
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
            fh.payload_bytes < sizeof(ack) ||
            fh.payload_bytes > kPpMaxPayloadBytes ||
            ((fh.payload_bytes - sizeof(ack)) % sizeof(PpStageMemReport)) != 0u ||
            !recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), tmo) ||
            ack.seq != seq) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t report_count = (fh.payload_bytes - sizeof(ack)) / sizeof(PpStageMemReport);
        if (report_count > 0u) {
            std::vector<PpStageMemReport> reports(report_count);
            if (!recv_exact_timeout(downstream_fd_, reports.data(),
                                    report_count * sizeof(PpStageMemReport), tmo)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::lock_guard<std::mutex> lk(peer_mu_);
            apply_downstream_mem_reports_locked(reports);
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
        std::vector<PpStageMemReport> reports;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if ((upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u) {
                PpStageMemReport local_rep{};
                if (local_gpu_mem_total_bytes_ > 0u) {
                    local_rep.gpu_mem_used_bytes = local_gpu_mem_used_bytes_;
                    local_rep.gpu_mem_total_bytes = local_gpu_mem_total_bytes_;
                } else {
                    uint64_t hs_total = pp_handshake_total_mem_bytes(local_info_.flags);
                    if (hs_total == 0u) hs_total = cfg_.total_mem_bytes;
                    const uint64_t hs_free =
                        (local_info_.free_mem_bytes > 0u) ? local_info_.free_mem_bytes : cfg_.free_mem_bytes;
                    compute_mem_from_capacity(hs_total, hs_free, local_rep.gpu_mem_used_bytes, local_rep.gpu_mem_total_bytes);
                }
                reports.push_back(local_rep);
                for (const auto& dc : downstream_chain_) {
                    if (!dc.failed_over) {
                        reports.push_back(PpStageMemReport{dc.gpu_mem_used_bytes, dc.gpu_mem_total_bytes});
                    }
                }
            }
        }
        if (reports.empty()) {
            return send_frame(upstream_fd_, PpMsgType::PP_MSG_HEARTBEAT_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
        }
        const size_t extra_bytes = reports.size() * sizeof(PpStageMemReport);
        std::vector<uint8_t> pkt(sizeof(ack) + extra_bytes);
        std::memcpy(pkt.data(), &ack, sizeof(ack));
        std::memcpy(pkt.data() + sizeof(ack), reports.data(), extra_bytes);
        return send_frame(upstream_fd_, PpMsgType::PP_MSG_HEARTBEAT_ACK, pkt.data(),
                          static_cast<uint32_t>(pkt.size()), cfg_.timeout_ms);
    }

    bool send_shutdown() {
        if (downstream_fd_ == kInvalidSocket) return false;
        shutdown_sent_ = true;
        return send_frame(downstream_fd_, PpMsgType::PP_MSG_SHUTDOWN, nullptr, 0, cfg_.timeout_ms);
    }

    bool recv_next_upstream_message(
        PpMsgType& out_type,
        PpActivationHeader* out_act_hdr,
        std::vector<uint16_t>* out_act_data,
        PpResetSlotMsg* out_reset,
        PpRollbackSlotMsg* out_rollback,
        PpHeartbeatMsg* out_hb,
        int wait_timeout_ms) {
        return recv_next_upstream_message(
            out_type, out_act_hdr, out_act_data, out_reset, out_rollback, out_hb, nullptr, wait_timeout_ms);
    }

    bool recv_next_upstream_message(
        PpMsgType& out_type,
        PpActivationHeader* out_act_hdr,
        std::vector<uint16_t>* out_act_data,
        PpResetSlotMsg* out_reset,
        PpRollbackSlotMsg* out_rollback,
        PpHeartbeatMsg* out_hb,
        PpBatchActivationMsg* out_batch_act = nullptr,
        int wait_timeout_ms = -1,
        PpSamplingParams* out_sample_params = nullptr,
        std::vector<PpAssignLayersHeader>* out_assign_chain = nullptr) {
        if (upstream_fd_ == kInvalidSocket) return false;
        PpFrameHeader fh{};
        const int first_tmo = (wait_timeout_ms > 0) ? wait_timeout_ms : 0;
        if (first_tmo > 0 && !wait_fd(upstream_fd_, false, first_tmo)) {
            return false;
        }
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), first_tmo)) {
            std::lock_guard<std::mutex> lk(peer_mu_);
            upstream_peer_.connected = false;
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
                const bool tail_sample = (ah.flags & kPpActFlagTailSample) != 0u;
                if (tail_sample && (ah.flags & kPpActFlagWantLogits) != 0u) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t sample_bytes = tail_sample ? sizeof(PpSamplingParams) : 0ull;
                if (fh.payload_bytes < sizeof(PpActivationHeader) + sample_bytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                PpSamplingParams sp{};
                if (tail_sample && !recv_exact_timeout(upstream_fd_, &sp, sizeof(sp), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t expected = (uint64_t)std::max(0, ah.T) * (uint64_t)ah.num_streams *
                                          (uint64_t)ah.hidden_dim * sizeof(uint16_t);
                if (fh.payload_bytes - sizeof(PpActivationHeader) - sample_bytes != expected) {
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
                if (out_sample_params) *out_sample_params = sp;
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
                const bool tail_sample = (bh.flags & kPpActFlagTailSample) != 0u;
                if (tail_sample && (bh.flags & kPpActFlagWantLogits) != 0u) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t meta_bytes = (uint64_t)bh.batch_size * 2ull * sizeof(int32_t);
                const uint64_t sample_bytes = tail_sample ? ((uint64_t)bh.batch_size * sizeof(PpSamplingParams)) : 0ull;
                if (fh.payload_bytes - sizeof(PpBatchActivationHeader) < meta_bytes + sample_bytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t max_act_bytes = kPpMaxPayloadBytes - sizeof(PpBatchActivationHeader) - meta_bytes - sample_bytes;
                const uint64_t max_act_elems = max_act_bytes / sizeof(uint16_t);
                const uint64_t b_streams = (uint64_t)bh.batch_size * (uint64_t)bh.num_streams;
                if ((uint64_t)bh.hidden_dim > max_act_elems / b_streams) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t act_elems = b_streams * (uint64_t)bh.hidden_dim;
                const uint64_t act_bytes = act_elems * sizeof(uint16_t);
                if (fh.payload_bytes - sizeof(PpBatchActivationHeader) != meta_bytes + sample_bytes + act_bytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                std::vector<int32_t> slot_ids((size_t)bh.batch_size);
                std::vector<int32_t> positions((size_t)bh.batch_size);
                std::vector<PpSamplingParams> sample_params(tail_sample ? (size_t)bh.batch_size : 0u);
                std::vector<uint16_t> buf((size_t)act_elems);
                const size_t idx_bytes = (size_t)bh.batch_size * sizeof(int32_t);
                if (!recv_exact_timeout(upstream_fd_, slot_ids.data(), idx_bytes, cfg_.timeout_ms) ||
                    !recv_exact_timeout(upstream_fd_, positions.data(), idx_bytes, cfg_.timeout_ms) ||
                    (tail_sample && !recv_exact_timeout(upstream_fd_, sample_params.data(), (size_t)sample_bytes, cfg_.timeout_ms)) ||
                    !recv_exact_timeout(upstream_fd_, buf.data(), (size_t)act_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_batch_act) {
                    out_batch_act->hdr = bh;
                    out_batch_act->slot_ids = std::move(slot_ids);
                    out_batch_act->positions = std::move(positions);
                    out_batch_act->sample_params = std::move(sample_params);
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
            case PpMsgType::PP_MSG_ASSIGN_LAYERS: {
                if (fh.payload_bytes < sizeof(PpAssignLayersHeader) ||
                    (fh.payload_bytes % sizeof(PpAssignLayersHeader)) != 0u) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const size_t count = fh.payload_bytes / sizeof(PpAssignLayersHeader);
                std::vector<PpAssignLayersHeader> chain(count);
                if (!recv_exact_timeout(upstream_fd_, chain.data(), fh.payload_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if ((chain[0].flags & kPpAssignFlagRebalance) != 0u && out_assign_chain != nullptr) {
                    *out_assign_chain = std::move(chain);
                    return true;
                }
                const PpAssignLayersHeader& mine = chain[0];
                PpHandshakeStatus st = validate_pp_assign_layers(mine, local_info_.num_hidden_layers, cfg_.role);
                if (st == PpHandshakeStatus::Ok &&
                    (mine.layer_start != local_info_.layer_start || mine.layer_end != local_info_.layer_end)) {
                    st = PpHandshakeStatus::InvalidRange;
                }
                bool down_ok = true;
                std::vector<PpAssignLayersAckHeader> down_acks;
                if (st == PpHandshakeStatus::Ok && cfg_.role == PpRole::Worker && chain.size() > 1u) {
                    std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
                    down_ok = send_assign_layers(rest) &&
                              recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                              down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
                    if (down_ok) {
                        std::lock_guard<std::mutex> lk(peer_mu_);
                        apply_downstream_mem_acks_locked(down_acks);
                    }
                }
                PpAssignLayersAckHeader ack{};
                ack.status = (st == PpHandshakeStatus::Ok && down_ok)
                    ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
                    : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                ack.layer_start = local_info_.layer_start;
                ack.layer_end = local_info_.layer_end;
                bool up_supports_ack_chain = false;
                {
                    std::lock_guard<std::mutex> lk(peer_mu_);
                    up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
                    ack.gpu_mem_used_bytes = local_gpu_mem_used_bytes_;
                    ack.gpu_mem_total_bytes = (local_gpu_mem_total_bytes_ > 0u)
                        ? local_gpu_mem_total_bytes_
                        : cfg_.total_mem_bytes;
                }
                std::vector<PpAssignLayersAckHeader> ack_chain;
                ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
                ack_chain.push_back(ack);
                if (up_supports_ack_chain && down_ok && !down_acks.empty()) {
                    ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
                }
                if (!send_assign_layers_ack_chain(ack_chain)) return false;
                return (st == PpHandshakeStatus::Ok && down_ok);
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
        bool failed_over = false;
        uint32_t stage_rank = 0;
        int32_t layer_start = 0;
        int32_t layer_end = -1;
        PpBackendId backend = PpBackendId::Unknown;
        uint32_t tp_size = 1;
        uint32_t flags = 0;
        uint64_t free_mem_bytes = 0;
        uint64_t gpu_mem_used_bytes = 0;
        uint64_t gpu_mem_total_bytes = 0;
        float bw_gbps = 0.0f;
        std::string dial_host;
        int dial_port = 0;
        std::string endpoint;
    };

    bool accept_upstream_impl(int wait_timeout_ms, std::string& err_out) {
        const bool has_deadline = (wait_timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(1, wait_timeout_ms));
        while (true) {
            int poll_ms = -1;
            if (has_deadline) {
                poll_ms = remaining_ms(deadline);
                if (poll_ms <= 0) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    err_out = "PpComm: timed out waiting for upstream peer";
                    return false;
                }
            }
            if (!wait_fd(listen_fd_, false, poll_ms)) {
                if (!has_deadline) {
                    err_out = "PpComm: listener closed while waiting for upstream peer";
                    return false;
                }
                continue;
            }
            socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd == kInvalidSocket) {
#ifndef _WIN32
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
#endif
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                err_out = "PpComm: accept() failed";
                return false;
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
            err_out = "PpComm: invalid upstream handshake frame";
            return false;
        }
        PpHandshakeInfo up_hs{};
        if (!recv_exact_timeout(upstream_fd_, &up_hs, sizeof(up_hs), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            err_out = "PpComm: failed reading upstream handshake payload";
            return false;
        }

        PpHandshakeInfo local_copy{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_copy = local_info_;
        }
        PpHandshakeStatus st = validate_pp_adjacent_handshake(up_hs, local_copy);
        if (st == PpHandshakeStatus::Ok && cfg_.role != PpRole::Head) {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_.stage_rank = static_cast<uint16_t>(up_hs.stage_rank + 1u);
            uint32_t next_rank = static_cast<uint32_t>(local_info_.stage_rank + 1u);
            bool set_direct = false;
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                dc.stage_rank = next_rank++;
                if (!set_direct) {
                    downstream_peer_.stage_rank = dc.stage_rank;
                    set_direct = true;
                }
            }
            local_copy = local_info_;
        }
        PpHandshakeAck ack{};
        ack.status = (uint32_t)st;
        ack.peer_layer_start = local_copy.layer_start;
        ack.peer_layer_end = local_copy.layer_end;
        ack.peer_stage_rank = local_copy.stage_rank;
        ack.peer_free_mem_bytes = local_copy.free_mem_bytes;
        ack.peer_bw_gbps = local_copy.bw_gbps;
        ack.reserved = local_copy.flags;

        std::vector<PpStageCapacityInfo> relay_caps;
        if (st == PpHandshakeStatus::Ok) {
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (const auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                PpStageCapacityInfo ci{};
                ci.stage_rank = dc.stage_rank;
                ci.layer_start = dc.layer_start;
                ci.layer_end = dc.layer_end;
                ci.flags = dc.flags;
                ci.free_mem_bytes = dc.free_mem_bytes;
                ci.bw_gbps = dc.bw_gbps;
                if (!dc.dial_host.empty() && dc.dial_host.size() < sizeof(ci.listen_host) &&
                    dc.dial_port > 0 && dc.dial_port <= 65535) {
                    std::memcpy(ci.listen_host, dc.dial_host.data(), dc.dial_host.size());
                    ci.listen_host[dc.dial_host.size()] = '\0';
                    ci.listen_port = static_cast<uint16_t>(dc.dial_port);
                }
                relay_caps.push_back(ci);
            }
        }
        if (relay_caps.empty()) {
            (void)send_frame(upstream_fd_, PpMsgType::PP_MSG_HANDSHAKE_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
        } else {
            const size_t extra_bytes = relay_caps.size() * sizeof(PpStageCapacityInfo);
            std::vector<uint8_t> pkt(sizeof(ack) + extra_bytes);
            std::memcpy(pkt.data(), &ack, sizeof(ack));
            std::memcpy(pkt.data() + sizeof(ack), relay_caps.data(), extra_bytes);
            (void)send_frame(upstream_fd_, PpMsgType::PP_MSG_HANDSHAKE_ACK, pkt.data(),
                             static_cast<uint32_t>(pkt.size()), cfg_.timeout_ms);
        }

        if (st != PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            err_out = std::string("PpComm: upstream handshake rejected: ") + pp_handshake_status_str(st);
            return false;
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
            upstream_peer_.tp_size = pp_handshake_tp_size(up_hs.flags);
            upstream_peer_.flags = up_hs.flags & ~kPpHandshakeFlagRebalanceBypass;
            upstream_peer_.free_mem_bytes = up_hs.free_mem_bytes;
            compute_mem_from_capacity(
                pp_handshake_total_mem_bytes(up_hs.flags),
                up_hs.free_mem_bytes,
                upstream_peer_.gpu_mem_used_bytes,
                upstream_peer_.gpu_mem_total_bytes);
            upstream_peer_.bw_gbps = up_hs.bw_gbps;
            upstream_peer_.endpoint = ep.empty() ? "upstream" : std::move(ep);
        }
        return true;
    }

    bool connect_downstream_bypass(const std::string& host, int port) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        close_downstream();
        PpHandshakeInfo hs{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            hs = local_info_;
            hs.magic = kPpMagic;
            hs.protocol_version = kPpProtocolVersion;
            if ((hs.flags & 0xFu) == 0u) {
                hs.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
            hs.flags |= kPpHandshakeFlagAckChain | kPpHandshakeFlagRebalanceBypass;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(100, cfg_.timeout_ms));
        socket_t fd = kInvalidSocket;
        while (true) {
            fd = try_connect_once(host, port);
            if (fd != kInvalidSocket) break;
            if (remaining_ms(deadline) <= 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        set_socket_opts(fd);
        downstream_fd_ = fd;
        shutdown_sent_ = false;

        if (!send_frame(downstream_fd_, PpMsgType::PP_MSG_HANDSHAKE, &hs, sizeof(hs), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE_ACK ||
            fh.payload_bytes < sizeof(PpHandshakeAck) ||
            ((fh.payload_bytes - sizeof(PpHandshakeAck)) % sizeof(PpStageCapacityInfo)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        PpHandshakeAck ack{};
        if (!recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        const size_t extra_count = (fh.payload_bytes - sizeof(PpHandshakeAck)) / sizeof(PpStageCapacityInfo);
        if (extra_count > 0u) {
            std::vector<PpStageCapacityInfo> extra_caps(extra_count);
            if (!recv_exact_timeout(downstream_fd_, extra_caps.data(),
                                    extra_count * sizeof(PpStageCapacityInfo), cfg_.timeout_ms)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                close_downstream();
                return false;
            }
        }
        if (ack.status != (uint32_t)PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        peer_downstream_free_mem_ = ack.peer_free_mem_bytes;
        peer_downstream_bw_gbps_ = ack.peer_bw_gbps;
        return true;
    }

    int32_t infer_total_layers_locked() const {
        if (local_info_.num_hidden_layers > 0) {
            return local_info_.num_hidden_layers;
        }
        int32_t max_end = -1;
        if (local_info_.layer_end > max_end) max_end = local_info_.layer_end;
        if (cfg_.layer_end > max_end) max_end = cfg_.layer_end;
        if (downstream_peer_.known && downstream_peer_.layer_end > max_end) {
            max_end = downstream_peer_.layer_end;
        }
        for (const auto& dc : downstream_chain_) {
            if (dc.layer_end > max_end) max_end = dc.layer_end;
        }
        return (max_end >= 0) ? (max_end + 1) : 0;
    }

    static void compute_mem_from_capacity(
        uint64_t total_bytes, uint64_t free_bytes, uint64_t& out_used, uint64_t& out_total) {
        out_total = total_bytes;
        if (total_bytes > 0u) {
            out_used = (total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0u;
        } else {
            out_used = 0u;
        }
    }

    void apply_downstream_mem_acks_locked(const std::vector<PpAssignLayersAckHeader>& acks) {
        size_t ack_idx = 0u;
        for (auto& dc : downstream_chain_) {
            if (dc.failed_over) continue;
            if (ack_idx >= acks.size()) break;
            if (acks[ack_idx].gpu_mem_total_bytes > 0u) {
                dc.gpu_mem_used_bytes = acks[ack_idx].gpu_mem_used_bytes;
                dc.gpu_mem_total_bytes = acks[ack_idx].gpu_mem_total_bytes;
            }
            ++ack_idx;
        }
        if (!acks.empty() && acks[0].gpu_mem_total_bytes > 0u) {
            downstream_peer_.gpu_mem_used_bytes = acks[0].gpu_mem_used_bytes;
            downstream_peer_.gpu_mem_total_bytes = acks[0].gpu_mem_total_bytes;
        }
    }

    void apply_downstream_mem_reports_locked(const std::vector<PpStageMemReport>& reports) {
        size_t rep_idx = 0u;
        for (auto& dc : downstream_chain_) {
            if (dc.failed_over) continue;
            if (rep_idx >= reports.size()) break;
            if (reports[rep_idx].gpu_mem_total_bytes > 0u) {
                dc.gpu_mem_used_bytes = reports[rep_idx].gpu_mem_used_bytes;
                dc.gpu_mem_total_bytes = reports[rep_idx].gpu_mem_total_bytes;
            }
            ++rep_idx;
        }
        if (!reports.empty() && reports[0].gpu_mem_total_bytes > 0u) {
            downstream_peer_.gpu_mem_used_bytes = reports[0].gpu_mem_used_bytes;
            downstream_peer_.gpu_mem_total_bytes = reports[0].gpu_mem_total_bytes;
        }
    }

    PpConfig cfg_;
    PpHandshakeInfo local_info_{};
    PpTelemetry telemetry_;
    std::atomic<bool> failed_over_{false};
    std::atomic<uint64_t> errors_baseline_{0};
    std::atomic<uint64_t> last_act_send_ns_{0};
    bool has_downstream_failed_ = false;
    bool shutdown_sent_ = false;
    PpDownstreamFailedHeader last_downstream_failed_{};
    mutable std::mutex peer_mu_;
    PeerStageInfo upstream_peer_{};
    PeerStageInfo downstream_peer_{};
    std::vector<PeerStageInfo> downstream_chain_;
    uint64_t local_gpu_mem_used_bytes_ = 0;
    uint64_t local_gpu_mem_total_bytes_ = 0;

    socket_t listen_fd_ = kInvalidSocket;
    socket_t upstream_fd_ = kInvalidSocket;
    socket_t downstream_fd_ = kInvalidSocket;

    uint64_t peer_downstream_free_mem_ = 0;
    float peer_downstream_bw_gbps_ = 0.0f;
    uint64_t peer_upstream_free_mem_ = 0;
    float peer_upstream_bw_gbps_ = 0.0f;

    bool capture_downstream_failed_frame(const PpFrameHeader& fh) {
        if (fh.payload_bytes != sizeof(PpDownstreamFailedHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpDownstreamFailedHeader df{};
        if (!recv_exact_timeout(downstream_fd_, &df, sizeof(df), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        last_downstream_failed_ = df;
        has_downstream_failed_ = true;
        return false;
    }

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
