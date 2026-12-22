#pragma once
#include "json.hpp"
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace ink {

inline constexpr const char* kClusterDiscoveryMulticastGroup = "239.255.77.71";
inline constexpr uint16_t kClusterDiscoveryMulticastPort = 9199u;
inline constexpr const char* kClusterDiscoveryMagicPrefix = "WGD1\n";
inline constexpr size_t kClusterDiscoveryMagicPrefixLen = 5u;
inline constexpr int64_t kClusterDiscoveryDefaultTtlMs = 15000;
inline constexpr int64_t kClusterDiscoveryMinTtlMs = 100;
inline constexpr int64_t kClusterDiscoveryMaxTtlMs = 300000;
inline constexpr int kClusterDiscoveryDefaultWaitMs = 2500;
inline constexpr int kClusterDiscoveryMinWaitMs = 100;
inline constexpr int kClusterDiscoveryMaxWaitMs = 60000;
inline constexpr size_t kClusterDiscoveryMaxBeaconBytes = 4096u;
inline constexpr size_t kClusterSeedMaxHeaderBytes = 8192u;
inline constexpr size_t kClusterSeedMaxRequestBytes = 65536u;
inline constexpr size_t kClusterSeedMaxResponseBytes = 4u * 1024u * 1024u;
inline constexpr size_t kClusterSeedMaxNodes = 4096u;
inline constexpr size_t kClusterSeedWorkerThreads = 4u;
inline constexpr size_t kClusterSeedMaxQueuedClients = 64u;

struct ClusterNodeAnnouncement {
    std::string node_id;
    std::string role;
    std::string backend;
    std::string address;
    uint64_t model_digest = 0;
    std::string quant_format;
    uint64_t free_vram_bytes = 0;
    uint64_t total_vram_bytes = 0;
    double bw_gbps = 0.0;
    std::string az_hint;
    int64_t last_seen_ms = 0;
    int64_t ttl_ms = kClusterDiscoveryDefaultTtlMs;
};

namespace cluster_discovery_detail {

#ifdef _WIN32
using sock_t = SOCKET;
inline constexpr sock_t kBadSock = INVALID_SOCKET;
inline bool ensure_net() { return ink::win32::ensure_winsock(); }
inline void close_sock(sock_t s) {
    if (s != kBadSock) ::closesocket(s);
}
inline int poll_sock(struct pollfd* fds, unsigned long nfds, int timeout_ms) {
    return ::WSAPoll(fds, nfds, timeout_ms);
}
inline bool set_nonblocking(sock_t s, bool nb) {
    u_long mode = nb ? 1ul : 0ul;
    return ::ioctlsocket(s, FIONBIO, &mode) == 0;
}
inline bool last_err_in_progress() {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS;
}
inline bool last_err_would_block() {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAETIMEDOUT;
}
inline void set_sock_timeouts(sock_t s, int timeout_ms) {
    DWORD tv = static_cast<DWORD>(std::max(1, timeout_ms));
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
inline void suppress_sigpipe(sock_t) {}
inline int send_flags() { return 0; }
#else
using sock_t = int;
inline constexpr sock_t kBadSock = -1;
inline bool ensure_net() { return true; }
inline void close_sock(sock_t s) {
    if (s >= 0) ::close(s);
}
inline int poll_sock(struct pollfd* fds, nfds_t nfds, int timeout_ms) {
    return ::poll(fds, nfds, timeout_ms);
}
inline bool set_nonblocking(sock_t s, bool nb) {
    int fl = ::fcntl(s, F_GETFL, 0);
    if (fl < 0) return false;
    int next = nb ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK);
    return ::fcntl(s, F_SETFL, next) == 0;
}
inline bool last_err_in_progress() {
    return errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EAGAIN;
}
inline bool last_err_would_block() {
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
}
inline void set_sock_timeouts(sock_t s, int timeout_ms) {
    int ms = std::max(1, timeout_ms);
    struct timeval tv{};
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
inline void suppress_sigpipe(sock_t s) {
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
    (void)s;
#endif
}
inline int send_flags() {
#ifdef MSG_NOSIGNAL
    return MSG_NOSIGNAL;
#else
    return 0;
#endif
}
#endif

inline bool send_all(sock_t s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::send(s, data + off, static_cast<int>(std::min<size_t>(len - off, 65536u)), send_flags());
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

inline sock_t connect_tcp_with_timeout(const std::string& host, uint16_t port, int timeout_ms) {
    if (!ensure_net() || host.empty() || port == 0) return kBadSock;
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return kBadSock;
    }
    sock_t connected = kBadSock;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        sock_t s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kBadSock) continue;
        suppress_sigpipe(s);
        set_nonblocking(s, true);
        int rc = ::connect(s, ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen));
        bool ok = false;
        if (rc == 0) {
            ok = true;
        } else if (last_err_in_progress()) {
            struct pollfd pfd{};
            pfd.fd = s;
            pfd.events = POLLOUT;
            int pr = poll_sock(&pfd, 1, std::max(1, timeout_ms));
            if (pr > 0 && (pfd.revents & POLLOUT)) {
                int so_err = 0;
                socklen_t so_len = sizeof(so_err);
                if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) == 0 && so_err == 0) {
                    ok = true;
                }
            }
        }
        if (ok) {
            set_nonblocking(s, false);
            set_sock_timeouts(s, timeout_ms);
            int nodelay = 1;
            ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
            connected = s;
            break;
        }
        close_sock(s);
    }
    ::freeaddrinfo(res);
    return connected;
}

inline std::string url_encode_param(const std::string& s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline std::string url_decode_param(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex_nibble(s[i + 1]);
            int lo = hex_nibble(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            } else {
                out.push_back(s[i]);
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline bool is_valid_control_free(const std::string& s, size_t max_len) {
    if (s.size() > max_len) return false;
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

inline uint64_t parse_u64_json_field(const json::Value& v, uint64_t def = 0) {
    if (v.is_number() && std::isfinite(v.num) && v.num >= 0.0 && v.num < 18446744073709551616.0) {
        return static_cast<uint64_t>(v.num);
    }
    if (v.is_string() && !v.str.empty()) {
        char* end = nullptr;
        unsigned long long val = std::strtoull(v.str.c_str(), &end, 0);
        if (end != v.str.c_str() && *end == '\0') {
            return static_cast<uint64_t>(val);
        }
    }
    return def;
}

inline bool is_ipv4_multicast(const std::string& ip) {
    struct in_addr addr{};
    if (::inet_pton(AF_INET, ip.c_str(), &addr) != 1) return false;
    uint32_t h = ntohl(addr.s_addr);
    return (h & 0xF0000000u) == 0xE0000000u;
}

inline bool is_ipv4_loopback_addr(const struct in_addr& addr) {
    return (ntohl(addr.s_addr) & 0xFF000000u) == 0x7F000000u;
}

inline bool is_loopback_host(const std::string& host) {
    std::string low = to_lower_ascii(host);
    if (low == "localhost" || low == "::1" || low == "0:0:0:0:0:0:0:1") return true;
    struct in_addr addr{};
    if (::inet_pton(AF_INET, low.c_str(), &addr) == 1) {
        return is_ipv4_loopback_addr(addr);
    }
    return false;
}

inline ssize_t recv_with_deadline(sock_t fd, char* buf, size_t len, int64_t deadline_ms, const std::atomic<bool>& running) {
    while (running.load(std::memory_order_acquire)) {
        const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t rem = deadline_ms - now;
        if (rem <= 0) return -2;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int wait_ms = static_cast<int>(std::min<int64_t>(rem, 50));
        int pr = poll_sock(&pfd, 1, wait_ms);
        if (pr == 0) continue;
        if (pr < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return -1;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
        ssize_t n = ::recv(fd, buf, static_cast<int>(len), 0);
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return -1;
        }
        return n;
    }
    return -2;
}

}

inline int64_t cluster_discovery_now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

inline std::string generate_cluster_node_id() {
    std::random_device rd;
    uint64_t r0 = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    uint64_t r1 = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    uint64_t v = r0 ^ (r1 * 0x9e3779b97f4a7c15ULL);
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

inline std::string format_cluster_digest_hex(uint64_t digest) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(digest));
    return std::string(buf);
}

inline bool parse_cluster_digest_hex(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    size_t pos = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        pos = 2;
    }
    if (pos >= s.size() || (s.size() - pos) > 16) return false;
    uint64_t acc = 0;
    for (size_t i = pos; i < s.size(); ++i) {
        int nib = cluster_discovery_detail::hex_nibble(s[i]);
        if (nib < 0) return false;
        acc = (acc << 4) | static_cast<uint64_t>(nib);
    }
    out = acc;
    return true;
}

inline bool parse_cluster_host_port(const std::string& spec, std::string& host, uint16_t& port) {
    if (spec.empty()) return false;
    std::string h;
    std::string p;
    if (spec.front() == '[') {
        size_t rb = spec.find(']');
        if (rb == std::string::npos || rb + 2 > spec.size() || spec[rb + 1] != ':') return false;
        h = spec.substr(1, rb - 1);
        p = spec.substr(rb + 2);
    } else {
        size_t colon = spec.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
        if (spec.find(':') != colon) return false;
        h = spec.substr(0, colon);
        p = spec.substr(colon + 1);
    }
    if (h.empty() || !cluster_discovery_detail::is_valid_control_free(h, 255)) return false;
    for (char c : p) {
        if (c < '0' || c > '9') return false;
    }
    if (p.empty() || p.size() > 5) return false;
    int pv = std::atoi(p.c_str());
    if (pv <= 0 || pv > 65535) return false;
    host = h;
    port = static_cast<uint16_t>(pv);
    return true;
}

inline std::string detect_advertisable_host(const std::string& bind_host) {
    if (!bind_host.empty() && bind_host != "0.0.0.0" && bind_host != "::" && bind_host != "*") {
        return bind_host;
    }
    if (!cluster_discovery_detail::ensure_net()) return "127.0.0.1";
    cluster_discovery_detail::sock_t s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s == cluster_discovery_detail::kBadSock) return "127.0.0.1";
    struct sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(53);
    ::inet_pton(AF_INET, "198.51.100.1", &dst.sin_addr);
    std::string out = "127.0.0.1";
    if (::connect(s, reinterpret_cast<struct sockaddr*>(&dst), sizeof(dst)) == 0) {
        struct sockaddr_in local{};
        socklen_t len = sizeof(local);
        if (::getsockname(s, reinterpret_cast<struct sockaddr*>(&local), &len) == 0) {
            char ipbuf[INET_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET, &local.sin_addr, ipbuf, sizeof(ipbuf)) != nullptr) {
                std::string candidate(ipbuf);
                if (!candidate.empty() && candidate != "0.0.0.0") {
                    out = candidate;
                }
            }
        }
    }
    cluster_discovery_detail::close_sock(s);
    return out;
}

inline std::string serialize_cluster_announcement_json(const ClusterNodeAnnouncement& a) {
    std::string out;
    out.reserve(384);
    out += "{";
    out += "\"node_id\":" + json::escape_str(a.node_id) + ",";
    out += "\"role\":" + json::escape_str(a.role) + ",";
    out += "\"backend\":" + json::escape_str(a.backend) + ",";
    out += "\"address\":" + json::escape_str(a.address) + ",";
    out += "\"model_digest\":" + json::escape_str(format_cluster_digest_hex(a.model_digest)) + ",";
    out += "\"quant_format\":" + json::escape_str(a.quant_format) + ",";
    out += "\"free_vram_bytes\":" + std::to_string(a.free_vram_bytes) + ",";
    out += "\"total_vram_bytes\":" + std::to_string(a.total_vram_bytes) + ",";
    char bw_buf[48];
    const double safe_bw = (std::isfinite(a.bw_gbps) && a.bw_gbps >= 0.0) ? a.bw_gbps : 0.0;
    std::snprintf(bw_buf, sizeof(bw_buf), "%.4f", safe_bw);
    out += "\"bw_gbps\":" + std::string(bw_buf) + ",";
    out += "\"az_hint\":" + json::escape_str(a.az_hint) + ",";
    out += "\"last_seen_ms\":" + std::to_string(a.last_seen_ms) + ",";
    out += "\"ttl_ms\":" + std::to_string(a.ttl_ms);
    out += "}";
    return out;
}

inline bool parse_cluster_announcement_value(
    const json::Value& v,
    ClusterNodeAnnouncement& out,
    int64_t default_ttl_ms = kClusterDiscoveryDefaultTtlMs) {
    if (!v.is_object()) return false;
    const auto& nid = v["node_id"];
    const auto& role = v["role"];
    const auto& addr = v["address"];
    if (!nid.is_string() || nid.str.empty() || !cluster_discovery_detail::is_valid_control_free(nid.str, 128)) return false;
    if (!role.is_string() || role.str.empty() || !cluster_discovery_detail::is_valid_control_free(role.str, 64)) return false;
    if (!addr.is_string() || addr.str.empty()) return false;
    std::string host;
    uint16_t port = 0;
    if (!parse_cluster_host_port(addr.str, host, port)) return false;

    ClusterNodeAnnouncement parsed;
    parsed.node_id = nid.str;
    parsed.role = role.str;
    parsed.address = addr.str;
    if (v["backend"].is_string() && cluster_discovery_detail::is_valid_control_free(v["backend"].str, 32)) {
        parsed.backend = v["backend"].str;
    }
    if (v["quant_format"].is_string() && cluster_discovery_detail::is_valid_control_free(v["quant_format"].str, 64)) {
        parsed.quant_format = v["quant_format"].str;
    }
    if (v["az_hint"].is_string() && cluster_discovery_detail::is_valid_control_free(v["az_hint"].str, 64)) {
        parsed.az_hint = v["az_hint"].str;
    }
    const auto& md = v["model_digest"];
    if (md.is_string()) {
        if (!parse_cluster_digest_hex(md.str, parsed.model_digest)) return false;
    } else if (md.is_number()) {
        if (!std::isfinite(md.num) || md.num < 0.0 || md.num >= 18446744073709551616.0) return false;
        parsed.model_digest = static_cast<uint64_t>(md.num);
    } else if (!md.is_null()) {
        return false;
    }
    parsed.free_vram_bytes = cluster_discovery_detail::parse_u64_json_field(v["free_vram_bytes"], 0);
    parsed.total_vram_bytes = cluster_discovery_detail::parse_u64_json_field(v["total_vram_bytes"], 0);
    const double bw = v["bw_gbps"].as_double(0.0);
    parsed.bw_gbps = (std::isfinite(bw) && bw >= 0.0) ? bw : 0.0;
    parsed.last_seen_ms = v["last_seen_ms"].as_i64(0);
    const int64_t fallback_ttl = (default_ttl_ms > 0) ? default_ttl_ms : kClusterDiscoveryDefaultTtlMs;
    int64_t ttl = v["ttl_ms"].as_i64(fallback_ttl);
    if (ttl <= 0) ttl = fallback_ttl;
    if (ttl > kClusterDiscoveryMaxTtlMs) ttl = kClusterDiscoveryMaxTtlMs;
    parsed.ttl_ms = ttl;

    out = std::move(parsed);
    return true;
}

inline bool parse_cluster_announcement_json(
    const std::string& json_str,
    ClusterNodeAnnouncement& out,
    int64_t default_ttl_ms = kClusterDiscoveryDefaultTtlMs) {
    if (json_str.empty() || json_str.size() > kClusterSeedMaxRequestBytes) return false;
    try {
        json::Value v = json::parse(json_str);
        return parse_cluster_announcement_value(v, out, default_ttl_ms);
    } catch (...) {
        return false;
    }
}

inline std::string encode_cluster_beacon(const ClusterNodeAnnouncement& a) {
    return std::string(kClusterDiscoveryMagicPrefix, kClusterDiscoveryMagicPrefixLen) +
           serialize_cluster_announcement_json(a);
}

inline bool decode_cluster_beacon(const char* data, size_t len, ClusterNodeAnnouncement& out) {
    if (!data || len <= kClusterDiscoveryMagicPrefixLen || len > kClusterDiscoveryMaxBeaconBytes) {
        return false;
    }
    if (std::memcmp(data, kClusterDiscoveryMagicPrefix, kClusterDiscoveryMagicPrefixLen) != 0) {
        return false;
    }
    return parse_cluster_announcement_json(
        std::string(data + kClusterDiscoveryMagicPrefixLen, len - kClusterDiscoveryMagicPrefixLen), out);
}

inline std::vector<ClusterNodeAnnouncement> filter_and_sort_cluster_nodes(
    const std::vector<ClusterNodeAnnouncement>& nodes,
    const std::string& role,
    uint64_t model_digest,
    const std::string& local_az,
    int64_t now_ms) {
    std::unordered_map<std::string, ClusterNodeAnnouncement> by_id;
    for (const auto& n : nodes) {
        if (n.node_id.empty() || n.address.empty()) continue;
        if (!role.empty() && n.role != role) continue;
        if (model_digest != 0 && n.model_digest != model_digest) continue;
        if (n.ttl_ms <= 0) continue;
        if (now_ms > n.last_seen_ms && (now_ms - n.last_seen_ms) > n.ttl_ms) continue;
        auto it = by_id.find(n.node_id);
        if (it == by_id.end() || n.last_seen_ms >= it->second.last_seen_ms) {
            by_id[n.node_id] = n;
        }
    }
    std::vector<ClusterNodeAnnouncement> out;
    out.reserve(by_id.size());
    for (auto& kv : by_id) {
        out.push_back(std::move(kv.second));
    }
    std::sort(out.begin(), out.end(), [&](const ClusterNodeAnnouncement& a, const ClusterNodeAnnouncement& b) {
        if (!local_az.empty()) {
            const bool a_same = (!a.az_hint.empty() && a.az_hint == local_az);
            const bool b_same = (!b.az_hint.empty() && b.az_hint == local_az);
            if (a_same != b_same) return a_same > b_same;
        }
        if (a.bw_gbps != b.bw_gbps) return a.bw_gbps > b.bw_gbps;
        if (a.address != b.address) return a.address < b.address;
        return a.node_id < b.node_id;
    });
    return out;
}

inline std::vector<std::string> extract_cluster_addresses(const std::vector<ClusterNodeAnnouncement>& nodes) {
    std::vector<std::string> out;
    out.reserve(nodes.size());
    std::unordered_set<std::string> seen;
    for (const auto& n : nodes) {
        if (!n.address.empty() && seen.insert(n.address).second) {
            out.push_back(n.address);
        }
    }
    return out;
}

struct LanDiscoveryConfig {
    std::string multicast_group = kClusterDiscoveryMulticastGroup;
    uint16_t port = kClusterDiscoveryMulticastPort;
    int interval_ms = 1000;
    int multicast_ttl = 1;
    bool multicast_loopback = true;
    std::string unicast_target;
};

class LanDiscoveryBroadcaster {
public:
    using UpdateFn = std::function<void(ClusterNodeAnnouncement&)>;

    LanDiscoveryBroadcaster(LanDiscoveryConfig cfg, ClusterNodeAnnouncement ann, UpdateFn updater = {})
        : cfg_(std::move(cfg)), ann_(std::move(ann)), updater_(std::move(updater)) {
        if (ann_.node_id.empty()) ann_.node_id = generate_cluster_node_id();
        if (ann_.ttl_ms <= 0) ann_.ttl_ms = kClusterDiscoveryDefaultTtlMs;
    }

    ~LanDiscoveryBroadcaster() { stop(); }

    LanDiscoveryBroadcaster(const LanDiscoveryBroadcaster&) = delete;
    LanDiscoveryBroadcaster& operator=(const LanDiscoveryBroadcaster&) = delete;

    bool start() {
        if (running_.load()) return true;
        if (!cluster_discovery_detail::ensure_net()) return false;
        const std::string target = cfg_.unicast_target.empty() ? cfg_.multicast_group : cfg_.unicast_target;
        std::memset(&dst_, 0, sizeof(dst_));
        dst_.sin_family = AF_INET;
        dst_.sin_port = htons(cfg_.port);
        if (::inet_pton(AF_INET, target.c_str(), &dst_.sin_addr) != 1 || cfg_.port == 0) {
            return false;
        }
        sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ == cluster_discovery_detail::kBadSock) return false;
        cluster_discovery_detail::suppress_sigpipe(sock_);
        if (cfg_.unicast_target.empty() && cluster_discovery_detail::is_ipv4_multicast(target)) {
            unsigned char ttl = static_cast<unsigned char>(std::clamp(cfg_.multicast_ttl, 1, 255));
            unsigned char loop = cfg_.multicast_loopback ? 1u : 0u;
            ::setsockopt(sock_, IPPROTO_IP, IP_MULTICAST_TTL, reinterpret_cast<const char*>(&ttl), sizeof(ttl));
            ::setsockopt(sock_, IPPROTO_IP, IP_MULTICAST_LOOP, reinterpret_cast<const char*>(&loop), sizeof(loop));
        }
        running_.store(true);
        thread_ = std::thread([this]() { run_loop(); });
        return true;
    }

    bool send_once() {
        if (sock_ == cluster_discovery_detail::kBadSock) return false;
        ClusterNodeAnnouncement copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (updater_) updater_(ann_);
            ann_.last_seen_ms = cluster_discovery_now_ms();
            copy = ann_;
        }
        const std::string pkt = encode_cluster_beacon(copy);
        if (pkt.size() > kClusterDiscoveryMaxBeaconBytes) return false;
        ssize_t n = ::sendto(
            sock_, pkt.data(), static_cast<int>(pkt.size()), cluster_discovery_detail::send_flags(),
            reinterpret_cast<const struct sockaddr*>(&dst_), sizeof(dst_));
        return n == static_cast<ssize_t>(pkt.size());
    }

    void stop() {
        if (!running_.exchange(false)) {
            if (sock_ != cluster_discovery_detail::kBadSock) {
                cluster_discovery_detail::close_sock(sock_);
                sock_ = cluster_discovery_detail::kBadSock;
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        cluster_discovery_detail::close_sock(sock_);
        sock_ = cluster_discovery_detail::kBadSock;
    }

private:
    void run_loop() {
        const int wait_ms = std::clamp(cfg_.interval_ms, 20, 60000);
        while (running_.load()) {
            (void)send_once();
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [this]() { return !running_.load(); });
        }
    }

    LanDiscoveryConfig cfg_;
    ClusterNodeAnnouncement ann_;
    UpdateFn updater_;
    cluster_discovery_detail::sock_t sock_ = cluster_discovery_detail::kBadSock;
    struct sockaddr_in dst_{};
    std::atomic<bool> running_{false};
    std::mutex mu_;
    std::mutex cv_mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

class LanDiscoveryListener {
public:
    explicit LanDiscoveryListener(LanDiscoveryConfig cfg = {}) : cfg_(std::move(cfg)) {}

    ~LanDiscoveryListener() { stop(); }

    LanDiscoveryListener(const LanDiscoveryListener&) = delete;
    LanDiscoveryListener& operator=(const LanDiscoveryListener&) = delete;

    bool start() {
        if (running_.load()) return true;
        if (!cluster_discovery_detail::ensure_net()) return false;
        sock_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (sock_ == cluster_discovery_detail::kBadSock) return false;

        int one = 1;
        ::setsockopt(sock_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_REUSEPORT
        if (cfg_.port != 0) {
            ::setsockopt(sock_, SOL_SOCKET, SO_REUSEPORT, reinterpret_cast<const char*>(&one), sizeof(one));
        }
#endif

        struct sockaddr_in bind_addr{};
        bind_addr.sin_family = AF_INET;
        bind_addr.sin_port = htons(cfg_.port);
        if (!cfg_.unicast_target.empty()) {
            if (::inet_pton(AF_INET, cfg_.unicast_target.c_str(), &bind_addr.sin_addr) != 1) {
                cluster_discovery_detail::close_sock(sock_);
                sock_ = cluster_discovery_detail::kBadSock;
                return false;
            }
        } else {
            bind_addr.sin_addr.s_addr = htonl(INADDR_ANY);
        }

        if (::bind(sock_, reinterpret_cast<struct sockaddr*>(&bind_addr), sizeof(bind_addr)) != 0) {
            cluster_discovery_detail::close_sock(sock_);
            sock_ = cluster_discovery_detail::kBadSock;
            return false;
        }

        struct sockaddr_in actual{};
        socklen_t alen = sizeof(actual);
        if (::getsockname(sock_, reinterpret_cast<struct sockaddr*>(&actual), &alen) == 0) {
            bound_port_ = ntohs(actual.sin_port);
        }

        multicast_joined_ = false;
        if (cfg_.unicast_target.empty() && cluster_discovery_detail::is_ipv4_multicast(cfg_.multicast_group)) {
            struct ip_mreq mreq{};
            if (::inet_pton(AF_INET, cfg_.multicast_group.c_str(), &mreq.imr_multiaddr) == 1) {
                mreq.imr_interface.s_addr = htonl(INADDR_ANY);
                if (::setsockopt(sock_, IPPROTO_IP, IP_ADD_MEMBERSHIP,
                                 reinterpret_cast<const char*>(&mreq), sizeof(mreq)) == 0) {
                    multicast_joined_ = true;
                }
            }
        }

        running_.store(true);
        thread_ = std::thread([this]() { run_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) {
            if (sock_ != cluster_discovery_detail::kBadSock) {
                cluster_discovery_detail::close_sock(sock_);
                sock_ = cluster_discovery_detail::kBadSock;
            }
            return;
        }
        if (thread_.joinable()) thread_.join();
        cluster_discovery_detail::close_sock(sock_);
        sock_ = cluster_discovery_detail::kBadSock;
    }

    uint16_t bound_port() const { return bound_port_; }
    bool multicast_joined() const { return multicast_joined_; }

    std::vector<ClusterNodeAnnouncement> snapshot(
        const std::string& role,
        uint64_t model_digest,
        const std::string& local_az = "") {
        const int64_t now_ms = cluster_discovery_now_ms();
        std::vector<ClusterNodeAnnouncement> raw;
        {
            std::lock_guard<std::mutex> lk(mu_);
            evict_expired_locked(now_ms);
            raw.reserve(nodes_.size());
            for (const auto& kv : nodes_) {
                raw.push_back(kv.second);
            }
        }
        return filter_and_sort_cluster_nodes(raw, role, model_digest, local_az, now_ms);
    }

    std::vector<std::string> discover_addresses(
        const std::string& role,
        uint64_t model_digest,
        const std::string& local_az = "") {
        return extract_cluster_addresses(snapshot(role, model_digest, local_az));
    }

private:
    void evict_expired_locked(int64_t now_ms) {
        for (auto it = nodes_.begin(); it != nodes_.end();) {
            if (it->second.ttl_ms <= 0 ||
                (now_ms > it->second.last_seen_ms && (now_ms - it->second.last_seen_ms) > it->second.ttl_ms)) {
                it = nodes_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void run_loop() {
        std::vector<char> buf(kClusterDiscoveryMaxBeaconBytes + 1u);
        while (running_.load()) {
            struct pollfd pfd{};
            pfd.fd = sock_;
            pfd.events = POLLIN;
            int pr = cluster_discovery_detail::poll_sock(&pfd, 1, 50);
            if (pr <= 0 || !(pfd.revents & POLLIN)) continue;
            struct sockaddr_in from{};
            socklen_t from_len = sizeof(from);
            ssize_t n = ::recvfrom(
                sock_, buf.data(), static_cast<int>(kClusterDiscoveryMaxBeaconBytes), 0,
                reinterpret_cast<struct sockaddr*>(&from), &from_len);
            if (n <= 0) continue;
            ClusterNodeAnnouncement ann;
            if (!decode_cluster_beacon(buf.data(), static_cast<size_t>(n), ann)) continue;
            std::string ann_host;
            uint16_t ann_port = 0;
            if (!parse_cluster_host_port(ann.address, ann_host, ann_port)) continue;
            if (cluster_discovery_detail::is_loopback_host(ann_host) &&
                !cluster_discovery_detail::is_ipv4_loopback_addr(from.sin_addr)) {
                continue;
            }
            const int64_t now_ms = cluster_discovery_now_ms();
            ann.last_seen_ms = now_ms;
            std::lock_guard<std::mutex> lk(mu_);
            evict_expired_locked(now_ms);
            if (nodes_.size() >= kClusterSeedMaxNodes && nodes_.find(ann.node_id) == nodes_.end()) {
                auto oldest = nodes_.begin();
                for (auto it = nodes_.begin(); it != nodes_.end(); ++it) {
                    if (it->second.last_seen_ms < oldest->second.last_seen_ms) oldest = it;
                }
                if (oldest != nodes_.end()) nodes_.erase(oldest);
            }
            nodes_[ann.node_id] = std::move(ann);
        }
    }

    LanDiscoveryConfig cfg_;
    cluster_discovery_detail::sock_t sock_ = cluster_discovery_detail::kBadSock;
    uint16_t bound_port_ = 0;
    bool multicast_joined_ = false;
    std::atomic<bool> running_{false};
    std::mutex mu_;
    std::unordered_map<std::string, ClusterNodeAnnouncement> nodes_;
    std::thread thread_;
};

struct ClusterSeedServerConfig {
    std::string bind_host = "0.0.0.0";
    uint16_t port = kClusterDiscoveryMulticastPort;
    int64_t default_ttl_ms = kClusterDiscoveryDefaultTtlMs;
    int64_t max_ttl_ms = kClusterDiscoveryMaxTtlMs;
    int socket_timeout_ms = 2000;
};

class ClusterSeedServer {
public:
    explicit ClusterSeedServer(ClusterSeedServerConfig cfg = {}) : cfg_(std::move(cfg)) {}

    ~ClusterSeedServer() { stop(); }

    ClusterSeedServer(const ClusterSeedServer&) = delete;
    ClusterSeedServer& operator=(const ClusterSeedServer&) = delete;

    bool start() {
        if (running_.load()) return true;
        if (!cluster_discovery_detail::ensure_net()) return false;
        listen_sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_sock_ == cluster_discovery_detail::kBadSock) return false;
        int one = 1;
        ::setsockopt(listen_sock_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

        struct sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (cfg_.bind_host.empty() || cfg_.bind_host == "0.0.0.0" || cfg_.bind_host == "*") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg_.bind_host.c_str(), &addr.sin_addr) != 1) {
            cluster_discovery_detail::close_sock(listen_sock_);
            listen_sock_ = cluster_discovery_detail::kBadSock;
            return false;
        }

        if (::bind(listen_sock_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_sock_, 64) != 0) {
            cluster_discovery_detail::close_sock(listen_sock_);
            listen_sock_ = cluster_discovery_detail::kBadSock;
            return false;
        }

        struct sockaddr_in actual{};
        socklen_t alen = sizeof(actual);
        if (::getsockname(listen_sock_, reinterpret_cast<struct sockaddr*>(&actual), &alen) == 0) {
            bound_port_ = ntohs(actual.sin_port);
        }

        running_.store(true);
        workers_.reserve(kClusterSeedWorkerThreads);
        for (size_t w = 0; w < kClusterSeedWorkerThreads; ++w) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
        thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) {
            if (listen_sock_ != cluster_discovery_detail::kBadSock) {
                cluster_discovery_detail::close_sock(listen_sock_);
                listen_sock_ = cluster_discovery_detail::kBadSock;
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(q_mu_);
        }
        q_cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        for (auto& wt : workers_) {
            if (wt.joinable()) wt.join();
        }
        workers_.clear();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            while (!pending_.empty()) {
                cluster_discovery_detail::close_sock(pending_.front().fd);
                pending_.pop_front();
            }
        }
        cluster_discovery_detail::close_sock(listen_sock_);
        listen_sock_ = cluster_discovery_detail::kBadSock;
    }

    uint16_t bound_port() const { return bound_port_; }

    size_t live_node_count() {
        const int64_t now_ms = cluster_discovery_now_ms();
        std::lock_guard<std::mutex> lk(mu_);
        evict_expired_locked(now_ms);
        return nodes_.size();
    }

private:
    void evict_expired_locked(int64_t now_ms) {
        for (auto it = nodes_.begin(); it != nodes_.end();) {
            if (it->second.ttl_ms <= 0 ||
                (now_ms > it->second.last_seen_ms && (now_ms - it->second.last_seen_ms) > it->second.ttl_ms)) {
                it = nodes_.erase(it);
            } else {
                ++it;
            }
        }
    }

    static void send_http_json(cluster_discovery_detail::sock_t cfd, int status, const char* reason, const std::string& body) {
        std::string resp = "HTTP/1.1 " + std::to_string(status) + " " + reason +
                           "\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        (void)cluster_discovery_detail::send_all(cfd, resp.data(), resp.size());
    }

    struct PendingClient {
        cluster_discovery_detail::sock_t fd = cluster_discovery_detail::kBadSock;
        struct in_addr peer_addr{};
    };

    void handle_client(cluster_discovery_detail::sock_t cfd, const struct in_addr& peer_addr) {
        cluster_discovery_detail::suppress_sigpipe(cfd);
        cluster_discovery_detail::set_sock_timeouts(cfd, cfg_.socket_timeout_ms);
        const int64_t deadline_ms = cluster_discovery_now_ms() + std::max(100, cfg_.socket_timeout_ms);

        std::string req;
        req.reserve(1024);
        char buf[2048];
        size_t header_end = std::string::npos;
        while (header_end == std::string::npos) {
            ssize_t n = cluster_discovery_detail::recv_with_deadline(cfd, buf, sizeof(buf), deadline_ms, running_);
            if (n == -2) {
                send_http_json(cfd, 408, "Request Timeout", "{\"error\":\"request_timeout\"}");
                return;
            }
            if (n <= 0) return;
            req.append(buf, static_cast<size_t>(n));
            header_end = req.find("\r\n\r\n");
            if (header_end == std::string::npos && req.size() > kClusterSeedMaxHeaderBytes) {
                send_http_json(cfd, 431, "Request Header Fields Too Large", "{\"error\":\"headers_too_large\"}");
                return;
            }
        }

        const size_t line_end = req.find("\r\n");
        if (line_end == std::string::npos || line_end > header_end) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"malformed_request\"}");
            return;
        }
        const std::string req_line = req.substr(0, line_end);
        const size_t sp1 = req_line.find(' ');
        const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"malformed_request_line\"}");
            return;
        }
        const std::string method = req_line.substr(0, sp1);
        const std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);

        size_t content_length = 0;
        size_t hpos = line_end + 2;
        while (hpos < header_end) {
            size_t hend = req.find("\r\n", hpos);
            if (hend == std::string::npos || hend > header_end) break;
            size_t colon = req.find(':', hpos);
            if (colon != std::string::npos && colon < hend) {
                std::string k = cluster_discovery_detail::to_lower_ascii(req.substr(hpos, colon - hpos));
                if (k == "content-length") {
                    std::string v = req.substr(colon + 1, hend - colon - 1);
                    size_t vs = 0;
                    while (vs < v.size() && (v[vs] == ' ' || v[vs] == '\t')) ++vs;
                    size_t ve = v.size();
                    while (ve > vs && (v[ve - 1] == ' ' || v[ve - 1] == '\t')) --ve;
                    std::string trimmed = v.substr(vs, ve - vs);
                    if (trimmed.empty()) {
                        send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid_content_length\"}");
                        return;
                    }
                    for (char c : trimmed) {
                        if (c < '0' || c > '9') {
                            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid_content_length\"}");
                            return;
                        }
                    }
                    unsigned long long cl = std::strtoull(trimmed.c_str(), nullptr, 10);
                    if (cl > kClusterSeedMaxRequestBytes) {
                        send_http_json(cfd, 413, "Payload Too Large", "{\"error\":\"payload_too_large\"}");
                        return;
                    }
                    content_length = static_cast<size_t>(cl);
                }
            }
            hpos = hend + 2;
        }

        const size_t body_start = header_end + 4;
        while (req.size() - body_start < content_length) {
            ssize_t n = cluster_discovery_detail::recv_with_deadline(cfd, buf, sizeof(buf), deadline_ms, running_);
            if (n == -2) {
                send_http_json(cfd, 408, "Request Timeout", "{\"error\":\"request_timeout\"}");
                return;
            }
            if (n <= 0) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"truncated_body\"}");
                return;
            }
            req.append(buf, static_cast<size_t>(n));
            if (req.size() - body_start > kClusterSeedMaxRequestBytes) {
                send_http_json(cfd, 413, "Payload Too Large", "{\"error\":\"payload_too_large\"}");
                return;
            }
        }
        const std::string body = req.substr(body_start, content_length);

        const size_t qpos = target.find('?');
        const std::string path = (qpos == std::string::npos) ? target : target.substr(0, qpos);
        const std::string query = (qpos == std::string::npos) ? std::string() : target.substr(qpos + 1);

        if (method == "GET" && path == "/health") {
            send_http_json(cfd, 200, "OK", "{\"ok\":true}");
            return;
        }

        if (method == "POST" && path == "/cluster/register") {
            ClusterNodeAnnouncement ann;
            if (!parse_cluster_announcement_json(body, ann, cfg_.default_ttl_ms)) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid_announcement\"}");
                return;
            }
            std::string ann_host;
            uint16_t ann_port = 0;
            if (!parse_cluster_host_port(ann.address, ann_host, ann_port)) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid_address\"}");
                return;
            }
            if (cluster_discovery_detail::is_loopback_host(ann_host) &&
                !cluster_discovery_detail::is_ipv4_loopback_addr(peer_addr)) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"loopback_address_from_remote\"}");
                return;
            }
            ann.ttl_ms = std::clamp(ann.ttl_ms, kClusterDiscoveryMinTtlMs, cfg_.max_ttl_ms);
            const int64_t now_ms = cluster_discovery_now_ms();
            ann.last_seen_ms = now_ms;
            const std::string registered_id = ann.node_id;
            {
                std::lock_guard<std::mutex> lk(mu_);
                evict_expired_locked(now_ms);
                if (nodes_.size() >= kClusterSeedMaxNodes && nodes_.find(ann.node_id) == nodes_.end()) {
                    auto oldest = nodes_.begin();
                    for (auto it = nodes_.begin(); it != nodes_.end(); ++it) {
                        if (it->second.last_seen_ms < oldest->second.last_seen_ms) oldest = it;
                    }
                    if (oldest != nodes_.end()) nodes_.erase(oldest);
                }
                nodes_[ann.node_id] = std::move(ann);
            }
            send_http_json(cfd, 200, "OK", "{\"ok\":true,\"node_id\":" + json::escape_str(registered_id) + "}");
            return;
        }

        if (method == "GET" && path == "/cluster/nodes") {
            std::string q_role;
            std::string q_digest;
            std::string q_az;
            size_t p = 0;
            while (p < query.size()) {
                size_t amp = query.find('&', p);
                std::string kv = (amp == std::string::npos) ? query.substr(p) : query.substr(p, amp - p);
                size_t eq = kv.find('=');
                if (eq != std::string::npos) {
                    std::string k = cluster_discovery_detail::url_decode_param(kv.substr(0, eq));
                    std::string v = cluster_discovery_detail::url_decode_param(kv.substr(eq + 1));
                    if (k == "role") q_role = v;
                    else if (k == "digest") q_digest = v;
                    else if (k == "az") q_az = v;
                }
                if (amp == std::string::npos) break;
                p = amp + 1;
            }
            uint64_t digest_filter = 0;
            if (!q_digest.empty() && !parse_cluster_digest_hex(q_digest, digest_filter)) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":\"invalid_digest\"}");
                return;
            }
            const int64_t now_ms = cluster_discovery_now_ms();
            std::vector<ClusterNodeAnnouncement> raw;
            {
                std::lock_guard<std::mutex> lk(mu_);
                evict_expired_locked(now_ms);
                raw.reserve(nodes_.size());
                for (const auto& kv : nodes_) raw.push_back(kv.second);
            }
            const auto matched = filter_and_sort_cluster_nodes(raw, q_role, digest_filter, q_az, now_ms);
            std::string out = "{\"nodes\":[";
            size_t emitted = 0;
            for (const auto& m : matched) {
                std::string entry = serialize_cluster_announcement_json(m);
                const size_t sep_len = (emitted > 0) ? 1u : 0u;
                if (out.size() + sep_len + entry.size() + 64u > kClusterSeedMaxResponseBytes) {
                    break;
                }
                if (emitted > 0) out += ",";
                out += entry;
                ++emitted;
            }
            out += "]}";
            send_http_json(cfd, 200, "OK", out);
            return;
        }

        send_http_json(cfd, 404, "Not Found", "{\"error\":\"not_found\"}");
    }

    void worker_loop() {
        while (true) {
            PendingClient item;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [this]() { return !running_.load() || !pending_.empty(); });
                if (pending_.empty()) {
                    if (!running_.load()) break;
                    continue;
                }
                item = pending_.front();
                pending_.pop_front();
            }
            handle_client(item.fd, item.peer_addr);
            cluster_discovery_detail::close_sock(item.fd);
        }
    }

    void accept_loop() {
        while (running_.load()) {
            struct pollfd pfd{};
            pfd.fd = listen_sock_;
            pfd.events = POLLIN;
            int pr = cluster_discovery_detail::poll_sock(&pfd, 1, 50);
            if (pr <= 0 || !(pfd.revents & POLLIN)) continue;
            struct sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            cluster_discovery_detail::sock_t cfd =
                ::accept(listen_sock_, reinterpret_cast<struct sockaddr*>(&cli), &clen);
            if (cfd == cluster_discovery_detail::kBadSock) continue;
            bool enqueued = false;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (pending_.size() < kClusterSeedMaxQueuedClients) {
                    pending_.push_back(PendingClient{cfd, cli.sin_addr});
                    enqueued = true;
                }
            }
            if (enqueued) {
                q_cv_.notify_one();
            } else {
                send_http_json(cfd, 503, "Service Unavailable", "{\"error\":\"busy\"}");
                cluster_discovery_detail::close_sock(cfd);
            }
        }
    }

    ClusterSeedServerConfig cfg_;
    cluster_discovery_detail::sock_t listen_sock_ = cluster_discovery_detail::kBadSock;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
    std::mutex mu_;
    std::unordered_map<std::string, ClusterNodeAnnouncement> nodes_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<PendingClient> pending_;
    std::vector<std::thread> workers_;
    std::thread thread_;
};

class ClusterSeedClient {
public:
    explicit ClusterSeedClient(std::string seed_address, int timeout_ms = 2000)
        : seed_address_(std::move(seed_address)), timeout_ms_(std::clamp(timeout_ms, 100, 60000)) {}

    bool register_node(const ClusterNodeAnnouncement& ann, std::string* err_out = nullptr) const {
        std::string resp_body;
        int status = 0;
        const std::string body = serialize_cluster_announcement_json(ann);
        if (!http_request("POST", "/cluster/register", body, status, resp_body, err_out)) {
            return false;
        }
        if (status != 200) {
            if (err_out) *err_out = "seed register returned HTTP " + std::to_string(status);
            return false;
        }
        return true;
    }

    bool discover(
        const std::string& role,
        uint64_t model_digest,
        std::vector<ClusterNodeAnnouncement>& out,
        const std::string& local_az = "",
        std::string* err_out = nullptr) const {
        std::string path = "/cluster/nodes";
        std::string sep = "?";
        if (!role.empty()) {
            path += sep + "role=" + cluster_discovery_detail::url_encode_param(role);
            sep = "&";
        }
        if (model_digest != 0) {
            path += sep + "digest=" + format_cluster_digest_hex(model_digest);
            sep = "&";
        }
        if (!local_az.empty()) {
            path += sep + "az=" + cluster_discovery_detail::url_encode_param(local_az);
        }
        std::string resp_body;
        int status = 0;
        if (!http_request("GET", path, "", status, resp_body, err_out)) {
            return false;
        }
        if (status != 200) {
            if (err_out) *err_out = "seed discover returned HTTP " + std::to_string(status);
            return false;
        }
        try {
            json::Value root = json::parse(resp_body);
            if (!root.is_object() || !root["nodes"].is_array()) {
                if (err_out) *err_out = "seed discover response missing nodes array";
                return false;
            }
            const int64_t now_ms = cluster_discovery_now_ms();
            std::vector<ClusterNodeAnnouncement> parsed;
            for (const auto& elem : root["nodes"].arr) {
                ClusterNodeAnnouncement a;
                if (parse_cluster_announcement_value(elem, a)) {
                    a.last_seen_ms = now_ms;
                    parsed.push_back(std::move(a));
                }
            }
            out = filter_and_sort_cluster_nodes(parsed, role, model_digest, local_az, now_ms);
            return true;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("seed discover JSON error: ") + e.what();
            return false;
        }
    }

    std::vector<std::string> discover_addresses(
        const std::string& role,
        uint64_t model_digest,
        const std::string& local_az = "",
        std::string* err_out = nullptr) const {
        std::vector<ClusterNodeAnnouncement> nodes;
        if (!discover(role, model_digest, nodes, local_az, err_out)) return {};
        return extract_cluster_addresses(nodes);
    }

private:
    bool http_request(
        const std::string& method,
        const std::string& path,
        const std::string& body,
        int& status_out,
        std::string& resp_body_out,
        std::string* err_out) const {
        std::string host;
        uint16_t port = 0;
        if (!parse_cluster_host_port(seed_address_, host, port)) {
            if (err_out) *err_out = "invalid seed address: " + seed_address_;
            return false;
        }
        cluster_discovery_detail::sock_t s = cluster_discovery_detail::connect_tcp_with_timeout(host, port, timeout_ms_);
        if (s == cluster_discovery_detail::kBadSock) {
            if (err_out) *err_out = "failed to connect to seed " + seed_address_;
            return false;
        }
        std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + seed_address_ +
                          "\r\nConnection: close\r\n";
        if (!body.empty() || method == "POST") {
            req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        req += "\r\n" + body;
        if (!cluster_discovery_detail::send_all(s, req.data(), req.size())) {
            cluster_discovery_detail::close_sock(s);
            if (err_out) *err_out = "failed sending request to seed " + seed_address_;
            return false;
        }
        std::string resp;
        char buf[4096];
        while (true) {
            ssize_t n = ::recv(s, buf, sizeof(buf), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                cluster_discovery_detail::close_sock(s);
                if (err_out) *err_out = "failed reading response from seed " + seed_address_;
                return false;
            }
            if (n == 0) break;
            resp.append(buf, static_cast<size_t>(n));
            if (resp.size() > kClusterSeedMaxResponseBytes) {
                cluster_discovery_detail::close_sock(s);
                if (err_out) *err_out = "seed response exceeded max size";
                return false;
            }
        }
        cluster_discovery_detail::close_sock(s);

        size_t hdr_end = resp.find("\r\n\r\n");
        if (hdr_end == std::string::npos) {
            if (err_out) *err_out = "malformed HTTP response from seed";
            return false;
        }
        size_t line_end = resp.find("\r\n");
        std::string status_line = resp.substr(0, line_end);
        size_t sp1 = status_line.find(' ');
        if (sp1 == std::string::npos) {
            if (err_out) *err_out = "malformed HTTP status line from seed";
            return false;
        }
        status_out = std::atoi(status_line.c_str() + sp1 + 1);
        resp_body_out = resp.substr(hdr_end + 4);
        return true;
    }

    std::string seed_address_;
    int timeout_ms_ = 2000;
};

class ClusterSeedHeartbeat {
public:
    using UpdateFn = std::function<void(ClusterNodeAnnouncement&)>;

    ClusterSeedHeartbeat(
        std::string seed_address,
        ClusterNodeAnnouncement ann,
        int interval_ms = 3000,
        UpdateFn updater = {})
        : client_(std::move(seed_address), 2000),
          ann_(std::move(ann)),
          interval_ms_(std::clamp(interval_ms, 100, 60000)),
          updater_(std::move(updater)) {
        if (ann_.node_id.empty()) ann_.node_id = generate_cluster_node_id();
        if (ann_.ttl_ms <= 0) ann_.ttl_ms = kClusterDiscoveryDefaultTtlMs;
    }

    ~ClusterSeedHeartbeat() { stop(); }

    ClusterSeedHeartbeat(const ClusterSeedHeartbeat&) = delete;
    ClusterSeedHeartbeat& operator=(const ClusterSeedHeartbeat&) = delete;

    bool start() {
        if (running_.load()) return true;
        running_.store(true);
        thread_ = std::thread([this]() { run_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) return;
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    void run_loop() {
        while (running_.load()) {
            ClusterNodeAnnouncement copy;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (updater_) updater_(ann_);
                copy = ann_;
            }
            (void)client_.register_node(copy);
            std::unique_lock<std::mutex> lk(cv_mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(interval_ms_), [this]() { return !running_.load(); });
        }
    }

    ClusterSeedClient client_;
    ClusterNodeAnnouncement ann_;
    int interval_ms_ = 3000;
    UpdateFn updater_;
    std::atomic<bool> running_{false};
    std::mutex mu_;
    std::mutex cv_mu_;
    std::condition_variable cv_;
    std::thread thread_;
};

class ClusterNodeAnnouncer {
public:
    using UpdateFn = std::function<void(ClusterNodeAnnouncement&)>;

    ClusterNodeAnnouncer() = default;
    ~ClusterNodeAnnouncer() { stop(); }

    ClusterNodeAnnouncer(const ClusterNodeAnnouncer&) = delete;
    ClusterNodeAnnouncer& operator=(const ClusterNodeAnnouncer&) = delete;

    void start(
        bool enable_lan_multicast,
        const std::string& seed_address,
        ClusterNodeAnnouncement ann,
        UpdateFn updater = {}) {
        stop();
        if (ann.node_id.empty()) ann.node_id = generate_cluster_node_id();
        if (ann.ttl_ms <= 0) ann.ttl_ms = kClusterDiscoveryDefaultTtlMs;
        if (enable_lan_multicast) {
            LanDiscoveryConfig lcfg;
            lcfg.interval_ms = 1000;
            lan_ = std::make_unique<LanDiscoveryBroadcaster>(lcfg, ann, updater);
            if (!lan_->start()) {
                fprintf(stderr, "[cluster-discovery] warning: failed to start LAN multicast broadcaster on %s:%u\n",
                        lcfg.multicast_group.c_str(), static_cast<unsigned>(lcfg.port));
                lan_.reset();
            } else {
                fprintf(stderr, "[cluster-discovery] broadcasting %s beacon (%s) on %s:%u digest=0x%s\n",
                        ann.role.c_str(), ann.address.c_str(),
                        lcfg.multicast_group.c_str(), static_cast<unsigned>(lcfg.port),
                        format_cluster_digest_hex(ann.model_digest).c_str());
            }
        }
        if (!seed_address.empty()) {
            const int hb_ms = static_cast<int>(std::clamp<int64_t>(ann.ttl_ms / 3, 500, 5000));
            seed_ = std::make_unique<ClusterSeedHeartbeat>(seed_address, ann, hb_ms, updater);
            seed_->start();
            fprintf(stderr, "[cluster-discovery] registering %s (%s) with seed %s digest=0x%s\n",
                    ann.role.c_str(), ann.address.c_str(), seed_address.c_str(),
                    format_cluster_digest_hex(ann.model_digest).c_str());
        }
    }

    void stop() {
        if (lan_) {
            lan_->stop();
            lan_.reset();
        }
        if (seed_) {
            seed_->stop();
            seed_.reset();
        }
    }

private:
    std::unique_ptr<LanDiscoveryBroadcaster> lan_;
    std::unique_ptr<ClusterSeedHeartbeat> seed_;
};

inline std::vector<std::string> discover_cluster_peers(
    bool use_lan_multicast,
    const std::string& seed_address,
    const std::string& role,
    uint64_t model_digest,
    int wait_ms = kClusterDiscoveryDefaultWaitMs,
    const std::string& local_az = "") {
    std::vector<ClusterNodeAnnouncement> merged;
    const int clamped_wait = std::clamp(wait_ms, kClusterDiscoveryMinWaitMs, kClusterDiscoveryMaxWaitMs);

    if (use_lan_multicast) {
        LanDiscoveryConfig lcfg;
        LanDiscoveryListener listener(lcfg);
        if (listener.start()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(clamped_wait));
            auto lan_nodes = listener.snapshot(role, model_digest, local_az);
            merged.insert(merged.end(), lan_nodes.begin(), lan_nodes.end());
            listener.stop();
        }
    }

    if (!seed_address.empty()) {
        ClusterSeedClient client(seed_address, std::min(clamped_wait, 5000));
        std::vector<ClusterNodeAnnouncement> seed_nodes;
        std::string err;
        if (client.discover(role, model_digest, seed_nodes, local_az, &err)) {
            merged.insert(merged.end(), seed_nodes.begin(), seed_nodes.end());
        } else if (!err.empty()) {
            fprintf(stderr, "[cluster-discovery] warning: seed query failed (%s)\n", err.c_str());
        }
    }

    const int64_t now_ms = cluster_discovery_now_ms();
    for (auto& n : merged) {
        n.last_seen_ms = now_ms;
    }
    auto sorted = filter_and_sort_cluster_nodes(merged, role, model_digest, local_az, now_ms);
    return extract_cluster_addresses(sorted);
}

inline std::vector<std::string> resolve_expert_peers_with_discovery(
    const std::vector<std::string>& configured_peers,
    bool cluster_discover,
    const std::string& seed_address,
    uint64_t model_digest,
    int wait_ms = kClusterDiscoveryDefaultWaitMs,
    const std::string& local_az = "") {
    bool has_auto = false;
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;
    for (const auto& p : configured_peers) {
        if (cluster_discovery_detail::to_lower_ascii(p) == "auto") {
            has_auto = true;
        } else if (!p.empty() && seen.insert(p).second) {
            out.push_back(p);
        }
    }
    if (has_auto) {
        const bool use_lan = cluster_discover || seed_address.empty();
        fprintf(stderr, "[cluster-discovery] discovering expert_bank peers (lan=%s seed=%s wait=%dms digest=0x%s)...\n",
                use_lan ? "on" : "off",
                seed_address.empty() ? "none" : seed_address.c_str(),
                wait_ms,
                format_cluster_digest_hex(model_digest).c_str());
        auto found = discover_cluster_peers(use_lan, seed_address, "expert_bank", model_digest, wait_ms, local_az);
        fprintf(stderr, "[cluster-discovery] discovered %zu matching expert_bank peer(s)\n", found.size());
        for (const auto& addr : found) {
            if (seen.insert(addr).second) {
                out.push_back(addr);
            }
        }
    }
    return out;
}

}
