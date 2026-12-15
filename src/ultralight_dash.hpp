#pragma once
// WarpGrid Opt-In Ultralight Dashboard Core (Header-Only, Zero External Dependencies).
// Connects to any running WarpGrid server's GET /status endpoint (leaving the browser
// dashboard in src/dashboard_html.hpp completely untouched) and provides:
//   1. Minimal POSIX HTTP/1.1 client with timeout + optional Bearer token auth.
//   2. Typed parser for WarpGrid /status JSON using src/json.hpp.
//   3. Zero-flicker ANSI/UTF-8 (and plain ASCII) TUI renderer with sparklines & bars.

#include "json.hpp"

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
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace warpgrid::dash {

struct HistoryPoint {
    int64_t ts_ms = 0;
    double tok_per_sec = 0.0;
};

struct SlotInfo {
    int slot_id = 0;
    bool active = false;
    int64_t pos = 0;
    int64_t cached_tokens = 0;
    int64_t generated = 0;
    bool dflash2_active = false;
    double temperature = 0.0;
    std::string parse_mode;
};

struct RecentRequestInfo {
    int64_t ts_ms = 0;
    std::string req_id;
    int64_t prompt_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t completion_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double decode_tps = 0.0;
    double prefill_tps = 0.0;
    double mean_a = 0.0;
    std::string finish_reason;
    bool cancelled = false;
    std::string error;
};

struct StatusSnapshot {
    bool ok = false;
    int http_status = 0;
    std::string error;

    std::string version;
    std::string model;
    std::string backend;
    double uptime_s = 0.0;
    int max_slots = 0;
    int max_seq_len = 0;
    bool dflash2_enabled = false;
    bool vision_enabled = false;

    int64_t req_total = 0;
    int64_t req_active = 0;
    int64_t req_pending = 0;
    int64_t req_cancelled = 0;
    int64_t req_error = 0;

    int64_t prompt_tokens_total = 0;
    int64_t cached_tokens_total = 0;
    int64_t generated_tokens_total = 0;
    double cache_hit_ratio = 0.0;

    double ttft_ms_avg = 0.0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double decode_tok_per_sec = 0.0;
    double live_tok_per_sec = 0.0;
    double prefill_last_tok_per_sec = 0.0;
    double prefill_avg_tok_per_sec = 0.0;
    double prefill_peak_tok_per_sec = 0.0;

    double host_mem_total_mib = 0.0;
    double host_mem_avail_mib = 0.0;

    int64_t kv_blocks_used = 0;
    int64_t kv_blocks_total = 0;
    double kv_util_pct = 0.0;

    int64_t spec_steps = 0;
    double spec_accept_ratio = 0.0;
    double spec_mean_a = 0.0;

    bool profile_available = false;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    std::string kv_format;
    double kv_total_mib = 0.0;
    std::string weight_format;
    bool hybrid_moe = false;
    int vram_expert_slots = 0;
    int total_experts = 0;
    bool ssd_cache_enabled = false;
    std::string cpu_isa;

    std::vector<HistoryPoint> history;
    std::vector<double> prefill_series;
    std::vector<SlotInfo> slots;
    std::vector<RecentRequestInfo> recent_requests;
};

struct ParsedUrl {
    std::string host = "127.0.0.1";
    int port = 8888;
    std::string base_path;
    bool is_ipv6 = false;
    bool valid = false;
};

inline bool has_ctl_or_crlf(const std::string& s) noexcept {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

inline bool has_ws_or_ctl(const std::string& s) noexcept {
    for (unsigned char c : s) {
        if (c <= 0x20u || c == 0x7Fu) return true;
    }
    return false;
}

inline bool parse_port_strict(const std::string& port_str, int& out_port) noexcept {
    if (port_str.empty() || port_str.size() > 5) return false;
    int val = 0;
    for (char c : port_str) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        val = val * 10 + (c - '0');
    }
    if (val <= 0 || val > 65535) return false;
    out_port = val;
    return true;
}

inline std::string format_host_header(const ParsedUrl& u) {
    if (u.is_ipv6 || u.host.find(':') != std::string::npos) {
        return "[" + u.host + "]:" + std::to_string(u.port);
    }
    return u.host + ":" + std::to_string(u.port);
}

inline std::string sanitize_terminal_text(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    const size_t n = s.size();
    auto skip_csi = [&](size_t j) -> size_t {
        while (j < n) {
            unsigned char ch = static_cast<unsigned char>(s[j]);
            ++j;
            if (ch >= 0x40u && ch <= 0x7Eu) break;
        }
        return j;
    };
    auto valid_utf8_len = [&](size_t idx) noexcept -> size_t {
        unsigned char b0 = static_cast<unsigned char>(s[idx]);
        size_t sl = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) sl = 2;
        else if (b0 >= 0xE0u && b0 <= 0xEFu) sl = 3;
        else if (b0 >= 0xF0u && b0 <= 0xF4u) sl = 4;
        if (sl < 2 || idx + sl > n) return 0;
        for (size_t k = 1; k < sl; ++k) {
            if ((static_cast<unsigned char>(s[idx + k]) & 0xC0u) != 0x80u) return 0;
        }
        return sl;
    };
    auto skip_st_string = [&](size_t j) -> size_t {
        while (j < n) {
            unsigned char ch = static_cast<unsigned char>(s[j]);
            if (ch == 0x07u) {
                ++j;
                break;
            }
            if (ch == 0x1Bu && j + 1 < n && s[j + 1] == '\\') {
                j += 2;
                break;
            }
            if (ch == 0xC2u && j + 1 < n && static_cast<unsigned char>(s[j + 1]) == 0x9Cu) {
                j += 2;
                break;
            }
            if (size_t ulen = valid_utf8_len(j); ulen >= 2) {
                j += ulen;
                continue;
            }
            if (ch == 0x9Cu) {
                ++j;
                break;
            }
            ++j;
        }
        return j;
    };
    auto is_c1_st_introducer = [](unsigned char b) noexcept -> bool {
        return b == 0x90u || b == 0x98u || b == 0x9Du || b == 0x9Eu || b == 0x9Fu;
    };
    for (size_t i = 0; i < n; ) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0x1Bu) {
            if (i + 1 >= n) break;
            unsigned char nxt = static_cast<unsigned char>(s[i + 1]);
            if (nxt == '[') {
                i = skip_csi(i + 2);
            } else if (nxt == ']' || nxt == 'P' || nxt == '_' || nxt == '^' || nxt == 'X') {
                i = skip_st_string(i + 2);
            } else {
                i += (nxt >= 0x20u && nxt <= 0x7Eu) ? 2 : 1;
            }
            continue;
        }
        if (c < 0x20u || c == 0x7Fu) {
            if (c == '\t') out.push_back(' ');
            ++i;
            continue;
        }
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        // UTF-8 C1 controls (U+0080..U+009F = 0xC2 0x80..0x9F)
        if (c == 0xC2u && i + 1 < n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if (b1 >= 0x80u && b1 <= 0x9Fu) {
                if (b1 == 0x9Bu) i = skip_csi(i + 2);
                else if (is_c1_st_introducer(b1)) i = skip_st_string(i + 2);
                else i += 2;
                continue;
            }
        }
        // Preserve valid UTF-8 multibyte sequences; drop raw non-UTF-8 C1/control bytes.
        size_t seq_len = 0;
        if (c >= 0xC2u && c <= 0xDFu) seq_len = 2;
        else if (c >= 0xE0u && c <= 0xEFu) seq_len = 3;
        else if (c >= 0xF0u && c <= 0xF4u) seq_len = 4;
        if (seq_len >= 2 && i + seq_len <= n) {
            bool ok_utf8 = true;
            for (size_t k = 1; k < seq_len; ++k) {
                unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0u) != 0x80u) { ok_utf8 = false; break; }
            }
            if (ok_utf8) {
                out.append(s, i, seq_len);
                i += seq_len;
                continue;
            }
        }
        if (c == 0x9Bu) {
            i = skip_csi(i + 1);
        } else if (is_c1_st_introducer(c)) {
            i = skip_st_string(i + 1);
        } else {
            ++i;
        }
    }
    return out;
}

inline ParsedUrl parse_http_url(const std::string& raw) {
    ParsedUrl out;
    std::string s = raw;
    // Strip leading/trailing whitespace.
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || has_ctl_or_crlf(s)) return out;

    if (s.rfind("http://", 0) == 0) {
        s = s.substr(7);
    } else if (s.rfind("https://", 0) == 0) {
        // Ultralight client targets local/LAN HTTP WarpGrid endpoints.
        return out;
    }

    size_t slash = s.find('/');
    std::string authority = (slash == std::string::npos) ? s : s.substr(0, slash);
    out.base_path = (slash == std::string::npos) ? "" : s.substr(slash);
    while (!out.base_path.empty() && out.base_path.back() == '/') out.base_path.pop_back();
    if (authority.empty() || has_ws_or_ctl(authority) || has_ws_or_ctl(out.base_path)) return out;

    // IPv6 bracket form: [::1]:8888
    if (authority.front() == '[') {
        size_t rb = authority.find(']');
        if (rb == std::string::npos) return out;
        out.host = authority.substr(1, rb - 1);
        out.is_ipv6 = true;
        if (out.host.empty() || out.host.find('[') != std::string::npos || out.host.find(']') != std::string::npos) {
            return out;
        }
        if (rb + 1 < authority.size()) {
            if (authority[rb + 1] != ':') return out;
            int p = 0;
            if (!parse_port_strict(authority.substr(rb + 2), p)) return out;
            out.port = p;
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            int p = 0;
            if (!parse_port_strict(authority.substr(colon + 1), p)) return out;
            out.port = p;
        } else {
            out.host = authority;
        }
        if (out.host.find(':') != std::string::npos) return out; // Unbracketed IPv6 literal is ambiguous
    }

    if (out.host.empty() || has_ws_or_ctl(out.host)) return out;
    out.valid = true;
    return out;
}

inline std::string decode_chunked_body(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) break;
        std::string hex_len = raw.substr(pos, line_end - pos);
        size_t semi = hex_len.find(';');
        if (semi != std::string::npos) hex_len.resize(semi);
        errno = 0;
        char* endptr = nullptr;
        unsigned long chunk_sz = std::strtoul(hex_len.c_str(), &endptr, 16);
        if (endptr == hex_len.c_str() || errno == ERANGE) break;
        pos = line_end + 2;
        if (chunk_sz == 0) break;
        if (chunk_sz > raw.size() - pos) {
            out.append(raw.data() + pos, raw.size() - pos);
            break;
        }
        out.append(raw.data() + pos, chunk_sz);
        pos += chunk_sz;
        if (raw.size() - pos >= 2 && raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;
    }
    return out;
}

inline int64_t uncached_prompt_tokens(const RecentRequestInfo& r) noexcept {
    const int64_t p = std::max<int64_t>(0, r.prompt_tokens);
    const int64_t c = std::clamp<int64_t>(r.cached_tokens, 0, p);
    return p - c;
}

inline StatusSnapshot parse_status_json(const std::string& body) {
    StatusSnapshot snap;
    try {
        json::Value root = json::parse(body);
        if (!root.is_object()) {
            snap.error = "status payload is not a JSON object";
            return snap;
        }
        auto finite_nonneg = [](double v) { return (std::isfinite(v) && v >= 0.0) ? v : 0.0; };
        snap.version = root["version"].as_str();
        snap.model = root["model"].as_str();
        snap.backend = root["backend"].as_str();
        snap.uptime_s = finite_nonneg(root["uptime_s"].as_double(0.0));
        snap.max_slots = root["max_slots"].as_int(0);
        snap.max_seq_len = root["max_seq_len"].as_int(0);
        snap.dflash2_enabled = root["dflash2_enabled"].as_bool(false);
        snap.vision_enabled = root["vision_enabled"].as_bool(false);

        const auto& req = root["requests"];
        snap.req_total = req["total"].as_i64(0);
        snap.req_active = req["active"].as_i64(0);
        snap.req_pending = req["pending"].as_i64(0);
        snap.req_cancelled = req["cancelled"].as_i64(0);
        snap.req_error = req["error"].as_i64(0);

        const auto& tok = root["tokens"];
        snap.prompt_tokens_total = tok["prompt_total"].as_i64(0);
        snap.cached_tokens_total = tok["cached_total"].as_i64(0);
        snap.generated_tokens_total = tok["generated_total"].as_i64(0);
        snap.cache_hit_ratio = finite_nonneg(tok["cache_hit_ratio"].as_double(0.0));

        const auto& lat = root["latency"];
        snap.ttft_ms_avg = finite_nonneg(lat["ttft_ms_avg"].as_double(0.0));
        snap.ttft_p50_ms = finite_nonneg(lat["ttft_p50_ms"].as_double(0.0));
        snap.ttft_p95_ms = finite_nonneg(lat["ttft_p95_ms"].as_double(0.0));
        snap.decode_tok_per_sec = finite_nonneg(lat["decode_tok_per_sec"].as_double(0.0));
        snap.live_tok_per_sec = finite_nonneg(lat["live_tok_per_sec"].as_double(0.0));

        const auto& hm = root["host_memory"];
        snap.host_mem_total_mib = finite_nonneg(hm["total_mib"].as_double(0.0));
        snap.host_mem_avail_mib = finite_nonneg(hm["available_mib"].as_double(0.0));

        const auto& kv = root["kv_cache"];
        snap.kv_blocks_used = kv["blocks_used"].as_i64(0);
        snap.kv_blocks_total = kv["blocks_total"].as_i64(0);
        snap.kv_util_pct = finite_nonneg(kv["utilization_pct"].as_double(0.0));

        const auto& sp = root["speculative"];
        snap.spec_steps = sp["steps"].as_i64(0);
        snap.spec_accept_ratio = finite_nonneg(sp["accept_ratio"].as_double(0.0));
        snap.spec_mean_a = finite_nonneg(sp["mean_tokens_per_step"].as_double(0.0));

        const auto& rp = root["runtime_profile"];
        if (rp.is_object()) {
            snap.profile_available = rp["available"].as_bool(false);
            snap.gpu_name = rp["gpu_name"].as_str();
            snap.vram_total_mib = finite_nonneg(rp["vram_total_mib"].as_double(0.0));
            snap.kv_format = rp["kv_format"].as_str();
            snap.kv_total_mib = finite_nonneg(rp["kv_total_mib"].as_double(0.0));
            snap.weight_format = rp["weight_format"].as_str();
            snap.hybrid_moe = rp["hybrid_moe"].as_bool(false);
            snap.vram_expert_slots = rp["vram_expert_slots"].as_int(0);
            snap.total_experts = rp["total_experts"].as_int(0);
            snap.ssd_cache_enabled = rp["ssd_cache_enabled"].as_bool(false);
            snap.cpu_isa = rp["cpu_isa"].as_str();
        }

        const auto& hist = root["history"];
        if (hist.is_array()) {
            snap.history.reserve(hist.arr.size());
            for (const auto& hv : hist.arr) {
                if (!hv.is_object()) continue;
                HistoryPoint hp;
                hp.ts_ms = hv["ts_ms"].as_i64(0);
                hp.tok_per_sec = finite_nonneg(hv["tok_per_sec"].as_double(0.0));
                snap.history.push_back(hp);
            }
        }

        const auto& sls = root["slots"];
        if (sls.is_array()) {
            snap.slots.reserve(sls.arr.size());
            for (const auto& sv : sls.arr) {
                if (!sv.is_object()) continue;
                SlotInfo si;
                si.slot_id = sv["slot_id"].as_int(0);
                si.active = sv["active"].as_bool(false);
                si.pos = sv["pos"].as_i64(0);
                si.cached_tokens = sv["cached_tokens"].as_i64(0);
                si.generated = sv["generated"].as_i64(0);
                si.dflash2_active = sv["dflash2_active"].as_bool(false);
                si.temperature = finite_nonneg(sv["temperature"].as_double(0.0));
                si.parse_mode = sv["parse_mode"].as_str();
                snap.slots.push_back(std::move(si));
            }
        }

        const auto& rqs = root["recent_requests"];
        if (rqs.is_array()) {
            snap.recent_requests.reserve(rqs.arr.size());
            for (const auto& rv : rqs.arr) {
                if (!rv.is_object()) continue;
                RecentRequestInfo ri;
                ri.ts_ms = rv["ts_ms"].as_i64(0);
                ri.req_id = rv["req_id"].as_str();
                ri.prompt_tokens = rv["prompt_tokens"].as_i64(0);
                ri.cached_tokens = rv["cached_tokens"].as_i64(0);
                ri.completion_tokens = rv["completion_tokens"].as_i64(0);
                ri.ttft_ms = finite_nonneg(rv["ttft_ms"].as_double(0.0));
                ri.total_ms = finite_nonneg(rv["total_ms"].as_double(0.0));
                ri.decode_tps = finite_nonneg(rv["decode_tps"].as_double(0.0));
                ri.prefill_tps = finite_nonneg(rv["prefill_tps"].as_double(0.0));
                if (ri.prefill_tps <= 0.0) {
                    const int64_t uncached = uncached_prompt_tokens(ri);
                    if (ri.ttft_ms > 0.0 && uncached > 0) {
                        const double pf = (static_cast<double>(uncached) * 1000.0) / ri.ttft_ms;
                        ri.prefill_tps = finite_nonneg(pf);
                    }
                }
                ri.mean_a = finite_nonneg(rv["mean_a"].as_double(0.0));
                ri.finish_reason = rv["finish_reason"].as_str();
                ri.cancelled = rv["cancelled"].as_bool(false);
                ri.error = rv["error"].as_str();
                snap.recent_requests.push_back(std::move(ri));
            }
            // Normalize recent_requests to newest-first once (matching server push_front contract)
            if (snap.recent_requests.size() >= 2 &&
                snap.recent_requests.front().ts_ms < snap.recent_requests.back().ts_ms) {
                std::reverse(snap.recent_requests.begin(), snap.recent_requests.end());
            }
            // Build chronological prefill throughput series (oldest -> newest)
            double sum_uncached = 0.0;
            double sum_ttft_ms = 0.0;
            size_t weighted_n = 0;
            snap.prefill_series.reserve(snap.recent_requests.size());
            for (size_t i = snap.recent_requests.size(); i > 0; --i) {
                const auto& r = snap.recent_requests[i - 1];
                if (r.prefill_tps > 0.0 && std::isfinite(r.prefill_tps)) {
                    snap.prefill_series.push_back(r.prefill_tps);
                    snap.prefill_last_tok_per_sec = r.prefill_tps;
                    snap.prefill_peak_tok_per_sec = std::max(snap.prefill_peak_tok_per_sec, r.prefill_tps);
                    const int64_t uncached = uncached_prompt_tokens(r);
                    if (std::isfinite(r.ttft_ms) && r.ttft_ms > 0.0 && uncached > 0) {
                        sum_uncached += static_cast<double>(uncached);
                        sum_ttft_ms += r.ttft_ms;
                        ++weighted_n;
                    }
                }
            }
            if (weighted_n == snap.prefill_series.size() && sum_ttft_ms > 0.0 && sum_uncached > 0.0) {
                const double avg = (sum_uncached * 1000.0) / sum_ttft_ms;
                snap.prefill_avg_tok_per_sec = std::isfinite(avg) ? avg : 0.0;
            } else if (!snap.prefill_series.empty()) {
                double ssum = 0.0;
                for (double v : snap.prefill_series) ssum += v;
                snap.prefill_avg_tok_per_sec = ssum / static_cast<double>(snap.prefill_series.size());
            }
        }

        snap.ok = true;
        snap.http_status = 200;
    } catch (const std::exception& e) {
        snap.ok = false;
        snap.error = std::string("JSON parse error: ") + e.what();
    }
    return snap;
}

struct ResolvedAddr {
    int family = AF_UNSPEC;
    int socktype = SOCK_STREAM;
    int protocol = 0;
    sockaddr_storage addr{};
    socklen_t addrlen = 0;
};

inline bool try_parse_ip_literal(const ParsedUrl& u, std::vector<ResolvedAddr>& out) {
    if (!u.is_ipv6) {
        sockaddr_in sin{};
        if (::inet_pton(AF_INET, u.host.c_str(), &sin.sin_addr) == 1) {
            sin.sin_family = AF_INET;
            sin.sin_port = htons(static_cast<uint16_t>(u.port));
            ResolvedAddr ra{};
            ra.family = AF_INET;
            ra.socktype = SOCK_STREAM;
            ra.protocol = 0;
            std::memcpy(&ra.addr, &sin, sizeof(sin));
            ra.addrlen = static_cast<socklen_t>(sizeof(sin));
            out.push_back(ra);
            return true;
        }
    }
    sockaddr_in6 sin6{};
    if (::inet_pton(AF_INET6, u.host.c_str(), &sin6.sin6_addr) == 1) {
        sin6.sin6_family = AF_INET6;
        sin6.sin6_port = htons(static_cast<uint16_t>(u.port));
        ResolvedAddr ra{};
        ra.family = AF_INET6;
        ra.socktype = SOCK_STREAM;
        ra.protocol = 0;
        std::memcpy(&ra.addr, &sin6, sizeof(sin6));
        ra.addrlen = static_cast<socklen_t>(sizeof(sin6));
        out.push_back(ra);
        return true;
    }
    return false;
}

inline std::atomic<int>& inflight_dns_counter() noexcept {
    static std::atomic<int> g_inflight_dns{0};
    return g_inflight_dns;
}

template <typename ResolverFn>
inline bool resolve_with_deadline(ResolverFn&& fn,
                                  std::chrono::steady_clock::time_point deadline,
                                  std::vector<ResolvedAddr>& out_addrs,
                                  std::string& out_err) {
    if (std::chrono::steady_clock::now() >= deadline) {
        out_err = "DNS resolve timeout";
        return false;
    }
    auto& inflight = inflight_dns_counter();
    constexpr int kMaxInflightDns = 4;
    int cur = inflight.load(std::memory_order_relaxed);
    while (cur < kMaxInflightDns &&
           !inflight.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {
    }
    if (cur >= kMaxInflightDns) {
        out_err = "DNS resolve timeout (resolver busy)";
        return false;
    }

    struct ResolveState {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::vector<ResolvedAddr> addrs;
        std::string err;
    };
    auto st = std::make_shared<ResolveState>();
    try {
        std::thread([st, fn = std::forward<ResolverFn>(fn)]() mutable {
            struct Guard {
                ~Guard() { inflight_dns_counter().fetch_sub(1, std::memory_order_release); }
            } guard;
            std::vector<ResolvedAddr> local_addrs;
            std::string local_err;
            fn(local_addrs, local_err);
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->addrs = std::move(local_addrs);
                st->err = std::move(local_err);
                st->done = true;
            }
            st->cv.notify_one();
        }).detach();
    } catch (...) {
        inflight.fetch_sub(1, std::memory_order_release);
        out_err = "DNS resolve failed: unable to spawn resolver thread";
        return false;
    }

    std::unique_lock<std::mutex> lk(st->mu);
    if (!st->cv.wait_until(lk, deadline, [&]() { return st->done; })) {
        out_err = "DNS resolve timeout";
        return false;
    }
    if (st->addrs.empty()) {
        out_err = st->err.empty() ? "DNS resolve failed" : st->err;
        return false;
    }
    out_addrs = std::move(st->addrs);
    return true;
}

inline bool resolve_endpoints_with_deadline(const ParsedUrl& u,
                                            std::chrono::steady_clock::time_point deadline,
                                            std::vector<ResolvedAddr>& out_addrs,
                                            std::string& out_err) {
    out_addrs.clear();
    if (try_parse_ip_literal(u, out_addrs)) return true;

    const std::string host = u.host;
    const std::string port_s = std::to_string(u.port);
    const int family_hint = u.is_ipv6 ? AF_INET6 : AF_UNSPEC;
    return resolve_with_deadline(
        [host, port_s, family_hint](std::vector<ResolvedAddr>& addrs, std::string& err) {
            struct addrinfo hints{};
            hints.ai_family = family_hint;
            hints.ai_socktype = SOCK_STREAM;
            struct addrinfo* res = nullptr;
            int gai = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
            if (gai != 0 || !res) {
                err = std::string("DNS resolve failed: ") + ::gai_strerror(gai);
                if (res) ::freeaddrinfo(res);
                return;
            }
            for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
                if (!p->ai_addr || p->ai_addrlen == 0 ||
                    static_cast<size_t>(p->ai_addrlen) > sizeof(sockaddr_storage)) {
                    continue;
                }
                ResolvedAddr ra{};
                ra.family = p->ai_family;
                ra.socktype = p->ai_socktype;
                ra.protocol = p->ai_protocol;
                std::memcpy(&ra.addr, p->ai_addr, static_cast<size_t>(p->ai_addrlen));
                ra.addrlen = p->ai_addrlen;
                addrs.push_back(ra);
            }
            ::freeaddrinfo(res);
            if (addrs.empty()) err = "DNS resolve returned no usable addresses";
        },
        deadline, out_addrs, out_err);
}

inline StatusSnapshot fetch_status(const std::string& endpoint_url,
                                   const std::string& api_key = "",
                                   int timeout_ms = 1200) {
    StatusSnapshot snap;
    ParsedUrl u = parse_http_url(endpoint_url);
    if (!u.valid) {
        snap.error = "Invalid HTTP endpoint URL: " + sanitize_terminal_text(endpoint_url);
        return snap;
    }
    if (has_ctl_or_crlf(api_key)) {
        snap.error = "Invalid API key (contains control/CRLF characters)";
        return snap;
    }

    const int eff_timeout_ms = std::max(1, timeout_ms);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);
    auto remaining_ms = [&]() -> int {
        auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        return rem > 0 ? static_cast<int>(rem) : 0;
    };

    std::vector<ResolvedAddr> addrs;
    std::string resolve_err;
    if (!resolve_endpoints_with_deadline(u, deadline, addrs, resolve_err)) {
        snap.error = resolve_err;
        return snap;
    }

    int fd = -1;
    for (const auto& a : addrs) {
        int rem = remaining_ms();
        if (rem <= 0) break;
        fd = ::socket(a.family, a.socktype, a.protocol);
        if (fd < 0) continue;
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
            ::close(fd);
            fd = -1;
            continue;
        }
        // Keep the socket non-blocking for connect, send, and recv so every I/O step
        // strictly respects the overall request deadline.
        int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&a.addr), a.addrlen);
        if (rc == 0) {
            break;
        }
        if (errno == EINPROGRESS) {
            int pr = 0;
            do {
                rem = remaining_ms();
                if (rem <= 0) { pr = 0; break; }
                struct pollfd pfd{fd, POLLOUT, 0};
                pr = ::poll(&pfd, 1, rem);
            } while (pr < 0 && errno == EINTR);
            int so_err = 0;
            socklen_t slen = sizeof(so_err);
            if (pr > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                break;
            }
        }
        ::close(fd);
        fd = -1;
    }

    if (fd < 0) {
        snap.error = "Connection refused/timeout to " + format_host_header(u);
        return snap;
    }

    std::string path = u.base_path + "/status";
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << format_host_header(u) << "\r\n"
        << "User-Agent: warpgrid-ultralight-dash/1.0\r\n"
        << "Accept: application/json\r\n"
        << "Connection: close\r\n";
    if (!api_key.empty()) {
        req << "Authorization: Bearer " << api_key << "\r\n";
    }
    req << "\r\n";
    const std::string req_str = req.str();

#ifdef MSG_NOSIGNAL
    constexpr int kSendFlags = MSG_NOSIGNAL;
#else
    constexpr int kSendFlags = 0;
#endif
    size_t sent = 0;
    while (sent < req_str.size()) {
        int rem = remaining_ms();
        if (rem <= 0) {
            ::close(fd);
            snap.error = "Write timeout sending GET /status";
            return snap;
        }
        struct pollfd pfd{fd, POLLOUT, 0};
        int pr = ::poll(&pfd, 1, rem);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) {
            ::close(fd);
            snap.error = "Write timeout sending GET /status";
            return snap;
        }
        ssize_t n = ::send(fd, req_str.data() + sent, req_str.size() - sent, kSendFlags);
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (n <= 0) {
            ::close(fd);
            snap.error = "Socket write error";
            return snap;
        }
        sent += static_cast<size_t>(n);
    }

    constexpr size_t kMaxRespBytes = 2 * 1024 * 1024;
    std::string raw;
    raw.reserve(8192);
    char buf[4096];
    for (;;) {
        int rem = remaining_ms();
        if (rem <= 0) {
            ::close(fd);
            snap.error = "Read timeout receiving /status";
            return snap;
        }
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, rem);
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) {
            ::close(fd);
            snap.error = "Read timeout receiving /status";
            return snap;
        }
        if (pr < 0) break;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            if (raw.empty()) {
                ::close(fd);
                snap.error = "Socket read error";
                return snap;
            }
            break;
        }
        if (n == 0) break;
        if (raw.size() + static_cast<size_t>(n) > kMaxRespBytes) {
            ::close(fd);
            snap.error = "Response exceeded 2 MiB safety cap";
            return snap;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        snap.error = "Malformed HTTP response from /status";
        return snap;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    std::string body = raw.substr(hdr_end + 4);

    // Parse HTTP status line: HTTP/1.1 200 OK
    size_t sp1 = hdrs.find(' ');
    if (sp1 != std::string::npos) {
        snap.http_status = std::atoi(hdrs.c_str() + sp1 + 1);
    }
    if (snap.http_status != 200) {
        snap.error = "HTTP " + std::to_string(snap.http_status) + " from /status";
        return snap;
    }

    // Lowercase header search for chunked transfer-encoding.
    std::string hdrs_lc = hdrs;
    std::transform(hdrs_lc.begin(), hdrs_lc.end(), hdrs_lc.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (hdrs_lc.find("transfer-encoding: chunked") != std::string::npos) {
        body = decode_chunked_body(body);
    }

    StatusSnapshot parsed = parse_status_json(body);
    parsed.http_status = snap.http_status;
    return parsed;
}

inline std::string render_bar(double pct, int width = 24, bool unicode = true) {
    if (!std::isfinite(pct)) pct = 0.0;
    pct = std::clamp(pct, 0.0, 100.0);
    int filled = static_cast<int>(std::round((pct / 100.0) * width));
    filled = std::clamp(filled, 0, width);
    std::string out;
    out.reserve(static_cast<size_t>(width) * 3 + 2);
    out.push_back('[');
    for (int i = 0; i < width; ++i) {
        if (unicode) {
            out += (i < filled) ? "█" : "░";
        } else {
            out.push_back(i < filled ? '#' : '-');
        }
    }
    out.push_back(']');
    return out;
}

inline std::string render_sparkline(const std::vector<double>& samples, int max_width = 48, bool unicode = true) {
    static const char* kUtf8Levels[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    static const char kAsciiLevels[8] = {'.', '_', '-', '=', '+', '*', '#', '@'};
    if (samples.empty()) return unicode ? "·" : ".";

    size_t start = samples.size() > static_cast<size_t>(max_width)
                       ? samples.size() - static_cast<size_t>(max_width)
                       : 0;
    double hi = 0.0;
    for (size_t i = start; i < samples.size(); ++i) {
        if (std::isfinite(samples[i]) && samples[i] > hi) hi = samples[i];
    }
    if (hi <= 1e-6) hi = 1.0;

    std::string out;
    for (size_t i = start; i < samples.size(); ++i) {
        double val = (std::isfinite(samples[i]) && samples[i] > 0.0) ? samples[i] : 0.0;
        double ratio = std::clamp(val / hi, 0.0, 1.0);
        int idx = std::clamp(static_cast<int>(std::round(ratio * 7.0)), 0, 7);
        if (unicode) out += kUtf8Levels[idx];
        else out.push_back(kAsciiLevels[idx]);
    }
    return out;
}

inline std::string format_uptime(double secs) {
    if (!std::isfinite(secs) || secs < 0.0) secs = 0.0;
    if (secs > 1e15) secs = 1e15;
    int64_t s = static_cast<int64_t>(secs);
    int64_t h = s / 3600;
    int64_t m = (s % 3600) / 60;
    int64_t r = s % 60;
    char buf[64];
    if (h > 0) std::snprintf(buf, sizeof(buf), "%lldh%02lldm%02llds", (long long)h, (long long)m, (long long)r);
    else if (m > 0) std::snprintf(buf, sizeof(buf), "%lldm%02llds", (long long)m, (long long)r);
    else std::snprintf(buf, sizeof(buf), "%llds", (long long)r);
    return buf;
}

struct RenderOptions {
    std::string endpoint = "http://127.0.0.1:8888";
    int interval_ms = 500;
    bool color = true;
    bool unicode = true;
    bool interactive_footer = true;
};

inline std::string render_tui_frame(const StatusSnapshot& s,
                                    const std::vector<double>& tps_ring,
                                    const RenderOptions& opt) {
    const char* bold = opt.color ? "\x1b[1m" : "";
    const char* dim = opt.color ? "\x1b[2m" : "";
    const char* cyan = opt.color ? "\x1b[36m" : "";
    const char* green = opt.color ? "\x1b[32m" : "";
    const char* yellow = opt.color ? "\x1b[33m" : "";
    const char* red = opt.color ? "\x1b[31m" : "";
    const char* reset = opt.color ? "\x1b[0m" : "";
    const char* rule = opt.unicode
        ? "────────────────────────────────────────────────────────────────────────"
        : "------------------------------------------------------------------------";

    auto clean = [](const std::string& raw, const char* fallback) -> std::string {
        std::string c = sanitize_terminal_text(raw);
        return c.empty() ? std::string(fallback) : c;
    };

    std::ostringstream o;
    o << std::fixed;
    o << bold << cyan << "WARPGRID ULTRALIGHT DASHBOARD" << reset
      << dim << "  [" << sanitize_terminal_text(opt.endpoint) << " | " << opt.interval_ms << "ms]" << reset << "\n"
      << dim << rule << reset << "\n";

    if (!s.ok) {
        o << bold << red << "OFFLINE / ERROR: " << reset << sanitize_terminal_text(s.error) << "\n";
        if (opt.interactive_footer) {
            o << dim << rule << "\n"
              << "Keys: [q] quit  [r] refresh  [+/-] interval" << reset << "\n";
        }
        return o.str();
    }

    o << bold << "Model:   " << reset << clean(s.model, "unknown")
      << (s.vision_enabled ? (std::string("  ") + bold + green + "[VISION]" + reset) : std::string())
      << "  " << dim << "(" << clean(s.backend, "?")
      << " | " << clean(s.version, "dev")
      << " | up " << format_uptime(s.uptime_s) << ")" << reset << "\n";

    if (s.profile_available) {
        o << bold << "Device:  " << reset << clean(s.gpu_name, "CPU/Generic");
        if (s.vram_total_mib > 0.0) {
            o << " (" << std::setprecision(1) << (s.vram_total_mib / 1024.0) << " GiB VRAM)";
        }
        std::string wf = sanitize_terminal_text(s.weight_format);
        std::string kf = sanitize_terminal_text(s.kv_format);
        if (!wf.empty()) o << "  W=" << wf;
        if (!kf.empty()) o << "  KV=" << kf;
        if (s.hybrid_moe) {
            o << "  MoE=" << s.vram_expert_slots << "/" << s.total_experts << " VRAM";
        }
        if (s.ssd_cache_enabled) o << "  SSD-KV=ON";
        o << "\n";
    }

    o << dim << rule << reset << "\n";
    o << bold << green << "Live:    " << std::setprecision(2) << s.live_tok_per_sec << " tok/s" << reset
      << "   Decode avg: " << std::setprecision(2) << s.decode_tok_per_sec << " tok/s"
      << "   Prefill avg: " << std::setprecision(1) << s.prefill_avg_tok_per_sec << " tok/s\n";
    o << bold << "TTFT:    " << reset << "P50/P95: " << std::setprecision(1)
      << s.ttft_p50_ms << "/" << s.ttft_p95_ms << " ms"
      << "   Last prefill: " << std::setprecision(1) << s.prefill_last_tok_per_sec << " tok/s"
      << " (peak " << std::setprecision(1) << s.prefill_peak_tok_per_sec << ")\n";

    o << bold << "Decode:  " << reset << cyan << render_sparkline(tps_ring, 48, opt.unicode) << reset << "\n";
    o << bold << "Prefill: " << reset << yellow << render_sparkline(s.prefill_series, 48, opt.unicode) << reset << "\n";

    const char* kv_col = s.kv_util_pct >= 85.0 ? red : (s.kv_util_pct >= 65.0 ? yellow : green);
    o << bold << "KV Pool: " << reset << kv_col << render_bar(s.kv_util_pct, 24, opt.unicode) << reset
      << " " << std::setprecision(1) << s.kv_util_pct << "% ("
      << s.kv_blocks_used << "/" << s.kv_blocks_total << " blocks)\n";

    if (s.host_mem_total_mib > 0.0) {
        double used_mib = std::max(0.0, s.host_mem_total_mib - s.host_mem_avail_mib);
        double ram_pct = 100.0 * used_mib / s.host_mem_total_mib;
        const char* ram_col = ram_pct >= 90.0 ? red : (ram_pct >= 75.0 ? yellow : cyan);
        o << bold << "HostRAM: " << reset << ram_col << render_bar(ram_pct, 24, opt.unicode) << reset
          << " " << std::setprecision(1) << (used_mib / 1024.0) << "/"
          << (s.host_mem_total_mib / 1024.0) << " GiB (" << ram_pct << "%)\n";
    }

    o << bold << "Cache:   " << reset << std::setprecision(1) << (s.cache_hit_ratio * 100.0) << "% hit"
      << " (" << s.cached_tokens_total << "/" << s.prompt_tokens_total << " prompt tok)"
      << "   Gen: " << s.generated_tokens_total << " tok\n";

    o << bold << "Reqs:    " << reset << "active=" << s.req_active << "/" << s.max_slots
      << " pending=" << s.req_pending
      << " total=" << s.req_total
      << " err=" << s.req_error;
    if (s.spec_steps > 0) {
        o << "   Spec mean_a=" << std::setprecision(2) << s.spec_mean_a
          << " (" << std::setprecision(1) << (s.spec_accept_ratio * 100.0) << "%)";
    }
    o << "\n";

    // Active slots summary
    int active_shown = 0;
    for (const auto& sl : s.slots) {
        if (!sl.active) continue;
        if (active_shown == 0) {
            o << dim << rule << reset << "\n" << bold << "Active Slots:" << reset << "\n";
        }
        o << "  slot#" << sl.slot_id
          << " pos=" << sl.pos
          << " cached=" << sl.cached_tokens
          << " gen=" << sl.generated
          << " mode=" << clean(sl.parse_mode, "text") << "\n";
        if (++active_shown >= 4) break;
    }

    // Recent requests (normalized newest-first in parse_status_json; show most recent 4)
    if (!s.recent_requests.empty()) {
        o << dim << rule << reset << "\n" << bold << "Recent Requests:" << reset << "\n";
        const size_t show_n = std::min<size_t>(4, s.recent_requests.size());
        for (size_t k = 0; k < show_n; ++k) {
            const auto& r = s.recent_requests[k];
            o << "  " << clean(r.req_id, "-")
              << "  p=" << r.prompt_tokens << "(c=" << r.cached_tokens << ")"
              << "  g=" << r.completion_tokens
              << "  ttft=" << std::setprecision(1) << r.ttft_ms << "ms"
              << "  pf=" << std::setprecision(1) << r.prefill_tps << "t/s"
              << "  dec=" << std::setprecision(1) << r.decode_tps << "t/s"
              << "  [" << clean(r.finish_reason, "ok") << "]\n";
        }
    }

    if (opt.interactive_footer) {
        o << dim << rule << "\n"
          << "Keys: [q] quit  [r] refresh  [+/-] interval   (Browser /dashboard unchanged)" << reset << "\n";
    }
    return o.str();
}

} // namespace warpgrid::dash
