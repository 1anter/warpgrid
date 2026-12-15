#pragma once
// WarpGrid Opt-In Ultralight Dashboard Core (Header-Only, Zero External Dependencies).
// Connects to any running WarpGrid server's GET /status endpoint (leaving the browser
// dashboard in src/dashboard_html.hpp completely untouched) and provides:
//   1. Minimal POSIX HTTP/1.1 client with timeout + optional Bearer token auth.
//   2. Typed parser for WarpGrid /status JSON using src/json.hpp.
//   3. Zero-flicker ANSI/UTF-8 (and plain ASCII) TUI renderer with sparklines & bars.

#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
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
    int port = 8080;
    std::string base_path;
    bool valid = false;
};

inline ParsedUrl parse_http_url(const std::string& raw) {
    ParsedUrl out;
    std::string s = raw;
    // Strip leading/trailing whitespace.
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty()) return out;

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
    if (authority.empty()) return out;

    // IPv6 bracket form: [::1]:8080
    if (authority.front() == '[') {
        size_t rb = authority.find(']');
        if (rb == std::string::npos) return out;
        out.host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size()) {
            if (authority[rb + 1] != ':') return out;
            int p = std::atoi(authority.substr(rb + 2).c_str());
            if (p <= 0 || p > 65535) return out;
            out.port = p;
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            std::string port_str = authority.substr(colon + 1);
            if (port_str.empty()) return out;
            for (char c : port_str) {
                if (!std::isdigit(static_cast<unsigned char>(c))) return out;
            }
            int p = std::atoi(port_str.c_str());
            if (p <= 0 || p > 65535) return out;
            out.port = p;
        } else {
            out.host = authority;
        }
    }

    if (out.host.empty()) return out;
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
        char* endptr = nullptr;
        unsigned long chunk_sz = std::strtoul(hex_len.c_str(), &endptr, 16);
        if (endptr == hex_len.c_str()) break;
        pos = line_end + 2;
        if (chunk_sz == 0) break;
        if (pos + chunk_sz > raw.size()) {
            out.append(raw.data() + pos, raw.size() - pos);
            break;
        }
        out.append(raw.data() + pos, chunk_sz);
        pos += chunk_sz;
        if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') pos += 2;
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
        snap.version = root["version"].as_str();
        snap.model = root["model"].as_str();
        snap.backend = root["backend"].as_str();
        snap.uptime_s = root["uptime_s"].as_double(0.0);
        snap.max_slots = root["max_slots"].as_int(0);
        snap.max_seq_len = root["max_seq_len"].as_int(0);
        snap.dflash2_enabled = root["dflash2_enabled"].as_bool(false);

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
        snap.cache_hit_ratio = tok["cache_hit_ratio"].as_double(0.0);

        const auto& lat = root["latency"];
        snap.ttft_ms_avg = lat["ttft_ms_avg"].as_double(0.0);
        snap.ttft_p50_ms = lat["ttft_p50_ms"].as_double(0.0);
        snap.ttft_p95_ms = lat["ttft_p95_ms"].as_double(0.0);
        snap.decode_tok_per_sec = lat["decode_tok_per_sec"].as_double(0.0);
        snap.live_tok_per_sec = lat["live_tok_per_sec"].as_double(0.0);

        const auto& hm = root["host_memory"];
        snap.host_mem_total_mib = hm["total_mib"].as_double(0.0);
        snap.host_mem_avail_mib = hm["available_mib"].as_double(0.0);

        const auto& kv = root["kv_cache"];
        snap.kv_blocks_used = kv["blocks_used"].as_i64(0);
        snap.kv_blocks_total = kv["blocks_total"].as_i64(0);
        snap.kv_util_pct = kv["utilization_pct"].as_double(0.0);

        const auto& sp = root["speculative"];
        snap.spec_steps = sp["steps"].as_i64(0);
        snap.spec_accept_ratio = sp["accept_ratio"].as_double(0.0);
        snap.spec_mean_a = sp["mean_tokens_per_step"].as_double(0.0);

        const auto& rp = root["runtime_profile"];
        if (rp.is_object()) {
            snap.profile_available = rp["available"].as_bool(false);
            snap.gpu_name = rp["gpu_name"].as_str();
            snap.vram_total_mib = rp["vram_total_mib"].as_double(0.0);
            snap.kv_format = rp["kv_format"].as_str();
            snap.kv_total_mib = rp["kv_total_mib"].as_double(0.0);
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
                hp.tok_per_sec = hv["tok_per_sec"].as_double(0.0);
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
                si.temperature = sv["temperature"].as_double(0.0);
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
                ri.ttft_ms = rv["ttft_ms"].as_double(0.0);
                ri.total_ms = rv["total_ms"].as_double(0.0);
                ri.decode_tps = rv["decode_tps"].as_double(0.0);
                if (!std::isfinite(ri.decode_tps) || ri.decode_tps < 0.0) ri.decode_tps = 0.0;
                ri.prefill_tps = rv["prefill_tps"].as_double(0.0);
                if (!std::isfinite(ri.prefill_tps) || ri.prefill_tps < 0.0) ri.prefill_tps = 0.0;
                if (ri.prefill_tps <= 0.0) {
                    const int64_t uncached = uncached_prompt_tokens(ri);
                    if (std::isfinite(ri.ttft_ms) && ri.ttft_ms > 0.0 && uncached > 0) {
                        const double pf = (static_cast<double>(uncached) * 1000.0) / ri.ttft_ms;
                        ri.prefill_tps = std::isfinite(pf) ? pf : 0.0;
                    }
                }
                ri.mean_a = rv["mean_a"].as_double(0.0);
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

inline StatusSnapshot fetch_status(const std::string& endpoint_url,
                                   const std::string& api_key = "",
                                   int timeout_ms = 1200) {
    StatusSnapshot snap;
    ParsedUrl u = parse_http_url(endpoint_url);
    if (!u.valid) {
        snap.error = "Invalid HTTP endpoint URL: " + endpoint_url;
        return snap;
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(u.port);
    int gai = ::getaddrinfo(u.host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        snap.error = std::string("DNS resolve failed: ") + ::gai_strerror(gai);
        return snap;
    }

    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int flags = ::fcntl(fd, F_GETFL, 0);
        ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        if (rc == 0) {
            ::fcntl(fd, F_SETFL, flags);
            break;
        }
        if (errno == EINPROGRESS) {
            struct pollfd pfd{fd, POLLOUT, 0};
            int pr = ::poll(&pfd, 1, timeout_ms);
            int so_err = 0;
            socklen_t slen = sizeof(so_err);
            if (pr > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                ::fcntl(fd, F_SETFL, flags);
                break;
            }
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);

    if (fd < 0) {
        snap.error = "Connection refused/timeout to " + u.host + ":" + port_s;
        return snap;
    }

    std::string path = u.base_path + "/status";
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << u.host << ":" << u.port << "\r\n"
        << "User-Agent: warpgrid-ultralight-dash/1.0\r\n"
        << "Accept: application/json\r\n"
        << "Connection: close\r\n";
    if (!api_key.empty()) {
        req << "Authorization: Bearer " << api_key << "\r\n";
    }
    req << "\r\n";
    const std::string req_str = req.str();

    size_t sent = 0;
    while (sent < req_str.size()) {
        struct pollfd pfd{fd, POLLOUT, 0};
        if (::poll(&pfd, 1, timeout_ms) <= 0) {
            ::close(fd);
            snap.error = "Write timeout sending GET /status";
            return snap;
        }
        ssize_t n = ::send(fd, req_str.data() + sent, req_str.size() - sent, MSG_NOSIGNAL);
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
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr <= 0) break;
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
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
        if (samples[i] > hi) hi = samples[i];
    }
    if (hi <= 1e-6) hi = 1.0;

    std::string out;
    for (size_t i = start; i < samples.size(); ++i) {
        double ratio = std::clamp(samples[i] / hi, 0.0, 1.0);
        int idx = std::clamp(static_cast<int>(std::round(ratio * 7.0)), 0, 7);
        if (unicode) out += kUtf8Levels[idx];
        else out.push_back(kAsciiLevels[idx]);
    }
    return out;
}

inline std::string format_uptime(double secs) {
    int64_t s = static_cast<int64_t>(std::max(0.0, secs));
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
    std::string endpoint = "http://127.0.0.1:8080";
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

    std::ostringstream o;
    o << std::fixed;
    o << bold << cyan << "WARPGRID ULTRALIGHT DASHBOARD" << reset
      << dim << "  [" << opt.endpoint << " | " << opt.interval_ms << "ms]" << reset << "\n"
      << dim << rule << reset << "\n";

    if (!s.ok) {
        o << bold << red << "OFFLINE / ERROR: " << reset << s.error << "\n";
        if (opt.interactive_footer) {
            o << dim << rule << "\n"
              << "Keys: [q] quit  [r] refresh  [+/-] interval" << reset << "\n";
        }
        return o.str();
    }

    o << bold << "Model:   " << reset << (s.model.empty() ? "unknown" : s.model)
      << "  " << dim << "(" << (s.backend.empty() ? "?" : s.backend)
      << " | " << (s.version.empty() ? "dev" : s.version)
      << " | up " << format_uptime(s.uptime_s) << ")" << reset << "\n";

    if (s.profile_available) {
        o << bold << "Device:  " << reset << (s.gpu_name.empty() ? "CPU/Generic" : s.gpu_name);
        if (s.vram_total_mib > 0.0) {
            o << " (" << std::setprecision(1) << (s.vram_total_mib / 1024.0) << " GiB VRAM)";
        }
        if (!s.weight_format.empty()) o << "  W=" << s.weight_format;
        if (!s.kv_format.empty()) o << "  KV=" << s.kv_format;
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
          << " mode=" << (sl.parse_mode.empty() ? "text" : sl.parse_mode) << "\n";
        if (++active_shown >= 4) break;
    }

    // Recent requests (normalized newest-first in parse_status_json; show most recent 4)
    if (!s.recent_requests.empty()) {
        o << dim << rule << reset << "\n" << bold << "Recent Requests:" << reset << "\n";
        const size_t show_n = std::min<size_t>(4, s.recent_requests.size());
        for (size_t k = 0; k < show_n; ++k) {
            const auto& r = s.recent_requests[k];
            o << "  " << (r.req_id.empty() ? "-" : r.req_id)
              << "  p=" << r.prompt_tokens << "(c=" << r.cached_tokens << ")"
              << "  g=" << r.completion_tokens
              << "  ttft=" << std::setprecision(1) << r.ttft_ms << "ms"
              << "  pf=" << std::setprecision(1) << r.prefill_tps << "t/s"
              << "  dec=" << std::setprecision(1) << r.decode_tps << "t/s"
              << "  [" << (r.finish_reason.empty() ? "ok" : r.finish_reason) << "]\n";
        }
    }

    if (opt.interactive_footer) {
        o << dim << rule << "\n"
          << "Keys: [q] quit  [r] refresh  [+/-] interval   (Browser /dashboard unchanged)" << reset << "\n";
    }
    return o.str();
}

} // namespace warpgrid::dash
