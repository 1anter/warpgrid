#pragma once
#include "win32_compat.hpp"
#include "auth.hpp"
#include "json.hpp"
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
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace ink {

struct HaProxyBackend {
    std::string host;
    int port = 0;

    std::string label() const {
        return host + ":" + std::to_string(port);
    }
};

struct HaProxyConfig {
    std::string bind_host = "127.0.0.1";
    int port = 8888;
    std::string api_key;
    std::vector<HaProxyBackend> backends;
    int failover_timeout_ms = 15000;
    int health_interval_ms = 1000;
    int probe_timeout_ms = 1500;
    int upstream_io_timeout_ms = 60000;
    int max_connections = 256;
    size_t max_header_bytes = 64 * 1024;
    size_t max_body_bytes = 16 * 1024 * 1024;
    size_t max_splice_buffer_bytes = 4 * 1024 * 1024;
    int max_splices_per_stream = 4;
};

struct HaProxyStatusSnapshot {
    int active_leader_idx = -1;
    std::string active_leader;
    uint64_t failover_count = 0;
    uint64_t spliced_streams = 0;
    uint64_t active_streams = 0;
    std::vector<bool> healthy;
};

namespace ha_proxy_detail {

inline std::string trim_ascii(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline void close_socket_fd(socket_t fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    win32::close_socket(fd);
#else
    ::close(fd);
#endif
}

inline void shutdown_socket_fd(socket_t fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::shutdown(fd, SD_BOTH);
#else
    ::shutdown(fd, SHUT_RDWR);
#endif
}

inline void set_socket_timeouts(socket_t fd, int read_ms, int write_ms) {
#ifdef _WIN32
    DWORD rto = static_cast<DWORD>(std::max(0, read_ms));
    DWORD wto = static_cast<DWORD>(std::max(0, write_ms));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rto), sizeof(rto));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&wto), sizeof(wto));
#else
    timeval rtv{};
    rtv.tv_sec = std::max(0, read_ms) / 1000;
    rtv.tv_usec = (std::max(0, read_ms) % 1000) * 1000;
    timeval wtv{};
    wtv.tv_sec = std::max(0, write_ms) / 1000;
    wtv.tv_usec = (std::max(0, write_ms) % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wtv, sizeof(wtv));
#endif
}

inline void configure_tcp_socket(socket_t fd) {
    int yes = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof(yes));
#if defined(SO_NOSIGPIPE)
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
}

inline bool send_all(socket_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#if defined(MSG_NOSIGNAL)
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        ssize_t n = ::send(fd, data + sent, len - sent, flags);
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool send_all(socket_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

inline socket_t connect_with_timeout(const std::string& host, int port, int timeout_ms) {
#ifdef _WIN32
    win32::ensure_winsock();
#endif
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_str = std::to_string(port);
    addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return kInvalidSocket;
    }

    socket_t connected_fd = kInvalidSocket;
    for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
        socket_t fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd == kInvalidSocket) continue;
        configure_tcp_socket(fd);

#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
        int rc = ::connect(fd, p->ai_addr, static_cast<int>(p->ai_addrlen));
        bool ok = (rc == 0);
        if (!ok && WSAGetLastError() == WSAEWOULDBLOCK) {
            fd_set wfds;
            FD_ZERO(&wfds);
            FD_SET(fd, &wfds);
            timeval tv{};
            tv.tv_sec = std::max(1, timeout_ms) / 1000;
            tv.tv_usec = (std::max(1, timeout_ms) % 1000) * 1000;
            if (::select(0, nullptr, &wfds, nullptr, &tv) > 0) {
                int so_err = 0;
                int len = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len) == 0 && so_err == 0) {
                    ok = true;
                }
            }
        }
        nb = 0;
        ::ioctlsocket(fd, FIONBIO, &nb);
#else
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
        bool ok = (rc == 0);
        if (!ok && errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, std::max(1, timeout_ms));
            if (pr > 0 && (pfd.revents & (POLLOUT | POLLERR | POLLHUP))) {
                int so_err = 0;
                socklen_t len = sizeof(so_err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                    ok = true;
                }
            }
        }
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
#endif
        if (ok) {
            connected_fd = fd;
            break;
        }
        close_socket_fd(fd);
    }

    ::freeaddrinfo(res);
    return connected_fd;
}

struct ParsedHttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    int error_status = 0;
    std::string error_msg;

    std::string get_header(std::string_view name) const {
        for (const auto& kv : headers) {
            if (iequals_ascii(kv.first, name)) return kv.second;
        }
        return {};
    }
};

struct ParsedHttpResponseHead {
    int status_code = 0;
    std::string status_line;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string initial_body;
    bool chunked = false;
    bool has_content_length = false;
    size_t content_length = 0;

    std::string get_header(std::string_view name) const {
        for (const auto& kv : headers) {
            if (iequals_ascii(kv.first, name)) return kv.second;
        }
        return {};
    }
};

inline bool read_chunked_body_from_socket(
    socket_t fd,
    std::string& buf,
    std::string& out_body,
    size_t max_body_bytes) {
    auto ensure_bytes = [&](size_t needed) -> bool {
        char tmp[4096];
        while (buf.size() < needed) {
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            if (n == 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
            if (buf.size() > max_body_bytes + 65536) return false;
        }
        return true;
    };

    auto ensure_crlf = [&]() -> size_t {
        char tmp[4096];
        while (true) {
            size_t pos = buf.find("\r\n");
            if (pos != std::string::npos) return pos;
            if (buf.size() > 8192) return std::string::npos;
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return std::string::npos;
            }
            if (n == 0) return std::string::npos;
            buf.append(tmp, static_cast<size_t>(n));
        }
    };

    while (true) {
        size_t crlf = ensure_crlf();
        if (crlf == std::string::npos) return false;
        std::string size_line = buf.substr(0, crlf);
        buf.erase(0, crlf + 2);
        size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_line = trim_ascii(size_line);
        if (size_line.empty()) return false;
        char* ep = nullptr;
        unsigned long long chunk_len = std::strtoull(size_line.c_str(), &ep, 16);
        if (ep == size_line.c_str()) return false;
        if (chunk_len == 0) {
            while (true) {
                size_t tr = ensure_crlf();
                if (tr == std::string::npos) return true;
                buf.erase(0, tr + 2);
                if (tr == 0) return true;
            }
        }
        if (chunk_len > max_body_bytes || out_body.size() + static_cast<size_t>(chunk_len) > max_body_bytes) {
            return false;
        }
        if (!ensure_bytes(static_cast<size_t>(chunk_len) + 2)) return false;
        out_body.append(buf.data(), static_cast<size_t>(chunk_len));
        buf.erase(0, static_cast<size_t>(chunk_len) + 2);
    }
}

inline bool read_http_request(
    socket_t fd,
    size_t max_header_bytes,
    size_t max_body_bytes,
    ParsedHttpRequest& out) {
    out = ParsedHttpRequest{};
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > max_header_bytes) {
            out.error_status = 431;
            out.error_msg = "Request header fields too large";
            return false;
        }
        if (hdr_end != std::string::npos && hdr_end > max_header_bytes) {
            out.error_status = 431;
            out.error_msg = "Request header fields too large";
            return false;
        }
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos || line_end > hdr_end) {
        out.error_status = 400;
        out.error_msg = "Malformed request line";
        return false;
    }
    const std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        out.error_status = 400;
        out.error_msg = "Malformed request line";
        return false;
    }
    out.method = req_line.substr(0, sp1);
    out.target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = out.target.find('?');
    out.path = (qpos == std::string::npos) ? out.target : out.target.substr(0, qpos);

    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos || nl > hdr_end) nl = hdr_end;
        std::string line = raw.substr(pos, nl - pos);
        pos = nl + 2;
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = trim_ascii(std::string_view(line).substr(0, colon));
            std::string v = trim_ascii(std::string_view(line).substr(colon + 1));
            if (!k.empty()) out.headers.emplace_back(std::move(k), std::move(v));
        }
    }

    std::string remainder = raw.substr(hdr_end + 4);
    const std::string te = to_lower_ascii(out.get_header("Transfer-Encoding"));
    if (te.find("chunked") != std::string::npos) {
        if (!read_chunked_body_from_socket(fd, remainder, out.body, max_body_bytes)) {
            out.error_status = 413;
            out.error_msg = "Invalid or oversized chunked request body";
            return false;
        }
        return true;
    }

    const std::string cl_str = out.get_header("Content-Length");
    if (!cl_str.empty()) {
        char* ep = nullptr;
        unsigned long long cl = std::strtoull(cl_str.c_str(), &ep, 10);
        if (ep == cl_str.c_str() || *ep != '\0') {
            out.error_status = 400;
            out.error_msg = "Invalid Content-Length";
            return false;
        }
        if (cl > max_body_bytes) {
            out.error_status = 413;
            out.error_msg = "Request body too large";
            return false;
        }
        const size_t target_len = static_cast<size_t>(cl);
        out.body = std::move(remainder);
        if (out.body.size() > target_len) out.body.resize(target_len);
        while (out.body.size() < target_len) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), target_len - out.body.size()), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            if (n == 0) return false;
            out.body.append(buf, static_cast<size_t>(n));
        }
    }
    return true;
}

inline bool read_http_response_head(
    socket_t fd,
    size_t max_header_bytes,
    ParsedHttpResponseHead& out) {
    out = ParsedHttpResponseHead{};
    std::string raw;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > max_header_bytes) return false;
        if (hdr_end != std::string::npos && hdr_end > max_header_bytes) return false;
    }

    size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos || line_end > hdr_end) return false;
    out.status_line = raw.substr(0, line_end);
    size_t sp1 = out.status_line.find(' ');
    if (sp1 == std::string::npos) return false;
    out.status_code = std::atoi(out.status_line.c_str() + sp1 + 1);
    if (out.status_code < 100 || out.status_code > 599) return false;

    size_t pos = line_end + 2;
    while (pos < hdr_end) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos || nl > hdr_end) nl = hdr_end;
        std::string line = raw.substr(pos, nl - pos);
        pos = nl + 2;
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = trim_ascii(std::string_view(line).substr(0, colon));
            std::string v = trim_ascii(std::string_view(line).substr(colon + 1));
            if (!k.empty()) out.headers.emplace_back(std::move(k), std::move(v));
        }
    }

    const std::string te = to_lower_ascii(out.get_header("Transfer-Encoding"));
    if (te.find("chunked") != std::string::npos) {
        out.chunked = true;
    }
    const std::string cl_str = out.get_header("Content-Length");
    if (!cl_str.empty()) {
        char* ep = nullptr;
        unsigned long long cl = std::strtoull(cl_str.c_str(), &ep, 10);
        if (ep != cl_str.c_str() && *ep == '\0') {
            out.has_content_length = true;
            out.content_length = static_cast<size_t>(cl);
        }
    }
    out.initial_body = raw.substr(hdr_end + 4);
    return true;
}

inline bool read_http_response_body(
    socket_t fd,
    ParsedHttpResponseHead& head,
    size_t max_body_bytes,
    std::string& out_body) {
    out_body.clear();
    if (head.chunked) {
        std::string buf = std::move(head.initial_body);
        return read_chunked_body_from_socket(fd, buf, out_body, max_body_bytes);
    }
    if (head.has_content_length) {
        if (head.content_length > max_body_bytes) return false;
        out_body = std::move(head.initial_body);
        if (out_body.size() > head.content_length) out_body.resize(head.content_length);
        char buf[4096];
        while (out_body.size() < head.content_length) {
            ssize_t n = ::recv(fd, buf, std::min(sizeof(buf), head.content_length - out_body.size()), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            if (n == 0) return false;
            out_body.append(buf, static_cast<size_t>(n));
        }
        return true;
    }
    out_body = std::move(head.initial_body);
    if (out_body.size() > max_body_bytes) return false;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (n == 0) break;
        if (out_body.size() + static_cast<size_t>(n) > max_body_bytes) return false;
        out_body.append(buf, static_cast<size_t>(n));
    }
    return true;
}

inline std::string build_upstream_http_request(
    const std::string& method,
    const std::string& target,
    const HaProxyBackend& backend,
    const std::vector<std::pair<std::string, std::string>>& orig_headers,
    const std::string& body) {
    std::string req;
    req.reserve(256 + body.size());
    req += method + " " + target + " HTTP/1.1\r\n";
    req += "Host: " + backend.label() + "\r\n";
    req += "Connection: close\r\n";
    bool has_content_type = false;
    for (const auto& kv : orig_headers) {
        if (iequals_ascii(kv.first, "Authorization") ||
            iequals_ascii(kv.first, "x-api-key") ||
            iequals_ascii(kv.first, "Accept") ||
            iequals_ascii(kv.first, "User-Agent")) {
            req += kv.first + ": " + kv.second + "\r\n";
        } else if (iequals_ascii(kv.first, "Content-Type")) {
            has_content_type = true;
            req += "Content-Type: " + kv.second + "\r\n";
        }
    }
    if (!body.empty() && !has_content_type) {
        req += "Content-Type: application/json\r\n";
    }
    if (!body.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n";
    req += body;
    return req;
}

inline void send_json_response(socket_t fd, int status, const char* reason, const std::string& body) {
    std::string resp =
        "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + body;
    send_all(fd, resp);
}

inline void send_openai_error(socket_t fd, int status, const char* reason, const std::string& msg) {
    std::string body =
        std::string("{\"error\":{\"message\":") + json::escape_str(msg) +
        ",\"type\":\"server_error\",\"code\":\"proxy_error\"}}";
    send_json_response(fd, status, reason, body);
}

inline void send_sse_error(socket_t fd, const std::string& code, const std::string& msg) {
    std::string ev =
        std::string("data: {\"error\":{\"message\":") + json::escape_str(msg) +
        ",\"type\":\"server_error\",\"code\":" + json::escape_str(code) + "}}\n\n";
    send_all(fd, ev);
}

inline bool is_transient_upstream_status(int code) {
    return code == 502 || code == 503 || code == 504;
}

inline bool check_proxy_auth(const ParsedHttpRequest& req, const std::string& api_key) {
    if (api_key.empty()) return true;
    const std::string auth = req.get_header("Authorization");
    if (auth.size() > 7 && iequals_ascii(std::string_view(auth).substr(0, 7), "Bearer ")) {
        std::string token = trim_ascii(std::string_view(auth).substr(7));
        if (constant_time_eq(token, api_key)) return true;
    }
    const std::string xkey = req.get_header("x-api-key");
    if (!xkey.empty() && constant_time_eq(xkey, api_key)) return true;
    return false;
}

struct SseSpliceState {
    std::string accumulated_content;
    std::string accumulated_reasoning;
    int emitted_chunks = 0;
    bool saw_done = false;
    bool saw_finish_reason = false;
    bool saw_tool_calls = false;
    bool buffer_capped = false;
};

inline void inspect_sse_data_payload(
    std::string_view payload,
    size_t max_splice_buffer_bytes,
    SseSpliceState& st) {
    std::string trimmed = trim_ascii(payload);
    if (trimmed.empty()) return;
    if (trimmed == "[DONE]") {
        st.saw_done = true;
        return;
    }
    try {
        json::Value j = json::parse(trimmed);
        if (!j.is_object() || !j.contains("choices") || !j["choices"].is_array() || j["choices"].arr.empty()) {
            return;
        }
        const json::Value& c0 = j["choices"].arr[0];
        if (!c0.is_object()) return;
        bool chunk_emitted = false;
        if (c0.contains("delta") && c0["delta"].is_object()) {
            const json::Value& delta = c0["delta"];
            if (delta.contains("tool_calls") && delta["tool_calls"].is_array() && !delta["tool_calls"].arr.empty()) {
                st.saw_tool_calls = true;
            }
            if (delta.contains("content") && delta["content"].is_string() && !delta["content"].str.empty()) {
                chunk_emitted = true;
                const std::string& part = delta["content"].str;
                if (st.accumulated_content.size() + st.accumulated_reasoning.size() + part.size() <= max_splice_buffer_bytes) {
                    st.accumulated_content += part;
                } else {
                    st.buffer_capped = true;
                }
            }
            for (const char* rkey : {"reasoning_content", "reasoning"}) {
                if (delta.contains(rkey) && delta[rkey].is_string() && !delta[rkey].str.empty()) {
                    chunk_emitted = true;
                    const std::string& part = delta[rkey].str;
                    if (st.accumulated_content.size() + st.accumulated_reasoning.size() + part.size() <= max_splice_buffer_bytes) {
                        st.accumulated_reasoning += part;
                    } else {
                        st.buffer_capped = true;
                    }
                    break;
                }
            }
        }
        if (chunk_emitted) {
            st.emitted_chunks += 1;
        }
        if (c0.contains("finish_reason") && c0["finish_reason"].is_string() && !c0["finish_reason"].str.empty()) {
            st.saw_finish_reason = true;
        }
    } catch (...) {
    }
}

class UpstreamStreamReader {
public:
    UpstreamStreamReader(socket_t fd, bool chunked, std::string initial_buf)
        : fd_(fd), chunked_(chunked), raw_buf_(std::move(initial_buf)) {}

    bool read_more(std::string& out_data) {
        if (!chunked_) {
            if (!raw_buf_.empty()) {
                out_data.append(raw_buf_);
                raw_buf_.clear();
                return true;
            }
            char tmp[4096];
            while (true) {
                ssize_t n = ::recv(fd_, tmp, sizeof(tmp), 0);
                if (n < 0) {
#ifndef _WIN32
                    if (errno == EINTR) continue;
#endif
                    return false;
                }
                if (n == 0) return false;
                out_data.append(tmp, static_cast<size_t>(n));
                return true;
            }
        }

        if (chunk_eof_) return false;
        while (true) {
            if (chunk_remaining_ > 0) {
                if (raw_buf_.empty() && !fill_raw()) return false;
                size_t take = std::min(chunk_remaining_, raw_buf_.size());
                out_data.append(raw_buf_.data(), take);
                raw_buf_.erase(0, take);
                chunk_remaining_ -= take;
                if (chunk_remaining_ == 0) need_chunk_crlf_ = true;
                return true;
            }
            if (need_chunk_crlf_) {
                while (raw_buf_.size() < 2) {
                    if (!fill_raw()) return false;
                }
                if (raw_buf_[0] == '\r' && raw_buf_[1] == '\n') {
                    raw_buf_.erase(0, 2);
                }
                need_chunk_crlf_ = false;
            }
            size_t crlf = raw_buf_.find("\r\n");
            while (crlf == std::string::npos) {
                if (raw_buf_.size() > 8192 || !fill_raw()) return false;
                crlf = raw_buf_.find("\r\n");
            }
            std::string size_line = raw_buf_.substr(0, crlf);
            raw_buf_.erase(0, crlf + 2);
            size_t semi = size_line.find(';');
            if (semi != std::string::npos) size_line.resize(semi);
            size_line = trim_ascii(size_line);
            if (size_line.empty()) return false;
            char* ep = nullptr;
            unsigned long long sz = std::strtoull(size_line.c_str(), &ep, 16);
            if (ep == size_line.c_str()) return false;
            if (sz == 0) {
                chunk_eof_ = true;
                return false;
            }
            chunk_remaining_ = static_cast<size_t>(sz);
        }
    }

private:
    bool fill_raw() {
        char tmp[4096];
        while (true) {
            ssize_t n = ::recv(fd_, tmp, sizeof(tmp), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            if (n == 0) return false;
            raw_buf_.append(tmp, static_cast<size_t>(n));
            return true;
        }
    }

    socket_t fd_;
    bool chunked_ = false;
    bool chunk_eof_ = false;
    bool need_chunk_crlf_ = false;
    size_t chunk_remaining_ = 0;
    std::string raw_buf_;
};

}

inline bool parse_ha_proxy_backend(const std::string& spec, HaProxyBackend& out) {
    std::string s = ha_proxy_detail::trim_ascii(spec);
    if (s.empty()) return false;
    std::string host;
    std::string port_str;
    if (s.front() == '[') {
        size_t close = s.find(']');
        if (close == std::string::npos || close + 2 > s.size() || s[close + 1] != ':') return false;
        host = s.substr(1, close - 1);
        port_str = s.substr(close + 2);
    } else {
        size_t colon = s.rfind(':');
        if (colon == std::string::npos) return false;
        host = s.substr(0, colon);
        port_str = s.substr(colon + 1);
    }
    host = ha_proxy_detail::trim_ascii(host);
    port_str = ha_proxy_detail::trim_ascii(port_str);
    if (host.empty() || port_str.empty()) return false;
    for (unsigned char c : port_str) {
        if (!std::isdigit(c)) return false;
    }
    long p = std::strtol(port_str.c_str(), nullptr, 10);
    if (p < 1 || p > 65535) return false;
    out.host = std::move(host);
    out.port = static_cast<int>(p);
    return true;
}

inline bool parse_ha_proxy_backends(
    const std::string& csv,
    std::vector<HaProxyBackend>& out,
    std::string& err) {
    out.clear();
    err.clear();
    size_t pos = 0;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string token = (comma == std::string::npos)
            ? csv.substr(pos)
            : csv.substr(pos, comma - pos);
        token = ha_proxy_detail::trim_ascii(token);
        if (!token.empty()) {
            HaProxyBackend b;
            if (!parse_ha_proxy_backend(token, b)) {
                err = "invalid backend '" + token + "' (expected <host:port>)";
                out.clear();
                return false;
            }
            out.push_back(std::move(b));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = "at least one <host:port> backend is required";
        return false;
    }
    return true;
}

inline std::string build_continuation_request(
    const std::string& orig_body_json,
    const std::string& accumulated_content,
    const std::string& accumulated_reasoning,
    int emitted_chunks = 0,
    bool* ok = nullptr) {
    if (ok) *ok = false;
    try {
        json::Value req = json::parse(orig_body_json);
        if (!req.is_object() || !req.contains("messages") || !req["messages"].is_array()) {
            return {};
        }

        json::Value stream_v;
        stream_v.type = json::Value::Bool;
        stream_v.b = true;
        req["stream"] = stream_v;

        if (!accumulated_content.empty() || !accumulated_reasoning.empty()) {
            json::Value asst;
            asst.type = json::Value::Object;
            json::Value role_v;
            role_v.type = json::Value::String;
            role_v.str = "assistant";
            json::Value content_v;
            content_v.type = json::Value::String;
            content_v.str = accumulated_content;
            asst["role"] = std::move(role_v);
            asst["content"] = std::move(content_v);
            if (!accumulated_reasoning.empty()) {
                json::Value reason_v;
                reason_v.type = json::Value::String;
                reason_v.str = accumulated_reasoning;
                asst["reasoning_content"] = std::move(reason_v);
            }
            req["messages"].arr.push_back(std::move(asst));
        }

        if (emitted_chunks > 0) {
            for (const char* key : {"max_tokens", "max_completion_tokens"}) {
                if (req.contains(key) && req[key].is_number()) {
                    int orig_max = req[key].as_int(1);
                    int rem = std::max(1, orig_max - emitted_chunks);
                    req[key].num = static_cast<double>(rem);
                }
            }
        }

        if (ok) *ok = true;
        return json::dump(req);
    } catch (...) {
        return {};
    }
}

class HaProxyServer {
public:
    explicit HaProxyServer(HaProxyConfig cfg) : cfg_(std::move(cfg)) {
        cfg_.failover_timeout_ms = std::clamp(cfg_.failover_timeout_ms, 500, 120000);
        cfg_.health_interval_ms = std::clamp(cfg_.health_interval_ms, 100, 30000);
        cfg_.probe_timeout_ms = std::clamp(cfg_.probe_timeout_ms, 100, 15000);
        cfg_.max_connections = std::clamp(cfg_.max_connections, 1, 4096);
        healthy_.assign(cfg_.backends.size(), false);
    }

    ~HaProxyServer() {
        stop();
    }

    HaProxyServer(const HaProxyServer&) = delete;
    HaProxyServer& operator=(const HaProxyServer&) = delete;

    bool start() {
        if (started_.exchange(true)) return false;
        if (cfg_.backends.empty()) {
            started_.store(false);
            return false;
        }
#ifdef _WIN32
        win32::ensure_winsock();
#endif
        socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd == kInvalidSocket) {
            started_.store(false);
            return false;
        }
        int yes = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        const char* bind_str = cfg_.bind_host.empty()
            ? "0.0.0.0"
            : (cfg_.bind_host == "localhost" ? "127.0.0.1" : cfg_.bind_host.c_str());
        if (::inet_pton(AF_INET, bind_str, &addr.sin_addr) != 1) {
            ha_proxy_detail::close_socket_fd(lfd);
            started_.store(false);
            return false;
        }
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(lfd, 128) != 0) {
            ha_proxy_detail::close_socket_fd(lfd);
            started_.store(false);
            return false;
        }

        socklen_t alen = sizeof(addr);
        if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            bound_port_.store(ntohs(addr.sin_port), std::memory_order_release);
        } else {
            bound_port_.store(cfg_.port, std::memory_order_release);
        }

        {
            std::lock_guard<std::mutex> lk(listen_mu_);
            listen_fd_ = lfd;
        }

        stop_requested_.store(false, std::memory_order_release);
        probe_all_backends();

        health_thread_ = std::thread([this]() { health_loop(); });
        accept_thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void run() {
        if (!started_.load(std::memory_order_acquire)) {
            if (!start()) return;
        }
        std::unique_lock<std::mutex> lk(stop_mu_);
        stop_cv_.wait(lk, [this]() { return stop_requested_.load(std::memory_order_acquire); });
        lk.unlock();
        stop();
    }

    void request_stop() {
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stop_mu_);
            stop_cv_.notify_all();
        }
        close_listen_socket();
    }

    void stop() {
        request_stop();
        if (accept_thread_.joinable()) accept_thread_.join();
        if (health_thread_.joinable()) health_thread_.join();
        shutdown_active_clients();
        join_client_threads();
        started_.store(false, std::memory_order_release);
    }

    int bound_port() const {
        return bound_port_.load(std::memory_order_acquire);
    }

    HaProxyStatusSnapshot status_snapshot() const {
        HaProxyStatusSnapshot snap;
        std::lock_guard<std::mutex> lk(state_mu_);
        snap.active_leader_idx = active_leader_idx_;
        if (active_leader_idx_ >= 0 && static_cast<size_t>(active_leader_idx_) < cfg_.backends.size()) {
            snap.active_leader = cfg_.backends[static_cast<size_t>(active_leader_idx_)].label();
        }
        snap.failover_count = failover_count_.load(std::memory_order_relaxed);
        snap.spliced_streams = spliced_streams_.load(std::memory_order_relaxed);
        snap.active_streams = active_streams_.load(std::memory_order_relaxed);
        snap.healthy = healthy_;
        return snap;
    }

private:
    struct ClientState {
        std::atomic<bool> done{false};
        socket_t fd = kInvalidSocket;
    };

    struct ClientEntry {
        std::thread thread;
        std::shared_ptr<ClientState> state;
    };

    struct ActiveStreamGuard {
        std::atomic<uint64_t>& counter;
        explicit ActiveStreamGuard(std::atomic<uint64_t>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_relaxed);
        }
        ~ActiveStreamGuard() {
            counter.fetch_sub(1, std::memory_order_relaxed);
        }
    };

    void close_listen_socket() {
        socket_t fd = kInvalidSocket;
        {
            std::lock_guard<std::mutex> lk(listen_mu_);
            fd = listen_fd_;
            listen_fd_ = kInvalidSocket;
        }
        if (fd != kInvalidSocket) {
            ha_proxy_detail::shutdown_socket_fd(fd);
            ha_proxy_detail::close_socket_fd(fd);
        }
    }

    void shutdown_active_clients() {
        std::lock_guard<std::mutex> lk(conn_mu_);
        for (auto& e : client_threads_) {
            if (e.state && e.state->fd != kInvalidSocket) {
                ha_proxy_detail::shutdown_socket_fd(e.state->fd);
            }
        }
    }

    void reap_finished_clients_locked() {
        for (auto it = client_threads_.begin(); it != client_threads_.end(); ) {
            if (it->state && it->state->done.load(std::memory_order_acquire)) {
                if (it->thread.joinable()) it->thread.join();
                it = client_threads_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void join_client_threads() {
        std::vector<ClientEntry> to_join;
        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            to_join.swap(client_threads_);
        }
        for (auto& e : to_join) {
            if (e.thread.joinable()) e.thread.join();
        }
    }

    bool probe_backend_health(size_t idx) const {
        if (idx >= cfg_.backends.size()) return false;
        const auto& b = cfg_.backends[idx];
        socket_t fd = ha_proxy_detail::connect_with_timeout(b.host, b.port, cfg_.probe_timeout_ms);
        if (fd == kInvalidSocket) return false;
        ha_proxy_detail::set_socket_timeouts(fd, cfg_.probe_timeout_ms, cfg_.probe_timeout_ms);
        const std::string req =
            "GET /health HTTP/1.1\r\nHost: " + b.label() + "\r\nConnection: close\r\n\r\n";
        bool ok = false;
        if (ha_proxy_detail::send_all(fd, req)) {
            ha_proxy_detail::ParsedHttpResponseHead head;
            if (ha_proxy_detail::read_http_response_head(fd, 8192, head) && head.status_code == 200) {
                ok = true;
            }
        }
        ha_proxy_detail::close_socket_fd(fd);
        return ok;
    }

    void probe_all_backends() {
        const size_t n = cfg_.backends.size();
        std::vector<bool> results(n, false);
        for (size_t i = 0; i < n; ++i) {
            if (stop_requested_.load(std::memory_order_acquire)) return;
            results[i] = probe_backend_health(i);
        }
        std::lock_guard<std::mutex> lk(state_mu_);
        healthy_ = results;
        const int prev = active_leader_idx_;
        if (active_leader_idx_ >= 0 &&
            static_cast<size_t>(active_leader_idx_) < n &&
            healthy_[static_cast<size_t>(active_leader_idx_)]) {
            return;
        }
        int next_leader = -1;
        for (size_t i = 0; i < n; ++i) {
            if (healthy_[i]) {
                next_leader = static_cast<int>(i);
                break;
            }
        }
        active_leader_idx_ = next_leader;
        if (prev >= 0 && next_leader >= 0 && next_leader != prev) {
            failover_count_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void health_loop() {
        while (!stop_requested_.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(stop_mu_);
                stop_cv_.wait_for(
                    lk,
                    std::chrono::milliseconds(cfg_.health_interval_ms),
                    [this]() { return stop_requested_.load(std::memory_order_acquire); });
            }
            if (stop_requested_.load(std::memory_order_acquire)) break;
            probe_all_backends();
        }
    }

    void mark_backend_unhealthy(int idx) {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (idx >= 0 && static_cast<size_t>(idx) < healthy_.size()) {
            healthy_[static_cast<size_t>(idx)] = false;
            if (active_leader_idx_ == idx) {
                active_leader_idx_ = -1;
                for (size_t i = 0; i < healthy_.size(); ++i) {
                    if (healthy_[i]) {
                        active_leader_idx_ = static_cast<int>(i);
                        break;
                    }
                }
            }
        }
    }

    void set_active_leader(int idx, bool count_failover) {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (idx >= 0 && static_cast<size_t>(idx) < healthy_.size()) {
            healthy_[static_cast<size_t>(idx)] = true;
            if (count_failover && active_leader_idx_ != idx) {
                failover_count_.fetch_add(1, std::memory_order_relaxed);
            }
            active_leader_idx_ = idx;
        }
    }

    std::vector<int> ordered_candidate_backends() const {
        std::vector<int> order;
        std::lock_guard<std::mutex> lk(state_mu_);
        const int n = static_cast<int>(cfg_.backends.size());
        if (active_leader_idx_ >= 0 && active_leader_idx_ < n && healthy_[static_cast<size_t>(active_leader_idx_)]) {
            order.push_back(active_leader_idx_);
        }
        for (int i = 0; i < n; ++i) {
            if (i != active_leader_idx_ && healthy_[static_cast<size_t>(i)]) {
                order.push_back(i);
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!healthy_[static_cast<size_t>(i)]) {
                order.push_back(i);
            }
        }
        return order;
    }

    int wait_for_healthy_backend(int failed_idx, int timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        const int n = static_cast<int>(cfg_.backends.size());
        while (!stop_requested_.load(std::memory_order_acquire)) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < n; ++i) {
                    if (stop_requested_.load(std::memory_order_acquire)) return -1;
                    if (pass == 0 && i == failed_idx) continue;
                    if (pass == 1 && i != failed_idx) continue;
                    if (probe_backend_health(static_cast<size_t>(i))) {
                        set_active_leader(i, true);
                        return i;
                    }
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) break;
            std::unique_lock<std::mutex> lk(stop_mu_);
            stop_cv_.wait_for(
                lk,
                std::chrono::milliseconds(25),
                [this]() { return stop_requested_.load(std::memory_order_acquire); });
        }
        return -1;
    }

    void accept_loop() {
        while (!stop_requested_.load(std::memory_order_acquire)) {
            socket_t lfd = kInvalidSocket;
            {
                std::lock_guard<std::mutex> lk(listen_mu_);
                lfd = listen_fd_;
            }
            if (lfd == kInvalidSocket) break;

            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            socket_t cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
            if (cfd == kInvalidSocket) {
                if (stop_requested_.load(std::memory_order_acquire)) break;
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            ha_proxy_detail::configure_tcp_socket(cfd);
            ha_proxy_detail::set_socket_timeouts(cfd, cfg_.upstream_io_timeout_ms, cfg_.upstream_io_timeout_ms);

            std::lock_guard<std::mutex> lk(conn_mu_);
            reap_finished_clients_locked();
            if (static_cast<int>(client_threads_.size()) >= cfg_.max_connections) {
                ha_proxy_detail::send_openai_error(cfd, 503, "Service Unavailable", "Proxy connection limit reached");
                ha_proxy_detail::close_socket_fd(cfd);
                continue;
            }
            auto st = std::make_shared<ClientState>();
            st->fd = cfd;
            std::thread th([this, cfd, st]() {
                handle_client(cfd);
                {
                    std::lock_guard<std::mutex> lk2(conn_mu_);
                    st->fd = kInvalidSocket;
                }
                ha_proxy_detail::close_socket_fd(cfd);
                st->done.store(true, std::memory_order_release);
            });
            client_threads_.push_back(ClientEntry{std::move(th), std::move(st)});
        }
    }

    void handle_health_endpoint(socket_t cfd) {
        auto snap = status_snapshot();
        size_t healthy_count = 0;
        for (bool h : snap.healthy) {
            if (h) ++healthy_count;
        }
        std::string body =
            std::string("{\"status\":") + (healthy_count > 0 ? "\"ok\"" : "\"unhealthy\"") +
            ",\"active_leader\":" + json::escape_str(snap.active_leader) +
            ",\"healthy_backends\":" + std::to_string(healthy_count) +
            ",\"total_backends\":" + std::to_string(cfg_.backends.size()) + "}";
        if (healthy_count > 0) {
            ha_proxy_detail::send_json_response(cfd, 200, "OK", body);
        } else {
            ha_proxy_detail::send_json_response(cfd, 503, "Service Unavailable", body);
        }
    }

    void handle_status_endpoint(socket_t cfd) {
        auto snap = status_snapshot();
        std::string body =
            std::string("{\"active_leader\":") + json::escape_str(snap.active_leader) +
            ",\"active_leader_idx\":" + std::to_string(snap.active_leader_idx) +
            ",\"failover_count\":" + std::to_string(snap.failover_count) +
            ",\"spliced_streams\":" + std::to_string(snap.spliced_streams) +
            ",\"active_streams\":" + std::to_string(snap.active_streams) +
            ",\"backends\":[";
        for (size_t i = 0; i < cfg_.backends.size(); ++i) {
            if (i > 0) body += ",";
            bool h = (i < snap.healthy.size()) ? snap.healthy[i] : false;
            body += "{\"index\":" + std::to_string(i) +
                    ",\"address\":" + json::escape_str(cfg_.backends[i].label()) +
                    ",\"healthy\":" + (h ? "true" : "false") + "}";
        }
        body += "]}";
        ha_proxy_detail::send_json_response(cfd, 200, "OK", body);
    }

    void handle_non_streaming(socket_t cfd, const ha_proxy_detail::ParsedHttpRequest& req) {
        std::vector<int> candidates = ordered_candidate_backends();
        int attempts = 0;
        const int max_attempts = std::min(static_cast<int>(candidates.size()), 2);
        int first_tried = -1;

        for (int idx : candidates) {
            if (attempts >= max_attempts) break;
            ++attempts;
            if (first_tried < 0) first_tried = idx;

            const auto& b = cfg_.backends[static_cast<size_t>(idx)];
            socket_t ufd = ha_proxy_detail::connect_with_timeout(b.host, b.port, cfg_.probe_timeout_ms);
            if (ufd == kInvalidSocket) {
                mark_backend_unhealthy(idx);
                continue;
            }
            ha_proxy_detail::set_socket_timeouts(ufd, cfg_.upstream_io_timeout_ms, cfg_.upstream_io_timeout_ms);

            const std::string wire_req = ha_proxy_detail::build_upstream_http_request(
                req.method, req.target, b, req.headers, req.body);
            if (!ha_proxy_detail::send_all(ufd, wire_req)) {
                ha_proxy_detail::close_socket_fd(ufd);
                mark_backend_unhealthy(idx);
                continue;
            }

            ha_proxy_detail::ParsedHttpResponseHead head;
            if (!ha_proxy_detail::read_http_response_head(ufd, cfg_.max_header_bytes, head)) {
                ha_proxy_detail::close_socket_fd(ufd);
                mark_backend_unhealthy(idx);
                continue;
            }

            if (ha_proxy_detail::is_transient_upstream_status(head.status_code) && attempts < max_attempts) {
                ha_proxy_detail::close_socket_fd(ufd);
                mark_backend_unhealthy(idx);
                continue;
            }

            std::string resp_body;
            bool body_ok = (req.method == "HEAD")
                ? true
                : ha_proxy_detail::read_http_response_body(ufd, head, cfg_.max_body_bytes, resp_body);
            ha_proxy_detail::close_socket_fd(ufd);
            if (!body_ok) {
                mark_backend_unhealthy(idx);
                continue;
            }

            if (!ha_proxy_detail::is_transient_upstream_status(head.status_code)) {
                set_active_leader(idx, idx != first_tried);
            } else {
                mark_backend_unhealthy(idx);
            }

            std::string out_resp = head.status_line + "\r\n";
            for (const auto& kv : head.headers) {
                if (ha_proxy_detail::iequals_ascii(kv.first, "Transfer-Encoding") ||
                    ha_proxy_detail::iequals_ascii(kv.first, "Content-Length") ||
                    ha_proxy_detail::iequals_ascii(kv.first, "Connection")) {
                    continue;
                }
                out_resp += kv.first + ": " + kv.second + "\r\n";
            }
            out_resp += "Content-Length: " + std::to_string(resp_body.size()) + "\r\n";
            out_resp += "Connection: close\r\n\r\n";
            out_resp += resp_body;
            ha_proxy_detail::send_all(cfd, out_resp);
            return;
        }

        ha_proxy_detail::send_openai_error(cfd, 503, "Service Unavailable", "No healthy upstream Head backend available");
    }

    void handle_streaming_chat(socket_t cfd, const ha_proxy_detail::ParsedHttpRequest& req) {
        ActiveStreamGuard stream_guard(active_streams_);
        ha_proxy_detail::SseSpliceState splice_state;
        bool client_headers_sent = false;
        int splices_done = 0;

        std::string current_body = req.body;
        std::vector<int> initial_candidates = ordered_candidate_backends();
        int backend_idx = -1;
        socket_t ufd = kInvalidSocket;
        ha_proxy_detail::ParsedHttpResponseHead head;

        auto open_upstream = [&](int idx, const std::string& body, ha_proxy_detail::ParsedHttpResponseHead& out_head) -> socket_t {
            const auto& b = cfg_.backends[static_cast<size_t>(idx)];
            socket_t fd = ha_proxy_detail::connect_with_timeout(b.host, b.port, cfg_.probe_timeout_ms);
            if (fd == kInvalidSocket) return kInvalidSocket;
            ha_proxy_detail::set_socket_timeouts(fd, cfg_.upstream_io_timeout_ms, cfg_.upstream_io_timeout_ms);
            const std::string wire = ha_proxy_detail::build_upstream_http_request(
                req.method, req.target, b, req.headers, body);
            if (!ha_proxy_detail::send_all(fd, wire)) {
                ha_proxy_detail::close_socket_fd(fd);
                return kInvalidSocket;
            }
            if (!ha_proxy_detail::read_http_response_head(fd, cfg_.max_header_bytes, out_head)) {
                ha_proxy_detail::close_socket_fd(fd);
                return kInvalidSocket;
            }
            return fd;
        };

        int first_tried = -1;
        for (int idx : initial_candidates) {
            if (first_tried < 0) first_tried = idx;
            ha_proxy_detail::ParsedHttpResponseHead try_head;
            socket_t try_fd = open_upstream(idx, current_body, try_head);
            if (try_fd != kInvalidSocket) {
                if (ha_proxy_detail::is_transient_upstream_status(try_head.status_code)) {
                    ha_proxy_detail::close_socket_fd(try_fd);
                    mark_backend_unhealthy(idx);
                    continue;
                }
                ufd = try_fd;
                head = std::move(try_head);
                backend_idx = idx;
                set_active_leader(idx, idx != first_tried);
                break;
            }
            mark_backend_unhealthy(idx);
        }

        if (ufd == kInvalidSocket) {
            int recovered = wait_for_healthy_backend(-1, cfg_.failover_timeout_ms);
            if (recovered >= 0) {
                ha_proxy_detail::ParsedHttpResponseHead try_head;
                socket_t try_fd = open_upstream(recovered, current_body, try_head);
                if (try_fd != kInvalidSocket) {
                    if (ha_proxy_detail::is_transient_upstream_status(try_head.status_code)) {
                        ha_proxy_detail::close_socket_fd(try_fd);
                        mark_backend_unhealthy(recovered);
                    } else {
                        ufd = try_fd;
                        head = std::move(try_head);
                        backend_idx = recovered;
                    }
                }
            }
        }

        if (ufd == kInvalidSocket) {
            ha_proxy_detail::send_openai_error(cfd, 503, "Service Unavailable", "No healthy upstream Head backend available");
            return;
        }

        if (head.status_code != 200) {
            std::string err_body;
            ha_proxy_detail::read_http_response_body(ufd, head, cfg_.max_body_bytes, err_body);
            ha_proxy_detail::close_socket_fd(ufd);
            std::string out_resp = head.status_line + "\r\n";
            for (const auto& kv : head.headers) {
                if (ha_proxy_detail::iequals_ascii(kv.first, "Transfer-Encoding") ||
                    ha_proxy_detail::iequals_ascii(kv.first, "Content-Length") ||
                    ha_proxy_detail::iequals_ascii(kv.first, "Connection")) {
                    continue;
                }
                out_resp += kv.first + ": " + kv.second + "\r\n";
            }
            out_resp += "Content-Length: " + std::to_string(err_body.size()) + "\r\n";
            out_resp += "Connection: close\r\n\r\n" + err_body;
            ha_proxy_detail::send_all(cfd, out_resp);
            return;
        }

        const std::string sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "X-Accel-Buffering: no\r\n\r\n";
        if (!ha_proxy_detail::send_all(cfd, sse_hdr)) {
            ha_proxy_detail::close_socket_fd(ufd);
            return;
        }
        client_headers_sent = true;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            ha_proxy_detail::UpstreamStreamReader reader(ufd, head.chunked, std::move(head.initial_body));
            std::string line_buf;
            bool client_alive = true;

            while (!stop_requested_.load(std::memory_order_acquire) && client_alive) {
                if (!reader.read_more(line_buf)) break;
                size_t nl = 0;
                while ((nl = line_buf.find('\n')) != std::string::npos) {
                    std::string line = line_buf.substr(0, nl);
                    line_buf.erase(0, nl + 1);
                    if (!line.empty() && line.back() == '\r') line.pop_back();

                    if (!line.empty() && line.front() == ':') {
                        std::string out_comment = line + "\n\n";
                        if (!ha_proxy_detail::send_all(cfd, out_comment)) {
                            client_alive = false;
                            break;
                        }
                    } else if (line.rfind("data:", 0) == 0) {
                        std::string_view payload = std::string_view(line).substr(5);
                        if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
                        ha_proxy_detail::inspect_sse_data_payload(payload, cfg_.max_splice_buffer_bytes, splice_state);
                        std::string out_event = "data: " + std::string(payload) + "\n\n";
                        if (!ha_proxy_detail::send_all(cfd, out_event)) {
                            client_alive = false;
                            break;
                        }
                        if (splice_state.saw_done) break;
                    }
                }
                if (splice_state.saw_done) break;
            }

            ha_proxy_detail::close_socket_fd(ufd);
            ufd = kInvalidSocket;

            if (!client_alive || splice_state.saw_done) {
                return;
            }
            if (splice_state.saw_finish_reason) {
                ha_proxy_detail::send_all(cfd, "data: [DONE]\n\n");
                return;
            }

            mark_backend_unhealthy(backend_idx);
            if (splice_state.saw_tool_calls) {
                if (client_headers_sent) {
                    ha_proxy_detail::send_sse_error(
                        cfd,
                        "stream_splice_unsupported",
                        "Upstream Head dropped after emitting tool_calls; cannot safely splice");
                }
                return;
            }
            if (splice_state.buffer_capped) {
                if (client_headers_sent) {
                    ha_proxy_detail::send_sse_error(
                        cfd,
                        "splice_buffer_exceeded",
                        "Stream replay buffer cap reached; cannot safely splice continuation");
                }
                return;
            }
            if (splices_done >= cfg_.max_splices_per_stream || stop_requested_.load(std::memory_order_acquire)) {
                if (client_headers_sent) {
                    ha_proxy_detail::send_sse_error(
                        cfd,
                        "failover_exhausted",
                        "Upstream Head dropped and maximum failover splice attempts were exhausted");
                }
                return;
            }

            int next_idx = wait_for_healthy_backend(backend_idx, cfg_.failover_timeout_ms);
            if (next_idx < 0) {
                if (client_headers_sent) {
                    ha_proxy_detail::send_sse_error(
                        cfd,
                        "failover_timeout",
                        "Timed out waiting for a healthy backup Head backend");
                }
                return;
            }

            std::string cont_body = req.body;
            if (!splice_state.accumulated_content.empty() || !splice_state.accumulated_reasoning.empty()) {
                bool cont_ok = false;
                std::string built = build_continuation_request(
                    req.body,
                    splice_state.accumulated_content,
                    splice_state.accumulated_reasoning,
                    splice_state.emitted_chunks,
                    &cont_ok);
                if (!cont_ok) return;
                cont_body = std::move(built);
            }

            ha_proxy_detail::ParsedHttpResponseHead next_head;
            socket_t next_fd = open_upstream(next_idx, cont_body, next_head);
            if (next_fd == kInvalidSocket || next_head.status_code != 200) {
                if (next_fd != kInvalidSocket) ha_proxy_detail::close_socket_fd(next_fd);
                mark_backend_unhealthy(next_idx);
                backend_idx = next_idx;
                ++splices_done;
                continue;
            }

            ufd = next_fd;
            head = std::move(next_head);
            backend_idx = next_idx;
            ++splices_done;
            spliced_streams_.fetch_add(1, std::memory_order_relaxed);
        }

        if (ufd != kInvalidSocket) {
            ha_proxy_detail::close_socket_fd(ufd);
        }
    }

    static bool is_streaming_chat_request(const ha_proxy_detail::ParsedHttpRequest& req) {
        if (req.method != "POST" || req.path != "/v1/chat/completions") return false;
        if (req.body.empty()) return false;
        try {
            json::Value j = json::parse(req.body);
            return j.is_object() && j.contains("stream") && j["stream"].is_bool() && j["stream"].b;
        } catch (...) {
            return false;
        }
    }

    void handle_client(socket_t cfd) {
        ha_proxy_detail::ParsedHttpRequest req;
        if (!ha_proxy_detail::read_http_request(cfd, cfg_.max_header_bytes, cfg_.max_body_bytes, req)) {
            if (req.error_status == 431) {
                ha_proxy_detail::send_openai_error(cfd, 431, "Request Header Fields Too Large", req.error_msg);
            } else if (req.error_status == 413) {
                ha_proxy_detail::send_openai_error(cfd, 413, "Payload Too Large", req.error_msg);
            } else if (req.error_status == 400) {
                ha_proxy_detail::send_openai_error(cfd, 400, "Bad Request", req.error_msg);
            }
            return;
        }

        if (req.method == "GET" && req.path == "/health") {
            handle_health_endpoint(cfd);
            return;
        }
        if (!ha_proxy_detail::check_proxy_auth(req, cfg_.api_key)) {
            ha_proxy_detail::send_openai_error(cfd, 401, "Unauthorized", "Invalid or missing API key");
            return;
        }
        if (req.method == "GET" && req.path == "/proxy/status") {
            handle_status_endpoint(cfd);
            return;
        }
        if (is_streaming_chat_request(req)) {
            handle_streaming_chat(cfd, req);
            return;
        }
        handle_non_streaming(cfd, req);
    }

    HaProxyConfig cfg_;
    std::atomic<bool> started_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<int> bound_port_{0};

    std::mutex stop_mu_;
    std::condition_variable stop_cv_;

    std::mutex listen_mu_;
    socket_t listen_fd_ = kInvalidSocket;

    mutable std::mutex state_mu_;
    std::vector<bool> healthy_;
    int active_leader_idx_ = -1;
    std::atomic<uint64_t> failover_count_{0};
    std::atomic<uint64_t> spliced_streams_{0};
    std::atomic<uint64_t> active_streams_{0};

    std::mutex conn_mu_;
    std::vector<ClientEntry> client_threads_;

    std::thread health_thread_;
    std::thread accept_thread_;
};

namespace ha_proxy_detail {

inline std::atomic<bool>& cli_signal_stop_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

inline void handle_cli_signal(int) {
    cli_signal_stop_flag().store(true, std::memory_order_relaxed);
}

}

inline int run_ha_proxy_cli(HaProxyConfig cfg) {
    ha_proxy_detail::cli_signal_stop_flag().store(false, std::memory_order_relaxed);
    HaProxyServer server(std::move(cfg));
    if (!server.start()) {
        std::fprintf(stderr, "Error: failed to start HA failover proxy\n");
        return 1;
    }
    std::signal(SIGINT, ha_proxy_detail::handle_cli_signal);
    std::signal(SIGTERM, ha_proxy_detail::handle_cli_signal);
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    auto snap = server.status_snapshot();
    std::fprintf(stderr,
                 "[ha-proxy] listening on port %d (active_leader=%s, backends=%zu)\n",
                 server.bound_port(),
                 snap.active_leader.empty() ? "none" : snap.active_leader.c_str(),
                 snap.healthy.size());
    std::atomic<bool> watcher_done{false};
    std::thread sig_watcher([&]() {
        while (!watcher_done.load(std::memory_order_relaxed)) {
            if (ha_proxy_detail::cli_signal_stop_flag().load(std::memory_order_relaxed)) {
                server.request_stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });
    server.run();
    watcher_done.store(true, std::memory_order_relaxed);
    if (sig_watcher.joinable()) sig_watcher.join();
    return 0;
}

}
