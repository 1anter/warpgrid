#pragma once
#include "win32_compat.hpp"
#ifndef _WIN32
#include <poll.h>
#endif
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <istream>
#include <limits>
#include <string>
#include <string_view>

namespace ink {

// Constant-time string comparison to avoid timing side channels on API keys.
inline bool constant_time_eq(std::string_view a, std::string_view b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint8_t diff = (a.size() != b.size()) ? 1u : 0u;
    for (size_t i = 0; i < max_len; ++i) {
        uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(ca ^ cb));
    }
    return diff == 0u;
}

inline std::string_view trim_http_ows(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return s;
}

inline bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

// Parse "METHOD /path[?query] HTTP/1.1" into method and path (without query string).
inline bool parse_request_line(std::string_view req_line, std::string& method, std::string& path) {
    method.clear();
    path.clear();
    if (!req_line.empty() && req_line.back() == '\r') req_line.remove_suffix(1);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) return false;
    method.assign(req_line.substr(0, sp1));

    size_t target_start = sp1 + 1;
    if (target_start >= req_line.size()) return false;
    size_t sp2 = req_line.find(' ', target_start);
    std::string_view target = (sp2 == std::string_view::npos)
        ? req_line.substr(target_start)
        : req_line.substr(target_start, sp2 - target_start);
    if (target.empty()) return false;

    size_t q = target.find('?');
    if (q != std::string_view::npos) target = target.substr(0, q);
    if (target.empty()) return false;

    path.assign(target);
    return true;
}

inline std::string parse_request_query(std::string_view req_line) {
    if (!req_line.empty() && req_line.back() == '\r') req_line.remove_suffix(1);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 + 1 >= req_line.size()) return {};
    size_t target_start = sp1 + 1;
    size_t sp2 = req_line.find(' ', target_start);
    std::string_view target = (sp2 == std::string_view::npos)
        ? req_line.substr(target_start)
        : req_line.substr(target_start, sp2 - target_start);
    size_t q = target.find('?');
    if (q == std::string_view::npos || q + 1 >= target.size()) return {};
    return std::string(target.substr(q + 1));
}

// Only liveness probe GET /health is unauthenticated when an API key is configured.
inline bool is_public_endpoint(std::string_view method, std::string_view path) {
    return method == "GET" && path == "/health";
}

inline bool is_dashboard_public_path(std::string_view method, std::string_view path, bool dashboard_enabled) {
    if (!dashboard_enabled) return false;
    if (method == "GET" && (path == "/dashboard" || path == "/")) return true;
    if (method == "OPTIONS" && (path == "/status" || path == "/metrics" || path == "/health" || path == "/v1/models")) return true;
    return false;
}

enum class ContentLengthStatus {
    Absent,
    Valid,
    Invalid,
    Overflow,
};

struct ContentLengthResult {
    ContentLengthStatus status = ContentLengthStatus::Absent;
    size_t value = 0;
};

// Strictly parse Content-Length from an HTTP header block (case-insensitive header name).
// Rejects empty/non-digit/negative values, size_t overflow, and conflicting duplicate headers.
inline ContentLengthResult parse_content_length_strict(std::string_view header_block) {
    size_t pos = header_block.find('\n');
    if (pos == std::string_view::npos) return {};
    ++pos;
    bool found = false;
    size_t parsed_len = 0;
    while (pos < header_block.size()) {
        size_t eol = header_block.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
            ? header_block.substr(pos)
            : header_block.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos && colon > 0) {
            std::string_view name = line.substr(0, colon);
            if (ascii_iequals(name, "content-length")) {
                std::string_view val = trim_http_ows(line.substr(colon + 1));
                if (val.empty()) {
                    return {ContentLengthStatus::Invalid, 0};
                }
                size_t len = 0;
                for (char c : val) {
                    if (c < '0' || c > '9') {
                        return {ContentLengthStatus::Invalid, 0};
                    }
                    const size_t digit = static_cast<size_t>(c - '0');
                    if (len > (std::numeric_limits<size_t>::max() - digit) / 10) {
                        return {ContentLengthStatus::Overflow, 0};
                    }
                    len = len * 10 + digit;
                }
                if (found && len != parsed_len) {
                    return {ContentLengthStatus::Invalid, 0};
                }
                found = true;
                parsed_len = len;
            }
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    if (!found) return {};
    return {ContentLengthStatus::Valid, parsed_len};
}

// RFC 7230 §3.2.4: reject any HTTP header line whose field-name contains
// whitespace (SP / HTAB / CR) before ':', including obs-fold (leading OWS)
// and whitespace between field-name and ':' (request smuggling vector).
inline bool has_invalid_header_name_ows(std::string_view header_block) {
    size_t pos = header_block.find('\n');
    if (pos == std::string_view::npos) return false;
    ++pos; // Skip request line
    while (pos < header_block.size()) {
        size_t eol = header_block.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
            ? header_block.substr(pos)
            : header_block.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string_view name = line.substr(0, colon);
            for (char c : name) {
                if (c == ' ' || c == '\t' || c == '\r') {
                    return true;
                }
            }
        } else if (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            // obs-fold continuation line without ':'
            return true;
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return false;
}

// Return true if any Transfer-Encoding header is present in an HTTP header block.
inline bool has_transfer_encoding(std::string_view header_block) {
    size_t pos = header_block.find('\n');
    if (pos == std::string_view::npos) return false;
    ++pos;
    while (pos < header_block.size()) {
        size_t eol = header_block.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
            ? header_block.substr(pos)
            : header_block.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos && colon > 0) {
            std::string_view name = line.substr(0, colon);
            if (ascii_iequals(name, "transfer-encoding")) {
                return true;
            }
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return false;
}

// Backward-compatible helper: returns parsed Content-Length or 0 if absent/invalid.
inline size_t parse_content_length(std::string_view header_block) {
    const auto res = parse_content_length_strict(header_block);
    return res.status == ContentLengthStatus::Valid ? res.value : 0;
}

// Validate an HTTP header block (request line + headers, without trailing \r\n\r\n)
// against an optional expected API key.
// Accepts:
//   Authorization: Bearer <key>   (case-insensitive header name and scheme)
//   X-API-Key: <key>              (case-insensitive header name)
// When expected_key is empty, authentication is disabled and all requests are allowed.
inline bool is_request_authorized(std::string_view header_block, std::string_view expected_key) {
    if (expected_key.empty()) return true;

    size_t pos = header_block.find('\n');
    if (pos == std::string_view::npos) return false;
    ++pos; // Skip request line

    while (pos < header_block.size()) {
        size_t eol = header_block.find('\n', pos);
        std::string_view line = (eol == std::string_view::npos)
            ? header_block.substr(pos)
            : header_block.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

        size_t colon = line.find(':');
        if (colon != std::string_view::npos && colon > 0) {
            std::string_view name = line.substr(0, colon);
            std::string_view val = trim_http_ows(line.substr(colon + 1));

            if (ascii_iequals(name, "authorization")) {
                if (val.size() > 6 && ascii_iequals(val.substr(0, 6), "bearer") &&
                    (val[6] == ' ' || val[6] == '\t')) {
                    std::string_view token = trim_http_ows(val.substr(7));
                    if (constant_time_eq(token, expected_key)) return true;
                }
            } else if (ascii_iequals(name, "x-api-key")) {
                if (constant_time_eq(val, expected_key)) return true;
            }
        }

        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return false;
}

inline bool read_api_key_from_stream(std::istream& in, std::string& out_key, std::string& out_err) {
    out_key.clear();
    out_err.clear();
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        out_err = "failed to read API key";
        return false;
    }
    size_t start = 0;
    while (start < raw.size() &&
           (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r' || raw[start] == '\n')) {
        ++start;
    }
    size_t end = raw.size();
    while (end > start &&
           (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' || raw[end - 1] == '\n')) {
        --end;
    }
    if (end <= start) {
        out_err = "API key file is empty";
        return false;
    }
    out_key = raw.substr(start, end - start);
    return true;
}

inline bool read_api_key_from_file(const std::string& path, std::string& out_key, std::string& out_err) {
    out_key.clear();
    out_err.clear();
    if (path.empty()) {
        out_err = "--api-key-file requires a file path (or '-' for stdin)";
        return false;
    }
    if (path == "-") {
        return read_api_key_from_stream(std::cin, out_key, out_err);
    }
    if (path.find('\0') != std::string::npos || path.find("..") != std::string::npos) {
        out_err = "invalid API key file path: " + path;
        return false;
    }
    std::error_code ec;
    std::filesystem::path raw_path(path);
    for (const auto& part : raw_path) {
        if (part == "..") {
            out_err = "invalid API key file path: " + path;
            return false;
        }
    }
    std::filesystem::path canon = std::filesystem::canonical(raw_path, ec);
    if (ec || canon.empty()) {
        out_err = "cannot open API key file: " + path;
        return false;
    }
    std::filesystem::file_status st = std::filesystem::status(canon, ec);
    if (ec || !(std::filesystem::is_regular_file(st) || std::filesystem::is_fifo(st))) {
        out_err = "API key file must be a regular file or FIFO: " + path;
        return false;
    }
    std::ifstream ifs(canon, std::ios::binary);
    if (!ifs.is_open()) {
        out_err = "cannot open API key file: " + path;
        return false;
    }
    return read_api_key_from_stream(ifs, out_key, out_err);
}

inline int clamp_max_tokens(int prompt_len, int requested_max_tokens, int max_seq_len) {
    if (prompt_len < 0 || max_seq_len <= 0 || prompt_len >= max_seq_len) {
        return 0;
    }
    int avail = max_seq_len - prompt_len;
    return std::clamp(requested_max_tokens, 1, avail);
}

inline std::string format_context_length_exceeded_message(int prompt_len, int max_seq_len) {
    return "This model's maximum context length is " + std::to_string(max_seq_len)
        + " tokens. However, your messages resulted in " + std::to_string(prompt_len)
        + " tokens. Please reduce the length of the messages.";
}

inline std::string format_context_length_exceeded_error_json(int prompt_len, int max_seq_len) {
    return "{\"error\":{\"message\":\""
        + format_context_length_exceeded_message(prompt_len, max_seq_len)
        + "\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"context_length_exceeded\"}}";
}

inline constexpr const char* kSseKeepaliveFrame = ": keepalive\n\n";
inline constexpr int kSseKeepaliveIntervalMs = 5000;

inline bool is_socket_write_broken(socket_t fd) {
    if (fd == kInvalidSocket) return true;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = POLLWRNORM;
    int rc = ::WSAPoll(&pfd, 1, 0);
    if (rc <= 0) return false;
    // Match POSIX: do not treat peer half-close (POLLHUP after SD_SEND) as write-broken.
    return (pfd.revents & (POLLERR | POLLNVAL)) != 0;
#else
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLOUT;
    int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    return (pfd.revents & (POLLERR | POLLNVAL)) != 0;
#endif
}

} // namespace ink
