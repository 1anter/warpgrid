// Unit + loopback HTTP integration tests for WarpGrid Opt-In Ultralight Dashboard.
#include "ultralight_dash.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

static int g_pass = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static const char* kSampleStatusJson = R"({
  "version": "v0.8.1",
  "model": "Qwen4-35B-A3B",
  "backend": "CUDA",
  "uptime_s": 3725.5,
  "max_slots": 4,
  "max_seq_len": 32768,
  "dflash2_enabled": true,
  "requests": {"total": 42, "active": 1, "pending": 0, "cancelled": 1, "error": 0},
  "tokens": {"prompt_total": 10000, "cached_total": 7500, "generated_total": 2400, "cache_hit_ratio": 0.75},
  "latency": {"ttft_ms_avg": 18.2, "ttft_p50_ms": 14.5, "ttft_p95_ms": 41.0, "decode_tok_per_sec": 34.1, "live_tok_per_sec": 35.8},
  "host_memory": {"total_mib": 38789.0, "available_mib": 19394.5},
  "kv_cache": {"blocks_used": 64, "blocks_total": 256, "utilization_pct": 25.0},
  "speculative": {"steps": 120, "drafted": 360, "accepted": 270, "accept_ratio": 0.75, "mean_tokens_per_step": 3.25},
  "runtime_profile": {
    "available": true,
    "gpu_name": "RTX 4050 Laptop GPU",
    "vram_total_mib": 6141.0,
    "kv_format": "Q8_0",
    "kv_total_mib": 512.0,
    "weight_format": "Q3_K_M",
    "hybrid_moe": true,
    "vram_expert_slots": 24,
    "total_experts": 128,
    "ssd_cache_enabled": true,
    "cpu_isa": "AVX2+VNNI"
  },
  "history": [
    {"ts_ms": 1000, "tok_per_sec": 12.0},
    {"ts_ms": 2000, "tok_per_sec": 24.0},
    {"ts_ms": 3000, "tok_per_sec": 35.8}
  ],
  "slots": [
    {"slot_id": 0, "active": true, "pos": 1024, "cached_tokens": 512, "generated": 48, "dflash2_active": true, "temperature": 0.6, "parse_mode": "thinking"}
  ],
  "recent_requests": [
    {"ts_ms": 3000, "req_id": "req-007", "prompt_tokens": 512, "cached_tokens": 384, "completion_tokens": 64, "ttft_ms": 200.0, "total_ms": 1820.0, "decode_tps": 35.8, "mean_a": 3.25, "finish_reason": "stop", "cancelled": false, "error": ""},
    {"ts_ms": 2000, "req_id": "req-006", "prompt_tokens": 1000, "cached_tokens": 0, "completion_tokens": 32, "ttft_ms": 2500.0, "total_ms": 3500.0, "decode_tps": 32.0, "mean_a": 0.0, "finish_reason": "stop", "cancelled": false, "error": ""}
  ]
})";

static int test_url_parser() {
    // Default port matches WarpGrid server default (8888)
    warpgrid::dash::ParsedUrl def_u;
    CHECK(def_u.port == 8888);
    warpgrid::dash::RenderOptions def_opt;
    CHECK(def_opt.endpoint == "http://127.0.0.1:8888");

    auto u0 = warpgrid::dash::parse_http_url("http://127.0.0.1");
    CHECK(u0.valid && u0.host == "127.0.0.1" && u0.port == 8888 &&
          warpgrid::dash::format_host_header(u0) == "127.0.0.1:8888");

    auto u1 = warpgrid::dash::parse_http_url("http://127.0.0.1:38471");
    CHECK(u1.valid && u1.host == "127.0.0.1" && u1.port == 38471 && u1.base_path.empty());
    auto u2 = warpgrid::dash::parse_http_url("localhost:8888/api/");
    CHECK(u2.valid && u2.host == "localhost" && u2.port == 8888 && u2.base_path == "/api");

    // IPv6 bracket form + Host header formatting + strict port digit validation
    auto u3 = warpgrid::dash::parse_http_url("http://[::1]:9090");
    CHECK(u3.valid && u3.is_ipv6 && u3.host == "::1" && u3.port == 9090 &&
          warpgrid::dash::format_host_header(u3) == "[::1]:9090");
    auto u3b = warpgrid::dash::parse_http_url("http://[::1]");
    CHECK(u3b.valid && u3b.is_ipv6 && u3b.port == 8888 &&
          warpgrid::dash::format_host_header(u3b) == "[::1]:8888");
    CHECK(!warpgrid::dash::parse_http_url("http://[::1]:80abc").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://[::1]:").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://[::1]:99999").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://[]").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://::1:8888").valid);

    // Reject https, out-of-range port, and CRLF / whitespace / control smuggling
    auto u4 = warpgrid::dash::parse_http_url("https://example.com");
    CHECK(!u4.valid);
    auto u5 = warpgrid::dash::parse_http_url("http://127.0.0.1:99999");
    CHECK(!u5.valid);
    CHECK(!warpgrid::dash::parse_http_url("http://127.0.0.1:8888/a\r\nX-Injected: 1").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://127.0.0.1:8888/a HTTP/1.1").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://evil.com\r\nX: 1:8888").valid);
    CHECK(!warpgrid::dash::parse_http_url("http://127.0.0.1:8888/foo\nbar").valid);

    // Reject CRLF / control chars in API key before connecting
    auto bad_key = warpgrid::dash::fetch_status("http://127.0.0.1:8888", "key\r\nX-Evil: 1", 200);
    CHECK(!bad_key.ok && bad_key.error.find("Invalid API key") != std::string::npos);

    ++g_pass;
    std::printf("[PASS] test_url_parser\n");
    return 0;
}

static int test_security_sanitization_and_chunked_overflow() {
    // 1. ANSI CSI, OSC, C0, C1 (UTF-8 and raw 8-bit) terminal escape stripping while preserving valid UTF-8
    std::string raw = "Qwen4\x1b[31m-35B\x1b[0m \x1b]0;pwned\x07\x1b]52;c;abc\x1b\\ok\r\n\t\xC2\x9B" "2J\x9B" "31m café";
    std::string clean = warpgrid::dash::sanitize_terminal_text(raw);
    CHECK(clean.find('\x1b') == std::string::npos);
    CHECK(clean.find('\r') == std::string::npos);
    CHECK(clean.find('\n') == std::string::npos);
    CHECK(clean.find('\x07') == std::string::npos);
    CHECK(clean.find("pwned") == std::string::npos);
    CHECK(clean.find("Qwen4-35B") != std::string::npos);
    CHECK(clean.find("café") != std::string::npos);

    // Raw & UTF-8 C1 OSC/DCS/APC string introducers + C1 ST (0x9C and 0xC2 0x9C) terminators
    CHECK(warpgrid::dash::sanitize_terminal_text("\x9d" "52;c;PAYLOAD\x07" "ok") == "ok");
    CHECK(warpgrid::dash::sanitize_terminal_text("\xC2\x9D" "0;secret\xC2\x9C" "visible") == "visible");
    CHECK(warpgrid::dash::sanitize_terminal_text("\x90" "dcs_payload\x9c" "after") == "after");
    CHECK(warpgrid::dash::sanitize_terminal_text("\xC2\x9F" "apc_body\x1b\\" "clean") == "clean");
    CHECK(warpgrid::dash::sanitize_terminal_text("pre\x9e" "pm_secret\xC2\x9C" "post") == "prepost");
    // UTF-8 continuation byte 0x9C inside valid UTF-8 (e.g. U+00DC 'Ü' = 0xC3 0x9C) must NOT prematurely end OSC
    CHECK(warpgrid::dash::sanitize_terminal_text("\x1b]0;\xC3\x9C" "hidden\x07visible") == "visible");

    // Verify untrusted server fields in render_tui_frame are sanitized
    warpgrid::dash::StatusSnapshot evil;
    evil.ok = true;
    evil.model = "Bad\x1b[2JModel\rX";
    evil.backend = "CUDA\x1b]0;title\x07";
    evil.version = "v1\n\r";
    evil.profile_available = true;
    evil.gpu_name = "GPU\x1b[31m4050";
    warpgrid::dash::SlotInfo sl;
    sl.active = true;
    sl.parse_mode = "tool\x1b[5m";
    evil.slots.push_back(sl);
    warpgrid::dash::RecentRequestInfo rr;
    rr.req_id = "id\x1b[31m1";
    rr.finish_reason = "stop\r\nfake";
    evil.recent_requests.push_back(rr);

    warpgrid::dash::RenderOptions opt;
    opt.color = false;
    opt.unicode = false;
    opt.interactive_footer = false;
    std::string frame = warpgrid::dash::render_tui_frame(evil, {}, opt);
    CHECK(frame.find('\x1b') == std::string::npos);
    CHECK(frame.find('\r') == std::string::npos);
    CHECK(frame.find("BadModelX") != std::string::npos);
    CHECK(frame.find("title") == std::string::npos);

    // Offline error path also sanitized
    warpgrid::dash::StatusSnapshot off;
    off.ok = false;
    off.error = "err\x1b[31mboom\r\n";
    std::string oframe = warpgrid::dash::render_tui_frame(off, {}, opt);
    CHECK(oframe.find('\x1b') == std::string::npos);
    CHECK(oframe.find('\r') == std::string::npos);
    CHECK(oframe.find("errboom") != std::string::npos);

    // 2. Chunked body decoder: normal + huge hex overflow values (zero wrap/UB under ASan/UBSan)
    CHECK(warpgrid::dash::decode_chunked_body("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n") == "hello world");
    std::string ov1 = warpgrid::dash::decode_chunked_body("FFFFFFFFFFFFFFFF\r\nabc");
    CHECK(ov1.empty() || ov1 == "abc");
    std::string ov2 = warpgrid::dash::decode_chunked_body("7fffffffffffffff\r\nabc");
    CHECK(ov2 == "abc");
    std::string ov3 = warpgrid::dash::decode_chunked_body("FFFFFFFFFFFFFFFE\r\nxyz");
    CHECK(ov3 == "xyz");

    ++g_pass;
    std::printf("[PASS] test_security_sanitization_and_chunked_overflow\n");
    return 0;
}

static int test_parse_and_render() {
    auto s = warpgrid::dash::parse_status_json(kSampleStatusJson);
    CHECK(s.ok);
    CHECK(s.model == "Qwen4-35B-A3B");
    CHECK(s.backend == "CUDA");
    CHECK(s.req_total == 42 && s.req_active == 1);
    CHECK(std::fabs(s.live_tok_per_sec - 35.8) < 1e-6);
    CHECK(std::fabs(s.kv_util_pct - 25.0) < 1e-6);
    CHECK(s.profile_available && s.gpu_name == "RTX 4050 Laptop GPU");
    CHECK(s.history.size() == 3);
    CHECK(s.slots.size() == 1 && s.slots[0].active && s.slots[0].parse_mode == "thinking");
    CHECK(s.recent_requests.size() == 2 && s.recent_requests[0].req_id == "req-007");
    CHECK(s.prefill_series.size() == 2);
    // Chronological order: req-006 (1000/2.5s = 400 t/s) then req-007 (128/0.2s = 640 t/s)
    CHECK(std::fabs(s.prefill_series[0] - 400.0) < 1e-6);
    CHECK(std::fabs(s.prefill_series[1] - 640.0) < 1e-6);
    CHECK(std::fabs(s.prefill_last_tok_per_sec - 640.0) < 1e-6);
    CHECK(std::fabs(s.prefill_peak_tok_per_sec - 640.0) < 1e-6);
    CHECK(s.prefill_avg_tok_per_sec > 410.0 && s.prefill_avg_tok_per_sec < 425.0);

    auto bad = warpgrid::dash::parse_status_json("{not valid json");
    CHECK(!bad.ok && !bad.error.empty());

    std::vector<double> ring = {12.0, 24.0, 35.8};
    warpgrid::dash::RenderOptions opt;
    opt.color = false;
    opt.unicode = false;
    opt.interactive_footer = false;
    std::string frame = warpgrid::dash::render_tui_frame(s, ring, opt);
    CHECK(frame.find("Qwen4-35B-A3B") != std::string::npos);
    CHECK(frame.find("RTX 4050 Laptop GPU") != std::string::npos);
    CHECK(frame.find("35.80 tok/s") != std::string::npos);
    CHECK(frame.find("Decode:") != std::string::npos);
    CHECK(frame.find("Prefill:") != std::string::npos);
    CHECK(frame.find("pf=640.0t/s") != std::string::npos);
    CHECK(frame.find("req-007") != std::string::npos);
    CHECK(frame.find("slot#0") != std::string::npos);
    CHECK(frame.find("1h02m05s") != std::string::npos);

    // Ordering (6 entries newest-first vs oldest-first) + overflow-safe adversarial inputs
    {
        const char* kSixNewestFirst = R"({
          "recent_requests": [
            {"ts_ms": 6000, "req_id": "req-6", "prompt_tokens": 600, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 5000, "req_id": "req-5", "prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 4000, "req_id": "req-4", "prompt_tokens": 400, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 3000, "req_id": "req-3", "prompt_tokens": 300, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 2000, "req_id": "req-2", "prompt_tokens": 200, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 1000, "req_id": "req-1", "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0}
          ]
        })";
        const char* kSixOldestFirst = R"({
          "recent_requests": [
            {"ts_ms": 1000, "req_id": "req-1", "prompt_tokens": 100, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 2000, "req_id": "req-2", "prompt_tokens": 200, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 3000, "req_id": "req-3", "prompt_tokens": 300, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 4000, "req_id": "req-4", "prompt_tokens": 400, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 5000, "req_id": "req-5", "prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0},
            {"ts_ms": 6000, "req_id": "req-6", "prompt_tokens": 600, "cached_tokens": 0, "completion_tokens": 10, "ttft_ms": 1000.0, "decode_tps": 30.0}
          ]
        })";
        auto sn = warpgrid::dash::parse_status_json(kSixNewestFirst);
        auto so = warpgrid::dash::parse_status_json(kSixOldestFirst);
        CHECK(sn.ok && so.ok);
        CHECK(sn.prefill_series.size() == 6 && so.prefill_series.size() == 6);
        for (size_t i = 0; i < 6; ++i) {
            CHECK(std::fabs(sn.prefill_series[i] - static_cast<double>((i + 1) * 100)) < 1e-6);
            CHECK(std::fabs(so.prefill_series[i] - static_cast<double>((i + 1) * 100)) < 1e-6);
        }
        std::string fn = warpgrid::dash::render_tui_frame(sn, ring, opt);
        std::string fo = warpgrid::dash::render_tui_frame(so, ring, opt);
        CHECK(fn == fo);
        size_t p6 = fn.find("req-6");
        size_t p3 = fn.find("req-3");
        CHECK(p6 != std::string::npos && p3 != std::string::npos && p6 < p3);
        CHECK(fn.find("req-2") == std::string::npos && fn.find("req-1") == std::string::npos);

        // Adversarial signed-overflow & cached > prompt & tiny ttft checks (zero UB under UBSan)
        const char* kAdv = R"({
          "recent_requests": [
            {"ts_ms": 2000, "req_id": "adv-1", "prompt_tokens": 9000000000000000000, "cached_tokens": -9000000000000000000, "completion_tokens": 1, "ttft_ms": 1e-308, "decode_tps": 10.0},
            {"ts_ms": 1000, "req_id": "adv-2", "prompt_tokens": 50, "cached_tokens": 500, "completion_tokens": 1, "ttft_ms": 10.0, "decode_tps": 10.0}
          ]
        })";
        auto sa = warpgrid::dash::parse_status_json(kAdv);
        CHECK(sa.ok);
        CHECK(std::isfinite(sa.recent_requests[0].prefill_tps));
        CHECK(sa.recent_requests[1].prefill_tps == 0.0);
    }

    ++g_pass;
    std::printf("[PASS] test_parse_and_render\n");
    return 0;
}

static int test_loopback_http_fetch_and_auth() {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(srv >= 0);
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    CHECK(::listen(srv, 4) == 0);

    std::atomic<int> handled{0};
    std::thread th([&]() {
        for (int i = 0; i < 2; ++i) {
            int c = ::accept(srv, nullptr, nullptr);
            if (c < 0) break;
            char req[2048];
            ssize_t n = ::recv(c, req, sizeof(req) - 1, 0);
            if (n > 0) {
                req[n] = '\0';
                std::string sreq(req);
                std::string resp;
                if (sreq.find("Authorization: Bearer secret-wg-key") != std::string::npos) {
                    std::string body = kSampleStatusJson;
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                           + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                } else {
                    resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                }
                (void)::send(c, resp.data(), resp.size(), 0);
            }
            ::close(c);
            handled.fetch_add(1);
        }
    });

    std::string url = "http://127.0.0.1:" + std::to_string(port);
    auto unauth = warpgrid::dash::fetch_status(url, "");
    CHECK(!unauth.ok && unauth.http_status == 401);

    auto authed = warpgrid::dash::fetch_status(url, "secret-wg-key");
    CHECK(authed.ok && authed.http_status == 200);
    CHECK(authed.model == "Qwen4-35B-A3B");
    CHECK(authed.req_total == 42);

    th.join();
    ::close(srv);
    CHECK(handled.load() == 2);
    ++g_pass;
    std::printf("[PASS] test_loopback_http_fetch_and_auth\n");
    return 0;
}

static int test_total_request_deadline_trickle() {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(srv >= 0);
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    CHECK(::listen(srv, 2) == 0);

    std::atomic<bool> stop_srv{false};
    std::thread th([&]() {
        int c = ::accept(srv, nullptr, nullptr);
        if (c < 0) return;
        char req[512];
        (void)::recv(c, req, sizeof(req), 0);
        // Trickle 1 byte every 40ms; a per-poll timeout would stall forever, total deadline must abort!
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        ::setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
#ifdef MSG_NOSIGNAL
        constexpr int kSrvSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSrvSendFlags = 0;
#endif
        const char* hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"model\":";
        for (size_t i = 0; hdr[i] != '\0' && !stop_srv.load(); ++i) {
            if (::send(c, &hdr[i], 1, kSrvSendFlags) <= 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
        ::close(c);
    });

    auto t0 = std::chrono::steady_clock::now();
    auto snap = warpgrid::dash::fetch_status("http://127.0.0.1:" + std::to_string(port), "", 180);
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    stop_srv.store(true);
    th.join();
    ::close(srv);

    CHECK(!snap.ok);
    CHECK(snap.error.find("timeout") != std::string::npos || snap.error.find("Timeout") != std::string::npos);
    CHECK(elapsed_ms < 800);
    ++g_pass;
    std::printf("[PASS] test_total_request_deadline_trickle (aborted in %lld ms)\n", (long long)elapsed_ms);
    return 0;
}

static int test_nonblocking_write_deadline() {
    // Peer accepts TCP connection and never reads while client sends an oversized request
    // (> loopback socket send+recv buffers). Because socket stays O_NONBLOCK after connect,
    // send() must not block past timeout_ms and must abort with Write timeout.
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(srv >= 0);
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    int small_rcv = 4096;
    ::setsockopt(srv, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    CHECK(::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    CHECK(::listen(srv, 2) == 0);

    std::atomic<bool> stop_srv{false};
    std::thread th([&]() {
        int c = ::accept(srv, nullptr, nullptr);
        if (c < 0) return;
        while (!stop_srv.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ::close(c);
    });

    // 8 MiB API key exceeds Linux/macOS loopback TCP buffers so send() must hit EAGAIN and wait on poll().
    std::string huge_key(8 * 1024 * 1024, 'K');
    auto t0 = std::chrono::steady_clock::now();
    auto snap = warpgrid::dash::fetch_status("http://127.0.0.1:" + std::to_string(port), huge_key, 180);
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    stop_srv.store(true);
    th.join();
    ::close(srv);

    CHECK(!snap.ok);
    CHECK(snap.error.find("Write timeout") != std::string::npos);
    CHECK(elapsed_ms < 1000);
    ++g_pass;
    std::printf("[PASS] test_nonblocking_write_deadline (aborted in %lld ms)\n", (long long)elapsed_ms);
    return 0;
}

static int test_bounded_dns_resolution() {
    // 1. Numeric IPv4 & IPv6 fast-path (no DNS call / no thread spawn)
    std::vector<warpgrid::dash::ResolvedAddr> addrs;
    std::string err;
    auto u4 = warpgrid::dash::parse_http_url("http://127.0.0.1:8888");
    CHECK(u4.valid && warpgrid::dash::try_parse_ip_literal(u4, addrs) && addrs.size() == 1 && addrs[0].family == AF_INET);
    addrs.clear();
    auto u6 = warpgrid::dash::parse_http_url("http://[::1]:9090");
    CHECK(u6.valid && warpgrid::dash::try_parse_ip_literal(u6, addrs) && addrs.size() == 1 && addrs[0].family == AF_INET6);

    // 2. Slow resolver must abort cleanly at deadline
    auto worker_done = std::make_shared<std::atomic<bool>>(false);
    auto t0 = std::chrono::steady_clock::now();
    auto deadline = t0 + std::chrono::milliseconds(80);
    addrs.clear();
    err.clear();
    bool ok = warpgrid::dash::resolve_with_deadline(
        [worker_done](std::vector<warpgrid::dash::ResolvedAddr>&, std::string&) {
            std::this_thread::sleep_for(std::chrono::milliseconds(260));
            worker_done->store(true);
        },
        deadline, addrs, err);
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(!ok);
    CHECK(err.find("DNS resolve timeout") != std::string::npos);
    CHECK(elapsed_ms < 220);

    // Wait for detached test worker to finish cleanly before process exit
    for (int i = 0; i < 60 && !worker_done->load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(worker_done->load());

    // 3. Fast resolver completes before deadline
    addrs.clear();
    err.clear();
    bool ok_fast = warpgrid::dash::resolve_with_deadline(
        [](std::vector<warpgrid::dash::ResolvedAddr>& out, std::string&) {
            warpgrid::dash::ResolvedAddr ra{};
            ra.family = AF_INET;
            ra.addrlen = sizeof(sockaddr_in);
            out.push_back(ra);
        },
        std::chrono::steady_clock::now() + std::chrono::milliseconds(500),
        addrs, err);
    CHECK(ok_fast && addrs.size() == 1);

    ++g_pass;
    std::printf("[PASS] test_bounded_dns_resolution (slow abort in %lld ms)\n", (long long)elapsed_ms);
    return 0;
}

int test_nonfinite_throughput_and_bounds() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Direct helper calls must be UBSan-clean on non-finite inputs
    std::string sp = warpgrid::dash::render_sparkline({inf, -inf, nan, 100.0, 200.0}, 16, false);
    CHECK(sp.size() == 5);
    std::string sp_all_inf = warpgrid::dash::render_sparkline({inf, nan}, 16, false);
    CHECK(sp_all_inf.size() == 2);

    std::string bar_inf = warpgrid::dash::render_bar(inf, 10, false);
    std::string bar_nan = warpgrid::dash::render_bar(nan, 10, false);
    CHECK(bar_inf == "[----------]");
    CHECK(bar_nan == "[----------]");

    CHECK(warpgrid::dash::format_uptime(inf) == "0s");
    CHECK(warpgrid::dash::format_uptime(nan) == "0s");
    CHECK(warpgrid::dash::format_uptime(-42.0) == "0s");
    CHECK(!warpgrid::dash::format_uptime(1e30).empty());

    // Overflowing JSON numbers (1e309 -> +inf) must normalize cleanly before render
    const std::string payload = R"({
        "model": "test-nonfinite",
        "backend": "metal",
        "uptime_s": 1e309,
        "kv_cache": {"blocks_used": 1, "blocks_total": 10, "utilization_pct": 1e309},
        "latency": {"live_tok_per_sec": 1e309, "decode_tok_per_sec": 1e309},
        "history": [
            {"ts_ms": 1, "tok_per_sec": 1e309},
            {"ts_ms": 2, "tok_per_sec": 120.0}
        ]
    })";
    auto snap = warpgrid::dash::parse_status_json(payload);
    CHECK(snap.ok);
    CHECK(std::isfinite(snap.uptime_s) && snap.uptime_s == 0.0);
    CHECK(std::isfinite(snap.kv_util_pct) && snap.kv_util_pct == 0.0);
    CHECK(std::isfinite(snap.live_tok_per_sec) && snap.live_tok_per_sec == 0.0);
    CHECK(snap.history.size() == 2);
    CHECK(std::isfinite(snap.history[0].tok_per_sec) && snap.history[0].tok_per_sec == 0.0);
    CHECK(snap.history[1].tok_per_sec == 120.0);

    warpgrid::dash::RenderOptions opt;
    opt.color = false;
    opt.unicode = false;
    std::string frame = warpgrid::dash::render_tui_frame(snap, {inf, nan, 120.0}, opt);
    CHECK(frame.find("test-nonfinite") != std::string::npos);

    ++g_pass;
    std::printf("[PASS] test_nonfinite_throughput_and_bounds\n");
    return 0;
}

int main() {
    if (test_url_parser() != 0) return 1;
    if (test_security_sanitization_and_chunked_overflow() != 0) return 1;
    if (test_parse_and_render() != 0) return 1;
    if (test_loopback_http_fetch_and_auth() != 0) return 1;
    if (test_total_request_deadline_trickle() != 0) return 1;
    if (test_nonblocking_write_deadline() != 0) return 1;
    if (test_bounded_dns_resolution() != 0) return 1;
    if (test_nonfinite_throughput_and_bounds() != 0) return 1;
    std::printf("Ultralight dashboard tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
