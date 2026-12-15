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
    auto u1 = warpgrid::dash::parse_http_url("http://127.0.0.1:38471");
    CHECK(u1.valid && u1.host == "127.0.0.1" && u1.port == 38471 && u1.base_path.empty());
    auto u2 = warpgrid::dash::parse_http_url("localhost:8080/api/");
    CHECK(u2.valid && u2.host == "localhost" && u2.port == 8080 && u2.base_path == "/api");
    auto u3 = warpgrid::dash::parse_http_url("http://[::1]:9090");
    CHECK(u3.valid && u3.host == "::1" && u3.port == 9090);
    auto u4 = warpgrid::dash::parse_http_url("https://example.com");
    CHECK(!u4.valid);
    auto u5 = warpgrid::dash::parse_http_url("http://127.0.0.1:99999");
    CHECK(!u5.valid);
    ++g_pass;
    std::printf("[PASS] test_url_parser\n");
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

int main() {
    if (test_url_parser() != 0) return 1;
    if (test_parse_and_render() != 0) return 1;
    if (test_loopback_http_fetch_and_auth() != 0) return 1;
    std::printf("Ultralight dashboard tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
