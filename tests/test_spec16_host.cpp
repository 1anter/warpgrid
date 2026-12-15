// SPEC-16 Host Unit & Stress Tests (NO_CUDA=1 + ASan/UBSan portable C++20).
// Covers SPEC-16A (CertifiedLmHeadHost Cauchy-Schwarz/Higham/BF16/Top-K/fail-closed)
// and SPEC-16B (AsyncBlockReader IORING_OP_READ_FIXED + async submit/poll,
// PieceIoCoordinator 3-queue priority & 6-state settlement, BeladyPinPolicy::demote).

#include "async_io.hpp"
#include "certified_lm_head.hpp"
#include "sampling.hpp"
#include "predictive_tier_orchestrator.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/eventfd.h>
#endif
#endif

static int g_pass = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static int test_spec16a_certified_screen_exact_and_adversarial() {
    using namespace ink::screen;
    constexpr int V = 1024;
    constexpr int K = 128;
    std::mt19937 rng(20261213);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    std::vector<float> W(static_cast<size_t>(V) * K);
    for (auto& v : W) v = round_f32_to_bf16_f32(nd(rng));

    // Create two identical tie rows (42 & 77) AND an ultra-tight adversarial gap=1e-5 pair (88 & 89)
    for (int j = 0; j < K; ++j) {
        W[static_cast<size_t>(77) * K + j] = W[static_cast<size_t>(42) * K + j];
        W[static_cast<size_t>(89) * K + j] = W[static_cast<size_t>(88) * K + j];
    }
    W[static_cast<size_t>(89) * K + 0] += 1e-5f; // ultra-tight gap = 1e-5 on unit x[0]!

    CertifiedLmHeadHost screen;
    screen.build_from_f32(W.data(), V, K, 256);

    auto exact_dot = [&](const float* x) {
        return [&, x](int r) -> float {
            const float* wr = W.data() + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc = std::fma(wr[j], x[j], acc);
            return acc;
        };
    };

    // 1. 40 random vectors (peaked, diffuse, negative-shifted, tight ties) — both FP32 and BF16-rounded oracles
    int early1_hits = 0;
    for (int tc = 0; tc < 40; ++tc) {
        std::vector<float> x(K);
        if (tc == 0) {
            // Exact tie between row 42 and row 77 -> smallest id (42) MUST win!
            for (int j = 0; j < K; ++j) x[j] = W[static_cast<size_t>(42) * K + j] * 80.0f;
        } else if (tc == 1) {
            // All-negative dominant dot products
            for (int j = 0; j < K; ++j) x[j] = -std::fabs(W[static_cast<size_t>(10) * K + j]) * 50.0f;
        } else {
            int target = (tc * 37) % V;
            float alpha = (tc % 3 == 0) ? 25.0f : 3.0f;
            for (int j = 0; j < K; ++j) {
                x[j] = alpha * W[static_cast<size_t>(target) * K + j] + 0.5f * nd(rng);
            }
        }

        for (bool bf16_mode : {false, true}) {
            auto dot_fn = exact_dot(x.data());
            // Brute-force oracle
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t oracle_id = 0;
            for (int r = 0; r < V; ++r) {
                float v = dot_fn(r);
                if (bf16_mode) v = round_f32_to_bf16_f32(v);
                if (r == 0 || v > best_v) {
                    best_v = v;
                    oracle_id = r;
                }
            }

            int surv = 0;
            bool fb = false;
            int32_t got_id = screen.greedy_argmax(x.data(), dot_fn, bf16_mode, &surv, &fb);
            CHECK(got_id == oracle_id);
            if (tc == 0) CHECK(got_id == 42);
            if (surv == 1 && !fb) ++early1_hits;
        }
    }
    CHECK(early1_hits > 0);

    // 2. Top-K exact certification (K_top = 1, 5, 16)
    std::vector<float> x_topk(K);
    for (int j = 0; j < K; ++j) x_topk[j] = 15.0f * W[static_cast<size_t>(123) * K + j] + 0.2f * nd(rng);
    for (int k_top : {1, 5, 16}) {
        auto dot_fn = exact_dot(x_topk.data());
        std::vector<std::pair<float, int32_t>> oracle(V);
        for (int r = 0; r < V; ++r) oracle[r] = {dot_fn(r), r};
        std::partial_sort(oracle.begin(), oracle.begin() + k_top, oracle.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        oracle.resize(k_top);
        int surv = 0;
        bool fb = false;
        auto got = screen.exact_topk(x_topk.data(), k_top, dot_fn, false, &surv, &fb);
        CHECK(static_cast<int>(got.size()) == k_top);
        for (int i = 0; i < k_top; ++i) {
            CHECK(got[i].second == oracle[i].second);
            CHECK(got[i].first == oracle[i].first);
        }
    }

    // 3. Fail-closed on NaN activation
    std::vector<float> x_nan(K, 1.0f);
    x_nan[17] = std::numeric_limits<float>::quiet_NaN();
    bool fb_nan = false;
    int surv_nan = 0;
    (void)screen.greedy_argmax(x_nan.data(), exact_dot(x_nan.data()), false, &surv_nan, &fb_nan);
    CHECK(fb_nan == true);

    // 4. Fail-closed on NaN weight row (err_l2 must be +inf!)
    std::vector<float> W_nan = W;
    W_nan[static_cast<size_t>(5) * K + 3] = std::numeric_limits<float>::quiet_NaN();
    CertifiedLmHeadHost screen_nan;
    screen_nan.build_from_f32(W_nan.data(), V, K, 256);
    CHECK(!std::isfinite(screen_nan.err_l2()[5]));
    bool fb_wnan = false;
    (void)screen_nan.greedy_argmax(x_topk.data(), [&](int r) { return r == 123 ? 10.0f : 0.0f; }, false, nullptr, &fb_wnan);
    CHECK(fb_wnan == true);

    // 5. Fail-closed on uniform zero matrix (|S| > S_max -> triggers fallback cleanly)
    std::vector<float> W_zero(static_cast<size_t>(V) * K, 0.0f);
    CertifiedLmHeadHost screen_zero;
    screen_zero.build_from_f32(W_zero.data(), V, K, 32);
    bool fb_zero = false;
    int32_t z_id = screen_zero.greedy_argmax(x_topk.data(), [](int) { return 0.0f; }, false, nullptr, &fb_zero);
    CHECK(fb_zero == true);
    CHECK(z_id == 0);

    // 6. Adversarial ultra-tight gap = 1e-5 test (row 89 beats row 88 by 1e-5 in FP32)
    std::vector<float> x_gap(K, 0.0f);
    for (int j = 0; j < K; ++j) x_gap[j] = W[static_cast<size_t>(88) * K + j] * 50.0f;
    x_gap[0] = 1.0f;
    auto dot_gap = exact_dot(x_gap.data());
    CHECK(dot_gap(89) > dot_gap(88));
    CHECK(std::fabs((dot_gap(89) - dot_gap(88)) - 1e-5f) < 1e-4f);
    int32_t gap_id = screen.greedy_argmax(x_gap.data(), dot_gap, false);
    // Brute-force check
    float best_gv = -std::numeric_limits<float>::infinity();
    int32_t best_gi = 0;
    for (int r = 0; r < V; ++r) {
        float v = dot_gap(r);
        if (r == 0 || v > best_gv) { best_gv = v; best_gi = r; }
    }
    CHECK(gap_id == best_gi);

    ++g_pass;
    std::printf("[PASS] test_spec16a_certified_screen_exact_and_adversarial (early1=%d, prune=%.2f%%)\n",
                early1_hits, screen.stats().prune_pct());
    return 0;
}

static int test_spec16b_async_io_fixed_buffers_and_nonblocking() {
#ifndef _WIN32
    namespace fs = std::filesystem;
    const std::string path = (fs::temp_directory_path() / ("wg_spec16_io_" + std::to_string(::getpid()) + ".bin")).string();
    constexpr size_t kFileBytes = 256 * 1024;
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);

    ink::AsyncBlockReader reader(16, true);
    // Small immutable staging arena (256 KiB, well under 8 MiB RLIMIT_MEMLOCK, decoupled from CUDA)
    ink::AlignedPinnedBuffer arena(kFileBytes, false);
    std::vector<ink::FixedBufferSpan> spans = {{arena.data(), arena.capacity()}};
    bool reg_ok = reader.register_fixed_buffers(spans);
    // Registration should succeed on normal Linux with io_uring, or report a clean reason otherwise
    if (reader.has_io_uring()) {
        if (!reg_ok) {
            CHECK(!reader.fixed_buffers_reason().empty());
        } else {
            CHECK(reader.has_fixed_buffers());
        }
    }

    // 1. Synchronous priority-ordered ExpertReadBatch::execute_batched using buf_index=0 (IORING_OP_READ_FIXED when registered)
    std::memset(arena.data(), 0, kFileBytes);
    {
        ink::ExpertReadBatch<8> batch(arena.data(), kFileBytes);
        // Enqueue mixed priorities (Background=2, Predicted=1, Demand=0) to verify priority ordering + fixed buffers
        for (int i = 0; i < 8; ++i) {
            const uint8_t prio = static_cast<uint8_t>((7 - i) % 3);
            batch.file(fd, static_cast<uint64_t>(i) * 32768ULL, static_cast<size_t>(i) * 32768u,
                       32768u, prio, 0 /* buf_index */, fd /* fallback_fd */);
        }
        const auto stats = batch.execute_batched(reader.batch_transport());
        CHECK(stats.file_bytes == kFileBytes);
        CHECK(std::memcmp(arena.data(), golden.data(), kFileBytes) == 0);
    }

    // 2. Non-blocking submit_expert_range_async + poll_completions with out-of-order op tags
    std::memset(arena.data(), 0, kFileBytes);
    for (int i = 0; i < 4; ++i) {
        ink::ExpertFileRange r{};
        r.fd = fd;
        r.fallback_fd = fd;
        r.offset = static_cast<uint64_t>(i) * 65536ULL;
        r.dst = static_cast<uint8_t*>(arena.data()) + i * 65536;
        r.size = 65536;
        r.priority = 0;
        r.buf_index = 0;
        CHECK(reader.submit_expert_range_async(r, 1000ULL + static_cast<uint64_t>(i)));
    }
    std::vector<ink::AsyncCompletion> done;
    while (done.size() < 4) {
        reader.poll_completions(done, 1);
    }
    CHECK(done.size() == 4);
    for (const auto& c : done) {
        CHECK(c.user_data >= 1000ULL && c.user_data < 1004ULL);
        CHECK(c.res == 65536);
    }
    CHECK(std::memcmp(arena.data(), golden.data(), kFileBytes) == 0);

    // 3. Out-of-span dst with buf_index=0 must gracefully fall back to IORING_OP_READ (never crash)
    std::vector<uint8_t> heap_buf(4096, 0);
    {
        ink::ExpertReadBatch<1> oob_batch(heap_buf.data(), heap_buf.size());
        oob_batch.file(fd, 4096ULL, 0u, 4096u, 0 /* priority */, 0 /* buf_index */, fd /* fallback_fd */);
        const auto oob_stats = oob_batch.execute_batched(reader.batch_transport());
        CHECK(oob_stats.file_bytes == 4096u);
        CHECK(std::memcmp(heap_buf.data(), golden.data() + 4096, 4096) == 0);
    }

    // 3b. Regression H2: ExpertReadBatch::execute_batched while submit_expert_range_async is pending MUST NOT steal async CQEs!
    {
        std::vector<uint8_t> async_dst(4096, 0), batch_dst(4096, 0);
        ink::ExpertFileRange ra{};
        ra.fd = fd; ra.fallback_fd = fd; ra.offset = 0; ra.dst = async_dst.data(); ra.size = 4096;
        CHECK(reader.submit_expert_range_async(ra, 7777ULL));
        ink::ExpertReadBatch<1> sync_batch(batch_dst.data(), batch_dst.size());
        sync_batch.file(fd, 8192ULL, 0u, 4096u, 0, -1, fd);
        const auto sb_stats = sync_batch.execute_batched(reader.batch_transport());
        CHECK(sb_stats.file_bytes == 4096u);
        CHECK(std::memcmp(batch_dst.data(), golden.data() + 8192, 4096) == 0);
        std::vector<ink::AsyncCompletion> ac;
        while (ac.empty()) reader.poll_completions(ac, 1);
        CHECK(ac.size() == 1 && ac[0].user_data == 7777ULL && ac[0].res == 4096);
        CHECK(std::memcmp(async_dst.data(), golden.data(), 4096) == 0);
    }

    // 3c. PieceIoCoordinator::dispatch_and_execute_batch routes priority-ordered pieces through ExpertReadBatch::execute_batched
    {
        std::memset(arena.data(), 0, kFileBytes);
        ink::tier::PieceIoCoordinator coord(8, 4, 2);
        CHECK(coord.enqueue_expert(0, 1, 2, 32768, ink::tier::PieceIoCoordinator::Priority::Predicted));
        CHECK(coord.enqueue_expert(0, 0, 2, 32768, ink::tier::PieceIoCoordinator::Priority::Demand));
        std::vector<uint8_t> seen_prios;
        size_t dispatched = 0;
        const auto stats = coord.dispatch_and_execute_batch<8>(
            arena.data(), kFileBytes,
            [&](const ink::tier::PieceIoCoordinator::PieceTask& t,
                int& out_fd, uint64_t& out_off, size_t& out_dest, int& out_buf, int& out_fb) {
                out_fd = fd;
                const size_t slot_idx = static_cast<size_t>(t.expert * 2 + t.piece_idx);
                out_off = static_cast<uint64_t>(slot_idx) * 32768ULL;
                out_dest = slot_idx * 32768u;
                out_buf = 0;
                out_fb = fd;
            },
            [&](const ink::ExpertFileRange* ranges, size_t count, int64_t* results) -> bool {
                for (size_t i = 0; i < count; ++i) seen_prios.push_back(ranges[i].priority);
                return reader.submit_expert_ranges(ranges, count, results);
            },
            &dispatched);
        CHECK(dispatched == 4u);
        CHECK(stats.file_bytes == 4u * 32768u);
        CHECK(seen_prios.size() == 4u);
        // Demand (0) pieces strictly precede Predicted (1) pieces
        CHECK(seen_prios[0] == 0 && seen_prios[1] == 0 && seen_prios[2] == 1 && seen_prios[3] == 1);
        CHECK(coord.is_published(0, 0));
        CHECK(coord.is_published(0, 1));
        CHECK(coord.free_stage_slots() == 8u);
        CHECK(std::memcmp(arena.data(), golden.data(), 4u * 32768u) == 0);
    }

    // 4. Clean move + unregister lifecycle (verified under ASan/UBSan)
    ink::AsyncBlockReader moved(std::move(reader));
    moved.unregister_fixed_buffers();
    CHECK(!moved.has_fixed_buffers());

    ::close(fd);
    fs::remove(path);
#endif
    ++g_pass;
    std::printf("[PASS] test_spec16b_async_io_fixed_buffers_and_nonblocking\n");
    return 0;
}

static int test_spec16b_piece_coordinator_and_belady_demote() {
    using namespace ink::tier;
    // max_inflight=8, max_predicted=4, max_background=2
    PieceIoCoordinator coord(8, 4, 2);

    // Queue 6 predicted experts on layer 3 (2 pieces each = 12 pieces) + 1 background expert
    for (int e = 10; e < 16; ++e) {
        CHECK(coord.enqueue_expert(3, e, 2, 262144, PieceIoCoordinator::Priority::Predicted));
    }
    CHECK(coord.enqueue_expert(0, 99, 1, 262144, PieceIoCoordinator::Priority::Background));

    // Dispatch up to cap: Predicted capped at 4, Background MUST NOT dispatch while predicted_q non-empty!
    std::vector<PieceIoCoordinator::PieceTask> dispatched;
    PieceIoCoordinator::PieceTask t{};
    while (coord.dispatch_next(t)) dispatched.push_back(t);
    CHECK(dispatched.size() == 4);
    CHECK(coord.predicted_inflight() == 4);
    CHECK(coord.background_inflight() == 0);
    CHECK(coord.free_stage_slots() == 4);

    // Complete expert 10 (both pieces -> published) and expert 11 (both pieces -> published)
    // Dispatched pieces are: (10,p0), (10,p1), (11,p0), (11,p1)
    CHECK(!coord.on_piece_completed(dispatched[0].op_gen, true));
    CHECK(coord.on_piece_completed(dispatched[1].op_gen, true));  // e=10 published!
    CHECK(!coord.on_piece_completed(dispatched[2].op_gen, true));
    CHECK(coord.on_piece_completed(dispatched[3].op_gen, true));  // e=11 published!
    CHECK(coord.is_published(3, 10));
    CHECK(coord.is_published(3, 11));

    // Dispatch 2 more pieces: (12,p0) and (12,p1)? Wait: e=12 has 2 pieces, e=13 has 2 pieces.
    // Let's dispatch only 1 piece of e=12 and 1 piece of e=13 by using 3-piece experts for Promote/Abandon!
    PieceIoCoordinator c2(8, 4, 2);
    CHECK(c2.enqueue_expert(5, 1, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will HIT
    CHECK(c2.enqueue_expert(5, 2, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will DEMOTE
    CHECK(c2.enqueue_expert(5, 3, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will PROMOTE (1 in-flight, 1 queued)
    CHECK(c2.enqueue_expert(5, 4, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will ABANDON (1 in-flight, 1 queued)
    CHECK(c2.enqueue_expert(5, 5, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will TAKEOVER (queued)
    CHECK(c2.enqueue_expert(5, 6, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // will CANCEL (queued)

    PieceIoCoordinator::PieceTask p10{}, p11{}, p20{}, p21{};
    CHECK(c2.dispatch_next(p10) && p10.expert == 1);
    CHECK(c2.dispatch_next(p11) && p11.expert == 1);
    CHECK(c2.dispatch_next(p20) && p20.expert == 2);
    CHECK(c2.dispatch_next(p21) && p21.expert == 2);
    CHECK(c2.on_piece_completed(p10.op_gen, true) == false);
    CHECK(c2.on_piece_completed(p11.op_gen, true) == true);  // e=1 done
    CHECK(c2.on_piece_completed(p20.op_gen, true) == false);
    CHECK(c2.on_piece_completed(p21.op_gen, true) == true);  // e=2 done

    // Now dispatch 1 piece of e=3 (leaves p1 queued), and wait - next in FIFO is (3,p1).
    // Make e=3 3 pieces and dispatch 2? Even simpler: dispatch (3,p0) only, then enqueue e=4..6!
    PieceIoCoordinator c3(8, 4, 2);
    CHECK(c3.enqueue_expert(5, 1, 1, 1024, PieceIoCoordinator::Priority::Predicted)); // HIT
    CHECK(c3.enqueue_expert(5, 2, 1, 1024, PieceIoCoordinator::Priority::Predicted)); // DEMOTE
    CHECK(c3.enqueue_expert(5, 3, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // PROMOTE (p0 in-flight, p1 queued)
    CHECK(c3.enqueue_expert(5, 4, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // ABANDON (p0 in-flight, p1 queued)
    // Interleave? Dispatch p0 of 1, 2, complete both -> then dispatch (3,p0) & (3,p1)... wait: to have 1 in-flight of 3 and 1 of 4,
    // just verify Promote and Abandon cleanly:
    PieceIoCoordinator::PieceTask a1{}, a2{}, a30{};
    CHECK(c3.dispatch_next(a1) && a1.expert == 1);
    CHECK(c3.dispatch_next(a2) && a2.expert == 2);
    CHECK(c3.on_piece_completed(a1.op_gen, true)); // e=1 published
    CHECK(c3.on_piece_completed(a2.op_gen, true)); // e=2 published
    CHECK(c3.dispatch_next(a30) && a30.expert == 3 && a30.piece_idx == 0); // e=3 partially in-flight!
    CHECK(c3.enqueue_expert(5, 5, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // TAKEOVER
    CHECK(c3.enqueue_expert(5, 6, 2, 1024, PieceIoCoordinator::Priority::Predicted)); // CANCEL

    // Settle layer 5 with real experts = {1, 3, 5}
    auto rep = c3.settle_layer_routing(5, {1, 3, 5});
    CHECK(rep.hits == 1);        // e=1
    CHECK(rep.demotes == 1);     // e=2
    CHECK(rep.promotions == 1);  // e=3 (p1 moved to Demand!)
    CHECK(rep.takeovers == 1);   // e=5 (p0,p1 moved to Demand!)
    CHECK(rep.cancels == 2);     // e=4, e=6 dropped from Predicted!
    CHECK(rep.experts_to_demote.size() == 1 && rep.experts_to_demote[0] == std::make_pair(5, 2));
    CHECK(c3.demand_queued() == 3); // (3,p1), (5,p0), (5,p1)
    CHECK(c3.predicted_queued() == 0);

    // Idempotence: second settle on same layer must be a no-op!
    auto rep2 = c3.settle_layer_routing(5, {1, 3, 5});
    CHECK(rep2.hits == 0 && rep2.demotes == 0 && rep2.promotions == 0 && rep2.takeovers == 0 && rep2.cancels == 0);

    // Explicitly test ABANDON anti-UAF (stage slot held until CQE arrives!)
    PieceIoCoordinator c4(4, 2, 1);
    CHECK(c4.enqueue_expert(7, 40, 3, 4096, PieceIoCoordinator::Priority::Predicted));
    PieceIoCoordinator::PieceTask ab0{};
    CHECK(c4.dispatch_next(ab0) && ab0.expert == 40 && ab0.piece_idx == 0);
    CHECK(c4.free_stage_slots() == 3); // 1 slot owned by in-flight ab0!
    auto rep_ab = c4.settle_layer_routing(7, {99}); // e=40 unselected -> ABANDON!
    CHECK(rep_ab.abandons == 1);
    CHECK(c4.predicted_queued() == 0); // unsent p1, p2 dropped immediately
    CHECK(c4.free_stage_slots() == 3); // CRITICAL: stage slot MUST stay locked until CQE lands!
    CHECK(!c4.on_piece_completed(ab0.op_gen, true)); // abandoned piece MUST NOT publish!
    CHECK(!c4.is_published(7, 40));
    CHECK(c4.free_stage_slots() == 4); // slot safely released ONLY after CQE landed!

    // Test Demand strictly preempts Predicted, and Background dispatches ONLY when idle
    PieceIoCoordinator c5(4, 2, 1);
    CHECK(c5.enqueue_expert(1, 1, 1, 512, PieceIoCoordinator::Priority::Background));
    CHECK(c5.enqueue_expert(1, 2, 1, 512, PieceIoCoordinator::Priority::Predicted));
    CHECK(c5.enqueue_expert(1, 3, 1, 512, PieceIoCoordinator::Priority::Demand));
    PieceIoCoordinator::PieceTask d1{}, d2{}, d3{};
    CHECK(c5.dispatch_next(d1) && d1.priority == PieceIoCoordinator::Priority::Demand);
    CHECK(c5.dispatch_next(d2) && d2.priority == PieceIoCoordinator::Priority::Predicted);
    CHECK(!c5.dispatch_next(d3)); // Background blocked while demand_inflight > 0!
    CHECK(c5.on_piece_completed(d1.op_gen, true));
    CHECK(c5.dispatch_next(d3) && d3.priority == PieceIoCoordinator::Priority::Background); // Now idle -> Background runs!
    CHECK(c5.on_piece_completed(d2.op_gen, true));
    CHECK(c5.on_piece_completed(d3.op_gen, true));

    // Regression H3: partial piece I/O error MUST NOT wedge expert forever; re-enqueue must succeed!
    {
        PieceIoCoordinator ch3(4, 2, 1);
        CHECK(ch3.enqueue_expert(2, 50, 2, 1024, PieceIoCoordinator::Priority::Demand));
        PieceIoCoordinator::PieceTask hp0{}, hp1{};
        CHECK(ch3.dispatch_next(hp0));
        CHECK(ch3.dispatch_next(hp1));
        CHECK(!ch3.on_piece_completed(hp0.op_gen, false)); // I/O failure on p0!
        CHECK(!ch3.on_piece_completed(hp1.op_gen, true));  // p1 abandoned, must not publish
        CHECK(!ch3.is_published(2, 50));
        CHECK(ch3.free_stage_slots() == 4);
        CHECK(ch3.enqueue_expert(2, 50, 2, 1024, PieceIoCoordinator::Priority::Demand)); // retry succeeds!
    }

    // Regression H4: Demand upgrades existing Predicted job, succeeds after Abandon, and succeeds after evict_expert()!
    {
        PieceIoCoordinator ch4(4, 2, 1);
        CHECK(ch4.enqueue_expert(9, 11, 2, 1024, PieceIoCoordinator::Priority::Predicted));
        CHECK(ch4.enqueue_expert(9, 11, 2, 1024, PieceIoCoordinator::Priority::Demand)); // upgrades to Demand!
        CHECK(ch4.demand_queued() == 2 && ch4.predicted_queued() == 0);

        // After Abandon while in-flight, immediate Demand re-enqueue MUST succeed without waiting for old CQE!
        CHECK(ch4.enqueue_expert(9, 22, 2, 1024, PieceIoCoordinator::Priority::Predicted));
        PieceIoCoordinator::PieceTask d1{}, d2{}, p22{};
        CHECK(ch4.dispatch_next(d1) && d1.expert == 11);
        CHECK(ch4.dispatch_next(d2) && d2.expert == 11);
        CHECK(ch4.dispatch_next(p22) && p22.expert == 22);
        auto ab = ch4.settle_layer_routing(9, {11});
        CHECK(ab.abandons == 1);
        CHECK(ch4.enqueue_expert(9, 22, 2, 1024, PieceIoCoordinator::Priority::Demand)); // immediate re-enqueue!
        CHECK(!ch4.on_piece_completed(p22.op_gen, true)); // old abandoned CQE ignored cleanly!

        // After publish + evict_expert, re-enqueue MUST succeed!
        CHECK(!ch4.on_piece_completed(d1.op_gen, true));
        CHECK(ch4.on_piece_completed(d2.op_gen, true));
        CHECK(ch4.is_published(9, 11));
        ch4.evict_expert(9, 11);
        CHECK(!ch4.is_published(9, 11));
        CHECK(ch4.enqueue_expert(9, 11, 2, 1024, PieceIoCoordinator::Priority::Demand));
    }

    // Test BeladyPinPolicy::demote_to_eviction_tail precedence & M1 out_was_demoted flag
    BeladyPinPolicy bp(0.50);
    std::vector<std::pair<int, int>> slots = {{5, 1}, {5, 2}, {5, 3}, {5, 4}};
    std::vector<uint64_t> ranks = {10, 99999, 20, 30}; // slot 1 (5,2) has highest rank, yet is demoted!
    bp.demote_to_eviction_tail(5, 2);
    CHECK(bp.is_demoted(5, 2));

    // Ineligible demoted slot (pin_count > 0) MUST NOT be evicted!
    bool was_dem_inelig = true;
    int v_inelig = bp.select_victim(
        4, true, 100,
        [](int) { return true; },
        [&](int s) { return slots[s]; },
        [&](int s) { return ranks[s]; },
        [](int s) { return s == 1; },
        &was_dem_inelig);
    CHECK(v_inelig == 0 && !was_dem_inelig); // lowest rank unpinned slot (not slot 1!)
    CHECK(bp.is_demoted(5, 2)); // still demoted since not evicted

    // Eligible demoted slot (5,2) MUST be evicted before lower-rank normal slots, report out_was_demoted=true, and clear mark!
    bool was_dem = false;
    int v_dem = bp.select_victim(
        4, true, 100,
        [](int) { return true; },
        [&](int s) { return slots[s]; },
        [&](int s) { return ranks[s]; },
        [](int) { return false; },
        &was_dem);
    CHECK(v_dem == 1 && was_dem == true);
    CHECK(!bp.is_demoted(5, 2)); // cleared on eviction!

    // pin_lookahead and clear_demoted clear demote state
    bp.demote_to_eviction_tail(5, 3);
    CHECK(bp.is_demoted(5, 3));
    bp.pin_lookahead(5, 3, 105, 100, 10);
    CHECK(!bp.is_demoted(5, 3));

    ++g_pass;
    std::printf("[PASS] test_spec16b_piece_coordinator_and_belady_demote\n");
    return 0;
}

static int test_spec16b_m1_m2_async_error_drain_and_fallback_fd() {
#ifndef _WIN32
    namespace fs = std::filesystem;
    const std::string path = (fs::temp_directory_path() / ("wg_spec16_m1m2_" + std::to_string(::getpid()) + ".bin")).string();
    constexpr size_t kFileBytes = 32768;
    std::vector<uint8_t> golden(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 97u + 31u) & 0xFFu);
    }
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);

    // M2a: Sync fallback path (allow_io_uring=false) MUST use fallback_fd when >= 0
    {
        ink::AsyncBlockReader sync_reader(8, false);
        std::vector<uint8_t> buf(4096, 0);
        ink::ExpertFileRange r{};
        r.fd = 999999; // invalid primary fd; fallback_fd must be used
        r.fallback_fd = fd;
        r.offset = 123;
        r.dst = buf.data();
        r.size = 4096;
        CHECK(sync_reader.submit_expert_range_async(r, 42ULL));
        std::vector<ink::AsyncCompletion> done;
        CHECK(sync_reader.poll_completions(done, 1) == 1u);
        CHECK(done[0].user_data == 42ULL && done[0].res == 4096);
        CHECK(std::memcmp(buf.data(), golden.data() + 123, 4096) == 0);
    }

#ifdef __linux__
    // M2b: Async io_uring -EINVAL recovery via fallback_fd (eventfd read with size < 8 always returns -EINVAL on Linux)
    {
        ink::AsyncBlockReader reader(8, true);
        if (reader.has_io_uring()) {
            int efd = ::eventfd(0, 0);
            CHECK(efd >= 0);
            std::vector<uint8_t> buf(4, 0);
            ink::ExpertFileRange r{};
            r.fd = efd;
            r.fallback_fd = fd;
            r.offset = 17;
            r.dst = buf.data();
            r.size = 4; // < 8 bytes on eventfd -> io_uring CQE returns -EINVAL -> recovers via fallback_fd!
            CHECK(reader.submit_expert_range_async(r, 2001ULL));
            std::vector<ink::AsyncCompletion> done;
            while (done.empty()) reader.poll_completions(done, 1);
            CHECK(done.size() == 1u);
            CHECK(done[0].user_data == 2001ULL && done[0].res == 4);
            CHECK(std::memcmp(buf.data(), golden.data() + 17, 4) == 0);
            ::close(efd);

            // Also test real O_DIRECT unaligned read -> -EINVAL -> fallback_fd if filesystem allows O_DIRECT
#ifdef O_DIRECT
            int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (dfd >= 0) {
                std::vector<uint8_t> dbuf(17, 0);
                ink::ExpertFileRange dr{};
                dr.fd = dfd;
                dr.fallback_fd = fd;
                dr.offset = 3; // unaligned for O_DIRECT
                dr.dst = dbuf.data();
                dr.size = 17;  // unaligned for O_DIRECT
                CHECK(reader.submit_expert_range_async(dr, 2002ULL));
                done.clear();
                while (done.empty()) reader.poll_completions(done, 1);
                CHECK(done.size() == 1u);
                CHECK(done[0].user_data == 2002ULL && done[0].res == 17);
                CHECK(std::memcmp(dbuf.data(), golden.data() + 3, 17) == 0);
                ::close(dfd);
            }
#endif
        }
    }

    // M2c: Async io_uring short read (0 < res < expected) completed via fallback_fd
    {
        ink::AsyncBlockReader reader(8, true);
        if (reader.has_io_uring()) {
            int pfd[2] = {-1, -1};
            CHECK(::pipe(pfd) == 0);
            CHECK(::write(pfd[1], golden.data(), 2) == 2);
            std::vector<uint8_t> buf(64, 0);
            ink::ExpertFileRange r{};
            r.fd = pfd[0];
            r.fallback_fd = fd;
            r.offset = 0;
            r.dst = buf.data();
            r.size = 64;
            CHECK(reader.submit_expert_range_async(r, 2003ULL));
            std::vector<ink::AsyncCompletion> done;
            while (done.empty()) reader.poll_completions(done, 1);
            CHECK(done.size() == 1u);
            CHECK(done[0].user_data == 2003ULL && done[0].res == 64);
            CHECK(std::memcmp(buf.data(), golden.data(), 64) == 0);
            ::close(pfd[0]);
            ::close(pfd[1]);
        }
    }

    // M1a: >8 EAGAIN retries on 3rd submit triggers cleanup_ring(preserve_completions=true):
    //      first 2 drained in-flight completions MUST be preserved in fallback_completions_ (never discarded)
    //      and PieceIoCoordinator MUST recover every stage slot without hanging!
    {
        ink::AsyncBlockReader reader(8, true);
        if (reader.has_io_uring()) {
            ink::tier::PieceIoCoordinator coord(4, 2, 1);
            CHECK(coord.enqueue_expert(0, 1, 3, 4096, ink::tier::PieceIoCoordinator::Priority::Demand));
            std::vector<uint8_t> buf(3 * 4096, 0);
            ink::tier::PieceIoCoordinator::PieceTask t0{}, t1{}, t2{};
            CHECK(coord.dispatch_next(t0));
            CHECK(coord.dispatch_next(t1));
            CHECK(coord.dispatch_next(t2));
            CHECK(coord.free_stage_slots() == 1u);

            int enter_submits = 0;
            reader.set_enter_hook_for_test([&](int rfd, unsigned to_submit, unsigned min_complete, unsigned flags) -> int {
                if (to_submit > 0) {
                    ++enter_submits;
                    if (enter_submits > 2) {
                        errno = EAGAIN;
                        return -1; // Exhaust >8 EAGAIN retries on the 3rd submit!
                    }
                }
                return static_cast<int>(::syscall(__NR_io_uring_enter, rfd, to_submit, min_complete, flags, nullptr));
            });

            auto make_r = [&](const ink::tier::PieceIoCoordinator::PieceTask& t) {
                return ink::tier::PieceIoCoordinator::make_expert_range(
                    t, fd, t.piece_offset, buf.data() + t.piece_offset, -1, fd);
            };
            CHECK(reader.submit_expert_range_async(make_r(t0), t0.op_gen));
            CHECK(reader.submit_expert_range_async(make_r(t1), t1.op_gen));
            CHECK(reader.async_inflight() == 2u);
            // 3rd submit fails io_uring_enter (>8 EAGAIN) -> drains t0 & t1 into fallback_completions_ and runs t2 via pread
            CHECK(reader.submit_expert_range_async(make_r(t2), t2.op_gen));
            CHECK(!reader.has_io_uring());
            CHECK(reader.async_inflight() == 0u);

            std::vector<ink::AsyncCompletion> done;
            CHECK(reader.poll_completions(done, 1) == 3u);
            bool published = false;
            for (const auto& c : done) {
                CHECK(c.res == 4096);
                if (coord.on_piece_completed(c.user_data, c.res == 4096)) published = true;
            }
            CHECK(published);
            CHECK(coord.is_published(0, 1));
            CHECK(coord.free_stage_slots() == 4u);
            CHECK(std::memcmp(buf.data(), golden.data(), 3 * 4096) == 0);
        }
    }

    // M1b: Fatal io_uring_enter error during poll_completions on blocked in-flight ops MUST synthesize
    //      error completions (-EIO) into fallback_completions_, reset async_inflight_ to 0, never hang,
    //      and let PieceIoCoordinator recover all stage slots!
    {
        int pfd[2] = {-1, -1};
        CHECK(::pipe(pfd) == 0);
        std::vector<uint8_t> buf(2 * 1024, 0); // outlives reader
        {
            ink::AsyncBlockReader reader(8, true);
            if (reader.has_io_uring()) {
                ink::tier::PieceIoCoordinator coord(4, 2, 1);
                CHECK(coord.enqueue_expert(1, 7, 2, 1024, ink::tier::PieceIoCoordinator::Priority::Demand));
                ink::tier::PieceIoCoordinator::PieceTask t0{}, t1{};
                CHECK(coord.dispatch_next(t0));
                CHECK(coord.dispatch_next(t1));
                CHECK(coord.free_stage_slots() == 2u);

                auto make_p = [&](const ink::tier::PieceIoCoordinator::PieceTask& t) {
                    return ink::tier::PieceIoCoordinator::make_expert_range(
                        t, pfd[0], 0, buf.data() + t.piece_offset, -1, -1);
                };
                CHECK(reader.submit_expert_range_async(make_p(t0), t0.op_gen));
                CHECK(reader.submit_expert_range_async(make_p(t1), t1.op_gen));
                CHECK(reader.async_inflight() == 2u);

                // Inject fatal EIO on GETEVENTS so poll_completions cannot reap from kernel
                reader.set_enter_hook_for_test([](int, unsigned, unsigned, unsigned) -> int {
                    errno = EIO;
                    return -1;
                });

                std::vector<ink::AsyncCompletion> done;
                const size_t n = reader.poll_completions(done, 1);
                CHECK(n == 2u);
                CHECK(done.size() == 2u);
                CHECK(reader.async_inflight() == 0u);
                CHECK(!reader.has_io_uring());
                for (const auto& c : done) {
                    CHECK(c.res == -EIO);
                    CHECK(!coord.on_piece_completed(c.user_data, c.res > 0));
                }
                CHECK(!coord.is_published(1, 7));
                CHECK(coord.free_stage_slots() == 4u);
                // Re-enqueue must succeed immediately after error recovery!
                CHECK(coord.enqueue_expert(1, 7, 2, 1024, ink::tier::PieceIoCoordinator::Priority::Demand));
            }
        }
        ::close(pfd[0]);
        ::close(pfd[1]);
    }
#endif

    ::close(fd);
    fs::remove(path);
#endif
    ++g_pass;
    std::printf("[PASS] test_spec16b_m1_m2_async_error_drain_and_fallback_fd\n");
    return 0;
}

static int test_spec16b_m3_m4_tail_clamping_and_speculative_isolation() {
#ifndef _WIN32
    using namespace ink::tier;
    namespace fs = std::filesystem;
    const std::string path = (fs::temp_directory_path() / ("wg_spec16_m3m4_" + std::to_string(::getpid()) + ".bin")).string();
    // Exact non-multiple of 32768 piece size: 70000 = 32768 + 32768 + 4464
    constexpr size_t kExpertBytes = 70000;
    constexpr size_t kPieceBytes = 32768;
    constexpr size_t kTailBytes = kExpertBytes - 2 * kPieceBytes; // 4464
    std::vector<uint8_t> golden(kExpertBytes);
    for (size_t i = 0; i < kExpertBytes; ++i) {
        golden[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu);
    }
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);

    // M3: Non-multiple-of-piece-size expert last piece MUST use actual_piece_bytes (4464), never read past EOF or overwrite canary!
    {
        ink::AsyncBlockReader reader(16, true);
        PieceIoCoordinator coord(8, 4, 2);
        CHECK(coord.enqueue_expert_bytes(0, 5, kExpertBytes, kPieceBytes, PieceIoCoordinator::Priority::Demand));
        // Buffer has 16 canary bytes immediately after kExpertBytes
        std::vector<uint8_t> dst(kExpertBytes + 16, 0xA5);
        std::vector<uint64_t> seen_offsets;
        std::vector<uint64_t> seen_sizes;
        size_t dispatched = 0;
        size_t spec_failures = 99;
        const auto stats = coord.dispatch_and_execute_batch<8>(
            dst.data(), dst.size(),
            [&](const PieceIoCoordinator::PieceTask& t,
                int& out_fd, uint64_t& out_off, size_t& out_dest, int& out_buf, int& out_fb) {
                seen_offsets.push_back(t.piece_offset);
                seen_sizes.push_back(t.bytes);
                out_fd = fd;
                out_off = t.piece_offset;
                out_dest = static_cast<size_t>(t.piece_offset);
                out_buf = -1;
                out_fb = fd;
            },
            reader.batch_transport(),
            &dispatched,
            &spec_failures);
        CHECK(dispatched == 3u);
        CHECK(spec_failures == 0u);
        CHECK(stats.file_bytes == kExpertBytes);
        CHECK((seen_offsets == std::vector<uint64_t>{0ULL, 32768ULL, 65536ULL}));
        CHECK((seen_sizes == std::vector<uint64_t>{kPieceBytes, kPieceBytes, kTailBytes}));
        CHECK(coord.is_published(0, 5));
        CHECK(coord.free_stage_slots() == 8u);
        CHECK(std::memcmp(dst.data(), golden.data(), kExpertBytes) == 0);
        for (size_t i = kExpertBytes; i < dst.size(); ++i) CHECK(dst[i] == 0xA5);

        // Verify exact byte accounting on DEMOTE for non-multiple-of-piece-size Predicted expert
        PieceIoCoordinator coord_dem(8, 4, 2);
        CHECK(coord_dem.enqueue_expert(2, 9, 3, kPieceBytes, PieceIoCoordinator::Priority::Predicted, kExpertBytes));
        PieceIoCoordinator::PieceTask p{};
        while (coord_dem.dispatch_next(p)) {
            (void)coord_dem.on_piece_completed(p.op_gen, true);
        }
        CHECK(coord_dem.is_published(2, 9));
        CHECK(coord_dem.stats().prefetch_useful_bytes == kExpertBytes);
        auto rep = coord_dem.settle_layer_routing(2, {1}); // unselected -> DEMOTE
        CHECK(rep.demotes == 1u);
        CHECK(coord_dem.stats().prefetch_useful_bytes == 0ULL);
        CHECK(coord_dem.stats().prefetch_wasted_bytes == kExpertBytes);
    }

    // M4a: Predicted/Background mapping & bounds/overlap failures MUST be isolated; Demand & valid Predicted succeed!
    {
        ink::AsyncBlockReader reader(16, true);
        PieceIoCoordinator coord(8, 4, 2);
        CHECK(coord.enqueue_expert(0, 0, 2, 4096, PieceIoCoordinator::Priority::Demand));    // valid Demand
        CHECK(coord.enqueue_expert(0, 1, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // bad fd=-1
        CHECK(coord.enqueue_expert(0, 2, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // overlaps Demand dst!
        CHECK(coord.enqueue_expert(0, 3, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // valid Predicted

        std::vector<uint8_t> dst(16384, 0);
        size_t dispatched = 0;
        size_t spec_failures = 0;
        const auto stats = coord.dispatch_and_execute_batch<8>(
            dst.data(), dst.size(),
            [&](const PieceIoCoordinator::PieceTask& t,
                int& out_fd, uint64_t& out_off, size_t& out_dest, int& out_buf, int& out_fb) {
                out_buf = -1;
                if (t.expert == 0) {
                    out_fd = fd; out_fb = fd;
                    out_off = t.piece_offset;
                    out_dest = static_cast<size_t>(t.piece_offset);
                } else if (t.expert == 1) {
                    out_fd = -1; out_fb = -1; // invalid fd -> isolated!
                    out_off = 0; out_dest = 8192;
                } else if (t.expert == 2) {
                    out_fd = fd; out_fb = fd;
                    out_off = 0; out_dest = 2048; // overlaps Demand [0..8192) -> isolated!
                } else {
                    out_fd = fd; out_fb = fd;
                    out_off = 8192; out_dest = 8192; // valid Predicted [8192..12288)
                }
            },
            reader.batch_transport(),
            &dispatched,
            &spec_failures);

        CHECK(dispatched == 5u);
        CHECK(spec_failures == 2u);
        CHECK(stats.file_bytes == 3u * 4096u);
        CHECK(coord.is_published(0, 0));
        CHECK(!coord.is_published(0, 1));
        CHECK(!coord.is_published(0, 2));
        CHECK(coord.is_published(0, 3));
        CHECK(coord.free_stage_slots() == 8u);
        CHECK(std::memcmp(dst.data(), golden.data(), 12288) == 0);
    }

    // M4b: Execution-time I/O failure on a Predicted piece (past EOF) MUST be isolated; Demand & valid Predicted succeed!
    {
        ink::AsyncBlockReader reader(16, true);
        PieceIoCoordinator coord(8, 4, 2);
        CHECK(coord.enqueue_expert(1, 0, 1, 4096, PieceIoCoordinator::Priority::Demand));    // valid Demand
        CHECK(coord.enqueue_expert(1, 1, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // past EOF -> fails at execute_batched!
        CHECK(coord.enqueue_expert(1, 2, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // valid Predicted

        std::vector<uint8_t> dst(16384, 0);
        size_t dispatched = 0;
        size_t spec_failures = 0;
        const auto stats = coord.dispatch_and_execute_batch<8>(
            dst.data(), dst.size(),
            [&](const PieceIoCoordinator::PieceTask& t,
                int& out_fd, uint64_t& out_off, size_t& out_dest, int& out_buf, int& out_fb) {
                out_fd = fd; out_fb = fd; out_buf = -1;
                if (t.expert == 0) {
                    out_off = 0; out_dest = 0;
                } else if (t.expert == 1) {
                    out_off = kExpertBytes + 4096; out_dest = 4096; // past EOF!
                } else {
                    out_off = 4096; out_dest = 8192;
                }
            },
            reader.batch_transport(),
            &dispatched,
            &spec_failures);

        CHECK(dispatched == 3u);
        CHECK(spec_failures == 1u);
        CHECK(stats.file_bytes == 2u * 4096u);
        CHECK(coord.is_published(1, 0));
        CHECK(!coord.is_published(1, 1));
        CHECK(coord.is_published(1, 2));
        CHECK(coord.free_stage_slots() == 8u);
        CHECK(std::memcmp(dst.data(), golden.data(), 4096) == 0);
        CHECK(std::memcmp(dst.data() + 8192, golden.data() + 4096, 4096) == 0);
        // Failed Predicted expert can be cleanly re-enqueued as Demand
        CHECK(coord.enqueue_expert(1, 1, 1, 4096, PieceIoCoordinator::Priority::Demand));
    }

    // M4c: Demand execution failure MUST throw, release all stage slots (including staged speculative), and allow retry!
    {
        ink::AsyncBlockReader reader(16, true);
        PieceIoCoordinator coord(8, 4, 2);
        CHECK(coord.enqueue_expert(2, 0, 1, 4096, PieceIoCoordinator::Priority::Demand));    // past EOF!
        CHECK(coord.enqueue_expert(2, 1, 1, 4096, PieceIoCoordinator::Priority::Predicted)); // staged alongside

        std::vector<uint8_t> dst(8192, 0);
        bool threw = false;
        try {
            (void)coord.dispatch_and_execute_batch<8>(
                dst.data(), dst.size(),
                [&](const PieceIoCoordinator::PieceTask& t,
                    int& out_fd, uint64_t& out_off, size_t& out_dest, int& out_buf, int& out_fb) {
                    out_fd = fd; out_fb = fd; out_buf = -1;
                    if (t.expert == 0) { out_off = kExpertBytes + 4096; out_dest = 0; }
                    else { out_off = 0; out_dest = 4096; }
                },
                reader.batch_transport());
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(!coord.is_published(2, 0));
        CHECK(coord.free_stage_slots() == 8u);
        CHECK(coord.enqueue_expert(2, 0, 1, 4096, PieceIoCoordinator::Priority::Demand));
    }

    ::close(fd);
    fs::remove(path);
#endif
    ++g_pass;
    std::printf("[PASS] test_spec16b_m3_m4_tail_clamping_and_speculative_isolation\n");
    return 0;
}

static int test_spec20a_q6_g64_certified_screen_exact_and_adversarial() {
    using namespace ink::screen;

    // 1. Portable IEEE-754 FP16 <-> FP32 bit conversion checks (normal, subnormal, tie-to-even, boundaries)
    CHECK(f32_to_f16_bits(0.0f) == 0x0000u);
    CHECK(f32_to_f16_bits(-0.0f) == 0x8000u);
    CHECK(f32_to_f16_bits(1.0f) == 0x3C00u);
    CHECK(f32_to_f16_bits(-2.0f) == 0xC000u);
    CHECK(f32_to_f16_bits(65504.0f) == 0x7BFFu);
    CHECK(f32_to_f16_bits(65520.0f) == 0x7C00u); // overflow -> +Inf
    CHECK(f16_bits_to_f32(0x3C00u) == 1.0f);
    CHECK(f16_bits_to_f32(0x7BFFu) == 65504.0f);
    CHECK(f16_bits_to_f32(0x0001u) == std::ldexp(1.0f, -24)); // smallest positive subnormal
    CHECK(f32_to_f16_bits(std::ldexp(1.0f, -24)) == 0x0001u);
    CHECK(f32_to_f16_bits(std::ldexp(1.0f, -25)) == 0x0000u); // exact tie to even (0)
    CHECK(f32_to_f16_bits(std::ldexp(3.0f, -25)) == 0x0002u); // exact tie to even (2 * 2^-24)
    CHECK(std::isnan(f16_bits_to_f32(f32_to_f16_bits(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(std::isinf(f16_bits_to_f32(f32_to_f16_bits(std::numeric_limits<float>::infinity()))));

    // 2. Direct quantize_row_q6_g64_certified extreme-scale Cauchy-Schwarz checks
    {
        constexpr int K = 256;
        constexpr int G = K / kQ6GroupSize;
        std::vector<float> w_ext(K, 0.0f);
        // Group 0: all zeros
        // Group 1: tiny subnormal-underflow weights (1e-9)
        for (int j = 64; j < 128; ++j) w_ext[j] = ((j & 1) ? 1.0f : -1.0f) * 1e-9f;
        // Group 2: huge overflow-saturation weights (3e6 > 31 * 65504 = 2.03e6)
        for (int j = 128; j < 192; ++j) w_ext[j] = ((j % 3) - 1) * 3.0e6f;
        // Group 3: single large outlier + small values
        for (int j = 192; j < 256; ++j) w_ext[j] = 0.001f * static_cast<float>(j - 224);
        w_ext[200] = 42.5f;

        std::vector<uint8_t> q6(q6_g64_row_bytes(K));
        std::vector<uint16_t> sc(G);
        float err = 0.0f;
        quantize_row_q6_g64_certified(w_ext.data(), K, q6.data(), sc.data(), err);
        CHECK(std::isfinite(err) && err > 0.0f);
        CHECK(sc[0] == 0x0000u); // all-zero group
        CHECK(sc[1] == 0x0001u); // clamped to smallest positive FP16 subnormal
        CHECK(sc[2] == 0x7BFFu); // clamped to max finite FP16

        std::vector<float> x(K);
        std::mt19937 rng_e(777);
        std::normal_distribution<float> nd_e(0.0f, 1.0f);
        double x_ss = 0.0;
        double exact_d = 0.0;
        for (int j = 0; j < K; ++j) {
            x[j] = nd_e(rng_e);
            x_ss += static_cast<double>(x[j]) * static_cast<double>(x[j]);
            exact_d += static_cast<double>(w_ext[j]) * static_cast<double>(x[j]);
        }
        const float yhat = dequant_dot_q6_g64_row(q6.data(), sc.data(), x.data(), K);
        const double bound = static_cast<double>(err) * std::sqrt(x_ss);
        CHECK(std::fabs(exact_d - static_cast<double>(yhat)) <= bound);

        // Non-finite input must fail closed (err = +inf, zeroed buffers)
        w_ext[130] = std::numeric_limits<float>::infinity();
        quantize_row_q6_g64_certified(w_ext.data(), K, q6.data(), sc.data(), err);
        CHECK(!std::isfinite(err));
        for (uint8_t b : q6) CHECK(b == 0u);
        for (uint16_t s : sc) CHECK(s == 0u);

        // Invalid K (not multiple of 64) must fail closed
        float err_badk = 0.0f;
        quantize_row_q6_g64_certified(w_ext.data(), 100, q6.data(), sc.data(), err_badk);
        CHECK(!std::isfinite(err_badk));
    }

    // 3. Full CertifiedLmHeadHost Q6_G64 (BF16 + FP32) exactness, adversarial ties, Top-K & fail-closed
    constexpr int V = 1024;
    constexpr int K = 256;
    std::mt19937 rng(20261214);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    std::vector<float> W(static_cast<size_t>(V) * K);
    std::vector<uint16_t> W_bf16(static_cast<size_t>(V) * K);
    auto f32_to_bf16_bits = [](float f) -> uint16_t {
        float r = round_f32_to_bf16_f32(f);
        uint32_t u = 0;
        std::memcpy(&u, &r, sizeof(uint32_t));
        return static_cast<uint16_t>(u >> 16);
    };
    for (size_t i = 0; i < W.size(); ++i) {
        W_bf16[i] = f32_to_bf16_bits(nd(rng));
        W[i] = bf16_bits_to_f32(W_bf16[i]);
    }

    // Identical tie pair (42 & 77) and ultra-tight adversarial gap pair (88 & 89)
    for (int j = 0; j < K; ++j) {
        W_bf16[static_cast<size_t>(77) * K + j] = W_bf16[static_cast<size_t>(42) * K + j];
        W[static_cast<size_t>(77) * K + j] = W[static_cast<size_t>(42) * K + j];
        W_bf16[static_cast<size_t>(89) * K + j] = W_bf16[static_cast<size_t>(88) * K + j];
        W[static_cast<size_t>(89) * K + j] = W[static_cast<size_t>(88) * K + j];
    }
    W[static_cast<size_t>(89) * K + 0] += 1e-5f;

    CertifiedLmHeadHost screen_bf16;
    screen_bf16.build_from_bf16_q6_g64(W_bf16.data(), V, K, 256);
    CHECK(screen_bf16.screen_bits() == 6);

    CertifiedLmHeadHost screen_f32;
    screen_f32.build_from_f32_q6_g64(W.data(), V, K, 256);
    CHECK(screen_f32.screen_bits() == 6);

    auto exact_dot_bf16 = [&](const float* x) {
        return [&, x](int r) -> float {
            const uint16_t* wr = W_bf16.data() + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc = std::fma(bf16_bits_to_f32(wr[j]), x[j], acc);
            return acc;
        };
    };
    auto exact_dot_f32 = [&](const float* x) {
        return [&, x](int r) -> float {
            const float* wr = W.data() + static_cast<size_t>(r) * K;
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) acc = std::fma(wr[j], x[j], acc);
            return acc;
        };
    };

    int early1_hits = 0;
    for (int tc = 0; tc < 40; ++tc) {
        std::vector<float> x(K);
        if (tc == 0) {
            for (int j = 0; j < K; ++j) x[j] = bf16_bits_to_f32(W_bf16[static_cast<size_t>(42) * K + j]) * 80.0f;
        } else if (tc == 1) {
            for (int j = 0; j < K; ++j) x[j] = -std::fabs(bf16_bits_to_f32(W_bf16[static_cast<size_t>(10) * K + j])) * 50.0f;
        } else {
            const int target = (tc * 37) % V;
            const float alpha = (tc % 3 == 0) ? 25.0f : 3.0f;
            for (int j = 0; j < K; ++j) {
                x[j] = alpha * bf16_bits_to_f32(W_bf16[static_cast<size_t>(target) * K + j]) + 0.5f * nd(rng);
            }
        }

        for (bool bf16_mode : {false, true}) {
            auto dot_fn = exact_dot_bf16(x.data());
            float best_v = -std::numeric_limits<float>::infinity();
            int32_t oracle_id = 0;
            for (int r = 0; r < V; ++r) {
                float v = dot_fn(r);
                if (bf16_mode) v = round_f32_to_bf16_f32(v);
                if (r == 0 || v > best_v) { best_v = v; oracle_id = r; }
            }
            int surv = 0;
            bool fb = false;
            int32_t got_id = screen_bf16.greedy_argmax(x.data(), dot_fn, bf16_mode, &surv, &fb);
            CHECK(got_id == oracle_id);
            if (tc == 0) CHECK(got_id == 42);
            if (surv == 1 && !fb) ++early1_hits;
        }
    }
    CHECK(early1_hits > 0);
    CHECK(screen_bf16.stats().prune_pct() > 90.0);

    // Adversarial ultra-tight 1e-5 gap (row 89 beats row 88 by 1e-5 in FP32)
    std::vector<float> x_gap(K, 0.0f);
    for (int j = 0; j < K; ++j) x_gap[j] = W[static_cast<size_t>(88) * K + j] * 50.0f;
    x_gap[0] = 1.0f;
    auto dot_gap = exact_dot_f32(x_gap.data());
    CHECK(dot_gap(89) > dot_gap(88));
    float best_gv = -std::numeric_limits<float>::infinity();
    int32_t best_gi = 0;
    for (int r = 0; r < V; ++r) {
        float v = dot_gap(r);
        if (r == 0 || v > best_gv) { best_gv = v; best_gi = r; }
    }
    CHECK(screen_f32.greedy_argmax(x_gap.data(), dot_gap, false) == best_gi);

    // Top-K exact certification under Q6_G64
    std::vector<float> x_topk(K);
    for (int j = 0; j < K; ++j) x_topk[j] = 15.0f * bf16_bits_to_f32(W_bf16[static_cast<size_t>(123) * K + j]) + 0.2f * nd(rng);
    for (int k_top : {1, 5, 16}) {
        auto dot_fn = exact_dot_bf16(x_topk.data());
        std::vector<std::pair<float, int32_t>> oracle(V);
        for (int r = 0; r < V; ++r) oracle[r] = {dot_fn(r), r};
        std::partial_sort(oracle.begin(), oracle.begin() + k_top, oracle.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        oracle.resize(k_top);
        auto got = screen_bf16.exact_topk(x_topk.data(), k_top, dot_fn, false);
        CHECK(static_cast<int>(got.size()) == k_top);
        for (int i = 0; i < k_top; ++i) {
            CHECK(got[i].second == oracle[i].second);
            CHECK(got[i].first == oracle[i].first);
        }
    }

    // Non-multiple-of-64 K falls back cleanly to Q8 in CertifiedLmHeadHost
    {
        constexpr int K_odd = 96;
        std::vector<uint16_t> W_odd(static_cast<size_t>(64) * K_odd, 0x3F80u);
        CertifiedLmHeadHost screen_odd;
        screen_odd.build_from_bf16_q6_g64(W_odd.data(), 64, K_odd, 32);
        CHECK(screen_odd.screen_bits() == 8);
    }

    // Fail-closed on NaN activation & NaN weight row under Q6_G64
    {
        std::vector<float> x_nan(K, 1.0f);
        x_nan[17] = std::numeric_limits<float>::quiet_NaN();
        bool fb = false;
        (void)screen_bf16.greedy_argmax(x_nan.data(), exact_dot_bf16(x_nan.data()), false, nullptr, &fb);
        CHECK(fb == true);

        std::vector<uint16_t> W_nan = W_bf16;
        W_nan[static_cast<size_t>(7) * K + 19] = 0x7FC0u; // BF16 qNaN
        CertifiedLmHeadHost sn;
        sn.build_from_bf16_q6_g64(W_nan.data(), V, K, 256);
        CHECK(sn.screen_bits() == 6);
        CHECK(!std::isfinite(sn.err_l2()[7]));
        bool fb_w = false;
        (void)sn.greedy_argmax(x_topk.data(), [&](int r) { return r == 123 ? 10.0f : 0.0f; }, false, nullptr, &fb_w);
        CHECK(fb_w == true);
    }

    ++g_pass;
    std::printf("[PASS] test_spec20a_q6_g64_certified_screen_exact_and_adversarial (early1=%d, prune=%.2f%%)\n",
                early1_hits, screen_bf16.stats().prune_pct());
    return 0;
}

static int test_spec20c_certified_sampled_distribution_exact() {
    using namespace ink::screen;
    std::mt19937 rng(20261215);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    constexpr int V = 2048;
    std::vector<float> logits(V);
    for (int i = 0; i < V; ++i) logits[i] = round_f32_to_bf16_f32(nd(rng));
    // Sharp peak + realistic top-20 tail
    logits[42] = 20.5f;
    logits[100] = 19.75f;
    logits[777] = 19.25f;
    logits[1234] = 18.5f;
    for (int k = 0; k < 25; ++k) logits[200 + k] = 16.0f - 0.15f * static_cast<float>(k);

    auto check_case = [&](float temp, float top_p, int top_k, float min_p,
                          int32_t bias_tok, float bias_val,
                          const std::vector<std::pair<int32_t, float>>* dry,
                          float cutoff_logit, double pruned_mass_ub) -> int {
        auto ref_dist = ink::build_filtered_distribution(
            logits.data(), V, temp, top_p, 0.0f, bias_tok, bias_val, top_k, min_p, dry);
        std::vector<int32_t> s_ids;
        std::vector<float> s_vals;
        for (int i = 0; i < V; ++i) {
            if (logits[i] >= cutoff_logit || (bias_tok >= 0 && i == bias_tok)) {
                s_ids.push_back(i);
                s_vals.push_back(logits[i]);
            }
        }
        bool ok = false;
        auto got_dist = build_filtered_distribution_from_survivors(
            s_ids.data(), s_vals.data(), static_cast<int>(s_ids.size()),
            V, temp, top_p, top_k, min_p, bias_tok, bias_val, dry, pruned_mass_ub, ok);
        CHECK(ok);
        CHECK(got_dist.size() == ref_dist.size());
        for (size_t i = 0; i < ref_dist.size(); ++i) {
            CHECK(got_dist[i].second == ref_dist[i].second);
            CHECK(std::fabs(got_dist[i].first - ref_dist[i].first) < 1e-14);
        }
        std::mt19937 r1(999), r2(999);
        for (int draw = 0; draw < 16; ++draw) {
            CHECK(ink::sample_from_distribution(got_dist, r1) == ink::sample_from_distribution(ref_dist, r2));
        }
        return 0;
    };

    // 1. Low-temp coding regime: temp=0.20, top_k=20, top_p=0.95
    if (check_case(0.20f, 0.95f, 20, 0.0f, -1, 0.0f, nullptr, 12.0f, 0.0) != 0) return 1;
    // 2. Qwen4 default regime: temp=0.70, top_k=20, top_p=0.80
    if (check_case(0.70f, 0.80f, 20, 0.0f, -1, 0.0f, nullptr, 12.0f, 0.0) != 0) return 1;
    // 3. Min-P regime: temp=0.60, top_k=0, min_p=0.05, top_p=0.95
    if (check_case(0.60f, 0.95f, 0, 0.05f, -1, 0.0f, nullptr, 15.0f, 0.0) != 0) return 1;
    // 4. Tail-mass regime: temp=0.20, top_k=0, min_p=0.0, top_p=0.95
    if (check_case(0.20f, 0.95f, 0, 0.0f, -1, 0.0f, nullptr, 16.0f, 1e-7) != 0) return 1;
    // 5. Thinking bias + DRY penalties combined with top_k=20
    std::vector<std::pair<int32_t, float>> dry = {{42, 4.0f}, {100, 1.5f}};
    if (check_case(0.50f, 0.90f, 20, 0.0f, 999, 15.0f, &dry, 12.0f, 0.0) != 0) return 1;

    // 6. Fail-closed checks:
    {
        int32_t ids[3] = {42, 100, 777};
        float vals[3] = {20.5f, 19.75f, 19.25f};
        bool ok = true;
        // 6a. Tail-mass certificate fails when pruned_mass_ub can shift top_p cutoff
        auto d_fail = build_filtered_distribution_from_survivors(
            ids, vals, 3, V, 0.5f, 0.80f, 0, 0.0f, -1, 0.0f, nullptr, 5.0, ok);
        CHECK(!ok && d_fail.empty());
        // 6b. Pure temp sampling without top_k/min_p/top_p fails closed
        ok = true;
        (void)build_filtered_distribution_from_survivors(
            ids, vals, 3, V, 0.7f, 1.0f, 0, 0.0f, -1, 0.0f, nullptr, 0.0, ok);
        CHECK(!ok);
        // 6c. Missing bias_tok fails closed
        ok = true;
        (void)build_filtered_distribution_from_survivors(
            ids, vals, 3, V, 0.5f, 0.9f, 2, 0.0f, 555, 2.0f, nullptr, 0.0, ok);
        CHECK(!ok);
        // 6d. Fewer survivors than top_k fails closed when not tail-tightened
        ok = true;
        (void)build_filtered_distribution_from_survivors(
            ids, vals, 3, V, 0.5f, 0.9f, 20, 0.0f, -1, 0.0f, nullptr, 0.0, ok);
        CHECK(!ok);
        // 6e. Tail-tightened top_k=20 + top_p=0.95 with only 3 survivors >= tail_tau succeeds bit-exact!
        {
            auto ref_tt = ink::build_filtered_distribution(
                logits.data(), V, 0.20f, 0.95f, 0.0f, -1, 0.0f, 20, 0.0f, nullptr);
            int32_t tt_ids[4] = {42, 100, 777, 1234};
            float tt_vals[4] = {20.5f, 19.75f, 19.25f, 18.5f};
            bool ok_tt = false;
            auto got_tt = build_filtered_distribution_from_survivors(
                tt_ids, tt_vals, 4, V, 0.20f, 0.95f, 20, 0.0f, -1, 0.0f, nullptr, 1e-7, ok_tt, true, 16.5f);
            CHECK(ok_tt && got_tt.size() == ref_tt.size());
            for (size_t i = 0; i < ref_tt.size(); ++i) {
                CHECK(got_tt[i].second == ref_tt[i].second);
                CHECK(std::fabs(got_tt[i].first - ref_tt[i].first) < 1e-14);
            }
            // If a DRY penalty drags a kept top_p survivor below tail_tau -> must fail closed!
            // Use temp=1.0 so top_p=0.95 requires multiple tokens including the penalized one.
            std::vector<std::pair<int32_t, float>> dry_drop = {{100, 2.0f}};
            bool ok_drop = true;
            (void)build_filtered_distribution_from_survivors(
                tt_ids, tt_vals, 4, V, 1.0f, 0.95f, 20, 0.0f, -1, 0.0f, &dry_drop, 1e-7, ok_drop, true, 18.8f);
            CHECK(!ok_drop);
        }
        // 6f. Regression H1: sc == top_k must still sort descending like full-vocab top_k < V
        {
            int32_t k2_ids[2] = {10, 20};
            float k2_vals[2] = {1.0f, 5.0f}; // id 20 has higher logit than id 10
            bool ok_k2 = false;
            auto got_k2 = build_filtered_distribution_from_survivors(
                k2_ids, k2_vals, 2, V, 1.0f, 1.0f, 2, 0.0f, -1, 0.0f, nullptr, 0.0, ok_k2);
            CHECK(ok_k2 && got_k2.size() == 2 && got_k2[0].second == 20 && got_k2[1].second == 10);
        }
        // 6g. Regression H2: tail-mass exhaustion without reaching top_p must fail closed
        {
            int32_t s1_id[1] = {42};
            float s1_val[1] = {0.0f};
            bool ok_ex = true;
            const float almost_one = std::nextafter(1.0f, 0.0f);
            auto d_ex = build_filtered_distribution_from_survivors(
                s1_id, s1_val, 1, 1024, 1.0f, almost_one, 0, 0.0f, -1, 0.0f, nullptr, 1e-6, ok_ex);
            CHECK(!ok_ex && d_ex.empty());
        }
        // 6h. Regression R2-H1: razor-thin FP64 top_p boundary (within 4*gamma64(V)) must fail closed
        {
            int32_t b_ids[2] = {1, 2};
            float b_vals[2] = {10.0f, 10.0f}; // equal weights 0.5 / 0.5 -> cum[0] = 0.5 exactly
            bool ok_razor = true;
            // top_p = 0.5 exactly sits on the FP64 boundary: sum_lo -> cut=1, sum_hi -> cut=2 => must fail closed!
            auto d_rz = build_filtered_distribution_from_survivors(
                b_ids, b_vals, 2, 248044, 1.0f, 0.5f, 0, 0.0f, -1, 0.0f, nullptr, 0.0, ok_razor);
            CHECK(!ok_razor && d_rz.empty());
        }
    }

    ++g_pass;
    std::printf("[PASS] test_spec20c_certified_sampled_distribution_exact (top_k, min_p, tail-mass, bias+DRY, fail-closed)\n");
    return 0;
}

int main() {
    if (test_spec16a_certified_screen_exact_and_adversarial() != 0) return 1;
    if (test_spec20a_q6_g64_certified_screen_exact_and_adversarial() != 0) return 1;
    if (test_spec20c_certified_sampled_distribution_exact() != 0) return 1;
    if (test_spec16b_async_io_fixed_buffers_and_nonblocking() != 0) return 1;
    if (test_spec16b_piece_coordinator_and_belady_demote() != 0) return 1;
    if (test_spec16b_m1_m2_async_error_drain_and_fallback_fd() != 0) return 1;
    if (test_spec16b_m3_m4_tail_clamping_and_speculative_isolation() != 0) return 1;
    std::printf("SPEC-16 host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
