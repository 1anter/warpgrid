// SPEC-16 Host Unit & Stress Tests (NO_CUDA=1 + ASan/UBSan portable C++20).
// Covers SPEC-16A (CertifiedLmHeadHost Cauchy-Schwarz/Higham/BF16/Top-K/fail-closed)
// and SPEC-16B (AsyncBlockReader IORING_OP_READ_FIXED + async submit/poll,
// PieceIoCoordinator 3-queue priority & 6-state settlement, BeladyPinPolicy::demote).

#include "async_io.hpp"
#include "certified_lm_head.hpp"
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

int main() {
    if (test_spec16a_certified_screen_exact_and_adversarial() != 0) return 1;
    if (test_spec16b_async_io_fixed_buffers_and_nonblocking() != 0) return 1;
    if (test_spec16b_piece_coordinator_and_belady_demote() != 0) return 1;
    std::printf("SPEC-16 host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
