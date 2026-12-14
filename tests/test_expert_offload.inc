#include "async_io.hpp"
#include "cold_moe_cache.hpp"
#include "expert_offload.hpp"
#include "predictive_tier_orchestrator.hpp"
#include "safetensors.hpp"
#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>

template<class Fn>
static bool offload_throws(Fn fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

static void test_expert_read_slices_and_packed_records() {
    const std::array<uint8_t, 12> input{4, 8, 2, 1, 3, 5, 7, 9, 11, 13, 12, 6};
    const auto path = std::filesystem::temp_directory_path() /
        ("wg_offload_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    {
        std::ofstream file(path, std::ios::binary);
        const std::string h = R"({"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[4],"data_offsets":[8,12]}})";
        uint64_t n = h.size();
        file.write(reinterpret_cast<const char*>(&n), sizeof(n));
        file.write(h.data(), h.size());
        file.write(reinterpret_cast<const char*>(input.data()), input.size());
    }
    SafetensorsFile st;
    st.open(path.string());
    std::array<uint8_t, 18> out{};
    ink::ExpertReadBatch<6> batch(out.data(), out.size());
    batch.tensor(st, "a", 4, 0, 4);
    batch.tensor(st, "b", 0, 6, 4);
    batch.mapped(input.data(), input.size(), 2, 10, 2);
    batch.tensor(st, "b", 0, 12, 4);
    batch.tensor(st, "b", 0, 12, 4);
    batch.tensor(st, "", 0, 16, 0);
    const auto stats = batch.execute();
    EXPECT_EQ(stats.file_bytes, 8u);
    EXPECT_EQ(stats.mapped_bytes, 2u);
    EXPECT_EQ(stats.reused_bytes, 4u);
    const std::array<uint8_t, 18> expected{3,5,7,9,0,0,11,13,12,6,2,1,11,13,12,6,0,0};
    EXPECT_TRUE(out == expected);
    auto rs = st.resolve("a");
    ink::ExpertReadBatch<1> packed(out.data(), out.size());
    packed.file(rs.fd, rs.file_offset, 0, input.size());
    EXPECT_EQ(packed.execute().file_bytes, input.size());
    EXPECT_TRUE(std::equal(input.begin(), input.end(), out.begin()));
    ink::ExpertReadBatch<1> truncated(out.data(), out.size());
    truncated.file(rs.fd, rs.file_offset, 0, input.size()+1);
    EXPECT_TRUE(offload_throws([&]{ truncated.execute(); }));
    EXPECT_TRUE(offload_throws([&]{ batch.tensor(st, "a", SIZE_MAX, 0, 2); }));
}

static void test_expert_read_bounds_and_failure() {
    uint8_t in[8]{1,2,3,4,5,6,7,8}, out[8]{};
    ink::ExpertReadBatch<2> batch(out, sizeof(out));
    EXPECT_TRUE(offload_throws([&]{ batch.file(1, INT64_MAX, 0, 2); }));
    EXPECT_TRUE(offload_throws([&]{ batch.file(-1, 0, 0, 2); }));
    EXPECT_TRUE(offload_throws([&]{ batch.mapped(in, 8, 0, SIZE_MAX, 1); }));
    EXPECT_TRUE(offload_throws([&]{ batch.mapped(in, 8, 7, 0, 2); }));
    batch.mapped(in, 8, 0, 0, 3);
    EXPECT_TRUE(offload_throws([&]{ batch.mapped(in, 8, 5, 2, 3); }));
    batch.file(2, 7, 3, 3);
    EXPECT_TRUE(offload_throws([&]{ batch.mapped(in, 8, 0, 6, 1); }));
    EXPECT_EQ(out[0], 0);
    size_t calls = 0;
    batch.execute([&](int fd, uint64_t offset, uint8_t* dst, size_t len) -> size_t {
        if (fd != 2 || offset != 7 + calls || len != 3 - calls) throw std::runtime_error("wrong range");
        *dst = in[3+calls++];
        return 1;
    });
    EXPECT_EQ(calls, 3u);
    EXPECT_TRUE(std::equal(in, in+6, out));
    EXPECT_TRUE(offload_throws([&]{ batch.execute([](int,uint64_t,uint8_t*,size_t){ return 0; }); }));
}

static void test_expert_pool_limits_and_protection() {
    EXPECT_EQ(ink::expert_slot_count(8192, 1024, 6), 6);
    EXPECT_EQ(ink::expert_slot_count(4095, 1024, 8), 3);
    EXPECT_EQ(ink::expert_slot_count(SIZE_MAX, 1, 16), 16);
    EXPECT_EQ(ink::expert_slot_count(1, 2, 8), 0);
    EXPECT_EQ(ink::expert_slot_count(1, 0, 8), 0);
    EXPECT_EQ(ink::expert_slot_count(1.25, .25, 8), 5);
    int owner[]{2,3,4};
    uint64_t stamp[]{9,7,5};
    uint32_t freq[]{1,2,4};
    auto victim = [&](uint64_t fence) {
        return ink::expert_victim(3, [&](int s){ return owner[s] < 0; },
            [&](int s){ return stamp[s] <= fence; }, [&](int s){ return freq[s]; },
            [&](int s){ return stamp[s]; });
    };
    EXPECT_EQ(victim(4), -1);
    EXPECT_EQ(victim(7), 1);
    freq[2] = 2;
    EXPECT_EQ(victim(7), 2);
    owner[0] = -1;
    EXPECT_EQ(victim(4), 0);
}

static void test_expert_pipeline_completion_and_recovery() {
    ink::ExpertReadQueue<2> queue;
    std::array<int,2> slots{-1,-1};
    std::vector<int> order;
    auto read = [&](size_t i, size_t s) {
        if (slots[s] != -1) throw std::runtime_error("premature reuse");
        slots[s] = int(i);
    };
    auto consume = [&](size_t i, size_t s) {
        if (slots[s] != int(i)) throw std::runtime_error("wrong slot");
        order.push_back(slots[s]);
        slots[s] = -1;
    };
    queue.pipeline(1,read,consume);
    queue.start(1);
    queue.pipeline(5,read,consume);
    EXPECT_TRUE((order == std::vector<int>{0,0,1,2,3,4}));
    EXPECT_TRUE(offload_throws([&]{ queue.submit(2, []{}); }));
    EXPECT_TRUE(offload_throws([&]{ queue.wait(-1); }));
    EXPECT_TRUE(offload_throws([&]{
        queue.pipeline(4, [](size_t i,size_t){ if (i==1) throw std::runtime_error("read failed"); },
                       [](size_t,size_t){});
    }));
    EXPECT_TRUE(offload_throws([&]{
        queue.pipeline(4, read, [](size_t,size_t){ throw std::runtime_error("cancel"); });
    }));
    slots.fill(-1);
    queue.pipeline(3,read,consume);
    EXPECT_EQ(order.size(), 9u);
    queue.submit(0, []{ throw std::runtime_error("pending slot0 failure"); });
    EXPECT_TRUE(offload_throws([&]{ queue.pipeline(1, read, consume); }));
    slots.fill(-1);
    queue.pipeline(1, read, consume);
    EXPECT_EQ(order.size(), 10u);
    queue.shutdown();

    ink::ExpertReadQueue<3> q3;
    q3.start(1);
    q3.submit(2, [] { throw std::runtime_error("unrelated slot2 failure"); });
    EXPECT_TRUE(offload_throws([&] {
        q3.pipeline(2, [](size_t, size_t) {}, [](size_t, size_t) { throw std::runtime_error("cancel"); });
    }));
    EXPECT_TRUE(offload_throws([&] { q3.wait(2); }));
    q3.shutdown();
}

static void test_expert_slot_failed_replacement() {
    ink::ExpertReadQueue<1> queue;
    queue.start(1);
    int owner = -1;
    int payload = 0;
    ink::replace_expert_slot(owner, 10, [&] {
        queue.submit(0, [] { throw std::runtime_error("unawaited read failure"); });
    });
    EXPECT_EQ(owner, 10);
    EXPECT_TRUE(offload_throws([&] {
        ink::replace_expert_slot(owner, 11, [&] {
            queue.submit(0, [&] { payload = 11; });
        });
    }));
    EXPECT_EQ(owner, -1);
    queue.wait(0);
    EXPECT_EQ(payload, 0);
    ink::replace_expert_slot(owner, 12, [&] {
        queue.submit(0, [&] { payload = 12; });
    });
    queue.wait(0);
    EXPECT_EQ(owner, payload);
    EXPECT_EQ(payload, 12);
    EXPECT_TRUE(offload_throws([&] {
        ink::replace_expert_slot(owner, 13, [&] {
            payload = -1;
            throw std::runtime_error("partial fill");
        });
    }));
    EXPECT_EQ(owner, -1);
    ink::IndexedMinHeapVictimSelector heap;
    heap.init(1);
    const int victim = heap.acquire_free_slot();
    EXPECT_TRUE(offload_throws([&] {
        ink::replace_expert_slot(owner, 14, [] { throw std::runtime_error("failed read"); },
                                 [&] { heap.release_slot(victim); });
    }));
    EXPECT_EQ(owner, -1);
    EXPECT_EQ(heap.free_count(), 1);
    EXPECT_EQ(heap.acquire_free_slot(), victim);
}

static void test_expert_read_batched_short_unsupported_cancel_fallback() {
    const std::array<uint8_t, 12> input{4, 8, 2, 1, 3, 5, 7, 9, 11, 13, 12, 6};
    const auto path = std::filesystem::temp_directory_path() /
        ("wg_offload_batched_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{path};
    {
        std::ofstream file(path, std::ios::binary);
        const std::string h = R"({"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[4],"data_offsets":[8,12]}})";
        uint64_t n = h.size();
        file.write(reinterpret_cast<const char*>(&n), sizeof(n));
        file.write(h.data(), h.size());
        file.write(reinterpret_cast<const char*>(input.data()), input.size());
    }
    SafetensorsFile st;
    st.open(path.string());

    // 1. Deduplication & bounds checks strictly above transport + short completions + fallback
    std::array<uint8_t, 18> out{};
    ink::ExpertReadBatch<6> batch(out.data(), out.size());
    batch.tensor(st, "a", 4, 0, 4);   // distinct file range 0: bytes {3,5,7,9}
    batch.tensor(st, "b", 0, 6, 4);   // distinct file range 1: bytes {11,13,12,6}
    batch.mapped(input.data(), input.size(), 2, 10, 2); // mapped: {2,1}
    batch.tensor(st, "b", 0, 12, 4);  // reused from range 1
    batch.tensor(st, "b", 0, 12, 4);  // idempotent duplicate -> dropped
    batch.tensor(st, "", 0, 16, 0);   // zero-length -> ignored
    const std::array<uint8_t, 18> expected{3,5,7,9,0,0,11,13,12,6,2,1,11,13,12,6,0,0};

    // 1a. Short completion in batched transport (2 of 4 bytes on range 0, 1 of 4 on range 1),
    // completed by multi-step short-read fallback.
    size_t transport_ranges_seen = 0;
    size_t fallback_calls = 0;
    const auto rs_a = st.resolve("a");
    const auto rs_b = st.resolve("b");
    auto mock_fallback = [&](int fd, uint64_t offset, uint8_t* dst, size_t len) -> size_t {
        ++fallback_calls;
        if (fd == rs_a.fd && offset >= uint64_t(rs_a.file_offset) &&
            offset < uint64_t(rs_a.file_offset) + 8) {
            const size_t rel = size_t(offset - uint64_t(rs_a.file_offset));
            *dst = input[rel];
            return 1; // force 1-byte short fallback reads too
        }
        if (fd == rs_b.fd && offset >= uint64_t(rs_b.file_offset) &&
            offset < uint64_t(rs_b.file_offset) + 4) {
            const size_t rel = size_t(offset - uint64_t(rs_b.file_offset));
            *dst = input[8 + rel];
            return 1;
        }
        (void)len;
        throw std::runtime_error("unexpected fallback range");
    };
    const auto st_short = batch.execute_batched(
        [&](const ink::ExpertFileRange* ranges, size_t count, int64_t* results) -> bool {
            transport_ranges_seen = count;
            if (count != 2u) throw std::runtime_error("expected 2 deduped ranges");
            ranges[0].dst[0] = input[4];
            ranges[0].dst[1] = input[5];
            results[0] = 2; // short completion (2 / 4)
            ranges[1].dst[0] = input[8];
            results[1] = 1; // short completion (1 / 4)
            return true;
        },
        mock_fallback);
    EXPECT_EQ(transport_ranges_seen, 2u);
    EXPECT_EQ(fallback_calls, 5u); // 2 remaining for range 0 + 3 remaining for range 1
    EXPECT_EQ(st_short.file_bytes, 8u);
    EXPECT_EQ(st_short.mapped_bytes, 2u);
    EXPECT_EQ(st_short.reused_bytes, 4u);
    EXPECT_TRUE(out == expected);

    // 2. Unsupported kernel (transport returns false, AND per-range -ENOSYS / -EPERM) -> seamless fallback
    out.fill(0);
    fallback_calls = 0;
    const auto st_unavail = batch.execute_batched(
        [](const ink::ExpertFileRange*, size_t, int64_t*) -> bool { return false; },
        mock_fallback);
    EXPECT_EQ(fallback_calls, 8u);
    EXPECT_EQ(st_unavail.file_bytes, 8u);
    EXPECT_TRUE(out == expected);

    out.fill(0);
    fallback_calls = 0;
    const auto st_enosys = batch.execute_batched(
        [](const ink::ExpertFileRange*, size_t count, int64_t* results) -> bool {
            if (count != 2u) throw std::runtime_error("expected 2 ranges");
            results[0] = -ENOSYS;
            results[1] = -EPERM;
            return true;
        },
        mock_fallback);
    EXPECT_EQ(fallback_calls, 8u);
    EXPECT_EQ(st_enosys.file_bytes, 8u);
    EXPECT_TRUE(out == expected);

    // 3. Cancellation (-ECANCELED) throws std::system_error(ECANCELED), skips fallback EVEN when
    //    an earlier range had a short completion (L1 pre-scan), and leaves slot owner == -1
    int owner = 77;
    fallback_calls = 0;
    bool caught_cancel = false;
    try {
        ink::replace_expert_slot(owner, 88, [&] {
            (void)batch.execute_batched(
                [](const ink::ExpertFileRange*, size_t count, int64_t* results) -> bool {
                    if (count != 2u) throw std::runtime_error("expected 2 ranges");
                    results[0] = 2; // short completion on earlier range must NOT trigger fallback!
                    results[1] = -ECANCELED;
                    return true;
                },
                mock_fallback);
        });
    } catch (const std::system_error& e) {
        caught_cancel = (e.code().value() == ECANCELED);
    }
    EXPECT_TRUE(caught_cancel);
    EXPECT_EQ(fallback_calls, 0u);
    EXPECT_EQ(owner, -1);

    // 4. Buggy transport completions (0-byte EOF or oversized > size) throw runtime_error
    EXPECT_TRUE(offload_throws([&] {
        (void)batch.execute_batched(
            [](const ink::ExpertFileRange*, size_t, int64_t* results) -> bool {
                results[0] = 0;
                results[1] = 4;
                return true;
            },
            mock_fallback);
    }));
    EXPECT_TRUE(offload_throws([&] {
        (void)batch.execute_batched(
            [](const ink::ExpertFileRange*, size_t, int64_t* results) -> bool {
                results[0] = 999;
                results[1] = 4;
                return true;
            },
            mock_fallback);
    }));

    // 5. Real AsyncBlockReader (io_uring if supported by kernel, and forced pread fallback) + cooperative cancel
    {
        out.fill(0);
        ink::AsyncBlockReader reader_uring(16, true);
        const auto s1 = batch.execute_batched(reader_uring.batch_transport());
        EXPECT_EQ(s1.file_bytes, 8u);
        EXPECT_EQ(s1.mapped_bytes, 2u);
        EXPECT_EQ(s1.reused_bytes, 4u);
        EXPECT_TRUE(out == expected);

        out.fill(0);
        ink::AsyncBlockReader reader_fb(16, false);
        EXPECT_TRUE(!reader_fb.has_io_uring());
        EXPECT_EQ(reader_fb.effective_io_path(), "pread_fallback");
        const auto s2 = batch.execute_batched(reader_fb.batch_transport());
        EXPECT_EQ(s2.file_bytes, 8u);
        EXPECT_TRUE(out == expected);

        std::atomic<bool> cancel_flag{true};
        bool caught_async_cancel = false;
        try {
            (void)batch.execute_batched(reader_uring.batch_transport(&cancel_flag));
        } catch (const std::system_error& e) {
            caught_async_cancel = (e.code().value() == ECANCELED);
        }
        EXPECT_TRUE(caught_async_cancel);

        // 5b. Multi-chunk io_uring execution (QD=2 with 6 distinct ranges -> 3 chunks)
        std::array<uint8_t, 12> multi_out{};
        ink::ExpertReadBatch<6> multi_batch(multi_out.data(), multi_out.size());
        for (size_t i = 0; i < 6; ++i) {
            multi_batch.file(rs_a.fd, uint64_t(rs_a.file_offset) + i * 2u, i * 2u, 2u);
        }
        ink::AsyncBlockReader reader_qd2(2, true);
        const auto s_multi = multi_batch.execute_batched(reader_qd2.batch_transport());
        EXPECT_EQ(s_multi.file_bytes, 12u);
        EXPECT_TRUE(multi_out == input);

        // 5c. Multi-chunk & in-flight cancellation: submit chunks through QD=1 ring while a
        //     concurrent cancel flips mid-batch (and verify safe drain with zero destination UAF)
        {
            std::atomic<bool> mid_cancel{false};
            std::atomic<size_t> chunks_done{0};
            auto multi_cancel_transport = [&](const ink::ExpertFileRange* ranges, size_t count, int64_t* results) -> bool {
                // Execute first chunk of 2 via real reader_qd2, then flip cancel for remaining ranges
                if (count <= 2) return reader_qd2.submit_expert_ranges(ranges, count, results, &mid_cancel);
                const bool r0 = reader_qd2.submit_expert_ranges(ranges, 2, results, &mid_cancel);
                if (!r0) {
                    // On non-Linux (macOS/Windows) without io_uring, mark first chunk for fallback
                    // while letting the cancelled second chunk surface -ECANCELED cleanly.
                    results[0] = -ENOSYS;
                    results[1] = -ENOSYS;
                }
                chunks_done.fetch_add(1, std::memory_order_release);
                mid_cancel.store(true, std::memory_order_release);
                const bool r1 = reader_qd2.submit_expert_ranges(ranges + 2, count - 2, results + 2, &mid_cancel);
                return r0 || r1;
            };
            bool caught_mid_cancel = false;
            try {
                (void)multi_batch.execute_batched(multi_cancel_transport);
            } catch (const std::system_error& e) {
                caught_mid_cancel = (e.code().value() == ECANCELED);
            }
            EXPECT_TRUE(caught_mid_cancel);
            EXPECT_EQ(chunks_done.load(), 1u);

            // Verify concurrent in-flight cancel on a live QD=1 ring with a stack-scoped dst buffer
            // completes or cancels cleanly and drains all submitted CQEs before dst is destroyed.
            ink::AsyncBlockReader reader_qd1(1, true);
            std::atomic<bool> race_cancel{false};
            std::thread canceller([&] {
                std::this_thread::yield();
                race_cancel.store(true, std::memory_order_release);
            });
            try {
                std::array<uint8_t, 12> scoped_out{};
                ink::ExpertReadBatch<6> scoped_batch(scoped_out.data(), scoped_out.size());
                for (size_t i = 0; i < 6; ++i) {
                    scoped_batch.file(rs_a.fd, uint64_t(rs_a.file_offset) + i * 2u, i * 2u, 2u);
                }
                const auto sr = scoped_batch.execute_batched(reader_qd1.batch_transport(&race_cancel));
                EXPECT_EQ(sr.file_bytes, 12u);
                EXPECT_TRUE(scoped_out == input);
            } catch (const std::system_error& e) {
                EXPECT_EQ(e.code().value(), ECANCELED);
            }
            canceller.join();
        }
#ifdef __linux__
        // 5d. Real Linux io_uring short completion on a pipe + synchronous fallback tail completion
        {
            int pfd[2] = {-1, -1};
            EXPECT_EQ(::pipe(pfd), 0);
            struct PipeCloser {
                int fds[2];
                ~PipeCloser() {
                    if (fds[0] >= 0) ::close(fds[0]);
                    if (fds[1] >= 0) ::close(fds[1]);
                }
            } pclose{{pfd[0], pfd[1]}};
            const uint8_t pipe_head[2] = {0xAA, 0xBB};
            EXPECT_EQ(::write(pfd[1], pipe_head, 2), 2);
            std::array<uint8_t, 4> pipe_out{};
            ink::ExpertReadBatch<1> pipe_batch(pipe_out.data(), pipe_out.size());
            pipe_batch.file(pfd[0], 0, 0, 4);
            ink::AsyncBlockReader reader_pipe(4, true);
            size_t tail_calls = 0;
            const auto sp = pipe_batch.execute_batched(
                reader_pipe.batch_transport(),
                [&](int fd, uint64_t offset, uint8_t* dst, size_t len) -> size_t {
                    ++tail_calls;
                    if (fd != pfd[0]) throw std::runtime_error("unexpected pipe fd");
                    if (reader_pipe.has_io_uring() && offset == 2u && len == 2u) {
                        dst[0] = 0xCC;
                        dst[1] = 0xDD;
                        return 2u;
                    }
                    if (!reader_pipe.has_io_uring() && offset == 0u && len == 4u) {
                        const ssize_t r = ::read(pfd[0], dst, 2);
                        if (r != 2) throw std::runtime_error("pipe read failed");
                        dst[2] = 0xCC;
                        dst[3] = 0xDD;
                        return 4u;
                    }
                    throw std::runtime_error("unexpected pipe fallback range");
                });
            EXPECT_EQ(sp.file_bytes, 4u);
            EXPECT_EQ(tail_calls, 1u);
            const std::array<uint8_t, 4> pipe_exp{0xAA, 0xBB, 0xCC, 0xDD};
            EXPECT_TRUE(pipe_out == pipe_exp);
        }
#endif
    }

    // 6. BeladyPinPolicy::select_victim built on ink::expert_victim
    {
        ink::tier::BeladyPinPolicy pol(0.50); // max 2 pinned out of 4 slots
        int layers[4] = {0, 0, 0, -1};
        int experts[4] = {10, 11, 12, -1};
        uint64_t ranks[4] = {50, 20, 30, 0};
        bool pinned_hw[4] = {false, false, false, false};

        // Free eligible slot 3 chosen first
        EXPECT_EQ(pol.select_victim(
            4, false, 10,
            [&](int s) { return layers[s] >= 0; },
            [&](int s) { return std::make_pair(layers[s], experts[s]); },
            [&](int s) { return ranks[s]; },
            [&](int s) { return pinned_hw[s]; }), 3);

        // Occupy slot 3 and pin 2 slots -> speculative prefetch must be rejected by starvation guard
        layers[3] = 0; experts[3] = 13; ranks[3] = 40;
        pol.pin_lookahead(0, 10, 12, 10, 5);
        pol.pin_lookahead(0, 11, 15, 10, 5);
        EXPECT_EQ(pol.select_victim(
            4, false /* speculative */, 10,
            [&](int s) { return layers[s] >= 0; },
            [&](int s) { return std::make_pair(layers[s], experts[s]); },
            [&](int s) { return ranks[s]; },
            [&](int s) { return pinned_hw[s]; }), -1);

        // Demand load picks coldest unpinned slot (slot 2 has rank 30 < slot 3 rank 40, both dist=INF)
        EXPECT_EQ(pol.select_victim(
            4, true /* demand */, 10,
            [&](int s) { return layers[s] >= 0; },
            [&](int s) { return std::make_pair(layers[s], experts[s]); },
            [&](int s) { return ranks[s]; },
            [&](int s) { return pinned_hw[s]; }), 2);

        // Protect unpinned slots as hardware-ineligible -> demand override picks farthest Belady pinned slot (slot 1: step 15 > slot 0: step 12)
        pinned_hw[2] = true;
        pinned_hw[3] = true;
        EXPECT_EQ(pol.select_victim(
            4, true /* demand */, 10,
            [&](int s) { return layers[s] >= 0; },
            [&](int s) { return std::make_pair(layers[s], experts[s]); },
            [&](int s) { return ranks[s]; },
            [&](int s) { return pinned_hw[s]; }), 1);
        EXPECT_TRUE(!pol.is_pinned(0, 11, 10)); // demand override unpinned evicted slot
    }
}

static void test_expert_read_priority_pieces_and_queue() {
    // 1. ExpertReadBatch priority ordering, duplicate priority promotion, file_pieces, and fallback_fd
    std::array<uint8_t, 20> src{};
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(10u + i);
    std::array<uint8_t, 20> out{};

    ink::ExpertReadBatch<8> batch(out.data(), out.size());
    // Add Background (2) first, Predicted (1) second, Demand (0) third, plus duplicate promotion of Predicted -> Demand
    batch.file(10, 0, 0, 4, 2 /* Background */, -1, 99 /* fallback_fd */);
    batch.file(10, 4, 4, 4, 1 /* Predicted */, 0 /* buf_index */, 99);
    batch.file_pieces(10, 8, 8, 8, 4 /* piece_bytes */, 0 /* Demand */, 0, 99);
    // Duplicate of offset 4 at dest 16 with higher priority (Demand=0) must promote source priority to 0!
    batch.file(10, 4, 16, 4, 0 /* Demand */, -1, 99);

    std::vector<uint64_t> seen_offsets;
    std::vector<uint8_t> seen_prios;
    std::vector<int> seen_fallback_fds;
    const auto stats = batch.execute_batched(
        [&](const ink::ExpertFileRange* ranges, size_t count, int64_t* results) -> bool {
            for (size_t i = 0; i < count; ++i) {
                seen_offsets.push_back(ranges[i].offset);
                seen_prios.push_back(ranges[i].priority);
                // Force short read on offset 0 to test fallback_fd routing
                if (ranges[i].offset == 0) {
                    ranges[i].dst[0] = src[0];
                    results[i] = 1;
                } else {
                    std::memcpy(ranges[i].dst, src.data() + ranges[i].offset, ranges[i].size);
                    results[i] = static_cast<int64_t>(ranges[i].size);
                }
            }
            return true;
        },
        [&](int fd, uint64_t offset, uint8_t* dst, size_t len) -> size_t {
            seen_fallback_fds.push_back(fd);
            std::memcpy(dst, src.data() + offset, len);
            return len;
        });

    EXPECT_EQ(stats.file_bytes, 16u);
    EXPECT_EQ(stats.reused_bytes, 4u);
    // Expected stable priority order: offset 4 (promoted to 0), offset 8 (0), offset 12 (0), then offset 0 (2)
    EXPECT_TRUE((seen_offsets == std::vector<uint64_t>{4u, 8u, 12u, 0u}));
    EXPECT_TRUE((seen_prios == std::vector<uint8_t>{0u, 0u, 0u, 2u}));
    EXPECT_TRUE((seen_fallback_fds == std::vector<int>{99}));
    EXPECT_TRUE(std::equal(src.begin(), src.begin() + 16, out.begin()));
    EXPECT_TRUE(std::equal(src.begin() + 4, src.begin() + 8, out.begin() + 16));
    EXPECT_TRUE(offload_throws([&] { batch.file_pieces(10, 0, 0, 4, 0 /* zero piece_bytes */); }));

    // 2. ExpertReadQueue priority scheduling: Demand (0) preempts queued Predicted (1) and Background (2)
    ink::ExpertReadQueue<4> pq;
    pq.start(1);
    std::mutex mu;
    std::condition_variable cv_gate;
    bool gate_open = false;
    bool slot0_started = false;
    std::vector<int> run_order;

    pq.submit(0, [&] {
        std::unique_lock<std::mutex> lk(mu);
        slot0_started = true;
        cv_gate.notify_all();
        cv_gate.wait(lk, [&] { return gate_open; });
        run_order.push_back(0);
    }, 0);
    {
        std::unique_lock<std::mutex> lk(mu);
        cv_gate.wait(lk, [&] { return slot0_started; });
    }
    // Worker is now busy in slot 0; queue Background (2), Predicted (1), Demand (0)
    pq.submit(1, [&] { std::lock_guard<std::mutex> lk(mu); run_order.push_back(102); }, 2);
    pq.submit(2, [&] { std::lock_guard<std::mutex> lk(mu); run_order.push_back(101); }, 1);
    pq.submit(3, [&] { std::lock_guard<std::mutex> lk(mu); run_order.push_back(100); }, 0);
    {
        std::lock_guard<std::mutex> lk(mu);
        gate_open = true;
    }
    cv_gate.notify_all();
    for (int s = 0; s < 4; ++s) pq.wait(s);
    pq.shutdown();
    EXPECT_TRUE((run_order == std::vector<int>{0, 100, 101, 102}));
}
