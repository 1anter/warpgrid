#include "cold_moe_cache.hpp"
#include "expert_offload.hpp"
#include "safetensors.hpp"
#include <array>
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
