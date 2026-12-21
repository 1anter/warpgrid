// Paired, single-slot Qwen4 decode on gfx1100. Prefill each prefix once,
// then replay identical snapshots with full transfers and mapped gathers.
#include "models/qwen4/rocm/model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int steps = 128;

void sync(ink::Qwen4Model& m) {
    if (hipStreamSynchronize(m.stream) != hipSuccess) throw std::runtime_error("HIP sync failed");
}

struct Result {
    std::array<int32_t, steps> ids;
    std::vector<uint16_t> logits;
};

Result decode(ink::Qwen4Model& m, int pos, int32_t token, const char* label) {
    m.restore_boundary_snapshot(0, 0);
    sync(m);
    if (m.slot_prefilled_pos.at(0) != pos) throw std::runtime_error("wrong snapshot position");
    Result result;
    std::array<double, steps> ms;
    const auto misses = m.cold_lru.misses();
    for (int i = 0; i < steps; ++i) {
        const auto t = Clock::now();
        token = m.forward_and_greedy(&token, 1, pos + i);
        ms[i] = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        if (token < 0 || token >= m.cfg.vocab_size) throw std::runtime_error("bad greedy token");
        result.ids[i] = token;
        // Keep validation copies outside the timed intervals. Cover two
        // complete four-token groups at the boundary and the final step.
        if (i < 8 || i == steps - 1) {
            const size_t offset = result.logits.size();
            result.logits.resize(offset + m.cfg.vocab_size);
            if (hipMemcpy(result.logits.data() + offset, m.d_logits,
                          m.cfg.vocab_size * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
                throw std::runtime_error("logit copy failed");
        }
    }
    for (auto bits : result.logits)
        if ((bits & 0x7f80) == 0x7f80) throw std::runtime_error("non-finite BF16 logit");
    const double elapsed = std::accumulate(ms.begin(), ms.end(), 0.0);
    std::sort(ms.begin(), ms.end());
    std::printf("decode %s prompt=%d steps=%d tok/s=%.3f p50_ms=%.3f p95_ms=%.3f misses=%llu\n",
                label, pos, steps, steps * 1000 / elapsed, (ms[63] + ms[64]) / 2, ms[121],
                static_cast<unsigned long long>(m.cold_lru.misses() - misses));
    return result;
}
} // namespace

int main(int argc, char** argv) {
    const bool full = argc == 3 && std::strcmp(argv[2], "--long") == 0;
    if (argc != 2 && !full) {
        std::fprintf(stderr, "Usage: %s /path/to/qwen4-nvfp4 [--long]\n", argv[0]);
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int max_prompt = full ? 524288 : 65536;
    ink::Qwen4Model m;
    m.load(argv[1], max_prompt + steps, 2048, 1);
    if (!m.kv_gather || !m.expert_gather || !m.d_cold_ram || !m.d_mapped_route || m.num_snapshots < 1 ||
        !m.hicache_host_backed ||
        m.fast_fp8 || m.cfg.indexer_budget != 2048) {
        std::fprintf(stderr, "Expected gfx1100, mapped router, both gathers, streamed prefix and QSA budget 2048\n");
        return 1;
    }
    const int window = m.prefill_mega_chunk_size();
    std::printf("pool=%d window=%d max_seq=%d\n", m.cold_pool_slots, window, max_prompt + steps);
    std::vector<int32_t> prompt(max_prompt), blocks(max_prompt / ink::kKvBlockSize);
    for (int i = 0; i < max_prompt; ++i) prompt[i] = 1000 + i % 5000;
    std::iota(blocks.begin(), blocks.end(), 0);
    m.set_slot_block_table(0, blocks.data(), int(blocks.size()));
    // Touch experts before timing. Start the 64K pass from scratch so all
    // later windows in the cumulative prefill are aligned to 64K as well.
    m.reset_cache();
    m.forward_and_greedy(prompt.data(), std::min(window, 8192), 0);
    int start = 0;
    double pp_ms = 0;
    for (int end : {8192, 65536, 262144, 524288}) {
        if (!full && end > 65536) break;
        if (end <= 65536) {
            m.reset_cache();
            start = 0;
            pp_ms = 0;
        } else {
            m.restore_boundary_snapshot(0, 0);
        }
        sync(m);
        int32_t next = -1;
        const auto t = Clock::now();
        for (int pos = start; pos < end; pos += window)
            next = m.forward_and_greedy(prompt.data() + pos, std::min(window, end - pos), pos);
        pp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        std::printf("prefill prompt=%d cumulative_tok/s=%.2f first=%d\n", end, 1000.0 * end / pp_ms, next);
        m.save_boundary_snapshot(0, 0);
        sync(m);
        // Warm the LRU with the same decode sequence before the reference and all variants.
        decode(m, end, next, "warmup");
        auto* mapped_route = m.d_mapped_route;
        m.d_mapped_route = nullptr;
        m.expert_gather = false;
        m.kv_gather = false;
        setenv("WARPGRID_Q4_QSA_DECODE_RADIX", "0", 1);
        setenv("WARPGRID_Q4_MOE_DECODE_PACKED", "0", 1);
        setenv("WARPGRID_Q4_ATTN_DECODE", "0", 1);
        const auto ref = decode(m, end, next, "copies");
        auto check = [&](const char* name, bool kv, bool experts, bool radix) {
            m.kv_gather = kv;
            m.expert_gather = experts;
            setenv("WARPGRID_Q4_QSA_DECODE_RADIX", radix ? "1" : "0", 1);
            const auto got = decode(m, end, next, name);
            if (ref.ids != got.ids || ref.logits != got.logits) {
                std::fprintf(stderr, "FAIL prompt=%d path=%s ids_equal=%d logits_equal=%d\n",
                             end, name, ref.ids == got.ids, ref.logits == got.logits);
                return false;
            }
            return true;
        };
        if (!check("kv", true, false, false) ||
            !check("experts", false, true, false) ||
            !check("radix", false, false, true) ||
            !check("gathers_radix", true, true, true)) return 1;
        m.d_mapped_route = mapped_route;
        if (!check("mapped_router", true, true, true)) return 1;
        setenv("WARPGRID_Q4_MOE_DECODE_PACKED", "1", 1);
        if (!check("packed_moe", true, true, true)) return 1;
        setenv("WARPGRID_Q4_ATTN_DECODE", "1", 1);
        if (!check("combined", true, true, true)) return 1;
        std::printf("PASS prompt=%d 7 x %d greedy tokens and %zu bit-exact logits per path\n",
                    end, steps, ref.logits.size());
        start = end;
    }
    return 0;
}
