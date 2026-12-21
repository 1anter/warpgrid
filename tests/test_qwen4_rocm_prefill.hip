// Model-level regression for the single-slot gfx1100 streaming prefill path.
#include "models/qwen4/rocm/model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    // Capture the logits of a short prompt for byte comparisons between
    // processes. Reusing a model would also reuse its cached hipBLASLt plans.
    if (argc == 4 && !std::strcmp(argv[2], "--short-logits")) {
        ink::Qwen4Model model;
        constexpr int n = 64;
        model.load(argv[1], 2048, 2048, 1);
        int32_t tokens[n];
        for (int i = 0; i < n; ++i) tokens[i] = 1000 + i;
        std::vector<float> logits;
        model.forward_logits(tokens, n, 0, logits);
        if (logits.size() != static_cast<size_t>(model.cfg.vocab_size)) return 1;
        for (float x : logits) if (!std::isfinite(x)) return 1;
        FILE* file = std::fopen(argv[3], "wb");
        if (!file) return 1;
        const auto written = std::fwrite(logits.data(), sizeof(float), logits.size(), file);
        return std::fclose(file) == 0 && written == logits.size() ? 0 : 1;
    }
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s /path/to/qwen4-nvfp4 [--short-logits FILE]\n", argv[0]);
        return 2;
    }
    constexpr int chunk = 2048;
    constexpr int end = 8 * chunk + 3;
    setenv("WARPGRID_Q4_COLD_POOL", "512", 1);
    setenv("WARPGRID_Q4_KV_STREAM", "1", 1);
    setenv("WARPGRID_Q4_KV_PREFETCH", "1", 1);
    setenv("WARPGRID_Q4_KV_GATHER", "1", 1);
    setenv("WARPGRID_Q4_PREFILL_CHUNKS", "3", 1);
    ink::Qwen4Model model;
    model.load(argv[1], end + 1, chunk, 1);
    const bool prefix = ink::Qwen4RocmCacheOptions().prefix_gb > 0;
    if (model.prefill_mega_chunk_size() < 3 * chunk || !model.kv_copy_stream ||
        (prefix ? model.num_snapshots < 2 : model.num_snapshots != 0) ||
        model.hicache_host_backed != prefix ||
        !model.kv_pool_k.empty() != prefix || !model.kv_pool_v.empty() != prefix) {
        std::fprintf(stderr, "FAIL expected layer-major prefill with streamed KV on gfx1100\n");
        return 1;
    }
    std::vector<int32_t> tokens(end + 1);
    for (int i = 0; i <= end; ++i) tokens[i] = 1000 + (i % 5000);

    // Check the first window, cross the 4096-group radix dispatch point
    // with a three-token tail, then consume all saved state in one more step.
    auto run = [&](int step) {
        model.reset_cache();
        std::vector<float> result, logits;
        int pos = 0;
        for (int stop : {3 * chunk, end, end + 1}) {
            while (pos < stop) {
                const int n = std::min(step, stop - pos);
                model.forward_logits(tokens.data() + pos, n, pos, logits);
                pos += n;
            }
            result.insert(result.end(), logits.begin(), logits.end());
        }
        return result;
    };
    // Both runs share the same weights. forward_logits synchronizes the
    // compute stream, including the last history upload, before returning.
    if (!model.kv_gather) {
        std::fprintf(stderr, "FAIL expected gfx1100 mapped KV gather\n");
        return 1;
    }
    const auto copy_stream = model.kv_copy_stream;
    auto* mapped_route = model.d_mapped_route;
    model.kv_copy_stream = nullptr;
    model.d_mapped_route = nullptr;
    setenv("WARPGRID_Q4_MOE_DECODE_PACKED", "0", 1);
    setenv("WARPGRID_Q4_ATTN_DECODE", "0", 1);
    model.kv_gather = false;
    auto configure = [](const char* mode) {
        for (const char* key : {"WARPGRID_Q4_WMMA_FAST", "WARPGRID_Q4_QSA_TILED",
                                "WARPGRID_Q4_PROJECTED_CONV"})
            setenv(key, mode, 1);
    };
    unsetenv("WARPGRID_Q4_MOE_BM64");
    configure("0");
    const auto ref = run(chunk);
    model.kv_copy_stream = copy_stream;
    model.d_mapped_route = mapped_route;
    setenv("WARPGRID_Q4_MOE_DECODE_PACKED", "1", 1);
    setenv("WARPGRID_Q4_ATTN_DECODE", "1", 1);
    model.kv_gather = true;
    configure("1");
    const auto got = run(model.prefill_mega_chunk_size());
    if (got.size() != 3u * model.cfg.vocab_size || got.size() != ref.size()) return 1;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], sizeof(float))) {
            std::fprintf(stderr, "FAIL checkpoint %zu logit %zu expected %g got %g\n",
                         i / model.cfg.vocab_size, i % model.cfg.vocab_size, ref[i], got[i]);
            return 1;
        }
    }
    std::printf("PASS gfx1100 streamed prefill, %zu finite bit-exact logits\n", got.size());
    if (!prefix) return 0;

    // Overwrite the live mirror before restoring a fragmented prefix.
    // A contiguous copy cannot accidentally pass this test.
    const int blocks = 3 * chunk / ink::kKvBlockSize;
    std::vector<int32_t> table(blocks);
    for (int b = 0; b < blocks; ++b) table[b] = (b + blocks / 2) % blocks;
    model.set_slot_block_table(0, table.data(), blocks);
    model.reset_cache();
    std::vector<float> expected, actual;
    model.forward_logits(tokens.data(), 2 * chunk, 0, actual);
    model.save_boundary_snapshot(0, 0);
    model.forward_logits(tokens.data() + 2 * chunk, chunk, 2 * chunk, actual);
    model.save_boundary_snapshot(0, 1);
    model.forward_logits(tokens.data() + 3 * chunk, 64, 3 * chunk, expected);
    model.reset_cache();
    model.forward_logits(tokens.data() + 31, 3 * chunk, 0, actual);
    model.restore_boundary_snapshot(0, 1);
    model.forward_logits(tokens.data() + 3 * chunk, 64, 3 * chunk, actual);
    if (actual.size() != expected.size() || expected.size() != (size_t)model.cfg.vocab_size ||
        std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float))) {
        std::fprintf(stderr, "FAIL streamed prefix restoration\n");
        return 1;
    }
    for (float x : actual) if (!std::isfinite(x)) return 1;
    std::printf("PASS restored streamed prefix, %zu bit-exact continuation logits\n", actual.size());
    return 0;
}
