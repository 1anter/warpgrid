// SPEC-23 Host/ASan/UBSan Unit Tests: 3-Tier HiCache Policy & Tier-2 Host RAM <-> Tier-3 NVMe SSD Roundtrip.
#include "hicache_policy.hpp"
#include "models/ergo/hicache.hpp"
#include "models/qwen4/hicache_policy.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

static int g_pass = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

// Representative Qwen4-35B-A3B FP8 KV & DeltaNet sizes (64-tok block = 690 KiB, snapshot ~61.5 MiB)
static constexpr size_t kQ4Fp8BlkBytes  = 690ULL * 1024ULL;
static constexpr size_t kQ4Bf16BlkBytes = 1320ULL * 1024ULL;
static constexpr size_t kQ4SnapBytes    = 62ULL * 1024ULL * 1024ULL;

static int test_auto_hicache_low_mem_6gib_gpu() {
    // 6 GiB RTX 4050 Laptop with 14 GiB post-preload MemAvailable, 64K FP8 KV, 1 slot
    ink::HiCacheBudgetRequest req{};
    req.low_mem = true;
    req.vram_total_gib = 6.0;
    req.host_mem_avail_gib = 14.0;
    req.requested_ram_gb = -1.0; // auto
    req.os_headroom_gb = 4.0;
    req.max_slots = 1;
    req.max_seq_len = 65536;
    req.bytes_per_block = kQ4Fp8BlkBytes;
    req.bytes_per_snapshot = kQ4SnapBytes;

    auto plan = ink::compute_hicache_plan(req);
    CHECK(plan.enabled);
    CHECK(plan.host_backed);
    CHECK(plan.num_kv_blocks >= 1024); // full 64K guaranteed
    CHECK(plan.num_snapshots >= 4 && plan.num_snapshots <= 16);
    CHECK(plan.budget_gib <= 4.0 + 1e-6);
    CHECK(plan.kv_pool_gib + plan.snap_pool_gib <= plan.budget_gib + 0.05);

    // 128K FP8 KV on 6 GiB GPU with 14 GiB post-preload MemAvailable
    req.max_seq_len = 131072;
    auto plan128 = ink::compute_hicache_plan(req);
    CHECK(plan128.enabled && plan128.host_backed);
    CHECK(plan128.num_kv_blocks >= 2048);
    CHECK(plan128.num_snapshots >= 2);

    ++g_pass;
    std::printf("[PASS] test_auto_hicache_low_mem_6gib_gpu (64K: %d blks/%d snaps=%.2f GiB; 128K: %d blks/%d snaps)\n",
                plan.num_kv_blocks, plan.num_snapshots, plan.kv_pool_gib + plan.snap_pool_gib,
                plan128.num_kv_blocks, plan128.num_snapshots);
    return 0;
}

static int test_tight_ram_headroom_safety_guard() {
    // Tight laptop: only 4.5 GiB post-preload MemAvailable -> safe_avail = 0.5 GiB < 0.79 GiB min -> must disable cleanly!
    ink::HiCacheBudgetRequest req{};
    req.low_mem = true;
    req.vram_total_gib = 6.0;
    req.host_mem_avail_gib = 4.5;
    req.requested_ram_gb = -1.0;
    req.os_headroom_gb = 4.0;
    req.max_slots = 1;
    req.max_seq_len = 65536;
    req.bytes_per_block = kQ4Fp8BlkBytes;
    req.bytes_per_snapshot = kQ4SnapBytes;

    auto plan = ink::compute_hicache_plan(req);
    CHECK(!plan.enabled);
    CHECK(!plan.host_backed);
    CHECK(plan.num_snapshots == 0);
    CHECK(plan.num_kv_blocks == 1024); // logical floor preserved for server.hpp

    // Explicit opt-out (--hicache-ram-gb 0) on <=16.5 GiB GPU restores legacy disabled state
    req.host_mem_avail_gib = 24.0;
    req.requested_ram_gb = 0.0;
    auto optout = ink::compute_hicache_plan(req);
    CHECK(!optout.enabled && !optout.host_backed && optout.num_snapshots == 0);

    // Explicit WARPGRID_Q4_PREFIX_CACHE=0 disables even if --hicache-ram-gb 4 is passed
    req.requested_ram_gb = 4.0;
    req.prefix_cache_env = 0;
    auto env_off = ink::compute_hicache_plan(req);
    CHECK(!env_off.enabled && env_off.num_snapshots == 0);

    ++g_pass;
    std::printf("[PASS] test_tight_ram_headroom_safety_guard\n");
    return 0;
}

static int test_high_vram_default_and_explicit_hicache() {
    // High-VRAM (80 GiB) default stays Tier-1 VRAM
    ink::HiCacheBudgetRequest req{};
    req.low_mem = false;
    req.vram_total_gib = 80.0;
    req.host_mem_avail_gib = 128.0;
    req.requested_ram_gb = -1.0;
    req.max_slots = 4;
    req.max_seq_len = 32768;
    req.bytes_per_block = kQ4Bf16BlkBytes;
    req.bytes_per_snapshot = kQ4SnapBytes;

    auto vram_plan = ink::compute_hicache_plan(req);
    CHECK(vram_plan.enabled && !vram_plan.host_backed);
    CHECK(vram_plan.num_snapshots == 16);

    // High-VRAM with explicit --hicache-ram-gb 12 switches to Tier-2 Host RAM
    req.requested_ram_gb = 12.0;
    auto ram_plan = ink::compute_hicache_plan(req);
    CHECK(ram_plan.enabled && ram_plan.host_backed);
    CHECK(ram_plan.num_kv_blocks >= 4 * 512);
    CHECK(ram_plan.num_snapshots == 16);

    // Explicit huge --hicache-ram-gb 64 on a 12 GiB available host clamps safely to avail - headroom (12 - 4 = 8 GiB)
    req.host_mem_avail_gib = 12.0;
    req.os_headroom_gb = 4.0;
    req.requested_ram_gb = 64.0;
    auto clamped = ink::compute_hicache_plan(req);
    CHECK(clamped.enabled && clamped.host_backed);
    CHECK(clamped.budget_gib <= 8.0 + 1e-6);

    // Container cgroup memory limit clamps host-wide /proc/meminfo availability
    {
        bool cg_known = false;
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        // Host reports 64 GiB free, but container has 8 GiB limit with 5 GiB used -> only 3 GiB available
        double eff = ink::clamp_host_mem_with_cgroup_gib(64.0, true, true, 8ULL * kGiB, 5ULL * kGiB, &cg_known);
        CHECK(cg_known && std::fabs(eff - 3.0) < 1e-6);
        // With 3 GiB cgroup-clamped availability and 4 GiB OS reserve, auto HiCache disables cleanly
        ink::HiCacheBudgetRequest cg_req{};
        cg_req.low_mem = true;
        cg_req.vram_total_gib = 6.0;
        cg_req.host_mem_avail_gib = eff;
        cg_req.host_mem_known = cg_known;
        cg_req.os_headroom_gb = 4.0;
        cg_req.max_slots = 1;
        cg_req.max_seq_len = 65536;
        cg_req.bytes_per_block = kQ4Fp8BlkBytes;
        cg_req.bytes_per_snapshot = kQ4SnapBytes;
        auto cg_plan = ink::compute_hicache_plan(cg_req);
        CHECK(!cg_plan.enabled && cg_plan.num_snapshots == 0);
    }

    // Fail-closed when host available memory measurement failed (host_mem_known == false)
    req.host_mem_known = false;
    req.host_mem_avail_gib = 0.0;
    req.requested_ram_gb = 4.0;
    auto unknown_mem = ink::compute_hicache_plan(req);
    CHECK(!unknown_mem.enabled && !unknown_mem.host_backed && unknown_mem.num_snapshots == 0);

    // Legacy WARPGRID_Q4_PREFIX_GB=0 clamps to 0.5 GiB (and +inf does not UB)
    req.host_mem_known = true;
    req.host_mem_avail_gib = 128.0;
    req.requested_ram_gb = -1.0;
    req.prefix_gb_env_set = true;
    req.prefix_gb_env = 0.0;
    auto legacy_zero = ink::compute_hicache_plan(req);
    CHECK(legacy_zero.enabled && !legacy_zero.host_backed && std::fabs(legacy_zero.budget_gib - 0.5) < 1e-6);

    req.prefix_gb_env = std::numeric_limits<double>::infinity();
    auto legacy_inf = ink::compute_hicache_plan(req);
    CHECK(legacy_inf.enabled && !legacy_inf.host_backed && std::fabs(legacy_inf.budget_gib - 0.5) < 1e-6);

    // Extreme max_slots * max_seq_len overflow guard
    ink::HiCacheBudgetRequest ov{};
    ov.low_mem = true;
    ov.vram_total_gib = 6.0;
    ov.host_mem_avail_gib = 32.0;
    ov.max_slots = 1000000;
    ov.max_seq_len = 1000000000;
    ov.bytes_per_block = kQ4Fp8BlkBytes;
    ov.bytes_per_snapshot = kQ4SnapBytes;
    auto ov_plan = ink::compute_hicache_plan(ov);
    CHECK(!ov_plan.enabled);

    // RadixPrefixCache::recycle_unused_snapshot returns unattached snapshot without leaking
    ink::RadixPrefixCache pc;
    pc.init(8, 2);
    int32_t s0 = pc.alloc_snapshot();
    int32_t s1 = pc.alloc_snapshot();
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
    pc.recycle_unused_snapshot(s1);
    int32_t s2 = pc.alloc_snapshot();
    CHECK(s2 == s1);

    ++g_pass;
    std::printf("[PASS] test_high_vram_default_and_explicit_hicache\n");
    return 0;
}

static int run_ssd_roundtrip(bool fp8_kv) {
    // Synthetic miniature Qwen4 CUDA layout (n_full=2, n_lin=3, 4 KV blocks pool, 2 snapshots)
    ink::Qwen4CudaSsdLayout lay{};
    lay.fp8_kv = fp8_kv;
    lay.n_full = 2;
    lay.n_lin = 3;
    lay.kv_heads_loc = 2;
    lay.head_dim = 16;
    lay.hidden_size = 64;
    lay.indexer_compress_ratio = 4;
    lay.indexer_head_dim = 8;
    lay.max_seq_len = 512;

    const size_t blk_kv_elems = static_cast<size_t>(ink::kKvBlockSize) * lay.kv_heads_loc * lay.head_dim;
    const size_t blk_sc_elems = static_cast<size_t>(ink::kKvBlockSize) * lay.kv_heads_loc;
    const size_t blk_idx_elems = static_cast<size_t>(ink::kKvBlockSize / lay.indexer_compress_ratio) * lay.indexer_head_dim;
    lay.blk_kv_bytes = (fp8_kv ? 1u : 2u) * blk_kv_elems;
    lay.blk_sc_bytes = fp8_kv ? (4u * blk_sc_elems) : 0u;
    lay.blk_idx_bytes = 2u * blk_idx_elems;
    lay.conv_bytes = 3u * 32u * 2u;
    lay.ssm_bytes = 4u * 8u * 8u * 4u;
    lay.tail_bytes = 4u * 8u * 2u;
    lay.ple_tok_hist_bytes = 2u * sizeof(int64_t);
    lay.ple_conv_bytes = 6u * 64u * 2u;

    const int num_kv_blocks = 6;
    const int num_blocks = 3; // 192 tokens

    struct PoolMem {
        std::vector<std::vector<uint8_t>> k, v, ks, vs, idx;
        std::vector<std::vector<uint8_t>> conv, ssm, tail;
        std::vector<uint8_t> ple_hist, ple_conv;

        ink::Qwen4CudaHostPoolView view(int32_t snap_pos, bool fp8) {
            ink::Qwen4CudaHostPoolView pv{};
            pv.snap_pos = snap_pos;
            for (auto& b : k) pv.kv_k.push_back(b.data());
            for (auto& b : v) pv.kv_v.push_back(b.data());
            if (fp8) {
                for (auto& b : ks) pv.kv_k_scale.push_back(b.data());
                for (auto& b : vs) pv.kv_v_scale.push_back(b.data());
            }
            for (auto& b : idx) pv.kv_idx.push_back(b.data());
            for (auto& b : conv) pv.snap_lin_conv.push_back(b.data());
            for (auto& b : ssm) pv.snap_lin_ssm.push_back(b.data());
            for (auto& b : tail) pv.snap_idx_tail.push_back(b.data());
            pv.snap_ple_tok_hist = ple_hist.data();
            pv.snap_ple_conv = ple_conv.data();
            return pv;
        }
    };

    auto alloc_pool = [&](uint8_t seed) -> PoolMem {
        PoolMem m;
        auto fill_blocks = [&](std::vector<uint8_t>& buf, size_t blk_bytes, uint8_t tag) {
            buf.resize(static_cast<size_t>(num_kv_blocks) * blk_bytes);
            for (int blk = 0; blk < num_kv_blocks; ++blk) {
                for (size_t i = 0; i < blk_bytes; ++i) {
                    const size_t idx = static_cast<size_t>(blk) * blk_bytes + i;
                    buf[idx] = seed
                        ? static_cast<uint8_t>((i * 31u + static_cast<size_t>(blk + 1) * 53u + tag * 17u + seed) & 0xFFu)
                        : 0u;
                }
            }
        };
        auto fill = [&](std::vector<uint8_t>& buf, size_t n, uint8_t tag) {
            buf.resize(n);
            for (size_t i = 0; i < n; ++i) {
                buf[i] = seed ? static_cast<uint8_t>((i * 31u + tag * 17u + seed) & 0xFFu) : 0u;
            }
        };
        m.k.resize(lay.n_full);
        m.v.resize(lay.n_full);
        m.idx.resize(lay.n_full);
        if (fp8_kv) {
            m.ks.resize(lay.n_full);
            m.vs.resize(lay.n_full);
        }
        for (int fi = 0; fi < lay.n_full; ++fi) {
            fill_blocks(m.k[fi], lay.blk_kv_bytes, static_cast<uint8_t>(1 + fi));
            fill_blocks(m.v[fi], lay.blk_kv_bytes, static_cast<uint8_t>(11 + fi));
            if (fp8_kv) {
                fill_blocks(m.ks[fi], lay.blk_sc_bytes, static_cast<uint8_t>(21 + fi));
                fill_blocks(m.vs[fi], lay.blk_sc_bytes, static_cast<uint8_t>(31 + fi));
            }
            fill_blocks(m.idx[fi], lay.blk_idx_bytes, static_cast<uint8_t>(41 + fi));
        }
        m.conv.resize(lay.n_lin);
        m.ssm.resize(lay.n_lin);
        for (int li = 0; li < lay.n_lin; ++li) {
            fill(m.conv[li], lay.conv_bytes, static_cast<uint8_t>(51 + li));
            fill(m.ssm[li], lay.ssm_bytes, static_cast<uint8_t>(61 + li));
        }
        m.tail.resize(lay.n_full);
        for (int fi = 0; fi < lay.n_full; ++fi) {
            fill(m.tail[fi], lay.tail_bytes, static_cast<uint8_t>(71 + fi));
        }
        fill(m.ple_hist, lay.ple_tok_hist_bytes, 81);
        fill(m.ple_conv, lay.ple_conv_bytes, 91);
        return m;
    };

    PoolMem src_mem = alloc_pool(7);
    PoolMem dst_mem = alloc_pool(0);

    std::vector<int64_t> toks(static_cast<size_t>(num_blocks * ink::kKvBlockSize + 15));
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>(1000 + i * 3);

    // Non-contiguous physical blocks on save (e.g. 4, 1, 5) and different blocks on load (e.g. 2, 0, 3)
    const std::vector<int32_t> src_phys = {4, 1, 5};
    const std::vector<int32_t> dst_phys = {2, 0, 3};

    ink::SsdKvPayload payload;
    auto src_view = src_mem.view(num_blocks * ink::kKvBlockSize, fp8_kv);
    CHECK(ink::qwen4_cuda_pack_ssd_payload_from_host(lay, src_view, toks, num_blocks, num_kv_blocks, src_phys, payload));

    // Persist through real SsdPrefixCacheStore in temp dir and reload!
    std::string tmpdir = (std::filesystem::temp_directory_path() /
        ("wg_spec23_test_" + std::to_string(::getpid()) + "_" + (fp8_kv ? "fp8" : "bf16"))).string();
    std::filesystem::remove_all(tmpdir);
    {
        ink::SsdPrefixCacheStore store;
        const uint64_t fp = fp8_kv ? 0xCAFEBABE00000016ULL : 0xCAFEBABE00000008ULL;
        store.init(tmpdir, fp, 1.0);
        CHECK(store.enabled());
        CHECK(store.save(std::move(payload)));

        // Load longest prefix match for prompt extending the cached prefix
        ink::SsdKvPayload loaded;
        CHECK(store.load_longest_match(toks, loaded));

        // Wrong FP8/BF16 layout flag must be rejected cleanly
        ink::Qwen4CudaSsdLayout wrong_lay = lay;
        wrong_lay.fp8_kv = !fp8_kv;
        int bad_blks = 0;
        CHECK(!ink::qwen4_cuda_validate_ssd_payload(wrong_lay, loaded, bad_blks));

        // Unpack into different physical block IDs in dst_mem
        auto dst_view = dst_mem.view(0, fp8_kv);
        CHECK(ink::qwen4_cuda_unpack_ssd_payload_to_host(lay, loaded, dst_phys, num_kv_blocks, dst_view));
        CHECK(dst_view.snap_pos == num_blocks * ink::kKvBlockSize);

        // Verify bit-exact parity of every block and every DeltaNet/PLE snapshot tensor
        for (int fi = 0; fi < lay.n_full; ++fi) {
            for (int b = 0; b < num_blocks; ++b) {
                const size_t sp = static_cast<size_t>(src_phys[b]);
                const size_t dp = static_cast<size_t>(dst_phys[b]);
                CHECK(std::memcmp(src_mem.k[fi].data() + sp * lay.blk_kv_bytes,
                                  dst_mem.k[fi].data() + dp * lay.blk_kv_bytes, lay.blk_kv_bytes) == 0);
                CHECK(std::memcmp(src_mem.v[fi].data() + sp * lay.blk_kv_bytes,
                                  dst_mem.v[fi].data() + dp * lay.blk_kv_bytes, lay.blk_kv_bytes) == 0);
                if (fp8_kv) {
                    CHECK(std::memcmp(src_mem.ks[fi].data() + sp * lay.blk_sc_bytes,
                                      dst_mem.ks[fi].data() + dp * lay.blk_sc_bytes, lay.blk_sc_bytes) == 0);
                    CHECK(std::memcmp(src_mem.vs[fi].data() + sp * lay.blk_sc_bytes,
                                      dst_mem.vs[fi].data() + dp * lay.blk_sc_bytes, lay.blk_sc_bytes) == 0);
                }
                CHECK(std::memcmp(src_mem.idx[fi].data() + sp * lay.blk_idx_bytes,
                                  dst_mem.idx[fi].data() + dp * lay.blk_idx_bytes, lay.blk_idx_bytes) == 0);
            }
            CHECK(src_mem.tail[fi] == dst_mem.tail[fi]);
        }
        for (int li = 0; li < lay.n_lin; ++li) {
            CHECK(src_mem.conv[li] == dst_mem.conv[li]);
            CHECK(src_mem.ssm[li] == dst_mem.ssm[li]);
        }
        CHECK(src_mem.ple_hist == dst_mem.ple_hist);
        CHECK(src_mem.ple_conv == dst_mem.ple_conv);
    }
    std::filesystem::remove_all(tmpdir);
    return 0;
}

static int test_cgroup_hierarchy_discovery() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "warpgrid_spec23_cgroup_test";
    std::error_code ec;
    fs::remove_all(root, ec);

    auto write_txt = [](const fs::path& p, const std::string& s) {
        fs::create_directories(p.parent_path());
        std::ofstream f(p);
        f << s << "\n";
    };
    auto make_mountinfo_v2 = [](const std::string& mount_root, const std::string& mount_point) {
        return "36 28 0:30 " + mount_root + " " + mount_point + " rw,nosuid - cgroup2 cgroup2 rw\n";
    };
    auto make_mountinfo_v1 = [](const std::string& mount_root, const std::string& mount_point,
                                const std::string& super_opts) {
        return "42 28 0:31 " + mount_root + " " + mount_point + " rw,nosuid - cgroup cgroup " + super_opts + "\n";
    };
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

    // Case 1 (cgroup v2): unlimited leaf ("max") beneath an 8 GiB-limited intermediate parent (3 GiB used -> 5 GiB rem)
    {
        const fs::path base = root / "v2_unlim_leaf";
        write_txt(base / "kubepods.slice" / "memory.max", "max");
        write_txt(base / "kubepods.slice" / "memory.current", std::to_string(10ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod1.slice" / "memory.max", std::to_string(8ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod1.slice" / "memory.current", std::to_string(3ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod1.slice" / "container.scope" / "memory.max", "max");
        write_txt(base / "kubepods.slice" / "pod1.slice" / "container.scope" / "memory.current", std::to_string(1ULL * kGiB));

        auto res = ink::probe_cgroup_memory_from_proc(
            "0::/kubepods.slice/pod1.slice/container.scope\n",
            make_mountinfo_v2("/", base.string()));
        CHECK(res.status == ink::CgroupProbeStatus::Limited && res.remaining_bytes == 5ULL * kGiB);
    }

    // Case 2 (cgroup v2): finite leaf (16 GiB - 2 GiB = 14 GiB rem) beneath tighter parent (10 GiB - 7 GiB = 3 GiB rem)
    {
        const fs::path base = root / "v2_tight_parent";
        write_txt(base / "kubepods.slice" / "memory.max", "max");
        write_txt(base / "kubepods.slice" / "memory.current", std::to_string(10ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod2.slice" / "memory.max", std::to_string(10ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod2.slice" / "memory.current", std::to_string(7ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod2.slice" / "container.scope" / "memory.max", std::to_string(16ULL * kGiB));
        write_txt(base / "kubepods.slice" / "pod2.slice" / "container.scope" / "memory.current", std::to_string(2ULL * kGiB));

        auto res = ink::probe_cgroup_memory_from_proc(
            "0::/kubepods.slice/pod2.slice/container.scope\n",
            make_mountinfo_v2("/", base.string()));
        CHECK(res.status == ink::CgroupProbeStatus::Limited && res.remaining_bytes == 3ULL * kGiB);

        bool known = false;
        const double eff_gib = ink::clamp_host_mem_with_cgroup_gib(64.0, true, true, res.remaining_bytes, 0ULL, &known);
        CHECK(known && std::fabs(eff_gib - 3.0) < 1e-6);
    }

    // Case 3 (cgroup v2): tighter leaf (6 GiB - 4 GiB = 2 GiB rem) beneath looser parent (10 GiB - 5 GiB = 5 GiB rem)
    // and numeric zero limit honored (0 bytes remaining)
    {
        const fs::path base = root / "v2_tight_leaf";
        write_txt(base / "pod3.slice" / "memory.max", std::to_string(10ULL * kGiB));
        write_txt(base / "pod3.slice" / "memory.current", std::to_string(5ULL * kGiB));
        write_txt(base / "pod3.slice" / "container.scope" / "memory.max", std::to_string(6ULL * kGiB));
        write_txt(base / "pod3.slice" / "container.scope" / "memory.current", std::to_string(4ULL * kGiB));

        auto res = ink::probe_cgroup_memory_from_proc(
            "0::/pod3.slice/container.scope\n",
            make_mountinfo_v2("/", base.string()));
        CHECK(res.status == ink::CgroupProbeStatus::Limited && res.remaining_bytes == 2ULL * kGiB);

        // Numeric zero limit must NOT be ignored as "unlimited"
        write_txt(base / "pod3.slice" / "container.scope" / "memory.max", "0");
        write_txt(base / "pod3.slice" / "container.scope" / "memory.current", "0");
        auto res_zero = ink::probe_cgroup_memory_from_proc(
            "0::/pod3.slice/container.scope\n",
            make_mountinfo_v2("/", base.string()));
        CHECK(res_zero.status == ink::CgroupProbeStatus::Limited && res_zero.remaining_bytes == 0ULL);
    }

    // Case 4 (cgroup v2 subtree mount): mount root "/tenant", process path "/tenant/job/worker"
    // Accessible hierarchy is <mount_point>/job/worker; "/job" ancestor has 7 GiB - 3 GiB = 4 GiB rem
    {
        const fs::path base = root / "v2_subtree_mount";
        write_txt(base / "memory.max", "max");
        write_txt(base / "memory.current", std::to_string(4ULL * kGiB));
        write_txt(base / "job" / "memory.max", std::to_string(7ULL * kGiB));
        write_txt(base / "job" / "memory.current", std::to_string(3ULL * kGiB));
        write_txt(base / "job" / "worker" / "memory.max", "max");
        write_txt(base / "job" / "worker" / "memory.current", std::to_string(1ULL * kGiB));

        auto res = ink::probe_cgroup_memory_from_proc(
            "0::/tenant/job/worker\n",
            make_mountinfo_v2("/tenant", base.string()));
        CHECK(res.status == ink::CgroupProbeStatus::Limited && res.remaining_bytes == 4ULL * kGiB);
    }

    // Case 5 (cgroup v1 combined/custom mount with subtree root): mount at .../cpu,memory with root "/tenant"
    {
        const fs::path mp = root / "v1_custom" / "cpu,memory";
        write_txt(mp / "memory.limit_in_bytes", "9223372036854771712");
        write_txt(mp / "memory.usage_in_bytes", std::to_string(2ULL * kGiB));
        write_txt(mp / "job" / "memory.limit_in_bytes", std::to_string(6ULL * kGiB));
        write_txt(mp / "job" / "memory.usage_in_bytes", std::to_string(2ULL * kGiB));
        write_txt(mp / "job" / "ctr" / "memory.limit_in_bytes", "9223372036854771712");
        write_txt(mp / "job" / "ctr" / "memory.usage_in_bytes", std::to_string(1ULL * kGiB));

        auto res = ink::probe_cgroup_memory_from_proc(
            "4:cpu,memory:/tenant/job/ctr\n",
            make_mountinfo_v1("/tenant", mp.string(), "rw,cpu,memory"));
        CHECK(res.status == ink::CgroupProbeStatus::Limited && res.remaining_bytes == 4ULL * kGiB);
    }

    // Case 6 (fail closed): path traversal (".."), unmatched mount root, missing mountinfo,
    // missing usage, AND missing/malformed limits at leaf and ancestor levels
    {
        const fs::path base = root / "v2_fail_closed";
        write_txt(base / "job" / "memory.max", std::to_string(8ULL * kGiB)); // missing memory.current!

        auto r_dotdot = ink::probe_cgroup_memory_from_proc(
            "0::/tenant/../escape\n", make_mountinfo_v2("/tenant", base.string()));
        CHECK(r_dotdot.status == ink::CgroupProbeStatus::Unresolved);

        auto r_nomatch = ink::probe_cgroup_memory_from_proc(
            "0::/other/job/worker\n", make_mountinfo_v2("/tenant", base.string()));
        CHECK(r_nomatch.status == ink::CgroupProbeStatus::Unresolved);

        auto r_empty_mi = ink::probe_cgroup_memory_from_proc(
            "0::/kubepods.slice/pod1.slice\n", "");
        CHECK(r_empty_mi.status == ink::CgroupProbeStatus::Unresolved);

        auto r_no_cur = ink::probe_cgroup_memory_from_proc(
            "0::/job\n", make_mountinfo_v2("/", base.string()));
        CHECK(r_no_cur.status == ink::CgroupProbeStatus::Unresolved);

        // Missing memory.max at leaf while memory.current exists -> fail closed (NOT Unlimited!)
        const fs::path leaf_miss = root / "v2_leaf_missing_limit";
        write_txt(leaf_miss / "pod" / "memory.max", "max");
        write_txt(leaf_miss / "pod" / "memory.current", std::to_string(2ULL * kGiB));
        write_txt(leaf_miss / "pod" / "ctr" / "memory.current", std::to_string(1ULL * kGiB));
        auto r_leaf_miss = ink::probe_cgroup_memory_from_proc(
            "0::/pod/ctr\n", make_mountinfo_v2("/", leaf_miss.string()));
        CHECK(r_leaf_miss.status == ink::CgroupProbeStatus::Unresolved);

        // Malformed memory.max at leaf ("corrupt") -> fail closed
        write_txt(leaf_miss / "pod" / "ctr" / "memory.max", "corrupt");
        auto r_leaf_bad = ink::probe_cgroup_memory_from_proc(
            "0::/pod/ctr\n", make_mountinfo_v2("/", leaf_miss.string()));
        CHECK(r_leaf_bad.status == ink::CgroupProbeStatus::Unresolved);

        // Missing or malformed memory.max at intermediate ancestor while leaf is readable -> fail closed
        const fs::path anc_bad = root / "v2_ancestor_bad_limit";
        write_txt(anc_bad / "pod" / "memory.max", "-123"); // malformed negative limit at ancestor!
        write_txt(anc_bad / "pod" / "memory.current", std::to_string(2ULL * kGiB));
        write_txt(anc_bad / "pod" / "ctr" / "memory.max", std::to_string(16ULL * kGiB));
        write_txt(anc_bad / "pod" / "ctr" / "memory.current", std::to_string(1ULL * kGiB));
        auto r_anc_bad = ink::probe_cgroup_memory_from_proc(
            "0::/pod/ctr\n", make_mountinfo_v2("/", anc_bad.string()));
        CHECK(r_anc_bad.status == ink::CgroupProbeStatus::Unresolved);

        // Missing memory.limit_in_bytes at v1 ancestor -> fail closed
        const fs::path v1_miss = root / "v1_ancestor_missing_limit";
        write_txt(v1_miss / "memory.limit_in_bytes", "9223372036854771712");
        write_txt(v1_miss / "memory.usage_in_bytes", "0");
        write_txt(v1_miss / "pod" / "memory.usage_in_bytes", std::to_string(2ULL * kGiB)); // missing limit_in_bytes!
        write_txt(v1_miss / "pod" / "ctr" / "memory.limit_in_bytes", "9223372036854771712");
        write_txt(v1_miss / "pod" / "ctr" / "memory.usage_in_bytes", std::to_string(1ULL * kGiB));
        auto r_v1_miss = ink::probe_cgroup_memory_from_proc(
            "4:memory:/pod/ctr\n", make_mountinfo_v1("/", v1_miss.string(), "rw,memory"));
        CHECK(r_v1_miss.status == ink::CgroupProbeStatus::Unresolved);

        // Confirmed v2 memory controller absence (no memory.max/current, cgroup.controllers lacks "memory") -> Unlimited
        const fs::path v2_nomem = root / "v2_no_mem_ctrl";
        write_txt(v2_nomem / "slice" / "cgroup.controllers", "cpu io pids");
        auto r_v2_nomem = ink::probe_cgroup_memory_from_proc(
            "0::/slice\n", make_mountinfo_v2("/", v2_nomem.string()));
        CHECK(r_v2_nomem.status == ink::CgroupProbeStatus::Unlimited);
    }

#if defined(__linux__)
    // Sanity check on live Linux host: probe resolves without spuriously failing closed
    {
        bool live_known = false;
        double live_gib = ink::read_host_mem_available_gib(&live_known);
        CHECK(live_known && live_gib > 0.0);
    }
#endif

    fs::remove_all(root, ec);
    ++g_pass;
    std::printf("[PASS] test_cgroup_hierarchy_discovery (mountinfo v2/v1 subtree, ancestors, fail-closed)\n");
    return 0;
}

static int test_ssd_roundtrip_fp8_and_bf16() {
    CHECK(run_ssd_roundtrip(true) == 0);
    CHECK(run_ssd_roundtrip(false) == 0);
    ++g_pass;
    std::printf("[PASS] test_ssd_roundtrip_fp8_and_bf16 (Tier-2 RAM <-> Tier-3 NVMe bit-exact)\n");
    return 0;
}

static int test_env_precedence_and_compat() {
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(6.5, "12.0", "8.0") - 6.5) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(0.0, "12.0", "8.0") - 0.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "12.0", "8.0") - 12.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "0", "8.0") - 0.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, nullptr, "8.0") - 8.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "", "4.5") - 4.5) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "invalid", "3.5") - 3.5) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "-2.0", "2.5") - 2.5) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, "nan", "inf") - (-1.0)) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_ram_gb(-1.0, nullptr, nullptr) - (-1.0)) < 1e-6);

    CHECK(std::fabs(ink::resolve_hicache_headroom_gb("6.0", "10.0") - 6.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_headroom_gb(nullptr, "10.0") - 10.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_headroom_gb("0.5", "10.0") - 2.0) < 1e-6);
    CHECK(std::fabs(ink::resolve_hicache_headroom_gb("bad", "bad") - 4.0) < 1e-6);

    ++g_pass;
    std::printf("[PASS] test_env_precedence_and_compat\n");
    return 0;
}

static int test_uma_tier2_bypass_and_tier3_ssd() {
    ink::HiCacheBudgetRequest uma{};
    uma.unified_memory = true;
    uma.low_mem = true;
    uma.vram_total_gib = 16.0;
    uma.host_mem_avail_gib = 12.0;
    uma.host_mem_known = true;
    uma.requested_ram_gb = 4.0;
    uma.max_slots = 1;
    uma.max_seq_len = 32768;
    uma.bytes_per_block = kQ4Bf16BlkBytes;
    uma.bytes_per_snapshot = kQ4SnapBytes;

    auto plan = ink::compute_hicache_plan(uma);
    CHECK(!plan.host_backed);
    CHECK(plan.enabled);
    CHECK(plan.reason == "tier1_uma_bypass_tier2");

    uma.requested_ram_gb = -1.0;
    auto auto_plan = ink::compute_hicache_plan(uma);
    CHECK(!auto_plan.host_backed);
    CHECK(auto_plan.enabled);

    CHECK(ink::hicache_should_use_tier3_ssd("/tmp/ssd_cache", true, 1));
    CHECK(!ink::hicache_should_use_tier3_ssd("", true, 1));
    CHECK(!ink::hicache_should_use_tier3_ssd("/tmp/ssd_cache", false, 1));
    CHECK(!ink::hicache_should_use_tier3_ssd("/tmp/ssd_cache", true, 2));

    ++g_pass;
    std::printf("[PASS] test_uma_tier2_bypass_and_tier3_ssd\n");
    return 0;
}

static int test_inkling_and_generic_blob_roundtrip() {
    static constexpr size_t kInklingFp8BlkBytes = 528ULL * 1024ULL;
    static constexpr size_t kInklingSnapBytes = 105ULL * 1024ULL * 1024ULL;

    ink::HiCacheBudgetRequest ink_req{};
    ink_req.low_mem = true;
    ink_req.vram_total_gib = 6.0;
    ink_req.host_mem_avail_gib = 16.0;
    ink_req.host_mem_known = true;
    ink_req.requested_ram_gb = -1.0;
    ink_req.os_headroom_gb = 4.0;
    ink_req.max_slots = 1;
    ink_req.max_seq_len = 65536;
    ink_req.bytes_per_block = kInklingFp8BlkBytes;
    ink_req.bytes_per_snapshot = kInklingSnapBytes;

    auto ink_plan = ink::compute_hicache_plan(ink_req);
    CHECK(ink_plan.enabled);
    CHECK(ink_plan.host_backed);
    CHECK(ink_plan.num_kv_blocks >= 1024);
    CHECK(ink_plan.num_snapshots >= 2 && ink_plan.num_snapshots <= 16);

    ink_req.snapshots_only_host = true;
    ink_req.requested_ram_gb = 0.25;
    auto ink_snap_only = ink::compute_hicache_plan(ink_req);
    CHECK(ink_snap_only.enabled);
    CHECK(ink_snap_only.host_backed);
    CHECK(ink_snap_only.num_snapshots == 2);
    CHECK(ink_snap_only.kv_pool_gib == 0.0);

    const int n_layers = 2;
    const int num_pool_blocks = 4;
    const int num_blocks = 2;
    const size_t blk_bytes = 128;
    std::vector<std::vector<uint8_t>> src_k(n_layers, std::vector<uint8_t>(num_pool_blocks * blk_bytes, 0));
    std::vector<std::vector<uint8_t>> src_v(n_layers, std::vector<uint8_t>(num_pool_blocks * blk_bytes, 0));
    std::vector<uint8_t> src_snap_a(64);
    std::vector<uint8_t> src_snap_b(96);
    for (int l = 0; l < n_layers; ++l) {
        for (size_t i = 0; i < src_k[l].size(); ++i) {
            src_k[l][i] = static_cast<uint8_t>((l * 31 + i) & 0xFF);
            src_v[l][i] = static_cast<uint8_t>((l * 17 + i + 7) & 0xFF);
        }
    }
    for (size_t i = 0; i < src_snap_a.size(); ++i) src_snap_a[i] = static_cast<uint8_t>((i * 5 + 3) & 0xFF);
    for (size_t i = 0; i < src_snap_b.size(); ++i) src_snap_b[i] = static_cast<uint8_t>((i * 9 + 11) & 0xFF);

    std::vector<ink::HiCacheKvBlockPlane> src_planes;
    for (int l = 0; l < n_layers; ++l) {
        src_planes.push_back({src_k[l].data(), nullptr, blk_bytes});
        src_planes.push_back({src_v[l].data(), nullptr, blk_bytes});
    }
    std::vector<ink::HiCacheBlobSlice> src_slices = {
        {src_snap_a.data(), nullptr, src_snap_a.size()},
        {src_snap_b.data(), nullptr, src_snap_b.size()},
    };

    ink::SsdKvEntryHeader hdr{};
    hdr.num_blocks = static_cast<uint32_t>(num_blocks);
    hdr.num_global_visits = static_cast<uint32_t>(n_layers);
    hdr.num_local_visits = 2;
    hdr.kv_dim = 64;
    hdr.num_kv_heads = 2;
    hdr.hidden_size = 128;
    hdr.local_cap = 4;
    hdr.flags = ink::kSsdKvFlagLocalFp8;

    std::vector<int64_t> tokens(static_cast<size_t>(num_blocks) * ink::kKvBlockSize);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int64_t>(1000 + i);
    std::vector<int32_t> src_phys = {3, 1};
    ink::SsdKvPayload payload{};
    CHECK(ink::hicache_pack_kv_blocks_and_snapshot(
        hdr, tokens, num_blocks, num_pool_blocks, src_phys,
        static_cast<int32_t>(tokens.size()), src_planes, src_slices, payload));

    std::vector<std::vector<uint8_t>> dst_k(n_layers, std::vector<uint8_t>(num_pool_blocks * blk_bytes, 0));
    std::vector<std::vector<uint8_t>> dst_v(n_layers, std::vector<uint8_t>(num_pool_blocks * blk_bytes, 0));
    std::vector<uint8_t> dst_snap_a(64, 0);
    std::vector<uint8_t> dst_snap_b(96, 0);
    std::vector<ink::HiCacheKvBlockPlane> dst_planes;
    for (int l = 0; l < n_layers; ++l) {
        dst_planes.push_back({nullptr, dst_k[l].data(), blk_bytes});
        dst_planes.push_back({nullptr, dst_v[l].data(), blk_bytes});
    }
    std::vector<ink::HiCacheBlobSlice> dst_slices = {
        {nullptr, dst_snap_a.data(), dst_snap_a.size()},
        {nullptr, dst_snap_b.data(), dst_snap_b.size()},
    };

    std::vector<int32_t> dst_phys = {0, 2};
    int32_t out_pos = 0;
    CHECK(ink::hicache_unpack_kv_blocks_and_snapshot(
        payload, num_pool_blocks, dst_phys, dst_planes, dst_slices, &out_pos));
    CHECK(out_pos == static_cast<int32_t>(tokens.size()));
    CHECK(dst_snap_a == src_snap_a);
    CHECK(dst_snap_b == src_snap_b);
    for (int l = 0; l < n_layers; ++l) {
        for (int b = 0; b < num_blocks; ++b) {
            CHECK(std::memcmp(
                dst_k[l].data() + static_cast<size_t>(dst_phys[b]) * blk_bytes,
                src_k[l].data() + static_cast<size_t>(src_phys[b]) * blk_bytes,
                blk_bytes) == 0);
            CHECK(std::memcmp(
                dst_v[l].data() + static_cast<size_t>(dst_phys[b]) * blk_bytes,
                src_v[l].data() + static_cast<size_t>(src_phys[b]) * blk_bytes,
                blk_bytes) == 0);
        }
    }

    ink::SsdKvPayload bad = payload;
    bad.local_snap_raw.pop_back();
    CHECK(!ink::hicache_unpack_kv_blocks_and_snapshot(
        bad, num_pool_blocks, dst_phys, dst_planes, dst_slices, &out_pos));

    ++g_pass;
    std::printf("[PASS] test_inkling_and_generic_blob_roundtrip\n");
    return 0;
}

static int test_ergo_hicache_ssd_ring_roundtrip() {
    ink::ErgoConfig cfg;
    cfg.num_hidden_layers = 4;
    cfg.global_attention_every_n_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 8;
    cfg.local_attention_window = 128;

    const int local_cap = 192;
    const int max_seq = 512;
    const int num_blocks = 4;
    const int pos = num_blocks * ink::kKvBlockSize;

    for (bool fp8_global : {true, false}) {
        const auto geom = ink::compute_ergo_hicache_geometry(cfg, 1, 0, max_seq, fp8_global);
        CHECK(geom.num_global_layers == 2);
        CHECK(geom.num_local_layers == 2);
        CHECK(geom.kv_dim_local == 16);
        CHECK(geom.local_window == 128);

        const size_t g_layer_bytes = static_cast<size_t>(max_seq) * static_cast<size_t>(geom.kv_dim_local) * geom.global_elem_bytes;
        const size_t l_layer_bytes = static_cast<size_t>(local_cap) * static_cast<size_t>(geom.kv_dim_local) * 2u;

        std::vector<std::vector<uint8_t>> src_gk(geom.num_global_layers, std::vector<uint8_t>(g_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> src_gv(geom.num_global_layers, std::vector<uint8_t>(g_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> src_lk(geom.num_local_layers, std::vector<uint8_t>(l_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> src_lv(geom.num_local_layers, std::vector<uint8_t>(l_layer_bytes, 0));

        for (int g = 0; g < geom.num_global_layers; ++g) {
            for (size_t i = 0; i < g_layer_bytes; ++i) {
                src_gk[g][i] = static_cast<uint8_t>((g * 29 + i * 7 + (fp8_global ? 1 : 3)) & 0xFF);
                src_gv[g][i] = static_cast<uint8_t>((g * 43 + i * 11 + 5) & 0xFF);
            }
        }
        for (int l = 0; l < geom.num_local_layers; ++l) {
            for (size_t i = 0; i < l_layer_bytes; ++i) {
                src_lk[l][i] = static_cast<uint8_t>((l * 19 + i * 13 + 9) & 0xFF);
                src_lv[l][i] = static_cast<uint8_t>((l * 37 + i * 17 + 2) & 0xFF);
            }
        }

        std::vector<const uint8_t*> src_gk_ptrs, src_gv_ptrs, src_lk_ptrs, src_lv_ptrs;
        for (int g = 0; g < geom.num_global_layers; ++g) {
            src_gk_ptrs.push_back(src_gk[g].data());
            src_gv_ptrs.push_back(src_gv[g].data());
        }
        for (int l = 0; l < geom.num_local_layers; ++l) {
            src_lk_ptrs.push_back(src_lk[l].data());
            src_lv_ptrs.push_back(src_lv[l].data());
        }

        std::vector<int64_t> tokens(static_cast<size_t>(pos) + 16);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<int64_t>(5000 + i);

        ink::SsdKvPayload payload{};
        CHECK(ink::ergo_pack_slot_ssd_payload(
            geom, cfg.hidden_size, local_cap, tokens, num_blocks,
            src_gk_ptrs, src_gv_ptrs, src_lk_ptrs, src_lv_ptrs, payload));

        const std::string tmp_dir = "/tmp/warpgrid_ergo_ssd_test_" + std::to_string(getpid()) + (fp8_global ? "_fp8" : "_bf16");
        std::filesystem::remove_all(tmp_dir);
        ink::SsdPrefixCacheStore ssd;
        ssd.init(tmp_dir, 0xE260CAFE12345678ULL ^ (fp8_global ? 1ULL : 2ULL), 1.0);
        CHECK(ssd.enabled());
        CHECK(ssd.save(std::move(payload)));

        ink::SsdKvPayload loaded{};
        CHECK(ssd.load_longest_match(tokens, loaded));
        CHECK(static_cast<int>(loaded.hdr.num_blocks) == num_blocks);

        ink::SsdKvPayload loaded_exact{};
        std::vector<int64_t> exact_toks(tokens.begin(), tokens.begin() + pos);
        CHECK(ssd.load_exact_prefix(exact_toks, num_blocks, loaded_exact));
        CHECK(loaded_exact.global_kv_raw == loaded.global_kv_raw);
        CHECK(loaded_exact.local_snap_raw == loaded.local_snap_raw);

        std::vector<std::vector<uint8_t>> dst_gk(geom.num_global_layers, std::vector<uint8_t>(g_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> dst_gv(geom.num_global_layers, std::vector<uint8_t>(g_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> dst_lk(geom.num_local_layers, std::vector<uint8_t>(l_layer_bytes, 0));
        std::vector<std::vector<uint8_t>> dst_lv(geom.num_local_layers, std::vector<uint8_t>(l_layer_bytes, 0));
        std::vector<uint8_t*> dst_gk_ptrs, dst_gv_ptrs, dst_lk_ptrs, dst_lv_ptrs;
        for (int g = 0; g < geom.num_global_layers; ++g) {
            dst_gk_ptrs.push_back(dst_gk[g].data());
            dst_gv_ptrs.push_back(dst_gv[g].data());
        }
        for (int l = 0; l < geom.num_local_layers; ++l) {
            dst_lk_ptrs.push_back(dst_lk[l].data());
            dst_lv_ptrs.push_back(dst_lv[l].data());
        }

        int32_t restored_pos = 0;
        CHECK(ink::ergo_unpack_slot_ssd_payload(
            geom, cfg.hidden_size, local_cap, loaded,
            dst_gk_ptrs, dst_gv_ptrs, dst_lk_ptrs, dst_lv_ptrs, &restored_pos));
        CHECK(restored_pos == pos);

        const size_t used_global_bytes = static_cast<size_t>(pos) * static_cast<size_t>(geom.kv_dim_local) * geom.global_elem_bytes;
        for (int g = 0; g < geom.num_global_layers; ++g) {
            CHECK(std::memcmp(dst_gk[g].data(), src_gk[g].data(), used_global_bytes) == 0);
            CHECK(std::memcmp(dst_gv[g].data(), src_gv[g].data(), used_global_bytes) == 0);
        }

        const size_t row_bytes = static_cast<size_t>(geom.kv_dim_local) * 2u;
        const int live_start = std::max(0, pos - geom.local_window);
        for (int l = 0; l < geom.num_local_layers; ++l) {
            for (int t = live_start; t < pos; ++t) {
                const size_t ring_idx = static_cast<size_t>(t % local_cap);
                CHECK(std::memcmp(dst_lk[l].data() + ring_idx * row_bytes,
                                  src_lk[l].data() + ring_idx * row_bytes, row_bytes) == 0);
                CHECK(std::memcmp(dst_lv[l].data() + ring_idx * row_bytes,
                                  src_lv[l].data() + ring_idx * row_bytes, row_bytes) == 0);
            }
        }

        std::filesystem::remove_all(tmp_dir);
    }

    {
        const std::string shared_base = "/tmp/warpgrid_ergo_tp2_shared_" + std::to_string(getpid());
        std::filesystem::remove_all(shared_base);
        const auto g0 = ink::compute_ergo_hicache_geometry(cfg, 2, 0, max_seq, true);
        const auto g1 = ink::compute_ergo_hicache_geometry(cfg, 2, 1, max_seq, true);
        const size_t g_bytes = static_cast<size_t>(max_seq) * static_cast<size_t>(g0.kv_dim_local);
        const size_t l_bytes = static_cast<size_t>(local_cap) * static_cast<size_t>(g0.kv_dim_local) * 2u;
        std::vector<std::vector<uint8_t>> r0_gk(g0.num_global_layers, std::vector<uint8_t>(g_bytes, 0x11));
        std::vector<std::vector<uint8_t>> r0_gv(g0.num_global_layers, std::vector<uint8_t>(g_bytes, 0x22));
        std::vector<std::vector<uint8_t>> r0_lk(g0.num_local_layers, std::vector<uint8_t>(l_bytes, 0x33));
        std::vector<std::vector<uint8_t>> r0_lv(g0.num_local_layers, std::vector<uint8_t>(l_bytes, 0x44));
        std::vector<std::vector<uint8_t>> r1_gk(g1.num_global_layers, std::vector<uint8_t>(g_bytes, 0x55));
        std::vector<std::vector<uint8_t>> r1_gv(g1.num_global_layers, std::vector<uint8_t>(g_bytes, 0x66));
        std::vector<std::vector<uint8_t>> r1_lk(g1.num_local_layers, std::vector<uint8_t>(l_bytes, 0x77));
        std::vector<std::vector<uint8_t>> r1_lv(g1.num_local_layers, std::vector<uint8_t>(l_bytes, 0x88));

        std::vector<const uint8_t*> p0_gk, p0_gv, p0_lk, p0_lv, p1_gk, p1_gv, p1_lk, p1_lv;
        for (int i = 0; i < g0.num_global_layers; ++i) {
            p0_gk.push_back(r0_gk[i].data()); p0_gv.push_back(r0_gv[i].data());
            p1_gk.push_back(r1_gk[i].data()); p1_gv.push_back(r1_gv[i].data());
        }
        for (int i = 0; i < g0.num_local_layers; ++i) {
            p0_lk.push_back(r0_lk[i].data()); p0_lv.push_back(r0_lv[i].data());
            p1_lk.push_back(r1_lk[i].data()); p1_lv.push_back(r1_lv[i].data());
        }

        std::vector<int64_t> tp_toks(static_cast<size_t>(pos) + 8);
        for (size_t i = 0; i < tp_toks.size(); ++i) tp_toks[i] = static_cast<int64_t>(9000 + i);
        ink::SsdKvPayload pay0{}, pay1{};
        CHECK(ink::ergo_pack_slot_ssd_payload(g0, cfg.hidden_size, local_cap, tp_toks, num_blocks, p0_gk, p0_gv, p0_lk, p0_lv, pay0));
        CHECK(ink::ergo_pack_slot_ssd_payload(g1, cfg.hidden_size, local_cap, tp_toks, num_blocks, p1_gk, p1_gv, p1_lk, p1_lv, pay1));

        ink::SsdPrefixCacheStore ssd0, ssd1;
        ssd0.init(ink::ergo_namespace_ssd_cache_dir(shared_base, 2, 0), 0xAAA0000000000000ULL, 1.0);
        ssd1.init(ink::ergo_namespace_ssd_cache_dir(shared_base, 2, 1), 0xBBB0000000000001ULL, 1.0);
        CHECK(ssd0.enabled() && ssd1.enabled());
        CHECK(ssd0.save(std::move(pay0)));
        CHECK(ssd1.save(std::move(pay1)));

        ink::SsdKvPayload out0{}, out1{};
        CHECK(ssd0.load_longest_match(tp_toks, out0));
        CHECK(ssd1.load_longest_match(tp_toks, out1));
        CHECK(!out0.global_kv_raw.empty() && out0.global_kv_raw[0] == 0x11);
        CHECK(!out1.global_kv_raw.empty() && out1.global_kv_raw[0] == 0x55);
        std::filesystem::remove_all(shared_base);
    }

    ++g_pass;
    std::printf("[PASS] test_ergo_hicache_ssd_ring_roundtrip\n");
    return 0;
}

int main() {
    if (test_auto_hicache_low_mem_6gib_gpu() != 0) return 1;
    if (test_tight_ram_headroom_safety_guard() != 0) return 1;
    if (test_high_vram_default_and_explicit_hicache() != 0) return 1;
    if (test_cgroup_hierarchy_discovery() != 0) return 1;
    if (test_ssd_roundtrip_fp8_and_bf16() != 0) return 1;
    if (test_env_precedence_and_compat() != 0) return 1;
    if (test_uma_tier2_bypass_and_tier3_ssd() != 0) return 1;
    if (test_inkling_and_generic_blob_roundtrip() != 0) return 1;
    if (test_ergo_hicache_ssd_ring_roundtrip() != 0) return 1;
    std::printf("SPEC-23 HiCache host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
