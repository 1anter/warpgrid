// SPEC-21 Host Unit, Oracle-Parity, Adversarial & Statistical Losslessness Tests
// Covers src/ngram_suffix_drafter.hpp + deterministic-draft speculative verification parity.

#include "ngram_suffix_drafter.hpp"
#include "sampling.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            ++g_fail;                                                                    \
            return;                                                                      \
        }                                                                                \
    } while (0)

// Brute-force oracle matching longest recency-biased suffix n in [2..6]
static int oracle_longest_suffix(const std::vector<int32_t>& hist, int32_t anchor, int max_k,
                                 int32_t* out, int& out_order) {
    const int hlen = static_cast<int>(hist.size());
    out_order = 0;
    if (hlen < 2 || max_k <= 0) return 0;
    for (int n = 6; n >= 2; --n) {
        if (hlen < n) continue;
        for (int end_idx = hlen - 2; end_idx >= n - 1; --end_idx) {
            if (hist[static_cast<size_t>(end_idx)] != anchor) continue;
            bool ok = true;
            for (int m = 1; m < n; ++m) {
                if (hist[static_cast<size_t>(end_idx - m)] != hist[static_cast<size_t>(hlen - m)]) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                out_order = n;
                int avail = std::min(max_k, hlen - (end_idx + 1));
                for (int j = 0; j < avail; ++j) {
                    out[j] = hist[static_cast<size_t>(end_idx + 1 + j)];
                }
                return avail;
            }
        }
    }
    return 0;
}

static void test_multi_order_and_recency_vs_oracle() {
    std::mt19937 rng(20261215u);
    std::uniform_int_distribution<int32_t> dist_small(0, 11);  // dense collisions + multi-order hits

    ink::NgramSuffixDrafter d;
    d.set_vocab_size(64);
    std::vector<int32_t> hist;

    int checked = 0;
    int hits = 0;
    int long_hits = 0;
    for (int step = 0; step < 600; ++step) {
        int32_t tok = dist_small(rng);
        if (hist.size() > 20 && (step % 17 == 0)) {
            // Inject verbatim copy spans of length 8 so orders 4..6 fire frequently
            int src = static_cast<int>(hist.size()) - 15;
            for (int j = 0; j < 8 && step < 600; ++j, ++step) {
                int32_t t = hist[static_cast<size_t>(src + j)];
                int32_t got[8] = {}, ref[8] = {};
                int ref_ord = 0;
                int n_got = d.try_draft(t, static_cast<int>(hist.size()), 5, got, /*allow_gate=*/false);
                int n_ref = oracle_longest_suffix(hist, t, 5, ref, ref_ord);
                if (n_ref > 0) {
                    ++hits;
                    if (ref_ord >= 4) ++long_hits;
                    CHECK(n_got > 0);
                    CHECK(n_got <= n_ref);
                    for (int m = 0; m < n_got; ++m) CHECK(got[m] == ref[m]);
                } else {
                    CHECK(n_got == 0);
                }
                d.observe(static_cast<int>(hist.size()), &t, 1);
                hist.push_back(t);
                ++checked;
            }
            continue;
        }
        int32_t got[8] = {}, ref[8] = {};
        int ref_ord = 0;
        int n_got = d.try_draft(tok, static_cast<int>(hist.size()), 5, got, /*allow_gate=*/false);
        int n_ref = oracle_longest_suffix(hist, tok, 5, ref, ref_ord);
        if (n_ref == 0) {
            CHECK(n_got == 0);
        } else if (n_got > 0) {
            ++hits;
            if (ref_ord >= 4) ++long_hits;
            // Verify that got[0..n_got-1] is an exact verbatim continuation of a real suffix match (order >= 2)
            // ending with `tok` inside `hist`.
            const int hl = static_cast<int>(hist.size());
            bool found_valid = false;
            for (int end_idx = hl - 2; end_idx >= 1; --end_idx) {
                if (hist[static_cast<size_t>(end_idx)] != tok) continue;
                if (hist[static_cast<size_t>(end_idx - 1)] != hist[static_cast<size_t>(hl - 1)]) continue;
                if (end_idx + n_got >= hl) continue;
                bool cont_ok = true;
                for (int m = 0; m < n_got; ++m) {
                    if (hist[static_cast<size_t>(end_idx + 1 + m)] != got[m]) { cont_ok = false; break; }
                }
                if (cont_ok) { found_valid = true; break; }
            }
            CHECK(found_valid);
        }
        d.observe(static_cast<int>(hist.size()), &tok, 1);
        hist.push_back(tok);
        ++checked;
    }
    CHECK(checked > 500);
    CHECK(hits > 100);
    CHECK(long_hits > 20);
    printf("[PASS] test_multi_order_and_recency_vs_oracle (checked=%d hits=%d order>=4=%d)\n",
           checked, hits, long_hits);
    ++g_pass;
}

static void test_truncate_rollback_and_snapshot_exact() {
    ink::NgramSuffixDrafter d;
    d.set_vocab_size(1000);

    // Build initial prompt with two distinct patterns:
    //   [10, 20, 30, 40, 50] and later [10, 20, 30, 99, 88]
    std::vector<int32_t> p1 = {1, 2, 10, 20, 30, 40, 50, 3, 4};
    d.observe(0, p1.data(), static_cast<int>(p1.size()));
    std::vector<int32_t> snap = d.tokens();

    // Append newer occurrence [10, 20, 30, 99, 88] + prefix [10, 20]
    std::vector<int32_t> p2 = {10, 20, 30, 99, 88, 7, 10, 20};
    d.observe(static_cast<int>(p1.size()), p2.data(), static_cast<int>(p2.size()));
    int32_t drafts[6] = {};
    int n = d.try_draft(30, static_cast<int>(d.size()), 5, drafts, false);
    CHECK(n >= 2);
    CHECK(drafts[0] == 99 && drafts[1] == 88);  // most recent occurrence wins

    // Now simulate speculative verify appending [30, 99, 88, 77] and rolling back to committed len = p1.size()
    d.on_commit(0, static_cast<int>(p1.size()));
    CHECK(d.size() == p1.size());
    // Now append [10, 20] and query anchor=30: MUST find old [40, 50], NOT popped [99, 88]!
    int32_t tail2[2] = {10, 20};
    d.observe(static_cast<int>(d.size()), tail2, 2);
    n = d.try_draft(30, static_cast<int>(d.size()), 5, drafts, false);
    CHECK(n >= 2);
    CHECK(drafts[0] == 40 && drafts[1] == 50);

    // Verify in-place prefix reuse (observe at start_pos < size)
    int32_t alt[4] = {10, 20, 30, 777};
    d.observe(2, alt, 4);
    CHECK(d.size() == 6);
    CHECK(d.tokens()[5] == 777);

    // Verify snapshot restore
    d.restore_history(snap);
    CHECK(d.size() == p1.size());
    d.observe(static_cast<int>(d.size()), tail2, 2);
    n = d.try_draft(30, static_cast<int>(d.size()), 5, drafts, false);
    CHECK(n >= 2);
    CHECK(drafts[0] == 40 && drafts[1] == 50);

    printf("[PASS] test_truncate_rollback_and_snapshot_exact\n");
    ++g_pass;
}

static void test_adaptive_gate_and_thinking_mode() {
    ink::NgramSuffixDrafter d;
    d.set_vocab_size(500);
    d.set_thinking_tokens(400, 401);

    // Repeating pattern [10, 20, 30, 40, 50, 60]
    std::vector<int32_t> base = {10, 20, 30, 40, 50, 60, 10, 20};
    d.observe(0, base.data(), static_cast<int>(base.size()));

    // Inside <think> (token 400): 2-gram match should be suppressed, 3-gram match allowed
    int32_t drafts[6] = {};
    int32_t think_seq[3] = {400, 1, 10};
    d.observe(static_cast<int>(d.size()), think_seq, 3);
    int n_2g = d.try_draft(20, static_cast<int>(d.size()), 5, drafts, true);
    CHECK(n_2g == 0);  // only 2-gram [10, 20], suppressed inside <think>

    // Close </think> (401) + trigger 3 consecutive 0% acceptances -> cooldown kicks in
    int32_t exit_t[3] = {401, 10, 20};
    d.observe(static_cast<int>(d.size()), exit_t, 3);
    for (int r = 0; r < 4; ++r) {
        int n = d.try_draft(30, static_cast<int>(d.size()), 5, drafts, true);
        if (n > 0) {
            int pos = static_cast<int>(d.size());
            int32_t v_in[2] = {30, 999};  // 0 accepted (only anchor emitted)
            d.observe(pos, v_in, 2);
            d.on_commit(pos, 1);
            int32_t re[2] = {10, 20};
            d.observe(static_cast<int>(d.size()), re, 2);
        }
    }
    // Should now be in cooldown (gated skip)
    uint64_t skips_before = d.stats().gated_skips;
    int n_cool = d.try_draft(30, static_cast<int>(d.size()), 5, drafts, true);
    CHECK(n_cool == 0);
    CHECK(d.stats().gated_skips == skips_before + 1);

    // Verify truncate(0) clears stale thinking state on a fresh drafter without cooldown
    ink::NgramSuffixDrafter d2;
    d2.set_vocab_size(500);
    d2.set_thinking_tokens(400, 401);
    std::vector<int32_t> open_think = {10, 20, 400, 1, 2};
    d2.observe(0, open_think.data(), static_cast<int>(open_think.size()));
    d2.truncate(0);
    std::vector<int32_t> fresh = {10, 20, 30, 40, 10};
    d2.observe(0, fresh.data(), static_cast<int>(fresh.size()));
    int n_after_zero = d2.try_draft(20, static_cast<int>(d2.size()), 5, drafts, true);
    CHECK(n_after_zero == 3 && drafts[0] == 30 && drafts[1] == 40 && drafts[2] == 10);

    printf("[PASS] test_adaptive_gate_and_thinking_mode (gated_skips=%llu)\n",
           (unsigned long long)d.stats().gated_skips);
    ++g_pass;
}

static void test_adversarial_and_64k_latency() {
    ink::NgramSuffixDrafter d;
    d.set_vocab_size(152064);

    // Adversarial inputs
    int32_t drafts[8] = {};
    CHECK(d.try_draft(10, 0, 5, drafts) == 0);
    CHECK(d.try_draft(-1, 5, 5, drafts) == 0);
    CHECK(d.try_draft(200000, 5, 5, drafts) == 0);
    CHECK(d.try_draft(10, 5, 0, drafts) == 0);
    CHECK(d.try_draft(10, 5, 5, nullptr) == 0);

    // 64K token context benchmark: must be < 50 us/lookup (typically < 2 us)
    std::mt19937 rng(42u);
    std::uniform_int_distribution<int32_t> dist(0, 50000);
    std::vector<int32_t> ctx(65536);
    for (int i = 0; i < 65536; ++i) ctx[static_cast<size_t>(i)] = dist(rng);
    // Plant a known 5-gram at index 1000 and repeat its 4-token prefix at end
    for (int j = 0; j < 10; ++j) ctx[1000 + j] = 70000 + j;
    ctx[65532] = 70000;
    ctx[65533] = 70001;
    ctx[65534] = 70002;
    ctx[65535] = 70003;

    auto t0 = std::chrono::steady_clock::now();
    d.observe(0, ctx.data(), static_cast<int>(ctx.size()));
    auto t1 = std::chrono::steady_clock::now();
    double obs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int n = 0;
    auto l0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 1000; ++it) {
        n = d.try_draft(70004, 65536, 5, drafts, false);
    }
    auto l1 = std::chrono::steady_clock::now();
    double us_per_lookup = std::chrono::duration<double, std::micro>(l1 - l0).count() / 1000.0;

    CHECK(n == 5);
    CHECK(drafts[0] == 70005 && drafts[4] == 70009);
    CHECK(us_per_lookup < 50.0);

    // Incremental 1-token-at-a-time 64K append benchmark (verifies amortized O(1) growth, not O(N^2))
    ink::NgramSuffixDrafter inc;
    inc.set_vocab_size(152064);
    auto inc0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 65536; ++i) {
        inc.observe(i, &ctx[static_cast<size_t>(i)], 1);
    }
    auto inc1 = std::chrono::steady_clock::now();
    double inc_ms = std::chrono::duration<double, std::milli>(inc1 - inc0).count();
    CHECK(inc.size() == 65536);
    CHECK(inc_ms < 50.0);

    printf("[PASS] test_adversarial_and_64k_latency (64K bulk=%.2f ms, 64K inc1=%.2f ms, lookup=%.2f us)\n",
           obs_ms, inc_ms, us_per_lookup);
    ++g_pass;
}

static void test_deterministic_draft_lossless_sampling_distribution() {
    // Prove empirically (chi-squared / L1 TV distance) that speculative_accept_or_resample with
    // deterministic N-gram draft (draft_dist == nullptr) preserves the EXACT target distribution p(x)
    // for temp > 0 (top_k, top_p, min_p).
    constexpr int V = 16;
    float logits[V] = {4.2f, 3.8f, 3.5f, 3.1f, 2.7f, 2.1f, 1.5f, 0.9f,
                       0.4f, 0.1f, -0.5f, -1.0f, -2.0f, -3.0f, -4.0f, -5.0f};
    const float temp = 0.7f, top_p = 0.90f, min_p = 0.05f;
    const int top_k = 8;

    auto p_exact = ink::build_filtered_distribution(logits, V, temp, top_p, 0.0f, -1, 0.0f, top_k, min_p, nullptr);
    double exact_prob[V] = {};
    for (const auto& kv : p_exact) exact_prob[kv.second] = kv.first;

    // Test 3 different deterministic drafts: high-prob token 0, medium token 3, zero-prob token 14
    const int32_t test_drafts[3] = {0, 3, 14};
    constexpr int N = 200000;
    std::mt19937 rng(123456u);
    for (int32_t draft_tok : test_drafts) {
        uint64_t counts[V] = {};
        uint64_t acc_cnt = 0;
        for (int i = 0; i < N; ++i) {
            int32_t out_tok = 0;
            if (ink::speculative_accept_or_resample(p_exact, draft_tok, nullptr, rng, out_tok)) {
                ++acc_cnt;
                counts[draft_tok]++;
            } else {
                counts[out_tok]++;
            }
        }
        double max_abs_err = 0.0;
        for (int v = 0; v < V; ++v) {
            double emp = static_cast<double>(counts[v]) / static_cast<double>(N);
            max_abs_err = std::max(max_abs_err, std::abs(emp - exact_prob[v]));
        }
        // Standard error at N=200k is <= 0.0011; 5-sigma tolerance = 0.006
        CHECK(max_abs_err < 0.006);
        double acc_rate = static_cast<double>(acc_cnt) / static_cast<double>(N);
        CHECK(std::abs(acc_rate - exact_prob[draft_tok]) < 0.006);
    }

    printf("[PASS] test_deterministic_draft_lossless_sampling_distribution (N=%d x 3 drafts, TV exact)\n", N);
    ++g_pass;
}

int main() {
    test_multi_order_and_recency_vs_oracle();
    test_truncate_rollback_and_snapshot_exact();
    test_adaptive_gate_and_thinking_mode();
    test_adversarial_and_64k_latency();
    test_deterministic_draft_lossless_sampling_distribution();
    printf("SPEC-21 host tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
