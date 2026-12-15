"""Unit tests for the standardized PR quality + throughput harness (bench/pr_check.py)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.pr_check import (
    NonStreamResult,
    PrCheckError,
    StreamResult,
    build_prompt,
    check_coherence_and_code,
    check_health_and_models,
    check_stop_sequences,
    check_streaming_parity,
    compare_baseline,
    main,
    make_payload,
    render_markdown,
    run_pr_check,
    stream_chat_detailed,
)
from bench.spec import Compiler, CorpusItem, Suite, load_suite
from bench.store import DEFAULT_SUITE
from bench.tests.fake_server import FakeServer


def _make_baseline(decode_p50: float = 100.0, prefill_p50: float = 500.0, ttft_p50: float = 20.0,
                   agg_p50: float = 320.0, turn_p50: float = 80.0, quality_ok: bool = True) -> dict:
    return {
        "schema": 1,
        "kind": "pr_check",
        "label": "baseline-box",
        "profile": "full",
        "model": "fake-model",
        "throughput": [
            {
                "id": "p512_d128",
                "concurrency": 1,
                "decode_tok_s": {"p50": decode_p50, "mean": decode_p50, "min": decode_p50 * 0.95},
                "prefill_tok_s": {"p50": prefill_p50, "mean": prefill_p50, "min": prefill_p50 * 0.95},
                "ttft_ms": {"p50": ttft_p50, "mean": ttft_p50, "max": ttft_p50 * 1.1},
                "error_rate": 0.0,
                "passed": True,
            },
            {
                "id": "c4_batch",
                "concurrency": 4,
                "agg_tok_s": {"p50": agg_p50, "mean": agg_p50, "min": agg_p50 * 0.95},
                "decode_tok_s": {"p50": agg_p50, "mean": agg_p50, "min": agg_p50 * 0.95},
                "turn_tok_s": {"p50": turn_p50, "mean": turn_p50, "min": turn_p50 * 0.95},
                "ttft_ms": {"p50": ttft_p50, "mean": ttft_p50, "max": ttft_p50 * 1.1},
                "error_rate": 0.0,
                "passed": True,
            },
        ],
        "quality": [
            {"id": "health_models", "status": "pass" if quality_ok else "fail", "details": "ok"},
            {"id": "streaming_parity", "status": "pass" if quality_ok else "fail", "details": "ok"},
            {"id": "stop_sequences", "status": "pass" if quality_ok else "fail", "details": "ok"},
            {"id": "coherence_code", "status": "pass" if quality_ok else "fail", "details": "ok"},
        ],
        "passed": quality_ok,
    }


class PromptBuilderTest(unittest.TestCase):
    def test_prompt_scales_deterministically_with_target_tokens(self):
        p512 = build_prompt(512)
        p2048 = build_prompt(2048)
        p4096 = build_prompt(4096)
        self.assertEqual(p512, build_prompt(512))
        self.assertLess(len(p512.split()), len(p2048.split()))
        self.assertLess(len(p2048.split()), len(p4096.split()))
        self.assertGreaterEqual(len(p512.split()), 400)
        self.assertGreaterEqual(len(p2048.split()), 1600)
        self.assertGreaterEqual(len(p4096.split()), 3200)


class PrCheckProfilesTest(unittest.TestCase):
    def test_quick_profile_throughput_and_quality(self):
        with FakeServer(token_delay=0.0005, first_token_delay=0.002) as server:
            report = run_pr_check(
                server.url,
                profile="quick",
                label="RTX 4050 6GB / Q4_K_M",
                repeats=3,
                timeout=30.0,
            )
            requests = list(server.requests)

        self.assertTrue(report["passed"])
        self.assertEqual(report["profile"], "quick")
        self.assertEqual(report["label"], "RTX 4050 6GB / Q4_K_M")
        self.assertEqual(report["model"], "fake-model")
        self.assertEqual(report["server_version"], "v0.8.0")

        case_ids = [c["id"] for c in report["throughput"]]
        self.assertEqual(case_ids, ["p512_d128", "p2048_d128"])
        for case in report["throughput"]:
            self.assertEqual(case["concurrency"], 1)
            self.assertEqual(case["repeats"], 3)
            self.assertEqual(case["error_rate"], 0.0)
            self.assertTrue(case["passed"])
            for stat in ("p50", "mean", "min"):
                self.assertGreater(case["decode_tok_s"][stat], 0.0)
                self.assertGreater(case["prefill_tok_s"][stat], 0.0)
            self.assertGreater(case["ttft_ms"]["p50"], 0.0)
            self.assertLessEqual(case["decode_tok_s"]["min"], case["decode_tok_s"]["p50"])

        q_map = {q["id"]: q for q in report["quality"]}
        self.assertEqual(set(q_map.keys()), {"health_models", "streaming_parity", "stop_sequences", "coherence_code"})
        for q in q_map.values():
            self.assertEqual(q["status"], "pass", msg=f"quality check {q['id']} failed: {q['details']}")

        # Verify temp=0, thinking off, and unique salts for throughput requests
        for req in requests:
            self.assertEqual(req["temperature"], 0)
            self.assertEqual(req["reasoning_effort"], "none")
            self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
        throughput_salts = [
            next(m["content"] for m in r["messages"] if m["role"] == "system")
            for r in requests
            if any(tag in next(m["content"] for m in r["messages"] if m["role"] == "system")
                   for tag in ("p512_d128", "p2048_d128"))
        ]
        self.assertEqual(len(throughput_salts), 6)
        self.assertEqual(len(set(throughput_salts)), 6)

    def test_full_profile_adds_p4096_and_c4_batch(self):
        with FakeServer(token_delay=0.0005, first_token_delay=0.002) as server:
            report = run_pr_check(
                server.url,
                profile="full",
                label="M5 Max 128GB / Q4",
                repeats=2,
                timeout=30.0,
            )
            max_in_flight = server.max_in_flight

        self.assertTrue(report["passed"])
        case_ids = [c["id"] for c in report["throughput"]]
        self.assertEqual(case_ids, ["p512_d128", "p2048_d128", "p4096_d128", "c4_batch"])
        batch = report["throughput"][-1]
        self.assertEqual(batch["concurrency"], 4)
        self.assertEqual(batch["error_rate"], 0.0)
        self.assertGreater(batch["agg_tok_s"]["p50"], 0.0)
        self.assertGreater(batch["turn_tok_s"]["p50"], 0.0)
        self.assertGreater(batch["ttft_ms"]["p50"], 0.0)
        self.assertGreaterEqual(max_in_flight, 4)

    def test_edge_profile_throughput_and_quality(self):
        with FakeServer(token_delay=0.0005, first_token_delay=0.002) as server:
            report = run_pr_check(
                server.url,
                profile="edge",
                label="Jetson Orin Nano 8GB / Q3",
                timeout=30.0,
            )

        self.assertTrue(report["passed"])
        self.assertEqual(report["profile"], "edge")
        self.assertEqual(report["repeats"], 1)
        case_ids = [c["id"] for c in report["throughput"]]
        self.assertEqual(case_ids, ["p512_d48", "p2048_d48"])
        for case in report["throughput"]:
            self.assertEqual(case["concurrency"], 1)
            self.assertEqual(case["max_tokens"], 48)
            self.assertEqual(case["repeats"], 1)
            self.assertTrue(case["passed"])

        q_map = {q["id"]: q for q in report["quality"]}
        self.assertEqual(set(q_map.keys()), {"health_models", "streaming_parity", "stop_sequences", "coherence_code"})
        for q in q_map.values():
            self.assertEqual(q["status"], "pass", msg=f"quality check {q['id']} failed: {q['details']}")
        self.assertEqual(q_map["coherence_code"]["compile_total"], 1)

    def test_c4_batch_tracks_error_rate_and_fails(self):
        with FakeServer(token_delay=0.0005, first_token_delay=0.002, fail_every_n=4) as server:
            report = run_pr_check(
                server.url,
                profile="full",
                skip_quality=True,
                repeats=1,
                timeout=30.0,
            )
        batch = next(c for c in report["throughput"] if c["id"] == "c4_batch")
        self.assertGreater(batch["error_rate"], 0.0)
        self.assertFalse(batch["passed"])
        self.assertFalse(report["passed"])


class QualityChecksTest(unittest.TestCase):
    def test_health_failure_detected(self):
        with FakeServer(fail_health=True) as server:
            check, _, _ = check_health_and_models(server.url, timeout=10.0)
        self.assertEqual(check["status"], "fail")

    def test_streaming_parity_mismatch_detected(self):
        with FakeServer(mismatch_non_stream=True) as server:
            check = check_streaming_parity(server.url, "fake-model", salt="s1", timeout=10.0)
        self.assertEqual(check["status"], "fail")
        self.assertIn("mismatch", check["details"])

    def test_stop_sequences_pass_and_catch_leaks_and_wrong_finish_reason(self):
        with FakeServer() as server:
            ok = check_stop_sequences(server.url, "fake-model", salt="s2", timeout=10.0)
        self.assertEqual(ok["status"], "pass")

        with FakeServer(leak_stop=True) as server:
            leaked = check_stop_sequences(server.url, "fake-model", salt="s3", timeout=10.0)
        self.assertEqual(leaked["status"], "fail")
        self.assertIn("leaked stop token", leaked["details"])

        with FakeServer(wrong_finish_reason=True) as server:
            wrong_fr = check_stop_sequences(server.url, "fake-model", salt="s4", timeout=10.0)
        self.assertEqual(wrong_fr["status"], "fail")
        self.assertIn("finish_reason", wrong_fr["details"])

        with FakeServer(ignore_stop=True) as server:
            ignored = check_stop_sequences(server.url, "fake-model", salt="s4b", timeout=10.0)
        self.assertEqual(ignored["status"], "fail")
        self.assertIn("leaked stop token", ignored["details"])

        refusal = "I cannot repeat that sequence."
        s_ref = StreamResult(0.01, 0.02, 10, 6, refusal, "stop")
        ns_ref = NonStreamResult(0.02, 10, 6, refusal, "stop")
        with patch("bench.pr_check.stream_chat_detailed", return_value=s_ref), \
                patch("bench.pr_check.non_stream_chat", return_value=ns_ref):
            unexercised = check_stop_sequences("http://ignored", "fake-model", salt="s4c", timeout=5.0)
        self.assertEqual(unexercised["status"], "fail")
        self.assertIn("control never emitted", unexercised["details"])

    def test_trickle_body_and_headers_enforce_total_deadline(self):
        payload = make_payload("fake-model", "Explain.", salt="trickle", max_tokens=8, stream=True)
        with FakeServer(trickle_s=4.0, first_token_delay=0.0) as server:
            t0 = time.perf_counter()
            with self.assertRaises(PrCheckError):
                stream_chat_detailed(server.url, payload, timeout=0.25)
            elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)

        with FakeServer(trickle_s=4.0, trickle_headers=True, first_token_delay=0.0) as server:
            t0 = time.perf_counter()
            with self.assertRaises(PrCheckError):
                stream_chat_detailed(server.url, payload, timeout=0.25)
            elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)

    def test_chunked_sse_measures_ttft_incrementally(self):
        first = b'data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
        last = (
            b'data: {"choices":[{"delta":{"content":" world"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":512,"completion_tokens":128}}\n\ndata: [DONE]\n\n'
        )
        clock = [0.0]

        class _ChunkedSock:
            def __init__(self):
                prefix = (
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    + hex(len(first + last))[2:].encode()
                    + b"\r\n"
                )
                self._reads = [(0.01, prefix + first), (1.0, last + b"\r\n0\r\n\r\n")]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def settimeout(self, _timeout):
                return None

            def sendall(self, _data):
                return None

            def recv(self, _n):
                dt, data = self._reads.pop(0)
                clock[0] += dt
                return data

        with patch("bench.pr_check._open_socket", return_value=_ChunkedSock()), \
                patch("bench.pr_check.time.perf_counter", side_effect=lambda: clock[0]):
            res = stream_chat_detailed("http://test", {}, timeout=10.0)
        self.assertAlmostEqual(res.ttft_s, 0.01, places=4)
        self.assertAlmostEqual(res.wall_s, 1.01, places=4)
        self.assertEqual(res.text, "Hello world")

    def test_broken_code_fails_coherence_code_check(self):
        suite = load_suite(DEFAULT_SUITE)
        with FakeServer(broken_code=True) as server:
            res = check_coherence_and_code(
                server.url, "fake-model", suite, profile="quick", salt="s5", timeout=10.0, compile_timeout=30.0
            )
        self.assertEqual(res["status"], "fail")
        self.assertIn("compile failed", res["details"])

    def test_missing_compiler_is_gracefully_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_prose = Path(tmp) / "prose.txt"
            p_prose.write_text("Explain memory bandwidth.", encoding="utf-8")
            p_code = Path(tmp) / "code.txt"
            p_code.write_text("Write a Rust function.", encoding="utf-8")
            fake_suite = Suite(
                version=1,
                ladder=(1,),
                corpus_digests=((1, "0" * 64),),
                tiers=(),
                builds={},
                boxes={},
                corpus={
                    "prose-1": CorpusItem(id="prose-1", kind="prose", path="prose.txt", sha256="a", abspath=p_prose),
                    "code-1": CorpusItem(id="code-1", kind="code", path="code.txt", sha256="b", abspath=p_code, lang="fake_lang"),
                },
                workloads={},
                compilers={"fake_lang": Compiler(lang="fake_lang", cmd=("nonexistent-wg-compiler-xyz", "{src}"), suffix=".rs")},
            )
            with FakeServer() as server:
                res = check_coherence_and_code(
                    server.url, "fake-model", fake_suite, profile="quick", salt="s6", timeout=10.0, compile_timeout=10.0
                )
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["skipped_compilers"], ["fake_lang"])
        self.assertEqual(res["compile_total"], 0)


class BaselineComparisonAndMarkdownTest(unittest.TestCase):
    def test_compare_baseline_pass_and_regression(self):
        base = _make_baseline(decode_p50=100.0, prefill_p50=500.0, ttft_p50=20.0)
        within_band = _make_baseline(decode_p50=97.0, prefill_p50=510.0, ttft_p50=20.5)
        comp_ok = compare_baseline(within_band, base, regression_pct=5.0)
        self.assertTrue(comp_ok["passed"])
        self.assertEqual(comp_ok["regressions"], [])

        regressed = _make_baseline(decode_p50=90.0, prefill_p50=500.0, ttft_p50=25.0)
        comp_fail = compare_baseline(regressed, base, regression_pct=5.0)
        self.assertFalse(comp_fail["passed"])
        self.assertTrue(any("p512_d128.decode_tok_s.p50" in r for r in comp_fail["regressions"]))
        self.assertTrue(any("p512_d128.ttft_ms.p50" in r for r in comp_fail["regressions"]))

        quality_regressed = _make_baseline(quality_ok=False)
        comp_q = compare_baseline(quality_regressed, base, regression_pct=5.0)
        self.assertFalse(comp_q["passed"])
        self.assertTrue(any("quality.stop_sequences" in r for r in comp_q["regressions"]))

    def test_compare_baseline_rejects_malformed_or_incomplete_coverage(self):
        curr = _make_baseline()
        with self.assertRaises(PrCheckError):
            compare_baseline(curr, {}, regression_pct=5.0)
        with self.assertRaises(PrCheckError):
            compare_baseline(curr, {"kind": "other", "throughput": []}, regression_pct=5.0)
        # Quick run (missing c4_batch) compared against full baseline must fail
        quick_curr = dict(curr, profile="quick", throughput=[curr["throughput"][0]])
        with self.assertRaises(PrCheckError) as ctx:
            compare_baseline(quick_curr, curr, regression_pct=5.0)
        self.assertIn("c4_batch", str(ctx.exception))

    def test_markdown_rendering_contains_all_sections(self):
        base = _make_baseline(decode_p50=100.0)
        curr = _make_baseline(decode_p50=112.0)
        comp = compare_baseline(curr, base, regression_pct=5.0)
        md = render_markdown(curr, comp)
        self.assertIn("### WarpGrid PR Benchmark Evidence (PASS)", md)
        self.assertIn("#### Throughput", md)
        self.assertIn("`p512_d128`", md)
        self.assertIn("`c4_batch`", md)
        self.assertIn("#### Quality Checks", md)
        self.assertIn("`stop_sequences`", md)
        self.assertIn("#### A/B Baseline Comparison (PASS", md)
        self.assertIn("IMPROVED", md)


class CliRoundTripTest(unittest.TestCase):
    def test_cli_json_roundtrip_and_baseline_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as tmp, FakeServer(token_delay=0.0005, first_token_delay=0.002) as server:
            base_path = Path(tmp) / "base.json"
            curr_path = Path(tmp) / "curr.json"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main([
                    "--url", server.url,
                    "--profile", "quick",
                    "--label", "Test GPU / Q4",
                    "--repeats", "2",
                    "--out", str(base_path),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("### WarpGrid PR Benchmark Evidence (PASS)", buf.getvalue())
            self.assertTrue(base_path.is_file())
            saved = json.loads(base_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["label"], "Test GPU / Q4")
            self.assertEqual(saved["profile"], "quick")
            self.assertTrue(saved["passed"])

            # Pass against a permissive baseline
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main([
                    "--url", server.url,
                    "--profile", "quick",
                    "--label", "Test GPU / Q4",
                    "--repeats", "2",
                    "--baseline", str(base_path),
                    "--regression-pct", "50.0",
                    "--out", str(curr_path),
                ])
            self.assertEqual(rc2, 0)
            self.assertIn("A/B Baseline Comparison (PASS", buf2.getvalue())

            # Fail against an artificially high baseline
            high_base = json.loads(base_path.read_text(encoding="utf-8"))
            high_base["throughput"][0]["decode_tok_s"]["p50"] = 999999.0
            high_base_path = Path(tmp) / "high_base.json"
            high_base_path.write_text(json.dumps(high_base), encoding="utf-8")

            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = main([
                    "--url", server.url,
                    "--profile", "quick",
                    "--repeats", "1",
                    "--skip-quality",
                    "--baseline", str(high_base_path),
                    "--regression-pct", "5.0",
                ])
            self.assertEqual(rc3, 1)
            self.assertIn("A/B Baseline Comparison (REGRESSED", buf3.getvalue())

    def test_cli_rejects_invalid_args(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["--regression-pct", "-1"]), 2)
            self.assertEqual(main(["--repeats", "0"]), 2)


if __name__ == "__main__":
    unittest.main()
