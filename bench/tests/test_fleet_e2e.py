"""Unit and E2E tests for scripts/fleet_e2e.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import fleet_e2e


class _MockOpenAIServer:
    """Local HTTP server serving /health, /v1/models, and /v1/chat/completions."""

    def __init__(
        self,
        *,
        model_id: str = "test-model",
        include_thinking: bool = True,
        leak_thinking_when_off: bool = False,
        include_tool_call: bool = True,
        valid_json_schema: bool = True,
        extra_json_property: bool = False,
        fail_health: bool = False,
        metrics_errors_total: int = 0,
        stuck_active_after_cancel: bool = False,
        cross_slot_bleed: bool = False,
        stream_ttft_s: list[float] | None = None,
        stream_token_delay_s: list[float] | None = None,
        stream_tokens: int = 16,
        stream_reasoning_only: bool = False,
        stream_emit_error: bool = False,
        stream_omit_terminal: bool = False,
        invalid_utf8_on_tools: bool = False,
    ) -> None:
        self.model_id = model_id
        self.include_thinking = include_thinking
        self.leak_thinking_when_off = leak_thinking_when_off
        self.include_tool_call = include_tool_call
        self.valid_json_schema = valid_json_schema
        self.extra_json_property = extra_json_property
        self.fail_health = fail_health
        self.metrics_errors_total = metrics_errors_total
        self.stuck_active_after_cancel = stuck_active_after_cancel
        self.cross_slot_bleed = cross_slot_bleed
        self.stream_ttft_s = list(stream_ttft_s) if stream_ttft_s is not None else [0.005, 0.005]
        self.stream_token_delay_s = list(stream_token_delay_s) if stream_token_delay_s is not None else [0.001, 0.001]
        self.stream_tokens = stream_tokens
        self.stream_reasoning_only = stream_reasoning_only
        self.stream_emit_error = stream_emit_error
        self.stream_omit_terminal = stream_omit_terminal
        self.invalid_utf8_on_tools = invalid_utf8_on_tools
        self._stream_idx = 0
        self.active_requests = 0
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def __enter__(self) -> "_MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _make_handler(self):
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return

            def _write_json(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    if srv.fail_health:
                        self._write_json(503, {"status": "error"})
                        return
                    self._write_json(200, {"status": "ok"})
                    return
                if self.path == "/v1/models":
                    self._write_json(200, {"data": [{"id": srv.model_id}]})
                    return
                if self.path == "/metrics":
                    with srv._lock:
                        active = 1 if srv.stuck_active_after_cancel else srv.active_requests
                        errs = srv.metrics_errors_total
                    body = (
                        f"# TYPE warpgrid_requests_active gauge\n"
                        f"warpgrid_requests_active {active}\n"
                        f"# TYPE warpgrid_requests_errors_total counter\n"
                        f"warpgrid_requests_errors_total {errs}\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._write_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._write_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with srv._lock:
                    srv.requests.append(payload)
                    is_stream = bool(payload.get("stream"))
                    sidx = srv._stream_idx
                    if is_stream:
                        srv._stream_idx += 1

                if is_stream:
                    with srv._lock:
                        srv.active_requests += 1
                    try:
                        ttft = srv.stream_ttft_s[min(sidx, len(srv.stream_ttft_s) - 1)]
                        tok_delay = srv.stream_token_delay_s[min(sidx, len(srv.stream_token_delay_s) - 1)]
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        if ttft > 0:
                            time.sleep(ttft)
                        if srv.stream_emit_error:
                            err_evt = {"error": {"message": "worker failed", "type": "server_error"}}
                            self.wfile.write(f"data: {json.dumps(err_evt)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            return
                        for tok_i in range(srv.stream_tokens):
                            delta = {"reasoning": f"r{tok_i} "} if srv.stream_reasoning_only else {"content": f"tok{tok_i} "}
                            chunk = {
                                "choices": [
                                    {
                                        "delta": delta,
                                        "finish_reason": None,
                                    }
                                ]
                            }
                            try:
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                return
                            if tok_delay > 0 and tok_i + 1 < srv.stream_tokens:
                                time.sleep(tok_delay)
                        if srv.stream_omit_terminal:
                            return
                        usage_chunk = {
                            "choices": [{"delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1024, "completion_tokens": srv.stream_tokens},
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                    finally:
                        with srv._lock:
                            srv.active_requests = max(0, srv.active_requests - 1)
                    return

                messages = payload.get("messages") or []
                if payload.get("response_format"):
                    if not srv.valid_json_schema:
                        raw_out = "not valid json"
                    elif srv.extra_json_property:
                        raw_out = json.dumps({"status": "ok", "count": 3, "extra": True})
                    else:
                        raw_out = json.dumps({"status": "ok", "count": 3})
                    self._write_json(
                        200,
                        {"choices": [{"message": {"role": "assistant", "content": raw_out}, "finish_reason": "stop"}]},
                    )
                    return

                if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
                    self._write_json(
                        200,
                        {
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "Melbourne is 22C and sunny."},
                                    "finish_reason": "stop",
                                }
                            ]
                        },
                    )
                    return

                if payload.get("tools"):
                    if srv.invalid_utf8_on_tools:
                        raw_bad = b'{"choices":[{"message":{"content":"corrupt \xff\xfe bytes"}}]}'
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw_bad)))
                        self.end_headers()
                        self.wfile.write(raw_bad)
                        return
                    if srv.include_tool_call:
                        message = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps({"location": "Melbourne"}),
                                    },
                                }
                            ],
                        }
                    else:
                        message = {"role": "assistant", "content": "No tool call emitted."}
                    self._write_json(200, {"choices": [{"message": message, "finish_reason": "tool_calls"}]})
                    return

                chat_kwargs = payload.get("chat_template_kwargs") or {}
                if chat_kwargs.get("enable_thinking") is True:
                    if srv.include_thinking:
                        message = {
                            "role": "assistant",
                            "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.",
                            "content": "391",
                        }
                    else:
                        message = {"role": "assistant", "content": "391"}
                    self._write_json(200, {"choices": [{"message": message, "finish_reason": "stop"}]})
                    return

                if chat_kwargs.get("enable_thinking") is False:
                    if srv.leak_thinking_when_off:
                        message = {"role": "assistant", "reasoning_content": "leaked", "content": "ready"}
                    else:
                        message = {"role": "assistant", "content": "ready"}
                    self._write_json(200, {"choices": [{"message": message, "finish_reason": "stop"}]})
                    return

                user_text = str(messages[-1].get("content") or "") if messages else ""
                if "MARKER_SHORT_A" in user_text:
                    reply = "MARKER_SHORT_B bleed" if srv.cross_slot_bleed else "MARKER_SHORT_A Short task title"
                elif "MARKER_SHORT_B" in user_text:
                    reply = "MARKER_SHORT_A bleed" if srv.cross_slot_bleed else "MARKER_SHORT_B fix/short-branch"
                else:
                    reply = "ok"
                self._write_json(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]},
                )

        return Handler


def _write_stub_pr_check(
    directory: Path,
    *,
    decode_tps: float = 120.5,
    prefill_tps: float = 1850.0,
    passed: bool = True,
    quality_status: str = "pass",
) -> Path:
    """Create a fast stub pr_check script that emits a valid pr_check JSON report."""
    script_path = directory / "stub_pr_check.py"
    script_path.write_text(
        textwrap.dedent(
            f"""\
            import argparse
            import json
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--url", required=True)
            parser.add_argument("--profile", default="quick")
            parser.add_argument("--label", default="")
            parser.add_argument("--model", default="stub-model")
            parser.add_argument("--out", required=True)
            args, _ = parser.parse_known_args()

            report = {{
                "schema": 1,
                "kind": "pr_check",
                "model": args.model or "stub-model",
                "profile": args.profile,
                "passed": {passed!r},
                "throughput": [
                    {{
                        "id": "p512_d128",
                        "concurrency": 1,
                        "decode_tok_s": {{"p50": {decode_tps!r}, "mean": {decode_tps!r}, "min": {decode_tps!r}}},
                        "prefill_tok_s": {{"p50": {prefill_tps!r}, "mean": {prefill_tps!r}, "min": {prefill_tps!r}}},
                        "ttft_ms": {{"p50": 12.0}},
                        "passed": {passed!r},
                    }}
                ],
                "quality": [
                    {{"id": "streaming_parity", "status": {quality_status!r}, "details": "ok"}},
                    {{"id": "stop_sequences", "status": {quality_status!r}, "details": "ok"}},
                ],
            }}
            Path(args.out).write_text(json.dumps(report), encoding="utf-8")
            raise SystemExit(0 if {passed!r} else 1)
            """
        ),
        encoding="utf-8",
    )
    return script_path


def _write_fake_warpgrid_launcher(directory: Path, pid_file: Path) -> Path:
    """Create an executable script that mimics warpgrid serving /health and /v1/models."""
    launcher = directory / "fake_warpgrid.py"
    launcher.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import argparse
            import json
            import os
            import signal
            import sys
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--model", default="")
            parser.add_argument("--port", type=int, required=True)
            args, _ = parser.parse_known_args()

            Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    return

                def do_GET(self):
                    if self.path == "/health":
                        body = json.dumps({{"status": "ok"}}).encode()
                    elif self.path == "/v1/models":
                        body = json.dumps({{"data": [{{"id": "local-spawned-model"}}]}}).encode()
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)

            def _stop(signum, frame):
                raise SystemExit(0)

            signal.signal(signal.SIGTERM, _stop)
            httpd.serve_forever()
            """
        ),
        encoding="utf-8",
    )
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    return launcher


def _find_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestFleetE2EManifest(unittest.TestCase):
    """Tests for TOML manifest loading, validation, and filtering."""

    def test_example_manifest_loads_cleanly_without_private_data(self) -> None:
        example_path = REPO_ROOT / "configs" / "fleet_e2e.example.toml"
        self.assertTrue(example_path.is_file(), "configs/fleet_e2e.example.toml must exist")
        raw_text = example_path.read_text(encoding="utf-8")
        self.assertNotIn("192.168.", raw_text)
        self.assertNotIn("100.", raw_text)
        self.assertNotIn("/Users/daniel", raw_text)

        manifest = fleet_e2e.load_manifest(example_path)
        self.assertEqual(manifest.defaults.profile, "quick")
        self.assertEqual(manifest.defaults.startup_timeout_s, 180.0)
        self.assertEqual(manifest.defaults.pr_check, "bench/pr_check.py")
        self.assertFalse(manifest.defaults.output_dir.startswith("bench/results"))
        self.assertNotIn("--ctx", raw_text)
        self.assertGreaterEqual(len(manifest.targets), 3)
        for target in manifest.targets:
            self.assertGreaterEqual(len(target.configs), 1)

    def test_validation_rejects_invalid_manifests(self) -> None:
        bad_cases = [
            ("no_targets", "[defaults]\nprofile = 'quick'\n"),
            (
                "duplicate_target",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"

                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "duplicate_config",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "missing_binary_when_not_attach",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = false
                    model = "/path/to/model"
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "invalid_port",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    port = 70000
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    """
                ),
            ),
            (
                "negative_min_decode_tps",
                textwrap.dedent(
                    """\
                    [[targets]]
                    name = "box-a"
                    host = "127.0.0.1"
                    attach = true
                    [[targets.configs]]
                    name = "k0"
                    min_decode_tps = -5.0
                    """
                ),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for case_name, content in bad_cases:
                with self.subTest(case=case_name):
                    path = Path(tmp) / f"{case_name}.toml"
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(fleet_e2e.ManifestError):
                        fleet_e2e.load_manifest(path)

    def test_select_cells_filtering_and_unknown_errors(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "m5max"
            host = "127.0.0.1"
            attach = true
            [[targets.configs]]
            name = "k0"
            [[targets.configs]]
            name = "mtp-k3"

            [[targets]]
            name = "spark"
            host = "spark-box"
            attach = true
            [[targets.configs]]
            name = "k0"
            [[targets.configs]]
            name = "dflash2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)

            all_cells = fleet_e2e.select_cells(manifest)
            self.assertEqual(len(all_cells), 4)

            filtered = fleet_e2e.select_cells(manifest, target_names=["spark"], config_names=["dflash2"])
            self.assertEqual([(c.target.name, c.config.name) for c in filtered], [("spark", "dflash2")])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, target_names=["nonexistent"])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, target_names=["m5max"], config_names=["dflash2"])

            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.select_cells(manifest, config_names=["k0", "misspelled-config"])


class TestFleetE2EExecution(unittest.TestCase):
    """Tests for dry-run, scheduling concurrency, attach mode, lifecycle, and reporting."""

    def test_dry_run_writes_json_and_md_and_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            json_out = tmp_path / "out.json"
            md_out = tmp_path / "out.md"
            example = REPO_ROOT / "configs" / "fleet_e2e.example.toml"

            with contextlib.redirect_stdout(io.StringIO()):
                rc = fleet_e2e.main(
                    [
                        "--manifest",
                        str(example),
                        "--dry-run",
                        "--json-out",
                        str(json_out),
                        "--md-out",
                        str(md_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(report["dry_run"])
            self.assertTrue(report["passed"])
            self.assertGreaterEqual(report["summary"]["total"], 3)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn(
                "| Target | Config | Model | Status | Decode c=1 (tok/s) | Prefill (tok/s) | Turn-2 TTFT | Agentic 16K tok/s | Quality Checks | Duration |",
                md_text,
            )

    def test_parallel_across_hosts_and_sequential_per_host(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "host-a"
            host = "box-a.example"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"

            [[targets]]
            name = "host-b"
            host = "box-b.example"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parallel.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)
            cells = fleet_e2e.select_cells(manifest)

            lock = threading.Lock()
            active_per_host: dict[str, int] = {}
            max_per_host: dict[str, int] = {}
            active_global = 0
            max_global = 0
            order_per_host: dict[str, list[str]] = {}
            both_started = threading.Barrier(2, timeout=5.0)
            first_seen_hosts: set[str] = set()

            def fake_execute(
                cell: fleet_e2e.Cell,
                defaults: fleet_e2e.Defaults,
                *,
                force_attach: bool,
                output_dir: Path,
                cli_checks=None,
            ) -> fleet_e2e.CellResult:
                nonlocal active_global, max_global
                hkey = fleet_e2e.host_group_key(cell.target)
                should_barrier = False
                with lock:
                    active_per_host[hkey] = active_per_host.get(hkey, 0) + 1
                    max_per_host[hkey] = max(max_per_host.get(hkey, 0), active_per_host[hkey])
                    active_global += 1
                    max_global = max(max_global, active_global)
                    order_per_host.setdefault(hkey, []).append(cell.config.name)
                    if hkey not in first_seen_hosts:
                        first_seen_hosts.add(hkey)
                        should_barrier = True
                try:
                    if should_barrier:
                        both_started.wait()
                    time.sleep(0.03)
                    return fleet_e2e.CellResult(
                        target=cell.target.name,
                        config=cell.config.name,
                        model="mock-model",
                        status="PASS",
                        decode_c1_tps=100.0,
                        prefill_tps=1000.0,
                        quality_summary="2/2 pass",
                        duration_s=0.03,
                    )
                finally:
                    with lock:
                        active_per_host[hkey] -= 1
                        active_global -= 1

            with mock.patch.object(fleet_e2e, "execute_cell", side_effect=fake_execute):
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=Path(tmp))

            self.assertEqual(max_global, 2, "Distinct hosts must run in parallel")
            for hkey, peak in max_per_host.items():
                self.assertEqual(peak, 1, f"Host {hkey} must never run more than 1 config concurrently")
            self.assertEqual(order_per_host["box-a.example"], ["cfg-1", "cfg-2"])
            self.assertEqual(order_per_host["box-b.example"], ["cfg-1", "cfg-2"])
            self.assertEqual(
                [(r.target, r.config) for r in results],
                [("host-a", "cfg-1"), ("host-a", "cfg-2"), ("host-b", "cfg-1"), ("host-b", "cfg-2")],
            )

    def test_attach_mode_mock_server_e2e_pass_and_probes(self) -> None:
        with _MockOpenAIServer(model_id="qwen4-test", include_thinking=True, include_tool_call=True) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=95.4, prefill_tps=1420.0, passed=True)
                manifest_path = tmp_path / "attach.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        profile = "quick"
                        startup_timeout_s = 10
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "results")!r}

                        [[targets]]
                        name = "local-dogfood"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "live"
                        thinking = true
                        tool_check = true
                        min_decode_tps = 80.0
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"
                md_out = tmp_path / "report.md"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        [
                            "--manifest",
                            str(manifest_path),
                            "--json-out",
                            str(json_out),
                            "--md-out",
                            str(md_out),
                        ]
                    )
                self.assertEqual(rc, 0)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertTrue(report["passed"])
                cell = report["results"][0]
                self.assertEqual(cell["status"], "PASS")
                self.assertEqual(cell["model"], "qwen4-test")
                self.assertAlmostEqual(cell["decode_c1_tps"], 95.4, places=1)
                self.assertAlmostEqual(cell["prefill_tps"], 1420.0, places=1)
                self.assertIn("thinking_controls:PASS", cell["quality_summary"])
                self.assertIn("tools_and_json:PASS", cell["quality_summary"])
                self.assertEqual(cell["checks"]["health_metrics"], "PASS")
                self.assertEqual(cell["checks"]["cancel_recovery"], "PASS")

                md_text = md_out.read_text(encoding="utf-8")
                self.assertIn("| local-dogfood | live | qwen4-test | **PASS** | 95.4 | 1420.0 |", md_text)

    def test_failure_propagation_min_decode_and_probe_failures(self) -> None:
        with _MockOpenAIServer(model_id="qwen4-test", include_thinking=False, include_tool_call=False) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=45.0, prefill_tps=900.0, passed=True)
                manifest_path = tmp_path / "fail.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        profile = "quick"
                        startup_timeout_s = 10
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "results")!r}
                        checks = ["pr_check"]

                        [[targets]]
                        name = "local-fail"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = false
                        binary = "/nonexistent/warpgrid"
                        model = "/nonexistent/model"

                        [[targets.configs]]
                        name = "floor-miss"
                        min_decode_tps = 60.0

                        [[targets.configs]]
                        name = "probe-miss"
                        thinking = true
                        tool_check = true
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        [
                            "--manifest",
                            str(manifest_path),
                            "--attach",
                            "--json-out",
                            str(json_out),
                        ]
                    )
                self.assertEqual(rc, 1)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertFalse(report["passed"])
                self.assertEqual(report["summary"]["failed"], 2)
                self.assertEqual(report["results"][0]["status"], "FAIL")
                self.assertIn("min_decode_tps", " ".join(report["results"][0]["errors"]))
                self.assertEqual(report["results"][1]["status"], "FAIL")
                self.assertIn("thinking_controls:FAIL", report["results"][1]["quality_summary"])
                self.assertIn("tools_and_json:FAIL", report["results"][1]["quality_summary"])

    def test_attach_false_local_lifecycle_cleans_up_pid_on_pass_and_fail(self) -> None:
        for pr_passed, expected_rc in ((True, 0), (False, 1)):
            with self.subTest(pr_passed=pr_passed):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    pid_file = tmp_path / "server.pid"
                    launcher = _write_fake_warpgrid_launcher(tmp_path, pid_file)
                    stub = _write_stub_pr_check(tmp_path, decode_tps=110.0, prefill_tps=2000.0, passed=pr_passed)
                    port = _find_free_port()
                    manifest_path = tmp_path / "local.toml"
                    manifest_path.write_text(
                        textwrap.dedent(
                            f"""\
                            [defaults]
                            profile = "quick"
                            startup_timeout_s = 15
                            pr_check = {str(stub)!r}
                            output_dir = {str(tmp_path / "results")!r}
                            checks = ["pr_check"]

                            [[targets]]
                            name = "local-spawn"
                            host = "127.0.0.1"
                            port = {port}
                            attach = false
                            binary = {str(launcher)!r}
                            model = "/tmp/fake-model"

                            [[targets.configs]]
                            name = "k0"
                            args = ["--extra-flag"]
                            """
                        ),
                        encoding="utf-8",
                    )

                    with contextlib.redirect_stdout(io.StringIO()):
                        rc = fleet_e2e.main(["--manifest", str(manifest_path)])
                    self.assertEqual(rc, expected_rc)
                    self.assertTrue(pid_file.is_file(), "Server launcher must have started")
                    spawned_pid = int(pid_file.read_text(encoding="utf-8").strip())
                    alive = True
                    for _ in range(20):
                        try:
                            os.kill(spawned_pid, 0)
                            time.sleep(0.05)
                        except ProcessLookupError:
                            alive = False
                            break
                    self.assertFalse(alive, f"Spawned server PID {spawned_pid} must be terminated in finally")

    def test_remote_ssh_launch_and_stop_commands(self) -> None:
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="10.0.0.5",
            port=8080,
            ssh_host="spark-host",
            ssh_user="operator",
            ssh_key="/path/to/id_ed25519",
            binary="/opt/warpgrid/warpgrid",
            model="/models/qwen4",
            model_id=None,
            attach=False,
            configs=(fleet_e2e.RunConfig(name="dflash2", args=("--dflash2", "/models/draft")),),
        )
        recorded_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            recorded_cmds.append(list(cmd))
            if len(recorded_cmds) == 1:
                return subprocess.CompletedProcess(cmd, 0, stdout="43210\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_run):
            handle = fleet_e2e.start_remote_server(target, target.configs[0], remote_log="/tmp/fleet_test.log")
            self.assertEqual(handle.remote_pid, 43210)
            fleet_e2e.stop_server(handle)

        self.assertEqual(len(recorded_cmds), 2)
        launch_cmd = recorded_cmds[0]
        self.assertEqual(launch_cmd[0], "ssh")
        self.assertIn("-i", launch_cmd)
        self.assertIn("/path/to/id_ed25519", launch_cmd)
        self.assertIn("operator@spark-host", launch_cmd)
        self.assertIn("nohup", launch_cmd[-1])
        self.assertIn("--host 0.0.0.0", launch_cmd[-1])
        self.assertIn("--dflash2", launch_cmd[-1])
        self.assertIn("echo $!", launch_cmd[-1])

        stop_cmd = recorded_cmds[1]
        self.assertEqual(stop_cmd[0], "ssh")
        self.assertIn("43210", stop_cmd[-1])

    def test_remote_cleanup_failure_poisons_host_and_aborts_subsequent_cells(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [[targets]]
            name = "spark-cuda"
            host = "spark-box"
            attach = true
            [[targets.configs]]
            name = "cfg-1"
            [[targets.configs]]
            name = "cfg-2"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poison.toml"
            path.write_text(toml_text, encoding="utf-8")
            manifest = fleet_e2e.load_manifest(path)
            cells = fleet_e2e.select_cells(manifest)
            executed: list[str] = []

            def fake_execute(cell, defaults, *, force_attach, output_dir, cli_checks=None):
                executed.append(cell.config.name)
                return fleet_e2e.CellResult(
                    target=cell.target.name,
                    config=cell.config.name,
                    model="mock",
                    status="FAIL",
                    decode_c1_tps=100.0,
                    prefill_tps=1000.0,
                    quality_summary="pr_check:2/2",
                    duration_s=0.1,
                    errors=["remote shutdown unconfirmed"],
                    cleanup_failed=True,
                )

            with mock.patch.object(fleet_e2e, "execute_cell", side_effect=fake_execute):
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=Path(tmp))

            self.assertEqual(executed, ["cfg-1"])
            self.assertEqual(results[0].status, "FAIL")
            self.assertEqual(results[1].status, "FAIL")
            self.assertIn("aborted", results[1].errors[0])

    def test_stop_server_raises_on_remote_ssh_failure(self) -> None:
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="spark-box",
            port=8080,
            ssh_host="spark-box",
            attach=False,
            binary="/opt/warpgrid",
            model="/models/qwen4",
            configs=(fleet_e2e.RunConfig(name="k0"),),
        )
        handle = fleet_e2e.ServerHandle(target=target, remote_pid=99999)
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess(["ssh"], 1, stdout="", stderr="refused")):
            with self.assertRaises(fleet_e2e.FleetExecutionError):
                fleet_e2e.stop_server(handle)

    def test_sanitized_target_names_do_not_collide_on_report_filenames(self) -> None:
        with _MockOpenAIServer(model_id="m1") as srv1, _MockOpenAIServer(model_id="m2") as srv2:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=100.0, prefill_tps=1000.0, passed=True)
                manifest_path = tmp_path / "collide.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["pr_check"]

                        [[targets]]
                        name = "gpu/a"
                        host = "127.0.0.1"
                        port = {srv1.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"

                        [[targets]]
                        name = "gpu_a"
                        host = "127.0.0.1"
                        port = {srv2.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"
                        """
                    ),
                    encoding="utf-8",
                )
                manifest = fleet_e2e.load_manifest(manifest_path)
                cells = fleet_e2e.select_cells(manifest)
                results = fleet_e2e.run_fleet(cells, manifest.defaults, force_attach=False, output_dir=tmp_path / "out")
                self.assertEqual(len(results), 2)
                self.assertNotEqual(results[0].pr_check_report, results[1].pr_check_report)
                self.assertEqual(results[0].model, "m1")
                self.assertEqual(results[1].model, "m2")


class TestFleetE2EAgenticGate(unittest.TestCase):
    """Tests for the 2-turn 16K agentic_multiturn gate and spec-vs-k0 break-even check."""

    def test_agentic_config_validation_rejects_bad_values(self) -> None:
        bad_cases = [
            ("bad_prompt_tokens", "agentic_check = true\nagentic_prompt_tokens = 0\n"),
            ("bad_max_turn2_ttft", "agentic_check = true\nmax_turn2_ttft_s = -1.0\n"),
            ("bad_min_agentic_tps", "agentic_check = true\nmin_agentic_tps = -5.0\n"),
            ("bad_spec_ratio", "agentic_check = true\nmin_spec_vs_k0_ratio = -0.5\n"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, cfg_lines in bad_cases:
                with self.subTest(case=name):
                    path = Path(tmp) / f"{name}.toml"
                    path.write_text(
                        textwrap.dedent(
                            """\
                            [[targets]]
                            name = "box"
                            host = "127.0.0.1"
                            attach = true
                            [[targets.configs]]
                            name = "k0"
                            """
                        )
                        + cfg_lines,
                        encoding="utf-8",
                    )
                    with self.assertRaises(fleet_e2e.ManifestError):
                        fleet_e2e.load_manifest(path)

    def test_agentic_multiturn_pass_with_prefix_cache_and_markdown_columns(self) -> None:
        with _MockOpenAIServer(
            model_id="nemochonk-test",
            stream_ttft_s=[0.04, 0.005],
            stream_token_delay_s=[0.001, 0.001],
            stream_tokens=16,
        ) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=90.0, prefill_tps=1500.0, passed=True)
                manifest_path = tmp_path / "agentic_pass.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["pr_check", "agentic_multiturn"]

                        [[targets]]
                        name = "rocm-box"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "k0"
                        agentic_check = true
                        agentic_prompt_tokens = 256
                        max_turn2_ttft_s = 1.0
                        min_agentic_tps = 10.0
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"
                md_out = tmp_path / "report.md"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        ["--manifest", str(manifest_path), "--json-out", str(json_out), "--md-out", str(md_out)]
                    )

                self.assertEqual(rc, 0)
                stream_reqs = [r for r in srv.requests if r.get("stream")]
                self.assertEqual(len(stream_reqs), 2)
                self.assertEqual(stream_reqs[0]["temperature"], 1.0)
                self.assertEqual(stream_reqs[1]["temperature"], 1.0)
                self.assertTrue(stream_reqs[0].get("tools"))
                self.assertEqual(stream_reqs[0]["messages"][:2], stream_reqs[1]["messages"][:2])
                self.assertGreater(len(stream_reqs[1]["messages"]), len(stream_reqs[0]["messages"]))

                report = json.loads(json_out.read_text(encoding="utf-8"))
                cell = report["results"][0]
                self.assertEqual(cell["status"], "PASS")
                self.assertIsNotNone(cell["turn2_ttft_s"])
                self.assertIsNotNone(cell["agentic_decode_tps"])
                self.assertIn("agentic_multiturn:PASS", cell["quality_summary"])

                md_text = md_out.read_text(encoding="utf-8")
                self.assertIn("Turn-2 TTFT", md_text)
                self.assertIn("Agentic 16K tok/s", md_text)

    def test_agentic_multiturn_fails_on_turn2_ttft_prefix_cache_miss(self) -> None:
        with _MockOpenAIServer(
            model_id="nemochonk-test",
            stream_ttft_s=[0.02, 0.12],
            stream_token_delay_s=[0.001, 0.001],
            stream_tokens=10,
        ) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=90.0, prefill_tps=1500.0, passed=True)
                manifest_path = tmp_path / "agentic_ttft_fail.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["pr_check", "agentic_multiturn"]

                        [[targets]]
                        name = "rocm-box"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "k0"
                        agentic_check = true
                        agentic_prompt_tokens = 256
                        max_turn2_ttft_s = 0.05
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(["--manifest", str(manifest_path), "--json-out", str(json_out)])

                self.assertEqual(rc, 1)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                cell = report["results"][0]
                self.assertEqual(cell["status"], "FAIL")
                self.assertIn("agentic_multiturn:FAIL", cell["quality_summary"])
                self.assertIn("turn2_ttft_s", " ".join(cell["errors"]))

    def test_agentic_relative_turn2_ttft_gate_catches_prefix_cache_miss(self) -> None:
        ok, errs = fleet_e2e.evaluate_agentic_metrics(
            turn1_ttft_s=10.0,
            turn2_ttft_s=2.8,
            turn2_decode_tps=60.0,
            max_turn2_ttft_s=3.0,
            min_agentic_tps=None,
        )
        self.assertFalse(ok)
        self.assertTrue(any("25%" in e or "0.25" in e for e in errs))

    def test_agentic_spec_vs_k0_breakeven_gate(self) -> None:
        with _MockOpenAIServer(
            model_id="qwen4-test",
            stream_ttft_s=[0.01, 0.005, 0.01, 0.005],
            stream_token_delay_s=[0.001, 0.001, 0.015, 0.015],
            stream_tokens=12,
        ) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=90.0, prefill_tps=1500.0, passed=True)
                manifest_path = tmp_path / "spec_vs_k0.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["pr_check", "agentic_multiturn"]

                        [[targets]]
                        name = "spark-cuda"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "k0"
                        agentic_check = true
                        agentic_prompt_tokens = 256
                        max_turn2_ttft_s = 1.0

                        [[targets.configs]]
                        name = "dflash2"
                        agentic_check = true
                        agentic_prompt_tokens = 256
                        max_turn2_ttft_s = 1.0
                        min_spec_vs_k0_ratio = 1.0
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(["--manifest", str(manifest_path), "--json-out", str(json_out)])

                self.assertEqual(rc, 1)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                k0_cell = report["results"][0]
                df_cell = report["results"][1]
                self.assertEqual(k0_cell["status"], "PASS")
                self.assertEqual(df_cell["status"], "FAIL")
                self.assertIn("spec_vs_k0:FAIL", df_cell["quality_summary"])
                self.assertIn("spec_vs_k0", " ".join(df_cell["errors"]))


class TestFleetE2EComprehensiveChecks(unittest.TestCase):
    """Tests for all 7 modular release-gate checks and failure modes."""

    def test_unknown_check_name_rejected_in_manifest(self) -> None:
        toml_text = textwrap.dedent(
            """\
            [defaults]
            checks = ["health_metrics", "nonexistent_check"]

            [[targets]]
            name = "box"
            host = "127.0.0.1"
            attach = true
            [[targets.configs]]
            name = "k0"
            """
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_checks.toml"
            path.write_text(toml_text, encoding="utf-8")
            with self.assertRaises(fleet_e2e.ManifestError):
                fleet_e2e.load_manifest(path)

    def test_all_seven_checks_pass_end_to_end(self) -> None:
        with _MockOpenAIServer(
            model_id="qwen4-full",
            stream_ttft_s=[0.01, 0.005, 0.005, 0.005],
            stream_token_delay_s=[0.001, 0.001, 0.001, 0.002],
            stream_tokens=16,
        ) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                stub = _write_stub_pr_check(tmp_path, decode_tps=115.0, prefill_tps=1900.0, passed=True)
                manifest_path = tmp_path / "all7.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        pr_check = {str(stub)!r}
                        output_dir = {str(tmp_path / "out")!r}

                        [[targets]]
                        name = "full-box"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true

                        [[targets.configs]]
                        name = "k0"
                        agentic_prompt_tokens = 256
                        max_turn2_ttft_s = 1.0
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(["--manifest", str(manifest_path), "--json-out", str(json_out)])

                self.assertEqual(rc, 0)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                cell = report["results"][0]
                self.assertEqual(cell["status"], "PASS")
                for chk in fleet_e2e.ALL_CHECKS:
                    self.assertEqual(cell["checks"].get(chk), "PASS", f"check {chk} must pass")

    def test_health_metrics_fails_on_nonzero_errors_total(self) -> None:
        with _MockOpenAIServer(metrics_errors_total=2) as srv:
            ok, err_val, detail = fleet_e2e.run_health_metrics_snapshot(f"http://127.0.0.1:{srv.port}")
            self.assertFalse(ok)
            self.assertEqual(err_val, 2.0)
            self.assertIn("warpgrid_requests_errors_total", detail)

    def test_concurrent_mixed_load_detects_cross_slot_bleed(self) -> None:
        with _MockOpenAIServer(cross_slot_bleed=True) as srv:
            ok, detail = fleet_e2e.run_concurrent_mixed_load_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                prompt_tokens=256,
                timeout_s=10.0,
            )
            self.assertFalse(ok)
            self.assertIn("MARKER_SHORT_A", detail)

    def test_tools_and_json_detects_invalid_json_schema(self) -> None:
        with _MockOpenAIServer(valid_json_schema=False) as srv:
            ok, detail = fleet_e2e.run_tools_and_json_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                timeout_s=10.0,
            )
            self.assertFalse(ok)
            self.assertIn("json_schema", detail)

    def test_thinking_controls_detects_reasoning_leak_when_off(self) -> None:
        with _MockOpenAIServer(leak_thinking_when_off=True) as srv:
            ok, detail = fleet_e2e.run_thinking_controls_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                timeout_s=10.0,
            )
            self.assertFalse(ok)
            self.assertIn("thinking_off", detail)

    def test_cancel_recovery_detects_stuck_active_slot(self) -> None:
        with _MockOpenAIServer(stuck_active_after_cancel=True, stream_token_delay_s=[0.01]) as srv:
            ok, detail = fleet_e2e.run_cancel_recovery_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                timeout_s=10.0,
                recovery_wait_s=0.3,
            )
            self.assertFalse(ok)
            self.assertIn("warpgrid_requests_active", detail)

    def test_stream_recognizes_warpgrid_reasoning_deltas(self) -> None:
        with _MockOpenAIServer(stream_reasoning_only=True, stream_tokens=8) as srv:
            ttft, tps, _, n_tok = fleet_e2e._stream_chat_completion(
                f"http://127.0.0.1:{srv.port}",
                {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                timeout_s=10.0,
            )
            self.assertGreaterEqual(ttft, 0.0)
            self.assertGreater(tps, 0.0)
            self.assertEqual(n_tok, 8)

    def test_stream_rejects_sse_error_and_premature_eof(self) -> None:
        with _MockOpenAIServer(stream_emit_error=True) as srv:
            with self.assertRaises(fleet_e2e.FleetExecutionError):
                fleet_e2e._stream_chat_completion(
                    f"http://127.0.0.1:{srv.port}",
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    timeout_s=10.0,
                )
        with _MockOpenAIServer(stream_omit_terminal=True) as srv:
            with self.assertRaises(fleet_e2e.FleetExecutionError):
                fleet_e2e._stream_chat_completion(
                    f"http://127.0.0.1:{srv.port}",
                    {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    timeout_s=10.0,
                )

    def test_cancel_recovery_rejects_sse_error_frame(self) -> None:
        with _MockOpenAIServer(stream_emit_error=True) as srv:
            ok, detail = fleet_e2e.run_cancel_recovery_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                timeout_s=10.0,
                recovery_wait_s=0.3,
            )
            self.assertFalse(ok)
            self.assertIn("SSE error", detail)

    def test_tools_and_json_rejects_additional_properties(self) -> None:
        with _MockOpenAIServer(extra_json_property=True) as srv:
            ok, detail = fleet_e2e.run_tools_and_json_probe(
                f"http://127.0.0.1:{srv.port}",
                "test-model",
                timeout_s=10.0,
            )
            self.assertFalse(ok)
            self.assertIn("schema check", detail)

    def test_explicit_spec_ratio_fails_when_k0_baseline_is_missing(self) -> None:
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="127.0.0.1",
            attach=True,
            configs=(fleet_e2e.RunConfig(name="dflash2", min_spec_vs_k0_ratio=1.0),),
        )
        cells = [fleet_e2e.Cell(index=0, target=target, config=target.configs[0])]
        results = [
            fleet_e2e.CellResult(
                target="spark-cuda",
                config="dflash2",
                model="qwen4",
                status="PASS",
                decode_c1_tps=100.0,
                prefill_tps=1500.0,
                quality_summary="agentic_multiturn:PASS",
                duration_s=1.0,
                agentic_decode_tps=85.0,
            )
        ]
        fleet_e2e.apply_spec_vs_k0_gates(cells, results)
        self.assertEqual(results[0].status, "FAIL")
        self.assertIn("missing k0 baseline", " ".join(results[0].errors))

    def test_invalid_utf8_response_fails_check_cleanly_without_crashing_fleet(self) -> None:
        with _MockOpenAIServer(model_id="bad-utf8-model", invalid_utf8_on_tools=True) as bad_srv, _MockOpenAIServer(
            model_id="good-model"
        ) as good_srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                manifest_path = tmp_path / "utf8.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["health_metrics", "tools_and_json", "thinking_controls"]

                        [[targets]]
                        name = "box-bad-utf8"
                        host = "127.0.0.1"
                        port = {bad_srv.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"

                        [[targets]]
                        name = "box-good"
                        host = "127.0.0.1"
                        port = {good_srv.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"
                md_out = tmp_path / "report.md"

                with contextlib.redirect_stdout(io.StringIO()):
                    rc = fleet_e2e.main(
                        ["--manifest", str(manifest_path), "--json-out", str(json_out), "--md-out", str(md_out)]
                    )

                self.assertEqual(rc, 1)
                self.assertTrue(json_out.is_file())
                self.assertTrue(md_out.is_file())
                report = json.loads(json_out.read_text(encoding="utf-8"))
                self.assertFalse(report["passed"])
                self.assertEqual(len(report["results"]), 2)
                bad_cell = report["results"][0]
                good_cell = report["results"][1]
                self.assertEqual(bad_cell["status"], "FAIL")
                self.assertEqual(bad_cell["checks"]["tools_and_json"], "FAIL")
                self.assertEqual(bad_cell["checks"]["thinking_controls"], "PASS")
                self.assertEqual(bad_cell["checks"]["health_metrics"], "PASS")
                err_text = " ".join(bad_cell["errors"])
                self.assertIn("invalid UTF-8", err_text)
                self.assertIn("fffe", err_text)
                self.assertEqual(good_cell["status"], "PASS")

    def test_unexpected_exception_in_check_fails_only_that_check_and_renders_report(self) -> None:
        with _MockOpenAIServer(model_id="good-model") as srv:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                manifest_path = tmp_path / "exc.toml"
                manifest_path.write_text(
                    textwrap.dedent(
                        f"""\
                        [defaults]
                        output_dir = {str(tmp_path / "out")!r}
                        checks = ["health_metrics", "thinking_controls"]

                        [[targets]]
                        name = "box-exc"
                        host = "127.0.0.1"
                        port = {srv.port}
                        attach = true
                        [[targets.configs]]
                        name = "k0"
                        """
                    ),
                    encoding="utf-8",
                )
                json_out = tmp_path / "report.json"
                md_out = tmp_path / "report.md"

                with mock.patch.object(fleet_e2e, "run_thinking_controls_probe", side_effect=RuntimeError("boom")):
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc = fleet_e2e.main(
                            ["--manifest", str(manifest_path), "--json-out", str(json_out), "--md-out", str(md_out)]
                        )

                self.assertEqual(rc, 1)
                report = json.loads(json_out.read_text(encoding="utf-8"))
                cell = report["results"][0]
                self.assertEqual(cell["status"], "FAIL")
                self.assertEqual(cell["checks"]["thinking_controls"], "FAIL")
                self.assertEqual(cell["checks"]["health_metrics"], "PASS")
                self.assertIn("boom", " ".join(cell["errors"]))

    def test_unconfirmed_remote_launch_poisons_host_to_prevent_gpu_collision(self) -> None:
        configs = (fleet_e2e.RunConfig(name="k0"), fleet_e2e.RunConfig(name="dflash2"))
        target = fleet_e2e.TargetConfig(
            name="spark-cuda",
            host="spark-box",
            ssh_host="spark-box",
            binary="/opt/warpgrid",
            model="/models/qwen4",
            attach=False,
            configs=configs,
        )
        cells = [fleet_e2e.Cell(index=i, target=target, config=c) for i, c in enumerate(configs)]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                fleet_e2e,
                "start_remote_server",
                side_effect=fleet_e2e.FleetExecutionError("SSH launch timed out"),
            ) as mock_start:
                results = fleet_e2e.run_fleet(
                    cells,
                    fleet_e2e.Defaults(checks=()),
                    force_attach=False,
                    output_dir=Path(tmp),
                )
        self.assertEqual(mock_start.call_count, 1)
        self.assertEqual(results[0].status, "FAIL")
        self.assertTrue(results[0].cleanup_failed)
        self.assertEqual(results[1].status, "FAIL")
        self.assertIn("aborted", results[1].errors[0])

    def test_probes_send_thinking_safe_max_tokens_and_budgets(self) -> None:
        with _MockOpenAIServer(model_id="qwen4-thinking", stream_tokens=8) as srv:
            url = f"http://127.0.0.1:{srv.port}"
            ok_tools, detail_tools = fleet_e2e.run_tools_and_json_probe(url, "qwen4-thinking", timeout_s=10.0)
            self.assertTrue(ok_tools, detail_tools)
            ok_think, detail_think = fleet_e2e.run_thinking_controls_probe(url, "qwen4-thinking", timeout_s=10.0)
            self.assertTrue(ok_think, detail_think)
            ok_conc, detail_conc = fleet_e2e.run_concurrent_mixed_load_probe(
                url, "qwen4-thinking", prompt_tokens=128, timeout_s=10.0
            )
            self.assertTrue(ok_conc, detail_conc)
            ok_cancel, detail_cancel = fleet_e2e.run_cancel_recovery_probe(
                url, "qwen4-thinking", timeout_s=10.0, recovery_wait_s=1.0
            )
            self.assertTrue(ok_cancel, detail_cancel)

            non_stream_reqs = [r for r in srv.requests if not r.get("stream")]
            checked_512 = 0
            for req in non_stream_reqs:
                chat_kwargs = req.get("chat_template_kwargs") or {}
                if chat_kwargs.get("enable_thinking") is False:
                    continue
                if req.get("thinking_budget") == 32:
                    continue
                self.assertGreaterEqual(req.get("max_tokens", 0), 512, f"Expected max_tokens>=512 in {req}")
                self.assertEqual(req.get("thinking_budget"), 128, f"Expected thinking_budget=128 in {req}")
                self.assertEqual(req.get("reasoning_effort"), "low", f"Expected reasoning_effort='low' in {req}")
                checked_512 += 1
            self.assertGreaterEqual(checked_512, 7)

    def test_concurrent_mixed_load_handles_reasoning_only_long_stream(self) -> None:
        with _MockOpenAIServer(
            model_id="qwen4-thinking",
            stream_reasoning_only=True,
            stream_tokens=8,
        ) as srv:
            ok, detail = fleet_e2e.run_concurrent_mixed_load_probe(
                f"http://127.0.0.1:{srv.port}",
                "qwen4-thinking",
                prompt_tokens=128,
                timeout_s=10.0,
            )
            self.assertTrue(ok, detail)


if __name__ == "__main__":
    unittest.main()
