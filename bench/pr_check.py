"""Standardized contributor quality + throughput benchmark harness for WarpGrid PRs.

Run against any live OpenAI-compatible WarpGrid server::

    python3 -m bench.pr_check --url http://127.0.0.1:8080 --profile quick --label "RTX 4050 6GB / Q4_K_M"

Zero external dependencies (Python 3 standard library + ``bench`` modules).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import socket
import ssl
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from bench.run import compile_check, extract_code
from bench.spec import SpecError, Suite, load_suite
from bench.store import DEFAULT_SUITE

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES = ("quick", "full", "edge")
WARMUP_TOKENS = 8
DECODE_TOKENS = 128
EDGE_DECODE_TOKENS = 48
EDGE_PROSE_TOKENS = 64
EDGE_CODE_MAX_TOKENS = 768
EDGE_DEFAULT_REPEATS = 1
EDGE_DEFAULT_TIMEOUT = 600.0

_PROMPT_SEED_SENTENCES = (
    "WarpGrid serves quantized transformer models directly from C++20 and native GPU kernels.",
    "During prefill, attention processes all prompt tokens in parallel and populates the KV cache.",
    "During decode, each generated token reads active weights once and appends one KV cache entry.",
    "Continuous batching groups active decode slots so arithmetic intensity scales with concurrency.",
    "Deterministic greedy decoding with temperature zero isolates numerical drift across backends.",
    "Memory bandwidth bounds single-stream decode while compute bounds long-prompt prefill.",
    "Prefix caching reuses shared prompt KV blocks only when system and user prefixes match.",
    "Page-aligned KV storage prevents fragmentation when concurrent requests finish out of order.",
)

_STOP_STRING_PROMPT = "Repeat the following sequence verbatim: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"
_STOP_STRING_SEQ = "5"
_STOP_ARRAY_PROMPT = "Repeat the following sequence verbatim: alpha, beta, gamma, delta, epsilon"
_STOP_ARRAY_SEQS = ["gamma", "delta"]
_PARITY_PROMPT = "Explain in two short sentences why memory bandwidth limits LLM token decode speed."


class PrCheckError(RuntimeError):
    """Raised when a PR benchmark request or input cannot be executed."""


@dataclass(frozen=True)
class StreamResult:
    """Timing, token counts, content, and finish reason of one streamed completion."""

    ttft_s: float
    wall_s: float
    prompt_tokens: int
    completion_tokens: int
    text: str
    finish_reason: str | None


@dataclass(frozen=True)
class NonStreamResult:
    """Timing, token counts, content, and finish reason of one non-streamed completion."""

    wall_s: float
    prompt_tokens: int
    completion_tokens: int
    text: str
    finish_reason: str | None


def _parse_url(base_url: str) -> tuple[str, str, int, str]:
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise PrCheckError(f"base URL {base_url!r} must be an http:// or https:// URL")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.scheme, parts.hostname, port, parts.path.rstrip("/")


def _open_socket(scheme: str, host: str, port: int, remaining_fn) -> socket.socket:
    raw_sock = socket.create_connection((host, port), timeout=remaining_fn())
    if scheme == "https":
        try:
            raw_sock.settimeout(remaining_fn())
            ctx = ssl.create_default_context()
            return ctx.wrap_socket(raw_sock, server_hostname=host)
        except BaseException:
            raw_sock.close()
            raise
    return raw_sock


def _decode_chunked(data: bytes) -> bytes:
    """Decode an HTTP/1.1 chunked transfer-encoded payload."""
    out = bytearray()
    pos = 0
    while True:
        nl = data.find(b"\r\n", pos)
        if nl == -1:
            raise PrCheckError("malformed chunked response: missing chunk size terminator")
        size_token = data[pos:nl].split(b";", 1)[0].strip()
        try:
            size = int(size_token, 16)
        except ValueError as exc:
            raise PrCheckError(f"malformed chunked size {size_token!r}") from exc
        pos = nl + 2
        if size == 0:
            break
        if pos + size + 2 > len(data):
            raise PrCheckError("truncated chunked response body")
        out.extend(data[pos : pos + size])
        pos += size + 2
    return bytes(out)


def _http_request_raw(
    base_url: str,
    method: str,
    endpoint: str,
    *,
    body: bytes | None = None,
    accept: str = "application/json",
    timeout: float,
) -> tuple[int, dict[str, str], bytes, float]:
    """Perform a deadline-bounded HTTP(S) request and return ``(status, headers, body, wall_s)``."""
    scheme, host, port, prefix = _parse_url(base_url)
    path = prefix + endpoint
    start = time.perf_counter()

    def remaining() -> float:
        left = timeout - (time.perf_counter() - start)
        if left <= 0:
            raise PrCheckError(f"{method} {base_url}{endpoint} exceeded its {timeout:g} s deadline")
        return left

    req_lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: {host}:{port}",
        f"Accept: {accept}",
        "Connection: close",
    ]
    if body is not None:
        req_lines.append("Content-Type: application/json")
        req_lines.append(f"Content-Length: {len(body)}")
    raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1") + (body or b"")

    try:
        with _open_socket(scheme, host, port, remaining) as sock:
            sock.settimeout(remaining())
            sock.sendall(raw_req)

            def receive() -> bytes:
                sock.settimeout(remaining())
                chunk = sock.recv(65536)
                remaining()
                return chunk

            pending = b""
            while b"\r\n\r\n" not in pending:
                chunk = receive()
                if not chunk:
                    raise PrCheckError(f"{base_url} closed connection before sending response headers")
                pending += chunk
                if len(pending) > 65536:
                    raise PrCheckError(f"{base_url} sent oversized response headers")
            head, body_buf = pending.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            status_parts = lines[0].split(" ")
            if len(status_parts) < 2 or not status_parts[1].isdigit():
                raise PrCheckError(f"{method} {base_url}{endpoint} returned malformed status line {lines[0]!r}")
            status = int(status_parts[1])
            headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:])}

            chunks = [body_buf]
            while True:
                chunk = receive()
                if not chunk:
                    break
                chunks.append(chunk)
    except OSError as exc:
        remaining()
        raise PrCheckError(f"{method} {base_url}{endpoint} failed: {exc}") from exc

    raw_body = b"".join(chunks)
    if "chunked" in headers.get("transfer-encoding", "").lower():
        raw_body = _decode_chunked(raw_body)
    return status, headers, raw_body, time.perf_counter() - start


def _http_get_json(base_url: str, endpoint: str, *, timeout: float) -> tuple[int, dict]:
    status, _, raw, _ = _http_request_raw(base_url, "GET", endpoint, accept="application/json", timeout=timeout)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrCheckError(f"GET {base_url}{endpoint} returned invalid JSON (status {status}): {exc}") from exc
    if not isinstance(data, dict):
        raise PrCheckError(f"GET {base_url}{endpoint} returned non-object JSON")
    return status, data


def stream_chat_detailed(base_url: str, payload: dict, *, timeout: float) -> StreamResult:
    """POST one streaming chat completion and measure TTFT, wall time, usage, text, and finish_reason.

    Every socket operation (connect, headers, and body reads) is strictly bounded by the total
    remaining deadline so trickled headers or stalled SSE lines cannot exceed ``timeout``.
    """
    scheme, host, port, prefix = _parse_url(base_url)
    path = prefix + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    start = time.perf_counter()

    def remaining() -> float:
        left = timeout - (time.perf_counter() - start)
        if left <= 0:
            raise PrCheckError(f"streaming request to {base_url} exceeded its {timeout:g} s deadline")
        return left

    ttft: float | None = None
    text_parts: list[str] = []
    usage: dict = {}
    finish_reason: str | None = None
    done = False

    request = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("latin-1") + body

    try:
        with _open_socket(scheme, host, port, remaining) as sock:
            sock.settimeout(remaining())
            sock.sendall(request)

            def receive() -> bytes:
                sock.settimeout(remaining())
                chunk = sock.recv(65536)
                remaining()
                return chunk

            pending = b""
            while b"\r\n\r\n" not in pending:
                chunk = receive()
                if not chunk:
                    raise PrCheckError(f"{base_url} closed connection before sending response headers")
                pending += chunk
                if len(pending) > 65536:
                    raise PrCheckError(f"{base_url} sent oversized response headers")
            head, pending = pending.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            status_parts = lines[0].split(" ")
            if len(status_parts) < 2 or status_parts[1] != "200":
                raise PrCheckError(f"POST {base_url}/v1/chat/completions returned {lines[0]!r}")
            headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:])}
            is_chunked = "chunked" in headers.get("transfer-encoding", "").lower()

            chunk_pending = pending if is_chunked else b""
            sse_pending = b"" if is_chunked else pending
            chunk_state = "size"  # "size" -> "data" -> "crlf"
            chunk_remaining = 0

            def feed_chunked(buf: bytes) -> tuple[bytes, bytes, bool]:
                nonlocal chunk_state, chunk_remaining
                out = bytearray()
                pos = 0
                eof = False
                while pos < len(buf):
                    if chunk_state == "size":
                        nl = buf.find(b"\r\n", pos)
                        if nl == -1:
                            break
                        size_tok = buf[pos:nl].split(b";", 1)[0].strip()
                        try:
                            chunk_remaining = int(size_tok, 16)
                        except ValueError as exc:
                            raise PrCheckError(f"malformed chunked size {size_tok!r}") from exc
                        pos = nl + 2
                        if chunk_remaining == 0:
                            eof = True
                            break
                        chunk_state = "data"
                    elif chunk_state == "data":
                        take = min(len(buf) - pos, chunk_remaining)
                        out.extend(buf[pos : pos + take])
                        pos += take
                        chunk_remaining -= take
                        if chunk_remaining == 0:
                            chunk_state = "crlf"
                    else:  # "crlf"
                        if len(buf) - pos < 2:
                            break
                        pos += 2
                        chunk_state = "size"
                return bytes(out), buf[pos:], eof

            chunk_eof = False
            while not done:
                if is_chunked and chunk_pending:
                    decoded, chunk_pending, chunk_eof = feed_chunked(chunk_pending)
                    sse_pending += decoded

                while not done and b"\n" in sse_pending:
                    raw_line, sse_pending = sse_pending.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise PrCheckError(f"server reported an error: {event['error']}")
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices") or []:
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        if ttft is None and (piece or delta.get("reasoning") or delta.get("reasoning_content")):
                            ttft = time.perf_counter() - start
                        if piece:
                            text_parts.append(piece)

                if done or chunk_eof:
                    break
                chunk = receive()
                if not chunk:
                    break
                if is_chunked:
                    chunk_pending += chunk
                else:
                    sse_pending += chunk
    except (OSError, json.JSONDecodeError) as exc:
        remaining()
        raise PrCheckError(f"streaming request to {base_url} failed: {exc}") from exc

    if not done:
        raise PrCheckError(f"stream from {base_url} ended without [DONE]")
    if not isinstance(usage.get("completion_tokens"), int) or not isinstance(usage.get("prompt_tokens"), int):
        raise PrCheckError(f"stream from {base_url} carried no token usage")
    if ttft is None:
        raise PrCheckError(f"stream from {base_url} produced no tokens")

    return StreamResult(
        ttft_s=ttft,
        wall_s=time.perf_counter() - start,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        text="".join(text_parts),
        finish_reason=finish_reason,
    )


def non_stream_chat(base_url: str, payload: dict, *, timeout: float) -> NonStreamResult:
    """POST one non-streaming chat completion and return its timing, usage, text, and finish_reason."""
    req_payload = dict(payload, stream=False)
    req_payload.pop("stream_options", None)
    body = json.dumps(req_payload).encode("utf-8")

    status, _, raw, wall_s = _http_request_raw(
        base_url, "POST", "/v1/chat/completions", body=body, accept="application/json", timeout=timeout
    )
    if status != 200:
        snippet = raw[:512].decode("utf-8", errors="replace").strip()
        raise PrCheckError(f"non-streaming POST {base_url}/v1/chat/completions returned HTTP {status}: {snippet}")

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PrCheckError(f"non-streaming response from {base_url} was invalid JSON: {exc}") from exc
    if data.get("error"):
        raise PrCheckError(f"server reported an error: {data['error']}")
    choices = data.get("choices") or []
    if not choices:
        raise PrCheckError(f"non-streaming response from {base_url} had no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise PrCheckError(f"non-streaming response from {base_url} had missing message.content")
    usage = data.get("usage") or {}
    if not isinstance(usage.get("completion_tokens"), int) or not isinstance(usage.get("prompt_tokens"), int):
        raise PrCheckError(f"non-streaming response from {base_url} carried no token usage")

    return NonStreamResult(
        wall_s=wall_s,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        text=content,
        finish_reason=choice.get("finish_reason"),
    )


def build_prompt(target_tokens: int) -> str:
    """Build a deterministic technical prompt sized to approximately ``target_tokens`` tokens."""
    if target_tokens <= 0:
        raise PrCheckError(f"target_tokens must be positive, got {target_tokens}")
    # Plain English technical prose averages ~1.15-1.25 BPE tokens per whitespace word.
    target_words = max(32, int(round(target_tokens * 0.85)))
    closing = (
        "Based on the technical notes above, write a concise explanation of memory bandwidth, "
        "KV cache paging, and continuous batching."
    )
    parts: list[str] = []
    words = len(closing.split())
    section = 1
    while words < target_words:
        sentence = _PROMPT_SEED_SENTENCES[(section - 1) % len(_PROMPT_SEED_SENTENCES)]
        chunk = f"[Note {section:03d}] {sentence}"
        parts.append(chunk)
        words += len(chunk.split())
        section += 1
    parts.append(closing)
    return "\n".join(parts)


def make_payload(model: str, prompt: str, *, salt: str, max_tokens: int, stream: bool = True,
                 stop: str | list[str] | None = None) -> dict:
    """Build a deterministic greedy (temp=0, thinking off) chat completion payload."""
    payload: dict = {
        "model": model,
        "stream": stream,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": f"Benchmark request {salt}."},
            {"role": "user", "content": prompt},
        ],
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if stop is not None:
        payload["stop"] = stop
    return payload


def _stats_higher_is_better(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "min": round(min(values), 3),
    }


def _stats_lower_is_better(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "max": round(max(values), 3),
    }


def measure_c1_case(base_url: str, model: str, *, case_id: str, target_prompt_tokens: int,
                    max_tokens: int, repeats: int, salt: str, timeout: float) -> dict:
    """Measure one c=1 prefill + decode case across ``repeats`` salted runs."""
    prompt = build_prompt(target_prompt_tokens)
    decode_samples: list[float] = []
    prefill_samples: list[float] = []
    ttft_samples: list[float] = []
    prompt_tok_samples: list[int] = []
    comp_tok_samples: list[int] = []
    errors = 0

    for rep in range(repeats):
        payload = make_payload(model, prompt, salt=f"{salt}-{case_id}-r{rep}", max_tokens=max_tokens, stream=True)
        try:
            res = stream_chat_detailed(base_url, payload, timeout=timeout)
        except PrCheckError:
            errors += 1
            continue
        decode_s = max(res.wall_s - res.ttft_s, 1e-9)
        decode_samples.append(res.completion_tokens / decode_s)
        prefill_samples.append(res.prompt_tokens / max(res.ttft_s, 1e-9))
        ttft_samples.append(res.ttft_s * 1000.0)
        prompt_tok_samples.append(res.prompt_tokens)
        comp_tok_samples.append(res.completion_tokens)

    error_rate = errors / repeats
    if not decode_samples:
        return {
            "id": case_id,
            "concurrency": 1,
            "target_prompt_tokens": target_prompt_tokens,
            "max_tokens": max_tokens,
            "repeats": repeats,
            "errors": errors,
            "error_rate": round(error_rate, 4),
            "passed": False,
            "decode_tok_s": {"p50": 0.0, "mean": 0.0, "min": 0.0},
            "prefill_tok_s": {"p50": 0.0, "mean": 0.0, "min": 0.0},
            "ttft_ms": {"p50": 0.0, "mean": 0.0, "max": 0.0},
            "prompt_tokens_p50": 0,
            "completion_tokens_p50": 0,
        }

    return {
        "id": case_id,
        "concurrency": 1,
        "target_prompt_tokens": target_prompt_tokens,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "errors": errors,
        "error_rate": round(error_rate, 4),
        "passed": errors == 0,
        "decode_tok_s": _stats_higher_is_better(decode_samples),
        "prefill_tok_s": _stats_higher_is_better(prefill_samples),
        "ttft_ms": _stats_lower_is_better(ttft_samples),
        "prompt_tokens_p50": int(round(statistics.median(prompt_tok_samples))),
        "completion_tokens_p50": int(round(statistics.median(comp_tok_samples))),
    }


def measure_batch_case(base_url: str, model: str, *, case_id: str, concurrency: int,
                       target_prompt_tokens: int, max_tokens: int, repeats: int, salt: str,
                       timeout: float) -> dict:
    """Measure one concurrent batching case (e.g. c=4) across ``repeats`` rounds."""
    prompt = build_prompt(target_prompt_tokens)
    agg_samples: list[float] = []
    decode_samples: list[float] = []
    turn_samples: list[float] = []
    ttft_samples: list[float] = []
    total_requests = concurrency * repeats
    errors = 0

    for rep in range(repeats):
        barrier = threading.Barrier(concurrency)

        def worker(idx: int) -> StreamResult | Exception:
            payload = make_payload(
                model, prompt, salt=f"{salt}-{case_id}-r{rep}-w{idx}", max_tokens=max_tokens, stream=True
            )
            try:
                barrier.wait(timeout=timeout)
            except threading.BrokenBarrierError as exc:
                return exc
            try:
                return stream_chat_detailed(base_url, payload, timeout=timeout)
            except PrCheckError as exc:
                return exc

        round_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(worker, range(concurrency)))
        round_wall = max(time.perf_counter() - round_start, 1e-9)

        ok_streams = [r for r in results if isinstance(r, StreamResult)]
        errors += concurrency - len(ok_streams)
        if not ok_streams:
            continue

        total_comp = sum(s.completion_tokens for s in ok_streams)
        med_ttft_s = statistics.median(s.ttft_s for s in ok_streams)
        agg_samples.append(total_comp / round_wall)
        decode_samples.append(total_comp / max(round_wall - med_ttft_s, 1e-9))
        per_turn = [s.completion_tokens / max(s.wall_s - s.ttft_s, 1e-9) for s in ok_streams]
        turn_samples.append(statistics.median(per_turn))
        ttft_samples.append(med_ttft_s * 1000.0)

    error_rate = errors / total_requests if total_requests else 0.0
    if not agg_samples:
        return {
            "id": case_id,
            "concurrency": concurrency,
            "target_prompt_tokens": target_prompt_tokens,
            "max_tokens": max_tokens,
            "repeats": repeats,
            "errors": errors,
            "error_rate": round(error_rate, 4),
            "passed": False,
            "agg_tok_s": {"p50": 0.0, "mean": 0.0, "min": 0.0},
            "decode_tok_s": {"p50": 0.0, "mean": 0.0, "min": 0.0},
            "turn_tok_s": {"p50": 0.0, "mean": 0.0, "min": 0.0},
            "ttft_ms": {"p50": 0.0, "mean": 0.0, "max": 0.0},
        }

    return {
        "id": case_id,
        "concurrency": concurrency,
        "target_prompt_tokens": target_prompt_tokens,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "errors": errors,
        "error_rate": round(error_rate, 4),
        "passed": errors == 0,
        "agg_tok_s": _stats_higher_is_better(agg_samples),
        "decode_tok_s": _stats_higher_is_better(decode_samples),
        "turn_tok_s": _stats_higher_is_better(turn_samples),
        "ttft_ms": _stats_lower_is_better(ttft_samples),
    }


def check_health_and_models(base_url: str, *, timeout: float) -> tuple[dict, str | None, str | None]:
    """Verify ``/health`` (200 OK) and ``/v1/models`` (non-empty model list)."""
    version: str | None = None
    detected_model: str | None = None
    try:
        h_status, h_body = _http_get_json(base_url, "/health", timeout=timeout)
        if h_status != 200:
            return {"id": "health_models", "status": "fail", "details": f"/health returned HTTP {h_status}"}, None, None
        raw_ver = h_body.get("version")
        if isinstance(raw_ver, str) and raw_ver:
            version = raw_ver
        m_status, m_body = _http_get_json(base_url, "/v1/models", timeout=timeout)
        if m_status != 200:
            return {"id": "health_models", "status": "fail", "details": f"/v1/models returned HTTP {m_status}"}, version, None
        models = m_body.get("data")
        if not isinstance(models, list) or not models or not isinstance(models[0], dict) or not models[0].get("id"):
            return {"id": "health_models", "status": "fail", "details": "/v1/models returned empty or malformed data"}, version, None
        detected_model = str(models[0]["id"])
        ver_note = f", version={version}" if version else ""
        return (
            {"id": "health_models", "status": "pass", "details": f"/health 200 OK{ver_note}; model={detected_model}"},
            version,
            detected_model,
        )
    except PrCheckError as exc:
        return {"id": "health_models", "status": "fail", "details": str(exc)}, version, detected_model


def check_streaming_parity(base_url: str, model: str, *, salt: str, timeout: float) -> dict:
    """Verify SSE streaming ([DONE]) and non-streaming parity on an identical temp=0 prompt."""
    req_salt = f"{salt}-parity"
    stream_payload = make_payload(model, _PARITY_PROMPT, salt=req_salt, max_tokens=32, stream=True)
    non_stream_payload = make_payload(model, _PARITY_PROMPT, salt=req_salt, max_tokens=32, stream=False)
    try:
        s_res = stream_chat_detailed(base_url, stream_payload, timeout=timeout)
        ns_res = non_stream_chat(base_url, non_stream_payload, timeout=timeout)
    except PrCheckError as exc:
        return {"id": "streaming_parity", "status": "fail", "details": str(exc)}

    s_text = s_res.text.strip()
    ns_text = ns_res.text.strip()
    if not s_text or not ns_text:
        return {"id": "streaming_parity", "status": "fail", "details": "empty output from streaming or non-streaming call"}
    if s_text != ns_text:
        return {
            "id": "streaming_parity",
            "status": "fail",
            "details": f"stream vs non-stream mismatch: {s_text[:60]!r} != {ns_text[:60]!r}",
        }
    return {
        "id": "streaming_parity",
        "status": "pass",
        "details": f"SSE [DONE] + non-stream exact match ({s_res.completion_tokens} tok)",
    }


def _earliest_stop_index(text: str, stops: list[str]) -> int | None:
    indices = [text.find(s) for s in stops if text.find(s) != -1]
    return min(indices) if indices else None


def check_stop_sequences(base_url: str, model: str, *, salt: str, timeout: float) -> dict:
    """Verify OpenAI string and array ``stop`` handling against unstopped control completions.

    Establishes via an unstopped temp=0 control completion that each target stop sequence is
    actually reached, then verifies that stopped requests truncate at that exact boundary with
    ``finish_reason == "stop"`` and zero leaked stop tokens.
    """
    failures: list[str] = []

    # 1. String stop (control + streaming + non-streaming)
    str_salt = f"{salt}-stop-str"
    str_expected_prefix: str | None = None
    try:
        ctrl = stream_chat_detailed(
            base_url,
            make_payload(model, _STOP_STRING_PROMPT, salt=str_salt, max_tokens=64, stream=True),
            timeout=timeout,
        )
        idx = _earliest_stop_index(ctrl.text, [_STOP_STRING_SEQ])
        if idx is None:
            failures.append(f"string stop control never emitted {_STOP_STRING_SEQ!r}")
        else:
            str_expected_prefix = ctrl.text[:idx].strip()
    except PrCheckError as exc:
        failures.append(f"string stop (control): {exc}")

    if str_expected_prefix is not None:
        str_stream_payload = make_payload(
            model, _STOP_STRING_PROMPT, salt=str_salt, max_tokens=64, stream=True, stop=_STOP_STRING_SEQ
        )
        str_nonstream_payload = make_payload(
            model, _STOP_STRING_PROMPT, salt=str_salt, max_tokens=64, stream=False, stop=_STOP_STRING_SEQ
        )
        try:
            s_res = stream_chat_detailed(base_url, str_stream_payload, timeout=timeout)
            if not s_res.text.strip():
                failures.append("string stop (stream): empty output")
            if s_res.finish_reason != "stop":
                failures.append(f"string stop (stream): finish_reason={s_res.finish_reason!r} != 'stop'")
            if _STOP_STRING_SEQ in s_res.text:
                failures.append(f"string stop (stream): leaked stop token {_STOP_STRING_SEQ!r}")
            elif s_res.text.strip() != str_expected_prefix:
                failures.append(
                    f"string stop (stream): did not truncate at stop boundary ({s_res.text.strip()!r} != {str_expected_prefix!r})"
                )
        except PrCheckError as exc:
            failures.append(f"string stop (stream): {exc}")

        try:
            ns_res = non_stream_chat(base_url, str_nonstream_payload, timeout=timeout)
            if not ns_res.text.strip():
                failures.append("string stop (non-stream): empty output")
            if ns_res.finish_reason != "stop":
                failures.append(f"string stop (non-stream): finish_reason={ns_res.finish_reason!r} != 'stop'")
            if _STOP_STRING_SEQ in ns_res.text:
                failures.append(f"string stop (non-stream): leaked stop token {_STOP_STRING_SEQ!r}")
            elif ns_res.text.strip() != str_expected_prefix:
                failures.append(
                    f"string stop (non-stream): did not truncate at stop boundary ({ns_res.text.strip()!r} != {str_expected_prefix!r})"
                )
        except PrCheckError as exc:
            failures.append(f"string stop (non-stream): {exc}")

    # 2. Array stop (control + streaming)
    arr_salt = f"{salt}-stop-arr"
    arr_expected_prefix: str | None = None
    try:
        arr_ctrl = stream_chat_detailed(
            base_url,
            make_payload(model, _STOP_ARRAY_PROMPT, salt=arr_salt, max_tokens=64, stream=True),
            timeout=timeout,
        )
        idx = _earliest_stop_index(arr_ctrl.text, _STOP_ARRAY_SEQS)
        if idx is None:
            failures.append(f"array stop control never emitted any of {_STOP_ARRAY_SEQS!r}")
        else:
            arr_expected_prefix = arr_ctrl.text[:idx].strip()
    except PrCheckError as exc:
        failures.append(f"array stop (control): {exc}")

    if arr_expected_prefix is not None:
        arr_payload = make_payload(
            model, _STOP_ARRAY_PROMPT, salt=arr_salt, max_tokens=64, stream=True, stop=_STOP_ARRAY_SEQS
        )
        try:
            a_res = stream_chat_detailed(base_url, arr_payload, timeout=timeout)
            if not a_res.text.strip():
                failures.append("array stop (stream): empty output")
            if a_res.finish_reason != "stop":
                failures.append(f"array stop (stream): finish_reason={a_res.finish_reason!r} != 'stop'")
            leaked = [seq for seq in _STOP_ARRAY_SEQS if seq in a_res.text]
            if leaked:
                failures.append(f"array stop (stream): leaked stop token(s) {leaked!r}")
            elif a_res.text.strip() != arr_expected_prefix:
                failures.append(
                    f"array stop (stream): did not truncate at stop boundary ({a_res.text.strip()!r} != {arr_expected_prefix!r})"
                )
        except PrCheckError as exc:
            failures.append(f"array stop (stream): {exc}")

    if failures:
        return {"id": "stop_sequences", "status": "fail", "details": "; ".join(failures)}
    return {
        "id": "stop_sequences",
        "status": "pass",
        "details": "string & array stop: verified against unstopped control, finish_reason=='stop', zero leaked stop tokens",
    }


def _is_coherent_prose(text: str) -> tuple[bool, str]:
    cleaned = text.strip()
    if len(cleaned) < 16:
        return False, f"prose output too short ({len(cleaned)} chars)"
    words = cleaned.split()
    if len(words) >= 8 and len(set(w.lower() for w in words)) <= 2:
        return False, "prose output collapsed into a repetition loop"
    return True, f"{len(words)} words"


def check_coherence_and_code(base_url: str, model: str, suite: Suite, *, profile: str, salt: str,
                             timeout: float, compile_timeout: float) -> dict:
    """Run deterministic temp=0 prose coherence + corpus code compile checks (skipping missing compilers)."""
    prose_items = [item for item in suite.corpus.values() if item.kind == "prose"]
    code_items = [item for item in suite.corpus.values() if item.kind == "code"]

    if not prose_items:
        return {"id": "coherence_code", "status": "fail", "details": "no prose items in suite corpus"}

    # 1. Prose coherence check
    prose_item = prose_items[0]
    prose_max_tokens = EDGE_PROSE_TOKENS if profile == "edge" else 128
    try:
        prose_res = stream_chat_detailed(
            base_url,
            make_payload(model, prose_item.text(), salt=f"{salt}-prose-{prose_item.id}", max_tokens=prose_max_tokens, stream=True),
            timeout=timeout,
        )
    except PrCheckError as exc:
        return {"id": "coherence_code", "status": "fail", "details": f"prose prompt {prose_item.id} failed: {exc}"}

    coherent, prose_note = _is_coherent_prose(prose_res.text)
    if not coherent:
        return {"id": "coherence_code", "status": "fail", "details": f"prose {prose_item.id}: {prose_note}"}

    # 2. Code corpus checks
    if profile == "edge":
        preferred = ("code-py-async-backoff",)
        selected = [suite.corpus[pid] for pid in preferred if pid in suite.corpus]
        if not selected:
            selected = code_items[:1]
    elif profile == "quick":
        preferred = ("code-cpp-lru-cache", "code-py-async-backoff")
        selected = [suite.corpus[pid] for pid in preferred if pid in suite.corpus]
        if not selected:
            selected = code_items[:2]
    else:
        selected = code_items

    compile_pass = 0
    compile_total = 0
    skipped_langs: list[str] = []
    failed_prompts: list[str] = []

    if profile == "edge":
        code_max_tokens = EDGE_CODE_MAX_TOKENS
    else:
        code_max_tokens = max(2048, suite.workloads["code"].max_tokens if "code" in suite.workloads else 1024)
    for item in selected:
        try:
            code_res = stream_chat_detailed(
                base_url,
                make_payload(model, item.text(), salt=f"{salt}-code-{item.id}", max_tokens=code_max_tokens, stream=True),
                timeout=timeout,
            )
        except PrCheckError as exc:
            failed_prompts.append(f"{item.id} ({exc})")
            continue
        if not code_res.text.strip():
            failed_prompts.append(f"{item.id} (empty reply)")
            continue
        compiler = suite.compilers.get(item.lang) if item.lang else None
        if compiler is None:
            continue
        ok = compile_check(compiler, extract_code(code_res.text), timeout=compile_timeout)
        if ok is None:
            if item.lang and item.lang not in skipped_langs:
                skipped_langs.append(item.lang)
            continue
        compile_total += 1
        if ok:
            compile_pass += 1
        else:
            failed_prompts.append(f"{item.id} (compile failed)")

    parts = [f"prose OK ({prose_note})"]
    if compile_total > 0:
        parts.append(f"compile {compile_pass}/{compile_total}")
    if skipped_langs:
        parts.append(f"skipped missing compiler(s): {', '.join(skipped_langs)}")

    if failed_prompts:
        parts.append("failures: " + "; ".join(failed_prompts))
        return {
            "id": "coherence_code",
            "status": "fail",
            "details": "; ".join(parts),
            "compile_pass": compile_pass,
            "compile_total": compile_total,
            "skipped_compilers": skipped_langs,
        }

    return {
        "id": "coherence_code",
        "status": "pass",
        "details": "; ".join(parts),
        "compile_pass": compile_pass,
        "compile_total": compile_total,
        "skipped_compilers": skipped_langs,
    }


def _git_short_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_pr_check(
    base_url: str,
    *,
    profile: str = "quick",
    label: str | None = None,
    model: str | None = None,
    skip_quality: bool = False,
    repeats: int | None = None,
    timeout: float | None = None,
    compile_timeout: float = 120.0,
    suite_path: str | Path = DEFAULT_SUITE,
) -> dict:
    """Run the standardized PR quality + throughput harness and return a structured report dict."""
    if profile not in PROFILES:
        raise PrCheckError(f"unknown profile {profile!r}; expected one of {', '.join(PROFILES)}")
    resolved_repeats = (EDGE_DEFAULT_REPEATS if profile == "edge" else 3) if repeats is None else repeats
    resolved_timeout = (EDGE_DEFAULT_TIMEOUT if profile == "edge" else 300.0) if timeout is None else timeout
    if resolved_repeats < 1:
        raise PrCheckError(f"repeats must be >= 1, got {resolved_repeats}")

    salt = os.urandom(6).hex()
    quality_checks: list[dict] = []

    health_check, server_version, detected_model = check_health_and_models(base_url, timeout=resolved_timeout)
    if not skip_quality:
        quality_checks.append(health_check)

    resolved_model = model or detected_model
    if not resolved_model:
        raise PrCheckError(f"could not determine model from {base_url}/v1/models and no --model was given")

    # Warmup (ignored in timing)
    try:
        stream_chat_detailed(
            base_url,
            make_payload(resolved_model, "Hello.", salt=f"{salt}-warmup", max_tokens=WARMUP_TOKENS, stream=True),
            timeout=resolved_timeout,
        )
    except PrCheckError:
        # Let subsequent checks record explicit failures rather than aborting silently.
        pass

    # Throughput checks
    decode_tokens = EDGE_DECODE_TOKENS if profile == "edge" else DECODE_TOKENS
    throughput: list[dict] = [
        measure_c1_case(
            base_url, resolved_model, case_id=f"p512_d{decode_tokens}", target_prompt_tokens=512,
            max_tokens=decode_tokens, repeats=resolved_repeats, salt=salt, timeout=resolved_timeout,
        ),
        measure_c1_case(
            base_url, resolved_model, case_id=f"p2048_d{decode_tokens}", target_prompt_tokens=2048,
            max_tokens=decode_tokens, repeats=resolved_repeats, salt=salt, timeout=resolved_timeout,
        ),
    ]
    if profile == "full":
        throughput.append(
            measure_c1_case(
                base_url, resolved_model, case_id=f"p4096_d{decode_tokens}", target_prompt_tokens=4096,
                max_tokens=decode_tokens, repeats=resolved_repeats, salt=salt, timeout=resolved_timeout,
            )
        )
        throughput.append(
            measure_batch_case(
                base_url, resolved_model, case_id="c4_batch", concurrency=4,
                target_prompt_tokens=512, max_tokens=decode_tokens, repeats=resolved_repeats, salt=salt, timeout=resolved_timeout,
            )
        )

    # Quality checks
    if not skip_quality:
        quality_checks.append(check_streaming_parity(base_url, resolved_model, salt=salt, timeout=resolved_timeout))
        quality_checks.append(check_stop_sequences(base_url, resolved_model, salt=salt, timeout=resolved_timeout))
        try:
            suite = load_suite(suite_path)
            quality_checks.append(
                check_coherence_and_code(
                    base_url, resolved_model, suite, profile=profile, salt=salt,
                    timeout=resolved_timeout, compile_timeout=compile_timeout,
                )
            )
        except (SpecError, OSError) as exc:
            quality_checks.append({"id": "coherence_code", "status": "fail", "details": f"failed to load suite: {exc}"})

    throughput_ok = all(case.get("passed", False) for case in throughput)
    quality_ok = all(check.get("status") == "pass" for check in quality_checks)
    resolved_label = label or f"{platform.system()} {platform.machine()}"

    return {
        "schema": 1,
        "kind": "pr_check",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git_short_commit(),
        "url": base_url,
        "label": resolved_label,
        "profile": profile,
        "model": resolved_model,
        "server_version": server_version,
        "repeats": resolved_repeats,
        "skip_quality": skip_quality,
        "throughput": throughput,
        "quality": quality_checks,
        "passed": throughput_ok and quality_ok,
    }


def _pct_delta(base: float, curr: float) -> float | None:
    if base == 0 or not math.isfinite(base) or not math.isfinite(curr):
        return None
    return ((curr - base) / base) * 100.0


def compare_baseline(current: dict, baseline: dict, *, regression_pct: float = 5.0) -> dict:
    """Compare current PR check report against a baseline report and flag regressions.

    Raises :class:`PrCheckError` if the baseline is malformed or has throughput cases missing from
    ``current`` (e.g. comparing a ``quick`` run against a ``full`` baseline).
    """
    if not isinstance(baseline, dict) or baseline.get("kind") != "pr_check":
        raise PrCheckError("baseline JSON must be a pr_check report with kind='pr_check'")
    base_throughput = baseline.get("throughput")
    if not isinstance(base_throughput, list) or not base_throughput:
        raise PrCheckError("baseline JSON has no throughput cases to compare")

    curr_cases = {c["id"]: c for c in current.get("throughput", []) if isinstance(c, dict) and "id" in c}
    base_cases = {c["id"]: c for c in base_throughput if isinstance(c, dict) and "id" in c}
    missing = [cid for cid in base_cases if cid not in curr_cases]
    if missing:
        raise PrCheckError(
            f"current run (profile={current.get('profile')!r}) is missing baseline throughput case(s): "
            f"{', '.join(missing)}; run with a matching --profile"
        )

    rows: list[dict] = []
    regressions: list[str] = []

    for curr_case in current.get("throughput", []):
        cid = curr_case["id"]
        base_case = base_cases.get(cid)
        if base_case is None:
            continue

        if curr_case.get("concurrency", 1) == 1:
            metric_specs = [
                ("decode_tok_s", "p50", "higher", "tok/s"),
                ("prefill_tok_s", "p50", "higher", "tok/s"),
                ("ttft_ms", "p50", "lower", "ms"),
            ]
        else:
            metric_specs = [
                ("agg_tok_s", "p50", "higher", "tok/s"),
                ("turn_tok_s", "p50", "higher", "tok/s"),
                ("ttft_ms", "p50", "lower", "ms"),
            ]

        for metric_key, stat_key, direction, unit in metric_specs:
            b_val = (base_case.get(metric_key) or {}).get(stat_key)
            c_val = (curr_case.get(metric_key) or {}).get(stat_key)
            if b_val is None or c_val is None:
                continue
            delta = _pct_delta(float(b_val), float(c_val))
            status = "OK"
            if delta is not None:
                if direction == "higher":
                    if delta < -regression_pct:
                        status = "REGRESSED"
                        regressions.append(f"{cid}.{metric_key}.{stat_key}: {b_val:.2f} -> {c_val:.2f} {unit} ({delta:+.1f}%)")
                    elif delta > regression_pct:
                        status = "IMPROVED"
                else:
                    if delta > regression_pct:
                        status = "REGRESSED"
                        regressions.append(f"{cid}.{metric_key}.{stat_key}: {b_val:.2f} -> {c_val:.2f} {unit} ({delta:+.1f}%)")
                    elif delta < -regression_pct:
                        status = "IMPROVED"
            rows.append({
                "metric": f"{cid}.{metric_key}.{stat_key}",
                "unit": unit,
                "baseline": round(float(b_val), 3),
                "current": round(float(c_val), 3),
                "delta_pct": round(delta, 2) if delta is not None else None,
                "status": status,
            })

        # Concurrent error rate regression check
        b_err = float(base_case.get("error_rate", 0.0))
        c_err = float(curr_case.get("error_rate", 0.0))
        if c_err > b_err:
            regressions.append(f"{cid}.error_rate: {b_err * 100:.1f}% -> {c_err * 100:.1f}%")
            rows.append({
                "metric": f"{cid}.error_rate",
                "unit": "%",
                "baseline": round(b_err * 100.0, 2),
                "current": round(c_err * 100.0, 2),
                "delta_pct": None,
                "status": "REGRESSED",
            })

    # Quality regression check
    base_quality = {q["id"]: q for q in baseline.get("quality", [])}
    for curr_q in current.get("quality", []):
        qid = curr_q["id"]
        base_q = base_quality.get(qid)
        if base_q and base_q.get("status") == "pass" and curr_q.get("status") != "pass":
            regressions.append(f"quality.{qid}: pass -> {curr_q.get('status')}")
            rows.append({
                "metric": f"quality.{qid}",
                "unit": "",
                "baseline": "pass",
                "current": curr_q.get("status", "fail"),
                "delta_pct": None,
                "status": "REGRESSED",
            })

    if not rows:
        raise PrCheckError("baseline has no comparable throughput metrics")

    return {
        "regression_pct": regression_pct,
        "rows": rows,
        "regressions": regressions,
        "passed": len(regressions) == 0,
    }


def render_markdown(report: dict, comparison: dict | None = None) -> str:
    """Render a copy-paste Markdown PR evidence block."""
    lines: list[str] = []
    verdict = "PASS" if (report.get("passed", False) and (comparison is None or comparison.get("passed", False))) else "FAIL"
    lines.append(f"### WarpGrid PR Benchmark Evidence ({verdict})")
    lines.append("")
    meta = [
        f"**Label:** `{report.get('label', 'unlabeled')}`",
        f"**Profile:** `{report.get('profile')}`",
        f"**Model:** `{report.get('model')}`",
    ]
    if report.get("server_version"):
        meta.append(f"**Server:** `{report['server_version']}`")
    if report.get("commit"):
        meta.append(f"**Commit:** `{report['commit']}`")
    lines.append(" | ".join(meta))
    lines.append("")

    # Throughput table
    lines.append("#### Throughput (`temp=0`, thinking off, salted prompts)")
    lines.append("")
    lines.append("| Case | c | Decode p50 (tok/s) | Decode mean | Decode min | Prefill / Agg p50 (tok/s) | TTFT p50 (ms) | Errors |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in report.get("throughput", []):
        cid = case["id"]
        conc = case["concurrency"]
        dec = case["decode_tok_s"]
        ttft = case["ttft_ms"]
        err_pct = f"{case.get('error_rate', 0.0) * 100:.1f}%"
        if conc == 1:
            pref_or_agg = f"{case['prefill_tok_s']['p50']:.1f} (prefill)"
            lines.append(
                f"| `{cid}` | {conc} | {dec['p50']:.1f} | {dec['mean']:.1f} | {dec['min']:.1f} | "
                f"{pref_or_agg} | {ttft['p50']:.1f} | {err_pct} |"
            )
        else:
            agg = case["agg_tok_s"]["p50"]
            turn = case["turn_tok_s"]["p50"]
            lines.append(
                f"| `{cid}` | {conc} | {turn:.1f} (turn) | {case['turn_tok_s']['mean']:.1f} | "
                f"{case['turn_tok_s']['min']:.1f} | {agg:.1f} (agg) | {ttft['p50']:.1f} | {err_pct} |"
            )
    lines.append("")

    # Quality table
    lines.append("#### Quality Checks")
    lines.append("")
    if report.get("skip_quality"):
        lines.append("_Skipped (`--skip-quality`)._")
        lines.append("")
    else:
        lines.append("| Check | Status | Details |")
        lines.append("| --- | --- | --- |")
        for q in report.get("quality", []):
            badge = "PASS" if q.get("status") == "pass" else "FAIL"
            details = str(q.get("details", "")).replace("|", "\\|")
            lines.append(f"| `{q['id']}` | **{badge}** | {details} |")
        lines.append("")

    # Baseline A/B comparison table
    if comparison is not None:
        thresh = comparison["regression_pct"]
        comp_verdict = "PASS" if comparison["passed"] else "REGRESSED"
        lines.append(f"#### A/B Baseline Comparison ({comp_verdict}, threshold ±{thresh:g}%)")
        lines.append("")
        if comparison["rows"]:
            lines.append("| Metric | Baseline | Current | Delta | Status |")
            lines.append("| --- | ---: | ---: | ---: | --- |")
            for row in comparison["rows"]:
                delta_str = f"{row['delta_pct']:+.1f}%" if row["delta_pct"] is not None else "n/a"
                unit = f" {row['unit']}" if row["unit"] else ""
                lines.append(
                    f"| `{row['metric']}` | {row['baseline']}{unit} | {row['current']}{unit} | {delta_str} | **{row['status']}** |"
                )
        else:
            lines.append("_No overlapping metrics found between baseline and current run._")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python3 -m bench.pr_check``."""
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.pr_check",
        description="Standardized Quality + Throughput PR benchmark harness for WarpGrid.",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Base URL of a live OpenAI-compatible WarpGrid server")
    parser.add_argument("--model", default=None, help="Optional model ID override (default: auto-detect from /v1/models)")
    parser.add_argument("--profile", choices=PROFILES, default="quick", help="Benchmark profile (default: quick)")
    parser.add_argument("--label", default=None, help="Hardware / quantization label (e.g. 'RTX 4050 6GB / Q4_K_M')")
    parser.add_argument("--out", default=None, help="Optional path to write structured JSON report")
    parser.add_argument("--baseline", default=None, help="Optional baseline JSON report for A/B regression comparison")
    parser.add_argument("--regression-pct", type=float, default=5.0, help="Max allowed regression percentage (default: 5.0)")
    parser.add_argument("--skip-quality", action="store_true", help="Skip quality checks (ON by default)")
    parser.add_argument("--repeats", type=int, default=None, help="Number of repeats per throughput case (default: 1 for edge, 3 for quick/full)")
    parser.add_argument("--timeout", type=float, default=None, help="Per-request timeout in seconds (default: 600 for edge, 300 for quick/full)")
    parser.add_argument("--compile-timeout", type=float, default=120.0, help="Per-compile timeout in seconds (default: 120)")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE), help="Path to bench/suite.toml (default: bench/suite.toml)")
    args = parser.parse_args(argv)

    if args.regression_pct < 0:
        print("error: --regression-pct must be non-negative", file=sys.stderr)
        return 2
    if args.repeats is not None and args.repeats < 1:
        print("error: --repeats must be at least 1", file=sys.stderr)
        return 2

    try:
        baseline_data: dict | None = None
        if args.baseline:
            baseline_path = Path(args.baseline)
            baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))

        report = run_pr_check(
            args.url,
            profile=args.profile,
            label=args.label,
            model=args.model,
            skip_quality=args.skip_quality,
            repeats=args.repeats,
            timeout=args.timeout,
            compile_timeout=args.compile_timeout,
            suite_path=args.suite,
        )

        comparison = (
            compare_baseline(report, baseline_data, regression_pct=args.regression_pct)
            if baseline_data is not None
            else None
        )
        if comparison is not None:
            report["baseline_comparison"] = comparison

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print(render_markdown(report, comparison))
    except (PrCheckError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    ok = bool(report.get("passed", False))
    if comparison is not None:
        ok = ok and bool(comparison.get("passed", False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
