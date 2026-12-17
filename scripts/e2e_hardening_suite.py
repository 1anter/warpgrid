#!/usr/bin/env python3
"""WarpGrid E2E Pre-Release Inference Hardening Suite (pure Python stdlib).

Covers 6 suites against any live OpenAI-compatible WarpGrid server:
  S1_OpenAI:      OpenAI wire-format conformance, SSE framing, stop sequences, determinism
  S2_JSONSchema:  JSONSchemaBench adversarial subset (13 schemas + strict schema validation)
  S3_Vision:      Multimodal vision (solid colors, extreme aspect ratios, multi-image, multi-turn, errors)
  S4_Tools:       Tool-calling & DSML adversarial hardening (restraint, tool_choice, parallel, streaming UTF-8)
  S5_FuzzStress:  Protocol fuzzing, 4x abrupt mid-stream disconnects, 8-way concurrent mixed slots
  S6_PoissonLoad: Sustained Poisson-arrival streaming load with p50/p95 TTFT & TPOT reporting
"""

import argparse
import base64
import concurrent.futures
import json
import math
import random
import socket
import ssl
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib


def normalize_base_url(url):
    """Strip trailing slashes and optional /v1 suffix so /v1/* paths never double."""
    u = url.rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3].rstrip("/")
    return u


def make_png(w, h, r, g, b):
    """Build a minimal uncompressed RGB PNG in pure stdlib Python."""
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def png_url(w, h, r, g, b):
    """Return a base64 PNG data URL for a solid RGB rectangle."""
    return "data:image/png;base64," + base64.b64encode(make_png(w, h, r, g, b)).decode()


def png_shape_url(w, h, pixel_fn):
    """Return a base64 PNG data URL synthesized by pixel_fn(x, y) -> (r, g, b)."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(pixel_fn(x, y))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw)))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def percentile(sorted_vals, pct):
    """Compute nearest-rank percentile from a non-empty sorted sequence."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def validate_json_schema(val, schema, root=None):
    """Validate a parsed JSON value against the subset of JSON Schema used by S2."""
    if root is None:
        root = schema
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            return False
        target = root
        for part in ref[2:].split("/"):
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return validate_json_schema(val, target, root)
    if "const" in schema:
        c = schema["const"]
        if type(val) is not type(c) or val != c:
            return False
    if "enum" in schema:
        if not any(type(val) is type(e) and val == e for e in schema["enum"]):
            return False
    if "anyOf" in schema:
        if not any(validate_json_schema(val, sub, root) for sub in schema["anyOf"]):
            return False
    if "type" in schema:
        t = schema["type"]
        allowed = t if isinstance(t, list) else [t]
        type_ok = False
        for a in allowed:
            if a == "null" and val is None:
                type_ok = True
            elif a == "boolean" and isinstance(val, bool):
                type_ok = True
            elif a == "integer" and isinstance(val, int) and not isinstance(val, bool):
                type_ok = True
            elif a == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                type_ok = True
            elif a == "string" and isinstance(val, str):
                type_ok = True
            elif a == "array" and isinstance(val, list):
                type_ok = True
            elif a == "object" and isinstance(val, dict):
                type_ok = True
        if not type_ok:
            return False
    if isinstance(val, dict):
        props = schema.get("properties", {})
        for req_k in schema.get("required", []):
            if req_k not in val:
                return False
        if schema.get("additionalProperties") is False:
            for k in val:
                if k not in props:
                    return False
        for k, sub in props.items():
            if k in val and not validate_json_schema(val[k], sub, root):
                return False
    if isinstance(val, list) and "items" in schema:
        item_schema = schema["items"]
        if not all(validate_json_schema(elem, item_schema, root) for elem in val):
            return False
    return True


class HardeningRunner:
    """Executes all 6 E2E inference hardening suites against a live endpoint."""

    def __init__(self, base_url, model="", timeout=90, skip_vision=False, poisson_reqs=20, poisson_rate=1.5):
        self.base = normalize_base_url(base_url)
        self.model = model
        self.timeout = timeout
        self.skip_vision = skip_vision
        self.poisson_reqs = poisson_reqs
        self.poisson_rate = poisson_rate
        self.results = []

    def resolve_model(self):
        """Auto-detect served model id from /v1/models when not explicitly supplied."""
        if self.model:
            return self.model
        st, body, _ = self.call_raw(None, path="/v1/models", timeout=15)
        if st == 200:
            data = json.loads(body).get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                self.model = data[0]["id"]
                return self.model
        raise RuntimeError(f"Could not resolve model id from {self.base}/v1/models (st={st})")

    def call_raw(self, raw_bytes, path="/v1/chat/completions", timeout=None):
        """Send raw HTTP request and return (status, body_str, elapsed_ms)."""
        headers = {"Content-Type": "application/json"} if raw_bytes is not None else {}
        req = urllib.request.Request(f"{self.base}{path}", data=raw_bytes, headers=headers)
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return resp.status, body, (time.monotonic() - t0) * 1000.0
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", errors="replace"), (time.monotonic() - t0) * 1000.0
        except Exception as e:
            return -1, f"EXC:{type(e).__name__}:{e}", (time.monotonic() - t0) * 1000.0

    def call(self, payload, timeout=None):
        """Send JSON chat completion request and return (status, parsed_or_str, elapsed_ms)."""
        p = dict(payload)
        p.setdefault("model", self.model)
        st, body, ms = self.call_raw(json.dumps(p).encode(), timeout=timeout)
        if st == 200:
            try:
                return st, json.loads(body), ms
            except Exception as e:
                return -2, f"BAD_JSON:{e}:{body[:160]}", ms
        return st, body, ms

    def call_stream(self, payload, timeout=None):
        """Send streaming SSE chat completion request and reassemble deltas with strict UTF-8."""
        p = dict(payload, stream=True)
        p.setdefault("model", self.model)
        req = urllib.request.Request(
            f"{self.base}/v1/chat/completions",
            data=json.dumps(p).encode(),
            headers={"Content-Type": "application/json"},
        )
        effective_timeout = timeout or self.timeout
        t0 = time.monotonic()
        deadline = t0 + effective_timeout
        ttft = None
        content, reasoning, chunks, token_deltas = [], [], 0, 0
        completion_tokens = None
        finish, saw_done, malformed = None, False, False
        tcs = {}
        event_lines = []
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                for raw in resp:
                    if time.monotonic() > deadline:
                        return {
                            "ok": False,
                            "err": f"TIMEOUT:{effective_timeout}s",
                            "ms": (time.monotonic() - t0) * 1000.0,
                        }
                    try:
                        line = raw.decode("utf-8").rstrip("\r\n")
                    except UnicodeDecodeError:
                        malformed = True
                        continue
                    if line == "":
                        if not event_lines:
                            continue
                        data = "\n".join(event_lines)
                        event_lines = []
                        if data == "[DONE]":
                            saw_done = True
                            break
                        chunks += 1
                        try:
                            obj = json.loads(data)
                        except Exception:
                            malformed = True
                            continue
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                            completion_tokens = usage["completion_tokens"]
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        ch = choices[0]
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                        d = ch.get("delta", {})
                        has_delta = False
                        if d.get("content"):
                            content.append(d["content"])
                            has_delta = True
                        r_piece = d.get("reasoning") or d.get("reasoning_content")
                        if r_piece:
                            reasoning.append(r_piece)
                            has_delta = True
                        for tc in d.get("tool_calls") or []:
                            has_delta = True
                            idx = tc.get("index", 0)
                            cur = tcs.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                cur["id"] = tc["id"]
                            fn = tc.get("function", {})
                            if fn.get("name"):
                                cur["name"] += fn["name"]
                            if fn.get("arguments"):
                                cur["arguments"] += fn["arguments"]
                        if has_delta:
                            if ttft is None:
                                ttft = (time.monotonic() - t0) * 1000.0
                            token_deltas += 1
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        event_lines.append(line[5:].lstrip(" "))
                if event_lines:
                    malformed = True
        except Exception as e:
            return {
                "ok": False,
                "err": f"EXC:{type(e).__name__}:{e}",
                "ms": (time.monotonic() - t0) * 1000.0,
            }
        total_ms = (time.monotonic() - t0) * 1000.0
        gen_tokens = completion_tokens if completion_tokens is not None else token_deltas
        tpot_ms = (total_ms - (ttft or total_ms)) / max(1, gen_tokens - 1)
        valid_finish = isinstance(finish, str) and bool(finish)
        return {
            "ok": not malformed and saw_done and valid_finish,
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "tool_calls": [tcs[k] for k in sorted(tcs)],
            "finish": finish,
            "chunks": chunks,
            "token_deltas": token_deltas,
            "completion_tokens": completion_tokens,
            "saw_done": saw_done,
            "malformed": malformed,
            "ttft_ms": ttft or total_ms,
            "tpot_ms": tpot_ms,
            "ms": total_ms,
        }

    def record(self, suite, tid, passed, detail, ms=0.0):
        """Log and record a single test outcome."""
        self.results.append(
            {"suite": suite, "id": tid, "passed": bool(passed), "detail": detail, "ms": round(ms, 1)}
        )
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] [{suite}] {tid} ({ms:.0f}ms): {detail}", flush=True)

    def run_suite_1_conformance(self):
        """Suite 1: OpenAI wire-format conformance, SSE framing, determinism, stop sequences."""
        suite = "S1_OpenAI"
        st, body, ms = self.call_raw(None, path="/v1/models", timeout=15)
        try:
            j = json.loads(body)
            ok = st == 200 and j.get("object") == "list" and len(j.get("data", [])) >= 1
        except Exception:
            ok = False
        self.record(suite, "models_endpoint", ok, f"st={st} body={body[:120]}", ms)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Reply with just: OK"}],
        })
        ok = (
            st == 200
            and isinstance(out.get("id"), str)
            and out.get("object") == "chat.completion"
            and isinstance(out.get("created"), int)
            and isinstance(out.get("usage"), dict)
            and out["usage"].get("prompt_tokens", 0) > 0
            and out["usage"].get("completion_tokens", 0) > 0
            and out["choices"][0].get("finish_reason") == "stop"
        )
        self.record(suite, "non_stream_wire_fields", ok, f"st={st} keys={list(out.keys()) if isinstance(out, dict) else out}", ms)

        sr = self.call_stream({
            "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Reply with just: STREAM_OK"}],
        })
        ok = sr.get("ok") and sr.get("saw_done") and sr.get("finish") == "stop" and "stream_ok" in sr.get("content", "").lower()
        self.record(suite, "stream_sse_framing", ok, f"finish={sr.get('finish')} done={sr.get('saw_done')} chunks={sr.get('chunks')} content={sr.get('content')!r}", sr.get("ms", 0))

        p_det = {
            "temperature": 0.0, "seed": 123, "max_tokens": 128, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Name 3 primary colors separated by commas."}],
        }
        st1, o1, ms1 = self.call(p_det)
        st2, o2, ms2 = self.call(p_det)
        c1 = o1["choices"][0]["message"].get("content") if st1 == 200 else None
        c2 = o2["choices"][0]["message"].get("content") if st2 == 200 else None
        self.record(suite, "greedy_determinism", st1 == 200 and st2 == 200 and c1 == c2 and bool(c1), f"c1={c1!r} c2={c2!r}", ms1 + ms2)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 96, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "stop": ["6"],
        })
        c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
        self.record(suite, "stop_sequence_non_stream", st == 200 and "6" not in c and "5" in c, f"content={c!r}", ms)

        sr = self.call_stream({
            "temperature": 0.0, "max_tokens": 96, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "stop": ["6"],
        })
        c = sr.get("content", "")
        self.record(suite, "stop_sequence_stream", sr.get("ok") and "6" not in c and "5" in c, f"finish={sr.get('finish')} content={c!r}", sr.get("ms", 0))

    def run_suite_2_jsonschema(self):
        """Suite 2: JSONSchemaBench adversarial subset with full schema validation."""
        suite = "S2_JSONSchema"
        cases = [
            (
                "root_obj_no_json_mention",
                "What is the capital of France?",
                {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"], "additionalProperties": False},
                lambda p: p.get("capital", "").lower() == "paris",
            ),
            (
                "root_array_anti_json_prompt",
                "List the first 3 primes. Do NOT output JSON, write plain English only.",
                {"type": "array", "items": {"type": "integer"}},
                lambda p: len(p) >= 3,
            ),
            ("root_primitive_bool", "Is water wet?", {"type": "boolean"}, lambda p: isinstance(p, bool)),
            ("root_primitive_integer", "What is 6 times 7?", {"type": "integer"}, lambda p: p == 42),
            ("root_primitive_string", "One-word name of Earth's star.", {"type": "string"}, lambda p: len(p) > 0),
            (
                "enum_strict",
                "Classify the sentiment of 'I love this product!'",
                {"type": "object", "properties": {"sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]}}, "required": ["sentiment"], "additionalProperties": False},
                lambda p: p.get("sentiment") == "positive",
            ),
            (
                "const_field",
                "Acknowledge receipt.",
                {"type": "object", "properties": {"version": {"const": 2}, "ok": {"type": "boolean"}}, "required": ["version", "ok"], "additionalProperties": False},
                lambda p: p.get("version") == 2,
            ),
            (
                "nullable_union_and_nested",
                'Return city Tokyo in Asia, nickname null, and note "hi".',
                {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "region": {"type": "string", "enum": ["Asia", "Europe", "Americas"]},
                        "nickname": {"type": ["string", "null"]},
                        "meta": {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"], "additionalProperties": False},
                    },
                    "required": ["city", "region", "nickname", "meta"],
                    "additionalProperties": False,
                },
                lambda p: p.get("region") == "Asia" and p.get("nickname") is None,
            ),
            (
                "anyof_union_types",
                "Return status code 200.",
                {"type": "object", "properties": {"status": {"anyOf": [{"type": "integer"}, {"type": "string"}]}}, "required": ["status"], "additionalProperties": False},
                lambda p: str(p.get("status")) == "200",
            ),
            (
                "defs_and_ref",
                "Create a point at x=3, y=4.",
                {
                    "$defs": {"Coord": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"], "additionalProperties": False}},
                    "type": "object",
                    "properties": {"point": {"$ref": "#/$defs/Coord"}},
                    "required": ["point"],
                    "additionalProperties": False,
                },
                lambda p: p.get("point") == {"x": 3, "y": 4},
            ),
            (
                "deep_nesting_5_levels",
                "Set leaf value d to 99.",
                {
                    "type": "object", "required": ["a"], "additionalProperties": False,
                    "properties": {"a": {"type": "object", "required": ["b"], "additionalProperties": False,
                        "properties": {"b": {"type": "object", "required": ["c"], "additionalProperties": False,
                            "properties": {"c": {"type": "object", "required": ["d"], "additionalProperties": False,
                                "properties": {"d": {"type": "integer"}}}}}}}},
                },
                lambda p: p.get("a", {}).get("b", {}).get("c", {}).get("d") == 99,
            ),
            (
                "escaped_quotes_and_unicode",
                'Return quote: He said "café \\ 東京".',
                {"type": "object", "properties": {"quote": {"type": "string"}}, "required": ["quote"], "additionalProperties": False},
                lambda p: "café" in p["quote"].lower(),
            ),
            ("json_object_mode", "Give me key 'x' with value 1.", None, lambda p: isinstance(p, dict) and len(p) >= 1),
        ]
        for cid, prompt, schema, pred in cases:
            rf = (
                {"type": "json_object"}
                if schema is None
                else {"type": "json_schema", "json_schema": {"name": cid, "strict": True, "schema": schema}}
            )
            st, out, ms = self.call({
                "temperature": 0.0, "max_tokens": 384, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompt}],
                "response_format": rf,
            })
            c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
            fin = out["choices"][0].get("finish_reason") if st == 200 else "-"
            try:
                parsed = json.loads(c)
                schema_ok = True if schema is None else validate_json_schema(parsed, schema)
                ok = st == 200 and fin == "stop" and schema_ok and pred(parsed)
            except Exception:
                ok = False
            self.record(suite, cid, ok, f"st={st} fin={fin} content={c[:120]!r}", ms)

    def run_suite_3_vision(self):
        """Suite 3: Multimodal vision colors, extreme aspect ratios, multi-image, errors."""
        if self.skip_vision:
            return
        suite = "S3_Vision"
        for cname, (w, h, rgb, expect) in [
            ("solid_yellow_224", (224, 224, (255, 255, 0), "yellow")),
            ("solid_blue_224", (224, 224, (0, 0, 255), "blue")),
            ("solid_red_224", (224, 224, (255, 0, 0), "red")),
            ("solid_green_224", (224, 224, (0, 255, 0), "green")),
            ("solid_cyan_224", (224, 224, (0, 255, 255), "cyan")),
            ("solid_magenta_224", (224, 224, (255, 0, 255), "magenta")),
            ("tiny_1x1_yellow", (1, 1, (255, 255, 0), "yellow")),
            ("wide_1024x16_red", (1024, 16, (255, 0, 0), "red")),
            ("tall_16x1024_blue", (16, 1024, (0, 0, 255), "blue")),
        ]:
            st, out, ms = self.call({
                "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": png_url(w, h, *rgb)}},
                    {"type": "text", "text": "What single color is this solid image? Reply in one word."},
                ]}],
            })
            c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
            self.record(suite, cname, st == 200 and expect in c.lower(), f"st={st} content={c!r}", ms)

        red_circle = png_shape_url(
            96, 96, lambda x, y: (255, 0, 0) if (x - 48) ** 2 + (y - 48) ** 2 < 30 ** 2 else (255, 255, 255)
        )
        green_square = png_shape_url(
            96, 96, lambda x, y: (0, 200, 0) if 20 <= x <= 76 and 20 <= y <= 76 else (0, 0, 0)
        )
        for mname, img1, e1, img2, e2 in [
            ("multi_img_blue_yellow", png_url(128, 128, 0, 0, 255), "blue", png_url(128, 128, 255, 255, 0), "yellow"),
            ("multi_img_red_circle_green_square", red_circle, "red", green_square, "green"),
        ]:
            st, out, ms = self.call({
                "temperature": 0.0, "max_tokens": 384, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Image A:"},
                    {"type": "image_url", "image_url": {"url": img1}},
                    {"type": "text", "text": "Image B:"},
                    {"type": "image_url", "image_url": {"url": img2}},
                    {"type": "text", "text": "Describe the color and shape of Image A and Image B concisely."},
                ]}],
            })
            c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
            self.record(suite, mname, st == 200 and e1 in c.lower() and e2 in c.lower(), f"st={st} content={c!r}", ms)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": png_url(128, 128, 0, 255, 0)}},
                    {"type": "text", "text": "Remember this image."},
                ]},
                {"role": "assistant", "content": "I will remember it."},
                {"role": "user", "content": "What color was the image? One word."},
            ],
        })
        c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
        self.record(suite, "multiturn_vision_followup", st == 200 and "green" in c.lower(), f"st={st} content={c!r}", ms)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_url(128, 128, 255, 255, 0)}},
                {"type": "text", "text": "What color is this?"},
            ]}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "col", "strict": True,
                "schema": {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"], "additionalProperties": False},
            }},
        })
        c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
        try:
            parsed = json.loads(c)
            col_schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"], "additionalProperties": False}
            ok = st == 200 and validate_json_schema(parsed, col_schema) and "yellow" in parsed["color"].lower()
        except Exception:
            ok = False
        self.record(suite, "vision_plus_json_schema", ok, f"st={st} content={c!r}", ms)

        for ename, url in [
            ("err_corrupt_b64", "data:image/png;base64,!!!NOT_B64!!!"),
            ("err_truncated_png", "data:image/png;base64,iVBORw0KGgo="),
            ("err_https_url", "https://example.com/x.png"),
        ]:
            st, out, ms = self.call({
                "temperature": 0.0, "max_tokens": 16,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "describe"},
                ]}],
            }, timeout=20)
            self.record(suite, ename, st == 400, f"st={st} body={str(out)[:100]}", ms)

    def run_suite_4_tools(self):
        """Suite 4: Tool-calling restraint, tool_choice=none, parallel, streaming UTF-8, multi-turn."""
        suite = "S4_Tools"
        wx_tool = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }}]
        time_tool = [{"type": "function", "function": {
            "name": "get_time", "description": "Get current time in a timezone",
            "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
        }}]

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Generate an image of a cat riding a skateboard."}],
        })
        msg = out["choices"][0]["message"] if st == 200 else {}
        c = msg.get("content", "")
        self.record(suite, "no_tools_img_gen_restraint", st == 200 and not msg.get("tool_calls") and "DSML" not in c,
                    f"st={st} tcs={msg.get('tool_calls')} dsml={'DSML' in c} content={c[:100]!r}", ms)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Call get_weather for Paris."}],
            "tools": wx_tool, "tool_choice": "none",
        })
        msg = out["choices"][0]["message"] if st == 200 else {}
        c = msg.get("content", "")
        self.record(suite, "tool_choice_none_no_leak", st == 200 and not msg.get("tool_calls") and "DSML" not in c,
                    f"st={st} tcs={msg.get('tool_calls')} dsml={'DSML' in c} content={c[:100]!r}", ms)

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Check both the weather in Tokyo and the current time in Asia/Tokyo."}],
            "tools": wx_tool + time_tool,
        })
        tcs = out["choices"][0]["message"].get("tool_calls") or [] if st == 200 else []
        names = {t["function"]["name"] for t in tcs}
        self.record(suite, "parallel_two_tools", st == 200 and names == {"get_weather", "get_time"},
                    f"st={st} names={sorted(names)} count={len(tcs)}", ms)

        rich_tool = [{"type": "function", "function": {
            "name": "create_note", "description": "Create a note",
            "parameters": {"type": "object", "properties": {
                "title": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}, "priority": {"type": "integer"},
            }, "required": ["title", "tags", "priority"]},
        }}]
        sr = self.call_stream({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": 'Create a note titled "Café 🚀" with tags ["work", "urgent"] and priority 1.'}],
            "tools": rich_tool,
        })
        ok = False
        if sr.get("ok") and not sr.get("malformed") and len(sr.get("tool_calls", [])) == 1 and sr["tool_calls"][0]["name"] == "create_note":
            try:
                args = json.loads(sr["tool_calls"][0]["arguments"])
                ok = (
                    validate_json_schema(args, rich_tool[0]["function"]["parameters"])
                    and args.get("priority") == 1
                    and "café" in args.get("title", "").lower()
                    and "🚀" in args.get("title", "")
                )
            except Exception:
                ok = False
        self.record(suite, "stream_tool_utf8_nested", ok, f"fin={sr.get('finish')} malformed={sr.get('malformed')} tcs={sr.get('tool_calls')}", sr.get("ms", 0))

        st, out, ms = self.call({
            "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
            "tools": wx_tool,
            "messages": [
                {"role": "user", "content": "What is the weather in Lisbon?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Lisbon"}'}}
                ]},
                {"role": "tool", "tool_call_id": "call_0", "name": "get_weather", "content": '{"temp_c": 22, "condition": "sunny"}'},
            ],
        })
        msg = out["choices"][0]["message"] if st == 200 else {}
        c = msg.get("content", "")
        self.record(suite, "multiturn_tool_result_answer", st == 200 and not msg.get("tool_calls") and "22" in c and "sun" in c.lower(),
                    f"st={st} content={c[:120]!r}", ms)

    def run_suite_5_fuzz_and_stress(self):
        """Suite 5: Protocol fuzzing, 4x abrupt mid-stream disconnects, and 8-way concurrent mixed slots."""
        suite = "S5_FuzzStress"
        fuzz_cases = [
            ("deep_json_140", ("[" * 140 + "1" + "]" * 140).encode()),
            ("invalid_json", b'{"messages": [unterminated'),
            ("empty_body", b""),
            ("empty_messages", json.dumps({"model": self.model, "messages": [], "max_tokens": 16}).encode()),
            ("missing_messages", json.dumps({"model": self.model, "max_tokens": 16}).encode()),
            ("max_tokens_zero", json.dumps({"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}).encode()),
            ("max_tokens_neg", json.dumps({"model": self.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -5}).encode()),
            ("bad_rf_type", json.dumps({"model": self.model, "messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "xml"}}).encode()),
            ("bad_stop_type", json.dumps({"model": self.model, "messages": [{"role": "user", "content": "hi"}], "stop": 12345}).encode()),
        ]
        for fid, raw in fuzz_cases:
            st, body, ms = self.call_raw(raw, timeout=20)
            self.record(suite, fid, st == 400, f"st={st} body={body[:100]!r}", ms)

        parsed_url = urllib.parse.urlparse(self.base)
        host = parsed_url.hostname or "127.0.0.1"
        use_tls = parsed_url.scheme == "https"
        port = parsed_url.port or (443 if use_tls else 80)

        req_path = f"{parsed_url.path.rstrip('/')}/v1/chat/completions"

        def drop_one(_):
            raw_sock = socket.create_connection((host, port), timeout=15)
            if use_tls:
                tls_ctx = ssl.create_default_context()
                tls_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
                s = tls_ctx.wrap_socket(raw_sock, server_hostname=host)
            else:
                s = raw_sock
            try:
                body = json.dumps({
                    "model": self.model, "stream": True, "max_tokens": 512,
                    "messages": [{"role": "user", "content": "Write a long 400-word story about a lighthouse."}],
                }).encode()
                req_raw = (
                    f"POST {req_path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                ).encode() + body
                s.sendall(req_raw)
                buf = b""
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    chunk = s.recv(1024)
                    if not chunk:
                        break
                    buf += chunk
                    if b"\r\n\r\n" in buf and b"data: {" in buf.split(b"\r\n\r\n", 1)[1]:
                        return True
                return False
            finally:
                s.close()

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            saw_deltas = list(ex.map(drop_one, range(4)))
        time.sleep(0.5)
        st, out, _ = self.call({
            "temperature": 0.0, "max_tokens": 32, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Reply with just: RECOVERED"}],
        })
        c = out["choices"][0]["message"].get("content", "") if st == 200 else str(out)
        self.record(suite, "4x_abrupt_disconnect_recovery", all(saw_deltas) and st == 200 and "recovered" in c.lower(),
                    f"saw_deltas={saw_deltas} st={st} content={c!r}", (time.monotonic() - t0) * 1000.0)

        wx_tool = [{"type": "function", "function": {
            "name": "get_weather", "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }}]

        def worker(i):
            kind = i % 4
            if kind == 0 and not self.skip_vision:
                st_w, o_w, _ = self.call({
                    "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": png_url(96, 96, 255, 255, 0)}},
                        {"type": "text", "text": "One word color?"},
                    ]}],
                })
                cw = o_w["choices"][0]["message"].get("content", "") if st_w == 200 else str(o_w)
                return (f"vis_{i}", st_w == 200 and "yellow" in cw.lower(), cw[:40])
            if kind == 1:
                num_schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}
                st_w, o_w, _ = self.call({
                    "temperature": 0.0, "max_tokens": 128, "reasoning_effort": "low",
                    "messages": [{"role": "user", "content": f"Return number {i}."}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": "num", "strict": True, "schema": num_schema}},
                })
                cw = o_w["choices"][0]["message"].get("content", "") if st_w == 200 else str(o_w)
                try:
                    pw = json.loads(cw)
                    ok_w = st_w == 200 and validate_json_schema(pw, num_schema) and pw.get("n") == i
                except Exception:
                    ok_w = False
                return (f"json_{i}", ok_w, cw[:40])
            if kind == 2:
                st_w, o_w, _ = self.call({
                    "temperature": 0.0, "max_tokens": 256, "reasoning_effort": "low",
                    "messages": [{"role": "user", "content": "Check weather in Rome."}],
                    "tools": wx_tool,
                })
                tcs_w = o_w["choices"][0]["message"].get("tool_calls") or [] if st_w == 200 else []
                return (f"tool_{i}", st_w == 200 and len(tcs_w) >= 1 and tcs_w[0]["function"]["name"] == "get_weather", str(len(tcs_w)))
            st_w, o_w, _ = self.call({
                "temperature": 0.0, "max_tokens": 64, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": f"Reply with just: TOKEN_{i}"}],
            })
            cw = o_w["choices"][0]["message"].get("content", "") if st_w == 200 else str(o_w)
            return (f"text_{i}", st_w == 200 and f"token_{i}" in cw.lower(), cw[:40])

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(worker, range(8)))
        passed_n = sum(1 for r in res if r[1])
        self.record(suite, "8way_concurrent_mixed_slots", passed_n == 8, f"{passed_n}/8 passed: {res}", (time.monotonic() - t0) * 1000.0)

    def run_suite_6_poisson_load(self):
        """Suite 6: Sustained Poisson-arrival streaming load dispatched against absolute deadlines."""
        suite = "S6_PoissonLoad"
        rng = random.Random(42)
        prompts = [
            "Name 2 European capitals concisely.",
            "What is 17 * 23? Answer briefly.",
            "Give one sentence explaining TCP.",
            "List 3 fruits separated by commas.",
        ]
        offsets = []
        t_acc = 0.0
        for _ in range(self.poisson_reqs):
            t_acc += rng.expovariate(self.poisson_rate)
            offsets.append(t_acc)

        def send_one(idx):
            return self.call_stream({
                "temperature": 0.0, "max_tokens": 96, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompts[idx % len(prompts)]}],
            })

        t0 = time.monotonic()
        futs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(32, self.poisson_reqs)) as ex:
            for i, off in enumerate(offsets):
                wait_s = (t0 + off) - time.monotonic()
                if wait_s > 0:
                    time.sleep(wait_s)
                futs.append(ex.submit(send_one, i))
            res = [f.result() for f in futs]
        wall_ms = (time.monotonic() - t0) * 1000.0
        ok_res = [r for r in res if r.get("ok") and r.get("token_deltas", 0) > 0 and (r.get("content") or r.get("reasoning"))]
        ttfts = sorted(r["ttft_ms"] for r in ok_res)
        tpots = sorted(r["tpot_ms"] for r in ok_res)
        detail = (
            f"{len(ok_res)}/{self.poisson_reqs} OK | "
            f"TTFT p50={percentile(ttfts, 0.5):.0f}ms p95={percentile(ttfts, 0.95):.0f}ms | "
            f"TPOT p50={percentile(tpots, 0.5):.1f}ms p95={percentile(tpots, 0.95):.1f}ms"
        )
        self.record(suite, "poisson_streaming_load", len(ok_res) == self.poisson_reqs, detail, wall_ms)


def main():
    """CLI entrypoint for WarpGrid E2E pre-release hardening suite."""
    ap = argparse.ArgumentParser(description="WarpGrid E2E Pre-Release Hardening Suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="")
    ap.add_argument("--timeout", type=int, default=90)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--poisson-reqs", type=int, default=20)
    ap.add_argument("--poisson-rate", type=float, default=1.5)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    runner = HardeningRunner(
        args.base_url,
        model=args.model,
        timeout=args.timeout,
        skip_vision=args.skip_vision,
        poisson_reqs=args.poisson_reqs,
        poisson_rate=args.poisson_rate,
    )
    runner.resolve_model()
    runner.run_suite_1_conformance()
    runner.run_suite_2_jsonschema()
    runner.run_suite_3_vision()
    runner.run_suite_4_tools()
    runner.run_suite_5_fuzz_and_stress()
    runner.run_suite_6_poisson_load()

    total = len(runner.results)
    passed = sum(1 for x in runner.results if x["passed"])
    failed = [x for x in runner.results if not x["passed"]]
    print(f"\n=== E2E HARDENING SUMMARY: {passed}/{total} PASSED ({len(failed)} FAILED) ===", flush=True)
    for f in failed:
        print(f"  FAIL [{f['suite']}] {f['id']}: {f['detail']}", flush=True)
    if args.json_out:
        with open(args.json_out, "w") as fp:
            json.dump({"model": runner.model, "passed": passed, "total": total, "results": runner.results}, fp, indent=2)
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
