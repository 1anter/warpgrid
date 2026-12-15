#!/usr/bin/env python3
"""Lightweight quality + speed eval harness for Qwen4 on Jetson Orin Nano (1 slot, <=8K ctx).

Runs 6 deterministic (temperature=0.0) quality gates over the OpenAI-compatible API
and records speed + NVMe I/O metrics to JSON for before/after tuning comparisons.

Usage:
  # Against an already-running server:
  python3 scripts/jetson_qwen4_eval.py --base-url http://127.0.0.1:8888 --out eval.json

  # Auto-launch warpgrid, run eval, and stop cleanly:
  python3 scripts/jetson_qwen4_eval.py --launch ./warpgrid --model ~/models/Qwen4-35B-A3B-NVFP4 \
      --max-seq-len 8192 --out bench/diag/eval_baseline.json

  # Compare two saved eval runs:
  python3 scripts/jetson_qwen4_eval.py --compare baseline.json candidate.json
"""

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_nvme_sectors(dev: str = "nvme0n1") -> int:
    try:
        with open("/proc/diskstats", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and parts[2] == dev:
                    return int(parts[5])
    except OSError:
        pass
    return 0


def read_proc_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def wait_health(base_url: str, timeout_s: float = 180.0, proc: subprocess.Popen | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    url = base_url.rstrip("/") + "/health"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"warpgrid exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server did not become healthy at {url} within {timeout_s:.0f}s")


def stream_chat(base_url: str, payload: dict, timeout_s: float = 300.0) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    finish_reason = None
    usage: dict = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            if (delta.get("content") or delta.get("reasoning") or delta.get("tool_calls")) and ttft is None:
                ttft = time.perf_counter() - t0
            if delta.get("content"):
                content.append(delta["content"])
            if delta.get("reasoning"):
                reasoning.append(delta["reasoning"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                cur = tool_calls_by_idx.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]

    wall = time.perf_counter() - t0
    ttft_s = ttft if ttft is not None else wall
    prompt_toks = int(usage.get("prompt_tokens", 0))
    comp_toks = int(usage.get("completion_tokens", 0))
    dec_s = max(1e-6, wall - ttft_s)
    if finish_reason == "tool_calls" and (dec_s < 0.5 or dec_s < wall * 0.15) and comp_toks > 1:
        # Tool call arguments are buffered and emitted at the end of generation; use full wall time.
        decode_tok_s = comp_toks / max(1e-6, wall)
    else:
        decode_tok_s = (max(0, comp_toks - 1) / dec_s) if comp_toks > 1 else 0.0
    prefill_tok_s = (prompt_toks / max(1e-6, ttft_s)) if prompt_toks > 0 else 0.0
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "wall_s": round(wall, 3),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 3),
    }


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def run_eval(base_url: str, model_name: str, nvme_dev: str) -> dict:
    gates: list[dict] = []

    def run_gate(name: str, fn):
        sec0 = read_nvme_sectors(nvme_dev)
        t0 = time.perf_counter()
        try:
            ok, detail, stats = fn()
        except Exception as e:
            ok, detail, stats = False, f"EXCEPTION: {e}", {}
        wall = time.perf_counter() - t0
        sec1 = read_nvme_sectors(nvme_dev)
        nvme_gib = round(max(0, sec1 - sec0) * 512 / (1024 ** 3), 3)
        entry = {
            "name": name,
            "pass": bool(ok),
            "detail": detail,
            "wall_s": round(wall, 2),
            "nvme_gib": nvme_gib,
            **stats,
        }
        gates.append(entry)
        status = "PASS" if ok else "FAIL"
        dec = stats.get("decode_tok_s", 0.0)
        pre = stats.get("prefill_tok_s", 0.0)
        print(
            f"[{status}] {name:12s} | wall={wall:6.1f}s prefill={pre:5.1f} tok/s decode={dec:5.2f} tok/s "
            f"nvme={nvme_gib:5.2f} GiB | {detail}",
            flush=True,
        )

    # 1. Math & reasoning
    def gate_math():
        r = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 64,
            "messages": [{"role": "user", "content": "What is 17 * 19? Reply with the exact integer first, then one short sentence explaining why."}],
        })
        txt = r["content"] + " " + r["reasoning"]
        ok = "323" in txt
        return ok, f"out={r['content'][:90]!r}", {
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
        }

    # 2. Python code generation + execution
    def gate_code():
        r = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 160,
            "messages": [{"role": "user", "content": "Write a Python function `def is_prime(n: int) -> bool:` that returns True iff n is prime. Output only a python code block."}],
        })
        code = extract_python_code(r["content"])
        harness = (
            "import json, sys\n"
            "code = sys.stdin.read()\n"
            "ns = {}\n"
            "exec(compile(code, '<eval_is_prime>', 'exec'), ns)\n"
            "fn = ns.get('is_prime')\n"
            "if not callable(fn):\n"
            "    print(json.dumps({'ok': False, 'detail': 'is_prime not defined'}))\n"
            "    sys.exit(0)\n"
            "cases = [(0, False), (1, False), (2, True), (3, True), (4, False), (17, True), (18, False), (97, True), (100, False)]\n"
            "wrong = [(n, exp, fn(n)) for n, exp in cases if fn(n) != exp]\n"
            "ok = len(wrong) == 0\n"
            "detail = '9/9 unit cases passed' if ok else f'wrong={wrong}'\n"
            "print(json.dumps({'ok': ok, 'detail': detail}))\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                input=code,
                text=True,
                capture_output=True,
                timeout=5.0,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip().splitlines()
                msg = err[-1] if err else f"rc={proc.returncode}"
                ok, detail = False, f"exec failed: {msg} | code={code[:80]!r}"
            else:
                lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
                res = json.loads(lines[-1]) if lines else {"ok": False, "detail": "no output"}
                ok, detail = bool(res.get("ok")), str(res.get("detail", ""))
        except subprocess.TimeoutExpired:
            ok, detail = False, f"exec timed out (>5.0s) | code={code[:80]!r}"
        except Exception as e:
            ok, detail = False, f"exec failed: {e} | code={code[:80]!r}"
        return ok, detail, {
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
        }

    # 3. UTF-8 & PT-BR SSE streaming
    def gate_utf8():
        r = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 48,
            "messages": [{"role": "user", "content": "Reply with exactly: Olá! 👋 café 中文 🚀"}],
        })
        c = r["content"]
        ok = ("\ufffd" not in c) and all(tok in c for tok in ("Olá", "👋", "café", "中文", "🚀"))
        return ok, f"out={c!r}", {
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
        }

    # 4. Streaming tool call + multi-turn tool response
    def gate_tool():
        bash_tool = [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        }]
        r1 = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 96,
            "tools": bash_tool,
            "messages": [{"role": "user", "content": "List /tmp using bash."}],
        })
        if not r1["tool_calls"] or r1["finish_reason"] != "tool_calls":
            return False, f"turn1 no tool_call (finish={r1['finish_reason']}, content={r1['content'][:60]!r})", {
                "prompt_tokens": r1["prompt_tokens"], "completion_tokens": r1["completion_tokens"],
                "ttft_s": r1["ttft_s"], "prefill_tok_s": r1["prefill_tok_s"], "decode_tok_s": r1["decode_tok_s"],
            }
        tc0 = r1["tool_calls"][0]
        fn_name = tc0["function"]["name"]
        raw_args = tc0["function"]["arguments"]
        try:
            args = json.loads(raw_args)
        except Exception as e:
            return False, f"invalid JSON args: {e} ({raw_args!r})", {
                "prompt_tokens": r1["prompt_tokens"], "completion_tokens": r1["completion_tokens"],
                "ttft_s": r1["ttft_s"], "prefill_tok_s": r1["prefill_tok_s"], "decode_tok_s": r1["decode_tok_s"],
            }
        if fn_name != "bash" or "/tmp" not in str(args.get("command", "")):
            return False, f"unexpected tool call: {fn_name}({args})", {
                "prompt_tokens": r1["prompt_tokens"], "completion_tokens": r1["completion_tokens"],
                "ttft_s": r1["ttft_s"], "prefill_tok_s": r1["prefill_tok_s"], "decode_tok_s": r1["decode_tok_s"],
            }
        r2 = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96,
            "tools": bash_tool,
            "messages": [
                {"role": "user", "content": "List /tmp using bash."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": tc0["id"] or "call_1", "type": "function", "function": {"name": fn_name, "arguments": raw_args}}]},
                {"role": "tool", "tool_call_id": tc0["id"] or "call_1", "content": "alpha.txt\nbeta.txt"},
            ],
        })
        ok = ("alpha.txt" in r2["content"]) and ("beta.txt" in r2["content"])
        return ok, f"tool={args.get('command')!r} -> reply={r2['content'][:70]!r}", {
            "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
            "completion_tokens": r1["completion_tokens"] + r2["completion_tokens"],
            "ttft_s": round((r1["ttft_s"] + r2["ttft_s"]) / 2.0, 3),
            "prefill_tok_s": round((r1["prefill_tok_s"] + r2["prefill_tok_s"]) / 2.0, 2),
            "decode_tok_s": round((r1["decode_tok_s"] + r2["decode_tok_s"]) / 2.0, 3),
        }

    # 5. Short-context needle (~1.5K tokens, safe on 8K Jetson)
    def gate_needle():
        filler = [
            f"Log entry {i:03d}: subsystem worker_{i % 13} completed routine heartbeat check with status OK."
            for i in range(60)
        ]
        filler.insert(15, "CRITICAL KEY ALPHA: 7491-ZETA-82 (store this exact token).")
        filler.insert(45, "CRITICAL KEY BETA: 3820-ORION-55 (store this exact token).")
        prompt = "\n".join(filler) + "\n\nList the two CRITICAL KEY codes exactly as written."
        r = stream_chat(base_url, {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        })
        txt = r["content"] + " " + r["reasoning"]
        found = sum(1 for k in ("7491-ZETA-82", "3820-ORION-55") if k in txt)
        return found == 2, f"needles={found}/2 out={r['content'][:80]!r}", {
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
        }

    # 6. Greedy determinism (2 identical runs at temp=0)
    def gate_determinism():
        req = {
            "model": model_name, "reasoning_effort": "off", "temperature": 0.0, "max_tokens": 32,
            "messages": [{"role": "user", "content": "Name the 3 primary colors of light in one short sentence."}],
        }
        r1 = stream_chat(base_url, req)
        r2 = stream_chat(base_url, req)
        ok = bool(r1["content"].strip()) and (r1["content"] == r2["content"])
        return ok, ("bit-identical" if ok else f"DIFF: {r1['content']!r} vs {r2['content']!r}"), {
            "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
            "completion_tokens": r1["completion_tokens"] + r2["completion_tokens"],
            "ttft_s": round((r1["ttft_s"] + r2["ttft_s"]) / 2.0, 3),
            "prefill_tok_s": round((r1["prefill_tok_s"] + r2["prefill_tok_s"]) / 2.0, 2),
            "decode_tok_s": round((r1["decode_tok_s"] + r2["decode_tok_s"]) / 2.0, 3),
        }

    run_gate("math", gate_math)
    run_gate("code", gate_code)
    run_gate("utf8", gate_utf8)
    run_gate("tool", gate_tool)
    run_gate("needle_2k", gate_needle)
    run_gate("determinism", gate_determinism)

    passed = sum(1 for g in gates if g["pass"])
    dec_rates = [g["decode_tok_s"] for g in gates if g.get("decode_tok_s", 0) > 0]
    pre_rates = [g["prefill_tok_s"] for g in gates if g.get("prefill_tok_s", 0) > 0]
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "passed": passed,
        "total": len(gates),
        "all_pass": passed == len(gates),
        "mean_decode_tok_s": round(statistics.mean(dec_rates), 3) if dec_rates else 0.0,
        "median_decode_tok_s": round(statistics.median(dec_rates), 3) if dec_rates else 0.0,
        "mean_prefill_tok_s": round(statistics.mean(pre_rates), 2) if pre_rates else 0.0,
        "total_wall_s": round(sum(g["wall_s"] for g in gates), 2),
        "total_nvme_gib": round(sum(g["nvme_gib"] for g in gates), 3),
        "gates": gates,
    }


def compare_runs(path_a: str, path_b: str) -> int:
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))
    print(f"Baseline : {path_a} ({a.get('version', '?')}) -> {a['passed']}/{a['total']} PASS | mean decode={a['mean_decode_tok_s']:.2f} tok/s | NVMe={a['total_nvme_gib']:.2f} GiB")
    print(f"Candidate: {path_b} ({b.get('version', '?')}) -> {b['passed']}/{b['total']} PASS | mean decode={b['mean_decode_tok_s']:.2f} tok/s | NVMe={b['total_nvme_gib']:.2f} GiB")
    ratio = (b["mean_decode_tok_s"] / a["mean_decode_tok_s"]) if a["mean_decode_tok_s"] > 0 else 0.0
    print(f"Speedup  : {ratio:.2f}x decode | wall {a['total_wall_s']:.1f}s -> {b['total_wall_s']:.1f}s")
    print("-" * 86)
    ga = {g["name"]: g for g in a["gates"]}
    for gb in b["gates"]:
        g0 = ga.get(gb["name"], {})
        s0 = "PASS" if g0.get("pass") else "FAIL"
        s1 = "PASS" if gb["pass"] else "FAIL"
        print(
            f"{gb['name']:12s}: {s0}->{s1} | decode {g0.get('decode_tok_s', 0):5.2f} -> {gb.get('decode_tok_s', 0):5.2f} tok/s | "
            f"nvme {g0.get('nvme_gib', 0):5.2f} -> {gb.get('nvme_gib', 0):5.2f} GiB"
        )
    return 0 if b["all_pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Jetson Qwen4 quality + speed eval harness")
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--model-name", default="qwen4")
    ap.add_argument("--nvme-dev", default="nvme0n1")
    ap.add_argument("--launch", help="Path to warpgrid binary to auto-launch")
    ap.add_argument("--model", help="Path to model directory (required with --launch)")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--extra-args", default="", help="Extra CLI flags passed to warpgrid")
    ap.add_argument("--server-log", default="/tmp/jetson_eval_server.log")
    ap.add_argument("--out", help="Write JSON results to this path")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), help="Compare two eval JSON files")
    args = ap.parse_args()

    if args.compare:
        return compare_runs(args.compare[0], args.compare[1])

    proc = None
    log_fh = None
    base_url = args.base_url
    version = "external"

    try:
        if args.launch:
            if not args.model:
                ap.error("--model is required with --launch")
            try:
                version = subprocess.check_output([args.launch, "--version"], text=True, stderr=subprocess.STDOUT).strip().splitlines()[0]
            except Exception:
                version = Path(args.launch).name
            base_url = f"http://127.0.0.1:{args.port}"
            cmd = [
                args.launch,
                "--model", args.model,
                "--port", str(args.port),
                "--max-seq-len", str(args.max_seq_len),
                "--served-model-name", args.model_name,
            ]
            if args.extra_args.strip():
                cmd.extend(args.extra_args.split())
            log_fh = open(args.server_log, "w", encoding="utf-8")
            print(f"[eval] Launching: {' '.join(cmd)}", flush=True)
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
            wait_health(base_url, timeout_s=180.0, proc=proc)
            print(f"[eval] Server healthy at {base_url} ({version})", flush=True)

        result = run_eval(base_url, args.model_name, args.nvme_dev)
        result["version"] = version
        if proc is not None:
            result["peak_rss_mib"] = round(read_proc_rss_mib(proc.pid), 1)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if log_fh is not None:
            log_fh.close()

    print(
        f"\nSUMMARY: {result['passed']}/{result['total']} PASS | "
        f"mean_decode={result['mean_decode_tok_s']:.2f} tok/s (median={result['median_decode_tok_s']:.2f}) | "
        f"wall={result['total_wall_s']:.1f}s | nvme={result['total_nvme_gib']:.2f} GiB"
        + (f" | peak_rss={result.get('peak_rss_mib', 0):.0f} MiB" if "peak_rss_mib" in result else ""),
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"[eval] Saved results to {out_p}", flush=True)
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
