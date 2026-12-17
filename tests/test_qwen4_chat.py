"""Smoke tests for Qwen4 using the real tokenizer and HTTP serving path.

Run from a clean, built tree in an isolated container, with the checkpoint mounted
at /models/qwen4-nvfp4. No external HTTP requests or non-standard dependencies.
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

PORT = 18221
URL = f"http://127.0.0.1:{PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(path, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    with HTTP.open(req, timeout=900) as res:
        return json.load(res)


def archive_query(secret, lines):
    records = ["Leia o arquivo e localize o código de retirada do projeto Jatobá."]
    for i in range(lines):
        if i == lines // 4:
            records.append(f"O código de retirada do projeto Jatobá é {secret}.")
        records.append(f"Registro {i:05d}. O lote de peças passou pela inspeção de rotina no setor {(i * 13) % 41}.")
    records.append("Qual é o código de retirada do projeto Jatobá? Responda somente com o código, sem explicação.")
    return "\n".join(records)


def valid_order(text):
    try:
        return json.loads(text) == {"cidade": "Recife", "quantidade": 7}
    except ValueError:
        return False


def cases(long_lines):
    yield ("aritmetica", "Calcule 37 vezes 19. Responda apenas com o número inteiro.",
           lambda text: text == str(37 * 19), 1)
    yield ("ordem", "Ordene 84, 13, 52, 6 em ordem crescente. Responda apenas com a lista de números separados por vírgulas.",
           lambda text: re.fullmatch(r"6,\s*13,\s*52,\s*84", text) is not None, 1)
    yield ("json", "O pedido de Recife contém sete caixas. Retorne somente um objeto JSON válido com as chaves cidade e quantidade. Use um número inteiro para quantidade. Sem Markdown.",
           valid_order, 1)
    yield ("contexto", "Marta saiu do trem em Natal. Joana ficou a bordo até a estação de Mossoró. Em qual cidade Marta desceu? Responda somente com o nome da cidade.",
           lambda text: text.rstrip(".") == "Natal", 1)
    yield ("prosa", "Em português, explique em duas frases por que o gelo flutua na água líquida.",
           lambda text: len(text) >= 50 and 'dens' in text.casefold() and 'água' in text.casefold(), 1)
    for title, key, lines, min_prompt in [
        ("busca_a", "IPÊ-7284", 410, 8192),
        ("busca_b", "SOL-3197", 410, 8192),
        ("busca_longa", "LUA-8641", long_lines, 65537),
    ]:
        yield (title, archive_query(key, lines), lambda text, wanted=key: text == wanted, min_prompt)


def post_sse(path, payload):
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = []
    usage = {}
    finish = None
    with HTTP.open(req, timeout=900) as res:
        for raw_line in res:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(piece)
                if choices[0].get("finish_reason"):
                    finish = choices[0]["finish_reason"]
    t1 = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    decode_s = max(0.0, t1 - first_tok_t) if first_tok_t is not None else 0.0
    return {
        "content": "".join(chunks).strip(),
        "finish": finish,
        "usage": usage,
        "elapsed_s": round(t1 - t0, 3),
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
    }


def check(long_lines, measure_decode=False):
    passed = total = 0
    for name, question, accept, min_prompt in cases(long_lines):
        t0 = time.perf_counter()
        answer = post("/v1/chat/completions", {
            "model": "qwen4-nvfp4", "messages": [{"role": "user", "content": question}],
            "temperature": 0, "max_tokens": 224, "stream": False,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        })
        elapsed_s = time.perf_counter() - t0
        choice = answer["choices"][0]
        text = (choice["message"].get("content") or "").strip()
        usage = answer["usage"]
        good = bool(text and "\ufffd" not in text and "<|" not in text
                    and choice["finish_reason"] == "stop"
                    and usage["prompt_tokens"] >= min_prompt and accept(text))
        print(json.dumps({"case": name, "passed": good, "prompt": usage["prompt_tokens"],
                          "generated": usage["completion_tokens"], "finish": choice["finish_reason"],
                          "elapsed_s": round(elapsed_s, 3),
                          "content": text}, ensure_ascii=False), flush=True)
        passed += good
        total += 1
    if measure_decode:
        for label, prompt in [
            ("sse_short_decode", "Explique em um parágrafo detalhado como funciona a arquitetura Mixture-of-Experts em modelos de linguagem."),
            ("sse_long_decode", archive_query("SOLAR-9042", long_lines) + "\nDepois de informar o código, explique em três frases por que a inspeção de rotina é importante."),
        ]:
            res = post_sse("/v1/chat/completions", {
                "model": "qwen4-nvfp4", "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": 64, "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            })
            ptoks = int(res["usage"].get("prompt_tokens", 0))
            gtoks = int(res["usage"].get("completion_tokens", 0))
            prefill_tps = round(ptoks / res["ttft_s"], 1) if ptoks > 0 and res["ttft_s"] > 0 else 0.0
            decode_tps = round(max(0, gtoks - 1) / res["decode_s"], 2) if gtoks > 1 and res["decode_s"] > 0 else 0.0
            print(json.dumps({"case": label, "prompt": ptoks, "generated": gtoks,
                              "ttft_s": res["ttft_s"], "prefill_tok_s": prefill_tps,
                              "decode_s": res["decode_s"], "decode_tok_s": decode_tps,
                              "finish": res["finish"]}, ensure_ascii=False), flush=True)
    print(f"chat checks: {passed}/{total}", flush=True)
    return 0 if passed == total else 1


def prefix_queries():
    # Calibrated with Qwen4's tokenizer and reasoning disabled. Changing the
    # archive number prevents any full block from matching the previous size.
    for size, lines, pad, a, b in [
        (262144, 10173, 23, "SOL-7826", "LUA-3591"),
        (524288, 20351, 22, "SOL-4318", "LUA-9672"),
    ]:
        records = [f"Arquivo {size}. Leia os registros e localize os códigos de retirada."]
        for i in range(lines):
            if i == lines // 4:
                records.append(f"O código de retirada do projeto A é {a}.")
            if i == 3 * lines // 4:
                records.append(f"O código de retirada do projeto B é {b}.")
            records.append(f"Registro {i:05d}. O lote de peças passou pela inspeção de rotina no setor {(i * 13) % 41}.")
        records.append("Fim do arquivo." + " x" * pad)
        for key, code in [("A", a), ("B", b)]:
            question = f"Qual é o código de retirada do projeto {key}? Responda somente com o código, sem explicação."
            yield size, key, code, "\n".join(records + [question])


def check_prefix():
    def ask(prompt):
        return post("/v1/chat/completions", {
            "model": "qwen4-nvfp4", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 16, "stream": False,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
        })

    # Touch the experts before timing. This prompt has a different prefix.
    print("Warming up with an independent archive", flush=True)
    ask(archive_query("SOL-8192", 410))
    passed = 0
    for size, key, code, prompt in prefix_queries():
        print(f"Starting {size} tokens, project {key}", flush=True)
        answer = ask(prompt)
        choice, usage = answer["choices"][0], answer["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        text = (choice["message"].get("content") or "").strip()
        # Questions diverge 21 tokens from the end, in the final 64-token block.
        good = (usage["prompt_tokens"] == size and cached == (0 if key == "A" else size - 64)
                and choice["finish_reason"] == "stop" and text == code)
        print(json.dumps({"project": key, "prompt": usage["prompt_tokens"], "cached": cached,
                          "content": text, "passed": good}, ensure_ascii=False), flush=True)
        passed += good
    print(f"prefix checks: {passed}/4", flush=True)
    return 0 if passed == 4 else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lines", type=int, default=3050)
    parser.add_argument("--measure-decode", action="store_true",
                        help="Run additional SSE probes to record TTFT, prefill tok/s and long-context decode tok/s")
    parser.add_argument("--prefix-long", action="store_true",
                        help="Check prompt length, exact cache hits and answers at 256K and 512K")
    args = parser.parse_args()
    command = ["./warpgrid", "--model", "/models/qwen4-nvfp4", "--max-slots", "1",
               "--max-chunk", "2048", "--max-seq-len", str(524288 + 16 if args.prefix_long else 393216), "--port", str(PORT)]
    with subprocess.Popen(command, env=os.environ) as server:
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("Server exited before accepting requests")
                try:
                    post("/health")
                    break
                except OSError:
                    time.sleep(0.3)
            else:
                raise RuntimeError("Server startup timeout")
            if args.prefix_long:
                return check_prefix()
            return check(args.lines, measure_decode=args.measure_decode)
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
