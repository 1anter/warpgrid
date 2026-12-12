"""A small OpenAI-compatible streaming server used to test the benchmark runner."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE_REPLY = "Here it is:\n```cpp\nint main() { return 0; }\n```\n"
BROKEN_CODE_REPLY = "```cpp\nint main( { return 0 }\n```\n"
PY_CODE_REPLY = "Here it is:\n```python\ndef main():\n    return 0\n```\n"
BROKEN_PY_REPLY = "```python\ndef main(:\n    return 0\n```\n"
RUST_CODE_REPLY = "Here it is:\n```rust\npub fn main() {}\n```\n"
GO_CODE_REPLY = "Here it is:\n```go\npackage main\nfunc main() {}\n```\n"
PROSE_REPLY = "Memory bandwidth bounds decode because every token reads all active weights once. " * 4


def _apply_stop(text: str, stop, *, leak_stop: bool = False) -> tuple[str, bool]:
    """Apply OpenAI string/list ``stop`` sequences to ``text``; return ``(output, hit_stop)``."""
    if not stop:
        return text, False
    stops = [stop] if isinstance(stop, str) else [s for s in stop if isinstance(s, str) and s]
    earliest: tuple[int, str] | None = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest[0]):
            earliest = (idx, s)
    if earliest is None:
        return text, False
    idx, matched = earliest
    if leak_stop:
        return text[: idx + len(matched)], True
    return text[:idx], True


class _Server(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True


class FakeServer:
    """Serves ``/health``, ``/v1/models``, and ``/v1/chat/completions`` (streaming & non-streaming) on a local port."""

    def __init__(self, token_delay: float = 0.001, first_token_delay: float = 0.005, broken_code: bool = False,
                 omit_done: bool = False, omit_usage: bool = False, error_event: bool = False, trickle_s: float = 0.0,
                 trickle_headers: bool = False, chunked: bool = False, version: str | None = "v0.8.0",
                 leak_stop: bool = False, wrong_finish_reason: bool = False, mismatch_non_stream: bool = False,
                 fail_health: bool = False, fail_models: bool = False, fail_every_n: int = 0,
                 ignore_stop: bool = False):
        self.token_delay = token_delay
        self.first_token_delay = first_token_delay
        self.broken_code = broken_code
        self.omit_done = omit_done
        self.omit_usage = omit_usage
        self.error_event = error_event
        self.trickle_s = trickle_s
        self.trickle_headers = trickle_headers
        self.chunked = chunked
        self.version = version
        self.leak_stop = leak_stop
        self.wrong_finish_reason = wrong_finish_reason
        self.mismatch_non_stream = mismatch_non_stream
        self.fail_health = fail_health
        self.fail_models = fail_models
        self.fail_every_n = fail_every_n
        self.ignore_stop = ignore_stop
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._req_counter = 0
        self._lock = threading.Lock()
        self._httpd = _Server(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        """Base URL of the server."""
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "FakeServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def reply_for(self, user_text: str) -> str:
        """Return the canned reply for a user prompt."""
        if "1, 2, 3, 4, 5" in user_text:
            return "1, 2, 3, 4, 5, 6, 7, 8, 9, 10"
        if "alpha, beta, gamma" in user_text:
            return "alpha, beta, gamma, delta, epsilon"
        if "Python" in user_text:
            return BROKEN_PY_REPLY if self.broken_code else PY_CODE_REPLY
        if "Rust" in user_text:
            return BROKEN_CODE_REPLY if self.broken_code else RUST_CODE_REPLY
        if "Go " in user_text or "Golang" in user_text:
            return BROKEN_CODE_REPLY if self.broken_code else GO_CODE_REPLY
        if "C++" in user_text or "code" in user_text.lower():
            return BROKEN_CODE_REPLY if self.broken_code else CODE_REPLY
        return PROSE_REPLY

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    if server.fail_health:
                        self.send_error(503)
                        return
                    health = {"status": "ok"}
                    if server.version is not None:
                        health["version"] = server.version
                    body = json.dumps(health).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/v1/models":
                    self.send_error(404)
                    return
                if server.fail_models:
                    self.send_error(500)
                    return
                body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                with server._lock:
                    server.requests.append(payload)
                    server._req_counter += 1
                    req_num = server._req_counter
                    server.in_flight += 1
                    server.max_in_flight = max(server.max_in_flight, server.in_flight)
                try:
                    if server.fail_every_n > 0 and (req_num % server.fail_every_n == 0):
                        self.send_error(500)
                        return
                    if payload.get("stream", False):
                        self._stream(payload)
                    else:
                        self._non_stream(payload)
                finally:
                    with server._lock:
                        server.in_flight -= 1

            def _prepare_reply(self, payload):
                user = next(m["content"] for m in payload["messages"] if m["role"] == "user")
                raw_text = server.reply_for(user)
                stop_arg = None if server.ignore_stop else payload.get("stop")
                text, hit_stop = _apply_stop(raw_text, stop_arg, leak_stop=server.leak_stop)
                words = text.split(" ") if text else []
                tokens = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
                max_tokens = payload.get("max_tokens", len(tokens))
                truncated = len(tokens) > max_tokens
                tokens = tokens[:max_tokens]
                prompt_tokens = sum(len(m["content"].split()) for m in payload["messages"])
                usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(tokens)}
                if server.wrong_finish_reason and payload.get("stop"):
                    finish_reason = "length"
                elif hit_stop:
                    finish_reason = "stop"
                elif truncated:
                    finish_reason = "length"
                else:
                    finish_reason = "stop"
                return tokens, usage, finish_reason

            def _non_stream(self, payload):
                tokens, usage, finish_reason = self._prepare_reply(payload)
                time.sleep(server.first_token_delay + server.token_delay * len(tokens))
                content = "".join(tokens)
                if server.mismatch_non_stream:
                    content = content + " MISMATCH"
                resp = {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "model": payload.get("model", "fake-model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": finish_reason}],
                    "usage": usage,
                }
                body = json.dumps(resp).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _stream(self, payload):
                tokens, usage, finish_reason = self._prepare_reply(payload)
                if server.trickle_headers:
                    self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                    stop = time.perf_counter() + server.trickle_s
                    while time.perf_counter() < stop:
                        try:
                            self.wfile.write(b"a")
                            self.wfile.flush()
                        except OSError:
                            return
                        time.sleep(0.05)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    if server.chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    time.sleep(server.first_token_delay)
                    if server.error_event:
                        self.wfile.write(b'data: {"error": "out of KV blocks"}\n\n')
                        self.wfile.flush()
                        return
                    if server.trickle_s and not server.trickle_headers:
                        stop = time.perf_counter() + server.trickle_s
                        self.wfile.write(b'data: {"choices": ')
                        while time.perf_counter() < stop:
                            try:
                                self.wfile.write(b" ")
                                self.wfile.flush()
                            except OSError:
                                return
                            time.sleep(0.05)
                        return
                    for token in tokens:
                        chunk = {"choices": [{"delta": {"content": token}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(server.token_delay)
                    if not server.omit_usage:
                        final = {"choices": [{"delta": {}, "finish_reason": finish_reason}], "usage": usage}
                        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                    if not server.omit_done:
                        self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return

        return Handler
