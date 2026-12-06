"""A stub OpenAI-compatible upstream, for tests and local runs.

It is not a language model. It answers ``POST /v1/chat/completions`` with a
deterministic reply built from the request, so prompt routes can be invoked end
to end with nothing downloaded (docs/hallmarks.md, Invoke). The model name in
the request picks the behaviour:

- any name not listed below: a JSON object shaped for the example prompt
  (``support/summary``): ``{"summary": <the start of the last user message>,
  "priority": "p3"}``;
- ``stub-text``: the last user message echoed back as plain text;
- ``stub-error``: HTTP 500, as an upstream failure.

Run it locally with::

    python -m assay.llmops.stub_upstream --port 18089
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SUMMARY_CHARS = 200
# The calls a server remembers, newest last, for tests to read.
REMEMBERED_CALLS = 1000


def reply(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """The status and body the stub answers ``payload`` with."""
    model = str(payload.get("model") or "stub-model")
    messages = payload.get("messages") or []
    if not isinstance(messages, list) or not messages:
        return 400, {"error": {"message": "messages must be a non-empty list"}}
    if model == "stub-error":
        return 500, {"error": {"message": "the stub was asked to fail"}}
    users = [m.get("content", "") for m in messages if isinstance(m, dict)]
    last = str(users[-1]) if users else ""
    if model == "stub-text":
        content = last
    else:
        content = json.dumps(
            {"summary": " ".join(last.split())[:SUMMARY_CHARS], "priority": "p3"},
            ensure_ascii=False,
        )
    prompt_tokens = sum(len(str(u).split()) for u in users)
    completion_tokens = len(content.split())
    return 200, {
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "assay-stub-upstream"

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "the body is not JSON"}})
            return
        self.server.calls.append((self.path, payload))  # type: ignore[attr-defined]
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        self._send(*reply(payload))

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet: tests and local runs read the calls, not the console


class StubUpstream:
    """The stub, served on a background thread: ``with StubUpstream(port) as stub``."""

    def __init__(self, port: int = 18089, host: str = "127.0.0.1") -> None:
        self.server = ThreadingHTTPServer((host, port), _Handler)
        self.server.calls = deque(maxlen=REMEMBERED_CALLS)  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def calls(self) -> list[tuple[str, dict[str, Any]]]:
        return list(self.server.calls)  # type: ignore[attr-defined]

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode()
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> StubUpstream:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18089)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.calls = deque(maxlen=REMEMBERED_CALLS)  # type: ignore[attr-defined]
    print(f"stub upstream on http://{args.host}:{args.port}/v1 (not a language model)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
