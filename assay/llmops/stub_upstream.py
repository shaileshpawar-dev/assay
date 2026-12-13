"""A stub OpenAI-compatible upstream, for tests and local runs.

It is not a language model. It answers ``POST /v1/chat/completions`` with a
deterministic reply built from the request, so prompt routes can be invoked end
to end with nothing downloaded (docs/hallmarks.md, Invoke). The model name in
the request picks the behaviour:

- any name not listed below: a JSON object shaped for the example prompt
  (``support/summary``): ``{"summary": <the start of the last user message>,
  "priority": "p3"}``;
- ``stub-text``: the last user message echoed back as plain text;
- ``stub-judge``: a judge's grade, 3 for a message that holds the example
  prompt's JSON shape and 0 for one that does not -- enough to run the online
  evaluator end to end, and no evidence about any judge;
- ``stub-error``: HTTP 500, as an upstream failure.

A request with ``"stream": true`` is answered the way OpenAI-compatible
servers stream: server-sent events carrying the answer in a few chunks, a
usage chunk when ``stream_options.include_usage`` is set, then
``data: [DONE]``.

**Faults** (docs/gateway.md, Failure) break the calls they match, on purpose,
so a canary can be seen to breach: errors at a set rate, a delay before the
answer, inflated token counts (and so cost), or an answer that misses the
output schema. A fault matches calls by the hallmark that sent them (the
``X-Assay-Hallmark`` header invoke sends) or by text in their messages, and
one with neither matches every call. Set them in-process with
``stub.inject(...)``, or over HTTP::

    PUT    /stub/faults   [{"hallmark": "hm_...", "error_rate": 0.5}]
    GET    /stub/faults
    DELETE /stub/faults

Run it locally with::

    python -m assay.llmops.stub_upstream --port 18089
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

SUMMARY_CHARS = 200
# The calls a server remembers, newest last, for tests to read.
REMEMBERED_CALLS = 1000
# The header invoke names the calling hallmark in (assay.release.invoke).
HALLMARK_HEADER = "X-Assay-Hallmark"
FAULTS_PATH = "/stub/faults"
COMPLETIONS_PATHS = ("/v1/chat/completions", "/chat/completions")
# A streamed answer comes in this many content chunks.
STREAM_PIECES = 3
MALFORMED_ANSWER = "this answer is not the JSON the prompt asked for"


def reply(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """The status and body the stub answers ``payload`` with, before faults."""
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
    elif model == "stub-judge":
        grade = 3 if '"priority"' in last else 0
        content = json.dumps({"score": grade, "rationale": "stub: looked for the JSON shape"})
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


def events(body: dict[str, Any], *, include_usage: bool) -> list[bytes]:
    """A chat completion as the server-sent events of a streamed answer: a
    role chunk, the content in a few chunks, a finish chunk, the usage when
    asked for, then ``[DONE]``."""
    content = str(body["choices"][0]["message"]["content"])
    head = {
        "id": body.get("id", "chatcmpl-stub"),
        "object": "chat.completion.chunk",
        "created": 0,
        "model": body.get("model"),
    }

    def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
        return {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    out = [chunk({"role": "assistant", "content": ""})]
    size = max(1, math.ceil(len(content) / STREAM_PIECES))
    out += [chunk({"content": content[i : i + size]}) for i in range(0, len(content), size)]
    out.append(chunk({}, "stop"))
    if include_usage:
        out.append({**head, "choices": [], "usage": body.get("usage")})
    return [f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode() for c in out] + [
        b"data: [DONE]\n\n"
    ]


# --------------------------------------------------------------------------- #
# Faults
# --------------------------------------------------------------------------- #
@dataclass
class Fault:
    """A fault injected into the calls it matches (see the module docstring).

    Errors are deterministic rather than random: the n-th matching call fails
    when it carries the running count of failures past a whole number, so a
    rate of 0.5 fails every second call and 0.2 every fifth.
    """

    hallmark: str | None = None
    contains: str | None = None
    error_rate: float = 0.0
    status: int = 500
    delay_ms: float = 0.0
    chunk_delay_ms: float = 0.0
    usage_scale: float = 1.0
    malformed: bool = False
    matched: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.error_rate <= 1.0:
            raise ValueError("error_rate is a share of calls, from 0 to 1")
        if not 400 <= self.status <= 599:
            raise ValueError("status is an HTTP error status, from 400 to 599")
        if not 0.0 <= self.delay_ms <= 60_000 or not 0.0 <= self.chunk_delay_ms <= 10_000:
            raise ValueError("delay_ms is at most 60000 and chunk_delay_ms at most 10000")
        if not 0.0 <= self.usage_scale <= 1_000_000:
            raise ValueError("usage_scale is a non-negative multiplier")

    @classmethod
    def from_dict(cls, data: Any) -> Fault:
        if not isinstance(data, dict):
            raise ValueError("a fault is a JSON object")
        known = {f.name for f in fields(cls)} - {"matched"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown fault fields: {', '.join(unknown)}")
        return cls(**data)

    def matches(self, payload: dict[str, Any], hallmark: str | None) -> bool:
        if self.hallmark is not None and hallmark != self.hallmark:
            return False
        if self.contains is not None:
            messages = payload.get("messages") or []
            texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict)]
            if not any(self.contains in text for text in texts):
                return False
        return True

    def fails(self) -> bool:
        """Whether the latest matched call is answered with an error."""
        n = self.matched
        return math.floor(n * self.error_rate + 1e-9) > math.floor(
            (n - 1) * self.error_rate + 1e-9
        )

    def apply(
        self, status: int, body: dict[str, Any], failing: bool
    ) -> tuple[int, dict[str, Any]]:
        """The answer, with this fault applied."""
        if failing:
            return self.status, {
                "error": {"message": f"the stub injected an HTTP {self.status}"}
            }
        if status != 200:
            return status, body
        body = copy.deepcopy(body)
        if self.malformed:
            body["choices"][0]["message"]["content"] = MALFORMED_ANSWER
            body["usage"]["completion_tokens"] = len(MALFORMED_ANSWER.split())
        if self.usage_scale != 1.0:
            usage = body["usage"]
            for key in ("prompt_tokens", "completion_tokens"):
                usage[key] = round(usage[key] * self.usage_scale)
        body["usage"]["total_tokens"] = (
            body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
        )
        return status, body

    def view(self) -> dict[str, Any]:
        return asdict(self)


class StubServer(ThreadingHTTPServer):
    """The HTTP server, with the calls it received and the faults it injects."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, _Handler)
        self.calls: deque[tuple[str, dict[str, Any]]] = deque(maxlen=REMEMBERED_CALLS)
        self.faults: list[Fault] = []
        self.lock = threading.Lock()

    def match(
        self, payload: dict[str, Any], hallmark: str | None
    ) -> tuple[Fault | None, bool]:
        """The first fault that matches the call, and whether the call fails."""
        with self.lock:
            for fault in self.faults:
                if fault.matches(payload, hallmark):
                    fault.matched += 1
                    return fault, fault.fails()
        return None, False

    def set_faults(self, faults: list[Fault]) -> None:
        with self.lock:
            self.faults = list(faults)

    def fault_views(self) -> list[dict[str, Any]]:
        with self.lock:
            return [fault.view() for fault in self.faults]


class _Handler(BaseHTTPRequestHandler):
    server_version = "assay-stub-upstream"
    server: StubServer

    def _path(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/")

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_POST(self) -> None:
        try:
            payload = self._body()
        except json.JSONDecodeError:
            self._send(400, {"error": {"message": "the body is not JSON"}})
            return
        self.server.calls.append((self.path, payload))
        if self._path() not in COMPLETIONS_PATHS:
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        if not isinstance(payload, dict):
            self._send(400, {"error": {"message": "the body is not a JSON object"}})
            return
        status, body = reply(payload)
        fault, failing = self.server.match(payload, self.headers.get(HALLMARK_HEADER))
        gap_ms = 0.0
        if fault is not None:
            status, body = fault.apply(status, body, failing)
            gap_ms = fault.chunk_delay_ms
            if fault.delay_ms:
                time.sleep(fault.delay_ms / 1000.0)
        if status == 200 and payload.get("stream") is True:
            options = payload.get("stream_options")
            include = isinstance(options, dict) and options.get("include_usage") is True
            self._stream(events(body, include_usage=include), gap_ms)
        else:
            self._send(status, body)

    def do_GET(self) -> None:
        if self._path() == FAULTS_PATH:
            self._send(200, {"faults": self.server.fault_views()})
        else:
            self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_PUT(self) -> None:
        if self._path() != FAULTS_PATH:
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        try:
            body = self._body()
            items = body.get("faults") if isinstance(body, dict) else body
            if not isinstance(items, list):
                raise ValueError("send a list of faults")
            faults = [Fault.from_dict(item) for item in items]
        except (ValueError, TypeError) as exc:  # JSONDecodeError is a ValueError
            self._send(400, {"error": {"message": str(exc)}})
            return
        self.server.set_faults(faults)
        self._send(200, {"faults": self.server.fault_views()})

    def do_DELETE(self) -> None:
        if self._path() != FAULTS_PATH:
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        self.server.set_faults([])
        self._send(200, {"faults": []})

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, chunks: list[bytes], gap_ms: float) -> None:
        # No Content-Length: the answer ends when the connection closes.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for i, data in enumerate(chunks):
            if i and gap_ms:
                time.sleep(gap_ms / 1000.0)
            self.wfile.write(data)
            self.wfile.flush()
        self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet: tests and local runs read the calls, not the console


class StubUpstream:
    """The stub, served on a background thread: ``with StubUpstream(port) as stub``."""

    def __init__(self, port: int = 18089, host: str = "127.0.0.1") -> None:
        self.server = StubServer((host, port))
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def calls(self) -> list[tuple[str, dict[str, Any]]]:
        return list(self.server.calls)

    @property
    def faults(self) -> list[dict[str, Any]]:
        return self.server.fault_views()

    def inject(self, **fault: Any) -> Fault:
        """Add a fault (see :class:`Fault`); it applies to the next call it matches."""
        added = Fault.from_dict(fault)
        with self.server.lock:
            self.server.faults.append(added)
        return added

    def clear_faults(self) -> None:
        self.server.set_faults([])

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
    server = StubServer((args.host, args.port))
    print(f"stub upstream on http://{args.host}:{args.port}/v1 (not a language model)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
