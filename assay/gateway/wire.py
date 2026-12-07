"""The OpenAI chat-completions wire format, as Assay speaks it (Phase 3,
docs/gateway.md, Adapters).

An endpoint such as Ollama or vLLM, the stub upstream and LiteLLM's proxy all
speak it, so every adapter sends the same request and reads the same answer:
streamed where the endpoint streams, to time the first token, and assembled
whole before anything checks it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from assay.core.exceptions import AssayError, UpstreamError
from assay.llmops.prompts.spec import GenerationParameters, RenderedPrompt
from assay.llmops.providers.base import estimate_tokens
from assay.schemas.llm import TokenUsage

# The header naming the calling hallmark to the endpoint, so its logs -- and
# the stub upstream's injected faults -- can tell one hallmark's calls apart.
HALLMARK_HEADER = "X-Assay-Hallmark"

# Reads a refusal off an error answer -- its HTTP status (None for an error
# sent mid-stream), its body as JSON (None when it is not JSON) and its
# headers -- and returns the error it means, or None for a plain failure.
Refusal = Callable[[int | None, Any, httpx.Headers], AssayError | None]


@dataclass(frozen=True)
class Answer:
    """One answer, read whole off the wire."""

    text: str
    # The endpoint's usage block, as it sent it, or None.
    usage: Any
    latency_ms: float
    ttft_ms: float | None
    headers: httpx.Headers


def chat_payload(
    model: str, rendered: RenderedPrompt, parameters: GenerationParameters, *, stream: bool
) -> dict[str, Any]:
    """The request body: the rendered prompt as messages, the version's
    generation parameters, and a stream with its usage when asked for."""
    messages = []
    if rendered.system is not None:
        messages.append({"role": "system", "content": rendered.system})
    messages.append({"role": "user", "content": rendered.prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        **parameters.model_dump(exclude_none=True),
    }
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    return payload


def post_chat(
    client: httpx.Client,
    name: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float,
    *,
    label: str | None = None,
    refusal: Refusal | None = None,
    unavailable: type[UpstreamError] = UpstreamError,
) -> Answer:
    """Send one request and read its whole answer.

    An endpoint asked for a stream that answers in one piece anyway is read
    as such, and no time to first token is recorded rather than one guessed.
    Failures are ``UpstreamError``, which never carries the URL: an
    ``httpx`` error's text can. ``label`` is what the messages call the
    server (by default, the endpoint by name); ``refusal`` reads an error
    answer that means something more than a failure, such as a gateway's
    budget refusal; and a server that cannot be reached at all raises
    ``unavailable``.
    """
    label = label or f"endpoint {name!r}"
    started = time.perf_counter()  # from the request, not the client's setup
    try:
        with client.stream(
            "POST", url, json=payload, headers=headers, timeout=timeout
        ) as response:
            if response.status_code >= 400:
                raise _refused(
                    refusal, response.status_code, response.read(), response.headers
                ) or UpstreamError(
                    f"{label} answered HTTP {response.status_code}",
                    endpoint=name,
                    status=response.status_code,
                )
            if response.headers.get("content-type", "").startswith("text/event-stream"):
                text, usage, ttft_ms = read_stream(
                    name, response, started, timeout, label=label, refusal=refusal
                )
            else:
                text, usage = read_answer(name, response.read(), label=label)
                ttft_ms = None
            response_headers = response.headers
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise unavailable(
            f"{label} could not be reached ({type(exc).__name__})", endpoint=name
        ) from None
    except httpx.TimeoutException:
        raise UpstreamError(
            f"{label} did not answer within {timeout:g}s", endpoint=name
        ) from None
    except httpx.HTTPError as exc:
        raise UpstreamError(
            f"{label} could not be reached ({type(exc).__name__})", endpoint=name
        ) from None
    latency_ms = (time.perf_counter() - started) * 1000.0
    return Answer(
        text=text,
        usage=usage,
        latency_ms=round(latency_ms, 3),
        ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
        headers=response_headers,
    )


def _refused(
    refusal: Refusal | None, status: int | None, raw: Any, headers: httpx.Headers
) -> AssayError | None:
    """What ``refusal`` makes of an error answer, if anything. ``raw`` is the
    body as bytes, or a stream event already read as JSON."""
    if refusal is None:
        return None
    body = raw
    if isinstance(raw, bytes):
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
    return refusal(status, body, headers)


def read_answer(name: str, raw: bytes, *, label: str | None = None) -> tuple[str, Any]:
    """The text and usage block of an answer that came in one piece."""
    try:
        body = json.loads(raw)
        text = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str):
        raise UpstreamError(
            f"{label or f'endpoint {name!r}'} did not answer in the chat-completions format",
            endpoint=name,
        )
    return text, body.get("usage")


def read_stream(
    name: str,
    response: httpx.Response,
    started: float,
    timeout: float,
    *,
    label: str | None = None,
    refusal: Refusal | None = None,
) -> tuple[str, Any, float | None]:
    """The text, usage block and time to first token of a streamed answer.

    The text is the first choice's content deltas, in order; the usage comes
    from the chunk that carries it, when the endpoint sends one. An answer is
    complete only once the endpoint says so -- a finish reason, or
    ``[DONE]`` -- so a stream cut short is a failure, never half an answer.
    The timeout bounds the whole answer, not only each read.
    """
    label = label or f"endpoint {name!r}"
    pieces: list[str] = []
    usage: Any = None
    ttft_ms: float | None = None
    finished = False
    for line in response.iter_lines():
        if time.perf_counter() - started > timeout:
            raise UpstreamError(
                f"{label} did not finish its answer within {timeout:g}s", endpoint=name
            )
        if not line.startswith("data:"):
            continue  # blank separators, comments, event names
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            chunk = None
        if not isinstance(chunk, dict):
            raise UpstreamError(
                f"{label} sent a stream event that is not a JSON object", endpoint=name
            )
        if chunk.get("error") is not None or chunk.get("object") == "error":
            raise _refused(refusal, None, chunk, response.headers) or UpstreamError(
                f"{label} failed mid-stream", endpoint=name
            )
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000.0
                pieces.append(content)
            if choice.get("finish_reason"):
                finished = True
    if not finished:
        raise UpstreamError(
            f"{label} ended its stream before the answer was complete", endpoint=name
        )
    return "".join(pieces), usage, ttft_ms


def usage_of(block: Any, rendered: RenderedPrompt, text: str) -> TokenUsage:
    """The usage the endpoint reported, or an estimate marked as one. A block
    that gives neither count reported nothing, and is not taken for a call
    that cost nothing."""
    if isinstance(block, dict) and ("prompt_tokens" in block or "completion_tokens" in block):
        try:
            prompt_tokens = int(block.get("prompt_tokens") or 0)
            completion_tokens = int(block.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            prompt_tokens = completion_tokens = -1
        if prompt_tokens >= 0 and completion_tokens >= 0:
            return TokenUsage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
    prompt = (rendered.system or "") + rendered.prompt
    input_tokens, output_tokens = estimate_tokens(prompt), estimate_tokens(text)
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        estimated=True,
    )
