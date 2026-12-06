"""The stub upstream: streaming like an OpenAI-compatible server, and the
faults it injects to break a canary on purpose (docs/gateway.md, Failure).

The stub is not a language model; these tests pin what it promises the tests
and the smoke runs that lean on it.
"""

from __future__ import annotations

import json
import time

import httpx
import pytest

from assay.llmops.stub_upstream import (
    HALLMARK_HEADER,
    MALFORMED_ANSWER,
    Fault,
    StubUpstream,
    events,
    reply,
)
from assay.release.invoke import HALLMARK_HEADER as INVOKE_HEADER

HM = "hm_" + "a" * 32
PAYLOAD = {
    "model": "stub-model",
    "messages": [{"role": "user", "content": "the VAT rate is wrong"}],
}


@pytest.fixture
def stub():
    with StubUpstream(port=0) as server:
        yield server


def _post(stub, payload=None, hallmark=None, **extra):
    headers = {HALLMARK_HEADER: hallmark} if hallmark else {}
    return httpx.post(
        stub.base_url + "/chat/completions",
        json={**(payload or PAYLOAD), **extra},
        headers=headers,
        timeout=10,
    )


def _streamed(response: httpx.Response) -> tuple[str, list[dict]]:
    """The content a streamed answer carries, and its chunks."""
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    text = "".join(
        c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]
    )
    return text, chunks


def test_invoke_and_the_stub_name_the_hallmark_in_the_same_header():
    assert INVOKE_HEADER == HALLMARK_HEADER


def test_a_streamed_answer_carries_the_same_content_and_its_usage(stub):
    plain = _post(stub).json()
    response = _post(stub, stream=True, stream_options={"include_usage": True})

    assert response.headers["content-type"] == "text/event-stream"
    text, chunks = _streamed(response)
    assert text == plain["choices"][0]["message"]["content"]
    assert (
        len([c for c in chunks if c["choices"] and c["choices"][0]["delta"].get("content")])
        > 1
    )
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    # The usage comes last, in a chunk with no choices, as OpenAI sends it.
    assert (chunks[-1]["choices"], chunks[-1]["usage"]) == ([], plain["usage"])


def test_a_stream_carries_usage_only_when_asked():
    _, body = reply(PAYLOAD)
    assert all(b"usage" not in event for event in events(body, include_usage=False))
    assert b'"usage"' in events(body, include_usage=True)[-2]


def test_errors_are_injected_at_their_rate_into_the_calls_they_match(stub):
    stub.inject(hallmark=HM, error_rate=0.5, status=503)

    mine = [_post(stub, hallmark=HM).status_code for _ in range(6)]
    others = [_post(stub, hallmark="hm_other").status_code for _ in range(3)]

    assert mine == [200, 503, 200, 503, 200, 503]
    assert others == [200, 200, 200]
    assert stub.faults[0]["matched"] == 6


def test_a_fault_can_match_on_the_text_of_the_messages(stub):
    stub.inject(contains="VAT", error_rate=1.0)
    assert _post(stub).status_code == 500
    other = {"model": "stub-model", "messages": [{"role": "user", "content": "a refund"}]}
    assert _post(stub, other).status_code == 200


def test_inflated_usage_raises_the_cost_of_the_calls_it_matches(stub):
    plain = _post(stub).json()["usage"]
    stub.inject(usage_scale=10)
    scaled = _post(stub).json()["usage"]
    assert scaled["completion_tokens"] == plain["completion_tokens"] * 10
    assert scaled["total_tokens"] == scaled["prompt_tokens"] + scaled["completion_tokens"]


def test_a_malformed_answer_misses_the_output_schema(stub):
    stub.inject(malformed=True)
    content = _post(stub).json()["choices"][0]["message"]["content"]
    assert content == MALFORMED_ANSWER
    with pytest.raises(json.JSONDecodeError):
        json.loads(content)


def test_a_delay_holds_back_the_first_chunk(stub):
    stub.inject(delay_ms=150, chunk_delay_ms=30)
    started = time.perf_counter()
    with httpx.stream(
        "POST",
        stub.base_url + "/chat/completions",
        json={**PAYLOAD, "stream": True},
        timeout=10,
    ) as response:
        lines = response.iter_lines()
        first = next(line for line in lines if line.startswith("data: "))
        first_at = time.perf_counter() - started
        list(lines)
        done_at = time.perf_counter() - started
    assert first.startswith("data: {")
    assert first_at >= 0.14
    # Five chunks follow the first, each held back 30 ms.
    assert done_at - first_at >= 0.1


def test_faults_are_set_listed_and_cleared_over_http(stub):
    base = stub.base_url.removesuffix("/v1") + "/stub/faults"

    put = httpx.put(base, json=[{"hallmark": HM, "error_rate": 1.0}], timeout=10)
    assert put.status_code == 200
    assert put.json()["faults"][0]["hallmark"] == HM
    assert httpx.get(base, timeout=10).json()["faults"][0]["error_rate"] == 1.0
    assert _post(stub, hallmark=HM).status_code == 500

    assert httpx.delete(base, timeout=10).json() == {"faults": []}
    assert _post(stub, hallmark=HM).status_code == 200


@pytest.mark.parametrize(
    "fault",
    [
        {"error_rate": 1.5},
        {"status": 200},
        {"delay_ms": -1},
        {"delay_ms": 120_000},
        {"usage_scale": -2},
        {"colour": "red"},
        {"matched": 3},
    ],
)
def test_a_fault_out_of_range_is_refused(stub, fault):
    with pytest.raises(ValueError):
        Fault.from_dict(fault)
    base = stub.base_url.removesuffix("/v1") + "/stub/faults"
    assert httpx.put(base, json=[fault], timeout=10).status_code == 400
    assert stub.faults == []
