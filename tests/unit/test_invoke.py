"""Invoking a prompt route (docs/hallmarks.md, Invoke).

A caller names a route; the route's hallmarks decide which prompt version
answers, the guard and the hallmark's dependencies are checked on the way, and
every call is traced under the hallmark. The upstream here is an httpx mock
transport answering the way the stub server does.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import SecretStr

from assay.core.exceptions import (
    HallmarkError,
    HallmarkStaleError,
    NoValidHallmarkError,
    PromptRenderError,
    UpstreamError,
)
from assay.golden.sets import load_manifest
from assay.llmops.prompts.spec import RenderedPrompt, parse_prompt
from assay.llmops.stub_upstream import events, reply
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.invoke import (
    HALLMARK_HEADER,
    InvokeService,
    _usage,
    checked_output,
    pick,
    split_point,
    variant_of,
)
from assay.release.promotion import PromptRoutes
from assay.release.routes import get_route_store

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"
TICKET = {"ticket_text": "The export button does nothing on Safari 17."}


class Upstream:
    """Answers like the stub server, unless told otherwise; keeps every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.answer = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answer is not None:
            return self.answer(request)
        status, body = reply(json.loads(request.content))
        return httpx.Response(status, json=body)

    def payload(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def decisions(repo):
    return get_decision_service()


@pytest.fixture
def upstream() -> Upstream:
    return Upstream()


@pytest.fixture
def invoker(upstream, repo) -> InvokeService:
    return InvokeService(transport=httpx.MockTransport(upstream))


def _prompt(repo, **changes):
    record, _ = register_artifact(
        repo, "prompt", "support-summary", {**PROMPT, **changes}, author="alice"
    )
    return record


def _hallmark(decisions, version, stage="production"):
    return decisions.request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=version,
            stage=stage,
            golden_set="support-triage",
        ),
        actor="bob",
    )


@pytest.fixture
def released(repo, decisions):
    """Two prompt versions, each with a valid production hallmark; nothing promoted."""
    register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    first = _hallmark(decisions, _prompt(repo).version)
    second = _hallmark(decisions, _prompt(repo, parameters={"max_tokens": 120}).version)
    return first, second


def _promote(hallmark, **options):
    return PromptRoutes().promote(ROUTE, hallmark, actor="carol", **options)


def _traces(db) -> list[dict]:
    rows = [dict(row) for row in db.query("SELECT * FROM llm_traces ORDER BY created_at, id")]
    return [{**row, "metadata": json.loads(row["metadata"])} for row in rows]


# --------------------------------------------------------------------------- #
# The split
# --------------------------------------------------------------------------- #
def test_a_key_always_lands_on_the_same_point_and_hallmark():
    traffic = {"hm_b": 30.0, "hm_a": 70.0}
    assert split_point(ROUTE, "user-7") == split_point(ROUTE, "user-7")
    assert 0.0 <= split_point(ROUTE, "user-7") < 100.0
    # The order the weights were written in does not matter.
    assert pick(traffic, ROUTE, "user-7") == pick(
        dict(reversed(traffic.items())), ROUTE, "user-7"
    )
    # The route is part of the hash: one key may land differently on two routes.
    points = {split_point(route, "user-7") for route in ("a/b", "a/c", "a/d")}
    assert len(points) == 3


def test_a_hallmark_with_no_share_is_never_picked():
    assert {pick({"hm_a": 100.0, "hm_z": 0.0}, ROUTE, f"k{i}") for i in range(200)} == {"hm_a"}
    with pytest.raises(ValueError, match="no hallmark a share"):
        pick({"hm_a": 0.0}, ROUTE, "k")


def test_the_variant_is_primary_for_the_serving_hallmark_and_canary_otherwise(released, repo):
    first, second = released
    _promote(first)
    route = _promote(second, strategy="canary", weight=20)
    assert variant_of(route, first.id) == "primary"
    assert variant_of(route, second.id) == "canary"


# --------------------------------------------------------------------------- #
# Invoking
# --------------------------------------------------------------------------- #
def test_a_call_renders_the_hallmarked_version_and_traces_it(released, invoker, upstream, db):
    first, _ = released
    _promote(first)

    result = invoker.invoke(ROUTE, TICKET, key="req-1", request_id="req-1")

    assert result.target.record.id == first.id
    assert (result.placement.variant, result.placement.weight) == ("primary", 100.0)
    assert result.valid is True and result.problems == []
    assert result.output["priority"] == "p3"
    assert "Safari 17" in result.output["summary"]
    # The version's parameters and system prompt reached the endpoint.
    sent = upstream.payload()
    assert sent["model"] == "stub-model"
    assert (sent["temperature"], sent["max_tokens"]) == (0, 200)
    assert sent["messages"][0]["role"] == "system"
    assert "Safari 17" in sent["messages"][1]["content"]
    assert str(upstream.requests[-1].url) == "http://127.0.0.1:18089/v1/chat/completions"
    assert "authorization" not in upstream.requests[-1].headers
    # The reported usage, not an estimate.
    assert result.reply.usage.estimated is False
    assert result.reply.usage.total_tokens > 0

    [trace] = _traces(db)
    assert trace["id"] == result.trace_id
    assert (trace["prompt_name"], trace["prompt_version"]) == ("support-summary", "1")
    assert trace["status"] == "ok"
    meta = trace["metadata"]
    assert (meta["hallmark_id"], meta["route"], meta["variant"]) == (
        first.id,
        ROUTE,
        "primary",
    )
    assert meta["prompt_digest"] == first.artifact.digest
    assert (meta["upstream"], meta["valid"], meta["key"]) == ("stub", True, "req-1")

    view = result.view()
    assert view["prompt"] == {
        "name": "support-summary",
        "version": 1,
        "digest": first.artifact.digest,
    }
    assert view["upstream"] == {"endpoint": "stub", "model": "stub-model"}
    assert view["shadows"] == []


def test_an_output_that_misses_the_schema_is_returned_and_flagged(
    released, invoker, upstream, db
):
    first, _ = released
    _promote(first)
    upstream.answer = lambda request: httpx.Response(
        200, json={"choices": [{"message": {"content": "not json at all"}}]}
    )

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert result.valid is False
    assert result.output == "not json at all"
    assert "not JSON" in result.problems[0]
    # The endpoint reported no usage, so it was estimated -- and says so.
    assert result.reply.usage.estimated is True
    [trace] = _traces(db)
    assert trace["metadata"]["valid"] is False
    assert trace["metadata"]["problems"] == result.problems


def test_variables_that_miss_the_schema_are_refused_before_any_call(
    released, invoker, upstream
):
    first, _ = released
    _promote(first)
    with pytest.raises(PromptRenderError, match="do not match"):
        invoker.invoke(ROUTE, {"ticket_text": ""}, key="k", request_id="r")
    assert upstream.requests == []


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (lambda r: httpx.Response(500, json={"error": "boom"}), "answered HTTP 500"),
        (lambda r: httpx.Response(200, json={"choices": []}), "chat-completions format"),
        (lambda r: httpx.Response(200, text="<html>"), "chat-completions format"),
    ],
)
def test_an_upstream_failure_is_an_upstream_error_and_is_traced(
    released, invoker, upstream, db, answer, message
):
    first, _ = released
    _promote(first)
    upstream.answer = answer

    with pytest.raises(UpstreamError, match=message) as caught:
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert caught.value.code == "upstream_failed"
    assert caught.value.http_status == 502
    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"]) == ("error", "upstream_failed")
    assert trace["metadata"]["hallmark_id"] == first.id


def test_a_timeout_and_an_unreachable_endpoint_name_the_endpoint_not_its_url(
    released, invoker, upstream
):
    first, _ = released
    _promote(first)

    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    def refused(request):
        raise httpx.ConnectError(
            "connection refused to http://127.0.0.1:18089", request=request
        )

    upstream.answer = slow
    with pytest.raises(UpstreamError, match="did not answer within 5s"):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")
    upstream.answer = refused
    with pytest.raises(UpstreamError) as caught:
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")
    assert "could not be reached (ConnectError)" in caught.value.message
    assert "127.0.0.1" not in caught.value.message


def test_an_api_key_is_sent_as_a_bearer_token(
    released, invoker, upstream, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "api_key", SecretStr("sk-test"))

    invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert upstream.requests[-1].headers["authorization"] == "Bearer sk-test"


# --------------------------------------------------------------------------- #
# What refuses
# --------------------------------------------------------------------------- #
def test_a_reconfigured_endpoint_is_not_called_under_the_old_hallmark(
    released, invoker, upstream, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "model", "bigger-model")

    with pytest.raises(HallmarkStaleError, match="now serves 'bigger-model'"):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")
    assert upstream.requests == []
    resolved = invoker.resolve(ROUTE, "k")
    assert (resolved["serves"], resolved["code"]) == (False, "hallmark_stale")


def test_an_edited_prompt_record_is_refused(released, invoker, upstream, repo):
    first, _ = released
    _promote(first)
    repo.db.execute(
        "UPDATE artifacts SET content = REPLACE(content, 'triage', 'TRIAGE') "
        "WHERE kind = 'prompt' AND version = 1"
    )
    invoker.guard.clear()

    with pytest.raises(NoValidHallmarkError, match="digest"):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")
    assert upstream.requests == []


def test_a_route_with_no_traffic_or_of_another_kind_refuses(released, invoker):
    first, _ = released
    _promote(first)
    get_route_store().teardown(ROUTE, actor="carol", reason="test")
    with pytest.raises(NoValidHallmarkError, match="has no traffic"):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    get_route_store().update(
        "assay-churn-model", kind="model", action="traffic", actor="test", traffic={}
    )
    with pytest.raises(HallmarkError, match="is a model route"):
        invoker.invoke("assay-churn-model", TICKET, key="k", request_id="r")


def test_a_revoked_hallmark_falls_back_and_the_next_call_uses_the_previous_one(
    released, invoker, decisions
):
    first, second = released
    _promote(first)
    _promote(second)
    decisions.revoke(second.id, actor="carol", reason="leaks the customer tier")

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert result.target.record.id == first.id


# --------------------------------------------------------------------------- #
# Canary and shadow
# --------------------------------------------------------------------------- #
def test_a_canary_takes_about_its_share_and_each_key_sticks(released, invoker, upstream):
    first, second = released
    _promote(first)
    _promote(second, strategy="canary", weight=25)

    traffic = get_route_store().get(ROUTE).traffic
    assert traffic == {first.id: 75.0, second.id: 25.0}
    landed = [pick(traffic, ROUTE, f"user-{i}") for i in range(4000)]
    share = landed.count(second.id) / len(landed)
    assert 0.22 < share < 0.28
    # Resolving agrees with the split, and the same key lands on the same
    # hallmark call after call.
    for i in (1, 42, 99):
        resolved = {invoker.resolve(ROUTE, f"user-{i}")["hallmark_id"] for _ in range(3)}
        assert resolved == {landed[i]}
    variants = {invoker.resolve(ROUTE, f"user-{i}")["variant"] for i in range(40)}
    assert variants == {"primary", "canary"}
    # Resolving calls nothing.
    assert upstream.requests == []


def test_shadows_get_the_variables_after_the_answer_and_are_traced_apart(
    released, invoker, upstream, db, repo, decisions
):
    first, _ = released
    staging = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 80}).version, "staging"
    )
    _promote(first)
    _promote(staging, strategy="shadow")

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="req-9")
    assert result.shadows == (staging.id,)
    assert len(upstream.requests) == 1  # the caller's answer did not wait for the shadow

    [outcome] = invoker.mirror(ROUTE, result.shadows, TICKET, request_id="req-9")

    assert (outcome["status"], outcome["valid"]) == ("answered", True)
    assert upstream.payload()["max_tokens"] == 80
    shadow = [t for t in _traces(db) if t["metadata"]["variant"] == "shadow"]
    assert [t["metadata"]["hallmark_id"] for t in shadow] == [staging.id]
    assert shadow[0]["metadata"]["mirrors"] == "req-9"


def test_a_shadow_that_cannot_answer_changes_nothing_for_the_caller(
    released, invoker, upstream, repo, decisions
):
    first, _ = released
    staging = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 80}).version, "staging"
    )
    _promote(first)
    _promote(staging, strategy="shadow")
    decisions.revoke(staging.id, actor="carol", reason="test")

    outcomes = invoker.mirror(ROUTE, [staging.id], TICKET, request_id="r")

    assert outcomes[0]["status"] == "refused"
    assert outcomes[0]["code"] == "no_valid_hallmark"
    upstream.answer = lambda request: httpx.Response(503)
    staging_two = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 81}).version, "staging"
    )
    _promote(staging_two, strategy="shadow")
    [failed] = invoker.mirror(ROUTE, [staging_two.id], TICKET, request_id="r")
    assert (failed["status"], failed["code"]) == ("failed", "upstream_failed")


# --------------------------------------------------------------------------- #
# Streaming and the time to first token (docs/gateway.md, Usage per hallmark)
# --------------------------------------------------------------------------- #
DONE = b"data: [DONE]\n\n"


def _sse(request: httpx.Request, *, usage: bool = True) -> httpx.Response:
    """The stub's answer to ``request``, streamed as server-sent events."""
    _, body = reply(json.loads(request.content))
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=b"".join(events(body, include_usage=usage)),
    )


def _events(*chunks: bytes) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        200, headers={"Content-Type": "text/event-stream"}, content=b"".join(chunks)
    )


def test_a_streamed_answer_is_assembled_and_its_first_token_timed(
    released, invoker, upstream, db
):
    first, _ = released
    _promote(first)
    upstream.answer = _sse

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    sent = upstream.payload()
    assert (sent["stream"], sent["stream_options"]) == (True, {"include_usage": True})
    # The endpoint is told which hallmark calls: its logs, and the stub's
    # faults, can tell one hallmark's calls from another's.
    assert upstream.requests[-1].headers[HALLMARK_HEADER] == first.id
    assert result.valid is True and "Safari 17" in result.output["summary"]
    # The endpoint's own count, from the stream's last chunk.
    assert result.reply.usage.estimated is False
    assert result.reply.ttft_ms is not None
    assert 0 <= result.reply.ttft_ms <= result.reply.latency_ms
    assert result.view()["ttft_ms"] == result.reply.ttft_ms
    [trace] = _traces(db)
    assert trace["ttft_ms"] == result.reply.ttft_ms


def test_a_stream_without_usage_has_its_tokens_estimated_and_marked(
    released, invoker, upstream
):
    first, _ = released
    _promote(first)
    upstream.answer = lambda request: _sse(request, usage=False)

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert result.valid is True
    assert result.reply.usage.estimated is True


def test_an_answer_in_one_piece_is_read_and_no_first_token_is_guessed(
    released, invoker, upstream, db
):
    first, _ = released
    _promote(first)  # the mock answers whole, though asked to stream

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert upstream.payload()["stream"] is True
    assert result.valid is True and result.reply.usage.estimated is False
    assert result.reply.ttft_ms is None
    assert _traces(db)[0]["ttft_ms"] is None


def test_an_endpoint_set_not_to_stream_is_not_asked_to(
    released, invoker, upstream, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "stream", False)

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert {"stream", "stream_options"}.isdisjoint(upstream.payload())
    assert result.valid is True and result.reply.ttft_ms is None


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        # Content, then the connection closes: no finish reason, no [DONE].
        (
            (b'data: {"choices": [{"index": 0, "delta": {"content": "{\\"summ"}}]}\n\n',),
            "ended its stream before the answer was complete",
        ),
        ((b"data: not json\n\n", DONE), "not a JSON object"),
        ((b'data: {"error": {"message": "overloaded"}}\n\n', DONE), "failed mid-stream"),
        ((b'data: {"object": "error", "message": "overloaded"}\n\n',), "failed mid-stream"),
    ],
)
def test_a_stream_cut_short_or_broken_is_an_upstream_failure(
    released, invoker, upstream, db, chunks, message
):
    first, _ = released
    _promote(first)
    upstream.answer = _events(*chunks)

    with pytest.raises(UpstreamError, match=message):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"], trace["ttft_ms"]) == (
        "error",
        "upstream_failed",
        None,
    )


def test_the_timeout_bounds_the_whole_streamed_answer(
    released, invoker, upstream, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "timeout_seconds", 0.2)

    def trickle(request: httpx.Request) -> httpx.Response:
        _, body = reply(json.loads(request.content))

        def chunks():
            for event in events(body, include_usage=True):
                time.sleep(0.06)  # each read is quick; the whole answer is not
                yield event

        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=chunks()
        )

    upstream.answer = trickle
    with pytest.raises(UpstreamError, match=r"did not finish its answer within 0\.2s"):
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")


def test_every_call_shares_one_http_client(released, invoker, upstream, monkeypatch):
    """Making a client loads TLS settings, hundreds of milliseconds on Windows:
    a client per call slowed every call and counted the setup as latency."""
    first, _ = released
    _promote(first)
    made = []
    real = httpx.Client

    def counted(*args, **kwargs):
        made.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", counted)
    for key in ("a", "b", "c"):
        invoker.invoke(ROUTE, TICKET, key=key, request_id=key)

    assert len(made) == 1 and made[0]["follow_redirects"] is False
    assert len(upstream.requests) == 3
    invoker.close()
    invoker.invoke(ROUTE, TICKET, key="d", request_id="d")  # a closed service opens a new one
    assert len(made) == 2


def test_a_shadow_names_its_own_hallmark_to_the_endpoint(
    released, invoker, upstream, repo, decisions
):
    first, _ = released
    staging = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 80}).version, "staging"
    )
    _promote(first)
    _promote(staging, strategy="shadow")

    invoker.mirror(ROUTE, [staging.id], TICKET, request_id="r")

    assert upstream.requests[-1].headers[HALLMARK_HEADER] == staging.id


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #
def test_checked_output_without_a_schema_accepts_any_text():
    spec = parse_prompt({**PROMPT, "output_schema": None})
    assert checked_output(spec, "free text") == ("free text", True, [])


def test_reported_usage_is_used_and_bad_usage_is_estimated():
    rendered = RenderedPrompt(system="sys", prompt="a prompt of some length")
    reported = _usage({"usage": {"prompt_tokens": 7, "completion_tokens": 3}}, rendered, "x")
    assert (reported.total_tokens, reported.estimated) == (10, False)
    for body in ({"usage": {"prompt_tokens": "many"}}, {}, None):
        assert _usage(body, rendered, "an answer").estimated is True
