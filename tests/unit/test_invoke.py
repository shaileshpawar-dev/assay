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

from assay.core.config import GatewayConfig, LiteLLMConfig
from assay.core.exceptions import (
    BudgetExceededError,
    GuardrailBlockedError,
    HallmarkError,
    HallmarkStaleError,
    NoValidHallmarkError,
    PromptRenderError,
    UpstreamError,
    UpstreamUnavailableError,
)
from assay.gateway.contract import Call, Reply
from assay.gateway.deployments import (
    GatewayDeployments,
    get_gateway_deployments,
    set_gateway_deployments,
)
from assay.gateway.fake_litellm import FakeLiteLLM
from assay.gateway.litellm import call_tags, model_group
from assay.gateway.wire import HALLMARK_HEADER
from assay.golden.sets import load_manifest
from assay.llmops.prompts.spec import parse_prompt
from assay.llmops.stub_upstream import events, reply
from assay.policy.active import GATE_POLICY, active_policy
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.dependencies import verify_fully
from assay.release.invoke import (
    InvokeService,
    capped,
    checked_output,
    pick,
    split_point,
    variant_of,
)
from assay.release.promotion import PromptRoutes
from assay.release.routes import get_route_store
from assay.schemas.llm import TokenUsage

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
# The policy's gateway section (docs/gateway.md, Policy)
# --------------------------------------------------------------------------- #
# Assembled at run time: no file holds a string a secret scanner would flag.
AWS_KEY = "AKIA" + "Q7" * 8
PRICED = {"input": 1000.0, "output": 1000.0}  # per million tokens: a call costs cents


def _gateway(repo, **gateway):
    """Register ``default``: the decision rules in force, with this gateway section."""
    rules = active_policy(repository=repo).policy.decision_content()
    record, _ = register_artifact(
        repo, "policy", GATE_POLICY, {**rules, "gateway": gateway}, author="pat"
    )
    return record


def test_a_gateway_change_applies_from_the_next_call_and_stales_nothing(
    released, invoker, upstream, repo, db
):
    first, _ = released  # max_tokens 200
    _promote(first)

    _gateway(repo, max_tokens=50)
    invoker.invoke(ROUTE, TICKET, key="a", request_id="a")
    _gateway(repo, max_tokens=500)
    invoker.invoke(ROUTE, TICKET, key="b", request_id="b")

    # The cap holds the version's own max_tokens down, never up.
    assert [upstream.payload(i)["max_tokens"] for i in (0, 1)] == [50, 200]
    assert [t["max_tokens"] for t in _traces(db)] == [50, 200]
    # The hallmark was decided under the profile's policy and still holds:
    # only the gateway section of the policy in force differs.
    [policy] = [
        d for d in verify_fully(first, repository=repo).dependencies if d.kind == "policy"
    ]
    assert policy.holds and "only its gateway section differs" in policy.detail


def test_capped_keeps_the_versions_own_max_tokens_under_the_cap():
    spec = parse_prompt({**PROMPT, "parameters": {"temperature": 0}})
    assert capped(spec.parameters, None) is spec.parameters
    assert capped(spec.parameters, 64).max_tokens == 64  # the version asks for none
    assert capped(parse_prompt(PROMPT).parameters, 64).max_tokens == 64
    assert capped(parse_prompt(PROMPT).parameters, 6400).max_tokens == 200


def test_a_route_past_its_budget_is_refused_before_any_call(
    released, invoker, upstream, repo, db, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setitem(settings.llm.pricing, "stub-model", PRICED)
    _gateway(repo, budget={"max_usd": 0.01})

    spent = invoker.invoke(ROUTE, TICKET, key="a", request_id="a")  # under it when it starts
    assert spent.cost_usd > 0.01
    with pytest.raises(BudgetExceededError) as caught:
        invoker.invoke(ROUTE, TICKET, key="b", request_id="b")

    assert caught.value.headers is not None
    assert int(caught.value.headers["Retry-After"]) > 0
    assert caught.value.details["route"] == ROUTE
    assert len(upstream.requests) == 1  # nothing was sent
    assert len(_traces(db)) == 1  # and nothing that was not a call is traced
    # A larger budget applies from the next call.
    _gateway(repo, budget={"max_usd": 100})
    invoker.invoke(ROUTE, TICKET, key="c", request_id="c")
    assert len(upstream.requests) == 2


def test_a_shadow_past_the_budget_is_not_called(
    released, invoker, upstream, repo, decisions, settings, monkeypatch
):
    first, _ = released
    staging = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 80}).version, "staging"
    )
    _promote(first)
    _promote(staging, strategy="shadow")
    monkeypatch.setitem(settings.llm.pricing, "stub-model", PRICED)
    _gateway(repo, budget={"max_usd": 0.01})

    result = invoker.invoke(ROUTE, TICKET, key="k", request_id="r")
    [outcome] = invoker.mirror(ROUTE, result.shadows, TICKET, request_id="r")

    assert (outcome["status"], outcome["code"]) == ("refused", "budget_exceeded")
    assert len(upstream.requests) == 1


def test_an_input_guardrail_masks_the_prompt_before_it_is_sent(
    released, invoker, upstream, repo, db
):
    first, _ = released
    _promote(first)
    _gateway(repo, guardrails={"patterns": [{"name": "email", "action": "mask"}]})

    result = invoker.invoke(
        ROUTE, {"ticket_text": "jane.doe@example.com cannot log in"}, key="k", request_id="r"
    )

    sent = upstream.payload()["messages"][-1]["content"]
    assert "[EMAIL_REDACTED] cannot log in" in sent and "jane.doe" not in sent
    assert result.view()["masked"] == {"input": ["email"], "output": []}
    [trace] = _traces(db)
    assert (
        "jane.doe" not in trace["rendered_prompt"] and "jane.doe" not in trace["output_text"]
    )
    assert trace["guardrail"] == "masked:email"
    assert trace["metadata"]["masked"] == {"input": ["email"]}


def test_an_input_guardrail_blocks_the_call_and_never_reports_what_it_matched(
    released, invoker, upstream, repo, db
):
    first, _ = released
    _promote(first)
    _gateway(
        repo,
        guardrails={
            "patterns": [
                {"name": "email", "action": "mask"},
                {
                    "name": "aws_access_key",
                    "action": "block",
                    "applies_to": ["input", "output"],
                },
            ]
        },
    )

    with pytest.raises(GuardrailBlockedError) as caught:
        invoker.invoke(
            ROUTE,
            {"ticket_text": f"my key is {AWS_KEY}, a@example.com"},
            key="k",
            request_id="r",
        )

    error = caught.value
    assert (error.code, error.http_status) == ("guardrail_blocked", 422)
    assert (error.details["pattern"], error.details["side"]) == ("aws_access_key", "input")
    assert AWS_KEY not in json.dumps(error.to_dict())
    assert upstream.requests == []  # nothing was sent
    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"]) == ("blocked", "guardrail_blocked")
    assert trace["guardrail"] == "blocked:aws_access_key"
    assert trace["rendered_prompt"] is None and trace["output_text"] is None
    assert AWS_KEY not in json.dumps(trace)


def test_an_output_guardrail_masks_the_answer_before_the_output_check(
    released, invoker, upstream, repo, db
):
    first, _ = released
    _promote(first)
    _gateway(
        repo,
        guardrails={"patterns": [{"name": "email", "action": "mask", "applies_to": "output"}]},
    )

    # The stub echoes the prompt into its summary, so the address comes back.
    result = invoker.invoke(
        ROUTE, {"ticket_text": "jane.doe@example.com cannot log in"}, key="k", request_id="r"
    )

    assert "jane.doe@example.com" in upstream.payload()["messages"][-1]["content"]
    assert result.valid is True
    assert "[EMAIL_REDACTED]" in result.output["summary"]
    assert "jane.doe" not in result.output["summary"]
    assert result.view()["masked"] == {"input": [], "output": ["email"]}
    [trace] = _traces(db)
    assert "jane.doe" not in trace["output_text"]
    assert trace["guardrail"] == "masked:email"


def test_an_output_guardrail_blocks_the_answer_after_the_call_is_paid_for(
    released, invoker, upstream, repo, db, settings, monkeypatch
):
    first, _ = released
    _promote(first)
    monkeypatch.setitem(settings.llm.pricing, "stub-model", PRICED)
    _gateway(repo, guardrails={"blocked_words": ["falcon"]})
    # A blocked word blocks on either side; the prompt names no falcon, the answer does.
    upstream.answer = lambda request: httpx.Response(
        200, json={"choices": [{"message": {"content": "Project Falcon ships on Friday"}}]}
    )

    with pytest.raises(GuardrailBlockedError) as caught:
        invoker.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert (caught.value.details["pattern"], caught.value.details["side"]) == (
        "blocked_words",
        "output",
    )
    assert "Falcon" not in caught.value.message and "falcon" not in caught.value.message
    assert len(upstream.requests) == 1
    [trace] = _traces(db)
    assert (trace["status"], trace["guardrail"]) == ("blocked", "blocked:blocked_words")
    assert trace["estimated_cost_usd"] > 0  # the call was made: its cost counts
    assert trace["output_text"] is None and trace["rendered_prompt"] is not None


def test_a_shadow_held_to_the_guardrails_reports_the_block(
    released, invoker, upstream, repo, decisions, db
):
    first, _ = released
    staging = _hallmark(
        decisions, _prompt(repo, parameters={"max_tokens": 80}).version, "staging"
    )
    _promote(first)
    _promote(staging, strategy="shadow")
    _gateway(repo, guardrails={"patterns": [{"name": "aws_access_key", "action": "block"}]})

    outcomes = invoker.mirror(
        ROUTE, [staging.id], {"ticket_text": f"key {AWS_KEY}"}, request_id="r"
    )

    assert [(o["status"], o["code"]) for o in outcomes] == [("blocked", "guardrail_blocked")]
    assert upstream.requests == []
    [trace] = _traces(db)
    assert (trace["variant"], trace["status"]) == ("shadow", "blocked")


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #
def test_checked_output_without_a_schema_accepts_any_text():
    spec = parse_prompt({**PROMPT, "output_schema": None})
    assert checked_output(spec, "free text") == ("free text", True, [])


class Recording:
    """A gateway that answers every call itself, and keeps each one."""

    name = "recording"
    provider = "recording-gateway"

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.closed = False

    def complete(self, call: Call) -> Reply:
        self.calls.append(call)
        return Reply(
            text=json.dumps({"summary": "Export does nothing on Safari.", "priority": "p2"}),
            usage=TokenUsage(input_tokens=11, output_tokens=7, total_tokens=18),
            model=call.endpoint.model,
            latency_ms=2.5,
        )

    def close(self) -> None:
        self.closed = True


def test_invoke_carries_every_call_through_its_gateway(released, db):
    """Phase 3 (docs/gateway.md, Adapters): invoke decides what serves and
    what is sent; the gateway carries the call it is given, and the trace
    names the gateway's provider. No HTTP client of invoke's own is left."""
    first, _ = released
    _promote(first)
    gateway = Recording()
    service = InvokeService(gateway=gateway)

    result = service.invoke(ROUTE, TICKET, key="k-1", request_id="r-1")

    [call] = gateway.calls
    assert call.hallmark_id == first.id
    assert (call.route, call.variant) == (ROUTE, "primary")
    assert call.prompt_digest == first.artifact.digest
    assert (call.endpoint_name, call.endpoint.model) == ("stub", "stub-model")
    assert (call.parameters.temperature, call.parameters.max_tokens) == (0, 200)
    assert "Safari 17" in call.rendered.prompt
    assert result.valid is True and result.output["priority"] == "p2"
    [trace] = _traces(db)
    assert trace["provider"] == "recording-gateway"
    assert (trace["input_tokens"], trace["output_tokens"]) == (11, 7)
    service.close()
    assert gateway.closed is True


# --------------------------------------------------------------------------- #
# Under the litellm adapter (docs/gateway.md, Under LiteLLM), with the FAKE
# proxy in front of the upstream mock: evidence about invoke and the adapter,
# not about LiteLLM.
# --------------------------------------------------------------------------- #
GATEWAY_URL = "http://litellm.test"
GATEWAY_MASTER = "sk-" + "master-" + "m" * 12
GATEWAY_SERVICE = "sk-" + "service-" + "s" * 12
# Per million tokens, as Assay's price table holds them: the deployment a
# promotion writes carries them per token (1e-6 and 3e-6).
GATEWAY_PRICES = {"input": 1.0, "output": 3.0}


@pytest.fixture
def via_litellm(settings, monkeypatch, upstream):
    """Prompt routes call through the FAKE proxy, whose own content filter
    blocks one word Assay's policy does not. Promotions write each
    hallmark's deployment into it (docs/gateway.md, What the controller
    writes)."""
    fake = FakeLiteLLM(
        master_key=GATEWAY_MASTER,
        upstream=httpx.MockTransport(upstream),
        guardrails=[
            {
                "guardrail_name": "gateway-filter",
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "blocked_words": [{"keyword": "zeus", "action": "BLOCK"}],
                },
            }
        ],
    )
    fake.add_key(GATEWAY_SERVICE, alias="assay-service", models=["assay-governed"])
    monkeypatch.setattr(
        settings,
        "gateway",
        GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url=GATEWAY_URL,
                service_key=SecretStr(GATEWAY_SERVICE),
                master_key=SecretStr(GATEWAY_MASTER),
                guardrail_name="gateway-filter",
            ),
        ),
    )
    set_gateway_deployments(GatewayDeployments(settings, transport=fake.transport()))
    yield fake
    set_gateway_deployments(None)
    fake.close()


def _gateway_admin(fake: FakeLiteLLM) -> httpx.Client:
    return httpx.Client(
        transport=fake.transport(),
        base_url=GATEWAY_URL,
        headers={"Authorization": f"Bearer {GATEWAY_MASTER}"},
    )


def test_under_litellm_a_call_goes_through_the_gateway_at_the_gateways_cost(
    released, upstream, via_litellm, db, settings, monkeypatch
):
    first, _ = released
    monkeypatch.setitem(settings.llm.pricing, "stub-model", GATEWAY_PRICES)
    _promote(first)  # writes the deployment, at these prices
    # Assay's own table now prices the model far higher, and the deployment
    # has not been reconciled since: the cost the gateway charged wins.
    monkeypatch.setitem(settings.llm.pricing, "stub-model", PRICED)
    service = InvokeService(transport=via_litellm.transport())

    result = service.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert result.valid is True
    [forwarded] = upstream.requests
    assert forwarded.headers[HALLMARK_HEADER] == first.id  # the deployment's header
    assert upstream.payload()["model"] == "stub-model"
    [gateway_call] = via_litellm.calls
    assert gateway_call["model"] == model_group(ROUTE, first.id)
    assert gateway_call["tags"] == call_tags(ROUTE, first.id)
    assert gateway_call["key_alias"] == "assay-service"
    [trace] = _traces(db)
    assert (trace["provider"], trace["model"], trace["status"]) == (
        "litellm",
        "stub-model",
        "ok",
    )
    assert trace["estimated_cost_usd"] == pytest.approx(gateway_call["cost"])
    assert result.cost_usd == pytest.approx(gateway_call["cost"])
    assert trace["metadata"]["cost_source"] == "gateway"
    assert trace["metadata"]["gateway_deployment"] == first.id
    assert trace["metadata"]["gateway_call_id"]
    service.close()


def test_under_litellm_assays_own_checks_still_come_first(
    released, upstream, via_litellm, repo, db
):
    first, _ = released
    _promote(first)
    _gateway(repo, guardrails={"patterns": [{"name": "aws_access_key", "action": "block"}]})
    service = InvokeService(transport=via_litellm.transport())

    with pytest.raises(GuardrailBlockedError) as caught:
        service.invoke(ROUTE, {"ticket_text": f"key {AWS_KEY}"}, key="k", request_id="r")

    assert caught.value.details["side"] == "input"  # Assay's own block
    assert via_litellm.calls == [] and upstream.requests == []
    service.close()


def test_a_block_by_the_gateways_own_filter_is_traced_as_a_block(
    released, upstream, via_litellm, db
):
    first, _ = released
    _promote(first)
    service = InvokeService(transport=via_litellm.transport())

    with pytest.raises(GuardrailBlockedError) as caught:
        service.invoke(ROUTE, {"ticket_text": "ask zeus about it"}, key="k", request_id="r")

    error = caught.value
    assert (error.details["pattern"], error.details["side"]) == ("blocked_words", "gateway")
    assert error.details["enforced_by"] == "gateway"
    assert upstream.requests == []
    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"]) == ("blocked", "guardrail_blocked")
    assert trace["guardrail"] == "blocked:blocked_words"
    assert trace["metadata"]["guardrail_side"] == "gateway"
    assert trace["rendered_prompt"] is None and trace["output_text"] is None
    assert "zeus" not in json.dumps(trace) + json.dumps(error.to_dict())
    service.close()


def test_a_budget_refusal_by_the_gateway_is_raised_and_not_traced(
    released, upstream, via_litellm, db
):
    first, _ = released
    _promote(first)
    with _gateway_admin(via_litellm) as admin:
        admin.post(
            "/tag/new", json={"name": f"assay-route:{ROUTE}", "max_budget": 0}
        ).raise_for_status()
    service = InvokeService(transport=via_litellm.transport())

    with pytest.raises(BudgetExceededError) as caught:
        service.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert caught.value.details["enforced_by"] == "gateway"
    assert caught.value.headers == {"Retry-After": "60"}
    assert upstream.requests == []
    assert _traces(db) == []  # nothing was answered, and the hallmark did not fail
    service.close()


def test_a_hallmark_with_no_deployment_fails_and_says_why(released, upstream, via_litellm, db):
    first, _ = released
    _promote(first)
    with _gateway_admin(via_litellm) as admin:  # deleted in the gateway, behind Assay
        admin.post("/model/delete", json={"id": first.id}).raise_for_status()
    service = InvokeService(transport=via_litellm.transport())

    # The service key reaches the access group only, so a group with no
    # deployment is refused as one it cannot reach; the error names both.
    with pytest.raises(UpstreamError, match="no deployment for the hallmark") as caught:
        service.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert (caught.value.code, caught.value.details["status"]) == ("upstream_failed", 403)
    assert upstream.requests == []
    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"]) == ("error", "upstream_failed")
    # Reconciling writes it again, and the route answers.
    get_gateway_deployments().reconcile(actor="test")
    assert service.invoke(ROUTE, TICKET, key="k", request_id="r2").valid is True
    service.close()


def test_an_unreachable_gateway_fails_the_call_and_nothing_falls_back(
    released, upstream, via_litellm, db
):
    first, _ = released
    _promote(first)

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {GATEWAY_URL}", request=request)

    service = InvokeService(transport=httpx.MockTransport(unreachable))
    with pytest.raises(UpstreamUnavailableError) as caught:
        service.invoke(ROUTE, TICKET, key="k", request_id="r")

    assert (caught.value.code, caught.value.http_status) == ("upstream_unavailable", 502)
    assert upstream.requests == []  # the endpoint is never called instead
    [trace] = _traces(db)
    assert (trace["status"], trace["error_code"]) == ("error", "upstream_unavailable")
    service.close()
