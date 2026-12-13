"""Prompt routes over HTTP and the CLI, against a real OpenAI-compatible server
(docs/hallmarks.md, Invoke).

The upstream is the stub server (:mod:`assay.llmops.stub_upstream`) on a free
local port: a prompt version is registered, hallmarked, promoted, invoked,
shadowed, rolled back -- and refused when the endpoint, the record or the
hallmark stops being what the decision was made on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"
TICKET = {"ticket_text": "Invoices from March show the wrong VAT rate."}


@pytest.fixture
def stub(settings, monkeypatch):
    """The stub server on a free port, configured as the ``stub`` endpoint.

    Only the URL changes: a hallmark binds the endpoint's name and model, and
    those stay what the test profile says.
    """
    from assay.llmops.stub_upstream import StubUpstream

    with StubUpstream(port=0) as server:
        monkeypatch.setattr(settings.invoke.endpoints["stub"], "base_url", server.base_url)
        yield server


@pytest.fixture
def client(api_client, stub):
    """The app, with a golden set registered for prompt decisions."""
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    register_artifact(
        ArtifactRepository(), "golden_set", "support-triage", load_manifest(GOLDEN)
    )
    return api_client


def _release(client, stage="production", **changes):
    """Register a prompt version over HTTP and request its hallmark over HTTP."""
    registered = client.post(
        "/api/v1/artifacts/prompt",
        json={"name": "support-summary", "content": {**PROMPT, **changes}},
    )
    assert registered.status_code == 201, registered.text
    granted = client.post(
        "/api/v1/hallmarks",
        json={
            "kind": "prompt",
            "name": "support-summary",
            "version": registered.json()["version"],
            "stage": stage,
            "golden_set": "support-triage",
        },
    )
    assert granted.status_code == 201, granted.text
    assert granted.json()["status"] == "valid", granted.json()
    return granted.json()["id"]


def _promote(client, hallmark_id, **extra):
    response = client.post(
        f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": hallmark_id, **extra}
    )
    assert response.status_code == 200, response.text
    return response.json()


def _invoke(client, variables=TICKET, **extra):
    return client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": variables, **extra})


def _printed_json(text: str):
    """The JSON document a command printed, among any log lines around it."""
    lines = text.splitlines()
    start = lines.index("{")
    end = len(lines) - lines[::-1].index("}")
    return json.loads("\n".join(lines[start:end]))


def _shadow_traces(client):
    traces = client.get("/api/v1/llm/traces?prompt_name=support-summary&limit=50").json()
    return [t for t in traces if t["metadata"].get("variant") == "shadow"]


# --------------------------------------------------------------------------- #
# The path a release takes
# --------------------------------------------------------------------------- #
def test_a_prompt_route_is_promoted_invoked_and_rolled_back(client, stub):
    first = _release(client)
    second = _release(client, parameters={"temperature": 0, "max_tokens": 120})

    promoted = _promote(client, first, reason="first release")
    assert promoted["strategy"] == "direct"
    assert promoted["route"]["kind"] == "prompt"
    assert promoted["route"]["traffic"] == {first: 100.0}
    assert promoted["route"]["hallmarks"][first]["serves"] is True

    answered = _invoke(client)
    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert (body["hallmark_id"], body["variant"], body["valid"]) == (first, "primary", True)
    assert body["output"]["priority"] == "p3"
    assert "wrong VAT rate" in body["output"]["summary"]
    assert body["upstream"] == {"endpoint": "stub", "model": "stub-model"}
    assert body["request_id"] == answered.headers["X-Request-ID"]
    # The call the stub received is the hallmarked version's, rendered.
    path, sent = stub.calls[-1]
    assert path == "/v1/chat/completions"
    assert (sent["temperature"], sent["max_tokens"]) == (0, 200)
    assert sent["messages"][0]["content"].startswith("You are a support triage assistant")

    # The trace names the hallmark the answer was given under.
    trace = client.get(f"/api/v1/llm/traces/{body['trace_id']}").json()["trace"]
    assert trace["metadata"]["hallmark_id"] == first
    assert trace["metadata"]["prompt_digest"] == body["prompt"]["digest"]

    _promote(client, second)
    assert _invoke(client).json()["hallmark_id"] == second
    assert stub.calls[-1][1]["max_tokens"] == 120

    rolled = client.post(f"/api/v1/routes/{ROUTE}/rollback", json={"reason": "too terse"})
    assert rolled.status_code == 200, rolled.text
    assert (rolled.json()["rolled_back_from"], rolled.json()["rolled_back_to"]) == (
        second,
        first,
    )
    assert _invoke(client).json()["hallmark_id"] == first

    history = client.get(f"/api/v1/routes/{ROUTE}").json()["history"]
    assert [change["action"] for change in history] == ["rollback", "promote", "promote"]
    assert history[-1]["reason"] == "first release"


def test_the_split_key_holds_a_caller_on_one_variant(client):
    first = _release(client)
    second = _release(client, parameters={"temperature": 0, "max_tokens": 120})
    _promote(client, first)
    canary = _promote(client, second, strategy="canary", weight=50)
    assert canary["route"]["traffic"] == {first: 50.0, second: 50.0}

    seen = {_invoke(client, key="customer-77").json()["hallmark_id"] for _ in range(4)}
    assert len(seen) == 1
    resolved = client.get(f"/api/v1/resolve/{ROUTE}?key=customer-77").json()
    assert resolved["hallmark_id"] in seen and resolved["serves"] is True
    # Many keys reach both hallmarks; each answer says which variant it was.
    variants = {_invoke(client, key=f"customer-{i}").json()["variant"] for i in range(24)}
    assert variants == {"primary", "canary"}


def test_a_shadow_answers_after_the_caller_and_only_into_traces(client, stub):
    first = _release(client)
    staging = _release(
        client, stage="staging", parameters={"temperature": 0, "max_tokens": 80}
    )
    _promote(client, first)
    shadowed = _promote(client, staging, strategy="shadow")
    assert shadowed["route"]["shadow"] == [staging]

    body = _invoke(client).json()

    assert (body["hallmark_id"], body["shadows"]) == (first, [staging])
    # The test client runs background work before it returns: the shadow ran.
    assert [call[1]["max_tokens"] for call in stub.calls] == [200, 80]
    [shadow] = _shadow_traces(client)
    assert shadow["metadata"]["hallmark_id"] == staging
    assert shadow["metadata"]["mirrors"] == body["request_id"]


# --------------------------------------------------------------------------- #
# What refuses
# --------------------------------------------------------------------------- #
def test_bad_variables_and_unknown_routes_are_refused_before_any_call(client, stub):
    _promote(client, _release(client))

    bad = _invoke(client, variables={"ticket_text": "x", "tier": "gold"})
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "prompt_render_failed"
    extra = client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": TICKET, "model": "x"})
    assert extra.status_code == 422
    missing = client.post("/api/v1/invoke/support/elsewhere", json={"variables": TICKET})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "route_not_found"
    assert stub.calls == []


def test_an_endpoint_that_fails_is_a_502_and_a_reconfigured_one_is_stale(
    client, stub, settings, monkeypatch
):
    _promote(client, _release(client))

    monkeypatch.setattr(settings.invoke.endpoints["stub"], "base_url", "http://127.0.0.1:9/v1")
    failed = _invoke(client)
    assert failed.status_code == 502
    assert failed.json()["error"]["code"] == "upstream_failed"
    assert "127.0.0.1" not in failed.json()["error"]["message"]

    monkeypatch.setattr(settings.invoke.endpoints["stub"], "base_url", stub.base_url)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "model", "stub-text")
    stale = _invoke(client)
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "hallmark_stale"
    assert stub.calls == []


def test_a_staging_hallmark_takes_no_live_traffic_over_http(client):
    staging = _release(client, stage="staging")
    refused = client.post(
        f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": staging, "strategy": "direct"}
    )
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "promotion_refused"
    assert "only a production hallmark" in refused.json()["error"]["message"]
    steps = client.post(
        f"/api/v1/routes/{ROUTE}/promote",
        json={"hallmark_id": staging, "strategy": "canary", "canary_steps": [10, 100]},
    )
    assert steps.status_code == 409


@pytest.mark.parametrize("on_stale", ["fallback", "refuse"])
def test_editing_a_prompt_behind_a_live_route_falls_back_or_refuses(
    client, on_stale, settings
):
    """The Phase 2 gate: the record is edited in the database, behind Assay's back.
    The guard refuses it at once; the sweep then moves the route as the policy says."""
    from assay.cli import main
    from assay.policy.active import GATE_POLICY
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    policy = {
        "thresholds": {"min_f1": 0.30, "min_roc_auc": 0.55, "max_inference_latency_ms": 5000},
        "comparison": {"min_improvement": 0.001},
        "release": {"on_stale": on_stale},
    }
    register_artifact(ArtifactRepository(), "policy", GATE_POLICY, policy, author="carol")
    first = _release(client)
    second = _release(client, parameters={"temperature": 0, "max_tokens": 120})
    _promote(client, first)
    _promote(client, second)
    assert _invoke(client).json()["hallmark_id"] == second

    ArtifactRepository().db.execute(
        "UPDATE artifacts SET content = REPLACE(content, '120', '999') "
        "WHERE kind = 'prompt' AND name = 'support-summary' AND version = 2"
    )
    from assay.release.guard import get_release_guard

    get_release_guard().clear()  # another process's edit: no cache was told
    refused = _invoke(client)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "no_valid_hallmark"

    assert main(["release", "sweep"]) == 0
    after = _invoke(client)
    if on_stale == "fallback":
        assert after.status_code == 200, after.text
        assert after.json()["hallmark_id"] == first
    else:
        assert after.status_code == 409
        assert after.json()["error"]["code"] == "hallmark_stale"


# --------------------------------------------------------------------------- #
# The CLI
# --------------------------------------------------------------------------- #
def test_the_cli_promotes_invokes_resolves_and_rolls_back(client, stub, capsys):
    from assay.cli import main

    first = _release(client)
    second = _release(client, parameters={"temperature": 0, "max_tokens": 120})

    assert main(["routes", "promote", ROUTE, first, "--reason", "first"]) == 0
    assert (
        main(["routes", "promote", ROUTE, second, "--strategy", "canary", "--weight", "20"])
        == 0
    )
    assert "traffic" in capsys.readouterr().out
    assert (
        main(["routes", "invoke", ROUTE, "--var", "ticket_text=Login loops", "--key", "u1"])
        == 0
    )
    answered = _printed_json(capsys.readouterr().out)
    assert answered["valid"] is True and answered["hallmark_id"] in (first, second)
    assert main(["routes", "resolve", ROUTE, "u1"]) == 0
    assert _printed_json(capsys.readouterr().out)["hallmark_id"] == answered["hallmark_id"]

    assert main(["routes", "promote", ROUTE, second]) == 0
    assert main(["routes", "rollback", ROUTE, "--reason", "test"]) == 0
    assert f"{second} -> {first}" in capsys.readouterr().out
    # Invalid input to the CLI is refused by the same checks as the API.
    assert main(["routes", "invoke", ROUTE, "--vars", '{"ticket_text": ""}']) == 1


# --------------------------------------------------------------------------- #
# Usage per hallmark (docs/gateway.md)
# --------------------------------------------------------------------------- #
def test_usage_per_hallmark_and_per_route_over_http(client, stub, settings, monkeypatch):
    # Priced like a small hosted model, per million tokens, so cost shows.
    monkeypatch.setitem(settings.llm.pricing, "stub-model", {"input": 1.0, "output": 2.0})
    first = _release(client)
    staging = _release(
        client, stage="staging", parameters={"temperature": 0, "max_tokens": 80}
    )
    _promote(client, first)
    _promote(client, staging, strategy="shadow")
    for i in range(3):
        assert _invoke(client, key=f"customer-{i}").status_code == 200

    response = client.get(f"/api/v1/hallmarks/{first}/usage?window=1h")
    assert response.status_code == 200, response.text
    usage = response.json()
    assert (usage["window"], usage["calls"], usage["errors"], usage["shadow_calls"]) == (
        "1h",
        3,
        0,
        0,
    )
    assert usage["cost_usd"] > 0
    assert usage["cost_per_1k_usd"] == pytest.approx(usage["cost_usd"] / 3 * 1000)
    assert usage["latency_p95_ms"] is not None and usage["invalid_output_rate"] == 0.0

    routed = client.get(f"/api/v1/routes/{ROUTE}/usage?window=1h").json()
    rows = {row["hallmark_id"]: row for row in routed["hallmarks"]}
    assert (rows[first]["role"], rows[first]["weight"], rows[first]["calls"]) == (
        "current",
        100.0,
        3,
    )
    # The shadow answered nobody: its calls are counted apart.
    assert (rows[staging]["role"], rows[staging]["calls"], rows[staging]["shadow_calls"]) == (
        "shadow",
        0,
        3,
    )

    assert client.get(f"/api/v1/hallmarks/{first}/usage?window=1w").status_code == 422
    unknown = client.get("/api/v1/hallmarks/hm_" + "0" * 32 + "/usage")
    assert unknown.status_code == 404


def test_the_cli_prints_usage_per_hallmark_and_per_route(client, stub, capsys):
    from assay.cli import main

    first = _release(client)
    _promote(client, first)
    assert _invoke(client).status_code == 200
    capsys.readouterr()

    assert main(["--json", "hallmarks", "usage", first, "--window", "1h"]) == 0
    assert _printed_json(capsys.readouterr().out)["calls"] == 1
    assert main(["routes", "usage", ROUTE]) == 0
    printed = capsys.readouterr().out
    assert f"current   {first}  calls 1" in printed


def test_a_streamed_call_records_its_first_token_and_usage_reports_it(client, stub):
    """The stub streams; invoke times the first chunk and assembles the rest."""
    first = _release(client)
    _promote(client, first)
    stub.inject(hallmark=first, delay_ms=120, chunk_delay_ms=20)

    for i in range(2):
        answered = _invoke(client, key=f"customer-{i}")
        assert answered.status_code == 200, answered.text
        body = answered.json()
        assert body["valid"] is True and body["output"]["priority"] == "p3"
        assert body["usage"]["estimated"] is False  # the stream's usage chunk
        assert body["ttft_ms"] >= 110
        # Five more chunks followed the first, 20 ms apart.
        assert body["latency_ms"] >= body["ttft_ms"] + 80
    _, sent = stub.calls[-1]
    assert (sent["stream"], sent["stream_options"]) == (True, {"include_usage": True})

    usage = client.get(f"/api/v1/hallmarks/{first}/usage?window=1h").json()
    assert usage["ttft_p50_ms"] >= 110
    assert usage["ttft_p95_ms"] >= usage["ttft_p50_ms"]


def test_injected_errors_show_in_the_hallmarks_error_rate(client, stub):
    """A fault on one hallmark breaks its calls, and only its calls."""
    first = _release(client)
    _promote(client, first)
    stub.inject(hallmark=first, error_rate=0.5)

    answers = [_invoke(client, key=f"customer-{i}") for i in range(6)]

    # Every second call fails, deterministically.
    assert [a.status_code for a in answers] == [200, 502, 200, 502, 200, 502]
    assert answers[1].json()["error"]["code"] == "upstream_failed"
    usage = client.get(f"/api/v1/hallmarks/{first}/usage?window=1h").json()
    assert (usage["calls"], usage["errors"], usage["error_rate"]) == (6, 3, 0.5)


# --------------------------------------------------------------------------- #
# The policy's gateway section (docs/gateway.md, Policy)
# --------------------------------------------------------------------------- #
# Assembled at run time: no file holds a string a secret scanner would flag.
AWS_KEY = "AKIA" + "Q7" * 8


def _gateway(client, **gateway):
    """Register ``default`` over HTTP: the decision rules in force, with this
    gateway section."""
    active = client.get("/api/v1/policies").json()["active"]
    rules = {k: v for k, v in active["content"].items() if k != "gateway"}
    response = client.post(
        "/api/v1/policies",
        json={"name": "default", "policy": yaml.safe_dump({**rules, "gateway": gateway})},
    )
    assert response.status_code in (200, 201), response.text
    return response.json()


def _stored_traces() -> str:
    from assay.core.db import get_database

    return json.dumps([dict(row) for row in get_database().query("SELECT * FROM llm_traces")])


def test_a_gateway_only_policy_change_leaves_every_hallmark_serving(client, stub):
    first = _release(client)
    _promote(client, first)
    before = client.get("/api/v1/policies").json()["active"]

    registered = _gateway(client, max_tokens=64, budget={"max_usd": 50})

    after = client.get("/api/v1/policies").json()["active"]
    assert registered["digest"] != before["digest"] == before["decision_digest"]
    assert after["decision_digest"] == before["decision_digest"]
    assert after["gateway"]["max_tokens"] == 64
    verified = client.get(f"/api/v1/hallmarks/{first}/verify").json()
    assert verified["serves"] is True
    [policy] = [d for d in verified["dependencies"] if d["kind"] == "policy"]
    assert policy["holds"] and "only its gateway section differs" in policy["detail"]
    # The sweep re-decides nothing.
    from assay.release.staleness import StalenessEngine

    assert {f.outcome for f in StalenessEngine().sweep(actor="test")} == {"holds"}
    answered = _invoke(client)
    assert answered.status_code == 200, answered.text
    assert answered.json()["hallmark_id"] == first
    assert stub.calls[-1][1]["max_tokens"] == 64


def test_a_route_past_its_budget_is_refused_with_retry_after(
    client, stub, settings, monkeypatch
):
    monkeypatch.setitem(
        settings.llm.pricing, "stub-model", {"input": 1000.0, "output": 1000.0}
    )
    first = _release(client)
    _promote(client, first)
    _gateway(client, budget={"max_usd": 0.01, "period": "day"})

    assert _invoke(client, key="a").status_code == 200
    refused = _invoke(client, key="b")

    assert refused.status_code == 429, refused.text
    assert refused.json()["error"]["code"] == "budget_exceeded"
    assert 0 < int(refused.headers["Retry-After"]) <= 24 * 3600
    assert len(stub.calls) == 1
    budget = client.get(f"/api/v1/routes/{ROUTE}/usage").json()["budget"]
    assert (budget["max_usd"], budget["period"], budget["exhausted"]) == (0.01, "day", True)
    assert budget["spent_usd"] > 0.01


def test_guardrails_mask_and_block_over_http_and_store_nothing_they_caught(client, stub):
    first = _release(client)
    _promote(client, first)
    _gateway(
        client,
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

    masked = _invoke(client, {"ticket_text": "ana@example.com sees a blank page"})
    blocked = _invoke(client, {"ticket_text": f"our key {AWS_KEY} leaked"})

    assert masked.status_code == 200, masked.text
    assert masked.json()["masked"] == {"input": ["email"], "output": []}
    assert "ana@example.com" not in json.dumps(stub.calls[-1][1])
    assert blocked.status_code == 422
    error = blocked.json()["error"]
    assert (error["code"], error["details"]["pattern"], error["details"]["side"]) == (
        "guardrail_blocked",
        "aws_access_key",
        "input",
    )
    assert AWS_KEY not in blocked.text
    assert len(stub.calls) == 1  # the blocked call was never sent
    stored = _stored_traces()
    assert "ana@example.com" not in stored and AWS_KEY not in stored
    usage = client.get(f"/api/v1/hallmarks/{first}/usage?window=1h").json()
    assert (usage["calls"], usage["errors"], usage["blocked"], usage["masked"]) == (2, 0, 1, 1)
