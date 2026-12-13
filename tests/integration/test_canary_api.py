"""The release controller over HTTP and the CLI, against the stub upstream
(Phase 3, docs/gateway.md, The release controller).

A canary is stepped 10% -> 50% -> 100% through real calls, and withdrawn when
the stub injects errors into its calls or inflates their token counts. Steps
last a second here; between them the test advances the run the way the job
runner's heartbeat does.
"""

from __future__ import annotations

import time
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
    from assay.llmops.stub_upstream import StubUpstream

    with StubUpstream(port=0) as server:
        monkeypatch.setattr(settings.invoke.endpoints["stub"], "base_url", server.base_url)
        yield server


@pytest.fixture
def client(api_client, stub):
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    register_artifact(
        ArtifactRepository(), "golden_set", "support-triage", load_manifest(GOLDEN)
    )
    return api_client


@pytest.fixture
def released(client):
    """Two prompt versions with production hallmarks; the first serves."""
    first = _release(client)
    second = _release(client, parameters={"temperature": 0, "max_tokens": 120})
    promoted = client.post(f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": first})
    assert promoted.status_code == 200, promoted.text
    return first, second


def _release(client, **changes):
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
            "stage": "production",
            "golden_set": "support-triage",
        },
    )
    assert granted.status_code == 201 and granted.json()["status"] == "valid", granted.text
    return granted.json()["id"]


def _slo(client, **slo):
    """Register ``default`` over HTTP: the decision rules in force, with these
    SLOs -- a gateway-only change, so every hallmark keeps serving."""
    active = client.get("/api/v1/policies").json()["active"]
    rules = {k: v for k, v in active["content"].items() if k != "gateway"}
    response = client.post(
        "/api/v1/policies",
        json={"name": "default", "policy": yaml.safe_dump({**rules, "gateway": {"slo": slo}})},
    )
    assert response.status_code in (200, 201), response.text


def _start(client, hallmark_id, **body):
    response = client.post(
        f"/api/v1/routes/{ROUTE}/canary", json={"hallmark_id": hallmark_id, **body}
    )
    assert response.status_code == 201, response.text
    return response.json()


def _route(client):
    return client.get(f"/api/v1/routes/{ROUTE}?history=50").json()


def _keys(traffic, hallmark_id, n):
    """``n`` split keys that land on ``hallmark_id`` under ``traffic``."""
    from assay.release.invoke import pick

    keys = (f"caller-{i}" for i in range(10_000))
    return [k for k in keys if pick(traffic, ROUTE, k) == hallmark_id][:n]


def _calls_on(client, hallmark_id, n):
    """``n`` calls whose keys land on ``hallmark_id``; their responses."""
    traffic = _route(client)["traffic"]
    return [
        client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": TICKET, "key": key})
        for key in _keys(traffic, hallmark_id, n)
    ]


def _advance(run_id):
    """What the job runner's heartbeat does for every running run."""
    from assay.release.controller import CanaryController

    return CanaryController().advance(run_id)


def _after_step(run):
    """Wait until the run's current step has had its time."""
    from assay.core.utils import parse_iso, utcnow

    ends = parse_iso(run.view()["step_ends_at"])
    time.sleep(max(0.0, (ends - utcnow()).total_seconds()) + 0.05)


# --------------------------------------------------------------------------- #
# The gate: 10% -> 50% -> 100%, and withdrawn on injected breaches
# --------------------------------------------------------------------------- #
def test_a_canary_steps_10_50_100_through_the_stub_and_settles(client, released):
    from assay.release.controller import CanaryController

    first, second = released
    _slo(client, min_calls_per_step=5)

    started = _start(client, second, steps=[10, 50, 100], step_seconds=1, reason="new tone")
    assert started["route"]["traffic"] == {first: 90.0, second: 10.0}
    run = CanaryController().get(started["run"]["id"])

    for share in (10.0, 50.0, 100.0):
        assert _route(client)["traffic"][second] == share
        answers = _calls_on(client, second, 5)
        assert [a.json()["hallmark_id"] for a in answers] == [second] * 5
        _after_step(run)
        run = _advance(run.id)

    assert run.status == "settled", run.outcome
    route = _route(client)
    assert (route["current"], route["previous"], route["traffic"]) == (
        second,
        first,
        {second: 100.0},
    )
    [listed] = client.get(f"/api/v1/routes/{ROUTE}/canaries").json()["runs"]
    assert [s["weight"] for s in listed["results"]] == [10.0, 50.0, 100.0]
    assert [s["outcome"] for s in listed["results"]] == ["held", "held", "held"]
    assert all(s["calls"] == 5 and s["errors"] == 0 for s in listed["results"])
    assert listed["requested_by"] and listed["reason"] == "new tone"
    actions = [c["action"] for c in reversed(route["history"])]
    assert actions[-4:] == ["traffic", "traffic", "traffic", "promote"]


def test_an_injected_error_rate_withdraws_the_canary_at_its_first_step(client, released, stub):
    first, second = released
    _slo(client, min_calls_per_step=6)
    stub.inject(hallmark=second, error_rate=0.5)

    started = _start(client, second, steps=[10, 50, 100], step_seconds=300)
    answers = _calls_on(client, second, 6)
    assert sorted(a.status_code for a in answers) == [200, 200, 200, 502, 502, 502]

    # No need to wait out the five minutes: six calls are enough to judge.
    run = _advance(started["run"]["id"])

    assert run.status == "withdrawn"
    route = _route(client)
    assert route["traffic"] == {first: 100.0} and route["current"] == first
    latest = route["history"][0]
    assert latest["action"] == "rollback"
    assert "error rate 50.0%, over the 5.0% allowed, over 6 calls" in latest["reason"]
    # The canary never had more than its first share, and serves no one now.
    assert max(c["traffic"].get(second, 0.0) for c in route["history"]) == 10.0
    assert {a.json()["hallmark_id"] for a in _calls_on(client, first, 3)} == {first}


def test_an_injected_cost_breach_withdraws_the_canary(
    client, released, stub, settings, monkeypatch
):
    first, second = released
    monkeypatch.setitem(settings.llm.pricing, "stub-model", {"input": 10.0, "output": 10.0})
    _slo(client, min_calls_per_step=5, max_cost_per_1k_usd=5.0)
    # The canary's calls come back with a hundred times the tokens.
    stub.inject(hallmark=second, usage_scale=100)

    started = _start(client, second, steps=[10, 50, 100], step_seconds=300)
    _calls_on(client, first, 5)
    assert all(a.status_code == 200 for a in _calls_on(client, second, 5))
    run = _advance(started["run"]["id"])

    assert run.status == "withdrawn"
    [breach] = run.results[-1].breaches
    assert breach["slo"] == "max_cost_per_1k_usd" and breach["observed"] > 5.0
    assert "cost per 1,000 calls" in _route(client)["history"][0]["reason"]
    # It was the canary's cost, not the route's: the current hallmark is cheap.
    usage = client.get(f"/api/v1/hallmarks/{first}/usage?window=1h").json()
    assert 0 < usage["cost_per_1k_usd"] < 5.0


# --------------------------------------------------------------------------- #
# The API's contract
# --------------------------------------------------------------------------- #
def test_one_run_at_a_time_and_cancel_leaves_the_route_as_it_was(client, released):
    first, second = released
    started = _start(client, second, steps=[25], step_seconds=60)
    assert started["run"]["steps"] == [25.0, 100.0]
    assert (started["run"]["step"], started["run"]["of"]) == (1, 2)

    again = client.post(f"/api/v1/routes/{ROUTE}/canary", json={"hallmark_id": second})
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "canary_running"
    # The list says what the running canary is judged by: the policy's defaults here.
    slo = client.get(f"/api/v1/routes/{ROUTE}/canaries").json()["slo"]
    assert (slo["max_error_rate"], slo["min_calls_per_step"]) == (0.05, 20)

    cancelled = client.post(f"/api/v1/routes/{ROUTE}/canary/cancel", json={"reason": "later"})
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["run"]["status"] == "cancelled"
    assert cancelled.json()["route"]["traffic"] == {first: 75.0, second: 25.0}
    assert client.get(f"/api/v1/routes/{ROUTE}/canaries").json()["slo"] is None

    none = client.post(f"/api/v1/routes/{ROUTE}/canary/cancel")
    assert none.status_code == 404
    assert none.json()["error"]["code"] == "canary_not_found"


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"steps": [50, 10]}, 409, "promotion_refused"),
        ({"steps": [10, 120]}, 409, "promotion_refused"),
        ({"step_seconds": 0}, 422, None),
        ({"steps": []}, 422, None),
        ({"wait": 5}, 422, None),
    ],
)
def test_a_malformed_canary_is_refused(client, released, body, status, code):
    _, second = released
    response = client.post(
        f"/api/v1/routes/{ROUTE}/canary", json={"hallmark_id": second, **body}
    )
    assert response.status_code == status, response.text
    if code:
        assert response.json()["error"]["code"] == code
    assert client.get(f"/api/v1/routes/{ROUTE}/canaries").json()["runs"] == []


def test_a_hallmark_for_another_route_or_the_current_one_takes_no_canary(client, released):
    first, _ = released
    current = client.post(f"/api/v1/routes/{ROUTE}/canary", json={"hallmark_id": first})
    assert current.status_code == 409
    assert "already serves route" in current.json()["error"]["message"]
    elsewhere = client.post("/api/v1/routes/other/route/canary", json={"hallmark_id": first})
    assert elsewhere.status_code == 409
    assert client.get("/api/v1/routes/no/such/route/canaries").status_code == 404


def test_starting_or_cancelling_a_canary_is_an_engineer_write():
    from assay.api.security import required_role

    for path in (f"/api/v1/routes/{ROUTE}/canary", f"/api/v1/routes/{ROUTE}/canary/cancel"):
        assert required_role("POST", path) == "engineer"
    assert required_role("GET", f"/api/v1/routes/{ROUTE}/canaries") == "viewer"


# --------------------------------------------------------------------------- #
# The CLI
# --------------------------------------------------------------------------- #
def test_the_cli_refuses_steps_that_are_not_shares(client, released, capsys):
    from assay.cli import main

    _, second = released
    with pytest.raises(SystemExit) as exited:
        main(["routes", "canary", ROUTE, second, "--steps", "10,half"])
    assert exited.value.code == 2  # a usage error, not a traceback
    assert "shares such as 10,50,100, not '10,half'" in capsys.readouterr().err
    assert client.get(f"/api/v1/routes/{ROUTE}/canaries").json()["runs"] == []


def test_the_cli_starts_lists_and_cancels_a_canary(client, released, capsys):
    from assay.cli import main

    first, second = released

    assert (
        main(
            [
                "routes",
                "canary",
                ROUTE,
                second,
                "--steps",
                "10,50",
                "--step-seconds",
                "60",
                "--detach",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "10% -> 50% -> 100%" in out and "step 1 of 3 (10%): started" in out

    assert main(["routes", "canaries", ROUTE]) == 0
    assert "running" in capsys.readouterr().out

    assert main(["routes", "canary-cancel", ROUTE, "--reason", "by hand"]) == 0
    assert "cancelled by cli at step 1 of 3 (10%) (by hand)" in capsys.readouterr().out
    assert _route(client)["traffic"] == {first: 90.0, second: 10.0}


def test_the_cli_runs_a_canary_in_the_foreground_until_it_ends(
    client, released, stub, monkeypatch, capsys
):
    from assay.cli import main

    first, second = released
    _slo(client, min_calls_per_step=4)
    stub.inject(hallmark=second, error_rate=1.0)
    keys = _keys({first: 90.0, second: 10.0}, second, 4)

    # Each wait in the loop is when the canary's callers arrive.
    def calls_arrive(seconds):
        for key in keys:
            client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": TICKET, "key": key})

    monkeypatch.setattr(time, "sleep", calls_arrive)
    code = main(["routes", "canary", ROUTE, second, "--steps", "10", "--step-seconds", "30"])

    out = capsys.readouterr().out
    assert code == 3
    assert "step 1 of 2 (10%): broke" in out and "withdrawn at step 1 of 2 (10%)" in out
    assert _route(client)["traffic"] == {first: 100.0}
