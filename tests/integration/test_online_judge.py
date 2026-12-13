"""Online evaluation end to end (Phase 6, docs/online.md): real calls through a
prompt route, graded over HTTP by a registered and calibrated judge, read by the
release controller. The judge is the stub upstream's ``stub-judge``: evidence
about the path, not about any judge model."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
import yaml

from assay.core.utils import utcnow
from tests.integration.test_canary_api import (  # noqa: F401
    ROUTE,
    _advance,
    _after_step,
    _calls_on,
    _start,
    client,
    released,
    stub,
)

pytestmark = [pytest.mark.integration]

JUDGE = {"endpoint": "judge", "prompt": "Q: {input}\nA: {output}\nReply as JSON."}
GOOD = '{"summary": "VAT is wrong", "priority": "p3"}'


@pytest.fixture
def judge(settings, stub, client, monkeypatch, tmp_path):  # noqa: F811
    """The judge registered over the API, and the policy naming it."""
    from assay.core.config import InvokeEndpoint

    monkeypatch.setitem(
        settings.invoke.endpoints,
        "judge",
        InvokeEndpoint(base_url=stub.base_url, model="stub-judge", stream=False),
    )
    made = client.post("/api/v1/artifacts/judge", json={"name": "quality", "content": JUDGE})
    assert made.status_code == 201, made.text
    active = client.get("/api/v1/policies").json()["active"]["content"]
    gateway = {
        "slo": {
            "min_calls_per_step": 10,
            "max_invalid_output_rate": 1.0,
            "online_min_scored": 10,
        },
        "online": {"judge": "quality", "sample_rate": 1.0},
    }
    rules = {k: v for k, v in active.items() if k != "gateway"}
    put = client.post(
        "/api/v1/policies",
        json={"name": "default", "policy": yaml.safe_dump({**rules, "gateway": gateway})},
    )
    assert put.status_code in (200, 201), put.text
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": i,
                    "input": f"ticket {i}",
                    "output": GOOD if i % 2 else "no idea",
                    "human": 3 if i % 2 else 0,
                }
            )
            for i in range(40)
        ),
        encoding="utf-8",
    )
    return labels


def _cli(*argv):
    from assay.cli import main

    return main([str(a) for a in argv])


def _score(settings):
    from assay.llmops.online_judge import score_traces

    return score_traces(settings, limit=500)


def test_live_calls_are_graded_only_by_a_calibrated_judge(
    client, released, judge, settings, db, monkeypatch, capsys  # noqa: F811
):
    first, _ = released
    _calls_on(client, first, 3)

    report = _score(settings)
    assert report.scored == 0 and "no calibration" in report.refused["en"]

    assert _cli("judges", "calibrate", "quality", judge, "--locale", "en") == 0
    assert _cli("judges", "status", "quality") == 0
    assert _score(settings).scored == 3
    assert _score(settings).scored == 0  # each call is graded once

    view = client.get(f"/api/v1/routes/{ROUTE}/online").json()
    assert view["grades"][first] == {"graded": 3, "mean": 1.0}
    assert view["judge"]["locales"]["en"]["may_gate"]
    assert not view["judge"]["locales"]["ja"]["may_gate"]
    assert view["drift"]["status"] == "too_few_calls"

    # Another model behind the judge's endpoint is another judge (B05).
    monkeypatch.setattr(settings.invoke.endpoints["judge"], "model", "stub-judge-2")
    _calls_on(client, first, 1)
    assert "model or prompt changed" in _score(settings).refused["en"]


def test_a_canary_the_judge_grades_worse_is_withdrawn(
    client, released, judge, settings, db, stub  # noqa: F811
):
    """Its answers come back, on time and at no more cost: only their quality
    is worse, which no other SLO in this policy sees."""
    from assay.release.controller import CanaryController

    first, second = released
    assert _cli("judges", "calibrate", "quality", judge, "--locale", "en") == 0
    stub.inject(hallmark=second, malformed=True)
    started = _start(client, second, steps=[50], step_seconds=1)
    run = CanaryController().get(started["run"]["id"])
    _calls_on(client, first, 12)
    _calls_on(client, second, 12)
    assert _score(settings).scored == 24
    _after_step(run)

    run = _advance(run.id)

    assert run.status == "withdrawn"
    assert "online quality delta -1.0000" in run.outcome
    assert client.get(f"/api/v1/routes/{ROUTE}").json()["traffic"] == {first: 100.0}


def test_an_unreachable_judge_leaves_calls_to_be_graded_later(
    client, released, judge, settings, db, monkeypatch  # noqa: F811
):
    first, _ = released
    assert _cli("judges", "calibrate", "quality", judge, "--locale", "en") == 0
    _calls_on(client, first, 2)
    endpoint = settings.invoke.endpoints["judge"]
    url = endpoint.base_url
    monkeypatch.setattr(endpoint, "base_url", "http://127.0.0.1:9/v1")
    report = _score(settings)
    assert report.scored == 0 and "could not be reached" in report.error
    monkeypatch.setattr(endpoint, "base_url", url)
    assert _score(settings).scored == 2


def test_drift_on_a_route_raises_one_alert(client, released, db):  # noqa: F811
    from assay.llmops.online_judge import check_drift, route_drift
    from assay.llmops.token_tracking import TraceStore
    from assay.schemas.llm import TokenUsage

    first, _ = released
    now = utcnow()

    def calls(n, days_ago, text):
        for i in range(n):
            trace = TraceStore(db=db).record(
                f"d{days_ago}-{i}",
                "openai_compatible",
                "m",
                TokenUsage(input_tokens=1, output_tokens=1),
                1.0,
                0.0,
                rendered_prompt=text.format(i=i),
                output_text="a fine answer",
                route=ROUTE,
                hallmark_id=first,
                variant="primary",
            )
            at = (now - timedelta(days=days_ago)).isoformat(timespec="milliseconds")
            db.execute(
                "UPDATE llm_traces SET created_at = ? WHERE id = ?",
                (at.replace("+00:00", "Z"), trace.id),
            )

    calls(250, 3, "invoice {i} shows the wrong rate")
    calls(250, 0.5, "invoice {i} shows the wrong rate")
    assert route_drift(ROUTE, db=db, now=now)["status"] == "stable"
    assert check_drift(db=db, now=now) == []

    db.execute(
        "UPDATE llm_traces SET rendered_prompt = ? WHERE request_id LIKE 'd0.5-%'",
        ("請求書の税率が間違っています",),
    )
    assert route_drift(ROUTE, db=db, now=now)["alerts"] == ["input", "language"]
    assert check_drift(db=db, now=now) == [ROUTE]
    check_drift(db=db, now=now)
    [row] = db.query("SELECT COUNT(*) AS n FROM alerts WHERE title LIKE 'LLM drift%'")
    assert row["n"] == 1


def test_the_performance_gate_runs_against_two_configured_endpoints(
    settings, stub, monkeypatch, tmp_path, capsys  # noqa: F811
):
    from assay.core.config import InvokeEndpoint

    for name in ("fast", "slow"):
        monkeypatch.setitem(
            settings.invoke.endpoints,
            name,
            InvokeEndpoint(base_url=stub.base_url, model=f"stub-{name}"),
        )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps({"prompt": f"p {i}"}) for i in range(8)))
    run = ("eval", "performance", "slow", "fast", "--prompts", prompts, "--tolerance", "5")
    assert _cli(*run) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "promote"
    assert _cli("eval", "performance", "nowhere", "fast", "--prompts", prompts) == 2


def test_a_judges_answer_has_a_length_limit(
    client, released, judge, stub, capsys  # noqa: F811
):
    """Found with a real model: at temperature 0 a small one can repeat itself
    without end, and would hold the judge's thread until the timeout."""
    assert _cli("judges", "calibrate", "quality", judge, "--locale", "en") == 0
    asked = [body for _, body in stub.calls if body["model"] == "stub-judge"]
    assert len(asked) == 40
    assert all(0 < body["max_tokens"] <= 400 for body in asked)


def test_a_judge_is_checked_when_it_is_registered(client):  # noqa: F811
    bad = {**JUDGE, "prompt": 'Grade {output}: {"score": 1}'}
    refused = client.post(
        "/api/v1/artifacts/judge", json={"name": "bad-judge", "content": bad}
    )
    assert refused.status_code == 422 and "not a judge" in refused.text
