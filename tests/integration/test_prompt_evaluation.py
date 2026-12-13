"""Measured quality in a prompt's hallmark (Phase 4, docs/evaluation.md): a
version is evaluated against the one its route serves, and the decision reads
the stored answers. A scripted upstream answers each version differently, so
the versions' true quality is the test's to set."""

from __future__ import annotations

import json

import pytest
import yaml

from tests.integration.test_canary_api import (  # noqa: F401
    GOLDEN,
    PROMPT,
    ROUTE,
    client,
    stub,
)

pytestmark = [pytest.mark.integration]

TEMPLATE = PROMPT["template"]
N = 40


@pytest.fixture
def golden(client):  # noqa: F811
    """40 tickets that name their own priority, so an answer can be right."""
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    manifest = load_manifest(GOLDEN)
    manifest["splits"]["eval"] = [
        {
            "id": f"t-{300 + i}",
            "language": "en",
            "input": {"ticket_text": f"Case {i}: the export is broken, level p{i % 3 + 1}."},
            "expected": {"priority": f"p{i % 3 + 1}"},
        }
        for i in range(N)
    ]
    register_artifact(ArtifactRepository(), "golden_set", "triage-forty", manifest)


@pytest.fixture
def upstream(monkeypatch):
    """Right for every prompt, except: "Guess" is wrong on every second ticket."""
    import re

    from assay.gateway.contract import Reply
    from assay.gateway.direct import DirectGateway
    from assay.schemas.llm import TokenUsage

    calls = []

    def complete(self, call):
        text = call.rendered.prompt
        calls.append(text)
        case = int(re.search(r"Case (\d+)", text)[1])
        level = re.search(r"level (p\d)", text)[1]
        wrong = "Guess" in text and case % 2
        answer = {"summary": "s", "priority": "p9" if wrong else level}
        return Reply(json.dumps(answer), TokenUsage(), call.endpoint.model, 1.0)

    monkeypatch.setattr(DirectGateway, "complete", complete)
    return calls


def _policy(client, **evaluation):  # noqa: F811
    active = client.get("/api/v1/policies").json()["active"]["content"]
    prompts = {**active["prompts"], "evaluation": evaluation}
    body = {"name": "default", "policy": yaml.safe_dump({**active, "prompts": prompts})}
    made = client.post("/api/v1/policies", json=body)
    assert made.status_code in (200, 201), made.text


def _register(client, template):  # noqa: F811
    made = client.post(
        "/api/v1/artifacts/prompt",
        json={"name": "support-summary", "content": {**PROMPT, "template": template}},
    )
    assert made.status_code == 201, made.text
    return made.json()["version"]


def _request(client, version, stage="production"):  # noqa: F811
    return client.post(
        "/api/v1/hallmarks",
        json={
            "kind": "prompt",
            "name": "support-summary",
            "version": version,
            "stage": stage,
            "golden_set": "triage-forty",
        },
    )


def _evaluate(client, version):  # noqa: F811
    made = client.post(
        f"/api/v1/artifacts/prompt/support-summary/versions/{version}/evaluate",
        json={"golden_set": "triage-forty"},
    )
    assert made.status_code == 202, made.text
    job = client.get(made.json()["poll"]).json()
    return job.get("job", job)


def _quality(client, hallmark_id):  # noqa: F811
    record = client.get(f"/api/v1/hallmarks/{hallmark_id}").json()
    record = record.get("hallmark", record)
    return next(c for c in record["checks"] if c["name"] == "golden_quality")


@pytest.fixture
def serving(client, golden, upstream, settings):  # noqa: F811
    """The route serves a first version, which had nothing to beat."""
    settings.jobs.inline = True
    _policy(client, rule="non_inferiority", margin=0.05)
    first = _request(client, _register(client, TEMPLATE))
    assert first.status_code == 201, first.text
    assert "nothing serves" in _quality(client, first.json()["id"])["detail"]
    moved = client.post(
        f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": first.json()["id"]}
    )
    assert moved.status_code == 200, moved.text
    return first.json()["id"]


def test_a_version_with_no_evaluation_is_refused_and_told_how_to_get_one(
    client, serving  # noqa: F811
):
    version = _register(client, "Be brief. " + TEMPLATE)
    refused = _request(client, version)
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "evidence_missing"
    assert f"assay eval prompt support-summary {version}" in refused.text
    # Staging is where a version is tried: it needs no evaluation.
    assert _request(client, version, stage="staging").status_code == 201


def test_a_worse_version_is_refused_on_its_measured_answers(client, serving):  # noqa: F811
    version = _register(client, "Guess. " + TEMPLATE)
    assert _evaluate(client, version)["status"] == "succeeded"
    refused = _request(client, version)
    assert refused.status_code in (409, 422), refused.text
    assert "golden_quality" in refused.text and "evidence_missing" not in refused.text


def test_an_equal_version_is_granted_and_the_decision_reuses_the_answers(
    client, serving, upstream, db  # noqa: F811
):
    version = _register(client, "Be brief. " + TEMPLATE)
    assert _evaluate(client, version)["status"] == "succeeded"
    assert len(upstream) == 2 * N
    granted = _request(client, version)
    assert granted.status_code == 201, granted.text
    assert len(upstream) == 2 * N  # deciding calls no model
    check = _quality(client, granted.json()["id"])
    assert check["passed"] and check["observed"]["items"] == N
    assert check["observed"]["candidate_mean"] == 1.0

    # Another policy re-reads the same evidence, after the version took over.
    client.post(f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": granted.json()["id"]})
    _policy(client, rule="superiority", min_effect=0.1)
    from assay.release.decisions import get_decision_service
    from assay.release.hallmarks import get_hallmark_store

    record = get_hallmark_store().get(granted.json()["id"])
    again = get_decision_service().redecide(record, actor="test", dry_run=True)
    assert again.outcome == "stale" and "golden_quality" in again.detail
    assert len(upstream) == 2 * N


def test_edited_evidence_decides_nothing(client, serving, db):  # noqa: F811
    """The answers are named by their digest: a worse version cannot be made to
    look better by editing them."""
    version = _register(client, "Guess. " + TEMPLATE)
    _evaluate(client, version)
    db.execute("UPDATE prompt_evaluations SET content = replace(content, 'p9', 'p2')")
    refused = _request(client, version)
    assert refused.status_code == 422 and "no longer matches its digest" in refused.text


def test_a_prompt_that_quotes_the_eval_items_is_refused(client, serving):  # noqa: F811
    version = _register(
        client, "Example: Case 4: the export is broken, level p2.\n" + TEMPLATE
    )
    _evaluate(client, version)
    refused = _request(client, version)
    assert refused.status_code != 201 and "contains eval items: t-304" in refused.text


def test_a_failed_call_stores_no_evaluation(client, serving, db, monkeypatch):  # noqa: F811
    from assay.core.exceptions import UpstreamError
    from assay.gateway.direct import DirectGateway

    def down(self, call):
        raise UpstreamError("endpoint 'stub' answered HTTP 500")

    monkeypatch.setattr(DirectGateway, "complete", down)
    assert _evaluate(client, _register(client, "Be brief. " + TEMPLATE))["status"] == "failed"
    assert db.query("SELECT id FROM prompt_evaluations") == []


def test_policies_without_the_rule_keep_their_digests():
    from assay.policy.spec import Policy

    assert "evaluation" not in Policy().content()["prompts"]
    assert "evaluation" not in Policy().decision_content()["prompts"]
