"""Policies over HTTP: register as YAML, read back, and decide under them (docs/artifacts.md)."""

from __future__ import annotations

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

pytestmark = [pytest.mark.integration]

STRICT = """\
# Only f1 changes; every other field takes its default.
thresholds:
  min_f1: 0.95
"""
GOOD = {"f1": 0.70, "roc_auc": 0.90, "precision": 0.7, "recall": 0.7,
        "inference_latency_p95_ms": 10.0}  # fmt: skip


def _register(client, text=STRICT, name="default", **extra):
    return client.post("/api/v1/policies", json={"name": name, "policy": text, **extra})


@pytest.fixture
def candidate(api_client, tmp_path):
    """A version whose recorded metrics clear the test profile's bar."""
    from assay.registry.artifacts import record_model_version
    from assay.registry.factory import get_registry

    path = tmp_path / "model.joblib"
    joblib.dump(LogisticRegression(), path)
    version = get_registry().register("gated", path.as_uri(), metrics=GOOD, algorithm="lr")
    record_model_version(version, path)
    return version


def test_with_nothing_registered_the_profile_is_in_force(api_client, settings):
    body = api_client.get("/api/v1/policies").json()

    assert body["gate_policy"] == "default"
    assert body["policies"] == []
    active = body["active"]
    assert (active["source"], active["name"], active["version"]) == (
        "profile",
        "default",
        None,
    )
    assert active["thresholds"] == settings.approval.model_dump(mode="json")
    assert active["digest"].startswith("sha256:")


def test_a_policy_registers_from_yaml_and_reads_back(api_client):
    response = _register(api_client, description="hold f1 high")

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["name"], body["version"], body["created"], body["in_force"]) == (
        "default",
        1,
        True,
        True,
    )
    assert body["content"]["thresholds"]["min_f1"] == 0.95
    assert body["content"]["thresholds"]["min_roc_auc"] == 0.7  # default filled in
    assert body["description"] == "hold f1 high"

    again = api_client.get("/api/v1/policies/default").json()
    assert again["digest"] == body["digest"]
    assert "min_f1: 0.95" in again["yaml"]
    listing = api_client.get("/api/v1/policies").json()
    assert listing["active"]["source"] == "registered"
    assert [(p["name"], p["versions"]) for p in listing["policies"]] == [("default", 1)]


def test_the_same_policy_reworded_is_the_same_version(api_client):
    first = _register(api_client).json()

    again = _register(api_client, text='{"thresholds": {"min_f1": 0.950}}')

    assert again.status_code == 200
    assert (again.json()["version"], again.json()["digest"]) == (1, first["digest"])


def test_an_older_version_is_not_in_force(api_client):
    _register(api_client)
    _register(api_client, text="thresholds: {min_f1: 0.5}")

    old = api_client.get("/api/v1/policies/default", params={"version": 1}).json()
    new = api_client.get("/api/v1/policies/default").json()

    assert (old["version"], old["in_force"]) == (1, False)
    assert (new["version"], new["in_force"]) == (2, True)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("thresholds: {min_f1: 1.5}", "thresholds.min_f1"),
        ("thresholds: {min_f2: 0.5}", "min_f2"),
        ("comparison: {metric: log_loss}", "comparison.metric"),
        ("thresholds: [", "not valid YAML"),
        ("", "the policy is empty"),
    ],
)
def test_a_malformed_policy_is_refused_and_nothing_is_recorded(api_client, text, reason):
    response = _register(api_client, text=text)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "policy_invalid"
    assert reason in response.json()["error"]["message"]
    assert api_client.get("/api/v1/policies").json()["policies"] == []


def test_a_policy_registers_through_the_artifact_registry_too(api_client):
    response = api_client.post(
        "/api/v1/artifacts/policy",
        json={"name": "strict", "content": {"comparison": {"min_improvement": 0.02}}},
    )

    assert response.status_code == 201, response.text
    assert response.json()["content"]["comparison"] == {
        "metric": "roc_auc",
        "min_improvement": 0.02,
    }
    assert api_client.get("/api/v1/policies/strict").json()["in_force"] is False


def test_an_unknown_policy_is_not_found(api_client):
    response = api_client.get("/api/v1/policies/nowhere")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "artifact_not_found"


def test_a_decision_names_the_profile_policy_it_was_made_under(api_client, candidate):
    active = api_client.get("/api/v1/policies").json()["active"]

    response = api_client.post(
        "/api/v1/models/gated/versions/1/approve", json={"target_stage": "Staging"}
    )

    assert response.status_code == 200, response.text
    decision = response.json()["decision"]
    assert decision["policy"] == {
        "name": "default",
        "version": None,
        "digest": active["digest"],
        "source": "profile",
    }
    assert decision["thresholds"] == active["thresholds"]


def test_a_registered_policy_sets_the_bar_and_the_refusal_names_it(api_client, candidate):
    policy = _register(api_client).json()

    response = api_client.post(
        "/api/v1/models/gated/versions/1/approve", json={"target_stage": "Staging"}
    )

    assert response.status_code == 409
    assert "failed checks: f1" in response.json()["error"]["message"]
    [decision] = api_client.get("/api/v1/models/gated/decisions").json()["decisions"]
    assert decision["policy"] == {
        "name": "default",
        "version": 1,
        "digest": policy["digest"],
        "source": "registered",
    }
    assert decision["thresholds"]["min_f1"] == 0.95


def test_the_gate_preview_shows_the_policy_in_force(api_client, candidate):
    policy = _register(api_client).json()

    preview = api_client.post("/api/v1/models/gated/versions/1/evaluate-gate").json()

    assert preview["policy"]["digest"] == policy["digest"]
    assert preview["approval"]["policy"]["version"] == 1
    assert preview["comparison"]["policy"]["digest"] == policy["digest"]
    assert preview["thresholds"]["min_f1"] == 0.95
    assert preview["approval"]["decision"] == "rejected"


def test_policy_registration_is_audited_with_the_caller(api_client):
    from assay.core.audit import get_audit_log

    body = _register(api_client).json()

    [entry] = get_audit_log().recent(action="artifact.register")
    assert (entry["resource_type"], entry["resource_id"]) == ("policy", "default:1")
    assert entry["detail"]["digest"] == body["digest"]


def test_the_cli_shows_the_policy_in_force(clean_singletons, settings, capsys):
    from assay.cli import main
    from assay.policy.active import active_policy

    assert main(["policies", "show"]) == 0
    out = capsys.readouterr().out

    assert "derived from the profile's approval: block" in out
    assert active_policy().reference.digest in out
    assert "min_f1:" in out


def test_the_cli_registers_the_example_policy_without_changing_the_gate(
    clean_singletons, settings, capsys
):
    from pathlib import Path

    from assay.cli import main
    from assay.policy.active import active_policy

    example = Path(__file__).resolve().parents[2] / "examples/policies/strict.yaml"

    assert main(["artifacts", "register", "policy", "strict", str(example)]) == 0
    assert main(["policies", "show", "strict"]) == 0

    out = capsys.readouterr().out
    assert "registered version 1" in out
    assert "require_manual_approval: true" in out
    assert active_policy().reference.source == "profile"  # "strict" gates nothing
