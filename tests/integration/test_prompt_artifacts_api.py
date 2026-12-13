"""Prompt versions over HTTP: register, re-register, render, refuse (docs/artifacts.md)."""

from __future__ import annotations

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

pytestmark = [pytest.mark.integration]

SUMMARY = {
    "template": "Summarise this ticket in one line: {{ ticket }}",
    "system": "You are a support triage assistant.",
    "variables": {
        "type": "object",
        "properties": {"ticket": {"type": "string", "minLength": 1}},
        "required": ["ticket"],
    },
    "output_schema": {"type": "object", "required": ["summary"]},
    "parameters": {"temperature": 0, "max_tokens": 120},
    "target_route": "support/summary",
}


def _register(client, content=SUMMARY, name="support-summary", **extra):
    return client.post(
        "/api/v1/artifacts/prompt", json={"name": name, "content": content, **extra}
    )


def test_registering_a_prompt_returns_its_version_and_digest(api_client):
    response = _register(api_client, description="first cut")

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["kind"], body["name"], body["version"], body["created"]) == (
        "prompt",
        "support-summary",
        1,
        True,
    )
    assert body["digest"].startswith("sha256:")
    assert body["content"]["parameters"] == {"temperature": 0, "max_tokens": 120}
    assert body["metadata"] == {"description": "first cut"}


def test_unchanged_content_returns_the_existing_version_with_200(api_client):
    first = _register(api_client).json()
    reordered = dict(reversed(list(SUMMARY.items())))

    again = _register(api_client, content=reordered)

    assert again.status_code == 200
    assert (again.json()["version"], again.json()["created"]) == (1, False)
    assert again.json()["digest"] == first["digest"]


def test_changed_content_is_the_next_version(api_client):
    _register(api_client)
    changed = {**SUMMARY, "parameters": {"temperature": 0.2, "max_tokens": 120}}

    response = _register(api_client, content=changed)

    assert response.status_code == 201
    assert response.json()["version"] == 2
    versions = api_client.get("/api/v1/artifacts/prompt/support-summary/versions").json()
    assert [v["version"] for v in versions["versions"]] == [1, 2]


def test_a_malformed_prompt_is_refused_with_every_reason(api_client):
    bad = {**SUMMARY, "template": "{{ ticket.__class__ }} {{ account }}"}

    response = _register(api_client, content=bad)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "prompt_invalid"
    assert "attributes starting with '_'" in error["message"]
    assert (
        api_client.get("/api/v1/artifacts/prompt/support-summary/versions").status_code == 404
    )


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("model", "registered by training or upload"),
        ("judge", "not a judge"),
        ("endpoint_config", "Phase 7"),
        ("hallmark", "unknown artifact kind"),
    ],
)
def test_kinds_that_cannot_be_registered_here_say_why(api_client, kind, reason):
    response = api_client.post(
        f"/api/v1/artifacts/{kind}", json={"name": "x-name", "content": {}}
    )
    assert response.status_code == 422
    assert reason in response.json()["error"]["message"]


def test_a_prompt_version_renders_without_invoking_a_model(api_client):
    _register(api_client)

    response = api_client.post(
        "/api/v1/artifacts/prompt/support-summary/versions/1/render",
        json={"variables": {"ticket": "Printer is on fire"}},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prompt"] == "Summarise this ticket in one line: Printer is on fire"
    assert body["system"] == "You are a support triage assistant."
    assert body["target_route"] == "support/summary"
    assert body["parameters"] == {"temperature": 0, "max_tokens": 120}


def test_rendering_with_variables_the_schema_refuses_is_a_422(api_client):
    _register(api_client)

    response = api_client.post(
        "/api/v1/artifacts/prompt/support-summary/versions/1/render",
        json={"variables": {"ticket": ""}},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "prompt_render_failed"


def test_a_prompt_and_a_model_list_side_by_side(api_client, tmp_path):
    path = tmp_path / "m.joblib"
    joblib.dump(LogisticRegression(), path)
    upload = api_client.post(
        "/api/v1/models/side-by-side/upload",
        content=path.read_bytes(),
        headers={"X-File-Name": "m.joblib"},
    )
    assert upload.status_code == 200, upload.text
    _register(api_client)

    listing = api_client.get("/api/v1/artifacts").json()

    assert [(a["kind"], a["name"], a["version"]) for a in listing["artifacts"]] == [
        ("model", "side-by-side", 1),
        ("prompt", "support-summary", 1),
    ]
    assert all(a["status"] == "recorded" for a in listing["artifacts"])


def test_registration_is_audited_with_the_caller(api_client):
    from assay.core.audit import get_audit_log

    body = _register(api_client).json()

    [entry] = get_audit_log().recent(action="artifact.register")
    assert entry["resource_type"] == "prompt"
    assert entry["resource_id"] == "support-summary:1"
    assert entry["detail"]["digest"] == body["digest"]


def test_the_cli_registers_a_prompt_file_once(clean_singletons, settings, capsys):
    from pathlib import Path

    from assay.cli import main
    from assay.registry.artifacts import ArtifactRepository

    example = Path(__file__).resolve().parents[2] / "examples/prompts/support-summary.yaml"
    args = ["artifacts", "register", "prompt", "support-summary", str(example)]

    assert main(args) == 0
    assert main(args) == 0  # unchanged: the same version

    assert "unchanged; already version 1" in capsys.readouterr().out
    [record] = ArtifactRepository().versions("prompt", "support-summary")
    assert record.author == "cli"
