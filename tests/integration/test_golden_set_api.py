"""Golden sets over HTTP and from the CLI: register, read a split, refuse (docs/artifacts.md)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration]

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/golden_sets/support-triage/manifest.yaml"
)

TRIAGE = {
    "item_schema": {
        "type": "object",
        "properties": {
            "ticket": {"type": "string", "minLength": 1},
            "priority": {"type": "string", "enum": ["p1", "p2", "p3"]},
        },
        "required": ["ticket", "priority"],
    },
    "provenance": {"source": "written for these tests"},
    "licence": "MIT",
    "languages": ["en", "ja"],
    "splits": {
        "eval": [
            {"ticket": f"ticket {n}", "priority": ["p1", "p2", "p3"][n % 3]} for n in range(12)
        ],
        "anchor": [{"ticket": "サーバーが停止しています", "priority": "p1"}],
    },
}


def _register(client, name, content=TRIAGE, **extra):
    return client.post(
        "/api/v1/artifacts/golden_set", json={"name": name, "content": content, **extra}
    )


def test_registering_a_golden_set_returns_split_digests_not_items(api_client):
    response = _register(api_client, "triage-api", description="first cut")

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["kind"], body["version"], body["created"]) == ("golden_set", 1, True)
    splits = body["content"]["splits"]
    assert {split: info["items"] for split, info in splits.items()} == {
        "anchor": 1,
        "eval": 12,
    }
    assert all(info["digest"].startswith("sha256:") for info in splits.values())
    assert "ticket 0" not in response.text
    assert body["metadata"] == {"description": "first cut"}


def test_the_same_items_in_another_order_are_the_same_version(api_client):
    first = _register(api_client, "triage-order").json()
    shuffled = copy.deepcopy(TRIAGE)
    shuffled["splits"]["eval"].reverse()

    again = _register(api_client, "triage-order", content=shuffled)

    assert again.status_code == 200
    assert (again.json()["version"], again.json()["digest"]) == (1, first["digest"])


def test_a_split_reads_back_a_page_at_a_time(api_client):
    record = _register(api_client, "triage-pages").json()
    url = "/api/v1/artifacts/golden_set/triage-pages/versions/1/splits/eval"

    first = api_client.get(url, params={"limit": 5}).json()
    rest = api_client.get(url, params={"offset": 5, "limit": 100}).json()

    assert (first["total"], first["offset"], first["limit"], len(first["items"])) == (
        12,
        0,
        5,
        5,
    )
    assert len(rest["items"]) == 7
    assert first["digest"] == record["content"]["splits"]["eval"]["digest"]
    tickets = sorted(i["ticket"] for i in first["items"] + rest["items"])
    assert tickets == sorted(i["ticket"] for i in TRIAGE["splits"]["eval"])


def test_unicode_items_read_back_unchanged(api_client):
    _register(api_client, "triage-unicode")

    body = api_client.get(
        "/api/v1/artifacts/golden_set/triage-unicode/versions/1/splits/anchor"
    ).json()

    assert body["items"] == [{"ticket": "サーバーが停止しています", "priority": "p1"}]


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("triage-missing/versions/1/splits/calibration", 404, "artifact_not_found"),
        ("nobody/versions/1/splits/eval", 404, "artifact_not_found"),
        ("triage-missing/versions/2/splits/eval", 404, "artifact_not_found"),
        ("triage-missing/versions/1/splits/eval?limit=0", 422, "request_validation_failed"),
        ("triage-missing/versions/1/splits/eval?limit=1001", 422, "request_validation_failed"),
    ],
)
def test_reading_what_is_not_there_says_so(api_client, path, status, code):
    _register(api_client, "triage-missing")

    response = api_client.get(f"/api/v1/artifacts/golden_set/{path}")

    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_a_split_changed_on_disk_is_refused_with_409(api_client):
    from assay.core.storage import build_artifact_store
    from assay.golden.sets import split_key

    record = _register(api_client, "triage-tampered").json()
    key = split_key("triage-tampered", record["content"]["splits"]["eval"]["digest"])
    path = build_artifact_store().local_path(key)
    path.write_bytes(path.read_bytes().replace(b'"p1"', b'"p3"'))

    response = api_client.get(
        "/api/v1/artifacts/golden_set/triage-tampered/versions/1/splits/eval"
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "artifact_conflict"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"licence": "NOASSERTION"}, "licence must be known"),
        ({"splits": {"eval": [{"ticket": "", "priority": "p9"}]}}, "eval[0]/priority"),
        ({"splits": {"holdout": [{"ticket": "x", "priority": "p1"}]}}, "splits.holdout"),
    ],
)
def test_a_malformed_golden_set_is_refused_and_nothing_is_recorded(api_client, change, reason):
    response = _register(api_client, "triage-bad", content={**TRIAGE, **change})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "golden_set_invalid"
    assert reason in response.json()["error"]["message"]
    assert (
        api_client.get("/api/v1/artifacts/golden_set/triage-bad/versions").status_code == 404
    )


def test_a_golden_set_lists_beside_a_prompt(api_client):
    _register(api_client, "triage-listed")
    prompt = {
        "template": "Triage: {{ ticket }}",
        "variables": {"type": "object", "properties": {"ticket": {"type": "string"}}},
        "target_route": "support/triage",
    }
    created = api_client.post(
        "/api/v1/artifacts/prompt", json={"name": "triage", "content": prompt}
    )
    assert created.status_code == 201, created.text

    listing = api_client.get("/api/v1/artifacts").json()

    assert [(a["kind"], a["name"]) for a in listing["artifacts"]] == [
        ("prompt", "triage"),
        ("golden_set", "triage-listed"),
    ]
    assert listing["kinds"] == {"prompt": 1, "golden_set": 1}


def test_registration_is_audited(api_client):
    from assay.core.audit import get_audit_log

    body = _register(api_client, "triage-audit").json()

    [entry] = get_audit_log().recent(action="artifact.register")
    assert (entry["resource_type"], entry["resource_id"]) == ("golden_set", "triage-audit:1")
    assert entry["detail"]["digest"] == body["digest"]


def test_the_cli_registers_the_example_golden_set_once(clean_singletons, settings, capsys):
    from assay.cli import main
    from assay.golden.sets import read_split
    from assay.registry.artifacts import ArtifactRepository

    args = ["artifacts", "register", "golden_set", "support-triage", str(EXAMPLE)]

    assert main(args) == 0
    assert main(args) == 0  # unchanged: the same version

    assert "unchanged; already version 1" in capsys.readouterr().out
    [record] = ArtifactRepository().versions("golden_set", "support-triage")
    assert record.author == "cli"
    assert len(read_split(record, "calibration")) == 5
