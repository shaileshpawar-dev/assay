"""Hallmarks over HTTP (docs/hallmarks.md, API).

Reads are open to viewers, and a hallmark can be verified outside Assay with
nothing but ``GET /api/v1/hallmarks/keys`` and the hallmark's ``signed_body``.
"""

from __future__ import annotations

import base64

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


@pytest.fixture
def hallmark(api_client):
    """A valid hallmark for a registered prompt, issued under the policy in force."""
    from assay.policy.active import active_policy
    from assay.registry.artifacts import ArtifactRepository
    from assay.release.hallmarks import (
        ArtifactRef,
        HallmarkDraft,
        Scope,
        get_hallmark_store,
        new_hallmark_id,
    )

    record, _ = ArtifactRepository().register(
        "prompt", "support-summary", {"template": "Summarise {{t}}"}
    )
    draft = HallmarkDraft(
        id=new_hallmark_id(),
        artifact=ArtifactRef(
            kind="prompt", name=record.name, version=record.version, digest=record.digest
        ),
        scope=Scope(route="support/summary", stage="production"),
        policy=active_policy().reference,
        requested_by="alice",
    )
    return get_hallmark_store().issue(draft)


def test_hallmarks_are_listed_and_shown(api_client, hallmark):
    listed = api_client.get("/api/v1/hallmarks").json()
    assert listed["count"] == 1
    [item] = listed["hallmarks"]
    assert item["id"] == hallmark.id and item["status"] == "valid"
    assert item["forced"] is False and item["signed_body"].startswith("{")

    shown = api_client.get(f"/api/v1/hallmarks/{hallmark.id}").json()
    assert {(d["kind"], d["binding"]) for d in shown["dependencies"]} == {
        ("prompt", "exact"),
        ("policy", "current"),
    }

    assert api_client.get("/api/v1/hallmarks?route=elsewhere").json()["count"] == 0
    assert api_client.get("/api/v1/hallmarks?status=stale").json()["count"] == 0
    assert api_client.get("/api/v1/hallmarks?status=bogus").status_code == 422


def test_hallmarks_are_filtered_by_version(api_client, hallmark):
    """The console asks which hallmarks one version holds (versionHallmarks)."""
    name = hallmark.artifact.name
    one = api_client.get(f"/api/v1/hallmarks?kind=prompt&name={name}&version=1").json()
    assert [h["id"] for h in one["hallmarks"]] == [hallmark.id]
    assert api_client.get(f"/api/v1/hallmarks?name={name}&version=2").json()["count"] == 0
    assert api_client.get("/api/v1/hallmarks?version=0").status_code == 422


def test_a_hallmark_verifies_over_http(api_client, hallmark):
    body = api_client.get(f"/api/v1/hallmarks/{hallmark.id}/verify").json()
    assert body["serves"] is True
    assert body["signature_valid"] and body["record_consistent"] and body["dependencies_hold"]
    assert body["failures"] == []


def test_a_hallmark_verifies_outside_assay(api_client, hallmark):
    """Only the published key and the signed text: no Assay code involved."""
    keys = api_client.get("/api/v1/hallmarks/keys").json()
    assert keys["algorithm"] == "ed25519"
    item = api_client.get(f"/api/v1/hallmarks/{hallmark.id}").json()
    [key] = [k for k in keys["keys"] if k["key_id"] == item["key_id"]]

    public = Ed25519PublicKey.from_public_bytes(base64.b64decode(key["public_key"]))
    message = b"assay/hallmark/v1\n" + item["signed_body"].encode("utf-8")
    public.verify(base64.b64decode(item["signature"]), message)  # raises if not
    with pytest.raises(InvalidSignature):
        public.verify(base64.b64decode(item["signature"]), message.replace(b"alice", b"mallo"))


def test_an_edited_record_does_not_serve(api_client, hallmark, db):
    db.execute("UPDATE hallmarks SET route = 'elsewhere' WHERE id = ?", (hallmark.id,))
    body = api_client.get(f"/api/v1/hallmarks/{hallmark.id}/verify").json()
    assert body["signature_valid"] is True
    assert body["record_consistent"] is False and body["serves"] is False


def test_a_hallmark_whose_artifact_was_edited_does_not_serve(api_client, hallmark, db):
    db.execute("UPDATE artifacts SET content = '{\"template\":\"x\"}' WHERE kind = 'prompt'")
    body = api_client.get(f"/api/v1/hallmarks/{hallmark.id}/verify").json()
    assert body["signature_valid"] is True and body["serves"] is False
    assert any("it was edited" in f for f in body["failures"])


def test_an_unknown_hallmark_is_not_found(api_client):
    response = api_client.get("/api/v1/hallmarks/hm_missing")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "hallmark_not_found"
    assert api_client.get("/api/v1/hallmarks/hm_missing/verify").status_code == 404


def test_hallmark_reads_are_open_to_viewers():
    from assay.api.security import required_role

    for path in (
        "/api/v1/hallmarks",
        "/api/v1/hallmarks/keys",
        "/api/v1/hallmarks/hm_1",
        "/api/v1/hallmarks/hm_1/verify",
    ):
        assert required_role("GET", path) == "viewer"


def test_the_keys_listing_holds_no_private_material(api_client, hallmark):
    text = api_client.get("/api/v1/hallmarks/keys").text
    assert "PRIVATE" not in text and "BEGIN" not in text


# --------------------------------------------------------------------------- #
# The same reads on the command line
# --------------------------------------------------------------------------- #
def test_the_cli_lists_shows_and_verifies(hallmark, db, capsys):
    from assay.cli import main

    assert main(["hallmarks", "list"]) == 0
    assert hallmark.id in capsys.readouterr().out

    assert main(["hallmarks", "show", hallmark.id]) == 0
    shown = capsys.readouterr().out
    assert "depends on prompt support-summary v1 (exact)" in shown

    assert main(["hallmarks", "verify", hallmark.id]) == 0
    assert "SERVES" in capsys.readouterr().out

    db.execute("UPDATE hallmarks SET stage = 'staging' WHERE id = ?", (hallmark.id,))
    assert main(["hallmarks", "verify", hallmark.id]) == 1
    out = capsys.readouterr().out
    assert "record INCONSISTENT" in out and "DOES NOT SERVE" in out

    assert main(["hallmarks", "show", "hm_missing"]) == 1
    assert "hallmark_not_found" in capsys.readouterr().err


def test_the_cli_rotates_the_key_and_old_hallmarks_still_verify(
    clean_singletons, settings, tmp_path, capsys
):
    from assay.cli import main
    from assay.core.audit import get_audit_log
    from assay.core.signing import Keyring, set_keyring

    release = settings.release.model_copy(update={"signing_key_path": tmp_path / "k.pem"})
    set_keyring(Keyring(settings.model_copy(update={"release": release})))
    assert main(["keys", "show"]) == 0
    assert "no signing key yet" in capsys.readouterr().out

    from assay.policy.active import active_policy
    from assay.registry.artifacts import ArtifactRepository
    from assay.release.hallmarks import (
        ArtifactRef,
        HallmarkDraft,
        Scope,
        get_hallmark_store,
        new_hallmark_id,
    )

    record, _ = ArtifactRepository().register("prompt", "rotating", {"template": "x"})
    old = get_hallmark_store().issue(
        HallmarkDraft(
            id=new_hallmark_id(),
            artifact=ArtifactRef(
                kind="prompt", name=record.name, version=1, digest=record.digest
            ),
            scope=Scope(route="r1", stage="staging"),
            policy=active_policy().reference,
            requested_by="alice",
        )
    )
    assert main(["keys", "rotate"]) == 0
    assert f"{old.key_id} stays trusted" in capsys.readouterr().out
    [event] = get_audit_log().recent(action="signing_key.rotate")
    assert event["detail"] == {"previous_key_id": old.key_id}

    assert main(["keys", "show"]) == 0
    listed = capsys.readouterr().out
    assert f"{old.key_id}  trusted" in listed and "signing" in listed
    assert main(["hallmarks", "verify", old.id]) == 0


# --------------------------------------------------------------------------- #
# Requesting and deciding over HTTP
# --------------------------------------------------------------------------- #
ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


def _prompt_content() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))


def _register_golden_set() -> None:
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    manifest = load_manifest(ROOT / "examples/golden_sets/support-triage/manifest.yaml")
    register_artifact(ArtifactRepository(), "golden_set", "support-triage", manifest)


def _request(version: int = 1, **extra) -> dict:
    return {"kind": "prompt", "name": "support-summary", "version": version, **extra}


def test_a_request_is_granted_refused_or_missing_evidence(api_client):
    created = api_client.post(
        "/api/v1/artifacts/prompt",
        json={"name": "support-summary", "content": _prompt_content()},
    )
    assert created.status_code == 201
    _register_golden_set()

    granted = api_client.post("/api/v1/hallmarks", json=_request(golden_set="support-triage"))
    assert granted.status_code == 201
    assert granted.json()["status"] == "valid" and granted.json()["signed_body"]

    missing = api_client.post("/api/v1/hallmarks", json=_request())
    assert missing.status_code == 422
    assert missing.json()["error"]["code"] == "evidence_missing"

    refused = api_client.post(
        "/api/v1/hallmarks",
        json=_request(golden_set="support-triage", route="billing/summary"),
    )
    assert refused.status_code == 409
    error = refused.json()["error"]
    assert error["code"] == "hallmark_refused"
    assert [c["name"] for c in error["details"]["failed_checks"]] == ["target_route"]

    statuses = [h["status"] for h in api_client.get("/api/v1/hallmarks").json()["hallmarks"]]
    assert statuses == ["refused", "refused", "valid"]


def test_an_unknown_artifact_or_a_malformed_request_is_not_decided(api_client):
    assert api_client.post("/api/v1/hallmarks", json=_request(9)).status_code == 404
    bad = api_client.post("/api/v1/hallmarks", json={**_request(), "stage": "prod"})
    assert bad.status_code == 422
    model_with_golden = {"kind": "model", "name": "m1x", "version": 1, "golden_set": "g"}
    assert api_client.post("/api/v1/hallmarks", json=model_with_golden).status_code == 422


def test_with_authentication_off_a_required_approval_is_refused(api_client):
    from assay.policy.active import GATE_POLICY

    api_client.post(
        "/api/v1/artifacts/prompt",
        json={"name": "support-summary", "content": _prompt_content()},
    )
    _register_golden_set()
    policy = {"approval": {"require_manual_approval": True}}
    assert (
        api_client.post(
            "/api/v1/artifacts/policy", json={"name": GATE_POLICY, "content": policy}
        ).status_code
        == 201
    )

    pending = api_client.post("/api/v1/hallmarks", json=_request(golden_set="support-triage"))
    assert pending.status_code == 202 and pending.json()["status"] == "pending"
    response = api_client.post(f"/api/v1/hallmarks/{pending.json()['id']}/approve", json={})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "approver_unidentified"


@pytest.fixture
def keyed(clean_singletons, settings):
    """The API with API keys: an engineer, two approvers, a viewer."""
    from fastapi.testclient import TestClient

    from assay.api.main import create_app
    from assay.core.config import ApiKey

    keys = [
        ApiKey(key="engineer-key-0002", role="engineer", name="erin"),
        ApiKey(key="approver-key-0003", role="approver", name="alice"),
        ApiKey(key="approver-key-0004", role="approver", name="bob"),
        ApiKey(key="viewer-key-0001", role="viewer", name="vic"),
    ]
    security = settings.security.model_copy(
        update={"auth_backend": "api_key", "api_keys": keys}
    )
    with TestClient(create_app(settings.model_copy(update={"security": security}))) as client:
        yield client


ERIN = {"X-API-Key": "engineer-key-0002"}
ALICE = {"X-API-Key": "approver-key-0003"}
BOB = {"X-API-Key": "approver-key-0004"}
VIC = {"X-API-Key": "viewer-key-0001"}


def test_separation_of_duties_over_http(keyed):
    """Alice registers the prompt; Erin requests the hallmark; Alice may not
    approve her own prompt's release, and Bob may."""
    from assay.policy.active import GATE_POLICY

    policy = {"approval": {"require_manual_approval": True}}
    assert (
        keyed.post(
            "/api/v1/artifacts/policy",
            json={"name": GATE_POLICY, "content": policy},
            headers=BOB,
        ).status_code
        == 201
    )
    assert (
        keyed.post(
            "/api/v1/artifacts/prompt",
            json={"name": "support-summary", "content": _prompt_content()},
            headers=ALICE,
        ).status_code
        == 201
    )
    _register_golden_set()

    assert keyed.post("/api/v1/hallmarks", json=_request(), headers=VIC).status_code == 403
    pending = keyed.post(
        "/api/v1/hallmarks", json=_request(golden_set="support-triage"), headers=ERIN
    )
    assert pending.status_code == 202
    hallmark_id = pending.json()["id"]
    approve = f"/api/v1/hallmarks/{hallmark_id}/approve"

    assert keyed.post(approve, json={}, headers=ERIN).status_code == 403  # not an approver
    own = keyed.post(approve, json={"comment": "mine"}, headers=ALICE)
    assert own.status_code == 403 and own.json()["error"]["code"] == "approver_is_author"

    approved = keyed.post(approve, json={"comment": "reviewed"}, headers=BOB)
    assert approved.status_code == 200
    body = approved.json()
    assert body["status"] == "valid" and body["approved_by"] == "bob"
    assert body["requested_by"] == "erin"

    again = keyed.post(approve, json={}, headers=BOB)
    assert again.status_code == 409 and again.json()["error"]["code"] == "hallmark_state"

    revoke = f"/api/v1/hallmarks/{hallmark_id}/revoke"
    assert keyed.post(revoke, json={"reason": "x"}, headers=ERIN).status_code == 403
    assert keyed.post(revoke, json={}, headers=BOB).status_code == 422
    revoked = keyed.post(revoke, json={"reason": "incident 9"}, headers=BOB)
    assert revoked.status_code == 200 and revoked.json()["status"] == "revoked"


def test_a_pending_hallmark_can_be_rejected_with_a_comment(keyed):
    from assay.policy.active import GATE_POLICY

    keyed.post(
        "/api/v1/artifacts/policy",
        json={"name": GATE_POLICY, "content": {"approval": {"require_manual_approval": True}}},
        headers=BOB,
    )
    keyed.post(
        "/api/v1/artifacts/prompt",
        json={"name": "support-summary", "content": _prompt_content()},
        headers=ERIN,
    )
    _register_golden_set()
    pending = keyed.post(
        "/api/v1/hallmarks", json=_request(golden_set="support-triage"), headers=ERIN
    ).json()
    reject = f"/api/v1/hallmarks/{pending['id']}/reject"
    assert keyed.post(reject, json={}, headers=BOB).status_code == 422
    rejected = keyed.post(reject, json={"comment": "wrong tone"}, headers=BOB)
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "refused"
    assert rejected.json()["status_reason"] == "rejected: wrong tone"


def test_hallmark_decisions_need_an_approver():
    from assay.api.security import required_role

    assert required_role("POST", "/api/v1/hallmarks") == "engineer"
    for action in ("approve", "reject", "revoke"):
        assert required_role("POST", f"/api/v1/hallmarks/hm_1/{action}") == "approver"
        assert required_role("POST", f"/api/v1/hallmarks/hm_1/{action}/") == "approver"


def test_there_is_no_http_route_to_force_a_hallmark(api_client):
    paths = api_client.get("/openapi.json").json()["paths"]
    assert "/api/v1/hallmarks/{hallmark_id}/approve" in paths
    assert not any("force" in path for path in paths)


def test_the_cli_requests_and_forces(clean_singletons, capsys):
    from assay.cli import main
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    register_artifact(ArtifactRepository(), "prompt", "support-summary", _prompt_content())
    _register_golden_set()
    assert main(["hallmarks", "request", "prompt", "support-summary", "1"]) == 1
    assert "evidence_missing" in capsys.readouterr().err

    args = ["prompt", "support-summary", "1", "--golden-set", "support-triage"]
    assert main(["hallmarks", "request", *args]) == 0
    assert "valid" in capsys.readouterr().out

    with pytest.raises(SystemExit):  # --reason is required
        main(["hallmarks", "force", "prompt", "support-summary", "1"])
    capsys.readouterr()
    assert (
        main(["hallmarks", "force", "prompt", "support-summary", "1", "--reason", "drill"])
        == 0
    )
    out = capsys.readouterr().out
    assert "FORCED" in out and "FAIL  golden_set" in out
