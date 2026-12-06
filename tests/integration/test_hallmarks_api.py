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
