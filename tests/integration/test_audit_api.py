"""The audit chain over HTTP and on the command line (docs/hallmarks.md)."""

from __future__ import annotations


def test_the_chain_verifies_over_http(api_client):
    from assay.core.audit import get_audit_log

    for i in range(3):
        get_audit_log().record("thing.change", "thing", f"t{i}")

    body = api_client.get("/api/v1/audit/verify").json()
    assert body["ok"] is True
    assert body["events"] >= 3
    assert body["head_seq"] == body["events"]
    assert body["head_hash"].startswith("sha256:")

    entries = api_client.get("/api/v1/audit").json()["entries"]
    assert {"seq", "prev_hash", "hash"} <= set(entries[0])


def test_a_tampered_event_fails_verification_over_http(api_client, db):
    from assay.core.audit import get_audit_log

    for i in range(3):
        get_audit_log().record("thing.change", "thing", f"t{i}")
    db.execute("UPDATE audit_log SET actor = 'mallory' WHERE seq = 2")

    body = api_client.get("/api/v1/audit/verify").json()
    assert body["ok"] is False
    assert body["broken_seq"] == 2
    assert "edited" in body["reason"]


def test_verification_is_open_to_viewers(api_client):
    """A read: anonymous viewers may verify the chain like any other read."""
    from assay.api.security import required_role

    assert required_role("GET", "/api/v1/audit/verify") == "viewer"


def test_the_cli_verifies_the_chain(clean_singletons, db, capsys):
    from assay.cli import main
    from assay.core.audit import get_audit_log

    get_audit_log().record("thing.change", "thing", "t1")
    assert main(["audit", "verify"]) == 0
    assert "1 event(s) verify" in capsys.readouterr().out

    db.execute("UPDATE audit_log SET detail = '{}' , action = 'forged' WHERE seq = 1")
    assert main(["audit", "verify"]) == 1
    assert "BROKEN at event 1" in capsys.readouterr().out
