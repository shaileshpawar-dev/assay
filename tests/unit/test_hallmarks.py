"""The hallmark record, its status moves and its verification (docs/hallmarks.md)."""

from __future__ import annotations

import pytest

from assay.core.audit import AuditLog
from assay.core.exceptions import HallmarkNotFoundError, HallmarkStateError
from assay.core.signing import Keyring, signing_message
from assay.release.hallmarks import (
    ArtifactRef,
    Check,
    EvidenceRef,
    HallmarkDraft,
    HallmarkStatus,
    HallmarkStore,
    Scope,
    new_hallmark_id,
    verify_hallmark,
)
from assay.schemas.evaluation import PolicyReference

PROMPT = ArtifactRef(
    kind="prompt", name="support-summary", version=1, digest="sha256:" + "a" * 64
)
POLICY = PolicyReference(name="default", digest="sha256:" + "b" * 64, source="profile")
GOLDEN = EvidenceRef(
    kind="golden_set", name="support-triage", version=2, digest="sha256:" + "c" * 64
)


def _keyring(settings, path) -> Keyring:
    release = settings.release.model_copy(update={"signing_key_path": path / "hallmark.pem"})
    return Keyring(settings.model_copy(update={"release": release}))


@pytest.fixture
def keyring(settings, tmp_path) -> Keyring:
    return _keyring(settings, tmp_path / "keys")


@pytest.fixture
def store(db, clean_singletons, keyring) -> HallmarkStore:
    return HallmarkStore(db, keyring, AuditLog(db))


def _draft(**overrides) -> HallmarkDraft:
    values = {
        "id": new_hallmark_id(),
        "artifact": PROMPT,
        "scope": Scope(route="support/summary", stage="production"),
        "policy": POLICY,
        "checks": (Check(name="target_route", passed=True),),
        "requested_by": "alice",
    }
    return HallmarkDraft(**{**values, **overrides})


def _events(db, action: str) -> list[dict]:
    return AuditLog(db).recent(action=action)


def test_an_issued_hallmark_is_valid_signed_and_audited(store, db):
    hallmark = store.issue(_draft())

    assert hallmark.status is HallmarkStatus.VALID and hallmark.signed
    assert hallmark.decision == "granted" and not hallmark.forced
    assert hallmark.id.startswith("hm_") and len(hallmark.id) == 35
    result = verify_hallmark(hallmark, keyring=store.keyring)
    assert result.signature_valid and result.record_consistent and result.serves

    [event] = _events(db, "hallmark.issue")
    assert event["hallmark_id"] == hallmark.id
    assert event["actor"] == "alice"
    assert event["state_after"] == {"status": "valid"}
    assert AuditLog(db).verify().ok


def test_the_signed_body_is_what_the_signature_covers(store):
    hallmark = store.issue(_draft())
    text = hallmark._row["body"]
    public = store.keyring.public_key(hallmark.key_id)
    from assay.core.signing import verify_signature

    assert verify_signature(public, signing_message(text), hallmark.signature)
    assert '"route":"support/summary"' in text and '"v":1' in text


def test_what_a_hallmark_was_decided_on_is_recorded(store):
    hallmark = store.issue(_draft(evidence=(GOLDEN,)))
    found = {(d.kind, d.name, d.binding) for d in store.dependencies(hallmark.id)}
    assert found == {
        ("prompt", "support-summary", "exact"),
        ("policy", "default", "current"),
        ("golden_set", "support-triage", "current"),
    }
    assert [h.id for h in store.dependents("golden_set", "support-triage")] == [hallmark.id]
    assert store.dependents("golden_set", "elsewhere") == []


def test_a_pending_request_is_signed_when_approved(store, db):
    draft = _draft()
    pending = store.record_request(draft, HallmarkStatus.PENDING, "the policy needs a human")
    assert pending.status is HallmarkStatus.PENDING and not pending.signed
    assert store.dependencies(draft.id) == []  # nothing serves until it is signed

    approved = store.issue(draft, approved_by="bob")
    assert approved.status is HallmarkStatus.VALID
    assert (approved.approved_by, approved.requested_by) == ("bob", "alice")
    assert verify_hallmark(approved, keyring=store.keyring).serves
    [event] = _events(db, "hallmark.approve")
    assert event["actor"] == "bob"
    assert (event["state_before"], event["state_after"]) == (
        {"status": "pending"},
        {"status": "valid"},
    )


def test_approval_may_change_the_policy_but_not_the_artifact_or_scope(store):
    draft = _draft()
    store.record_request(draft, HallmarkStatus.PENDING, "needs a human")
    other = ArtifactRef(
        kind="prompt", name="support-summary", version=2, digest="sha256:" + "d" * 64
    )
    with pytest.raises(HallmarkStateError, match="another artifact or scope"):
        store.issue(draft.model_copy(update={"artifact": other}), approved_by="bob")

    newer = PolicyReference(
        name="default", version=3, digest="sha256:" + "e" * 64, source="registered"
    )
    approved = store.issue(draft.model_copy(update={"policy": newer}), approved_by="bob")
    assert approved.policy == newer
    assert verify_hallmark(approved, keyring=store.keyring).record_consistent


def test_a_refused_request_is_recorded_unsigned(store, db):
    failing = _draft(checks=(Check(name="golden_set_renders", passed=False),))
    refused = store.record_request(failing, HallmarkStatus.REFUSED, "a check failed")
    assert refused.status is HallmarkStatus.REFUSED and not refused.signed
    assert refused.decided_at is not None
    [event] = _events(db, "hallmark.request")
    assert event["outcome"] == "denied"
    assert event["detail"]["failed_checks"] == ["golden_set_renders"]
    assert not verify_hallmark(refused, keyring=store.keyring).serves


def test_a_signed_hallmark_cannot_be_approved_again(store):
    draft = _draft()
    store.issue(draft)
    with pytest.raises(HallmarkStateError, match="only a pending"):
        store.issue(draft, approved_by="bob")


@pytest.mark.parametrize(
    ("start", "to", "allowed"),
    [
        (HallmarkStatus.VALID, HallmarkStatus.STALE, True),
        (HallmarkStatus.VALID, HallmarkStatus.REVOKED, True),
        (HallmarkStatus.VALID, HallmarkStatus.SUPERSEDED, True),
        (HallmarkStatus.VALID, HallmarkStatus.REFUSED, False),
        (HallmarkStatus.PENDING, HallmarkStatus.REFUSED, True),
        (HallmarkStatus.PENDING, HallmarkStatus.STALE, False),
        (HallmarkStatus.STALE, HallmarkStatus.REVOKED, False),
        (HallmarkStatus.REVOKED, HallmarkStatus.STALE, False),
        (HallmarkStatus.REFUSED, HallmarkStatus.REVOKED, False),
    ],
)
def test_hallmarks_move_only_along_the_allowed_moves(store, start, to, allowed):
    draft = _draft()
    if start is HallmarkStatus.PENDING:
        hallmark = store.record_request(draft, start, "needs a human")
    elif start is HallmarkStatus.REFUSED:
        hallmark = store.record_request(draft, start, "failed")
    else:
        hallmark = store.issue(draft)
        if start is not HallmarkStatus.VALID:
            hallmark = store.move(hallmark.id, start, actor="system", reason="setup")
    if allowed:
        moved = store.move(hallmark.id, to, actor="carol", reason="test")
        assert moved.status is to and moved.status_reason == "test"
    else:
        with pytest.raises(HallmarkStateError):
            store.move(hallmark.id, to, actor="carol", reason="test")
        assert store.get(hallmark.id).status is start


def test_every_move_is_audited_with_the_state_before_and_after(store, db):
    first = store.issue(_draft())
    second = store.issue(_draft())
    store.move(
        first.id,
        HallmarkStatus.SUPERSEDED,
        actor="system",
        reason="re-issued",
        superseded_by=second.id,
    )
    store.move(second.id, HallmarkStatus.REVOKED, actor="carol", reason="incident 7")

    [superseded] = _events(db, "hallmark.supersede")
    assert superseded["detail"]["superseded_by"] == second.id
    assert (superseded["state_before"], superseded["state_after"]) == (
        {"status": "valid"},
        {"status": "superseded"},
    )
    [revoked] = _events(db, "hallmark.revoke")
    assert revoked["actor"] == "carol" and revoked["detail"]["reason"] == "incident 7"
    assert store.get(first.id).superseded_by == second.id
    assert AuditLog(db).verify().ok


def test_a_forced_hallmark_needs_a_reason_and_says_so(store, db):
    with pytest.raises(ValueError, match="reason"):
        store.issue(_draft(), decision="forced")
    forced = store.issue(_draft(reason="incident 42: restore service"), decision="forced")
    assert forced.forced and forced.reason == "incident 42: restore service"
    [event] = _events(db, "hallmark.force")
    assert event["detail"]["reason"] == "incident 42: restore service"


def test_an_edited_body_fails_its_signature(store, db):
    hallmark = store.issue(_draft())
    db.execute(
        "UPDATE hallmarks SET body = REPLACE(body, '\"alice\"', '\"mallo\"') WHERE id = ?",
        (hallmark.id,),
    )
    result = verify_hallmark(store.get(hallmark.id), keyring=store.keyring)
    assert not result.signature_valid and not result.serves


# Each edit points a row somewhere its signed body does not.
REPOINTS = {
    "artifact_digest": (
        "UPDATE hallmarks SET artifact_digest = ? WHERE id = ?",
        "sha256:" + "f" * 64,
    ),
    "artifact_version": ("UPDATE hallmarks SET artifact_version = ? WHERE id = ?", 2),
    "route": ("UPDATE hallmarks SET route = ? WHERE id = ?", "elsewhere"),
    "stage": ("UPDATE hallmarks SET stage = ? WHERE id = ?", "staging"),
    "decision": ("UPDATE hallmarks SET decision = ? WHERE id = ?", "forced"),
}


@pytest.mark.parametrize("column", sorted(REPOINTS))
def test_a_record_pointed_somewhere_else_fails_verification(store, db, column):
    """B16: the body and signature are untouched, but the columns the serving
    path looks hallmarks up by no longer say what the body says."""
    hallmark = store.issue(_draft())
    sql, value = REPOINTS[column]
    db.execute(sql, (value, hallmark.id))

    result = verify_hallmark(store.get(hallmark.id), keyring=store.keyring)
    assert result.signature_valid
    assert not result.record_consistent and not result.serves
    assert column in result.problems[0]


def test_a_signature_by_an_untrusted_key_fails(store, db, settings, tmp_path):
    hallmark = store.issue(_draft())
    forger = _keyring(settings, tmp_path / "forger").signing_key()
    signature = forger.sign(signing_message(hallmark._row["body"]))
    db.execute(
        "UPDATE hallmarks SET key_id = ?, signature = ? WHERE id = ?",
        (forger.key_id, signature, hallmark.id),
    )
    result = verify_hallmark(store.get(hallmark.id), keyring=store.keyring)
    assert not result.signature_valid and not result.serves


def test_a_hallmark_that_is_not_valid_never_serves(store):
    hallmark = store.issue(_draft())
    store.move(hallmark.id, HallmarkStatus.REVOKED, actor="carol", reason="withdrawn")
    result = verify_hallmark(store.get(hallmark.id), keyring=store.keyring)
    assert result.signature_valid and not result.serves
    assert result.failures()[0] == "the hallmark is revoked"


def test_hallmarks_list_newest_first_and_filter(store, monkeypatch):
    # Stored times are milliseconds; give each write its own.
    ticks = iter(range(1, 100))
    monkeypatch.setattr(
        "assay.release.hallmarks.utcnow_iso",
        lambda: f"2026-12-06T00:00:00.{next(ticks):03d}Z",
    )
    a = store.issue(_draft())
    b = store.issue(_draft(scope=Scope(route="other", stage="staging")))
    store.move(a.id, HallmarkStatus.STALE, actor="system", reason="golden set changed")

    assert [h.id for h in store.recent()] == [b.id, a.id]
    assert [h.id for h in store.recent(route="other")] == [b.id]
    assert [h.id for h in store.recent(status=HallmarkStatus.STALE)] == [a.id]
    assert [h.id for h in store.recent(stage="staging", kind="prompt")] == [b.id]
    with pytest.raises(ValueError, match="unknown"):
        store.recent(colour="red")
    with pytest.raises(HallmarkNotFoundError):
        store.get("hm_missing")
