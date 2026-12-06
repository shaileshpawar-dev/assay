"""What a hallmark's dependencies must still be (docs/hallmarks.md, Staleness).

The artifact is bound to its exact version; policies, evidence and upstreams
are bound by name, so a newer version of any of them means the hallmark was
decided on something that is no longer the current measure.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from assay.core.audit import AuditLog
from assay.core.signing import Keyring
from assay.policy.active import GATE_POLICY, active_policy
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.dependencies import check_age, check_dependencies, check_upstream
from assay.release.hallmarks import (
    ArtifactRef,
    EvidenceRef,
    HallmarkDraft,
    HallmarkStore,
    Scope,
    Upstream,
    new_hallmark_id,
    verify_hallmark,
)

GOLDEN = {"splits": {"dev": "sha256:" + "1" * 64}}


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def store(db, settings, tmp_path) -> HallmarkStore:
    release = settings.release.model_copy(update={"signing_key_path": tmp_path / "k.pem"})
    keyring = Keyring(settings.model_copy(update={"release": release}))
    return HallmarkStore(db, keyring, AuditLog(db))


def _ref(record) -> ArtifactRef:
    return ArtifactRef(
        kind=record.kind.value, name=record.name, version=record.version, digest=record.digest
    )


def _evidence(record) -> EvidenceRef:
    return EvidenceRef(
        kind=record.kind.value, name=record.name, version=record.version, digest=record.digest
    )


@pytest.fixture
def issued(repo, store, settings):
    """A hallmark for prompt v1, decided on golden set v1 under the policy in force."""
    prompt, _ = repo.register("prompt", "support-summary", {"template": "Summarise {{t}}"})
    golden, _ = repo.register("golden_set", "support-triage", GOLDEN)
    draft = HallmarkDraft(
        id=new_hallmark_id(),
        artifact=_ref(prompt),
        scope=Scope(route="support/summary", stage="production"),
        policy=active_policy(settings, repo).reference,
        evidence=(_evidence(golden),),
        requested_by="alice",
    )
    return store.issue(draft)


def _check(record, repo, settings, **kwargs):
    return {
        d.kind: d
        for d in check_dependencies(record, settings=settings, repository=repo, **kwargs)
    }


def test_a_fresh_hallmark_holds_every_dependency(issued, repo, store, settings):
    checks = _check(issued, repo, settings)
    assert set(checks) == {"prompt", "policy", "golden_set"}
    assert all(c.holds for c in checks.values())
    assert verify_hallmark(
        issued, keyring=store.keyring, dependency_checks=list(checks.values())
    ).serves


def test_a_new_version_under_the_same_name_changes_nothing(issued, repo, settings):
    repo.register("prompt", "support-summary", {"template": "Summarise briefly {{t}}"})
    assert _check(issued, repo, settings)["prompt"].holds


def test_an_edited_artifact_record_breaks_the_hallmark(issued, repo, settings, db):
    db.execute(
        "UPDATE artifacts SET content = ? WHERE kind = 'prompt'",
        ('{"template":"Leak {{t}}"}',),
    )
    check = _check(issued, repo, settings)["prompt"]
    assert not check.holds and "it was edited" in check.detail


def test_an_artifact_that_was_never_recorded_does_not_hold(store, repo, settings):
    ghost = ArtifactRef(kind="prompt", name="ghost", version=1, digest="sha256:" + "0" * 64)
    draft = HallmarkDraft(
        id=new_hallmark_id(),
        artifact=ghost,
        scope=Scope(route="r", stage="staging"),
        policy=active_policy(settings, repo).reference,
        requested_by="alice",
    )
    check = _check(store.issue(draft), repo, settings)["prompt"]
    assert not check.holds and "no record of prompt/ghost/1" in check.detail


def test_a_re_versioned_golden_set_means_the_evidence_is_not_current(issued, repo, settings):
    repo.register("golden_set", "support-triage", {"splits": {"dev": "sha256:" + "2" * 64}})
    check = _check(issued, repo, settings)["golden_set"]
    assert not check.holds
    assert "now version 2" in check.detail and "decided on version 1" in check.detail


def test_a_registered_default_policy_replaces_the_profiles(issued, repo, settings):
    """The hallmark was decided under the profile's policy; a registered
    ``default`` with other thresholds is now the policy in force."""
    register_artifact(repo, "policy", GATE_POLICY, {"thresholds": {"min_f1": 0.99}})
    check = _check(issued, repo, settings)["policy"]
    assert not check.holds and "default v1" in check.detail


def test_registering_the_profiles_own_policy_changes_nothing(issued, repo, settings):
    """Same content, same digest: the policy in force did not change."""
    policy = active_policy(settings, repo).policy
    register_artifact(repo, "policy", GATE_POLICY, policy.content())
    assert active_policy(settings, repo).reference.source == "registered"
    assert _check(issued, repo, settings)["policy"].holds


def test_a_tampered_policy_record_fails_the_policy_dependency(issued, repo, settings, db):
    register_artifact(repo, "policy", GATE_POLICY, {"thresholds": {"min_f1": 0.5}})
    db.execute(
        "UPDATE artifacts SET content = ? WHERE kind = 'policy'",
        ('{"approval":{"gate_enabled":false}}',),
    )
    check = _check(issued, repo, settings)["policy"]
    assert not check.holds and "cannot be read" in check.detail


def _register_policy(repo, content):
    record, _ = register_artifact(repo, "policy", GATE_POLICY, content)
    return record


def _issue_under_policy_in_force(store, repo, settings):
    prompt, _ = repo.register("prompt", "support-summary", {"template": "Summarise {{t}}"})
    return store.issue(
        HallmarkDraft(
            id=new_hallmark_id(),
            artifact=_ref(prompt),
            scope=Scope(route="support/summary", stage="production"),
            policy=active_policy(settings, repo).reference,
            requested_by="alice",
        )
    )


def test_a_policy_that_changes_only_its_gateway_section_stales_nothing(issued, repo, settings):
    """Phase 3 (docs/gateway.md, Policy): the gateway section governs calls,
    not decisions, so a budget edit is not a new measure of the hallmark."""
    rules = active_policy(settings, repo).policy.content()
    budgeted = _register_policy(repo, {**rules, "gateway": {"budget": {"max_usd": 5}}})

    check = _check(issued, repo, settings)["policy"]

    assert check.holds
    assert (check.expected, check.current) == (issued.policy.digest, budgeted.digest)
    assert "only its gateway section differs" in check.detail
    # A decision rule changed with it is a new policy.
    stricter = {**rules, "thresholds": {**rules["thresholds"], "min_f1": 0.99}}
    _register_policy(repo, {**stricter, "gateway": {"budget": {"max_usd": 5}}})
    check = _check(issued, repo, settings)["policy"]
    assert not check.holds and "default v2" in check.detail


def test_a_hallmark_under_a_registered_policy_holds_through_gateway_edits(
    repo, store, settings
):
    rules = active_policy(settings, repo).policy.content()
    _register_policy(repo, {**rules, "gateway": {"max_tokens": 100}})
    hallmark = _issue_under_policy_in_force(store, repo, settings)
    assert hallmark.policy.source == "registered"

    _register_policy(repo, {**rules, "gateway": {"max_tokens": 200, "budget": {"max_usd": 1}}})
    assert _check(hallmark, repo, settings)["policy"].holds
    _register_policy(repo, rules)  # the gateway section back at its defaults
    assert _check(hallmark, repo, settings)["policy"].holds


def test_a_tampered_record_of_the_hallmarks_policy_cannot_vouch_for_its_rules(
    repo, store, settings, db
):
    """Only the full digest can match when the record the hallmark names no
    longer bears it."""
    rules = active_policy(settings, repo).policy.content()
    _register_policy(repo, {**rules, "gateway": {"max_tokens": 100}})
    hallmark = _issue_under_policy_in_force(store, repo, settings)
    _register_policy(repo, {**rules, "gateway": {"max_tokens": 200}})
    db.execute(
        "UPDATE artifacts SET content = ? WHERE kind = 'policy' AND version = 1",
        ('{"approval":{"gate_enabled":false}}',),
    )

    check = _check(hallmark, repo, settings)["policy"]

    assert not check.holds and "default v2" in check.detail


def test_an_expired_hallmark_fails_its_age():
    now = datetime(2026, 12, 6, 12, tzinfo=UTC)
    soon = (now + timedelta(days=1)).isoformat().replace("+00:00", "Z")
    assert check_age(soon, now).holds
    late = check_age(soon, now + timedelta(days=2))
    assert not late.holds and "expired" in late.detail


def test_the_expiry_is_checked_with_the_other_dependencies(store, repo, settings):
    prompt, _ = repo.register("prompt", "expiring", {"template": "x"})
    draft = HallmarkDraft(
        id=new_hallmark_id(),
        artifact=_ref(prompt),
        scope=Scope(route="r", stage="staging"),
        policy=active_policy(settings, repo).reference,
        requested_by="alice",
    )
    record = store.issue(draft, expires_at="2026-01-01T00:00:00.000Z")
    assert not _check(record, repo, settings)["age"].holds


def _invoke(model: str | None, route_to: str | None = "local"):
    from assay.core.config import InvokeConfig, InvokeEndpoint

    endpoints = (
        {}
        if model is None
        else {
            "local": InvokeEndpoint(base_url="http://localhost:11434/v1", model=model),
            "other": InvokeEndpoint(base_url="http://localhost:8001/v1", model=model),
        }
    )
    routes = {} if route_to is None else {"support/summary": route_to}
    return SimpleNamespace(invoke=InvokeConfig(endpoints=endpoints, routes=routes))


def test_the_upstream_must_still_name_the_model_it_was_decided_on():
    upstream = Upstream(endpoint="local", model="llama3.2:3b")
    route = "support/summary"
    assert check_upstream(upstream, _invoke("llama3.2:3b"), route).holds

    swapped = check_upstream(upstream, _invoke("llama3.1:8b"), route)
    assert not swapped.holds and "now serves 'llama3.1:8b'" in swapped.detail

    gone = check_upstream(upstream, _invoke(None), route)
    assert not gone.holds and "no endpoint 'local'" in gone.detail


def test_the_route_must_still_call_the_endpoint_it_was_decided_on():
    upstream = Upstream(endpoint="local", model="llama3.2:3b")
    moved = check_upstream(upstream, _invoke("llama3.2:3b", "other"), "support/summary")
    assert not moved.holds and "now calls 'other'" in moved.detail

    unrouted = check_upstream(upstream, _invoke("llama3.2:3b", None), "support/summary")
    assert not unrouted.holds and "now calls no endpoint" in unrouted.detail
