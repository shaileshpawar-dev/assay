"""The staleness engine (docs/hallmarks.md, Staleness).

A valid hallmark stops serving when something it was decided on changes. The
registration hook and the sweep find it; a new policy decides it again first;
and the routes it served fall back or refuse, as the policy in force says.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from assay.core.exceptions import HallmarkStaleError, NoValidHallmarkError, RollbackError
from assay.golden.sets import load_manifest
from assay.policy.active import GATE_POLICY
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.guard import ReleaseGuard
from assay.release.hallmarks import HallmarkStatus
from assay.release.routes import get_route_store
from assay.release.staleness import StalenessEngine, claim_sweep, run_sweep

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
PROMPT_ROUTE = "support/summary"
MODEL = "churn_model"
ENDPOINT = "assay-churn-model"
GOOD = {
    "f1": 0.81,
    "roc_auc": 0.86,
    "precision": 0.8,
    "recall": 0.8,
    "inference_latency_p95_ms": 4,
}
# The test profile's bar, so a policy that changes one rule changes only that.
BAR = {
    "thresholds": {"min_f1": 0.30, "min_roc_auc": 0.55, "max_inference_latency_ms": 5000},
    "comparison": {"min_improvement": 0.001},
}


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def service(repo, registry):
    return get_decision_service()


class FakeManager:
    """The deployment manager's rollback, without a deployment behind it."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, str, str]] = []
        self.versions: list[int | None] = []
        self.error = error

    def rollback(self, endpoint_name, reason, actor, to_version=None):
        self.calls.append((endpoint_name, reason, actor))
        self.versions.append(to_version)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(succeeded=True, rolled_back_to=1, message="")


@pytest.fixture
def manager(monkeypatch) -> FakeManager:
    fake = FakeManager()
    monkeypatch.setattr("assay.deployment.manager.get_deployment_manager", lambda: fake)
    return fake


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _policy(repo, **sections):
    record, _ = register_artifact(
        repo, "policy", GATE_POLICY, {**BAR, **sections}, author="carol"
    )
    return record


def _prompt(repo, **changes):
    record, _ = register_artifact(
        repo, "prompt", "support-summary", {**PROMPT, **changes}, author="alice"
    )
    return record


def _golden(repo, method=None):
    manifest = load_manifest(GOLDEN)
    if method is not None:
        manifest = {**manifest, "provenance": {**manifest["provenance"], "method": method}}
    record, _ = register_artifact(repo, "golden_set", "support-triage", manifest)
    return record


def _prompt_hallmark(service, version):
    return service.request(
        HallmarkRequest(
            kind="prompt", name="support-summary", version=version, golden_set="support-triage"
        ),
        actor="bob",
    )


def _model(registry, repo, metrics=GOOD, sha="a"):
    version = registry.register(
        name=MODEL,
        artifact_uri=f"file:///models/{MODEL}.joblib",
        metrics=metrics,
        tags={"validation": "passed"},
        created_by="alice",
    )
    repo.record_model(MODEL, version.version, artifact_sha256=sha * 64, signature=None)
    return version


def _model_hallmark(service, version, stage="production"):
    return service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version, stage=stage), actor="bob"
    )


def _serve(route, kind, current, previous=None):
    """A route serving ``current``, with ``previous`` before it."""
    routes = get_route_store()
    if previous is not None:
        routes.update(
            route,
            kind=kind,
            action="promote",
            actor="test",
            traffic={previous: 100.0},
            current=previous,
        )
    return routes.update(
        route,
        kind=kind,
        action="promote",
        actor="test",
        traffic={current: 100.0},
        current=current,
        previous=previous,
    )


def _canary(route, kind, hallmark_id, share=20.0):
    """``hallmark_id`` beside the route's current hallmark, at ``share`` percent."""
    routes = get_route_store()
    current = routes.get(route).current
    return routes.update(
        route,
        kind=kind,
        action="traffic",
        actor="test",
        traffic={current: 100.0 - share, hallmark_id: share},
    )


def _status(service, hallmark_id):
    return service.store.get(hallmark_id).status


# --------------------------------------------------------------------------- #
# The registration hook
# --------------------------------------------------------------------------- #
def test_a_re_versioned_golden_set_stales_the_hallmark_and_the_route_falls_back(service, repo):
    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    _serve(PROMPT_ROUTE, "prompt", second.id, previous=first.id)

    # Both were decided on golden set v1; v2 is a different measure.
    _golden(repo, method="relabelled by a second lead")

    assert _status(service, second.id) is HallmarkStatus.STALE
    assert _status(service, first.id) is HallmarkStatus.STALE
    assert "support-triage is now version 2" in service.store.get(second.id).status_reason
    # Nothing valid to fall back to: the route refuses, and says so in the audit.
    route = get_route_store().get(PROMPT_ROUTE)
    assert route.current == second.id
    events = [e for e in service.audit_log.recent(limit=20) if e["action"] == "route.refuse"]
    assert events and events[0]["resource_id"] == PROMPT_ROUTE


def test_a_route_falls_back_to_its_previous_valid_hallmark(service, repo):
    golden = _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    _serve(PROMPT_ROUTE, "prompt", second.id, previous=first.id)
    assert golden.version == 1

    # Only the second version's record changes: edit it behind Assay's back.
    repo.db.execute(
        "UPDATE artifacts SET content = REPLACE(content, '120', '999') "
        "WHERE kind = 'prompt' AND version = 2"
    )
    [finding] = [f for f in StalenessEngine().sweep() if f.outcome != "holds"]

    assert (finding.hallmark_id, finding.outcome) == (second.id, "stale")
    assert "it was edited" in finding.detail
    [reaction] = finding.reactions
    assert (reaction.effect, reaction.hallmark_id) == ("rolled_back", first.id)
    route = get_route_store().get(PROMPT_ROUTE)
    assert (route.current, route.previous, route.traffic) == (
        first.id,
        second.id,
        {first.id: 100.0},
    )
    change = get_route_store().history(PROMPT_ROUTE, limit=1)[0]
    assert (change.action, change.actor) == ("rollback", "system")


def test_a_policy_that_refuses_leaves_the_route_refusing(service, repo):
    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    _serve(PROMPT_ROUTE, "prompt", second.id, previous=first.id)
    # A policy that only adds on_stale re-decides both (re-issued), then refuses.
    _policy(repo, release={"on_stale": "refuse"})
    successor = service.store.get(second.id).superseded_by
    assert successor is not None

    repo.db.execute(
        "UPDATE artifacts SET content = REPLACE(content, '120', '999') "
        "WHERE kind = 'prompt' AND version = 2"
    )
    [finding] = [f for f in StalenessEngine().sweep() if f.outcome != "holds"]

    [reaction] = finding.reactions
    assert reaction.effect == "refusing"
    assert get_route_store().get(PROMPT_ROUTE).current == successor
    guard = ReleaseGuard()
    with pytest.raises(HallmarkStaleError, match="has gone stale"):
        guard.authorize(
            PROMPT_ROUTE, kind="prompt", name="support-summary", version=2, role="traffic"
        )


def test_registering_a_new_model_version_changes_nothing(service, registry, repo):
    """Routes point at hallmarks, not names (B02)."""
    version = _model(registry, repo)
    hallmark = _model_hallmark(service, version.version)
    _model(registry, repo, sha="b")
    assert _status(service, hallmark.id) is HallmarkStatus.VALID


# --------------------------------------------------------------------------- #
# A new policy decides again (B06)
# --------------------------------------------------------------------------- #
def test_a_new_policy_that_still_clears_re_issues_and_moves_the_route(service, registry, repo):
    version = _model(registry, repo)
    old = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", old.id)

    policy = _policy(repo, release={"max_age_days": 30})

    superseded = service.store.get(old.id)
    assert superseded.status is HallmarkStatus.SUPERSEDED
    successor = service.store.get(superseded.superseded_by)
    assert successor.status is HallmarkStatus.VALID
    assert (successor.policy.digest, successor.policy.version) == (policy.digest, 1)
    assert successor.artifact == old.artifact and successor.scope == old.scope
    assert f"supersedes {old.id}" in successor.reason
    # It lapses 30 days after the evidence it rests on, not after re-issue.
    assert successor.expires_at[:10] > old.issued_at[:10]
    route = get_route_store().get(ENDPOINT)
    assert (route.current, route.traffic) == (successor.id, {successor.id: 100.0})
    assert get_route_store().history(ENDPOINT, limit=1)[0].action == "supersede"
    grant = ReleaseGuard().authorize(
        ENDPOINT, kind="model", name=MODEL, version=version.version, role="traffic"
    )
    assert grant.hallmark_id == successor.id


def test_a_tighter_policy_stales_what_no_longer_clears_it(service, registry, repo, manager):
    version = _model(registry, repo)
    old = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", old.id)

    _policy(repo, thresholds={**BAR["thresholds"], "min_f1": 0.9})

    record = service.store.get(old.id)
    assert record.status is HallmarkStatus.STALE
    assert "failed checks: f1" in record.status_reason
    # The default on_stale is fallback: the model route asks for a rollback.
    [(endpoint, reason, actor)] = manager.calls
    assert (endpoint, actor) == (ENDPOINT, "system")
    assert old.id in reason


def test_a_route_that_cannot_fall_back_refuses(service, registry, repo, monkeypatch):
    stuck = FakeManager(error=RollbackError("no rollback target on assay-churn-model"))
    monkeypatch.setattr("assay.deployment.manager.get_deployment_manager", lambda: stuck)
    version = _model(registry, repo)
    old = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", old.id)

    _policy(repo, thresholds={**BAR["thresholds"], "min_f1": 0.9})

    assert stuck.calls
    with pytest.raises(HallmarkStaleError):
        ReleaseGuard().authorize(
            ENDPOINT, kind="model", name=MODEL, version=version.version, role="traffic"
        )
    refusals = [e for e in service.audit_log.recent(limit=20) if e["action"] == "route.refuse"]
    assert "cannot fall back" in refusals[0]["detail"]["detail"]


def test_a_new_comparison_metric_cannot_be_answered_from_the_record(
    service, registry, repo, manager
):
    version = _model(registry, repo)
    incumbent = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", incumbent.id)
    better = _model(registry, repo, metrics={**GOOD, "roc_auc": 0.95}, sha="b")
    challenger = _model_hallmark(service, better.version)
    assert challenger.status is HallmarkStatus.VALID

    _policy(repo, comparison={"metric": "pr_auc", "min_improvement": 0.001})

    record = service.store.get(challenger.id)
    assert record.status is HallmarkStatus.STALE
    assert "now compares on 'pr_auc'" in record.status_reason


def test_a_policy_that_needs_a_person_opens_a_pending_successor(
    service, registry, repo, manager
):
    version = _model(registry, repo)
    old = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", old.id)

    _policy(repo, approval={"require_manual_approval": True})

    record = service.store.get(old.id)
    assert record.status is HallmarkStatus.STALE
    [pending] = service.store.recent(status=HallmarkStatus.PENDING)
    assert pending.artifact == old.artifact
    assert f"pending successor {pending.id}" in record.status_reason
    assert manager.calls  # the route reacted to the stale hallmark


def test_loosening_the_policy_promotes_nothing(service, registry, repo):
    """Only hallmarks that were valid are decided again; a refused one stays refused."""
    from assay.core.exceptions import HallmarkRefusedError

    version = _model(registry, repo, metrics={**GOOD, "f1": 0.2})
    with pytest.raises(HallmarkRefusedError):
        _model_hallmark(service, version.version)

    _policy(repo, thresholds={**BAR["thresholds"], "min_f1": 0.1})

    assert service.store.recent(status=HallmarkStatus.VALID) == []


def test_a_forced_hallmark_does_not_outlive_a_policy_it_fails(
    service, registry, repo, manager
):
    version = _model(registry, repo, metrics={**GOOD, "f1": 0.2})
    forced = service.force(
        HallmarkRequest(kind="model", name=MODEL, version=version.version),
        actor="operator",
        reason="incident fix, retrain follows",
    )
    _serve(ENDPOINT, "model", forced.id)

    _policy(repo, release={"max_age_days": 30})

    assert _status(service, forced.id) is HallmarkStatus.STALE
    assert manager.calls


# --------------------------------------------------------------------------- #
# Revocation, the sweep and its claim
# --------------------------------------------------------------------------- #
def test_revoking_a_hallmark_moves_its_route(service, repo):
    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    _serve(PROMPT_ROUTE, "prompt", second.id, previous=first.id)

    service.revoke(second.id, actor="dana", reason="it leaks ticket text")

    route = get_route_store().get(PROMPT_ROUTE)
    assert (route.current, route.traffic) == (first.id, {first.id: 100.0})
    assert "revoked by dana" in get_route_store().history(PROMPT_ROUTE, limit=1)[0].reason
    with pytest.raises(NoValidHallmarkError):
        ReleaseGuard().authorize(
            PROMPT_ROUTE, kind="prompt", name="support-summary", version=2, role="pin"
        )


def test_revoking_a_canary_returns_its_share_to_the_current_hallmark(service, repo):
    """The route served its current hallmark before the canary, not the one
    before that: withdrawing a canary does not roll the route back past it."""
    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    canary = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 80}).version)
    _serve(PROMPT_ROUTE, "prompt", second.id, previous=first.id)
    _canary(PROMPT_ROUTE, "prompt", canary.id)

    service.revoke(canary.id, actor="dana", reason="it leaks ticket text")

    route = get_route_store().get(PROMPT_ROUTE)
    assert (route.current, route.previous, route.traffic) == (
        second.id,
        first.id,
        {second.id: 100.0},
    )
    change = get_route_store().history(PROMPT_ROUTE, limit=1)[0]
    assert (change.action, change.actor, change.hallmark_id) == (
        "rollback",
        "system",
        second.id,
    )
    assert "revoked by dana" in change.reason


def test_a_revoked_model_canary_is_withdrawn_to_the_version_serving(
    service, registry, repo, manager
):
    version = _model(registry, repo)
    incumbent = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", incumbent.id)
    better = _model(registry, repo, metrics={**GOOD, "roc_auc": 0.95}, sha="b")
    canary = _model_hallmark(service, better.version)
    _canary(ENDPOINT, "model", canary.id)

    service.revoke(canary.id, actor="dana", reason="its labels were wrong")

    # Through the deployment manager, so the provider stops routing it too, and
    # to the version already serving rather than the one before it.
    assert manager.versions == [version.version]
    [(endpoint, reason, actor)] = manager.calls
    assert (endpoint, actor) == (ENDPOINT, "system")
    assert canary.id in reason


def test_a_revoked_current_never_hands_its_canary_all_of_the_traffic(service, repo):
    """A rollback returns only to a hallmark that was once the route's current;
    one that only held a canary's share was never trusted with all of it."""
    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    canary = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    _serve(PROMPT_ROUTE, "prompt", first.id)
    _canary(PROMPT_ROUTE, "prompt", canary.id)

    service.revoke(first.id, actor="dana", reason="it leaks ticket text")

    route = get_route_store().get(PROMPT_ROUTE)
    assert (route.current, route.traffic) == (first.id, {first.id: 80.0, canary.id: 20.0})
    refusals = [e for e in service.audit_log.recent(limit=20) if e["action"] == "route.refuse"]
    assert refusals and refusals[0]["resource_id"] == PROMPT_ROUTE


def test_a_model_rollback_never_targets_a_hallmark_that_only_held_a_canary(
    service, registry, repo, settings
):
    from assay.deployment.manager import DeploymentManager

    version = _model(registry, repo)
    incumbent = _model_hallmark(service, version.version)
    _serve(ENDPOINT, "model", incumbent.id)
    better = _model(registry, repo, metrics={**GOOD, "roc_auc": 0.95}, sha="b")
    _canary(ENDPOINT, "model", _model_hallmark(service, better.version).id)
    deployment = SimpleNamespace(
        endpoint_name=ENDPOINT, model_name=MODEL, current_version=version.version
    )

    with pytest.raises(RollbackError, match="no rollback target"):
        DeploymentManager(settings=settings).rollback_target(deployment)


def test_a_dry_run_sweep_changes_nothing(service, repo):
    _golden(repo)
    hallmark = _prompt_hallmark(service, _prompt(repo).version)
    _serve(PROMPT_ROUTE, "prompt", hallmark.id)
    repo.db.execute("UPDATE artifacts SET content = REPLACE(content, 'triage', 'tri4ge')")
    revision = get_route_store().get(PROMPT_ROUTE).revision

    findings = [f for f in StalenessEngine().sweep(dry_run=True) if f.outcome != "holds"]

    assert [f.outcome for f in findings] == ["stale"]
    assert _status(service, hallmark.id) is HallmarkStatus.VALID
    assert get_route_store().get(PROMPT_ROUTE).revision == revision


def test_a_sweep_of_sound_hallmarks_finds_nothing(service, repo, settings):
    _golden(repo)
    _prompt_hallmark(service, _prompt(repo).version)
    assert [f.outcome for f in StalenessEngine().sweep()] == ["holds"]
    assert run_sweep(settings) == []


def test_the_sweep_is_claimed_once_per_interval(settings):
    release = settings.release.model_copy(update={"sweep_seconds": 3600})
    hourly = settings.model_copy(update={"release": release})
    assert claim_sweep(hourly) is True
    assert claim_sweep(hourly) is False
    off = settings.model_copy(
        update={"release": settings.release.model_copy(update={"sweep_seconds": 0})}
    )
    assert claim_sweep(off) is False


def test_one_failing_check_does_not_stop_the_sweep(service, repo, monkeypatch):
    import assay.release.staleness as staleness

    _golden(repo)
    first = _prompt_hallmark(service, _prompt(repo).version)
    second = _prompt_hallmark(service, _prompt(repo, parameters={"max_tokens": 120}).version)
    real = staleness.check_dependencies

    def flaky(record, **kwargs):
        if record.id == first.id:
            raise RuntimeError("the database blinked")
        return real(record, **kwargs)

    monkeypatch.setattr(staleness, "check_dependencies", flaky)
    findings = {f.hallmark_id: f for f in StalenessEngine().sweep()}

    assert findings[first.id].outcome == "skipped"
    assert "the database blinked" in findings[first.id].detail
    assert findings[second.id].outcome == "holds"
