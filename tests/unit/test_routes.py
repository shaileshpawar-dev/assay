"""Routes, the release guard and the governed provider (docs/hallmarks.md).

A route points at hallmarks, never at artifacts; every change is a revision
with its history row and audit event. The guard decides, per request, whether
a valid hallmark covers the version the data plane picked, and the governed
provider writes every traffic change to the route -- under hallmarks -- before
the provider applies it.
"""

from __future__ import annotations

from typing import Any

import pytest

from assay.core.audit import AuditLog
from assay.core.exceptions import (
    HallmarkError,
    HallmarkNotFoundError,
    NoValidHallmarkError,
    RouteConflictError,
    RouteNotFoundError,
)
from assay.core.signing import Keyring
from assay.deployment.base import DeploymentProvider
from assay.deployment.governed import GovernedProvider
from assay.registry.artifacts import ArtifactRepository
from assay.release.guard import ReleaseGuard
from assay.release.hallmarks import (
    ArtifactRef,
    Check,
    Hallmark,
    HallmarkDraft,
    HallmarkStatus,
    HallmarkStore,
    Scope,
    new_hallmark_id,
)
from assay.release.routes import RouteStore
from assay.schemas.common import HealthStatus
from assay.schemas.deployment import EndpointHealth, TrafficSplit
from assay.schemas.evaluation import PolicyReference

MODEL = "churn_model"
ROUTE = "assay-churn-model"
POLICY = PolicyReference(name="default", digest="sha256:" + "b" * 64, source="profile")


@pytest.fixture
def keyring(settings, tmp_path) -> Keyring:
    release = settings.release.model_copy(update={"signing_key_path": tmp_path / "k.pem"})
    return Keyring(settings.model_copy(update={"release": release}))


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def hallmarks(db, keyring, repo) -> HallmarkStore:
    return HallmarkStore(db, keyring, AuditLog(db))


@pytest.fixture
def routes(db, repo) -> RouteStore:
    return RouteStore(db, AuditLog(db))


def _guard(routes, hallmarks, repo, settings, cache_seconds: float = 2.0) -> ReleaseGuard:
    release = settings.release.model_copy(update={"cache_seconds": cache_seconds})
    return ReleaseGuard(
        routes=routes,
        hallmarks=hallmarks,
        repository=repo,
        settings=settings.model_copy(update={"release": release}),
    )


@pytest.fixture
def guard(routes, hallmarks, repo, settings) -> ReleaseGuard:
    return _guard(routes, hallmarks, repo, settings)


def _issue(
    hallmarks: HallmarkStore,
    repo: ArtifactRepository,
    version: int,
    stage: str = "production",
    route: str = ROUTE,
    expires_at: str | None = None,
) -> Hallmark:
    record, _ = repo.record_model(
        MODEL, version, artifact_sha256=f"{version:064x}", signature=None
    )
    draft = HallmarkDraft(
        id=new_hallmark_id(),
        artifact=ArtifactRef(kind="model", name=MODEL, version=version, digest=record.digest),
        scope=Scope(route=route, stage=stage),
        policy=POLICY,
        checks=(Check(name="f1", passed=True),),
        requested_by="alice",
    )
    return hallmarks.issue(draft, expires_at=expires_at)


def _allow(guard: ReleaseGuard, version: int, role: str = "traffic") -> str:
    return guard.authorize(
        ROUTE, kind="model", name=MODEL, version=version, role=role  # type: ignore[arg-type]
    ).hallmark_id


# --------------------------------------------------------------------------- #
# The route store
# --------------------------------------------------------------------------- #
def test_a_route_starts_at_revision_one_with_its_history_and_audit_event(
    routes, hallmarks, repo, db
):
    first = _issue(hallmarks, repo, 1)
    route = routes.update(
        ROUTE,
        kind="model",
        action="traffic",
        actor="alice",
        reason="first rollout",
        hallmark_id=first.id,
        traffic={first.id: 100},
    )
    assert (route.revision, route.traffic, route.current) == (1, {first.id: 100.0}, None)
    [change] = routes.history(ROUTE)
    assert (change.revision, change.action, change.actor) == (1, "traffic", "alice")
    [event] = AuditLog(db).recent(action="route.traffic")
    assert event["state_before"] is None
    assert event["state_after"]["traffic"] == {first.id: 100.0}
    assert event["hallmark_id"] == first.id
    assert AuditLog(db).verify().ok


def test_every_change_is_a_new_revision_kept_in_history(routes, hallmarks, repo):
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 90, two.id: 10}
    )
    route = routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={two.id: 100}
    )
    assert route.revision == 3
    assert [c.revision for c in routes.history(ROUTE)] == [3, 2, 1]
    assert routes.history(ROUTE)[1].traffic == {one.id: 90.0, two.id: 10.0}
    assert [r.name for r in routes.all()] == [ROUTE]


def test_a_route_names_only_hallmarks_that_cover_it(routes, hallmarks, repo):
    elsewhere = _issue(hallmarks, repo, 1, route="assay-other-model")
    with pytest.raises(HallmarkNotFoundError):
        routes.update(
            ROUTE, kind="model", action="traffic", actor="a", traffic={"hm_" + "0" * 32: 100}
        )
    with pytest.raises(HallmarkError, match="covers route"):
        routes.update(
            ROUTE, kind="model", action="traffic", actor="a", traffic={elsewhere.id: 100}
        )
    own = _issue(hallmarks, repo, 2)
    with pytest.raises(HallmarkError, match="is for a model"):
        routes.update(ROUTE, kind="prompt", action="traffic", actor="a", traffic={own.id: 100})
    assert routes.find(ROUTE) is None  # nothing was written


def test_traffic_weights_sum_to_100(routes, hallmarks, repo):
    one = _issue(hallmarks, repo, 1)
    with pytest.raises(ValueError, match="sum to 100"):
        routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 60})
    with pytest.raises(ValueError, match="unknown route field"):
        routes.update(ROUTE, kind="model", action="traffic", actor="a", colour="red")


def test_a_stale_revision_is_a_conflict(routes, hallmarks, repo):
    one = _issue(hallmarks, repo, 1)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    with pytest.raises(RouteConflictError, match="revision 1, not 0"):
        routes.update(
            ROUTE,
            kind="model",
            action="traffic",
            actor="b",
            expected_revision=0,
            traffic={one.id: 100},
        )
    with pytest.raises(HallmarkError, match="is a model route"):
        routes.update(ROUTE, kind="prompt", action="traffic", actor="a")


def test_settling_makes_the_primary_current_and_remembers_the_one_before(
    routes, hallmarks, repo
):
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    routes.settle(ROUTE, kind="model", action="promote", actor="a")
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={two.id: 100})
    route = routes.settle(ROUTE, kind="model", action="promote", actor="a")
    assert (route.current, route.previous) == (two.id, one.id)
    # Settling on the same hallmark again keeps what came before it.
    again = routes.settle(ROUTE, kind="model", action="promote", actor="a", current=two.id)
    assert (again.current, again.previous) == (two.id, one.id)
    with pytest.raises(RouteNotFoundError):
        routes.settle("nowhere", kind="model", action="promote", actor="a")


def test_teardown_empties_the_route_and_remembers_its_last_hallmark(routes, hallmarks, repo):
    one = _issue(hallmarks, repo, 1)
    routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100}, current=one.id
    )
    route = routes.teardown(ROUTE, actor="ops")
    assert route is not None
    assert (route.traffic, route.shadow, route.current, route.previous) == (
        {},
        (),
        None,
        one.id,
    )
    assert routes.teardown("never-routed", actor="ops") is None


# --------------------------------------------------------------------------- #
# The guard
# --------------------------------------------------------------------------- #
def test_traffic_is_served_only_under_a_hallmark_in_the_route(routes, hallmarks, repo, guard):
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    assert _allow(guard, 1) == one.id
    # v2 holds a valid production hallmark, but the route does not send it traffic.
    with pytest.raises(NoValidHallmarkError, match=r"not covered .* traffic of route"):
        _allow(guard, 2)
    assert _allow(guard, 2, "pin") == two.id  # a pin may name it


def test_the_current_hallmark_serves_while_the_next_step_is_written(
    routes, hallmarks, repo, guard
):
    """A rollout writes the route first; the provider routes the old split until
    it has loaded the new one, and the current hallmark keeps covering it."""
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100}, current=one.id
    )
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={two.id: 100})
    assert _allow(guard, 1) == one.id
    assert _allow(guard, 2) == two.id


def test_a_revoked_hallmark_stops_serving_at_once(routes, hallmarks, repo, guard):
    one = _issue(hallmarks, repo, 1)
    routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100}, current=one.id
    )
    assert _allow(guard, 1) == one.id  # now cached
    hallmarks.move(one.id, HallmarkStatus.REVOKED, actor="carol", reason="incident 9")
    with pytest.raises(NoValidHallmarkError, match="is revoked"):
        _allow(guard, 1)


def test_an_expired_hallmark_does_not_serve(routes, hallmarks, repo, guard):
    old = _issue(hallmarks, repo, 1, expires_at="2000-01-01T00:00:00.000Z")
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={old.id: 100})
    with pytest.raises(NoValidHallmarkError, match="expired"):
        _allow(guard, 1)


def test_a_changed_artifact_record_stops_its_hallmark_serving(
    routes, hallmarks, repo, guard, db
):
    one = _issue(hallmarks, repo, 1)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    db.execute(
        "UPDATE artifacts SET content = REPLACE(content, ?, ?) WHERE name = ? AND version = ?",
        (f"{1:064x}", "f" * 64, MODEL, 1),
    )
    guard.clear()
    with pytest.raises(NoValidHallmarkError, match="no longer bears the digest"):
        _allow(guard, 1)


def test_pins_and_the_fallback_need_a_production_hallmark(hallmarks, repo, guard):
    staged = _issue(hallmarks, repo, 1, stage="staging")
    for role in ("pin", "fallback"):
        with pytest.raises(NoValidHallmarkError, match="no valid production hallmark"):
            _allow(guard, 1, role)
    released = _issue(hallmarks, repo, 1)
    assert _allow(guard, 1, "pin") == released.id
    assert _allow(guard, 1, "fallback") == released.id
    assert staged.id != released.id


def test_with_nothing_routed_only_a_production_hallmark_serves(hallmarks, repo, guard):
    """A deployment made before routes existed refuses until it gets one (B14)."""
    with pytest.raises(NoValidHallmarkError, match="assay release adopt"):
        _allow(guard, 3)
    covering = _issue(hallmarks, repo, 3)
    assert _allow(guard, 3) == covering.id


def test_a_shadow_needs_a_hallmark_in_the_shadow_set(routes, hallmarks, repo, guard):
    live, staged = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2, stage="staging")
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={live.id: 100})
    with pytest.raises(NoValidHallmarkError, match="shadow set"):
        _allow(guard, 2, "shadow")
    routes.update(ROUTE, kind="model", action="traffic", actor="a", shadow=[staged.id])
    assert _allow(guard, 2, "shadow") == staged.id
    # A staging hallmark never covers live traffic, wherever it is put (I6).
    routes.update(
        ROUTE, kind="model", action="traffic", actor="a", traffic={live.id: 50, staged.id: 50}
    )
    with pytest.raises(NoValidHallmarkError, match="staging hallmark"):
        _allow(guard, 2)


def test_answers_are_cached_for_at_most_cache_seconds(routes, hallmarks, repo, settings, db):
    one = _issue(hallmarks, repo, 1)
    routes.update(ROUTE, kind="model", action="traffic", actor="a", traffic={one.id: 100})
    cached = _guard(routes, hallmarks, repo, settings, cache_seconds=60)
    uncached = _guard(routes, hallmarks, repo, settings, cache_seconds=0)
    assert _allow(cached, 1) == _allow(uncached, 1) == one.id
    # Another process revokes it: no change notice reaches this one.
    db.execute("UPDATE hallmarks SET status = 'revoked' WHERE id = ?", (one.id,))
    assert _allow(cached, 1) == one.id
    with pytest.raises(NoValidHallmarkError):
        _allow(uncached, 1)
    cached.clear()
    with pytest.raises(NoValidHallmarkError):
        _allow(cached, 1)


# --------------------------------------------------------------------------- #
# The governed provider
# --------------------------------------------------------------------------- #
class Recorder(DeploymentProvider):
    """Records what it is asked to apply, and what the route said at that moment."""

    name = "recorder"

    def __init__(self, routes: RouteStore, fail: bool = False) -> None:
        self.routes = routes
        self.fail = fail
        self.applied: list[tuple[dict[int, float], int | None, Any]] = []
        self.torn_down = False

    def apply(self, endpoint_name, model_name, traffic, shadow_version=None, metadata=None):
        if self.fail:
            raise RuntimeError("the candidate could not be loaded")
        route = self.routes.find(endpoint_name)
        self.applied.append((dict(traffic.weights), shadow_version, route))
        return {}

    def status(self, endpoint_name):
        return {}

    def health_check(self, endpoint_name, model_name):
        return EndpointHealth(endpoint_name=endpoint_name, status=HealthStatus.HEALTHY)

    def teardown(self, endpoint_name):
        self.torn_down = True


def _governed(routes, hallmarks, fail: bool = False) -> tuple[GovernedProvider, Recorder]:
    inner = Recorder(routes, fail)
    return GovernedProvider(inner, routes, hallmarks), inner


def test_a_traffic_change_is_written_to_the_route_before_it_is_applied(
    routes, hallmarks, repo, db
):
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    provider, inner = _governed(routes, hallmarks)
    provider.apply(ROUTE, MODEL, TrafficSplit.all_to(1), metadata={"actor": "alice"})
    provider.apply(
        ROUTE,
        MODEL,
        TrafficSplit(weights={1: 90.0, 2: 10.0}),
        metadata={"hallmark_id": two.id, "candidate_version": 2, "actor": "alice"},
    )
    weights, _, route_at_apply = inner.applied[-1]
    assert weights == {1: 90.0, 2: 10.0}
    assert route_at_apply.traffic == {one.id: 90.0, two.id: 10.0}
    assert [c.actor for c in routes.history(ROUTE)] == ["alice", "alice"]
    [event, _] = AuditLog(db).recent(action="route.traffic")
    assert event["hallmark_id"] == two.id
    assert event["detail"]["versions"] == {"1": 90.0, "2": 10.0}


def test_a_version_without_a_hallmark_moves_no_traffic(routes, hallmarks, repo):
    one = _issue(hallmarks, repo, 1)
    provider, inner = _governed(routes, hallmarks)
    provider.apply(ROUTE, MODEL, TrafficSplit.all_to(1))
    with pytest.raises(NoValidHallmarkError, match="v7 has no valid production hallmark"):
        provider.apply(ROUTE, MODEL, TrafficSplit(weights={1: 50.0, 7: 50.0}))
    assert len(inner.applied) == 1
    assert routes.get(ROUTE).traffic == {one.id: 100.0}


def test_a_named_hallmark_must_carry_the_candidate(routes, hallmarks, repo):
    _issue(hallmarks, repo, 1)
    two = _issue(hallmarks, repo, 2)
    hallmarks.move(two.id, HallmarkStatus.REVOKED, actor="carol", reason="withdrawn")
    provider, inner = _governed(routes, hallmarks)
    with pytest.raises(NoValidHallmarkError, match="it is revoked"):
        provider.apply(
            ROUTE,
            MODEL,
            TrafficSplit.all_to(2),
            metadata={"hallmark_id": two.id, "candidate_version": 2},
        )
    assert inner.applied == []


def test_a_staging_hallmark_carries_shadow_but_never_live_traffic(routes, hallmarks, repo):
    live = _issue(hallmarks, repo, 1)
    staged = _issue(hallmarks, repo, 2, stage="staging")
    provider, _ = _governed(routes, hallmarks)
    provider.apply(ROUTE, MODEL, TrafficSplit.all_to(1), shadow_version=2)
    route = routes.get(ROUTE)
    assert (route.traffic, route.shadow) == ({live.id: 100.0}, (staged.id,))
    with pytest.raises(NoValidHallmarkError, match="no valid production hallmark"):
        provider.apply(ROUTE, MODEL, TrafficSplit.all_to(2))


def test_a_failed_apply_puts_the_route_back(routes, hallmarks, repo):
    one, two = _issue(hallmarks, repo, 1), _issue(hallmarks, repo, 2)
    working, _ = _governed(routes, hallmarks)
    working.apply(ROUTE, MODEL, TrafficSplit.all_to(1))
    failing, _ = _governed(routes, hallmarks, fail=True)
    with pytest.raises(RuntimeError):
        failing.apply(ROUTE, MODEL, TrafficSplit.all_to(2))
    route = routes.get(ROUTE)
    assert route.traffic == {one.id: 100.0}
    assert route.revision == 3  # written, then written back
    assert "restored" in (routes.history(ROUTE)[0].reason or "")
    assert two.id not in route.hallmark_ids()


def test_teardown_is_recorded_on_the_route(routes, hallmarks, repo):
    one = _issue(hallmarks, repo, 1)
    provider, inner = _governed(routes, hallmarks)
    provider.apply(ROUTE, MODEL, TrafficSplit.all_to(1))
    routes.settle(ROUTE, kind="model", action="promote", actor="a")
    provider.teardown(ROUTE, actor="ops")
    route = routes.get(ROUTE)
    assert inner.torn_down
    assert (route.traffic, route.current, route.previous) == ({}, None, one.id)
    assert routes.history(ROUTE)[0].action == "teardown"
