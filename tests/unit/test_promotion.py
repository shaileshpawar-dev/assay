"""Promoting and rolling back prompt routes (docs/hallmarks.md, Routes).

A prompt route has nothing to load, so a promotion is one audited route
write. Only a hallmark that serves -- valid, signed, unexpired, for this route,
of a stage the strategy accepts, with every dependency still holding -- moves
a route.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assay.core.exceptions import PromotionRefusedError, RouteConflictError, RouteNotFoundError
from assay.golden.sets import load_manifest
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.hallmarks import HallmarkStatus
from assay.release.promotion import PromptRoutes, previous_valid
from assay.release.routes import get_route_store

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def decisions(repo):
    register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    return get_decision_service()


@pytest.fixture
def routes() -> PromptRoutes:
    return PromptRoutes()


def _hallmark(repo, decisions, max_tokens=200, stage="production", route=None):
    record, _ = register_artifact(
        repo,
        "prompt",
        "support-summary",
        {**PROMPT, "parameters": {"temperature": 0, "max_tokens": max_tokens}},
        author="alice",
    )
    return decisions.request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=record.version,
            stage=stage,
            route=route,
            golden_set="support-triage",
        ),
        actor="bob",
    )


def _actions(limit=10):
    return [change.action for change in get_route_store().history(ROUTE, limit)]


# --------------------------------------------------------------------------- #
# direct
# --------------------------------------------------------------------------- #
def test_a_direct_promotion_moves_all_traffic_and_keeps_the_previous(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)

    created = routes.promote(ROUTE, first, actor="carol", reason="first release")
    assert (created.kind, created.current, created.previous) == ("prompt", first.id, None)
    assert created.traffic == {first.id: 100.0}

    moved = routes.promote(ROUTE, second, actor="carol")
    assert (moved.current, moved.previous) == (second.id, first.id)
    assert moved.traffic == {second.id: 100.0}
    assert _actions() == ["promote", "promote"]
    change = get_route_store().history(ROUTE, 2)[1]
    assert (change.actor, change.reason, change.hallmark_id) == (
        "carol",
        "first release",
        first.id,
    )


def test_blue_green_is_the_same_single_switch(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    route = routes.promote(ROUTE, first, strategy="blue_green", actor="carol")
    assert route.traffic == {first.id: 100.0}


def test_a_staging_hallmark_takes_no_live_traffic(repo, decisions, routes):
    staging = _hallmark(repo, decisions, stage="staging")
    for strategy in ("direct", "canary"):
        with pytest.raises(PromotionRefusedError, match="only a production hallmark"):
            routes.promote(ROUTE, staging, strategy=strategy, actor="carol")
    assert get_route_store().find(ROUTE) is None


def test_a_hallmark_for_another_route_or_kind_is_refused(repo, decisions, routes):
    # The gate refuses a prompt on a route it does not target; only a forced
    # hallmark covers one.
    other = decisions.force(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=_hallmark(repo, decisions).artifact.version,
            route="support/other",
            golden_set="support-triage",
        ),
        actor="operator",
        reason="test: a hallmark for another route",
    )
    with pytest.raises(PromotionRefusedError, match="covers route 'support/other'"):
        routes.promote(ROUTE, other, actor="carol")
    with pytest.raises(PromotionRefusedError, match="is promoted with"):
        routes.promote(ROUTE, other, strategy="sideways", actor="carol")


def test_a_hallmark_whose_upstream_changed_is_refused(
    repo, decisions, routes, settings, monkeypatch
):
    first = _hallmark(repo, decisions)
    monkeypatch.setattr(settings.invoke.endpoints["stub"], "model", "bigger-model")
    with pytest.raises(PromotionRefusedError, match="no longer holds: upstream stub"):
        routes.promote(ROUTE, first, actor="carol")


def test_a_revoked_hallmark_is_refused(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    decisions.revoke(first.id, actor="carol", reason="test")
    with pytest.raises(PromotionRefusedError, match="revoked"):
        routes.promote(ROUTE, decisions.store.get(first.id), actor="carol")


# --------------------------------------------------------------------------- #
# canary and shadow
# --------------------------------------------------------------------------- #
def test_a_canary_splits_traffic_with_the_serving_hallmark(repo, decisions, routes, settings):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)
    routes.promote(ROUTE, first, actor="carol")

    canary = routes.promote(ROUTE, second, strategy="canary", weight=30, actor="carol")
    assert canary.traffic == {first.id: 70.0, second.id: 30.0}
    assert canary.current == first.id  # still the one serving
    # Without a weight, the first canary step.
    step = float(settings.deployment.canary_steps[0])
    default = routes.promote(ROUTE, second, strategy="canary", actor="carol")
    assert default.traffic == {first.id: 100.0 - step, second.id: step}
    # A share of 100 is the whole route: the same as direct.
    done = routes.promote(ROUTE, second, strategy="canary", weight=100, actor="carol")
    assert (done.current, done.previous, done.traffic) == (
        second.id,
        first.id,
        {second.id: 100.0},
    )
    assert _actions(4) == ["promote", "traffic", "traffic", "promote"]


def test_a_canary_needs_another_hallmark_serving(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    with pytest.raises(PromotionRefusedError, match="nothing serves route"):
        routes.promote(ROUTE, first, strategy="canary", weight=10, actor="carol")
    routes.promote(ROUTE, first, actor="carol")
    with pytest.raises(PromotionRefusedError, match="already serves"):
        routes.promote(ROUTE, first, strategy="canary", weight=10, actor="carol")
    with pytest.raises(PromotionRefusedError, match="above 0 and at most 100"):
        routes.promote(ROUTE, first, strategy="canary", weight=0, actor="carol")


def test_a_shadow_takes_a_staging_hallmark_beside_live_traffic(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    staging = _hallmark(repo, decisions, max_tokens=80, stage="staging")
    with pytest.raises(PromotionRefusedError, match="nothing serves route"):
        routes.promote(ROUTE, staging, strategy="shadow", actor="carol")
    routes.promote(ROUTE, first, actor="carol")

    shadowed = routes.promote(ROUTE, staging, strategy="shadow", actor="carol")
    assert shadowed.shadow == (staging.id,)
    assert shadowed.traffic == {first.id: 100.0}
    with pytest.raises(PromotionRefusedError, match="already takes traffic"):
        routes.promote(ROUTE, first, strategy="shadow", actor="carol")


def test_a_promotion_from_a_stale_read_conflicts(repo, decisions, routes, monkeypatch):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)
    routes.promote(ROUTE, first, actor="carol")
    stale = get_route_store().get(ROUTE)
    routes.promote(ROUTE, second, actor="carol")
    # Read before the second promotion, written after it.
    monkeypatch.setattr(get_route_store(), "find", lambda name: stale)
    with pytest.raises(RouteConflictError, match="revision 2, not 1"):
        routes.promote(ROUTE, first, actor="carol")


# --------------------------------------------------------------------------- #
# rollback
# --------------------------------------------------------------------------- #
def test_a_rollback_returns_to_the_previous_hallmark(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)
    routes.promote(ROUTE, first, actor="carol")
    routes.promote(ROUTE, second, actor="carol")

    done = routes.rollback(ROUTE, actor="carol", reason="the summaries got longer")

    assert (done.rolled_back_from, done.rolled_back_to.id) == (second.id, first.id)
    assert (done.route.current, done.route.previous) == (first.id, second.id)
    assert done.route.traffic == {first.id: 100.0}
    assert _actions(1) == ["rollback"]


def test_a_rollback_skips_a_previous_hallmark_that_no_longer_serves(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)
    third = _hallmark(repo, decisions, max_tokens=60)
    for hallmark in (first, second, third):
        routes.promote(ROUTE, hallmark, actor="carol")
    # Moved in the store directly, so no route reacts to it.
    decisions.store.move(second.id, HallmarkStatus.REVOKED, actor="carol", reason="test")

    done = routes.rollback(ROUTE, actor="carol", reason="test")

    assert done.rolled_back_to.id == first.id


def test_a_rollback_with_nothing_to_return_to_is_refused(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    routes.promote(ROUTE, first, actor="carol")
    with pytest.raises(PromotionRefusedError, match="nothing to roll back to"):
        routes.rollback(ROUTE, actor="carol", reason="test")
    with pytest.raises(RouteNotFoundError):
        routes.rollback("support/missing", actor="carol", reason="test")


def test_previous_valid_never_returns_an_excluded_hallmark(repo, decisions, routes):
    first = _hallmark(repo, decisions)
    second = _hallmark(repo, decisions, max_tokens=120)
    routes.promote(ROUTE, first, actor="carol")
    route = routes.promote(ROUTE, second, actor="carol")
    store = get_route_store()

    def found(exclude):
        hit = previous_valid(
            route,
            exclude=exclude,
            routes=store,
            hallmarks=decisions.store,
            repository=repo,
        )
        return hit.id if hit is not None else None

    assert found({second.id}) == first.id
    assert found({first.id}) == second.id
    assert found({first.id, second.id}) is None


def test_a_rollback_never_hands_a_canary_all_of_the_traffic(repo, decisions, routes):
    """A hallmark that only held a canary's share is no rollback target."""
    first = _hallmark(repo, decisions)
    canary = _hallmark(repo, decisions, max_tokens=120)
    routes.promote(ROUTE, first, actor="carol")
    route = routes.promote(ROUTE, canary, strategy="canary", weight=20, actor="carol")

    found = previous_valid(
        route,
        exclude={first.id},
        routes=get_route_store(),
        hallmarks=decisions.store,
        repository=repo,
    )
    assert found is None
    with pytest.raises(PromotionRefusedError, match="nothing to roll back to"):
        routes.rollback(ROUTE, actor="carol", reason="test")
    assert get_route_store().get(ROUTE).traffic == {first.id: 80.0, canary.id: 20.0}
