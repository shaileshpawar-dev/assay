"""The release controller (Phase 3, docs/gateway.md, The release controller).

A canary run steps a prompt hallmark through shares of its route's traffic,
holding the canary's own calls in each step to the SLOs of the policy in
force. The clock is the test's: each call is traced at a time the test sets,
and the run is advanced at the times the test names.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from assay.core.exceptions import (
    CanaryNotFoundError,
    CanaryRunningError,
    PolicyError,
    PromotionRefusedError,
)
from assay.golden.sets import load_manifest
from assay.llmops.token_tracking import TraceStore
from assay.policy.active import GATE_POLICY, active_policy
from assay.policy.spec import SloRules, parse_policy
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.controller import (
    CANCELLED,
    FAILED,
    INCONCLUSIVE,
    INTERRUPTED,
    RUNNING,
    SETTLED,
    WITHDRAWN,
    CanaryController,
    advance_running,
    canary_steps,
    judge,
)
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.promotion import PromptRoutes
from assay.release.routes import get_route_store
from assay.release.usage import Usage
from assay.schemas.llm import TokenUsage

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"
T0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


class Clock:
    """The test's clock: it moves only when the test moves it."""

    def __init__(self, at: datetime) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at

    def to(self, seconds: float) -> datetime:
        self.at = T0 + timedelta(seconds=seconds)
        return self.at


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def released(repo):
    """Two prompt versions with valid production hallmarks; the first serves."""
    register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    first = _hallmark(_prompt(repo).version)
    second = _hallmark(_prompt(repo, parameters={"max_tokens": 120}).version)
    PromptRoutes().promote(ROUTE, first, actor="carol")
    return first, second


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
def controller(clock) -> CanaryController:
    return CanaryController(clock=clock)


def _prompt(repo, **changes):
    record, _ = register_artifact(
        repo, "prompt", "support-summary", {**PROMPT, **changes}, author="alice"
    )
    return record


def _hallmark(version, stage="production"):
    return get_decision_service().request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=version,
            stage=stage,
            golden_set="support-triage",
        ),
        actor="bob",
    )


def _at(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _calls(db, hallmark, n, seconds, *, failed=0, cost=0.0, latency_ms=120.0, invalid=0):
    """``n`` of ``hallmark``'s calls, traced ``seconds`` after T0: the first
    ``failed`` failed, and the next ``invalid`` answered off the schema."""
    store = TraceStore(db=db)
    for i in range(n):
        ok = i >= failed
        trace = store.record(
            request_id=f"r-{seconds}-{i}",
            provider="openai_compatible",
            model="stub-model",
            usage=TokenUsage(input_tokens=40, output_tokens=20),
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
            route=ROUTE,
            hallmark_id=hallmark.id,
            variant="canary",
            status="ok" if ok else "upstream_failed",
            output_valid=(not failed <= i < failed + invalid) if ok else None,
        )
        db.execute(
            "UPDATE llm_traces SET created_at = ? WHERE id = ?",
            (_at(T0 + timedelta(seconds=seconds)), trace.id),
        )


def _policy(repo, **slo):
    """``default``: the decision rules in force, with these SLOs."""
    rules = active_policy(repository=repo).policy.decision_content()
    record, _ = register_artifact(
        repo, "policy", GATE_POLICY, {**rules, "gateway": {"slo": slo}}, author="carol"
    )
    return record


def _route():
    return get_route_store().get(ROUTE)


def _history():
    """The route's history, oldest first: (action, traffic, reason)."""
    return [
        (change.action, change.traffic, change.reason or "")
        for change in reversed(get_route_store().history(ROUTE, 100))
    ]


def _usage(**figures) -> Usage:
    base = {
        "hallmark_id": "hm_x",
        "since": "",
        "until": "",
        "calls": 20,
        "errors": 0,
        "error_rate": 0.0,
        "invalid_outputs": 0,
        "invalid_output_rate": 0.0,
        "blocked": 0,
        "masked": 0,
        "cost_usd": 0.0,
        "cost_per_1k_usd": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_p50_ms": 100.0,
        "latency_p95_ms": 150.0,
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "shadow_calls": 0,
        "shadow_cost_usd": 0.0,
    }
    return Usage(**{**base, **figures})


# --------------------------------------------------------------------------- #
# Steps and SLOs
# --------------------------------------------------------------------------- #
def test_steps_rise_and_always_end_at_100():
    assert canary_steps([10, 50]) == (10.0, 50.0, 100.0)
    assert canary_steps([10, 50, 100]) == (10.0, 50.0, 100.0)
    assert canary_steps([100]) == (100.0,)
    assert canary_steps([2.5]) == (2.5, 100.0)


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        ([], "at least one step"),
        ([0, 50], "above 0 and at most 100, not 0"),
        ([10, 101], "not 101"),
        ([50, 10], "each share is larger than the one before"),
        ([10, 10, 100], "each share is larger than the one before"),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "at most 10 steps"),
    ],
)
def test_steps_that_do_not_rise_to_100_are_refused(steps, reason):
    with pytest.raises(PromotionRefusedError, match=reason):
        canary_steps(steps)


def test_each_slo_a_step_breaks_is_named_with_its_figure():
    slo = SloRules(max_cost_per_1k_usd=1.0, max_p95_latency_ms=500)
    usage = _usage(
        error_rate=0.1, invalid_output_rate=0.25, cost_per_1k_usd=2.5, latency_p95_ms=812.0
    )

    breaches = judge(usage, slo)

    assert [b.slo for b in breaches] == [
        "max_error_rate",
        "max_invalid_output_rate",
        "max_cost_per_1k_usd",
        "max_p95_latency_ms",
    ]
    assert [b.text() for b in breaches] == [
        "error rate 10.0%, over the 5.0% allowed",
        "invalid-output rate 25.0%, over the 10.0% allowed",
        "cost per 1,000 calls $2.5000, over the $1 allowed",
        "p95 latency 812 ms, over the 500 ms allowed",
    ]


def test_a_figure_at_its_limit_or_without_data_breaks_nothing():
    slo = SloRules(max_cost_per_1k_usd=1.0, max_p95_latency_ms=500)
    assert judge(_usage(error_rate=0.05, cost_per_1k_usd=1.0, latency_p95_ms=500.0), slo) == []
    assert judge(_usage(invalid_output_rate=None, latency_p95_ms=None), slo) == []
    # An SLO the policy leaves unset is not checked at all.
    assert judge(_usage(cost_per_1k_usd=99.0, latency_p95_ms=9999.0), SloRules()) == []


# --------------------------------------------------------------------------- #
# A run, step by step
# --------------------------------------------------------------------------- #
def test_a_canary_that_holds_steps_10_50_100_and_settles(released, controller, clock, db):
    first, second = released

    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    assert run.status == RUNNING and run.steps == (10.0, 50.0, 100.0)
    assert _route().traffic == {first.id: 90.0, second.id: 10.0}
    assert _route().current == first.id

    # Within the step, its calls are watched and recorded, and nothing moves.
    _calls(db, second, 20, 10)
    clock.to(30)
    run = controller.advance(run.id)
    assert (run.status, run.step_index) == (RUNNING, 0)
    assert (run.results[-1].outcome, run.results[-1].calls) == ("watching", 20)

    # Once the step has held for its time, the next share.
    clock.to(60)
    run = controller.advance(run.id)
    assert run.step_index == 1 and run.results[0].outcome == "held"
    assert _route().traffic == {first.id: 50.0, second.id: 50.0}

    _calls(db, second, 20, 70)
    run = controller.advance(run.id, now=clock.to(120))
    assert run.step_index == 2
    # All of the traffic, still watched: the canary is not yet the current one.
    assert _route().traffic == {second.id: 100.0} and _route().current == first.id

    _calls(db, second, 20, 130)
    run = controller.advance(run.id, now=clock.to(180))

    assert run.status == SETTLED
    route = _route()
    assert (route.current, route.previous, route.traffic) == (
        second.id,
        first.id,
        {second.id: 100.0},
    )
    assert [r.outcome for r in run.results] == ["held", "held", "held"]
    assert [action for action, _, _ in _history()] == [
        "promote",
        "traffic",
        "traffic",
        "traffic",
        "promote",
    ]
    assert f"run {run.id}" in _history()[-1][2]
    # A settled run is over: advancing it again changes nothing.
    assert controller.advance(run.id, now=clock.to(999)).status == SETTLED
    assert _route().revision == route.revision


def test_a_breach_withdraws_the_canary_at_once_and_says_which_slo_broke(
    released, controller, clock, db
):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=300, actor="pat")

    # 3 of 20 calls failed: 15%, over the policy's 5%. The step has run for
    # ten seconds of its five minutes; the canary does not keep its share.
    _calls(db, second, 20, 5, failed=3)
    run = controller.advance(run.id, now=clock.to(10))

    assert run.status == WITHDRAWN
    assert _route().traffic == {first.id: 100.0} and _route().current == first.id
    [step] = run.results
    assert step.outcome == "broke" and (step.calls, step.errors) == (20, 3)
    assert [b["slo"] for b in step.breaches] == ["max_error_rate"]
    action, traffic, reason = _history()[-1]
    assert (action, traffic) == ("rollback", {first.id: 100.0})
    assert "error rate 15.0%, over the 5.0% allowed, over 20 calls" in reason
    # The canary never held more than its first share.
    assert max(t.get(second.id, 0.0) for _, t, _ in _history()) == 10.0
    # The audit log has the figures, beside the route's own event.
    events = db.query(
        "SELECT action, detail FROM audit_log WHERE action IN (?, ?) ORDER BY seq",
        ("route.rollback", "canary.withdrawn"),
    )
    assert [e["action"] for e in events] == ["route.rollback", "canary.withdrawn"]
    detail = json.loads(events[0]["detail"])
    assert detail["breaches"][0]["observed"] == pytest.approx(0.15)
    assert detail["controller"] == run.id


@pytest.mark.parametrize(
    ("slo", "calls", "broken"),
    [
        ({"max_cost_per_1k_usd": 1.0}, {"cost": 0.01}, "cost per 1,000 calls $10.0000"),
        ({"max_p95_latency_ms": 500}, {"latency_ms": 900.0}, "p95 latency 900 ms"),
        ({}, {"invalid": 4}, "invalid-output rate 20.0%"),
    ],
)
def test_each_slo_in_the_policy_can_withdraw_a_canary(
    released, controller, clock, db, repo, slo, calls, broken
):
    first, second = released
    _policy(repo, **slo)
    run = controller.start(ROUTE, second.id, steps=[10], step_seconds=60, actor="pat")

    _calls(db, second, 20, 5, **calls)
    run = controller.advance(run.id, now=clock.to(10))

    assert run.status == WITHDRAWN
    assert broken in run.outcome
    assert _route().traffic == {first.id: 100.0}


def test_the_slos_are_the_policys_in_force_when_the_step_is_judged(
    released, controller, clock, db, repo
):
    _, second = released
    _policy(repo, max_error_rate=0.5, min_calls_per_step=4)
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    # 1 failure in 4 is 25%: within this policy's 50%, so the step holds.
    _calls(db, second, 4, 10, failed=1)
    run = controller.advance(run.id, now=clock.to(60))
    assert (run.status, run.step_index) == (RUNNING, 1)

    # A stricter policy applies from the next judgement on.
    _policy(repo, max_error_rate=0.1, min_calls_per_step=4)
    _calls(db, second, 4, 70, failed=1)
    run = controller.advance(run.id, now=clock.to(75))
    assert run.status == WITHDRAWN and "error rate 25.0%, over the 10.0%" in run.outcome


def test_too_few_calls_wait_one_more_step_then_the_run_is_inconclusive(
    released, controller, clock, db
):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")
    _calls(db, second, 5, 10)

    # The step's time is up, but 5 calls prove nothing: it waits.
    assert controller.advance(run.id, now=clock.to(60)).status == RUNNING
    assert controller.advance(run.id, now=clock.to(119)).status == RUNNING
    run = controller.advance(run.id, now=clock.to(120))

    assert run.status == INCONCLUSIVE
    assert run.results[-1].outcome == "too_few_calls"
    assert "5 of the 20 calls a step needs came in 120 s" in run.outcome
    # Nothing was proven either way: the route stays as the step left it.
    assert _route().traffic == {first.id: 90.0, second.id: 10.0}


def test_calls_that_come_while_the_step_waits_let_it_advance(released, controller, clock, db):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")
    _calls(db, second, 5, 10)
    assert controller.advance(run.id, now=clock.to(60)).status == RUNNING

    _calls(db, second, 15, 70)
    run = controller.advance(run.id, now=clock.to(75))

    assert (run.status, run.step_index) == (RUNNING, 1)
    assert _route().traffic == {first.id: 50.0, second.id: 50.0}


# --------------------------------------------------------------------------- #
# What stops a run
# --------------------------------------------------------------------------- #
def test_a_route_moved_by_anyone_else_stops_the_run_and_is_left_as_it_is(
    released, controller, clock, db
):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    # An operator takes the canary out by hand.
    PromptRoutes().promote(ROUTE, first, actor="carol", reason="by hand")
    moved = _route()
    _calls(db, second, 20, 10)
    run = controller.advance(run.id, now=clock.to(60))

    assert run.status == INTERRUPTED
    assert "was moved by someone else" in run.outcome
    assert _route() == moved


def test_a_revoked_canary_is_withdrawn_by_the_sweep_and_the_run_stops(
    released, controller, clock, db
):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    get_decision_service().revoke(second.id, actor="carol", reason="leaks the ticket id")
    run = controller.advance(run.id, now=clock.to(5))

    assert run.status == INTERRUPTED
    assert _route().traffic == {first.id: 100.0}


def test_a_canary_that_can_no_longer_serve_is_withdrawn_rather_than_advanced(
    released, controller, clock, db, monkeypatch
):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")
    _calls(db, second, 20, 10)

    def refused(self, route_name, record, strategy):
        raise PromotionRefusedError(f"hallmark {record.id} no longer holds: golden set moved")

    monkeypatch.setattr(PromptRoutes, "check", refused)
    run = controller.advance(run.id, now=clock.to(60))

    assert run.status == WITHDRAWN
    assert "golden set moved" in run.outcome
    assert _route().traffic == {first.id: 100.0}
    # Its calls held: the step says so, though the canary went no further.
    assert run.results[-1].outcome == "held"


def test_cancelling_leaves_the_route_as_its_last_step_left_it(released, controller, clock):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    cancelled = controller.cancel(ROUTE, actor="carol", reason="finishing by hand")

    assert cancelled.id == run.id and cancelled.status == CANCELLED
    assert "cancelled by carol at step 1 of 3 (10%) (finishing by hand)" in cancelled.outcome
    assert cancelled.results[-1].outcome == "stopped"
    assert _route().traffic == {first.id: 90.0, second.id: 10.0}
    assert controller.advance(run.id, now=clock.to(999)).status == CANCELLED
    with pytest.raises(CanaryNotFoundError):
        controller.cancel(ROUTE, actor="carol")


def test_a_run_that_fails_leaves_the_route_as_it_is(released, controller, clock, monkeypatch):
    first, second = released
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")

    def broken(*args, **kwargs):
        raise RuntimeError("the trace store is unreadable")

    monkeypatch.setattr("assay.release.controller.usage_for", broken)
    run = controller.advance(run.id, now=clock.to(60))

    assert run.status == FAILED and "the trace store is unreadable" in run.outcome
    assert _route().traffic == {first.id: 90.0, second.id: 10.0}


# --------------------------------------------------------------------------- #
# Starting a run
# --------------------------------------------------------------------------- #
def test_one_run_moves_a_route_at_a_time(released, controller):
    _, second = released
    controller.start(ROUTE, second.id, steps=[10], step_seconds=60, actor="pat")

    with pytest.raises(CanaryRunningError) as caught:
        controller.start(ROUTE, second.id, steps=[10], step_seconds=60, actor="sam")
    assert caught.value.http_status == 409

    # Once it is over, the route takes another.
    controller.cancel(ROUTE, actor="pat")
    assert controller.start(ROUTE, second.id, steps=[25], actor="sam").status == RUNNING


def test_the_database_itself_lets_one_run_per_route_be_running(db):
    """The lock is the partial unique index, so two processes starting a run
    at the same moment cannot both win, whatever either read first."""
    insert = (
        "INSERT INTO canary_runs (id, route, hallmark_id, baseline_id, steps, step_seconds, "
        "status, step_index, revision, created_at, updated_at) "
        "VALUES (?, ?, 'hm_a', 'hm_b', '[100]', 60, ?, 0, 1, 'x', 'x')"
    )
    db.execute(insert, ("cr_1", ROUTE, "running"))
    db.execute(insert, ("cr_2", ROUTE, "withdrawn"))
    db.execute(insert, ("cr_3", "other/route", "running"))
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(insert, ("cr_4", ROUTE, "running"))


def test_a_shadow_that_becomes_the_canary_is_no_longer_mirrored(released, controller):
    _, second = released
    PromptRoutes().promote(ROUTE, second, strategy="shadow", actor="carol")

    controller.start(ROUTE, second.id, steps=[10], step_seconds=60, actor="pat")

    assert _route().shadow == ()


def test_a_canary_needs_a_production_hallmark_and_a_route_served_by_another(
    released, controller, repo
):
    first, second = released
    staging = _hallmark(_prompt(repo, parameters={"max_tokens": 90}).version, stage="staging")
    third = _hallmark(_prompt(repo, parameters={"max_tokens": 60}).version)

    with pytest.raises(PromotionRefusedError, match="only a production hallmark"):
        controller.start(ROUTE, staging.id, actor="pat")
    with pytest.raises(PromotionRefusedError, match="already serves route"):
        controller.start(ROUTE, first.id, actor="pat")
    with pytest.raises(PromotionRefusedError, match="from 1 second"):
        controller.start(ROUTE, second.id, step_seconds=0, actor="pat")

    # Another canary already shares the traffic.
    PromptRoutes().promote(ROUTE, third, strategy="canary", weight=5, actor="carol")
    with pytest.raises(PromotionRefusedError, match="already splits its traffic"):
        controller.start(ROUTE, second.id, actor="pat")


def test_a_route_nothing_serves_takes_no_canary(repo, controller):
    register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    hallmark = _hallmark(_prompt(repo).version)

    with pytest.raises(PromotionRefusedError, match="nothing serves route"):
        controller.start(ROUTE, hallmark.id, actor="pat")


def test_the_default_steps_and_step_time_come_from_the_deployment_settings(
    released, controller, settings
):
    _, second = released

    run = controller.start(ROUTE, second.id, actor="pat")

    assert run.steps == canary_steps(settings.deployment.canary_steps)
    assert run.step_seconds == settings.deployment.canary_step_seconds
    view = run.view()
    assert (view["step"], view["of"], view["weight"]) == (1, len(run.steps), run.steps[0])
    assert view["step_ends_at"] < view["waits_until"]


def test_the_heartbeat_advances_every_running_run(released, db):
    _, second = released
    run = CanaryController().start(ROUTE, second.id, steps=[10], step_seconds=1, actor="pat")
    _calls(db, second, 20, 0, failed=20)
    db.execute(
        "UPDATE llm_traces SET created_at = ? WHERE hallmark_id = ?",
        (run.step_started_at, second.id),
    )

    [advanced] = advance_running()

    assert advanced.id == run.id and advanced.status == WITHDRAWN


def _graded_policy(repo, needed):
    """The rules in force, with online quality held to ``needed`` grades a side."""
    rules = active_policy(repository=repo).policy.decision_content()
    gateway = {"slo": {"online_min_scored": needed}, "online": {"judge": "quality"}}
    register_artifact(repo, "policy", GATE_POLICY, {**rules, "gateway": gateway})


def _grade(db, hallmark, value, judge="quality|m|1"):
    """What the online evaluator writes for every call of ``hallmark``."""
    db.execute(
        "UPDATE llm_traces SET metadata = ? WHERE hallmark_id = ?",
        (json.dumps({"online_score": value, "online_judge": judge}), hallmark.id),
    )


def test_a_canary_graded_worse_is_withdrawn_when_the_step_ends(
    released, controller, clock, db, repo
):
    first, second = released
    _graded_policy(repo, 20)
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=300, actor="pat")
    _calls(db, second, 20, 5)
    _calls(db, first, 20, 6)
    _grade(db, first, 0.9)
    _grade(db, second, 0.5)

    # Quality is judged once, when the step's time is up, not at every tick.
    assert controller.advance(run.id, now=clock.to(10)).status == RUNNING
    run = controller.advance(run.id, now=clock.to(300))

    assert run.status == WITHDRAWN
    assert "online quality delta -0.4000 vs the baseline" in run.outcome
    assert [b["slo"] for b in run.results[-1].breaches] == ["online_quality"]
    assert _route().traffic == {first.id: 100.0}


def test_the_last_step_is_graded_against_the_baselines_earlier_calls(
    released, controller, clock, db, repo
):
    """At 100% the baseline serves nothing, so its calls come from before."""
    first, second = released
    _graded_policy(repo, 20)
    run = controller.start(ROUTE, second.id, steps=[50], step_seconds=60, actor="pat")
    _calls(db, second, 20, 5)
    _calls(db, first, 20, 6)
    _grade(db, first, 0.9)
    _grade(db, second, 0.9)
    run = controller.advance(run.id, now=clock.to(60))
    assert (run.status, run.step_index) == (RUNNING, 1)

    _calls(db, second, 20, 70)
    _grade(db, second, 0.4)
    run = controller.advance(run.id, now=clock.to(120))

    assert run.status == WITHDRAWN and "online quality" in run.outcome
    assert _route().traffic == {first.id: 100.0}


@pytest.mark.parametrize("judge", [None, "quality|another-model|1"])
def test_a_step_without_enough_comparable_grades_never_advances(
    released, controller, clock, db, repo, judge
):
    """None graded, or the sides graded by different judges: nothing is shown,
    so the canary neither advances nor is withdrawn."""
    first, second = released
    _graded_policy(repo, 20)
    run = controller.start(ROUTE, second.id, steps=[10, 50], step_seconds=60, actor="pat")
    _calls(db, second, 20, 5)
    _calls(db, first, 20, 6)
    if judge is not None:
        _grade(db, first, 0.9)
        _grade(db, second, 0.1, judge=judge)

    assert controller.advance(run.id, now=clock.to(60)).step_index == 0
    run = controller.advance(run.id, now=clock.to(120))

    assert run.status == INCONCLUSIVE
    assert run.results[-1].outcome == "too_few_scores"
    assert "of the baseline's were graded, of the 20 each needs" in run.outcome
    assert _route().traffic == {first.id: 90.0, second.id: 10.0}


def test_online_quality_without_a_judge_is_refused_and_defaults_keep_digests():
    with pytest.raises(PolicyError, match=r"needs online\.judge"):
        parse_policy({"gateway": {"slo": {"online_min_scored": 20}}})
    older = parse_policy({"gateway": {"slo": {"max_error_rate": 0.2}}}).content()
    assert "online" not in older["gateway"]
    assert not [k for k in older["gateway"]["slo"] if k.startswith("online")]
