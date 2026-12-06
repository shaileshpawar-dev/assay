"""Route budgets (Phase 3, docs/gateway.md, Policy).

A route's spend is the cost of its traced calls since its period began, in
UTC; once it reaches the budget, calls are refused until the period ends.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from assay.core.exceptions import BudgetExceededError
from assay.gateway.budgets import (
    budget_state,
    enforce_budget,
    period_bounds,
    route_budget,
)
from assay.llmops.token_tracking import TraceStore
from assay.policy.spec import BudgetRules
from assay.schemas.llm import TokenUsage

NOON = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)  # a Wednesday


def _at(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _spend(db, route: str, cost: float, at: datetime, variant: str = "primary") -> None:
    trace = TraceStore(db=db).record(
        request_id="r",
        provider="openai_compatible",
        model="stub-model",
        usage=TokenUsage(),
        latency_ms=1.0,
        estimated_cost_usd=cost,
        route=route,
        hallmark_id="hm_x",
        variant=variant,
    )
    db.execute("UPDATE llm_traces SET created_at = ? WHERE id = ?", (_at(at), trace.id))


@pytest.mark.parametrize(
    ("period", "start", "end"),
    [
        ("day", datetime(2026, 12, 9, tzinfo=UTC), datetime(2026, 12, 10, tzinfo=UTC)),
        ("week", datetime(2026, 12, 7, tzinfo=UTC), datetime(2026, 12, 14, tzinfo=UTC)),
        ("month", datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)),
    ],
)
def test_a_period_runs_from_midnight_monday_or_the_first_in_utc(period, start, end):
    assert period_bounds(period, NOON) == (start, end)


def test_a_naive_time_is_utc_and_a_month_ends_on_the_next_first():
    assert period_bounds("month", datetime(2026, 2, 14, 23, 59)) == (
        datetime(2026, 2, 1, tzinfo=UTC),
        datetime(2026, 3, 1, tzinfo=UTC),
    )


def test_the_spend_is_the_routes_calls_this_period_shadows_included(db):
    _spend(db, "support/summary", 0.25, NOON.replace(hour=1))
    _spend(db, "support/summary", 0.5, NOON.replace(hour=2), variant="shadow")
    _spend(db, "support/summary", 4.0, datetime(2026, 12, 8, 23, 59, tzinfo=UTC))  # yesterday
    _spend(db, "other/route", 9.0, NOON.replace(hour=3))

    state = budget_state("support/summary", 1.0, "day", now=NOON, db=db)

    assert state.spent_usd == pytest.approx(0.75)
    assert not state.exhausted
    assert state.retry_after_seconds == 12 * 3600
    assert state.as_dict()["resets_at"] == "2026-12-10T00:00:00.000Z"
    # The week began on Monday the 7th, so yesterday's call counts in it.
    assert budget_state("support/summary", 10.0, "week", now=NOON, db=db).spent_usd == (
        pytest.approx(4.75)
    )


def test_a_route_with_no_budget_is_never_refused(db):
    _spend(db, "support/summary", 100.0, NOON)
    assert route_budget("support/summary", BudgetRules(), now=NOON, db=db) is None
    assert enforce_budget("support/summary", BudgetRules(), now=NOON, db=db) is None


def test_a_spent_budget_refuses_with_retry_after_until_the_period_ends(db):
    _spend(db, "support/summary", 1.0, NOON.replace(hour=1))
    rules = BudgetRules(max_usd=1.0, period="day")

    with pytest.raises(BudgetExceededError) as caught:
        enforce_budget("support/summary", rules, now=NOON, db=db)

    error = caught.value
    assert (error.code, error.http_status) == ("budget_exceeded", 429)
    assert error.headers == {"Retry-After": str(12 * 3600)}
    assert error.details["spent_usd"] == pytest.approx(1.0)
    assert error.details["resets_at"] == "2026-12-10T00:00:00.000Z"
    assert "support/summary" in error.message and "this day" in error.message
    # Under budget, the state comes back for the caller to show.
    state = enforce_budget("support/summary", BudgetRules(max_usd=2.0), now=NOON, db=db)
    assert state is not None and not state.exhausted
