"""Route budgets: what a route may spend in a day, a week or a month (Phase 3,
docs/gateway.md, Policy).

A route's spend is the cost of the calls traced on it since its period
began, shadows included: they cost the same. Once it reaches the policy's
``max_usd``, calls are refused with ``budget_exceeded`` (429) until the
period ends, and the refusal says when that is (``Retry-After``). Periods
are in UTC: days from midnight, weeks from Monday, months from the 1st.

The budget is checked before each call, not reserved: calls running at once
can each start under it, so a route can end a little over it, by no more
than what those calls cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from assay.core.db import Database, get_database
from assay.core.exceptions import BudgetExceededError
from assay.core.utils import utcnow

if TYPE_CHECKING:
    from assay.policy.spec import BudgetRules

Period = Literal["day", "week", "month"]

ROUTE_SPEND_SQL = (
    "SELECT COALESCE(SUM(estimated_cost_usd), 0) AS spent FROM llm_traces "
    "WHERE route = ? AND created_at >= ?"
)
BUDGET_SQL: tuple[str, ...] = (ROUTE_SPEND_SQL,)


def period_bounds(period: Period, now: datetime | None = None) -> tuple[datetime, datetime]:
    """The start and end of the ``period`` that holds ``now``, in UTC."""
    moment = now or utcnow()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    day = moment.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    if period == "day":
        return day, day + timedelta(days=1)
    if period == "week":
        start = day - timedelta(days=day.weekday())
        return start, start + timedelta(days=7)
    start = day.replace(day=1)
    if start.month == 12:
        return start, start.replace(year=start.year + 1, month=1)
    return start, start.replace(month=start.month + 1)


@dataclass(frozen=True)
class BudgetState:
    """A route's spend in its current period, against its budget."""

    route: str
    period: Period
    max_usd: float
    spent_usd: float
    period_start: datetime
    resets_at: datetime
    now: datetime

    @property
    def exhausted(self) -> bool:
        return self.spent_usd >= self.max_usd

    @property
    def retry_after_seconds(self) -> int:
        return max(1, math.ceil((self.resets_at - self.now).total_seconds()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "period": self.period,
            "max_usd": self.max_usd,
            "spent_usd": self.spent_usd,
            "period_start": _iso(self.period_start),
            "resets_at": _iso(self.resets_at),
            "exhausted": self.exhausted,
        }


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def budget_state(
    route: str,
    max_usd: float,
    period: Period,
    *,
    now: datetime | None = None,
    db: Database | None = None,
) -> BudgetState:
    """``route``'s spend so far in its current ``period``."""
    moment = now or utcnow()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    start, end = period_bounds(period, moment)
    row = (db or get_database()).query_one(ROUTE_SPEND_SQL, (route, _iso(start)))
    spent = float(dict(row or {}).get("spent") or 0.0)
    return BudgetState(route, period, max_usd, round(spent, 8), start, end, moment)


def route_budget(
    route: str,
    rules: BudgetRules,
    *,
    now: datetime | None = None,
    db: Database | None = None,
) -> BudgetState | None:
    """``route``'s spend against the budget ``rules`` give it; None when they
    give it none."""
    if rules.max_usd is None:
        return None
    return budget_state(route, rules.max_usd, rules.period, now=now, db=db)


def enforce_budget(
    route: str,
    rules: BudgetRules,
    *,
    now: datetime | None = None,
    db: Database | None = None,
) -> BudgetState | None:
    """Refuse a call to ``route`` with ``budget_exceeded`` once it has spent
    its budget for the period; otherwise return where it stands."""
    state = route_budget(route, rules, now=now, db=db)
    if state is not None and state.exhausted:
        raise BudgetExceededError(
            f"route {route!r} has spent ${state.spent_usd:.6f} of its ${state.max_usd:g} "
            f"budget for this {state.period} (UTC); calls resume at {_iso(state.resets_at)}",
            retry_after_seconds=state.retry_after_seconds,
            route=route,
            spent_usd=state.spent_usd,
            max_usd=state.max_usd,
            period=state.period,
            resets_at=_iso(state.resets_at),
        )
    return state


def budget_view(route: str, *, db: Database | None = None) -> dict[str, Any] | None:
    """Where ``route`` stands against the budget of the policy in force, for
    the usage views; None when the policy gives routes no budget. Every
    route is under the gate's policy until policies per route exist."""
    from assay.policy.active import active_policy

    state = route_budget(route, active_policy().policy.gateway.budget, db=db)
    return state.as_dict() if state is not None else None
