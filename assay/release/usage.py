"""Usage per hallmark (Phase 3, docs/gateway.md, Usage per hallmark).

Every call through a prompt route is traced with the hallmark it served under
(Phase 2). Usage is those traces for one hallmark over a window: how many
calls there were, how many failed or broke the output schema, how many the
policy's guardrails blocked or masked, what they cost in total and per 1,000
calls, and how long they took. Shadow calls are counted apart, because they
answered nobody.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from assay.core.db import Database, get_database
from assay.core.exceptions import UsageWindowError
from assay.core.utils import utcnow

DEFAULT_WINDOW = "24h"
MAX_WINDOW = timedelta(days=90)
_WINDOW = re.compile(r"^(\d{1,5})([mhd])$")
_UNITS = {"m": "minutes", "h": "hours", "d": "days"}

# The scope of every statement: one hallmark's calls in a window. A live call
# answered someone -- the primary or a canary, never a shadow; traces written
# before Phase 2 have no variant. Percentiles are by nearest rank, one ordered
# row at a time: portable SQL, and the (hallmark_id, created_at) index narrows
# the scan to the window.
# A call the guardrails blocked is neither an error nor an answer: it is
# counted apart, as is one they masked part of.
USAGE_TOTALS_SQL = (
    "SELECT COUNT(*) AS calls, "
    "COALESCE(SUM(CASE WHEN status IN ('ok', 'blocked') THEN 0 ELSE 1 END), 0) AS errors, "
    "COALESCE(SUM(CASE WHEN status = 'blocked' THEN 1 ELSE 0 END), 0) AS blocked, "
    "COALESCE(SUM(CASE WHEN guardrail LIKE 'masked:%' THEN 1 ELSE 0 END), 0) AS masked, "
    "COALESCE(SUM(CASE WHEN output_valid = 0 THEN 1 ELSE 0 END), 0) AS invalid, "
    "COALESCE(SUM(estimated_cost_usd), 0) AS cost, "
    "COALESCE(SUM(input_tokens), 0) AS input_tokens, "
    "COALESCE(SUM(output_tokens), 0) AS output_tokens "
    "FROM llm_traces WHERE hallmark_id = ? AND created_at >= ? AND created_at < ? "
    "AND (variant IS NULL OR variant <> 'shadow')"
)
USAGE_SHADOW_SQL = (
    "SELECT COUNT(*) AS calls, COALESCE(SUM(estimated_cost_usd), 0) AS cost "
    "FROM llm_traces WHERE hallmark_id = ? AND created_at >= ? AND created_at < ? "
    "AND variant = 'shadow'"
)
_TIMED = ("latency_ms", "ttft_ms")
USAGE_COUNT_SQL = {
    "latency_ms": (
        "SELECT COUNT(*) AS n FROM llm_traces WHERE hallmark_id = ? AND created_at >= ? "
        "AND created_at < ? AND (variant IS NULL OR variant <> 'shadow') "
        "AND status = 'ok' AND latency_ms IS NOT NULL"
    ),
    "ttft_ms": (
        "SELECT COUNT(*) AS n FROM llm_traces WHERE hallmark_id = ? AND created_at >= ? "
        "AND created_at < ? AND (variant IS NULL OR variant <> 'shadow') "
        "AND status = 'ok' AND ttft_ms IS NOT NULL"
    ),
}
USAGE_RANK_SQL = {
    "latency_ms": (
        "SELECT latency_ms AS value FROM llm_traces WHERE hallmark_id = ? "
        "AND created_at >= ? AND created_at < ? AND (variant IS NULL OR variant <> 'shadow') "
        "AND status = 'ok' AND latency_ms IS NOT NULL ORDER BY latency_ms LIMIT 1 OFFSET ?"
    ),
    "ttft_ms": (
        "SELECT ttft_ms AS value FROM llm_traces WHERE hallmark_id = ? "
        "AND created_at >= ? AND created_at < ? AND (variant IS NULL OR variant <> 'shadow') "
        "AND status = 'ok' AND ttft_ms IS NOT NULL ORDER BY ttft_ms LIMIT 1 OFFSET ?"
    ),
}
# Every hallmark that served a call on a route in a window, including one the
# route no longer names: a withdrawn canary's calls still count on the route.
USAGE_SERVED_ON_SQL = (
    "SELECT DISTINCT hallmark_id FROM llm_traces WHERE route = ? AND created_at >= ? "
    "AND created_at < ? AND hallmark_id IS NOT NULL ORDER BY hallmark_id"
)
USAGE_SQL: tuple[str, ...] = (
    USAGE_TOTALS_SQL,
    USAGE_SHADOW_SQL,
    *USAGE_COUNT_SQL.values(),
    *USAGE_RANK_SQL.values(),
    USAGE_SERVED_ON_SQL,
)


def parse_window(window: str | None) -> timedelta:
    """``30m``, ``24h`` or ``7d``: at least a minute, at most 90 days. None is
    the default window; an empty one is refused."""
    text = (DEFAULT_WINDOW if window is None else window).strip().lower()
    found = _WINDOW.match(text)
    if found is None:
        raise UsageWindowError(
            f"a usage window is a count of minutes, hours or days, such as 30m, 24h or 7d, "
            f"not {window!r}",
            window=window,
        )
    span = timedelta(**{_UNITS[found.group(2)]: int(found.group(1))})
    if not timedelta(minutes=1) <= span <= MAX_WINDOW:
        raise UsageWindowError("a usage window is between 1 minute and 90 days", window=window)
    return span


def _iso(moment: datetime) -> str:
    """The stored timestamp format (``assay.core.utils.utcnow_iso``). A naive
    datetime is taken to be UTC, as every stored time is."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 5) if whole else None


@dataclass(frozen=True)
class Usage:
    """One hallmark's calls between ``since`` and ``until``."""

    hallmark_id: str
    since: str
    until: str
    calls: int
    errors: int
    error_rate: float | None
    invalid_outputs: int
    invalid_output_rate: float | None
    blocked: int
    masked: int
    cost_usd: float
    cost_per_1k_usd: float | None
    input_tokens: int
    output_tokens: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    shadow_calls: int
    shadow_cost_usd: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def window_bounds(window: str | None = None) -> tuple[datetime, datetime]:
    """The start and end of the last ``window``. The end is a second past now,
    so a call traced in this very millisecond is still inside it."""
    now = utcnow()
    return now - parse_window(window), now + timedelta(seconds=1)


def usage_for(
    hallmark_id: str,
    *,
    since: datetime | str,
    until: datetime | str | None = None,
    db: Database | None = None,
) -> Usage:
    """``hallmark_id``'s usage between ``since`` and ``until`` (default: now).

    Error rate is over every live call. Invalid outputs are over the calls
    whose answer was checked: not a failed call, which has no output, nor one
    the guardrails blocked. Cost per 1,000 calls is over every live call,
    failed and blocked ones included.
    """
    db = db or get_database()
    start = since if isinstance(since, str) else _iso(since)
    end = (
        _iso(utcnow() + timedelta(seconds=1))
        if until is None
        else (until if isinstance(until, str) else _iso(until))
    )
    scope = (hallmark_id, start, end)
    totals = dict(db.query_one(USAGE_TOTALS_SQL, scope) or {})
    shadow = dict(db.query_one(USAGE_SHADOW_SQL, scope) or {})
    calls = int(totals.get("calls") or 0)
    errors = int(totals.get("errors") or 0)
    blocked = int(totals.get("blocked") or 0)
    invalid = int(totals.get("invalid") or 0)
    cost = float(totals.get("cost") or 0.0)
    timed = {column: _percentiles(db, column, scope) for column in _TIMED}
    return Usage(
        hallmark_id=hallmark_id,
        since=start,
        until=end,
        calls=calls,
        errors=errors,
        error_rate=_rate(errors, calls),
        invalid_outputs=invalid,
        invalid_output_rate=_rate(invalid, calls - errors - blocked),
        blocked=blocked,
        masked=int(totals.get("masked") or 0),
        cost_usd=round(cost, 8),
        cost_per_1k_usd=round(cost / calls * 1000.0, 6) if calls else None,
        input_tokens=int(totals.get("input_tokens") or 0),
        output_tokens=int(totals.get("output_tokens") or 0),
        latency_p50_ms=timed["latency_ms"][0],
        latency_p95_ms=timed["latency_ms"][1],
        ttft_p50_ms=timed["ttft_ms"][0],
        ttft_p95_ms=timed["ttft_ms"][1],
        shadow_calls=int(shadow.get("calls") or 0),
        shadow_cost_usd=round(float(shadow.get("cost") or 0.0), 8),
    )


def _percentiles(
    db: Database, column: str, scope: tuple[str, str, str]
) -> tuple[float | None, float | None]:
    """The p50 and p95 of ``column`` by nearest rank, or None with no data."""
    row = db.query_one(USAGE_COUNT_SQL[column], scope)
    n = int(dict(row or {}).get("n") or 0)
    if n == 0:
        return None, None
    found = []
    for share in (0.50, 0.95):
        offset = max(math.ceil(share * n) - 1, 0)
        hit = db.query_one(USAGE_RANK_SQL[column], (*scope, offset))
        value = dict(hit or {}).get("value")
        found.append(round(float(value), 3) if value is not None else None)
    return found[0], found[1]


def usage_in_window(
    hallmark_id: str, window: str | None = None, *, db: Database | None = None
) -> Usage:
    """``hallmark_id``'s usage over the last ``window``."""
    since, until = window_bounds(window)
    return usage_for(hallmark_id, since=since, until=until, db=db)


def role_on(route: Any, hallmark_id: str) -> str:
    """What ``hallmark_id`` is on ``route``: current, canary, shadow, previous,
    or former -- it served here once, but the route no longer names it."""
    if hallmark_id == route.current:
        return "current"
    if hallmark_id in route.traffic:
        return "canary"
    if hallmark_id in route.shadow:
        return "shadow"
    if hallmark_id == route.previous:
        return "previous"
    return "former"


def usage_on_route(
    route: Any, window: str | None = None, *, db: Database | None = None
) -> list[dict[str, Any]]:
    """The usage of every hallmark on ``route`` over the same window: each
    one the route names, then each one that served on it in the window but is
    no longer named, so the route's calls all add up."""
    db = db or get_database()
    since, until = window_bounds(window)
    named = route.hallmark_ids()
    served = [
        str(row["hallmark_id"])
        for row in db.query(USAGE_SERVED_ON_SQL, (route.name, _iso(since), _iso(until)))
    ]
    return [
        {
            "role": role_on(route, hallmark_id),
            "weight": route.traffic.get(hallmark_id),
            **usage_for(hallmark_id, since=since, until=until, db=db).as_dict(),
        }
        for hallmark_id in [*named, *(h for h in served if h not in named)]
    ]


ONLINE_SCORES_SQL = (
    "SELECT metadata FROM llm_traces WHERE hallmark_id = ? AND created_at >= ? "
    "AND created_at < ? AND (variant IS NULL OR variant <> 'shadow') AND status = 'ok' "
    "ORDER BY created_at"
)


def online_scores(
    hallmark_id: str, since: str, until: str, *, db: Database | None = None
) -> list[tuple[str | None, float]]:
    """The grades the online evaluator (assay.llmops.online_judge) gave
    ``hallmark_id``'s live calls in a window, oldest first, each with the
    identity of the judge that gave it."""
    db = db or get_database()
    scores: list[tuple[str | None, float]] = []
    for row in db.query(ONLINE_SCORES_SQL, (hallmark_id, since, until)):
        try:
            meta = json.loads(row["metadata"] or "{}")
            value = meta.get("online_score")
        except (ValueError, AttributeError):
            continue
        if isinstance(value, int | float) and not isinstance(value, bool):
            scores.append((meta.get("online_judge"), float(value)))
    return scores
