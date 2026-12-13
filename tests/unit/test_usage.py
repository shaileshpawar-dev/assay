"""Usage per hallmark (docs/gateway.md, Usage per hallmark).

Usage is read from the traces of the calls a hallmark served: calls, errors,
outputs that broke the schema, cost in total and per 1,000 calls, and latency
by nearest rank. Shadow calls are counted apart; other hallmarks' calls and
calls outside the window are not counted at all.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from assay.core.exceptions import UsageWindowError
from assay.core.utils import utcnow
from assay.llmops.token_tracking import TraceStore, backfill_trace_columns
from assay.release.routes import Route
from assay.release.usage import (
    parse_window,
    role_on,
    usage_for,
    usage_in_window,
    usage_on_route,
)
from assay.schemas.llm import TokenUsage

HM = "hm_" + "a" * 32
OTHER = "hm_" + "b" * 32


@pytest.fixture
def traces(db) -> TraceStore:
    return TraceStore(db=db)


def _call(
    traces,
    hallmark=HM,
    *,
    latency=10.0,
    cost=0.002,
    status="ok",
    variant="primary",
    valid=True,
    ttft=None,
    route="support/summary",
    guardrail=None,
):
    return traces.record(
        request_id="req",
        provider="invoke",
        model="stub-model",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
        latency_ms=latency,
        estimated_cost_usd=cost if status == "ok" else 0.0,
        status=status,
        hallmark_id=hallmark,
        route=route,
        variant=variant,
        output_valid=valid if status == "ok" else None,
        ttft_ms=ttft,
        guardrail=guardrail,
    )


def test_usage_counts_one_hallmarks_live_calls(traces):
    # Eight answered calls at 10..80 ms, one of them breaking the schema, and
    # two failed calls.
    for i in range(8):
        _call(traces, latency=10.0 * (i + 1), valid=(i != 3))
    for _ in range(2):
        _call(traces, status="error")
    # Counted apart or not at all: shadows, another hallmark.
    _call(traces, variant="shadow", cost=0.5)
    _call(traces, OTHER, cost=9.0)

    usage = usage_in_window(HM, "1h")

    assert (usage.calls, usage.errors, usage.error_rate) == (10, 2, 0.2)
    # Invalid outputs are over the calls that answered.
    assert (usage.invalid_outputs, usage.invalid_output_rate) == (1, 0.125)
    assert usage.cost_usd == pytest.approx(0.016)
    assert usage.cost_per_1k_usd == pytest.approx(1.6)
    # Nearest rank over the eight answered calls: p50 is the 4th, p95 the 8th.
    assert (usage.latency_p50_ms, usage.latency_p95_ms) == (40.0, 80.0)
    assert (usage.ttft_p50_ms, usage.ttft_p95_ms) == (None, None)
    assert (usage.shadow_calls, usage.shadow_cost_usd) == (1, 0.5)
    assert (usage.input_tokens, usage.output_tokens) == (100, 50)


def test_guardrail_blocks_and_masks_are_counted_apart_from_errors(traces):
    """Phase 3 (docs/gateway.md, Policy): a blocked call is neither an error
    nor an answer to check; a masked one answered as usual."""
    for _ in range(3):
        _call(traces)
    _call(traces, valid=False, guardrail="masked:email")
    _call(traces, status="blocked", guardrail="blocked:aws_access_key")
    _call(traces, status="error")

    usage = usage_in_window(HM, "1h")

    assert (usage.calls, usage.errors, usage.blocked, usage.masked) == (6, 1, 1, 1)
    assert usage.error_rate == round(1 / 6, 5)
    # Invalid outputs are over the four answers that were checked.
    assert (usage.invalid_outputs, usage.invalid_output_rate) == (1, 0.25)
    # A blocked call took no latency sample.
    assert usage.latency_p95_ms == 10.0


def test_time_to_first_token_is_read_where_calls_streamed(traces):
    for ttft in (5.0, 7.0, 9.0):
        _call(traces, ttft=ttft)
    _call(traces)  # did not stream: no TTFT, and not counted as zero

    usage = usage_in_window(HM, "1h")

    assert (usage.ttft_p50_ms, usage.ttft_p95_ms) == (7.0, 9.0)


def test_calls_outside_the_window_are_not_counted(traces, db):
    _call(traces)
    old = _call(traces, cost=1.0)
    stamp = (utcnow() - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    db.execute("UPDATE llm_traces SET created_at = ? WHERE id = ?", (stamp, old.id))

    assert usage_in_window(HM, "1h").calls == 1
    assert usage_in_window(HM, "4h").calls == 2
    # A window that ends before a call does not count it.
    assert usage_for(HM, since=utcnow() - timedelta(hours=4), until=stamp).calls == 0


def test_a_hallmark_with_no_calls_reports_none_rather_than_zero(db):
    usage = usage_in_window(HM)
    assert (usage.calls, usage.error_rate, usage.cost_per_1k_usd) == (0, None, None)
    assert usage.latency_p95_ms is None


@pytest.mark.parametrize(
    ("window", "span"),
    [("30m", timedelta(minutes=30)), ("24h", timedelta(hours=24)), ("7D", timedelta(days=7))],
)
def test_a_window_is_minutes_hours_or_days(window, span):
    assert parse_window(window) == span
    assert parse_window(None) == timedelta(hours=24)


@pytest.mark.parametrize("window", ["", "24", "h", "1w", "0m", "91d", "-1h", "1.5h"])
def test_any_other_window_is_refused(window):
    with pytest.raises(UsageWindowError):
        parse_window(window)


def _route(current="hm_c", traffic=None, shadow=(), previous="hm_p") -> Route:
    return Route(
        name="support/summary",
        kind="prompt",
        current=current,
        previous=previous,
        traffic=traffic if traffic is not None else {current: 100.0},
        shadow=shadow,
        revision=3,
        created_at="2026-12-06T00:00:00.000Z",
        updated_at="2026-12-06T00:00:00.000Z",
    )


def test_the_role_a_hallmark_plays_on_its_route():
    route = _route(traffic={"hm_c": 80.0, "hm_k": 20.0}, shadow=("hm_s",))
    assert [role_on(route, h) for h in ("hm_c", "hm_k", "hm_s", "hm_p", "hm_x")] == [
        "current",
        "canary",
        "shadow",
        "previous",
        "former",
    ]


def test_a_routes_usage_still_counts_a_withdrawn_canary(traces, db):
    # The canary served two calls, then was withdrawn: the route no longer
    # names it, but its calls were made on the route and still count there.
    _call(traces, "hm_c", cost=0.001)
    for _ in range(2):
        _call(traces, "hm_k", cost=0.004, variant="canary")
    _call(traces, "hm_other", route="billing/refund")  # another route
    gone = _call(traces, "hm_old")  # served here, but before the window
    stamp = (utcnow() - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    db.execute("UPDATE llm_traces SET created_at = ? WHERE id = ?", (stamp, gone.id))

    rows = usage_on_route(_route(), "1h", db=db)

    assert [(r["hallmark_id"], r["role"], r["weight"], r["calls"]) for r in rows] == [
        ("hm_c", "current", 100.0, 1),
        ("hm_p", "previous", None, 0),
        ("hm_k", "former", None, 2),
    ]
    # One window for every row.
    assert len({(r["since"], r["until"]) for r in rows}) == 1


def test_traces_written_before_the_columns_are_filled_from_their_metadata(traces, db):
    # A trace as Phase 2 wrote it: the hallmark only in its metadata.
    old = traces.record(
        request_id="req",
        provider="invoke",
        model="stub-model",
        usage=TokenUsage(input_tokens=1, output_tokens=1),
        latency_ms=12.0,
        estimated_cost_usd=0.001,
        metadata={
            "hallmark_id": HM,
            "route": "support/summary",
            "variant": "canary",
            "valid": False,
        },
    )
    unrelated = traces.record(
        request_id="req",
        provider="openai",
        model="m",
        usage=TokenUsage(),
        latency_ms=1.0,
        estimated_cost_usd=0.0,
    )

    assert backfill_trace_columns(db.connection) == 1

    filled = traces.get(old.id)
    assert (filled.hallmark_id, filled.route, filled.variant, filled.output_valid) == (
        HM,
        "support/summary",
        "canary",
        False,
    )
    assert traces.get(unrelated.id).hallmark_id is None
    assert usage_in_window(HM, "1h").invalid_outputs == 1
