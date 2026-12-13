"""The release controller: a prompt canary run in steps, under the policy's
SLOs (Phase 3, docs/gateway.md, The release controller).

:meth:`CanaryController.start` checks the canary, records a run and writes its
first step: the canary's share of the route's traffic, the rest on the
route's current hallmark. :meth:`CanaryController.advance` then moves the run
as far as the time and the canary's calls allow:

- A step's evidence is the canary's own live calls since the step began, held
  to the SLOs in the policy's ``gateway.slo``. Once there are
  ``min_calls_per_step`` of them, a breach **withdraws** the canary at once:
  its share goes back to the current hallmark, and the route's history and
  the audit log say which SLO broke, with the figures.
- A step that held for its whole time advances to the next share. After the
  last step the canary **settles**: it becomes the route's current hallmark,
  and the one it replaces the previous.
- Fewer calls than ``min_calls_per_step`` prove nothing: the step waits up to
  one more step's time for them, then the run ends **inconclusive** and the
  route stays as the step left it, for someone to decide.

The last step is always 100%: a canary settles only after it has carried all
of the route's traffic for a step, and held. Before each larger share, and
before it settles, the canary must still be able to serve; one that no longer
can is withdrawn.

Every route write names the revision the run last wrote, so a route moved by
anyone else -- an operator, the staleness sweep -- stops the run
(**interrupted**) instead of being overwritten. Each advance is one
transaction, so two processes advancing one run cannot both move it, and a
partial unique index lets only one run per route be ``running``.

Nothing here sleeps. The job runner's heartbeat advances every running run in
the API process; ``assay routes canary`` advances its own in the foreground;
tests advance with a clock of their own.
"""

from __future__ import annotations

import builtins
import json
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from sqlite3 import Connection, IntegrityError, Row
from typing import Any

from pydantic import BaseModel, ConfigDict

from assay.core.audit import AuditLog, get_audit_log
from assay.core.config import Settings, get_settings
from assay.core.db import Database, dumps, get_database
from assay.core.exceptions import (
    CanaryNotFoundError,
    CanaryRunningError,
    PromotionRefusedError,
    RouteConflictError,
)
from assay.core.logging import get_logger
from assay.core.utils import parse_iso, utcnow
from assay.llmops.online_eval import OnlineDelta, online_delta
from assay.policy.spec import SloRules
from assay.registry.artifacts import ArtifactRepository
from assay.release.dependencies import policy_for_scope
from assay.release.hallmarks import Hallmark, HallmarkStore, get_hallmark_store
from assay.release.promotion import PromptRoutes
from assay.release.routes import Route, RouteStore, get_route_store
from assay.release.usage import Usage, online_scores, usage_for

logger = get_logger(__name__)

RUNNING = "running"
SETTLED = "settled"
WITHDRAWN = "withdrawn"
INCONCLUSIVE = "inconclusive"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
FAILED = "failed"
STATUSES = (RUNNING, SETTLED, WITHDRAWN, INCONCLUSIVE, CANCELLED, INTERRUPTED, FAILED)

MAX_STEPS = 10
MAX_STEP_SECONDS = 86_400
# A call traced in the very millisecond a step is judged still counts in it.
_NOW_INCLUDED = timedelta(milliseconds=1)
# How far before a run the baseline's graded calls still count.
_BASELINE_LOOKBACK = timedelta(days=1)

# --------------------------------------------------------------------------- #
# SQL
# --------------------------------------------------------------------------- #
INSERT_RUN_SQL = (
    "INSERT INTO canary_runs (id, route, hallmark_id, baseline_id, steps, step_seconds, "
    "status, step_index, step_started_at, revision, results, outcome, reason, requested_by, "
    "created_at, updated_at, finished_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
UPDATE_RUN_SQL = (
    "UPDATE canary_runs SET status = ?, step_index = ?, step_started_at = ?, revision = ?, "
    "results = ?, outcome = ?, updated_at = ?, finished_at = ? WHERE id = ? AND status = ?"
)
SELECT_RUN_SQL = "SELECT * FROM canary_runs WHERE id = ?"
SELECT_ROUTE_RUNS_SQL = (
    "SELECT * FROM canary_runs WHERE route = ? ORDER BY created_at DESC, id DESC LIMIT ?"
)
SELECT_RUNNING_SQL = "SELECT * FROM canary_runs WHERE status = ? ORDER BY created_at, id"
SELECT_ROUTE_RUNNING_SQL = "SELECT * FROM canary_runs WHERE route = ? AND status = ?"

# Every statement this module runs; tests/unit/test_dialect.py checks them.
CANARY_SQL: tuple[str, ...] = (
    INSERT_RUN_SQL,
    UPDATE_RUN_SQL,
    SELECT_RUN_SQL,
    SELECT_ROUTE_RUNS_SQL,
    SELECT_RUNNING_SQL,
    SELECT_ROUTE_RUNNING_SQL,
)


def _iso(moment: datetime) -> str:
    """The stored timestamp format (``assay.core.utils.utcnow_iso``); a naive
    datetime is taken to be UTC."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# --------------------------------------------------------------------------- #
# Steps and SLOs
# --------------------------------------------------------------------------- #
def canary_steps(steps: Sequence[float]) -> tuple[float, ...]:
    """The shares a run steps through: each above 0 and at most 100, each
    larger than the one before, ending at 100 -- added when the steps stop
    short of it."""
    shares = [float(share) for share in steps]
    if not shares:
        raise PromotionRefusedError("a canary needs at least one step")
    wrong = [share for share in shares if not 0.0 < share <= 100.0]
    if wrong:
        raise PromotionRefusedError(
            f"each canary step is a share of traffic above 0 and at most 100, not {wrong[0]:g}"
        )
    if any(later <= earlier for earlier, later in pairwise(shares)):
        raise PromotionRefusedError(
            "canary steps rise: each share is larger than the one before"
        )
    if shares[-1] != 100.0:
        shares.append(100.0)
    if len(shares) > MAX_STEPS:
        raise PromotionRefusedError(f"a canary has at most {MAX_STEPS} steps, 100% included")
    return tuple(shares)


def shares_text(steps: Sequence[float]) -> str:
    """``10% -> 50% -> 100%``."""
    return " -> ".join(f"{share:g}%" for share in steps)


_LABELS = {
    "max_error_rate": "error rate",
    "max_invalid_output_rate": "invalid-output rate",
    "max_cost_per_1k_usd": "cost per 1,000 calls",
    "max_p95_latency_ms": "p95 latency",
    "online_quality": "online quality delta",
}


@dataclass(frozen=True)
class Breach:
    """One SLO a step's calls broke, with the figure and the limit."""

    slo: str
    observed: float
    limit: float

    def text(self) -> str:
        label = _LABELS[self.slo]
        if self.slo == "max_cost_per_1k_usd":
            return f"{label} ${self.observed:.4f}, over the ${self.limit:g} allowed"
        if self.slo == "max_p95_latency_ms":
            return f"{label} {self.observed:.0f} ms, over the {self.limit:g} ms allowed"
        if self.slo == "online_quality":
            bar = f"-{self.limit:g}" if self.limit else "zero"
            return (
                f"{label} {self.observed:+.4f} vs the baseline, its 95% upper bound "
                f"below {bar}"
            )
        return f"{label} {self.observed:.1%}, over the {self.limit:.1%} allowed"

    def as_dict(self) -> dict[str, Any]:
        return {
            "slo": self.slo,
            "observed": self.observed,
            "limit": self.limit,
            "text": self.text(),
        }


def judge(usage: Usage, slo: SloRules) -> list[Breach]:
    """The SLOs ``usage`` breaks. A figure with no data -- no answer checked,
    none timed -- breaks nothing, an SLO the policy leaves unset is not
    checked, and a figure at its limit holds."""
    figures = (
        ("max_error_rate", usage.error_rate, slo.max_error_rate),
        ("max_invalid_output_rate", usage.invalid_output_rate, slo.max_invalid_output_rate),
        ("max_cost_per_1k_usd", usage.cost_per_1k_usd, slo.max_cost_per_1k_usd),
        ("max_p95_latency_ms", usage.latency_p95_ms, slo.max_p95_latency_ms),
    )
    return [
        Breach(name, float(observed), float(limit))
        for name, observed, limit in figures
        if observed is not None and limit is not None and observed > limit
    ]


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
class CanaryStep(BaseModel):
    """One step of a run, as the controller last saw it. ``outcome`` is
    ``watching`` while the step runs, then ``held``, ``broke``,
    ``too_few_calls`` or ``stopped``."""

    model_config = ConfigDict(frozen=True)

    step: int
    weight: float
    started_at: str
    ended_at: str | None = None
    outcome: str = "watching"
    calls: int = 0
    errors: int = 0
    blocked: int = 0
    error_rate: float | None = None
    invalid_output_rate: float | None = None
    cost_per_1k_usd: float | None = None
    latency_p95_ms: float | None = None
    breaches: tuple[dict[str, Any], ...] = ()


class CanaryRun(BaseModel):
    """One run of the controller on one route."""

    model_config = ConfigDict(frozen=True)

    id: str
    route: str
    hallmark_id: str
    baseline_id: str
    steps: tuple[float, ...]
    step_seconds: int
    status: str
    step_index: int
    step_started_at: str | None = None
    revision: int
    results: tuple[CanaryStep, ...] = ()
    outcome: str | None = None
    reason: str | None = None
    requested_by: str | None = None
    created_at: str
    updated_at: str
    finished_at: str | None = None

    @property
    def weight(self) -> float:
        return self.steps[self.step_index]

    @property
    def place(self) -> str:
        """``step 2 of 3 (50%)``."""
        return f"step {self.step_index + 1} of {len(self.steps)} ({self.weight:g}%)"

    def view(self) -> dict[str, Any]:
        """The run as the API shows it, with when its step's time is up and
        how long it waits for calls after that."""
        out = self.model_dump(mode="json")
        out.update({"step": self.step_index + 1, "of": len(self.steps), "weight": self.weight})
        if self.step_started_at is not None:
            started = parse_iso(self.step_started_at)
            out["step_ends_at"] = _iso(started + timedelta(seconds=self.step_seconds))
            out["waits_until"] = _iso(started + timedelta(seconds=2 * self.step_seconds))
        return out


def _run(row: Row | dict[str, Any]) -> CanaryRun:
    data = dict(row)
    return CanaryRun(
        id=data["id"],
        route=data["route"],
        hallmark_id=data["hallmark_id"],
        baseline_id=data["baseline_id"],
        steps=tuple(float(s) for s in json.loads(data["steps"])),
        step_seconds=int(data["step_seconds"]),
        status=data["status"],
        step_index=int(data["step_index"]),
        step_started_at=data["step_started_at"],
        revision=int(data["revision"]),
        results=tuple(CanaryStep(**step) for step in json.loads(data["results"] or "[]")),
        outcome=data["outcome"],
        reason=data["reason"],
        requested_by=data["requested_by"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        finished_at=data["finished_at"],
    )


def _figures(step: CanaryStep, usage: Usage) -> CanaryStep:
    """``step`` with the figures of the calls it has seen so far."""
    return step.model_copy(
        update={
            "calls": usage.calls,
            "errors": usage.errors,
            "blocked": usage.blocked,
            "error_rate": usage.error_rate,
            "invalid_output_rate": usage.invalid_output_rate,
            "cost_per_1k_usd": usage.cost_per_1k_usd,
            "latency_p95_ms": usage.latency_p95_ms,
        }
    )


# --------------------------------------------------------------------------- #
# The controller
# --------------------------------------------------------------------------- #
class CanaryController:
    """Start, advance and cancel prompt canaries (module docstring)."""

    def __init__(
        self,
        *,
        db: Database | None = None,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
        repository: ArtifactRepository | None = None,
        settings: Settings | None = None,
        audit_log: AuditLog | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._db = db
        self._routes = routes
        self._hallmarks = hallmarks
        self._repository = repository
        self._settings = settings
        self._audit = audit_log
        self.clock = clock

    @property
    def db(self) -> Database:
        return self._db or get_database()

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    @property
    def repository(self) -> ArtifactRepository:
        return self._repository or ArtifactRepository(self.db)

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def audit_log(self) -> AuditLog:
        return self._audit or get_audit_log()

    @property
    def prompts(self) -> PromptRoutes:
        return PromptRoutes(self.routes, self.hallmarks, self.repository, self.settings)

    # -- reads ---------------------------------------------------------------- #
    def find(self, run_id: str) -> CanaryRun | None:
        row = self.db.query_one(SELECT_RUN_SQL, (run_id,))
        return _run(row) if row is not None else None

    def get(self, run_id: str) -> CanaryRun:
        run = self.find(run_id)
        if run is None:
            raise CanaryNotFoundError(f"no canary run {run_id!r}", run=run_id)
        return run

    def runs_on(self, route: str, limit: int = 20) -> builtins.list[CanaryRun]:
        """The route's runs, newest first."""
        return [_run(row) for row in self.db.query(SELECT_ROUTE_RUNS_SQL, (route, int(limit)))]

    def running(self) -> builtins.list[CanaryRun]:
        return [_run(row) for row in self.db.query(SELECT_RUNNING_SQL, (RUNNING,))]

    def running_on(self, route: str) -> CanaryRun | None:
        row = self.db.query_one(SELECT_ROUTE_RUNNING_SQL, (route, RUNNING))
        return _run(row) if row is not None else None

    def slo(self, record: Hallmark) -> SloRules:
        """The SLOs of the policy in force for the canary's scope, read afresh:
        a change to them applies from the next time a step is judged."""
        return policy_for_scope(
            record.scope, self.settings, self.repository
        ).policy.gateway.slo

    # -- start ---------------------------------------------------------------- #
    def start(
        self,
        route_name: str,
        hallmark_id: str,
        *,
        steps: Sequence[float] | None = None,
        step_seconds: int | None = None,
        actor: str,
        reason: str = "",
    ) -> CanaryRun:
        """Check the canary and the route, record a run and write its first step.

        The canary must be able to take live traffic on the route now (a valid
        production hallmark whose dependencies hold), the route must have a
        current hallmark serving, and nothing else may share its traffic.
        """
        record = self.hallmarks.get(hallmark_id)
        shares = canary_steps(
            self.settings.deployment.canary_steps if steps is None else steps
        )
        seconds = int(
            self.settings.deployment.canary_step_seconds
            if step_seconds is None
            else step_seconds
        )
        if not 1 <= seconds <= MAX_STEP_SECONDS:
            raise PromotionRefusedError(
                f"a canary step lasts from 1 second to {MAX_STEP_SECONDS}, not {seconds}"
            )
        self.prompts.check(route_name, record, "canary")
        # Under the litellm adapter the canary's deployment is written before
        # its first share is (docs/gateway.md, Order): a canary whose
        # deployment cannot be written does not start.
        from assay.gateway.deployments import get_gateway_deployments

        get_gateway_deployments().prepare(route_name, {record.id: shares[0]}, actor=actor)
        now = self.clock()
        with self.db.transaction() as tx:
            route = self._serving(route_name, record)
            if self.running_on(route_name) is not None:
                raise self._busy(route_name)
            assert route.current is not None
            run = CanaryRun(
                id=f"cr_{uuid.uuid4().hex[:20]}",
                route=route_name,
                hallmark_id=record.id,
                baseline_id=route.current,
                steps=shares,
                step_seconds=seconds,
                status=RUNNING,
                step_index=0,
                revision=route.revision,
                reason=reason or None,
                requested_by=actor,
                created_at=_iso(now),
                updated_at=_iso(now),
            )
            try:
                tx.execute(
                    INSERT_RUN_SQL,
                    (
                        run.id,
                        run.route,
                        run.hallmark_id,
                        run.baseline_id,
                        dumps(list(run.steps)),
                        run.step_seconds,
                        run.status,
                        run.step_index,
                        None,
                        run.revision,
                        "[]",
                        None,
                        run.reason,
                        run.requested_by,
                        run.created_at,
                        run.updated_at,
                        None,
                    ),
                )
            except IntegrityError as exc:  # another start won the race for the route
                raise self._busy(route_name) from exc
            self.audit_log.append(
                tx,
                "canary.started",
                "route",
                route_name,
                actor=actor,
                detail={
                    "run": run.id,
                    "canary": record.id,
                    "baseline": run.baseline_id,
                    "steps": list(shares),
                    "step_seconds": seconds,
                    **({"reason": reason} if reason else {}),
                },
                hallmark_id=record.id,
            )
            run = self._step(tx, run, 0, now)
        logger.info(
            "release.canary_started",
            extra={
                "run": run.id,
                "route": route_name,
                "canary": record.id,
                "steps": list(shares),
            },
        )
        return run

    def _serving(self, route_name: str, record: Hallmark) -> Route:
        """The route, if a canary of ``record`` may start on it."""
        route = self.routes.find(route_name)
        if route is None or not route.traffic or route.current is None:
            raise PromotionRefusedError(
                f"nothing serves route {route_name!r} yet, and a canary splits traffic with "
                "the hallmark that does: promote a hallmark directly first",
                route=route_name,
            )
        if route.current == record.id:
            raise PromotionRefusedError(
                f"hallmark {record.id} already serves route {route_name!r}",
                route=route_name,
                hallmark=record.id,
            )
        others = sorted(
            h
            for h, w in route.traffic.items()
            if w > 0 and h not in (route.current, record.id)
        )
        if others:
            raise PromotionRefusedError(
                f"route {route_name!r} already splits its traffic with {', '.join(others)}: "
                "settle or withdraw that canary first",
                route=route_name,
                hallmark=record.id,
            )
        return route

    def _busy(self, route_name: str) -> CanaryRunningError:
        running = self.running_on(route_name)
        return CanaryRunningError(
            f"a canary is already running on route {route_name!r}"
            + (
                f" (run {running.id}, {running.hallmark_id} at {running.place})"
                if running
                else ""
            )
            + ": one run moves a route at a time; cancel it or let it finish",
            route=route_name,
            run=running.id if running else None,
        )

    # -- advance -------------------------------------------------------------- #
    def advance_all(self, *, now: datetime | None = None) -> builtins.list[CanaryRun]:
        """Advance every running run; one that fails does not hold up the rest."""
        return [self.advance(run.id, now=now) for run in self.running()]

    def advance(self, run_id: str, *, now: datetime | None = None) -> CanaryRun:
        """Move the run as far as ``now`` (by default the clock) and the canary's
        calls allow. A run that is not running is returned as it is.

        Anything unexpected fails the run and leaves the route as it is:
        nothing the run wrote before is undone, and nothing more is written.
        """
        moment = now or self.clock()
        try:
            with self.db.transaction() as tx:
                run = self._get(tx, run_id)
                if run.status != RUNNING:
                    return run
                try:
                    return self._advance(tx, run, moment)
                except RouteConflictError as exc:
                    # Raised before the route write, so what this advance
                    # saved of the run so far stands; read it back.
                    return self._interrupted(
                        tx, self._get(tx, run_id), moment, exc.details.get("revision")
                    )
        except CanaryNotFoundError:
            raise
        except Exception as exc:  # the transaction rolled back; the run fails on its own
            logger.exception("release.canary_failed", extra={"run": run_id})
            return self._fail(run_id, exc, moment)

    def _advance(self, tx: Connection, run: CanaryRun, now: datetime) -> CanaryRun:
        route = self.routes.find(run.route)
        if route is None or route.revision != run.revision:
            # Moved by someone else since this run last wrote it: whatever the
            # canary's calls say, the route is no longer the run's to move.
            return self._interrupted(tx, run, now, route.revision if route else None)
        record = self.hallmarks.get(run.hallmark_id)
        assert run.step_started_at is not None
        started = parse_iso(run.step_started_at)
        usage = usage_for(
            run.hallmark_id, since=run.step_started_at, until=now + _NOW_INCLUDED, db=self.db
        )
        slo = self.slo(record)
        step = _figures(run.results[-1], usage)
        enough = usage.calls >= slo.min_calls_per_step
        breaches = judge(usage, slo) if enough else []
        if breaches:
            return self._withdraw(
                tx, run, now, step, "; ".join(b.text() for b in breaches), breaches
            )
        elapsed = now - started
        due = elapsed >= timedelta(seconds=run.step_seconds)
        # Online quality is judged once, when the step's time is up: testing it
        # at every heartbeat would withdraw good canaries by chance.
        quality = None
        if enough and due and slo.online_min_scored is not None:
            quality = self._online(run, slo, now)
            if quality.decision == "rollback":
                worse = Breach("online_quality", quality.delta, slo.online_tolerance)
                return self._withdraw(tx, run, now, step, worse.text(), (worse,))
        ungraded = quality is not None and quality.decision == "wait"
        if enough and due and not ungraded:
            held = step.model_copy(update={"outcome": "held", "ended_at": _iso(now)})
            problem = self._problem(run.route, record)
            if problem is not None:
                return self._withdraw(tx, run, now, held, problem, ())
            if run.step_index == len(run.steps) - 1:
                return self._settle(tx, run, now, held)
            run = self._save(tx, run, now, results=(*run.results[:-1], held))
            return self._step(tx, run, run.step_index + 1, now)
        if elapsed >= timedelta(seconds=2 * run.step_seconds):
            why = (
                f"{step.calls} of the {slo.min_calls_per_step} calls a step needs came"
                if quality is None
                else f"{quality.n_canary} of the canary's calls and {quality.n_current} of "
                f"the baseline's were graded, of the {slo.online_min_scored} each needs,"
            )
            return self._inconclusive(
                tx, run, now, step, why, "too_few_scores" if ungraded else "too_few_calls"
            )
        return self._save(tx, run, now, results=(*run.results[:-1], step))

    def _online(self, run: CanaryRun, slo: SloRules, now: datetime) -> OnlineDelta:
        """Phase 6: the canary's graded calls in this step against the baseline's
        since a day before the run. The baseline's window is longer because it
        serves nothing at the last step, where the canary has every call. Only
        grades of one judge are compared: the one that last graded the canary."""
        assert run.step_started_at is not None and slo.online_min_scored is not None
        until = _iso(now + _NOW_INCLUDED)
        before = _iso(parse_iso(run.created_at) - _BASELINE_LOOKBACK)
        canary = online_scores(run.hallmark_id, run.step_started_at, until, db=self.db)
        baseline = online_scores(run.baseline_id, before, until, db=self.db)
        identity = canary[-1][0] if canary else None
        return online_delta(
            [s for j, s in canary if j == identity],
            [s for j, s in baseline if j == identity],
            min_sample=slo.online_min_scored,
            tolerance=slo.online_tolerance,
        )

    def _problem(self, route_name: str, record: Hallmark) -> str | None:
        """Why the canary may no longer take more of the route, if it may not."""
        try:
            self.prompts.check(route_name, record, "canary")
        except PromotionRefusedError as exc:
            return exc.message
        return None

    # -- route writes ------------------------------------------------------------ #
    def _step(self, tx: Connection, run: CanaryRun, index: int, now: datetime) -> CanaryRun:
        """Give the canary step ``index``'s share, the rest to the baseline."""
        share = run.steps[index]
        route = self.routes.find(run.route)
        traffic = {run.baseline_id: 100.0 - share, run.hallmark_id: share}
        moved = self.routes.update(
            run.route,
            kind="prompt",
            action="traffic",
            actor=run.requested_by or "system",
            reason=(
                f"canary step {index + 1} of {len(run.steps)}: {run.hallmark_id} takes "
                f"{share:g}% (run {run.id})"
            ),
            hallmark_id=run.hallmark_id,
            expected_revision=run.revision,
            detail={
                "strategy": "canary",
                "weight": share,
                "controller": run.id,
                "step": index + 1,
                "of": len(run.steps),
            },
            conn=tx,
            traffic={h: w for h, w in traffic.items() if w > 0},
            shadow=[h for h in (route.shadow if route else ()) if h != run.hallmark_id],
        )
        started = _iso(now)
        return self._save(
            tx,
            run,
            now,
            step_index=index,
            step_started_at=started,
            revision=moved.revision,
            results=(
                *run.results,
                CanaryStep(step=index + 1, weight=share, started_at=started),
            ),
        )

    def _withdraw(
        self,
        tx: Connection,
        run: CanaryRun,
        now: datetime,
        step: CanaryStep,
        why: str,
        breaches: Sequence[Breach],
    ) -> CanaryRun:
        """Give the canary's share back to the baseline: the route returns to
        what it served before the run."""
        broke = step.model_copy(
            update={
                "outcome": "broke" if breaches else step.outcome,
                "ended_at": _iso(now),
                "breaches": tuple(b.as_dict() for b in breaches),
            }
        )
        if broke.outcome == "watching":
            broke = broke.model_copy(update={"outcome": "stopped"})
        evidence = f", over {step.calls} calls" if breaches else ""
        outcome = (
            f"withdrawn at {run.place}: {why}{evidence}; {run.baseline_id} takes all of the "
            "route's traffic again"
        )
        route = self.routes.find(run.route)
        moved = self.routes.update(
            run.route,
            kind="prompt",
            action="rollback",
            actor=run.requested_by or "system",
            reason=f"canary {run.hallmark_id} {outcome} (run {run.id})",
            hallmark_id=run.baseline_id,
            expected_revision=run.revision,
            detail={
                "controller": run.id,
                "withdrawn": run.hallmark_id,
                "step": run.step_index + 1,
                "of": len(run.steps),
                "weight": run.weight,
                "breaches": [b.as_dict() for b in breaches],
                "figures": broke.model_dump(mode="json"),
            },
            conn=tx,
            traffic={run.baseline_id: 100.0},
            shadow=[h for h in (route.shadow if route else ()) if h != run.hallmark_id],
        )
        return self._close(
            tx,
            run,
            WITHDRAWN,
            outcome,
            now,
            results=(*run.results[:-1], broke),
            revision=moved.revision,
            detail={"breaches": [b.as_dict() for b in breaches]},
        )

    def _settle(
        self, tx: Connection, run: CanaryRun, now: datetime, held: CanaryStep
    ) -> CanaryRun:
        """The canary held every step: it serves the route now."""
        route = self.routes.find(run.route)
        outcome = (
            f"settled: {run.hallmark_id} held every step ({shares_text(run.steps)}) and serves "
            f"the route; {run.baseline_id} is its previous hallmark"
        )
        moved = self.routes.update(
            run.route,
            kind="prompt",
            action="promote",
            actor=run.requested_by or "system",
            reason=f"canary {outcome} (run {run.id})",
            hallmark_id=run.hallmark_id,
            expected_revision=run.revision,
            detail={"strategy": "canary", "controller": run.id, "steps": list(run.steps)},
            conn=tx,
            traffic={run.hallmark_id: 100.0},
            current=run.hallmark_id,
            previous=run.baseline_id,
            shadow=[h for h in (route.shadow if route else ()) if h != run.hallmark_id],
        )
        return self._close(
            tx,
            run,
            SETTLED,
            outcome,
            now,
            results=(*run.results[:-1], held),
            revision=moved.revision,
        )

    # -- endings without a route write ------------------------------------------- #
    def _inconclusive(
        self,
        tx: Connection,
        run: CanaryRun,
        now: datetime,
        step: CanaryStep,
        why: str,
        short: str,
    ) -> CanaryRun:
        ended = step.model_copy(update={"outcome": short, "ended_at": _iso(now)})
        outcome = (
            f"inconclusive at {run.place}: {why} "
            f"in {2 * run.step_seconds} s, so the step proves nothing. The canary keeps "
            f"{run.weight:g}% of the traffic: promote it, withdraw it by promoting "
            f"{run.baseline_id} directly, or start the run again"
        )
        return self._close(
            tx, run, INCONCLUSIVE, outcome, now, results=(*run.results[:-1], ended)
        )

    def _interrupted(
        self, tx: Connection, run: CanaryRun, now: datetime, revision: int | None
    ) -> CanaryRun:
        where = (
            f"it is at revision {revision}, and the run last wrote {run.revision}"
            if revision is not None
            else "it is gone"
        )
        outcome = (
            f"interrupted at {run.place}: route {run.route} was moved by someone else "
            f"({where}), so the run stopped and left it as it is"
        )
        return self._close(tx, run, INTERRUPTED, outcome, now, results=self._stopped(run, now))

    def cancel(self, route_name: str, *, actor: str, reason: str = "") -> CanaryRun:
        """Stop the run on ``route_name``. The route stays as its last step left it."""
        now = self.clock()
        with self.db.transaction() as tx:
            run = self.running_on(route_name)
            if run is None:
                raise CanaryNotFoundError(
                    f"no canary is running on route {route_name!r}", route=route_name
                )
            route = self.routes.find(route_name)
            traffic = ", ".join(
                f"{h} {w:g}%" for h, w in (route.traffic if route else {}).items()
            )
            outcome = (
                f"cancelled by {actor} at {run.place}"
                + (f" ({reason})" if reason else "")
                + f"; the route stays as that step left it: {traffic or 'no traffic'}"
            )
            return self._close(
                tx,
                run,
                CANCELLED,
                outcome,
                now,
                results=self._stopped(run, now),
                actor=actor,
                detail={"reason": reason} if reason else None,
            )

    def _fail(self, run_id: str, exc: Exception, now: datetime) -> CanaryRun:
        message = getattr(exc, "message", None) or str(exc) or type(exc).__name__
        with self.db.transaction() as tx:
            run = self._get(tx, run_id)
            if run.status != RUNNING:
                return run
            outcome = f"failed at {run.place}: {message}; the route was left as it is"
            return self._close(tx, run, FAILED, outcome, now, results=self._stopped(run, now))

    @staticmethod
    def _stopped(run: CanaryRun, now: datetime) -> tuple[CanaryStep, ...]:
        if not run.results or run.results[-1].outcome != "watching":
            return run.results
        last = run.results[-1].model_copy(update={"outcome": "stopped", "ended_at": _iso(now)})
        return (*run.results[:-1], last)

    # -- the record ---------------------------------------------------------------- #
    def _get(self, tx: Connection, run_id: str) -> CanaryRun:
        row = tx.execute(SELECT_RUN_SQL, (run_id,)).fetchone()
        if row is None:
            raise CanaryNotFoundError(f"no canary run {run_id!r}", run=run_id)
        return _run(row)

    @staticmethod
    def _save(tx: Connection, run: CanaryRun, now: datetime, **changes: Any) -> CanaryRun:
        saved = run.model_copy(update={**changes, "updated_at": _iso(now)})
        tx.execute(
            UPDATE_RUN_SQL,
            (
                saved.status,
                saved.step_index,
                saved.step_started_at,
                saved.revision,
                dumps([step.model_dump(mode="json") for step in saved.results]),
                saved.outcome,
                saved.updated_at,
                saved.finished_at,
                saved.id,
                RUNNING,
            ),
        )
        return saved

    def _close(
        self,
        tx: Connection,
        run: CanaryRun,
        status: str,
        outcome: str,
        now: datetime,
        *,
        actor: str | None = None,
        detail: dict[str, Any] | None = None,
        **changes: Any,
    ) -> CanaryRun:
        closed = self._save(
            tx, run, now, status=status, outcome=outcome, finished_at=_iso(now), **changes
        )
        self.audit_log.append(
            tx,
            f"canary.{status}",
            "route",
            run.route,
            outcome="failure" if status == FAILED else "success",
            actor=actor or run.requested_by or "system",
            detail={
                "run": run.id,
                "canary": run.hallmark_id,
                "baseline": run.baseline_id,
                "step": run.step_index + 1,
                "of": len(run.steps),
                "weight": run.weight,
                "outcome": outcome,
                **(detail or {}),
            },
            hallmark_id=run.hallmark_id,
        )
        logger.info(
            "release.canary_" + status,
            extra={"run": run.id, "route": run.route, "canary": run.hallmark_id},
        )
        return closed


def advance_running(settings: Settings | None = None) -> builtins.list[CanaryRun]:
    """Advance every running canary: the job runner's heartbeat calls this."""
    return CanaryController(settings=settings).advance_all()
