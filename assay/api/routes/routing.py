"""Route endpoints (Phase 2, docs/hallmarks.md, Routes).

A route is the name callers use: a model's endpoint, or a prompt's target
route. It points at hallmarks, never at artifacts, and moves only through
promote and rollback. A model route is promoted by a deployment job, so every
strategy, health gate and rollback of the deployment manager applies. A
prompt route has nothing to load, so it moves in one audited route write
(:mod:`assay.release.promotion`), or in steps under the release controller,
which holds a canary's own calls to the policy's SLOs at every step
(:mod:`assay.release.controller`).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from assay.api.routes.deployments import submit_deployment
from assay.api.security import request_actor
from assay.core.exceptions import HallmarkError, PromotionRefusedError
from assay.deployment.manager import get_deployment_manager
from assay.gateway.budgets import budget_view
from assay.llmops.online_judge import judge_status, online_rules, route_drift
from assay.release.controller import MAX_STEP_SECONDS, MAX_STEPS, CanaryController
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import get_hallmark_store
from assay.release.promotion import PromptRoutes
from assay.release.routes import Route, get_route_store
from assay.release.usage import DEFAULT_WINDOW, online_scores, usage_on_route, window_bounds
from assay.schemas.common import DeploymentStrategy
from assay.schemas.deployment import DeploymentRequest

router = APIRouter(prefix="/api/v1/routes", tags=["routes"])


class PromoteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hallmark_id: str = Field(pattern=r"^hm_[0-9a-f]{32}$")
    strategy: DeploymentStrategy | None = None
    canary_steps: list[int] | None = None
    # A prompt canary's share of traffic; a model canary follows canary_steps.
    weight: float | None = Field(default=None, gt=0, le=100)
    reason: str = Field(default="", max_length=500)


class RouteRollbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="manual rollback", max_length=500)


class CanaryBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hallmark_id: str = Field(pattern=r"^hm_[0-9a-f]{32}$")
    # Shares of traffic, rising; 100 is added when they stop short of it. By
    # default the deployment settings' canary steps and step time.
    steps: list[float] | None = Field(default=None, min_length=1, max_length=MAX_STEPS)
    step_seconds: int | None = Field(default=None, ge=1, le=MAX_STEP_SECONDS)
    reason: str = Field(default="", max_length=500)


class CanaryCancelBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="", max_length=500)


def _hallmarks(route: Route) -> dict[str, Any]:
    """Each hallmark the route names, and whether it may serve now."""
    store = get_hallmark_store()
    out: dict[str, Any] = {}
    for hallmark_id in route.hallmark_ids():
        record = store.find(hallmark_id)
        if record is None:
            out[hallmark_id] = {"missing": True, "serves": False}
            continue
        problem = hallmark_problem(
            record,
            route=route.name,
            kind=record.artifact.kind,
            name=record.artifact.name,
        )
        out[hallmark_id] = {
            **record.summary(),
            "version": record.artifact.version,
            "forced": record.forced,
            "serves": problem is None,
            "problem": problem,
        }
    return out


def _view(route: Route) -> dict[str, Any]:
    return {**route.model_dump(mode="json"), "hallmarks": _hallmarks(route)}


@router.get("", summary="Routes, with the hallmarks they point at")
def list_routes() -> dict[str, Any]:
    routes = get_route_store().all()
    return {"count": len(routes), "routes": [_view(route) for route in routes]}


@router.post("/{route:path}/promote", status_code=202, summary="Move a route to a hallmark")
def promote(
    route: str, payload: PromoteBody, request: Request, response: Response
) -> dict[str, Any]:
    """For a model route, a deployment job under the hallmark (202). For a prompt
    route, the route itself, moved at once (200).

    Live strategies need a production hallmark; ``shadow`` also accepts a
    staging one (I6). A model route's strategy defaults to the environment's; a
    prompt route's to ``direct``. A prompt canary takes ``weight`` percent of
    the traffic (by default the first of the canary steps).
    """
    record = get_hallmark_store().get(payload.hallmark_id)
    if record.scope.route != route:
        raise HallmarkError(
            f"hallmark {record.id} covers route {record.scope.route!r}, not {route!r}",
            hallmark=record.id,
            route=route,
        )
    if record.artifact.kind == "prompt":
        if payload.canary_steps is not None:
            raise PromotionRefusedError(
                "a prompt route takes a canary's share as weight, not canary_steps",
                route=route,
            )
        strategy = payload.strategy.value if payload.strategy is not None else "direct"
        moved = PromptRoutes().promote(
            route,
            record,
            strategy=strategy,
            weight=payload.weight,
            actor=request_actor(request),
            reason=payload.reason,
        )
        response.status_code = 200
        return {"strategy": strategy, "hallmark_id": record.id, "route": _view(moved)}
    if payload.weight is not None:
        raise PromotionRefusedError(
            "weight is a prompt canary's share; a model canary follows canary_steps",
            route=route,
        )
    return submit_deployment(
        DeploymentRequest(
            model_name=record.artifact.name,
            model_version=record.artifact.version,
            hallmark_id=record.id,
            strategy=payload.strategy,
            canary_steps=payload.canary_steps,
            reason=payload.reason,
        ),
        request_actor(request),
    )


@router.post("/{route:path}/rollback", summary="Roll a route back")
def rollback(
    route: str,
    request: Request,
    payload: RouteRollbackBody = Body(default=RouteRollbackBody()),
) -> dict[str, Any]:
    """Return the route to its previous hallmark if that is still valid, else the
    newest valid production hallmark in its history; refuse if there is none.

    A model route rolls back through the deployment manager, whose result this
    returns; a prompt route answers with the route as it now stands.
    """
    current = get_route_store().get(route)
    actor = request_actor(request)
    if current.kind == "prompt":
        done = PromptRoutes().rollback(route, actor=actor, reason=payload.reason)
        return {
            "succeeded": True,
            "rolled_back_from": done.rolled_back_from,
            "rolled_back_to": done.rolled_back_to.id,
            "version": done.rolled_back_to.artifact.version,
            "reason": payload.reason,
            "route": _view(done.route),
        }
    result = get_deployment_manager().rollback(
        endpoint_name=route, reason=payload.reason, actor=actor
    )
    return result.model_dump(mode="json")


@router.post(
    "/{route:path}/canary/cancel",
    summary="Stop the canary running on a route; the route stays as its last step left it",
)
def cancel_canary(
    route: str,
    request: Request,
    payload: CanaryCancelBody = Body(default=CanaryCancelBody()),
) -> dict[str, Any]:
    run = CanaryController().cancel(route, actor=request_actor(request), reason=payload.reason)
    return {"run": run.view(), "route": _view(get_route_store().get(route))}


@router.post(
    "/{route:path}/canary",
    status_code=201,
    summary="Run a prompt canary in steps, held to the policy's SLOs",
)
def start_canary(route: str, payload: CanaryBody, request: Request) -> dict[str, Any]:
    """Record a canary run and write its first step at once. The run then
    advances on the job runner's heartbeat: to the next share once a step has
    held for its time, back to the current hallmark on a breach of the
    policy's ``gateway.slo``, and to the route's current hallmark after the
    last step (docs/gateway.md, The release controller)."""
    record = get_hallmark_store().get(payload.hallmark_id)
    if record.scope.route != route:
        raise HallmarkError(
            f"hallmark {record.id} covers route {record.scope.route!r}, not {route!r}",
            hallmark=record.id,
            route=route,
        )
    if record.artifact.kind != "prompt":
        raise PromotionRefusedError(
            "a model route's canary is a deployment, with its own steps and health gates: "
            f"POST /api/v1/routes/{route}/promote with strategy canary",
            route=route,
        )
    run = CanaryController().start(
        route,
        record.id,
        steps=payload.steps,
        step_seconds=payload.step_seconds,
        actor=request_actor(request),
        reason=payload.reason,
    )
    return {"run": run.view(), "route": _view(get_route_store().get(route))}


@router.get("/{route:path}/canaries", summary="The release controller's runs on a route")
def list_canaries(route: str, limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
    """Newest first, each with its steps as they were judged. ``slo`` is what
    the running canary, if there is one, is judged by now: the policy in force
    for its scope, which the controller reads afresh at every judgement."""
    found = get_route_store().get(route)
    controller = CanaryController()
    runs = controller.runs_on(found.name, limit)
    running = controller.running_on(found.name)
    slo = None
    if running is not None:
        record = get_hallmark_store().get(running.hallmark_id)
        slo = controller.slo(record).model_dump(mode="json")
    return {
        "route": found.name,
        "count": len(runs),
        "runs": [run.view() for run in runs],
        "slo": slo,
    }


@router.get(
    "/{route:path}/usage",
    summary="Calls, errors, cost per 1,000 calls and latency for each hallmark a route names",
)
def route_usage(
    route: str, window: str = Query(default=DEFAULT_WINDOW, max_length=8)
) -> dict[str, Any]:
    """Every hallmark the route names -- current, canary, shadow and previous --
    and every one that served on it in the ``window`` (``30m``, ``24h``, ``7d``)
    but is no longer named, all over the same window; and, where the policy
    gives routes a budget, what the route has spent of it this period."""
    found = get_route_store().get(route)
    return {
        "route": found.name,
        "window": window,
        "hallmarks": usage_on_route(found, window),
        "budget": budget_view(found.name),
    }


@router.get("/{route:path}/online", summary="Online quality grades and drift on a route")
def route_online(
    route: str, window: str = Query(default=DEFAULT_WINDOW, max_length=8)
) -> dict[str, Any]:
    """The policy's judge and whether it may gate in each locale, the grades of
    each hallmark that served on it in ``window``, and the route's drift: its
    last day against the six before (docs/online.md)."""
    found = get_route_store().get(route)
    rules = online_rules()
    since, until = (
        t.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        for t in window_bounds(window)
    )
    grades = {}
    # As in usage: one that served in the window but is no longer named counts,
    # so a withdrawn canary's grades can still be read.
    for hallmark_id in [u["hallmark_id"] for u in usage_on_route(found, window)]:
        scores = [s for _, s in online_scores(hallmark_id, since, until)]
        grades[hallmark_id] = {
            "graded": len(scores),
            "mean": sum(scores) / len(scores) if scores else None,
        }
    return {
        "route": found.name,
        "window": window,
        "rules": rules.model_dump(mode="json"),
        "judge": judge_status(rules.judge, min_kappa=rules.min_kappa) if rules.judge else None,
        "grades": grades,
        "drift": route_drift(found.name),
    }


@router.get("/{route:path}", summary="One route, its hallmarks and its history")
def get_route(route: str, history: int = Query(default=20, ge=0, le=500)) -> dict[str, Any]:
    store = get_route_store()
    current = store.get(route)
    return {
        **_view(current),
        "history": [
            change.model_dump(mode="json") for change in store.history(route, history)
        ],
    }
