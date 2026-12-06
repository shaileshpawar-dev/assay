"""Route endpoints (Phase 2, docs/hallmarks.md, Routes).

A route is the name callers use: a model's endpoint, or a prompt's target
route. It points at hallmarks, never at artifacts, and moves only through
promote and rollback. A model route is promoted by a deployment job, so every
strategy, health gate and rollback of the deployment manager applies. A
prompt route has nothing to load, so it moves in one audited route write
(:mod:`assay.release.promotion`).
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
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import get_hallmark_store
from assay.release.promotion import PromptRoutes
from assay.release.routes import Route, get_route_store
from assay.release.usage import DEFAULT_WINDOW, usage_on_route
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
