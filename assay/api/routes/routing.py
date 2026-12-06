"""Route endpoints (Phase 2, docs/hallmarks.md, Routes).

A route is the name callers use: a model's endpoint, or a prompt's target
route. It points at hallmarks, never at artifacts, and moves only through
promote and rollback. A model route is promoted by a deployment job, so every
strategy, health gate and rollback of the deployment manager applies.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from assay.api.routes.deployments import submit_deployment
from assay.api.security import request_actor
from assay.core.exceptions import HallmarkError
from assay.deployment.manager import get_deployment_manager
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import get_hallmark_store
from assay.release.routes import Route, get_route_store
from assay.schemas.common import DeploymentStrategy
from assay.schemas.deployment import DeploymentRequest, RollbackResult

router = APIRouter(prefix="/api/v1/routes", tags=["routes"])


class PromoteBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hallmark_id: str = Field(pattern=r"^hm_[0-9a-f]{32}$")
    strategy: DeploymentStrategy | None = None
    canary_steps: list[int] | None = None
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
def promote(route: str, payload: PromoteBody, request: Request) -> dict[str, Any]:
    """For a model route, a deployment job under the hallmark (202).

    Live strategies need a production hallmark; ``shadow`` also accepts a
    staging one (I6). The strategy defaults to the environment's.
    """
    record = get_hallmark_store().get(payload.hallmark_id)
    if record.scope.route != route:
        raise HallmarkError(
            f"hallmark {record.id} covers route {record.scope.route!r}, not {route!r}",
            hallmark=record.id,
            route=route,
        )
    if record.artifact.kind != "model":
        raise HallmarkError(
            f"route {route!r} is a {record.artifact.kind} route; only model routes are "
            "promoted so far",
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


@router.post(
    "/{route:path}/rollback", response_model=RollbackResult, summary="Roll a route back"
)
def rollback(
    route: str,
    request: Request,
    payload: RouteRollbackBody = Body(default=RouteRollbackBody()),
) -> RollbackResult:
    """Return the route to its previous hallmark if that is still valid, else the
    newest valid production hallmark in its history; refuse if there is none."""
    current = get_route_store().get(route)
    if current.kind != "model":
        raise HallmarkError(
            f"route {route!r} is a {current.kind} route; only model routes are rolled back "
            "so far",
            route=route,
        )
    return get_deployment_manager().rollback(
        endpoint_name=route, reason=payload.reason, actor=request_actor(request)
    )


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
