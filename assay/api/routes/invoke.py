"""Calling a prompt route (Phase 2, docs/hallmarks.md, Invoke).

A caller names a route and its variables, never a prompt version: the route's
hallmarks decide what answers (:mod:`assay.release.invoke`).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from assay.core.logging import new_request_id
from assay.release.invoke import get_invoke_service

router = APIRouter(prefix="/api/v1", tags=["invoke"])

KEY_DESCRIPTION = (
    "The split key: one key always lands on the same hallmark while the route's "
    "traffic is unchanged. A user or session id keeps one caller on one variant; "
    "by default each request is its own key."
)


class InvokeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variables: dict[str, Any] = Field(default_factory=dict)
    key: str | None = Field(
        default=None, min_length=1, max_length=200, description=KEY_DESCRIPTION
    )


@router.post("/invoke/{route:path}", summary="Call a prompt route")
def invoke(
    route: str, payload: InvokeBody, request: Request, background: BackgroundTasks
) -> dict[str, Any]:
    """Render the prompt version the route's hallmark covers, call the endpoint the
    hallmark names, and return its output with whether it matches the version's
    output schema. The route's shadow hallmarks get the same variables after
    this answer is sent."""
    request_id = getattr(request.state, "request_id", None) or new_request_id()
    service = get_invoke_service()
    result = service.invoke(
        route, payload.variables, key=payload.key or request_id, request_id=request_id
    )
    if result.shadows:
        background.add_task(
            service.mirror, route, result.shadows, payload.variables, request_id=request_id
        )
    return result.view()


@router.get("/resolve/{route:path}", summary="Where a split key lands on a prompt route")
def resolve(
    route: str, key: str = Query(min_length=1, max_length=200, description=KEY_DESCRIPTION)
) -> dict[str, Any]:
    """The hallmark ``key`` lands on, and whether it would answer now. Nothing is
    rendered or called."""
    return get_invoke_service().resolve(route, key)
