"""Hallmarks over HTTP (Phase 2, docs/hallmarks.md).

Reads are open to viewers: a hallmark is a public statement, and anyone may
verify one -- here, or outside Assay with the public keys from
``GET /api/v1/hallmarks/keys`` and the ``signed_body`` of the hallmark.

Requesting one needs an engineer; approving, rejecting and revoking need an
approver (``assay.api.security``). A forced hallmark has no route here: it is
issued from the CLI only.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from assay.api.security import request_actor
from assay.core.signing import ALGORITHM, MESSAGE_PREFIX, get_keyring
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.dependencies import verify_fully
from assay.release.hallmarks import HallmarkStatus, get_hallmark_store
from assay.release.usage import DEFAULT_WINDOW, usage_in_window

router = APIRouter(prefix="/api/v1/hallmarks", tags=["hallmarks"])


class ApprovalBody(BaseModel):
    comment: str | None = Field(default=None, max_length=2000)


class RejectionBody(BaseModel):
    comment: str = Field(min_length=1, max_length=2000)


class RevocationBody(BaseModel):
    reason: str = Field(min_length=1, max_length=2000)


def _identified(request: Request) -> bool:
    """Whether the caller is a known principal, which separation of duties needs."""
    principal = getattr(request.state, "principal", None)
    return bool(principal is not None and principal.authenticated)


@router.post(
    "",
    status_code=201,
    summary="Request a hallmark: 201 valid, 202 pending, 409 refused, 422 evidence missing",
)
def request_hallmark(
    payload: HallmarkRequest, request: Request, response: Response
) -> dict[str, Any]:
    record = get_decision_service().request(payload, actor=request_actor(request))
    if record.status is HallmarkStatus.PENDING:
        response.status_code = 202
    return record.view()


@router.post("/{hallmark_id}/approve", summary="Approve a pending hallmark")
def approve_hallmark(
    hallmark_id: str, request: Request, payload: ApprovalBody | None = None
) -> dict[str, Any]:
    """Re-runs every check under the policy in force; the approver may not be
    the artifact's author, and must be identified (an API key)."""
    record = get_decision_service().approve(
        hallmark_id,
        approver=request_actor(request),
        identified=_identified(request),
        comment=payload.comment if payload else None,
    )
    return record.view()


@router.post("/{hallmark_id}/reject", summary="Reject a pending hallmark")
def reject_hallmark(
    hallmark_id: str, payload: RejectionBody, request: Request
) -> dict[str, Any]:
    record = get_decision_service().reject(
        hallmark_id, actor=request_actor(request), comment=payload.comment
    )
    return record.view()


@router.post("/{hallmark_id}/revoke", summary="Withdraw a valid hallmark")
def revoke_hallmark(
    hallmark_id: str, payload: RevocationBody, request: Request
) -> dict[str, Any]:
    record = get_decision_service().revoke(
        hallmark_id, actor=request_actor(request), reason=payload.reason
    )
    return record.view()


@router.get("", summary="Hallmarks, newest first")
def list_hallmarks(
    route: str | None = None,
    status: HallmarkStatus | None = None,
    kind: str | None = None,
    name: str | None = None,
    version: int | None = Query(default=None, ge=1),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    records = get_hallmark_store().recent(
        limit=limit, route=route, status=status, kind=kind, name=name, version=version
    )
    return {"count": len(records), "hallmarks": [r.view() for r in records]}


@router.get("/keys", summary="Public keys, for verifying hallmarks outside Assay")
def keys() -> dict[str, Any]:
    return {
        "algorithm": ALGORITHM,
        "message": (
            f"{MESSAGE_PREFIX.decode().strip()!r}, a newline, then the hallmark's "
            "signed_body as UTF-8"
        ),
        "keys": get_keyring().public_keys(),
    }


@router.get(
    "/{hallmark_id}/usage",
    summary="A hallmark's calls, errors, cost per 1,000 calls and latency over a window",
)
def hallmark_usage(
    hallmark_id: str, window: str = Query(default=DEFAULT_WINDOW, max_length=8)
) -> dict[str, Any]:
    """From the traces of the calls it served (``window``: ``30m``, ``24h``,
    ``7d``). Shadow calls are counted apart: they answered nobody."""
    get_hallmark_store().get(hallmark_id)  # an unknown id is a 404
    return {"window": window, **usage_in_window(hallmark_id, window).as_dict()}


@router.get("/{hallmark_id}", summary="One hallmark, with what it was decided on")
def get_hallmark(hallmark_id: str) -> dict[str, Any]:
    store = get_hallmark_store()
    record = store.get(hallmark_id)
    return {
        **record.view(),
        "dependencies": [dep.__dict__ for dep in store.dependencies(hallmark_id)],
    }


@router.get(
    "/{hallmark_id}/verify",
    summary="Verify a hallmark's signature, its record and every dependency",
)
def verify(hallmark_id: str, deep: bool = False) -> dict[str, Any]:
    """``serves`` is true only when the hallmark is valid, its signature
    verifies, its record agrees with its signed body, and everything it was
    decided on is unchanged. ``deep`` also re-hashes a model's file."""
    return verify_fully(get_hallmark_store().get(hallmark_id), deep=deep).as_dict()
