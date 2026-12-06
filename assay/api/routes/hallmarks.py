"""Hallmarks over HTTP (Phase 2, docs/hallmarks.md).

Reads are open to viewers: a hallmark is a public statement, and anyone may
verify one -- here, or outside Assay with the public keys from
``GET /api/v1/hallmarks/keys`` and the ``signed_body`` of the hallmark.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from assay.core.signing import ALGORITHM, MESSAGE_PREFIX, get_keyring
from assay.release.dependencies import verify_fully
from assay.release.hallmarks import HallmarkStatus, get_hallmark_store

router = APIRouter(prefix="/api/v1/hallmarks", tags=["hallmarks"])


@router.get("", summary="Hallmarks, newest first")
def list_hallmarks(
    route: str | None = None,
    status: HallmarkStatus | None = None,
    kind: str | None = None,
    name: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    records = get_hallmark_store().recent(
        limit=limit, route=route, status=status, kind=kind, name=name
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
