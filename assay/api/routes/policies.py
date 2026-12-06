"""Policies over HTTP: the gate's policy now, and every registered version.

A policy is registered as YAML -- the text an approver reviews -- and recorded
as an artifact of kind ``policy``: canonical JSON, versioned and digested.
Registering one needs the approver role, and every registration is audited.
In Phase 1 the approval gate decides under the newest version of the policy
named ``default``, or under the profile's thresholds until one is registered.
Design: ``docs/artifacts.md``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from assay.api.security import request_actor
from assay.core.exceptions import ArtifactNotFoundError
from assay.policy.active import GATE_POLICY, active_policy
from assay.policy.spec import MAX_POLICY_YAML_CHARS, parse_policy, policy_from_yaml
from assay.registry.artifacts import Artifact, ArtifactKind, ArtifactRepository
from assay.registry.kinds import register_artifact

router = APIRouter(prefix="/api/v1/policies", tags=["policies"])


class RegisterPolicyRequest(BaseModel):
    model_config = {"extra": "forbid"}

    name: str
    description: str = Field(default="", max_length=2000)
    policy: str = Field(
        max_length=MAX_POLICY_YAML_CHARS, description="The policy as YAML; JSON is YAML too"
    )


def _body(record: Artifact) -> dict[str, Any]:
    active = active_policy()
    return {
        "name": record.name,
        "version": record.version,
        "digest": record.digest,
        "author": record.author,
        "created_at": record.created_at,
        "description": record.metadata.get("description", ""),
        "content": record.content,
        "yaml": parse_policy(record.content).to_yaml(),
        # Whether the approval gate decides under this exact version now.
        "in_force": active.reference.source == "registered"
        and active.reference.digest == record.digest
        and active.reference.version == record.version
        and record.name == GATE_POLICY,
    }


@router.get("", summary="The gate's policy now, and the newest version of every policy")
def list_policies() -> dict[str, Any]:
    active = active_policy()
    return {
        "gate_policy": GATE_POLICY,
        "active": {
            **active.reference.model_dump(mode="json"),
            "content": active.policy.content(),
            "yaml": active.policy.to_yaml(),
            "thresholds": active.thresholds(),
            # How calls through prompt routes are run, defaults filled in; it
            # governs calls, not decisions (docs/gateway.md, Policy).
            "gateway": active.policy.gateway.model_dump(mode="json"),
            "decision_digest": active.decision_digest,
        },
        "policies": [
            {
                "name": record.name,
                "version": record.version,
                "digest": record.digest,
                "versions": count,
                "author": record.author,
                "created_at": record.created_at,
                "description": record.metadata.get("description", ""),
            }
            for record, count in ArtifactRepository().newest(ArtifactKind.POLICY)
        ],
    }


@router.get(
    "/{name}", summary="A policy's newest version, or the one asked for, with its YAML"
)
def get_policy(
    name: str, version: int | None = Query(default=None, ge=1, description="Default: newest")
) -> dict[str, Any]:
    repository = ArtifactRepository()
    if version is not None:
        record = repository.get(ArtifactKind.POLICY, name, version)
    else:
        newest = repository.latest(ArtifactKind.POLICY, name)
        if newest is None:
            raise ArtifactNotFoundError(f"no policy {name!r}", kind="policy", name=name)
        record = newest
    return _body(record)


@router.post("", status_code=201, summary="Register a policy version from YAML (approver)")
def register_policy(
    payload: RegisterPolicyRequest, request: Request, response: Response
) -> dict[str, Any]:
    """201 with the new version, or 200 with the existing one when the policy
    is unchanged. Registering ``default`` changes what the gate decides under
    from the next decision on."""
    policy = policy_from_yaml(payload.policy)
    record, created = register_artifact(
        ArtifactRepository(),
        ArtifactKind.POLICY,
        payload.name,
        policy.content(),
        description=payload.description,
        author=request_actor(request),
    )
    if not created:
        response.status_code = 200
    return {**_body(record), "created": created}
