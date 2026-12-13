"""The artifact registry: every kind side by side, each version with its digest.

Models are registered by training or upload and numbered by the model registry,
which stays the compatibility view; each of their versions is listed here with
its digest, or as pending when it predates digests. Every other kind is
registered here: its content is validated for its kind, and registering
unchanged content returns the existing version. A golden set's items are read
split by split, checked against the split's digest on every read. Design:
``docs/artifacts.md``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from assay.api.security import request_actor
from assay.core.exceptions import ArtifactNotFoundError
from assay.jobs.runner import get_job_runner
from assay.registry.artifacts import (
    ArtifactEntry,
    ArtifactKind,
    ArtifactRepository,
    artifact_kind,
    model_entry,
    registry_view,
    version_entries,
)
from assay.registry.factory import get_registry
from assay.registry.kinds import register_artifact

router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])


class RegisterArtifactRequest(BaseModel):
    model_config = {"extra": "forbid"}

    name: str
    description: str = Field(default="", max_length=2000)
    content: dict[str, Any]


class RenderPromptRequest(BaseModel):
    model_config = {"extra": "forbid"}

    variables: dict[str, Any] = Field(default_factory=dict)


def _full(record: Any) -> dict[str, Any]:
    body = ArtifactEntry.of(record).model_dump(mode="json", exclude={"versions"})
    body["content"] = record.content
    body["metadata"] = record.metadata
    return body


@router.get("", summary="The newest version of every artifact")
def list_artifacts(
    kind: str | None = Query(default=None, description="Only this kind, e.g. model or prompt"),
) -> dict[str, Any]:
    entries = registry_view(ArtifactRepository(), get_registry(), kind)
    kinds: dict[str, int] = {}
    for entry in entries:
        kinds[entry.kind.value] = kinds.get(entry.kind.value, 0) + 1
    return {
        "count": len(entries),
        "kinds": kinds,
        "pending": sum(1 for entry in entries if entry.status == "pending"),
        "artifacts": [entry.model_dump(mode="json") for entry in entries],
    }


@router.get("/{kind}/{name}/versions", summary="Every version of one artifact")
def list_versions(kind: str, name: str) -> dict[str, Any]:
    selected = artifact_kind(kind)
    entries = version_entries(ArtifactRepository(), get_registry(), selected, name)
    if not entries:
        raise ArtifactNotFoundError(
            f"no {selected.value} artifact {name!r}", kind=selected.value, name=name
        )
    return {
        "kind": selected.value,
        "name": name,
        "count": len(entries),
        "versions": [entry.model_dump(mode="json", exclude={"versions"}) for entry in entries],
    }


@router.get("/{kind}/{name}/versions/{version}", summary="One version, with its content")
def get_version(kind: str, name: str, version: int) -> dict[str, Any]:
    selected = artifact_kind(kind)
    record = ArtifactRepository().find(selected, name, version)
    entry: ArtifactEntry
    if selected is ArtifactKind.MODEL:
        # The model registry decides whether the version exists (404 if not).
        entry = model_entry(get_registry().get(name, version), record)
    elif record is None:
        raise ArtifactNotFoundError(
            f"no {selected.value} artifact {name!r} version {version}",
            kind=selected.value,
            name=name,
            version=version,
        )
    else:
        entry = ArtifactEntry.of(record)
    body = entry.model_dump(mode="json", exclude={"versions"})
    body["content"] = record.content if record is not None else None
    body["metadata"] = record.metadata if record is not None else {}
    return body


@router.post("/{kind}", status_code=201, summary="Register a new version")
def register(
    kind: str, payload: RegisterArtifactRequest, request: Request, response: Response
) -> dict[str, Any]:
    """201 with the new version, or 200 with the existing one when the content
    is unchanged. Either way the body carries the digest."""
    record, created = register_artifact(
        ArtifactRepository(),
        kind,
        payload.name,
        payload.content,
        description=payload.description,
        author=request_actor(request),
    )
    if not created:
        response.status_code = 200
    return {**_full(record), "created": created}


@router.post(
    "/prompt/{name}/versions/{version}/render",
    summary="Render a prompt version without invoking a model",
)
def render_prompt(name: str, version: int, payload: RenderPromptRequest) -> dict[str, Any]:
    from assay.llmops.prompts.spec import parse_prompt, render

    record = ArtifactRepository().get(ArtifactKind.PROMPT, name, version)
    spec = parse_prompt(record.content)
    rendered = render(spec, payload.variables)
    return {
        "name": name,
        "version": version,
        "digest": record.digest,
        "target_route": spec.target_route,
        "parameters": spec.parameters.model_dump(exclude_none=True),
        "system": rendered.system,
        "prompt": rendered.prompt,
    }


class EvaluatePromptRequest(BaseModel):
    model_config = {"extra": "forbid"}

    golden_set: str = Field(min_length=1, max_length=64)


@router.post(
    "/prompt/{name}/versions/{version}/evaluate",
    status_code=202,
    summary="Answer a golden set with this version and the one its route serves",
)
def evaluate_prompt_version(
    name: str, version: int, payload: EvaluatePromptRequest, request: Request
) -> dict[str, Any]:
    """Queued as a job: it calls the route's endpoint twice per eval item. The
    stored answers are what a hallmark is decided on where the policy sets
    ``prompts.evaluation`` (docs/evaluation.md)."""
    ArtifactRepository().get(ArtifactKind.PROMPT, name, version)
    actor = request_actor(request)
    job = get_job_runner().submit(
        "prompt_evaluation",
        {
            "name": name,
            "version": version,
            "golden_set": payload.golden_set,
            "actor": actor,
        },
        requested_by=actor,
    )
    return {"job": job, "poll": f"/api/v1/jobs/{job['id']}"}


@router.get(
    "/golden_set/{name}/versions/{version}/splits/{split}",
    summary="One split of a golden set version, checked against its digest",
)
def golden_set_split(
    name: str,
    version: int,
    split: str,
    offset: int = Query(default=0, ge=0, description="Items to skip"),
    limit: int = Query(default=100, ge=1, le=1000, description="Items to return"),
) -> dict[str, Any]:
    from assay.golden.sets import read_split

    record = ArtifactRepository().get(ArtifactKind.GOLDEN_SET, name, version)
    items = read_split(record, split)
    return {
        "name": name,
        "version": version,
        "split": split,
        "digest": record.content["splits"][split]["digest"],
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "items": items[offset : offset + limit],
    }
