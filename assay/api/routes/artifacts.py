"""The artifact registry: every kind side by side, each version with its digest.

Models are registered by training or upload and numbered by the model registry,
which stays the compatibility view; each of their versions is listed here with
its digest, or as pending when it predates digests. Prompts, golden sets and
policies are registered through their own endpoints as each kind lands. Design:
``docs/artifacts.md``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from assay.core.exceptions import ArtifactNotFoundError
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

router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])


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
