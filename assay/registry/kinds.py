"""What each artifact kind's content must be before it gets a version.

Registration goes through here: the content is validated for its kind and put
in canonical form (every default filled in the same way), so equal content
always gets the same digest. Design: ``docs/artifacts.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from assay.core.exceptions import ArtifactError
from assay.registry.artifacts import (
    Artifact,
    ArtifactKind,
    ArtifactRepository,
    artifact_kind,
    validate_artifact_name,
)

# Kinds whose schema belongs to a later phase; the registry already stores them.
_LATER = {
    ArtifactKind.JUDGE: "Phase 5 (calibrated judges)",
    ArtifactKind.ENDPOINT_CONFIG: "Phase 7 (performance evidence)",
}


def canonical_content(kind: ArtifactKind, content: Mapping[str, Any]) -> dict[str, Any]:
    """``content`` validated for ``kind``, in the form its digest covers."""
    if not isinstance(content, Mapping):
        raise ArtifactError("artifact content must be an object", kind=kind.value)
    if kind is ArtifactKind.PROMPT:
        from assay.llmops.prompts.spec import parse_prompt

        return parse_prompt(content).content()
    if kind is ArtifactKind.MODEL:
        raise ArtifactError(
            "model versions are registered by training or upload, which number them",
            kind=kind.value,
        )
    if kind in _LATER:
        raise ArtifactError(
            f"registering {kind.value} artifacts arrives with {_LATER[kind]}", kind=kind.value
        )
    raise ArtifactError(f"{kind.value} artifacts cannot be registered yet", kind=kind.value)


def register_artifact(
    repository: ArtifactRepository,
    kind: ArtifactKind | str,
    name: str,
    content: Mapping[str, Any],
    *,
    description: str = "",
    author: str | None = None,
) -> tuple[Artifact, bool]:
    """Validate and record ``content`` as the next version of ``name``."""
    selected = artifact_kind(kind)
    validate_artifact_name(name)
    canonical = canonical_content(selected, content)
    metadata = {"description": description} if description else {}
    return repository.register(selected, name, canonical, metadata=metadata, author=author)
