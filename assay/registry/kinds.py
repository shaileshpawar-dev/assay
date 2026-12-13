"""What each artifact kind's content must be before it gets a version.

Registration goes through here: the content is validated for its kind and put
in canonical form (every default filled in the same way), so equal content
always gets the same digest. A golden set's items go to the artifact store,
named by their digests, and its record holds those digests (see
:mod:`assay.golden.sets`). Design: ``docs/artifacts.md``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from assay.core.exceptions import ArtifactError
from assay.core.storage import ArtifactStore
from assay.registry.artifacts import (
    Artifact,
    ArtifactKind,
    ArtifactRepository,
    artifact_kind,
    validate_artifact_name,
)

# Kinds whose schema belongs to a later phase; the registry already stores them.
_LATER = {
    ArtifactKind.ENDPOINT_CONFIG: "Phase 7 (performance evidence)",
}


def canonical_content(kind: ArtifactKind, content: Mapping[str, Any]) -> dict[str, Any]:
    """``content`` validated for ``kind``, in the form its digest covers."""
    if not isinstance(content, Mapping):
        raise ArtifactError("artifact content must be an object", kind=kind.value)
    if kind is ArtifactKind.PROMPT:
        from assay.llmops.prompts.spec import parse_prompt

        return parse_prompt(content).content()
    if kind is ArtifactKind.POLICY:
        from assay.policy.spec import parse_policy

        return parse_policy(content).content()
    if kind is ArtifactKind.JUDGE:
        from pydantic import ValidationError

        from assay.golden.judges import JudgeSpec

        try:
            return JudgeSpec.model_validate(dict(content)).model_dump(mode="json")
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'judge'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ArtifactError(f"not a judge: {problems}", kind=kind.value) from None
    if kind is ArtifactKind.MODEL:
        raise ArtifactError(
            "model versions are registered by training or upload, which number them",
            kind=kind.value,
        )
    if kind is ArtifactKind.GOLDEN_SET:
        raise ArtifactError(
            "a golden set's items go to the artifact store; register it with "
            "register_artifact",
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
    store: ArtifactStore | None = None,
) -> tuple[Artifact, bool]:
    """Validate and record ``content`` as the next version of ``name``.

    ``store`` is where a golden set's items go; the configured artifact store
    when not given. Other kinds keep their whole content in the record.
    """
    selected = artifact_kind(kind)
    validate_artifact_name(name)
    if selected is ArtifactKind.GOLDEN_SET:
        from assay.golden.sets import register_golden_set

        if not isinstance(content, Mapping):
            raise ArtifactError("artifact content must be an object", kind=selected.value)
        return register_golden_set(
            repository, name, content, description=description, author=author, store=store
        )
    canonical = canonical_content(selected, content)
    metadata = {"description": description} if description else {}
    return repository.register(selected, name, canonical, metadata=metadata, author=author)
