"""Golden sets: labelled items, content-addressed by split.

A golden set holds items -- JSON objects, each an input with its labels -- in
up to three splits:

``calibration``
    labelled items judges are calibrated against (Phase 5);
``anchor``
    fixed items that stay the same from release to release;
``eval``
    the items candidates are compared on (Phase 4).

Each split's digest covers its items as sorted canonical JSON lines (sorted
keys, NFC text), so the order items arrive in does not change it, while any
changed, added, removed or duplicated item does. The set's digest covers the
split digests together with the item schema, provenance, licence and
languages. Items live in the artifact store at
``golden_sets/<name>/<split digest hex>.jsonl`` -- a location the digest itself
determines -- and are checked against the digest every time they are read.
Design: ``docs/artifacts.md``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from assay.core.digest import (
    DIGEST_PREFIX,
    CanonicalFormError,
    canonical_json,
    canonical_jsonl,
    digest_bytes,
)
from assay.core.exceptions import ArtifactConflictError, ArtifactNotFoundError, GoldenSetError
from assay.core.json_schema import check_schema, schema_errors, validator
from assay.core.storage import ArtifactStore, build_artifact_store
from assay.registry.artifacts import (
    Artifact,
    ArtifactKind,
    ArtifactRepository,
    validate_artifact_name,
)

SplitName = Literal["calibration", "anchor", "eval"]
SPLITS: tuple[SplitName, ...] = ("calibration", "anchor", "eval")
MAX_SPLIT_ITEMS = 100_000
MAX_SPLIT_BYTES = 64 * 1024 * 1024

# BCP 47 language tags in their usual case: "en", "ja", "pt-BR", "zh-Hant".
LanguageTag = Annotated[str, Field(pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")]

_SPDX_ID = re.compile(
    r"^(?:LicenseRef-[A-Za-z0-9.-]+"
    r"|DocumentRef-[A-Za-z0-9.-]+:LicenseRef-[A-Za-z0-9.-]+"
    r"|[A-Za-z0-9][A-Za-z0-9.-]*\+?)$"
)
_SPDX_OPERATORS = ("AND", "OR", "WITH")


def spdx_expression(value: str) -> str:
    """``value`` if it is an SPDX licence expression naming a known licence.

    Syntax only: identifiers joined by AND, OR and WITH, with parentheses.
    ``NOASSERTION`` and ``NONE`` are refused -- a golden set's licence must be
    known; data under your own terms is ``LicenseRef-<name>``.
    """
    depth, expect_identifier = 0, True
    for part in re.findall(r"\(|\)|[^\s()]+", value):
        if part == "(" and expect_identifier:
            depth += 1
        elif part == ")" and not expect_identifier and depth > 0:
            depth -= 1
        elif part in _SPDX_OPERATORS and not expect_identifier:
            expect_identifier = True
        elif expect_identifier and part not in _SPDX_OPERATORS and _SPDX_ID.match(part):
            if part.upper() in ("NOASSERTION", "NONE"):
                raise ValueError(
                    "the licence must be known; data under your own terms is "
                    "'LicenseRef-<name>'"
                )
            expect_identifier = False
        else:
            raise ValueError(f"{value!r} is not an SPDX licence expression")
    if expect_identifier or depth:
        raise ValueError(f"{value!r} is not an SPDX licence expression")
    return value


class Provenance(BaseModel):
    """Where a golden set's items came from and how they were labelled."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=2000)
    method: str | None = Field(default=None, max_length=2000)
    collected: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=4000)


class GoldenSetSpec(BaseModel):
    """What a golden set is registered from, items included."""

    model_config = ConfigDict(extra="forbid")

    item_schema: dict[str, Any]
    provenance: Provenance
    licence: str
    languages: list[LanguageTag] | None = Field(default=None, min_length=1, max_length=50)
    splits: dict[SplitName, list[dict[str, Any]]]

    @field_validator("item_schema")
    @classmethod
    def _item_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        check_schema(value, "item_schema")
        if value.get("type") != "object":
            raise ValueError('the item schema must describe an object ("type": "object")')
        return value

    @field_validator("licence")
    @classmethod
    def _licence(cls, value: str) -> str:
        return spdx_expression(value)

    @field_validator("splits")
    @classmethod
    def _splits(
        cls, value: dict[SplitName, list[dict[str, Any]]]
    ) -> dict[SplitName, list[dict[str, Any]]]:
        if not value:
            raise ValueError(f"a golden set needs at least one split: {', '.join(SPLITS)}")
        for name, items in value.items():
            if not items:
                raise ValueError(f"the {name} split is empty")
            if len(items) > MAX_SPLIT_ITEMS:
                raise ValueError(
                    f"the {name} split has {len(items)} items; the limit is {MAX_SPLIT_ITEMS}"
                )
        return value


def parse_golden_set(content: Mapping[str, Any]) -> GoldenSetSpec:
    """``content`` as a golden set, or a GoldenSetError listing what is wrong."""
    try:
        return GoldenSetSpec.model_validate(dict(content))
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(p) for p in error['loc']) or 'golden set'}: {error['msg']}"
            for error in exc.errors()[:10]
        ]
        raise GoldenSetError(
            "the golden set is not valid: " + "; ".join(problems), problems=problems
        ) from None


def split_key(name: str, digest: str) -> str:
    """Where a split's items live: a location its digest determines."""
    return f"golden_sets/{name}/{digest.removeprefix(DIGEST_PREFIX)}.jsonl"


def _canonical_split(split: str, items: list[dict[str, Any]], checker: Any) -> bytes:
    """A split's items as canonical JSON lines, once every item fits the schema."""
    problems: list[str] = []
    for index, item in enumerate(items):
        try:
            canonical = json.loads(canonical_json(item))
        except CanonicalFormError as exc:
            problems.append(f"{split}[{index}]: {exc}")
            continue
        problems.extend(f"{split}[{index}]/{p}" for p in schema_errors(checker, canonical, 3))
        if len(problems) >= 5:
            break
    if problems:
        raise GoldenSetError(
            "items do not match the item schema: " + "; ".join(problems[:5]),
            problems=problems[:5],
        )
    payload = canonical_jsonl(items)
    if len(payload) > MAX_SPLIT_BYTES:
        raise GoldenSetError(
            f"the {split} split is {len(payload)} bytes as canonical JSON lines; "
            f"the limit is {MAX_SPLIT_BYTES}"
        )
    return payload


def register_golden_set(
    repository: ArtifactRepository,
    name: str,
    content: Mapping[str, Any],
    *,
    description: str = "",
    author: str | None = None,
    store: ArtifactStore | None = None,
) -> tuple[Artifact, bool]:
    """Store each split's items under its digest, then record the set.

    Returns the record and whether it is new, as ``register`` does: content
    equal to the newest version's returns that version.
    """
    validate_artifact_name(name)
    spec = parse_golden_set(content)
    store = store or build_artifact_store()
    checker = validator(spec.item_schema)

    # Every split is checked before any is stored.
    payloads = {
        split: _canonical_split(split, spec.splits[split], checker)
        for split in SPLITS
        if split in spec.splits
    }
    splits: dict[str, dict[str, Any]] = {}
    lines: dict[str, Counter[bytes]] = {}
    for split, payload in payloads.items():
        digest = digest_bytes("golden_split", payload)
        # Content-addressed, so writing it again is harmless -- and repairs a
        # copy that no longer matches.
        store.put_bytes(split_key(name, digest), payload)
        splits[split] = {"digest": digest, "items": len(spec.splits[split])}
        lines[split] = Counter(payload.splitlines())

    canonical: dict[str, Any] = {
        "item_schema": spec.item_schema,
        "provenance": spec.provenance.model_dump(mode="json", exclude_none=True),
        "licence": spec.licence,
        "splits": splits,
    }
    if spec.languages:
        canonical["languages"] = sorted(set(spec.languages))

    # Facts about the items that are not content: Phase 4 decides what they block.
    metadata: dict[str, Any] = {"description": description} if description else {}
    repeated = {
        split: sum(count - 1 for count in counts.values())
        for split, counts in lines.items()
        if len(counts) < sum(counts.values())
    }
    if repeated:
        metadata["repeated_items"] = repeated
    shared = {
        f"{a}/{b}": len(lines[a].keys() & lines[b].keys())
        for a, b in combinations(lines, 2)
        if lines[a].keys() & lines[b].keys()
    }
    if shared:
        metadata["shared_items"] = shared
    return repository.register(
        ArtifactKind.GOLDEN_SET,
        name,
        canonical,
        metadata=metadata,
        storage_uri=store.uri(f"golden_sets/{name}"),
        author=author,
    )


def read_split(
    record: Artifact, split: str, store: ArtifactStore | None = None
) -> list[dict[str, Any]]:
    """A split's items in canonical order, after checking them against its digest."""
    if record.kind is not ArtifactKind.GOLDEN_SET:
        raise GoldenSetError(f"{record.key} is not a golden set")
    if not record.verify():
        raise ArtifactConflictError(
            f"the record of {record.key} no longer matches its digest", digest=record.digest
        )
    info = record.content["splits"].get(split)
    if info is None:
        raise ArtifactNotFoundError(
            f"{record.key} has no {split!r} split", available=sorted(record.content["splits"])
        )
    store = store or build_artifact_store()
    key = split_key(record.name, info["digest"])
    try:
        payload = store.get_bytes(key)
    except FileNotFoundError as exc:
        raise ArtifactNotFoundError(
            f"the {split} items of {record.key} are missing from the artifact store",
            key=key,
        ) from exc
    if digest_bytes("golden_split", payload) != info["digest"]:
        raise ArtifactConflictError(
            f"the stored {split} items of {record.key} no longer match their digest",
            key=key,
            recorded=info["digest"],
        )
    return [json.loads(line) for line in payload.splitlines()]


# --------------------------------------------------------------------------- #
# Files: a YAML manifest naming one JSON Lines file per split
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Items from a JSON Lines file: one object per line, blank lines skipped."""
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as handle:  # tolerate a byte-order mark
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise GoldenSetError(f"{path.name} line {number} is not JSON: {exc}") from None
            if not isinstance(value, dict):
                raise GoldenSetError(f"{path.name} line {number} is not a JSON object")
            items.append(value)
    return items


def load_manifest(path: Path) -> dict[str, Any]:
    """A golden set's content from its manifest.

    The manifest holds the item schema, provenance, licence and languages, and
    under ``splits`` a JSON Lines file for each split, relative to the
    manifest. A split file may not lie outside the manifest's directory.
    """
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise GoldenSetError(f"{path.name} must hold one object (a mapping)")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not all(isinstance(f, str) for f in splits.values()):
        raise GoldenSetError(f"{path.name} needs 'splits': a JSON Lines file for each split")
    base = path.parent.resolve()
    files: dict[str, list[dict[str, Any]]] = {}
    for split, file in splits.items():
        target = (base / file).resolve()
        if not target.is_relative_to(base):
            raise GoldenSetError(f"split file {file!r} lies outside {base}")
        if not target.is_file():
            raise GoldenSetError(f"split file {file!r} does not exist", path=str(target))
        files[str(split)] = read_jsonl(target)
    manifest["splits"] = files
    return manifest
