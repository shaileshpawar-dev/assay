"""Content-addressed artifact records: models, prompts, golden sets, policies.

Every releasable thing gets an immutable record and a digest that changes when,
and only when, its content changes (see :mod:`assay.core.digest`). From Phase 2
on, release decisions bind to these digests. Design: ``docs/artifacts.md``.

The repository inserts and reads; nothing updates or deletes a record, so a
kind, name and version can never come to mean other content.

Models are numbered differently from every other kind. The model registry
(local or MLflow) stays the authority over a model's versions and stages -- the
compatibility view -- and each of its versions is mirrored here, under the same
number, with the digest of its file and input signature.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from enum import Enum
from pathlib import Path
from sqlite3 import Connection, Row
from typing import Any, Literal

from pydantic import BaseModel, Field

from assay.core.audit import audit
from assay.core.db import Database, dumps, get_database, loads
from assay.core.digest import (
    CanonicalFormError,
    canonical_json,
    digest_bytes,
    digest_json,
    file_sha256,
    is_digest,
    model_digest,
    short,
)
from assay.core.exceptions import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from assay.core.logging import get_logger
from assay.core.signature import MODEL_NAME_PATTERN
from assay.core.storage import resolve_uri_to_local
from assay.core.utils import utcnow_iso
from assay.registry.base import ModelRegistry
from assay.schemas.model import ModelVersion

logger = get_logger(__name__)


class ArtifactKind(str, Enum):
    """What an artifact is. The value is also its digest domain."""

    MODEL = "model"
    PROMPT = "prompt"
    GOLDEN_SET = "golden_set"
    POLICY = "policy"
    ENDPOINT_CONFIG = "endpoint_config"
    JUDGE = "judge"


# Content stored in a row. Anything larger (model files, golden-set items)
# lives in the artifact store and is referred to by URI and digest.
MAX_CONTENT_BYTES = 1024 * 1024

# The order kinds are listed in, everywhere a view lists several.
KIND_ORDER = {kind: rank for rank, kind in enumerate(ArtifactKind)}


class Artifact(BaseModel):
    """One immutable version of an artifact."""

    model_config = {"frozen": True}

    id: str
    kind: ArtifactKind
    name: str
    version: int
    digest: str
    content: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
    storage_uri: str | None = None
    parents: list[str] = Field(default_factory=list)
    author: str | None = None
    created_at: str

    @property
    def key(self) -> str:
        return f"{self.kind.value}/{self.name}/{self.version}"

    def verify(self) -> bool:
        """Whether the stored content still produces the stored digest."""
        try:
            return digest_json(self.kind.value, self.content) == self.digest
        except CanonicalFormError:
            return False


class ArtifactEntry(BaseModel):
    """One line of a registry view: a recorded artifact version, or a model
    version the model registry knows that has no digest yet."""

    kind: ArtifactKind
    name: str
    version: int
    # None only for a model version registered before digests existed, or
    # whose digest could not be recorded: ``assay artifacts backfill`` adds it.
    digest: str | None
    status: Literal["recorded", "pending"]
    created_at: str | None = None
    author: str | None = None
    storage_uri: str | None = None
    parents: list[str] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)
    # How many versions the name has; set in the newest-of-each listing only.
    versions: int | None = None

    @classmethod
    def of(cls, record: Artifact, **extra: Any) -> ArtifactEntry:
        return cls(
            kind=record.kind,
            name=record.name,
            version=record.version,
            digest=record.digest,
            status="recorded",
            created_at=record.created_at,
            author=record.author,
            storage_uri=record.storage_uri,
            parents=record.parents,
            **extra,
        )


# --------------------------------------------------------------------------- #
# SQL. Dialect-neutral (tests/unit/test_dialect.py): every statement the
# repository runs is one of these constants.
# --------------------------------------------------------------------------- #
INSERT_SQL = (
    "INSERT INTO artifacts (id, kind, name, version, digest, content, metadata, "
    "storage_uri, parents, author, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
SELECT_VERSION_SQL = "SELECT * FROM artifacts WHERE kind = ? AND name = ? AND version = ?"
SELECT_LATEST_SQL = (
    "SELECT * FROM artifacts WHERE kind = ? AND name = ? ORDER BY version DESC LIMIT 1"
)
SELECT_VERSIONS_SQL = "SELECT * FROM artifacts WHERE kind = ? AND name = ? ORDER BY version"
SELECT_BY_DIGEST_SQL = "SELECT * FROM artifacts WHERE digest = ? ORDER BY kind, name, version"
SELECT_NEWEST_SQL = (
    "SELECT a.*, newest.versions AS versions FROM artifacts a "
    "JOIN (SELECT kind, name, MAX(version) AS version, COUNT(*) AS versions "
    "FROM artifacts GROUP BY kind, name) newest "
    "ON a.kind = newest.kind AND a.name = newest.name AND a.version = newest.version "
    "ORDER BY a.kind, a.name"
)
SELECT_NEWEST_OF_KIND_SQL = (
    "SELECT a.*, newest.versions AS versions FROM artifacts a "
    "JOIN (SELECT kind, name, MAX(version) AS version, COUNT(*) AS versions "
    "FROM artifacts WHERE kind = ? GROUP BY kind, name) newest "
    "ON a.kind = newest.kind AND a.name = newest.name AND a.version = newest.version "
    "ORDER BY a.name"
)

REPOSITORY_SQL: tuple[str, ...] = (
    INSERT_SQL,
    SELECT_VERSION_SQL,
    SELECT_LATEST_SQL,
    SELECT_VERSIONS_SQL,
    SELECT_BY_DIGEST_SQL,
    SELECT_NEWEST_SQL,
    SELECT_NEWEST_OF_KIND_SQL,
)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def artifact_kind(value: ArtifactKind | str) -> ArtifactKind:
    """``value`` as a kind, or an error that lists the kinds."""
    try:
        return ArtifactKind(value)
    except ValueError:
        known = ", ".join(kind.value for kind in ArtifactKind)
        raise ArtifactError(f"unknown artifact kind {value!r}; known kinds: {known}") from None


def validate_artifact_name(name: str) -> str:
    """``name`` if it is a legal artifact name. Models follow the same rule."""
    if not isinstance(name, str) or not MODEL_NAME_PATTERN.match(name):
        raise ArtifactError(
            "artifact names must be 3-64 characters of lower-case letters, digits, "
            "'_' or '-', starting with a letter",
            name=name if isinstance(name, str) else repr(name),
        )
    return name


def _parent_digests(parents: Iterable[str]) -> list[str]:
    """Parents as a sorted list without duplicates; each must be a digest."""
    if isinstance(parents, str):
        raise ArtifactError("parents must be a list of digests, not one string")
    result = set()
    for parent in parents:
        if not isinstance(parent, str) or not is_digest(parent):
            raise ArtifactError(f"parent {parent!r} is not a digest", parent=str(parent))
        result.add(parent)
    return sorted(result)


def _metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ArtifactError("metadata must be an object")
    return dict(metadata)


def _from_row(row: Row) -> Artifact:
    return Artifact(
        id=row["id"],
        kind=ArtifactKind(row["kind"]),
        name=row["name"],
        version=int(row["version"]),
        digest=row["digest"],
        content=json.loads(row["content"]),
        metadata=loads(row["metadata"], default={}),
        storage_uri=row["storage_uri"],
        parents=loads(row["parents"], default=[]),
        author=row["author"],
        created_at=row["created_at"],
    )


# --------------------------------------------------------------------------- #
# Repository
# --------------------------------------------------------------------------- #
class ArtifactRepository:
    """Insert-and-read access to the ``artifacts`` table."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_database()

    # -- writes ------------------------------------------------------------- #
    def register(
        self,
        kind: ArtifactKind | str,
        name: str,
        content: Mapping[str, Any],
        *,
        metadata: Mapping[str, Any] | None = None,
        storage_uri: str | None = None,
        parents: Iterable[str] = (),
        author: str | None = None,
    ) -> tuple[Artifact, bool]:
        """Record ``content`` as the next version of ``name``.

        Returns the record and whether it is new. Content whose digest equals
        the newest version's returns that version unchanged -- metadata,
        author and parents included, since they are not content.
        """
        kind = artifact_kind(kind)
        if kind is ArtifactKind.MODEL:
            raise ArtifactError(
                "model versions are numbered by the model registry; they are recorded "
                "when a model is trained or uploaded"
            )
        validate_artifact_name(name)
        if not isinstance(content, Mapping):
            raise ArtifactError("artifact content must be an object", kind=kind.value)
        try:
            payload = canonical_json(content)
        except CanonicalFormError as exc:
            raise ArtifactError(
                f"content has no canonical form: {exc}", kind=kind.value, name=name
            ) from exc
        if len(payload) > MAX_CONTENT_BYTES:
            raise ArtifactError(
                f"content is {len(payload)} bytes as canonical JSON; a record holds at most "
                f"{MAX_CONTENT_BYTES}",
                kind=kind.value,
                name=name,
            )
        digest = digest_bytes(kind.value, payload)
        parent_digests = _parent_digests(parents)
        extra = _metadata(metadata)

        with self.db.transaction() as conn:
            newest = conn.execute(SELECT_LATEST_SQL, (kind.value, name)).fetchone()
            if newest is not None and newest["digest"] == digest:
                return _from_row(newest), False
            version = 1 if newest is None else int(newest["version"]) + 1
            record = self._insert(
                conn,
                kind=kind,
                name=name,
                version=version,
                digest=digest,
                payload=payload,
                metadata=extra,
                storage_uri=storage_uri,
                parents=parent_digests,
                author=author,
            )
        self._recorded(record, "artifact.register")
        self._recheck_dependents(record)
        return record, True

    def _recheck_dependents(self, record: Artifact) -> None:
        """Hallmarks decided on this name are re-checked at once, in this process
        (docs/hallmarks.md, Staleness). The registration stands either way: if
        the check fails, the sweep repeats it."""
        # The release layer sits above this one.
        from assay.release.staleness import after_registration

        try:
            after_registration(record, self.db)
        except Exception as exc:
            logger.error(
                "artifacts.dependents_check_failed",
                extra={"artifact": record.key, "error": str(exc)},
            )

    def record_model(
        self,
        name: str,
        version: int,
        *,
        artifact_sha256: str,
        signature: Mapping[str, Any] | None,
        storage_uri: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        author: str | None = None,
    ) -> tuple[Artifact, bool]:
        """Mirror a model-registry version, under its own number, with its digest.

        Recording the same content again returns the existing record. Different
        content for a recorded version is refused: the version's file or
        signature changed after it was recorded, which is exactly what a digest
        exists to catch.
        """
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise ArtifactError("model versions are positive integers", version=str(version))
        body = {"artifact_sha256": artifact_sha256, "signature": signature}
        try:
            digest = model_digest(artifact_sha256, signature)
            payload = canonical_json(body)
        except CanonicalFormError as exc:
            raise ArtifactError(
                f"the model signature has no canonical form: {exc}", name=name
            ) from exc
        except ValueError as exc:
            raise ArtifactError(str(exc), name=name) from exc
        extra = _metadata(metadata)

        with self.db.transaction() as conn:
            existing = conn.execute(
                SELECT_VERSION_SQL, (ArtifactKind.MODEL.value, name, version)
            ).fetchone()
            if existing is not None:
                if existing["digest"] == digest:
                    return _from_row(existing), False
                raise ArtifactConflictError(
                    f"model {name} version {version} was recorded with digest "
                    f"{short(existing['digest'])}; its content now gives {short(digest)}, "
                    "so its file or signature changed after it was recorded",
                    name=name,
                    version=version,
                    recorded=existing["digest"],
                    current=digest,
                )
            record = self._insert(
                conn,
                kind=ArtifactKind.MODEL,
                name=name,
                version=version,
                digest=digest,
                payload=payload,
                metadata=extra,
                storage_uri=storage_uri,
                parents=[],
                author=author,
            )
        self._recorded(record, "artifact.record")
        return record, True

    @staticmethod
    def _insert(
        conn: Connection,
        *,
        kind: ArtifactKind,
        name: str,
        version: int,
        digest: str,
        payload: bytes,
        metadata: dict[str, Any],
        storage_uri: str | None,
        parents: list[str],
        author: str | None,
    ) -> Artifact:
        record = Artifact(
            id=uuid.uuid4().hex,
            kind=kind,
            name=name,
            version=version,
            digest=digest,
            content=json.loads(payload),
            metadata=metadata,
            storage_uri=storage_uri,
            parents=parents,
            author=author,
            created_at=utcnow_iso(),
        )
        conn.execute(
            INSERT_SQL,
            (
                record.id,
                kind.value,
                name,
                version,
                digest,
                payload.decode("utf-8"),
                dumps(metadata),
                storage_uri,
                dumps(parents),
                author,
                record.created_at,
            ),
        )
        return record

    @staticmethod
    def _recorded(record: Artifact, action: str) -> None:
        logger.info(
            "artifacts.recorded",
            extra={"artifact": record.key, "digest": short(record.digest)},
        )
        # After the transaction: the audit log may share this database file.
        audit(
            action,
            record.kind.value,
            f"{record.name}:{record.version}",
            digest=record.digest,
        )

    # -- reads -------------------------------------------------------------- #
    def find(self, kind: ArtifactKind | str, name: str, version: int) -> Artifact | None:
        row = self.db.query_one(SELECT_VERSION_SQL, (artifact_kind(kind).value, name, version))
        return _from_row(row) if row is not None else None

    def get(self, kind: ArtifactKind | str, name: str, version: int) -> Artifact:
        selected = artifact_kind(kind)
        record = self.find(selected, name, version)
        if record is None:
            raise ArtifactNotFoundError(
                f"no {selected.value} artifact {name!r} version {version}",
                kind=selected.value,
                name=name,
                version=version,
            )
        return record

    def latest(self, kind: ArtifactKind | str, name: str) -> Artifact | None:
        row = self.db.query_one(SELECT_LATEST_SQL, (artifact_kind(kind).value, name))
        return _from_row(row) if row is not None else None

    def versions(self, kind: ArtifactKind | str, name: str) -> list[Artifact]:
        rows = self.db.query(SELECT_VERSIONS_SQL, (artifact_kind(kind).value, name))
        return [_from_row(row) for row in rows]

    def with_digest(self, digest: str) -> list[Artifact]:
        """Every record whose content has this digest."""
        return [_from_row(row) for row in self.db.query(SELECT_BY_DIGEST_SQL, (digest,))]

    def newest(self, kind: ArtifactKind | str | None = None) -> list[tuple[Artifact, int]]:
        """The newest version of every name, with how many versions it has."""
        if kind is None:
            rows = self.db.query(SELECT_NEWEST_SQL)
        else:
            rows = self.db.query(SELECT_NEWEST_OF_KIND_SQL, (artifact_kind(kind).value,))
        return [(_from_row(row), int(row["versions"])) for row in rows]


# --------------------------------------------------------------------------- #
# Model versions
# --------------------------------------------------------------------------- #
def model_metadata(model_version: ModelVersion) -> dict[str, Any]:
    """What a model record describes besides its content."""
    return {
        "algorithm": model_version.algorithm,
        "run_id": model_version.run_id,
        "dataset_version": model_version.dataset_version,
        "dataset_hash": model_version.dataset_hash,
        "git_commit": model_version.git_commit,
    }


def record_model_version(
    model_version: ModelVersion,
    artifact_path: Path | str,
    repository: ArtifactRepository | None = None,
) -> Artifact | None:
    """Digest a newly registered model version from its local file.

    Called right after registration, while the file is at hand. A failure is
    logged and leaves the version pending in the registry view, where
    ``assay artifacts backfill`` can add it; it never fails the registration
    that has already happened. Until Phase 2 a digest gates nothing.
    """
    try:
        record, _ = (repository or ArtifactRepository()).record_model(
            model_version.name,
            model_version.version,
            artifact_sha256=file_sha256(artifact_path),
            signature=model_version.signature,
            storage_uri=model_version.artifact_uri,
            metadata=model_metadata(model_version),
            author=model_version.created_by,
        )
    except Exception as exc:
        logger.error(
            "artifacts.model_digest_failed",
            extra={
                "model": model_version.name,
                "version": model_version.version,
                "error": str(exc),
                "fix": "run `assay artifacts backfill` once the cause is fixed",
            },
        )
        return None
    return record


# --------------------------------------------------------------------------- #
# The unified view
# --------------------------------------------------------------------------- #
def model_entry(
    model_version: ModelVersion, record: Artifact | None, **extra: Any
) -> ArtifactEntry:
    """A model version as a registry-view entry: pending when it has no record."""
    detail = {"stage": model_version.stage.value, "algorithm": model_version.algorithm}
    if record is not None:
        return ArtifactEntry.of(record, detail=detail, **extra)
    return ArtifactEntry(
        kind=ArtifactKind.MODEL,
        name=model_version.name,
        version=model_version.version,
        digest=None,
        status="pending",
        created_at=model_version.created_at,
        author=model_version.created_by,
        storage_uri=model_version.artifact_uri,
        detail=detail,
        **extra,
    )


def registry_view(
    repository: ArtifactRepository,
    models: ModelRegistry,
    kind: ArtifactKind | str | None = None,
) -> list[ArtifactEntry]:
    """The newest version of every artifact, every kind side by side.

    Models come from the model registry, which numbers them, so a version
    registered before digests existed is listed too -- with no digest, as
    pending -- instead of being hidden behind an older recorded version.
    """
    selected = artifact_kind(kind) if kind is not None else None
    entries: list[ArtifactEntry] = []

    if selected in (None, ArtifactKind.MODEL):
        for item in models.list_models():
            latest = item.get("latest_version")
            if latest is None:
                continue
            model_version = models.get(item["name"], int(latest))
            record = repository.find(
                ArtifactKind.MODEL, model_version.name, model_version.version
            )
            entries.append(
                model_entry(model_version, record, versions=int(item.get("versions") or 0))
            )

    if selected is not ArtifactKind.MODEL:
        newest = repository.newest(selected)
        for record, count in newest:
            if record.kind is ArtifactKind.MODEL:
                continue  # listed from the model registry above
            entries.append(ArtifactEntry.of(record, versions=count))

    entries.sort(key=lambda entry: (KIND_ORDER[entry.kind], entry.name))
    return entries


def version_entries(
    repository: ArtifactRepository,
    models: ModelRegistry,
    kind: ArtifactKind | str,
    name: str,
) -> list[ArtifactEntry]:
    """Every version of one artifact, oldest first."""
    selected = artifact_kind(kind)
    if selected is ArtifactKind.MODEL:
        records = {r.version: r for r in repository.versions(selected, name)}
        model_versions = sorted(models.list_versions(name), key=lambda mv: mv.version)
        return [model_entry(mv, records.get(mv.version)) for mv in model_versions]
    return [ArtifactEntry.of(record) for record in repository.versions(selected, name)]


# --------------------------------------------------------------------------- #
# Backfill: digests for model versions registered before Phase 1
# --------------------------------------------------------------------------- #
class BackfillReport(BaseModel):
    """What a backfill did, one ``name:version`` key per model version."""

    recorded: list[str] = Field(default_factory=list)
    verified: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    unreadable: list[dict[str, Any]] = Field(default_factory=list)
    dry_run: bool = False


def _model_file_sha256(model_version: ModelVersion, scratch_dir: Path | None) -> str:
    """SHA-256 of a version's model file: read in place when local, else
    downloaded to a scratch directory that is removed afterwards.

    The file is only hashed, never deserialised.
    """
    with tempfile.TemporaryDirectory(prefix="assay-backfill-", dir=scratch_dir) as scratch:
        path = resolve_uri_to_local(model_version.artifact_uri, Path(scratch) / "model.joblib")
        if not path.is_file():
            raise FileNotFoundError(f"no model file at {path}")
        return file_sha256(path)


def backfill_models(
    repository: ArtifactRepository,
    models: ModelRegistry,
    *,
    verify: bool = False,
    dry_run: bool = False,
    scratch_dir: Path | None = None,
) -> BackfillReport:
    """Record a digest for every model version that has none.

    A version whose file cannot be read is reported, never guessed at. With
    ``verify``, versions that already have a digest are hashed again and any
    whose content no longer matches is reported as a conflict -- records are
    immutable, so a conflict is never overwritten. ``dry_run`` reads and hashes
    but records nothing.
    """
    report = BackfillReport(dry_run=dry_run)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
    for item in models.list_models():
        for model_version in sorted(
            models.list_versions(item["name"]), key=lambda v: v.version
        ):
            key = f"{model_version.name}:{model_version.version}"
            existing = repository.find(
                ArtifactKind.MODEL, model_version.name, model_version.version
            )
            if existing is not None and not verify:
                report.skipped.append(key)
                continue
            try:
                sha256 = _model_file_sha256(model_version, scratch_dir)
                digest = model_digest(sha256, model_version.signature)
            except Exception as exc:
                report.unreadable.append(
                    {
                        "model": key,
                        "artifact_uri": model_version.artifact_uri,
                        "reason": str(exc),
                    }
                )
                continue
            if existing is not None:
                if existing.digest == digest:
                    report.verified.append(key)
                else:
                    report.conflicts.append(
                        {"model": key, "recorded": existing.digest, "current": digest}
                    )
                continue
            if not dry_run:
                repository.record_model(
                    model_version.name,
                    model_version.version,
                    artifact_sha256=sha256,
                    signature=model_version.signature,
                    storage_uri=model_version.artifact_uri,
                    metadata={**model_metadata(model_version), "backfilled": True},
                    author=model_version.created_by,
                )
            report.recorded.append(key)
    logger.info(
        "artifacts.backfill",
        extra={
            "recorded": len(report.recorded),
            "verified": len(report.verified),
            "skipped": len(report.skipped),
            "conflicts": len(report.conflicts),
            "unreadable": len(report.unreadable),
            "dry_run": dry_run,
        },
    )
    return report
