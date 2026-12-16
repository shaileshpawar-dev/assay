"""Planning and running an import.

``plan_import`` does every check that needs no download: the item exists at an
exact revision, its licence class is allowed (or an approver recorded an
exception), it offers weights that cannot run code, and its declared size and
file count fit the caps. Only then is a record written and a job queued.

``run_import`` (the ``hub_import`` job) downloads each planned file, hashing as
it streams, unpacks archives safely, and registers tabular files as dataset
versions so they can be trained on. A failure removes what was written.
"""

from __future__ import annotations

import fnmatch
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assay.core.audit import audit
from assay.core.config import get_settings
from assay.core.db import dumps, get_database, row_to_dict
from assay.core.digest import digest_json, file_sha256
from assay.core.exceptions import AssayError
from assay.core.logging import get_logger
from assay.core.utils import new_id, utcnow_iso
from assay.hub.paths import hub_dir
from assay.hub.safety import UnsafeImportError, extract_zip, file_verdict, suffix_of
from assay.hub.sources import get_source
from assay.hub.sources.base import (
    DownloadTooLargeError,
    Kind,
    RemoteFile,
    SourceItem,
    SourceNotConfiguredError,
    download,
)

logger = get_logger(__name__)

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"
WEIGHT_SUFFIXES = frozenset({".safetensors", ".onnx", ".gguf"})
TABULAR_SUFFIXES = frozenset({".csv", ".tsv", ".parquet", ".jsonl"})
MAX_DATASETS_PER_IMPORT = 10
_JSON_FIELDS = ("include_patterns", "files", "refused", "dataset_versions", "extra")
_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


class LicenceNotAllowedError(AssayError):
    code = "licence_not_allowed"
    http_status = 403


class NoSafeWeightsError(AssayError):
    code = "no_safe_weights"
    http_status = 422


class ImportNotFoundError(AssayError):
    code = "hub_import_not_found"
    http_status = 404


@dataclass
class ImportPlan:
    item: SourceItem
    files: list[RemoteFile]
    refused: list[str]
    skipped: int
    include: list[str]
    licence_exception_id: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def declared_bytes(self) -> int:
        return sum(f.size or 0 for f in self.files)


# --------------------------------------------------------------------------- #
# Licence exceptions
# --------------------------------------------------------------------------- #
def record_licence_exception(
    source: str, kind: Kind, ref: str, reason: str, approved_by: str | None
) -> dict[str, Any]:
    """An approver's permission to import one item despite its licence class."""
    item = get_source(source).describe(kind, ref)
    row = {
        "id": new_id("lex"),
        "source": source,
        "kind": kind,
        "ref": ref,
        "licence": item.entry.licence,
        "licence_class": item.entry.licence_class,
        "reason": reason,
        "approved_by": approved_by,
        "created_at": utcnow_iso(),
    }
    get_database().execute(
        "INSERT INTO hub_licence_exceptions (id, source, kind, ref, licence, licence_class, "
        "reason, approved_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        tuple(row.values()),
    )
    audit(
        "hub.licence_exception",
        "hub_item",
        f"{source}:{kind}:{ref}",
        licence=item.entry.licence,
        licence_class=item.entry.licence_class,
        reason=reason,
    )
    return row


def _licence_exception(source: str, kind: str, ref: str, licence_class: str) -> str | None:
    row = get_database().query_one(
        "SELECT id FROM hub_licence_exceptions WHERE source = ? AND kind = ? AND ref = ? "
        "AND licence_class = ? ORDER BY created_at DESC LIMIT 1",
        (source, kind, ref, licence_class),
    )
    return str(row["id"]) if row else None


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #
def _matches(path: str, patterns: list[str]) -> bool:
    lowered = path.lower()
    return any(fnmatch.fnmatch(lowered, p.lower()) for p in patterns)


def _choose_gguf(files: list[RemoteFile]) -> list[RemoteFile]:
    """GGUF repositories hold one model at many sizes: keep one, Q4_K_M if offered."""
    ggufs = [f for f in files if suffix_of(f.path) == ".gguf"]
    if len(ggufs) <= 1:
        return files
    preferred = [f for f in ggufs if "q4_k_m" in f.path.lower()]
    keep = min(preferred or ggufs, key=lambda f: f.size or 0)
    return [f for f in files if suffix_of(f.path) != ".gguf" or f is keep]


def select_files(
    item: SourceItem, kind: Kind, include: list[str]
) -> tuple[list[RemoteFile], list[str], int, list[str]]:
    accepted: list[RemoteFile] = []
    refused: list[str] = []
    skipped = 0
    notes: list[str] = []
    for remote in item.files:
        if remote.archive:
            accepted.append(remote)  # unpacked member by member under the same rules
            continue
        verdict = file_verdict(remote.path)
        if verdict == "refuse":
            refused.append(remote.path)
        elif verdict == "skip" or (include and not _matches(remote.path, include)):
            skipped += 1
        else:
            accepted.append(remote)
    if kind == "model":
        if not include:
            before = len(accepted)
            accepted = _choose_gguf(accepted)
            if len(accepted) < before:
                notes.append("several GGUF sizes offered: kept one (Q4_K_M where available)")
        if not any(suffix_of(f.path) in WEIGHT_SUFFIXES for f in accepted):
            if refused:
                raise NoSafeWeightsError(
                    "this model offers its weights only in formats that can run code when "
                    "loaded (pickle, PyTorch .bin/.pt, Keras); Assay imports safetensors, "
                    "ONNX or GGUF only",
                    refused=refused[:20],
                )
            raise NoSafeWeightsError("no model weights were found in this repository")
    return accepted, refused, skipped, notes


def plan_import(
    source: str, kind: Kind, ref: str, include: list[str] | None = None
) -> ImportPlan:
    settings = get_settings().hub
    src = get_source(source)
    item = src.describe(kind, ref)
    include = [p for p in (include or []) if p.strip()][:20]

    licence_class = item.entry.licence_class
    exception_id = None
    if licence_class not in settings.allowed_licence_classes:
        exception_id = _licence_exception(source, kind, ref, licence_class)
        if exception_id is None:
            raise LicenceNotAllowedError(
                f"licence {item.entry.licence or '(none stated)'} is classed {licence_class}, "
                "which the hub policy does not allow; an approver can record an exception",
                licence=item.entry.licence,
                licence_class=licence_class,
                allowed=list(settings.allowed_licence_classes),
                exception_endpoint="POST /api/v1/hub/licence-exceptions",
            )

    if item.entry.gated and not getattr(src, "has_token", True):
        raise SourceNotConfiguredError(
            "this model is gated: accept its terms on Hugging Face, then set HF_TOKEN to a "
            "token from that account",
            ref=ref,
        )

    files, refused, skipped, notes = select_files(item, kind, include)
    if not files:
        raise UnsafeImportError("nothing in this item can be imported", refused=refused[:20])
    if len(files) > settings.max_files:
        raise UnsafeImportError(
            f"{len(files)} files selected; the limit is {settings.max_files}. Narrow it with "
            "include patterns",
            files=len(files),
        )
    cap = settings.max_import_mb * 1024 * 1024
    plan = ImportPlan(
        item=item,
        files=files,
        refused=refused,
        skipped=skipped,
        include=include,
        licence_exception_id=exception_id,
        notes=notes,
    )
    if plan.declared_bytes > cap:
        raise DownloadTooLargeError(
            f"selected files total {plan.declared_bytes} bytes; the limit is "
            f"{settings.max_import_mb} MB. Narrow it with include patterns",
            bytes=plan.declared_bytes,
            limit_mb=settings.max_import_mb,
        )
    return plan


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def get_import(import_id: str) -> dict[str, Any]:
    row = get_database().query_one("SELECT * FROM hub_imports WHERE id = ?", (import_id,))
    if row is None:
        raise ImportNotFoundError("no such import", import_id=import_id)
    return row_to_dict(row, _JSON_FIELDS) or {}


def list_imports(limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
    sql, params = "SELECT * FROM hub_imports", []
    if kind:
        sql, params = sql + " WHERE kind = ?", [kind]
    rows = get_database().query(sql + " ORDER BY created_at DESC LIMIT ?", (*params, limit))
    return [row_to_dict(r, _JSON_FIELDS) or {} for r in rows]


def find_done(
    source: str, kind: str, ref: str, revision: str, include: list[str]
) -> dict | None:
    rows = get_database().query(
        "SELECT * FROM hub_imports WHERE source = ? AND kind = ? AND ref = ? AND revision = ? "
        "AND status = ? ORDER BY created_at DESC",
        (source, kind, ref, revision, DONE),
    )
    for row in rows:
        record = row_to_dict(row, _JSON_FIELDS) or {}
        if record.get("include_patterns") == include and Path(record["storage_path"]).exists():
            return record
    return None


def create_import(plan: ImportPlan, requested_by: str | None) -> dict[str, Any]:
    entry = plan.item.entry
    import_id = new_id("imp")
    folder = "/".join(
        _SAFE_SEGMENT.sub("_", part)[:96]
        for part in (
            entry.source,
            entry.kind,
            entry.ref.replace("/", "__"),
            plan.item.revision,
        )
    )
    storage = hub_dir() / folder / import_id
    get_database().execute(
        "INSERT INTO hub_imports (id, source, kind, ref, revision, title, url, licence, "
        "licence_class, licence_exception_id, status, include_patterns, refused, skipped, "
        "extra, storage_path, requested_by, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            import_id,
            entry.source,
            entry.kind,
            entry.ref,
            plan.item.revision,
            entry.title,
            entry.url,
            entry.licence,
            entry.licence_class,
            plan.licence_exception_id,
            QUEUED,
            dumps(plan.include),
            dumps(plan.refused),
            plan.skipped,
            dumps({**plan.item.extra, "notes": plan.notes, "task": entry.task}),
            str(storage),
            requested_by,
            utcnow_iso(),
        ),
    )
    audit(
        "hub.import_requested",
        "hub_import",
        import_id,
        source=entry.source,
        ref=entry.ref,
        revision=plan.item.revision,
        licence_class=entry.licence_class,
    )
    return get_import(import_id)


def set_job(import_id: str, job_id: str) -> None:
    get_database().execute(
        "UPDATE hub_imports SET job_id = ? WHERE id = ?", (job_id, import_id)
    )


def fail_import(import_id: str, reason: str) -> None:
    get_database().execute(
        "UPDATE hub_imports SET status = ?, error = ?, finished_at = ? WHERE id = ? "
        "AND status IN (?, ?)",
        (FAILED, reason[:2000], utcnow_iso(), import_id, QUEUED, RUNNING),
    )


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #
def _register_tables(
    record: dict[str, Any], kept: list[dict[str, Any]], root: Path
) -> list[str]:
    import pandas as pd

    from assay.data.versioning import get_dataset_registry

    limit = get_settings().hub.max_dataset_mb * 1024 * 1024
    registry = get_dataset_registry()
    versions: list[str] = []
    slug = _SAFE_SEGMENT.sub("-", record["ref"].split("/")[-1]).strip("-")[:48] or "dataset"
    for item in kept:
        suffix = suffix_of(item["path"])
        if suffix not in TABULAR_SUFFIXES or item["size"] > limit:
            continue
        if len(versions) >= MAX_DATASETS_PER_IMPORT:
            break
        path = root / item["path"]
        try:
            if suffix == ".parquet":
                frame = pd.read_parquet(path)
            elif suffix == ".jsonl":
                # One flat record per line, as Hugging Face datasets ship them;
                # nested values stay as text rather than becoming columns.
                frame = pd.read_json(path, lines=True, dtype=False)
            else:
                frame = pd.read_csv(
                    path, sep="\t" if suffix == ".tsv" else ",", low_memory=False
                )
        except Exception as exc:  # a malformed file stays imported, just not registered
            logger.warning(
                "hub.table_unreadable", extra={"path": item["path"], "error": str(exc)}
            )
            continue
        if frame.empty or not len(frame.columns):
            continue
        stem = _SAFE_SEGMENT.sub("-", Path(item["path"]).stem).strip("-")[:48]
        name = f"{record['source']}-{slug}" + (f"-{stem}" if stem and stem != slug else "")
        version = registry.register_frame(
            frame,
            dataset_name=name,
            filename=f"{stem or slug}.csv",
            description=(
                f"Imported from {record['url']} at revision {record['revision']}; "
                f"licence {record['licence'] or 'not stated'} ({record['licence_class']})"
            ),
            use_dvc=False,
        )
        versions.append(version.version)
    return versions


def run_import(import_id: str, checkpoint: Any = None) -> dict[str, Any]:
    record = get_import(import_id)
    settings = get_settings().hub
    db = get_database()
    db.execute("UPDATE hub_imports SET status = ? WHERE id = ?", (RUNNING, import_id))
    src = get_source(record["source"])
    # The plan is rebuilt from the recorded revision's listing, never trusted
    # from the request: the same rules decide what lands on disk.
    plan = plan_import(
        record["source"], record["kind"], record["ref"], record["include_patterns"]
    )
    if plan.item.revision != record["revision"]:
        raise UnsafeImportError(
            "the item changed revision between request and download; import it again",
            requested=record["revision"],
            found=plan.item.revision,
        )
    root = Path(record["storage_path"])
    root.mkdir(parents=True, exist_ok=True)
    cap = settings.max_import_mb * 1024 * 1024
    kept: list[dict[str, Any]] = []
    refused = list(record["refused"])
    skipped = int(record["skipped"])
    try:
        for remote in plan.files:
            remaining = cap - sum(k["size"] for k in kept)
            if remote.archive:
                staging = root.parent / f"{import_id}.zip"
                try:
                    download(
                        src.client,
                        remote.url,
                        staging,
                        max_bytes=remaining,
                        headers=src.auth_headers(remote.url),
                        checkpoint=checkpoint,
                    )
                    unpacked = extract_zip(
                        staging, root, max_bytes=remaining, max_files=settings.max_files
                    )
                finally:
                    staging.unlink(missing_ok=True)
                refused += unpacked.refused
                skipped += len(unpacked.skipped)
                for member in unpacked.accepted:
                    kept.append(
                        {
                            "path": member.path,
                            "size": member.size,
                            "sha256": file_sha256(root / member.path),
                        }
                    )
            else:
                target = root / Path(*remote.path.replace("\\", "/").split("/"))
                if not target.resolve().is_relative_to(root.resolve()):
                    raise UnsafeImportError(
                        "path escapes the import directory", path=remote.path
                    )
                size, sha = download(
                    src.client,
                    remote.url,
                    target,
                    max_bytes=remaining,
                    headers=src.auth_headers(remote.url),
                    checkpoint=checkpoint,
                )
                kept.append({"path": remote.path, "size": size, "sha256": sha})
        if not kept:
            raise UnsafeImportError("nothing safe was found to keep", refused=refused[:20])
        kept.sort(key=lambda k: k["path"])
        digest = digest_json(
            "hub_import",
            {
                "source": record["source"],
                "kind": record["kind"],
                "ref": record["ref"],
                "revision": record["revision"],
                "files": kept,
            },
        )
        versions = _register_tables(record, kept, root) if record["kind"] == "dataset" else []
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    total = sum(k["size"] for k in kept)
    db.execute(
        "UPDATE hub_imports SET status = ?, files = ?, refused = ?, skipped = ?, total_bytes = ?, "
        "digest = ?, dataset_versions = ?, finished_at = ? WHERE id = ?",
        (
            DONE,
            dumps(kept),
            dumps(refused),
            skipped,
            total,
            digest,
            dumps(versions),
            utcnow_iso(),
            import_id,
        ),
    )
    audit(
        "hub.import_done",
        "hub_import",
        import_id,
        digest=digest,
        files=len(kept),
        bytes=total,
        dataset_versions=versions,
    )
    return {
        "import_id": import_id,
        "digest": digest,
        "files": len(kept),
        "bytes": total,
        "dataset_versions": versions,
    }
