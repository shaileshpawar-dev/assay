"""The hub API: search sources, import safely, and record licence exceptions.

Reads (search, sources, imports) need a viewer; starting an import needs an
engineer; a licence exception is a governance decision and needs an approver
(see ``APPROVER_PATHS`` in :mod:`assay.api.security`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from assay.api.security import request_actor
from assay.core.config import get_settings
from assay.core.exceptions import AssayError
from assay.hub import importer
from assay.hub.evaluate import EvaluationRequest, check_request
from assay.hub.licences import LICENCE_CLASSES
from assay.hub.sources import enabled_sources, get_source

router = APIRouter(prefix="/api/v1/hub", tags=["hub"])

SourceName = Literal["huggingface", "kaggle", "openml"]
KindName = Literal["model", "dataset"]


class ImportRequest(BaseModel):
    source: SourceName
    kind: KindName
    ref: str = Field(min_length=1, max_length=200)
    include: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Glob patterns choosing which files to keep, e.g. ['*.onnx', '*.json'].",
    )


class LicenceExceptionRequest(BaseModel):
    source: SourceName
    kind: KindName
    ref: str = Field(min_length=1, max_length=200)
    reason: str = Field(min_length=10, max_length=1000)


@router.get("/sources", summary="Hub sources and whether each is ready")
def sources() -> dict[str, Any]:
    out = []
    for name in enabled_sources():
        src = get_source(name)
        out.append(
            {
                "name": name,
                "configured": src.configured(),
                "kinds": list(src.kinds),
                "token": bool(getattr(src, "has_token", src.configured())),
            }
        )
    hub = get_settings().hub
    return {
        "sources": out,
        "allowed_licence_classes": list(hub.allowed_licence_classes),
        "licence_classes": list(LICENCE_CLASSES),
        "max_import_mb": hub.max_import_mb,
    }


@router.get("/search", summary="Search every enabled source at once")
def search(
    q: Annotated[str, Query(max_length=100)] = "",
    kind: KindName = "model",
    source: SourceName | None = None,
    task: Annotated[str | None, Query(max_length=64, pattern=r"^[a-z0-9-]+$")] = None,
    limit: Annotated[int | None, Query(ge=1, le=100)] = None,
) -> dict[str, Any]:
    """One query fanned out to each source; a source that fails or lacks
    credentials is reported beside the results, never hiding the others."""
    size = limit or get_settings().hub.search_limit
    names = [source] if source else enabled_sources()
    # Only the sources that offer this kind are asked.
    names = [n for n in names if kind in get_source(n).kinds]

    def run(name: str) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None]:
        try:
            src = get_source(name)
            if not src.configured():
                return (
                    name,
                    [],
                    {"code": "source_not_configured", "message": "credentials needed"},
                )
            found = src.search(q, kind, size, task)
            return name, [e.to_dict() for e in found], None
        except AssayError as exc:
            return name, [], exc.to_dict()

    per_source: list[list[dict[str, Any]]] = []
    errors: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(names))) as pool:
        for name, found, error in pool.map(run, names):
            per_source.append(found)
            if error:
                errors[name] = error
    # Interleaved, each source in its own ranking order, so one source's
    # results never bury another's.
    results: list[dict[str, Any]] = []
    for rank in range(max((len(f) for f in per_source), default=0)):
        results.extend(found[rank] for found in per_source if rank < len(found))
    allowed = set(get_settings().hub.allowed_licence_classes)
    for entry in results:
        entry["licence_allowed"] = entry["licence_class"] in allowed
    return {"query": q, "kind": kind, "results": results, "errors": errors}


@router.get("/items/{source}/{kind}/{ref:path}", summary="One item at its current revision")
def describe(source: SourceName, kind: KindName, ref: str) -> dict[str, Any]:
    """What an import would keep, refuse and skip, without downloading."""
    item = get_source(source).describe(kind, ref)
    hub = get_settings().hub
    body: dict[str, Any] = {
        "entry": item.entry.to_dict(),
        "revision": item.revision,
        "licence_allowed": item.entry.licence_class in hub.allowed_licence_classes,
    }
    try:
        files, refused, skipped, notes = importer.select_files(item, kind, [])
        body["plan"] = {
            "files": [{"path": f.path, "size": f.size} for f in files],
            "refused": refused,
            "skipped": skipped,
            "notes": notes,
        }
    except AssayError as exc:
        body["plan"] = {"error": exc.to_dict()}
    return body


@router.post("/imports", status_code=202, summary="Import a model or dataset")
def start_import(body: ImportRequest, http: Request, response: Response) -> dict[str, Any]:
    plan = importer.plan_import(body.source, body.kind, body.ref, body.include)
    existing = importer.find_done(
        body.source, body.kind, body.ref, plan.item.revision, plan.include
    )
    if existing:
        response.status_code = 200
        return {"import": existing, "reused": True}

    from assay.jobs.runner import get_job_runner

    record = importer.create_import(plan, request_actor(http))
    job = get_job_runner().submit(
        "hub_import",
        {"import_id": record["id"]},
        resource_id=record["id"],
        requested_by=request_actor(http),
    )
    importer.set_job(record["id"], job["id"])
    response.headers["Location"] = f"/api/v1/hub/imports/{record['id']}"
    return {
        "import": {**record, "job_id": job["id"]},
        "planned": {
            "files": [{"path": f.path, "size": f.size} for f in plan.files],
            "declared_bytes": plan.declared_bytes,
            "notes": plan.notes,
        },
        "reused": False,
    }


@router.get("/imports", summary="Imports, newest first")
def list_imports(
    kind: KindName | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100
) -> dict[str, Any]:
    return {"imports": importer.list_imports(limit=limit, kind=kind)}


@router.get("/imports/{import_id}", summary="One import")
def get_import(import_id: str) -> dict[str, Any]:
    return importer.get_import(import_id)


@router.post(
    "/licence-exceptions",
    status_code=201,
    summary="Allow one item whose licence class the policy does not (approver)",
)
def licence_exception(body: LicenceExceptionRequest, http: Request) -> dict[str, Any]:
    return importer.record_licence_exception(
        body.source, body.kind, body.ref, body.reason, request_actor(http)
    )


@router.get("/zoo", summary="The Assay Zoo: ready-to-use models and what each holds now")
def zoo() -> dict[str, Any]:
    from assay.hub.zoo import zoo_status

    return zoo_status()


@router.post(
    "/imports/{import_id}/evaluate",
    status_code=202,
    summary="Evaluate an imported ONNX text model on labelled data, then gate it",
)
def evaluate_import(import_id: str, body: EvaluationRequest, http: Request) -> dict[str, Any]:
    from assay.jobs.runner import get_job_runner

    record = importer.get_import(import_id)
    check_request(record, body)
    job = get_job_runner().submit(
        "hub_evaluate",
        {"import_id": import_id, "request": body.model_dump(), "actor": request_actor(http)},
        resource_id=import_id,
        requested_by=request_actor(http),
    )
    return {"job_id": job["id"], "model_name": body.model_name}
