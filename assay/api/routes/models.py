"""Model registry, approval and serving endpoints.

A model is a name with a lineage of versions. Everything here is scoped to one
model: its versions, its input contract (signature), its gate decisions, its
approvals, and its prediction endpoint.

Promotion into Staging or Production goes through exactly two doors: the
decision service at the end of a training run, and ``/approve``, which asks it
for the hallmark and records who signed off. Stages are the compatibility view
of hallmarks (docs/hallmarks.md): the raw stage endpoint can archive or demote,
but moving a version up directly is refused with ``alias_direct_move`` --
otherwise a version the gate rejected could be walked into the registry's
Production stage one legal hop at a time.
"""

from __future__ import annotations

import shutil
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.datastructures import UploadFile

from assay.api.security import request_actor
from assay.api.serving import get_prediction_service
from assay.core.audit import audit
from assay.core.config import get_settings
from assay.core.exceptions import (
    AliasDirectMoveError,
    AssayError,
    HallmarkRefusedError,
    PredictionError,
)
from assay.core.logging import get_logger, new_request_id
from assay.policy.active import active_policy
from assay.registry.artifacts import record_model_version
from assay.registry.context import endpoint_for, is_reference_model, signature_of
from assay.registry.factory import get_registry
from assay.release.decisions import Facts, HallmarkRequest, get_decision_service
from assay.release.hallmarks import Hallmark, HallmarkStatus, Stage, get_hallmark_store
from assay.schemas.common import ApprovalDecision, ModelStage, ModelStatus
from assay.schemas.model import ModelVersion, StageTransition
from assay.schemas.prediction import (
    BatchPredictionResponse,
    ModelBatchPredictionRequest,
    ModelPredictionRequest,
    PredictionResponse,
)
from assay.training.approval import evaluate_approval, promote_if_eligible
from assay.training.decisions import get_gate_decisions
from assay.training.holdout import compare_on_shared_holdout
from assay.training.model_factory import available_algorithms

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/models", tags=["models"])


class GateRefusedError(AssayError):
    """The approval gate does not allow this promotion."""

    code = "gate_refused"
    http_status = 409


class ApproveRequest(BaseModel):
    model_config = {"extra": "forbid"}

    target_stage: Literal["Staging", "Production"] = "Staging"
    comment: str = Field(default="", max_length=500)


class RejectRequest(BaseModel):
    model_config = {"extra": "forbid"}

    comment: str = Field(..., min_length=3, max_length=500)


# --------------------------------------------------------------------------- #
# Registry reads
# --------------------------------------------------------------------------- #
@router.get("", summary="List registered models")
def list_models() -> dict[str, Any]:
    registry = get_registry()
    models = []
    for item in registry.list_models():
        name = item["name"]
        try:
            serving = registry.get_serving(name)
            # A name keeps one target for life, so any version's signature describes
            # the model -- including one that is not serving yet.
            described = serving or registry.get_latest(name)
            signature = signature_of(described) if described else None
            models.append(
                {
                    **item,
                    "endpoint": endpoint_for(name),
                    "serving_version": serving.version if serving else None,
                    "serving_stage": serving.stage.value if serving else None,
                    "target": signature.target if signature else None,
                    "positive_label": signature.positive_label if signature else None,
                    "n_features": len(signature.features) if signature else None,
                }
            )
        except Exception as exc:
            logger.warning(
                "models.list_entry_failed", extra={"model": name, "error": str(exc)}
            )
            models.append(
                {
                    **item,
                    "endpoint": endpoint_for(name),
                    "serving_version": None,
                    "serving_stage": None,
                    "target": None,
                    "positive_label": None,
                    "n_features": None,
                }
            )
    return {"backend": registry.backend, "models": models}


@router.get("/algorithms", summary="Algorithms available in this environment")
def algorithms() -> dict[str, Any]:
    """Which estimators can actually be instantiated here.

    Optional backends (xgboost, lightgbm) report ``false`` when their extra is
    not installed, rather than failing only at training time.
    """
    return {"algorithms": available_algorithms()}


@router.get("/decisions", summary="Gate decisions across every model")
def all_decisions(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    """Newest first. Registered before the per-model routes, and a single
    segment, so it cannot be mistaken for a model name's sub-resource."""
    rows = get_gate_decisions().list(limit=limit)
    return {"count": len(rows), "decisions": rows}


@router.get("/pending", summary="Versions waiting for a human decision")
def pending_approvals() -> dict[str, Any]:
    """Versions that passed every automated check in an environment that
    requires sign-off, across every model."""
    from assay.core.db import get_database

    rows = get_database().query(
        "SELECT name, version, stage, algorithm, metrics, created_at FROM model_versions "
        "WHERE status = 'pending' AND stage IN ('Development', 'Validation') "
        "ORDER BY created_at DESC LIMIT 100"
    )
    from assay.core.db import loads

    items = [{**dict(r), "metrics": loads(r["metrics"], {})} for r in rows]
    return {"count": len(items), "versions": items}


@router.get("/{name}/versions", response_model=list[ModelVersion], summary="List versions")
def list_versions(
    name: str, stage: ModelStage | None = Query(default=None)
) -> list[ModelVersion]:
    return get_registry().list_versions(name, stage)


@router.get("/{name}/versions/{version}", response_model=ModelVersion, summary="Get a version")
def get_version(name: str, version: int) -> ModelVersion:
    return get_registry().get(name, version)


@router.get(
    "/{name}/versions/{version}/package",
    summary="Download a version as a zip that verifies offline against its hallmark",
    response_class=Response,
)
def download_package(name: str, version: int) -> Response:
    from assay.core.audit import audit
    from assay.release.package import build_model_package

    file_name, content = build_model_package(name, version)
    audit("model.package", "model", f"{name}:{version}", outcome="success", bytes=len(content))
    return Response(
        content,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )


@router.get("/{name}/production", summary="Current production version")
def production(name: str) -> dict[str, Any]:
    registry = get_registry()
    current = registry.get_production(name)
    previous = registry.previous_production(name)
    return {
        "model_name": name,
        "production": current.model_dump(mode="json") if current else None,
        "previous_production": previous.model_dump(mode="json") if previous else None,
        "rollback_target": previous.version if previous else None,
    }


@router.get(
    "/{name}/history", response_model=list[StageTransition], summary="Stage transition history"
)
def history(name: str, version: int | None = None) -> list[StageTransition]:
    return get_registry().history(name, version)


@router.get("/{name}/signature", summary="Input contract of the serving (or a pinned) version")
def signature(name: str, version: int | None = None) -> dict[str, Any]:
    """What a prediction request for this model must contain.

    Returns the recorded signature of the requested version -- by default the
    one that serves traffic -- plus an example request built from the training
    medians and commonest categories, which is always valid.
    """
    registry = get_registry()
    target = registry.get(name, version) if version is not None else registry.get_serving(name)
    if target is None:
        target = registry.get_latest(name)
    if target is None:
        from assay.core.exceptions import ModelNotFoundError

        raise ModelNotFoundError(f"model {name} has no registered versions", model=name)
    sig = signature_of(target)
    return {
        "model_name": name,
        "version": target.version,
        "stage": target.stage.value,
        "endpoint": endpoint_for(name),
        "predict_path": f"/api/v1/models/{name}/predict",
        "signature": sig.model_dump(mode="json") if sig else None,
        "example": {"features": sig.example()} if sig else None,
        "detail": (
            None
            if sig
            else (
                "this version predates recorded signatures; it is the reference model and "
                "takes the typed request documented at POST /api/v1/predict"
                if is_reference_model(name)
                else "this legacy model version has no recorded input signature; please retrain or register a new version with a valid signature"
            )
        ),
    }


@router.get(
    "/{name}/versions/{version}/lineage", summary="Everything recorded about a version"
)
def lineage(name: str, version: int) -> dict[str, Any]:
    """The version's full recorded history, from its training data to today.

    Dataset (with a check that its content hash still matches), the run and job
    that trained it, its evaluation, every gate decision and stage transition,
    every deployment it took part in, its serving volume, its drift reports,
    and the retraining events it produced or came from.
    """
    from assay.registry.lineage import version_lineage

    return version_lineage(name, version)


@router.get("/{name}/decisions", summary="Gate decisions for a model")
def decisions(name: str, version: int | None = None, limit: int = 100) -> dict[str, Any]:
    """Every automated verdict and human sign-off, newest first."""
    rows = get_gate_decisions().list(name, version, limit=min(limit, 500))
    return {"model_name": name, "count": len(rows), "decisions": rows}


# --------------------------------------------------------------------------- #
# Serving
# --------------------------------------------------------------------------- #
@router.post("/{name}/predict", response_model=PredictionResponse, summary="Score one record")
def predict(
    name: str, payload: ModelPredictionRequest, request: Request
) -> PredictionResponse:
    """Score one record with the version this model's endpoint routes to.

    The record is checked against the recorded signature of the version that
    actually serves it: unknown or missing fields are rejected (422), and values
    the model never saw in training are accepted but reported in ``warnings``.
    """
    return get_prediction_service().predict_one(
        features=payload.features,
        request_id=getattr(request.state, "request_id", None) or new_request_id(),
        version=payload.model_version,
        threshold=payload.threshold,
        explain=payload.explain,
        model_name=name,
        check_contract=True,
    )


@router.post(
    "/{name}/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Score many records",
)
def predict_batch(
    name: str, payload: ModelBatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    limit = get_settings().security.max_batch_rows
    if len(payload.instances) > limit:
        raise PredictionError(
            f"batch of {len(payload.instances)} exceeds the configured maximum of {limit} rows",
            n_instances=len(payload.instances),
            max_batch_rows=limit,
        )
    return get_prediction_service().predict_batch(
        instances=payload.instances,
        request_id=getattr(request.state, "request_id", None) or new_request_id(),
        version=payload.model_version,
        threshold=payload.threshold,
        model_name=name,
        check_contract=True,
    )


# --------------------------------------------------------------------------- #
# Approval
# --------------------------------------------------------------------------- #
@router.post("/{name}/versions/{version}/approve", summary="Approve a version for promotion")
def approve(
    name: str, version: int, payload: ApproveRequest, request: Request, response: Response
) -> dict[str, Any]:
    """Human sign-off, bounded by the automated gate, recorded as a hallmark.

    Asks the decision service for the hallmark of the target stage on the
    model's route -- or approves the pending one. The gate re-runs on the
    version's recorded metrics under the policy in force *now*, and for
    Production the version must beat the live one on held-out rows neither
    trained on. What a human adds is the decision, not an override.

    Where the policy needs a person, the approver must be identified (an API
    key) and may not be the version's author (I5); otherwise the hallmark is
    left pending (202) for an approver who is. Once it is valid the stage
    moves to match.
    """
    actor = request_actor(request)
    principal = getattr(request.state, "principal", None)
    identified = bool(principal is not None and principal.authenticated)
    settings = get_settings()
    registry = get_registry()
    candidate = registry.get(name, version)
    target = ModelStage(payload.target_stage)
    stage: Stage = "production" if target == ModelStage.PRODUCTION else "staging"
    endpoint = endpoint_for(name, settings)
    if candidate.stage == ModelStage.ARCHIVED:
        raise GateRefusedError(
            f"{name} v{version} is archived; restore it to Development first", model=name
        )
    if candidate.stage == target and _hallmark(name, version, endpoint, stage, "valid"):
        raise GateRefusedError(f"{name} v{version} is already in {target.value}", model=name)

    service = get_decision_service()
    # One policy for both bars, resolved once: the one in force now. The
    # comparison is handed to the decision service, which runs it only once.
    policy = active_policy(settings)
    approval = evaluate_approval(
        candidate.metrics,
        name,
        version,
        validation_passed=True,
        settings=settings,
        policy=policy,
    )
    comparison = compare_on_shared_holdout(
        candidate, service.incumbent(name, endpoint), settings, policy=policy
    )
    facts = Facts(comparison=comparison)
    comment = payload.comment or None
    pending = _hallmark(name, version, endpoint, stage, "pending")
    try:
        if pending is not None:
            hallmark = service.approve(
                pending.id, approver=actor, identified=identified, comment=comment, facts=facts
            )
        else:
            hallmark = service.request(
                HallmarkRequest(kind="model", name=name, version=version, stage=stage),
                actor=actor,
                facts=facts,
            )
            if hallmark.status is HallmarkStatus.PENDING and identified:
                hallmark = service.approve(
                    hallmark.id, approver=actor, identified=True, comment=comment, facts=facts
                )
    except HallmarkRefusedError as exc:
        refusal = exc.message
        get_gate_decisions().record(
            model_name=name,
            model_version=version,
            source="manual",
            decision=ApprovalDecision.REJECTED.value,
            reason=f"approval refused: {refusal}",
            approval=approval,
            comparison=comparison,
            target_stage=target.value,
            final_stage=candidate.stage.value,
            actor=actor,
            comment=comment,
        )
        audit("model.approve", "model", f"{name}:{version}", outcome="denied", reason=refusal)
        raise GateRefusedError(
            f"cannot approve {name} v{version}: {refusal}",
            model=name,
            hallmark=exc.details.get("hallmark"),
            failed_checks=exc.details.get("failed_checks"),
        ) from exc

    if hallmark.status is HallmarkStatus.PENDING:
        response.status_code = 202
        audit(
            "model.approve",
            "model",
            f"{name}:{version}",
            target_stage=target.value,
            hallmark_id=hallmark.id,
            pending=True,
        )
        return {
            "model_version": candidate.model_dump(mode="json"),
            "decision": None,
            "hallmark": hallmark.view(),
            "detail": (
                f"hallmark {hallmark.id} waits for an identified approver who is not the "
                f"version's author: POST /api/v1/hallmarks/{hallmark.id}/approve"
            ),
        }

    signed = approval.model_copy(
        update={
            "decision": ApprovalDecision.APPROVED,
            "reason": f"approved by {actor}"
            + (f": {payload.comment}" if payload.comment else "")
            + f" (hallmark {hallmark.id})",
        }
    )
    # The hallmark decided; the stage is its compatibility view.
    updated = promote_if_eligible(
        name, version, signed, None, registry, target_stage=target, actor=actor
    )
    record = get_gate_decisions().record(
        model_name=name,
        model_version=version,
        source="manual",
        decision=ApprovalDecision.APPROVED.value,
        reason=signed.reason,
        approval=approval,
        comparison=comparison,
        target_stage=target.value,
        final_stage=updated.stage.value,
        actor=actor,
        comment=comment,
    )
    audit(
        "model.approve",
        "model",
        f"{name}:{version}",
        target_stage=target.value,
        final_stage=updated.stage.value,
        hallmark_id=hallmark.id,
    )
    return {
        "model_version": updated.model_dump(mode="json"),
        "decision": record,
        "hallmark": hallmark.view(),
    }


def _hallmark(name: str, version: int, route: str, stage: str, status: str) -> Hallmark | None:
    """The newest hallmark of a model version on its route, in one stage and status."""
    found = get_hallmark_store().recent(
        limit=1,
        route=route,
        status=status,
        kind="model",
        name=name,
        version=version,
        stage=stage,
    )
    return found[0] if found else None


@router.post("/{name}/versions/{version}/reject", summary="Reject a version")
def reject(
    name: str, version: int, payload: RejectRequest, request: Request
) -> dict[str, Any]:
    """Record a human rejection. The version stays registered, for the record.

    Only a version that is not serving can be rejected; a serving version is
    taken out of service with a rollback, which leaves a deployment trail.
    """
    actor = request_actor(request)
    registry = get_registry()
    candidate = registry.get(name, version)
    if candidate.stage in (ModelStage.STAGING, ModelStage.PRODUCTION):
        raise GateRefusedError(
            f"{name} v{version} is in {candidate.stage.value}; roll back or archive it instead",
            model=name,
        )
    registry.update_status(name, version, ModelStatus.REJECTED.value)
    record = get_gate_decisions().record(
        model_name=name,
        model_version=version,
        source="manual",
        decision=ApprovalDecision.REJECTED.value,
        reason=f"rejected by {actor}: {payload.comment}",
        final_stage=candidate.stage.value,
        actor=actor,
        comment=payload.comment,
    )
    audit("model.reject", "model", f"{name}:{version}", comment=payload.comment)
    return {
        "model_version": registry.get(name, version).model_dump(mode="json"),
        "decision": record,
    }


@router.post(
    "/{name}/versions/{version}/stage",
    response_model=ModelVersion,
    summary="Archive, demote or restore a version",
)
def transition(
    name: str,
    version: int,
    request: Request,
    stage: ModelStage = Body(..., embed=True),
    reason: str = Body(default="manual transition", embed=True),
) -> ModelVersion:
    """Move a version through the stage machine -- in every direction but up.

    Stages follow hallmarks. Moving a version up into Staging or Production is
    refused with ``alias_direct_move`` (B01): it goes through ``/approve``,
    which asks for the hallmark, and the stage follows. Everything else
    (archive, demote, restore, Development -> Validation) is allowed, and
    illegal moves are still rejected by the stage machine with the list of
    legal targets. Nothing serves by stage, so a stage moved outside Assay
    changes nothing either.
    """
    registry = get_registry()
    current = registry.get(name, version)
    promoting = stage in (ModelStage.STAGING, ModelStage.PRODUCTION) and not (
        current.stage == ModelStage.PRODUCTION and stage == ModelStage.STAGING
    )
    if promoting:
        raise AliasDirectMoveError(
            f"a stage is not moved up directly: {name} v{version} reaches {stage.value} "
            "through its hallmark, and the stage follows. Ask the approval gate for it: "
            f"POST /api/v1/models/{name}/versions/{version}/approve",
            model=name,
            requested_stage=stage.value,
        )
    return registry.transition_stage(
        name, version, stage, reason=reason, actor=request_actor(request)
    )


@router.post(
    "/{name}/versions/{version}/evaluate-gate",
    summary="Preview the approval gate against a version",
)
def evaluate_gate(name: str, version: int) -> dict[str, Any]:
    """Re-run the approval gate using the version's recorded metrics.

    A preview: it records nothing and changes nothing. It shows exactly which
    thresholds a version would clear under the *current* configuration, which
    may differ from the thresholds in force when it was trained.
    """
    registry = get_registry()
    model_version = registry.get(name, version)
    settings = get_settings()
    policy = active_policy(settings)
    result = evaluate_approval(
        model_version.metrics,
        name,
        version,
        validation_passed=True,
        settings=settings,
        policy=policy,
    )
    comparison = compare_on_shared_holdout(
        model_version, registry.get_production(name), settings, policy=policy
    )
    return {
        "approval": result.model_dump(mode="json"),
        "comparison": comparison.model_dump(mode="json"),
        "thresholds": policy.thresholds(),
        "policy": policy.reference.model_dump(mode="json"),
        "report": result.render_text(),
    }


@router.post(
    "/{name}/versions/{version}/tags", response_model=ModelVersion, summary="Set tags"
)
def set_tags(name: str, version: int, tags: dict[str, str] = Body(...)) -> ModelVersion:
    return get_registry().set_tags(name, version, tags)


MAX_MODEL_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def _form_text(value: str | UploadFile | None, field: str) -> str | None:
    """A text field of a multipart form, refusing a file sent in its place."""
    if value is None or isinstance(value, str):
        return value
    raise HTTPException(400, f"multipart field {field!r} must be text, not a file")


@router.post(
    "/{name}/upload", response_model=ModelVersion, summary="Upload a pre-trained model"
)
async def upload_model(name: str, request: Request) -> ModelVersion:
    """Upload a pre-trained model artifact via raw binary streaming or multipart form."""
    import secrets

    from assay.core.config import get_settings
    from assay.core.signature import SignatureError, validate_model_name

    settings = get_settings()
    if not settings.security.allow_model_upload:
        token = settings.security.model_upload_token
        auth_header = (
            (request.headers.get("X-Upload-Token") or request.headers.get("Authorization", ""))
            .replace("Bearer ", "")
            .strip()
        )
        authorized = False
        if token and auth_header:
            try:
                authorized = secrets.compare_digest(
                    auth_header.encode("utf-8"),
                    token.encode("utf-8"),
                )
            except Exception:
                authorized = False
        if not authorized:
            raise HTTPException(
                403,
                "Pretrained model upload is disabled in production for deserialization safety. "
                "Enable it with ASSAY_SECURITY__ALLOW_MODEL_UPLOAD=true or provide a valid X-Upload-Token header.",
            )

    try:
        validate_model_name(name)
    except SignatureError as e:
        raise HTTPException(400, str(e)) from e

    content_type = request.headers.get("content-type", "").lower()
    is_multipart = content_type.startswith("multipart/form-data")

    filename = request.headers.get("X-File-Name")
    sig_str = request.headers.get("X-Model-Signature")
    metrics_str = request.headers.get("X-Model-Metrics")

    uploaded_file: UploadFile | None = None
    if is_multipart:
        form = await request.form()
        file_field = form.get("file")
        if isinstance(file_field, UploadFile):
            uploaded_file = file_field
            filename = filename or file_field.filename
        sig_str = (
            sig_str
            or _form_text(form.get("signature"), "signature")
            or _form_text(form.get("X-Model-Signature"), "X-Model-Signature")
        )
        metrics_str = (
            metrics_str
            or _form_text(form.get("metrics"), "metrics")
            or _form_text(form.get("X-Model-Metrics"), "X-Model-Metrics")
        )

    if not filename:
        raise HTTPException(400, "No X-File-Name header or multipart file provided")

    ext = filename.split(".")[-1].lower()
    if ext not in ("pkl", "joblib"):
        raise HTTPException(
            400, f"Unsupported file extension: .{ext}. Only .pkl and .joblib are supported."
        )

    settings = get_settings()
    upload_id = str(uuid.uuid4())
    upload_dir = settings.paths.models_dir / "uploads" / upload_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"model.{ext}"

    def cleanup():
        shutil.rmtree(upload_dir, ignore_errors=True)

    size = 0
    try:
        with temp_path.open("wb") as f:
            if is_multipart and uploaded_file is not None:
                while True:
                    chunk = await uploaded_file.read(64 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_MODEL_UPLOAD_BYTES:
                        cleanup()
                        raise HTTPException(
                            413,
                            f"File exceeds the {MAX_MODEL_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
                        )
                    f.write(chunk)
            else:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_MODEL_UPLOAD_BYTES:
                        cleanup()
                        raise HTTPException(
                            413,
                            f"File exceeds the {MAX_MODEL_UPLOAD_BYTES // (1024 * 1024)} MB upload limit",
                        )
                    f.write(chunk)
    except HTTPException:
        cleanup()
        raise
    except Exception as e:
        cleanup()
        raise HTTPException(500, f"Error saving upload: {e}") from e

    # Validate size
    if size == 0:
        cleanup()
        raise HTTPException(400, "Uploaded file is empty")

    # Check if we can load it to verify it's a valid model
    try:
        import joblib

        model = joblib.load(str(temp_path))
        if not hasattr(model, "predict"):
            cleanup()
            raise HTTPException(
                400, "Uploaded artifact is not an estimator (missing predict method)."
            )
    except HTTPException:
        cleanup()
        raise
    except Exception as e:
        cleanup()
        raise HTTPException(400, f"Could not deserialize uploaded artifact: {e}") from e

    import json

    params = {}
    if metrics_str and str(metrics_str).strip():
        try:
            params["client_metrics"] = json.loads(str(metrics_str).strip())
        except Exception as e:
            cleanup()
            raise HTTPException(400, "Invalid JSON in X-Model-Metrics header") from e

    from assay.core.signature import ModelSignature

    signature = None
    if sig_str and str(sig_str).strip():
        try:
            signature_json = json.loads(str(sig_str).strip())
            if not isinstance(signature_json, dict):
                raise ValueError("Signature must be a JSON object")
            signature_dict = dict(signature_json)
            if "dataset_name" not in signature_dict:
                signature_dict["dataset_name"] = name
            if "target" not in signature_dict:
                signature_dict["target"] = "target"
            if "class_labels" not in signature_dict:
                classes = getattr(model, "classes_", [0, 1])
                signature_dict["class_labels"] = (
                    [str(c) for c in classes] if len(classes) == 2 else ["0", "1"]
                )
            parsed_sig = ModelSignature.model_validate(signature_dict)
            signature = parsed_sig.model_dump(mode="json")
        except Exception as e:
            cleanup()
            raise HTTPException(400, f"Invalid model signature: {e}") from e
    elif hasattr(model, "feature_names_in_") and model.feature_names_in_ is not None:
        try:
            classes = getattr(model, "classes_", [0, 1])
            class_labels = [str(c) for c in classes] if len(classes) == 2 else ["0", "1"]
            feats = [
                {"name": str(fn), "kind": "numeric", "dtype": "float64"}
                for fn in model.feature_names_in_
            ]
            parsed_sig = ModelSignature.model_validate(
                {
                    "dataset_name": name,
                    "target": "target",
                    "class_labels": class_labels,
                    "features": feats,
                }
            )
            signature = parsed_sig.model_dump(mode="json")
        except Exception:
            signature = None

    # Write metadata sidecar beside the artifact
    try:
        sidecar = upload_dir / "metadata.json"
        metadata = {
            "model_name": name,
            "algorithm": "uploaded",
            "signature": signature,
            "feature_columns": (
                [f["name"] for f in signature.get("features", [])] if signature else []
            ),
        }
        sidecar.write_text(json.dumps(metadata, indent=2))
    except Exception as e:
        # The sidecar is a convenience copy; the registry record is authoritative.
        logger.warning("models.upload_sidecar_failed", extra={"model": name, "error": str(e)})

    # Register
    try:
        actor = request_actor(request)
        version = get_registry().register(
            name=name,
            artifact_uri=temp_path.absolute().as_uri(),
            algorithm="uploaded",
            description=f"Uploaded by {actor}",
            created_by=actor,
            metrics=None,
            params=params,
            signature=signature,
        )
    except Exception as e:
        cleanup()
        raise HTTPException(500, f"Failed to register uploaded model: {e}") from e

    record_model_version(version, temp_path)
    return version
