"""Evaluate an imported model on labelled data, then put it before the gate.

A pretrained model arrives with its author's claims, not evidence. This turns
an import into a registered version whose metrics were measured here, on a
dataset version named in the record, and hands it to the same gate and
decision service AutoML uses. Whether it reaches Staging is the gate's call.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from assay.core.config import Settings, get_settings
from assay.core.exceptions import AssayError
from assay.core.logging import get_logger
from assay.core.signature import FeatureSpec, ModelSignature, stringify_label
from assay.core.utils import git_commit, new_id, utcnow_iso, write_json

logger = get_logger(__name__)

NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"


class EvaluationRequest(BaseModel):
    model_name: str = Field(pattern=NAME_PATTERN)
    dataset_version: str
    text_column: str
    target: str
    # The target value that means the positive class, as it appears in the data.
    positive_label: str
    # The model's own name for that class (its config's id2label). Defaults to
    # the model's second output, the Hugging Face convention for binary heads.
    model_label: str | None = None
    display_labels: list[str] | None = Field(default=None, min_length=2, max_length=2)
    sample: int = Field(default=1000, ge=100, le=20000)
    # Rows on which to choose the decision threshold, none of them in the
    # evaluation sample. 0 keeps the threshold at 0.5. They come from
    # ``calibration_dataset_version`` when given (say, a train split), else
    # from the evaluation dataset's rows left after sampling.
    calibration: int = Field(default=0, ge=0, le=20000)
    calibration_dataset_version: str | None = None
    seed: int = 7
    target_stage: Literal["Staging"] = "Staging"


class EvaluationDataError(AssayError):
    code = "evaluation_data_invalid"
    http_status = 422


def check_request(record: dict[str, Any], request: EvaluationRequest) -> None:
    """Refuse what cannot work before a job is queued."""
    from assay.data.versioning import get_dataset_registry

    if record["kind"] != "model" or record["status"] != "done":
        raise EvaluationDataError(
            "only a finished model import can be evaluated",
            kind=record["kind"],
            status=record["status"],
        )
    if not any(f["path"].endswith(".onnx") for f in record["files"]):
        raise EvaluationDataError(
            "the import holds no ONNX graph; only ONNX models can be evaluated and served"
        )
    for version in filter(
        None, (request.dataset_version, request.calibration_dataset_version)
    ):
        dataset = get_dataset_registry().get(version)
        missing = {request.text_column, request.target} - set(dataset.columns)
        if missing:
            raise EvaluationDataError(
                "the dataset version lacks these columns",
                dataset_version=version,
                missing=sorted(missing),
                columns=dataset.columns[:50],
            )
    if request.calibration_dataset_version and not request.calibration:
        raise EvaluationDataError("a calibration dataset needs a number of calibration rows")


def run_evaluation(
    import_id: str,
    request: EvaluationRequest,
    actor: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    from assay.core.storage import build_artifact_store
    from assay.data.versioning import get_dataset_registry
    from assay.hub.importer import get_import
    from assay.hub.onnx_text import (
        PACKAGE_SUFFIX,
        OnnxTextClassifier,
        build_package,
        find_files,
        model_labels,
    )
    from assay.registry.artifacts import record_model_version
    from assay.registry.factory import get_registry
    from assay.schemas.common import ModelStage
    from assay.schemas.model import TrainingRunResult
    from assay.training.evaluate import evaluate_model, select_threshold
    from assay.training.registry import register_and_promote

    settings = settings or get_settings()
    started = time.perf_counter()
    record = get_import(import_id)
    check_request(record, request)

    # 1. The labelled sample, drawn reproducibly and stratified.
    datasets = get_dataset_registry()
    dataset = datasets.get(request.dataset_version)
    sample, y, dropped, negative_label = evaluation_sample(
        request.dataset_version,
        request.text_column,
        request.target,
        request.positive_label,
        request.sample,
        request.seed,
    )
    positive = request.positive_label

    # 2. One package: the bytes the record digests and a hallmark will bind.
    names = model_labels(_config_path(record, find_files))
    if request.model_label is not None:
        if request.model_label not in names:
            raise EvaluationDataError(
                "the model has no class by that name",
                model_label=request.model_label,
                labels=names,
            )
        positive_index = names.index(request.model_label)
    else:
        positive_index = 1
    run_id = new_id("eval")
    root = Path(record["storage_path"])
    files = find_files(root, [f["path"] for f in record["files"]])
    local_dir = settings.paths.models_dir / request.model_name / run_id
    package = build_package(
        files,
        local_dir / f"model{PACKAGE_SUFFIX}",
        text_column=request.text_column,
        positive_index=positive_index,
        labels=names,
        provenance={
            "import_id": import_id,
            "source": record["source"],
            "ref": record["ref"],
            "revision": record["revision"],
            "licence": record.get("licence"),
            "import_digest": record.get("digest"),
        },
    )
    from assay.hub.onnx_text import load_package

    model: OnnxTextClassifier = load_package(
        package, settings.paths.models_dir / "_cache" / "onnx"
    )

    # 3. The threshold: 0.5, or chosen on calibration rows the evaluation
    #    never sees. Choosing it on the evaluation sample would grade the model
    #    on answers it was fitted to.
    threshold = 0.5
    calibration_note = ""
    if request.calibration:
        x_cal, y_cal = calibration_sample(request, exclude=sample.index)
        threshold = round(select_threshold(y_cal, model.predict_proba(x_cal)[:, 1]), 4)
        source = request.calibration_dataset_version or request.dataset_version
        calibration_note = (
            f"; threshold {threshold} chosen for F1 on {len(y_cal)} other rows of {source}"
        )

    # 4. Measured here.
    algorithm = f"onnx:{record['ref']}"
    evaluation = evaluate_model(
        model,  # type: ignore[arg-type]
        sample[[request.text_column]],
        y,
        model_name=request.model_name,
        dataset_version=request.dataset_version,
        split="evaluation",
        threshold=threshold,
        feature_names=[request.text_column],
        compute_importance=False,
    )

    texts = sample[request.text_column].astype(str)
    signature = ModelSignature(
        dataset_name=dataset.dataset_name,
        target=request.target,
        class_labels=[negative_label, positive],
        display_labels=request.display_labels,
        positive_label_rule=f"{request.target} == {positive!r}",
        features=[
            FeatureSpec(
                name=request.text_column,
                kind="categorical",
                dtype="object",
                missing_fraction=0.0,
                # One real example fills the console's form; the list is
                # marked incomplete, so no text is refused as unseen.
                categories=[_example(texts)],
                n_categories=int(texts.nunique()),
            )
        ],
    )
    metadata = {
        "model_name": request.model_name,
        "run_id": run_id,
        "algorithm": algorithm,
        "format": "onnx_text_classifier",
        "threshold": threshold,
        "metrics": evaluation.metrics.as_dict(),
        "dataset_version": request.dataset_version,
        "dataset_hash": dataset.content_hash,
        "feature_columns": [request.text_column],
        "signature": signature.model_dump(mode="json"),
        "created_at": utcnow_iso(),
    }
    write_json(local_dir / "metadata.json", metadata)
    store = build_artifact_store(settings)
    prefix = f"models/{request.model_name}/{run_id}"
    artifact_uri = store.put_file(f"{prefix}/model{PACKAGE_SUFFIX}", package)
    store.put_file(f"{prefix}/metadata.json", local_dir / "metadata.json")

    registry = get_registry()
    version = registry.register(
        name=request.model_name,
        artifact_uri=artifact_uri,
        run_id=run_id,
        metrics=evaluation.metrics.as_dict(),
        params={
            "algorithm": algorithm,
            "threshold": threshold,
            "calibration_rows": request.calibration,
            "calibration_dataset_version": request.calibration_dataset_version,
            "pretrained": True,
            "import_id": import_id,
            "source": record["source"],
            "ref": record["ref"],
            "revision": record["revision"],
            "sample": request.sample,
            "seed": request.seed,
            # Enough to rebuild the exact evaluation sample (evaluation_sample),
            # which is what a later champion/challenger comparison scores.
            "text_column": request.text_column,
            "target": request.target,
            "positive_label": request.positive_label,
        },
        dataset_version=request.dataset_version,
        dataset_hash=dataset.content_hash,
        git_commit=git_commit(),
        algorithm=algorithm,
        tags={
            "pretrained": "true",
            "import": import_id,
            "validation": "passed",
            "threshold": f"{threshold:.4f}",
        },
        created_by=actor,
        signature=signature.model_dump(mode="json"),
        description=(
            f"{record['ref']}@{str(record['revision'])[:12]} evaluated on {len(y)} rows of "
            f"{request.dataset_version}"
            + (f" ({dropped} rows without text or label left out)" if dropped else "")
            + calibration_note
        ),
    )
    evaluation.model_version = version.version
    record_model_version(version, package)

    run = TrainingRunResult(
        run_id=run_id,
        experiment_name="hub-evaluation",
        model_name=request.model_name,
        algorithm=algorithm,
        params={"threshold": threshold},
        dataset_version=request.dataset_version,
        dataset_hash=dataset.content_hash,
        model_path=str(package),
        artifact_uri=artifact_uri,
        evaluation=evaluation,
        registered_version=version.version,
        duration_seconds=round(time.perf_counter() - started, 2),
    )
    outcome = register_and_promote(
        run, target_stage=ModelStage(request.target_stage), settings=settings, actor=actor
    )
    metrics = evaluation.metrics
    result: dict[str, Any] = {
        "model_name": request.model_name,
        "model_version": version.version,
        "rows": len(y),
        "positive_rate": round(float(np.mean(y)), 4),
        "threshold": threshold,
        "metrics": {
            "roc_auc": round(metrics.roc_auc, 4),
            "f1": round(metrics.f1, 4),
            "accuracy": round(metrics.accuracy, 4),
            "latency_p95_ms": metrics.inference_latency_p95_ms,
        },
        "promotion": {
            "decision": outcome.approval.decision.value,
            "promoted": outcome.promoted,
            "final_stage": outcome.final_stage.value,
            "reason": outcome.reason,
            "failed_checks": [c.name for c in outcome.approval.failed_checks],
            "comparison_basis": outcome.comparison.basis if outcome.comparison else None,
            "holdout_rows": outcome.comparison.holdout_rows if outcome.comparison else None,
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    logger.info(
        "hub.evaluation_completed", extra={"import_id": import_id, **result["metrics"]}
    )
    return result


def _labelled(
    dataset_version: str, text_column: str, target: str, positive_label: str
) -> tuple[pd.DataFrame, pd.Series, int, str]:
    """Rows with text and a label, their 0/1 target, rows left out, negative label."""
    from assay.data.versioning import get_dataset_registry

    frame = get_dataset_registry().load(dataset_version)[[text_column, target]]
    before = len(frame)
    frame = frame.dropna()
    frame = frame[frame[text_column].astype(str).str.strip() != ""]
    labels = frame[target].map(stringify_label)
    y_all = (labels == positive_label).astype(int)
    if y_all.nunique() < 2:
        raise EvaluationDataError(
            "the target has only one class once the positive label is applied",
            positive_label=positive_label,
            dataset_version=dataset_version,
            seen=sorted(labels.unique().tolist())[:10],
        )
    negative = sorted(set(labels.unique()) - {positive_label})
    negative_label = negative[0] if len(negative) == 1 else f"not {positive_label}"
    return frame, y_all, before - len(frame), negative_label


def _stratified(frame: pd.DataFrame, y_all: pd.Series, n: int, seed: int) -> pd.Index:
    """A seeded sample of ``n`` rows in which each class keeps its share."""
    share = min(n, len(frame)) / len(frame)
    parts = [
        frame[y_all == cls].sample(
            max(1, round(int((y_all == cls).sum()) * share)), random_state=seed
        )
        for cls in (0, 1)
    ]
    return pd.concat(parts).sort_index().index


def evaluation_sample(
    dataset_version: str,
    text_column: str,
    target: str,
    positive_label: str,
    sample: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, int, str]:
    """(texts, 0/1 labels, rows left out, negative label) -- the same every time.

    Stratified, so the two classes keep their share however small the sample,
    and seeded, so a comparison months later scores exactly these rows.
    """
    frame, y_all, dropped, negative_label = _labelled(
        dataset_version, text_column, target, positive_label
    )
    index = _stratified(frame, y_all, sample, seed)
    return (
        frame.loc[index, [text_column]],
        y_all.loc[index].to_numpy(),
        dropped,
        negative_label,
    )


def calibration_sample(
    request: EvaluationRequest, exclude: pd.Index
) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows to choose the threshold on: never a row of the evaluation sample.

    From another dataset version when one is named, else from the evaluation
    dataset's remaining rows. Rows whose text appears in the evaluation sample
    are dropped either way, so a duplicate cannot carry an answer across.
    """
    separate = request.calibration_dataset_version
    frame, y_all, _, _ = _labelled(
        separate or request.dataset_version,
        request.text_column,
        request.target,
        request.positive_label,
    )
    evaluation_rows, _, _, _ = evaluation_sample(
        request.dataset_version,
        request.text_column,
        request.target,
        request.positive_label,
        request.sample,
        request.seed,
    )
    seen = set(evaluation_rows[request.text_column].astype(str))
    keep = ~frame[request.text_column].astype(str).isin(seen)
    if not separate:
        keep &= ~frame.index.isin(exclude)
    frame, y_all = frame[keep], y_all[keep]
    if len(frame) < 50 or y_all.nunique() < 2:
        raise EvaluationDataError(
            "too few rows outside the evaluation sample to choose a threshold on",
            rows=len(frame),
        )
    index = _stratified(frame, y_all, request.calibration, request.seed + 1)
    return frame.loc[index, [request.text_column]], y_all.loc[index].to_numpy()


def _config_path(record: dict[str, Any], finder: Any) -> Path | None:
    files = finder(Path(record["storage_path"]), [f["path"] for f in record["files"]])
    return files.config


def _example(texts: Any) -> str:
    """A short, ordinary example: the median-length text, cut to 300 characters."""
    lengths = texts.str.len()
    index = (lengths - lengths.median()).abs().idxmin()
    return str(texts.loc[index])[:300]
