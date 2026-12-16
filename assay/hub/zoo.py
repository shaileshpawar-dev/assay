"""The Assay Zoo: a committed list of ready-to-use models (docs/zoo.md).

``zoo/zoo.yaml`` names each model, its domain and the openly licensed dataset
it is trained on. ``scripts/build_zoo.py`` builds every entry through the
public API -- import, AutoML, approval, deployment -- so a zoo model holds no
privilege an ordinary model lacks: it serves only under a valid production
hallmark, like any other.

This module reads the manifest and reports, per entry, what the platform
actually holds for it now.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from assay.core.config import PROJECT_ROOT
from assay.core.exceptions import AssayError
from assay.core.signature import MODEL_NAME_PATTERN

ZOO_FILE = PROJECT_ROOT / "zoo" / "zoo.yaml"

Domain = Literal[
    "health",
    "finance",
    "customers",
    "security",
    "software",
    "energy",
    "science",
    "games",
    "language",
]


class ZooManifestError(AssayError):
    code = "zoo_manifest_invalid"
    http_status = 500


class HubModelRef(BaseModel):
    """A pretrained model to import, at whatever revision is current at build time."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["huggingface"] = "huggingface"
    ref: str = Field(min_length=3, max_length=200)
    include: list[str] = Field(default_factory=list, max_length=20)


class ZooEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # tabular: AutoML trains on the dataset. onnx_text: a pretrained ONNX
    # model is imported and evaluated on the dataset, never trained on it.
    kind: Literal["tabular", "onnx_text"] = "tabular"
    name: str = Field(pattern=MODEL_NAME_PATTERN.pattern)
    domain: Domain
    title: str = Field(min_length=3, max_length=80)
    description: str = Field(min_length=10, max_length=200)
    source: Literal["openml", "huggingface", "kaggle"]
    ref: str = Field(min_length=1, max_length=200)
    target: str = Field(min_length=1, max_length=128)
    positive_label: str | None = Field(default=None, max_length=128)
    max_models: int = Field(default=2, ge=1, le=5)
    tune: bool = False
    # Train on a derived version (recorded as lineage) without exact
    # duplicate rows and/or rows with missing values, for datasets the
    # validation gate refuses as imported.
    clean: list[Literal["duplicates", "missing"]] = Field(default_factory=list)
    # Which files of the dataset to import (glob patterns), e.g. only a test split.
    include: list[str] = Field(default_factory=list, max_length=20)
    # onnx_text only.
    model: HubModelRef | None = None
    text_column: str | None = Field(default=None, max_length=128)
    model_label: str | None = Field(default=None, max_length=64)
    display_labels: list[str] | None = Field(default=None, min_length=2, max_length=2)
    sample: int = Field(default=1000, ge=100, le=20000)
    # Choose the threshold on this many rows outside the evaluation sample;
    # 0 keeps 0.5. From the import's table named by ``calibration_table``
    # when set, else from the evaluation table's other rows.
    calibration: int = Field(default=0, ge=0, le=20000)
    # When an import registers several tables, the one whose name ends with
    # this (e.g. "test") is evaluated on.
    table: str | None = Field(default=None, max_length=64)
    calibration_table: str | None = Field(default=None, max_length=64)
    # What is known about overlap between the model's training data and the
    # evaluation data, shown beside the scores.
    caveat: str | None = Field(default=None, max_length=300)

    def model_post_init(self, __context: Any) -> None:
        if self.kind == "onnx_text":
            missing = [
                f
                for f in ("model", "text_column", "positive_label")
                if getattr(self, f) is None
            ]
            if missing:
                raise ValueError(f"{self.name}: an onnx_text entry needs {missing}")
        elif self.model is not None or self.text_column is not None:
            raise ValueError(f"{self.name}: model and text_column are for onnx_text entries")


class ZooManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    models: list[ZooEntry]

    def model_post_init(self, __context: Any) -> None:
        names = [m.name for m in self.models]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate zoo model names: {duplicates}")


def load_manifest(path: Path | None = None) -> ZooManifest:
    target = path or ZOO_FILE
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
        return ZooManifest.model_validate(raw)
    except (OSError, ValueError) as exc:
        raise ZooManifestError(f"the zoo manifest could not be read: {exc}") from exc


@lru_cache(maxsize=1)
def manifest() -> ZooManifest:
    return load_manifest()


def entry_status(entry: ZooEntry) -> dict[str, Any]:
    """What the platform holds for one zoo entry, read live."""
    from assay.registry.context import endpoint_for
    from assay.registry.factory import get_registry
    from assay.release.hallmarks import get_hallmark_store

    body: dict[str, Any] = {**entry.model_dump(exclude={"model"}), "state": "not_built"}
    if entry.model is not None:
        body["model_ref"] = entry.model.ref
    registry = get_registry()
    try:
        versions = registry.list_versions(entry.name)
    except Exception:  # the registry reports an unknown model in several ways
        versions = []
    if not versions:
        return body
    body["versions"] = len(versions)
    body["state"] = "trained"
    serving = registry.get_serving(entry.name)
    shown = serving or max(versions, key=lambda v: v.version)
    metrics = shown.metrics or {}
    body["model"] = {
        "version": shown.version,
        "stage": getattr(shown.stage, "value", str(shown.stage)),
        "algorithm": shown.algorithm,
        "dataset_version": shown.dataset_version,
        "metrics": {
            k: metrics.get(k)
            for k in (
                "roc_auc",
                "f1",
                "accuracy",
                "precision",
                "recall",
                "inference_latency_p95_ms",
            )
            if metrics.get(k) is not None
        },
    }
    if serving is not None:
        route = endpoint_for(entry.name)
        marks = get_hallmark_store().recent(
            limit=1,
            route=route,
            status="valid",
            kind="model",
            name=entry.name,
            version=serving.version,
            stage="production",
        )
        if marks:
            body["state"] = "serving"
            body["hallmark_id"] = marks[0].id
            body["predict_path"] = f"/api/v1/models/{entry.name}/predict"
    return body


def zoo_status() -> dict[str, Any]:
    entries = [entry_status(e) for e in manifest().models]
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["state"]] = counts.get(e["state"], 0) + 1
    domains = sorted({e["domain"] for e in entries})
    return {
        "version": manifest().version,
        "counts": counts,
        "domains": domains,
        "models": entries,
    }
