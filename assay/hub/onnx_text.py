"""ONNX text classifiers: package an imported model, load it, score text.

An imported Hugging Face model becomes one file, ``model.onnx.zip``, holding
the ONNX graph, the tokenizer, the model's config and a small description of
how to use them. That one file is what the artifact record digests and a
hallmark binds, so a changed tokenizer is as visible as changed weights.

Nothing here deserialises code: ONNX is a graph of operators, ``tokenizer.json``
is data, and the package is unpacked with the hub's safe extractor.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from assay.core.digest import file_sha256
from assay.core.exceptions import AssayError
from assay.hub.safety import extract_zip

PACKAGE_FORMAT = "onnx_text_classifier"
PACKAGE_SUFFIX = ".onnx.zip"
MANIFEST = "assay_package.json"
DEFAULT_MAX_LENGTH = 256
BATCH = 16


class OnnxPackageError(AssayError):
    code = "onnx_package_invalid"
    http_status = 422


@dataclass(frozen=True)
class PackageFiles:
    model: Path
    tokenizer: Path
    config: Path | None


def find_files(root: Path, files: list[str]) -> PackageFiles:
    """Pick the graph, tokenizer and config out of an import's file list.

    Where a repository offers several graphs, the full-precision ``model.onnx``
    is preferred: a quantised graph is a different model, and is chosen only
    by importing just that file.
    """
    onnx = sorted(f for f in files if f.endswith(".onnx"))
    if not onnx:
        raise OnnxPackageError("the import holds no .onnx graph")
    model = next((f for f in onnx if Path(f).name == "model.onnx"), onnx[0])
    folder = str(Path(model).parent)

    def near(name: str) -> str | None:
        found = [f for f in files if Path(f).name == name]
        # The copy beside the graph wins: repositories often keep a second,
        # different config at the root for the PyTorch weights.
        found.sort(key=lambda f: (str(Path(f).parent) != folder, f))
        return found[0] if found else None

    tokenizer = near("tokenizer.json")
    if tokenizer is None:
        raise OnnxPackageError(
            "the import holds no tokenizer.json; only fast-tokenizer files can be loaded "
            "without running code"
        )
    config = near("config.json")
    return PackageFiles(
        model=root / model,
        tokenizer=root / tokenizer,
        config=root / config if config else None,
    )


def multi_label(config_path: Path | None) -> bool:
    """A multi-label head scores each class on its own sigmoid, not one softmax."""
    if config_path is None:
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return config.get("problem_type") == "multi_label_classification"


def model_labels(config_path: Path | None) -> list[str]:
    """The model's own class names, by output index."""
    if config_path is None:
        return []
    config = json.loads(config_path.read_text(encoding="utf-8"))
    id2label = config.get("id2label") or {}
    try:
        return [str(id2label[k]) for k in sorted(id2label, key=lambda k: int(k))]
    except (TypeError, ValueError):
        return []


def build_package(
    files: PackageFiles,
    destination: Path,
    *,
    text_column: str,
    positive_index: int,
    labels: list[str],
    provenance: dict[str, Any],
    max_length: int = DEFAULT_MAX_LENGTH,
) -> Path:
    """Write the single-file package the registry, hallmark and download share."""
    manifest = {
        "format": PACKAGE_FORMAT,
        "text_column": text_column,
        "positive_index": positive_index,
        "model_labels": labels,
        "max_length": max_length,
        "multi_label": multi_label(files.config),
        "files": {
            "model.onnx": file_sha256(files.model),
            "tokenizer.json": file_sha256(files.tokenizer),
            **({"config.json": file_sha256(files.config)} if files.config else {}),
        },
        "provenance": provenance,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stored, not deflated: ONNX weights barely compress, and a stored
    # archive cannot trip the extractor's expansion-ratio check.
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.write(files.model, "model.onnx")
        archive.write(files.tokenizer, "tokenizer.json")
        if files.config:
            archive.write(files.config, "config.json")
        archive.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True))
    return destination


def is_package(path: Path | str) -> bool:
    return str(path).endswith(PACKAGE_SUFFIX)


class OnnxTextClassifier:
    """A binary text classifier with the estimator surface serving expects.

    ``predict_proba`` returns ``[P(negative), P(positive)]`` per row, so the
    gate, the threshold and the prediction log treat it like any other model.
    """

    def __init__(self, directory: Path, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        manifest_path = directory / MANIFEST
        if not manifest_path.is_file():
            raise OnnxPackageError("the package has no manifest", path=str(directory))
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != PACKAGE_FORMAT:
            raise OnnxPackageError(
                "not an ONNX text package", format=self.manifest.get("format")
            )
        # The manifest names the hash of every member; a member that differs
        # from it was swapped after packaging.
        for name, expected in self.manifest.get("files", {}).items():
            if file_sha256(directory / name) != expected:
                raise OnnxPackageError(
                    "a package member does not match its manifest", file=name
                )

        self.text_column: str = self.manifest["text_column"]
        self.positive_index = int(self.manifest["positive_index"])
        self.multi_label = bool(self.manifest.get("multi_label"))
        max_length = int(self.manifest.get("max_length") or DEFAULT_MAX_LENGTH)

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding()

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}
        if "input_ids" not in self.inputs:
            raise OnnxPackageError(
                "the graph does not take input_ids; it is not a text classifier",
                inputs=sorted(self.inputs),
            )
        # Read by the serving layer's explanation, which has none for text.
        self.classes_ = np.array([0, 1])

    def _texts(self, frame: pd.DataFrame) -> list[str]:
        if self.text_column not in frame.columns:
            raise OnnxPackageError("the text column is missing", column=self.text_column)
        return ["" if pd.isna(v) else str(v) for v in frame[self.text_column]]

    def _logits(self, texts: list[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        feeds: dict[str, np.ndarray] = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        }
        if "attention_mask" in self.inputs:
            feeds["attention_mask"] = np.array(
                [e.attention_mask for e in encodings], dtype=np.int64
            )
        if "token_type_ids" in self.inputs:
            feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
        return np.asarray(self.session.run(None, feeds)[0], dtype=np.float64)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        texts = self._texts(frame)
        positive = np.empty(len(texts), dtype=np.float64)
        for start in range(0, len(texts), BATCH):
            logits = self._logits(texts[start : start + BATCH])
            if self.multi_label:  # each class on its own sigmoid
                p = 1.0 / (1.0 + np.exp(-logits[:, self.positive_index]))
            elif logits.shape[1] == 1:  # a single sigmoid output
                p = 1.0 / (1.0 + np.exp(-logits[:, 0]))
                p = p if self.positive_index == 1 else 1.0 - p
            else:
                shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
                p = (shifted / shifted.sum(axis=1, keepdims=True))[:, self.positive_index]
            positive[start : start + len(p)] = p
        return np.column_stack([1.0 - positive, positive])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


def load_package(package: Path, cache_root: Path) -> OnnxTextClassifier:
    """Unpack (once per distinct file) and load a package.

    The unpacked copy is keyed by the package's own hash, so two versions
    never share a directory and a changed package is never served stale.
    """
    digest = file_sha256(package)
    directory = cache_root / digest[:32]
    if not (directory / MANIFEST).is_file():
        size = package.stat().st_size
        extract_zip(package, directory, max_bytes=size * 2 + 1024 * 1024, max_files=8)
    return OnnxTextClassifier(directory)
