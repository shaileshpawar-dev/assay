"""Imported ONNX text models: package, evaluate, gate, serve (docs/zoo.md).

The model is a real ONNX graph built here, small enough to read: each word
carries a fixed score towards "positive" or "negative", and the logits are the
sums over the words of a text. It goes through the same import, evaluation,
hallmark and deployment path as a model downloaded from Hugging Face.
"""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

from assay.data.versioning import get_dataset_registry  # noqa: E402
from assay.hub.onnx_text import (  # noqa: E402
    OnnxPackageError,
    OnnxTextClassifier,
    build_package,
    find_files,
    load_package,
)
from tests.integration.test_hub_api import _install_hf  # noqa: E402

VOCAB = ["[UNK]", "[PAD]", "good", "great", "love", "bad", "awful", "hate", "the", "film"]
# Per word: [negative score, positive score].
SCORES = {"good": [0, 2], "great": [0, 3], "love": [0, 3], "bad": [2, 0], "awful": [3, 0]}
SCORES["hate"] = [3, 0]


def _graph(outputs: int = 2) -> bytes:
    table = np.zeros((len(VOCAB), outputs), dtype=np.float32)
    for word, score in SCORES.items():
        table[VOCAB.index(word), :2] = score
    nodes = [
        helper.make_node("Gather", ["table", "input_ids"], ["per_token"]),
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["mask_f", "axis2"], ["mask_3d"]),
        helper.make_node("Mul", ["per_token", "mask_3d"], ["masked"]),
        helper.make_node("ReduceSum", ["masked", "axis1"], ["logits"], keepdims=0),
    ]
    graph = helper.make_graph(
        nodes,
        "word_scores",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["n", "len"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["n", "len"]),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", outputs])],
        initializer=[
            numpy_helper.from_array(table, "table"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), "axis2"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _tokenizer() -> bytes:
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_padding(pad_id=1, pad_token="[PAD]")
    return tok.to_str().encode()


def _config(multi_label: bool = False) -> bytes:
    body: dict = {"id2label": {"0": "NEGATIVE", "1": "POSITIVE"}}
    if multi_label:
        body["problem_type"] = "multi_label_classification"
    return json.dumps(body).encode()


def _write_model(root, multi_label: bool = False):
    (root / "onnx").mkdir(parents=True, exist_ok=True)
    (root / "onnx" / "model.onnx").write_bytes(_graph())
    (root / "onnx" / "tokenizer.json").write_bytes(_tokenizer())
    (root / "onnx" / "config.json").write_bytes(_config(multi_label))
    # A second, different config at the root, as real repositories keep.
    (root / "config.json").write_bytes(b'{"id2label": {"0": "wrong", "1": "wrong"}}')
    return find_files(
        root, ["config.json", "onnx/model.onnx", "onnx/tokenizer.json", "onnx/config.json"]
    )


def _package(tmp_path, multi_label: bool = False):
    files = _write_model(tmp_path / "import", multi_label)
    return build_package(
        files,
        tmp_path / "pkg" / "model.onnx.zip",
        text_column="review",
        positive_index=1,
        labels=["NEGATIVE", "POSITIVE"],
        provenance={"ref": "acme/words"},
    )


def test_the_package_scores_text_and_prefers_the_config_beside_the_graph(tmp_path):
    files = _write_model(tmp_path / "import")
    assert files.config == tmp_path / "import" / "onnx" / "config.json"

    model = load_package(_package(tmp_path), tmp_path / "cache")
    frame = pd.DataFrame({"review": ["great film", "awful film", "the film", None]})
    p = model.predict_proba(frame)[:, 1]
    assert p[0] > 0.9 and p[1] < 0.1
    assert p[2] == pytest.approx(0.5) and p[3] == pytest.approx(0.5)
    assert model.predict(frame).tolist()[:2] == [1, 0]


def test_a_multi_label_head_uses_its_own_sigmoid(tmp_path):
    model = load_package(_package(tmp_path, multi_label=True), tmp_path / "cache")
    # sigmoid(3) for "great", not a softmax against the other output.
    p = model.predict_proba(pd.DataFrame({"review": ["great"]}))[0, 1]
    assert p == pytest.approx(1 / (1 + np.exp(-3)), rel=1e-5)


def test_a_member_swapped_after_packaging_is_refused(tmp_path):
    load_package(_package(tmp_path), tmp_path / "cache")
    unpacked = next((tmp_path / "cache").iterdir())
    (unpacked / "tokenizer.json").write_bytes(_tokenizer() + b" ")
    with pytest.raises(OnnxPackageError, match="does not match"):
        OnnxTextClassifier(unpacked)


def test_the_package_holds_four_data_files_and_its_provenance(tmp_path):
    pkg = _package(tmp_path)
    load_package(pkg, tmp_path / "cache")
    unpacked = next((tmp_path / "cache").iterdir())
    manifest = json.loads((unpacked / "assay_package.json").read_text())
    with zipfile.ZipFile(pkg) as archive:
        assert sorted(archive.namelist()) == [
            "assay_package.json",
            "config.json",
            "model.onnx",
            "tokenizer.json",
        ]
    assert manifest["provenance"] == {"ref": "acme/words"}


# --------------------------------------------------------------------------- #
# Through the API
# --------------------------------------------------------------------------- #
REVIEWS_POS = ["great film", "love the film", "good film", "great great", "love it good"]
REVIEWS_NEG = ["awful film", "bad film", "hate the film", "awful awful", "bad bad hate"]


def _repo():
    return {
        "acme/words": {
            "info": {"tags": ["license:apache-2.0"], "pipeline_tag": "text-classification"},
            "files": {
                "onnx/model.onnx": _graph(),
                "onnx/tokenizer.json": _tokenizer(),
                "onnx/config.json": _config(),
                "pytorch_model.bin": b"\x80\x04pickle",
            },
        }
    }


def _reviews(flip: bool = False) -> str:
    rows = [(t, 1) for t in REVIEWS_POS] + [(t, 0) for t in REVIEWS_NEG]
    frame = pd.DataFrame(rows * 30, columns=["review", "stars_high"])
    if flip:
        frame["stars_high"] = 1 - frame["stars_high"]
    return (
        get_dataset_registry()
        .register_frame(frame, dataset_name="reviews", filename="reviews.csv", use_dvc=False)
        .version
    )


def _import(client) -> str:
    _install_hf(_repo())
    reply = client.post(
        "/api/v1/hub/imports",
        json={"source": "huggingface", "kind": "model", "ref": "acme/words"},
    )
    assert reply.status_code == 202, reply.text
    import_id = reply.json()["import"]["id"]
    record = client.get(f"/api/v1/hub/imports/{import_id}").json()
    assert record["status"] == "done", record
    assert "pytorch_model.bin" in json.dumps(record["refused"])
    return import_id


def _evaluate(client, import_id: str, dataset: str, name: str = "words-sentiment", **extra):
    reply = client.post(
        f"/api/v1/hub/imports/{import_id}/evaluate",
        json={
            **extra,
            "model_name": name,
            "dataset_version": dataset,
            "text_column": "review",
            "target": "stars_high",
            "positive_label": "1",
            "model_label": "POSITIVE",
            "display_labels": ["negative", "positive"],
            "sample": 200,
        },
    )
    assert reply.status_code == 202, reply.text
    job = client.get(f"/api/v1/jobs/{reply.json()['job_id']}").json()
    assert job["status"] == "succeeded", job
    return job["result"]


def test_an_imported_text_model_is_evaluated_gated_hallmarked_and_served(hub):
    import_id = _import(hub)
    result = _evaluate(hub, import_id, _reviews())
    assert result["rows"] == 200
    assert result["metrics"]["accuracy"] == 1.0
    assert result["promotion"]["final_stage"] == "Staging", result

    version = hub.get("/api/v1/models/words-sentiment/versions/1").json()
    assert version["artifact_uri"].endswith("model.onnx.zip")
    assert version["params"]["pretrained"] is True
    assert version["params"]["import_id"] == import_id

    reply = hub.post(
        "/api/v1/models/words-sentiment/versions/1/approve",
        json={"target_stage": "Production", "comment": "test"},
    )
    assert reply.status_code == 200, reply.text
    reply = hub.post(
        "/api/v1/deployments",
        json={"model_name": "words-sentiment", "model_version": 1, "strategy": "blue_green"},
    )
    assert reply.status_code == 202, reply.text
    hallmark = reply.json()["hallmark_id"]

    scored = hub.post(
        "/api/v1/models/words-sentiment/predict", json={"features": {"review": "awful film"}}
    ).json()
    assert scored["prediction_label"] == "negative", scored
    assert scored["probability"] < 0.1
    assert scored["hallmark_id"] == hallmark


def test_a_second_version_is_compared_on_the_recorded_evaluation_sample(hub):
    import_id = _import(hub)
    dataset = _reviews()
    _evaluate(hub, import_id, dataset)
    hub.post(
        "/api/v1/models/words-sentiment/versions/1/approve",
        json={"target_stage": "Production", "comment": "test"},
    )
    # Not the whole dataset rebuilt as a training split: the 200 sampled rows.
    second = _evaluate(hub, import_id, dataset)
    assert second["model_version"] == 2
    assert second["promotion"]["comparison_basis"] == "shared_holdout", second
    assert second["promotion"]["holdout_rows"] == 200


def test_a_text_model_that_fails_on_the_data_is_refused_by_the_gate(hub):
    import_id = _import(hub)
    result = _evaluate(hub, import_id, _reviews(flip=True), name="words-flipped")
    assert result["promotion"]["promoted"] is False
    assert "f1" in result["promotion"]["failed_checks"]
    assert hub.get("/api/v1/models/words-flipped/versions/1").json()["stage"] != "Staging"


def test_evaluation_requests_that_cannot_work_are_refused_before_queueing(hub):
    import_id = _import(hub)
    dataset = _reviews()
    reply = hub.post(
        f"/api/v1/hub/imports/{import_id}/evaluate",
        json={
            "model_name": "words-x",
            "dataset_version": dataset,
            "text_column": "body",
            "target": "stars_high",
            "positive_label": "1",
        },
    )
    assert reply.status_code == 422
    assert reply.json()["error"]["details"]["missing"] == ["body"]


@pytest.fixture
def hub(api_client):
    from assay.hub.sources import set_source

    yield api_client
    set_source("huggingface", None)


def test_a_downloaded_package_verifies_offline_and_a_tampered_one_does_not(hub, tmp_path):
    import io
    import subprocess
    import sys

    import_id = _import(hub)
    _evaluate(hub, import_id, _reviews())
    hub.post(
        "/api/v1/models/words-sentiment/versions/1/approve",
        json={"target_stage": "Production", "comment": "test"},
    )
    reply = hub.get("/api/v1/models/words-sentiment/versions/1/package")
    assert reply.status_code == 200, reply.text
    assert "words-sentiment-v1.zip" in reply.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
        archive.extractall(tmp_path / "pkg")
    card = (tmp_path / "pkg" / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Pretrained, imported from huggingface `acme/words`" in card

    def verify() -> subprocess.CompletedProcess:
        # -I: the package's own directory is not put on the import path.
        return subprocess.run(  # noqa: S603 - our own interpreter on our own file
            [sys.executable, "-I", str(tmp_path / "pkg" / "verify.py")],
            capture_output=True,
            text=True,
            timeout=60,
        )

    ok = verify()
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "VERIFIED: words-sentiment v1" in ok.stdout
    assert "(production)" in ok.stdout

    with (tmp_path / "pkg" / "model" / "model.onnx.zip").open("ab") as f:
        f.write(b"\0")
    bad = verify()
    assert bad.returncode == 1
    assert "does not hash to its artifact record" in bad.stdout


def test_a_version_without_an_artifact_record_cannot_be_packaged(hub):
    reply = hub.get("/api/v1/models/no-such-model/versions/1/package")
    assert reply.status_code in (404, 409)


def _weak_reviews() -> str:
    """Positives that only lean positive: "good" once among neutral words, so
    a 0.5 cut-off is fine but the scores sit low; each text is unique."""
    rows = [(f"the film good {i}", 1) for i in range(150)]
    rows += [(f"the film {i}", 0) for i in range(150)]
    rows += [(f"bad film {i}", 0) for i in range(150)]
    frame = pd.DataFrame(rows, columns=["review", "stars_high"])
    return (
        get_dataset_registry()
        .register_frame(frame, dataset_name="weak", filename="weak.csv", use_dvc=False)
        .version
    )


def test_a_threshold_is_chosen_on_rows_the_evaluation_never_sees(hub):
    import_id = _import(hub)
    result = _evaluate(hub, import_id, _weak_reviews(), name="words-cal", calibration=150)
    # "the film {i}" scores exactly 0.5, so 0.5 counts it positive; the
    # calibration rows move the cut-off above it.
    assert result["threshold"] > 0.5, result
    assert result["metrics"]["f1"] == 1.0
    version = hub.get("/api/v1/models/words-cal/versions/1").json()
    assert version["params"]["threshold"] == result["threshold"]
    assert "chosen for F1 on 150 other rows" in version["description"]

    from assay.hub.evaluate import EvaluationRequest, calibration_sample, evaluation_sample

    request = EvaluationRequest.model_validate(
        {
            "model_name": "words-cal",
            "dataset_version": version["dataset_version"],
            "text_column": "review",
            "target": "stars_high",
            "positive_label": "1",
            "sample": 200,
            "calibration": 150,
        }
    )
    x_eval, *_ = evaluation_sample(
        request.dataset_version, "review", "stars_high", "1", 200, request.seed
    )
    x_cal, _ = calibration_sample(request, exclude=x_eval.index)
    assert not set(x_eval["review"]) & set(x_cal["review"])


def test_calibration_refuses_when_only_copies_of_evaluation_rows_remain(hub):
    import_id = _import(hub)
    # Every text in _reviews() repeats, so every remaining row copies one the
    # evaluation scores: nothing is left to calibrate on.
    reply = hub.post(
        f"/api/v1/hub/imports/{import_id}/evaluate",
        json={
            "model_name": "words-dup",
            "dataset_version": _reviews(),
            "text_column": "review",
            "target": "stars_high",
            "positive_label": "1",
            "sample": 200,
            "calibration": 100,
        },
    )
    job = hub.get(f"/api/v1/jobs/{reply.json()['job_id']}").json()
    assert job["status"] == "failed"
    assert "too few rows outside the evaluation sample" in job["error"]
