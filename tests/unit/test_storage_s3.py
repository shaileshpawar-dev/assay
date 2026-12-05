"""The S3 artifact store, run against moto's in-process S3.

The AWS deployment will keep every trained model in S3, so this path is
exercised here rather than asserted about: each call goes through boto3 to an
S3 API that behaves like the real one, with no server, no network and no real
credentials. (Locally this used to need MinIO, whose images are no longer
published.)
"""

from __future__ import annotations

import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from assay.core.exceptions import ProviderUnavailableError
from assay.core.storage import (
    LocalArtifactStore,
    S3ArtifactStore,
    build_artifact_store,
    resolve_uri_to_local,
)

BUCKET = "assay-test-artifacts"
REGION = "us-east-1"
PREFIX = "assay/test"


@pytest.fixture
def s3(monkeypatch):
    """A mocked S3 holding one bucket.

    Fake credentials keep botocore from ever looking for real ones, and any
    endpoint override is removed so nothing can reach a real server.
    """
    for name, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": REGION,
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("AWS_PROFILE", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"):
        monkeypatch.delenv(name, raising=False)
    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(Bucket=BUCKET)
        yield client


@pytest.fixture
def store(s3):
    return S3ArtifactStore(bucket=BUCKET, prefix=PREFIX, region=REGION)


def _with_aws(settings, **aws):
    return settings.model_copy(update={"aws": settings.aws.model_copy(update=aws)})


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
def test_bytes_and_text_round_trip_under_the_prefix(store, s3):
    uri = store.put_bytes("models/m/1/model.bin", b"\x00\x01\xff")

    assert uri == f"s3://{BUCKET}/{PREFIX}/models/m/1/model.bin"
    assert store.get_bytes("models/m/1/model.bin") == b"\x00\x01\xff"
    s3.head_object(Bucket=BUCKET, Key=f"{PREFIX}/models/m/1/model.bin")  # really stored there

    store.put_text("notes.txt", "精度 0.91 — ok")
    assert store.get_text("notes.txt") == "精度 0.91 — ok"


def test_files_round_trip_and_the_destination_folder_is_created(store, tmp_path):
    source = tmp_path / "model.joblib"
    source.write_bytes(b"pretend this is a model" * 100)

    store.put_file("models/m/run1/model.joblib", source)
    copy = store.get_file(
        "models/m/run1/model.joblib", tmp_path / "deep" / "er" / "copy.joblib"
    )

    assert copy.read_bytes() == source.read_bytes()


def test_exists_and_delete(store):
    store.put_bytes("a.txt", b"a")
    assert store.exists("a.txt")
    assert not store.exists("b.txt")

    store.delete("a.txt")
    assert not store.exists("a.txt")


def test_list_strips_the_prefix_and_reads_past_one_page(store, s3):
    # S3 returns at most 1,000 keys per call, so 1,005 forces a second page.
    for i in range(1005):
        s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/batch/{i:04d}.json", Body=b"{}")
    store.put_bytes("other/x.json", b"{}")

    batch = store.list("batch/")
    assert len(batch) == 1005
    assert batch[0] == "batch/0000.json" and batch[-1] == "batch/1004.json"
    assert len(store.list()) == 1006


def test_a_missing_artifact_is_file_not_found(store, tmp_path):
    with pytest.raises(FileNotFoundError):
        store.get_bytes("nope.bin")
    with pytest.raises(FileNotFoundError):
        store.get_file("nope.bin", tmp_path / "nope.bin")


def test_a_missing_bucket_is_a_provider_error_not_a_silent_miss(s3):
    gone = S3ArtifactStore(bucket="no-such-bucket", prefix=PREFIX, region=REGION)

    with pytest.raises(ProviderUnavailableError):
        gone.put_bytes("a.txt", b"a")
    with pytest.raises(ProviderUnavailableError):
        gone.list()
    assert not gone.exists("a.txt")


def test_an_s3_uri_resolves_to_a_downloaded_file(store, tmp_path):
    uri = store.put_bytes("models/m/1/model.joblib", b"weights")

    local = resolve_uri_to_local(uri, tmp_path / "model.joblib")

    assert local.read_bytes() == b"weights"


# --------------------------------------------------------------------------- #
# Choosing the store
# --------------------------------------------------------------------------- #
def test_s3_is_chosen_only_when_aws_is_enabled_with_a_bucket(settings):
    chosen = build_artifact_store(
        _with_aws(settings, enabled=True, s3_bucket=BUCKET, s3_prefix=PREFIX)
    )
    assert isinstance(chosen, S3ArtifactStore)
    assert (chosen.bucket, chosen.prefix) == (BUCKET, PREFIX)

    no_bucket = _with_aws(settings, enabled=True, s3_bucket="")
    disabled = _with_aws(settings, enabled=False, s3_bucket=BUCKET)
    assert isinstance(build_artifact_store(no_bucket), LocalArtifactStore)
    assert isinstance(build_artifact_store(disabled), LocalArtifactStore)


# --------------------------------------------------------------------------- #
# End to end: training writes to S3, serving loads from S3
# --------------------------------------------------------------------------- #
def _toy_frame(n: int = 600, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(0, 1, n), rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * x1 - x2)))).astype(int)
    return pd.DataFrame(
        {"row_id": [f"{seed}-{i}" for i in range(n)], "x1": x1, "x2": x2, "y": y}
    )


def test_a_trained_model_is_persisted_to_s3_and_loads_back(
    settings, registry, tmp_path, monkeypatch, s3
):
    import assay.data.versioning as versioning
    from assay.data.contract import contract_for_target
    from assay.schemas.model import TrainingRequest
    from assay.training.train import load_model, train_model

    datasets = versioning.DatasetRegistry(settings)
    datasets.manifest_path = tmp_path / "versions.json"
    monkeypatch.setattr(versioning, "_REGISTRY", datasets)

    frame = _toy_frame()
    record = datasets.register_frame(frame, dataset_name="s3toy", filename="s3toy.csv")
    run_settings = _with_aws(
        contract_for_target(frame, "y", settings=settings),
        enabled=True,
        s3_bucket=BUCKET,
        s3_prefix=PREFIX,
        region=REGION,
    )
    result = train_model(
        TrainingRequest(
            model_name="s3_toy_model",
            dataset_version=record.version,
            algorithm="logistic_regression",
            tune=False,
        ),
        settings=run_settings,
        registry=registry,
    )

    version = registry.get("s3_toy_model", result.registered_version)
    assert version.artifact_uri == result.artifact_uri
    assert version.artifact_uri.startswith(f"s3://{BUCKET}/{PREFIX}/models/s3_toy_model/")
    listed = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{PREFIX}/models/s3_toy_model/")
    names = {item["Key"].rsplit("/", 1)[-1] for item in listed["Contents"]}
    assert {"model.joblib", "metadata.json"} <= names

    pipeline = load_model(version.artifact_uri)
    scores = pipeline.predict_proba(frame.drop(columns=["y"]).head(5))
    assert scores.shape == (5, 2)


def test_loading_one_model_from_s3_never_overwrites_another_models_copy(
    settings, store, monkeypatch
):
    # Every model's artifact is called model.joblib, so downloads must be cached
    # per URI: with one shared file, two models loaded at once can swap weights.
    from pathlib import Path

    from assay.training.train import load_model

    loaded_from: list[Path] = []

    def fake_load(path):
        loaded_from.append(Path(path))
        return Path(path).read_bytes()

    monkeypatch.setattr("assay.training.train.joblib.load", fake_load)
    first = store.put_bytes("models/a/run1/model.joblib", b"model A")
    second = store.put_bytes("models/b/run1/model.joblib", b"model B")

    assert load_model(first) == b"model A"
    assert load_model(second) == b"model B"
    assert loaded_from[0] != loaded_from[1]
    assert loaded_from[0].read_bytes() == b"model A"
