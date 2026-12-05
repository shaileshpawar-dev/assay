"""The artifact registry end to end (docs/artifacts.md).

Training and upload record each new model version with the digest of its file
and signature; the API lists every kind side by side, and model versions that
predate digests as pending.
"""

from __future__ import annotations

import hashlib

import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from assay.core.digest import file_sha256, model_digest

pytestmark = [pytest.mark.integration]


@pytest.fixture
def model_bytes(tmp_path) -> bytes:
    path = tmp_path / "small_model.joblib"
    joblib.dump(LogisticRegression(), path)
    return path.read_bytes()


def _upload(client, name: str, payload: bytes):
    response = client.post(
        f"/api/v1/models/{name}/upload",
        content=payload,
        headers={"X-File-Name": "small_model.joblib"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_an_uploaded_version_is_recorded_with_the_digest_of_its_bytes(api_client, model_bytes):
    version = _upload(api_client, "uploaded-model", model_bytes)

    body = api_client.get(
        f"/api/v1/artifacts/model/uploaded-model/versions/{version['version']}"
    ).json()

    assert body["status"] == "recorded"
    assert body["content"]["artifact_sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert body["digest"] == model_digest(
        body["content"]["artifact_sha256"], body["content"]["signature"]
    )
    assert body["storage_uri"] == version["artifact_uri"]
    assert body["metadata"]["algorithm"] == "uploaded"


def test_recording_a_digest_is_audited(api_client, model_bytes):
    from assay.core.audit import get_audit_log

    _upload(api_client, "audited-model", model_bytes)

    [entry] = get_audit_log().recent(action="artifact.record")
    assert entry["resource_id"] == "audited-model:1"
    assert entry["detail"]["digest"].startswith("sha256:")


def test_a_trained_version_is_recorded_with_the_digest_of_its_file(
    clean_singletons, settings, registry, valid_frame, tmp_path, monkeypatch
):
    import assay.data.versioning as versioning
    from assay.data.versioning import DatasetRegistry
    from assay.registry.artifacts import ArtifactRepository
    from assay.schemas.model import TrainingRequest
    from assay.training.train import train_model

    datasets = DatasetRegistry(settings)
    datasets.manifest_path = tmp_path / "versions.json"
    monkeypatch.setattr(versioning, "_REGISTRY", datasets)
    path = tmp_path / "train.csv"
    valid_frame.to_csv(path, index=False)
    dataset = datasets.register(path, use_dvc=False, description="digest test")

    result = train_model(
        TrainingRequest(dataset_version=dataset.version, tune=False, model_name="digested"),
        registry=registry,
    )

    assert result.registered_version is not None
    record = ArtifactRepository().get("model", "digested", result.registered_version)
    model_version = registry.get("digested", result.registered_version)
    assert record.content["artifact_sha256"] == file_sha256(result.model_path)
    assert record.content["signature"] == model_version.signature
    assert record.metadata["run_id"] == result.run_id
    assert record.metadata["dataset_version"] == dataset.version


def test_models_and_prompts_list_side_by_side(api_client, model_bytes):
    from assay.registry.artifacts import ArtifactRepository

    _upload(api_client, "side-model", model_bytes)
    ArtifactRepository().register("prompt", "side-prompt", {"template": "Hi {{ name }}"})

    listing = api_client.get("/api/v1/artifacts").json()

    assert listing["kinds"] == {"model": 1, "prompt": 1}
    assert listing["pending"] == 0
    assert [(a["kind"], a["name"], a["version"]) for a in listing["artifacts"]] == [
        ("model", "side-model", 1),
        ("prompt", "side-prompt", 1),
    ]
    assert all(a["digest"].startswith("sha256:") for a in listing["artifacts"])

    only_prompts = api_client.get("/api/v1/artifacts", params={"kind": "prompt"}).json()
    assert [a["name"] for a in only_prompts["artifacts"]] == ["side-prompt"]


def test_a_version_from_before_digests_is_pending(api_client, model_bytes, tmp_path):
    from assay.registry.factory import get_registry

    path = tmp_path / "legacy.joblib"
    path.write_bytes(model_bytes)
    get_registry().register(name="legacy-model", artifact_uri=path.as_uri())  # no digest

    listing = api_client.get("/api/v1/artifacts").json()
    [entry] = listing["artifacts"]
    assert (entry["name"], entry["status"], entry["digest"]) == (
        "legacy-model",
        "pending",
        None,
    )
    assert listing["pending"] == 1

    versions = api_client.get("/api/v1/artifacts/model/legacy-model/versions").json()
    assert [(v["version"], v["status"]) for v in versions["versions"]] == [(1, "pending")]
    one = api_client.get("/api/v1/artifacts/model/legacy-model/versions/1").json()
    assert (one["digest"], one["content"]) == (None, None)


@pytest.mark.parametrize(
    ("path", "status", "code"),
    [
        ("/api/v1/artifacts?kind=hallmark", 422, "artifact_invalid"),
        ("/api/v1/artifacts/hallmark/x/versions", 422, "artifact_invalid"),
        ("/api/v1/artifacts/prompt/missing/versions", 404, "artifact_not_found"),
        ("/api/v1/artifacts/prompt/missing/versions/1", 404, "artifact_not_found"),
        ("/api/v1/artifacts/model/missing/versions/1", 404, "model_not_found"),
    ],
)
def test_unknown_kinds_and_missing_versions(api_client, path, status, code):
    response = api_client.get(path)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_backfill_cli_digests_pending_versions(clean_singletons, settings, registry, tmp_path):
    from assay.cli import main
    from assay.registry.artifacts import ArtifactRepository

    path = tmp_path / "old.joblib"
    path.write_bytes(b"legacy weights")
    registry.register(name="old-model", artifact_uri=path.as_uri())
    gone = tmp_path / "gone.joblib"
    registry.register(name="old-model", artifact_uri=gone.as_uri())  # file never existed

    assert main(["artifacts", "backfill"]) == 0  # unreadable files are reported only

    repo = ArtifactRepository()
    assert repo.get("model", "old-model", 1).content["artifact_sha256"] == (
        hashlib.sha256(b"legacy weights").hexdigest()
    )
    assert repo.find("model", "old-model", 2) is None

    path.write_bytes(b"swapped weights")
    assert main(["artifacts", "backfill", "--verify"]) == 1  # a changed file is a conflict
