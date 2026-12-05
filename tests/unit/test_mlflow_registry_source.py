"""Registering through an MLflow server, as the Compose stack does.

MLflow 2.9+ servers refuse a local path as a model-version source unless it lies
inside the artifact directory of the run it names. The Compose stack registers
every model through such a server, and the platform's artifacts are local
there, so `docker compose --profile bootstrap up bootstrap` failed at
registration. The version now points MLflow at the run's own copy, while the
platform keeps loading from its own artifact URI, recorded in a tag.
"""

from __future__ import annotations

from types import SimpleNamespace

from assay.registry.mlflow_registry import (
    ARTIFACT_URI_TAG,
    UPLOADS_EXPERIMENT,
    MLflowModelRegistry,
)

SERVER = "http://mlflow:5000"


class FakeMlflowClient:
    """Records what the adapter asks MLflow to do; enforces nothing itself."""

    def __init__(self) -> None:
        self.versions: list[SimpleNamespace] = []
        self.experiments: dict[str, str] = {}
        self.runs: list[dict] = []
        self.logged: list[tuple[str, str]] = []
        self.terminated: list[tuple[str, str]] = []

    def get_registered_model(self, name):
        return SimpleNamespace(name=name)

    def create_model_version(self, name, source, run_id, tags, description):
        version = SimpleNamespace(
            name=name,
            version=str(len(self.versions) + 1),
            source=source,
            run_id=run_id,
            tags=dict(tags),
            description=description,
            creation_timestamp=0,
            last_updated_timestamp=0,
        )
        self.versions.append(version)
        return version

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(metrics={}))

    def get_experiment_by_name(self, name):
        experiment_id = self.experiments.get(name)
        return SimpleNamespace(experiment_id=experiment_id) if experiment_id else None

    def create_experiment(self, name, artifact_location=None):
        self.experiments[name] = str(len(self.experiments) + 1)
        return self.experiments[name]

    def create_run(self, experiment_id, run_name=None, tags=None):
        run_id = f"run{len(self.runs) + 1}"
        self.runs.append({"id": run_id, "experiment": experiment_id, "tags": tags})
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id))

    def log_artifact(self, run_id, local_path):
        self.logged.append((run_id, local_path))

    def set_terminated(self, run_id, status="FINISHED"):
        self.terminated.append((run_id, status))


def _registry(settings, tracking_uri: str) -> MLflowModelRegistry:
    registry = object.__new__(MLflowModelRegistry)  # no real MLflow connection
    tracking = settings.tracking.model_copy(
        update={"tracking_uri": tracking_uri, "registry_uri": None}
    )
    registry.settings = settings.model_copy(update={"tracking": tracking})
    registry.client = FakeMlflowClient()
    return registry


def test_through_a_server_a_trained_version_points_at_its_run(settings, db):
    registry = _registry(settings, SERVER)
    local = "file:///app/artifacts/models/m/run-7/model.joblib"

    version = registry.register(name="m", artifact_uri=local, run_id="run-7")

    sent = registry.client.versions[0]
    assert (sent.source, sent.run_id) == ("runs:/run-7", "run-7")
    assert sent.tags[ARTIFACT_URI_TAG] == local
    assert version.artifact_uri == local  # serving still loads the platform's copy
    assert ARTIFACT_URI_TAG not in version.tags  # bookkeeping, not a user tag


def test_through_a_server_an_upload_gets_a_run_that_holds_its_file(settings, db, tmp_path):
    registry = _registry(settings, SERVER)
    model = tmp_path / "model.joblib"
    model.write_bytes(b"uploaded weights")

    version = registry.register(name="up", artifact_uri=model.as_uri())

    client = registry.client
    assert UPLOADS_EXPERIMENT in client.experiments
    assert client.logged == [("run1", str(model))]
    assert client.terminated == [("run1", "FINISHED")]
    assert (client.versions[0].source, client.versions[0].run_id) == ("runs:/run1", "run1")
    assert version.artifact_uri == model.as_uri()


def test_remote_artifacts_and_direct_stores_keep_their_own_source(settings, db):
    through_server = _registry(settings, SERVER)
    through_server.register(name="m", artifact_uri="s3://bucket/models/m/model.joblib")
    assert through_server.client.versions[0].source == "s3://bucket/models/m/model.joblib"

    # A store opened directly does not validate sources, so nothing changes.
    direct = _registry(settings, "sqlite:///mlflow.db")
    direct.register(name="m", artifact_uri="file:///tmp/model.joblib", run_id="r1")
    assert direct.client.versions[0].source == "file:///tmp/model.joblib"
    assert direct.client.runs == []


def test_versions_registered_before_the_tag_existed_load_from_their_source(settings):
    registry = _registry(settings, SERVER)
    old = SimpleNamespace(
        name="m",
        version="1",
        source="file:///app/artifacts/models/m/run-1/model.joblib",
        run_id=None,
        tags={},
        description="",
        creation_timestamp=0,
        last_updated_timestamp=0,
    )

    assert registry._to_model(old).artifact_uri == old.source
