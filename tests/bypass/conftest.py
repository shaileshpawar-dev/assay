"""Fixtures for the bypass matrix: a model serving through its route, and a
prompt route serving under its hallmark."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from tests.bypass.support import (
    GOLDEN,
    PROMPT_ROUTE,
    Upstream,
    model_hallmark,
    prompt_hallmark,
    register_prompt,
)


@pytest.fixture
def trained(api_client, registry, settings, valid_frame, tmp_path):
    """A trained model with its artifact record, and no hallmark yet."""
    import assay.data.versioning as versioning
    from assay.data.versioning import DatasetRegistry
    from assay.registry.context import endpoint_for
    from assay.schemas.model import TrainingRequest
    from assay.training.train import train_model

    path = tmp_path / "train.csv"
    valid_frame.to_csv(path, index=False)
    datasets = DatasetRegistry(settings)
    datasets.manifest_path = tmp_path / "versions.json"
    record = datasets.register(path, use_dvc=False)
    versioning._REGISTRY = datasets
    try:
        result = train_model(
            TrainingRequest(dataset_version=record.version, tune=False), registry=registry
        )
        name = settings.tracking.registered_model_name
        yield SimpleNamespace(
            client=api_client,
            registry=registry,
            settings=settings,
            name=name,
            version=result.registered_version,
            route=endpoint_for(name, settings),
            dataset_version=record.version,
        )
    finally:
        versioning._REGISTRY = None


@pytest.fixture
def served(trained):
    """The trained model, promoted through its route under a production hallmark."""
    hallmark = model_hallmark(trained.name, trained.version)
    response = trained.client.post(
        f"/api/v1/routes/{trained.route}/promote",
        json={"hallmark_id": hallmark.id, "strategy": "direct"},
    )
    assert response.status_code == 202, response.text
    assert response.json()["job"]["status"] == "succeeded", response.json()["job"]
    trained.hallmark = hallmark
    return trained


@pytest.fixture
def prompt_route(db, clean_singletons):
    """A prompt version serving its route under a production hallmark, with an
    invoke service whose upstream answers in-process."""
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact
    from assay.release.invoke import InvokeService
    from assay.release.promotion import PromptRoutes

    repo = ArtifactRepository(db)
    register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    hallmark = prompt_hallmark(register_prompt(repo).version)
    PromptRoutes().promote(PROMPT_ROUTE, hallmark, actor="carol")
    upstream = Upstream()
    return SimpleNamespace(
        repo=repo,
        hallmark=hallmark,
        upstream=upstream,
        invoker=InvokeService(transport=httpx.MockTransport(upstream)),
    )
