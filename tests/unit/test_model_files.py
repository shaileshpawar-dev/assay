"""B15: a model file loads only if its bytes hash to its artifact record.

The check runs before the file is deserialised, so a file swapped behind a
hallmark never runs -- not even its unpickling.
"""

from __future__ import annotations

import joblib
import pytest

from assay.core.exceptions import ModelFileMismatchError
from assay.deployment.model_cache import ModelCache
from assay.registry.artifacts import ArtifactRepository, record_model_version

MODEL = "churn_model"


@pytest.fixture
def model_file(registry, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"weights": [1, 2, 3]}, path)
    version = registry.register(name=MODEL, artifact_uri=path.as_uri(), metrics={})
    return version, path


def _cache(registry, settings) -> ModelCache:
    return ModelCache(registry=registry, settings=settings)


def test_a_file_that_hashes_to_its_record_loads(registry, settings, model_file):
    version, path = model_file
    assert record_model_version(version, path) is not None
    loaded = _cache(registry, settings).get(MODEL, version.version)
    assert loaded.pipeline == {"weights": [1, 2, 3]}


def test_a_swapped_file_is_refused_before_it_is_deserialised(
    registry, settings, model_file, monkeypatch
):
    version, path = model_file
    record_model_version(version, path)
    joblib.dump({"weights": "something else entirely"}, path)

    unpickled: list[object] = []
    monkeypatch.setattr(joblib, "load", lambda *a, **k: unpickled.append(a) or {})
    with pytest.raises(ModelFileMismatchError, match="does not hash to the SHA-256"):
        _cache(registry, settings).get(MODEL, version.version)
    assert unpickled == []


def test_an_edited_record_refuses_the_file_too(registry, settings, model_file, db):
    """Rewriting the record's hash to match a swapped file breaks its digest."""
    version, path = model_file
    record = record_model_version(version, path)
    assert record is not None
    joblib.dump({"weights": "swapped"}, path)
    from assay.core.digest import file_sha256

    db.execute(
        "UPDATE artifacts SET content = REPLACE(content, ?, ?) WHERE id = ?",
        (record.content["artifact_sha256"], file_sha256(path), record.id),
    )
    assert not ArtifactRepository(db).find("model", MODEL, version.version).verify()
    with pytest.raises(ModelFileMismatchError, match="no longer matches its digest"):
        _cache(registry, settings).get(MODEL, version.version)


def test_a_version_with_no_record_still_loads_for_evaluation(registry, settings, model_file):
    """Nothing serves it -- it has no hallmark -- but the holdout comparison may
    still score it."""
    version, _ = model_file
    assert _cache(registry, settings).get(MODEL, version.version).pipeline == {
        "weights": [1, 2, 3]
    }
