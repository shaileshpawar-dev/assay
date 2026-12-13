"""The FMOps -> Assay rename keeps existing deployments working for one phase.

Two things carried the old name into the outside world: environment variables
(``FMOPS_*``) and MLflow tag keys (``fmops.*``). Both are still read, and the
new names always win where both exist.
"""

from __future__ import annotations

from types import SimpleNamespace

from assay.core.config import migrate_legacy_env
from assay.registry.mlflow_registry import _tags


def test_legacy_env_variables_are_copied_to_the_new_prefix():
    env = {"FMOPS_ENV": "production", "FMOPS_DRIFT__THRESHOLD": "0.33", "PATH": "/bin"}
    copied = migrate_legacy_env(env)
    assert sorted(copied) == ["ASSAY_DRIFT__THRESHOLD", "ASSAY_ENV"]
    assert env["ASSAY_ENV"] == "production"
    assert env["ASSAY_DRIFT__THRESHOLD"] == "0.33"


def test_an_explicit_new_name_always_wins():
    env = {"FMOPS_LOG_LEVEL": "DEBUG", "ASSAY_LOG_LEVEL": "INFO"}
    assert migrate_legacy_env(env) == []
    assert env["ASSAY_LOG_LEVEL"] == "INFO"


def test_nothing_to_migrate_is_silent():
    env = {"ASSAY_ENV": "test"}
    assert migrate_legacy_env(env) == []
    assert env == {"ASSAY_ENV": "test"}


def test_legacy_mlflow_tags_read_under_their_new_names():
    version = SimpleNamespace(
        tags={
            "fmops.stage": "Production",
            "fmops.transition.0": "{}",
            "assay.status": "approved",
            "team": "search",
        }
    )
    tags = _tags(version)
    assert tags["assay.stage"] == "Production"
    assert tags["assay.transition.0"] == "{}"
    assert tags["assay.status"] == "approved"
    assert tags["team"] == "search"
    assert not any(k.startswith("fmops.") for k in tags)


def test_a_new_tag_wins_over_its_legacy_twin():
    version = SimpleNamespace(tags={"fmops.stage": "Staging", "assay.stage": "Production"})
    assert _tags(version) == {"assay.stage": "Production"}
