"""The artifact repository: immutable, content-addressed records (docs/artifacts.md).

Covers registration and idempotency, model versions mirrored from the model
registry, the registry view that lists every kind side by side, and the
backfill of model versions that predate digests.
"""

from __future__ import annotations

import hashlib
import inspect
import sqlite3

import pytest
from pydantic import ValidationError

import assay.registry.artifacts as artifacts_module
from assay.core.db import SCHEMA_STATEMENTS, SCHEMA_VERSION, Database
from assay.core.digest import digest_json, model_digest
from assay.core.exceptions import ArtifactConflictError, ArtifactError, ArtifactNotFoundError
from assay.registry.artifacts import (
    REPOSITORY_SQL,
    ArtifactKind,
    ArtifactRepository,
    backfill_models,
    record_model_version,
    registry_view,
    version_entries,
)

PROMPT = {
    "template": "Summarise this ticket: {{ ticket }}",
    "parameters": {"temperature": 0},
    "target_route": "llm/summary",
}
SHA = "a" * 64


@pytest.fixture
def repo(db):
    return ArtifactRepository(db)


def _register(registry, tmp_path, payload: bytes = b"weights", name: str = "loan", **kwargs):
    """A model version registered the way training does, with a real file."""
    path = tmp_path / f"{name}-{hashlib.sha256(payload).hexdigest()[:8]}.joblib"
    path.write_bytes(payload)
    model_version = registry.register(
        name=name, artifact_uri=path.as_uri(), algorithm="logistic_regression", **kwargs
    )
    return model_version, path


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_a_new_name_starts_at_version_one_with_its_digest(repo):
    record, created = repo.register("prompt", "summary", PROMPT, author="alice")
    assert created
    assert (record.kind, record.name, record.version) == (ArtifactKind.PROMPT, "summary", 1)
    assert record.digest == digest_json("prompt", PROMPT)
    assert record.author == "alice"
    assert record.verify()
    assert repo.get("prompt", "summary", 1) == record


def test_unchanged_content_returns_the_newest_version_instead_of_a_duplicate(repo):
    first, _ = repo.register("prompt", "summary", PROMPT, metadata={"note": "first"})
    # Same content, keys in another order, different metadata and author.
    reordered = dict(reversed(list(PROMPT.items())))
    again, created = repo.register(
        "prompt", "summary", reordered, metadata={"note": "second"}, author="bob"
    )
    assert not created
    assert again == first
    assert len(repo.versions("prompt", "summary")) == 1


def test_changed_content_is_the_next_version(repo):
    first, _ = repo.register("prompt", "summary", PROMPT)
    changed, created = repo.register(
        "prompt", "summary", {**PROMPT, "parameters": {"temperature": 0.2}}
    )
    assert created
    assert changed.version == 2
    assert changed.digest != first.digest
    assert repo.latest("prompt", "summary") == changed


def test_reverting_to_earlier_content_is_a_new_version_not_a_rewrite(repo):
    first, _ = repo.register("prompt", "summary", PROMPT)
    repo.register("prompt", "summary", {**PROMPT, "target_route": "llm/other"})
    back, created = repo.register("prompt", "summary", PROMPT)
    assert created
    assert back.version == 3
    assert back.digest == first.digest
    assert [r.version for r in repo.with_digest(first.digest)] == [1, 3]


def test_the_same_name_in_two_kinds_is_two_artifacts(repo):
    prompt, _ = repo.register("prompt", "shared-name", {"x": 1})
    policy, _ = repo.register("policy", "shared-name", {"x": 1})
    assert prompt.version == policy.version == 1
    assert prompt.digest != policy.digest  # domains separate identical content


def test_the_repository_can_only_insert_and_read(repo):
    for sql in REPOSITORY_SQL:
        assert sql.split()[0].upper() in {"INSERT", "SELECT"}, sql
    source = inspect.getsource(artifacts_module).upper()
    assert "UPDATE ARTIFACTS" not in source
    assert "DELETE FROM ARTIFACTS" not in source

    record, _ = repo.register("prompt", "summary", PROMPT)
    with pytest.raises(ValidationError):
        record.version = 9  # type: ignore[misc]


def test_the_database_refuses_a_second_record_for_the_same_version(repo, db):
    repo.register("prompt", "summary", PROMPT)
    duplicate = ("other-id", "prompt", "summary", 1, "sha256:" + "0" * 64, "{}")
    rest = ("{}", None, "[]", None, "2026-01-01T00:00:00.000Z")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(artifacts_module.INSERT_SQL, (*duplicate, *rest))


def test_model_versions_are_not_registered_here(repo):
    with pytest.raises(ArtifactError, match="model registry"):
        repo.register("model", "loan", {"artifact_sha256": SHA, "signature": None})


@pytest.mark.parametrize(
    "name", ["ab", "Upper", "1st", "has space", "dots.in.name", "x" * 65, "", None]
)
def test_illegal_names_are_refused(repo, name):
    with pytest.raises(ArtifactError, match="artifact names"):
        repo.register("prompt", name, PROMPT)


def test_an_unknown_kind_is_refused_with_the_known_kinds(repo):
    with pytest.raises(ArtifactError, match="known kinds: model, prompt, golden_set"):
        repo.register("hallmark", "approval", {})


def test_content_without_a_canonical_form_is_refused_and_nothing_is_stored(repo):
    with pytest.raises(ArtifactError, match="canonical form"):
        repo.register("prompt", "summary", {**PROMPT, "parameters": {"top_p": float("nan")}})
    with pytest.raises(ArtifactError, match="must be an object"):
        repo.register("prompt", "summary", ["not", "an", "object"])  # type: ignore[arg-type]
    assert repo.latest("prompt", "summary") is None


def test_parents_are_digests_kept_sorted_and_unique(repo):
    prompt, _ = repo.register("prompt", "judge-prompt", PROMPT)
    policy, _ = repo.register("policy", "base", {"min_roc_auc": 0.7})
    judge, _ = repo.register(
        "judge",
        "grader",
        {"prompt": prompt.digest},
        parents=[policy.digest, prompt.digest, prompt.digest],
    )
    assert judge.parents == sorted({prompt.digest, policy.digest})

    with pytest.raises(ArtifactError, match="not a digest"):
        repo.register("judge", "grader-two", {"x": 1}, parents=["sha256:nothex"])
    with pytest.raises(ArtifactError, match="list of digests"):
        repo.register("judge", "grader-three", {"x": 1}, parents=prompt.digest)


def test_a_missing_version_is_not_found(repo):
    with pytest.raises(ArtifactNotFoundError):
        repo.get("prompt", "missing", 1)
    assert repo.find("prompt", "missing", 1) is None
    assert repo.latest("prompt", "missing") is None


def test_newest_lists_each_names_newest_version_with_its_count(repo):
    repo.register("prompt", "alpha", {"v": 1})
    repo.register("prompt", "alpha", {"v": 2})
    repo.register("policy", "beta", {"v": 1})
    newest = {(r.kind.value, r.name): (r.version, n) for r, n in repo.newest()}
    assert newest == {("prompt", "alpha"): (2, 2), ("policy", "beta"): (1, 1)}
    assert [r.name for r, _ in repo.newest("policy")] == ["beta"]


# --------------------------------------------------------------------------- #
# Model versions
# --------------------------------------------------------------------------- #
def test_a_model_version_is_recorded_under_its_registry_number(repo):
    signature = {"features": [{"name": "x1", "dtype": "float64"}]}
    record, created = repo.record_model(
        "loan", 7, artifact_sha256=SHA, signature=signature, storage_uri="file:///m.joblib"
    )
    assert created
    assert record.version == 7
    assert record.digest == model_digest(SHA, signature)
    assert record.verify()

    again, created = repo.record_model("loan", 7, artifact_sha256=SHA, signature=signature)
    assert not created
    assert again.id == record.id


def test_a_model_version_whose_content_changed_is_a_conflict(repo):
    original, _ = repo.record_model("loan", 1, artifact_sha256=SHA, signature=None)
    with pytest.raises(ArtifactConflictError, match="changed after it was recorded"):
        repo.record_model("loan", 1, artifact_sha256="b" * 64, signature=None)
    assert repo.get("model", "loan", 1) == original


@pytest.mark.parametrize("version", [0, -1, True])
def test_model_versions_are_positive_integers(repo, version):
    with pytest.raises(ArtifactError, match="positive integers"):
        repo.record_model("loan", version, artifact_sha256=SHA, signature=None)


def test_a_malformed_file_hash_is_refused(repo):
    with pytest.raises(ArtifactError, match="lowercase hex"):
        repo.record_model("loan", 1, artifact_sha256="XYZ", signature=None)


def test_a_registered_version_is_digested_from_its_file_and_signature(registry, db, tmp_path):
    signature = {"features": [{"name": "x1", "dtype": "float64"}]}
    model_version, path = _register(registry, tmp_path, b"weights-1", signature=signature)

    record = record_model_version(model_version, path, ArtifactRepository(db))

    assert record is not None
    assert record.digest == model_digest(hashlib.sha256(b"weights-1").hexdigest(), signature)
    assert record.storage_uri == model_version.artifact_uri
    assert record.metadata["algorithm"] == "logistic_regression"


def test_a_digest_failure_never_fails_the_registration(registry, db, tmp_path):
    model_version, path = _register(registry, tmp_path)
    path.unlink()

    assert record_model_version(model_version, path, ArtifactRepository(db)) is None
    [entry] = registry_view(ArtifactRepository(db), registry)
    assert (entry.status, entry.digest) == ("pending", None)


# --------------------------------------------------------------------------- #
# The registry view
# --------------------------------------------------------------------------- #
def test_models_and_other_kinds_list_side_by_side(registry, db, tmp_path):
    repo = ArtifactRepository(db)
    model_version, path = _register(registry, tmp_path)
    record_model_version(model_version, path, repo)
    repo.register("prompt", "summary", PROMPT)

    entries = registry_view(repo, registry)

    assert [(e.kind.value, e.name, e.version, e.status, e.versions) for e in entries] == [
        ("model", "loan", 1, "recorded", 1),
        ("prompt", "summary", 1, "recorded", 1),
    ]
    assert all(entry.digest for entry in entries)
    assert entries[0].detail["stage"] == "Development"
    assert [e.kind.value for e in registry_view(repo, registry, "prompt")] == ["prompt"]


def test_a_model_version_without_a_digest_is_listed_as_pending_not_hidden(
    registry, db, tmp_path
):
    repo = ArtifactRepository(db)
    first, first_path = _register(registry, tmp_path, b"one")
    record_model_version(first, first_path, repo)
    _register(registry, tmp_path, b"two")  # registered, never digested

    [entry] = registry_view(repo, registry, "model")
    assert (entry.version, entry.status, entry.digest, entry.versions) == (
        2,
        "pending",
        None,
        2,
    )
    versions = version_entries(repo, registry, "model", "loan")
    assert [(v.version, v.status) for v in versions] == [(1, "recorded"), (2, "pending")]


# --------------------------------------------------------------------------- #
# Backfill
# --------------------------------------------------------------------------- #
def test_backfill_digests_what_it_can_read_and_reports_the_rest(registry, db, tmp_path):
    repo = ArtifactRepository(db)
    _register(registry, tmp_path, b"kept")
    _, lost = _register(registry, tmp_path, b"lost")
    lost.unlink()

    report = backfill_models(repo, registry)

    assert report.recorded == ["loan:1"]
    assert [item["model"] for item in report.unreadable] == ["loan:2"]
    assert "no model file" in report.unreadable[0]["reason"]
    record = repo.get("model", "loan", 1)
    assert record.metadata["backfilled"] is True
    assert record.content["artifact_sha256"] == hashlib.sha256(b"kept").hexdigest()

    again = backfill_models(repo, registry)
    assert (again.recorded, again.skipped) == ([], ["loan:1"])


def test_a_dry_run_hashes_but_records_nothing(registry, db, tmp_path):
    repo = ArtifactRepository(db)
    _register(registry, tmp_path)

    report = backfill_models(repo, registry, dry_run=True)

    assert report.dry_run
    assert report.recorded == ["loan:1"]
    assert repo.find("model", "loan", 1) is None


def test_verify_reports_a_file_changed_after_it_was_digested(registry, db, tmp_path):
    repo = ArtifactRepository(db)
    model_version, path = _register(registry, tmp_path, b"original")
    record = record_model_version(model_version, path, repo)
    assert record is not None
    assert backfill_models(repo, registry, verify=True).verified == ["loan:1"]

    path.write_bytes(b"tampered")
    report = backfill_models(repo, registry, verify=True)

    assert [conflict["model"] for conflict in report.conflicts] == ["loan:1"]
    assert report.conflicts[0]["recorded"] == record.digest
    assert repo.get("model", "loan", 1).digest == record.digest  # never overwritten


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
def test_an_existing_database_gains_the_artifacts_table_on_open(tmp_path):
    path = tmp_path / "v2.db"
    conn = sqlite3.connect(path)
    for statement in SCHEMA_STATEMENTS:  # the schema as it stood before artifacts
        conn.execute(statement)
    conn.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '2')")
    conn.commit()
    conn.close()

    database = Database(path)
    try:
        repo = ArtifactRepository(database)
        record, _ = repo.register("policy", "upgraded", {"min_f1": 0.6})
        assert repo.get("policy", "upgraded", 1) == record
        version = database.scalar("SELECT value FROM schema_meta WHERE key = 'schema_version'")
        assert version == str(SCHEMA_VERSION) == "9"
        columns = {row[1] for row in database.query("PRAGMA table_info(gate_decisions)")}
        assert "policy" in columns  # v4: the policy each decision was made under
        columns = {row[1] for row in database.query("PRAGMA table_info(audit_log)")}
        assert {"seq", "prev_hash", "hash"} <= columns  # v5: the audit hash chain
        columns = {row[1] for row in database.query("PRAGMA table_info(llm_traces)")}
        assert {"hallmark_id", "ttft_ms"} <= columns  # v6: usage per hallmark
        assert "guardrail" in columns  # v7: what the guardrails did to each call
        columns = {row[1] for row in database.query("PRAGMA table_info(canary_runs)")}
        assert {"route", "status", "step_index", "revision"} <= columns  # v8: canary runs
    finally:
        database.close()
