"""The decision service (docs/hallmarks.md, Decisions).

Models keep the Phase 1 gate, check by check; prompts get structural checks.
Every request leaves a row. A policy that needs a person leaves the hallmark
pending, and approval re-runs the checks under separation of duties (I5).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from assay.core.audit import AuditLog
from assay.core.exceptions import (
    ApproverIsAuthorError,
    ApproverUnidentifiedError,
    ArtifactConflictError,
    ArtifactNotFoundError,
    EvidenceMissingError,
    HallmarkRefusedError,
    HallmarkStateError,
)
from assay.core.signing import Keyring
from assay.golden.sets import load_manifest
from assay.policy.active import GATE_POLICY
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.decisions import DecisionService, Facts, HallmarkRequest
from assay.release.dependencies import verify_fully
from assay.release.hallmarks import HallmarkStatus, HallmarkStore
from assay.schemas.common import ModelStage

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"

MODEL = "churn_model"
GOOD = {
    "f1": 0.81,
    "roc_auc": 0.86,
    "precision": 0.8,
    "recall": 0.8,
    "inference_latency_p95_ms": 4,
}
POOR = {**GOOD, "f1": 0.2, "roc_auc": 0.5}


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    return ArtifactRepository(db)


@pytest.fixture
def service(db, repo, registry, settings, tmp_path) -> DecisionService:
    release = settings.release.model_copy(update={"signing_key_path": tmp_path / "k.pem"})
    keyring = Keyring(settings.model_copy(update={"release": release}))
    return DecisionService(
        store=HallmarkStore(db, keyring, AuditLog(db)),
        repository=repo,
        settings=settings,
        registry=registry,
        audit_log=AuditLog(db),
    )


def _model(registry, repo, metrics=GOOD, author="alice", tags=None, sha="a"):
    version = registry.register(
        name=MODEL,
        artifact_uri=f"file:///models/{MODEL}.joblib",
        metrics=metrics,
        tags={"validation": "passed"} if tags is None else tags,
        created_by=author,
    )
    repo.record_model(
        MODEL, version.version, artifact_sha256=sha * 64, signature=None, author=author
    )
    return version


def _to_production(registry, version):
    for stage in (ModelStage.VALIDATION, ModelStage.STAGING, ModelStage.PRODUCTION):
        registry.transition_stage(MODEL, version.version, stage)


def _prompt(repo, author="alice", **changes):
    record, _ = register_artifact(
        repo, "prompt", "support-summary", {**PROMPT, **changes}, author=author
    )
    return record


def _golden(repo):
    record, _ = register_artifact(repo, "golden_set", "support-triage", load_manifest(GOLDEN))
    return record


def _needs_a_person(repo):
    register_artifact(
        repo, "policy", GATE_POLICY, {"approval": {"require_manual_approval": True}}
    )


def _checks(record) -> dict[str, object]:
    return {c.name: c for c in record.checks}


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def test_a_model_that_clears_the_gate_gets_a_staging_hallmark(service, registry, repo):
    version = _model(registry, repo)
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version, stage="staging"),
        actor="pipeline",
    )
    assert record.status is HallmarkStatus.VALID
    assert record.scope.route == "assay-churn-model"  # the model's endpoint
    checks = _checks(record)
    assert {"target_route", "f1", "roc_auc", "data_validation"} <= set(checks)
    assert "holdout_comparison" not in checks  # staging: thresholds only
    assert all(c.passed for c in record.checks)
    assert verify_fully(record, keyring=service.store.keyring, repository=repo).serves


def test_production_adds_the_comparison_with_the_incumbent(service, registry, repo):
    incumbent = _model(registry, repo)
    _to_production(registry, incumbent)
    better = _model(registry, repo, metrics={**GOOD, "roc_auc": 0.95}, sha="b")
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=better.version), actor="pipeline"
    )
    comparison = _checks(record)["holdout_comparison"]
    assert comparison.passed and f"incumbent {MODEL} v1" in comparison.detail
    assert comparison.observed["improvement"] == pytest.approx(0.09)

    worse = _model(registry, repo, metrics={**GOOD, "roc_auc": 0.80}, sha="c")
    with pytest.raises(HallmarkRefusedError, match="holdout_comparison"):
        service.request(
            HallmarkRequest(kind="model", name=MODEL, version=worse.version), actor="pipeline"
        )


def test_a_model_below_the_bar_is_refused_and_the_refusal_is_kept(service, registry, repo):
    version = _model(registry, repo, metrics=POOR)
    with pytest.raises(HallmarkRefusedError) as raised:
        service.request(
            HallmarkRequest(kind="model", name=MODEL, version=version.version),
            actor="pipeline",
        )
    failed = {c["name"] for c in raised.value.details["failed_checks"]}
    assert {"f1", "roc_auc"} <= failed
    [row] = service.store.recent()
    assert row.id == raised.value.details["hallmark"]
    assert row.status is HallmarkStatus.REFUSED and not row.signed


def test_a_model_is_hallmarked_only_for_its_own_endpoint(service, registry, repo):
    version = _model(registry, repo)
    with pytest.raises(HallmarkRefusedError, match="target_route"):
        service.request(
            HallmarkRequest(
                kind="model", name=MODEL, version=version.version, route="assay-other"
            ),
            actor="pipeline",
        )


def test_a_model_without_an_artifact_record_is_not_decided(service, registry, repo):
    version = registry.register(name=MODEL, artifact_uri="file:///m.joblib", metrics=GOOD)
    with pytest.raises(ArtifactNotFoundError, match="artifacts backfill"):
        service.request(
            HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="p"
        )
    assert service.store.recent() == []


def test_an_edited_artifact_record_is_not_decided(service, registry, repo, db):
    version = _model(registry, repo)
    db.execute(
        "UPDATE artifacts SET content = '{\"artifact_sha256\":\"x\"}' WHERE kind = 'model'"
    )
    with pytest.raises(ArtifactConflictError, match="no longer matches its digest"):
        service.request(
            HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="p"
        )


def test_the_recorded_validation_result_is_read(service, registry, repo):
    failed = _model(registry, repo, tags={"validation": "failed"})
    with pytest.raises(HallmarkRefusedError, match="data_validation"):
        service.request(
            HallmarkRequest(kind="model", name=MODEL, version=failed.version, stage="staging"),
            actor="p",
        )

    unknown = _model(registry, repo, tags={}, sha="b")
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=unknown.version, stage="staging"),
        actor="p",
    )
    check = _checks(record)["data_validation"]
    assert check.passed and check.observed == "not recorded"


def test_the_pipeline_passes_what_it_knows(service, registry, repo):
    version = _model(registry, repo, tags={})
    with pytest.raises(HallmarkRefusedError, match="drift_score"):
        service.request(
            HallmarkRequest(
                kind="model", name=MODEL, version=version.version, stage="staging"
            ),
            actor="pipeline",
            facts=Facts(validation_passed=True, drift_score=0.9),
        )


def test_a_policy_that_turns_the_gate_off_is_recorded_in_the_hallmark(service, registry, repo):
    register_artifact(repo, "policy", GATE_POLICY, {"approval": {"gate_enabled": False}})
    version = _model(registry, repo, metrics=POOR)
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="p"
    )
    gate = _checks(record)["gate"]
    assert record.status is HallmarkStatus.VALID
    assert not gate.passed and not gate.blocking
    assert "policy default v1" in gate.detail


# --------------------------------------------------------------------------- #
# People: pending, approval, separation of duties (I5)
# --------------------------------------------------------------------------- #
def _pending(service, registry, repo, author="alice"):
    _needs_a_person(repo)
    version = _model(registry, repo, author=author)
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="pipeline"
    )
    assert record.status is HallmarkStatus.PENDING and not record.signed
    return record


def test_a_policy_that_needs_a_person_leaves_the_hallmark_pending(service, registry, repo):
    record = _pending(service, registry, repo)
    approved = service.approve(
        record.id, approver="bob", identified=True, comment="looks fine"
    )
    assert approved.status is HallmarkStatus.VALID and approved.approved_by == "bob"
    assert approved.requested_by == "pipeline"
    [event] = AuditLog(service.store.db).recent(action="hallmark.approve")
    assert event["detail"]["comment"] == "looks fine"


def test_staging_never_waits_for_a_person(service, registry, repo):
    _needs_a_person(repo)
    version = _model(registry, repo)
    record = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version, stage="staging"),
        actor="pipeline",
    )
    assert record.status is HallmarkStatus.VALID


def test_the_author_cannot_approve_their_own_release(service, registry, repo):
    record = _pending(service, registry, repo, author="alice")
    with pytest.raises(ApproverIsAuthorError):
        service.approve(record.id, approver="alice", identified=True)
    assert service.store.get(record.id).status is HallmarkStatus.PENDING
    [denied] = AuditLog(service.store.db).recent(action="hallmark.approve")
    assert denied["outcome"] == "denied" and denied["detail"]["code"] == "approver_is_author"


def test_an_unidentified_approver_is_refused(service, registry, repo):
    record = _pending(service, registry, repo)
    with pytest.raises(ApproverUnidentifiedError, match="API keys"):
        service.approve(record.id, approver="anonymous", identified=False)
    assert service.store.get(record.id).status is HallmarkStatus.PENDING


def test_approval_re_runs_the_checks_under_the_policy_in_force(service, registry, repo):
    record = _pending(service, registry, repo)
    register_artifact(
        repo,
        "policy",
        GATE_POLICY,
        {"thresholds": {"min_f1": 0.95}, "approval": {"require_manual_approval": True}},
    )
    with pytest.raises(HallmarkRefusedError, match="f1"):
        service.approve(record.id, approver="bob", identified=True)
    refused = service.store.get(record.id)
    assert refused.status is HallmarkStatus.REFUSED
    assert "approval re-ran the checks" in refused.status_reason


def test_only_a_pending_hallmark_is_approved_or_rejected(service, registry, repo):
    version = _model(registry, repo)
    valid = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="p"
    )
    with pytest.raises(HallmarkStateError, match="only a pending"):
        service.approve(valid.id, approver="bob", identified=True)
    with pytest.raises(HallmarkStateError):
        service.reject(valid.id, actor="bob", comment="no")


def test_a_rejected_hallmark_is_refused_with_the_comment(service, registry, repo):
    record = _pending(service, registry, repo)
    rejected = service.reject(record.id, actor="bob", comment="wrong dataset")
    assert rejected.status is HallmarkStatus.REFUSED
    assert rejected.status_reason == "rejected: wrong dataset"


def test_a_revoked_hallmark_stops_serving(service, registry, repo):
    version = _model(registry, repo)
    valid = service.request(
        HallmarkRequest(kind="model", name=MODEL, version=version.version), actor="p"
    )
    revoked = service.revoke(valid.id, actor="bob", reason="incident 12")
    assert revoked.status is HallmarkStatus.REVOKED
    assert not verify_fully(revoked, keyring=service.store.keyring, repository=repo).serves


# --------------------------------------------------------------------------- #
# Forced hallmarks
# --------------------------------------------------------------------------- #
def test_a_forced_hallmark_records_the_checks_it_overrode(service, registry, repo):
    version = _model(registry, repo, metrics=POOR)
    request = HallmarkRequest(kind="model", name=MODEL, version=version.version)
    with pytest.raises(ValueError, match="reason"):
        service.force(request, actor="cli", reason="  ")
    forced = service.force(request, actor="cli", reason="incident 42: restore service")
    assert forced.status is HallmarkStatus.VALID and forced.forced
    assert forced.reason == "incident 42: restore service"
    assert {c.name for c in forced.failed_checks} >= {"f1", "roc_auc"}


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def test_a_prompt_that_renders_its_golden_set_is_hallmarked(service, repo):
    prompt = _prompt(repo)
    golden = _golden(repo)
    record = service.request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=prompt.version,
            golden_set=golden.name,
        ),
        actor="alice",
    )
    assert record.status is HallmarkStatus.VALID
    assert record.scope.route == "support/summary"
    renders = _checks(record)["golden_set_renders"]
    assert renders.passed and renders.observed == renders.threshold > 0
    assert [(e.kind, e.version) for e in record.evidence] == [("golden_set", golden.version)]
    assert (record.upstream.endpoint, record.upstream.model) == ("stub", "stub-model")
    assert verify_fully(record, keyring=service.store.keyring, repository=repo).serves


def test_a_prompt_without_a_golden_set_is_missing_evidence(service, repo):
    prompt = _prompt(repo)
    with pytest.raises(EvidenceMissingError, match="golden_set"):
        service.request(
            HallmarkRequest(kind="prompt", name="support-summary", version=prompt.version),
            actor="alice",
        )
    with pytest.raises(EvidenceMissingError):
        service.request(
            HallmarkRequest(
                kind="prompt",
                name="support-summary",
                version=prompt.version,
                golden_set="nope",
            ),
            actor="alice",
        )
    assert [r.status for r in service.store.recent()] == [HallmarkStatus.REFUSED] * 2


def test_a_prompt_that_does_not_render_an_item_is_refused(service, repo):
    golden = _golden(repo)
    variables = {
        "type": "object",
        "properties": {"ticket_text": {"type": "string"}, "account_id": {"type": "string"}},
        "required": ["ticket_text", "account_id"],
    }
    prompt = _prompt(repo, variables=variables, template="{{ ticket_text }} {{ account_id }}")
    with pytest.raises(HallmarkRefusedError, match="golden_set_renders") as raised:
        service.request(
            HallmarkRequest(
                kind="prompt",
                name="support-summary",
                version=prompt.version,
                golden_set=golden.name,
            ),
            actor="alice",
        )
    [check] = raised.value.details["failed_checks"]
    assert check["observed"] == 0 and "account_id" in check["detail"]


def test_a_prompt_route_needs_a_configured_upstream(service, repo, settings):
    from assay.core.config import InvokeConfig

    service._settings = settings.model_copy(update={"invoke": InvokeConfig()})
    prompt = _prompt(repo)
    golden = _golden(repo)
    with pytest.raises(HallmarkRefusedError, match="upstream"):
        service.request(
            HallmarkRequest(
                kind="prompt",
                name="support-summary",
                version=prompt.version,
                golden_set=golden.name,
            ),
            actor="alice",
        )


def test_a_prompt_is_hallmarked_only_for_its_target_route(service, repo):
    prompt = _prompt(repo)
    golden = _golden(repo)
    with pytest.raises(HallmarkRefusedError, match="target_route"):
        service.request(
            HallmarkRequest(
                kind="prompt",
                name="support-summary",
                version=prompt.version,
                route="billing/summary",
                golden_set=golden.name,
            ),
            actor="alice",
        )


def test_the_policy_decides_whether_an_output_schema_is_required(service, repo):
    golden = _golden(repo)
    bare = {k: v for k, v in PROMPT.items() if k != "output_schema"}
    record, _ = register_artifact(repo, "prompt", "support-summary", bare)
    request = HallmarkRequest(
        kind="prompt", name="support-summary", version=record.version, golden_set=golden.name
    )
    with pytest.raises(HallmarkRefusedError, match="output_schema"):
        service.request(request, actor="alice")

    register_artifact(
        repo, "policy", GATE_POLICY, {"prompts": {"require_output_schema": False}}
    )
    assert service.request(request, actor="alice").status is HallmarkStatus.VALID


def test_a_golden_set_is_not_evidence_for_a_model():
    with pytest.raises(ValueError, match="evidence for a prompt"):
        HallmarkRequest(kind="model", name=MODEL, version=1, golden_set="support-triage")
