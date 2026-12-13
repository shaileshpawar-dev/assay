"""The bypass matrix (docs/hallmarks.md, Bypass matrix).

Every known path to live traffic that is closed so far has one test here,
named after its row. Each test tries the path, then shows it led nowhere: the
request was refused, or what serves did not change. ``test_matrix_table.py``
checks that this module and the table in the design agree.
"""

from __future__ import annotations

import json

import httpx
import joblib
import pytest

from assay.core.exceptions import (
    ApproverIsAuthorError,
    BudgetExceededError,
    GuardrailBlockedError,
    HallmarkRefusedError,
    HallmarkStaleError,
    ModelFileMismatchError,
    NoValidHallmarkError,
    PromotionRefusedError,
    UpstreamError,
)
from assay.release.hallmarks import HallmarkStatus
from tests.bypass.support import (
    PROMPT_ROUTE,
    model_hallmark,
    prompt_hallmark,
    register_prompt,
    twin,
)

pytestmark = [pytest.mark.bypass]

TICKET = {"ticket_text": "A refund was issued twice."}
GOOD = {
    "f1": 0.81,
    "roc_auc": 0.86,
    "precision": 0.8,
    "recall": 0.8,
    "inference_latency_p95_ms": 4,
}
BAR = {
    "thresholds": {"min_f1": 0.30, "min_roc_auc": 0.55, "max_inference_latency_ms": 5000},
    "comparison": {"min_improvement": 0.001},
}


def _predict(client, features, **extra):
    return client.post("/api/v1/predict", json={"features": features, **extra})


def _policy(repo, **sections):
    from assay.policy.active import GATE_POLICY
    from assay.registry.kinds import register_artifact

    record, _ = register_artifact(
        repo, "policy", GATE_POLICY, {**BAR, **sections}, author="carol"
    )
    return record


def _model(registry, repo, name="churn_model", metrics=GOOD, author="alice"):
    """A registered model version with an artifact record; nothing to load."""
    version = registry.register(
        name=name,
        artifact_uri=f"file:///models/{name}.joblib",
        metrics=metrics,
        tags={"validation": "passed"},
        created_by=author,
    )
    repo.record_model(
        name, version.version, artifact_sha256="a" * 64, signature=None, author=author
    )
    return version


# --------------------------------------------------------------------------- #
# B01 -- B02: stages and names
# --------------------------------------------------------------------------- #
def test_b01_moving_an_alias_directly_is_refused_and_serves_nothing(served, sample_features):
    from assay.schemas.common import ModelStage

    candidate = twin(served.registry, served.name, served.version)
    for stage in ("Staging", "Production"):
        moved = served.client.post(
            f"/api/v1/models/{served.name}/versions/{candidate}/stage",
            json={"stage": stage, "reason": "skip the queue"},
        )
        assert moved.status_code == 409
        assert moved.json()["error"]["code"] == "alias_direct_move"

    # Moved in the registry itself -- in the MLflow UI, say -- it still serves
    # nothing: nothing serves by stage.
    for stage in (ModelStage.VALIDATION, ModelStage.STAGING, ModelStage.PRODUCTION):
        served.registry.transition_stage(
            served.name, candidate, stage, reason="outside Assay", actor="mallory"
        )
    answer = _predict(served.client, sample_features)
    assert answer.status_code == 200, answer.text
    assert (answer.json()["model_version"], answer.json()["hallmark_id"]) == (
        served.version,
        served.hallmark.id,
    )


def test_b02_a_new_version_under_a_served_name_changes_nothing(served, sample_features):
    twin(served.registry, served.name, served.version)

    answer = _predict(served.client, sample_features)
    assert answer.status_code == 200, answer.text
    assert answer.json()["model_version"] == served.version
    route = served.client.get(f"/api/v1/routes/{served.route}").json()
    assert route["traffic"] == {served.hallmark.id: 100.0}


# --------------------------------------------------------------------------- #
# B03 -- B06: what a hallmark was decided on
# --------------------------------------------------------------------------- #
def test_b03_a_prompt_edited_after_its_hallmark_is_refused_and_goes_stale(prompt_route):
    from assay.release.staleness import StalenessEngine

    prompt_route.repo.db.execute(
        "UPDATE artifacts SET content = REPLACE(content, 'triage', 'TRIAGE') "
        "WHERE kind = 'prompt' AND version = 1"
    )
    prompt_route.invoker.guard.clear()  # an edit outside Assay tells no cache

    with pytest.raises(NoValidHallmarkError, match="digest"):
        prompt_route.invoker.invoke(PROMPT_ROUTE, TICKET, key="k", request_id="r")
    [finding] = [f for f in StalenessEngine().sweep() if f.outcome != "holds"]
    assert (finding.hallmark_id, finding.outcome) == (prompt_route.hallmark.id, "stale")
    with pytest.raises(HallmarkStaleError):
        prompt_route.invoker.invoke(PROMPT_ROUTE, TICKET, key="k", request_id="r")
    assert prompt_route.upstream.requests == []


def test_b04_a_golden_set_re_versioned_after_evaluation_stales_the_hallmark(prompt_route):
    from assay.golden.sets import load_manifest
    from assay.registry.kinds import register_artifact
    from assay.release.hallmarks import get_hallmark_store
    from tests.bypass.support import GOLDEN

    manifest = load_manifest(GOLDEN)
    relabelled = {
        **manifest,
        "provenance": {**manifest["provenance"], "method": "relabelled after evaluation"},
    }
    register_artifact(prompt_route.repo, "golden_set", "support-triage", relabelled)

    record = get_hallmark_store().get(prompt_route.hallmark.id)
    assert record.status is HallmarkStatus.STALE
    assert "support-triage is now version 2" in record.status_reason
    with pytest.raises(HallmarkStaleError):
        prompt_route.invoker.invoke(PROMPT_ROUTE, TICKET, key="k", request_id="r")
    assert prompt_route.upstream.requests == []


def test_b06_a_looser_policy_needs_an_approver_and_decides_again(
    db, clean_singletons, registry
):
    from assay.api.security import required_role
    from assay.core.audit import get_audit_log
    from assay.registry.artifacts import ArtifactRepository
    from assay.release.decisions import HallmarkRequest, get_decision_service

    # Only an approver may change the bar, whichever way it is reached.
    for path in ("/api/v1/policies", "/api/v1/artifacts/policy", "/api/v1/artifacts/policy/"):
        assert required_role("POST", path) == "approver"

    repo = ArtifactRepository(db)
    service = get_decision_service()
    _policy(repo, thresholds={**BAR["thresholds"], "min_f1": 0.9})
    strong = _model(registry, repo, metrics={**GOOD, "f1": 0.95})
    weak = _model(registry, repo)
    held = service.request(
        HallmarkRequest(kind="model", name="churn_model", version=strong.version), actor="p"
    )
    with pytest.raises(HallmarkRefusedError, match="f1"):
        service.request(
            HallmarkRequest(kind="model", name="churn_model", version=weak.version), actor="p"
        )
    [refused] = service.store.recent(limit=5, status=HallmarkStatus.REFUSED)

    looser = _policy(repo)

    # The change is audited...
    events = get_audit_log().recent(limit=50, action="artifact.register")
    assert f"{looser.name}:{looser.version}" in {e["resource_id"] for e in events}
    # ...a refusal is not revived by it...
    assert service.store.get(refused.id).status is HallmarkStatus.REFUSED
    # ...and the hallmark decided under the old bar is decided again under the new one.
    replaced = service.store.get(held.id)
    assert replaced.status is HallmarkStatus.SUPERSEDED
    successor = service.store.get(replaced.superseded_by)
    assert successor.policy.digest == looser.digest


# --------------------------------------------------------------------------- #
# B08 -- B10: pins, stages and people
# --------------------------------------------------------------------------- #
def test_b08_a_pin_to_an_unhallmarked_version_is_refused(served, sample_features):
    candidate = twin(served.registry, served.name, served.version)

    pinned = _predict(served.client, sample_features, model_version=candidate)
    assert pinned.status_code == 409
    assert pinned.json()["error"]["code"] == "no_valid_hallmark"
    within = _predict(served.client, sample_features, model_version=served.version)
    assert within.status_code == 200, within.text
    assert within.json()["hallmark_id"] == served.hallmark.id


def test_b09_a_staging_hallmark_takes_no_live_traffic(trained, prompt_route):
    from assay.release.guard import ReleaseGuard
    from assay.release.promotion import PromptRoutes
    from assay.release.routes import get_route_store

    staging = model_hallmark(trained.name, trained.version, stage="staging")
    refused = trained.client.post(
        f"/api/v1/routes/{trained.route}/promote",
        json={"hallmark_id": staging.id, "strategy": "direct"},
    )
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "deployment_refused"
    # Written into the route's traffic directly, it still does not serve.
    get_route_store().update(
        trained.route,
        kind="model",
        action="traffic",
        actor="mallory",
        traffic={staging.id: 100.0},
    )
    with pytest.raises(NoValidHallmarkError, match="staging hallmark"):
        ReleaseGuard().authorize(
            trained.route,
            kind="model",
            name=trained.name,
            version=trained.version,
            role="traffic",
        )
    # The same holds for a prompt.
    prompt = prompt_hallmark(
        register_prompt(prompt_route.repo, parameters={"max_tokens": 80}).version, "staging"
    )
    with pytest.raises(PromotionRefusedError, match="only a production hallmark"):
        PromptRoutes().promote(PROMPT_ROUTE, prompt, strategy="canary", actor="carol")


def test_b10_the_author_cannot_approve_their_own_release(db, clean_singletons, registry):
    from assay.core.audit import get_audit_log
    from assay.registry.artifacts import ArtifactRepository
    from assay.release.decisions import HallmarkRequest, get_decision_service

    repo = ArtifactRepository(db)
    _policy(repo, approval={"require_manual_approval": True})
    version = _model(registry, repo, author="alice")
    service = get_decision_service()
    pending = service.request(
        HallmarkRequest(kind="model", name="churn_model", version=version.version),
        actor="pipeline",
    )
    assert pending.status is HallmarkStatus.PENDING

    with pytest.raises(ApproverIsAuthorError):
        service.approve(pending.id, approver="alice", identified=True)

    assert service.store.get(pending.id).status is HallmarkStatus.PENDING
    [denied] = get_audit_log().recent(action="hallmark.approve")
    assert denied["outcome"] == "denied"
    approved = service.approve(pending.id, approver="bob", identified=True)
    assert approved.status is HallmarkStatus.VALID


# --------------------------------------------------------------------------- #
# B12 -- B16: automation, operators, fallbacks, files and records
# --------------------------------------------------------------------------- #
def test_b12_retraining_deploys_only_under_a_hallmark(trained, monkeypatch):
    import assay.retraining.pipeline as pipeline_module
    from assay.deployment.manager import DeploymentManager
    from assay.registry.artifacts import ArtifactRepository
    from assay.release.hallmarks import get_hallmark_store
    from assay.retraining.pipeline import RetrainingPipeline
    from assay.training.approval import compare_to_production

    # The baseline goes to Production through the gate; after that, a release
    # here needs a person.
    approved = trained.client.post(
        f"/api/v1/models/{trained.name}/versions/{trained.version}/approve",
        json={"target_stage": "Production", "comment": "the baseline"},
    )
    assert approved.status_code == 200, approved.text
    _policy(ArtifactRepository(), approval={"require_manual_approval": True})

    def candidate_wins(candidate, incumbent, settings=None, policy=None):
        return compare_to_production(
            candidate.metrics,
            {"roc_auc": 0.55, "f1": 0.40},
            candidate_version=candidate.version,
            baseline_version=incumbent.version if incumbent else None,
            settings=settings,
            policy=policy,
        )

    monkeypatch.setattr(pipeline_module, "compare_on_shared_holdout", candidate_wins)
    manager = DeploymentManager(registry=trained.registry, settings=trained.settings)
    deployed: list[object] = []
    monkeypatch.setattr(manager, "deploy", lambda *a, **k: deployed.append(a))

    result = RetrainingPipeline(
        settings=trained.settings, registry=trained.registry, deployment_manager=manager
    ).run(force=True, deploy=True, collect_production_data=False)

    # It beat production and passed every automated check; its hallmark waits
    # for a person, so nothing was deployed.
    assert result.comparison.candidate_is_better
    assert result.deployed is False and deployed == []
    assert trained.registry.get_production(trained.name).version == trained.version
    waiting = get_hallmark_store().recent(limit=10, status=HallmarkStatus.PENDING)
    assert result.candidate_version in {h.artifact.version for h in waiting}


def test_b13_an_operator_override_is_only_a_forced_hallmark(trained):
    from assay.cli import main
    from assay.core.audit import get_audit_log
    from assay.release.decisions import HallmarkRequest, get_decision_service

    # The API has no override at all: a `force` field is not even read...
    forced_api = trained.client.post(
        "/api/v1/deployments",
        json={"model_name": trained.name, "model_version": trained.version, "force": True},
    )
    assert forced_api.status_code == 409
    assert forced_api.json()["error"]["code"] == "deployment_refused"
    # ...and the old CLI flag refuses, pointing at the one way that remains.
    assert main(["deploy", "--version", str(trained.version), "--force"]) == 2

    forced = get_decision_service().force(
        HallmarkRequest(kind="model", name=trained.name, version=trained.version),
        actor="operator",
        reason="incident 42: the gate cannot score this release",
    )
    assert forced.forced and forced.signed
    shown = trained.client.get(f"/api/v1/hallmarks/{forced.id}").json()
    assert shown["forced"] is True
    [event] = get_audit_log().recent(action="hallmark.force")
    assert event["actor"] == "operator" and event["hallmark_id"] == forced.id


def test_b14_the_registry_fallback_serves_only_under_a_production_hallmark(
    trained, sample_features
):
    from assay.release.decisions import get_decision_service
    from assay.schemas.common import ModelStage

    # Moved to Production outside Assay, with nothing deployed: refused.
    for stage in (ModelStage.VALIDATION, ModelStage.STAGING, ModelStage.PRODUCTION):
        trained.registry.transition_stage(
            trained.name, trained.version, stage, reason="outside Assay", actor="mallory"
        )
    refused = _predict(trained.client, sample_features)
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "no_valid_hallmark"

    hallmark = model_hallmark(trained.name, trained.version)
    answer = _predict(trained.client, sample_features)
    assert answer.status_code == 200, answer.text
    assert answer.json()["hallmark_id"] == hallmark.id

    get_decision_service().revoke(hallmark.id, actor="carol", reason="test")
    again = _predict(trained.client, sample_features)
    assert again.status_code == 409


def test_b15_a_model_file_swapped_behind_its_hallmark_is_never_loaded(
    registry, settings, tmp_path, monkeypatch
):
    from assay.deployment.model_cache import ModelCache
    from assay.registry.artifacts import record_model_version

    path = tmp_path / "model.joblib"
    joblib.dump({"weights": [1, 2, 3]}, path)
    version = registry.register(name="churn_model", artifact_uri=path.as_uri(), metrics={})
    record_model_version(version, path)
    joblib.dump({"weights": "swapped"}, path)

    unpickled: list[object] = []
    monkeypatch.setattr(joblib, "load", lambda *a, **k: unpickled.append(a) or {})
    with pytest.raises(ModelFileMismatchError, match="does not hash"):
        ModelCache(registry=registry, settings=settings).get("churn_model", version.version)
    assert unpickled == []


def test_b16_a_hallmark_record_edited_to_cover_another_artifact_fails(prompt_route):
    from assay.release.hallmarks import get_hallmark_store, verify_hallmark

    other = register_prompt(prompt_route.repo, parameters={"max_tokens": 60})
    prompt_route.repo.db.execute(
        "UPDATE hallmarks SET artifact_version = ?, artifact_digest = ? WHERE id = ?",
        (other.version, other.digest, prompt_route.hallmark.id),
    )
    prompt_route.invoker.guard.clear()

    record = get_hallmark_store().get(prompt_route.hallmark.id)
    verification = verify_hallmark(record)
    assert verification.signature_valid and not verification.record_consistent
    with pytest.raises(NoValidHallmarkError):
        prompt_route.invoker.invoke(PROMPT_ROUTE, TICKET, key="k", request_id="r")
    assert prompt_route.upstream.requests == []


# --------------------------------------------------------------------------- #
# B19 and B21: the gateway's rules on every call (Phase 3, docs/gateway.md)
# --------------------------------------------------------------------------- #
# Assembled at run time: no file holds a string a secret scanner would flag.
AWS_KEY = "AKIA" + "Q7" * 8
CARD = "4111 1111 1111 1111"  # the well-known test Visa number


def _gateway(repo, **gateway):
    """Register ``default``: the decision rules in force, with this gateway
    section -- so it governs calls and re-decides nothing."""
    from assay.policy.active import GATE_POLICY, active_policy
    from assay.registry.kinds import register_artifact

    rules = active_policy(repository=repo).policy.decision_content()
    record, _ = register_artifact(
        repo, "policy", GATE_POLICY, {**rules, "gateway": gateway}, author="carol"
    )
    return record


def test_b19_a_route_past_its_budget_is_refused_until_the_period_resets(
    prompt_route, settings, monkeypatch
):
    from datetime import timedelta

    from assay.core.utils import utcnow

    monkeypatch.setitem(
        settings.llm.pricing, "stub-model", {"input": 1000.0, "output": 1000.0}
    )
    _gateway(prompt_route.repo, budget={"max_usd": 0.01, "period": "day"})
    invoke = prompt_route.invoker.invoke
    invoke(PROMPT_ROUTE, TICKET, key="first", request_id="r0")

    # No split key, caller or retry gets past it: the budget is the route's.
    for attempt in range(3):
        with pytest.raises(BudgetExceededError):
            invoke(PROMPT_ROUTE, TICKET, key=f"caller-{attempt}", request_id=f"r{attempt + 1}")
    assert len(prompt_route.upstream.requests) == 1

    # Once the period has turned, the route has its budget again.
    yesterday = (utcnow() - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    prompt_route.repo.db.execute("UPDATE llm_traces SET created_at = ?", (yesterday,))
    invoke(PROMPT_ROUTE, TICKET, key="tomorrow", request_id="r9")
    assert len(prompt_route.upstream.requests) == 2


def test_b20_a_canary_that_breaks_its_slos_is_withdrawn_at_the_step_that_broke_them(
    prompt_route,
):
    from assay.gateway.wire import HALLMARK_HEADER
    from assay.release.controller import WITHDRAWN, CanaryController
    from assay.release.invoke import pick
    from assay.release.routes import get_route_store

    _gateway(prompt_route.repo, slo={"min_calls_per_step": 5})
    current = prompt_route.hallmark
    canary = prompt_hallmark(
        register_prompt(prompt_route.repo, parameters={"max_tokens": 150}).version
    )

    # The canary's upstream fails every call; the current hallmark's never does.
    def answer(request):
        from assay.llmops.stub_upstream import reply

        if request.headers.get(HALLMARK_HEADER) == canary.id:
            return httpx.Response(500, json={"error": {"message": "overloaded"}})
        status, body = reply(json.loads(request.content))
        return httpx.Response(status, json=body)

    prompt_route.upstream.answer = answer
    controller = CanaryController()
    run = controller.start(
        PROMPT_ROUTE, canary.id, steps=[10, 50, 100], step_seconds=3600, actor="carol"
    )
    routes = get_route_store()
    traffic = routes.get(PROMPT_ROUTE).traffic
    keys = [
        k
        for k in (f"user-{i}" for i in range(2000))
        if pick(traffic, PROMPT_ROUTE, k) == canary.id
    ]
    for i, key in enumerate(keys[:5]):
        with pytest.raises(UpstreamError):
            prompt_route.invoker.invoke(PROMPT_ROUTE, TICKET, key=key, request_id=f"r{i}")

    # Judged on the step's own calls, long before its hour is up.
    run = controller.advance(run.id)

    assert run.status == WITHDRAWN and run.step_index == 0
    route = routes.get(PROMPT_ROUTE)
    assert (route.current, route.traffic) == (current.id, {current.id: 100.0})
    # At no revision did the canary have more than its first share.
    assert max(c.traffic.get(canary.id, 0.0) for c in routes.history(PROMPT_ROUTE)) == 10.0
    # The run is over: nothing more advances the canary, however long it waits.
    from datetime import timedelta

    from assay.core.utils import utcnow

    assert controller.advance(run.id, now=utcnow() + timedelta(days=1)).status == WITHDRAWN
    assert routes.get(PROMPT_ROUTE).revision == route.revision
    for i, key in enumerate(keys[:5]):
        answered = prompt_route.invoker.invoke(
            PROMPT_ROUTE, TICKET, key=key, request_id=f"s{i}"
        )
        assert answered.target.record.id == current.id


def test_b21_a_secret_in_a_call_is_blocked_before_it_is_sent_and_never_stored(prompt_route):
    _gateway(
        prompt_route.repo,
        guardrails={
            "patterns": [
                {
                    "name": "aws_access_key",
                    "action": "block",
                    "applies_to": ["input", "output"],
                },
                {"name": "visa", "action": "mask", "applies_to": ["input", "output"]},
            ]
        },
    )
    invoke = prompt_route.invoker.invoke

    # A secret in the variables: refused before anything is sent.
    with pytest.raises(GuardrailBlockedError) as caught:
        invoke(
            PROMPT_ROUTE, {"ticket_text": f"deploy with {AWS_KEY}"}, key="k", request_id="r1"
        )
    assert AWS_KEY not in json.dumps(caught.value.to_dict())
    assert prompt_route.upstream.requests == []

    # A card number: masked before it is sent.
    invoke(
        PROMPT_ROUTE,
        {"ticket_text": f"card {CARD} was charged twice"},
        key="k",
        request_id="r2",
    )
    [sent] = prompt_route.upstream.requests
    assert "[VISA_REDACTED]" in sent.content.decode() and CARD not in sent.content.decode()

    # A secret in the answer: blocked before the caller sees it.
    prompt_route.upstream.answer = lambda request: httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": json.dumps({"summary": AWS_KEY, "priority": "p1"})}}
            ]
        },
    )
    with pytest.raises(GuardrailBlockedError) as answered:
        invoke(PROMPT_ROUTE, TICKET, key="k", request_id="r3")
    assert answered.value.details["side"] == "output"

    stored = json.dumps(
        [dict(row) for row in prompt_route.repo.db.query("SELECT * FROM llm_traces")]
    )
    assert AWS_KEY not in stored and CARD not in stored


# --------------------------------------------------------------------------- #
# B17 and B18: the gateway behind Assay's back (Phase 3, docs/gateway.md)
# --------------------------------------------------------------------------- #
def _fake_gateway(settings, monkeypatch):
    from pydantic import SecretStr

    from assay.core.config import GatewayConfig, LiteLLMConfig
    from assay.gateway.deployments import GatewayDeployments, set_gateway_deployments
    from assay.gateway.fake_litellm import FakeLiteLLM

    master, service = "sk-" + "master-" + "m" * 12, "sk-" + "service-" + "s" * 12
    fake = FakeLiteLLM(master_key=master)
    fake.add_key(service, alias="assay-service", models=["assay-governed"])
    monkeypatch.setattr(
        settings,
        "gateway",
        GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url="http://litellm.test",
                service_key=SecretStr(service),
                master_key=SecretStr(master),
            ),
        ),
    )
    deployments = GatewayDeployments(settings, transport=fake.transport())
    set_gateway_deployments(deployments)
    return fake, deployments


def test_b17_a_gateway_deployment_edited_behind_assays_back_is_restored_and_audited(
    prompt_route, settings, monkeypatch, db
):
    from assay.core.audit import AuditLog
    from assay.gateway.deployments import tampered

    fake, deployments = _fake_gateway(settings, monkeypatch)
    deployments.reconcile(actor="test")  # the serving hallmark's deployment
    hallmark = prompt_route.hallmark.id
    fake.deployments[hallmark].litellm_params["mock_response"] = "anything"

    [repair] = deployments.reconcile(actor="test").repairs

    assert (repair.action, repair.done) == ("restore", True)
    assert "mock_response" not in fake.deployments[hallmark].litellm_params
    assert not tampered(fake.deployments[hallmark].view())
    event = AuditLog(db).recent(action="gateway.reconcile")[0]
    assert event["detail"]["tampered"] is True


def test_b18_a_key_granted_governed_models_outside_assay_is_reported(
    prompt_route, settings, monkeypatch, db
):
    from assay.core.audit import AuditLog
    from assay.gateway.governance import check_scope

    fake, deployments = _fake_gateway(settings, monkeypatch)
    fake.add_key("sk-" + "side-" + "x" * 12, alias="side-door", models=["assay-governed"])

    [breach] = check_scope(deployments.admin, settings)

    assert (breach.alias, breach.reaches) == ("side-door", "assay-governed")
    [event] = AuditLog(db).recent(action="gateway.scope_breach")
    assert event["outcome"] == "failure"


def test_no_key_hides_past_the_first_page_or_behind_its_team(
    prompt_route, settings, monkeypatch, db
):
    """The gateway lists keys in pages, and a key can take its models from its
    team: both were found against a real LiteLLM (scripts/gateway_live.py)."""
    from assay.gateway.governance import check_scope

    fake, deployments = _fake_gateway(settings, monkeypatch)
    for i in range(250):
        fake.add_key("sk-" + f"team-{i}-" + "t" * 12, alias=f"team-{i}", models=["other"])
    fake.teams = {"in": ["assay-governed"], "out": ["other"], "open": []}
    for team in fake.teams:
        fake.add_key(
            "sk-" + f"{team}-" + "k" * 12,
            alias=f"via-{team}",
            models=["all-team-models"],
            team_id=team,
        )

    found = {b.alias: b.reaches for b in check_scope(deployments.admin, settings)}

    assert found == {"via-in": "assay-governed", "via-open": "every model"}


# --------------------------------------------------------------------------- #
# B05: the judge (Phase 5, docs/judges.md)
# --------------------------------------------------------------------------- #
def test_b05_swapping_the_judges_model_needs_a_new_calibration(db):
    import numpy as np

    from assay.core.exceptions import JudgeNotCalibratedError
    from assay.golden.judges import Judge, JudgeCalibrations, calibrate

    judge = Judge("relevance", "ollama/qwen2.5:7b", "Rate {output} for {input}.")
    rng = np.random.default_rng(5)
    human = rng.integers(0, 4, 300)
    judged = np.clip(human + np.round(rng.normal(0, 0.3, 300)).astype(int), 0, 3)
    store = JudgeCalibrations(db)
    store.record(calibrate(judge, judged.tolist(), human.tolist(), locale="en"))
    assert store.may_gate(judge, "en", min_kappa=0.6)

    swapped = Judge(judge.name, "openai/gpt-4o-mini", judge.prompt)
    with pytest.raises(JudgeNotCalibratedError, match="model or prompt changed"):
        store.may_gate(swapped, "en", min_kappa=0.6)
