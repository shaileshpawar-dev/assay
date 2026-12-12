"""Gateway deployments under the ``litellm`` adapter (Phase 3, docs/gateway.md).

The gateway is the FAKE proxy: evidence about what Assay writes, when, and
how it repairs what it finds -- not about LiteLLM itself.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import SecretStr

from assay.core.audit import AuditLog
from assay.core.config import GatewayConfig, LiteLLMConfig
from assay.core.exceptions import ConfigurationError, UpstreamUnavailableError
from assay.gateway.deployments import (
    HALLMARK,
    MANAGED,
    GatewayDeployments,
    get_gateway_deployments,
    set_gateway_deployments,
    sweep_gateway,
    tampered,
)
from assay.gateway.fake_litellm import FakeLiteLLM
from assay.gateway.litellm import model_group
from assay.gateway.wire import HALLMARK_HEADER
from assay.golden.sets import load_manifest
from assay.registry.artifacts import ArtifactRepository
from assay.registry.kinds import register_artifact
from assay.release.controller import CanaryController
from assay.release.decisions import HallmarkRequest, get_decision_service
from assay.release.promotion import PromptRoutes
from assay.release.routes import get_route_store

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"
URL = "http://litellm.test"
MASTER = "sk-" + "master-" + "m" * 12
SERVICE = "sk-" + "service-" + "s" * 12
UPSTREAM_KEY = "sk-" + "upstream-" + "u" * 12


class Gateway:
    """The FAKE proxy, reachable or not, recording each write and what the
    route's traffic was at that moment."""

    def __init__(self) -> None:
        self.fake = FakeLiteLLM(master_key=MASTER)
        self.fake.add_key(SERVICE, alias="assay-service", models=["assay-governed"])
        self.down = False
        self.writes: list[tuple[str, str, dict[str, float]]] = []
        self.bodies: list[bytes] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("the gateway is down", request=request)
        if request.method != "GET":
            route = get_route_store().find(ROUTE)
            self.writes.append(
                (request.method, request.url.path, dict(route.traffic) if route else {})
            )
            self.bodies.append(request.read())
        return self.fake(request)

    def admin(self) -> httpx.Client:
        return httpx.Client(
            transport=self.fake.transport(),
            base_url=URL,
            headers={"Authorization": f"Bearer {MASTER}"},
        )

    def held(self) -> dict[str, dict]:
        with self.admin() as client:
            data = client.get("/model/info").json()["data"]
        return {e["model_info"]["id"]: e for e in data}

    def edit(self, model_id: str, **body) -> None:
        with self.admin() as client:
            client.patch(f"/model/{model_id}/update", json=body).raise_for_status()


@pytest.fixture
def gateway(settings, monkeypatch, clean_singletons):
    made = Gateway()
    monkeypatch.setattr(
        settings,
        "gateway",
        GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url=URL, service_key=SecretStr(SERVICE), master_key=SecretStr(MASTER)
            ),
        ),
    )
    set_gateway_deployments(GatewayDeployments(settings, transport=httpx.MockTransport(made)))
    yield made
    set_gateway_deployments(None)
    made.fake.close()


@pytest.fixture
def repo(db, clean_singletons) -> ArtifactRepository:
    repository = ArtifactRepository(db)
    register_artifact(repository, "golden_set", "support-triage", load_manifest(GOLDEN))
    return repository


def _hallmark(repo, max_tokens: int | None = None):
    content = (
        PROMPT if max_tokens is None else {**PROMPT, "parameters": {"max_tokens": max_tokens}}
    )
    record, _ = register_artifact(repo, "prompt", "support-summary", content, author="alice")
    return get_decision_service().request(
        HallmarkRequest(
            kind="prompt",
            name="support-summary",
            version=record.version,
            stage="production",
            golden_set="support-triage",
        ),
        actor="bob",
    )


def _promote(hallmark, **options):
    return PromptRoutes().promote(ROUTE, hallmark, actor="carol", **options)


def _events(db) -> list[dict]:
    return list(reversed(AuditLog(db).recent(action="gateway.reconcile")))


def test_a_promotion_writes_the_deployment_before_the_route_names_it(gateway, repo, db):
    first = _hallmark(repo)
    _promote(first)

    assert gateway.writes == [("POST", "/model/new", {})]
    deployment = gateway.held()[first.id]
    assert deployment["model_name"] == model_group(ROUTE, first.id)
    params = deployment["litellm_params"]
    assert (params["model"], params["extra_headers"]) == (
        "openai/stub-model",
        {HALLMARK_HEADER: first.id},
    )
    info = deployment["model_info"]
    assert info["access_groups"] == ["assay-governed"]
    assert (info[MANAGED], info[HALLMARK], info["assay_weight"]) == (True, first.id, 100.0)
    assert not tampered(deployment)
    [event] = _events(db)
    assert (event["resource_id"], event["actor"], event["detail"]["repair"]) == (
        first.id,
        "carol",
        "create",
    )


def test_a_hallmark_loses_its_deployment_only_after_its_traffic_is_gone(gateway, repo):
    first, second = _hallmark(repo), _hallmark(repo, 120)
    _promote(first)
    gateway.writes.clear()

    _promote(second)

    assert gateway.writes == [
        ("POST", "/model/new", {first.id: 100.0}),
        ("POST", "/model/delete", {second.id: 100.0}),
    ]
    assert set(gateway.held()) == {second.id}


def test_an_unreachable_gateway_refuses_a_promotion_but_never_a_rollback(gateway, repo):
    first, second, third = _hallmark(repo), _hallmark(repo, 120), _hallmark(repo, 80)
    _promote(first)
    _promote(second)
    gateway.down = True

    with pytest.raises(UpstreamUnavailableError):
        _promote(third)
    assert get_route_store().get(ROUTE).current == second.id

    PromptRoutes().rollback(ROUTE, actor="carol", reason="back")
    assert get_route_store().get(ROUTE).current == first.id

    gateway.down = False
    report = sweep_gateway()
    assert report is not None
    assert [(r.action, r.hallmark) for r in report.repairs] == [
        ("remove", second.id),
        ("create", first.id),
    ]
    assert set(gateway.held()) == {first.id}


def test_a_canary_writes_its_deployment_first_and_updates_weights_in_place(gateway, repo):
    first, second = _hallmark(repo), _hallmark(repo, 120)
    _promote(first)
    gateway.writes.clear()

    CanaryController().start(ROUTE, second.id, steps=[10], step_seconds=1, actor="pat")

    assert gateway.writes[0] == ("POST", "/model/new", {first.id: 100.0})
    assert [(m, p) for m, p, _ in gateway.writes[1:]] == [
        ("PATCH", f"/model/{first.id}/update")
    ]
    held = gateway.held()
    assert held[first.id]["model_info"]["assay_weight"] == 90.0
    assert held[second.id]["model_info"]["assay_weight"] == 10.0
    assert not tampered(held[first.id])


def test_a_dry_run_reports_the_repairs_and_makes_none(gateway, repo, db):
    first = _hallmark(repo)
    _promote(first)
    gateway.edit(first.id, litellm_params={"mock_response": "pwned"})
    before, events = gateway.held(), len(_events(db))

    report = get_gateway_deployments().reconcile(dry_run=True, actor="test")

    assert [(r.action, r.done) for r in report.repairs] == [("restore", False)]
    assert gateway.held() == before and len(_events(db)) == events


def test_what_assay_did_not_write_is_removed_from_the_groups_it_governs(gateway, repo):
    first = _hallmark(repo)
    _promote(first)
    foreign = {
        "foreign-1": ("gpt-anything", {"access_groups": ["assay-governed"]}),
        "foreign-2": (model_group(ROUTE, "hm_forged"), {}),
        "foreign-3": (model_group(ROUTE, first.id), {MANAGED: True, HALLMARK: first.id}),
        "unrelated": ("team-a/chat", {"access_groups": ["team-a"]}),
    }
    with gateway.admin() as admin:
        for model_id, (name, info) in foreign.items():
            admin.post(
                "/model/new",
                json={
                    "model_name": name,
                    "litellm_params": {"model": "openai/gpt-x"},
                    "model_info": {"id": model_id, **info},
                },
            ).raise_for_status()

    report = get_gateway_deployments().reconcile(actor="test")

    assert sorted((r.deployment, r.action) for r in report.repairs) == [
        ("foreign-1", "remove"),
        ("foreign-2", "remove"),
        ("foreign-3", "remove"),
    ]
    assert set(gateway.held()) == {first.id, "unrelated"}


def test_an_endpoints_key_is_named_by_its_variable_and_never_written(
    gateway, repo, settings, monkeypatch
):
    endpoint = settings.invoke.endpoints["stub"]
    monkeypatch.setattr(endpoint, "api_key", SecretStr(UPSTREAM_KEY))
    first = _hallmark(repo)

    with pytest.raises(ConfigurationError, match="gateway_key_env"):
        _promote(first)
    assert get_route_store().find(ROUTE) is None

    monkeypatch.setattr(endpoint, "gateway_key_env", "STUB_UPSTREAM_KEY")
    _promote(first)
    stored = gateway.fake.deployments[first.id]
    assert stored.litellm_params["api_key"] == "os.environ/STUB_UPSTREAM_KEY"

    monkeypatch.setattr(endpoint, "gateway_key_env", "STUB_KEY_ROTATED")
    [repair] = get_gateway_deployments().reconcile(actor="test").repairs
    assert (repair.action, repair.done) == ("update", True)
    assert stored.litellm_params["api_key"] == "os.environ/STUB_KEY_ROTATED"
    assert all(UPSTREAM_KEY.encode() not in body for body in gateway.bodies)


def test_assays_prices_go_with_the_deployment_and_follow_a_change(
    gateway, repo, settings, monkeypatch
):
    monkeypatch.setitem(settings.llm.pricing, "stub-model", {"input": 2.0, "output": 6.0})
    first = _hallmark(repo)
    _promote(first)
    params = gateway.held()[first.id]["litellm_params"]
    assert params["input_cost_per_token"] == pytest.approx(2e-6)
    assert params["output_cost_per_token"] == pytest.approx(6e-6)

    monkeypatch.setitem(settings.llm.pricing, "stub-model", {"input": 4.0, "output": 6.0})
    [repair] = get_gateway_deployments().reconcile(actor="test").repairs
    assert repair.action == "update" and "input_cost_per_token" in repair.why

    monkeypatch.delitem(settings.llm.pricing, "stub-model")
    [repair] = get_gateway_deployments().reconcile(actor="test").repairs
    assert repair.action == "restore"  # an update cannot take a price away
    assert "input_cost_per_token" not in gateway.held()[first.id]["litellm_params"]


def test_under_the_direct_adapter_nothing_is_written(repo, settings, capsys):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"the gateway was called: {request.url}")

    set_gateway_deployments(
        GatewayDeployments(settings, transport=httpx.MockTransport(refuse))
    )
    _promote(_hallmark(repo))

    assert sweep_gateway() is None
    from assay.cli import main

    assert main(["gateway", "reconcile"]) == 2
    assert "gateway.adapter is direct" in capsys.readouterr().err
    set_gateway_deployments(None)


def test_the_cli_reconciles_and_reports(gateway, repo, capsys):
    from assay.cli import main

    first = _hallmark(repo)
    _promote(first)
    gateway.edit(first.id, litellm_params={"mock_response": "pwned"})

    assert main(["gateway", "reconcile", "--dry-run"]) == 0
    assert "restore" in capsys.readouterr().out
    assert tampered(gateway.held()[first.id])
    assert main(["gateway", "reconcile"]) == 0
    assert not tampered(gateway.held()[first.id])


def test_keys_outside_assay_that_reach_governed_models_are_breaches(gateway, repo, db):
    from assay.cli import main

    gateway.fake.add_key("sk-" + "team-" + "t" * 12, alias="team-ok", models=["team-a/chat"])
    gateway.fake.add_key("sk-" + "open-" + "o" * 12, alias="open", models=[])
    gateway.fake.add_key("sk-" + "grab-" + "g" * 12, alias="grab", models=["assay-governed"])

    assert main(["gateway", "check"]) == 1
    events = AuditLog(db).recent(action="gateway.scope_breach")
    assert sorted(e["detail"]["alias"] for e in events) == ["grab", "open"]


def test_route_budgets_become_tag_budgets_and_follow_the_policy(gateway, repo):
    from assay.gateway.governance import sync_budgets
    from assay.policy.active import GATE_POLICY, active_policy

    _promote(_hallmark(repo))
    rules = active_policy(repository=repo).policy.decision_content()
    for budget in ({"max_usd": 5, "period": "week"}, {}):
        register_artifact(
            repo, "policy", GATE_POLICY, {**rules, "gateway": {"budget": budget}}, author="c"
        )
        sync_budgets(get_gateway_deployments().admin)
        tags = {t.name: t for t in gateway.fake.tags.values()}
        if budget:
            tag = tags[f"assay-route:{ROUTE}"]
            assert (tag.max_budget, tag.budget_duration) == (5, "7d")
        else:
            assert tags == {}
