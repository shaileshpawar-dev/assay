"""Prompt routes over HTTP under the ``litellm`` adapter (Phase 3,
docs/gateway.md, Under LiteLLM).

The gateway is the FAKE proxy (assay/gateway/fake_litellm.py) served on a
free local port, in front of the stub server on another: a prompt version is
released -- the promotion writing its deployment into the gateway -- and
invoked through the gateway, its answer streamed through it, and the stub's
faults still reach the hallmark they name. This is evidence about Assay's
adapter over real sockets, never about LiteLLM itself.
"""

from __future__ import annotations

import socket
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import SecretStr

pytestmark = [pytest.mark.integration]

ROOT = Path(__file__).resolve().parents[2]
PROMPT = yaml.safe_load((ROOT / "examples/prompts/support-summary.yaml").read_text("utf-8"))
GOLDEN = ROOT / "examples/golden_sets/support-triage/manifest.yaml"
ROUTE = "support/summary"
TICKET = {"ticket_text": "Invoices from March show the wrong VAT rate."}
# Key-shaped values are assembled at run time.
MASTER = "sk-" + "master-" + "m" * 12
SERVICE = "sk-" + "service-" + "s" * 12


def _litellm(settings, monkeypatch, base_url: str) -> None:
    from assay.core.config import GatewayConfig, LiteLLMConfig

    monkeypatch.setattr(
        settings,
        "gateway",
        GatewayConfig(
            adapter="litellm",
            litellm=LiteLLMConfig(
                base_url=base_url,
                service_key=SecretStr(SERVICE),
                master_key=SecretStr(MASTER),
            ),
        ),
    )


@pytest.fixture
def stub(settings, monkeypatch):
    from assay.llmops.stub_upstream import StubUpstream

    with StubUpstream(port=0) as server:
        monkeypatch.setattr(settings.invoke.endpoints["stub"], "base_url", server.base_url)
        yield server


@pytest.fixture
def gateway(settings, monkeypatch, stub):
    """The FAKE proxy on a free port, with Assay's service key issued."""
    from assay.gateway.fake_litellm import FakeLiteLLM, FakeLiteLLMServer

    fake = FakeLiteLLM(master_key=MASTER)
    fake.add_key(SERVICE, alias="assay-service", models=["assay-governed"])
    with FakeLiteLLMServer(fake, port=0) as server:
        _litellm(settings, monkeypatch, server.base_url)
        yield fake, server
    fake.close()


@pytest.fixture
def client(api_client, stub):
    from assay.golden.sets import load_manifest
    from assay.registry.artifacts import ArtifactRepository
    from assay.registry.kinds import register_artifact

    register_artifact(
        ArtifactRepository(), "golden_set", "support-triage", load_manifest(GOLDEN)
    )
    return api_client


def _release(client, *, promoted_status: int = 200) -> str:
    registered = client.post(
        "/api/v1/artifacts/prompt", json={"name": "support-summary", "content": PROMPT}
    )
    assert registered.status_code == 201, registered.text
    granted = client.post(
        "/api/v1/hallmarks",
        json={
            "kind": "prompt",
            "name": "support-summary",
            "version": registered.json()["version"],
            "stage": "production",
            "golden_set": "support-triage",
        },
    )
    assert granted.status_code == 201, granted.text
    promoted = client.post(
        f"/api/v1/routes/{ROUTE}/promote", json={"hallmark_id": granted.json()["id"]}
    )
    assert promoted.status_code == promoted_status, promoted.text
    return granted.json()["id"]


def _held(server) -> list[dict]:
    """The deployments the gateway holds, over its admin API."""
    with httpx.Client(
        base_url=server.base_url, headers={"Authorization": f"Bearer {MASTER}"}
    ) as admin:
        return admin.get("/model/info").json()["data"]


def _invoke(client):
    return client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": TICKET})


def test_a_prompt_route_answers_through_the_gateway_streamed(client, stub, gateway):
    from assay.gateway.litellm import model_group

    fake, server = gateway
    hallmark = _release(client)
    # The promotion wrote the hallmark's deployment before the route named it.
    [deployment] = _held(server)
    assert deployment["model_name"] == model_group(ROUTE, hallmark)
    assert deployment["litellm_params"]["api_base"] == stub.base_url

    answered = _invoke(client)

    assert answered.status_code == 200, answered.text
    body = answered.json()
    assert (body["hallmark_id"], body["valid"]) == (hallmark, True)
    assert "wrong VAT rate" in body["output"]["summary"]
    assert body["ttft_ms"] is not None  # streamed from the stub, through the gateway
    [(_, payload)] = stub.calls
    assert payload["model"] == "stub-model" and payload["stream"] is True
    assert "metadata" not in payload
    [gateway_call] = fake.calls
    assert gateway_call["key_alias"] == "assay-service"
    [trace] = client.get("/api/v1/llm/traces?prompt_name=support-summary").json()
    assert trace["provider"] == "litellm"
    assert trace["metadata"]["gateway_deployment"] == hallmark
    # A stream carries no cost header: Assay's own table prices it.
    assert "cost_source" not in trace["metadata"]


def test_the_stubs_faults_reach_the_hallmark_through_the_gateway(client, stub, gateway):
    hallmark = _release(client)
    stub.inject(hallmark=hallmark, error_rate=1.0, status=503)

    failed = _invoke(client)

    assert failed.status_code == 502, failed.text
    assert failed.json()["error"]["code"] == "upstream_failed"
    assert "LiteLLM gateway answered HTTP 503" in failed.json()["error"]["message"]


def _nowhere() -> str:
    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def test_an_unreachable_gateway_is_upstream_unavailable(client, stub, settings, monkeypatch):
    _release(client)  # under the direct adapter; then the gateway goes away
    nowhere = _nowhere()
    _litellm(settings, monkeypatch, nowhere)
    port = nowhere.rsplit(":", 1)[1]

    failed = _invoke(client)

    assert failed.status_code == 502, failed.text
    assert failed.json()["error"]["code"] == "upstream_unavailable"
    assert str(port) not in failed.json()["error"]["message"]
    assert stub.calls == []  # nothing falls back to the endpoint itself


def test_an_unreachable_gateway_refuses_a_promotion_and_leaves_the_route(
    client, stub, settings, monkeypatch
):
    _litellm(settings, monkeypatch, _nowhere())

    _release(client, promoted_status=502)

    # The deployment could not be written, so the route was not moved.
    assert client.get(f"/api/v1/routes/{ROUTE}").status_code == 404
    assert stub.calls == []
