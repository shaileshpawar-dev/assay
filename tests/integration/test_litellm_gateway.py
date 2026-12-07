"""Prompt routes over HTTP under the ``litellm`` adapter (Phase 3,
docs/gateway.md, Under LiteLLM).

The gateway is the FAKE proxy (assay/gateway/fake_litellm.py) served on a
free local port, in front of the stub server on another: a prompt version is
released and invoked through the gateway, its answer streamed through it,
and the stub's faults still reach the hallmark they name. This is evidence
about Assay's adapter over real sockets, never about LiteLLM itself.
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
            litellm=LiteLLMConfig(base_url=base_url, service_key=SecretStr(SERVICE)),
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


def _release(client) -> str:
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
    assert promoted.status_code == 200, promoted.text
    return granted.json()["id"]


def _deploy(server, stub, hallmark_id: str) -> None:
    """The hallmark's deployment, written over the admin API as the
    controller writes it."""
    from assay.gateway.litellm import model_group
    from assay.gateway.wire import HALLMARK_HEADER

    with httpx.Client(
        base_url=server.base_url, headers={"Authorization": f"Bearer {MASTER}"}
    ) as admin:
        admin.post(
            "/model/new",
            json={
                "model_name": model_group(ROUTE, hallmark_id),
                "litellm_params": {
                    "model": "openai/stub-model",
                    "api_base": stub.base_url,
                    "extra_headers": {HALLMARK_HEADER: hallmark_id},
                },
                "model_info": {"id": hallmark_id, "access_groups": ["assay-governed"]},
            },
        ).raise_for_status()


def _invoke(client):
    return client.post(f"/api/v1/invoke/{ROUTE}", json={"variables": TICKET})


def test_a_prompt_route_answers_through_the_gateway_streamed(client, stub, gateway):
    fake, server = gateway
    hallmark = _release(client)
    _deploy(server, stub, hallmark)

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
    _, server = gateway
    hallmark = _release(client)
    _deploy(server, stub, hallmark)
    stub.inject(hallmark=hallmark, error_rate=1.0, status=503)

    failed = _invoke(client)

    assert failed.status_code == 502, failed.text
    assert failed.json()["error"]["code"] == "upstream_failed"
    assert "LiteLLM gateway answered HTTP 503" in failed.json()["error"]["message"]


def test_an_unreachable_gateway_is_upstream_unavailable(client, stub, settings, monkeypatch):
    with socket.socket() as probe:  # a port nothing listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    _litellm(settings, monkeypatch, f"http://127.0.0.1:{port}")
    _release(client)

    failed = _invoke(client)

    assert failed.status_code == 502, failed.text
    assert failed.json()["error"]["code"] == "upstream_unavailable"
    assert str(port) not in failed.json()["error"]["message"]
    assert stub.calls == []  # nothing falls back to the endpoint itself
