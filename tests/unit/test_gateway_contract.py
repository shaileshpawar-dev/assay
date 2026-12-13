"""The gateway contract and the ``direct`` adapter (Phase 3, docs/gateway.md,
Adapters).

Invoke's own tests (tests/unit/test_invoke.py) run every call through the
``direct`` adapter: streamed and whole answers, usage and its estimate, the
timeout and the failures. These pin the contract itself: invoke reaches an
upstream only through a gateway, and the adapter carries the call it is
given, unchanged.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from assay.core.config import GatewayConfig, InvokeEndpoint, LiteLLMConfig, Settings
from assay.core.exceptions import ConfigurationError, UpstreamError
from assay.gateway.contract import Call, Gateway, Reply, gateway_for
from assay.gateway.direct import DirectGateway
from assay.gateway.litellm import LiteLLMGateway
from assay.gateway.wire import HALLMARK_HEADER, usage_of
from assay.llmops.prompts.spec import GenerationParameters, RenderedPrompt
from assay.schemas.llm import TokenUsage

ENDPOINT = InvokeEndpoint(base_url="http://upstream.test/v1", model="m-1", stream=False)
RENDERED = RenderedPrompt(system="Reply with JSON only.", prompt="Summarise: it broke.")
PARAMETERS = GenerationParameters(temperature=0.0, max_tokens=64)


def _whole(text: str = '{"ok": true}', usage: dict | None = None) -> httpx.Response:
    body = {"choices": [{"message": {"content": text}}]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def _gateway(handler) -> tuple[DirectGateway, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return DirectGateway(transport=httpx.MockTransport(respond)), seen


def _call(**changes) -> Call:
    fields = {
        "endpoint_name": "local",
        "endpoint": ENDPOINT,
        "rendered": RENDERED,
        "parameters": PARAMETERS,
        "hallmark_id": "hm_" + "a" * 32,
        **changes,
    }
    return Call(**fields)


def test_direct_is_the_default_and_only_the_adapters_assay_has_are_admitted():
    assert Settings().gateway.adapter == "direct"
    assert isinstance(gateway_for(Settings()), DirectGateway)
    assert GatewayConfig(adapter="litellm").adapter == "litellm"
    with pytest.raises(ValidationError):
        GatewayConfig(adapter="portkey")


def test_the_litellm_adapter_is_refused_without_a_service_key():
    settings = Settings(gateway=GatewayConfig(adapter="litellm"))
    with pytest.raises(ConfigurationError, match="SERVICE_KEY"):
        gateway_for(settings)
    keyed = Settings(
        gateway=GatewayConfig(
            adapter="litellm", litellm=LiteLLMConfig(service_key=SecretStr("k-" + "s" * 8))
        )
    )
    gateway = gateway_for(keyed)
    assert isinstance(gateway, LiteLLMGateway)
    assert (gateway.name, gateway.provider) == ("litellm", "litellm")
    gateway.close()


def test_the_gateways_keys_are_never_read_from_yaml_shaped_reprs():
    config = LiteLLMConfig(
        service_key=SecretStr("k-" + "s" * 8), master_key=SecretStr("m-" + "m" * 8)
    )
    shown = repr(config) + str(config.model_dump())
    assert "s" * 8 not in shown and "m" * 8 not in shown


def test_the_direct_adapter_answers_the_contract():
    gateway: Gateway = DirectGateway()
    assert (gateway.name, gateway.provider) == ("direct", "openai_compatible")
    gateway.close()  # nothing opened yet: closing is still safe


def test_the_direct_adapter_sends_the_call_it_is_given_unchanged():
    gateway, seen = _gateway(
        lambda _: _whole(usage={"prompt_tokens": 9, "completion_tokens": 4})
    )
    keyed = ENDPOINT.model_copy(update={"api_key": SecretStr("k-" + "x" * 8)})
    reply = gateway.complete(_call(endpoint=keyed))

    [request] = seen
    assert str(request.url) == "http://upstream.test/v1/chat/completions"
    assert request.headers[HALLMARK_HEADER] == "hm_" + "a" * 32
    assert request.headers["Authorization"] == "Bearer k-" + "x" * 8
    sent = json.loads(request.content)
    assert sent == {
        "model": "m-1",
        "messages": [
            {"role": "system", "content": "Reply with JSON only."},
            {"role": "user", "content": "Summarise: it broke."},
        ],
        "temperature": 0.0,
        "max_tokens": 64,
    }
    assert isinstance(reply, Reply)
    assert (reply.text, reply.model, reply.ttft_ms) == ('{"ok": true}', "m-1", None)
    assert reply.usage == TokenUsage(input_tokens=9, output_tokens=4, total_tokens=13)
    gateway.close()


def test_a_call_without_a_hallmark_or_a_key_sends_neither_header():
    gateway, seen = _gateway(lambda _: _whole())
    gateway.complete(_call(hallmark_id=None))
    assert HALLMARK_HEADER not in seen[0].headers
    assert "Authorization" not in seen[0].headers


def test_the_direct_adapter_never_reports_the_url_it_failed_to_reach():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            "connection refused to http://upstream.test/v1", request=request
        )

    gateway, _ = _gateway(refuse)
    with pytest.raises(UpstreamError) as caught:
        gateway.complete(_call())
    assert "upstream.test" not in caught.value.message
    assert "ConnectError" in caught.value.message


def test_an_upstream_error_status_is_an_upstream_error():
    gateway, _ = _gateway(lambda _: httpx.Response(503, json={"error": "busy"}))
    with pytest.raises(UpstreamError) as caught:
        gateway.complete(_call())
    assert caught.value.details["status"] == 503


def test_reported_usage_is_used_and_bad_usage_is_estimated():
    reported = usage_of({"prompt_tokens": 7, "completion_tokens": 3}, RENDERED, "x")
    assert (reported.total_tokens, reported.estimated) == (10, False)
    for block in ({"prompt_tokens": "many"}, {}, None, "12"):
        assert usage_of(block, RENDERED, "an answer").estimated is True


def test_invoke_reaches_an_upstream_only_through_its_gateway(monkeypatch):
    """Invoke holds no HTTP client of its own any more: the call path is the
    gateway's, and the trace names the gateway's provider."""
    import assay.release.invoke as invoke

    assert not hasattr(invoke, "httpx"), "invoke imports httpx: it calls an upstream itself"
    assert not hasattr(invoke.InvokeService, "http")
