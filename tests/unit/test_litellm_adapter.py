"""The ``litellm`` adapter (Phase 3, docs/gateway.md, Under LiteLLM).

The gateway here is the FAKE proxy (assay/gateway/fake_litellm.py), and the
upstream behind it an httpx mock answering the way the stub server does.
These tests are evidence about Assay's adapter -- what it sends and how it
reads what comes back -- never about LiteLLM itself; the gateway's refusals
are also fed to the adapter directly, in the shapes LiteLLM's documentation
gives them.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from assay.core.config import InvokeEndpoint, LiteLLMConfig
from assay.core.exceptions import (
    BudgetExceededError,
    GuardrailBlockedError,
    UpstreamError,
    UpstreamUnavailableError,
)
from assay.gateway.contract import Call
from assay.gateway.fake_litellm import FAKE_HEADER, FakeLiteLLM
from assay.gateway.guardrails import BLOCKED_WORDS
from assay.gateway.litellm import (
    GATEWAY_FILTER,
    LiteLLMGateway,
    blocked_pattern,
    call_tags,
    gateway_cost,
    model_group,
)
from assay.gateway.wire import HALLMARK_HEADER
from assay.llmops.prompts.spec import GenerationParameters, RenderedPrompt
from assay.llmops.stub_upstream import events, reply

# Key-shaped values are assembled at run time: no file holds a string a
# secret scanner would flag.
MASTER = "sk-" + "master-" + "m" * 12
SERVICE = "sk-" + "service-" + "s" * 12
UPSTREAM_KEY = "up-" + "u" * 12
UPSTREAM_KEY_ENV = "ASSAY_TEST_LITELLM_UPSTREAM_KEY"
ROUTE = "support/summary"
HALLMARK = "hm_" + "a" * 32
GROUP = f"assay/{ROUTE}/{HALLMARK}"
DIGEST = "sha256:" + "d" * 64
GATEWAY_URL = "http://litellm.test"
RENDERED = RenderedPrompt(system="Reply with JSON only.", prompt="Summarise: it broke.")
PARAMETERS = GenerationParameters(temperature=0.0, max_tokens=64)
PRICES = {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}


class Upstream:
    """Answers like the stub server, streaming when asked to; keeps every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        payload = json.loads(request.content)
        status, body = reply(payload)
        if status == 200 and payload.get("stream") is True:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events(body, include_usage=True)),
            )
        return httpx.Response(status, json=body)

    def payload(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)


@pytest.fixture
def upstream() -> Upstream:
    return Upstream()


@pytest.fixture
def fake(upstream, monkeypatch) -> FakeLiteLLM:
    monkeypatch.setenv(UPSTREAM_KEY_ENV, UPSTREAM_KEY)
    made = FakeLiteLLM(master_key=MASTER, upstream=httpx.MockTransport(upstream))
    deploy(made)
    made.add_key(SERVICE, alias="assay-service", models=["assay-governed"])
    yield made
    made.close()


def admin(fake: FakeLiteLLM) -> httpx.Client:
    return httpx.Client(
        transport=fake.transport(),
        base_url=GATEWAY_URL,
        headers={"Authorization": f"Bearer {MASTER}"},
    )


def deploy(fake: FakeLiteLLM, *, hallmark: str = HALLMARK, priced: bool = True) -> None:
    """A deployment as the controller writes one (docs/gateway.md, What the
    controller writes): the hallmark's own model group, in the access group."""
    with admin(fake) as client:
        response = client.post(
            "/model/new",
            json={
                "model_name": model_group(ROUTE, hallmark),
                "litellm_params": {
                    "model": "openai/stub-model",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "os.environ/" + UPSTREAM_KEY_ENV,
                    "extra_headers": {HALLMARK_HEADER: hallmark},
                    **(PRICES if priced else {}),
                },
                "model_info": {
                    "id": hallmark,
                    "access_groups": ["assay-governed"],
                    "assay_managed": True,
                },
            },
        )
    assert response.status_code == 200, response.text


def gateway_over(handler, **config) -> LiteLLMGateway:
    return LiteLLMGateway(
        LiteLLMConfig(base_url=GATEWAY_URL, service_key=SecretStr(SERVICE), **config),
        transport=httpx.MockTransport(handler),
    )


def call(*, stream: bool = False, **changes) -> Call:
    endpoint = InvokeEndpoint(
        base_url="http://upstream.test/v1", model="stub-model", stream=stream
    )
    fields = {
        "endpoint_name": "stub",
        "endpoint": endpoint,
        "rendered": RENDERED,
        "parameters": PARAMETERS,
        "hallmark_id": HALLMARK,
        "route": ROUTE,
        "variant": "canary",
        "prompt_digest": DIGEST,
        **changes,
    }
    return Call(**fields)


class Seen:
    """The fake, with every request Assay sent it kept."""

    def __init__(self, fake: FakeLiteLLM) -> None:
        self.fake = fake
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.fake(request)


# --------------------------------------------------------------------------- #
# What a call carries
# --------------------------------------------------------------------------- #
def test_a_call_goes_to_the_hallmarks_group_with_the_service_key_and_its_metadata(
    fake, upstream
):
    seen = Seen(fake)
    gateway = gateway_over(seen)

    answer = gateway.complete(call())

    [sent] = seen.requests
    assert str(sent.url) == f"{GATEWAY_URL}/chat/completions"
    assert sent.headers["Authorization"] == f"Bearer {SERVICE}"
    body = json.loads(sent.content)
    assert body["model"] == GROUP
    assert body["metadata"] == {
        "tags": ["assay", f"assay-route:{ROUTE}", f"assay-hallmark:{HALLMARK}"],
        "assay_hallmark_id": HALLMARK,
        "assay_route": ROUTE,
        "assay_variant": "canary",
        "assay_prompt_digest": DIGEST,
    }
    assert "guardrails" not in body  # none installed
    assert (body["temperature"], body["max_tokens"]) == (0.0, 64)

    # The gateway called the upstream with the deployment's model, key and
    # headers -- never the service key -- and nothing meant for the proxy.
    [forwarded] = upstream.requests
    assert forwarded.headers["Authorization"] == f"Bearer {UPSTREAM_KEY}"
    assert forwarded.headers[HALLMARK_HEADER] == HALLMARK
    assert upstream.payload()["model"] == "stub-model"
    assert "metadata" not in upstream.payload()

    usage = reply(upstream.payload())[1]["usage"]
    assert answer.model == "stub-model"
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (
        usage["prompt_tokens"],
        usage["completion_tokens"],
    )
    assert answer.deployment == HALLMARK
    assert answer.call_id
    assert answer.cost_usd == pytest.approx(
        usage["prompt_tokens"] * 1e-6 + usage["completion_tokens"] * 2e-6
    )
    gateway.close()


def test_a_streamed_answer_comes_through_as_it_streams_and_is_timed(fake, upstream):
    gateway = gateway_over(fake)

    answer = gateway.complete(call(stream=True))

    assert upstream.payload()["stream"] is True
    assert json.loads(answer.text)["priority"] == "p3"
    assert answer.ttft_ms is not None and answer.ttft_ms <= answer.latency_ms
    assert answer.usage.estimated is False
    # A stream carries no cost header: invoke prices it with Assay's table.
    # The gateway still counted what it cost, from the usage chunk.
    assert answer.cost_usd is None
    assert answer.deployment == HALLMARK
    assert fake.calls[-1]["cost"] > 0


def test_an_installed_guardrail_is_named_on_every_call(upstream, monkeypatch):
    monkeypatch.setenv(UPSTREAM_KEY_ENV, UPSTREAM_KEY)
    guarded = FakeLiteLLM(
        master_key=MASTER,
        upstream=httpx.MockTransport(upstream),
        guardrails=[
            {
                "guardrail_name": "assay-policy",
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "patterns": [
                        {"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"}
                    ],
                },
            }
        ],
    )
    deploy(guarded)
    guarded.add_key(SERVICE, alias="assay-service", models=["assay-governed"])
    seen = Seen(guarded)
    gateway = gateway_over(seen, guardrail_name="assay-policy")

    gateway.complete(call(rendered=RenderedPrompt(prompt="mail jane.doe@example.com back")))

    assert json.loads(seen.requests[0].content)["guardrails"] == ["assay-policy"]
    sent = upstream.payload()["messages"][-1]["content"]
    assert sent == "mail [EMAIL_REDACTED] back"


def test_a_call_that_names_no_route_or_hallmark_is_not_sent(fake):
    seen = Seen(fake)
    gateway = gateway_over(seen)
    with pytest.raises(ValueError, match="route and its hallmark"):
        gateway.complete(call(route=None))
    with pytest.raises(ValueError, match="route and its hallmark"):
        gateway.complete(call(hallmark_id=None))
    assert seen.requests == []


def test_the_group_and_the_tags_name_the_route_and_the_hallmark():
    assert model_group(ROUTE, HALLMARK) == GROUP
    assert call_tags(ROUTE, HALLMARK) == [
        "assay",
        "assay-route:support/summary",
        f"assay-hallmark:{HALLMARK}",
    ]


@pytest.mark.parametrize(
    ("header", "cost"),
    [("0.00012", 0.00012), ("0", 0.0), ("nan", None), ("-1", None), ("cheap", None)],
)
def test_only_a_cost_is_taken_for_a_cost(header, cost):
    assert gateway_cost(httpx.Headers({"x-litellm-response-cost": header})) == cost
    assert gateway_cost(httpx.Headers()) is None


# --------------------------------------------------------------------------- #
# What its refusals mean
# --------------------------------------------------------------------------- #
def _answering(status: int, body, headers: dict | None = None) -> LiteLLMGateway:
    return gateway_over(lambda _: httpx.Response(status, json=body, headers=headers or {}))


def _envelope(message, kind=None, status: int = 400) -> dict:
    return {"error": {"message": message, "type": kind, "param": None, "code": str(status)}}


def test_a_spent_tag_budget_is_budget_exceeded_with_a_retry_after():
    body = _envelope(
        f"Budget has been exceeded! Tag=assay-route:{ROUTE} Current cost: 0.5, Max budget: 0.5",
        "budget_exceeded",
        422,
    )
    with pytest.raises(BudgetExceededError) as caught:
        _answering(422, body).complete(call())
    error = caught.value
    assert (error.code, error.http_status) == ("budget_exceeded", 429)
    assert error.details["enforced_by"] == "gateway"
    assert error.details["route"] == ROUTE
    assert error.headers == {"Retry-After": "60"}  # the gateway did not say

    with pytest.raises(BudgetExceededError) as caught:
        _answering(422, body, {"Retry-After": "120"}).complete(call())
    assert caught.value.headers == {"Retry-After": "120"}


def test_a_content_filter_block_names_the_pattern_and_never_what_it_matched():
    body = _envelope(
        {"error": "Content blocked: us_ssn pattern detected", "pattern": "us_ssn"}
    )
    with pytest.raises(GuardrailBlockedError) as caught:
        _answering(400, body).complete(call())
    error = caught.value
    assert (error.code, error.http_status) == ("guardrail_blocked", 422)
    assert (error.details["pattern"], error.details["side"]) == ("us_ssn", "gateway")


def test_a_blocked_word_is_reported_without_the_word():
    word = "project-zeus"
    body = _envelope({"error": f"Content blocked: keyword '{word}' detected", "keyword": word})
    with pytest.raises(GuardrailBlockedError) as caught:
        _answering(400, body).complete(call())
    assert caught.value.details["pattern"] == BLOCKED_WORDS
    assert word not in json.dumps(caught.value.to_dict())


@pytest.mark.parametrize(
    ("message", "pattern"),
    [
        ({"error": "Content blocked: card", "pattern": "4111 1111 1111 1111"}, GATEWAY_FILTER),
        ({"error": "Content blocked: something"}, GATEWAY_FILTER),
        ("Content blocked: email pattern detected", GATEWAY_FILTER),
        ({"error": "not a block", "pattern": "email"}, None),
        ("Invalid model name", None),
        (None, None),
    ],
)
def test_only_a_pattern_name_is_taken_from_a_block(message, pattern):
    assert blocked_pattern(message) == pattern


def test_a_refused_group_names_both_causes_and_passes_on_nothing_of_the_gateways():
    body = _envelope(
        f"key not allowed to access model. This key can only access models=['x']. "
        f"Tried to access {GROUP}",
        "key_model_access_denied",
        403,
    )
    with pytest.raises(UpstreamError) as caught:
        _answering(403, body).complete(call())
    error = caught.value
    assert error.code == "upstream_failed"
    assert "no deployment for the hallmark" in error.message
    assert "service key cannot reach" in error.message
    assert "can only access" not in error.message
    assert (error.details["status"], error.details["gateway_error"]) == (
        403,
        "key_model_access_denied",
    )


def test_a_missing_deployment_says_reconciling_writes_it():
    body = _envelope(f"Invalid model name passed in model={GROUP}.", "invalid_request_error")
    with pytest.raises(UpstreamError, match="no deployment for hallmark"):
        _answering(400, body).complete(call())


def test_a_service_key_the_gateway_does_not_know_says_so():
    body = _envelope("Authentication Error, invalid proxy key", "auth_error", 401)
    with pytest.raises(UpstreamError, match="did not accept Assay's service key") as caught:
        _answering(401, body).complete(call())
    assert caught.value.details["status"] == 401


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json=_envelope("upstream went away", None, 500)),
        httpx.Response(502, text="<html>bad gateway</html>"),
        httpx.Response(400, json={"detail": "not litellm's envelope"}),
    ],
)
def test_any_other_error_is_a_plain_upstream_failure(response):
    gateway = gateway_over(lambda _: response)
    with pytest.raises(UpstreamError) as caught:
        gateway.complete(call())
    assert type(caught.value) is UpstreamError
    assert caught.value.message == f"the LiteLLM gateway answered HTTP {response.status_code}"


def test_a_block_sent_mid_stream_is_a_guardrail_block():
    blocked = _envelope(
        {"error": "Content blocked: email pattern detected", "pattern": "email"}
    )
    gateway = gateway_over(
        lambda _: httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(blocked)}\n\n".encode(),
        )
    )
    with pytest.raises(GuardrailBlockedError) as caught:
        gateway.complete(call(stream=True))
    assert caught.value.details["pattern"] == "email"


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ConnectTimeout])
def test_an_unreachable_gateway_is_upstream_unavailable_and_nothing_falls_back(
    failure, upstream
):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise failure(f"cannot reach {GATEWAY_URL}", request=request)

    with pytest.raises(UpstreamUnavailableError) as caught:
        gateway_over(refuse).complete(call())
    error = caught.value
    assert (error.code, error.http_status) == ("upstream_unavailable", 502)
    assert "litellm.test" not in error.message
    assert upstream.requests == []  # the endpoint itself is never called instead


def test_a_gateway_that_does_not_answer_in_time_is_an_upstream_failure():
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(UpstreamError, match="did not answer within") as caught:
        gateway_over(slow).complete(call())
    assert type(caught.value) is UpstreamError


def test_the_fake_labels_every_answer(fake):
    gateway = gateway_over(lambda request: _labelled(fake, request))
    gateway.complete(call())


def _labelled(fake: FakeLiteLLM, request: httpx.Request) -> httpx.Response:
    response = fake(request)
    assert response.headers[FAKE_HEADER] == "litellm"
    return response
