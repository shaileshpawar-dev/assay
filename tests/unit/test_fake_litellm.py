"""The FAKE LiteLLM proxy (assay/gateway/fake_litellm.py) does what its
docstring says.

These pin the fake, so the adapter's tests stand on known ground. They say
nothing about LiteLLM itself: where the fake's shapes are LiteLLM's, they are
LiteLLM's as its documentation describes them, and the live tests (step 8)
check them against a real proxy.
"""

from __future__ import annotations

import json

import httpx
import pytest

from assay.gateway.fake_litellm import (
    FAKE_HEADER,
    FakeLiteLLM,
    FakeLiteLLMServer,
    duration_seconds,
    hash_token,
)
from assay.gateway.wire import HALLMARK_HEADER
from assay.llmops.stub_upstream import StubUpstream, events, reply

MASTER = "sk-" + "master-" + "m" * 12
ROUTE = "support/summary"
HALLMARK = "hm_" + "b" * 32
GROUP = f"assay/{ROUTE}/{HALLMARK}"
SSN = "123-45-" + "6789"
URL = "http://litellm.test"


class Upstream:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.status = 200

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        payload = json.loads(request.content)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "down"}})
        _, body = reply({**payload, "model": "stub-text"})
        if payload.get("stream") is True:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events(body, include_usage=True)),
            )
        return httpx.Response(200, json=body)

    def last_message(self) -> str:
        return json.loads(self.requests[-1].content)["messages"][-1]["content"]


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def _filter(name: str, mode: str, *, patterns=(), words=()) -> dict:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": mode,
            "patterns": list(patterns),
            "blocked_words": list(words),
        },
    }


@pytest.fixture
def upstream() -> Upstream:
    return Upstream()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def fake(upstream, clock) -> FakeLiteLLM:
    made = FakeLiteLLM(
        master_key=MASTER,
        upstream=httpx.MockTransport(upstream),
        clock=clock,
        guardrails=[
            _filter(
                "in",
                "pre_call",
                patterns=[
                    {"pattern_type": "prebuilt", "pattern_name": "us_ssn", "action": "BLOCK"},
                    {"pattern_type": "prebuilt", "pattern_name": "email", "action": "MASK"},
                ],
                words=[{"keyword": "zeus", "action": "BLOCK"}],
            ),
            _filter(
                "out",
                "post_call",
                patterns=[
                    {
                        "pattern_type": "regex",
                        "name": "ticket_id",
                        "pattern": r"TCK-\d{4}",
                        "action": "BLOCK",
                    }
                ],
                words=[{"keyword": "internal", "action": "MASK"}],
            ),
        ],
    )
    yield made
    made.close()


def _client(fake: FakeLiteLLM, key: str = MASTER) -> httpx.Client:
    return httpx.Client(
        transport=fake.transport(), base_url=URL, headers={"Authorization": f"Bearer {key}"}
    )


def _deploy(fake: FakeLiteLLM, *, group: str = GROUP, priced: bool = True) -> str:
    with _client(fake) as admin:
        response = admin.post(
            "/model/new",
            json={
                "model_name": group,
                "litellm_params": {
                    "model": "openai/stub-model",
                    "api_base": "http://upstream.test/v1",
                    "api_key": "literal-upstream-key",
                    "extra_headers": {HALLMARK_HEADER: HALLMARK},
                    **(
                        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.001}
                        if priced
                        else {}
                    ),
                },
                "model_info": {"id": HALLMARK, "access_groups": ["assay-governed"]},
            },
        )
    assert response.status_code == 200, response.text
    return response.json()["model_id"]


def _chat(fake: FakeLiteLLM, key: str, text: str = "hello", **extra) -> httpx.Response:
    with _client(fake, key) as client:
        return client.post(
            "/chat/completions",
            json={"model": GROUP, "messages": [{"role": "user", "content": text}], **extra},
        )


# --------------------------------------------------------------------------- #
# Keys and access
# --------------------------------------------------------------------------- #
def test_every_answer_says_it_is_the_fake(fake):
    with _client(fake) as admin:
        for response in (
            admin.get("/health/liveliness"),
            admin.get("/model/info"),
            admin.get("/no/such/route"),
        ):
            assert response.headers[FAKE_HEADER] == "litellm"
    assert "FAKE" in _chat(fake, "sk-unknown").json()["error"]["message"]


def test_a_key_reaches_a_group_only_through_its_model_list(fake):
    _deploy(fake)
    service = fake.add_key(alias="assay-service", models=["assay-governed"])
    team = fake.add_key(alias="team-a", models=["gpt-4o-mini"])
    direct = fake.add_key(alias="team-b", models=[GROUP])
    everything = fake.add_key(alias="team-c", models=[])  # LiteLLM: every model

    assert _chat(fake, service).status_code == 200
    assert _chat(fake, direct).status_code == 200
    assert _chat(fake, everything).status_code == 200
    refused = _chat(fake, team)
    assert refused.status_code == 403
    assert refused.json()["error"]["type"] == "key_model_access_denied"
    assert _chat(fake, "sk-unknown").status_code == 401
    with httpx.Client(transport=fake.transport(), base_url=URL) as anonymous:
        assert anonymous.post("/chat/completions", json={"model": GROUP}).status_code == 401
    # A virtual key is not an admin key.
    with _client(fake, service) as client:
        assert client.get("/model/info").status_code == 403


def test_a_group_with_no_deployment_is_an_invalid_model(fake):
    everything = fake.add_key(models=[])
    restricted = fake.add_key(models=["assay-governed"])
    missing = _chat(fake, everything)
    assert missing.status_code == 400
    assert "Invalid model name" in missing.json()["error"]["message"]
    assert _chat(fake, restricted).status_code == 403  # the key is checked first


def test_keys_are_issued_listed_and_deleted_by_the_master_key_only(fake):
    with _client(fake) as admin:
        issued = admin.post(
            "/key/generate",
            json={"models": ["gpt-4o-mini"], "key_alias": "team-a", "team_id": "a"},
        ).json()
        assert issued["key"].startswith("sk-")
        assert issued["token"] == hash_token(issued["key"])
        info = admin.get("/key/info", params={"key": issued["key"]}).json()
        assert info["info"]["key_alias"] == "team-a"
        assert admin.get("/key/list").json()["keys"] == [issued["token"]]
        [full] = admin.get("/key/list", params={"return_full_object": "true"}).json()["keys"]
        assert (full["key_alias"], full["models"]) == ("team-a", ["gpt-4o-mini"])
        assert "key" not in full  # only the hash is listed
        assert admin.post("/key/generate", json={"key_alias": "team-a"}).status_code == 400
        deleted = admin.post("/key/delete", json={"key_aliases": ["team-a"]}).json()
        assert deleted["deleted_keys"] == [issued["token"]]
        assert admin.get("/key/info", params={"key": issued["key"]}).status_code == 404


# --------------------------------------------------------------------------- #
# Deployments
# --------------------------------------------------------------------------- #
def test_deployments_are_written_read_patched_and_deleted(fake):
    model_id = _deploy(fake)
    with _client(fake) as admin:
        assert model_id == HALLMARK
        again = admin.post(
            "/model/new",
            json={
                "model_name": GROUP,
                "litellm_params": {"model": "openai/x"},
                "model_info": {"id": HALLMARK},
            },
        )
        assert again.status_code == 400
        [entry] = admin.get("/model/info").json()["data"]
        assert entry["model_name"] == GROUP
        assert entry["model_info"]["id"] == HALLMARK
        assert entry["litellm_params"]["api_key"] == "li********"  # masked
        patched = admin.patch(
            f"/model/{HALLMARK}/update",
            json={"litellm_params": {"api_base": "http://elsewhere.test/v1"}},
        ).json()
        assert patched["litellm_params"]["api_base"] == "http://elsewhere.test/v1"
        assert patched["litellm_params"]["model"] == "openai/stub-model"  # merged
        assert admin.get("/model/info", params={"litellm_model_id": "nope"}).json() == {
            "data": []
        }
        assert admin.post("/model/delete", json={"id": HALLMARK}).status_code == 200
        assert admin.post("/model/delete", json={"id": HALLMARK}).status_code == 404
        assert admin.patch(f"/model/{HALLMARK}/update", json={}).status_code == 404


def test_a_call_is_forwarded_with_the_deployments_own_headers_only(fake, upstream):
    _deploy(fake)
    key = fake.add_key(models=["assay-governed"])
    with _client(fake, key) as client:
        answered = client.post(
            "/chat/completions",
            headers={HALLMARK_HEADER: "hm_" + "f" * 32},
            json={
                "model": GROUP,
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"tags": ["assay"]},
                "temperature": 0,
            },
        )
    assert answered.status_code == 200
    [forwarded] = upstream.requests
    assert forwarded.headers[HALLMARK_HEADER] == HALLMARK  # the deployment's, not the caller's
    assert forwarded.headers["Authorization"] == "Bearer literal-upstream-key"
    body = json.loads(forwarded.content)
    assert (body["model"], body["temperature"]) == ("stub-model", 0)
    assert "metadata" not in body
    assert answered.headers["x-litellm-model-id"] == HALLMARK
    assert answered.headers["x-litellm-model-group"] == GROUP
    assert answered.headers["x-litellm-call-id"]
    assert float(answered.headers["x-litellm-response-cost"]) > 0


def test_a_deployment_without_prices_sends_no_cost(fake):
    _deploy(fake, priced=False)
    answered = _chat(fake, fake.add_key(models=[]))
    assert answered.status_code == 200
    assert "x-litellm-response-cost" not in answered.headers


def test_upstream_failures_come_back_in_litellms_envelope(fake, upstream):
    _deploy(fake)
    key = fake.add_key(models=[])
    upstream.status = 503
    failed = _chat(fake, key)
    assert failed.status_code == 503
    assert failed.json()["error"]["code"] == "503"

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    cut_off = FakeLiteLLM(master_key=MASTER, upstream=httpx.MockTransport(unreachable))
    _deploy(cut_off)
    answered = _chat(cut_off, cut_off.add_key(models=[]))
    assert answered.status_code == 500
    assert "APIConnectionError" in answered.json()["error"]["message"]
    cut_off.close()


# --------------------------------------------------------------------------- #
# Tag budgets
# --------------------------------------------------------------------------- #
def test_a_spent_tag_budget_refuses_until_its_period_ends(fake, clock):
    _deploy(fake)
    key = fake.add_key(models=["assay-governed"])
    tag = f"assay-route:{ROUTE}"
    with _client(fake) as admin:
        made = admin.post(
            "/tag/new", json={"name": tag, "max_budget": 0.001, "budget_duration": "1d"}
        )
        assert made.status_code == 200
        assert admin.post("/tag/new", json={"name": tag}).status_code == 400

    tagged = {"metadata": {"tags": [tag]}}
    assert _chat(fake, key, **tagged).status_code == 200  # under it when it starts
    refused = _chat(fake, key, **tagged)
    assert refused.status_code == 422
    error = refused.json()["error"]
    assert error["type"] == "budget_exceeded"
    assert error["message"].startswith(f"Budget has been exceeded! Tag={tag}")
    assert _chat(fake, key).status_code == 200  # a call without the tag is not held

    clock.now += duration_seconds("1d")
    assert _chat(fake, key, **tagged).status_code == 200
    with _client(fake) as admin:
        assert (
            admin.post("/tag/update", json={"name": tag, "max_budget": 100}).status_code == 200
        )
        info = admin.post("/tag/info", json={"names": [tag]}).json()
        assert info[tag]["max_budget"] == 100
        assert [t["name"] for t in admin.get("/tag/list").json()] == [tag]
        assert admin.post("/tag/delete", json={"name": tag}).status_code == 200
        assert admin.post("/tag/update", json={"name": tag}).status_code == 404


def test_budget_durations_are_read_as_litellm_writes_them():
    assert [duration_seconds(d) for d in ("30s", "1h", "1d", "7d", "1mo")] == [
        30,
        3600,
        86_400,
        7 * 86_400,
        30 * 86_400,
    ]
    with pytest.raises(ValueError):
        duration_seconds("1w")


# --------------------------------------------------------------------------- #
# The content filter
# --------------------------------------------------------------------------- #
def test_a_pre_call_filter_blocks_or_masks_before_the_upstream_is_called(fake, upstream):
    _deploy(fake)
    key = fake.add_key(models=[])

    blocked = _chat(fake, key, f"my ssn is {SSN}", guardrails=["in"])
    assert blocked.status_code == 400
    assert blocked.json()["error"]["message"] == {
        "error": "Content blocked: us_ssn pattern detected",
        "pattern": "us_ssn",
    }
    worded = _chat(fake, key, "about Zeus", guardrails=["in"])
    assert worded.json()["error"]["message"]["keyword"] == "zeus"
    assert upstream.requests == []

    masked = _chat(fake, key, "write to jane.doe@example.com", guardrails=["in"])
    assert masked.status_code == 200
    assert upstream.last_message() == "write to [EMAIL_REDACTED]"
    # A filter applies only to the calls that name it.
    assert _chat(fake, key, f"my ssn is {SSN}").status_code == 200
    assert _chat(fake, key, "hello", guardrails=["nope"]).status_code == 400


def test_a_post_call_filter_holds_whole_and_streamed_answers(fake):
    _deploy(fake)
    key = fake.add_key(models=[])  # the upstream echoes the last message

    blocked = _chat(fake, key, "see TCK-1234", guardrails=["out"])
    assert blocked.status_code == 400
    assert blocked.json()["error"]["message"]["pattern"] == "ticket_id"
    masked = _chat(fake, key, "an internal note", guardrails=["out"])
    assert masked.json()["choices"][0]["message"]["content"] == "an [KEYWORD_REDACTED] note"

    streamed = _chat(fake, key, "see TCK-1234", guardrails=["out"], stream=True)
    assert streamed.status_code == 200  # the stream had started
    [event] = [line for line in streamed.text.splitlines() if line.startswith("data:")]
    assert json.loads(event[5:])["error"]["message"]["pattern"] == "ticket_id"
    masked_stream = _chat(fake, key, "an internal note", guardrails=["out"], stream=True)
    text = "".join(
        json.loads(line[5:])["choices"][0]["delta"].get("content", "")
        for line in masked_stream.text.splitlines()
        if line.startswith("data: {") and json.loads(line[5:]).get("choices")
    )
    assert text == "an [KEYWORD_REDACTED] note"
    assert masked_stream.text.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize(
    "entry",
    [
        {"guardrail_name": "x", "litellm_params": {"guardrail": "presidio"}},
        _filter("x", "sometimes"),
        _filter("x", "pre_call", patterns=[{"pattern_type": "prebuilt", "pattern_name": "?"}]),
        _filter("x", "pre_call", patterns=[{"pattern_type": "regex", "name": "r"}]),
        _filter("x", "pre_call", words=[{"keyword": "", "action": "BLOCK"}]),
    ],
)
def test_a_filter_the_fake_cannot_apply_is_refused_when_it_is_made(entry):
    with pytest.raises(ValueError):
        FakeLiteLLM(master_key=MASTER, guardrails=[entry])


# --------------------------------------------------------------------------- #
# Served over HTTP
# --------------------------------------------------------------------------- #
def test_the_fake_serves_over_http_and_streams_through():
    with StubUpstream(port=0) as stub:
        fake = FakeLiteLLM(master_key=MASTER)
        with FakeLiteLLMServer(fake, port=0) as server:
            with httpx.Client(
                base_url=server.base_url, headers={"Authorization": f"Bearer {MASTER}"}
            ) as admin:
                created = admin.post(
                    "/model/new",
                    json={
                        "model_name": GROUP,
                        "litellm_params": {
                            "model": "openai/stub-model",
                            "api_base": stub.base_url,
                            "api_key": "not-needed",
                        },
                        "model_info": {"id": HALLMARK},
                    },
                )
                assert created.status_code == 200
                assert created.headers[FAKE_HEADER] == "litellm"
                messages = [{"role": "user", "content": "it broke"}]
                whole = admin.post(
                    "/chat/completions", json={"model": GROUP, "messages": messages}
                )
                assert whole.status_code == 200
                assert json.loads(whole.json()["choices"][0]["message"]["content"])["summary"]
                with admin.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"model": GROUP, "messages": messages, "stream": True},
                ) as streamed:
                    assert streamed.headers["content-type"].startswith("text/event-stream")
                    lines = [line for line in streamed.iter_lines() if line]
            assert lines[-1] == "data: [DONE]"
            assert [path for path, _ in stub.calls] == [
                "/v1/chat/completions",
                "/v1/chat/completions",
            ]
        fake.close()
