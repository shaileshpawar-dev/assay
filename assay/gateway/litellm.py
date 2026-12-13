"""The ``litellm`` adapter: calls go through LiteLLM's proxy (Phase 3,
docs/gateway.md, Under LiteLLM).

Each call goes to the hallmark's own model group, ``assay/<route>/<hallmark
id>``, with Assay's service key -- the only key Assay calls with. Its
metadata names the hallmark, the route, the variant and the prompt digest,
and its tags (``assay``, ``assay-route:<route>``, ``assay-hallmark:<id>``)
let the gateway's spend log and tag budgets be cut by route and by hallmark.
When a content-filter guardrail is installed, each call names it.

Invoke has already decided the call -- placement, the release guard, Assay's
own budget and guardrail checks -- before it reaches the gateway; the
gateway's limits are a second line, not the first. Its refusals mean what
Assay's own do:

- a tag budget spent (``budget_exceeded``): ``BudgetExceededError``;
- the content filter (``Content blocked: ...``): ``GuardrailBlockedError``,
  naming the pattern, never what it matched;
- the service key refused, or no deployment for the hallmark: an
  ``UpstreamError`` that says so;
- the proxy unreachable: ``UpstreamUnavailableError``. Assay never falls back
  to calling the upstream itself: that would skip the gateway's limits.

The cost of a call is the gateway's (``x-litellm-response-cost``) when it
sends one, and the deployment that answered and the gateway's id for the
call (``x-litellm-model-id``, ``x-litellm-call-id``) are traced with it.
"""

from __future__ import annotations

import math
import re
import threading
from typing import Any

import httpx
from pydantic import SecretStr

from assay.core.config import LiteLLMConfig
from assay.core.exceptions import (
    AssayError,
    BudgetExceededError,
    GuardrailBlockedError,
    UpstreamError,
    UpstreamUnavailableError,
)
from assay.gateway.contract import Call, Reply
from assay.gateway.guardrails import BLOCKED_WORDS
from assay.gateway.wire import HALLMARK_HEADER, chat_payload, post_chat, usage_of

# The model groups Assay governs are all under this prefix.
GROUP_PREFIX = "assay"
COST_HEADER = "x-litellm-response-cost"
DEPLOYMENT_HEADER = "x-litellm-model-id"
CALL_ID_HEADER = "x-litellm-call-id"
LABEL = "the LiteLLM gateway"
# How long a caller is told to wait after the gateway's own budget refusal,
# when the gateway does not say: Assay's own count still had budget left, so
# it cannot say when the gateway's will.
DEFAULT_RETRY_AFTER_SECONDS = 60
# What a gateway's block is reported as when it names no pattern Assay can
# show: a pattern name is an identifier, never matched text.
GATEWAY_FILTER = "gateway_content_filter"
_PATTERN_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,100}$")


def model_group(route: str, hallmark_id: str) -> str:
    """The hallmark's own model group in the gateway."""
    return f"{GROUP_PREFIX}/{route}/{hallmark_id}"


def call_tags(route: str, hallmark_id: str) -> list[str]:
    """The tags every call carries, so the gateway's spend can be cut by
    route and by hallmark, and a route's tag budget applies."""
    return [GROUP_PREFIX, f"assay-route:{route}", f"assay-hallmark:{hallmark_id}"]


def placed(call: Call) -> tuple[str, str]:
    """The call's route and hallmark: a call through the gateway names both,
    since together they name the model group it goes to."""
    if call.route is None or call.hallmark_id is None:
        raise ValueError("a call through the gateway names its route and its hallmark")
    return call.route, call.hallmark_id


def call_metadata(call: Call) -> dict[str, Any]:
    """The metadata a call carries: its tags and what Assay decided."""
    route, hallmark_id = placed(call)
    named = {
        "assay_hallmark_id": hallmark_id,
        "assay_route": route,
        "assay_variant": call.variant,
        "assay_prompt_digest": call.prompt_digest,
    }
    return {
        "tags": call_tags(route, hallmark_id),
        **{key: value for key, value in named.items() if value is not None},
    }


def gateway_cost(headers: httpx.Headers) -> float | None:
    """The call's cost as the gateway reports it, or None when it reports
    none, or one that is not a cost."""
    raw = headers.get(COST_HEADER)
    if raw is None:
        return None
    try:
        cost = float(raw)
    except ValueError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def _retry_after(headers: httpx.Headers) -> int:
    try:
        seconds = int(float(headers.get("retry-after", "")))
    except ValueError:
        return DEFAULT_RETRY_AFTER_SECONDS
    return min(max(seconds, 1), 86_400)


def _error_block(body: Any) -> dict[str, Any] | None:
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else None


def blocked_pattern(message: Any) -> str | None:
    """The pattern a content-filter block names, if ``message`` is one.

    LiteLLM's content filter answers a block with a message object carrying
    ``Content blocked: ...`` and the pattern's name. Only a name is taken from
    it: a block by a blocked word is reported as ``blocked_words``, and
    anything else as ``gateway_content_filter``, because the rest of the
    message can carry the text that matched.
    """
    if isinstance(message, dict):
        text = message.get("error")
        if not (isinstance(text, str) and text.startswith("Content blocked")):
            return None
        if "keyword" in message:
            return BLOCKED_WORDS
        pattern = message.get("pattern")
        if isinstance(pattern, str) and _PATTERN_NAME.match(pattern):
            return pattern
        return GATEWAY_FILTER
    if isinstance(message, str) and message.startswith("Content blocked"):
        return GATEWAY_FILTER
    return None


def refusal_of(
    call: Call, status: int | None, body: Any, headers: httpx.Headers
) -> AssayError | None:
    """What an error answer from the gateway means. None leaves it a plain
    upstream failure. The gateway's own message is never passed on: it can
    name the key, and a block's can carry the text that matched."""
    error = _error_block(body)
    if error is None:
        return None
    kind = error.get("type")
    message = error.get("message")
    named = {"route": call.route, "hallmark": call.hallmark_id, "enforced_by": "gateway"}
    if kind == "budget_exceeded" or (
        isinstance(message, str) and message.startswith("Budget has been exceeded")
    ):
        seconds = _retry_after(headers)
        return BudgetExceededError(
            f"the gateway refused the call: a budget it holds for route {call.route!r} "
            f"is spent (retry in {seconds}s)",
            retry_after_seconds=seconds,
            **named,
        )
    pattern = blocked_pattern(message)
    if pattern is not None:
        what = (
            "a word the policy blocks"
            if pattern == BLOCKED_WORDS
            else f"the gateway's content filter {pattern!r}"
        )
        return GuardrailBlockedError(
            f"the call was blocked by the gateway: {what} matched "
            "(what it matched is not reported)",
            pattern=pattern,
            side="gateway",
            **named,
        )
    said = {
        "endpoint": call.endpoint_name,
        "status": status,
        "gateway_error": kind if isinstance(kind, str) else None,
    }
    if status == 401:
        return UpstreamError(f"{LABEL} did not accept Assay's service key (HTTP 401)", **said)
    if status == 403 or kind == "key_model_access_denied":
        # The service key reaches the governed access group only, so a group
        # with no deployment in it is refused as one the key cannot reach.
        return UpstreamError(
            f"{LABEL} refused the call to "
            f"{model_group(call.route or '?', call.hallmark_id or '?')!r} (HTTP {status}): "
            "it holds no deployment for the hallmark in the governed access group -- "
            "reconciling the gateway writes it -- or Assay's service key cannot reach "
            "that group",
            **said,
        )
    if isinstance(message, str) and "Invalid model name" in message:
        return UpstreamError(
            f"{LABEL} holds no deployment for hallmark {call.hallmark_id} on route "
            f"{call.route!r}; reconciling the gateway writes it",
            **said,
        )
    return None


class LiteLLMGateway:
    """Calls the LiteLLM proxy over one shared HTTP client, with Assay's
    service key."""

    name = "litellm"
    provider = "litellm"

    def __init__(
        self, config: LiteLLMConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        if config.service_key is None:
            raise ValueError("the litellm adapter needs Assay's service key")
        self.config = config
        self._service_key: SecretStr = config.service_key
        # For tests: an httpx transport in place of the network.
        self._transport = transport
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()

    def http(self) -> httpx.Client:
        """The one client every call shares (see ``DirectGateway.http``)."""
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(transport=self._transport, follow_redirects=False)
            return self._http

    def close(self) -> None:
        with self._lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def complete(self, call: Call) -> Reply:
        route, hallmark_id = placed(call)
        endpoint = call.endpoint
        payload = chat_payload(
            model_group(route, hallmark_id),
            call.rendered,
            call.parameters,
            stream=endpoint.stream,
        )
        payload["metadata"] = call_metadata(call)
        if self.config.guardrail_name is not None:
            payload["guardrails"] = [self.config.guardrail_name]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._service_key.get_secret_value()}",
            HALLMARK_HEADER: hallmark_id,
        }
        answer = post_chat(
            self.http(),
            call.endpoint_name,
            self.config.base_url.rstrip("/") + "/chat/completions",
            payload,
            headers,
            # The hallmark's endpoint's limit: the gateway carries the call
            # to that endpoint, whose limit does not change on the way.
            endpoint.timeout_seconds,
            label=LABEL,
            refusal=lambda status, body, sent: refusal_of(call, status, body, sent),
            unavailable=UpstreamUnavailableError,
        )
        return Reply(
            text=answer.text,
            usage=usage_of(answer.usage, call.rendered, answer.text),
            model=endpoint.model,
            latency_ms=answer.latency_ms,
            ttft_ms=answer.ttft_ms,
            cost_usd=gateway_cost(answer.headers),
            deployment=answer.headers.get(DEPLOYMENT_HEADER),
            call_id=answer.headers.get(CALL_ID_HEADER),
        )
