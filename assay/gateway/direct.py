"""The ``direct`` adapter: Assay calls the endpoint itself (Phase 3,
docs/gateway.md, Adapters).

The endpoint is the one ``invoke.endpoints`` names for the hallmark -- never
one from a request -- called as in Phase 2. Under ``direct`` Assay holds each
call to the policy's budget and guardrails at its own invoke boundary, as the
release guard holds it to its hallmark. It routes nothing, balances nothing
and issues no keys: it is not a second gateway.
"""

from __future__ import annotations

import threading

import httpx

from assay.gateway.contract import Call, Reply
from assay.gateway.wire import HALLMARK_HEADER, chat_payload, post_chat, usage_of


class DirectGateway:
    """Calls the configured endpoint over one shared HTTP client."""

    name = "direct"
    provider = "openai_compatible"

    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        # For tests: an httpx transport in place of the network.
        self._transport = transport
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()

    def http(self) -> httpx.Client:
        """The one client every call shares. Making a client loads TLS settings
        and certificates -- hundreds of milliseconds -- so a client per call
        would slow every call and count the setup as its latency."""
        with self._lock:
            if self._http is None:
                # Redirects are not followed: the endpoint is the configured URL.
                self._http = httpx.Client(transport=self._transport, follow_redirects=False)
            return self._http

    def close(self) -> None:
        with self._lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def complete(self, call: Call) -> Reply:
        endpoint = call.endpoint
        headers = {"Content-Type": "application/json"}
        if call.hallmark_id is not None:
            headers[HALLMARK_HEADER] = call.hallmark_id
        if endpoint.api_key is not None:
            headers["Authorization"] = f"Bearer {endpoint.api_key.get_secret_value()}"
        answer = post_chat(
            self.http(),
            call.endpoint_name,
            endpoint.base_url.rstrip("/") + "/chat/completions",
            chat_payload(
                endpoint.model, call.rendered, call.parameters, stream=endpoint.stream
            ),
            headers,
            endpoint.timeout_seconds,
        )
        return Reply(
            text=answer.text,
            usage=usage_of(answer.usage, call.rendered, answer.text),
            model=endpoint.model,
            latency_ms=answer.latency_ms,
            ttft_ms=answer.ttft_ms,
        )
