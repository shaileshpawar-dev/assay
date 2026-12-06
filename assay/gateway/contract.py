"""The gateway contract (Phase 3, docs/gateway.md, Adapters).

Invoke decides what serves -- where a key lands, which hallmark answers, what
is rendered and under which limits -- and a gateway only carries the call.
Every adapter answers this contract, so the release controller, usage per
hallmark and their gate items hold whichever adapter carries the calls:

- ``direct`` (the default) calls the endpoint in ``invoke.endpoints`` itself,
  as in Phase 2;
- ``litellm`` calls the LiteLLM proxy, to the hallmark's own model group.

Nothing a gateway holds is read back as a decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

    import httpx

    from assay.core.config import InvokeEndpoint, Settings
    from assay.llmops.prompts.spec import GenerationParameters, RenderedPrompt
    from assay.schemas.llm import TokenUsage


@dataclass(frozen=True)
class Call:
    """One chat completion, as invoke decided it."""

    endpoint_name: str
    endpoint: InvokeEndpoint
    rendered: RenderedPrompt
    parameters: GenerationParameters
    # The hallmark the call is made under, sent along so the upstream's logs
    # -- and the stub upstream's injected faults -- can tell its calls apart.
    hallmark_id: str | None = None


@dataclass(frozen=True)
class Reply:
    """What the upstream answered, whole, as the gateway carried it."""

    text: str
    usage: TokenUsage
    model: str
    latency_ms: float
    # Time to the first content chunk, when the answer was streamed.
    ttft_ms: float | None = None


class Gateway(Protocol):
    """What carries invoke's calls to an upstream."""

    # The adapter, as ``gateway.adapter`` names it.
    name: str
    # The provider that traces and metrics name for its calls.
    provider: str

    def complete(self, call: Call) -> Reply:
        """Answer one call whole, or raise ``UpstreamError``. No retries: a
        caller's retry is the only one."""
        ...

    def close(self) -> None:
        """Release the gateway's connections."""
        ...


def gateway_for(
    settings: Settings, *, transport: httpx.BaseTransport | None = None
) -> Gateway:
    """The adapter ``gateway.adapter`` names; its type admits only the adapters
    Assay has. ``transport`` replaces the network, for tests."""
    from assay.gateway.direct import DirectGateway

    adapters: dict[str, Callable[[], Gateway]] = {
        "direct": lambda: DirectGateway(transport=transport),
    }
    return adapters[settings.gateway.adapter]()
