"""Invoking a prompt route (Phase 2, docs/hallmarks.md, Invoke).

A caller names a route, never a prompt version. Each call:

1. places its split key -- by default the request id -- on the route's
   traffic with a hash, so one key lands on the same hallmark for as long as
   the traffic stays the same, and the shares follow the weights;
2. has the release guard authorise that hallmark: ``no_valid_hallmark``, or
   ``hallmark_stale`` where the policy says a stale route refuses;
3. checks the route still calls the endpoint the hallmark names, serving the
   model it names, and that the prompt version's record still bears the
   hallmark's digest -- so what is rendered is what was decided on;
4. renders the version in the sandbox with the caller's variables;
5. calls the endpoint with the version's generation parameters;
6. checks the output against the version's output schema, and says whether it
   holds rather than hiding an answer that does not;
7. records a trace naming the hallmark, the route and the digest.

Shadow hallmarks get the same variables once the caller has its answer. What
they return is traced, never shown to the caller, and a shadow that fails
changes nothing for the caller.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from assay.core.config import InvokeEndpoint, Settings, get_settings
from assay.core.exceptions import (
    AssayError,
    ConfigurationError,
    HallmarkError,
    HallmarkStaleError,
    NoValidHallmarkError,
    PromptOutputError,
    UpstreamError,
)
from assay.core.logging import get_logger
from assay.llmops.prompts.spec import (
    GenerationParameters,
    PromptSpec,
    RenderedPrompt,
    parse_prompt,
    render,
    validate_output,
)
from assay.llmops.providers.base import estimate_tokens
from assay.registry.artifacts import ArtifactRepository
from assay.release.dependencies import check_upstream
from assay.release.guard import ReleaseGuard, get_release_guard
from assay.release.hallmarks import Hallmark, HallmarkStore, get_hallmark_store
from assay.release.routes import Route, RouteStore, get_route_store
from assay.schemas.llm import TokenUsage

logger = get_logger(__name__)

# The provider name traces carry for an invoked route.
PROVIDER = "openai_compatible"
# Hex digits of the hash that place a key on the split: 60 bits.
_HASH_DIGITS = 15
_SCALE = float(16**_HASH_DIGITS)

Role = Literal["traffic", "shadow"]


# --------------------------------------------------------------------------- #
# The split
# --------------------------------------------------------------------------- #
def split_point(route: str, key: str) -> float:
    """Where ``key`` falls on ``route``'s split, in [0, 100)."""
    digest = hashlib.sha256(f"{route}\x00{key}".encode()).hexdigest()
    return int(digest[:_HASH_DIGITS], 16) / _SCALE * 100.0


def pick(traffic: dict[str, float], route: str, key: str) -> str:
    """The hallmark ``key`` lands on: the same one every time while the traffic is
    the same. Hallmarks are ordered by id, so the order the weights were written
    in does not matter."""
    ordered = sorted((h, w) for h, w in traffic.items() if w > 0)
    if not ordered:
        raise ValueError("the traffic gives no hallmark a share")
    point = split_point(route, key)
    total = 0.0
    for hallmark_id, weight in ordered:
        total += weight
        if point < total:
            return hallmark_id
    # The weights sum to 100 within the route store's tolerance; a point past
    # a sum a rounding short of 100 belongs to the last share.
    return ordered[-1][0]


def variant_of(route: Route, hallmark_id: str) -> str:
    """``primary`` for the hallmark that serves the route, ``canary`` for another."""
    return "primary" if hallmark_id == (route.current or route.primary()) else "canary"


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Placement:
    """Where a key lands on a route."""

    route: str
    revision: int
    key: str
    point: float
    hallmark_id: str
    variant: str
    weight: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "revision": self.revision,
            "key": self.key,
            "point": round(self.point, 6),
            "hallmark_id": self.hallmark_id,
            "variant": self.variant,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class Target:
    """An authorised hallmark, and everything needed to call under it."""

    record: Hallmark
    spec: PromptSpec
    endpoint_name: str
    endpoint: InvokeEndpoint

    def describe(self) -> dict[str, Any]:
        artifact = self.record.artifact
        return {
            "hallmark_id": self.record.id,
            "stage": self.record.scope.stage,
            "forced": self.record.forced,
            "prompt": {
                "name": artifact.name,
                "version": artifact.version,
                "digest": artifact.digest,
            },
            "upstream": {"endpoint": self.endpoint_name, "model": self.endpoint.model},
        }


@dataclass(frozen=True)
class Reply:
    """What an endpoint answered."""

    text: str
    usage: TokenUsage
    model: str
    latency_ms: float


@dataclass
class Invocation:
    """One answered call."""

    request_id: str
    placement: Placement
    target: Target
    output: Any
    valid: bool
    problems: list[str]
    reply: Reply
    cost_usd: float
    trace_id: str | None
    shadows: tuple[str, ...] = field(default_factory=tuple)

    def view(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            **self.placement.as_dict(),
            **self.target.describe(),
            "output": self.output,
            "valid": self.valid,
            "problems": self.problems,
            "usage": self.reply.usage.model_dump(),
            "latency_ms": self.reply.latency_ms,
            "cost_usd": self.cost_usd,
            "trace_id": self.trace_id,
            "shadows": list(self.shadows),
        }


def checked_output(spec: PromptSpec, text: str) -> tuple[Any, bool, list[str]]:
    """The output as the caller gets it, whether it holds, and why not."""
    try:
        return validate_output(spec, text), True, []
    except PromptOutputError as exc:
        problems = exc.details.get("problems") or [exc.message]
        return text, False, [str(p) for p in problems]


# --------------------------------------------------------------------------- #
# The service
# --------------------------------------------------------------------------- #
class InvokeService:
    """Answers calls to prompt routes, under the hallmarks the routes name."""

    def __init__(
        self,
        settings: Settings | None = None,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
        guard: ReleaseGuard | None = None,
        repository: ArtifactRepository | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._routes = routes
        self._hallmarks = hallmarks
        self._guard = guard
        self._repository = repository
        # For tests: an httpx transport in place of the network.
        self._transport = transport

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    @property
    def guard(self) -> ReleaseGuard:
        return self._guard or get_release_guard()

    @property
    def repository(self) -> ArtifactRepository:
        return self._repository or ArtifactRepository(self.hallmarks.db)

    # -- placing and authorising -------------------------------------------- #
    def place(self, route_name: str, key: str) -> tuple[Route, Placement]:
        """The route, and where ``key`` lands on its traffic."""
        route = self.routes.get(route_name)
        if route.kind != "prompt":
            raise HallmarkError(
                f"route {route_name!r} is a {route.kind} route; a model route answers "
                "POST /api/v1/predict",
                route=route_name,
            )
        weights = {h: w for h, w in route.traffic.items() if w > 0}
        if not weights:
            raise NoValidHallmarkError(
                f"route {route_name!r} has no traffic: nothing is promoted to it, or it was "
                "torn down",
                route=route_name,
            )
        point = split_point(route_name, key)
        hallmark_id = pick(weights, route_name, key)
        return route, Placement(
            route=route_name,
            revision=route.revision,
            key=key,
            point=point,
            hallmark_id=hallmark_id,
            variant=variant_of(route, hallmark_id),
            weight=weights[hallmark_id],
        )

    def target(self, route: str, hallmark_id: str, role: Role) -> Target:
        """Authorise ``hallmark_id`` on ``route`` in ``role``, and load what it covers."""
        record = self.hallmarks.find(hallmark_id)
        if record is None:
            raise NoValidHallmarkError(
                f"route {route!r} names hallmark {hallmark_id}, which does not exist",
                route=route,
                hallmark=hallmark_id,
            )
        artifact_ref = record.artifact
        if artifact_ref.kind != "prompt":
            raise HallmarkError(
                f"hallmark {record.id} covers a {artifact_ref.kind}, not a prompt",
                route=route,
                hallmark=record.id,
            )
        self.guard.authorize(
            route,
            kind="prompt",
            name=artifact_ref.name,
            version=artifact_ref.version,
            role=role,
        )
        # The guard's answer may be a few seconds old; the record about to be
        # rendered is checked now (the prompt's counterpart of B15).
        artifact = self.repository.find("prompt", artifact_ref.name, artifact_ref.version)
        if artifact is None or artifact.digest != artifact_ref.digest or not artifact.verify():
            raise NoValidHallmarkError(
                f"the record of {artifact_ref.key} no longer bears the digest hallmark "
                f"{record.id} was issued for",
                route=route,
                hallmark=record.id,
            )
        endpoint_name, endpoint = self._endpoint(route, record)
        return Target(record, parse_prompt(artifact.content), endpoint_name, endpoint)

    def _endpoint(self, route: str, record: Hallmark) -> tuple[str, InvokeEndpoint]:
        """The endpoint the hallmark covers, if configuration still agrees."""
        if record.upstream is not None:
            check = check_upstream(record.upstream, self.settings, route)
            if not check.holds:
                raise HallmarkStaleError(
                    f"hallmark {record.id} covers endpoint {record.upstream.endpoint!r} "
                    f"serving {record.upstream.model!r}, but {check.detail}; it does not call "
                    "an upstream it was not issued for",
                    route=route,
                    hallmark=record.id,
                )
            return (
                record.upstream.endpoint,
                self.settings.invoke.endpoints[record.upstream.endpoint],
            )
        # A forced hallmark may have been issued with no endpoint configured.
        resolved = self.settings.invoke.endpoint_for(route)
        if resolved is None:
            raise ConfigurationError(
                f"no endpoint is configured for route {route!r} (invoke.endpoints with "
                "invoke.routes or invoke.default_endpoint)",
                route=route,
            )
        return resolved

    # -- calling ------------------------------------------------------------ #
    def call(
        self,
        name: str,
        endpoint: InvokeEndpoint,
        rendered: RenderedPrompt,
        parameters: GenerationParameters,
    ) -> Reply:
        """One chat completion; no retries, so a caller's retry is the only one."""
        messages = []
        if rendered.system is not None:
            messages.append({"role": "system", "content": rendered.system})
        messages.append({"role": "user", "content": rendered.prompt})
        payload = {
            "model": endpoint.model,
            "messages": messages,
            **parameters.model_dump(exclude_none=True),
        }
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key is not None:
            headers["Authorization"] = f"Bearer {endpoint.api_key.get_secret_value()}"
        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        started = time.perf_counter()
        try:
            # Redirects are not followed: the endpoint is the configured URL.
            with httpx.Client(
                transport=self._transport, timeout=endpoint.timeout_seconds
            ) as client:
                response = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            raise UpstreamError(
                f"endpoint {name!r} did not answer within {endpoint.timeout_seconds:g}s",
                endpoint=name,
            ) from None
        except httpx.HTTPError as exc:
            # The exception text can carry the URL; only its kind is reported.
            raise UpstreamError(
                f"endpoint {name!r} could not be reached ({type(exc).__name__})",
                endpoint=name,
            ) from None
        latency_ms = (time.perf_counter() - started) * 1000.0
        if response.status_code >= 400:
            raise UpstreamError(
                f"endpoint {name!r} answered HTTP {response.status_code}",
                endpoint=name,
                status=response.status_code,
            )
        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            text = None
        if not isinstance(text, str):
            raise UpstreamError(
                f"endpoint {name!r} did not answer in the chat-completions format",
                endpoint=name,
            )
        return Reply(text, _usage(body, rendered, text), endpoint.model, round(latency_ms, 3))

    # -- invoking ----------------------------------------------------------- #
    def invoke(
        self, route_name: str, variables: Any, *, key: str, request_id: str
    ) -> Invocation:
        """Answer one call to ``route_name`` (see the module docstring)."""
        route, placement = self.place(route_name, key)
        target = self.target(route_name, placement.hallmark_id, "traffic")
        rendered = render(target.spec, variables)
        try:
            reply = self.call(
                target.endpoint_name, target.endpoint, rendered, target.spec.parameters
            )
        except UpstreamError as exc:
            self._trace(
                request_id,
                target,
                placement.variant,
                rendered,
                reply=None,
                error_code=exc.code,
                extra={"key": key, "revision": route.revision},
            )
            raise
        output, valid, problems = checked_output(target.spec, reply.text)
        cost = self._cost(reply)
        trace_id = self._trace(
            request_id,
            target,
            placement.variant,
            rendered,
            reply=reply,
            cost=cost,
            extra={
                "key": key,
                "revision": route.revision,
                "valid": valid,
                **({"problems": problems} if problems else {}),
            },
        )
        return Invocation(
            request_id=request_id,
            placement=placement,
            target=target,
            output=output,
            valid=valid,
            problems=problems,
            reply=reply,
            cost_usd=cost,
            trace_id=trace_id,
            shadows=tuple(h for h in route.shadow if h != placement.hallmark_id),
        )

    def resolve(self, route_name: str, key: str) -> dict[str, Any]:
        """Where ``key`` lands, and whether that hallmark would answer now --
        without calling the endpoint."""
        _, placement = self.place(route_name, key)
        try:
            target = self.target(route_name, placement.hallmark_id, "traffic")
        except (HallmarkError, ConfigurationError) as exc:
            return {
                **placement.as_dict(),
                "serves": False,
                "code": exc.code,
                "problem": exc.message,
            }
        return {**placement.as_dict(), **target.describe(), "serves": True}

    def mirror(
        self, route_name: str, hallmark_ids: Sequence[str], variables: Any, *, request_id: str
    ) -> list[dict[str, Any]]:
        """Send a call's variables to the route's shadow hallmarks. Never raises:
        nothing a shadow does reaches the caller."""
        outcomes: list[dict[str, Any]] = []
        for hallmark_id in hallmark_ids:
            outcome: dict[str, Any] = {"hallmark_id": hallmark_id}
            try:
                target = self.target(route_name, hallmark_id, "shadow")
                rendered = render(target.spec, variables)
            except AssayError as exc:
                outcome.update(status="refused", code=exc.code, detail=exc.message)
                logger.warning(
                    "invoke.shadow_refused",
                    extra={"route": route_name, "request_id": request_id, **outcome},
                )
                outcomes.append(outcome)
                continue
            except Exception as exc:  # pragma: no cover - defensive
                outcome.update(status="failed", detail=type(exc).__name__)
                logger.exception("invoke.shadow_failed", extra={"route": route_name})
                outcomes.append(outcome)
                continue
            try:
                reply = self.call(
                    target.endpoint_name, target.endpoint, rendered, target.spec.parameters
                )
            except UpstreamError as exc:
                self._trace(
                    request_id,
                    target,
                    "shadow",
                    rendered,
                    reply=None,
                    error_code=exc.code,
                    extra={"mirrors": request_id},
                )
                outcome.update(status="failed", code=exc.code, detail=exc.message)
                outcomes.append(outcome)
                continue
            except Exception as exc:  # pragma: no cover - defensive
                outcome.update(status="failed", detail=type(exc).__name__)
                logger.exception("invoke.shadow_failed", extra={"route": route_name})
                outcomes.append(outcome)
                continue
            _, valid, problems = checked_output(target.spec, reply.text)
            outcome.update(
                status="answered",
                valid=valid,
                trace_id=self._trace(
                    request_id,
                    target,
                    "shadow",
                    rendered,
                    reply=reply,
                    cost=self._cost(reply),
                    extra={
                        "mirrors": request_id,
                        "valid": valid,
                        **({"problems": problems} if problems else {}),
                    },
                ),
            )
            outcomes.append(outcome)
        return outcomes

    # -- records ------------------------------------------------------------ #
    def _cost(self, reply: Reply) -> float:
        from assay.llmops.cost import CostCalculator

        return (
            CostCalculator(self.settings)
            .compute(reply.model, PROVIDER, reply.usage)
            .total_cost_usd
        )

    def _trace(
        self,
        request_id: str,
        target: Target,
        variant: str,
        rendered: RenderedPrompt,
        *,
        reply: Reply | None,
        cost: float = 0.0,
        error_code: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        """Record the call; losing a trace never fails the call."""
        from assay.llmops.token_tracking import TraceStore

        artifact = target.record.artifact
        parameters = target.spec.parameters
        try:
            trace = TraceStore(settings=self.settings).record(
                request_id=request_id,
                provider=PROVIDER,
                model=reply.model if reply is not None else target.endpoint.model,
                usage=reply.usage if reply is not None else TokenUsage(),
                latency_ms=reply.latency_ms if reply is not None else 0.0,
                estimated_cost_usd=cost,
                prompt_name=artifact.name,
                prompt_version=str(artifact.version),
                temperature=parameters.temperature,
                max_tokens=parameters.max_tokens,
                status="ok" if reply is not None else "error",
                error_code=error_code,
                rendered_prompt=rendered.prompt,
                output_text=reply.text if reply is not None else None,
                metadata={
                    "hallmark_id": target.record.id,
                    "route": target.record.scope.route,
                    "variant": variant,
                    "prompt_digest": artifact.digest,
                    "upstream": target.endpoint_name,
                    **(extra or {}),
                },
                hallmark_id=target.record.id,
                route=target.record.scope.route,
                variant=variant,
                output_valid=_valid_flag((extra or {}).get("valid")),
            )
        except Exception:  # pragma: no cover - TraceStore already guards its write
            logger.exception("invoke.trace_failed", extra={"request_id": request_id})
            return None
        _count(target, reply, cost, variant, valid=(extra or {}).get("valid"))
        return trace.id


def _valid_flag(valid: Any) -> bool | None:
    """The output check's verdict, when there was one."""
    return valid if isinstance(valid, bool) else None


def _count(
    target: Target, reply: Reply | None, cost: float, variant: str, *, valid: Any
) -> None:
    """The call in the Prometheus series every LLM call is counted in."""
    from assay.monitoring.metrics import record_llm_call

    if reply is None:
        outcome = "error"
    elif valid is False:
        outcome = "invalid_output"
    else:
        outcome = "success"
    if variant == "shadow":
        outcome = f"shadow_{outcome}"
    try:
        record_llm_call(
            provider=PROVIDER,
            model=reply.model if reply is not None else target.endpoint.model,
            prompt_name=target.record.artifact.name,
            prompt_version=str(target.record.artifact.version),
            input_tokens=reply.usage.input_tokens if reply is not None else 0,
            output_tokens=reply.usage.output_tokens if reply is not None else 0,
            cost_usd=cost,
            latency_seconds=(reply.latency_ms / 1000.0) if reply is not None else 0.0,
            outcome=outcome,
        )
    except Exception:  # pragma: no cover - metrics never fail a call
        logger.exception("invoke.metrics_failed")


def _usage(body: Any, rendered: RenderedPrompt, text: str) -> TokenUsage:
    """The usage the endpoint reported, or an estimate marked as one."""
    block = body.get("usage") if isinstance(body, dict) else None
    if isinstance(block, dict):
        try:
            prompt_tokens = int(block.get("prompt_tokens") or 0)
            completion_tokens = int(block.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            prompt_tokens = completion_tokens = -1
        if prompt_tokens >= 0 and completion_tokens >= 0:
            return TokenUsage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
    prompt = (rendered.system or "") + rendered.prompt
    input_tokens, output_tokens = estimate_tokens(prompt), estimate_tokens(text)
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        estimated=True,
    )


_SERVICE: InvokeService | None = None


def get_invoke_service() -> InvokeService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = InvokeService()
    return _SERVICE


def set_invoke_service(service: InvokeService | None) -> None:
    global _SERVICE
    _SERVICE = service
