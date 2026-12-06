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
4. refuses the call with ``budget_exceeded`` once the route has spent the
   budget the policy in force gives it for the period (Phase 3,
   docs/gateway.md, Policy);
5. renders the version in the sandbox with the caller's variables, and holds
   the rendered prompt to the policy's guardrails: a match is masked, or
   blocks the call with ``guardrail_blocked`` before anything is sent;
6. calls the endpoint with the version's generation parameters, ``max_tokens``
   held to the policy's cap -- streamed, where the endpoint streams, to time
   the first token -- and assembles the whole answer;
7. holds the answer to the guardrails too, then checks it against the
   version's output schema, and says whether it holds rather than hiding an
   answer that does not;
8. records a trace naming the hallmark, the route, the digest and what the
   guardrails did -- never the text a guardrail blocked.

The gateway section of the policy is read for every call, so a change to a
budget, a guardrail or the cap applies from the next call. Shadow hallmarks
get the same variables once the caller has its answer, under the same rules.
What they return is traced, never shown to the caller, and a shadow that fails
changes nothing for the caller.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from assay.core.config import InvokeEndpoint, Settings, get_settings
from assay.core.exceptions import (
    AssayError,
    ConfigurationError,
    GuardrailBlockedError,
    HallmarkError,
    HallmarkStaleError,
    NoValidHallmarkError,
    PromptOutputError,
    UpstreamError,
)
from assay.core.logging import get_logger
from assay.gateway.budgets import enforce_budget
from assay.gateway.guardrails import BLOCKED_WORDS, screen, verdict
from assay.llmops.prompts.spec import (
    GenerationParameters,
    PromptSpec,
    RenderedPrompt,
    parse_prompt,
    render,
    validate_output,
)
from assay.llmops.providers.base import estimate_tokens
from assay.policy.spec import GatewayRules, GuardrailRules
from assay.registry.artifacts import ArtifactRepository
from assay.release.dependencies import check_upstream, policy_for_scope
from assay.release.guard import ReleaseGuard, get_release_guard
from assay.release.hallmarks import Hallmark, HallmarkStore, get_hallmark_store
from assay.release.routes import Route, RouteStore, get_route_store
from assay.schemas.llm import TokenUsage

logger = get_logger(__name__)

# The provider name traces carry for an invoked route.
PROVIDER = "openai_compatible"
# The header naming the calling hallmark to the endpoint, so its logs -- and
# the stub upstream's injected faults -- can tell one hallmark's calls apart.
HALLMARK_HEADER = "X-Assay-Hallmark"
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
    # Time to the first content chunk, when the answer was streamed.
    ttft_ms: float | None = None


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
    # The guardrail patterns that masked part of the prompt or the answer.
    masked: dict[str, list[str]] = field(default_factory=dict)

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
            "ttft_ms": self.reply.ttft_ms,
            "cost_usd": self.cost_usd,
            "trace_id": self.trace_id,
            "shadows": list(self.shadows),
            "masked": {
                "input": list(self.masked.get("input", [])),
                "output": list(self.masked.get("output", [])),
            },
        }


@dataclass(frozen=True)
class Answered:
    """One call answered under the gateway's rules, and traced."""

    reply: Reply
    output: Any
    valid: bool
    problems: list[str]
    cost_usd: float
    trace_id: str | None
    masked: dict[str, list[str]]


def capped(parameters: GenerationParameters, cap: int | None) -> GenerationParameters:
    """The generation parameters with ``max_tokens`` held to the policy's cap:
    the cap where the version asks for none or for more, else its own."""
    if cap is None:
        return parameters
    asked = parameters.max_tokens
    return parameters.model_copy(
        update={"max_tokens": cap if asked is None else min(asked, cap)}
    )


def screened_input(
    rendered: RenderedPrompt, rules: GuardrailRules
) -> tuple[RenderedPrompt, list[str], str | None]:
    """The rendered prompt as it is sent -- masked where the guardrails mask --
    the patterns that masked it, and the one that blocks it, if one does."""
    masked: list[str] = []
    parts: dict[str, str | None] = {}
    for part in ("system", "prompt"):
        text = getattr(rendered, part)
        if text is None:
            parts[part] = None
            continue
        result = screen(text, rules, "input")
        if result.blocked is not None:
            return rendered, [], result.blocked
        parts[part] = result.text
        masked += result.masked
    return (
        RenderedPrompt(system=parts["system"], prompt=parts["prompt"] or ""),
        list(dict.fromkeys(masked)),
        None,
    )


def blocked_error(target: Target, pattern: str, side: str) -> GuardrailBlockedError:
    """The refusal of a blocked call: it names the pattern and the side, never
    the text the pattern matched."""
    what = (
        "a word the policy blocks"
        if pattern == BLOCKED_WORDS
        else f"the policy's guardrail {pattern!r}"
    )
    where = "the rendered prompt" if side == "input" else "the endpoint's answer"
    return GuardrailBlockedError(
        f"the call was blocked: {what} matched {where} (what it matched is not reported)",
        route=target.record.scope.route,
        hallmark=target.record.id,
        pattern=pattern,
        side=side,
    )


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
        self._http: httpx.Client | None = None
        self._http_lock = threading.Lock()

    def http(self) -> httpx.Client:
        """The one HTTP client every call shares. Making a client loads TLS
        settings and certificates -- hundreds of milliseconds -- so a client
        per call would slow every call and count the setup as its latency."""
        with self._http_lock:
            if self._http is None:
                # Redirects are not followed: the endpoint is the configured URL.
                self._http = httpx.Client(transport=self._transport, follow_redirects=False)
            return self._http

    def close(self) -> None:
        with self._http_lock:
            if self._http is not None:
                self._http.close()
                self._http = None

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

    def rules(self, target: Target) -> GatewayRules:
        """The gateway section of the policy in force for the hallmark's scope.
        It is read for every call, so a change applies from the next one."""
        return policy_for_scope(
            target.record.scope, self.settings, self.repository
        ).policy.gateway

    # -- calling ------------------------------------------------------------ #
    def call(
        self,
        name: str,
        endpoint: InvokeEndpoint,
        rendered: RenderedPrompt,
        parameters: GenerationParameters,
        *,
        hallmark_id: str | None = None,
    ) -> Reply:
        """One chat completion; no retries, so a caller's retry is the only one.

        Where the endpoint streams (``stream``, on by default) the answer is
        asked for as a stream, with its usage, and the time to its first
        content chunk is recorded; the whole answer is assembled before the
        output check, so the caller still gets one answer. An endpoint that
        answers in one piece anyway is read as such, and no TTFT is recorded
        rather than one guessed.
        """
        messages = []
        if rendered.system is not None:
            messages.append({"role": "system", "content": rendered.system})
        messages.append({"role": "user", "content": rendered.prompt})
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            **parameters.model_dump(exclude_none=True),
        }
        if endpoint.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json"}
        if hallmark_id is not None:
            headers[HALLMARK_HEADER] = hallmark_id
        if endpoint.api_key is not None:
            headers["Authorization"] = f"Bearer {endpoint.api_key.get_secret_value()}"
        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        client = self.http()
        started = time.perf_counter()  # from the request, not the client's setup
        try:
            with client.stream(
                "POST", url, json=payload, headers=headers, timeout=endpoint.timeout_seconds
            ) as response:
                if response.status_code >= 400:
                    raise UpstreamError(
                        f"endpoint {name!r} answered HTTP {response.status_code}",
                        endpoint=name,
                        status=response.status_code,
                    )
                content_type = response.headers.get("content-type", "")
                if content_type.startswith("text/event-stream"):
                    text, usage, ttft_ms = _streamed(
                        name, response, started, endpoint.timeout_seconds
                    )
                else:
                    text, usage = _answer(name, response.read())
                    ttft_ms = None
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
        return Reply(
            text,
            _usage({"usage": usage}, rendered, text),
            endpoint.model,
            round(latency_ms, 3),
            round(ttft_ms, 3) if ttft_ms is not None else None,
        )

    # -- invoking ----------------------------------------------------------- #
    def invoke(
        self, route_name: str, variables: Any, *, key: str, request_id: str
    ) -> Invocation:
        """Answer one call to ``route_name`` (see the module docstring)."""
        route, placement = self.place(route_name, key)
        target = self.target(route_name, placement.hallmark_id, "traffic")
        rules = self.rules(target)
        enforce_budget(route_name, rules.budget)
        rendered = render(target.spec, variables)
        answered = self._run(
            request_id,
            target,
            placement.variant,
            rendered,
            rules,
            extra={"key": key, "revision": route.revision},
        )
        return Invocation(
            request_id=request_id,
            placement=placement,
            target=target,
            output=answered.output,
            valid=answered.valid,
            problems=answered.problems,
            reply=answered.reply,
            cost_usd=answered.cost_usd,
            trace_id=answered.trace_id,
            shadows=tuple(h for h in route.shadow if h != placement.hallmark_id),
            masked=answered.masked,
        )

    def _run(
        self,
        request_id: str,
        target: Target,
        variant: str,
        rendered: RenderedPrompt,
        rules: GatewayRules,
        *,
        extra: dict[str, Any],
    ) -> Answered:
        """Screen the prompt, call, screen the answer, check it, and trace the
        call -- a blocked or failed one too, before raising
        ``guardrail_blocked`` or ``upstream_failed``."""
        parameters = capped(target.spec.parameters, rules.max_tokens)
        sent, masked_input, blocked = screened_input(rendered, rules.guardrails)
        if blocked is not None:
            # Nothing was sent; the prompt that matched is not stored.
            self._trace(
                request_id,
                target,
                variant,
                None,
                parameters,
                reply=None,
                status="blocked",
                error_code=GuardrailBlockedError.code,
                guardrail=verdict((), blocked),
                extra={**extra, "guardrail_side": "input"},
            )
            raise blocked_error(target, blocked, "input")
        try:
            reply = self.call(
                target.endpoint_name,
                target.endpoint,
                sent,
                parameters,
                hallmark_id=target.record.id,
            )
        except UpstreamError as exc:
            self._trace(
                request_id,
                target,
                variant,
                sent,
                parameters,
                reply=None,
                error_code=exc.code,
                guardrail=verdict(masked_input, None),
                extra=extra,
            )
            raise
        cost = self._cost(reply)
        answer = screen(reply.text, rules.guardrails, "output")
        if answer.blocked is not None:
            # The call was made and is paid for; the answer that matched is
            # neither returned nor stored.
            self._trace(
                request_id,
                target,
                variant,
                sent,
                parameters,
                reply=reply,
                cost=cost,
                status="blocked",
                error_code=GuardrailBlockedError.code,
                guardrail=verdict((), answer.blocked),
                keep_output=False,
                extra={**extra, "guardrail_side": "output"},
            )
            raise blocked_error(target, answer.blocked, "output")
        reply = dataclasses.replace(reply, text=answer.text)
        output, valid, problems = checked_output(target.spec, reply.text)
        masked = {"input": masked_input, "output": list(answer.masked)}
        trace_id = self._trace(
            request_id,
            target,
            variant,
            sent,
            parameters,
            reply=reply,
            cost=cost,
            guardrail=verdict([*masked_input, *answer.masked], None),
            extra={
                **extra,
                "valid": valid,
                **({"problems": problems} if problems else {}),
                **(
                    {"masked": {k: v for k, v in masked.items() if v}}
                    if any(masked.values())
                    else {}
                ),
            },
        )
        return Answered(reply, output, valid, problems, cost, trace_id, masked)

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
                rules = self.rules(target)
                # A shadow's calls cost the same: past the budget, it is not called.
                enforce_budget(route_name, rules.budget)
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
                answered = self._run(
                    request_id,
                    target,
                    "shadow",
                    rendered,
                    rules,
                    extra={"mirrors": request_id},
                )
            except GuardrailBlockedError as exc:
                outcome.update(status="blocked", code=exc.code, detail=exc.message)
                outcomes.append(outcome)
                continue
            except UpstreamError as exc:
                outcome.update(status="failed", code=exc.code, detail=exc.message)
                outcomes.append(outcome)
                continue
            except Exception as exc:  # pragma: no cover - defensive
                outcome.update(status="failed", detail=type(exc).__name__)
                logger.exception("invoke.shadow_failed", extra={"route": route_name})
                outcomes.append(outcome)
                continue
            outcome.update(status="answered", valid=answered.valid, trace_id=answered.trace_id)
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
        rendered: RenderedPrompt | None,
        parameters: GenerationParameters,
        *,
        reply: Reply | None,
        cost: float = 0.0,
        status: str | None = None,
        error_code: str | None = None,
        guardrail: str | None = None,
        keep_output: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> str | None:
        """Record the call; losing a trace never fails the call. A prompt the
        guardrails blocked is passed as None, and an answer they blocked is
        not kept, so neither is stored."""
        from assay.llmops.token_tracking import TraceStore

        artifact = target.record.artifact
        status = status or ("ok" if reply is not None else "error")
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
                status=status,
                error_code=error_code,
                rendered_prompt=rendered.prompt if rendered is not None else None,
                output_text=reply.text if reply is not None and keep_output else None,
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
                ttft_ms=reply.ttft_ms if reply is not None else None,
                guardrail=guardrail,
            )
        except Exception:  # pragma: no cover - TraceStore already guards its write
            logger.exception("invoke.trace_failed", extra={"request_id": request_id})
            return None
        _count(target, reply, cost, variant, valid=(extra or {}).get("valid"), status=status)
        return trace.id


def _valid_flag(valid: Any) -> bool | None:
    """The output check's verdict, when there was one."""
    return valid if isinstance(valid, bool) else None


def _count(
    target: Target,
    reply: Reply | None,
    cost: float,
    variant: str,
    *,
    valid: Any,
    status: str = "ok",
) -> None:
    """The call in the Prometheus series every LLM call is counted in."""
    from assay.monitoring.metrics import record_llm_call

    if status == "blocked":
        outcome = "blocked"
    elif reply is None:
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
            ttft_seconds=(
                reply.ttft_ms / 1000.0
                if reply is not None and reply.ttft_ms is not None
                else None
            ),
        )
    except Exception:  # pragma: no cover - metrics never fail a call
        logger.exception("invoke.metrics_failed")


def _answer(name: str, raw: bytes) -> tuple[str, Any]:
    """The text and usage block of an answer that came in one piece."""
    try:
        body = json.loads(raw)
        text = body["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        text = None
    if not isinstance(text, str):
        raise UpstreamError(
            f"endpoint {name!r} did not answer in the chat-completions format", endpoint=name
        )
    return text, body.get("usage")


def _streamed(
    name: str, response: httpx.Response, started: float, timeout: float
) -> tuple[str, Any, float | None]:
    """The text, usage block and time to first token of a streamed answer.

    The text is the first choice's content deltas, in order; the usage comes
    from the chunk that carries it, when the endpoint sends one. An answer is
    complete only once the endpoint says so -- a finish reason, or
    ``[DONE]`` -- so a stream cut short is a failure, never half an answer.
    The timeout bounds the whole answer, not only each read.
    """
    pieces: list[str] = []
    usage: Any = None
    ttft_ms: float | None = None
    finished = False
    for line in response.iter_lines():
        if time.perf_counter() - started > timeout:
            raise UpstreamError(
                f"endpoint {name!r} did not finish its answer within {timeout:g}s",
                endpoint=name,
            )
        if not line.startswith("data:"):
            continue  # blank separators, comments, event names
        data = line[5:].strip()
        if data == "[DONE]":
            finished = True
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            chunk = None
        if not isinstance(chunk, dict):
            raise UpstreamError(
                f"endpoint {name!r} sent a stream event that is not a JSON object",
                endpoint=name,
            )
        if chunk.get("error") is not None or chunk.get("object") == "error":
            raise UpstreamError(f"endpoint {name!r} failed mid-stream", endpoint=name)
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000.0
                pieces.append(content)
            if choice.get("finish_reason"):
                finished = True
    if not finished:
        raise UpstreamError(
            f"endpoint {name!r} ended its stream before the answer was complete",
            endpoint=name,
        )
    return "".join(pieces), usage, ttft_ms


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
    """Replace the service; the one it replaces closes its connections."""
    global _SERVICE
    if _SERVICE is not None and _SERVICE is not service:
        _SERVICE.close()
    _SERVICE = service
