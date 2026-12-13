"""A FAKE LiteLLM proxy -- not LiteLLM -- for tests and local runs (Phase 3,
docs/gateway.md, Running it).

It answers the subset of LiteLLM's proxy and admin API that Assay's
``litellm`` adapter uses, shaped as LiteLLM's documentation describes it, so
the adapter can be built and tested before the real proxy's images are
pulled. A test that passes against it is evidence about Assay's adapter,
never about LiteLLM: the same tests run against a real proxy when
``ASSAY_GATEWAY_LIVE_URL`` is set, and the key-scoping gate item is ticked
only once they pass there. Every answer it gives carries the header
``x-assay-fake: litellm``, and its error messages say FAKE.

What it does:

- **Keys.** The master key (the caller's, never generated) for admin calls;
  virtual keys from ``POST /key/generate`` with a model list (empty: every
  model, as LiteLLM reads it), an alias, metadata, a team and tags.
  ``GET /key/info``, ``GET /key/list`` (paged, 10 by default and 100 at
  most), ``GET /team/list`` and ``POST /key/delete``. It keeps
  only a key's SHA-256 for lookups, as LiteLLM does, and the raw key only to
  hand it back once.
- **Deployments.** ``POST /model/new``, ``GET /model/info`` (literal API keys
  masked), ``PATCH /model/{id}/update`` and ``POST /model/delete``. A key
  whose models name an access group reaches every deployment whose
  ``model_info.access_groups`` lists it.
- **Tags.** ``POST /tag/new``, ``/tag/update``, ``/tag/info`` and
  ``/tag/delete``, and ``GET /tag/list``: a budget per tag over a duration
  (``30s``, ``1h``, ``1d``, ``7d``, ``1mo``). A call whose tags include a
  spent one is refused with 422 ``budget_exceeded``.
- **The content filter.** Guardrails as the proxy's config gives them
  (``litellm_content_filter``: regex and prebuilt patterns and blocked
  words, each BLOCK or MASK, ``pre_call`` or ``post_call``), applied to the
  calls that name them; a block is a 400 ``Content blocked: ...``. Its
  prebuilt patterns are Assay's own regexes under LiteLLM's names
  (``assay.gateway.guardrails``); LiteLLM's may differ.
- **Calls.** ``POST /chat/completions`` (and ``/v1/...``): the key checked
  against the model group, then the call forwarded to the group's
  deployment -- its ``api_base``, its model, its key and its
  ``extra_headers``, never the caller's own headers -- streamed through as
  it streams. Answers carry ``x-litellm-model-id``, ``x-litellm-call-id``
  and ``x-litellm-model-group``, and a whole answer from a deployment with
  prices also ``x-litellm-response-cost``; its cost is added to the key's
  and the call's tags' spend.

Use it in-process as an httpx transport (``FakeLiteLLM(...).transport()``),
or serve it, with the master key from the environment::

    ASSAY_FAKE_LITELLM_MASTER_KEY=... python -m assay.gateway.fake_litellm --port 14000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import yaml

from assay.gateway.guardrails import BUILTIN_PATTERNS

FAKE_HEADER = "x-assay-fake"
FAKE_VALUE = "litellm"
MASTER_KEY_ENV = "ASSAY_FAKE_LITELLM_MASTER_KEY"
DEFAULT_PORT = 14000
COMPLETIONS_PATHS = ("/chat/completions", "/v1/chat/completions")
HEALTH_PATHS = ("/health/liveliness", "/health/readiness")
# A key whose models name this reaches every model, as LiteLLM reads it.
ALL_MODELS = "all-proxy-models"
# What a call carries for the proxy, not for the upstream.
PROXY_FIELDS = frozenset({"metadata", "guardrails", "tags", "litellm_metadata"})
# The prefix naming an OpenAI-compatible upstream in a deployment's model.
OPENAI_PREFIX = "openai/"
CONTENT_FILTER = "litellm_content_filter"
MODES = ("pre_call", "during_call", "post_call")
# Seconds in each unit of a budget duration; a month is 30 days.
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "mo": 30 * 86_400}
_DURATION = re.compile(r"^(\d+)(s|m|h|d|mo)$")
_UPDATE_PATH = re.compile(r"^/model/([^/]+)/update$")


def hash_token(key: str) -> str:
    """A key as the proxy stores it."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def duration_seconds(duration: str) -> float:
    match = _DURATION.match(duration)
    if match is None:
        raise ValueError(f"not a budget duration: {duration!r} (say 30s, 1h, 1d, 7d or 1mo)")
    return int(match.group(1)) * _UNITS[match.group(2)]


def _response(status: int, body: Any, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status, json=body, headers={FAKE_HEADER: FAKE_VALUE, **(headers or {})}
    )


def _error(
    status: int,
    message: Any,
    kind: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """LiteLLM's error envelope; its ``code`` is a string."""
    return _response(
        status,
        {"error": {"message": message, "type": kind, "param": param, "code": str(status)}},
        headers,
    )


class _Refused(Exception):
    """Ends a request with an error answer."""

    def __init__(self, response: httpx.Response) -> None:
        super().__init__(response.status_code)
        self.response = response


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
@dataclass
class FakeKey:
    key: str
    alias: str | None = None
    models: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    team_id: str | None = None
    tags: list[str] = field(default_factory=list)
    spend: float = 0.0

    @property
    def token(self) -> str:
        return hash_token(self.key)

    def view(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "key_alias": self.alias,
            "models": list(self.models),
            "metadata": dict(self.metadata),
            "team_id": self.team_id,
            "tags": list(self.tags),
            "spend": self.spend,
        }


@dataclass
class FakeDeployment:
    id: str
    model_name: str
    litellm_params: dict[str, Any]
    model_info: dict[str, Any]

    def view(self) -> dict[str, Any]:
        params = dict(self.litellm_params)
        key = params.get("api_key")
        if isinstance(key, str) and not key.startswith("os.environ/"):
            params["api_key"] = key[:2] + "*" * 8
        # Switches LiteLLM adds to every deployment it reads back.
        params = {"use_in_pass_through": False, "use_litellm_proxy": False, **params}
        return {
            "model_name": self.model_name,
            "litellm_params": params,
            "model_info": {**self.model_info, "id": self.id, "db_model": True},
        }

    def groups(self) -> list[str]:
        groups = self.model_info.get("access_groups") or []
        return [g for g in groups if isinstance(g, str)]


@dataclass
class FakeTag:
    name: str
    max_budget: float | None = None
    budget_duration: str | None = None
    spend: float = 0.0
    reset_at: float | None = None

    def roll(self, now: float) -> None:
        """Start the next budget period, once this one is over."""
        if self.budget_duration is None:
            return
        length = duration_seconds(self.budget_duration)
        if self.reset_at is None:
            self.reset_at = now + length
        elif now >= self.reset_at:
            self.spend = 0.0
            self.reset_at = now + length

    def view(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_budget": self.max_budget,
            "budget_duration": self.budget_duration,
            "spend": self.spend,
            "budget_reset_at": self.reset_at,
        }


@dataclass(frozen=True)
class _Pattern:
    name: str
    regex: re.Pattern[str]
    action: str  # BLOCK or MASK
    keyword: bool = False


@dataclass(frozen=True)
class FakeGuardrail:
    """One ``litellm_content_filter`` guardrail, from the proxy's config."""

    name: str
    mode: str
    patterns: tuple[_Pattern, ...]

    @classmethod
    def from_config(cls, entry: dict[str, Any]) -> FakeGuardrail:
        name = entry.get("guardrail_name")
        params = entry.get("litellm_params") or {}
        if not isinstance(name, str) or not name:
            raise ValueError("a guardrail needs a guardrail_name")
        if params.get("guardrail") != CONTENT_FILTER:
            raise ValueError(f"guardrail {name!r}: the fake has only {CONTENT_FILTER}")
        mode = params.get("mode", "pre_call")
        if mode not in MODES:
            raise ValueError(f"guardrail {name!r}: mode must be one of {MODES}")
        patterns: list[_Pattern] = []
        for item in params.get("patterns") or []:
            action = str(item.get("action", "BLOCK")).upper()
            if action not in ("BLOCK", "MASK"):
                raise ValueError(f"guardrail {name!r}: action must be BLOCK or MASK")
            if item.get("pattern_type") == "prebuilt":
                pattern_name = item.get("pattern_name")
                if pattern_name not in BUILTIN_PATTERNS:
                    raise ValueError(
                        f"guardrail {name!r}: no prebuilt pattern {pattern_name!r}"
                    )
                regex = BUILTIN_PATTERNS[pattern_name]
            elif item.get("pattern_type") == "regex":
                pattern_name, regex = item.get("name"), item.get("pattern")
                if not isinstance(pattern_name, str) or not isinstance(regex, str):
                    raise ValueError(f"guardrail {name!r}: a regex pattern needs a name")
            else:
                raise ValueError(f"guardrail {name!r}: pattern_type is prebuilt or regex")
            patterns.append(_Pattern(str(pattern_name), re.compile(regex), action))
        for item in params.get("blocked_words") or []:
            word = item.get("keyword")
            action = str(item.get("action", "BLOCK")).upper()
            if not isinstance(word, str) or not word or action not in ("BLOCK", "MASK"):
                raise ValueError(f"guardrail {name!r}: a blocked word needs a keyword")
            regex_word = re.compile(rf"(?i)(?<!\w){re.escape(word)}(?!\w)")
            patterns.append(_Pattern(word, regex_word, action, keyword=True))
        return cls(name, mode, tuple(patterns))

    def screen(self, text: str) -> tuple[str, dict[str, Any] | None]:
        """``text`` masked where a pattern masks, and the block's message
        when one blocks."""
        for pattern in self.patterns:
            if pattern.action == "BLOCK" and pattern.regex.search(text):
                if pattern.keyword:
                    # Shaped like LiteLLM's; it names the word, which is why
                    # Assay's adapter never passes a block's message on.
                    return text, {
                        "error": f"Content blocked: keyword '{pattern.name}' detected",
                        "keyword": pattern.name,
                    }
                return text, {
                    "error": f"Content blocked: {pattern.name} pattern detected",
                    "pattern": pattern.name,
                }
        for pattern in self.patterns:
            if pattern.action == "MASK":
                token = "KEYWORD" if pattern.keyword else pattern.name.upper()
                text = pattern.regex.sub(f"[{token}_REDACTED]", text)
        return text, None


# --------------------------------------------------------------------------- #
# The fake
# --------------------------------------------------------------------------- #
class FakeLiteLLM:
    """The FAKE proxy's state and its answers, as an httpx handler."""

    def __init__(
        self,
        *,
        master_key: str,
        upstream: httpx.BaseTransport | None = None,
        guardrails: list[dict[str, Any]] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not master_key:
            raise ValueError("the fake needs a master key")
        self._master_token = hash_token(master_key)
        self.keys: dict[str, FakeKey] = {}  # by token
        self.teams: dict[str, list[str]] = {}  # models by team id
        self.carried: set[str] = set()  # every tag a call carried
        self.deployments: dict[str, FakeDeployment] = {}
        self.tags: dict[str, FakeTag] = {}
        self.guardrails = {
            g.name: g for g in (FakeGuardrail.from_config(e) for e in guardrails or [])
        }
        # What each call did, newest last, for tests to read.
        self.calls: list[dict[str, Any]] = []
        self._clock = clock
        self._lock = threading.RLock()
        # Redirects are not followed: the upstream is the deployment's api_base.
        self._upstream = httpx.Client(transport=upstream, follow_redirects=False)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def close(self) -> None:
        self._upstream.close()

    # -- for tests --------------------------------------------------------- #
    def add_key(self, key: str | None = None, **fields: Any) -> str:
        """Issue a virtual key directly, as ``/key/generate`` would; returns it."""
        made = FakeKey(key=key or "sk-" + secrets.token_urlsafe(18), **fields)
        with self._lock:
            self.keys[made.token] = made
        return made.key

    # -- the handler ------------------------------------------------------- #
    def __call__(self, request: httpx.Request) -> httpx.Response:
        try:
            return self._answer(request)
        except _Refused as refused:
            return refused.response

    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.rstrip("/") or "/"
        method = request.method
        if method == "GET" and path in HEALTH_PATHS:
            return _response(200, {"status": "healthy", "fake": True})
        master, key = self._caller(request)
        if method == "POST" and path in COMPLETIONS_PATHS:
            return self._chat(request, key)
        if not master:
            return _error(403, "FAKE: only the master key may call admin routes", "auth_error")
        with self._lock:
            return self._admin(method, path, request)

    def _caller(self, request: httpx.Request) -> tuple[bool, FakeKey | None]:
        """(is it the master key, the virtual key) of the caller."""
        header = request.headers.get("authorization", "")
        presented = header[7:].strip() if header.lower().startswith("bearer ") else ""
        token = hash_token(presented) if presented else ""
        if token and secrets.compare_digest(token, self._master_token):
            return True, None
        with self._lock:
            key = self.keys.get(token)
        if key is None:
            raise _Refused(
                _error(401, "FAKE: Authentication Error, invalid proxy key", "auth_error")
            )
        return False, key

    @staticmethod
    def _body(request: httpx.Request) -> dict[str, Any]:
        try:
            body = json.loads(request.read() or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise _Refused(
                _error(400, "FAKE: the body is not a JSON object", "invalid_request_error")
            )
        return body

    # -- admin ------------------------------------------------------------- #
    def _admin(self, method: str, path: str, request: httpx.Request) -> httpx.Response:
        if method == "POST" and path == "/key/generate":
            return self._key_generate(self._body(request))
        if method == "GET" and path == "/key/info":
            found = self._find_key(request.url.params.get("key", ""))
            if found is None:
                return _error(404, "FAKE: no such key", "not_found")
            return _response(200, {"key": found.token, "info": found.view()})
        if method == "GET" and path == "/key/list":
            full = request.url.params.get("return_full_object", "").lower() == "true"
            keys = list(self.keys.values())
            page = int(request.url.params.get("page", "1"))
            size = int(request.url.params.get("size", "10"))
            if size > 100:
                return _error(422, "FAKE: size is at most 100", "invalid_request")
            shown = keys[(page - 1) * size : page * size]
            listed: list[Any] = [k.view() for k in shown] if full else [k.token for k in shown]
            return _response(
                200,
                {
                    "keys": listed,
                    "total_count": len(keys),
                    "current_page": page,
                    "total_pages": -(-len(keys) // size),
                },
            )
        if method == "GET" and path == "/team/list":
            return _response(
                200, [{"team_id": t, "models": models} for t, models in self.teams.items()]
            )
        if method == "GET" and path == "/v2/model/info":
            data = [d.view() for d in self.deployments.values()]
            return _response(200, {"data": data, "total_count": len(data)})
        if method == "POST" and path == "/key/delete":
            return self._key_delete(self._body(request))
        if method == "POST" and path == "/model/new":
            return self._model_new(self._body(request))
        if method == "GET" and path in ("/model/info", "/v1/model/info"):
            if not self.deployments:  # as LiteLLM does, rather than an empty list
                return _error(500, "FAKE: LLM Model List not loaded in", "internal_error")
            wanted = request.url.params.get("litellm_model_id")
            data = [
                d.view() for d in self.deployments.values() if wanted is None or d.id == wanted
            ]
            return _response(200, {"data": data})
        update = _UPDATE_PATH.match(path)
        if method == "PATCH" and update is not None:
            return self._model_update(update.group(1), self._body(request))
        if method == "POST" and path == "/model/delete":
            model_id = self._body(request).get("id")
            if not isinstance(model_id, str) or self.deployments.pop(model_id, None) is None:
                return _error(404, f"FAKE: no deployment with id={model_id}", "not_found")
            return _response(200, {"message": f"Model: {model_id} deleted successfully"})
        if path.startswith("/tag/") or path == "/tag":
            return self._tag(method, path, request)
        return _error(404, f"FAKE: no route {method} {path}", "not_found")

    def _find_key(self, presented: str) -> FakeKey | None:
        return self.keys.get(presented) or self.keys.get(hash_token(presented))

    def _key_generate(self, body: dict[str, Any]) -> httpx.Response:
        models = body.get("models") or []
        tags = body.get("tags") or []
        if not isinstance(models, list) or not isinstance(tags, list):
            return _error(400, "FAKE: models and tags are lists", "invalid_request_error")
        raw = body.get("key") or "sk-" + secrets.token_urlsafe(18)
        made = FakeKey(
            key=str(raw),
            alias=body.get("key_alias"),
            models=[str(m) for m in models],
            metadata=dict(body.get("metadata") or {}),
            team_id=body.get("team_id"),
            tags=[str(t) for t in tags],
        )
        if made.token in self.keys or made.token == self._master_token:
            return _error(400, "FAKE: that key already exists", "invalid_request_error")
        if made.alias is not None and any(k.alias == made.alias for k in self.keys.values()):
            return _error(
                400, f"FAKE: key_alias {made.alias!r} is taken", "invalid_request_error"
            )
        self.keys[made.token] = made
        return _response(200, {"key": made.key, **made.view()})

    def _key_delete(self, body: dict[str, Any]) -> httpx.Response:
        deleted: list[str] = []
        for presented in body.get("keys") or []:
            found = self._find_key(str(presented))
            if found is not None:
                del self.keys[found.token]
                deleted.append(found.token)
        for alias in body.get("key_aliases") or []:
            for token, key in list(self.keys.items()):
                if key.alias == alias:
                    del self.keys[token]
                    deleted.append(token)
        return _response(200, {"deleted_keys": deleted})

    def _model_new(self, body: dict[str, Any]) -> httpx.Response:
        name = body.get("model_name")
        params = body.get("litellm_params")
        info = body.get("model_info") or {}
        if not isinstance(name, str) or not name:
            return _error(400, "FAKE: model_name is required", "invalid_request_error")
        if not isinstance(params, dict) or not isinstance(params.get("model"), str):
            return _error(
                400, "FAKE: litellm_params.model is required", "invalid_request_error"
            )
        if not isinstance(info, dict):
            return _error(400, "FAKE: model_info is an object", "invalid_request_error")
        model_id = str(info.get("id") or uuid.uuid4().hex)
        if model_id in self.deployments:
            return _error(
                400, f"FAKE: a deployment with id={model_id} exists", "invalid_request_error"
            )
        made = FakeDeployment(
            model_id, name, dict(params), {k: v for k, v in info.items() if k != "id"}
        )
        self.deployments[model_id] = made
        return _response(200, {"model_id": model_id, **made.view()})

    def _model_update(self, model_id: str, body: dict[str, Any]) -> httpx.Response:
        found = self.deployments.get(model_id)
        if found is None:
            return _error(404, f"FAKE: no deployment with id={model_id}", "not_found")
        if isinstance(body.get("model_name"), str) and body["model_name"]:
            found.model_name = body["model_name"]
        if isinstance(body.get("litellm_params"), dict):
            found.litellm_params.update(body["litellm_params"])
        if isinstance(body.get("model_info"), dict):
            found.model_info.update({k: v for k, v in body["model_info"].items() if k != "id"})
        return _response(200, found.view())

    def _tag(self, method: str, path: str, request: httpx.Request) -> httpx.Response:
        if method == "GET" and path == "/tag/list":
            budgeted = [
                {"name": t.name, "litellm_budget_table": t.view()} for t in self.tags.values()
            ]
            # LiteLLM lists the tags calls carried beside the ones it was given.
            carried = [{"name": n, "models": None} for n in self.carried if n not in self.tags]
            return _response(200, budgeted + carried)
        if method != "POST":
            return _error(404, f"FAKE: no route {method} {path}", "not_found")
        body = self._body(request)
        if path == "/tag/info":
            names = body.get("names") or []
            return _response(200, {n: self.tags[n].view() for n in names if n in self.tags})
        name = body.get("name")
        if not isinstance(name, str) or not name:
            return _error(400, "FAKE: a tag needs a name", "invalid_request_error")
        if path == "/tag/delete":
            if self.tags.pop(name, None) is None:
                return _error(404, f"FAKE: no tag {name!r}", "not_found")
            return _response(200, {"message": f"Tag {name} deleted"})
        if path not in ("/tag/new", "/tag/update"):
            return _error(404, f"FAKE: no route {method} {path}", "not_found")
        exists = name in self.tags
        if path == "/tag/new" and exists:
            return _error(400, f"FAKE: tag {name!r} exists", "invalid_request_error")
        if path == "/tag/update" and not exists:
            return _error(404, f"FAKE: no tag {name!r}", "not_found")
        tag = self.tags.get(name) or FakeTag(name)
        duration = body.get("budget_duration", tag.budget_duration)
        try:
            if duration is not None:
                duration_seconds(str(duration))
            budget = body.get("max_budget", tag.max_budget)
            tag.max_budget = None if budget is None else float(budget)
        except (TypeError, ValueError) as exc:
            return _error(400, f"FAKE: {exc}", "invalid_request_error")
        if duration != tag.budget_duration:
            tag.budget_duration = None if duration is None else str(duration)
            tag.reset_at = None
        tag.roll(self._clock())
        self.tags[name] = tag
        return _response(200, tag.view())

    # -- calls -------------------------------------------------------------- #
    def _chat(self, request: httpx.Request, key: FakeKey | None) -> httpx.Response:
        body = self._body(request)
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return _error(400, "FAKE: model is required", "invalid_request_error", "model")
        with self._lock:
            group = [d for d in self.deployments.values() if d.model_name == model]
            if key is not None and not _reaches(key, model, group):
                return _error(
                    403,
                    f"FAKE: key not allowed to access model. This key can only access "
                    f"models={key.models}. Tried to access {model}",
                    "key_model_access_denied",
                    "model",
                )
            if not group:
                return _error(
                    400,
                    f"FAKE: Invalid model name passed in model={model}. Call `/v1/models` "
                    "to view available models for your key.",
                    "invalid_request_error",
                    "model",
                )
            deployment = group[0]
            tags = _call_tags(body, key)
            self.carried.update(tags)
            if not deployment.litellm_params.get("api_key"):
                return _error(
                    500, "FAKE: the api_key client option must be set", "AuthenticationError"
                )
            now = self._clock()
            for name in tags:
                tag = self.tags.get(name)
                if tag is None:
                    continue
                tag.roll(now)
                if tag.max_budget is not None and tag.spend >= tag.max_budget:
                    self._log(model, deployment, tags, key, 422, None)
                    return _error(
                        422,
                        f"Budget has been exceeded! Tag={name} Current cost: {tag.spend}, "
                        f"Max budget: {tag.max_budget}",
                        "budget_exceeded",
                    )
            guardrails = self._named_guardrails(body)
        messages = self._screen_messages(body.get("messages"), guardrails)
        headers = {
            "x-litellm-model-id": deployment.id,
            "x-litellm-call-id": str(uuid.uuid4()),
            "x-litellm-model-group": model,
        }
        if isinstance(messages, httpx.Response):
            self._log(model, deployment, tags, key, 400, None)
            return messages
        forwarded = {k: v for k, v in body.items() if k not in PROXY_FIELDS}
        forwarded["messages"] = messages
        try:
            upstream = self._forward(deployment, forwarded)
        except httpx.HTTPError as exc:
            self._log(model, deployment, tags, key, 500, None)
            return _error(
                500,
                f"FAKE: litellm.APIConnectionError ({type(exc).__name__})",
                None,
                None,
                headers,
            )
        if upstream.status_code >= 400:
            upstream.read()
            upstream.close()
            self._log(model, deployment, tags, key, upstream.status_code, None)
            return _error(
                upstream.status_code,
                f"FAKE: the upstream answered HTTP {upstream.status_code}",
                None,
                None,
                headers,
            )
        post = [g for g in guardrails if g.mode == "post_call"]
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            stream_headers = {**headers, "content-type": "text/event-stream"}
            if post:
                content = self._screened_stream(upstream, post, deployment, model, tags, key)
                return httpx.Response(
                    200, headers={FAKE_HEADER: FAKE_VALUE, **stream_headers}, content=content
                )
            return httpx.Response(
                200,
                headers={FAKE_HEADER: FAKE_VALUE, **stream_headers},
                content=self._relay(upstream, deployment, model, tags, key),
            )
        raw = upstream.read()
        upstream.close()
        try:
            answer = json.loads(raw)
            text = answer["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            self._log(model, deployment, tags, key, 502, None)
            return _error(502, "FAKE: the upstream's answer is not chat completions", None)
        if isinstance(text, str):
            for guardrail in post:
                text, blocked = guardrail.screen(text)
                if blocked is not None:
                    self._log(model, deployment, tags, key, 400, None)
                    return _error(400, blocked, None, None, headers)
            answer["choices"][0]["message"]["content"] = text
        cost = _cost(deployment, answer.get("usage"))
        self._spend(cost, tags, key)
        self._log(model, deployment, tags, key, 200, cost)
        if cost is not None:
            headers["x-litellm-response-cost"] = repr(cost)
        return _response(200, answer, headers)

    def _named_guardrails(self, body: dict[str, Any]) -> list[FakeGuardrail]:
        named = body.get("guardrails") or []
        if not isinstance(named, list):
            raise _Refused(_error(400, "FAKE: guardrails is a list", "invalid_request_error"))
        missing = [n for n in named if n not in self.guardrails]
        if missing:
            raise _Refused(
                _error(
                    400, f"FAKE: guardrails not configured: {missing}", "invalid_request_error"
                )
            )
        return [self.guardrails[n] for n in named]

    @staticmethod
    def _screen_messages(
        messages: Any, guardrails: list[FakeGuardrail]
    ) -> list[Any] | httpx.Response:
        if not isinstance(messages, list):
            return _error(400, "FAKE: messages is a list", "invalid_request_error")
        before = [g for g in guardrails if g.mode in ("pre_call", "during_call")]
        screened: list[Any] = []
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                text = message["content"]
                for guardrail in before:
                    text, blocked = guardrail.screen(text)
                    if blocked is not None:
                        return _error(400, blocked, None)
                message = {**message, "content": text}
            screened.append(message)
        return screened

    def _forward(self, deployment: FakeDeployment, body: dict[str, Any]) -> httpx.Response:
        params = deployment.litellm_params
        model = str(params["model"])
        body = {
            **body,
            "model": model[len(OPENAI_PREFIX) :] if model.startswith(OPENAI_PREFIX) else model,
        }
        headers = {"Content-Type": "application/json"}
        api_key = params.get("api_key")
        if isinstance(api_key, str) and api_key.startswith("os.environ/"):
            api_key = os.environ.get(api_key[len("os.environ/") :])
        if isinstance(api_key, str) and api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extra = params.get("extra_headers")
        if isinstance(extra, dict):
            headers.update({str(k): str(v) for k, v in extra.items()})
        base = str(params.get("api_base") or "").rstrip("/")
        timeout = float(params.get("timeout") or 600)
        request = self._upstream.build_request(
            "POST", base + "/chat/completions", json=body, headers=headers, timeout=timeout
        )
        return self._upstream.send(request, stream=True)

    def _relay(
        self,
        upstream: httpx.Response,
        deployment: FakeDeployment,
        model: str,
        tags: list[str],
        key: FakeKey | None,
    ) -> Iterator[bytes]:
        """The upstream's stream, passed through as it comes; its cost, from
        the usage chunk, is counted once it ends -- before ``[DONE]`` is
        passed on, since a caller stops reading there."""
        seen = bytearray()
        counted = False

        def count() -> None:
            nonlocal counted
            if not counted:
                counted = True
                cost = _cost(deployment, _stream_usage(bytes(seen)))
                self._spend(cost, tags, key)
                self._log(model, deployment, tags, key, 200, cost)

        try:
            for chunk in upstream.iter_bytes():
                seen += chunk
                if b"[DONE]" in seen[-(len(chunk) + 8) :]:
                    count()
                yield chunk
        finally:
            upstream.close()
            count()

    def _screened_stream(
        self,
        upstream: httpx.Response,
        post: list[FakeGuardrail],
        deployment: FakeDeployment,
        model: str,
        tags: list[str],
        key: FakeKey | None,
    ) -> bytes:
        """A stream held to post-call guardrails: read whole, then a block is
        an error event, and a mask resends the answer masked in one chunk."""
        raw = upstream.read()
        upstream.close()
        events = _stream_events(raw)
        text = "".join(_delta(e) for e in events)
        for guardrail in post:
            text, blocked = guardrail.screen(text)
            if blocked is not None:
                self._log(model, deployment, tags, key, 400, None)
                error = {
                    "error": {"message": blocked, "type": None, "param": None, "code": "400"}
                }
                return f"data: {json.dumps(error)}\n\n".encode()
        usage = _stream_usage(raw)
        first = events[0] if events else {}
        chunks = [
            {**first, "choices": [{"index": 0, "delta": {"content": text}}]},
            {**first, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        if usage is not None:
            chunks.append({**first, "choices": [], "usage": usage})
        cost = _cost(deployment, usage)
        self._spend(cost, tags, key)
        self._log(model, deployment, tags, key, 200, cost)
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return body.encode()

    def _spend(self, cost: float | None, tags: list[str], key: FakeKey | None) -> None:
        if not cost:
            return
        with self._lock:
            if key is not None:
                key.spend += cost
            for name in tags:
                if name in self.tags:
                    self.tags[name].spend += cost

    def _log(
        self,
        model: str,
        deployment: FakeDeployment,
        tags: list[str],
        key: FakeKey | None,
        status: int,
        cost: float | None,
    ) -> None:
        with self._lock:
            self.calls.append(
                {
                    "model": model,
                    "deployment": deployment.id,
                    "tags": list(tags),
                    "key_alias": key.alias if key is not None else "master",
                    "status": status,
                    "cost": cost,
                }
            )


def _reaches(key: FakeKey, model: str, group: list[FakeDeployment]) -> bool:
    """Whether ``key`` may call ``model``: an empty model list reaches every
    model, as LiteLLM reads it; else the model, or an access group of its
    deployments, is on the list."""
    if not key.models or ALL_MODELS in key.models or model in key.models:
        return True
    return any(group_name in key.models for d in group for group_name in d.groups())


def _call_tags(body: dict[str, Any], key: FakeKey | None) -> list[str]:
    metadata = body.get("metadata")
    named = metadata.get("tags") if isinstance(metadata, dict) else None
    tags = [t for t in (named or []) if isinstance(t, str)]
    if key is not None:
        tags += key.tags
    return list(dict.fromkeys(tags))


def _price(deployment: FakeDeployment, field_name: str) -> float | None:
    for source in (deployment.litellm_params, deployment.model_info):
        value = source.get(field_name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return None


def _cost(deployment: FakeDeployment, usage: Any) -> float | None:
    """The call's cost by the deployment's own prices, or None without them."""
    rate_in = _price(deployment, "input_cost_per_token")
    rate_out = _price(deployment, "output_cost_per_token")
    if rate_in is None and rate_out is None:
        return None
    if not isinstance(usage, dict):
        return 0.0
    tokens_in = int(usage.get("prompt_tokens") or 0)
    tokens_out = int(usage.get("completion_tokens") or 0)
    return round(tokens_in * (rate_in or 0.0) + tokens_out * (rate_out or 0.0), 12)


def _stream_events(raw: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _delta(event: dict[str, Any]) -> str:
    for choice in event.get("choices") or []:
        if isinstance(choice, dict) and choice.get("index", 0) == 0:
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str):
                return content
    return ""


def _stream_usage(raw: bytes) -> dict[str, Any] | None:
    usage = None
    for event in _stream_events(raw):
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
    return usage


# --------------------------------------------------------------------------- #
# Serving it
# --------------------------------------------------------------------------- #
class FakeLiteLLMServer(ThreadingHTTPServer):
    """The fake, served over HTTP on a background thread:
    ``with FakeLiteLLMServer(fake, port=0) as server``."""

    daemon_threads = True

    def __init__(self, fake: FakeLiteLLM, port: int = DEFAULT_PORT, host: str = "127.0.0.1"):
        super().__init__((host, port), _Handler)
        self.fake = fake
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode()
        return f"http://{host}:{port}"

    def __enter__(self) -> FakeLiteLLMServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()
        self.server_close()
        self._thread.join(timeout=5)


class _Handler(BaseHTTPRequestHandler):
    server_version = "assay-FAKE-litellm"
    server: FakeLiteLLMServer

    def _handle(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        content = self.rfile.read(length) if length else b""
        headers = {k: v for k, v in self.headers.items() if k.lower() != "host"}
        request = httpx.Request(
            self.command, f"http://fake-litellm{self.path}", headers=headers, content=content
        )
        response = self.server.fake(request)
        streamed = "content-length" not in response.headers
        self.send_response(response.status_code)
        for name, value in response.headers.items():
            if name.lower() not in ("content-length", "transfer-encoding", "connection"):
                self.send_header(name, value)
        if streamed:
            # No length: the answer ends when the connection closes.
            self.end_headers()
            for chunk in response.iter_raw():
                self.wfile.write(chunk)
                self.wfile.flush()
            self.close_connection = True
        else:
            data = response.read()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = _handle

    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet: tests read the fake's calls, not the console


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="A FAKE LiteLLM proxy (not LiteLLM).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--config",
        help="a YAML file with the proxy config's guardrails: list (the content filter)",
    )
    args = parser.parse_args(argv)
    master_key = os.environ.get(MASTER_KEY_ENV)
    if not master_key:
        sys.exit(f"set {MASTER_KEY_ENV}: the fake takes its master key from the environment")
    guardrails = None
    if args.config:
        with open(args.config, encoding="utf-8") as handle:
            guardrails = (yaml.safe_load(handle) or {}).get("guardrails")
    fake = FakeLiteLLM(master_key=master_key, guardrails=guardrails)
    server = FakeLiteLLMServer(fake, port=args.port, host=args.host)
    print(f"FAKE LiteLLM proxy on {server.base_url} (not LiteLLM)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        fake.close()


if __name__ == "__main__":
    main()
