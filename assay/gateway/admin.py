"""LiteLLM's admin API, as Assay uses it (Phase 3, docs/gateway.md, Under
LiteLLM): deployments, keys and tag budgets, with the master key.

The master key comes from the environment (``ASSAY_GATEWAY__LITELLM__MASTER_KEY``)
and is used for these calls only, never for a model call, and never logged.
A failure never carries the gateway's own message, which can name a key.
"""

from __future__ import annotations

import threading
from typing import Any

import httpx
from pydantic import SecretStr

from assay.core.config import LiteLLMConfig
from assay.core.exceptions import (
    ConfigurationError,
    GatewayAdminError,
    UpstreamUnavailableError,
)

# The most keys the gateway gives on one page.
KEY_PAGE = 100
LABEL = "the LiteLLM gateway's admin API"


class LiteLLMAdmin:
    """Admin calls to the LiteLLM proxy, over one shared HTTP client."""

    def __init__(
        self, config: LiteLLMConfig, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        if config.master_key is None:
            raise ConfigurationError(
                "the gateway's admin calls need its master key "
                "(ASSAY_GATEWAY__LITELLM__MASTER_KEY)"
            )
        self.config = config
        self._master_key: SecretStr = config.master_key
        self._transport = transport
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()

    def http(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    transport=self._transport,
                    base_url=self.config.base_url.rstrip("/"),
                    follow_redirects=False,
                    timeout=self.config.admin_timeout_seconds,
                )
            return self._http

    def close(self) -> None:
        with self._lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        missing_ok: bool = False,
    ) -> Any:
        """One admin call; its JSON answer, or None for a 404 when
        ``missing_ok``. The master key goes in the header, never in a URL."""
        headers = {"Authorization": f"Bearer {self._master_key.get_secret_value()}"}
        try:
            response = self.http().request(
                method, path, json=json, params=params, headers=headers
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise UpstreamUnavailableError(
                f"{LABEL} could not be reached ({type(exc).__name__})", call=f"{method} {path}"
            ) from None
        except httpx.HTTPError as exc:
            raise GatewayAdminError(
                f"{LABEL} failed ({type(exc).__name__})", call=f"{method} {path}"
            ) from None
        if response.status_code == 404 and missing_ok:
            return None
        if response.status_code >= 400:
            kind = None
            try:
                error = response.json().get("error")
                kind = error.get("type") if isinstance(error, dict) else None
            except (ValueError, AttributeError):
                pass
            raise GatewayAdminError(
                f"{LABEL} answered HTTP {response.status_code} to {method} {path}",
                call=f"{method} {path}",
                status=response.status_code,
                gateway_error=kind if isinstance(kind, str) else None,
            )
        try:
            return response.json()
        except ValueError:
            raise GatewayAdminError(
                f"{LABEL} did not answer {method} {path} with JSON", call=f"{method} {path}"
            ) from None

    # -- deployments ------------------------------------------------------- #
    def deployments(self) -> list[dict[str, Any]]:
        """Every deployment the gateway holds, as ``GET /model/info`` gives them.

        A proxy with no deployment yet answers that call with a 500, not an
        empty list; its paged listing tells that apart from a real failure.
        """
        try:
            body = self.request("GET", "/model/info")
        except GatewayAdminError as exc:
            if exc.details.get("status") != 500:
                raise
            listed = self.request("GET", "/v2/model/info")
            if not isinstance(listed, dict) or listed.get("total_count") != 0:
                raise
            return []
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list):
            raise GatewayAdminError(f"{LABEL} answered GET /model/info without a data list")
        return [entry for entry in data if isinstance(entry, dict)]

    def create_deployment(self, body: dict[str, Any]) -> dict[str, Any]:
        return dict(self.request("POST", "/model/new", json=body) or {})

    def update_deployment(self, model_id: str, body: dict[str, Any]) -> dict[str, Any]:
        return dict(self.request("PATCH", f"/model/{model_id}/update", json=body) or {})

    # -- keys and tags ----------------------------------------------------- #
    def keys(self) -> list[dict[str, Any]]:
        """Every key, as ``GET /key/list?return_full_object=true`` gives them
        (hashed tokens, never the keys themselves). The gateway pages them:
        a key on a page not read is a key not checked, so all are read."""
        found: list[dict[str, Any]] = []
        page = 1
        while True:
            body = self.request(
                "GET",
                "/key/list",
                params={"return_full_object": "true", "size": KEY_PAGE, "page": page},
            )
            keys = body.get("keys") if isinstance(body, dict) else None
            pages = body.get("total_pages") if isinstance(body, dict) else None
            if not isinstance(keys, list) or not isinstance(pages, int):
                raise GatewayAdminError(f"{LABEL} answered GET /key/list without its pages")
            found += [k for k in keys if isinstance(k, dict)]
            if page >= pages:
                return found
            page += 1

    def teams(self) -> dict[str, list[str]]:
        """Each team's models, by team id."""
        body = self.request("GET", "/team/list")
        if not isinstance(body, list):
            raise GatewayAdminError(f"{LABEL} answered GET /team/list without a list")
        return {
            str(t["team_id"]): [m for m in t.get("models") or [] if isinstance(m, str)]
            for t in body
            if isinstance(t, dict) and t.get("team_id")
        }

    def tags(self) -> dict[str, dict[str, Any]]:
        """The tags that hold a budget, with its ``max_budget`` and
        ``budget_duration``. The gateway also lists every tag a call ever
        carried; those have no budget and cannot be updated or deleted."""
        body = self.request("GET", "/tag/list")
        return {
            str(t["name"]): t["litellm_budget_table"]
            for t in body or []
            if isinstance(t, dict)
            and t.get("name")
            and isinstance(t.get("litellm_budget_table"), dict)
        }

    def put_tag(self, name: str, *, max_budget: float, duration: str, exists: bool) -> None:
        self.request(
            "POST",
            "/tag/update" if exists else "/tag/new",
            json={"name": name, "max_budget": max_budget, "budget_duration": duration},
        )

    def delete_tag(self, name: str) -> None:
        self.request("POST", "/tag/delete", json={"name": name}, missing_ok=True)

    def delete_deployment(self, model_id: str) -> bool:
        """Remove a deployment; False if it was already gone."""
        return (
            self.request("POST", "/model/delete", json={"id": model_id}, missing_ok=True)
            is not None
        )
