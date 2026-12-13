"""The gateway's keys and budgets, held to Assay's (Phase 3, docs/gateway.md).

- **Scope check.** Only Assay's service key may reach the governed models: a
  key whose models name the access group, a governed group (``assay/...``),
  or no models at all (every model, as LiteLLM reads it), itself or through
  its team, is a breach. Each
  breach is reported and audited as ``gateway.scope_breach``; Assay does not
  delete another team's key.
- **Tag budgets.** Each prompt route's budget in the policy in force is
  written as the gateway's budget for the route's tag (``assay-route:<route>``),
  a second line behind Assay's own check. A month is 30 days there.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from assay.core.config import Settings, get_settings
from assay.gateway.admin import LiteLLMAdmin
from assay.gateway.litellm import GROUP_PREFIX

DURATIONS = {"day": "1d", "week": "7d", "month": "30d"}
ROUTE_TAG = "assay-route:"
# What a key lists to reach whatever its team reaches.
TEAM_MODELS = "all-team-models"


@dataclass(frozen=True)
class Breach:
    token: str  # the key's hash, as the gateway stores it
    alias: str | None
    reaches: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def breaches(
    keys: list[dict[str, Any]],
    settings: Settings,
    teams: Mapping[str, list[str]] | None = None,
) -> list[Breach]:
    """``teams`` is each team's models: what a key with ``all-team-models`` has."""
    config = settings.gateway.litellm
    own = _hash(config.service_key.get_secret_value()) if config.service_key else None
    found: list[Breach] = []
    for key in keys:
        token = str(key.get("token") or "")
        if token in (own, config.service_key and config.service_key.get_secret_value()):
            continue
        models = [m for m in key.get("models") or [] if isinstance(m, str)]
        if TEAM_MODELS in models:
            inherited = (teams or {}).get(str(key.get("team_id")), [])
            models = [m for m in models if m != TEAM_MODELS] + inherited
            # A team with no model list reaches every model, as a key does.
            models = models if inherited else []
        reaches = next(
            (
                m
                for m in models
                if m in (config.access_group, "all-proxy-models")
                or m.startswith(GROUP_PREFIX + "/")
            ),
            None if models else "every model",
        )
        if reaches is not None:
            found.append(Breach(token, key.get("key_alias"), reaches))
    return found


def check_scope(
    admin: LiteLLMAdmin, settings: Settings | None = None, *, actor: str = "system"
) -> list[Breach]:
    """Report and audit every key other than Assay's that reaches governed models."""
    from assay.core.audit import get_audit_log
    from assay.core.db import get_database

    settings = settings or get_settings()
    keys = admin.keys()
    inherits = any(TEAM_MODELS in (k.get("models") or []) for k in keys)
    found = breaches(keys, settings, admin.teams() if inherits else None)
    if found:
        with get_database().transaction() as tx:
            for breach in found:
                get_audit_log().append(
                    tx,
                    "gateway.scope_breach",
                    "gateway_key",
                    breach.token[:16],
                    outcome="failure",
                    actor=actor,
                    detail={"alias": breach.alias, "reaches": breach.reaches},
                )
    return found


def wanted_budgets(settings: Settings | None = None) -> dict[str, tuple[float, str]]:
    """Each prompt route's tag budget, from the policy in force."""
    from assay.policy.active import active_policy
    from assay.release.routes import get_route_store

    budget = active_policy(settings).policy.gateway.budget
    if budget.max_usd is None:
        return {}
    return {
        ROUTE_TAG + route.name: (budget.max_usd, DURATIONS[budget.period])
        for route in get_route_store().all()
        if route.kind == "prompt"
    }


def sync_budgets(admin: LiteLLMAdmin, settings: Settings | None = None) -> list[str]:
    """Make the gateway's route tag budgets the policy's; the tags changed."""
    wanted = wanted_budgets(settings)
    held = {n: t for n, t in admin.tags().items() if n.startswith(ROUTE_TAG)}
    changed: list[str] = []
    for name, (max_usd, duration) in wanted.items():
        tag = held.get(name)
        if tag is None or (tag.get("max_budget"), tag.get("budget_duration")) != (
            max_usd,
            duration,
        ):
            admin.put_tag(name, max_budget=max_usd, duration=duration, exists=tag is not None)
            changed.append(name)
    for name in held.keys() - wanted.keys():
        admin.delete_tag(name)
        changed.append(name)
    return changed
