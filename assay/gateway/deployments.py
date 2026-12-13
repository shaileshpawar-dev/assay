"""Gateway deployments: one per hallmark a prompt route sends calls to
(Phase 3, docs/gateway.md, What the controller writes).

Under the ``litellm`` adapter, every hallmark in a prompt route's traffic or
shadows has a deployment of its own in the gateway: its own model group
(``assay/<route>/<hallmark id>``), in the governed access group, forwarding
to the endpoint the hallmark names with the endpoint's model, timeout and
key -- named by the environment variable that holds it on the gateway's
side, never written into the gateway -- and the hallmark header in
``extra_headers``. Assay's prices for the model go with it, so the gateway's
spend (and its tag budgets) count in the same money as Assay's. Nothing the
gateway holds is read back as a decision.

- **prepare** writes the deployments a route write is about to name, before
  the write, so a call never lands on a missing or edited deployment: it
  creates what is missing and restores what was edited, and leaves the rest
  (a weight, a removal) to the reconcile after the write. A promotion or a
  canary whose deployment cannot be written does not happen; a rollback goes
  ahead, and reconciling writes what it needs.
- **reconcile** compares what the routes need with what the gateway holds,
  and repairs the difference: it creates what is missing, updates what
  Assay's own spec changed (a weight, a price), restores what was edited in
  the gateway -- deleted and written again, so nothing added to it
  survives -- and removes what no route needs, including anything in a
  governed group or the access group that Assay did not write. Each repair
  is an audit event (``gateway.reconcile``). It runs after every
  prompt-route write, in the release sweep, and as
  ``assay gateway reconcile``.

``assay_spec`` is the digest of what Assay wrote, so a deployment edited in
the gateway is told from one Assay wrote. The upstream key's reference is
read back masked, so it cannot itself be compared: the name of the variable
it reads is kept in ``model_info`` too (``assay_key_env``), where a change to
Assay's configuration shows, and it is written again on every restore. A
restore deletes the deployment before writing it again (an id is unique), so
calls to it fail for that moment.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import httpx

from assay.core.config import InvokeEndpoint, Settings, get_settings
from assay.core.digest import digest_json
from assay.core.exceptions import AssayError, ConfigurationError
from assay.core.logging import get_logger
from assay.gateway.admin import LiteLLMAdmin
from assay.gateway.litellm import GROUP_PREFIX, model_group
from assay.gateway.wire import HALLMARK_HEADER

logger = get_logger(__name__)

MANAGED = "assay_managed"
SPEC = "assay_spec"
HALLMARK = "assay_hallmark"
ROUTE = "assay_route"
# LiteLLM's OpenAI client refuses to call without a key, even an upstream that
# takes none. This is what it sends then; it is no secret.
NO_KEY = "not-needed"
# Read back masked: written on every restore, never compared.
UNCOMPARED_PARAMS = frozenset({"api_key"})
TOKENS_PER_PRICE_UNIT = 1_000_000

RepairAction = Literal["create", "update", "restore", "remove"]
EDITED = "it was edited in the gateway: it no longer matches what Assay wrote"


@dataclass(frozen=True)
class DeploymentSpec:
    """A hallmark's deployment, as Assay writes it."""

    hallmark_id: str
    route: str
    model_name: str
    litellm_params: dict[str, Any]
    model_info: dict[str, Any]

    def body(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "litellm_params": dict(self.litellm_params),
            "model_info": {**self.model_info, "id": self.hallmark_id},
        }


@dataclass(frozen=True)
class Repair:
    """One difference between what the routes need and what the gateway holds."""

    action: RepairAction
    model_name: str
    why: str
    deployment: str | None = None
    hallmark: str | None = None
    route: str | None = None
    done: bool = False
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class ReconcileReport:
    repairs: tuple[Repair, ...]
    # Hallmarks a route names whose deployment cannot be specified.
    problems: tuple[dict[str, Any], ...]
    dry_run: bool

    @property
    def clean(self) -> bool:
        return not self.repairs and not self.problems

    def as_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "clean": self.clean,
            "repairs": [r.as_dict() for r in self.repairs],
            "problems": list(self.problems),
        }


# --------------------------------------------------------------------------- #
# Specs
# --------------------------------------------------------------------------- #
def _assay_info(info: Mapping[str, Any]) -> dict[str, Any]:
    """The model_info keys Assay writes, without the digest itself."""
    return {
        k: v
        for k, v in info.items()
        if (k == "access_groups" or k.startswith("assay_")) and k != SPEC
    }


def _compared_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """What is compared: all but the masked key, and switches that are off.
    LiteLLM adds those to every deployment it reads back
    (``use_in_pass_through: false``, ...), so they are not taken for an edit;
    one turned on, or any other key Assay did not write, is."""
    return {
        k: v
        for k, v in params.items()
        if k not in UNCOMPARED_PARAMS and v is not None and v is not False
    }


def spec_digest(model_name: str, params: Mapping[str, Any], info: Mapping[str, Any]) -> str:
    """The digest ``assay_spec`` holds: of everything Assay wrote that can be
    read back."""
    return digest_json(
        "gateway_deployment",
        {
            "model_name": model_name,
            "litellm_params": _compared_params(params),
            "model_info": _assay_info(info),
        },
    )


def held_digest(entry: Mapping[str, Any]) -> str:
    """The digest of a deployment as the gateway holds it now."""
    return spec_digest(
        str(entry.get("model_name") or ""),
        dict(entry.get("litellm_params") or {}),
        dict(entry.get("model_info") or {}),
    )


def tampered(entry: Mapping[str, Any]) -> bool:
    """A deployment Assay wrote that no longer matches what it wrote."""
    return (entry.get("model_info") or {}).get(SPEC) != held_digest(entry)


def endpoint_of(route: str, record: Any, settings: Settings) -> tuple[str, InvokeEndpoint]:
    """The endpoint a hallmark's calls go to, as invoke resolves it."""
    if record.upstream is not None:
        name = record.upstream.endpoint
        endpoint = settings.invoke.endpoints.get(name)
        if endpoint is None:
            raise ConfigurationError(
                f"hallmark {record.id} names endpoint {name!r}, which is not configured",
                hallmark=record.id,
            )
        return name, endpoint
    resolved = settings.invoke.endpoint_for(route)
    if resolved is None:
        raise ConfigurationError(f"no endpoint is configured for route {route!r}", route=route)
    return resolved


def desired_spec(route: str, record: Any, weight: float, settings: Settings) -> DeploymentSpec:
    """The deployment Assay writes for ``record`` on ``route``."""
    from assay.llmops.cost import CostCalculator

    endpoint_name, endpoint = endpoint_of(route, record, settings)
    model = record.upstream.model if record.upstream is not None else endpoint.model
    params: dict[str, Any] = {
        "model": f"openai/{model}",
        "api_base": endpoint.base_url,
        "timeout": endpoint.timeout_seconds,
        "extra_headers": {HALLMARK_HEADER: record.id},
    }
    if endpoint.api_key is not None:
        if endpoint.gateway_key_env is None:
            raise ConfigurationError(
                f"endpoint {endpoint_name!r} has an API key, but not the name of the "
                "environment variable that holds it on the gateway's side "
                f"(invoke.endpoints.{endpoint_name}.gateway_key_env); the key itself is "
                "never written into the gateway",
                endpoint=endpoint_name,
            )
        params["api_key"] = f"os.environ/{endpoint.gateway_key_env}"
    else:
        params["api_key"] = NO_KEY
    input_rate, output_rate, priced = CostCalculator(settings).price_for(model)
    if priced:
        params["input_cost_per_token"] = input_rate / TOKENS_PER_PRICE_UNIT
        params["output_cost_per_token"] = output_rate / TOKENS_PER_PRICE_UNIT
    info: dict[str, Any] = {
        "access_groups": [settings.gateway.litellm.access_group],
        MANAGED: True,
        HALLMARK: record.id,
        ROUTE: route,
        "assay_endpoint": endpoint_name,
        "assay_weight": float(weight),
    }
    if endpoint.api_key is not None:
        info["assay_key_env"] = endpoint.gateway_key_env
    group = model_group(route, record.id)
    info[SPEC] = spec_digest(group, params, info)
    return DeploymentSpec(record.id, route, group, params, info)


def governed(entry: Mapping[str, Any], access_group: str) -> bool:
    """A deployment reconcile answers for: in a governed group, in the access
    group, or marked as Assay's."""
    name = str(entry.get("model_name") or "")
    info = entry.get("model_info") or {}
    groups = info.get("access_groups") or []
    return (
        name.startswith(GROUP_PREFIX + "/")
        or (isinstance(groups, list) and access_group in groups)
        or info.get(MANAGED) is True
    )


def _claimed(entry: Mapping[str, Any]) -> str | None:
    """The hallmark a deployment says Assay wrote it for, if it says so."""
    info = entry.get("model_info") or {}
    hallmark = info.get(HALLMARK)
    return hallmark if info.get(MANAGED) is True and isinstance(hallmark, str) else None


def _in_scope(entry: Mapping[str, Any], route: str | None) -> bool:
    if route is None:
        return True
    info = entry.get("model_info") or {}
    name = str(entry.get("model_name") or "")
    return info.get(ROUTE) == route or name.startswith(f"{GROUP_PREFIX}/{route}/")


def _repair_of(entry: Mapping[str, Any], action: RepairAction, why: str) -> Repair:
    info = entry.get("model_info") or {}
    route = info.get(ROUTE)
    return Repair(
        action,
        str(entry.get("model_name") or ""),
        why,
        deployment=str(info["id"]) if info.get("id") is not None else None,
        hallmark=_claimed(entry),
        route=route if isinstance(route, str) else None,
    )


def _changed(entry: Mapping[str, Any], spec: DeploymentSpec) -> Repair:
    """The repair of a deployment that is as Assay wrote it, when what Assay
    writes for it has changed: an update in place, or -- when a field Assay
    wrote is gone, which an update cannot remove -- written again."""
    held_params = _compared_params(entry.get("litellm_params") or {})
    wanted = _compared_params(spec.litellm_params)
    held_info = _assay_info(entry.get("model_info") or {})
    wanted_info = _assay_info(spec.model_info)
    changed = sorted(
        {k for k in {*held_params, *wanted} if held_params.get(k) != wanted.get(k)}
        | {k for k in {*held_info, *wanted_info} if held_info.get(k) != wanted_info.get(k)}
    )
    # An update merges into what the gateway holds: it cannot take a key away.
    action: RepairAction = (
        "update"
        if set(held_params) <= set(wanted) and set(held_info) <= set(wanted_info)
        else "restore"
    )
    return _replace(
        _repair_of(entry, action, "what Assay writes for it changed: " + ", ".join(changed)),
        route=spec.route,
    )


def plan(
    desired: Mapping[str, DeploymentSpec],
    held: Iterable[Mapping[str, Any]],
    *,
    access_group: str,
    route: str | None = None,
) -> list[Repair]:
    """The repairs that make what the gateway holds what the routes need.
    ``route`` limits it to one route's deployments."""
    entries = [e for e in held if governed(e, access_group) and _in_scope(e, route)]
    # A deployment whose id is its hallmark's is the one Assay wrote: it is
    # kept before any other that claims the same hallmark.
    entries.sort(
        key=lambda e: 0 if (e.get("model_info") or {}).get("id") == _claimed(e) else 1
    )
    repairs: list[Repair] = []
    kept: set[str] = set()
    for entry in entries:
        hallmark = _claimed(entry)
        spec = desired.get(hallmark) if hallmark is not None else None
        if hallmark is None:
            repairs.append(
                _repair_of(
                    entry,
                    "remove",
                    "it is in a governed group or the access group, but Assay did not write it",
                )
            )
        elif spec is None:
            repairs.append(_repair_of(entry, "remove", "no route sends calls to its hallmark"))
        elif hallmark in kept:
            repairs.append(
                _repair_of(entry, "remove", "a second deployment for the same hallmark")
            )
        elif tampered(entry):
            kept.add(hallmark)
            repairs.append(
                _repair_of(
                    entry,
                    "restore",
                    EDITED,
                )
            )
        elif held_digest(entry) != spec.model_info[SPEC]:
            kept.add(hallmark)
            repairs.append(_changed(entry, spec))
        else:
            kept.add(hallmark)
    for hallmark, spec in desired.items():
        if hallmark not in kept and (route is None or spec.route == route):
            repairs.append(
                Repair(
                    "create",
                    spec.model_name,
                    "a route sends calls to its hallmark",
                    deployment=hallmark,
                    hallmark=hallmark,
                    route=spec.route,
                )
            )
    return repairs


# --------------------------------------------------------------------------- #
# The service
# --------------------------------------------------------------------------- #
class GatewayDeployments:
    """Writes, checks and repairs the gateway's deployments for prompt routes."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        routes: Any = None,
        hallmarks: Any = None,
    ) -> None:
        self._settings = settings
        # For tests: an httpx transport in place of the network.
        self._transport = transport
        self._routes = routes
        self._hallmarks = hallmarks
        self._admin: LiteLLMAdmin | None = None
        self._lock = threading.Lock()

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def active(self) -> bool:
        """Whether there is a gateway to write to: the litellm adapter."""
        return self.settings.gateway.adapter == "litellm"

    @property
    def admin(self) -> LiteLLMAdmin:
        """The admin client for the gateway the settings name now."""
        config = self.settings.gateway.litellm
        with self._lock:
            if self._admin is None or self._admin.config is not config:
                if self._admin is not None:
                    self._admin.close()
                self._admin = LiteLLMAdmin(config, transport=self._transport)
            return self._admin

    def close(self) -> None:
        with self._lock:
            if self._admin is not None:
                self._admin.close()
                self._admin = None

    @property
    def routes(self) -> Any:
        from assay.release.routes import get_route_store

        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> Any:
        from assay.release.hallmarks import get_hallmark_store

        return self._hallmarks or get_hallmark_store()

    def desired(
        self, route: str | None = None
    ) -> tuple[dict[str, DeploymentSpec], list[dict[str, Any]]]:
        """Every deployment the prompt routes need, by hallmark, and the
        hallmarks whose deployment cannot be specified."""
        specs: dict[str, DeploymentSpec] = {}
        problems: list[dict[str, Any]] = []
        for named in self.routes.all():
            if named.kind != "prompt" or (route is not None and named.name != route):
                continue
            weights = {h: w for h, w in named.traffic.items() if w > 0}
            for shadow in named.shadow:
                weights.setdefault(shadow, 0.0)
            for hallmark_id, weight in weights.items():
                record = self.hallmarks.find(hallmark_id)
                if record is None:
                    problems.append(
                        {
                            "route": named.name,
                            "hallmark": hallmark_id,
                            "problem": "no such hallmark",
                        }
                    )
                    continue
                try:
                    specs[hallmark_id] = desired_spec(
                        named.name, record, weight, self.settings
                    )
                except AssayError as exc:
                    problems.append(
                        {"route": named.name, "hallmark": hallmark_id, "problem": exc.message}
                    )
        return specs, problems

    def reconcile(
        self, *, route: str | None = None, dry_run: bool = False, actor: str = "system"
    ) -> ReconcileReport:
        """Repair what the gateway holds (see the module docstring). A repair
        that fails is reported and left for the next reconcile."""
        desired, problems = self.desired(route)
        repairs = plan(
            desired,
            self.admin.deployments(),
            access_group=self.settings.gateway.litellm.access_group,
            route=route,
        )
        if dry_run:
            return ReconcileReport(tuple(repairs), tuple(problems), True)
        done = [self._apply(r, desired, actor) for r in repairs]
        return ReconcileReport(tuple(done), tuple(problems), False)

    def _execute(self, repair: Repair, desired: Mapping[str, DeploymentSpec]) -> None:
        spec = desired.get(repair.hallmark) if repair.hallmark is not None else None
        if repair.action == "remove" and repair.deployment is not None:
            self.admin.delete_deployment(repair.deployment)
        elif repair.action == "update" and spec is not None and repair.deployment:
            self.admin.update_deployment(
                repair.deployment,
                {
                    "model_name": spec.model_name,
                    "litellm_params": spec.litellm_params,
                    "model_info": spec.model_info,
                },
            )
        elif repair.action == "restore" and spec is not None:
            if repair.deployment is not None:
                self.admin.delete_deployment(repair.deployment)
            self.admin.create_deployment(spec.body())
        elif repair.action == "create" and spec is not None:
            self.admin.create_deployment(spec.body())
        else:  # pragma: no cover - plan() only makes the repairs above
            raise ValueError(f"cannot apply {repair}")

    def _apply(
        self, repair: Repair, desired: Mapping[str, DeploymentSpec], actor: str
    ) -> Repair:
        try:
            self._execute(repair, desired)
        except AssayError as exc:
            logger.warning(
                "gateway.repair_failed", extra={**repair.as_dict(), "error": exc.message}
            )
            return _replace(repair, error=exc.message)
        self._audit(repair, actor)
        return _replace(repair, done=True)

    def _audit(self, repair: Repair, actor: str) -> None:
        from assay.core.audit import get_audit_log
        from assay.core.db import get_database

        with get_database().transaction() as tx:
            get_audit_log().append(
                tx,
                "gateway.reconcile",
                "gateway_deployment",
                repair.deployment or repair.model_name,
                actor=actor,
                detail={
                    "repair": repair.action,
                    "model_name": repair.model_name,
                    "route": repair.route,
                    "why": repair.why,
                    **({"tampered": True} if repair.why == EDITED else {}),
                },
                hallmark_id=repair.hallmark,
            )

    def prepare(
        self,
        route: str,
        weights: Mapping[str, float],
        *,
        actor: str,
        strict: bool = True,
        records: Mapping[str, Any] | None = None,
    ) -> list[Repair]:
        """Before a route write names the hallmarks in ``weights``: create
        the deployments the gateway does not hold, and restore any edited in
        it. With ``strict``, a deployment that cannot be written refuses the
        write. ``records`` gives hallmarks not stored yet, such as a
        successor about to supersede one the route names."""
        if not self.active or not weights:
            return []
        try:
            desired: dict[str, DeploymentSpec] = {}
            for hallmark_id, weight in weights.items():
                record = (records or {}).get(hallmark_id) or self.hallmarks.find(hallmark_id)
                if record is None:
                    continue  # the route store refuses a hallmark that does not exist
                desired[hallmark_id] = desired_spec(route, record, weight, self.settings)
            held = [e for e in self.admin.deployments() if _claimed(e) in desired]
            made: list[Repair] = []
            for repair in plan(
                desired, held, access_group=self.settings.gateway.litellm.access_group
            ):
                if repair.action not in ("create", "restore"):
                    continue  # the reconcile after the write makes the rest
                self._execute(repair, desired)
                self._audit(repair, actor)
                made.append(_replace(repair, done=True))
            return made
        except AssayError as exc:
            if strict:
                raise
            logger.warning(
                "gateway.prepare_deferred",
                extra={"route": route, "error": exc.message, "retry": "the next reconcile"},
            )
            return []


def _replace(repair: Repair, **changes: Any) -> Repair:
    return Repair(**{**asdict(repair), **changes})


def route_weights(changes: Mapping[str, Any]) -> dict[str, float]:
    """The hallmarks a route write's changes send calls to: its traffic and
    its shadows."""
    weights = {
        str(h): float(w) for h, w in (changes.get("traffic") or {}).items() if float(w) > 0
    }
    for shadow in changes.get("shadow") or ():
        weights.setdefault(str(shadow), 0.0)
    return weights


def prepare_route_write(
    route: str, changes: Mapping[str, Any], *, action: str, actor: str
) -> None:
    """Before a prompt-route write: the deployments it is about to send calls
    to. A rollback or a teardown goes ahead whatever the gateway does -- the
    route is Assay's to move -- and reconciling writes what it needs later."""
    service = get_gateway_deployments()
    if service.active:
        service.prepare(
            route,
            route_weights(changes),
            actor=actor,
            strict=action not in ("rollback", "teardown"),
        )


def after_route_write(route: str, actor: str) -> None:
    """After a prompt-route write commits: reconcile the route, so a hallmark
    the write took traffic from loses its deployment only now. Never raises:
    the write is done, and the sweep retries."""
    service = get_gateway_deployments()
    if not service.active:
        return
    try:
        service.reconcile(route=route, actor=actor)
    except Exception as exc:
        logger.warning(
            "gateway.reconcile_deferred",
            extra={"route": route, "error": getattr(exc, "message", type(exc).__name__)},
        )


def sweep_gateway() -> ReconcileReport | None:
    """The release sweep's reconcile of every prompt route; None under the
    direct adapter. Logged only when it changed something."""
    service = get_gateway_deployments()
    if not service.active:
        return None
    report = service.reconcile(actor="system")
    if not report.clean:
        logger.warning("gateway.sweep", extra=report.as_dict())
    from assay.gateway.governance import check_scope, sync_budgets

    found = check_scope(service.admin, service.settings)
    if found:
        logger.error("gateway.scope_breach", extra={"keys": [b.as_dict() for b in found]})
    sync_budgets(service.admin, service.settings)
    return report


_SERVICE: GatewayDeployments | None = None


def get_gateway_deployments() -> GatewayDeployments:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = GatewayDeployments()
    return _SERVICE


def set_gateway_deployments(service: GatewayDeployments | None) -> None:
    """Replace the service; the one it replaces closes its connections."""
    global _SERVICE
    if _SERVICE is not None and _SERVICE is not service:
        _SERVICE.close()
    _SERVICE = service
