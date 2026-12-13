"""The governed provider: traffic moves only under hallmarks (docs/hallmarks.md).

It wraps the provider the deployment manager drives. Before a traffic change
reaches the provider, every version in it is mapped to the valid hallmark that
covers it, and the change is written to the model's route: a new revision, a
history row and an audit event. A version no hallmark covers refuses the
change, so no strategy step, rollback or restore can route traffic around the
release control.

Which hallmark carries a version:

1. the deployment's own hallmark, for its candidate version;
2. a hallmark the route already names for that version;
3. the newest valid hallmark for that version and route.

Live traffic needs a ``production`` hallmark; a shadow version may also be
carried by a ``staging`` one (I6). If the provider then fails to apply the
change, the route is written back: the provider still routes the old split.
"""

from __future__ import annotations

from typing import Any

from assay.core.exceptions import NoValidHallmarkError
from assay.core.logging import get_logger
from assay.core.utils import utcnow_iso
from assay.deployment.base import DeploymentProvider
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import HallmarkStatus, HallmarkStore, get_hallmark_store
from assay.release.routes import Route, RouteStore, get_route_store
from assay.schemas.deployment import EndpointHealth, TrafficSplit

logger = get_logger(__name__)

LIVE_STAGES = ("production",)
SHADOW_STAGES = ("production", "staging")


class GovernedProvider(DeploymentProvider):
    """Writes each traffic change to the route, under hallmarks, then applies it."""

    def __init__(
        self,
        inner: DeploymentProvider,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self._routes = routes
        self._hallmarks = hallmarks

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    def __getattr__(self, attribute: str) -> Any:
        # Provider-specific reads (the local provider's cache and routing).
        if attribute.startswith("_"):
            raise AttributeError(attribute)
        return getattr(self.inner, attribute)

    # -- provider interface -------------------------------------------------- #
    def apply(
        self,
        endpoint_name: str,
        model_name: str,
        traffic: TrafficSplit,
        shadow_version: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta = metadata or {}
        before = self.routes.find(endpoint_name)
        now = utcnow_iso()
        weights: dict[str, float] = {}
        for version, weight in traffic.weights.items():
            hallmark = self.hallmark_for(
                endpoint_name, model_name, version, live=True, route=before, meta=meta, now=now
            )
            weights[hallmark] = weights.get(hallmark, 0.0) + float(weight)
        shadow = (
            [
                self.hallmark_for(
                    endpoint_name,
                    model_name,
                    shadow_version,
                    live=False,
                    route=before,
                    meta=meta,
                    now=now,
                )
            ]
            if shadow_version is not None
            else []
        )
        actor = str(meta.get("actor") or "system")
        detail = {
            "versions": traffic.as_dict(),
            "shadow_version": shadow_version,
            **({"deployment_id": meta["deployment_id"]} if meta.get("deployment_id") else {}),
        }
        self.routes.update(
            endpoint_name,
            kind="model",
            action="traffic",
            actor=actor,
            reason=meta.get("reason"),
            hallmark_id=meta.get("hallmark_id"),
            detail=detail,
            traffic=weights,
            shadow=shadow,
        )
        try:
            return self.inner.apply(
                endpoint_name, model_name, traffic, shadow_version, metadata
            )
        except Exception as exc:
            # The provider still routes the old split; so must the route.
            self.routes.update(
                endpoint_name,
                kind="model",
                action="traffic",
                actor=actor,
                reason=f"the provider could not apply the change ({exc}); the route is restored",
                detail=detail,
                traffic=dict(before.traffic) if before is not None else {},
                shadow=list(before.shadow) if before is not None else [],
            )
            raise

    def hallmark_for(
        self,
        endpoint: str,
        model_name: str,
        version: int,
        *,
        live: bool,
        route: Route | None,
        meta: dict[str, Any],
        now: str,
    ) -> str:
        """The hallmark that carries ``version`` on ``endpoint``, or ``no_valid_hallmark``."""
        stages = LIVE_STAGES if live else SHADOW_STAGES

        def problem(record: Any) -> str | None:
            return hallmark_problem(
                record,
                route=endpoint,
                kind="model",
                name=model_name,
                version=version,
                stages=stages,
                keyring=self.hallmarks.keyring,
                now=now,
            )

        named = meta.get("hallmark_id")
        if named and meta.get("candidate_version") == version:
            record = self.hallmarks.find(named)
            why = "it does not exist" if record is None else problem(record)
            if why is None:
                return str(named)
            raise NoValidHallmarkError(
                f"hallmark {named} cannot carry {model_name} v{version} on {endpoint}: {why}",
                hallmark=named,
                route=endpoint,
                version=version,
            )
        for hallmark_id in route.hallmark_ids() if route is not None else ():
            record = self.hallmarks.find(hallmark_id)
            if (
                record is not None
                and record.artifact.version == version
                and problem(record) is None
            ):
                return hallmark_id
        for record in self.hallmarks.recent(
            limit=20,
            route=endpoint,
            status=HallmarkStatus.VALID,
            kind="model",
            name=model_name,
            version=version,
        ):
            if problem(record) is None:
                return record.id
        needed = "production" if live else "staging or production"
        raise NoValidHallmarkError(
            f"{model_name} v{version} has no valid {needed} hallmark for {endpoint}; no traffic "
            "is routed to a version without one",
            route=endpoint,
            version=version,
            needed=needed,
        )

    def status(self, endpoint_name: str) -> dict[str, Any]:
        return self.inner.status(endpoint_name)

    def health_check(self, endpoint_name: str, model_name: str) -> EndpointHealth:
        return self.inner.health_check(endpoint_name, model_name)

    def teardown(self, endpoint_name: str, actor: str = "system") -> None:
        self.inner.teardown(endpoint_name)
        self.routes.teardown(endpoint_name, actor=actor, reason="the endpoint was torn down")

    def supports_shadow(self) -> bool:
        return self.inner.supports_shadow()


def governed(provider: DeploymentProvider) -> GovernedProvider:
    """``provider`` under the release control (never wrapped twice)."""
    return provider if isinstance(provider, GovernedProvider) else GovernedProvider(provider)
