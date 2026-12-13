"""Adopting what served before routes existed (docs/hallmarks.md, Upgrading).

Deployments made before Phase 2 have no hallmarks, so their endpoints refuse
until they get one. Adoption decides each version that is serving -- the
active deployment's traffic and shadow, or the registry's Production version
when nothing is deployed -- under the policy in force, exactly as any request:

- a version that passes gets its hallmark, and once every live version of a
  model has one, the model's route is written (action ``adopt``);
- a version that needs a person is left pending for an approver;
- a version that fails, or has no artifact record, is reported for an operator
  to retrain, backfill (``assay artifacts backfill``) or force.

Nothing is forced and nothing is approved on anyone's behalf.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from assay.core.config import Settings, get_settings
from assay.core.exceptions import ArtifactNotFoundError, AssayError
from assay.core.logging import get_logger
from assay.core.utils import utcnow_iso
from assay.deployment.base import DeploymentStore, get_deployment_store
from assay.registry.base import ModelRegistry
from assay.registry.context import endpoint_for
from assay.registry.factory import get_registry
from assay.release.decisions import DecisionService, HallmarkRequest
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import HallmarkStatus, Stage
from assay.release.routes import RouteStore, get_route_store

logger = get_logger(__name__)

Outcome = Literal[
    "covered", "issued", "pending", "refused", "no_record", "would_issue", "would_wait"
]


@dataclass(frozen=True)
class Adoption:
    """What adoption found or did for one serving version."""

    model: str
    route: str
    version: int
    stage: str
    outcome: Outcome
    hallmark_id: str | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RouteAdoption:
    model: str
    route: str
    versions: tuple[Adoption, ...]
    written: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "route": self.route,
            "written": self.written,
            "detail": self.detail,
            "versions": [v.as_dict() for v in self.versions],
        }


class Adopter:
    def __init__(
        self,
        settings: Settings | None = None,
        registry: ModelRegistry | None = None,
        deployments: DeploymentStore | None = None,
        routes: RouteStore | None = None,
        service: DecisionService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or get_registry()
        self.deployments = deployments or get_deployment_store()
        self.routes = routes or get_route_store()
        self.service = service or DecisionService(
            settings=self.settings, registry=self.registry
        )

    def adopt(
        self, model: str | None = None, *, actor: str, dry_run: bool = False
    ) -> list[RouteAdoption]:
        names = [model] if model else [m["name"] for m in self.registry.list_models()]
        return [r for r in (self._adopt_model(n, actor, dry_run) for n in names) if r]

    def _serving(self, model: str, route: str) -> tuple[dict[int, float], int | None]:
        """The versions serving on the route now: by weight, and the shadow."""
        deployment = self.deployments.active(route)
        if deployment is not None and deployment.traffic:
            weights = {int(v): float(w) for v, w in deployment.traffic.items()}
            return weights, deployment.shadow_version
        serving = self.registry.get_serving(model)
        return ({serving.version: 100.0} if serving is not None else {}), None

    def _adopt_model(self, model: str, actor: str, dry_run: bool) -> RouteAdoption | None:
        route = endpoint_for(model, self.settings)
        existing = self.routes.find(route)
        if existing is not None and existing.traffic:
            return RouteAdoption(model, route, (), False, "the route is already written")
        weights, shadow_version = self._serving(model, route)
        if not weights:
            return None
        live = [
            self._adopt_version(model, route, v, "production", actor, dry_run) for v in weights
        ]
        shadow = (
            [self._adopt_version(model, route, shadow_version, "staging", actor, dry_run)]
            if shadow_version is not None and shadow_version not in weights
            else []
        )
        versions = tuple(live + shadow)
        covered = {
            a.version: a.hallmark_id for a in live if a.outcome in ("covered", "issued")
        }
        if dry_run or len(covered) != len(live):
            missing = sorted(set(weights) - set(covered))
            detail = (
                "dry run: nothing was written"
                if dry_run
                else f"not written: version(s) {missing} have no valid production hallmark"
            )
            return RouteAdoption(model, route, versions, False, detail)
        traffic: dict[str, float] = {}
        for version, weight in weights.items():
            hallmark = covered[version]
            assert hallmark is not None
            traffic[hallmark] = traffic.get(hallmark, 0.0) + weight
        shadow_ids = [
            a.hallmark_id
            for a in shadow
            if a.outcome in ("covered", "issued") and a.hallmark_id
        ]
        primary = max(traffic.items(), key=lambda item: item[1])[0]
        self.routes.update(
            route,
            kind="model",
            action="adopt",
            actor=actor,
            reason="adopted: serving from before routes existed",
            hallmark_id=primary,
            traffic=traffic,
            shadow=shadow_ids,
            current=primary,
        )
        return RouteAdoption(model, route, versions, True, "route written")

    def _adopt_version(
        self, model: str, route: str, version: int, stage: Stage, actor: str, dry_run: bool
    ) -> Adoption:
        stages = ("production",) if stage == "production" else ("production", "staging")
        now = utcnow_iso()
        for record in self.service.store.recent(
            limit=20,
            route=route,
            status=HallmarkStatus.VALID,
            kind="model",
            name=model,
            version=version,
        ):
            if (
                hallmark_problem(
                    record,
                    route=route,
                    kind="model",
                    name=model,
                    version=version,
                    stages=stages,
                    keyring=self.service.store.keyring,
                    now=now,
                )
                is None
            ):
                return Adoption(model, route, version, stage, "covered", record.id)
        request = HallmarkRequest(
            kind="model",
            name=model,
            version=version,
            stage=stage,
            reason="adopted: serving from before routes existed",
        )
        try:
            if dry_run:
                decision = self.service.decide(request, requested_by=actor)
                if decision.failed:
                    return Adoption(
                        model, route, version, stage, "refused", None, decision.refusal()
                    )
                outcome: Outcome = "would_wait" if decision.needs_human else "would_issue"
                return Adoption(model, route, version, stage, outcome)
            hallmark = self.service.request(request, actor=actor)
        except ArtifactNotFoundError as exc:
            return Adoption(model, route, version, stage, "no_record", None, exc.message)
        except AssayError as exc:
            return Adoption(
                model,
                route,
                version,
                stage,
                "refused",
                exc.details.get("hallmark"),
                exc.message,
            )
        if hallmark.status is HallmarkStatus.PENDING:
            return Adoption(
                model,
                route,
                version,
                stage,
                "pending",
                hallmark.id,
                hallmark.status_reason or "",
            )
        return Adoption(model, route, version, stage, "issued", hallmark.id)
