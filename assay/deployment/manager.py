"""Deployment manager.

The single entry point for putting a model version into service. It:

1. resolves the provider (local or SageMaker) and strategy from configuration
   or from the request,
2. refuses a deployment that no valid hallmark covers,
3. records a deployment row and its event timeline,
4. runs the strategy -- every traffic step of which is written to the model's
   route, under hallmarks, before the provider applies it
   (:class:`~assay.deployment.governed.GovernedProvider`),
5. on success makes the deployment's hallmark the route's current one, and
   keeps the registry's stages -- now a compatibility view -- in agreement.

Step 2 is the important one (docs/hallmarks.md). A deployment names the
hallmark it rolls out (``hallmark_id``), or takes the newest valid one for its
version and route. Live strategies -- direct, blue-green, canary -- need a
``production`` hallmark, which is issued only after the gate compared the
version with the live one on held-out rows neither trained on. ``shadow``
serves nothing, so a ``staging`` hallmark is enough for it (I6).

There is no override here. An operator who must ship anyway issues a forced
hallmark from the CLI (``assay hallmarks force``), which is signed, audited
and flagged wherever it is shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assay.core.audit import audit
from assay.core.config import Settings, get_settings
from assay.core.exceptions import (
    DeploymentError,
    HallmarkNotFoundError,
    RollbackError,
)
from assay.core.logging import get_logger
from assay.core.utils import utcnow_iso
from assay.deployment.base import DeploymentProvider, DeploymentStore, get_deployment_store
from assay.deployment.blue_green import BlueGreenStrategy
from assay.deployment.canary import CanaryStrategy
from assay.deployment.direct import DirectStrategy
from assay.deployment.governed import GovernedProvider, governed
from assay.deployment.local_provider import get_local_provider
from assay.deployment.rollback import RollbackManager
from assay.deployment.shadow import ShadowStrategy
from assay.deployment.strategy import HealthProbe, Strategy, StrategyContext
from assay.registry.base import ModelRegistry
from assay.registry.context import default_model_name, endpoint_for, signature_of
from assay.registry.factory import get_registry
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import Hallmark, HallmarkStatus, HallmarkStore, get_hallmark_store
from assay.release.routes import RouteAction, RouteStore, get_route_store
from assay.schemas.common import DeploymentState, DeploymentStrategy, ModelStage
from assay.schemas.deployment import (
    Deployment,
    DeploymentRequest,
    DeploymentResult,
    EndpointHealth,
    RollbackResult,
)

logger = get_logger(__name__)

STRATEGIES: dict[DeploymentStrategy, type[Strategy]] = {
    DeploymentStrategy.BLUE_GREEN: BlueGreenStrategy,
    DeploymentStrategy.CANARY: CanaryStrategy,
    DeploymentStrategy.SHADOW: ShadowStrategy,
    DeploymentStrategy.DIRECT: DirectStrategy,
}

# Strategies that end with the candidate answering callers. Only a version with
# a production hallmark -- thresholds, the shared-holdout comparison with the
# live version, and a human where the policy requires one -- may run them.
# Shadow serves nothing, so a staging hallmark is enough for it (I6).
LIVE_STRATEGIES = (
    DeploymentStrategy.DIRECT,
    DeploymentStrategy.BLUE_GREEN,
    DeploymentStrategy.CANARY,
)


class DeploymentRefusedError(DeploymentError):
    """The request cannot be deployed as asked; nothing was changed."""

    code = "deployment_refused"
    http_status = 409


@dataclass(frozen=True)
class DeploymentPlan:
    """What a deployment request resolved to, before anything changes."""

    model_name: str
    endpoint: str
    strategy: DeploymentStrategy
    hallmark: Hallmark

    @property
    def hallmark_id(self) -> str:
        return self.hallmark.id


def build_provider(settings: Settings | None = None) -> DeploymentProvider:
    """Resolve the deployment provider from configuration.

    SageMaker is used only when explicitly configured *and* AWS is enabled; we
    never present the local provider as if it were SageMaker.
    """
    settings = settings or get_settings()
    if settings.deployment.provider == "sagemaker":
        if not settings.aws.enabled:
            raise DeploymentError(
                "deployment provider is set to 'sagemaker' but AWS is disabled; "
                "set ASSAY_AWS__ENABLED=true and configure a role ARN, or switch "
                "to ASSAY_DEPLOYMENT__PROVIDER=local",
                provider="sagemaker",
            )
        from assay.deployment.sagemaker_provider import SageMakerDeploymentProvider

        return SageMakerDeploymentProvider(settings)
    return get_local_provider()


def default_endpoint(settings: Settings) -> str:
    return endpoint_for(default_model_name(settings), settings)


class DeploymentManager:
    """Orchestrates deployments, health checks and rollbacks."""

    def __init__(
        self,
        provider: DeploymentProvider | None = None,
        store: DeploymentStore | None = None,
        registry: ModelRegistry | None = None,
        settings: Settings | None = None,
        probe: HealthProbe | None = None,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._routes = routes
        self._hallmarks = hallmarks
        self.provider: GovernedProvider = governed(provider or build_provider(self.settings))
        if routes is not None or hallmarks is not None:
            self.provider = GovernedProvider(self.provider.inner, routes, hallmarks)
        self.store = store or get_deployment_store()
        self.registry = registry or get_registry()
        self._probe = probe

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    @property
    def probe(self) -> HealthProbe | None:
        if self._probe is None:
            from assay.monitoring.metrics import MetricsProbe

            self._probe = MetricsProbe()
        return self._probe

    # -- deploy -------------------------------------------------------------- #
    def validate_request(self, request: DeploymentRequest) -> DeploymentPlan:
        """Everything that can refuse a deployment, checked without side effects.

        The API calls this before queueing a deployment job, so a request that
        would be refused is refused immediately, not minutes later in a job.
        """
        model_name = request.model_name or default_model_name(self.settings)
        endpoint = endpoint_for(model_name, self.settings)
        if request.endpoint_name and request.endpoint_name != endpoint:
            # An endpoint belongs to one model. Deploying another model onto it
            # would silently change what its callers are scored by.
            raise DeploymentRefusedError(
                f"endpoint {request.endpoint_name!r} does not belong to {model_name}; "
                f"its endpoint is {endpoint!r}",
                model=model_name,
            )
        strategy_kind = request.strategy or DeploymentStrategy(
            self.settings.deployment.strategy
        )
        self.registry.get(model_name, request.model_version)
        hallmark = self._covering_hallmark(request, model_name, endpoint, strategy_kind)
        active = self.store.active(endpoint)
        current_version = active.current_version if active else None
        if strategy_kind in (DeploymentStrategy.CANARY, DeploymentStrategy.SHADOW) and (
            current_version is not None and current_version != request.model_version
        ):
            self._check_contracts_match(model_name, current_version, request.model_version)
        return DeploymentPlan(model_name, endpoint, strategy_kind, hallmark)

    def _covering_hallmark(
        self,
        request: DeploymentRequest,
        model_name: str,
        endpoint: str,
        strategy: DeploymentStrategy,
    ) -> Hallmark:
        """The hallmark this deployment rolls out: the one named, or the newest
        valid one for the version and route that the strategy accepts."""
        live = strategy in LIVE_STRATEGIES
        stages = ("production",) if live else ("production", "staging")
        version = request.model_version
        now = utcnow_iso()

        def problem(record: Hallmark, accepted: tuple[str, ...] | None = stages) -> str | None:
            return hallmark_problem(
                record,
                route=endpoint,
                kind="model",
                name=model_name,
                version=version,
                stages=accepted,
                keyring=self.hallmarks.keyring,
                now=now,
            )

        if request.hallmark_id:
            named = self.hallmarks.find(request.hallmark_id)
            if named is None:
                raise HallmarkNotFoundError(
                    f"no hallmark {request.hallmark_id!r}", hallmark=request.hallmark_id
                )
            why = problem(named)
            if why is not None:
                raise DeploymentRefusedError(
                    f"hallmark {named.id} cannot deploy {model_name} v{version} to {endpoint} "
                    f"with {strategy.value}: {why}",
                    model=model_name,
                    version=version,
                    hallmark=named.id,
                )
            return named

        found = self.hallmarks.recent(
            limit=20,
            route=endpoint,
            status=HallmarkStatus.VALID,
            kind="model",
            name=model_name,
            version=version,
        )
        for record in found:
            if problem(record) is None:
                return record
        if live and any(
            r.scope.stage == "staging" and problem(r, ("staging",)) is None for r in found
        ):
            raise DeploymentRefusedError(
                f"model {model_name} v{version} holds a staging hallmark only; only a "
                f"production hallmark takes live traffic ({strategy.value} would make it the "
                "one answering callers). Request a production hallmark -- the gate compares "
                "it with the live version on held-out rows neither trained on (POST "
                f"/api/v1/models/{model_name}/versions/{version}/approve with target_stage "
                "Production) -- or deploy it with the shadow strategy to score live inputs "
                "without serving them.",
                model=model_name,
                version=version,
                needed="production",
            )
        needed = "production" if live else "staging or production"
        raise DeploymentRefusedError(
            f"model {model_name} v{version} has no valid {needed} hallmark for {endpoint}. "
            "Only the approval gate issues one: request it with POST "
            f"/api/v1/models/{model_name}/versions/{version}/approve or POST /api/v1/hallmarks",
            model=model_name,
            version=version,
            needed=needed,
        )

    def _check_contracts_match(self, model_name: str, live: int, candidate: int) -> None:
        """Canary and shadow send one request to two versions.

        That only works when both accept the same input. A version with a
        different feature set would fail on its share of traffic (canary) or on
        every mirrored request (shadow) -- which reads as a bad model when the
        real problem is a bad rollout. Such a change needs a full switch.
        """
        live_sig = signature_of(self.registry.get(model_name, live))
        cand_sig = signature_of(self.registry.get(model_name, candidate))
        if live_sig is None or cand_sig is None:
            return
        if set(live_sig.feature_columns) != set(cand_sig.feature_columns):
            added = sorted(set(cand_sig.feature_columns) - set(live_sig.feature_columns))
            removed = sorted(set(live_sig.feature_columns) - set(cand_sig.feature_columns))
            raise DeploymentRefusedError(
                f"v{candidate} and the live v{live} take different inputs "
                f"(added: {', '.join(added) or 'none'}; removed: {', '.join(removed) or 'none'}), "
                "so they cannot share traffic; deploy it with blue_green or direct",
                model=model_name,
            )

    def deploy(
        self,
        request: DeploymentRequest,
        actor: str = "system",
        sleep: Any = None,
        on_created: Any = None,
    ) -> DeploymentResult:
        """Put a version into service under its hallmark.

        ``sleep`` replaces the canary's wait between steps; the job runner
        passes one that wakes to honour cancellation.
        """
        plan = self.validate_request(request)
        model_name, endpoint, strategy_kind = plan.model_name, plan.endpoint, plan.strategy
        candidate = self.registry.get(model_name, request.model_version)
        active = self.store.active(endpoint)
        current_version = active.current_version if active else None

        config = self.settings.deployment
        if request.canary_steps:
            config = config.model_copy(update={"canary_steps": request.canary_steps})

        deployment = self.store.create(
            endpoint_name=endpoint,
            provider=self.provider.name,
            strategy=strategy_kind,
            model_name=model_name,
            candidate_version=candidate.version,
            current_version=current_version,
            previous_version=active.previous_version if active else None,
            metadata={
                "reason": request.reason,
                "actor": actor,
                "hallmark_id": plan.hallmark_id,
                "hallmark_stage": plan.hallmark.scope.stage,
                "forced": plan.hallmark.forced,
                "candidate_stage": candidate.stage.value,
            },
        )

        if on_created is not None:
            on_created(deployment.id)
        if strategy_kind == DeploymentStrategy.CANARY and sleep is not None:
            strategy: Strategy = CanaryStrategy(self.settings, sleep=sleep)
        else:
            strategy = STRATEGIES[strategy_kind](self.settings)
        ctx = StrategyContext(
            deployment=deployment,
            provider=self.provider,
            store=self.store,
            model_name=model_name,
            candidate_version=candidate.version,
            current_version=current_version,
            config=config,
            settings=self.settings,
            probe=self.probe,
            # What the governed provider maps the candidate's traffic to.
            metadata={
                "deployment_id": deployment.id,
                "hallmark_id": plan.hallmark_id,
                "candidate_version": candidate.version,
                "actor": actor,
                "reason": request.reason
                or f"{strategy_kind.value} deployment {deployment.id}",
            },
        )

        logger.info(
            "deployment.started",
            extra={
                "deployment_id": deployment.id,
                "endpoint": endpoint,
                "model": model_name,
                "candidate_version": candidate.version,
                "current_version": current_version,
                "strategy": strategy_kind.value,
                "provider": self.provider.name,
                "hallmark_id": plan.hallmark_id,
            },
        )

        try:
            result = strategy.execute(ctx)
        except DeploymentError:
            audit(
                "deployment.deploy",
                "deployment",
                deployment.id,
                outcome="failure",
                endpoint=endpoint,
                model=model_name,
                version=candidate.version,
                strategy=strategy_kind.value,
                hallmark_id=plan.hallmark_id,
            )
            raise

        if result.succeeded and strategy_kind != DeploymentStrategy.SHADOW:
            self._settle(
                endpoint,
                "promote",
                actor,
                f"deployment {deployment.id} completed",
                current=plan.hallmark_id,
            )
            self._sync_registry_stage(model_name, candidate.version, current_version, actor)

        audit(
            "deployment.deploy",
            "deployment",
            deployment.id,
            outcome="success" if result.succeeded else "failure",
            endpoint=endpoint,
            model=model_name,
            version=candidate.version,
            previous_version=current_version,
            strategy=strategy_kind.value,
            rolled_back=result.rolled_back,
            actor=actor,
            hallmark_id=plan.hallmark_id,
            forced_hallmark=plan.hallmark.forced,
        )
        return result

    def _settle(
        self,
        endpoint: str,
        action: RouteAction,
        actor: str,
        reason: str,
        current: str | None = None,
    ) -> None:
        """Make the route's current hallmark agree with what now serves."""
        try:
            self.routes.settle(
                endpoint,
                kind="model",
                action=action,
                actor=actor,
                current=current,
                reason=reason,
            )
        except Exception as exc:
            # Traffic already moved under its hallmarks; only the bookkeeping
            # of which one is current is behind.
            logger.error(
                "deployment.route_settle_failed",
                extra={"endpoint": endpoint, "action": action, "error": str(exc)},
            )

    def _sync_registry_stage(
        self, model_name: str, version: int, previous: int | None, actor: str
    ) -> None:
        """Move the deployed version to Production in the registry."""
        try:
            current = self.registry.get(model_name, version)
            if current.stage == ModelStage.PRODUCTION:
                return
            chain = [
                ModelStage.DEVELOPMENT,
                ModelStage.VALIDATION,
                ModelStage.STAGING,
                ModelStage.PRODUCTION,
            ]
            start = chain.index(current.stage) if current.stage in chain else 0
            for stage in chain[start + 1 :]:
                self.registry.transition_stage(
                    model_name,
                    version,
                    stage,
                    reason="deployed to the live endpoint",
                    actor=actor,
                )
        except Exception as exc:
            logger.error(
                "deployment.registry_sync_failed",
                extra={
                    "model": model_name,
                    "version": version,
                    "error": str(exc),
                    "impact": "the version is serving but its registry stage is stale",
                },
            )

    # -- inspection ---------------------------------------------------------- #
    def status(self, endpoint_name: str | None = None) -> Deployment | None:
        endpoint = endpoint_name or default_endpoint(self.settings)
        return self.store.active(endpoint) or self.store.latest(endpoint)

    def list(self, endpoint_name: str | None = None, limit: int = 50) -> list[Deployment]:
        return self.store.list(endpoint_name, limit)

    def health(self, endpoint_name: str | None = None) -> EndpointHealth:
        endpoint = endpoint_name or default_endpoint(self.settings)
        deployment = self.status(endpoint)
        model_name = deployment.model_name if deployment else default_model_name(self.settings)
        return self.provider.health_check(endpoint, model_name)

    def provider_status(self, endpoint_name: str | None = None) -> dict[str, Any]:
        endpoint = endpoint_name or default_endpoint(self.settings)
        return self.provider.status(endpoint)

    # -- rollback ------------------------------------------------------------ #
    def rollback(
        self,
        endpoint_name: str | None = None,
        to_version: int | None = None,
        reason: str = "manual rollback",
        actor: str = "system",
    ) -> RollbackResult:
        """The model route's rollback: back to its previous valid hallmark."""
        endpoint = endpoint_name or default_endpoint(self.settings)
        manager = RollbackManager(
            self.provider,
            self.store,
            self.registry,
            self.settings,
            resolver=self.rollback_target,
        )
        result = manager.rollback(endpoint, to_version, reason, actor)
        self._settle(endpoint, "rollback", actor, f"rollback: {reason}")
        return result

    def rollback_target(self, deployment: Deployment, to_version: int | None = None) -> int:
        """The version a rollback restores, and only one a valid hallmark covers.

        The route's previous hallmark if it is still valid; otherwise the
        newest valid production hallmark in the route's history. With neither,
        it refuses rather than guess. An explicit ``to_version`` must hold a
        valid production hallmark for the route.
        """
        endpoint, model_name = deployment.endpoint_name, deployment.model_name
        now = utcnow_iso()

        def usable(hallmark_id: str | None, version: int | None = None) -> Hallmark | None:
            record = self.hallmarks.find(hallmark_id) if hallmark_id else None
            if record is None:
                return None
            why = hallmark_problem(
                record,
                route=endpoint,
                kind="model",
                name=model_name,
                version=version,
                stages=("production",),
                keyring=self.hallmarks.keyring,
                now=now,
            )
            return record if why is None else None

        def covered(version: int) -> int:
            records = self.hallmarks.recent(
                limit=20,
                route=endpoint,
                status=HallmarkStatus.VALID,
                kind="model",
                name=model_name,
                version=version,
            )
            if not any(usable(record.id, version) is not None for record in records):
                raise RollbackError(
                    f"{model_name} v{version} has no valid production hallmark for {endpoint}; "
                    "a rollback restores only a version one covers",
                    endpoint=endpoint,
                    to_version=version,
                )
            return version

        if to_version is not None:
            self.registry.get(model_name, to_version)
            return covered(to_version)

        route = self.routes.find(endpoint)
        if route is None:
            # Deployed before routes existed: the recorded previous version,
            # if a hallmark covers it.
            return covered(
                RollbackManager(
                    self.provider, self.store, self.registry, self.settings
                ).resolve_target(deployment)
            )
        current = usable(route.current)
        serving = (
            current.artifact.version if current is not None else deployment.current_version
        )
        # Only a hallmark that was once the route's current: one that only held
        # a canary's share was never trusted with all of the traffic.
        candidates = [route.previous] + [
            change.current for change in self.routes.history(endpoint, limit=200)
        ]
        for hallmark_id in dict.fromkeys(h for h in candidates if h and h != route.current):
            record = usable(hallmark_id)
            if record is not None and record.artifact.version != serving:
                return record.artifact.version
        raise RollbackError(
            f"no rollback target on {endpoint}: its previous hallmark is no longer valid and "
            "no other valid production hallmark is in its history",
            endpoint=endpoint,
            current_version=serving,
        )

    def terminate(self, endpoint_name: str | None = None, actor: str = "system") -> None:
        endpoint = endpoint_name or default_endpoint(self.settings)
        self.provider.teardown(endpoint, actor=actor)
        deployment = self.status(endpoint)
        if deployment:
            self.store.update(deployment.id, state=DeploymentState.TERMINATED)
            self.store.add_event(deployment.id, "terminated", {})
        audit("deployment.terminate", "deployment", endpoint, actor=actor)


_MANAGER: DeploymentManager | None = None


def get_deployment_manager() -> DeploymentManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = DeploymentManager()
    return _MANAGER


def set_deployment_manager(manager: DeploymentManager | None) -> None:
    global _MANAGER
    _MANAGER = manager
