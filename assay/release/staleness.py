"""The staleness engine (docs/hallmarks.md, Staleness).

A valid hallmark stops serving when something it was decided on no longer
holds (:mod:`assay.release.dependencies`). Three detectors find that:

1. **Registration.** Right after a new version of an artifact is registered,
   in the same process, the hallmarks decided on that name are re-checked
   (:func:`after_registration`, which the artifact repository calls).
2. **Serving.** The release guard re-checks what it serves under -- status,
   signature, record, expiry and the artifact's digest -- within its cache
   window.
3. **The sweep.** :meth:`StalenessEngine.sweep` re-checks every valid
   hallmark: ``assay release sweep``, and the job runner's heartbeat every
   ``release.sweep_seconds``. It catches what another process, or an edit made
   directly in the database, changed.

A new policy is not by itself a failure. A hallmark whose only failing
dependency is the policy is decided again under the policy in force
(:meth:`DecisionService.redecide`): re-issued under it, left pending for a
person, or found stale.

A hallmark that goes stale, or is revoked, moves the routes that serve under
it as the ``on_stale`` setting of the policy in force says:

- ``fallback``: the route returns to its previous valid hallmark, as a rollback
  by ``system``. With none valid, it refuses.
- ``refuse``: the route refuses with ``hallmark_stale`` until a new hallmark is
  promoted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from assay.core.audit import get_audit_log
from assay.core.config import Settings, get_settings
from assay.core.exceptions import AssayError, HallmarkStateError
from assay.core.logging import get_logger
from assay.core.utils import utcnow_iso
from assay.registry.artifacts import Artifact, ArtifactRepository
from assay.release.dependencies import check_dependencies, policy_for_scope
from assay.release.hallmarks import (
    Hallmark,
    HallmarkStatus,
    HallmarkStore,
    get_hallmark_store,
)
from assay.release.promotion import previous_valid, serving_production
from assay.release.routes import Route, RouteStore, get_route_store

if TYPE_CHECKING:
    from assay.core.db import Database
    from assay.deployment.manager import DeploymentManager
    from assay.release.decisions import DecisionService

logger = get_logger(__name__)

Outcome = Literal["holds", "stale", "reissued", "pending", "skipped"]
Effect = Literal["rolled_back", "refusing", "shadow"]

# The heartbeat claims the sweep with this key, like the automation tick.
_SWEEP_KEY = "release.last_sweep"
_SWEEP_LIMIT = 10_000


@dataclass(frozen=True)
class RouteReaction:
    """What one route did when a hallmark it served under stopped serving."""

    route: str
    effect: Effect
    detail: str = ""
    hallmark_id: str | None = None  # where a fallback moved it


@dataclass(frozen=True)
class Finding:
    """What re-checking one hallmark found, and what was done about it."""

    hallmark_id: str
    artifact: str
    route: str
    outcome: Outcome
    detail: str = ""
    successor: str | None = None
    reactions: tuple[RouteReaction, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class StalenessEngine:
    """Finds hallmarks whose dependencies changed, and moves their routes."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: HallmarkStore | None = None,
        routes: RouteStore | None = None,
        repository: ArtifactRepository | None = None,
        service: DecisionService | None = None,
        manager: DeploymentManager | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._routes = routes
        self._repository = repository
        self._service = service
        self._manager = manager

    @classmethod
    def on(cls, db: Database) -> StalenessEngine:
        """An engine whose stores all use ``db``."""
        from assay.core.audit import AuditLog

        audit = AuditLog(db)
        return cls(
            store=HallmarkStore(db, audit_log=audit),
            routes=RouteStore(db, audit),
            repository=ArtifactRepository(db),
        )

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    @property
    def store(self) -> HallmarkStore:
        return self._store or get_hallmark_store()

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def repository(self) -> ArtifactRepository:
        return self._repository or ArtifactRepository(self.store.db)

    @property
    def service(self) -> DecisionService:
        if self._service is None:
            from assay.release.decisions import DecisionService

            self._service = DecisionService(
                store=self.store,
                repository=self.repository,
                settings=self._settings,
                routes=self.routes,
            )
        return self._service

    @property
    def manager(self) -> DeploymentManager:
        if self._manager is not None:
            return self._manager
        from assay.deployment.manager import get_deployment_manager

        return get_deployment_manager()

    # -- detectors ------------------------------------------------------------ #
    def after_registration(self, kind: str, name: str, *, actor: str) -> list[Finding]:
        """Re-check the hallmarks decided on ``kind``/``name``; report the changed."""
        findings = [
            self._check_safely(record, actor=actor)
            for record in self.store.dependents(kind, name)
        ]
        return [f for f in findings if f.outcome not in ("holds", "skipped")]

    def sweep(
        self, *, actor: str = "system", deep: bool = False, dry_run: bool = False
    ) -> list[Finding]:
        """Re-check every valid hallmark, oldest first.

        ``deep`` also re-hashes each model's file. ``dry_run`` decides what
        would happen and changes nothing.
        """
        records = self.store.recent(limit=_SWEEP_LIMIT, status=HallmarkStatus.VALID)
        return [
            self._check_safely(record, actor=actor, deep=deep, dry_run=dry_run)
            for record in reversed(records)
        ]

    def _check_safely(self, record: Hallmark, **options: Any) -> Finding:
        """:meth:`check`, where one hallmark's failure does not stop the others."""
        try:
            return self.check(record, **options)
        except Exception as exc:
            logger.error(
                "release.staleness_check_failed",
                extra={"hallmark": record.id, "error": str(exc)},
            )
            return Finding(
                record.id,
                record.artifact.key,
                record.scope.route,
                "skipped",
                f"the check failed: {exc}",
            )

    def check(
        self,
        record: Hallmark,
        *,
        actor: str = "system",
        deep: bool = False,
        dry_run: bool = False,
    ) -> Finding:
        """Re-check one valid hallmark; mark it stale and react if it fails."""

        def finding(outcome: Outcome, detail: str = "", **extra: Any) -> Finding:
            return Finding(
                record.id,
                record.artifact.key,
                record.scope.route,
                outcome,
                detail,
                **extra,
            )

        if record.status is not HallmarkStatus.VALID:
            return finding("skipped", f"it is {record.status.value}")
        checks = check_dependencies(
            record, settings=self.settings, repository=self.repository, deep=deep
        )
        failing = [c for c in checks if not c.holds]
        if not failing:
            return finding("holds")
        outcome: Outcome = "stale"
        successor: str | None = None
        if all(c.kind == "policy" for c in failing):
            # A new policy re-decides before it stales anything.
            try:
                result = self.service.redecide(record, actor=actor, dry_run=dry_run)
            except HallmarkStateError as exc:  # moved meanwhile, by another process
                return finding("skipped", exc.message)
            if result.outcome in ("holds", "reissued"):
                return finding(result.outcome, result.detail, successor=result.successor)
            outcome, successor, reason = result.outcome, result.successor, result.detail
        else:
            reason = "; ".join(c.detail for c in failing if c.detail) or (
                "a dependency no longer holds"
            )
        if dry_run:
            return finding(outcome, reason, successor=successor)
        try:
            moved = self.store.move(
                record.id, HallmarkStatus.STALE, actor=actor, reason=reason
            )
        except HallmarkStateError as exc:  # moved meanwhile, by another process
            return finding("skipped", exc.message)
        logger.warning(
            "hallmark.stale",
            extra={"hallmark": record.id, "route": record.scope.route, "reason": reason},
        )
        return finding(
            outcome,
            reason,
            successor=successor,
            reactions=self.react(moved, actor="system", reason=reason),
        )

    # -- reacting ------------------------------------------------------------- #
    def react(self, record: Hallmark, *, actor: str, reason: str) -> tuple[RouteReaction, ...]:
        """Move every route that serves under ``record`` as ``on_stale`` says."""
        on_stale = self.on_stale(record)
        reactions: list[RouteReaction] = []
        for route in self.routes.naming(record.id):
            if record.id in (route.current, *route.traffic):
                if on_stale == "refuse":
                    reactions.append(self._refuse(route, record, reason, actor, on_stale))
                else:
                    reactions.append(self._fall_back(route, record, reason, actor))
            elif record.id in route.shadow:
                reactions.append(
                    RouteReaction(
                        route.name,
                        "shadow",
                        "it was a shadow: nothing was served under it, and it is no longer "
                        "scored",
                    )
                )
        return tuple(reactions)

    def on_stale(self, record: Hallmark) -> str:
        """The ``on_stale`` setting of the policy in force for ``record``'s scope."""
        try:
            return policy_for_scope(
                record.scope, self.settings, self.repository
            ).policy.release.on_stale
        except AssayError as exc:  # an unreadable policy: refusing is the safe answer
            logger.error("release.policy_unreadable", extra={"error": exc.message})
            return "refuse"

    def _refuse(
        self, route: Route, record: Hallmark, reason: str, actor: str, why: str
    ) -> RouteReaction:
        detail = (
            "the policy says refuse: requests get hallmark_stale until a new hallmark is "
            "promoted"
            if why == "refuse"
            else why
        )
        get_audit_log().record(
            "route.refuse",
            "route",
            route.name,
            outcome="denied",
            actor=actor,
            detail={
                "hallmark": record.id,
                "status": record.status.value,
                "reason": reason,
                "detail": detail,
            },
            hallmark_id=record.id,
        )
        return RouteReaction(route.name, "refusing", detail)

    def _fall_back(
        self, route: Route, record: Hallmark, reason: str, actor: str
    ) -> RouteReaction:
        why = f"hallmark {record.id} is {record.status.value}: {reason}"
        if record.id != route.current:
            # A share beside the route's current hallmark: a canary. What the
            # route served before it is the current hallmark, not the one
            # before that, so the share goes back to the current one while it
            # still serves -- the route does not roll back past it.
            kept = self._serving_current(route)
            if kept is not None:
                return self._withdraw(route, record, kept, why, actor)
        if route.kind == "model":
            return self._roll_back_model(route, record, why, actor)
        target = self._fallback_target(route, record)
        if target is None:
            return self._refuse(
                route,
                record,
                reason,
                actor,
                "no previous hallmark is valid: the route refuses",
            )
        self.routes.update(
            route.name,
            kind=route.kind,
            action="rollback",
            actor="system",
            reason=why,
            hallmark_id=target.id,
            traffic={target.id: 100.0},
            shadow=[h for h in route.shadow if h != record.id],
            current=target.id,
            previous=record.id,
        )
        return RouteReaction(
            route.name, "rolled_back", f"returned to {target.id}", hallmark_id=target.id
        )

    def _serving_current(self, route: Route) -> Hallmark | None:
        if route.current is None:
            return None
        return serving_production(
            route.current,
            route,
            hallmarks=self.store,
            repository=self.repository,
            settings=self.settings,
        )

    def _withdraw(
        self, route: Route, record: Hallmark, kept: Hallmark, why: str, actor: str
    ) -> RouteReaction:
        """Give ``record``'s share of traffic back to the current hallmark."""
        effect = f"withdrew {record.id}: its share returned to {kept.id}"
        if route.kind == "model":
            # Through the deployment manager, so the provider routes it too. A
            # canary job still running is refused at its next step, and aborts
            # to the same version.
            try:
                result = self.manager.rollback(
                    endpoint_name=route.name,
                    to_version=kept.artifact.version,
                    reason=why,
                    actor="system",
                )
            except AssayError as exc:
                return self._refuse(
                    route, record, why, actor, f"it cannot be withdrawn: {exc.message}"
                )
            if not result.succeeded:
                return self._refuse(
                    route, record, why, actor, f"the withdrawal failed: {result.message}"
                )
            return RouteReaction(route.name, "rolled_back", effect, hallmark_id=kept.id)
        traffic = {h: w for h, w in route.traffic.items() if h != record.id}
        traffic[kept.id] = traffic.get(kept.id, 0.0) + route.traffic.get(record.id, 0.0)
        self.routes.update(
            route.name,
            kind=route.kind,
            action="rollback",
            actor="system",
            reason=why,
            hallmark_id=kept.id,
            traffic=traffic,
            shadow=[h for h in route.shadow if h != record.id],
        )
        return RouteReaction(route.name, "rolled_back", effect, hallmark_id=kept.id)

    def _roll_back_model(
        self, route: Route, record: Hallmark, why: str, actor: str
    ) -> RouteReaction:
        try:
            result = self.manager.rollback(
                endpoint_name=route.name, reason=why, actor="system"
            )
        except AssayError as exc:
            return self._refuse(
                route, record, why, actor, f"it cannot fall back: {exc.message}"
            )
        if not result.succeeded:
            return self._refuse(
                route, record, why, actor, f"the fallback failed: {result.message}"
            )
        after = self.routes.find(route.name)
        return RouteReaction(
            route.name,
            "rolled_back",
            f"returned to v{result.rolled_back_to}",
            hallmark_id=after.current if after is not None else None,
        )

    def _fallback_target(self, route: Route, record: Hallmark) -> Hallmark | None:
        """The previous hallmark if it serves, else the newest one in the route's
        history that does."""
        return previous_valid(
            route,
            exclude={record.id},
            routes=self.routes,
            hallmarks=self.store,
            repository=self.repository,
            settings=self.settings,
        )


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def after_registration(record: Artifact, db: Database | None = None) -> list[Finding]:
    """Called by the artifact repository once a new version is committed."""
    from assay.core.db import get_database

    engine = (
        StalenessEngine() if db is None or db is get_database() else StalenessEngine.on(db)
    )
    findings = engine.after_registration(
        record.kind.value, record.name, actor=record.author or "system"
    )
    for item in findings:
        logger.warning("release.registration_changed_a_hallmark", extra=item.as_dict())
    return findings


def after_revocation(record: Hallmark, *, reason: str) -> tuple[RouteReaction, ...]:
    """A revoked hallmark's routes react as ``on_stale`` says."""
    return StalenessEngine(store=get_hallmark_store()).react(
        record, actor="system", reason=reason
    )


def claim_sweep(settings: Settings) -> bool:
    """True for exactly one caller per ``release.sweep_seconds``, across processes."""
    from assay.core.db import get_database

    interval = settings.release.sweep_seconds
    if interval <= 0:
        return False
    now = datetime.now(UTC)
    with get_database().transaction() as conn:
        row = conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?", (_SWEEP_KEY,)
        ).fetchone()
        if row is not None:
            last = datetime.fromisoformat(row["value"].replace("Z", "+00:00"))
            if now - last < timedelta(seconds=interval):
                return False
        conn.execute(
            "INSERT INTO schema_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (_SWEEP_KEY, utcnow_iso()),
        )
    return True


def run_sweep(settings: Settings | None = None) -> list[Finding]:
    """One sweep, logged only when it changed something."""
    findings = [
        f
        for f in StalenessEngine(settings=settings).sweep()
        if f.outcome not in ("holds", "skipped")
    ]
    if findings:
        logger.warning("release.sweep", extra={"changed": [f.as_dict() for f in findings]})
    return findings
