"""Moving a prompt route between hallmarks (Phase 2, docs/hallmarks.md, Routes).

A model route moves through a deployment job, because a provider has to load
the version. A prompt route has nothing to load: rendering and calling happen
per request (:mod:`assay.release.invoke`), so promoting one is a single route
write, atomic by construction, audited like every route change.

- ``direct`` (also ``blue_green``, the same thing here): all traffic to the
  hallmark at once; the hallmark it replaces becomes ``previous``.
- ``canary``: a share of traffic to the hallmark, the rest staying on the one
  serving now. Promote again with a larger share, or ``direct`` to finish.
- ``shadow``: the hallmark receives a copy of every call; its answers are
  traced, never returned.

Live strategies need a valid ``production`` hallmark; ``shadow`` also takes a
``staging`` one (I6). Either way every dependency must still hold -- the
policy, golden sets, the upstream -- so a route never starts serving under a
hallmark the next sweep would find stale.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from assay.core.config import Settings, get_settings
from assay.core.exceptions import PromotionRefusedError, RouteNotFoundError
from assay.core.utils import utcnow_iso
from assay.registry.artifacts import ArtifactRepository
from assay.release.dependencies import check_dependencies, check_upstream
from assay.release.guard import hallmark_problem
from assay.release.hallmarks import Hallmark, HallmarkStore, get_hallmark_store
from assay.release.routes import Route, RouteStore, get_route_store

LIVE = ("direct", "blue_green", "canary")
STRATEGIES = (*LIVE, "shadow")
# How far back a rollback looks for a hallmark that still serves.
_HISTORY = 200


def serving_production(
    hallmark_id: str,
    route: Route,
    *,
    hallmarks: HallmarkStore,
    repository: ArtifactRepository,
    settings: Settings | None = None,
    now: str | None = None,
) -> Hallmark | None:
    """``hallmark_id``'s hallmark if it may take ``route``'s live traffic now: a
    valid production hallmark for the route, intact, and -- for a prompt --
    still naming the endpoint its route calls. Otherwise None."""
    candidate = hallmarks.find(hallmark_id)
    if candidate is None or candidate.scope.stage != "production":
        return None
    problem = hallmark_problem(
        candidate,
        route=route.name,
        kind=candidate.artifact.kind,
        name=candidate.artifact.name,
        stages=("production",),
        keyring=hallmarks.keyring,
        repository=repository,
        now=now or utcnow_iso(),
    )
    if problem is not None:
        return None
    if candidate.upstream is not None and not (
        check_upstream(candidate.upstream, settings or get_settings(), route.name).holds
    ):
        return None
    return candidate


def previous_valid(
    route: Route,
    *,
    exclude: Collection[str],
    routes: RouteStore,
    hallmarks: HallmarkStore,
    repository: ArtifactRepository,
    settings: Settings | None = None,
) -> Hallmark | None:
    """The route's previous hallmark if it still serves as production, else the
    newest one that was once the route's current and still does. A prompt
    hallmark must also still name the endpoint its route calls.

    A hallmark that only ever held a share -- a canary, or a blue/green's idle
    colour at 0% -- was never trusted with all of the route's traffic, so a
    rollback never hands it all of it."""
    settings = settings or get_settings()
    candidates: list[str | None] = [route.previous]
    candidates += [change.current for change in routes.history(route.name, limit=_HISTORY)]
    now = utcnow_iso()
    for hallmark_id in dict.fromkeys(h for h in candidates if h and h not in exclude):
        found = serving_production(
            hallmark_id,
            route,
            hallmarks=hallmarks,
            repository=repository,
            settings=settings,
            now=now,
        )
        if found is not None:
            return found
    return None


@dataclass(frozen=True)
class Rollback:
    route: Route
    rolled_back_from: str | None
    rolled_back_to: Hallmark


class PromptRoutes:
    """Promote and roll back prompt routes."""

    def __init__(
        self,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
        repository: ArtifactRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._routes = routes
        self._hallmarks = hallmarks
        self._repository = repository
        self._settings = settings

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    @property
    def repository(self) -> ArtifactRepository:
        return self._repository or ArtifactRepository(self.hallmarks.db)

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    # -- promote ------------------------------------------------------------ #
    def promote(
        self,
        route_name: str,
        record: Hallmark,
        *,
        strategy: str = "direct",
        weight: float | None = None,
        actor: str,
        reason: str = "",
    ) -> Route:
        """Move ``route_name`` to ``record`` as ``strategy`` says (module docstring)."""
        if strategy not in STRATEGIES:
            raise PromotionRefusedError(
                f"a prompt route is promoted with {', '.join(STRATEGIES)}, not {strategy!r}",
                route=route_name,
            )
        self.check(route_name, record, strategy)
        before = self.routes.find(route_name)
        expected = before.revision if before is not None else 0
        detail: dict[str, Any] = {"strategy": strategy}
        if strategy == "shadow":
            serving = self._serving(route_name, before, "a shadow copies live calls")
            if record.id in serving.traffic:
                raise PromotionRefusedError(
                    f"hallmark {record.id} already takes traffic on route {route_name!r}",
                    route=route_name,
                    hallmark=record.id,
                )
            changes: dict[str, Any] = {"shadow": [*serving.shadow, record.id]}
            action = "traffic"
        elif strategy == "canary" and (share := self._share(weight)) < 100.0:
            serving = self._serving(route_name, before, "a canary splits traffic with it")
            if serving.current is None or serving.current == record.id:
                raise PromotionRefusedError(
                    f"hallmark {record.id} already serves route {route_name!r}; a canary "
                    "needs another hallmark serving the rest of the traffic",
                    route=route_name,
                    hallmark=record.id,
                )
            changes = {
                "traffic": {serving.current: 100.0 - share, record.id: share},
                "shadow": [h for h in serving.shadow if h != record.id],
            }
            detail["weight"] = share
            action = "traffic"
        else:
            previous = None
            if before is not None:
                previous = (
                    before.current
                    if before.current not in (None, record.id)
                    else before.previous
                )
            changes = {
                "traffic": {record.id: 100.0},
                "current": record.id,
                "previous": previous,
                "shadow": [h for h in (before.shadow if before else ()) if h != record.id],
            }
            action = "promote"
        return self.routes.update(
            route_name,
            kind="prompt",
            action=action,  # type: ignore[arg-type]
            actor=actor,
            reason=reason or None,
            hallmark_id=record.id,
            expected_revision=expected,
            detail=detail,
            **changes,
        )

    def check(self, route_name: str, record: Hallmark, strategy: str) -> None:
        """Refuse unless the hallmark covers this route, may serve it with
        ``strategy``, and still holds. The release controller asks again
        before each larger share it gives a canary."""
        if record.artifact.kind != "prompt":
            raise PromotionRefusedError(
                f"hallmark {record.id} covers a {record.artifact.kind}; a prompt route takes "
                "prompt hallmarks",
                route=route_name,
                hallmark=record.id,
            )
        if record.scope.route != route_name:
            raise PromotionRefusedError(
                f"hallmark {record.id} covers route {record.scope.route!r}, not {route_name!r}",
                route=route_name,
                hallmark=record.id,
            )
        stages = ("production",) if strategy in LIVE else ("production", "staging")
        problem = hallmark_problem(
            record,
            route=route_name,
            kind="prompt",
            name=record.artifact.name,
            stages=stages,
            keyring=self.hallmarks.keyring,
            repository=self.repository,
        )
        if problem is not None:
            hint = (
                "; only a production hallmark takes live traffic -- promote it as a shadow, "
                "or request a production hallmark"
                if strategy in LIVE and record.scope.stage == "staging"
                else ""
            )
            raise PromotionRefusedError(
                f"hallmark {record.id} cannot serve route {route_name!r} with {strategy}: "
                f"{problem}{hint}",
                route=route_name,
                hallmark=record.id,
            )
        failed = [
            check
            for check in check_dependencies(
                record, settings=self.settings, repository=self.repository
            )
            if not check.holds
        ]
        if failed:
            raise PromotionRefusedError(
                f"hallmark {record.id} no longer holds: "
                + "; ".join(f"{c.kind} {c.name}: {c.detail}" for c in failed)
                + ". The sweep will decide it again; or request a new hallmark",
                route=route_name,
                hallmark=record.id,
                failed=[c.as_dict() for c in failed],
            )

    @staticmethod
    def _serving(route_name: str, before: Route | None, why: str) -> Route:
        if before is None or not before.traffic:
            raise PromotionRefusedError(
                f"nothing serves route {route_name!r} yet, and {why}: promote a hallmark "
                "directly first",
                route=route_name,
            )
        return before

    def _share(self, weight: float | None) -> float:
        """The canary's share: the one asked for, else the first canary step."""
        if weight is None:
            steps = self.settings.deployment.canary_steps
            weight = steps[0] if steps else 10.0
        share = float(weight)
        if not 0.0 < share <= 100.0:
            raise PromotionRefusedError(
                f"a canary's share is above 0 and at most 100, not {share:g}"
            )
        return share

    # -- rollback ----------------------------------------------------------- #
    def rollback(self, route_name: str, *, actor: str, reason: str) -> Rollback:
        """Return the route to its previous hallmark if that still serves, else to
        the newest one in its history that does; refuse if there is none."""
        route = self.routes.find(route_name)
        if route is None:
            raise RouteNotFoundError(f"no route {route_name!r}", route=route_name)
        exclude = {route.current} if route.current else set()
        target = previous_valid(
            route,
            exclude=exclude,
            routes=self.routes,
            hallmarks=self.hallmarks,
            repository=self.repository,
            settings=self.settings,
        )
        if target is None:
            raise PromotionRefusedError(
                f"no earlier hallmark of route {route_name!r} still serves, so there is "
                "nothing to roll back to; promote one",
                route=route_name,
            )
        after = self.routes.update(
            route_name,
            kind="prompt",
            action="rollback",
            actor=actor,
            reason=reason,
            hallmark_id=target.id,
            expected_revision=route.revision,
            traffic={target.id: 100.0},
            current=target.id,
            previous=route.current,
            shadow=[h for h in route.shadow if h != target.id],
        )
        return Rollback(after, route.current, target)
