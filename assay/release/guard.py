"""The release guard: what may serve, decided at the serving boundary.

The data plane -- the deployment provider -- still picks the version for each
request. The guard decides whether a valid hallmark covers it, and which one
(docs/hallmarks.md, Enforcement at the serving boundary):

- **traffic**: a version picked from the route's traffic must be covered by a
  valid hallmark in that traffic, or by the route's current hallmark, which
  keeps serving while the next step of a rollout is written to the route and
  before the provider applies it. A route with no traffic -- nothing has been
  deployed under a hallmark -- serves only what a production hallmark covers,
  so a deployment made before routes existed refuses until it gets one;
- **shadow**: a shadow version must be covered by a hallmark in the route's
  shadow set;
- **pin** and **fallback**: a pinned version (B08), and the registry's
  Production version when nothing is deployed (B14), need a valid
  ``production`` hallmark for that version on the route.

"Valid" means the status, the signature, the record's agreement with its
signed body, the expiry, and the artifact record still bearing the digest the
hallmark names -- whose file the model cache then checks before loading it
(B15).

Answers are cached for at most ``release.cache_seconds``. Any hallmark or
route change this process commits clears them at once.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from assay.core.config import Settings, get_settings
from assay.core.exceptions import HallmarkStaleError, NoValidHallmarkError
from assay.core.signing import Keyring, get_keyring
from assay.core.utils import utcnow_iso
from assay.registry.artifacts import ArtifactRepository
from assay.release.hallmarks import (
    Hallmark,
    HallmarkStatus,
    HallmarkStore,
    get_hallmark_store,
    release_generation,
    unservable,
)
from assay.release.routes import Route, RouteStore, get_route_store

Role = Literal["traffic", "shadow", "pin", "fallback"]
# How many valid production hallmarks of one route a cache holds for pins.
_PRODUCTION_LIMIT = 50


def hallmark_problem(
    record: Hallmark,
    *,
    route: str,
    kind: str,
    name: str,
    version: int | None = None,
    stages: Sequence[str] | None = None,
    keyring: Keyring | None = None,
    repository: ArtifactRepository | None = None,
    now: str | None = None,
) -> str | None:
    """Why ``record`` may not carry ``kind/name[/version]`` on ``route``, or None."""
    if record.scope.route != route:
        return f"it covers route {record.scope.route!r}"
    if record.artifact.kind != kind or record.artifact.name != name:
        return f"it covers {record.artifact.key}"
    if version is not None and record.artifact.version != version:
        return f"it covers version {record.artifact.version}"
    if stages is not None and record.scope.stage not in stages:
        return f"it is a {record.scope.stage} hallmark"
    why = unservable(record, keyring or get_keyring(), now)
    if why is not None:
        return why
    artifact = (repository or ArtifactRepository()).find(kind, name, record.artifact.version)
    if artifact is None:
        return "the artifact record it names is missing"
    if artifact.digest != record.artifact.digest or not artifact.verify():
        return "the artifact record no longer bears the digest it was issued for"
    return None


@dataclass(frozen=True)
class Grant:
    """The hallmark that covers one version on one route."""

    hallmark_id: str
    version: int
    stage: str
    forced: bool = False


@dataclass
class Coverage:
    """What one route may serve, as of one moment."""

    route: Route | None
    traffic: dict[int, Grant]
    shadow: dict[int, Grant]
    production: dict[int, Grant]
    # Why a version's hallmark does not serve, for the refusal message.
    refused: dict[int, str] = field(default_factory=dict)
    # Versions the route served under a hallmark that has since gone stale.
    stale: dict[int, str] = field(default_factory=dict)
    built_at: float = 0.0
    generation: int = 0

    def grant(self, version: int, role: Role) -> Grant | None:
        if role == "shadow":
            return self.shadow.get(version)
        if role == "traffic" and self.route is not None and self.route.traffic:
            return self.traffic.get(version)
        return self.production.get(version)


class ReleaseGuard:
    """Authorises every version that answers a caller."""

    def __init__(
        self,
        routes: RouteStore | None = None,
        hallmarks: HallmarkStore | None = None,
        keyring: Keyring | None = None,
        repository: ArtifactRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._routes = routes
        self._hallmarks = hallmarks
        self._keyring = keyring
        self._repository = repository
        self._settings = settings
        self._cache: dict[tuple[str, str, str], Coverage] = {}
        self._lock = threading.Lock()

    @property
    def routes(self) -> RouteStore:
        return self._routes or get_route_store()

    @property
    def hallmarks(self) -> HallmarkStore:
        return self._hallmarks or get_hallmark_store()

    @property
    def settings(self) -> Settings:
        return self._settings or get_settings()

    def authorize(
        self, route: str, *, kind: str, name: str, version: int, role: Role
    ) -> Grant:
        """The hallmark that lets ``version`` answer on ``route``, or ``no_valid_hallmark``."""
        coverage = self.coverage(route, kind, name)
        grant = coverage.grant(version, role)
        if grant is not None:
            return grant
        if role == "traffic" and version in coverage.stale:
            # The policy said refuse, or there was nothing valid to fall back to.
            raise HallmarkStaleError(
                f"{name} v{version} served route {route!r} under hallmark "
                f"{coverage.stale[version]}, which has gone stale; nothing serves it until a "
                "new hallmark is promoted",
                route=route,
                name=name,
                version=version,
                hallmark=coverage.stale[version],
            )
        raise NoValidHallmarkError(
            self._refusal(coverage, route, name, version, role),
            route=route,
            name=name,
            version=version,
            role=role,
        )

    def coverage(self, route: str, kind: str, name: str) -> Coverage:
        key = (route, kind, name)
        generation = release_generation()
        with self._lock:
            cached = self._cache.get(key)
        ttl = self.settings.release.cache_seconds
        if (
            cached is not None
            and cached.generation == generation
            and time.monotonic() - cached.built_at < ttl
        ):
            return cached
        built = self._build(route, kind, name, generation)
        with self._lock:
            self._cache[key] = built
        return built

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    # -- building ----------------------------------------------------------- #
    def _build(self, route_name: str, kind: str, name: str, generation: int) -> Coverage:
        now = utcnow_iso()
        keyring = self._keyring or self.hallmarks.keyring
        repository = self._repository or ArtifactRepository(self.hallmarks.db)
        refused: dict[int, str] = {}

        def grant_of(record: Hallmark, stages: Sequence[str] | None) -> Grant | None:
            why = hallmark_problem(
                record,
                route=route_name,
                kind=kind,
                name=name,
                stages=stages,
                keyring=keyring,
                repository=repository,
                now=now,
            )
            if why is not None:
                refused.setdefault(
                    record.artifact.version, f"its hallmark {record.id} does not serve: {why}"
                )
                return None
            return Grant(record.id, record.artifact.version, record.scope.stage, record.forced)

        route = self.routes.find(route_name)
        traffic: dict[int, Grant] = {}
        shadow: dict[int, Grant] = {}
        stale: dict[int, str] = {}
        if route is not None:
            for hallmark_id in (route.current, *route.traffic):
                record = self.hallmarks.find(hallmark_id) if hallmark_id else None
                grant = grant_of(record, ("production",)) if record is not None else None
                if grant is not None:
                    traffic.setdefault(grant.version, grant)
                elif record is not None and record.status is HallmarkStatus.STALE:
                    stale.setdefault(record.artifact.version, record.id)
            for hallmark_id in route.shadow:
                record = self.hallmarks.find(hallmark_id)
                grant = grant_of(record, None) if record is not None else None
                if grant is not None:
                    shadow.setdefault(grant.version, grant)
        production: dict[int, Grant] = {}
        for record in self.hallmarks.recent(
            limit=_PRODUCTION_LIMIT,
            route=route_name,
            status=HallmarkStatus.VALID,
            stage="production",
            kind=kind,
            name=name,
        ):
            grant = grant_of(record, ("production",))
            if grant is not None:
                production.setdefault(grant.version, grant)
        return Coverage(
            route=route,
            traffic=traffic,
            shadow=shadow,
            production=production,
            refused=refused,
            stale={v: h for v, h in stale.items() if v not in traffic},
            built_at=time.monotonic(),
            generation=generation,
        )

    @staticmethod
    def _refusal(coverage: Coverage, route: str, name: str, version: int, role: Role) -> str:
        current = coverage.route
        if role == "shadow":
            what = f"no valid hallmark in the shadow set of route {route!r} covers {name} v{version}"
        elif role == "traffic" and current is not None and current.traffic:
            what = (
                f"{name} v{version} is not covered by a valid hallmark in the traffic of route "
                f"{route!r} (revision {current.revision})"
            )
        else:
            what = f"{name} v{version} has no valid production hallmark for route {route!r}"
        why = coverage.refused.get(version)
        message = what + (f": {why}" if why else "")
        if role in ("traffic", "fallback") and (current is None or not current.traffic):
            message += (
                ". Request one (POST /api/v1/hallmarks), or adopt the versions that were "
                "serving before routes existed (`assay release adopt`)"
            )
        return message


_GUARD: ReleaseGuard | None = None


def get_release_guard() -> ReleaseGuard:
    global _GUARD
    if _GUARD is None:
        _GUARD = ReleaseGuard()
    return _GUARD


def set_release_guard(guard: ReleaseGuard | None) -> None:
    global _GUARD
    _GUARD = guard
