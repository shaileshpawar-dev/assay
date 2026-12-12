"""Routes: the names callers use, pointing at hallmarks (docs/hallmarks.md).

A route never names an artifact. Its ``traffic`` maps hallmark ids to weights
that sum to 100, its ``shadow`` lists the hallmarks scored on mirrored
requests, and ``current`` and ``previous`` name the hallmark serving now and
the one before it (I9). Every change writes a new revision, a history row and
an audit event with the route before and after, in one transaction.

Routes change only through promote and rollback. For a model route, the
deployment manager writes each traffic step a strategy takes
(:class:`assay.deployment.governed.GovernedProvider`), and settles ``current``
when a deployment completes or rolls back.
"""

from __future__ import annotations

import builtins
import json
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from sqlite3 import Connection, Row
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from assay.core.audit import AuditLog, get_audit_log
from assay.core.db import Database, dumps, get_database, on_commit
from assay.core.exceptions import (
    HallmarkError,
    HallmarkNotFoundError,
    RouteConflictError,
    RouteNotFoundError,
)
from assay.core.utils import utcnow_iso
from assay.release.hallmarks import release_changed

RouteKind = Literal["model", "prompt"]
# ``traffic``: a strategy's step. ``promote``: a deployment completed and its
# hallmark now serves. ``rollback``: back to an earlier hallmark. ``teardown``:
# the route stopped serving. ``adopt``: written for a version that was serving
# before routes existed (``assay release adopt``). ``supersede``: a hallmark
# re-issued under a new policy takes the place of the one it supersedes.
RouteAction = Literal["traffic", "promote", "rollback", "teardown", "adopt", "supersede"]
_FIELDS = frozenset({"traffic", "shadow", "current", "previous"})


class Route(BaseModel):
    """One route at one revision."""

    model_config = ConfigDict(frozen=True)

    name: str
    kind: RouteKind
    current: str | None = None
    previous: str | None = None
    traffic: dict[str, float] = Field(default_factory=dict)
    shadow: tuple[str, ...] = ()
    revision: int
    updated_by: str | None = None
    created_at: str
    updated_at: str

    def primary(self) -> str | None:
        """The hallmark with the most traffic."""
        if not self.traffic:
            return None
        return max(self.traffic.items(), key=lambda item: item[1])[0]

    def hallmark_ids(self) -> list[str]:
        """Every hallmark the route names, the current one first."""
        named = (self.current, *self.traffic, *self.shadow, self.previous)
        return list(dict.fromkeys(h for h in named if h))

    def replacing(self, old: str, new: str) -> dict[str, Any]:
        """The changes that put ``new`` wherever the route names ``old``."""

        def swap(hallmark: str | None) -> str | None:
            return new if hallmark == old else hallmark

        traffic: dict[str, float] = {}
        for hallmark, weight in self.traffic.items():
            key = swap(hallmark) or hallmark
            traffic[key] = traffic.get(key, 0.0) + weight
        return {
            "current": swap(self.current),
            "previous": swap(self.previous),
            "traffic": traffic,
            "shadow": [swap(h) for h in self.shadow],
        }

    def state(self) -> dict[str, Any]:
        """What an audit event records of it."""
        return {
            "revision": self.revision,
            "current": self.current,
            "previous": self.previous,
            "traffic": dict(self.traffic),
            "shadow": list(self.shadow),
        }


class RouteChange(BaseModel):
    """One revision of a route, as it was written."""

    model_config = ConfigDict(frozen=True)

    route: str
    revision: int
    action: str
    hallmark_id: str | None = None
    current: str | None = None
    previous: str | None = None
    traffic: dict[str, float] = Field(default_factory=dict)
    shadow: tuple[str, ...] = ()
    actor: str | None = None
    reason: str | None = None
    created_at: str


# --------------------------------------------------------------------------- #
# SQL
# --------------------------------------------------------------------------- #
SELECT_ROUTE_SQL = "SELECT * FROM routes WHERE name = ?"
LIST_ROUTES_SQL = "SELECT * FROM routes ORDER BY name"
INSERT_ROUTE_SQL = (
    "INSERT INTO routes (name, kind, current_hallmark, previous_hallmark, traffic, shadow, "
    "revision, updated_by, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
UPDATE_ROUTE_SQL = (
    "UPDATE routes SET current_hallmark = ?, previous_hallmark = ?, traffic = ?, shadow = ?, "
    "revision = ?, updated_by = ?, updated_at = ? WHERE name = ? AND revision = ?"
)
INSERT_ROUTE_CHANGE_SQL = (
    "INSERT INTO route_history (route, revision, action, hallmark_id, current_hallmark, "
    "previous_hallmark, traffic, shadow, actor, reason, created_at) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
SELECT_ROUTE_HISTORY_SQL = (
    "SELECT * FROM route_history WHERE route = ? ORDER BY revision DESC LIMIT ?"
)
SELECT_NAMED_HALLMARK_SQL = "SELECT id, route, artifact_kind FROM hallmarks WHERE id = ?"

# Every statement this module runs; tests/unit/test_dialect.py checks them.
ROUTE_SQL = (
    SELECT_ROUTE_SQL,
    LIST_ROUTES_SQL,
    INSERT_ROUTE_SQL,
    UPDATE_ROUTE_SQL,
    INSERT_ROUTE_CHANGE_SQL,
    SELECT_ROUTE_HISTORY_SQL,
    SELECT_NAMED_HALLMARK_SQL,
)


def _weights(raw: Any) -> dict[str, float]:
    return {str(k): float(v) for k, v in (raw or {}).items()}


def _route(row: Row | dict[str, Any]) -> Route:
    data = dict(row)
    return Route(
        name=data["name"],
        kind=data["kind"],
        current=data["current_hallmark"],
        previous=data["previous_hallmark"],
        traffic=_weights(json.loads(data["traffic"] or "{}")),
        shadow=tuple(json.loads(data["shadow"] or "[]")),
        revision=data["revision"],
        updated_by=data["updated_by"],
        created_at=data["created_at"],
        updated_at=data["updated_at"],
    )


def _change(row: Row | dict[str, Any]) -> RouteChange:
    data = dict(row)
    return RouteChange(
        route=data["route"],
        revision=data["revision"],
        action=data["action"],
        hallmark_id=data["hallmark_id"],
        current=data["current_hallmark"],
        previous=data["previous_hallmark"],
        traffic=_weights(json.loads(data["traffic"] or "{}")),
        shadow=tuple(json.loads(data["shadow"] or "[]")),
        actor=data["actor"],
        reason=data["reason"],
        created_at=data["created_at"],
    )


def _checked_traffic(traffic: dict[str, float]) -> dict[str, float]:
    weights = _weights(traffic)
    if any(w < 0 for w in weights.values()):
        raise ValueError("traffic weights must be non-negative")
    if weights and abs(sum(weights.values()) - 100.0) > 0.01:
        raise ValueError(f"traffic weights must sum to 100, got {sum(weights.values())}")
    return weights


class RouteStore:
    """Rows of the ``routes`` table, and the history of every change."""

    def __init__(self, db: Database | None = None, audit_log: AuditLog | None = None) -> None:
        self._db = db
        self._audit = audit_log

    @property
    def db(self) -> Database:
        return self._db or get_database()

    @property
    def audit_log(self) -> AuditLog:
        return self._audit or get_audit_log()

    @contextmanager
    def _transaction(self, conn: Connection | None) -> Iterator[Connection]:
        if conn is not None:
            yield conn
        else:
            with self.db.transaction() as own:
                yield own

    # -- reads -------------------------------------------------------------- #
    def find(self, name: str) -> Route | None:
        row = self.db.query_one(SELECT_ROUTE_SQL, (name,))
        return _route(row) if row is not None else None

    def get(self, name: str) -> Route:
        route = self.find(name)
        if route is None:
            raise RouteNotFoundError(f"no route {name!r}", route=name)
        return route

    def all(self) -> builtins.list[Route]:
        return [_route(row) for row in self.db.query(LIST_ROUTES_SQL)]

    def naming(self, hallmark_id: str, conn: Connection | None = None) -> builtins.list[Route]:
        """The routes that name ``hallmark_id`` anywhere: current, previous,
        traffic or shadow."""
        rows = (
            conn.execute(LIST_ROUTES_SQL).fetchall()
            if conn is not None
            else self.db.query(LIST_ROUTES_SQL)
        )
        return [r for r in map(_route, rows) if hallmark_id in r.hallmark_ids()]

    def history(self, name: str, limit: int = 50) -> builtins.list[RouteChange]:
        """The route's revisions, newest first."""
        return [
            _change(row) for row in self.db.query(SELECT_ROUTE_HISTORY_SQL, (name, int(limit)))
        ]

    @staticmethod
    def _find(conn: Connection, name: str) -> Route | None:
        row = conn.execute(SELECT_ROUTE_SQL, (name,)).fetchone()
        return _route(row) if row is not None else None

    # -- writes ------------------------------------------------------------- #
    def update(
        self,
        name: str,
        *,
        kind: RouteKind,
        action: RouteAction,
        actor: str,
        reason: str | None = None,
        hallmark_id: str | None = None,
        expected_revision: int | None = None,
        detail: dict[str, Any] | None = None,
        conn: Connection | None = None,
        **changes: Any,
    ) -> Route:
        """Write a new revision: ``changes`` set ``traffic``, ``shadow``,
        ``current`` or ``previous``; anything not named keeps its value.

        Every hallmark named must exist and cover this route. Whether it is
        valid is the caller's to check -- and the serving guard's, on every
        request.
        """
        unknown = set(changes) - _FIELDS
        if unknown:
            raise ValueError(f"unknown route field(s): {sorted(unknown)}")
        if kind == "prompt" and conn is None:
            # Under the litellm adapter, the deployments this write sends
            # calls to exist before it does (docs/gateway.md, Order). A caller
            # inside a transaction of its own prepares them before opening it.
            from assay.gateway.deployments import prepare_route_write

            prepare_route_write(name, changes, action=action, actor=actor)
        with self._transaction(conn) as tx:
            before = self._find(tx, name)
            if before is not None and before.kind != kind:
                raise HallmarkError(
                    f"route {name!r} is a {before.kind} route, not a {kind} route",
                    route=name,
                )
            revision = before.revision if before is not None else 0
            if expected_revision is not None and expected_revision != revision:
                raise RouteConflictError(
                    f"route {name!r} is at revision {revision}, not {expected_revision}",
                    route=name,
                    revision=revision,
                )
            state = (
                before.state()
                if before is not None
                else {"current": None, "previous": None, "traffic": {}, "shadow": []}
            )
            state.update(changes)
            traffic = _checked_traffic(state["traffic"])
            shadow = list(dict.fromkeys(state["shadow"] or ()))
            for hallmark in {*traffic, *shadow, state["current"], state["previous"]} - {None}:
                self._check_named(tx, name, kind, hallmark)
            now = utcnow_iso()
            current, previous = state["current"], state["previous"]
            if before is None:
                tx.execute(
                    INSERT_ROUTE_SQL,
                    (
                        name,
                        kind,
                        current,
                        previous,
                        dumps(traffic),
                        dumps(shadow),
                        revision + 1,
                        actor,
                        now,
                        now,
                    ),
                )
            elif (
                tx.execute(
                    UPDATE_ROUTE_SQL,
                    (
                        current,
                        previous,
                        dumps(traffic),
                        dumps(shadow),
                        revision + 1,
                        actor,
                        now,
                        name,
                        revision,
                    ),
                ).rowcount
                != 1
            ):
                raise RouteConflictError(  # pragma: no cover - the write lock prevents it
                    f"route {name!r} changed while it was being written", route=name
                )
            tx.execute(
                INSERT_ROUTE_CHANGE_SQL,
                (
                    name,
                    revision + 1,
                    action,
                    hallmark_id,
                    current,
                    previous,
                    dumps(traffic),
                    dumps(shadow),
                    actor,
                    reason,
                    now,
                ),
            )
            after = self._find(tx, name)
            assert after is not None
            self.audit_log.append(
                tx,
                f"route.{action}",
                "route",
                name,
                actor=actor,
                detail={
                    "kind": kind,
                    **({"reason": reason} if reason else {}),
                    **(detail or {}),
                },
                state_before=before.state() if before is not None else None,
                state_after=after.state(),
                hallmark_id=hallmark_id,
            )
            on_commit(release_changed)
            if kind == "prompt":
                # Deployments the write took traffic from go once it commits.
                on_commit(partial(_gateway_after_write, name, actor))
        return after

    @staticmethod
    def _check_named(conn: Connection, route: str, kind: str, hallmark: str) -> None:
        row = conn.execute(SELECT_NAMED_HALLMARK_SQL, (hallmark,)).fetchone()
        if row is None:
            raise HallmarkNotFoundError(f"no hallmark {hallmark!r}", hallmark=hallmark)
        if row["route"] != route:
            raise HallmarkError(
                f"hallmark {hallmark} covers route {row['route']!r}, not {route!r}",
                hallmark=hallmark,
                route=route,
            )
        if row["artifact_kind"] != kind:
            raise HallmarkError(
                f"hallmark {hallmark} is for a {row['artifact_kind']}, and {route!r} is a "
                f"{kind} route",
                hallmark=hallmark,
                route=route,
            )

    def settle(
        self,
        name: str,
        *,
        kind: RouteKind,
        action: RouteAction,
        actor: str,
        current: str | None = None,
        reason: str | None = None,
    ) -> Route:
        """Make ``current`` the serving hallmark (by default the one with the
        most traffic); the one it replaces becomes ``previous``."""
        with self.db.transaction() as tx:
            before = self._find(tx, name)
            if before is None:
                raise RouteNotFoundError(f"no route {name!r}", route=name)
            serving = current or before.primary()
            previous = (
                before.current if before.current not in (None, serving) else before.previous
            )
            return self.update(
                name,
                kind=kind,
                action=action,
                actor=actor,
                reason=reason,
                hallmark_id=serving,
                conn=tx,
                current=serving,
                previous=previous,
            )

    def supersede(
        self, old: str, new: str, *, actor: str, reason: str, conn: Connection
    ) -> builtins.list[Route]:
        """Put ``new`` in ``old``'s place on every route that names it, inside
        the caller's transaction."""
        return [
            self.update(
                route.name,
                kind=route.kind,
                action="supersede",
                actor=actor,
                reason=reason,
                hallmark_id=new,
                detail={"superseded": old},
                conn=conn,
                **route.replacing(old, new),
            )
            for route in self.naming(old, conn)
        ]

    def teardown(self, name: str, *, actor: str, reason: str | None = None) -> Route | None:
        """Nothing serves on the route any more; its last hallmark becomes ``previous``."""
        with self.db.transaction() as tx:
            before = self._find(tx, name)
            if before is None:
                return None
            return self.update(
                name,
                kind=before.kind,
                action="teardown",
                actor=actor,
                reason=reason,
                conn=tx,
                traffic={},
                shadow=[],
                current=None,
                previous=before.current or before.previous,
            )


def _gateway_after_write(route: str, actor: str) -> None:
    from assay.gateway.deployments import after_route_write

    after_route_write(route, actor)


_STORE: RouteStore | None = None


def get_route_store() -> RouteStore:
    global _STORE
    if _STORE is None:
        _STORE = RouteStore()
    return _STORE
