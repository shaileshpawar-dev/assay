"""Audit log.

Every state-changing action -- stage transitions, deployments, rollbacks,
retraining decisions, configuration overrides, and from Phase 2 every
hallmark and route change -- writes one immutable audit event. Events are
written to the operational database *and* emitted as structured log lines, so
they land in a log store even if the database is lost.

The events form a hash chain (invariant I10, ``assay.core.audit_chain``): each
one's hash covers its stored fields and the hash of the event before it, so an
edited, deleted or reordered event fails :meth:`AuditLog.verify`. The log line
of every append carries the chain's new head, which a log store keeps out of
the database's reach -- the only way to notice a rewritten tail.

Two ways to write:

``record`` / ``audit``
    A standalone event. Auditing never breaks the caller: a failure to write
    is logged as an error and the action proceeds.
``append``
    Inside the caller's transaction, for release-control changes: the event
    and the change commit together, and if the event cannot be written the
    change does not happen.
"""

from __future__ import annotations

from sqlite3 import Connection
from typing import Any, Literal

from assay.core.audit_chain import (
    COUNT_UNCHAINED_SQL,
    INSERT_COLUMNS,
    INSERT_EVENT_SQL,
    SELECT_CHAIN_SQL,
    ChainReport,
    event_hash,
    next_link,
    verify_events,
)
from assay.core.config import get_settings
from assay.core.db import Database, dumps, get_database, loads, on_commit
from assay.core.logging import get_context, get_logger
from assay.core.utils import utcnow_iso

logger = get_logger("assay.audit")

Outcome = Literal["success", "failure", "denied"]


class AuditLog:
    """Append-only, hash-chained record of who changed what."""

    def __init__(self, db: Database | None = None) -> None:
        self._db = db

    @property
    def db(self) -> Database:
        if self._db is None:
            self._db = get_database()
        return self._db

    # -- writes ------------------------------------------------------------- #
    def append(
        self,
        conn: Connection,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        outcome: Outcome = "success",
        actor: str | None = None,
        detail: dict[str, Any] | None = None,
        source_ip: str | None = None,
        state_before: Any = None,
        state_after: Any = None,
        hallmark_id: str | None = None,
    ) -> dict[str, Any]:
        """Add one event to the chain, inside the caller's transaction.

        ``conn`` must be the connection of an open :meth:`Database.transaction`:
        the write lock is what keeps two writers from taking the same place in
        the chain. Raises if the event cannot be written, so the caller's
        change rolls back with it. The event is logged once the outermost
        transaction commits, and never if it rolls back.
        """
        if not conn.in_transaction:
            raise RuntimeError("AuditLog.append needs an open transaction")
        ctx = get_context()
        event: dict[str, Any] = {
            "actor": actor or ctx.get("actor") or "system",
            "action": action,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "outcome": outcome,
            "detail": dumps(detail or {}),
            "request_id": ctx.get("request_id"),
            "source_ip": source_ip,
            "created_at": utcnow_iso(),
            "state_before": None if state_before is None else dumps(state_before),
            "state_after": None if state_after is None else dumps(state_after),
            "hallmark_id": hallmark_id,
        }
        event["seq"], event["prev_hash"] = next_link(conn)
        event["hash"] = event_hash(event)
        conn.execute(INSERT_EVENT_SQL, tuple(event[column] for column in INSERT_COLUMNS))
        # Logged once committed: a line for an event that rolled back would put
        # a head in the log store that the chain never had.
        on_commit(lambda: self.emit(event))
        return event

    def record(
        self,
        action: str,
        resource_type: str,
        resource_id: str | None = None,
        outcome: Outcome = "success",
        actor: str | None = None,
        detail: dict[str, Any] | None = None,
        source_ip: str | None = None,
        *,
        state_before: Any = None,
        state_after: Any = None,
        hallmark_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Write one standalone event; never raises.

        Inside a transaction this thread already holds, the event joins it
        (:meth:`Database.transaction` is re-entrant), so it rolls back with the
        change it records.
        """
        settings = get_settings()
        if not settings.security.audit_log_enabled:
            return None
        event: dict[str, Any] | None = None
        try:
            with self.db.transaction() as conn:
                event = self.append(
                    conn,
                    action,
                    resource_type,
                    resource_id,
                    outcome,
                    actor,
                    detail,
                    source_ip,
                    state_before,
                    state_after,
                    hallmark_id,
                )
        except Exception as exc:  # audit must never break the caller
            logger.error(
                "audit.persist_failed",
                extra={"action": action, "error": str(exc)},
            )
            # Not in the chain, but still in the log store.
            self.emit(
                {
                    "action": action,
                    "resource_type": resource_type,
                    "resource_id": resource_id,
                    "outcome": outcome,
                    "actor": actor or get_context().get("actor") or "system",
                    "detail": dumps(detail or {}),
                }
            )
        return event

    @staticmethod
    def emit(event: dict[str, Any]) -> None:
        """The event as a structured log line, with the chain's head after it."""
        logger.info(
            "audit",
            extra={
                "audit_action": event.get("action"),
                "resource_type": event.get("resource_type"),
                "resource_id": event.get("resource_id"),
                "outcome": event.get("outcome"),
                "actor": event.get("actor"),
                "detail": loads(event.get("detail"), {}),
                "hallmark_id": event.get("hallmark_id"),
                "audit_seq": event.get("seq"),
                "audit_hash": event.get("hash"),
            },
        )

    # -- reads -------------------------------------------------------------- #
    def recent(self, limit: int = 100, action: str | None = None) -> list[dict]:
        sql = "SELECT * FROM audit_log"
        params: list[Any] = []
        if action:
            sql += " WHERE action = ?"
            params.append(action)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        rows = self.db.query(sql, params)
        out = []
        for row in rows:
            item = dict(row)
            item["detail"] = loads(item.get("detail"), {})
            for field in ("state_before", "state_after"):
                if item.get(field) is not None:
                    item[field] = loads(item[field], None)
            out.append(item)
        return out

    def verify(self) -> ChainReport:
        """Walk the whole chain and report the first event that does not fit."""
        rows = self.db.query(SELECT_CHAIN_SQL)
        unchained = int(self.db.scalar(COUNT_UNCHAINED_SQL, default=0))
        return verify_events((dict(row) for row in rows), unchained=unchained)


_AUDIT: AuditLog | None = None


def get_audit_log() -> AuditLog:
    global _AUDIT
    if _AUDIT is None:
        _AUDIT = AuditLog()
    return _AUDIT


def audit(
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    outcome: Outcome = "success",
    **detail: Any,
) -> None:
    """Convenience wrapper: ``audit("model.promote", "model", "loan/3", stage=...)``."""
    get_audit_log().record(
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        outcome=outcome,
        detail=detail or None,
    )
