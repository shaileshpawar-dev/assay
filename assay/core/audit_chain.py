"""The audit log's hash chain (invariant I10).

Every event carries a sequence number, the hash of the event before it, and
its own hash: the digest of its stored fields, the previous hash included.
Editing, deleting or reordering an event therefore breaks the chain at that
event. Rewriting an event *and every hash after it* does not -- only a copy of
the chain's head kept somewhere else shows that -- so the writer also logs the
head after every append. Design: ``docs/hallmarks.md``.

The rules live here, in one place, and use no database handle of their own:
the database layer chains events written before the chain existed, the audit
writer appends, and verification walks what is stored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from sqlite3 import Connection
from typing import Any

from assay.core.digest import DIGEST_PREFIX, digest_json

# The hash the first event follows.
GENESIS = DIGEST_PREFIX + "0" * 64

# The stored fields an event's hash covers. The row id is not one: it belongs
# to the database, not to the event.
CHAINED_FIELDS = (
    "seq",
    "prev_hash",
    "actor",
    "action",
    "resource_type",
    "resource_id",
    "outcome",
    "detail",
    "request_id",
    "source_ip",
    "created_at",
    "state_before",
    "state_after",
    "hallmark_id",
)

# Columns an append writes: every chained field plus the event's own hash.
INSERT_COLUMNS = (*CHAINED_FIELDS, "hash")

SELECT_HEAD_SQL = (
    "SELECT seq, hash FROM audit_log WHERE seq IS NOT NULL ORDER BY seq DESC LIMIT 1"
)
SELECT_UNCHAINED_SQL = "SELECT * FROM audit_log WHERE seq IS NULL ORDER BY id"
CHAIN_ROW_SQL = "UPDATE audit_log SET seq = ?, prev_hash = ?, hash = ? WHERE id = ?"
COUNT_UNCHAINED_SQL = "SELECT COUNT(*) FROM audit_log WHERE seq IS NULL"
SELECT_CHAIN_SQL = "SELECT * FROM audit_log WHERE seq IS NOT NULL ORDER BY seq"
# Spelled out rather than built from INSERT_COLUMNS, so it reads as plain SQL;
# a unit test holds the two in step.
INSERT_EVENT_SQL = (
    "INSERT INTO audit_log (seq, prev_hash, actor, action, resource_type, resource_id, "
    "outcome, detail, request_id, source_ip, created_at, state_before, state_after, "
    "hallmark_id, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

# Every statement this module runs; tests/unit/test_dialect.py checks them.
AUDIT_CHAIN_SQL = (
    SELECT_HEAD_SQL,
    SELECT_UNCHAINED_SQL,
    CHAIN_ROW_SQL,
    COUNT_UNCHAINED_SQL,
    SELECT_CHAIN_SQL,
    INSERT_EVENT_SQL,
)


def event_hash(event: Mapping[str, Any]) -> str:
    """The hash of one event: its chained fields as stored, as canonical JSON."""
    return digest_json("audit", {field: event.get(field) for field in CHAINED_FIELDS})


def next_link(conn: Connection) -> tuple[int, str]:
    """The sequence number and previous hash for the next event.

    The caller must hold the write lock (a transaction), so two writers can
    never take the same number.
    """
    head = conn.execute(SELECT_HEAD_SQL).fetchone()
    if head is None:
        return 1, GENESIS
    return int(head["seq"]) + 1, str(head["hash"])


def chain_unchained(conn: Connection) -> int:
    """Chain the events that have no sequence number yet, oldest first.

    Events written before the chain existed get one when the database is
    upgraded; so does anything a pre-chain process wrote since. Returns how
    many were chained. Runs in its own transaction.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        rows = conn.execute(SELECT_UNCHAINED_SQL).fetchall()
        if rows:
            seq, prev = next_link(conn)
            for row in rows:
                event = dict(row)
                event["seq"], event["prev_hash"] = seq, prev
                event["hash"] = event_hash(event)
                conn.execute(CHAIN_ROW_SQL, (seq, prev, event["hash"], row["id"]))
                seq, prev = seq + 1, event["hash"]
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")
    return len(rows)


@dataclass(frozen=True)
class ChainReport:
    """What walking the chain found."""

    ok: bool
    events: int
    head_seq: int | None
    head_hash: str | None
    broken_seq: int | None = None
    broken_id: int | None = None
    reason: str | None = None
    unchained: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_events(events: Iterable[Mapping[str, Any]], unchained: int = 0) -> ChainReport:
    """Walk events in sequence order and report the first that does not fit.

    ``unchained`` counts events with no sequence number: written by a process
    that predates the chain, outside it, and therefore not verified.
    """
    expected, prev = 1, GENESIS
    count, head_hash = 0, None
    for event in events:
        seq = int(event["seq"])
        reason = None
        if seq != expected:
            reason = (
                f"the sequence jumps from {expected - 1} to {seq}: an event is missing"
                if seq > expected
                else f"sequence number {seq} appears out of order"
            )
        elif event.get("prev_hash") != prev:
            reason = (
                "it does not follow the event before it: an event was removed or reordered"
            )
        elif event_hash(event) != event.get("hash"):
            reason = "its stored fields no longer match its hash: it was edited"
        if reason is not None:
            return ChainReport(
                ok=False,
                events=count,
                head_seq=expected - 1 if count else None,
                head_hash=head_hash,
                broken_seq=seq,
                broken_id=event.get("id"),
                reason=reason,
                unchained=unchained,
            )
        count, prev, head_hash = count + 1, str(event["hash"]), str(event["hash"])
        expected += 1
    return ChainReport(
        ok=unchained == 0,
        events=count,
        head_seq=count or None,
        head_hash=head_hash,
        reason=(
            f"{unchained} event(s) have no place in the chain: written by a process "
            "older than the chain"
            if unchained
            else None
        ),
        unchained=unchained,
    )
