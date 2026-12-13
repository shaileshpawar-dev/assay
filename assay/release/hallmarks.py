"""Hallmarks: signed, digest-bound release decisions (Phase 2, docs/hallmarks.md).

A hallmark says that one exact artifact -- named by its digest -- may serve
one route at one stage, under a named policy and named evidence. Its body is
signed with Ed25519 (:mod:`assay.core.signing`); its status is not, because a
status changes and a body never does.

This module holds the record, the store and verification. Which checks a
request must pass is the decision service's business
(:mod:`assay.release.decisions`); what each dependency must still be is
:mod:`assay.release.dependencies`'.

Every request leaves one row: ``pending`` or ``refused`` drafts, and ``valid``
hallmarks with their signed body. A row moves only along :data:`MOVES`, and
every move writes its audit event in the same transaction.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from collections.abc import Iterable, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from sqlite3 import Connection, Row
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
)

from assay.core.audit import AuditLog, get_audit_log
from assay.core.db import Database, dumps, get_database, on_commit
from assay.core.digest import canonical_json, short
from assay.core.exceptions import HallmarkNotFoundError, HallmarkStateError
from assay.core.signing import Keyring, get_keyring, signing_message
from assay.core.utils import utcnow_iso
from assay.schemas.evaluation import PolicyReference

Stage = Literal["staging", "production"]
STAGES: tuple[Stage, ...] = ("staging", "production")


class HallmarkStatus(str, Enum):
    PENDING = "pending"
    VALID = "valid"
    REFUSED = "refused"
    STALE = "stale"
    REVOKED = "revoked"
    SUPERSEDED = "superseded"


# The only moves a hallmark makes. Everything else is final.
MOVES: dict[HallmarkStatus, frozenset[HallmarkStatus]] = {
    HallmarkStatus.PENDING: frozenset({HallmarkStatus.VALID, HallmarkStatus.REFUSED}),
    HallmarkStatus.VALID: frozenset(
        {HallmarkStatus.STALE, HallmarkStatus.REVOKED, HallmarkStatus.SUPERSEDED}
    ),
}

# The audit action each arrival records.
_ACTIONS = {
    HallmarkStatus.REFUSED: "hallmark.refuse",
    HallmarkStatus.STALE: "hallmark.stale",
    HallmarkStatus.REVOKED: "hallmark.revoke",
    HallmarkStatus.SUPERSEDED: "hallmark.supersede",
}


def new_hallmark_id() -> str:
    return f"hm_{uuid.uuid4().hex}"


# A number that changes whenever this process commits a change to a hallmark
# or a route. What serves is cached (:mod:`assay.release.guard`); a cache built
# at another number is rebuilt, so a revocation here takes effect at once.
_GENERATION_LOCK = threading.Lock()
_GENERATION = 0


def release_generation() -> int:
    return _GENERATION


def release_changed() -> None:
    global _GENERATION
    with _GENERATION_LOCK:
        _GENERATION += 1


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ArtifactRef(_Frozen):
    """One exact artifact version."""

    kind: str
    name: str
    version: int
    digest: str

    @property
    def key(self) -> str:
        return f"{self.kind}/{self.name}/{self.version}"


class Scope(_Frozen):
    route: str
    stage: Stage


class EvidenceRef(_Frozen):
    """An evidence record a decision relied on, bound by name to its newest version."""

    kind: str
    name: str
    version: int
    digest: str


class Upstream(_Frozen):
    """For a prompt: the configured endpoint its route calls, and the model it names."""

    endpoint: str
    model: str


def _plain(value: Any) -> Any:
    """A JSON-safe copy: numpy scalars to Python, non-finite floats to None."""
    if hasattr(value, "item") and not isinstance(value, str | bytes):
        with suppress(TypeError, ValueError):
            value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


class Check(_Frozen):
    """One check a decision ran, as it came out."""

    name: str
    passed: bool
    observed: Any = None
    threshold: Any = None
    detail: str = ""
    # A failed non-blocking check is reported but refuses nothing.
    blocking: bool = True
    # The refusal code a failure maps to, where it has its own.
    code: str | None = None

    @field_validator("observed", "threshold", mode="before")
    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        return _plain(value)


class HallmarkDraft(_Frozen):
    """What a request asks for and what its checks found: unsigned."""

    id: str
    artifact: ArtifactRef
    scope: Scope
    policy: PolicyReference
    evidence: tuple[EvidenceRef, ...] = ()
    upstream: Upstream | None = None
    checks: tuple[Check, ...] = ()
    requested_by: str
    reason: str | None = None

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if c.blocking and not c.passed]


class HallmarkBody(HallmarkDraft):
    """What a hallmark's signature covers."""

    v: Literal[1] = 1
    decision: Literal["granted", "forced"]
    approved_by: str | None = None
    issued_at: str
    expires_at: str | None = None
    key_id: str

    def canonical_text(self) -> str:
        return canonical_json(self.model_dump(mode="json")).decode("utf-8")


class Hallmark(BaseModel):
    """A stored hallmark: its body (or draft) and its status."""

    model_config = ConfigDict(extra="forbid")

    id: str
    status: HallmarkStatus
    artifact: ArtifactRef
    scope: Scope
    policy: PolicyReference
    evidence: list[EvidenceRef] = Field(default_factory=list)
    upstream: Upstream | None = None
    checks: list[Check] = Field(default_factory=list)
    decision: str | None = None
    reason: str | None = None
    requested_by: str | None = None
    approved_by: str | None = None
    issued_at: str | None = None
    expires_at: str | None = None
    key_id: str | None = None
    signature: str | None = None
    status_reason: str | None = None
    superseded_by: str | None = None
    created_at: str
    decided_at: str | None = None
    updated_at: str

    _row: dict[str, Any] = PrivateAttr(default_factory=dict)

    @property
    def forced(self) -> bool:
        return self.decision == "forced"

    @property
    def signed(self) -> bool:
        return self.signature is not None

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if c.blocking and not c.passed]

    def draft(self) -> HallmarkDraft:
        return HallmarkDraft(
            id=self.id,
            artifact=self.artifact,
            scope=self.scope,
            policy=self.policy,
            evidence=tuple(self.evidence),
            upstream=self.upstream,
            checks=tuple(self.checks),
            requested_by=self.requested_by or "unknown",
            reason=self.reason,
        )

    def view(self) -> dict[str, Any]:
        """The hallmark as the API and CLI show it: its fields, its ``forced``
        flag, and the exact text its signature covers (``signed_body``)."""
        data = self.model_dump(mode="json")
        data["forced"] = self.forced
        data["signed_body"] = self._row.get("body") if self.signed else None
        return data

    def summary(self) -> dict[str, Any]:
        """What an audit event says about it."""
        return {
            "artifact": self.artifact.key,
            "digest": short(self.artifact.digest),
            "route": self.scope.route,
            "stage": self.scope.stage,
            "policy": short(self.policy.digest),
            "status": self.status.value,
        }


# --------------------------------------------------------------------------- #
# SQL
# --------------------------------------------------------------------------- #
INSERT_HALLMARK_SQL = (
    "INSERT INTO hallmarks (id, status, artifact_kind, artifact_name, artifact_version, "
    "artifact_digest, route, stage, policy_digest, decision, body, signature, key_id, "
    "requested_by, approved_by, status_reason, superseded_by, created_at, decided_at, "
    "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
SIGN_PENDING_SQL = (
    "UPDATE hallmarks SET status = ?, policy_digest = ?, decision = ?, body = ?, "
    "signature = ?, key_id = ?, approved_by = ?, status_reason = ?, decided_at = ?, "
    "updated_at = ? WHERE id = ? AND status = ?"
)
MOVE_SQL = (
    "UPDATE hallmarks SET status = ?, status_reason = ?, superseded_by = ?, "
    "decided_at = COALESCE(decided_at, ?), updated_at = ? WHERE id = ? AND status = ?"
)
SELECT_HALLMARK_SQL = "SELECT * FROM hallmarks WHERE id = ?"
INSERT_DEPENDENCY_SQL = (
    "INSERT INTO hallmark_dependencies (hallmark_id, kind, name, version, digest, binding, "
    "detail) VALUES (?, ?, ?, ?, ?, ?, ?)"
)
SELECT_DEPENDENCIES_SQL = (
    "SELECT * FROM hallmark_dependencies WHERE hallmark_id = ? ORDER BY kind, name"
)
SELECT_DEPENDENTS_SQL = (
    "SELECT h.* FROM hallmarks h JOIN hallmark_dependencies d ON d.hallmark_id = h.id "
    "WHERE d.kind = ? AND d.name = ? AND h.status = ? ORDER BY h.created_at"
)

# Every statement this module runs with fixed text; tests/unit/test_dialect.py
# checks them. ``list_sql`` builds its WHERE clause from these columns only.
HALLMARK_SQL = (
    INSERT_HALLMARK_SQL,
    SIGN_PENDING_SQL,
    MOVE_SQL,
    SELECT_HALLMARK_SQL,
    INSERT_DEPENDENCY_SQL,
    SELECT_DEPENDENCIES_SQL,
    SELECT_DEPENDENTS_SQL,
)
# The indexed columns that restate the body; ``policy_digest`` last.
_ARTIFACT_COLUMNS = (
    "artifact_kind",
    "artifact_name",
    "artifact_version",
    "artifact_digest",
    "route",
    "stage",
    "policy_digest",
)
_FILTERS = {
    "route": "route = ?",
    "status": "status = ?",
    "kind": "artifact_kind = ?",
    "name": "artifact_name = ?",
    "version": "artifact_version = ?",
    "stage": "stage = ?",
}


def list_sql(limit: int = 100, **filters: Any) -> tuple[str, list[Any]]:
    """The listing query: its WHERE clause is built from :data:`_FILTERS` only,
    and every value is a parameter."""
    unknown = set(filters) - set(_FILTERS)
    if unknown:
        raise ValueError(f"unknown hallmark filter(s): {sorted(unknown)}")
    clauses, params = [], []
    for name, value in filters.items():
        if value is None:
            continue
        clauses.append(_FILTERS[name])
        params.append(value.value if isinstance(value, Enum) else value)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(int(limit))
    # Every clause is a fixed string from _FILTERS and every value a parameter.
    sql = f"SELECT * FROM hallmarks{where} ORDER BY created_at DESC, id DESC LIMIT ?"  # noqa: S608
    return sql, params


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Dependency:
    """Something a hallmark was decided on, and how it is bound.

    ``exact``: this version, which must still hash to its digest.
    ``current``: the name, whose current version must still be this one.
    """

    kind: str
    name: str
    version: int | None
    digest: str | None
    binding: Literal["exact", "current"]
    detail: dict[str, Any] = field(default_factory=dict)


def dependencies_of(body: HallmarkDraft) -> list[Dependency]:
    """The dependencies a hallmark records when it is issued."""
    deps = [
        Dependency(
            body.artifact.kind,
            body.artifact.name,
            body.artifact.version,
            body.artifact.digest,
            "exact",
        ),
        Dependency(
            "policy",
            body.policy.name or "default",
            body.policy.version,
            body.policy.digest,
            "current",
            {"source": body.policy.source},
        ),
    ]
    deps += [Dependency(e.kind, e.name, e.version, e.digest, "current") for e in body.evidence]
    if body.upstream is not None:
        deps.append(
            Dependency(
                "upstream",
                body.upstream.endpoint,
                None,
                None,
                "current",
                {"model": body.upstream.model},
            )
        )
    return deps


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
def _from_row(row: Row | dict[str, Any]) -> Hallmark:
    data = dict(row)
    payload = json.loads(data["body"])
    record = Hallmark(
        id=data["id"],
        status=HallmarkStatus(data["status"]),
        artifact=payload["artifact"],
        scope=payload["scope"],
        policy=payload["policy"],
        evidence=payload.get("evidence", []),
        upstream=payload.get("upstream"),
        checks=payload.get("checks", []),
        decision=data["decision"],
        reason=payload.get("reason"),
        requested_by=data["requested_by"],
        approved_by=data["approved_by"],
        issued_at=payload.get("issued_at"),
        expires_at=payload.get("expires_at"),
        key_id=data["key_id"],
        signature=data["signature"],
        status_reason=data["status_reason"],
        superseded_by=data["superseded_by"],
        created_at=data["created_at"],
        decided_at=data["decided_at"],
        updated_at=data["updated_at"],
    )
    record._row = data
    return record


class HallmarkStore:
    """Rows of the ``hallmarks`` table, moved only along :data:`MOVES`."""

    def __init__(
        self,
        db: Database | None = None,
        keyring: Keyring | None = None,
        audit_log: AuditLog | None = None,
    ) -> None:
        self._db = db
        self._keyring = keyring
        self._audit = audit_log

    @property
    def db(self) -> Database:
        return self._db or get_database()

    @property
    def keyring(self) -> Keyring:
        return self._keyring or get_keyring()

    @property
    def audit_log(self) -> AuditLog:
        return self._audit or get_audit_log()

    @contextmanager
    def _transaction(self, conn: Connection | None):
        if conn is not None:
            yield conn
        else:
            with self.db.transaction() as own:
                yield own

    # -- writes ------------------------------------------------------------- #
    def record_request(
        self,
        draft: HallmarkDraft,
        status: HallmarkStatus,
        status_reason: str,
        conn: Connection | None = None,
    ) -> Hallmark:
        """Store a request that was not signed: ``pending`` or ``refused``."""
        if status not in (HallmarkStatus.PENDING, HallmarkStatus.REFUSED):
            raise ValueError("only pending and refused requests are stored unsigned")
        now = utcnow_iso()
        text = canonical_json(draft.model_dump(mode="json")).decode("utf-8")
        with self._transaction(conn) as tx:
            tx.execute(
                INSERT_HALLMARK_SQL,
                (
                    draft.id,
                    status.value,
                    *self._artifact_columns(draft),
                    None,
                    text,
                    None,
                    None,
                    draft.requested_by,
                    None,
                    status_reason,
                    None,
                    now,
                    now if status is HallmarkStatus.REFUSED else None,
                    now,
                ),
            )
            record = self._get(tx, draft.id)
            self.audit_log.append(
                tx,
                "hallmark.request",
                "hallmark",
                draft.id,
                outcome="success" if status is HallmarkStatus.PENDING else "denied",
                actor=draft.requested_by,
                detail={
                    **record.summary(),
                    "reason": status_reason,
                    "failed_checks": [c.name for c in draft.failed_checks],
                },
                state_after={"status": status.value},
                hallmark_id=draft.id,
            )
        return record

    def issue(
        self,
        draft: HallmarkDraft,
        *,
        decision: Literal["granted", "forced"] = "granted",
        approved_by: str | None = None,
        expires_at: str | None = None,
        actor: str | None = None,
        comment: str | None = None,
        conn: Connection | None = None,
    ) -> Hallmark:
        """Sign a draft and store it as valid, with its dependencies.

        A pending row with the same id is signed in place (that is approval);
        otherwise a new row is written. Either way the signature, the row and
        its audit event commit together.
        """
        if decision == "forced" and not (draft.reason and draft.reason.strip()):
            raise ValueError("a forced hallmark needs a reason")
        key = self.keyring.signing_key()
        body = HallmarkBody(
            **draft.model_dump(),
            decision=decision,
            approved_by=approved_by,
            issued_at=utcnow_iso(),
            expires_at=expires_at,
            key_id=key.key_id,
        )
        text = body.canonical_text()
        signature = key.sign(signing_message(text))
        now = body.issued_at
        with self._transaction(conn) as tx:
            pending = tx.execute(SELECT_HALLMARK_SQL, (draft.id,)).fetchone()
            if pending is not None:
                if pending["status"] != HallmarkStatus.PENDING.value:
                    raise HallmarkStateError(
                        f"hallmark {draft.id} is {pending['status']}; only a pending "
                        "hallmark can be approved",
                        hallmark=draft.id,
                        status=pending["status"],
                    )
                # Approval may re-resolve the policy, never the artifact or scope.
                requested = tuple(pending[c] for c in _ARTIFACT_COLUMNS)
                if requested[:-1] != self._artifact_columns(draft)[:-1]:
                    raise HallmarkStateError(
                        f"hallmark {draft.id} was requested for another artifact or scope",
                        hallmark=draft.id,
                    )
                tx.execute(
                    SIGN_PENDING_SQL,
                    (
                        HallmarkStatus.VALID.value,
                        draft.policy.digest,
                        decision,
                        text,
                        signature,
                        key.key_id,
                        approved_by,
                        None,
                        now,
                        now,
                        draft.id,
                        HallmarkStatus.PENDING.value,
                    ),
                )
                action = "hallmark.approve"
            else:
                tx.execute(
                    INSERT_HALLMARK_SQL,
                    (
                        draft.id,
                        HallmarkStatus.VALID.value,
                        *self._artifact_columns(draft),
                        decision,
                        text,
                        signature,
                        key.key_id,
                        draft.requested_by,
                        approved_by,
                        None,
                        None,
                        now,
                        now,
                        now,
                    ),
                )
                action = "hallmark.force" if decision == "forced" else "hallmark.issue"
            for dep in dependencies_of(body):
                tx.execute(
                    INSERT_DEPENDENCY_SQL,
                    (
                        draft.id,
                        dep.kind,
                        dep.name,
                        dep.version,
                        dep.digest,
                        dep.binding,
                        dumps(dep.detail),
                    ),
                )
            record = self._get(tx, draft.id)
            self.audit_log.append(
                tx,
                action,
                "hallmark",
                draft.id,
                actor=actor or approved_by or draft.requested_by,
                detail={
                    **record.summary(),
                    "decision": decision,
                    "key_id": key.key_id,
                    **({"reason": draft.reason} if draft.reason else {}),
                    **({"comment": comment} if comment else {}),
                },
                state_before=(
                    {"status": HallmarkStatus.PENDING.value} if pending is not None else None
                ),
                state_after={"status": HallmarkStatus.VALID.value},
                hallmark_id=draft.id,
            )
            on_commit(release_changed)
        return record

    def move(
        self,
        hallmark_id: str,
        to: HallmarkStatus,
        *,
        actor: str,
        reason: str,
        superseded_by: str | None = None,
        conn: Connection | None = None,
    ) -> Hallmark:
        """Move a hallmark along :data:`MOVES`, with its audit event."""
        now = utcnow_iso()
        with self._transaction(conn) as tx:
            current = self._get(tx, hallmark_id)
            if to not in MOVES.get(current.status, frozenset()):
                raise HallmarkStateError(
                    f"hallmark {hallmark_id} is {current.status.value}; it cannot become "
                    f"{to.value}",
                    hallmark=hallmark_id,
                    status=current.status.value,
                    requested=to.value,
                )
            moved = tx.execute(
                MOVE_SQL,
                (
                    to.value,
                    reason,
                    superseded_by,
                    now,
                    now,
                    hallmark_id,
                    current.status.value,
                ),
            ).rowcount
            if moved != 1:  # pragma: no cover - the write lock makes this unreachable
                raise HallmarkStateError(
                    f"hallmark {hallmark_id} changed while it was being moved",
                    hallmark=hallmark_id,
                )
            record = self._get(tx, hallmark_id)
            self.audit_log.append(
                tx,
                _ACTIONS[to],
                "hallmark",
                hallmark_id,
                outcome="denied" if to is HallmarkStatus.REFUSED else "success",
                actor=actor,
                detail={
                    **record.summary(),
                    "reason": reason,
                    **({"superseded_by": superseded_by} if superseded_by else {}),
                },
                state_before={"status": current.status.value},
                state_after={"status": to.value},
                hallmark_id=hallmark_id,
            )
            on_commit(release_changed)
        return record

    @staticmethod
    def _artifact_columns(draft: HallmarkDraft) -> tuple[Any, ...]:
        """Values for :data:`_ARTIFACT_COLUMNS`, in order."""
        return (
            draft.artifact.kind,
            draft.artifact.name,
            draft.artifact.version,
            draft.artifact.digest,
            draft.scope.route,
            draft.scope.stage,
            draft.policy.digest,
        )

    # -- reads -------------------------------------------------------------- #
    @staticmethod
    def _get(conn: Connection, hallmark_id: str) -> Hallmark:
        row = conn.execute(SELECT_HALLMARK_SQL, (hallmark_id,)).fetchone()
        if row is None:
            raise HallmarkNotFoundError(f"no hallmark {hallmark_id!r}", hallmark=hallmark_id)
        return _from_row(row)

    def find(self, hallmark_id: str) -> Hallmark | None:
        row = self.db.query_one(SELECT_HALLMARK_SQL, (hallmark_id,))
        return _from_row(row) if row is not None else None

    def get(self, hallmark_id: str) -> Hallmark:
        record = self.find(hallmark_id)
        if record is None:
            raise HallmarkNotFoundError(f"no hallmark {hallmark_id!r}", hallmark=hallmark_id)
        return record

    def recent(self, limit: int = 100, **filters: Any) -> list[Hallmark]:
        """Hallmarks, newest first; filter by route, status, kind, name, version, stage."""
        sql, params = list_sql(limit, **filters)
        return [_from_row(row) for row in self.db.query(sql, params)]

    def dependencies(self, hallmark_id: str) -> list[Dependency]:
        rows = self.db.query(SELECT_DEPENDENCIES_SQL, (hallmark_id,))
        return [
            Dependency(
                r["kind"],
                r["name"],
                r["version"],
                r["digest"],
                r["binding"],
                json.loads(r["detail"] or "{}"),
            )
            for r in rows
        ]

    def dependents(
        self, kind: str, name: str, status: HallmarkStatus = HallmarkStatus.VALID
    ) -> list[Hallmark]:
        """Hallmarks in ``status`` that were decided on ``kind``/``name``."""
        rows = self.db.query(SELECT_DEPENDENTS_SQL, (kind, name, status.value))
        return [_from_row(row) for row in rows]


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DependencyCheck:
    """One dependency, and whether it still holds."""

    kind: str
    name: str
    version: int | None
    expected: str | None
    current: str | None
    binding: str
    holds: bool
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class Verification:
    """What verifying one hallmark found."""

    hallmark_id: str
    status: str
    signature_valid: bool
    record_consistent: bool
    problems: tuple[str, ...]
    dependencies: tuple[DependencyCheck, ...]

    @property
    def dependencies_hold(self) -> bool:
        return all(d.holds for d in self.dependencies)

    @property
    def serves(self) -> bool:
        """Whether the hallmark may cover traffic: valid, intact and current."""
        return (
            self.status == HallmarkStatus.VALID.value
            and self.signature_valid
            and self.record_consistent
            and self.dependencies_hold
        )

    def failures(self) -> list[str]:
        out = list(self.problems)
        out += [
            f"{d.kind} {d.name}: {d.detail or 'changed'}"
            for d in self.dependencies
            if not d.holds
        ]
        if self.status != HallmarkStatus.VALID.value:
            out.insert(0, f"the hallmark is {self.status}")
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "hallmark_id": self.hallmark_id,
            "status": self.status,
            "signature_valid": self.signature_valid,
            "record_consistent": self.record_consistent,
            "dependencies_hold": self.dependencies_hold,
            "serves": self.serves,
            "problems": list(self.problems),
            "dependencies": [d.as_dict() for d in self.dependencies],
            "failures": self.failures(),
        }


def check_record(record: Hallmark, keyring: Keyring) -> tuple[bool, bool, list[str]]:
    """Signature and record consistency: (signature valid, consistent, problems).

    The signature is checked over the stored body text, exactly as stored.
    The columns beside it must say what that body says, so a row edited to
    point at another artifact, route or stage fails even though its body and
    signature are untouched.
    """
    row = record._row
    problems: list[str] = []
    if record.signature is None or record.key_id is None:
        return False, True, ["it was never signed"]
    signature_valid = keyring.verify(
        record.key_id, signing_message(row["body"]), record.signature
    )
    if not signature_valid:
        problems.append(
            "the signature does not match the stored body, or its key is not trusted"
        )
    try:
        body = HallmarkBody.model_validate(json.loads(row["body"]))
    except (ValidationError, ValueError):
        return signature_valid, False, [*problems, "the stored body is not a hallmark body"]
    consistent = True
    if canonical_json(body.model_dump(mode="json")).decode("utf-8") != row["body"]:
        consistent = False
        problems.append("the stored body is not in canonical form")
    expected = {
        "id": body.id,
        "artifact_kind": body.artifact.kind,
        "artifact_name": body.artifact.name,
        "artifact_version": body.artifact.version,
        "artifact_digest": body.artifact.digest,
        "route": body.scope.route,
        "stage": body.scope.stage,
        "policy_digest": body.policy.digest,
        "decision": body.decision,
        "key_id": body.key_id,
        "requested_by": body.requested_by,
        "approved_by": body.approved_by,
    }
    mismatched = [column for column, value in expected.items() if row.get(column) != value]
    if mismatched:
        consistent = False
        problems.append(
            "the record says something its signed body does not: " + ", ".join(mismatched)
        )
    return signature_valid, consistent, problems


def verify_hallmark(
    record: Hallmark,
    *,
    keyring: Keyring | None = None,
    dependency_checks: Sequence[DependencyCheck] | None = None,
) -> Verification:
    """Verify a hallmark's signature, record and dependencies.

    ``dependency_checks`` are the results of
    :func:`assay.release.dependencies.check_dependencies`; verification
    without them checks only what the record itself can show.
    """
    signature_valid, consistent, problems = check_record(record, keyring or get_keyring())
    return Verification(
        hallmark_id=record.id,
        status=record.status.value,
        signature_valid=signature_valid,
        record_consistent=consistent,
        problems=tuple(problems),
        dependencies=tuple(dependency_checks or ()),
    )


def unservable(record: Hallmark, keyring: Keyring, now: str | None = None) -> str | None:
    """Why a hallmark may not cover traffic now, or None when it may.

    What serving checks: the status, the signature, the record's agreement
    with its signed body, and the expiry. Whether what it was decided on still
    holds is the staleness engine's to check (docs/hallmarks.md, Staleness).
    """
    if record.status is not HallmarkStatus.VALID:
        return f"it is {record.status.value}"
    signature_valid, consistent, problems = check_record(record, keyring)
    if not (signature_valid and consistent):
        return problems[0] if problems else "its record does not verify"
    if record.expires_at is not None and record.expires_at <= (now or utcnow_iso()):
        return f"it expired at {record.expires_at}"
    return None


def statuses(values: Iterable[str | HallmarkStatus]) -> tuple[HallmarkStatus, ...]:
    return tuple(HallmarkStatus(v) for v in values)


_STORE: HallmarkStore | None = None


def get_hallmark_store() -> HallmarkStore:
    global _STORE
    if _STORE is None:
        _STORE = HallmarkStore()
    return _STORE
