"""SQLite-backed operational state store.

The platform keeps its *operational* state (inference logs, deployments, drift
reports, alerts, retraining events, LLM traces, cost records, audit log) in a
small relational store.  SQLite is used because it needs no server, works
identically on a laptop and inside a container with a mounted volume, and is
part of the standard library.

Every table is reached through a repository class in the owning module -- no
module outside this file writes raw SQL against another module's table.  To move
to Postgres/RDS in a real deployment you replace :class:`Database` with a
psycopg-backed equivalent exposing the same three methods; the schema is plain
ANSI-ish SQL.  See ``docs/deployment.md``.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from assay.core.logging import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 9

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    # ---------------- model registry (local backend) ----------------------- #
    """
    CREATE TABLE IF NOT EXISTS model_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        version INTEGER NOT NULL,
        stage TEXT NOT NULL,
        status TEXT NOT NULL,
        run_id TEXT,
        artifact_uri TEXT NOT NULL,
        dataset_version TEXT,
        dataset_hash TEXT,
        git_commit TEXT,
        algorithm TEXT,
        params TEXT NOT NULL DEFAULT '{}',
        metrics TEXT NOT NULL DEFAULT '{}',
        tags TEXT NOT NULL DEFAULT '{}',
        description TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        created_by TEXT,
        UNIQUE (name, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_stage_transitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        version INTEGER NOT NULL,
        from_stage TEXT,
        to_stage TEXT NOT NULL,
        reason TEXT,
        actor TEXT,
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- deployments ------------------------------------------ #
    """
    CREATE TABLE IF NOT EXISTS deployments (
        id TEXT PRIMARY KEY,
        endpoint_name TEXT NOT NULL,
        provider TEXT NOT NULL,
        strategy TEXT NOT NULL,
        state TEXT NOT NULL,
        model_name TEXT NOT NULL,
        current_version INTEGER,
        previous_version INTEGER,
        candidate_version INTEGER,
        traffic TEXT NOT NULL DEFAULT '{}',
        shadow_version INTEGER,
        health TEXT NOT NULL DEFAULT 'unknown',
        message TEXT,
        metadata TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS deployment_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        deployment_id TEXT NOT NULL,
        event TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- inference ------------------------------------------- #
    """
    CREATE TABLE IF NOT EXISTS inference_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        request_id TEXT NOT NULL,
        model_name TEXT NOT NULL,
        model_version INTEGER,
        deployment_id TEXT,
        variant TEXT,
        shadow INTEGER NOT NULL DEFAULT 0,
        features TEXT NOT NULL,
        prediction INTEGER,
        probability REAL,
        latency_ms REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'ok',
        error_code TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        request_id TEXT NOT NULL,
        actual_label INTEGER NOT NULL,
        source TEXT,
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- drift ------------------------------------------------ #
    """
    CREATE TABLE IF NOT EXISTS drift_reports (
        id TEXT PRIMARY KEY,
        model_name TEXT NOT NULL,
        model_version INTEGER,
        engine TEXT NOT NULL,
        drift_detected INTEGER NOT NULL,
        dataset_drift_score REAL NOT NULL,
        prediction_drift_score REAL,
        concept_drift_score REAL,
        concept_drift_status TEXT NOT NULL DEFAULT 'unavailable',
        drifted_features TEXT NOT NULL DEFAULT '[]',
        n_reference INTEGER NOT NULL,
        n_current INTEGER NOT NULL,
        report TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- alerts ----------------------------------------------- #
    """
    CREATE TABLE IF NOT EXISTS alerts (
        id TEXT PRIMARY KEY,
        severity TEXT NOT NULL,
        category TEXT NOT NULL,
        title TEXT NOT NULL,
        message TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        context TEXT NOT NULL DEFAULT '{}',
        acknowledged INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- retraining ------------------------------------------- #
    """
    CREATE TABLE IF NOT EXISTS retraining_events (
        id TEXT PRIMARY KEY,
        trigger TEXT NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL,
        model_name TEXT NOT NULL,
        baseline_version INTEGER,
        candidate_version INTEGER,
        decision TEXT,
        detail TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    # ---------------- LLMOps ----------------------------------------------- #
    """
    CREATE TABLE IF NOT EXISTS llm_traces (
        id TEXT PRIMARY KEY,
        request_id TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_name TEXT,
        prompt_version TEXT,
        temperature REAL,
        max_tokens INTEGER,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        total_tokens INTEGER NOT NULL DEFAULT 0,
        latency_ms REAL NOT NULL DEFAULT 0,
        estimated_cost_usd REAL NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'ok',
        error_code TEXT,
        safety_verdict TEXT,
        rendered_prompt TEXT,
        output_text TEXT,
        metadata TEXT NOT NULL DEFAULT '{}',
        git_commit TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS llm_evaluations (
        id TEXT PRIMARY KEY,
        suite TEXT NOT NULL,
        dataset TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_name TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        n_cases INTEGER NOT NULL,
        aggregate TEXT NOT NULL DEFAULT '{}',
        per_case TEXT NOT NULL DEFAULT '[]',
        total_tokens INTEGER NOT NULL DEFAULT 0,
        total_cost_usd REAL NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS llm_registry (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        version INTEGER NOT NULL,
        stage TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_name TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        params TEXT NOT NULL DEFAULT '{}',
        evaluation_id TEXT,
        metrics TEXT NOT NULL DEFAULT '{}',
        git_commit TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (name, version)
    )
    """,
    # ---------------- audit ------------------------------------------------ #
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        actor TEXT,
        action TEXT NOT NULL,
        resource_type TEXT NOT NULL,
        resource_id TEXT,
        outcome TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT '{}',
        request_id TEXT,
        source_ip TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS training_runs (
        id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        dataset_version TEXT,
        algorithm TEXT,
        tune INTEGER NOT NULL DEFAULT 0,
        promote INTEGER NOT NULL DEFAULT 0,
        target_stage TEXT,
        model_name TEXT,
        model_version INTEGER,
        exit_code INTEGER,
        error TEXT,
        report TEXT NOT NULL DEFAULT '{}',
        requested_by TEXT,
        created_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS automl_runs (
        id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        dataset_version TEXT NOT NULL,
        target_column TEXT NOT NULL,
        problem_type TEXT NOT NULL,
        algorithms TEXT NOT NULL DEFAULT '[]',
        primary_metric TEXT NOT NULL,
        tune INTEGER NOT NULL DEFAULT 0,
        target_stage TEXT,
        max_models INTEGER NOT NULL DEFAULT 3,
        profile TEXT NOT NULL DEFAULT '{}',
        candidates TEXT NOT NULL DEFAULT '[]',
        best_algorithm TEXT,
        best_model_version INTEGER,
        promotion TEXT,
        ranking_rule TEXT,
        error TEXT,
        duration_seconds REAL,
        created_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    # ---------------- gate decisions --------------------------------------- #
    # Immutable: one row per automated verdict and per human sign-off.
    """
    CREATE TABLE IF NOT EXISTS gate_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        model_version INTEGER NOT NULL,
        source TEXT NOT NULL,
        decision TEXT NOT NULL,
        target_stage TEXT,
        final_stage TEXT,
        reason TEXT NOT NULL DEFAULT '',
        checks TEXT NOT NULL DEFAULT '[]',
        comparison TEXT,
        thresholds TEXT NOT NULL DEFAULT '{}',
        actor TEXT,
        comment TEXT,
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- jobs -------------------------------------------------- #
    # The execution of long operations. The operation's own record (training
    # run, AutoML run, retraining event, deployment) is linked by resource_id.
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        model_name TEXT,
        resource_id TEXT,
        payload TEXT NOT NULL DEFAULT '{}',
        result TEXT,
        error TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        requested_by TEXT,
        idempotency_key TEXT,
        retry_of TEXT,
        worker TEXT,
        heartbeat_at TEXT,
        created_at TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS job_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id TEXT NOT NULL,
        level TEXT NOT NULL,
        message TEXT NOT NULL,
        context TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    # ---------------- indexes --------------------------------------------- #
    "CREATE INDEX IF NOT EXISTS ix_inference_created ON inference_log (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_inference_request ON inference_log (request_id)",
    "CREATE INDEX IF NOT EXISTS ix_inference_model ON inference_log (model_name, model_version)",
    "CREATE INDEX IF NOT EXISTS ix_feedback_request ON feedback (request_id)",
    "CREATE INDEX IF NOT EXISTS ix_mv_name_stage ON model_versions (name, stage)",
    "CREATE INDEX IF NOT EXISTS ix_drift_created ON drift_reports (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_created ON alerts (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_alerts_fingerprint ON alerts (fingerprint, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_llm_traces_created ON llm_traces (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_llm_traces_model ON llm_traces (model, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_audit_created ON audit_log (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_training_runs_created ON training_runs (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_automl_runs_created ON automl_runs (created_at)",
    "CREATE INDEX IF NOT EXISTS ix_deploy_endpoint ON deployments (endpoint_name, updated_at)",
    "CREATE INDEX IF NOT EXISTS ix_gate_model ON gate_decisions (model_name, model_version, id)",
    "CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs (status, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_jobs_resource ON jobs (resource_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ix_jobs_idempotency ON jobs (idempotency_key) "
    "WHERE idempotency_key IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS ix_job_logs ON job_logs (job_id, id)",
    # Phase 5: a judge may gate only under a calibration that holds (I3).
    """
    CREATE TABLE IF NOT EXISTS judge_calibrations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        judge TEXT NOT NULL,
        identity TEXT NOT NULL,
        locale TEXT NOT NULL,
        report TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_judge_cal ON judge_calibrations (judge, locale, id)",
)

# Statements added from Phase 1 on. They must run unchanged on Postgres
# (Phase 8): standard types, no AUTOINCREMENT, no SQLite-only syntax or
# functions. tests/unit/test_dialect.py holds every statement here to that rule.
PORTABLE_SCHEMA_STATEMENTS: tuple[str, ...] = (
    # ---------------- artifacts (v3) --------------------------------------- #
    # Immutable: rows are inserted and read, never updated or deleted, so a
    # (kind, name, version) can never come to mean other content. ``content``
    # holds the exact canonical JSON the digest covers -- TEXT rather than a
    # JSON column type, which may reorder keys or reformat numbers.
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        version INTEGER NOT NULL,
        digest TEXT NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        storage_uri TEXT,
        parents TEXT NOT NULL DEFAULT '[]',
        author TEXT,
        created_at TEXT NOT NULL,
        UNIQUE (kind, name, version)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_artifacts_digest ON artifacts (digest)",
    # ---------------- hallmarks (v5, docs/hallmarks.md) -------------------- #
    # One row per hallmark request, whatever the outcome. ``body`` holds the
    # exact canonical JSON a valid hallmark's signature covers (a draft until
    # then); the columns beside it index what the body says, and verification
    # checks that they still agree. Only ``status`` and the fields describing
    # a status move ever change after the body is signed.
    """
    CREATE TABLE IF NOT EXISTS hallmarks (
        id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        artifact_kind TEXT NOT NULL,
        artifact_name TEXT NOT NULL,
        artifact_version INTEGER NOT NULL,
        artifact_digest TEXT NOT NULL,
        route TEXT NOT NULL,
        stage TEXT NOT NULL,
        policy_digest TEXT NOT NULL,
        decision TEXT,
        body TEXT NOT NULL,
        signature TEXT,
        key_id TEXT,
        requested_by TEXT,
        approved_by TEXT,
        status_reason TEXT,
        superseded_by TEXT,
        created_at TEXT NOT NULL,
        decided_at TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_hallmarks_route ON hallmarks (route, status)",
    """
    CREATE INDEX IF NOT EXISTS ix_hallmarks_artifact
        ON hallmarks (artifact_kind, artifact_name, artifact_version)
    """,
    # What each valid hallmark was decided on, by name: a registration looks
    # up the hallmarks that depend on the name it just wrote.
    """
    CREATE TABLE IF NOT EXISTS hallmark_dependencies (
        hallmark_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        name TEXT NOT NULL,
        version INTEGER,
        digest TEXT,
        binding TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (hallmark_id, kind, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_hallmark_dependencies_name ON hallmark_dependencies (kind, name)",
    # ---------------- routes (v5, docs/hallmarks.md) ----------------------- #
    # The names callers use. A route points at hallmarks, never at artifacts:
    # ``traffic`` maps hallmark ids to weights summing to 100, ``shadow`` lists
    # the hallmarks scored on mirrored requests, and ``revision`` goes up on
    # every change.
    """
    CREATE TABLE IF NOT EXISTS routes (
        name TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        current_hallmark TEXT,
        previous_hallmark TEXT,
        traffic TEXT NOT NULL DEFAULT '{}',
        shadow TEXT NOT NULL DEFAULT '[]',
        revision INTEGER NOT NULL,
        updated_by TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    # Every revision of every route, exactly as it was written.
    """
    CREATE TABLE IF NOT EXISTS route_history (
        route TEXT NOT NULL,
        revision INTEGER NOT NULL,
        action TEXT NOT NULL,
        hallmark_id TEXT,
        current_hallmark TEXT,
        previous_hallmark TEXT,
        traffic TEXT NOT NULL,
        shadow TEXT NOT NULL,
        actor TEXT,
        reason TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (route, revision)
    )
    """,
    # ---------------- prompt evaluations (docs/evaluation.md) -------------- #
    # Both versions' answers to a golden set's eval items. ``id`` is the
    # digest of ``content``; the digests beside it are what it is found by.
    """
    CREATE TABLE IF NOT EXISTS prompt_evaluations (
        id TEXT PRIMARY KEY,
        candidate TEXT NOT NULL,
        incumbent TEXT NOT NULL,
        golden_set TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        model TEXT NOT NULL,
        content TEXT NOT NULL,
        requested_by TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_prompt_evaluations ON prompt_evaluations "
    "(candidate, incumbent, golden_set)",
    # ---------------- canary runs (v8, docs/gateway.md) -------------------- #
    # The release controller's runs: a prompt canary stepped through shares
    # of its route's traffic. ``revision`` is the route revision the run last
    # wrote, ``results`` each step as it was judged. One run per route may be
    # running: the partial unique index is the lock.
    """
    CREATE TABLE IF NOT EXISTS canary_runs (
        id TEXT PRIMARY KEY,
        route TEXT NOT NULL,
        hallmark_id TEXT NOT NULL,
        baseline_id TEXT NOT NULL,
        steps TEXT NOT NULL,
        step_seconds INTEGER NOT NULL,
        status TEXT NOT NULL,
        step_index INTEGER NOT NULL,
        step_started_at TEXT,
        revision INTEGER NOT NULL,
        results TEXT NOT NULL DEFAULT '[]',
        outcome TEXT,
        reason TEXT,
        requested_by TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        finished_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_canary_runs_route ON canary_runs (route, created_at)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_canary_runs_running ON canary_runs (route) "
    "WHERE status = 'running'",
    # ---------------- hub (v9) --------------------------------------------- #
    # One row per import of one item at one exact revision (docs/hub.md).
    # ``files`` lists every file kept with its size and sha256; ``digest``
    # covers that list, so two imports of the same bytes share a digest.
    """
    CREATE TABLE IF NOT EXISTS hub_imports (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        kind TEXT NOT NULL,
        ref TEXT NOT NULL,
        revision TEXT,
        title TEXT,
        url TEXT,
        licence TEXT,
        licence_class TEXT NOT NULL,
        licence_exception_id TEXT,
        status TEXT NOT NULL,
        include_patterns TEXT NOT NULL DEFAULT '[]',
        files TEXT NOT NULL DEFAULT '[]',
        refused TEXT NOT NULL DEFAULT '[]',
        skipped INTEGER NOT NULL DEFAULT 0,
        total_bytes INTEGER NOT NULL DEFAULT 0,
        digest TEXT,
        dataset_versions TEXT NOT NULL DEFAULT '[]',
        extra TEXT NOT NULL DEFAULT '{}',
        storage_path TEXT,
        job_id TEXT,
        error TEXT,
        requested_by TEXT,
        created_at TEXT NOT NULL,
        finished_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_hub_imports_item ON hub_imports (source, kind, ref, created_at)",
    # An approver's recorded permission to import one item whose licence class
    # the hub policy does not allow. Immutable: a new decision is a new row.
    """
    CREATE TABLE IF NOT EXISTS hub_licence_exceptions (
        id TEXT PRIMARY KEY,
        source TEXT NOT NULL,
        kind TEXT NOT NULL,
        ref TEXT NOT NULL,
        licence TEXT,
        licence_class TEXT NOT NULL,
        reason TEXT NOT NULL,
        approved_by TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_hub_licence_exceptions_item "
    "ON hub_licence_exceptions (source, kind, ref)",
)


# Columns added after a table first shipped. ``CREATE TABLE IF NOT EXISTS`` never
# alters an existing table, so an upgraded deployment would otherwise keep the
# old shape forever. Each entry is applied only when the column is absent, which
# makes the list safe to run on every start, against any prior version.
COLUMN_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    # v2: the input contract each model version was trained against.
    ("model_versions", "signature", "TEXT"),
    # v2: AutoML runs produce a named model, with an explicit positive class.
    ("automl_runs", "model_name", "TEXT"),
    ("automl_runs", "positive_label", "TEXT"),
    ("training_runs", "target_column", "TEXT"),
    ("training_runs", "positive_label", "TEXT"),
    # v4: the policy each gate decision was made under (name, version, digest).
    ("gate_decisions", "policy", "TEXT"),
    # v5: the audit hash chain (docs/hallmarks.md): each event's place in the
    # chain, the hash it follows, its own hash, and -- for release-control
    # events -- the state before and after and the hallmark involved.
    ("audit_log", "seq", "INTEGER"),
    ("audit_log", "prev_hash", "TEXT"),
    ("audit_log", "hash", "TEXT"),
    ("audit_log", "state_before", "TEXT"),
    ("audit_log", "state_after", "TEXT"),
    ("audit_log", "hallmark_id", "TEXT"),
    # v6: what usage per hallmark is read from (docs/gateway.md): the
    # hallmark, route and variant each LLM call served under, whether its
    # output held to the prompt's schema, and the time to its first token.
    ("llm_traces", "hallmark_id", "TEXT"),
    ("llm_traces", "route", "TEXT"),
    ("llm_traces", "variant", "TEXT"),
    ("llm_traces", "output_valid", "INTEGER"),
    ("llm_traces", "ttft_ms", "REAL"),
    # v7: what the policy's guardrails did to the call (docs/gateway.md):
    # ``masked:<pattern>,...`` or ``blocked:<pattern>``; NULL when nothing.
    ("llm_traces", "guardrail", "TEXT"),
)

# Statements that need the migrated columns, run after them. Dialect-neutral,
# like PORTABLE_SCHEMA_STATEMENTS.
POST_MIGRATION_STATEMENTS: tuple[str, ...] = (
    # One event per place in the chain: two writers can never fork it.
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_audit_log_seq ON audit_log (seq)",
    # Usage per hallmark reads one hallmark's calls over a window, and a
    # route's usage finds every hallmark that served on it in the window.
    "CREATE INDEX IF NOT EXISTS ix_llm_traces_hallmark ON llm_traces (hallmark_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_llm_traces_route ON llm_traces (route, created_at)",
)


class Database:
    """Thin, thread-safe SQLite wrapper with schema management."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._initialise()

    # -- connection --------------------------------------------------------- #
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path, timeout=30.0, isolation_level=None, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @property
    def connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._connect()
            self._local.conn = conn
        return conn

    def _initialise(self) -> None:
        # One transaction, holding SQLite's own write lock: a server's worker
        # processes open the file together, and the second must wait for the
        # first to finish upgrading it, then find nothing left to do.
        with self.transaction() as conn:
            for statement in (*SCHEMA_STATEMENTS, *PORTABLE_SCHEMA_STATEMENTS):
                conn.execute(statement)
            added = self._migrate_columns(conn)
            if ("llm_traces", "hallmark_id") in added:
                # Traces written before v6 carry these only in their metadata.
                from assay.llmops.token_tracking import backfill_trace_columns

                filled = backfill_trace_columns(conn)
                if filled:
                    logger.info("database.traces_backfilled", extra={"traces": filled})
            for statement in POST_MIGRATION_STATEMENTS:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
            # Audit events written before the chain existed join it once, in
            # the order they were written (imported here: the chain module
            # hashes with assay.core.digest, which must not import this one).
            from assay.core.audit_chain import chain_unchained

            chained = chain_unchained(conn)
            if chained:
                logger.info("database.audit_events_chained", extra={"events": chained})
        logger.debug(
            "database.ready", extra={"db_path": str(self.path), "schema": SCHEMA_VERSION}
        )

    @staticmethod
    def _migrate_columns(conn: sqlite3.Connection) -> set[tuple[str, str]]:
        """Add every column the table lacks; returns the ones it added."""
        added: set[tuple[str, str]] = set()
        for table, column, ddl in COLUMN_MIGRATIONS:
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
                logger.info("database.column_added", extra={"table": table, "column": column})
                added.add((table, column))
        return added

    # -- operations --------------------------------------------------------- #
    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._write_lock:
            return self.connection.execute(sql, tuple(params))

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> sqlite3.Cursor:
        with self._write_lock:
            return self.connection.executemany(sql, [tuple(r) for r in rows])

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return list(self.connection.execute(sql, tuple(params)).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        return self.connection.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Sequence[Any] = (), default: Any = None) -> Any:
        row = self.query_one(sql, params)
        if row is None:
            return default
        value = row[0]
        return default if value is None else value

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """One write transaction, holding the database's write lock.

        Re-entrant: inside a transaction this thread already holds, it joins
        that one, so a change and the audit event recording it commit or roll
        back together. Callbacks registered with :func:`on_commit` run once
        the outermost transaction commits, and are dropped if it rolls back.
        """
        with self._write_lock:
            conn = self.connection
            if conn.in_transaction:
                yield conn
                return
            conn.execute("BEGIN IMMEDIATE")
            _AFTER_COMMIT.callbacks = []
            try:
                yield conn
            except BaseException:
                _AFTER_COMMIT.callbacks = None
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
            callbacks, _AFTER_COMMIT.callbacks = _AFTER_COMMIT.callbacks or [], None
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:  # a callback must not undo a commit
                logger.error("database.after_commit_failed", extra={"error": str(exc)})

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None


# Work to do once this thread's outermost transaction commits.
_AFTER_COMMIT = threading.local()


def on_commit(callback: Callable[[], None]) -> None:
    """Run ``callback`` after this thread's open transaction commits.

    Outside a transaction it runs at once. Used for side effects that must not
    happen for a change that rolls back, such as logging an audit event.
    """
    callbacks = getattr(_AFTER_COMMIT, "callbacks", None)
    if callbacks is None:
        callback()
    else:
        callbacks.append(callback)


# --------------------------------------------------------------------------- #
# Module-level accessor
# --------------------------------------------------------------------------- #
_DB: Database | None = None
_DB_LOCK = threading.Lock()


def get_database(path: Path | str | None = None) -> Database:
    """Return the process-wide database, creating it on first use."""
    global _DB
    if path is not None:
        return Database(path)
    if _DB is None:
        with _DB_LOCK:
            if _DB is None:
                from assay.core.config import get_settings

                settings = get_settings()
                settings.paths.ensure()
                _DB = Database(settings.db_path)
    return _DB


def set_database(db: Database | None) -> None:
    """Override the process-wide database (used by tests)."""
    global _DB
    with _DB_LOCK:
        _DB = db


# --------------------------------------------------------------------------- #
# JSON helpers -- every JSON column goes through these
# --------------------------------------------------------------------------- #
def dumps(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def loads(raw: str | bytes | None, default: Any = None) -> Any:
    if raw is None or raw == "":
        return {} if default is None else default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("db.json_decode_failed", extra={"raw_prefix": str(raw)[:80]})
        return {} if default is None else default


def row_to_dict(row: sqlite3.Row | None, json_fields: Sequence[str] = ()) -> dict | None:
    """Convert a Row to a dict, decoding the named JSON columns."""
    if row is None:
        return None
    data = dict(row)
    for field in json_fields:
        if field in data:
            data[field] = loads(data[field], default={})
    return data
