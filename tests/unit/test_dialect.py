"""SQL added from Phase 1 on stays dialect-neutral (docs/artifacts.md).

Phase 8 moves the operational store to Postgres. Every statement written from
Phase 1 on must run there unchanged: standard types, positional ``?``
parameters that the database layer can translate, and nothing that only SQLite
understands. The older schema is exempt until Phase 8 ports it.
"""

from __future__ import annotations

import re

import pytest

from assay.core.audit_chain import AUDIT_CHAIN_SQL
from assay.core.db import PORTABLE_SCHEMA_STATEMENTS, POST_MIGRATION_STATEMENTS
from assay.gateway.budgets import BUDGET_SQL
from assay.llmops.token_tracking import BACKFILL_SELECT_SQL, BACKFILL_UPDATE_SQL
from assay.registry.artifacts import REPOSITORY_SQL
from assay.release.controller import CANARY_SQL
from assay.release.hallmarks import _FILTERS, HALLMARK_SQL, list_sql
from assay.release.routes import ROUTE_SQL
from assay.release.usage import USAGE_SQL

# What SQLite accepts and Postgres does not (or reads differently).
SQLITE_ONLY = {
    "AUTOINCREMENT": r"\bAUTOINCREMENT\b",
    "INSERT OR ...": r"\bINSERT\s+OR\b",
    "REPLACE INTO": r"\bREPLACE\s+INTO\b",
    "PRAGMA": r"\bPRAGMA\b",
    "SQLite date functions": r"\b(datetime|strftime|julianday|unixepoch)\s*\(",
    "GLOB": r"\bGLOB\b",
    "IFNULL (use COALESCE)": r"\bIFNULL\s*\(",
    "backtick identifiers": r"`",
    "rowid": r"\b_?(rowid|oid)_?\b",
    "named or numbered parameters": r"(?<![\w:]):[A-Za-z_]\w*|\?\d|\$\d|@[A-Za-z_]",
    "WITHOUT ROWID or STRICT tables": r"\bWITHOUT\s+ROWID\b|\)\s*STRICT\b",
}

STATEMENTS = [
    *PORTABLE_SCHEMA_STATEMENTS,
    *POST_MIGRATION_STATEMENTS,
    *REPOSITORY_SQL,
    *AUDIT_CHAIN_SQL,
    *HALLMARK_SQL,
    *ROUTE_SQL,
    *USAGE_SQL,
    *BUDGET_SQL,
    *CANARY_SQL,
    BACKFILL_SELECT_SQL,
    BACKFILL_UPDATE_SQL,
    # The hallmark listing with every filter, and with none.
    list_sql(**dict.fromkeys(_FILTERS, "x"))[0],
    list_sql()[0],
]


def violations(sql: str) -> list[str]:
    return [rule for rule, pattern in SQLITE_ONLY.items() if re.search(pattern, sql, re.I)]


@pytest.mark.parametrize("sql", STATEMENTS, ids=lambda sql: " ".join(sql.split())[:48])
def test_new_sql_is_dialect_neutral(sql):
    assert violations(sql) == []


def test_every_repository_statement_is_checked():
    import assay.registry.artifacts as artifacts

    constants = {
        name
        for name, value in vars(artifacts).items()
        if name.endswith("_SQL") and isinstance(value, str)
    }
    assert {getattr(artifacts, name) for name in constants} == set(REPOSITORY_SQL)


def test_every_hallmark_statement_is_checked():
    import assay.release.hallmarks as hallmarks

    constants = {
        value
        for name, value in vars(hallmarks).items()
        if name.endswith("_SQL") and isinstance(value, str)
    }
    assert constants == set(HALLMARK_SQL)


def test_every_route_statement_is_checked():
    import assay.release.routes as routes

    constants = {
        value
        for name, value in vars(routes).items()
        if name.endswith("_SQL") and isinstance(value, str)
    }
    assert constants == set(ROUTE_SQL)


def test_every_canary_statement_is_checked():
    import assay.release.controller as controller

    constants = {
        value
        for name, value in vars(controller).items()
        if name.endswith("_SQL") and isinstance(value, str)
    }
    assert constants == set(CANARY_SQL)


@pytest.mark.parametrize(
    ("sql", "rule"),
    [
        ("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT)", "AUTOINCREMENT"),
        ("INSERT OR IGNORE INTO t VALUES (?)", "INSERT OR ..."),
        ("REPLACE INTO t VALUES (?)", "REPLACE INTO"),
        ("PRAGMA table_info(t)", "PRAGMA"),
        ("SELECT * FROM t WHERE created_at > datetime('now')", "SQLite date functions"),
        ("SELECT IFNULL(a, 0) FROM t", "IFNULL (use COALESCE)"),
        ("SELECT `name` FROM t", "backtick identifiers"),
        ("SELECT rowid FROM t", "rowid"),
        ("SELECT * FROM t WHERE name = :name", "named or numbered parameters"),
        ("SELECT * FROM t WHERE name = ?1", "named or numbered parameters"),
    ],
)
def test_the_guard_catches_sqlite_only_syntax(sql, rule):
    # The guard is only worth having if it bites.
    assert rule in violations(sql)
