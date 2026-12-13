"""A server's worker processes open an older database at the same moment."""

from __future__ import annotations

import sqlite3
import subprocess
import sys

from assay.core.db import COLUMN_MIGRATIONS, Database

OPEN = """
import sys, time
from assay.core.db import Database
print("ready", flush=True)
sys.stdin.readline()
Database(sys.argv[1]).close()
"""


def test_processes_that_start_together_upgrade_an_older_database_once(tmp_path):
    """Found on the Compose stack: two workers each saw a column missing, and
    the second to add it crashed and took the server down with it."""
    path = tmp_path / "old.db"
    Database(path).close()
    with sqlite3.connect(path) as conn:
        for name, table in conn.execute(
            "SELECT name, tbl_name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL"
        ).fetchall():
            if table in {t for t, _, _ in COLUMN_MIGRATIONS}:
                conn.execute(f"DROP INDEX {name}")
        for table, column, _ in COLUMN_MIGRATIONS:
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    conn.close()

    workers = [
        subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", OPEN, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    for worker in workers:
        assert worker.stdout.readline().strip() == "ready"
    for worker in workers:
        worker.stdin.write("\n")
        worker.stdin.flush()
    errors = [worker.communicate(timeout=60)[1] for worker in workers]

    assert [w.returncode for w in workers] == [0] * 4, errors
    with sqlite3.connect(path) as conn:
        for table, column, _ in COLUMN_MIGRATIONS:
            names = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            assert names.count(column) == 1
    conn.close()
