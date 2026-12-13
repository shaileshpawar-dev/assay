"""The audit log is a hash chain (invariant I10, docs/hallmarks.md).

Each event's hash covers its stored fields and the hash of the event before
it, so an edited, deleted or reordered event fails verification at that
event, and two writers can never take the same place in the chain.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from assay.core.audit import AuditLog
from assay.core.audit_chain import GENESIS, event_hash, verify_events
from assay.core.db import Database


@pytest.fixture
def log(db, clean_singletons):
    return AuditLog(db)


def _write(log: AuditLog, n: int) -> list[dict]:
    return [log.record("thing.change", "thing", f"t{i}", detail={"i": i}) for i in range(n)]


def test_events_form_a_chain(log, db):
    events = _write(log, 3)
    assert [e["seq"] for e in events] == [1, 2, 3]
    assert events[0]["prev_hash"] == GENESIS
    assert events[1]["prev_hash"] == events[0]["hash"]
    assert events[2]["prev_hash"] == events[1]["hash"]

    report = log.verify()
    assert report.ok and report.events == 3
    assert (report.head_seq, report.head_hash) == (3, events[2]["hash"])


def test_an_empty_log_verifies(log):
    report = log.verify()
    assert report.ok and report.events == 0 and report.head_seq is None


def test_an_edited_event_breaks_the_chain_at_that_event(log, db):
    _write(log, 4)
    db.execute("UPDATE audit_log SET detail = ? WHERE seq = 2", ('{"i": 99}',))

    report = log.verify()
    assert not report.ok
    assert report.broken_seq == 2 and report.events == 1
    assert "edited" in report.reason


FORGERIES = {
    "actor": "UPDATE audit_log SET actor = 'forged' WHERE seq = 1",
    "action": "UPDATE audit_log SET action = 'forged' WHERE seq = 1",
    "outcome": "UPDATE audit_log SET outcome = 'forged' WHERE seq = 1",
    "created_at": "UPDATE audit_log SET created_at = 'forged' WHERE seq = 1",
    "resource_id": "UPDATE audit_log SET resource_id = 'forged' WHERE seq = 1",
}


@pytest.mark.parametrize("column", sorted(FORGERIES))
def test_every_stored_field_is_covered(log, db, column):
    _write(log, 2)
    db.execute(FORGERIES[column])
    assert log.verify().broken_seq == 1


def test_the_insert_writes_every_chained_field_and_the_hash():
    import re

    from assay.core.audit_chain import INSERT_COLUMNS, INSERT_EVENT_SQL

    columns = re.search(r"\(([^)]*)\) VALUES", INSERT_EVENT_SQL).group(1)
    assert tuple(c.strip() for c in columns.split(",")) == INSERT_COLUMNS
    assert INSERT_EVENT_SQL.count("?") == len(INSERT_COLUMNS)


def test_a_deleted_event_breaks_the_chain(log, db):
    _write(log, 4)
    db.execute("DELETE FROM audit_log WHERE seq = 2")

    report = log.verify()
    assert not report.ok and report.broken_seq == 3
    assert "missing" in report.reason


def test_reordered_events_break_the_chain(log, db):
    _write(log, 4)
    # Swap two events' places: move 2 aside, 3 into 2, then 2 into 3.
    db.execute("UPDATE audit_log SET seq = 100 WHERE seq = 2")
    db.execute("UPDATE audit_log SET seq = 2 WHERE seq = 3")
    db.execute("UPDATE audit_log SET seq = 3 WHERE seq = 100")

    report = log.verify()
    assert not report.ok and report.broken_seq == 2


def test_an_edit_with_its_own_hash_recomputed_breaks_the_next_link(log, db):
    _write(log, 3)
    row = dict(db.query_one("SELECT * FROM audit_log WHERE seq = 2"))
    row["detail"] = '{"i": 99}'
    db.execute(
        "UPDATE audit_log SET detail = ?, hash = ? WHERE seq = 2",
        (row["detail"], event_hash(row)),
    )

    report = log.verify()
    assert report.broken_seq == 3
    assert "does not follow" in report.reason


def test_a_rewritten_tail_verifies_but_moves_the_head(log, db):
    """The chain alone cannot see a fully recomputed tail; the logged head can."""
    events = _write(log, 3)
    rows = [dict(r) for r in db.query("SELECT * FROM audit_log ORDER BY seq")]
    rows[1]["detail"] = '{"i": 99}'
    prev = rows[0]["hash"]
    for row in rows[1:]:
        row["prev_hash"] = prev
        row["hash"] = event_hash(row)
        db.execute(
            "UPDATE audit_log SET detail = ?, prev_hash = ?, hash = ? WHERE seq = ?",
            (row["detail"], row["prev_hash"], row["hash"], row["seq"]),
        )
        prev = row["hash"]

    report = log.verify()
    assert report.ok
    assert report.head_hash != events[-1]["hash"]


def test_the_head_is_logged_after_every_append(log, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="assay.audit")
    event = log.record("thing.change", "thing", "t1")
    [line] = [r for r in caplog.records if r.getMessage() == "audit"]
    assert (line.audit_seq, line.audit_hash) == (event["seq"], event["hash"])


def test_release_events_roll_back_with_the_change(log, db):
    """``append`` writes inside the caller's transaction: one commits with the other."""
    db.execute("CREATE TABLE IF NOT EXISTS things (id TEXT PRIMARY KEY)")
    with pytest.raises(RuntimeError, match="boom"), db.transaction() as conn:
        conn.execute("INSERT INTO things (id) VALUES ('a')")
        log.append(conn, "thing.create", "thing", "a")
        raise RuntimeError("boom")
    assert db.query("SELECT * FROM things") == []
    assert log.verify().events == 0

    with db.transaction() as conn:
        conn.execute("INSERT INTO things (id) VALUES ('a')")
        log.append(conn, "thing.create", "thing", "a", state_after={"id": "a"})
    [entry] = log.recent()
    assert entry["state_after"] == {"id": "a"} and log.verify().ok


def test_append_refuses_to_run_outside_a_transaction(log, db):
    with pytest.raises(RuntimeError, match="open transaction"):
        log.append(db.connection, "thing.create", "thing", "a")


def test_recording_never_breaks_the_caller(log, db):
    db.execute("DROP TABLE audit_log")
    assert log.record("thing.change", "thing", "t1") is None


def test_events_written_before_the_chain_join_it_on_upgrade(tmp_path, settings):
    """A pre-Phase 2 database: no chain columns, three events. Opening it
    upgrades the table and chains the events in the order they were written."""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, "
        "action TEXT NOT NULL, resource_type TEXT NOT NULL, resource_id TEXT, "
        "outcome TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '{}', request_id TEXT, "
        "source_ip TEXT, created_at TEXT NOT NULL)"
    )
    for i in range(3):
        conn.execute(
            "INSERT INTO audit_log (actor, action, resource_type, outcome, created_at) "
            "VALUES ('alice', ?, 'model', 'success', ?)",
            (f"old.{i}", f"2026-01-0{i + 1}T00:00:00+00:00"),
        )
    conn.commit()
    conn.close()

    database = Database(path)
    try:
        log = AuditLog(database)
        report = log.verify()
        assert report.ok and report.events == 3
        rows = database.query("SELECT action, seq FROM audit_log ORDER BY seq")
        assert [(r["action"], r["seq"]) for r in rows] == [
            ("old.0", 1),
            ("old.1", 2),
            ("old.2", 3),
        ]
        # New events continue the same chain.
        log.record("new.0", "model")
        assert log.verify().events == 4

        # Opening it again changes nothing.
        before = [dict(r) for r in database.query("SELECT * FROM audit_log ORDER BY id")]
        Database(path).close()
        after = [dict(r) for r in database.query("SELECT * FROM audit_log ORDER BY id")]
        assert before == after
    finally:
        database.close()


def test_an_event_outside_the_chain_is_reported(log, db):
    _write(log, 2)
    db.execute(
        "INSERT INTO audit_log (actor, action, resource_type, outcome, created_at) "
        "VALUES ('old-binary', 'x', 'model', 'success', '2026-01-01T00:00:00+00:00')"
    )
    report = log.verify()
    assert not report.ok and report.unchained == 1 and report.broken_seq is None


def test_concurrent_writers_never_fork_the_chain(log, db):
    errors: list[BaseException] = []

    def writer(n: int) -> None:
        try:
            for i in range(20):
                log.record("thing.change", "thing", f"w{n}-{i}")
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    report = log.verify()
    assert report.ok and report.events == 80


def test_verify_events_reports_the_first_bad_event():
    first = {"seq": 1, "prev_hash": GENESIS, "action": "a"}
    first["hash"] = event_hash(first)
    second = {"seq": 2, "prev_hash": first["hash"], "action": "b"}
    second["hash"] = event_hash(second)
    assert verify_events([first, second]).ok
    assert verify_events([first, {**second, "action": "c"}]).broken_seq == 2
    assert verify_events([second]).broken_seq == 2


def test_an_event_is_logged_only_once_committed(log, db, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="assay.audit")

    def lines() -> list:
        return [r for r in caplog.records if r.getMessage() == "audit"]

    with pytest.raises(RuntimeError), db.transaction() as conn:
        log.append(conn, "thing.create", "thing", "a")
        raise RuntimeError("boom")
    assert lines() == []

    with db.transaction() as conn:
        event = log.append(conn, "thing.create", "thing", "a")
        assert lines() == []  # not before the commit
    [line] = lines()
    assert line.audit_hash == event["hash"]
