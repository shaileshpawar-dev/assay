"""The bypass matrix's table and its tests agree (docs/hallmarks.md, Bypass matrix).

A row cannot be marked closed without a test that exists, a bypass test cannot
exist without its row, and no row of a finished phase is left open.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "docs" / "hallmarks.md"
TESTS = Path(__file__).with_name("test_bypass_matrix.py")
# Every row of this phase and the ones before it must be closed.
FINISHED_PHASE = 2
ROW = re.compile(r"^B\d{2}$")


@dataclass(frozen=True)
class Row:
    id: str
    path: str
    closed_by: str
    phase: int
    test: str | None


def _rows() -> list[Row]:
    text = DESIGN.read_text(encoding="utf-8")
    section = text.split("\n## Bypass matrix\n", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5 or not ROW.match(cells[0]):
            continue
        test = cells[4].strip("`")
        rows.append(
            Row(cells[0], cells[1], cells[2], int(cells[3]), None if test == "open" else test)
        )
    return rows


def _tests() -> set[str]:
    tree = ast.parse(TESTS.read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and re.match(r"test_b\d{2}_", node.name)
    }


def test_the_table_lists_every_row_once_in_order():
    ids = [row.id for row in _rows()]
    assert ids == [f"B{n:02d}" for n in range(1, len(ids) + 1)]
    assert len(ids) >= 16


def test_every_closed_row_names_a_test_that_exists_and_is_named_for_it():
    tests = _tests()
    for row in _rows():
        if row.test is None:
            continue
        assert row.test in tests, f"{row.id} names {row.test}, which is not in {TESTS.name}"
        assert row.test.startswith(f"test_{row.id.lower()}_"), (row.id, row.test)


def test_every_bypass_test_is_a_row_of_the_table():
    named = {row.test for row in _rows() if row.test}
    assert _tests() - named == set(), "bypass tests the table does not name"


def test_no_row_of_a_finished_phase_is_left_open():
    open_rows = [row.id for row in _rows() if row.test is None and row.phase <= FINISHED_PHASE]
    assert open_rows == []


def test_an_open_row_names_the_later_phase_that_closes_it():
    for row in _rows():
        if row.test is None:
            assert row.phase > FINISHED_PHASE, row
