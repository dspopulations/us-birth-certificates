"""Notebooks must parse, and must not write to the shared births database."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.py"))

# A temporary table is private to its connection, so creating one is allowed.
WRITE_STATEMENT = re.compile(
    r"(?:^|;)\s*(?:UPDATE|INSERT|DELETE|MERGE|TRUNCATE|DROP|ALTER|ATTACH"
    r"|CREATE\s+(?:OR\s+REPLACE\s+)?(?!TEMP|OR\b))\b",
    re.IGNORECASE,
)


def database_writes(source: str) -> list[str]:
    """Return the calls in ``source`` that could change a database file."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        call = f"line {node.lineno}: {node.func.attr}"
        if node.func.attr == "connect":
            read_only = {k.arg: ast.unparse(k.value) for k in node.keywords}
            if read_only.get("read_only") != "True":
                found.append(f"{call} without read_only=True")
        elif node.func.attr in {"execute", "executemany", "sql", "query"}:
            text = [
                part.value
                for arg in node.args[:1]
                for part in ast.walk(arg)
                if isinstance(part, ast.Constant) and isinstance(part.value, str)
            ]
            if any(WRITE_STATEMENT.search(part) for part in text):
                found.append(f"{call} runs a statement that writes")
    return found


@pytest.mark.parametrize(
    ("source", "writes"),
    [
        ('duckdb.connect("us_births.db")', True),
        ('duckdb.connect("us_births.db", read_only=False)', True),
        ('duckdb.connect("us_births.db", read_only=True)', False),
        ('con.execute("""\n    UPDATE us_births SET a = 1""")', True),
        ('con.execute(f"CREATE TABLE {name} (id BIGINT)")', True),
        ('con.execute("SELECT 1; DROP TABLE t")', True),
        ('con.execute("CREATE OR REPLACE TABLE t AS SELECT 1")', True),
        ('con.execute("CREATE OR REPLACE TEMP TABLE t AS SELECT 1")', False),
        ('con.execute("SELECT updated FROM t")', False),
        ('# con.execute("DROP TABLE t")', False),
        ('X.drop(columns=["update"])', False),
    ],
)
def test_the_check_recognises_writes(source: str, writes: bool) -> None:
    assert bool(database_writes(source)) is writes


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_parses_and_does_not_write_to_the_database(notebook: Path) -> None:
    assert database_writes(notebook.read_text(encoding="utf-8")) == []
