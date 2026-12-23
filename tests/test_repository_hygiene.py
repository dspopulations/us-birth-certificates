"""Checks on what the repository tracks and ignores."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION_FILES = ("CLAUDE.md", "AGENTS.md", ".github/copilot-instructions.md")

# One example of each kind of file that can hold natality records. The names
# are those that the import, export and analysis scripts write.
RECORD_LEVEL_FILES = (
    "data/us_births.db",
    "data/us_births.db.wal",
    "data/us_births.duckdb",
    "data/us_births.duckdb.wal",
    "data/us_births_2014_2024.parquet",
    "data/us_births_2014_20261223.sav",
    "data/us_births_2014_20261223.zip",
    "data/us_births_2014.csv.gz",
    "data/us_births_2014.sas7bdat",
    "data/raw/natality/Nat2014us.zip",
    "data/staging/natality/us_births.db",
    "notes/data/example/unpublished/year_age_counts.csv",
)


def _git(*arguments: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", f"core.excludesFile={os.devnull}", *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture(scope="module", autouse=True)
def _needs_a_checkout() -> None:
    if _git("rev-parse", "--is-inside-work-tree").returncode:
        pytest.skip("not a Git checkout")


def test_git_ignores_record_level_files(tmp_path):
    # An empty repository, because Git cannot check paths below a data folder
    # that is a symbolic link, and a contributor's own rules must not count.
    assert _git("init", "--quiet", cwd=tmp_path).returncode == 0
    shutil.copy(ROOT / ".gitignore", tmp_path)
    ignored = _git("check-ignore", "--no-index", *RECORD_LEVEL_FILES, cwd=tmp_path)
    assert ignored.stdout.splitlines() == list(RECORD_LEVEL_FILES)


def test_no_tracked_file_is_ignored():
    """A tracked file that an ignore rule matches is easy to lose or to miss."""
    tracked = _git("ls-files", "--cached", "--ignored", "--exclude-standard")
    assert tracked.returncode == 0
    assert tracked.stdout.splitlines() == []


def test_assistant_instruction_files_are_identical():
    first, *others = (
        (ROOT / name).read_text(encoding="utf-8") for name in INSTRUCTION_FILES
    )
    assert all(text == first for text in others)
