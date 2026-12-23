# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the comparison of study areas with national recording."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from .script_loading import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKED = REPO_ROOT / "notes/figures/study-area-recording-transport.csv"
DOWN_IND = {"C": 1, "P": 1, "N": 0, "U": None}

script = load_script("compare_study_area_recording")


def _births(con: duckdb.DuckDBPyConnection, rows) -> None:
    """Add ``births`` equal records for each year, age, item, status and births."""
    con.execute(
        "CREATE TABLE us_births (year INTEGER, mage_c INTEGER, ca_down VARCHAR, "
        "ca_downs VARCHAR, ca_down_c VARCHAR, down_ind INTEGER)"
    )
    for year, age, revised, status, births in rows:
        con.execute(
            "INSERT INTO us_births SELECT ?, ?, ?, NULL, ?, ? FROM range(?)",
            [year, age, status if revised else None, status, DOWN_IND[status], births],
        )


@pytest.fixture
def national() -> pd.DataFrame:
    """One year: 1,000 known revised births, 2,000 known unrevised, others unknown."""
    with duckdb.connect() as con:
        _births(
            con,
            [
                (2008, 30, True, "C", 10),
                (2008, 30, True, "P", 20),
                (2008, 30, True, "N", 970),
                (2008, 30, True, "U", 500),
                (2008, 30, False, "C", 40),
                (2008, 30, False, "N", 1960),
                (2008, 30, False, "U", 100),
            ],
        )
        return script.national_by_year(con)


def test_each_rate_uses_births_with_known_status(national):
    window = (2008, 2008)
    assert script.national_window(national, window, revised_only=False) == (
        3000,
        70,
        pytest.approx(1e4 * 70 / 3000),
    )
    assert script.national_window(national, window, revised_only=True) == (
        1000,
        30,
        pytest.approx(300),
    )
    contrast = script.revision_contrast(national, window)
    assert contrast["revised_prev10k"] == pytest.approx(300)
    assert contrast["unrevised_prev10k"] == pytest.approx(200)
    assert contrast["revised_share"] == pytest.approx(1 / 3)


def test_rescaling_uses_the_known_status_rate_of_the_comparison_area(national):
    study = {
        "label": "study",
        "recorded": 15,
        "true_positives": 12,
        "true": 60,
        "births": 1000,
        "years": (2008, 2008),
        "revised_comparator": True,
    }
    result = script.transport(study, national)
    assert result["factor"] == pytest.approx(2)
    assert result["sensitivity_national"] == pytest.approx(0.4)


@pytest.fixture
def database(tmp_path) -> Path:
    """Births that let every printed comparison run."""
    path = tmp_path / "births.db"
    ages = (22, 27, 32, 37, 42)
    rows = [(year, 30, year >= 2004, "N", 1000) for year in range(1995, 2025)]
    rows += [(year, 30, False, "C", 10) for year in range(1995, 2016)]
    rows += [(year, 30, False, "N", 1000) for year in range(2004, 2016)]
    for year in range(2007, 2025):
        for age in ages:
            rows += [(year, age, True, "C", year - 1990), (year, age, True, "P", 40)]
    with duckdb.connect(str(path)) as con:
        _births(con, rows)
    return path


def test_a_run_writes_to_the_output_root_and_not_to_the_tracked_table(
    database, tmp_path, monkeypatch
):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(tmp_path / "root"))
    # The permutation test only prints, so a few draws are enough.
    few_draws = partial(script.confirmation_independence, n_perm=20)
    monkeypatch.setattr(script, "confirmation_independence", few_draws)
    before = TRACKED.stat().st_mtime_ns

    assert script.main(["--duckdb-path", str(database)]) == 0

    assert TRACKED.stat().st_mtime_ns == before
    (written,) = (tmp_path / "root").rglob("*.csv")
    assert written.parent.parent.name == "study_area_recording"
    # The table comes from the tracked WONDER extract, not from the database.
    pd.testing.assert_frame_equal(pd.read_csv(written), pd.read_csv(TRACKED))
