"""Tests for the control-condition panel that DSP010 reads from the births table."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.selection.anomaly_panel import (
    AnomalyPanel,
    AnomalyPanelConditions,
    prepare_anomaly_panel,
)
from dspopulations_us_birth_certificates.selection.core_reduction import (
    prepare_core_age_year_cells,
)

CONDITIONS = AnomalyPanelConditions(
    pd.DataFrame(
        {
            "condition": ["ca_one", "ca_two", "ca_rare", "ca_out"],
            "label": ["One", "Two", "Rare", "Out"],
            "role": ["control", "control", "excluded", "excluded"],
            "prenatal_reduction": ["none"] * 4,
            "true_trend_log_per_year": [0.01, -0.02, 0.0, 0.0],
            "reason": ["", "", "never flagged here", "not a control"],
        }
    ),
    source="synthetic",
)

# year, age, down_ind, ca_one, ca_two
ROWS: list[tuple[int, int | None, int | None, str | None, str | None]] = [
    # 2017: four births at the youngest code, two at 30 and one just below 50.
    (2017, 10, 0, "Y", "N"),
    (2017, 11, 0, "N", "N"),
    (2017, 12, 1, "N", "U"),
    (2017, 12, 0, None, "N"),
    (2017, 30, 0, "N", "y"),
    (2017, 30, 0, "N", "N"),
    (2017, 49, 0, "N", "N"),
    # 2018: one birth at 30, three at the oldest code, one just outside each clamp.
    (2018, 30, 0, "N", "Y"),
    (2018, 50, 1, "Y", "N"),
    (2018, 51, 0, "Y", "N"),
    (2018, 54, 0, "N", "N"),
    (2018, 13, 0, "N", "N"),
    (2018, 49, 0, "N", "Y"),
    # Outside the cohort: unknown age, unknown Down syndrome status, other years.
    (2017, None, 0, "Y", "Y"),
    (2018, 30, None, "Y", "Y"),
    (2016, 30, 0, "Y", "Y"),
    (2019, 30, 0, "Y", "Y"),
]


@pytest.fixture
def births(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    rows = pd.DataFrame(
        ROWS, columns=["year", "mage_c", "down_ind", "ca_one", "ca_two"]
    )
    path = tmp_path / "births.db"
    with duckdb.connect(str(path)) as con:
        con.register("_rows", rows)
        con.execute(
            "CREATE TABLE us_births AS SELECT year, year AS dob_yy, "
            "CAST(mage_c AS UTINYINT) AS mage_c, CAST(down_ind AS UTINYINT) AS down_ind, "
            "ca_one, ca_two, 'N' AS ca_rare, "
            "CASE WHEN mage_c = 30 THEN 'Y' END AS ca_out, "
            "NULL AS ca_down, NULL AS ca_downs, NULL AS ca_down_c FROM _rows"
        )
    with duckdb.connect(str(path), read_only=True) as con:
        yield con


def _prepare(con: duckdb.DuckDBPyConnection, **options: Any) -> AnomalyPanel:
    settings: dict[str, Any] = {
        "year_range": (2016, 2018),
        "panel_from_year": 2017,
        "conditions": CONDITIONS,
    }
    return prepare_anomaly_panel(con, **(settings | options))


def test_panel_counts_flags_and_births_in_the_cohort(
    births: duckdb.DuckDBPyConnection,
) -> None:
    panel = _prepare(births)

    assert panel.condition == ("ca_one", "ca_two")
    assert panel.years == (2017, 2018)
    # Indices count from the first modelled year, not the first panel year.
    assert panel.year_idx.tolist() == [1, 2]
    assert panel.births.tolist() == [7, 6]
    # Only Y counts, in either case. N, U and blank do not.
    assert panel.flags.tolist() == [[1, 1], [2, 2]]
    assert panel.true_trend_log_per_year.tolist() == [0.01, -0.02]
    assert panel.excluded == (
        ("ca_rare", "never flagged here"),
        ("ca_out", "not a control"),
    )


def test_panel_covers_the_same_births_as_the_certificate_cells(
    births: duckdb.DuckDBPyConnection,
) -> None:
    panel = _prepare(births)
    cells = prepare_core_age_year_cells(
        births, year_range=(2016, 2018), age_model="single_year"
    )

    cell_births = cells.groupby("year_idx")["N_cell"].sum()
    assert cell_births.loc[panel.year_idx].tolist() == panel.births.tolist()


def test_expected_share_moves_only_with_the_mix_of_ages(
    births: duckdb.DuckDBPyConnection,
) -> None:
    panel = _prepare(births)

    # Pooled over both years, by age cell 10-12, 13, 30, 49 and 50+.
    births_by_age = np.array([[4, 0, 2, 1, 0], [0, 1, 1, 1, 3]])
    flags_by_age = np.array([[1, 0, 0, 0, 2], [0, 0, 2, 1, 0]])
    pooled_rate = flags_by_age / births_by_age.sum(axis=0)
    age_share = births_by_age / births_by_age.sum(axis=1, keepdims=True)
    expected = age_share @ pooled_rate.T
    assert panel.expected_share == pytest.approx(expected, rel=1e-12)
    # The offset must not change the pooled number of flags.
    assert (panel.births @ panel.expected_share) == pytest.approx(
        panel.flags.sum(axis=0), rel=1e-12
    )


def test_reference_year_sets_the_zero_of_the_trend(
    births: duckdb.DuckDBPyConnection,
) -> None:
    assert _prepare(births).years_since_reference.tolist() == [0.0, 1.0]
    later = _prepare(births, reference_year=2018)
    assert later.years_since_reference.tolist() == [-1.0, 0.0]
    with pytest.raises(ValueError, match="reference_year=2016 is not a panel year"):
        _prepare(births, reference_year=2016)


def test_named_conditions_replace_the_default_controls(
    births: duckdb.DuckDBPyConnection,
) -> None:
    panel = _prepare(births, condition_names=["ca_out", "ca_one"])

    assert panel.condition == ("ca_out", "ca_one")
    assert panel.flags.tolist() == [[2, 1], [1, 2]]
    assert [name for name, _ in panel.excluded] == ["ca_rare"]


def test_panel_rejects_conditions_and_years_without_data(
    births: duckdb.DuckDBPyConnection,
) -> None:
    with pytest.raises(ValueError, match=r"conditions \['ca_rare'\] carry no flags"):
        _prepare(births, condition_names=["ca_one", "ca_rare"])
    with pytest.raises(ValueError, match=r"no births for years \[2020\]"):
        _prepare(births, year_range=(2016, 2020))
    with pytest.raises(ValueError, match="no births found"):
        _prepare(births, year_range=(2016, 2024), panel_from_year=2023)
