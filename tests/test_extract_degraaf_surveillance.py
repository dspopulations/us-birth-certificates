"""Tests for the de Graaf workbook extraction, using small synthetic inputs."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .script_loading import load_script

EXTRACT = load_script("extract_degraaf_surveillance")
Cell = EXTRACT.Cell
GROUP_CODES = [code for code in EXTRACT.RACE_CODES.values() if code is not None]


def test_read_worksheet_keeps_formulas_and_counts_columns_from_one(tmp_path: Path):
    path = tmp_path / "book.xlsx"
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    cells = (
        '<c r="A2"><v>2000</v></c>'
        '<c r="B2" t="s"><v>1</v></c>'
        '<c r="G2"><f>U2</f><v>0.5</v></c>'
        '<c r="U2" t="e"><f>Q2/R2</f><v>#DIV/0!</v></c>'
        '<c r="AA2" t="inlineStr"><is><t>1998-2002</t></is></c>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            f"<sst {ns}><si><t>race</t></si><si><r><t>nh</t></r><r><t>w</t></r></si></sst>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet {ns}><sheetData><row r="2">{cells}</row></sheetData></worksheet>',
        )
    read = EXTRACT.read_worksheet(path)
    assert read == {
        (2, 1): Cell("2000", None),
        (2, 2): Cell("nhw", None),
        (2, 7): Cell("0.5", "U2"),
        (2, 21): Cell("#DIV/0!", "Q2/R2"),
        (2, 27): Cell("1998-2002", None),
    }
    assert read[(2, 7)].number() == 0.5
    assert read[(2, 21)].number() is None


def _panel_cells() -> dict[tuple[int, int], Cell]:
    """Year and race labels in the row order that the workbook uses."""
    years = range(EXTRACT.FIRST_YEAR, EXTRACT.LAST_YEAR + 1)
    labels = [(year, race) for year in years for race in EXTRACT.RACE_ORDER]
    cells = {}
    for row, (year, race) in enumerate(labels, start=2):
        cells[(row, 1)] = Cell(str(year), None)
        cells[(row, 2)] = Cell(race, None)
    return cells


def test_extract_panel_records_where_each_reporting_fraction_came_from():
    cells = _panel_cells()
    cells[(2, 7)] = Cell("0.41", "U2")
    cells[(3, 7)] = Cell("0.42", "0.005*F3+0.22")
    cells[(4, 7)] = Cell("0.43", None)
    panel = EXTRACT.extract_panel(cells).set_index("row")
    assert list(panel.loc[[2, 3, 4], "wb_reporting_source"]) == [
        "observed",
        "fitted",
        "pasted",
    ]
    assert panel["wb_reporting_source"].iloc[3:].isna().all()


def test_extract_panel_rejects_a_changed_layout():
    cells = _panel_cells()
    cells[(9, 2)] = Cell("nhw", None)
    with pytest.raises(ValueError, match="layout changed: row 9"):
        EXTRACT.extract_panel(cells)


def _surveillance(mid_year: int, rates: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "mid_year": mid_year,
            "window": f"{mid_year - 2}-{mid_year + 2}",
            "race": list(rates),
            "surveillance_prev_per10k": list(rates.values()),
        }
    )


# Each group has 10,000 births a year, so 50,000 in a window.
RATES = {"nhw": 10.0, "nhb": 12.0, "his": 14.0, "as/pi": 16.0, "ai/an": 18.0}


def _counts(years: range, residual: dict[int, tuple[int, int]]) -> pd.DataFrame:
    rows = [(year, code, 10_000, 5) for year in years for code in GROUP_CODES]
    rows += [(year, 0, births, flags) for year, (births, flags) in residual.items()]
    return pd.DataFrame(rows, columns=["year", "race_group", "births", "recorded"])


def test_reporting_fractions_divide_recorded_by_expected_births():
    out = EXTRACT.build_reporting_fractions(
        _surveillance(2010, RATES), _counts(range(2008, 2013), {})
    ).set_index("race")
    assert out.loc["nhb", "expected_5yr"] == pytest.approx(60.0)
    assert out.loc["nhb", "reporting_fraction"] == pytest.approx(25 / 60)
    pooled = out.loc["pooled (5 groups)"]
    assert pooled["births_5yr"] == 250_000
    assert pooled["expected_5yr"] == pytest.approx(350.0)
    assert pooled["surveillance_prev_per10k"] == pytest.approx(14.0)
    assert pooled["reporting_fraction"] == pytest.approx(125 / 350)


def test_a_window_without_all_groups_and_years_has_no_pooled_row():
    counts = _counts(range(2008, 2013), {})
    one_group_short = counts[~((counts.year == 2012) & (counts.race_group == 3))]
    out = EXTRACT.build_reporting_fractions(_surveillance(2010, RATES), one_group_short)
    assert list(out["race"]) == ["nhw", "nhb", "his", "as/pi"]
    without_rate = {k: v for k, v in RATES.items() if k != "his"}
    out = EXTRACT.build_reporting_fractions(_surveillance(2010, without_rate), counts)
    assert list(out["race"]) == ["nhw", "nhb", "as/pi", "ai/an"]


def test_anchor_keeps_residual_births_when_one_year_has_none():
    residual = {year: (2_500, 1) for year in (2008, 2009, 2011, 2012)}
    counts = _counts(range(2008, 2013), residual)
    reporting = EXTRACT.build_reporting_fractions(_surveillance(2010, RATES), counts)
    anchor = EXTRACT.build_anchor(reporting, counts)
    assert len(anchor) == 1
    row = anchor.iloc[0]
    assert row["births_5yr_named"] == 250_000
    assert row["births_5yr_all"] == 260_000
    assert row["residual_share"] == pytest.approx(10_000 / 260_000)
    # The residual births take the pooled prevalence of 14 per 10,000.
    assert row["expected_ds_5yr"] == pytest.approx(350.0 + 14.0)
    assert row["expected_ds_per_year"] == pytest.approx(364.0 / 5)
    assert row["recorded_ds_5yr"] == 129
    assert row["reporting_fraction"] == pytest.approx(129 / 364)


def test_summarise_trend_recovers_a_log_linear_slope():
    years = np.arange(2002, 2012)
    anchor = pd.DataFrame(
        {"mid_year": years, "prevalence_per10k": 12.0 * np.exp(0.01 * (years - 2000))}
    )
    trend = EXTRACT.summarise_trend(anchor)
    assert trend["log_slope_per_year"] == pytest.approx(0.01)
    assert trend["log_slope_se"] == pytest.approx(0.0, abs=1e-9)
    # Ten mid-years cover 2000 to 2013, which holds 2.8 separate windows.
    assert trend["birth_years_spanned"] == 14
    assert trend["effective_independent_windows"] == pytest.approx(2.8)
