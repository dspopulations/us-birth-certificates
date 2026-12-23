"""Tests for the spreadsheet export of NBDPN race and ethnicity tables.

AI-assisted tests by Claude Code (Opus 5.5).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

from dspopulations_us_birth_certificates.surveillance import export, schema
from dspopulations_us_birth_certificates.surveillance.schema import read_estimates_csv

from .script_loading import load_script

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_HEADER = [
    "state (or DOD)",
    "NHW",
    "NHB",
    "HIS",
    "AS/PI",
    "AIAN",
    "tot",
    None,
    "NHW",
    "NHB",
    "HIS",
    "AS/PI",
    "AIAN",
    "tot",
    None,
    "years",
]


def _row(source_id: str, code: str, stratum: str, cases, births, **extra) -> dict:
    row = {
        "source_id": source_id,
        "table_id": "race_ethnicity",
        "geography_level": schema.geography_level(code),
        "geography_code": code,
        "geography_name": schema.geography_name(code),
        "period_start": 2018,
        "period_end": 2022,
        "condition": "trisomy_21",
        "stratum_type": "total" if stratum == "all" else "maternal_race_ethnicity",
        "stratum": stratum,
        "cases": cases,
        "cases_suppressed": False,
        "live_births": births,
        "prevalence_type": "crude",
    }
    row.update(extra)
    return row


def _estimates() -> pd.DataFrame:
    full = [
        _row("pdf_2026", "TX", "nh_white", 100, 400_000),
        _row(
            "pdf_2026",
            "TX",
            "nh_black",
            None,
            90_000,
            cases_suppressed=True,
            cases_upper_bound=4,
        ),
        _row("pdf_2026", "TX", "hispanic", 300, 900_000),
        _row(
            "pdf_2026",
            "TX",
            "nh_api",
            None,
            50_000,
            cases_suppressed=True,
        ),
        _row("pdf_2026", "TX", "nh_aian", 1, 4_000),
        _row("pdf_2026", "TX", "all", 450, 1_500_000),
    ]
    return schema.rows_to_estimates(
        [
            *full,
            # Puerto Rico prints only the Hispanic group, for fewer years.
            _row("pdf_2026", "PR", "hispanic", 90, 80_000, period_end=2019),
            _row("pdf_2026", "PR", "all", 91, 81_000, period_end=2019),
            _row("pdf_2026", "DOD", "all", 700, 500_000),
            _row("pdf_2024", "TX", "all", 440, 1_400_000, period_start=2016),
            # The HTML copy of the 2026 release and other tables are left out.
            _row("html_2026_tx", "TX", "all", 450, 1_500_000),
            _row("pdf_2026", "TX", "all", 451, 1_500_000, table_id="maternal_age"),
        ]
    )


def _sources() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("pdf_2024", "nbdpn_state_pdf", "nbdpn_2024", "Data 2024", "https://a"),
            ("pdf_2026", "nbdpn_state_pdf", "nbdpn_2026", "Data 2026", "https://b"),
            (
                "html_2026_tx",
                "nbdpn_2026_state_html",
                "nbdpn_2026",
                "Texas",
                "https://c",
            ),
        ],
        columns=["source_id", "family", "release", "title", "url"],
    )


def test_release_sheets_follow_the_template_layout():
    sheets = export.release_sheets(_estimates(), _sources())
    assert [s.title for s in sheets] == ["2026 (2018-2022)", "2024 (2016-2022)"]
    rows = {row.area: row for row in sheets[0].rows}
    assert list(rows) == ["Puerto Rico", "Texas", "DOD"]
    assert rows["Texas"].cases == (100, "<5", 300, "suppressed", 1, 450)
    assert rows["Texas"].live_births == (
        400_000,
        90_000,
        900_000,
        50_000,
        4_000,
        1_500_000,
    )
    assert rows["Puerto Rico"].cases == (None, None, 90, None, None, 91)
    assert rows["Puerto Rico"].years == "2018-2019"
    assert rows["DOD"].cases[-1] == 700


def test_printed_count_forms():
    assert export.printed_count(3, False, pd.NA) == 3
    assert export.printed_count(pd.NA, True, 4) == "<5"
    assert export.printed_count(pd.NA, True, pd.NA) == "suppressed"
    assert export.printed_count(pd.NA, False, pd.NA) is None


def test_written_workbook_has_the_template_header(tmp_path: Path):
    path = tmp_path / "out" / "export.xlsx"
    sheets = export.release_sheets(_estimates(), _sources())
    export.write_workbook(sheets, path, built_on=date(2026, 12, 11))
    workbook = load_workbook(path)
    assert workbook.sheetnames == ["Notes", "2026 (2018-2022)", "2024 (2016-2022)"]
    ws = workbook["2026 (2018-2022)"]
    assert [ws.cell(1, c).value for c in range(1, 17)] == TEMPLATE_HEADER
    texas = [ws.cell(3, c).value for c in range(1, 17)]
    assert texas[:7] == ["Texas", 100, "<5", 300, "suppressed", 1, 450]
    assert texas[8:14] == [400_000, 90_000, 900_000, 50_000, 4_000, 1_500_000]
    assert texas[15] == "2018-2022"


def test_script_writes_the_workbook_from_the_csv_files(tmp_path: Path):
    _estimates().to_csv(tmp_path / "estimates.csv", index=False)
    _sources().to_csv(tmp_path / "sources.csv", index=False)
    path = tmp_path / "out" / "export.xlsx"
    code = load_script("export_surveillance_workbook").main(
        [
            *("--estimates", str(tmp_path / "estimates.csv")),
            *("--sources", str(tmp_path / "sources.csv")),
            *("--output", str(path)),
        ]
    )
    assert code == 0
    ws = load_workbook(path)["2026 (2018-2022)"]
    # The suppressed counts survive the round trip through the CSV.
    texas = [ws.cell(3, c).value for c in range(1, 8)]
    assert texas == ["Texas", 100, "<5", 300, "suppressed", 1, 450]


def test_tracked_data_gives_one_sheet_per_nbdpn_pdf_release():
    estimates = read_estimates_csv(ROOT / export.DEFAULT_ESTIMATES)
    sources = pd.read_csv(
        ROOT / export.DEFAULT_SOURCES, dtype=str, keep_default_na=False
    )
    sheets = export.release_sheets(estimates, sources)
    expected = sources.loc[sources["family"].isin(export.FAMILIES), "source_id"]
    with_rows = set(
        estimates.loc[estimates["table_id"] == "race_ethnicity", "source_id"]
    )
    assert {s.source_id for s in sheets} == set(expected) & with_rows
    assert len(sheets) >= 11
    for sheet in sheets:
        assert sheet.rows
        assert all(row.cases[-1] is not None for row in sheet.rows), sheet.title
        assert all(row.live_births[-1] for row in sheet.rows), sheet.title


def test_duplicate_strata_are_rejected():
    rows = _estimates()
    doubled = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="more than one"):
        export.release_sheets(doubled, _sources())


def test_published_workbook_preserves_historic_geography_and_race_definitions():
    estimates = read_estimates_csv(ROOT / export.DEFAULT_ESTIMATES)
    sources = pd.read_csv(ROOT / export.DEFAULT_SOURCES)
    sheets = {s.source_id: s for s in export.release_sheets(estimates, sources)}
    for year, cases in ((2012, 456), (2013, 535)):
        sheet = sheets[f"nbdpn_{year}_state_data_pdf"]
        rows = {r.area: r for r in sheet.rows}
        assert "Georgia" not in rows
        assert rows["Metropolitan Atlanta"].cases[-1] == cases
    sheet = sheets["nbdpn_2012_state_data_pdf"]
    workbook = export.build_workbook([sheet], built_on=date(2026, 12, 11))
    ws = workbook[sheet.title]
    cells = {r[0]: r for r in ws.values}
    assert cells["California"][4:6] == ("*", "*")
    # Maryland's footnote says its race groups include Hispanic mothers, but
    # the group births sum to the total, so the printed headings stand.
    assert cells["Maryland"][1:7] == (213, 126, 42, 30, 1, 429)
    assert cells["Maryland"][16] is None
    assert "military sponsor" in cells["DOD"][16]
    maryland = estimates.loc[
        (estimates["source_id"] == "nbdpn_2012_state_data_pdf")
        & (estimates["geography_code"] == "MD")
        & (estimates["table_id"] == export.TABLE_ID)
    ]
    assert set(maryland["stratum_type"]) == {"maternal_race_ethnicity", "total"}
    assert maryland["notes"].str.contains("sum to 382,305 against a total").all()
