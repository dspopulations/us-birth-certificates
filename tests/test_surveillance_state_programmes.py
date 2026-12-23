"""Tests for state programme parsers, using small synthetic files.

AI-assisted tests by Claude Code (Opus 5.5).
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pytest

from dspopulations_us_birth_certificates.surveillance import schema
from dspopulations_us_birth_certificates.surveillance.mi_mbdr import (
    BIRTHS_FILENAME,
    RATES_FILENAME,
    parse_mbdr,
)
from dspopulations_us_birth_certificates.surveillance.pr_svpdc import parse_pr_svpdc
from dspopulations_us_birth_certificates.surveillance.tx_tbdr import (
    parse_tbdr_table_2a,
)
from dspopulations_us_birth_certificates.surveillance.wi_epht import parse_wi_epht
from dspopulations_us_birth_certificates.surveillance.xlsx import read_sheet_cells

PERIODS = ("2018 to 2019", "2018", "2019")


def _group_page(values: list[str], periods: tuple[str, ...] = PERIODS) -> str:
    head = "".join(f"<td>{h}</td>" for h in periods)
    cells = "".join(f"<td>{v}</td>" for v in values)
    return (
        "<html><table>"
        f"<tr><td>Diagnostic Grouping</td>{head}</tr>"
        f"<tr><td>K Chromosomal Anomalies</td>{'<td>9</td>' * len(periods)}</tr>"
        f"<tr><td></td><td>K02 Down Syndrome</td>{cells}</tr>"
        "<tr><td>View Single-year Tables</td><td>1992-2009</td></tr>"
        "</table><table><tr><td>Notes:</td></tr></table></html>"
    )


def _write_mbdr(root: Path, *, counts: str, rates: str, years: list[str]) -> Path:
    path = root / "bdeftcausebrk.asp.html"
    path.write_text(counts)
    (root / RATES_FILENAME).write_text(rates)
    births = "".join(f"<tr><td>{y}</td><td>10,000</td></tr>" for y in years)
    (root / BIRTHS_FILENAME).write_text(
        "<table><tr><td>Birth Year</td><td>Resident Live Births Born in Michigan</td></tr>"
        f"<tr><td>All Years</td><td>20,000</td></tr>{births}</table>"
    )
    return path


def test_parse_mbdr_joins_counts_rates_and_births(tmp_path: Path):
    path = _write_mbdr(
        tmp_path,
        counts=_group_page(["30", "14", "16"]),
        rates=_group_page(["15", "14", "16"]),
        years=["2018", "2019"],
    )
    frame = parse_mbdr(path, "mi")
    assert schema.validate_estimates(frame) == []
    annual = frame[frame["table_id"] == "annual"].set_index("period_start")
    assert annual.loc[2019, "cases"] == 16
    assert annual.loc[2019, "live_births"] == 10000
    pooled = frame[frame["table_id"] == "pooled"].iloc[0]
    assert (pooled["period_start"], pooled["period_end"], pooled["cases"]) == (
        2018,
        2019,
        30,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            {"counts": _group_page(["30", "14"])},
            "row 3 labelled 'K02 Down Syndrome'",
            id="count_row_short",
        ),
        pytest.param(
            {"rates": _group_page(["15", "14"], PERIODS[:2])},
            "K02 Down Syndrome 2019 has no rate or live births",
            id="no_rate_for_a_year",
        ),
        pytest.param(
            {"years": ["2018"]},
            "K02 Down Syndrome 2019 has no rate or live births",
            id="no_births_for_a_year",
        ),
    ],
)
def test_parse_mbdr_rejects_a_row_or_year_with_missing_values(
    tmp_path: Path, change: dict[str, Any], message: str
):
    pages: dict[str, Any] = {
        "counts": _group_page(["30", "14", "16"]),
        "rates": _group_page(["15", "14", "16"]),
        "years": ["2018", "2019"],
    }
    path = _write_mbdr(tmp_path, **(pages | change))
    with pytest.raises(ValueError, match=message):
        parse_mbdr(path, "mi")


def _xlsx(path: Path, rows: list[list[str]]) -> None:
    strings: list[str] = []

    def ref(col: int, row: int) -> str:
        return f"{chr(65 + col)}{row}"

    sheet_rows = []
    for r, values in enumerate(rows, start=1):
        cells = []
        for c, value in enumerate(values):
            if value == "":
                continue
            if value.replace(".", "", 1).isdigit():
                cells.append(f'<c r="{ref(c, r)}"><v>{value}</v></c>')
            else:
                strings.append(value)
                cells.append(f'<c r="{ref(c, r)}" t="s"><v>{len(strings) - 1}</v></c>')
        sheet_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    shared = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/sharedStrings.xml", f"<sst {ns}>{shared}</sst>")
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {ns}><sheetData>{''.join(sheet_rows)}</sheetData></worksheet>",
        )


def test_parse_tbdr_table_2a_reads_carried_labels(tmp_path: Path):
    path = tmp_path / "tbdr.xlsx"
    _xlsx(
        path,
        [
            ["Chromosomal"],
            ["Down syndrome (trisomy 21)", "2021", "579", "15.49"],
            ["", "2022", "532", "13.65"],
            ["Edwards syndrome (trisomy 18)", "2021", "90", "2.41"],
        ],
    )
    frame = parse_tbdr_table_2a(path, "tx")
    assert schema.validate_estimates(frame) == []
    assert list(frame["period_start"]) == [2021, 2022]
    assert list(frame["cases"]) == [579, 532]
    assert frame["live_births"].isna().all()


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(["", "2022*", "532", "13.65"], id="marked_year"),
        pytest.param(["", "20222", "532", "13.65"], id="footnote_read_as_a_digit"),
        pytest.param(["", "2022", "532"], id="missing_rate"),
        pytest.param(["", "2022"], id="year_only"),
    ],
)
def test_parse_tbdr_rejects_a_row_it_cannot_read(tmp_path: Path, row: list[str]):
    path = tmp_path / "tbdr.xlsx"
    _xlsx(path, [["Down syndrome (trisomy 21)", "2021", "579", "15.49"], row])
    with pytest.raises(ValueError, match=r"tbdr\.xlsx: row 2 under 'Down syndrome"):
        parse_tbdr_table_2a(path, "tx")


def test_read_sheet_cells_reads_inline_strings(tmp_path: Path):
    path = tmp_path / "inline.xlsx"
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sheet = (
        f'<worksheet {ns}><sheetData><row r="2">'
        '<c r="A2" t="inlineStr"><is><t>Down syndrome</t></is></c>'
        '<c r="B2"><v>2021</v></c>'
        "</row></sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
    assert read_sheet_cells(path) == {2: {0: "Down syndrome", 1: "2021"}}


def test_parse_tbdr_rejects_missing_block(tmp_path: Path):
    path = tmp_path / "tbdr.xlsx"
    _xlsx(path, [["Edwards syndrome (trisomy 18)", "2021", "90", "2.41"]])
    with pytest.raises(ValueError, match="Down syndrome"):
        parse_tbdr_table_2a(path, "tx")


def test_parse_ny_bdr_maps_areas_and_sex(tmp_path: Path):
    from dspopulations_us_birth_certificates.surveillance.ny_bdr import parse_ny_bdr

    path = tmp_path / "ny.csv"
    header = (
        '"year","birth_defect_name","sex","residence","birth_defect_count",'
        '"live_births","prevalence"\n'
    )
    body = "".join(
        f'"2016","Trisomy 21 (Down syndrome)","{sex}","{res}","{n}","{b}","{r}"\n'
        for sex, res, n, b, r in [
            ("All", "All", 329, 232663, 14.14),
            ("All", "NYC", 154, 114400, 13.46),
            ("All", "NYS excluding\nNYC", 175, 118263, 14.8),
            ("Male", "All", 170, 119000, 14.29),
            ("Female", "All", 159, 113663, 13.99),
        ]
    )
    path.write_text(header + body, encoding="utf-8")
    frame = parse_ny_bdr(path, "ny")
    assert schema.validate_estimates(frame) == []
    by_key = frame.set_index(["geography_code", "stratum"])
    assert by_key.loc[("NY", "all"), "cases"] == 329
    assert by_key.loc[("NY-XNYC", "all"), "geography_level"] == "substate"
    assert by_key.loc[("NY", "female"), "stratum_type"] == "infant_sex"


def test_parse_pr_svpdc_reads_years_and_marks_preliminary(tmp_path: Path):
    path = tmp_path / "pr.xlsx"
    _xlsx(
        path,
        [
            ["Petición al SVPDC", "17 de febrero de 2022"],
            ["", "Prevalencia de Síndrome de Down en Puerto Rico 2001-2021"],
            [],
            ["", "Año"],
            ["", "Casos", "Nacimientos vivos PR", "Prevalencia (x 10,000)"],
            ["2019", "34", "20431", "16.641378297684891"],
            ["2020*", "23", "19094", "12.04566879648057"],
            ["*datos preliminares"],
        ],
    )
    frame = parse_pr_svpdc(path, "pr")
    assert schema.validate_estimates(frame) == []
    rows = frame.set_index("period_start")
    assert list(rows.index) == [2019, 2020]
    assert rows.loc[2019, "live_births"] == 20431
    assert rows.loc[2019, "prevalence_per_10000"] == pytest.approx(16.64)
    assert "Preliminary" in rows.loc[2020, "notes"]
    assert "Preliminary" not in rows.loc[2019, "notes"]
    assert set(frame["geography_level"]) == {"territory"}


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(["2021 (p)", "20", "18000", "11.1"], id="marked_year"),
        pytest.param(["2021", "20", "18000"], id="missing_rate"),
        pytest.param(["2021"], id="year_only"),
    ],
)
def test_parse_pr_svpdc_rejects_a_row_it_cannot_read(tmp_path: Path, row: list[str]):
    path = tmp_path / "pr.xlsx"
    headings = ["", "Casos", "Nacimientos vivos PR", "Prevalencia (x 10,000)"]
    _xlsx(path, [headings, ["2020", "23", "19094", "12.0"], row])
    with pytest.raises(ValueError, match=r"pr\.xlsx: row 3 labelled '2021"):
        parse_pr_svpdc(path, "pr")


def test_parse_pr_svpdc_rejects_unexpected_headings(tmp_path: Path):
    path = tmp_path / "pr.xlsx"
    _xlsx(path, [["", "Cases", "Births", "Rate"], ["2019", "34", "20431", "16.6"]])
    with pytest.raises(ValueError, match="expected headings"):
        parse_pr_svpdc(path, "pr")


def test_parse_wi_epht_keeps_one_table_per_grouping(tmp_path: Path):
    header = (
        "Fips,Topic,Year,Count,Crude Rate,Lower Limit,Upper Limit,"
        "AGE_CAT,Maternal_Ethnicity,Maternal_Race,Infant_Sex"
    )
    lines = [
        header,
        "55,Anencephaly,2016-2020,30,1.0,0.6,1.4,,,,Combined",
        "55,Trisomy 21,2016-2020,468,15.1,13.7,16.5,,,,Combined",
        "55,Trisomy 21,2016-2020,240,15.2,13.3,17.1,,,,Male",
        "55,Trisomy 21,2016-2020,468,15.1,13.7,16.5,,,Combined,",
        "55,Trisomy 21,2016-2020,2,10.3,0,24.5,,,Unknown,",
        "55,Trisomy 21,2016-2020,468,15.1,13.7,16.5,,Combined,,",
        "55,Trisomy 21,2016-2020,60,14.0,10.5,17.5,,Hispanic,,",
        "55,Trisomy 21,2016-2020,468,15.1,13.7,16.5,Combined,,,",
        "55,Trisomy 21,2016-2020,90,50.0,39.7,60.3,40+,,,",
    ]
    path = tmp_path / "wi.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    frame = parse_wi_epht(path, "wi")
    assert schema.validate_estimates(frame) == []
    assert set(frame["condition"]) == {schema.CONDITION_TRISOMY_21}
    totals = frame[frame["stratum_type"] == "total"]
    assert sorted(totals["table_id"]) == [
        "infant_sex",
        "maternal_age",
        "maternal_ethnicity",
        "maternal_race",
    ]
    keyed = frame.set_index(["stratum_type", "stratum"])
    assert keyed.loc[("maternal_age", "ge40"), "cases"] == 90
    assert keyed.loc[("maternal_race", "unknown"), "cases"] == 2
    assert keyed.loc[("maternal_ethnicity", "hispanic"), "cases"] == 60
    assert (frame["period_start"] == 2016).all()
    assert (frame["period_end"] == 2020).all()


def test_parse_wi_epht_rejects_rows_with_two_groupings(tmp_path: Path):
    path = tmp_path / "wi.csv"
    path.write_text(
        "Fips,Topic,Year,Count,Crude Rate,Lower Limit,Upper Limit,"
        "AGE_CAT,Maternal_Ethnicity,Maternal_Race,Infant_Sex\n"
        "55,Trisomy 21,2016-2020,10,1.0,0.5,1.5,40+,,,Male\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="groupings"):
        parse_wi_epht(path, "wi")
