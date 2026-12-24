"""Tests for the surveillance schema, sources, HTML parser and comparison.

AI-assisted tests by Claude Code (Opus 5.5).

The HTML fixture copies the structure of the NBDPN 2026 ``gt`` tables with
invented numbers, so the tests need no network or cached files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.surveillance import compare, schema
from dspopulations_us_birth_certificates.surveillance.nbdpn_html import (
    parse_cell,
    parse_state_html,
)
from dspopulations_us_birth_certificates.surveillance.sources import (
    load_manifest,
    strip_cdn_script,
)


def _race_table(ids: dict[str, str], title: str, t21: list[str], births: list[str]):
    head = "".join(
        f'<th id="{ids[k]}">{label}</th>'
        for k, label in [
            ("defect", "Defect"),
            ("r1", "White, Non-Hispanic"),
            ("r2", "Black, Non-Hispanic"),
            ("r3", "Hispanic, Non-Hispanic"),
            ("r4", "Asian or Pacific Islander, Non-Hispanic"),
            ("r5", "American Indian or Alaskan Native, Non-Hispanic"),
            ("tot", "Total *"),
            ("notes", "Notes"),
        ]
    )
    keys = ["r1", "r2", "r3", "r4", "r5", "tot", "notes"]

    def row(label: str, values: list[str]) -> str:
        cells = "".join(
            f'<td headers="{ids[k]}">{v}</td>'
            for k, v in zip(keys, values, strict=True)
        )
        return f'<tr><td headers="{ids["defect"]}">{label}</td>{cells}</tr>'

    return f"""
    <table>
      <thead><tr><td colspan="8">{title}</td></tr>
      <tr><th id="Maternal Race/Ethnicity">Maternal Race/Ethnicity</th></tr>
      <tr>{head}</tr></thead>
      <tbody>
        {row("Trisomy 18", ["1 (0.1)"] * 6 + [""])}
        {row("Trisomy 21 (Down syndrome)", t21)}
        {row("Total live births", births)}
      </tbody>
      <tfoot><tr><td>Notes</td></tr>
        <tr><td>3- Data for total live births include unknown infant sex.</td></tr>
        <tr><td>General comments</td></tr>
        <tr><td>&#8224;- Counts &lt;5 and associated prevalences are suppressed</td></tr>
        <tr><td>*- Data for totals include unknown/other race</td></tr>
      </tfoot>
    </table>"""


def _age_table(title: str, t21: list[str], births: list[str]):
    return f"""
    <table>
      <thead><tr><td colspan="4">{title}</td></tr>
      <tr><th id="Maternal Age">Maternal Age</th></tr>
      <tr><th id="birth_defect">Defect</th><th id="magelt35">Less than 35 years</th>
      <th id="magegt35">35 of more years</th><th id="totals">Total *</th></tr></thead>
      <tbody>
        <tr><td headers="birth_defect">Trisomy 21 (Down syndrome)</td>
        <td headers="magelt35">{t21[0]}</td><td headers="magegt35">{t21[1]}</td>
        <td headers="totals">{t21[2]}</td></tr>
        <tr><td headers="birth_defect">Total live births</td>
        <td headers="magelt35">{births[0]}</td><td headers="magegt35">{births[1]}</td>
        <td headers="totals">{births[2]}</td></tr>
      </tbody>
      <tfoot><tr><td>&#8224;- Counts &lt;5 and associated prevalences are suppressed</td></tr></tfoot>
    </table>"""


STANDARD_IDS = {
    "defect": "birth_defect",
    "r1": "race1",
    "r2": "race2",
    "r3": "race3",
    "r4": "race4",
    "r5": "race5",
    "tot": "totals",
    "notes": "notes",
}
# Minnesota's file uses other header IDs for the same columns.
MINNESOTA_IDS = {
    "defect": "Defect",
    "r1": "final_entry1",
    "r2": "final_entry2",
    "r3": "final_entry3",
    "r4": "final_entry4",
    "r5": "final_entry5",
    "tot": "final_entryt",
    "notes": "Notes",
}


def _write_fixture(tmp_path: Path, ids: dict[str, str], area: str) -> Path:
    title = (
        f"{area}Birth Defects Counts and Prevalence 2018-2022 "
        "(Prevalence per 10,000 Live Births)"
    )
    html = (
        "<html><body>"
        + _race_table(
            ids,
            title,
            [
                "100 (10.0)",
                "20 (20.0)",
                "&lt;5 (&#8224;)",
                "6 (6.0)",
                "0 (0.0)",
                "130 (10.8)",
                "",
            ],
            ["100000", "10000", "2000", "10000", "500", "120000", "3"],
        )
        + _age_table(
            title, ["70 (7.1)", "60 (27.3)", "130 (10.8)"], ["98000", "22000", "120000"]
        )
        + """<table><tr><td colspan="2">Notes on Specific Birth Defects</td></tr>
        <tr><td headers="Birth.Defects">Universal comment</td>
        <td headers="COMMENTS">Outcomes include live births and terminations.</td></tr>
        <tr><td headers="Birth.Defects">Trisomy 18</td>
        <td headers="COMMENTS">Not relevant.</td></tr></table>"""
        + "</body></html>"
    )
    path = tmp_path / "state.html"
    path.write_text(html, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("ids", "area", "code"),
    [
        (STANDARD_IDS, "Texas ", "TX"),
        (MINNESOTA_IDS, "Minnesota", "MN"),
        (STANDARD_IDS, "Metropolitan Atlanta Congenital Defects Program ", "GA-MACDP"),
    ],
)
def test_parse_state_html_reads_both_tables(tmp_path, ids, area, code):
    frame = parse_state_html(_write_fixture(tmp_path, ids, area), "fixture")
    assert schema.validate_estimates(frame) == []
    assert set(frame["geography_code"]) == {code}
    race = frame[frame["table_id"] == "race_ethnicity"].set_index("stratum")
    assert race.loc["nh_white", "cases"] == 100
    assert race.loc["nh_white", "live_births"] == 100000
    assert race.loc["all", "stratum_type"] == "total"
    # The "Hispanic, Non-Hispanic" heading is the Hispanic group.
    hispanic = race.loc["hispanic"]
    assert bool(hispanic["cases_suppressed"]) and pd.isna(hispanic["cases"])
    assert hispanic["cases_upper_bound"] == 4
    age = frame[frame["table_id"] == "maternal_age"].set_index("stratum")
    assert age.loc["ge35", "cases"] == 60
    assert "terminations" in str(race.loc["all", "notes"])
    assert "Not relevant" not in str(race.loc["all", "notes"])


def test_parse_cell_forms():
    assert parse_cell("1,069 (16.9)").cases == 1069
    cell = parse_cell("<11 (†)")
    assert cell.suppressed and cell.upper_bound == 10 and cell.cases is None
    with pytest.raises(ValueError):
        parse_cell("n/a")


def test_strip_cdn_script_removes_only_the_injected_block():
    page = (
        b"<html><table>x</table>"
        b"<script>(function(){var u='/cdn-cgi/challenge-platform/scripts/jsd';})();</script>"
        b"<script>keep()</script></html>"
    )
    other = page.replace(b"jsd", b"token2")
    assert strip_cdn_script(page) == strip_cdn_script(other)
    assert b"keep()" in strip_cdn_script(page)
    assert b"cdn-cgi" not in strip_cdn_script(page)


@pytest.mark.parametrize("filename", ["../a", ".hidden", "a\\..\\..\\b"])
def test_load_manifest_rejects_unsafe_filename(tmp_path, filename):
    path = tmp_path / "m.json"
    entry = {"source_id": "a", "url": "https://x", "filename": filename, "sha256": "0"}
    path.write_text(
        json.dumps({"schema_version": 1, "family": "f", "sources": [entry]})
    )
    with pytest.raises(ValueError, match="unsafe"):
        load_manifest(path)


@pytest.mark.parametrize("directory", ["missing", "empty", "empty_manifest"])
def test_empty_sources_rejected(tmp_path, directory):
    from dspopulations_us_birth_certificates.surveillance.sources import load_sources

    path = tmp_path / directory
    if directory != "missing":
        path.mkdir()
    if directory == "empty_manifest":
        (path / "m.json").write_text(
            json.dumps({"schema_version": 1, "family": "f", "sources": []})
        )
    with pytest.raises(ValueError, match="No surveillance sources"):
        load_sources(path)


def test_repository_manifests_load():
    from dspopulations_us_birth_certificates.surveillance.sources import load_sources

    sources = load_sources(
        Path(__file__).resolve().parents[1] / "config/surveillance/sources"
    )
    assert sources, "expected at least one reviewed source"
    assert all(len(s.sha256) == 64 for s in sources)


def _row(**overrides):
    base = {
        "source_id": "s",
        "table_id": "race_ethnicity",
        "geography_level": "state",
        "geography_code": "TX",
        "geography_name": "Texas",
        "period_start": 2018,
        "period_end": 2019,
        "condition": "trisomy_21",
        "stratum_type": "total",
        "stratum": "all",
        "cases": 30,
        "cases_suppressed": False,
        "live_births": 20000,
        "prevalence_per_10000": 15.0,
        "prevalence_type": "crude",
    }
    base.update(overrides)
    return base


def test_validate_estimates_flags_problems():
    good = schema.rows_to_estimates([_row()])
    assert schema.validate_estimates(good) == []
    bad = schema.rows_to_estimates(
        [
            _row(prevalence_per_10000=16.0),
            _row(
                stratum="nh_white",
                stratum_type="maternal_race_ethnicity",
                cases=None,
                cases_suppressed=True,
                cases_upper_bound=4,
                prevalence_per_10000=None,
            ),
            _row(
                stratum="nh_white",
                stratum_type="maternal_race_ethnicity",
                cases=None,
                cases_suppressed=True,
                cases_upper_bound=4,
                prevalence_per_10000=None,
            ),
            _row(geography_code="ZZ", stratum="lt35", stratum_type="maternal_age"),
        ]
    )
    problems = " ".join(schema.validate_estimates(bad))
    assert "rate mismatch" in problems
    assert "share a key" in problems
    assert "unknown geography codes" in problems


def test_geography_code_aliases():
    assert schema.geography_code("CDC/MACDP") == "GA-MACDP"
    assert schema.geography_code("  new   york ") == "NY"
    assert schema.geography_level("PR") == "territory"
    with pytest.raises(KeyError):
        schema.geography_code("Atlantis")


def _wonder(rows):
    return pd.DataFrame(
        rows, columns=["geography_code", "year", "births", "ds_cp_status", "ds_cp"]
    ).assign(ds_cp=lambda f: f["ds_cp"].astype("Int64"))


def test_certificate_period_bounds_suppressed_years():
    wonder = _wonder(
        [
            ("TX", 2018, 10000, "observed", 5),
            ("TX", 2019, 10000, "suppressed", None),
            ("TX", 2020, 10000, "zero", 0),
        ]
    )
    result = compare.certificate_period(wonder, "TX", 2018, 2020)
    assert result["certificate_live_births"] == 30000
    assert pd.isna(result["certificate_cases"])
    assert (result["certificate_cases_lower"], result["certificate_cases_upper"]) == (
        6,
        14,
    )
    missing = compare.certificate_period(wonder, "TX", 2017, 2018)
    assert missing["certificate_years_available"] == 1
    assert pd.isna(missing["certificate_live_births"])


def test_compare_with_certificates_ratios():
    wonder = _wonder(
        [("TX", 2018, 10000, "observed", 6), ("TX", 2019, 10000, "observed", 6)]
    )
    estimates = schema.rows_to_estimates(
        [
            _row(),
            _row(table_id="maternal_age"),
            _row(
                geography_code="CA",
                geography_name="California",
                live_births=6000,
                cases=9,
            ),
        ]
    )
    out = compare.compare_with_certificates(estimates, wonder).set_index(
        "geography_code"
    )
    # The maternal-age copy of the same total is dropped.
    assert list(out.index).count("TX") == 1
    tx = out.loc["TX"]
    assert tx["certificate_prevalence_per_10000"] == pytest.approx(6.0)
    assert tx["coverage_ratio"] == pytest.approx(1.0)
    assert tx["certificate_to_surveillance"] == pytest.approx(0.4)
    assert bool(tx["statewide"])
    assert pd.isna(out.loc["CA", "certificate_live_births"])


def test_internal_checks_find_disagreeing_totals_and_excess_strata():
    from dspopulations_us_birth_certificates.surveillance import build

    rows = schema.rows_to_estimates(
        [
            _row(),
            _row(table_id="maternal_age", cases=31, prevalence_per_10000=15.5),
            _row(
                stratum_type="maternal_race_ethnicity",
                stratum="nh_white",
                cases=40,
                prevalence_per_10000=None,
                live_births=None,
            ),
        ]
    )
    checks = {issue["check"] for issue in build.internal_checks(rows)}
    assert "tables_disagree_cases" in checks
    assert "strata_exceed_total_cases" in checks


def test_cross_source_checks_compare_formats():
    from dspopulations_us_birth_certificates.surveillance import build

    pdf = _row(source_id="nbdpn_2026_all_states_pdf")
    html = _row(source_id="nbdpn_2026_state_html_tx")
    same = schema.rows_to_estimates([pdf, html])
    assert build.cross_source_checks(same) == []
    differ = schema.rows_to_estimates([pdf, {**html, "cases": 31}])
    issues = build.cross_source_checks(differ)
    assert [i["check"] for i in issues] == ["formats_disagree"]


def test_cross_format_checks_bounds_and_expected_sources():
    from dspopulations_us_birth_certificates.surveillance import build

    pdf = "nbdpn_2026_all_states_pdf"
    html = "nbdpn_2026_state_html_ak"
    expected = [pdf, html]
    row = _row(cases=None, cases_suppressed=True)
    both = schema.rows_to_estimates(
        [
            {**row, "source_id": pdf, "cases_upper_bound": 10},
            {**row, "source_id": html, "cases_upper_bound": 5},
        ]
    )
    issues = build.cross_source_checks(both, expected_sources=expected)
    assert len(issues) == 1 and "cases_upper_bound" in issues[0]["detail"]
    for missing in ([pdf], [html], expected):
        remaining = both[~both["source_id"].isin(missing)]
        issues = build.cross_source_checks(remaining, expected_sources=expected)
        assert {
            i["source_id"] for i in issues if i["check"] == "format_missing"
        } == set(missing)
    assert build.cross_source_checks(both.iloc[:1], expected_sources=[pdf]) == []


def test_classify_issues_marks_known_and_stale():
    from dspopulations_us_birth_certificates.surveillance import build

    known = pd.DataFrame(
        [
            {"source_id": "a", "check": "c", "detail": "d", "explanation": "why"},
            {"source_id": "a", "check": "c", "detail": "gone", "explanation": "old"},
        ]
    )
    issues = build.classify_issues(
        [
            {"source_id": "a", "check": "c", "detail": "d"},
            {"source_id": "b", "check": "c", "detail": "x"},
        ],
        known,
    )
    status = dict(zip(issues["source_id"], issues["status"], strict=True))
    assert status == {"a": "known", "b": "new"}
    stale = build.stale_known_issues(issues, known)
    assert list(stale["detail"]) == ["gone"]


def test_known_issue_file_has_explanations():
    from dspopulations_us_birth_certificates.surveillance import build

    path = Path(__file__).resolve().parents[1] / build.DEFAULT_KNOWN_ISSUES
    known = build.load_known_issues(path)
    assert (known["explanation"].str.len() > 20).all()


def test_programme_profiles_prefer_same_release_then_latest_earlier():
    from dspopulations_us_birth_certificates.surveillance import build

    def programme(source_id: str, code: str, outcomes: str | None) -> dict:
        row = dict.fromkeys(schema.PROGRAMME_COLUMNS)
        row.update(source_id=source_id, geography_code=code, programme="P")
        row["pregnancy_outcomes"] = outcomes
        return row

    programmes = pd.DataFrame(
        [
            programme("dir_2019", "TX", "live births"),
            programme("dir_2024", "TX", "live births, terminations"),
            programme("dir_2026", "TX", None),
            programme("dir_2024", "MI", "live births"),
        ]
    )
    sources = pd.DataFrame(
        [
            {"source_id": "dir_2019", "release": "r2019", "published": "2019-11"},
            {"source_id": "dir_2024", "release": "r2024", "published": "2024-01"},
            {"source_id": "dir_2026", "release": "r2026", "published": "2026-05"},
            {"source_id": "tables_2019", "release": "r2019", "published": "2019-11"},
            {"source_id": "tables_2026", "release": "r2026", "published": "2026-09"},
            {"source_id": "early", "release": "early", "published": "2010"},
            {"source_id": "year_only", "release": "y2024", "published": "2024"},
        ]
    )
    estimates = pd.DataFrame(
        {
            "source_id": [
                "tables_2019",
                "tables_2026",
                "tables_2026",
                "early",
                "year_only",
            ],
            "geography_code": ["TX", "TX", "MI", "TX", "TX"],
        }
    )
    out = build.programme_profiles(estimates, programmes, sources).set_index(
        ["source_id", "geography_code"]
    )
    # The 2026 directory row prints no profile, so it is never chosen.
    assert out.loc[("tables_2019", "TX"), "profile_source_id"] == "dir_2019"
    assert out.loc[("tables_2019", "TX"), "profile_match"] == "same_release"
    assert out.loc[("tables_2026", "TX"), "profile_source_id"] == "dir_2024"
    assert out.loc[("tables_2026", "TX"), "profile_match"] == "latest_earlier"
    assert out.loc[("tables_2026", "MI"), "profile_source_id"] == "dir_2024"
    # No profile was published before 2010.
    assert ("early", "TX") not in out.index
    # A source dated by year only can use a profile from the same year.
    assert out.loc[("year_only", "TX"), "profile_source_id"] == "dir_2024"


def test_source_outcomes_override_directory_even_when_unknown():
    from dspopulations_us_birth_certificates.surveillance import build

    directory = "directory"
    sources = [
        "mi_mbdr_counts_by_year",
        "pr_svpdc_down_syndrome_2001_2021",
        "nbdpn_2026_state_html_az",
        "ny_bdr_prevalence_trisomy21",
    ]
    programmes = schema.coerce_programmes(
        pd.DataFrame(
            [
                dict(
                    source_id=directory,
                    geography_code=code,
                    pregnancy_outcomes="All outcomes",
                    includes_fetal_deaths=True,
                    includes_terminations=True,
                )
                for code in ["MI", "PR", "AZ"]
            ]
        )
    )
    metadata = pd.DataFrame(
        {
            "source_id": [directory, *sources],
            "release": ["2024", "MI", "PR", "nbdpn_2026", "NY"],
            "published": ["2024", "2025", "2025", "2026", "2026"],
        }
    )
    estimates = pd.DataFrame(
        {
            "source_id": sources,
            "geography_code": ["MI", "PR", "AZ", "NY-NYC"],
            "pregnancy_outcomes": ["live births", "not stated", None, "live births"],
            "notes": [
                None,
                None,
                "Programme comment: Terminations are excluded.",
                None,
            ],
        }
    )
    reported = {
        ("nbdpn_2026_state_html_az", "AZ"): (
            "live births, stillbirths",
            "Excludes terminations.",
        )
    }
    profiles = build.programme_profiles(
        estimates, programmes, metadata, reported
    ).set_index("geography_code")
    assert profiles["outcomes_basis"].eq("report").all()
    assert profiles.loc["AZ", "outcomes_note"] == "Excludes terminations."
    assert profiles.loc["AZ", "outcomes_comments"] == (
        "Programme comment: Terminations are excluded."
    )
    assert bool(profiles.loc["MI", "directory_includes_fetal_deaths"])
    assert not bool(profiles.loc["MI", "includes_fetal_deaths"])
    assert pd.isna(profiles.loc["PR", "includes_terminations"])
    assert bool(profiles.loc["AZ", "includes_fetal_deaths"])
    assert not bool(profiles.loc["AZ", "includes_terminations"])
    assert pd.isna(profiles.loc["NY-NYC", "profile_source_id"])
    assert not bool(profiles.loc["NY-NYC", "includes_fetal_deaths"])


def _profile_inputs():
    """One directory profile for TX and one table source that uses it."""
    programmes = schema.coerce_programmes(
        pd.DataFrame(
            [
                dict(
                    source_id="dir",
                    geography_code="TX",
                    pregnancy_outcomes="Livebirths, Fetal deaths",
                    includes_fetal_deaths=True,
                    includes_terminations=False,
                    fetal_death_limits="20 weeks gestation and greater",
                )
            ]
        )
    )
    sources = pd.DataFrame(
        {
            "source_id": ["dir", "tables"],
            "release": ["r", "r"],
            "published": ["2015", "2015"],
        }
    )
    estimates = pd.DataFrame(
        {
            "source_id": ["tables", "tables"],
            "geography_code": ["TX", "TX"],
            "notes": [
                "Data for conditions include live births only. | Coding is BPA.",
                "Data for conditions include live births only.",
            ],
        }
    )
    return estimates, programmes, sources


def test_reported_outcomes_override_directory_and_keep_its_text():
    from dspopulations_us_birth_certificates.surveillance import build

    estimates, programmes, sources = _profile_inputs()
    reported = {("tables", "TX"): ("live births", "The table says live births only.")}
    row = build.programme_profiles(estimates, programmes, sources, reported).iloc[0]
    assert row["outcomes_basis"] == "report"
    assert row["pregnancy_outcomes"] == "live births"
    assert not bool(row["includes_fetal_deaths"])
    assert bool(row["directory_includes_fetal_deaths"])
    assert row["directory_pregnancy_outcomes"] == "Livebirths, Fetal deaths"
    assert row["fetal_death_limits"] == "20 weeks gestation and greater"
    assert row["outcomes_note"] == "The table says live births only."
    # Each distinct outcome comment is kept once; other comments are dropped.
    assert row["outcomes_comments"] == "Data for conditions include live births only."


def test_reported_note_without_definition_keeps_directory_outcomes():
    from dspopulations_us_birth_certificates.surveillance import build

    estimates, programmes, sources = _profile_inputs()
    reported = {("tables", "TX"): (None, "The comment leaves terminations open.")}
    row = build.programme_profiles(estimates, programmes, sources, reported).iloc[0]
    assert row["outcomes_basis"] == "directory"
    assert bool(row["includes_fetal_deaths"])
    assert row["outcomes_note"] == "The comment leaves terminations open."


def test_reported_outcomes_must_name_rows_in_the_estimates():
    from dspopulations_us_birth_certificates.surveillance import build

    estimates, programmes, sources = _profile_inputs()
    reported = {("tables", "OK"): ("live births", None)}
    with pytest.raises(ValueError, match="no rows"):
        build.programme_profiles(estimates, programmes, sources, reported)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["s,TX,live births,", "s,TX,live births,"], "repeated"),
        (["s,TX,all outcomes,"], "unknown definition"),
        (["s,TX,,"], "neither"),
    ],
)
def test_load_reported_outcomes_rejects_bad_rows(tmp_path, rows, message):
    from dspopulations_us_birth_certificates.surveillance import build

    path = tmp_path / "reported.csv"
    path.write_text("\n".join([",".join(build.REPORTED_OUTCOME_COLUMNS), *rows]) + "\n")
    with pytest.raises(ValueError, match=message):
        build.load_reported_outcomes(path)


def test_repository_reported_outcomes_are_valid():
    from dspopulations_us_birth_certificates.surveillance import build

    path = Path(__file__).resolve().parents[1] / build.DEFAULT_REPORTED_OUTCOMES
    reported = build.load_reported_outcomes(path)
    assert reported[("nbdpn_2026_all_states_pdf", "MA")][0] == (
        "live births, stillbirths, terminations"
    )
    assert reported[("nbdpn_2026_state_html_ks", "KS")][0] is None
    # Both 2026 formats carry the same reading.
    for (source_id, code), value in reported.items():
        if source_id == "nbdpn_2026_all_states_pdf":
            html = [v for (s, c), v in reported.items() if c == code and "_html_" in s]
            assert html == [value]


def test_overlapping_database_writes_publish_complete_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import duckdb

    from dspopulations_us_birth_certificates.surveillance import build

    path = tmp_path / "surveillance.db"
    connect = duckdb.connect
    started = Barrier(2)
    paths = []

    def simultaneous_connect(staging_path):
        paths.append(staging_path)
        started.wait(timeout=10)
        return connect(staging_path)

    monkeypatch.setattr(build.duckdb, "connect", simultaneous_connect)
    profiles = pd.DataFrame(columns=list(build.PROFILE_COLUMNS))

    def publish(cases):
        estimates = schema.rows_to_estimates([_row(cases=cases)])
        build.write_database(
            path, {"estimates": estimates, "programme_profiles": profiles}
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(publish, [20, 30]))
    assert len(set(paths)) == 2
    with connect(str(path), read_only=True) as db:
        assert db.execute("SELECT cases FROM state_totals").fetchall() in (
            [(20,)],
            [(30,)],
        )
    assert list(tmp_path.iterdir()) == [path]


def test_database_publish_retries_a_windows_access_denial(tmp_path, monkeypatch):
    import duckdb

    from dspopulations_us_birth_certificates.surveillance import build

    class WindowsAccessDenied(PermissionError):
        winerror = 5

    path = tmp_path / "surveillance.db"
    replace = os.replace
    refused = False

    def refuse_first_publish(source, destination):
        nonlocal refused
        if Path(destination) == path and not refused:
            refused = True
            raise WindowsAccessDenied("Database is briefly in use")
        replace(source, destination)

    monkeypatch.setattr(os, "replace", refuse_first_publish)
    build.write_database(
        path,
        {
            "estimates": schema.rows_to_estimates([_row(cases=20)]),
            "programme_profiles": pd.DataFrame(columns=list(build.PROFILE_COLUMNS)),
        },
    )

    assert refused
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.execute("SELECT cases FROM state_totals").fetchall() == [(20,)]
    assert list(tmp_path.iterdir()) == [path]


def test_implied_births_ratio_and_denominator_check():
    from dspopulations_us_birth_certificates.surveillance import build

    wonder = _wonder(
        [("TX", 2018, 10000, "observed", 6), ("TX", 2019, 10000, "observed", 6)]
    )
    estimates = schema.rows_to_estimates(
        [
            # 30 cases at 15 per 10,000 imply 20,000 births: a fit.
            _row(source_id="fits", live_births=None),
            # 30 cases at 25 per 10,000 imply 12,000 births: 0.6 of 20,000.
            _row(source_id="short", live_births=None, prevalence_per_10000=25.0),
            # Printed births: the implied ratio is not computed.
            _row(source_id="printed"),
        ]
    )
    out = compare.compare_with_certificates(estimates, wonder).set_index("source_id")
    assert out.loc["fits", "implied_to_certificate_births"] == pytest.approx(1.0)
    assert out.loc["short", "implied_to_certificate_births"] == pytest.approx(0.6)
    assert pd.isna(out.loc["printed", "implied_to_certificate_births"])
    issues = build.denominator_checks(out.reset_index())
    assert [(i["source_id"], i["detail"]) for i in issues] == [
        ("short", "TX 2018-2019: 0.600")
    ]


def test_reconcile_counts_sums_annual_series_and_pairs_same_periods():
    rows = [
        _row(source_id="nbdpn_html_tx", cases=30),
        _row(source_id="nbdpn_pdf", cases=30),
        _row(source_id="state_pooled", cases=33),
        _row(source_id="state_annual", period_start=2018, period_end=2018, cases=14),
        _row(source_id="state_annual", period_start=2019, period_end=2019, cases=17),
        # A short annual series cannot cover 2018-2019.
        _row(source_id="partial", period_start=2019, period_end=2019, cases=17),
    ]
    estimates = schema.rows_to_estimates(
        [{**r, "live_births": None, "prevalence_per_10000": None} for r in rows]
    )
    releases = {"nbdpn_html_tx": "nbdpn_2026", "nbdpn_pdf": "nbdpn_2026"}
    out = compare.reconcile_counts(estimates, releases)
    pairs = {
        (r.reference_source_id, r.other_source_id, r.other_kind): r.difference
        for r in iter_rows(out)
    }
    assert pairs[("nbdpn_html_tx", "state_annual", "annual_sum")] == 1
    assert pairs[("state_pooled", "state_annual", "annual_sum")] == -2
    assert pairs[("nbdpn_html_tx", "state_pooled", "same_period")] == 3
    assert pairs[("nbdpn_pdf", "state_pooled", "same_period")] == 3
    # One release in two formats is not reconciled, and "partial" is skipped.
    assert ("nbdpn_html_tx", "nbdpn_pdf", "same_period") not in pairs
    assert not any(other == "partial" for _, other, _ in pairs)


def test_reconcile_counts_keeps_one_annual_total_per_year():
    # Some reports print a single year's total in both of their tables.
    rows = [
        _row(
            source_id="two_tables",
            table_id=table_id,
            period_start=year,
            period_end=year,
            cases=cases,
        )
        for year, cases in ((2018, 14), (2019, 17))
        for table_id in ("maternal_age", "race_ethnicity")
    ]
    rows.append(_row(source_id="pooled", cases=33))
    estimates = schema.rows_to_estimates(
        [{**r, "live_births": None, "prevalence_per_10000": None} for r in rows]
    )
    out = compare.reconcile_counts(estimates)
    sums = out[out["other_kind"] == "annual_sum"]
    assert list(zip(sums["other_source_id"], sums["other_cases"], strict=True)) == [
        ("two_tables", 31)
    ]
