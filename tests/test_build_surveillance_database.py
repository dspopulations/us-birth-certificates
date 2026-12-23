"""Tests for the surveillance build, from manifest to written tables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.surveillance import (
    build,
    nbdpn_directory,
    nbdpn_pdf,
    schema,
)

from .script_loading import load_script

SCRIPT = load_script("build_surveillance_database")
SOURCE_ID = "test_report_pdf"
ISSUE = {
    "source_id": SOURCE_ID,
    "check": "no_condition_row",
    "detail": "TX 2018-2022 trisomy_21: no row in the maternal_age table, page 4",
}


@pytest.fixture
def arguments(tmp_path: Path, monkeypatch) -> list[str]:
    """Arguments for one source whose parser gives one row and one issue."""

    def parse_state_tables(path: Path, source_id: str, *, issues) -> pd.DataFrame:
        issues.append(ISSUE)
        return schema.rows_to_estimates(
            [
                {
                    "source_id": source_id,
                    "table_id": "race_ethnicity",
                    "geography_level": "state",
                    "geography_code": "TX",
                    "geography_name": "Texas",
                    "period_start": 2018,
                    "period_end": 2022,
                    "condition": schema.CONDITION_TRISOMY_21,
                    "stratum_type": "total",
                    "stratum": "all",
                    "cases": 3000,
                    "cases_suppressed": False,
                    "live_births": 2_000_000,
                    "prevalence_per_10000": 15.0,
                    "prevalence_type": "crude",
                }
            ]
        )

    monkeypatch.setattr(nbdpn_pdf, "parse_state_tables", parse_state_tables)
    monkeypatch.setattr(
        nbdpn_directory, "parse_directory", lambda path, source_id: pd.DataFrame()
    )
    report = tmp_path / "raw" / "nbdpn_state_pdf" / "report.pdf"
    report.parent.mkdir(parents=True)
    report.write_bytes(b"report")
    manifest = {
        "schema_version": 1,
        "family": "nbdpn_state_pdf",
        "sources": [
            {
                "source_id": SOURCE_ID,
                "url": "https://example.org/report.pdf",
                "filename": report.name,
                "sha256": hashlib.sha256(b"report").hexdigest(),
            }
        ],
    }
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "report.json").write_text(json.dumps(manifest))
    (tmp_path / "outcomes.csv").write_text(
        ",".join(build.REPORTED_OUTCOME_COLUMNS) + "\n"
    )
    (tmp_path / "wonder.csv").write_text(
        "state,year,births,ds_cp,ds_cp_status\n"
        + "".join(f"Texas,{year},400000,200,observed\n" for year in range(2018, 2023))
    )
    return [
        "--no-download",
        *("--manifest-dir", str(tmp_path / "manifests")),
        *("--raw-root", str(tmp_path / "raw")),
        *("--output-dir", str(tmp_path / "out")),
        *("--known-issues", str(tmp_path / "known.csv")),
        *("--reported-outcomes", str(tmp_path / "outcomes.csv")),
        *("--wonder-state-year", str(tmp_path / "wonder.csv")),
    ]


def test_a_new_parser_issue_is_written_and_fails_the_build(
    arguments: list[str], tmp_path: Path
):
    assert SCRIPT.main(arguments) == 1
    issues = pd.read_csv(tmp_path / "out" / "validation-issues.csv")
    assert issues[["source_id", "check", "detail"]].to_dict("records") == [ISSUE]
    assert list(issues["status"]) == ["new"]
    assert SCRIPT.main([*arguments, "--allow-new-issues", "--no-database"]) == 0


def test_a_reviewed_issue_passes_and_every_table_is_written(
    arguments: list[str], tmp_path: Path
):
    known = pd.DataFrame([ISSUE | {"explanation": "Checked against the report."}])
    known.to_csv(tmp_path / "known.csv", index=False)
    assert SCRIPT.main(arguments) == 0
    out = tmp_path / "out"
    tracked = build.DEFAULT_OUTPUT_DIR
    root = Path(__file__).resolve().parents[1]
    assert {p.name for p in out.glob("*.csv")} == {
        p.name for p in (root / tracked).glob("*.csv")
    }
    comparison = pd.read_csv(out / "state-certificate-comparison.csv").iloc[0]
    assert comparison["certificate_live_births"] == 2_000_000
    # 5 per 10,000 on certificates and 15 per 10,000 in surveillance.
    assert comparison["certificate_to_surveillance"] == pytest.approx(1 / 3, abs=1e-3)
    with duckdb.connect(str(out / build.DATABASE_NAME), read_only=True) as connection:
        assert connection.execute("select cases from state_totals").fetchall() == [
            (3000,)
        ]


def test_no_download_stops_when_a_source_is_not_cached(
    arguments: list[str], tmp_path: Path, capsys
):
    (tmp_path / "raw" / "nbdpn_state_pdf" / "report.pdf").unlink()
    assert SCRIPT.main(arguments) == 2
    assert SOURCE_ID in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("order", [["dir_a", "dir_b"], ["dir_b", "dir_a"]])
def test_profile_choice_does_not_depend_on_row_order_for_equal_dates(order: list[str]):
    programmes = pd.DataFrame(
        [
            dict.fromkeys(schema.PROGRAMME_COLUMNS)
            | {
                "source_id": source_id,
                "geography_code": "TX",
                "programme": "P",
                "pregnancy_outcomes": "live births",
            }
            for source_id in order
        ]
    )
    sources = pd.DataFrame(
        [
            {"source_id": "dir_a", "release": "a", "published": "2024-01"},
            {"source_id": "dir_b", "release": "b", "published": "2024-01"},
            {"source_id": "tables", "release": "t", "published": "2026-09"},
        ]
    )
    estimates = pd.DataFrame({"source_id": ["tables"], "geography_code": ["TX"]})
    out = build.programme_profiles(estimates, programmes, sources)
    assert list(out["profile_source_id"]) == ["dir_b"]
