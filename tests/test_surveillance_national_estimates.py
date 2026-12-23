# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the national Down syndrome surveillance estimates.

AI-assisted tests by Claude Code (Opus 5.5).

The tests make no network calls. Checks that read a source file skip when
the file is not in the gitignored cache.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from dspopulations_us_birth_certificates.surveillance.national_estimates import (
    BRIEF_SOURCE_ID,
    FAMILY,
    TRANSCRIBED_PATH,
    extract_brief,
    load_national_estimates,
    verify_transcribed,
)
from dspopulations_us_birth_certificates.surveillance.schema import (
    ESTIMATE_COLUMNS,
    KEY_COLUMNS,
    read_estimates_csv,
    rows_to_estimates,
    validate_estimates,
)
from dspopulations_us_birth_certificates.surveillance.sources import (
    load_manifest,
    sources_by_family,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "config" / "surveillance" / "sources"
MANIFEST = MANIFEST_DIR / "national-estimates.json"
RAW_ROOT = REPO_ROOT / "data" / "raw" / "surveillance"
TRANSCRIBED = REPO_ROOT / TRANSCRIBED_PATH
REFERENCE_CSV = REPO_ROOT / "data" / "us-births-nbdpn-trisomy21-2018-2022.csv"
REVIEW_JSON = REPO_ROOT / "data" / "reference-review-2025.json"

SOURCES = {s.source_id: s for s in sources_by_family(FAMILY, MANIFEST_DIR)}
BRIEF_PATH = SOURCES[BRIEF_SOURCE_ID].path(RAW_ROOT)
ALL_CACHED = all(s.path(RAW_ROOT).exists() for s in SOURCES.values())


@pytest.fixture(scope="module")
def transcribed() -> pd.DataFrame:
    return read_estimates_csv(TRANSCRIBED)


def _value(frame: pd.DataFrame, column: str, **match: object) -> Any:
    mask = pd.Series(True, index=frame.index)
    for key, wanted in match.items():
        mask &= frame[key] == wanted
    selected = frame.loc[mask, column]
    assert len(selected) == 1, match
    return selected.iloc[0]


def test_manifest_lists_hashed_https_sources() -> None:
    sources = load_manifest(MANIFEST)
    assert {s.source_id for s in sources} == {
        "nbdpn_2026_national_brief_pdf",
        "mai_2019_pmc",
        "stallings_2024_pmc",
    }
    for source in sources:
        assert source.family == FAMILY
        assert source.url.startswith("https://")
        assert len(source.sha256) == 64
        int(source.sha256, 16)
        assert source.bytes is not None and source.bytes > 0


def test_brief_hash_matches_the_reviewed_copy() -> None:
    review = json.loads(REVIEW_JSON.read_text(encoding="utf-8"))
    reviewed = {s["id"]: s for s in review["reviewed_sources"]}
    assert SOURCES[BRIEF_SOURCE_ID].sha256 == reviewed["cdc_nbdpn_2018_2022"]["sha256"]


def test_transcribed_rows_pass_schema_checks(transcribed: pd.DataFrame) -> None:
    assert tuple(transcribed.columns) == ESTIMATE_COLUMNS
    assert validate_estimates(transcribed) == []
    assert set(transcribed["source_id"]) <= set(SOURCES)
    assert set(transcribed["geography_code"]) == {"US"}
    assert set(transcribed["geography_level"]) == {"national"}
    assert set(transcribed["condition"]) == {"trisomy_21"}
    assert transcribed["source_page"].notna().all()
    assert transcribed["notes"].notna().all()
    assert transcribed["programme"].notna().all()
    assert transcribed["pregnancy_outcomes"].notna().all()


def test_each_period_has_both_adjusted_estimates(transcribed: pd.DataFrame) -> None:
    adjusted = transcribed[transcribed["prevalence_type"].str.startswith("adjusted_")]
    periods = adjusted.groupby(["period_start", "period_end"])["prevalence_type"]
    assert {k: set(v) for k, v in periods} == {
        (start, end): {"adjusted_maternal_race_ethnicity", "adjusted_maternal_age"}
        for start, end in ((1999, 2001), (2004, 2006), (2010, 2014), (2016, 2020))
    }


def test_later_articles_list_the_same_earlier_estimates(
    transcribed: pd.DataFrame,
) -> None:
    """Mai Table 3 and Stallings Tables 4-5 agree, and match Mai Table 2."""
    columns = ["prevalence_per_10000", "prevalence_ci_lower", "prevalence_ci_upper"]
    for kind in ("race_ethnicity", "maternal_age"):
        table_id = f"prior_periods_adjusted_{kind}"
        for start in (1999, 2004):
            mai = transcribed[
                (transcribed["source_id"] == "mai_2019_pmc")
                & (transcribed["table_id"] == table_id)
                & (transcribed["period_start"] == start)
            ][columns]
            stallings = transcribed[
                (transcribed["source_id"] == "stallings_2024_pmc")
                & (transcribed["table_id"] == table_id)
                & (transcribed["period_start"] == start)
            ][columns]
            assert mai.to_numpy().tolist() == stallings.to_numpy().tolist()
        own = transcribed[
            (transcribed["source_id"] == "mai_2019_pmc")
            & (transcribed["table_id"] == f"national_adjusted_{kind}")
        ][columns]
        listed = transcribed[
            (transcribed["source_id"] == "stallings_2024_pmc")
            & (transcribed["table_id"] == table_id)
            & (transcribed["period_start"] == 2010)
        ][columns]
        assert own.to_numpy().tolist() == listed.to_numpy().tolist()


def test_annual_cases_imply_plausible_us_births(transcribed: pd.DataFrame) -> None:
    rows = transcribed[transcribed["estimated_annual_cases"].notna()]
    assert len(rows) == 4
    implied = 10_000 * rows["estimated_annual_cases"] / rows["prevalence_per_10000"]
    assert implied.between(3_600_000, 4_000_000).all()
    assert (
        rows["estimated_annual_cases_ci_lower"] <= rows["estimated_annual_cases"]
    ).all()
    assert (
        rows["estimated_annual_cases"] <= rows["estimated_annual_cases_ci_upper"]
    ).all()


def test_strata_sum_to_no_more_than_the_total(transcribed: pd.DataFrame) -> None:
    for source_id in ("mai_2019_pmc", "stallings_2024_pmc"):
        rows = transcribed[transcribed["source_id"] == source_id]
        total = _value(rows, "cases", table_id="pooled_crude", stratum="all")
        for table_id in ("by_maternal_race_ethnicity", "by_maternal_age"):
            strata = rows[rows["table_id"] == table_id]
            if len(strata):
                assert 0.9 * total < strata["cases"].sum() <= total


def _write_source(tmp_path: Path, xml: str) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    manifest_dir = tmp_path / "manifests"
    path = raw_root / FAMILY / "synthetic.xml"
    path.parent.mkdir(parents=True)
    manifest_dir.mkdir()
    path.write_text(xml, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "family": FAMILY,
        "sources": [
            {
                "source_id": "synthetic_xml",
                "url": "https://example.org/synthetic.xml",
                "filename": "synthetic.xml",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        ],
    }
    (manifest_dir / "synthetic.json").write_text(json.dumps(manifest))
    return raw_root, manifest_dir


SYNTHETIC_JATS = """<article><body>
<table-wrap><label>TABLE 1</label>
<table><thead>
<tr><th rowspan="2">Defect</th><th colspan="2">Group A</th><th colspan="2">Total</th></tr>
<tr><th>Count</th><th>Rate (95% CI)</th><th>Count</th><th>Rate (95% CI)</th></tr>
</thead><tbody>
<tr><td>Adjusted for X</td><td/><td/><td/><td/></tr>
<tr><td>Trisomy 21 (Down syndrome)</td><td>10</td><td>1.00 (0.48&#8211;1.84)</td>
<td>1,200</td><td>12.00 (11.33&#8211;12.70)</td></tr>
<tr><td>Adjusted for Y</td><td/><td/><td/><td/></tr>
<tr><td>Trisomy 21 (Down syndrome)</td><td>20</td><td>2.00 (1.22&#8211;3.09)</td>
<td>30</td><td>3.00 (2.02&#8211;4.28)</td></tr>
</tbody></table>
<table-wrap-foot><p>Total live births = 1,000,000.</p></table-wrap-foot>
</table-wrap>
<table-wrap><label>TABLE 2</label>
<table><thead>
<tr><th>Defect</th><th>Group A<break/>Count<break/>Rate (95% CI)</th>
<th>Total<break/>Count<break/>Rate (95% CI)</th></tr>
</thead><tbody>
<tr><td rowspan="2">Trisomy 21 (Down syndrome)</td><td>40</td><td>70</td></tr>
<tr><td>4.00 (2.86, 5.45)</td><td>7.00 (5.46, 8.84)</td></tr>
</tbody></table>
</table-wrap></body></article>"""


def _synthetic_rows(index: int = 1, **changes: object) -> pd.DataFrame:
    base = {
        "source_id": "synthetic_xml",
        "geography_level": "national",
        "geography_code": "US",
        "period_start": 2000,
        "period_end": 2000,
        "condition": "trisomy_21",
        "stratum_type": "total",
        "stratum": "all",
        "prevalence_type": "crude",
    }
    rows: list[dict[str, object]] = [
        {
            **base,
            "table_id": "x_total",
            "cases": 1200,
            "live_births": 1_000_000,
            "prevalence_per_10000": 12.0,
            "prevalence_ci_lower": 11.33,
            "prevalence_ci_upper": 12.7,
            "source_page": 'Table 1, section "Adjusted for X", column "Total"',
        },
        {
            **base,
            "table_id": "y_group_a",
            "cases": 20,
            "prevalence_per_10000": 2.0,
            "prevalence_ci_lower": 1.22,
            "prevalence_ci_upper": 3.09,
            "source_page": 'Table 1, section "Adjusted for Y", column "Group A"',
        },
        {
            **base,
            "table_id": "spanned_group_a",
            "cases": 40,
            "prevalence_per_10000": 4.0,
            "prevalence_ci_lower": 2.86,
            "prevalence_ci_upper": 5.45,
            "source_page": 'Table 2, column "Group A"',
        },
    ]
    rows[index].update(changes)
    return rows_to_estimates(rows)


def test_row_spans_end_on_time_after_a_short_row() -> None:
    from xml.etree import ElementTree as ET

    from dspopulations_us_birth_certificates.surveillance.national_estimates import (
        _expand_rows,
    )

    table = ET.fromstring(
        "<tbody>"
        '<tr><td>A</td><td>B</td><td rowspan="3">C</td></tr>'
        "<tr><td>A1</td></tr>"
        "<tr><td>A2</td><td>B2</td></tr>"
        "<tr><td>A3</td><td>B3</td><td>X3</td></tr>"
        "</tbody>"
    )
    assert _expand_rows(list(table)) == [
        ["A", "B", "C"],
        ["A1", "", "C"],
        ["A2", "B2", "C"],
        ["A3", "B3", "X3"],
    ]


def test_verify_finds_values_across_spans(tmp_path: Path) -> None:
    raw_root, manifest_dir = _write_source(tmp_path, SYNTHETIC_JATS)
    check = verify_transcribed(
        _synthetic_rows(), raw_root=raw_root, manifest_dir=manifest_dir
    )
    assert check.ok, check.problems
    assert check.checked_rows == 3
    assert check.skipped_sources == ()


@pytest.mark.parametrize(
    ("index", "changes", "expected"),
    [
        # A value from the other section of the same table.
        (1, {"prevalence_per_10000": 1.0}, "prevalence_per_10000=1.0 not found"),
        # Values from the other column group of the same row.
        (1, {"cases": 30}, "cases=30 not found"),
        (2, {"cases": 70}, "cases=70 not found"),
        (2, {"prevalence_ci_upper": 8.84}, "prevalence_ci_upper=8.84 not found"),
        (0, {"live_births": 999}, "live_births=999 not found"),
        (1, {"source_page": 'Table 1, section "Adjusted for Z"'}, "not found"),
        (1, {"source_page": 'Table 1, column "Group B"'}, "no column matches"),
        (1, {"source_page": "Table 3"}, "Table 3 not found"),
        (1, {"source_page": "Figure 1"}, "Unrecognised source_page"),
    ],
)
def test_verify_reports_misplaced_values(
    tmp_path: Path, index: int, changes: dict[str, object], expected: str
) -> None:
    raw_root, manifest_dir = _write_source(tmp_path, SYNTHETIC_JATS)
    check = verify_transcribed(
        _synthetic_rows(index, **changes), raw_root=raw_root, manifest_dir=manifest_dir
    )
    assert len(check.problems) == 1, check.problems
    assert expected in check.problems[0]


def test_verify_skips_uncached_and_rejects_changed_files(tmp_path: Path) -> None:
    raw_root, manifest_dir = _write_source(tmp_path, SYNTHETIC_JATS)
    (raw_root / FAMILY / "synthetic.xml").write_text("<article/>", encoding="utf-8")
    changed = verify_transcribed(
        _synthetic_rows(), raw_root=raw_root, manifest_dir=manifest_dir
    )
    assert "hash differs" in changed.problems[0]
    (raw_root / FAMILY / "synthetic.xml").unlink()
    missing = verify_transcribed(
        _synthetic_rows(), raw_root=raw_root, manifest_dir=manifest_dir
    )
    assert missing.ok
    assert missing.skipped_sources == ("synthetic_xml",)
    assert missing.checked_rows == 0


def test_load_requires_the_cached_brief(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_surveillance_database.py"):
        load_national_estimates(
            raw_root=tmp_path, manifest_dir=MANIFEST_DIR, transcribed_path=TRANSCRIBED
        )


@pytest.mark.skipif(
    not all(
        SOURCES[s].path(RAW_ROOT).exists()
        for s in ("mai_2019_pmc", "stallings_2024_pmc")
    ),
    reason="PMC manuscripts are not cached",
)
def test_transcribed_values_appear_in_cached_sources(transcribed: pd.DataFrame) -> None:
    check = verify_transcribed(
        transcribed, raw_root=RAW_ROOT, manifest_dir=MANIFEST_DIR
    )
    assert check.ok, check.problems
    assert check.checked_rows == len(transcribed)


@pytest.mark.skipif(not BRIEF_PATH.exists(), reason="data brief PDF is not cached")
def test_brief_extraction_matches_the_earlier_manual_extraction() -> None:
    brief = extract_brief(BRIEF_PATH)
    assert validate_estimates(brief) == []
    assert len(brief) == 17
    check = verify_transcribed(brief, raw_root=RAW_ROOT, manifest_dir=MANIFEST_DIR)
    assert check.ok, check.problems

    reference = pd.read_csv(REFERENCE_CSV)
    pooled_ref = reference[reference["estimate_type"] == "pooled_period"].iloc[0]
    pooled = brief[brief["table_id"] == "pooled_crude"].iloc[0]
    assert pooled["prevalence_per_10000"] == pooled_ref["prevalence_per_10000"]
    assert pooled["prevalence_ci_lower"] == pooled_ref["ci95_lower"]
    assert pooled["prevalence_ci_upper"] == pooled_ref["ci95_upper"]
    assert pooled["estimated_annual_cases"] == pooled_ref["estimated_us_annual_cases"]
    assert pooled["estimated_annual_cases_ci_lower"] == pooled_ref["cases_ci95_lower"]
    assert pooled["estimated_annual_cases_ci_upper"] == pooled_ref["cases_ci95_upper"]
    assert pooled["live_births"] == 4_231_701

    annual_ref = reference[reference["estimate_type"] == "annual"]
    annual = brief[brief["table_id"] == "annual"]
    assert dict(
        zip(annual["period_start"], annual["prevalence_per_10000"], strict=True)
    ) == dict(
        zip(annual_ref["period_start"], annual_ref["prevalence_per_10000"], strict=True)
    )

    ages = brief[brief["table_id"] == "by_maternal_age"]
    assert dict(zip(ages["stratum"], ages["prevalence_per_10000"], strict=True)) == {
        "lt20": 8.0,
        "20_24": 6.8,
        "25_29": 7.1,
        "30_34": 12.1,
        "35_39": 36.8,
        "ge40": 117.9,
    }
    race = brief[brief["table_id"] == "by_maternal_race_ethnicity"]
    assert dict(zip(race["stratum"], race["prevalence_per_10000"], strict=True)) == {
        "nh_white": 12.5,
        "nh_black": 13.2,
        "hispanic": 18.1,
        "nh_api": 10.6,
        "nh_aian": 16.6,
    }


@pytest.mark.skipif(not ALL_CACHED, reason="national estimate sources are not cached")
def test_load_national_estimates_combines_all_sources() -> None:
    frame = load_national_estimates(
        raw_root=RAW_ROOT, manifest_dir=MANIFEST_DIR, transcribed_path=TRANSCRIBED
    )
    assert validate_estimates(frame) == []
    assert not frame.duplicated(subset=list(KEY_COLUMNS)).any()
    assert set(frame["source_id"]) == set(SOURCES)
    assert len(frame) == 17 + len(read_estimates_csv(TRANSCRIBED))
