# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the NBDPN programme directory parser.

AI-assisted module by Claude Code (Opus 5.5).

Most tests build small synthetic pages, so they need no PDFs. Tests that
read a cached source skip when the file is absent.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates.surveillance import nbdpn_directory as nd
from dspopulations_us_birth_certificates.surveillance.schema import PROGRAMME_COLUMNS
from dspopulations_us_birth_certificates.surveillance.sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    sources_by_family,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

REGULAR = "ABCDEF+TimesNewRomanPSMT"
LABEL = "TimesNewRomanPS-BoldItalicMT"
BOLD = "TimesNewRomanPS-BoldMT"
ITALIC = "XWIDDO+TimesNewRomanPS-ItalicMT"


def _line(x0: float, top: float, *parts: tuple[str, str]) -> list[nd.Word]:
    """Lay out words left to right; each part is (text, font)."""
    words = []
    x = x0
    for text, font in parts:
        for token in text.split():
            words.append(nd.Word(text=token, x0=x, top=top, font=font))
            x += 6.0 * len(token) + 3.0
    return words


def _synthetic_page() -> list[nd.Word]:
    words: list[nd.Word] = []
    words += _line(
        186, 28, ("STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DIRECTORY", REGULAR)
    )
    words += _line(524, 28, ("S141", REGULAR))
    words += _line(294, 53, ("Illinois", BOLD))
    words += _line(213, 63, ("Adverse Pregnancy Outcomes Reporting System", ITALIC))
    words += _line(
        50, 90, ("Program status:", LABEL), ("Currently collecting data", REGULAR)
    )
    words += _line(50, 99, ("Start year:", LABEL), ("1986", REGULAR))
    words += _line(50, 108, ("Case Definition", LABEL))
    words += _line(
        50, 117, ("Pregna ncy outcome:", LABEL), ("Livebirths, Fetal", REGULAR)
    )
    words += _line(50, 126, ("deaths - stillbirths (20 weeks", REGULAR))
    words += _line(50, 135, ("gestation and greater)", REGULAR))
    words += _line(50, 144, ("Surveillance Methods", LABEL))
    words += _line(50, 153, ("Case ascertainment:", LABEL), ("Passive case-", REGULAR))
    words += _line(50, 162, ("finding with case confirmation", REGULAR))
    # Right column: same tops as the left column, starting at x = 324.
    words += _line(324, 90, ("Data analysis software:", LABEL), ("SAS", REGULAR))
    words += _line(324, 99, ("Contacts", LABEL))
    words += _line(324, 108, ("Phone:", LABEL), ("555-0100", REGULAR), ("Fax:", LABEL))
    words += _line(186, 757, ("Birth Defects Research 111: S1-S180 (2019)", REGULAR))
    return words


def test_label_key_ignores_spaces_case_and_colon():
    assert nd.label_key("Pregna ncy outcome:") == "pregnancyoutcome"
    assert nd.label_key("S tart year:") == "startyear"


def test_column_fields_finds_labels_by_font_and_ends_at_headings():
    lines = [
        _line(50, 10, ("Age:", LABEL), ("Up to one", REGULAR)),
        _line(50, 19, ("year after delivery", REGULAR)),
        _line(50, 28, ("Surveillance Methods", LABEL)),
        _line(50, 37, ("stray text after a heading", REGULAR)),
        _line(50, 46, ("Phone:", LABEL), ("555-0100", REGULAR), ("Fax:", LABEL)),
    ]
    fields = nd.column_fields(lines)
    assert fields == [
        ("age", "Up to one year after delivery"),
        ("phone", "555-0100"),
        ("fax", ""),
    ]


def test_column_fields_keeps_colons_inside_values():
    lines = [_line(50, 10, ("Web site:", LABEL), ("https://example.org/a", REGULAR))]
    assert nd.column_fields(lines) == [("website", "https://example.org/a")]


def test_profile_from_words_reads_heading_and_both_columns():
    profile = nd.profile_from_words(_synthetic_page(), page=141)
    assert profile is not None
    assert profile.heading == "Illinois"
    assert profile.programme == "Adverse Pregnancy Outcomes Reporting System"
    assert profile.get("Start year:") == "1986"
    assert profile.get("pregnancyoutcome") == (
        "Livebirths, Fetal deaths - stillbirths (20 weeks gestation and greater)"
    )
    # A word hyphenated at a line break is rejoined.
    assert profile.get("caseascertainment") == (
        "Passive case-finding with case confirmation"
    )
    # Right-column text does not leak into left-column fields.
    assert profile.get("dataanalysissoftware") == "SAS"
    assert "SAS" not in (profile.get("programstatus") or "")
    # Running header and journal footer are dropped.
    assert all("Research" not in value for _, value in profile.fields)


def test_profile_from_words_returns_none_without_labels():
    words = _line(200, 300, ("PROGRAM DIRECTORY", BOLD))
    assert nd.profile_from_words(words, page=125) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Active Case Finding", "active"),
        ("Passive case-finding with case confirmation", "passive_with_confirmation"),
        (
            "Passive case-finding with limited case confirmation",
            "passive_with_confirmation",
        ),
        (
            "Passive case ascertainment with active case confirmation",
            "passive_with_confirmation",
        ),
        (
            "Passive case-finding without case confirmation",
            "passive_without_confirmation",
        ),
        (
            "Passive case-finding without chart abstraction case validation",
            "passive_without_confirmation",
        ),
        ("Active Case Finding, Population-based, includes entire state", "active"),
        (
            "Combination of active and passive case ascertainment; population-based",
            "mixed",
        ),
        (
            "combination of active & passive, Population-based, with annual audits",
            "mixed",
        ),
        (
            "Passive case-finding with case confirmation, Passive case-finding "
            "without case confirmation",
            "mixed",
        ),
        (
            "Passive case-finding with case confirmation, FL has one CDC funded "
            "cooperative agreement which use active case ascertainment",
            "passive_with_confirmation",
        ),
        ("Population-based", None),
        ("Will be determined prior to program's initiation.", None),
        (None, None),
    ],
)
def test_ascertainment_category(text, expected):
    assert nd.ascertainment_category(text) == expected


def test_outcome_flags_records_limits():
    text = (
        "Livebirths (>=20 weeks), Fetal deaths - stillbirths, spontaneous "
        "abortions, etc. (20 weeks gestation and greater), Elective "
        "terminations (All gestational ages)"
    )
    fetal, terminations, notes = nd.outcome_flags(text)
    assert fetal is True
    assert terminations is True
    assert notes == [
        "Live births: >=20 weeks",
        "Fetal deaths: 20 weeks gestation and greater",
        "Elective terminations: All gestational ages",
    ]


def test_outcome_flags_live_births_only():
    fetal, terminations, notes = nd.outcome_flags(
        "Livebirths (All gestational ages and birth weights)"
    )
    assert (fetal, terminations, notes) == (False, False, [])


def test_previous_pregnancy_losses_do_not_count_for_current_delivery():
    fetal, terminations, notes = nd.outcome_flags(
        "Livebirths (All gestational ages), Fetal deaths - stillbirths, spontaneous "
        "abortions, etc. (We only capture if mom had a past stillbirth or spontaneous "
        "abortion, not for the current child.)"
    )
    assert (fetal, terminations) == (False, False)
    assert any("not for the current child" in note for note in notes)


def test_outcome_flags_missing_text_is_unknown():
    assert nd.outcome_flags(None) == (None, None, [])


def test_outcome_flags_ignores_words_inside_brackets():
    # "fetal death" inside the live-birth limit is not an outcome type.
    fetal, terminations, _ = nd.outcome_flags(
        "Livebirths (only if no fetal death certificate was filed)"
    )
    assert (fetal, terminations) == (False, False)


def test_outcome_flags_unspecified_non_live_births_count_as_terminations():
    text = (
        "Livebirths (All gestational ages and birth weights), Fetal deaths - "
        "stillbirths, spontaneous abortions, etc. (>= 20 weeks gestation or "
        ">= 350 grams), Unspecified non-live births (elective terminations at "
        "any gestational age, spontaneous losses < 20 weeks and < 350 grams)"
    )
    parts = nd.pregnancy_outcome_parts(text)
    assert set(parts) == {"live_births", "fetal_deaths", "unspecified_non_live_births"}
    fetal, terminations, _ = nd.outcome_flags(text)
    assert (fetal, terminations) == (True, True)


def test_outcome_flags_notes_missing_limit():
    _, _, notes = nd.outcome_flags(
        "Livebirths (All gestational ages and birth weights), Fetal deaths - "
        "stillbirths, spontaneous abortions, etc."
    )
    assert notes == ["Fetal deaths: no gestational age printed"]


def test_conditions_notes_flags_dated_down_syndrome_coverage():
    notes = nd.conditions_notes(
        "Selected birth defects - anencephaly, spina bifida, and Down syndrome "
        "until 2009, then all significant birth defects"
    )
    assert len(notes) == 1
    assert notes[0].startswith("Down syndrome coverage changed over time")
    assert "until 2009" in notes[0]


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("47 major structural birth defects", "Outcomes covered names structural"),
        (
            "Selected major birth defects based on ICD-10-CM code list",
            "Outcomes covered is a selected list",
        ),
        ("Major birth defects", "Outcomes covered does not name"),
    ],
)
def test_conditions_notes_flags_lists_without_down_syndrome(text, start):
    notes = nd.conditions_notes(text)
    assert len(notes) == 1
    assert notes[0].startswith(start)


@pytest.mark.parametrize(
    "text",
    [
        "All major structural and genetic birth defects",
        "NBDPN core, recommended, and extended birth defects",
        "ICD-10 Codes Q00–Q07, Q90–Q99",
        "neural tube defects, trisomy 13, 18 and 21, Turner syndrome",
        None,
    ],
)
def test_conditions_notes_accepts_lists_that_include_down_syndrome(text):
    assert nd.conditions_notes(text) == []


@pytest.mark.parametrize(
    ("heading", "code"),
    [
        (
            "Centers for Disease Control and Prevention (Metropolitan Atlanta "
            "Congenital Defects Program)",
            "GA-MACDP",
        ),
        ("Centers for Disease Control and Prevention", "GA-MACDP"),
        ("Georgia (Metropolitan Atlanta Congenital Defects Program)", "GA-MACDP"),
        ("Georgia", "GA"),
        ("Department of Defense", "DOD"),
        ("Wiscon sin", "WI"),
        ("District of Columbia", "DC"),
    ],
)
def test_area_code(heading, code):
    assert nd.area_code(heading) == code


def test_area_code_rejects_unknown_area():
    with pytest.raises(KeyError):
        nd.area_code("Atlantis")


def _profile(**fields: str) -> nd.ProfilePage:
    return nd.ProfilePage(
        page=150,
        heading="Maryland",
        programme="Maryland Birth Defects Reporting and Information System (BDRIS)",
        fields=tuple((nd.label_key(k), v) for k, v in fields.items()),
    )


def test_profile_row_has_programme_columns_and_notes():
    profile = _profile(
        programstatus="Currently collecting data",
        startyear="1983",
        populationcoveredannually="75,000",
        statewide="Yes",
        outcomescovered="Selected birth defects and Down syndrome until 2009",
        pregnancyoutcome=(
            "Livebirths (All gestational ages and birth weights), Fetal deaths - "
            "stillbirths, spontaneous abortions, etc. (20 weeks gestation and "
            "greater)"
        ),
        age="Newborn",
        caseascertainment="Passive case-finding with case confirmation",
    )
    row = nd.profile_row("nbdpn_2019_supplement_pdf", profile)
    assert row is not None
    assert set(row) == set(PROGRAMME_COLUMNS)
    assert row["geography_code"] == "MD"
    assert row["geography_name"] == "Maryland"
    assert row["year_started"] == 1983
    assert row["ascertainment"] == "passive_with_confirmation"
    assert row["includes_fetal_deaths"] is True
    assert row["includes_terminations"] is False
    assert row["case_age_limit"] == "Newborn"
    assert row["source_page"] == 150
    notes = row["notes"].split(nd.NOTE_SEPARATOR)
    assert "Fetal deaths: 20 weeks gestation and greater" in notes
    assert any("until 2009" in note for note in notes)


def test_profile_row_notes_status_scope_and_start_year_text():
    profile = _profile(
        programstatus="Interested in developing a surveillance program",
        statewide="No, three central counties",
        startyear="1986 (active), 1991 (passive)",
        age="N/A",
    )
    row = nd.profile_row("nbdpn_2024_data_directory_pdf", profile)
    assert row is not None
    assert row["year_started"] == 1986
    assert row["case_age_limit"] is None
    assert row["includes_fetal_deaths"] is None
    notes = row["notes"].split(nd.NOTE_SEPARATOR)
    assert notes == [
        "Program status: Interested in developing a surveillance program",
        "Statewide: No, three central counties",
        "Start year printed as: 1986 (active), 1991 (passive)",
    ]


def test_profile_row_skips_area_without_programme():
    profile = nd.ProfilePage(
        page=140,
        heading="Idaho",
        programme="",
        fields=(("programstatus", "No surveillance program"),),
    )
    assert nd.profile_row("nbdpn_2024_data_directory_pdf", profile) is None


def test_profile_row_uses_heading_override():
    profile = nd.ProfilePage(
        page=145,
        heading="",
        programme="",
        fields=(("caseascertainment", "Active Case Finding"),),
    )
    row = nd.profile_row("nbdpn_2017_supplement_pdf", profile)
    assert row is not None
    assert row["geography_code"] == "IA"
    assert row["notes"].startswith("Page has no heading")


STATE_DIRECTORY_TEXT = """2026 NBDPN Program Directory
NBDPN Programs Directory
Alaska
Program: The Alaska Birth Defects Registry (ABDR)
Year Started: 2007
Primary Contact: A Person
Email: a.person@example.org
Phone: 555-0100
Kansas
Program: Kansas Birth Defects
Program (KBDP)
Year: N/A
Primary Contact: B Person
Email: b.person@example.org
Phone! 555-0101"""


def test_parse_state_directory_text_keeps_name_and_year_only():
    rows = nd.parse_state_directory_text([(2, STATE_DIRECTORY_TEXT)])
    assert [r["geography_code"] for r in rows] == ["AK", "KS"]
    assert rows[0]["programme"] == "The Alaska Birth Defects Registry (ABDR)"
    assert rows[0]["year_started"] == 2007
    assert rows[1]["programme"] == "Kansas Birth Defects Program (KBDP)"
    assert rows[1]["year_started"] is None
    assert all(r["source_page"] == 2 for r in rows)
    frame = nd.rows_to_programmes(rows)
    assert not frame.astype(str).apply(lambda c: c.str.contains("@")).any().any()
    assert not frame.astype(str).apply(lambda c: c.str.contains("Person")).any().any()


def test_rows_to_programmes_types_and_order():
    frame = nd.rows_to_programmes(
        [{"source_id": "s", "geography_code": "MD", "includes_terminations": True}]
    )
    assert tuple(frame.columns) == PROGRAMME_COLUMNS
    assert str(frame["year_started"].dtype) == "Int64"
    assert str(frame["includes_terminations"].dtype) == "boolean"
    assert str(frame["notes"].dtype) == "string"
    empty = nd.rows_to_programmes([])
    assert tuple(empty.columns) == PROGRAMME_COLUMNS
    assert empty.empty


def test_rows_to_programmes_rejects_unknown_columns():
    with pytest.raises(ValueError, match="Unexpected"):
        nd.rows_to_programmes([{"source_id": "s", "contact_email": "x"}])


def test_parse_directory_without_directory_pages_returns_no_rows(tmp_path):
    frame = nd.parse_directory(tmp_path / "unused.pdf", "nbdpn_2026_all_states_pdf")
    assert frame.empty
    assert tuple(frame.columns) == PROGRAMME_COLUMNS


def test_parse_directory_rejects_unknown_source(tmp_path):
    with pytest.raises(KeyError):
        nd.parse_directory(tmp_path / "unused.pdf", "not_a_source")


def _cached(family: str, source_id: str) -> Path:
    sources = sources_by_family(family, REPO_ROOT / DEFAULT_MANIFEST_DIR)
    source = next(s for s in sources if s.source_id == source_id)
    path = source.path(REPO_ROOT / DEFAULT_RAW_ROOT)
    if not path.exists():
        pytest.skip(f"{source_id} is not cached at {path}")
    return path


def test_cached_2026_state_directory():
    path = _cached("nbdpn_directory", nd.STATE_DIRECTORY_SOURCE)
    frame = nd.parse_directory(path, nd.STATE_DIRECTORY_SOURCE)
    assert len(frame) == 37
    assert frame["geography_code"].is_unique
    illinois = frame.set_index("geography_code").loc["IL"]
    assert (
        illinois["programme"] == "Adverse Pregnancy Outcomes Reporting System (APORS)"
    )
    assert illinois["year_started"] == 1989
    assert frame["surveillance_method"].isna().all()
    assert not frame.astype(str).apply(lambda c: c.str.contains("@")).any().any()


# Areas with data tables in the January 2024 tables, pages 7-124.
TABLE_AREAS_2024 = {
    "AK", "AZ", "AR", "CA", "CO", "DE", "FL", "GA-MACDP", "HI", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MO", "NV", "NH",
    "NJ", "NM", "NY", "NC", "OK", "OR", "PR", "RI", "SC", "TN", "TX", "UT",
    "VT", "VA", "WV", "DOD", "WA",
}  # fmt: skip


def test_cached_2024_directory_covers_table_areas():
    path = _cached("nbdpn_state_pdf", "nbdpn_2024_data_directory_pdf")
    frame = nd.parse_directory(path, "nbdpn_2024_data_directory_pdf")
    assert len(frame) == 50
    assert TABLE_AREAS_2024 <= set(frame["geography_code"])
    rows = frame.set_index("geography_code")

    macdp = rows.loc["GA-MACDP"]
    assert macdp["source_page"] == 131
    assert macdp["year_started"] == 1967
    assert macdp["ascertainment"] == "active"
    assert bool(macdp["includes_fetal_deaths"]) and bool(macdp["includes_terminations"])
    assert (
        macdp["conditions_covered"] == "All major structural and genetic birth defects"
    )
    assert macdp["case_age_limit"] == "Before 6 years of age"

    illinois = rows.loc["IL"]
    assert illinois["source_page"] == 141
    assert illinois["ascertainment"] == "passive_with_confirmation"
    assert bool(illinois["includes_fetal_deaths"])
    assert not bool(illinois["includes_terminations"])
    assert illinois["case_age_limit"] == "Up to 2 years after delivery"
    assert pd.isna(illinois["conditions_covered"])

    assert "Down syndrome until 2009" in rows.loc["MD", "notes"]


def test_cached_2017_page_without_heading():
    path = _cached("nbdpn_state_pdf", "nbdpn_2017_supplement_pdf")
    profile = nd.read_profile_page(path, 145)
    assert profile is not None
    assert profile.heading == ""
    row = nd.profile_row("nbdpn_2017_supplement_pdf", profile)
    assert row is not None
    assert row["geography_code"] == "IA"
    assert row["ascertainment"] == "active"
