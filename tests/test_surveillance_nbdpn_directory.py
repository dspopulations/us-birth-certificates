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
import pdfplumber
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
            width = 6.0 * len(token)
            words.append(nd.Word(text=token, x0=x, top=top, font=font, x1=x + width))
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


def test_column_fields_reads_colon_set_in_value_font():
    # The 2012 and 2013 reports set the colon after a label in the value font.
    lines = [
        _line(51, 90, ("Program status", LABEL), (": Currently collecting", REGULAR)),
        _line(51, 99, ("Start year", LABEL), (":1985", REGULAR)),
    ]
    assert nd.column_fields(lines) == [
        ("programstatus", "Currently collecting"),
        ("startyear", "1985"),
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


def test_outcome_flags_and_limits():
    text = (
        "Livebirths (>=20 weeks), Fetal deaths - stillbirths, spontaneous "
        "abortions, etc. (20 weeks gestation and greater), Elective "
        "terminations (All gestational ages)"
    )
    fetal, terminations, notes = nd.outcome_flags(text)
    assert (fetal, terminations, notes) == (True, True, [])
    assert nd.outcome_limits(text) == {
        "live_birth_limits": ">=20 weeks",
        "fetal_death_limits": "20 weeks gestation and greater",
        "termination_limits": "All gestational ages",
    }


def test_outcome_limits_are_missing_without_text():
    assert nd.outcome_limits(None) == dict.fromkeys(nd.LIMIT_COLUMNS.values())


def test_outcome_flags_text_without_outcome_type_is_unknown():
    # Montana's 2014 and 2015 profiles print only a limit.
    fetal, terminations, notes = nd.outcome_flags("All gestational ages")
    assert (fetal, terminations) == (None, None)
    assert notes == ["Pregnancy outcome names no outcome type: All gestational ages"]


def test_open_limit_is_closed_before_the_next_outcome_type():
    # Rhode Island in the 2013 report: the live-birth limit has no ")".
    text = (
        "Live Births (All gestational ages and birth weights, Fetal deaths - "
        "stillbirths, spontaneous abortions, etc. (20 weeks gestation and "
        "greater), Elective Terminations (20 weeks gestation and greater)"
    )
    assert nd.outcome_flags(text)[:2] == (True, True)
    assert nd.outcome_limits(text) == {
        "live_birth_limits": "All gestational ages and birth weights",
        "fetal_death_limits": "20 weeks gestation and greater",
        "termination_limits": "20 weeks gestation and greater",
    }


def test_open_limit_repair_leaves_balanced_and_trailing_text_alone():
    balanced = "Livebirths (All gestational ages, Fetal deaths excluded)"
    assert nd.pregnancy_outcome_parts(balanced) == {
        "live_births": "All gestational ages, Fetal deaths excluded"
    }
    # A limit cut off at the end has no later outcome type to close it.
    trailing = "Livebirths (All gestational ages), Elective terminations (Prenatally"
    assert nd.pregnancy_outcome_parts(trailing) == {
        "live_births": "All gestational ages",
        "terminations": "Prenatally",
    }


def test_fetal_death_marker_accepts_bracketed_subtypes():
    # Delaware in the 2013 report.
    text = (
        "Live Births (any gestation), Fetal deaths - (stillbirths, spontaneous "
        "abortions, etc. (20 weeks gestation and greater)"
    )
    assert nd.outcome_limits(text)["fetal_death_limits"] == (
        "20 weeks gestation and greater"
    )


def test_other_pregnancy_losses_with_elective_losses_count_as_terminations():
    # Massachusetts in the 2014 report.
    text = (
        "Livebirths (All gestational ages and birth weights), Fetal deaths - "
        "stillbirths, spontaneous abortions, etc. (>=20 wks gestation or >=350 "
        "grams), Other pregnancy losses (elective or spontaneous, all gestational "
        "ages and weights)"
    )
    assert nd.outcome_flags(text)[:2] == (True, True)
    assert nd.outcome_limits(text)["termination_limits"] == (
        "Combined with other losses: elective or spontaneous, all gestational "
        "ages and weights"
    )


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
    assert notes == [
        "Fetal deaths are recorded for earlier pregnancies, not the current child"
    ]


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
    assert nd.outcome_limits(text)["termination_limits"] == (
        "Combined with other losses: elective terminations at any gestational "
        "age, spontaneous losses < 20 weeks and < 350 grams"
    )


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
    assert row["live_birth_limits"] == "All gestational ages and birth weights"
    assert row["fetal_death_limits"] == "20 weeks gestation and greater"
    assert row["termination_limits"] is None
    notes = row["notes"].split(nd.NOTE_SEPARATOR)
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


def test_profile_row_marks_starred_profiles():
    profile = nd.ProfilePage(
        page=120,
        heading="California*",
        programme="California Birth Defects Monitoring Program*",
        fields=(("programstatus", "Currently collecting data"),),
    )
    row = nd.profile_row("nbdpn_2022_state_data_pdf", profile)
    assert row is not None
    assert row["geography_code"] == "CA"
    assert row["programme"] == "California Birth Defects Monitoring Program"
    assert row["notes"] == "Profile marked * (last updated 2019)"


def test_profile_row_star_alone_is_no_programme():
    profile = nd.ProfilePage(
        page=125,
        heading="District of Columbia*",
        programme="*",
        fields=(("programstatus", "No surveillance program"),),
    )
    assert nd.profile_row("nbdpn_2022_state_data_pdf", profile) is None


def test_profile_row_maps_atlanta_programme_under_georgia_heading():
    # The 2014 and 2015 reports head the Atlanta profile "Georgia".
    profile = nd.ProfilePage(
        page=128,
        heading="Georgia",
        programme="Metropolitan Atlanta Congenital Defects Program (MACDP)",
        fields=(("programstatus", "Currently collecting data"),),
    )
    row = nd.profile_row("nbdpn_2014_state_data_pdf", profile)
    assert row is not None
    assert row["geography_code"] == "GA-MACDP"


def test_area_code_reads_older_heading_forms():
    assert nd.area_code("US Department of Defense") == "DOD"
    assert nd.area_code("Texas*") == "TX"


@pytest.mark.parametrize(
    "line",
    [
        "STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DIRECTORY S123",
        "S124 STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DATA",
        "STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DATA S120",
    ],
)
def test_running_headers_of_each_report(line):
    assert nd._RUNNING_HEADER.match(line)


@pytest.mark.parametrize(
    "line",
    [
        "Birth Defects Research 111: S1-S180 (2019)",
        "Birth Defects Research (Part A) 94:S1-S169 (2012)",
        "Birth Defects Research (Part A) 97: S1-S172 (2013)",
    ],
)
def test_running_footers_of_each_report(line):
    assert nd._RUNNING_FOOTER.match(line)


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


def _shared_pages() -> list[tuple[int, list[nd.Word], float]]:
    """Two pages in the 2012-2013 layout: Arizona, then Arkansas across both."""
    first: list[nd.Word] = []
    first += _line(
        168, 27, ("STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DIRECTORY", REGULAR)
    )
    first += _line(285, 52, ("Arizona", BOLD))
    first += _line(200, 62, ("Arizona Birth Defects Monitoring Program", ITALIC))
    first += _line(51, 90, ("Program status", LABEL), (": Active", REGULAR))
    first += _line(51, 99, ("Pregnancy outcome", LABEL), (": Live Births", REGULAR))
    first += _line(324, 90, ("Contacts", BOLD))
    first += _line(324, 99, ("Coding", LABEL), (": BPA", REGULAR))
    first += _line(282, 400, ("Arkansas", BOLD))
    first += _line(200, 410, ("Arkansas Reproductive Health Monitoring System", ITALIC))
    first += _line(51, 440, ("Program status", LABEL), (": Active", REGULAR))
    first += _line(51, 449, ("Pregnancy outcome", LABEL), (": Live Births,", REGULAR))
    first += _line(
        354, 758, ("Birth Defects Research (Part A) 94:S1-S169 (2012)", REGULAR)
    )
    second: list[nd.Word] = []
    second += _line(51, 60, ("Fetal deaths (20 weeks)", REGULAR))
    second += _line(324, 60, ("Coding", LABEL), (": ICD-9", REGULAR))
    return [(123, first, 612.0), (124, second, 612.0)]


def test_shared_page_profiles_split_at_centred_headings():
    profiles = nd.shared_page_profiles(_shared_pages())
    assert [(p.page, p.heading) for p in profiles] == [
        (123, "Arizona"),
        (123, "Arkansas"),
    ]
    arizona, arkansas = profiles
    assert arizona.programme == "Arizona Birth Defects Monitoring Program"
    assert arizona.get("Pregnancy outcome:") == "Live Births"
    assert arizona.get("Coding:") == "BPA"
    # A bold line in the right column is not an area heading.
    assert arkansas.programme == "Arkansas Reproductive Health Monitoring System"
    # The profile continues on the next page, left column first.
    assert arkansas.get("Pregnancy outcome:") == "Live Births, Fetal deaths (20 weeks)"
    assert arkansas.get("Coding:") == "ICD-9"


def test_shared_page_rows_keeps_one_row_for_a_repeated_profile():
    def virginia(page: int) -> nd.ProfilePage:
        return nd.ProfilePage(
            page=page,
            heading="Virginia",
            programme="Virginia Congenital Anomalies Reporting And Education System",
            fields=(("startyear", "1985"),),
        )

    rows = nd.shared_page_rows(
        "nbdpn_2013_state_data_pdf", [virginia(167), virginia(168)]
    )
    assert len(rows) == 1
    assert rows[0]["source_page"] == 167
    assert rows[0]["notes"] == nd.REPEATED_PROFILES[("nbdpn_2013_state_data_pdf", 168)]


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


# Programme rows, then expected flags for areas whose printed text needed care.
ARCHIVE_DIRECTORIES = {
    "nbdpn_2012_state_data_pdf": (50, {}),
    "nbdpn_2013_state_data_pdf": (50, {"RI": (True, True), "DE": (True, False)}),
    "nbdpn_2014_state_data_pdf": (50, {"MD": (True, True), "MA": (True, True)}),
    "nbdpn_2015_state_data_pdf": (50, {}),
    "nbdpn_2016_state_data_pdf": (49, {}),
    "nbdpn_2022_state_data_pdf": (50, {"WV": (True, False)}),
}


@pytest.mark.parametrize("source_id", sorted(ARCHIVE_DIRECTORIES))
def test_cached_archive_directories(source_id):
    path = _cached("nbdpn_archive_pdf", source_id)
    frame = nd.parse_directory(path, source_id)
    count, flags = ARCHIVE_DIRECTORIES[source_id]
    assert len(frame) == count
    assert frame["geography_code"].is_unique
    assert {"GA", "GA-MACDP", "DOD", "PR"} <= set(frame["geography_code"])
    assert not frame["programme"].str.contains("*", regex=False).any()
    rows = frame.set_index("geography_code")
    for code, expected in flags.items():
        row = rows.loc[code]
        assert (
            bool(row["includes_fetal_deaths"]),
            bool(row["includes_terminations"]),
        ) == expected
    if source_id == "nbdpn_2013_state_data_pdf":
        assert rows.loc["VA", "source_page"] == 167
        assert "printed again on page 168" in rows.loc["VA", "notes"]
    if source_id == "nbdpn_2022_state_data_pdf":
        assert frame["notes"].str.contains("last updated 2019", na=False).any()


def test_cached_2017_page_without_heading():
    path = _cached("nbdpn_state_pdf", "nbdpn_2017_supplement_pdf")
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[144]
        profile = nd.profile_from_words(nd.page_words(page), 145, float(page.width))
    assert profile is not None
    assert profile.heading == ""
    row = nd.profile_row("nbdpn_2017_supplement_pdf", profile)
    assert row is not None
    assert row["geography_code"] == "IA"
    assert row["ascertainment"] == "active"
