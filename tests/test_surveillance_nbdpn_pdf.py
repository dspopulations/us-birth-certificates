# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the NBDPN state-table PDF parser.

AI-assisted module by Claude Code (Opus 5.5).

Most tests build small synthetic pages from word positions, so they need no
PDFs. Tests that read a cached report skip when the file is absent.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates.surveillance import build
from dspopulations_us_birth_certificates.surveillance import nbdpn_pdf as m
from dspopulations_us_birth_certificates.surveillance.schema import validate_estimates
from dspopulations_us_birth_certificates.surveillance.sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    sources_by_family,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHAR_WIDTH = 4.5


def _words(top: float, *items: tuple[str, float]) -> list[dict[str, object]]:
    """Word dicts on one line; each item is ``(text, x0)``."""
    return [
        {
            "text": text,
            "x0": x0,
            "x1": x0 + CHAR_WIDTH * len(text),
            "top": top,
            "bottom": top + 8.0,
        }
        for text, x0 in items
    ]


def _text(top: float, text: str, x0: float = 40.0) -> list[dict[str, object]]:
    """Words of ``text`` laid out from ``x0`` with one space between them."""
    items: list[tuple[str, float]] = []
    x = x0
    for word in text.split():
        items.append((word, x))
        x += CHAR_WIDTH * (len(word) + 1)
    return _words(top, *items)


def _lines(*groups: Iterable[dict[str, object]]) -> list[m.Line]:
    return m.lines_from_words([word for group in groups for word in group])


def _page(
    number: int,
    *groups: Iterable[dict[str, object]],
    rules: Sequence[m.Rule] = (),
    vertical_rules: Sequence[m.VerticalRule] = (),
) -> m.PageLayout:
    return m.PageLayout(
        number=number,
        lines=tuple(_lines(*groups)),
        rules=tuple(rules),
        vertical_rules=tuple(vertical_rules),
    )


def _glyph_word(text: str, x0: float, step: float, top: float) -> m.Word:
    """A word whose characters start ``step`` apart and have no width."""
    glyphs = tuple(
        m.Glyph(char, x0 + i * step, x0 + i * step + 4.0) for i, char in enumerate(text)
    )
    return m.Word(text, glyphs[0].x0, glyphs[-1].x1, top, top + 8.0, glyphs)


def _char(text: str, x0: float, x1: float, top: float = 100.0) -> dict[str, object]:
    return {
        "text": text,
        "x0": x0,
        "x1": x1,
        "top": top,
        "bottom": top + 8.0,
        "size": 8.0,
    }


# ---------------------------------------------------------------------------
# Characters to lines


def test_chars_to_lines_splits_words_at_spaces_and_gaps():
    chars = [
        _char("A", 10, 15),
        _char("b", 15, 20),
        _char(" ", 20, 22),
        _char("c", 22, 27),
        _char("d", 31, 36),  # a 4pt gap starts a word
        _char("x", 40, 45, top=101.5),  # within the line tolerance
        _char("y", 10, 15, top=120),
    ]
    lines = m.chars_to_lines(chars)
    assert [line.text for line in lines] == ["Ab c d x", "y"]


def test_chars_to_lines_drops_characters_drawn_twice():
    chars = [_char("B", 10, 15), _char("B", 10.2, 15.2), _char("o", 15, 20)]
    chars.append(_char("o", 15.1, 20.1))
    assert [line.text for line in m.chars_to_lines(chars)] == ["Bo"]


def test_chars_to_lines_builds_words_from_zero_width_characters():
    # The January 2024 report gives characters no width; letters advance
    # about 4pt and a space about 10pt.
    chars = [_char(c, x, x) for c, x in [("a", 10), ("b", 14), ("c", 18), ("d", 40)]]
    words = m.chars_to_lines(chars)[0].words
    assert [w.text for w in words] == ["abc", "d"]
    assert words[0].x1 == pytest.approx(18 + 4.0)
    assert [g.x0 for g in words[0].glyphs] == [10, 14, 18]


def test_chars_to_lines_decodes_font_codes():
    # The 2022 release names every character by its font code.
    codes = [(55, 10), (85, 14), (76, 18), (3, 21), (21, 24), (20, 28)]
    chars = [_char(f"(cid:{code})", x, x + 4) for code, x in codes]
    assert [line.text for line in m.chars_to_lines(chars)] == ["Tri 21"]


# ---------------------------------------------------------------------------
# Labels and column headings


@pytest.mark.parametrize(
    ("label", "table_id", "key"),
    [
        ("White, Non-Hispanic", m.TABLE_RACE_ETHNICITY, "nh_white"),
        ("Black, Non-Hispanic", m.TABLE_RACE_ETHNICITY, "nh_black"),
        ("Hispanic", m.TABLE_RACE_ETHNICITY, "hispanic"),
        ("Hispanic, Non-Hispanic", m.TABLE_RACE_ETHNICITY, "hispanic"),
        (
            "Asian or Pacific Islander, Non-Hispanic",
            m.TABLE_RACE_ETHNICITY,
            "nh_api",
        ),
        (
            "American Indian or Alaska Native, Non-Hispanic",
            m.TABLE_RACE_ETHNICITY,
            "nh_aian",
        ),
        ("Total**", m.TABLE_RACE_ETHNICITY, "all"),
        ("Notes", m.TABLE_RACE_ETHNICITY, "notes"),
        ("Less than 35 years", m.TABLE_MATERNAL_AGE, "lt35"),
        ("<35", m.TABLE_MATERNAL_AGE, "lt35"),
        ("35 of more years", m.TABLE_MATERNAL_AGE, "ge35"),
        ("35 or more", m.TABLE_MATERNAL_AGE, "ge35"),
        ("35+", m.TABLE_MATERNAL_AGE, "ge35"),
        ("Total *", m.TABLE_MATERNAL_AGE, "all"),
        ("Non-Hispanic Black or African", m.TABLE_RACE_ETHNICITY, "nh_black"),
        ("American Indian or Alaskan Native", m.TABLE_RACE_ETHNICITY, "nh_aian"),
        ("35 and greater", m.TABLE_MATERNAL_AGE, "ge35"),
        ("Less than 35 years old", m.TABLE_MATERNAL_AGE, "lt35"),
        ("35 years old or older", m.TABLE_MATERNAL_AGE, "ge35"),
        ("35", m.TABLE_MATERNAL_AGE, "lt35"),
    ],
)
def test_column_key(label, table_id, key):
    assert m.column_key(label, table_id) == key


def test_column_key_rejects_unknown_heading():
    with pytest.raises(ValueError, match="Unknown"):
        m.column_key("Other", m.TABLE_RACE_ETHNICITY)


def test_labels_are_cleaned_and_matched_without_symbols():
    assert m.clean_label("Trisomy 21 ( Down  syndrome )") == (
        "Trisomy 21 (Down syndrome)"
    )
    assert m.label_symbols("Total live births §") == "§"
    assert m.label_symbols("Turner syndrome†") == "†"
    assert m.condition_for_label("Trisomy 21 (Down syndrome)*") == "trisomy_21"
    assert m.condition_for_label("Trisomy 13") is None
    assert m.condition_for_label("Down syndrome (Trisomy 21)") == "trisomy_21"


def _race_header() -> tuple[m.Line, list[m.Line]]:
    stacked = _lines(_words(88, ("Asian/Pacific", 340), ("Indian/Alaska", 388)))
    header = _lines(
        _words(
            100,
            ("Defect", 40),
            ("White", 200),
            ("Black", 250),
            ("Hispanic", 300),
            ("Islander", 350),
            ("Native", 400),
            ("Total*", 450),
            ("Notes", 500),
        )
    )[0]
    return header, stacked


def test_build_columns_reads_stacked_race_headings():
    header, stacked = _race_header()
    columns = m.build_columns(header, stacked, m.TABLE_RACE_ETHNICITY)
    assert [c.key for c in columns] == [
        "nh_white",
        "nh_black",
        "hispanic",
        "nh_api",
        "nh_aian",
        "all",
        "notes",
    ]
    assert columns[3].label == "Asian/Pacific Islander"
    assert columns[4].label == "Indian/Alaska Native"
    # The stacked heading reaches further left than the heading line.
    assert columns[3].left == 340
    assert m.label_boundary(columns) == pytest.approx(197)


def test_build_columns_joins_close_words_into_one_heading():
    header = _lines(
        _text(100, "Defect"),
        _text(100, "Less than 35", 200),
        _text(100, "35 or more", 300),
        _text(100, "Total", 400),
    )[0]
    columns = m.build_columns(header, [], m.TABLE_MATERNAL_AGE)
    assert [(c.key, c.label) for c in columns] == [
        ("lt35", "Less than 35"),
        ("ge35", "35 or more"),
        ("all", "Total"),
    ]


def test_build_columns_splits_a_word_that_spans_two_columns():
    # "Pacific" and "Indian" print so close that they read as one word.
    header = _lines(
        _words(
            100,
            ("Defect", 40),
            ("White", 200),
            ("Black", 250),
            ("Hispanic", 300),
            ("Islander", 350),
            ("Alaska", 400),
            ("Total", 450),
        )
    )[0]
    pacific = _glyph_word("Pacific", 356, 4.0, 88)
    indian = _glyph_word("Indian", 400, 4.0, 88)
    glyphs = pacific.glyphs + indian.glyphs
    merged = m.Word("PacificIndian", 356, indian.x1, 88, 96, glyphs)
    columns = m.build_columns(header, [m.Line((merged,))], m.TABLE_RACE_ETHNICITY)
    assert columns[3].label == "Pacific Islander"
    assert columns[4].label == "Indian Alaska"


def test_build_columns_allows_a_subset_of_race_groups():
    # Puerto Rico prints only the Hispanic and total columns.
    header = _lines(_words(100, ("Defect", 40), ("Hispanic", 300), ("Total", 450)))[0]
    columns = m.build_columns(header, [], m.TABLE_RACE_ETHNICITY)
    assert [c.key for c in columns] == ["hispanic", "all"]


# Cell edges and headings of a 2012 race table, where heading words in
# neighbouring columns print closer together than words in one heading.
EDGES_2012 = [55.0, 193.0, 250.0, 307.0, 364.0, 421.0, 479.0, 536.0, 557.0]


def _race_header_2012(top: float = 125.0) -> tuple[m.Line, list[m.Line]]:
    pacific = _glyph_word("Pacific", 395.9, 3.6, top - 8.6)
    indian = _glyph_word("Indian", 421.9, 3.8, top - 8.6)
    merged = m.Word(
        "PacificIndian",
        395.9,
        indian.x1,
        top - 8.6,
        top,
        pacific.glyphs + indian.glyphs,
    )
    upper = _lines(_words(top - 17, ("Non-", 250.6), ("American", 421.9)))[0]
    middle = _lines(
        _words(
            top - 8.6,
            ("Non-", 193.4),
            ("Hispanic", 250.6),
            ("Black", 282.8),
            ("Asian", 364.8),
            ("or", 386.4),
            ("or", 446.6),
        )
    )[0]
    middle = m.Line(tuple(sorted([*middle.words, merged], key=lambda w: w.x0)))
    header = _lines(
        _words(
            top,
            ("Defect", 55.2),
            ("Hispanic", 193.4),
            ("White", 225.7),
            ("or", 250.6),
            ("African", 260.1),
            ("Hispanic", 307.7),
            ("Islander", 364.8),
            ("Alaskan", 421.9),
            ("Native", 451.9),
            ("Total**", 479.0),
            ("Notes", 536.2),
        )
    )[0]
    return header, [upper, middle]


def test_build_columns_uses_drawn_cell_edges():
    header, stacked = _race_header_2012()
    with pytest.raises(ValueError):
        m.build_columns(header, stacked, m.TABLE_RACE_ETHNICITY)
    columns = m.build_columns(header, stacked, m.TABLE_RACE_ETHNICITY, edges=EDGES_2012)
    assert [(c.key, c.label) for c in columns] == [
        ("nh_white", "Non-Hispanic White"),
        ("nh_black", "Non-Hispanic Black or African"),
        ("hispanic", "Hispanic"),
        ("nh_api", "Asian or Pacific Islander"),
        ("nh_aian", "American Indian or Alaskan Native"),
        ("all", "Total**"),
        ("notes", "Notes"),
    ]
    assert (columns[0].x0, columns[0].x1) == (193.0, 250.0)


def _cell_edge_rules(
    xs: Sequence[float], tops: Sequence[float]
) -> list[m.VerticalRule]:
    return [m.VerticalRule(x, top, top + 18) for x in xs for top in tops]


def test_column_edges_needs_repeated_and_separate_edges():
    header = _lines(_text(125, "Defect"))[0]
    rules = [*_cell_edge_rules(EDGES_2012, (134, 169)), m.VerticalRule(300, 10, 120)]
    assert m._column_edges(_page(1, rules=[], vertical_rules=rules), header) == (
        pytest.approx(EDGES_2012)
    )
    doubled = [*rules, *_cell_edge_rules([198.0], (134, 169))]
    assert m._column_edges(_page(1, vertical_rules=doubled), header) == []


def test_build_columns_allows_an_age_table_with_only_a_total():
    header = _lines(_words(100, ("Defect", 40), ("Total**", 300), ("Notes", 400)))[0]
    columns = m.build_columns(header, [], m.TABLE_MATERNAL_AGE)
    assert [c.key for c in columns] == ["all", "notes"]


def test_build_columns_rejects_incomplete_age_table():
    header = _lines(
        _text(100, "Defect"), _text(100, "Less than 35", 200), _text(100, "Total", 400)
    )[0]
    with pytest.raises(ValueError, match="Unexpected maternal_age columns"):
        m.build_columns(header, [], m.TABLE_MATERNAL_AGE)


# ---------------------------------------------------------------------------
# Rows


def test_group_records_joins_rate_lines_wrapped_labels_and_raised_marks():
    header, stacked = _race_header()
    columns = m.build_columns(header, stacked, m.TABLE_RACE_ETHNICITY)
    body = _lines(
        _text(120, "Trisomy 21 (Down"),
        _words(
            120,
            ("100", 205),
            ("20", 255),
            ("<6", 305),
            ("7", 355),
            ("0", 405),
            ("130", 452),
            ("1", 505),
        ),
        _words(
            130,
            ("10.1", 203),
            ("12.0", 253),
            ("8.0", 353),
            ("0.0", 403),
            ("11.5", 450),
        ),
        _text(140, "syndrome)"),
        _words(150, ("§", 110)),
        _text(156, "Total live births"),
        _words(156, ("99000", 200), ("113000", 450)),
    )
    records: list[m.Record] = []
    m.group_records(body, columns, _page(5), records)
    assert [r.label for r in records] == [
        "Trisomy 21 (Down syndrome)",
        "Total live births §",
    ]
    trisomy = records[0]
    assert trisomy.counts["hispanic"] == ["<6"]
    assert trisomy.counts["notes"] == ["1"]
    assert "hispanic" not in trisomy.rates
    assert trisomy.rates["nh_api"] == ["8.0"]
    assert records[1].counts["all"] == ["113000"]
    assert all(r.page == 5 for r in records)


def test_group_records_splits_a_label_that_runs_into_its_count():
    columns = [
        m.Column("lt35", "Less than 35", 176.0, 200.0),
        m.Column("ge35", "35 or more", 230.0, 260.0),
        m.Column("all", "Total", 290.0, 310.0),
    ]
    label = _glyph_word("arteriosus)6", 132.4, 3.9, 120)
    # Put the last glyph at the column's left edge, as printed in 2024.
    glyphs = (*label.glyphs[:-1], m.Glyph("6", 176.2, 180.2))
    label = m.Word(label.text, label.x0, 180.2, 120, 128, glyphs)
    words = [
        m.Word("Common", 40, 70, 120, 128),
        label,
        m.Word("2", 233, 237, 120, 128),
        m.Word("8", 290, 294, 120, 128),
    ]
    records: list[m.Record] = []
    m.group_records([m.Line(tuple(words))], columns, _page(1), records)
    assert records[0].label == "Common arteriosus)"
    assert records[0].counts == {"lt35": ["6"], "ge35": ["2"], "all": ["8"]}


def _age_columns() -> list[m.Column]:
    stacked = _lines(_text(90, "Less than 35", 200), _text(90, "35 of more", 300))
    header = _lines(
        _words(100, ("Defect", 40), ("years", 215), ("years", 310)),
        _words(100, ("Total", 400), ("*", 425)),
    )[0]
    return m.build_columns(header, stacked, m.TABLE_MATERNAL_AGE)


def _inline_values(top: float, *cells: tuple[str, str, float]):
    items: list[tuple[str, float]] = []
    for count, rate, x0 in cells:
        items.append((count, x0))
        if rate:
            items.append((rate, x0 + CHAR_WIDTH * (len(count) + 1)))
    return _words(top, *items)


def test_group_records_uses_row_boxes_for_inline_values():
    columns = _age_columns()
    assert [c.label for c in columns] == [
        "Less than 35 years",
        "35 of more years",
        "Total *",
    ]
    rules = [m.Rule(y, 30, 450) for y in (112, 142, 165)]
    body = _lines(
        _text(115, "Trisomy 21 (Down"),
        _inline_values(
            125, ("94", "(7.4)", 205), ("121", "(30.3)", 300), ("222", "(13.3)", 400)
        ),
        _text(135, "syndrome)"),
        _text(150, "Total live births"),
        _inline_values(150, ("127235", "", 200), ("39995", "", 300)),
        _inline_values(150, ("167250", "", 400)),
    )
    records: list[m.Record] = []
    m.group_records(body, columns, _page(3, rules=rules), records)
    assert [r.label for r in records] == [
        "Trisomy 21 (Down syndrome)",
        "Total live births",
    ]
    assert records[0].counts["lt35"] == ["94", "(7.4)"]
    cell = m.parse_cell(records[0].counts["ge35"], [])
    assert (cell.cases, cell.rate) == (121, 30.3)


def test_group_records_continues_a_row_on_the_next_page():
    columns = _age_columns()
    records: list[m.Record] = []
    first = _lines(
        _text(115, "Common truncus"),
        _inline_values(125, ("5", "(1.0)", 205), ("1", "(0.5)", 300)),
        _inline_values(125, ("6", "(0.9)", 400)),
    )
    m.group_records(first, columns, _page(7, rules=[m.Rule(112, 30, 450)]), records)
    second = _lines(
        _text(60, "(truncus arteriosus)"),
        _text(80, "Trisomy 21"),
        _inline_values(80, ("4", "(0.8)", 205), ("3", "(1.5)", 300)),
        _inline_values(80, ("7", "(1.1)", 400)),
    )
    m.group_records(second, columns, _page(8, rules=[m.Rule(72, 30, 450)]), records)
    assert [r.label for r in records] == [
        "Common truncus (truncus arteriosus)",
        "Trisomy 21",
    ]
    assert records[1].page == 8


def test_group_records_without_boxes_joins_labels_to_the_nearest_row():
    columns = _age_columns()
    body = _lines(
        _text(115, "Trisomy 18"),
        _inline_values(115, ("4", "(0.8)", 205), ("3", "(1.5)", 300)),
        _inline_values(115, ("7", "(1.1)", 400)),
        _text(135, "Trisomy 21 (Down"),
        _inline_values(145, ("94", "(7.4)", 205), ("121", "(30.3)", 300)),
        _inline_values(145, ("222", "(13.3)", 400)),
    )
    records: list[m.Record] = []
    m.group_records(body, columns, _page(1), records)
    assert [r.label for r in records] == ["Trisomy 18", "Trisomy 21 (Down"]


# ---------------------------------------------------------------------------
# Cells


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("12", (12, False, None)),
        ("1,234", (1234, False, None)),
        ("<6", (None, True, 5)),
        ("< 5", (None, True, 4)),
        ("<10", (None, True, 9)),
        (m.COMPLEMENTARY_SUPPRESSION, (None, True, None)),
        (".", (None, False, None)),
        ("*", (None, True, None)),
    ],
)
def test_parse_count(token, expected):
    assert m.parse_count(token)[:3] == expected


def test_parse_count_notes_complementary_suppression():
    assert "another column" in m.parse_count(m.COMPLEMENTARY_SUPPRESSION)[3]


def test_parse_count_rejects_text():
    with pytest.raises(ValueError, match="Cannot read count"):
        m.parse_count("n/a")


@pytest.mark.parametrize(
    ("token", "expected"),
    [("13.3", 13.3), ("(7.4)", 7.4), (".9", 0.9), ("0", 0.0), (".", None)],
)
def test_parse_rate(token, expected):
    assert m.parse_rate(token) == expected


def test_parse_rate_placeholders_and_errors():
    assert m.parse_rate("(†)") is None
    assert m.parse_rate(None) is None
    with pytest.raises(ValueError, match="Cannot read rate"):
        m.parse_rate("1.2.3")


@pytest.mark.parametrize(
    ("counts", "rates", "expected"),
    [
        (["94", "(7.4)"], [], (94, False, None, 7.4)),
        (["<6", "(†)"], [], (None, True, 5, None)),
        (["<5"], [], (None, True, 4, None)),
        (["857"], ["12.8"], (857, False, None, 12.8)),
        (["0"], ["."], (0, False, None, None)),
        (["127235"], [], (127235, False, None, None)),
    ],
)
def test_parse_cell(counts, rates, expected):
    cell = m.parse_cell(counts, rates)
    assert (cell.cases, cell.suppressed, cell.upper_bound, cell.rate) == expected


# ---------------------------------------------------------------------------
# Notes and headings


def test_parse_notes_reads_numbered_symbol_and_general_items():
    lines = _lines(
        _text(10, "Notes"),
        _text(20, "1. Data for this condition begin in 2012."),
        _text(30, "*- Data for totals include unknown"),
        _text(40, "and/or other."),
        _text(50, "General comments"),
        _text(60, "- Data for conditions include live births only."),
        _text(70, "Birth Defects Research 109: S1-S182 (2017)"),
    )
    assert m.parse_notes(lines) == [
        m.NoteItem("notes", "1", "Data for this condition begin in 2012."),
        m.NoteItem("notes", "*", "Data for totals include unknown and/or other."),
        m.NoteItem("general", "", "Data for conditions include live births only."),
    ]


def test_heading_period_reads_single_and_truncated_years():
    heading = "Birth Defects Counts and Prevalence {} (Prevalence per 10,000)"
    assert m._heading_period(heading.format("2016 - 2020"), None) == (2016, 2020, "")
    assert m._heading_period(heading.format("2012"), (2010, 2014)) == (2012, 2012, "")
    start, end, note = m._heading_period(heading.format("2012 - 20"), (2012, 2016))
    assert (start, end) == (2012, 2016)
    assert "'2012 - 20'" in note
    with pytest.raises(ValueError, match="end year"):
        m._heading_period(heading.format("2012 - 19"), (2012, 2016))


# ---------------------------------------------------------------------------
# Whole reports


def _supplement_pages() -> list[m.PageLayout]:
    """A directory page, a race table page and an age table page."""
    directory = _page(
        1,
        _text(30, "Birth Defects Surveillance Data, United States, 2016-2020"),
        _text(60, "Arizona"),
        _text(70, "Arizona Birth Defects Monitoring Program (ABDMP)"),
        _text(80, "Purpose: Surveillance and research."),
    )
    header, stacked = _race_header()
    race = _page(
        2,
        _text(28, "STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DATA S6"),
        _text(50, "Arizona"),
        _text(60, "Birth Defects Counts and Prevalence 2016 - 2020"),
        _text(75, "Maternal Race/Ethnicity"),
        [w for line in stacked for w in _line_dicts(line)],
        _line_dicts(header),
        _text(120, "Trisomy 21 (Down"),
        _words(
            120,
            ("100", 205),
            ("20", 255),
            ("60", 305),
            ("<5", 355),
            ("0", 405),
            ("190", 452),
            ("1", 505),
        ),
        _words(
            130,
            ("10.0", 203),
            ("8.0", 253),
            ("12.0", 303),
            ("0.0", 403),
            ("10.0", 450),
        ),
        _text(140, "syndrome)"),
        _text(156, "Total live births"),
        _words(
            156,
            ("100,000", 200),
            ("25,000", 250),
            ("50,000", 300),
            ("8,000", 350),
            ("2,000", 400),
            ("190,000", 450),
            ("2", 505),
        ),
        _text(400, "Birth Defects Research 112: S1-S180 (2019)"),
    )
    age = _page(
        3,
        _text(50, "Arizona"),
        _text(60, "Birth Defects Counts and Prevalence 2016 - 2020"),
        _text(75, "Maternal Age"),
        _text(100, "Defect"),
        _text(100, "Less than 35", 200),
        _text(100, "35 or more", 300),
        _text(100, "Total*", 400),
        _text(120, "Trisomy 21 (Down syndrome)"),
        _words(120, ("120", 205), ("70", 305), ("190", 405)),
        _words(130, ("7.5", 203), ("23.3", 303), ("10.0", 403)),
        _text(140, "Total live births"),
        _words(140, ("160,000", 200), ("30,000", 300), ("190,000", 400)),
        _text(160, "Notes"),
        _text(170, "1. Data for this condition are provisional."),
        _text(180, "2. Total live births include unknown sex."),
        _text(190, "* Data for totals include unknown and/or other."),
        _text(200, "General comments"),
        _text(210, "- Data for conditions include live births only."),
    )
    return [directory, race, age]


def _line_dicts(line: m.Line) -> list[dict[str, object]]:
    return [
        {"text": w.text, "x0": w.x0, "x1": w.x1, "top": w.top, "bottom": w.bottom}
        for w in line.words
    ]


def test_parse_pages_reads_a_supplement_programme():
    frame = m.parse_pages(_supplement_pages(), "test_source")
    assert validate_estimates(frame) == []
    assert len(frame) == 9
    assert set(frame["programme"]) == {
        "Arizona Birth Defects Monitoring Program (ABDMP)"
    }
    assert set(frame["geography_code"]) == {"AZ"}
    assert set(frame["condition_label"]) == {"Trisomy 21 (Down syndrome)"}
    rows = frame.set_index(["table_id", "stratum"])

    api = rows.loc[("race_ethnicity", "nh_api")]
    assert pd.isna(api["cases"])
    assert bool(api["cases_suppressed"])
    assert api["cases_upper_bound"] == 4
    assert api["live_births"] == 8000
    assert pd.isna(api["prevalence_per_10000"])
    assert api["notes"].startswith("Count printed as '<5'.")

    total = rows.loc[("race_ethnicity", "all")]
    assert (total["cases"], total["live_births"]) == (190, 190000)
    assert total["prevalence_per_10000"] == 10.0
    assert total["source_page"] == "2"
    assert total["stratum_label"] == "Total"
    assert total["notes"].split(" | ") == [
        "Note 1: Data for this condition are provisional.",
        "Live births note 2: Total live births include unknown sex.",
        "* Data for totals include unknown and/or other.",
        "Data for conditions include live births only.",
        "Suppressed counts print as '<5'; this programme's table prints no "
        "suppression rule.",
    ]

    age = rows.loc[("maternal_age", "ge35")]
    assert (age["cases"], age["live_births"], age["prevalence_per_10000"]) == (
        70,
        30000,
        23.3,
    )
    assert age["stratum_type"] == "maternal_age"
    assert (age["period_start"], age["period_end"]) == (2016, 2020)
    assert "* Data for totals include unknown and/or other." in age["notes"]

    assert build.internal_checks(frame) == []


def _all_states_pages() -> list[m.PageLayout]:
    """A 2026-style age table with row boxes and a programme notes table."""
    table = _page(
        4,
        _text(50, "Kansas"),
        _text(60, "Birth Defects Counts and Prevalence 2018-2022"),
        _text(70, "(Prevalence per 10,000 Live Births)"),
        _text(80, "Maternal Age"),
        _text(90, "Less than 35", 200),
        _text(90, "35 of more", 300),
        _words(100, ("Defect", 40), ("years", 215), ("years", 310)),
        _words(100, ("Total", 400), ("*", 425)),
        _text(115, "Trisomy 21 (Down"),
        _inline_values(
            125, ("94", "(7.4)", 205), ("121", "(30.3)", 300), ("222", "(13.3)", 400)
        ),
        _text(135, "syndrome)"),
        _text(150, "Total live births"),
        _inline_values(150, ("127235", "", 200), ("39995", "", 300)),
        _inline_values(150, ("167250", "", 400)),
        _text(175, "Notes"),
        _text(185, "†- Counts <6 and associated prevalences are suppressed"),
        _text(195, "*- Data for totals include unknown/other maternal age"),
        rules=[m.Rule(y, 30, 450) for y in (112, 142, 165)],
    )
    comments = _page(
        5,
        _text(50, "Kansas"),
        _text(60, "Notes on Specific Birth Defects"),
        _text(75, "Defect", 60),
        _text(75, "Site Comment", 210),
        _text(90, "Trisomy 21 (Down", 60),
        _text(90, "Kansas uses ICD10 codes;", 210),
        _text(100, "syndrome)", 60),
        _text(100, "live births only.", 210),
        _text(120, "Universal comment", 60),
        _text(120, "Probable cases are included.", 210),
        rules=[m.Rule(y, 50, 400) for y in (85, 115, 140)],
        vertical_rules=[m.VerticalRule(205, 70, 140)],
    )
    return [table, comments]


def test_parse_pages_reads_inline_cells_and_programme_comments():
    frame = m.parse_pages(_all_states_pages(), "test_source")
    assert validate_estimates(frame) == []
    assert list(frame["stratum"]) == ["lt35", "ge35", "all"]
    assert set(frame["programme"]) == {"Kansas"}
    rows = frame.set_index("stratum")
    assert (rows.loc["ge35", "cases"], rows.loc["ge35", "live_births"]) == (
        121,
        39995,
    )
    assert rows.loc["all", "stratum_label"] == "Total"
    assert rows.loc["lt35", "stratum_label"] == "Less than 35 years"
    assert rows.loc["all", "notes"].split(" | ") == [
        "Programme comment: Kansas uses ICD10 codes; live births only.",
        "Programme comment (all conditions): Probable cases are included.",
        "† Counts <6 and associated prevalences are suppressed",
        "* Data for totals include unknown/other maternal age",
    ]


def test_a_table_without_a_down_syndrome_row_is_reported(monkeypatch):
    table, comments = _all_states_pages()
    # "Trisomy 21" becomes "Trisomy 18".
    lines = [
        m.Line(tuple(replace(w, text="18") if w.text == "21" else w for w in ln.words))
        for ln in table.lines
    ]
    pages = [replace(table, lines=tuple(lines)), comments]
    expected = {
        "source_id": "test_source",
        "check": "no_condition_row",
        "detail": "KS 2018-2022 trisomy_21: no row in the maternal_age table, page 4",
    }
    issues: list[dict[str, str]] = []
    assert m.parse_pages(pages, "test_source", issues).empty
    assert issues == [expected]
    with pytest.raises(ValueError, match="KS 2018-2022 trisomy_21: no row"):
        m.parse_pages(pages, "test_source")

    reviewed = {"trisomy_21": frozenset({("test_source", "KS", "maternal_age")})}
    monkeypatch.setattr(m, "TABLES_WITHOUT_ROW", reviewed)
    issues.clear()
    assert m.parse_pages(pages, "test_source", issues).empty
    assert issues == []


def _report_2012_pages(*, threshold_only: bool = False) -> list[m.PageLayout]:
    """A 2012-style race table with drawn cell edges and an age table."""
    header, stacked = _race_header_2012()
    race = _page(
        2,
        _text(56, "Alaska"),
        _text(68, "Birth Defects Counts and Prevalence 2005-2009 (Prevalence"),
        _text(90, "Maternal Race/Ethnicity", 262),
        *[_line_dicts(line) for line in stacked],
        _line_dicts(header),
        _text(135, "Down syndrome (Trisomy 21)", 55.2),
        _words(
            135, ("43", 193.4), ("0", 250.6), (".", 307.7), ("*", 364.8), ("30", 421.9)
        ),
        _words(135, ("87", 479.0)),
        _words(
            144,
            ("12.9", 193.4),
            (".", 250.6),
            (".", 307.7),
            (".", 364.8),
            ("21.4", 421.9),
        ),
        _words(144, ("15.9", 479.0)),
        _text(170, "Total Live Births", 55.2),
        _words(
            170,
            ("33432", 193.4),
            ("0", 250.6),
            (".", 307.7),
            ("1000", 364.8),
            ("14009", 421.9),
        ),
        _words(170, ("54796", 479.0)),
        _words(179, *((".", x) for x in (193.4, 250.6, 307.7, 364.8, 421.9, 479.0))),
        _text(400, "Birth Defects Research (Part A) 94:S1-S169 (2012)", 180),
        vertical_rules=_cell_edge_rules(EDGES_2012, (134, 169)),
    )
    age = _page(
        4,
        _text(56, "Alaska"),
        _text(
            68, "Trisomy Counts and Prevalence by Maternal Age 2005-2009 (Prevalence"
        ),
        _text(80, "Age", 300),
        _text(90, "Defect", 55.2),
        _text(90, "Less than 35", 193.4),
        _text(90, "35 and greater", 307.7),
        _text(90, "Total** Notes", 421.9),
        _text(100, "Down syndrome (Trisomy 21)", 55.2),
        _words(100, ("51", 193.4), ("36", 307.7), ("87", 421.9)),
        _words(109, ("13.7", 193.4), ("52.5", 307.7), ("15.9", 421.9)),
        _text(118, "Total Live Births", 55.2),
        _words(118, ("37354", 193.4), ("6859", 307.7), ("54796", 421.9)),
        *(
            [_text(140, "*Counts <6 are suppressed")]
            if threshold_only
            else [
                _text(
                    140,
                    "*Cell size suppressed to protect confidentiality or to indicate",
                ),
                _text(149, "case count <6"),
            ]
        ),
        _text(158, "**Total includes unknown race"),
    )
    return [race, age]


def test_parse_pages_reads_a_2012_report():
    frame = m.parse_pages(_report_2012_pages(), "test_source")
    assert validate_estimates(frame) == []
    race = frame[frame["table_id"] == "race_ethnicity"].set_index("stratum")
    # Black prints 0 cases and 0 births, Hispanic prints "."; neither has a row.
    assert list(race.index) == ["nh_white", "nh_api", "nh_aian", "all"]
    assert race.loc["all", "notes"].endswith(
        "not reported and have no row: Non-Hispanic Black or African; Hispanic."
    )
    assert race.loc["all", "prevalence_per_10000"] == 15.9
    api = race.loc["nh_api"]
    assert bool(api["cases_suppressed"])
    assert pd.isna(api["cases_upper_bound"])
    assert api["cases_suppression_symbol"] == "*"
    age = frame[frame["table_id"] == "maternal_age"].set_index("stratum")
    assert age.loc["ge35", "stratum_label"] == "35 and greater"
    assert (age.loc["ge35", "cases"], age.loc["ge35", "live_births"]) == (36, 6859)


def test_symbol_with_an_explicit_threshold_has_a_bound():
    frame = m.parse_pages(_report_2012_pages(threshold_only=True), "test_source")
    api = frame.set_index("stratum").loc["nh_api"]
    assert api["cases_upper_bound"] == 5
    assert api["cases_suppression_symbol"] == "*"


def _birth_cells(births: dict[str, int | None]) -> list:
    return [
        (
            m.Column(key, key, 0.0, 1.0),
            m.Cell(1, False, None, None),
            m.Cell(value, False, None, None),
        )
        for key, value in births.items()
    ]


def test_race_footnote_note_needs_births_that_fit_the_total():
    # Births that fit the total support the non-Hispanic headings.
    exclusive = _birth_cells({"nh_white": 60, "hispanic": 40, "all": 100})
    note = m._race_footnote_note(exclusive, [])
    assert note is not None and "sum to 100 against a total of 100" in note
    # Overlapping groups exceed the total; the stratum-sum check reports them.
    overlapping = _birth_cells({"nh_white": 90, "hispanic": 40, "all": 100})
    assert m._race_footnote_note(overlapping, []) is None
    assert m._race_footnote_note(overlapping, ["hispanic"]) is not None
    missing = _birth_cells({"nh_white": None, "hispanic": 40, "all": 100})
    assert m._race_footnote_note(missing, []) is None


def test_directory_programmes_skips_footnote_lines():
    page = _page(
        150,
        _text(50, "California*"),
        _text(60, "California Birth Defects Monitoring Program (CBDMP)"),
        _text(70, "*Last updated 2019"),
        _text(80, "Purpose: Surveillance, Research"),
        _text(100, "Atlantis"),
        _text(110, "Atlantis Programme"),
        _text(120, "Purpose: Surveillance"),
    )
    assert m.directory_programmes([page]) == {
        "CA": "California Birth Defects Monitoring Program (CBDMP)"
    }


def test_unknown_programme_heading_raises():
    pages = _supplement_pages()
    race = pages[1]
    renamed = tuple(
        m.Line(
            tuple(m.Word("Atlantis", w.x0, w.x1, w.top, w.bottom) for w in line.words)
        )
        if line.text == "Arizona"
        else line
        for line in race.lines
    )
    pages[1] = m.PageLayout(race.number, renamed, race.rules, race.vertical_rules)
    with pytest.raises(KeyError, match="Atlantis"):
        m.parse_pages(pages, "test_source")


# ---------------------------------------------------------------------------
# Cached reports


@cache
def _cached_frame(source_id: str) -> pd.DataFrame:
    sources = sources_by_family("nbdpn_state_pdf", REPO_ROOT / DEFAULT_MANIFEST_DIR)
    source = next(s for s in sources if s.source_id == source_id)
    path = source.path(REPO_ROOT / DEFAULT_RAW_ROOT)
    if not path.exists():
        pytest.skip(f"{source_id} is not cached at {path}")
    return m.parse_state_tables(path, source_id)


# Rate mismatches printed in the reports and checked by hand against them.
KNOWN_PROBLEMS = {
    "nbdpn_2017_supplement_pdf": [],
    "nbdpn_2018_supplement_pdf": [],
    "nbdpn_2019_supplement_pdf": [
        "rate mismatch: nbdpn_2019_supplement_pdf NM 2012-2016 "
        "maternal_race_ethnicity=nh_black: 2 / 2663 vs 9.6"
    ],
    "nbdpn_2024_data_directory_pdf": [],
    "nbdpn_2026_all_states_pdf": [
        "rate mismatch: nbdpn_2026_all_states_pdf NY 2018-2022 "
        "maternal_age=lt35: 531 / 241583 vs 6.7",
        "rate mismatch: nbdpn_2026_all_states_pdf NY 2018-2022 "
        "maternal_age=ge35: 823 / 73823 vs 29.9",
        "rate mismatch: nbdpn_2026_all_states_pdf NY 2018-2022 "
        "total=all: 1418 / 315407 vs 13.3",
        "rate mismatch: nbdpn_2026_all_states_pdf VA 2018-2022 "
        "maternal_age=lt35: 235 / 348760 vs 6.4",
        "rate mismatch: nbdpn_2026_all_states_pdf VA 2018-2022 "
        "maternal_age=ge35: 287 / 49823 vs 27.7",
    ],
}

# Programmes with Trisomy 21 rows and the report period.
EXPECTED_COVERAGE = {
    "nbdpn_2017_supplement_pdf": (43, 2010, 2014),
    "nbdpn_2018_supplement_pdf": (41, 2011, 2015),
    "nbdpn_2019_supplement_pdf": (42, 2012, 2016),
    "nbdpn_2024_data_directory_pdf": (39, 2016, 2020),
    "nbdpn_2026_all_states_pdf": (41, 2018, 2022),
}


@pytest.mark.parametrize("source_id", sorted(EXPECTED_COVERAGE))
def test_cached_report_validates_and_covers_programmes(source_id):
    frame = _cached_frame(source_id)
    assert validate_estimates(frame) == KNOWN_PROBLEMS[source_id]
    programmes, start, end = EXPECTED_COVERAGE[source_id]
    assert frame["geography_code"].nunique() == programmes
    assert (frame["period_start"].min(), frame["period_end"].max()) == (start, end)
    assert frame["programme"].notna().all()
    assert set(frame["condition"]) == {"trisomy_21"}


# Values checked by hand against the printed page:
# (source, area, table, stratum, cases, live births, rate, page).
HAND_CHECKED = [
    ("nbdpn_2017_supplement_pdf", "TX", "race_ethnicity", "all", 2795, 1932050, 14.5, "107"),
    ("nbdpn_2017_supplement_pdf", "TX", "maternal_age", "ge35", 1337, 250681, 53.3, "108"),
    ("nbdpn_2017_supplement_pdf", "WA", "race_ethnicity", "all", 571, 437250, 13.1, "118"),
    ("nbdpn_2018_supplement_pdf", "TX", "race_ethnicity", "all", 2717, 1949743, 13.9, "101"),
    ("nbdpn_2018_supplement_pdf", "NE", "race_ethnicity", "all", 699, 131223, 53.3, "63"),
    ("nbdpn_2019_supplement_pdf", "NM", "race_ethnicity", "nh_black", 2, 2663, 9.6, "77"),
    ("nbdpn_2019_supplement_pdf", "DOD", "race_ethnicity", "all", 827, 590715, 14.0, "124"),
    ("nbdpn_2024_data_directory_pdf", "TX", "race_ethnicity", "all", 2292, 1533091, 15.0, "106"),
    ("nbdpn_2024_data_directory_pdf", "DOD", "maternal_age", "lt35", 428, 449599, 9.5, "124"),
    ("nbdpn_2026_all_states_pdf", "NY", "maternal_age", "all", 1418, 315407, 13.3, "108"),
    ("nbdpn_2026_all_states_pdf", "GA-MACDP", "maternal_age", "all", 222, 167250, 13.3, "20"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("source_id", "area", "table", "stratum", "cases", "births", "rate", "page"),
    HAND_CHECKED,
)
def test_cached_report_hand_checked_values(
    source_id, area, table, stratum, cases, births, rate, page
):
    frame = _cached_frame(source_id)
    row = frame[
        (frame["geography_code"] == area)
        & (frame["table_id"] == table)
        & (frame["stratum"] == stratum)
    ]
    assert len(row) == 1
    found = row.iloc[0]
    assert (found["cases"], found["live_births"]) == (cases, births)
    assert found["prevalence_per_10000"] == rate
    assert found["source_page"] == page


def test_cached_2018_complementary_suppression():
    frame = _cached_frame("nbdpn_2018_supplement_pdf")
    row = frame[
        (frame["geography_code"] == "AK")
        & (frame["table_id"] == "race_ethnicity")
        & (frame["stratum"] == "nh_white")
    ].iloc[0]
    assert bool(row["cases_suppressed"])
    assert pd.isna(row["cases_upper_bound"])
    assert "another column" in row["notes"]


def test_cached_2019_truncated_heading_year():
    frame = _cached_frame("nbdpn_2019_supplement_pdf")
    dod = frame[frame["geography_code"] == "DOD"]
    assert set(dod["period_end"]) == {2016}
    assert dod["notes"].str.contains("'2012 - 20'").all()


def test_cached_2024_alaska_has_no_trisomy_21_row():
    frame = _cached_frame("nbdpn_2024_data_directory_pdf")
    assert "AK" not in set(frame["geography_code"])
    wa = frame[(frame["geography_code"] == "WA") & (frame["stratum"] == "nh_aian")]
    assert wa["cases_upper_bound"].tolist() == [9]


def test_cached_2026_programme_comments():
    frame = _cached_frame("nbdpn_2026_all_states_pdf")
    notes = frame.groupby("geography_code")["notes"].first()
    assert "The BIHR program only captures livebirths" in notes["DOD"]
    assert "diagnosis verification" in notes["TN"]
    assert (
        "Programme comment (all conditions): Live births include" in (notes["GA-MACDP"])
    )


# Archived reports. Each test reads only the pages of a few programmes, so
# the six files add little run time.
ARCHIVE_PAGES = {
    "nbdpn_2012_state_data_pdf": [*range(2, 5), *range(11, 14), *range(44, 47), *range(97, 100)],
    "nbdpn_2013_state_data_pdf": [*range(2, 8), *range(26, 29), *range(87, 90), *range(93, 96)],
    "nbdpn_2014_state_data_pdf": [*range(2, 5), *range(8, 11), *range(89, 92)],
    "nbdpn_2015_state_data_pdf": [*range(2, 5), *range(75, 78), *range(101, 104)],
    "nbdpn_2016_state_data_pdf": [*range(5, 8), *range(41, 44), *range(102, 105)],
    "nbdpn_2022_state_data_pdf": [*range(6, 12), *range(94, 97), *range(109, 112)],
}  # fmt: skip


@cache
def _cached_archive(source_id: str) -> pd.DataFrame:
    sources = sources_by_family("nbdpn_archive_pdf", REPO_ROOT / DEFAULT_MANIFEST_DIR)
    source = next(s for s in sources if s.source_id == source_id)
    path = source.path(REPO_ROOT / DEFAULT_RAW_ROOT)
    if not path.exists():
        pytest.skip(f"{source_id} is not cached at {path}")
    return m.parse_state_tables(path, source_id, pages=ARCHIVE_PAGES[source_id])


def _mismatches(source_id: str, area: str, period: str, cells: str) -> list[str]:
    return [
        f"rate mismatch: {source_id} {area} {period} {cell}"
        for cell in cells.strip().splitlines()
    ]


# Rate mismatches printed in the reports. In each case the printed rates use
# other births than the printed denominators, as the notes explain for South
# Carolina (Down syndrome collected from 2008) and Louisiana (regions).
ARCHIVE_PROBLEMS = {
    "nbdpn_2012_state_data_pdf": _mismatches(
        "nbdpn_2012_state_data_pdf",
        "LA",
        "2005-2008",
        """
maternal_race_ethnicity=nh_white: 136 / 70886 vs 15.5
maternal_race_ethnicity=nh_black: 60 / 54755 vs 8.7
maternal_race_ethnicity=hispanic: 10 / 6989 vs 12.1
maternal_race_ethnicity=nh_api: 11 / 2525 vs 34.4
total=all: 218 / 136201 vs 12.9
""",
    )
    + _mismatches(
        "nbdpn_2012_state_data_pdf",
        "SC",
        "2006-2009",
        """
maternal_race_ethnicity=nh_white: 66 / 136903 vs 9.5
maternal_race_ethnicity=nh_black: 35 / 81439 vs 8.6
maternal_race_ethnicity=hispanic: 18 / 24022 vs 15.2
maternal_race_ethnicity=nh_api: 3 / 3998 vs 14.4
total=all: 124 / 250776 vs 9.9
""",
    ),
    "nbdpn_2013_state_data_pdf": _mismatches(
        "nbdpn_2013_state_data_pdf",
        "AK",
        "2006-2010",
        """
maternal_age=lt35: 49 / 441090 vs 10.0
maternal_age=ge35: 38 / 60975 vs 56.1
total=all: 87 / 502065 vs 15.6
""",
    )
    + _mismatches(
        "nbdpn_2013_state_data_pdf",
        "SC",
        "2006-2010",
        """
maternal_race_ethnicity=nh_white: 109 / 170368 vs 10.6
maternal_race_ethnicity=nh_black: 52 / 100370 vs 8.7
maternal_race_ethnicity=hispanic: 21 / 29088 vs 12.4
maternal_race_ethnicity=nh_api: 4 / 5038 vs 12.8
total=all: 189 / 310007 vs 10.3
""",
    ),
    "nbdpn_2014_state_data_pdf": _mismatches(
        "nbdpn_2014_state_data_pdf",
        "SC",
        "2007-2011",
        """
maternal_age=lt35: 97 / 272243 vs 7.4
maternal_age=ge35: 70 / 32981 vs 40.2
total=all: 167 / 305245 vs 11.2
""",
    ),
    "nbdpn_2015_state_data_pdf": [],
    "nbdpn_2016_state_data_pdf": [],
    "nbdpn_2022_state_data_pdf": [],
}


@pytest.mark.parametrize("source_id", sorted(ARCHIVE_PAGES))
def test_cached_archive_validates(source_id):
    frame = _cached_archive(source_id)
    assert validate_estimates(frame) == ARCHIVE_PROBLEMS[source_id]
    assert set(frame["condition"]) == {"trisomy_21"}


# Values checked by hand against the printed page:
# (source, area, table, stratum, cases, live births, rate, page).
ARCHIVE_HAND_CHECKED = [
    ("nbdpn_2012_state_data_pdf", "AK", "race_ethnicity", "all", 87, 54796, 15.9, "2"),
    ("nbdpn_2012_state_data_pdf", "AK", "maternal_age", "lt35", 51, 37354, 13.7, "4"),
    ("nbdpn_2012_state_data_pdf", "LA", "race_ethnicity", "all", 218, 136201, 12.9, "44"),
    ("nbdpn_2012_state_data_pdf", "SC", "maternal_age", "all", 124, 124654, 9.9, "99"),
    ("nbdpn_2013_state_data_pdf", "AK", "maternal_age", "all", 87, 502065, 15.6, "4"),
    ("nbdpn_2013_state_data_pdf", "AZ", "race_ethnicity", "all", 572, 482974, 11.8, "5"),
    ("nbdpn_2013_state_data_pdf", "IL", "maternal_age", "lt35", 551, 735034, 7.5, "28"),
    ("nbdpn_2013_state_data_pdf", "PR", "race_ethnicity", "all", 324, 228267, 14.2, "87"),
    ("nbdpn_2014_state_data_pdf", "AZ", "race_ethnicity", "all", 570, 466158, 12.2, "3"),
    ("nbdpn_2014_state_data_pdf", "AZ", "maternal_age", "ge35", 262, 61830, 42.4, "4"),
    ("nbdpn_2014_state_data_pdf", "CA", "race_ethnicity", "nh_white", 97, 87196, 11.1, "9"),
    ("nbdpn_2014_state_data_pdf", "SC", "maternal_age", "all", 167, 305245, 11.2, "91"),
    ("nbdpn_2015_state_data_pdf", "AZ", "race_ethnicity", "all", 584, 449011, 13.0, "3"),
    ("nbdpn_2015_state_data_pdf", "TX", "maternal_age", "ge35", 1027, 191310, 53.7, "103"),
    ("nbdpn_2015_state_data_pdf", "NY", "race_ethnicity", "all", 1484, 1209301, 12.3, "76"),
    ("nbdpn_2016_state_data_pdf", "AZ", "race_ethnicity", "all", 449, 350113, 12.8, "6"),
    ("nbdpn_2016_state_data_pdf", "LA", "maternal_age", "all", 217, 193977, 11.2, "43"),
    ("nbdpn_2016_state_data_pdf", "TX", "race_ethnicity", "all", 2802, 1934167, 14.5, "103"),
    ("nbdpn_2022_state_data_pdf", "AZ", "race_ethnicity", "all", 603, 418278, 14.4, "10"),
    ("nbdpn_2022_state_data_pdf", "AZ", "maternal_age", "ge35", 304, 63148, 48.1, "11"),
    ("nbdpn_2022_state_data_pdf", "WI", "maternal_age", "all", 476, 280671, 17.0, "111"),
    ("nbdpn_2022_state_data_pdf", "TX", "race_ethnicity", "all", 2210, 1581796, 14.0, "95"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("source_id", "area", "table", "stratum", "cases", "births", "rate", "page"),
    ARCHIVE_HAND_CHECKED,
)
def test_cached_archive_hand_checked_values(
    source_id, area, table, stratum, cases, births, rate, page
):
    frame = _cached_archive(source_id)
    row = frame[
        (frame["geography_code"] == area)
        & (frame["table_id"] == table)
        & (frame["stratum"] == stratum)
    ]
    assert len(row) == 1
    found = row.iloc[0]
    assert (found["cases"], found["live_births"]) == (cases, births)
    assert found["prevalence_per_10000"] == rate
    assert found["source_page"] == page


def _archive_row(source_id: str, area: str, table: str, stratum: str) -> pd.Series:
    frame = _cached_archive(source_id)
    return frame[
        (frame["geography_code"] == area)
        & (frame["table_id"] == table)
        & (frame["stratum"] == stratum)
    ].iloc[0]


def test_cached_2012_unreported_groups_and_star_suppression():
    frame = _cached_archive("nbdpn_2012_state_data_pdf")
    alaska = frame[
        (frame["geography_code"] == "AK") & (frame["table_id"] == "race_ethnicity")
    ]
    assert list(alaska["stratum"]) == ["nh_white", "nh_aian", "all"]
    california = _archive_row(
        "nbdpn_2012_state_data_pdf", "CA", "race_ethnicity", "nh_api"
    )
    assert bool(california["cases_suppressed"])
    assert pd.isna(california["cases_upper_bound"])
    assert california["cases_suppression_symbol"] == "*"


def test_cached_2013_zero_birth_groups_and_bare_35_heading():
    frame = _cached_archive("nbdpn_2013_state_data_pdf")
    puerto_rico = frame[
        (frame["geography_code"] == "PR") & (frame["table_id"] == "race_ethnicity")
    ]
    assert list(puerto_rico["stratum"]) == ["hispanic", "all"]
    illinois = _archive_row("nbdpn_2013_state_data_pdf", "IL", "maternal_age", "lt35")
    assert illinois["notes"].startswith("Column heading prints '35'")


def test_cached_2022_alaska_has_no_trisomy_21_row():
    frame = _cached_archive("nbdpn_2022_state_data_pdf")
    assert set(frame["geography_code"]) == {"AZ", "TX", "WI"}
