# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read NBDPN state data tables from the published PDF reports.

AI-assisted module by Claude Code (Opus 5.5).

Each NBDPN report prints, for every programme, a table of counts and
prevalence by maternal race and ethnicity and a short table by maternal age.
``parse_state_tables`` reads both tables for the conditions in
``CONDITION_PATTERNS`` and returns rows in the shared schema. Only Trisomy 21
(Down syndrome) is listed now; another condition needs one more pattern.

The reports were made with different tools, so the parser works from the
position of each character rather than from extracted text:

- Some headings draw each character twice to look bold. Exact duplicates are
  dropped.
- The January 2024 report gives its characters almost no width, so normal
  word grouping splits every letter. Words are rebuilt from the distance
  between character origins.
- Most reports print counts on one line and prevalences on the next, and
  print no prevalence for a suppressed count. Values are placed in columns by
  their position under the column headings, not by their order.
- The 2026 report prints "count (rate)" pairs, wraps labels above and below
  the values and draws a box round each row. Those boxes group the lines of
  a row.
- The 2012 to 2016 reports print heading words of neighbouring columns
  closer together than words within one heading. Where the table draws
  cell edges, the columns come from those edges.
- The 2022 release has no character map, so text tools return font codes
  such as "(cid:36)". The code plus 29 gives the character.

A suppressed count stays missing. ``cases_upper_bound`` holds the printed
threshold minus one. A cell suppressed only to protect another cell (the
"rhomboidal star" in the 2017 and 2018 supplements) has no printed bound, so
its bound stays missing too. Some older reports print "*" for a suppressed
count. The marker alone gives no upper bound. A group printed with
"." (or 0) for both count and births was not reported and has no row.

Each table takes its period from its own heading. Programmes often report
fewer years than the report title.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    geography_code,
    geography_level,
    geography_name,
    rows_to_estimates,
)

TABLE_RACE_ETHNICITY = "race_ethnicity"
TABLE_MATERNAL_AGE = "maternal_age"

# Patterns match a cleaned, lower-case defect label. Add a condition here to
# extract it too.
CONDITION_PATTERNS: Mapping[str, re.Pattern[str]] = {
    # "Down syndrome (Trisomy 21)" until 2013, "Trisomy 21 (Down syndrome)" after.
    CONDITION_TRISOMY_21: re.compile(r"^(?:trisomy 21\b|down syndrome\b)"),
}
LIVE_BIRTHS_PATTERN = re.compile(r"^total live births\b")

# The 2017 and 2018 supplements mark a count hidden to protect another cell
# with a private-use glyph that the notes call a "rhomboidal star".
COMPLEMENTARY_SUPPRESSION = "\uf076"
FOOTNOTE_SYMBOLS = "*†‡§¶#"
CID_RE = re.compile(r"\(cid:(\d+)\)")
CID_OFFSET = 29

HEADING_RE = re.compile(
    r"Counts and Prevalence(?P<by_age>\s+by Maternal Age)?\s+"
    r"(?P<start>\d{4})(?:\s*[-–]\s*(?P<end>\d{1,4}))?\b"
)
DEFECT_NOTES_RE = re.compile(r"^Notes on Specific Birth Defects\b")
REPORT_PERIOD_RE = re.compile(r"United States,?\s*(\d{4})\s*[-–]\s*(\d{4})")
FOOTER_RE = re.compile(r"^Birth Defects Research (?:\(Part A\) )?\d+")
# A line at the label position that starts the notes under a table. A
# footnote symbol alone on a line is a raised mark for the row below, not a
# note, so a symbol must be followed by text.
TERMINATOR_RE = re.compile(
    rf"^(?:Notes\b|General comments\b"
    rf"|[{re.escape(FOOTNOTE_SYMBOLS)}]+\s*-?\s*[A-Za-z<]"
    r"|-\s*[A-Za-z<]|\d{1,2}\s*[.\-]\s*[A-Za-z])"
)
SYMBOLS_ONLY_RE = re.compile(rf"^[{re.escape(FOOTNOTE_SYMBOLS)}\s]+$")
# Lines above the column headings that are not part of them.
STACK_SKIP_RE = re.compile(r"^(?:\(Prevalence|Maternal |Race/Ethnicity|Age\s*$)")
NUMBERED_NOTE_RE = re.compile(r"^(?P<key>\d{1,2})\s*[.\-)]\s*(?P<text>.*)$")
SYMBOL_NOTE_RE = re.compile(
    rf"^(?P<key>[{re.escape(FOOTNOTE_SYMBOLS)}]+)\s*-?\s*(?P<text>.*)$"
)
DASH_NOTE_RE = re.compile(r"^-\s*(?P<text>.+)$")
COUNT_RE = re.compile(r"^(?P<lt><)?\s*(?P<number>\d{1,3}(?:,\d{3})+|\d+)$")
RATE_RE = re.compile(r"^\d*\.\d+$|^\d+$")
# A printed note that states the suppression rule.
SUPPRESSION_RE = re.compile(r"suppress|censor|confidential", re.IGNORECASE)
# Match a complete, single threshold rule. A note may also permit hiding
# larger counts to protect another cell.
BOUND_NOTE_RE = re.compile(
    r"(?:case\s+)?counts?\s*<\s*(\d+)(?:\s+and associated prevalences)?"
    r"\s+(?:are |is )?(?:suppressed|censored)\.?",
    re.IGNORECASE,
)
# A footnote that says Hispanic mothers are counted in each race group.
RACE_INCLUDES_HISPANIC = "included in the data for each race group"
# A 2026 "Notes on Specific Birth Defects" row that applies to every defect.
UNIVERSAL_COMMENT_RE = re.compile(r"^universal comment\b")
INLINE_CELL_RE = re.compile(r"^(?P<count>[^()]*?)\s*(?:\(\s*(?P<rate>[^()]*?)\s*\))?$")

NOTE_SEPARATOR = " | "
# Reports up to 2013 print "." for a count the programme did not report.
NOT_REPORTED_NOTE = "Count printed as '.'; no count reported for this group."


# ---------------------------------------------------------------------------
# Page layout


@dataclass(frozen=True)
class Glyph:
    """One printed character and its horizontal extent."""

    text: str
    x0: float
    x1: float


@dataclass(frozen=True)
class Word:
    """A run of characters with no gap wide enough to be a space."""

    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    glyphs: tuple[Glyph, ...] = ()

    def pieces(self) -> tuple[Glyph, ...]:
        """Return the glyphs, or the whole word as one glyph if none are kept."""
        return self.glyphs or (Glyph(self.text, self.x0, self.x1),)


@dataclass(frozen=True)
class Line:
    """Words that share a baseline, in left-to-right order."""

    words: tuple[Word, ...]

    @property
    def top(self) -> float:
        return min(w.top for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w.bottom for w in self.words)

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def x0(self) -> float:
        return self.words[0].x0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass(frozen=True)
class Rule:
    """A horizontal edge of a drawn line or box."""

    y: float
    x0: float
    x1: float


@dataclass(frozen=True)
class VerticalRule:
    """A vertical edge of a drawn line or box."""

    x: float
    top: float
    bottom: float


@dataclass(frozen=True)
class PageLayout:
    """The lines and drawn edges of one PDF page (1-based number)."""

    number: int
    lines: tuple[Line, ...]
    rules: tuple[Rule, ...] = ()
    vertical_rules: tuple[VerticalRule, ...] = ()


def _number(char: Mapping[str, Any], key: str) -> float:
    return float(char[key])


def _size(char: Mapping[str, Any]) -> float:
    size = char.get("size")
    if size:
        return float(size)
    return _number(char, "bottom") - _number(char, "top")


def _has_width(char: Mapping[str, Any]) -> bool:
    return _number(char, "x1") - _number(char, "x0") >= 0.1 * _size(char)


def _right_edge(char: Mapping[str, Any]) -> float:
    """Return the right edge, estimating it when the font gives no width."""
    if _has_width(char):
        return _number(char, "x1")
    return _number(char, "x0") + 0.5 * _size(char)


def _starts_new_word(
    previous: Mapping[str, Any], char: Mapping[str, Any], gap_tolerance: float
) -> bool:
    if _has_width(previous) and _has_width(char):
        return _number(char, "x0") - _number(previous, "x1") > gap_tolerance
    # Without widths, compare origins: a letter advances less than 1.2 ems.
    return _number(char, "x0") - _number(previous, "x0") > 1.2 * _size(previous)


def _make_word(chars: Sequence[Mapping[str, Any]]) -> Word:
    glyphs = tuple(
        Glyph(str(c["text"]), _number(c, "x0"), _right_edge(c)) for c in chars
    )
    return Word(
        text="".join(g.text for g in glyphs),
        x0=glyphs[0].x0,
        x1=max(g.x1 for g in glyphs),
        top=min(_number(c, "top") for c in chars),
        bottom=max(_number(c, "bottom") for c in chars),
        glyphs=glyphs,
    )


def _drop_duplicates(chars: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Drop characters drawn twice at the same place to look bold."""
    kept: list[Mapping[str, Any]] = []
    for char in chars:
        if any(
            k["text"] == char["text"]
            and abs(_number(k, "x0") - _number(char, "x0")) < 0.5
            and abs(_number(k, "top") - _number(char, "top")) < 0.5
            for k in kept[-4:]
        ):
            continue
        kept.append(char)
    return kept


def _decode_cid(char: Mapping[str, Any]) -> Mapping[str, Any]:
    """Decode a character that pdfplumber could only name by its font code.

    The 2014-2018 report (2022 release) embeds fonts without a character
    map, so every character comes out as "(cid:N)". In that file the code is
    the character's code point less 29.
    """
    match = CID_RE.fullmatch(str(char["text"]))
    if match is None:
        return char
    return {**char, "text": chr(int(match[1]) + CID_OFFSET)}


def chars_to_lines(
    chars: Iterable[Mapping[str, Any]],
    *,
    line_tolerance: float = 2.5,
    gap_tolerance: float = 3.0,
) -> list[Line]:
    """Group pdfplumber character dicts into lines of words.

    Each dict needs ``text``, ``x0``, ``x1``, ``top`` and ``bottom``; ``size``
    is used when present. Characters whose tops differ by at most
    ``line_tolerance`` share a line. A space character always ends a word.
    """
    usable = sorted(
        (_decode_cid(c) for c in chars if c.get("text")),
        key=lambda c: (_number(c, "top"), _number(c, "x0")),
    )
    groups: list[list[Mapping[str, Any]]] = []
    for char in usable:
        if (
            groups
            and abs(_number(char, "top") - _number(groups[-1][0], "top"))
            <= line_tolerance
        ):
            groups[-1].append(char)
        else:
            groups.append([char])
    lines: list[Line] = []
    for group in groups:
        ordered = _drop_duplicates(sorted(group, key=lambda c: _number(c, "x0")))
        words: list[Word] = []
        current: list[Mapping[str, Any]] = []
        for char in ordered:
            if str(char["text"]).isspace():
                if current:
                    words.append(_make_word(current))
                current = []
                continue
            if current and _starts_new_word(current[-1], char, gap_tolerance):
                words.append(_make_word(current))
                current = []
            current.append(char)
        if current:
            words.append(_make_word(current))
        if words:
            lines.append(Line(tuple(words)))
    return lines


def lines_from_words(
    words: Iterable[Mapping[str, Any]], *, line_tolerance: float = 2.5
) -> list[Line]:
    """Group word dicts (``text``, ``x0``, ``x1``, ``top``, ``bottom``) into lines.

    This builds page layouts for tests and for text already split into words.
    """
    ordered = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    groups: list[list[Word]] = []
    for item in ordered:
        word = Word(
            text=str(item["text"]),
            x0=float(item["x0"]),
            x1=float(item["x1"]),
            top=float(item["top"]),
            bottom=float(item.get("bottom", float(item["top"]) + 8.0)),
        )
        if groups and abs(word.top - groups[-1][0].top) <= line_tolerance:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [Line(tuple(sorted(g, key=lambda w: w.x0))) for g in groups]


def read_layout(path: Path, pages: Sequence[int] | None = None) -> list[PageLayout]:
    """Read the pages of a PDF into lines and drawn edges.

    ``pages`` lists 1-based page numbers to read; by default all are read.
    """
    import pdfplumber

    layouts: list[PageLayout] = []
    with pdfplumber.open(path, pages=list(pages) if pages is not None else None) as pdf:
        for page in pdf.pages:
            number = int(page.page_number)
            rules: list[Rule] = []
            vertical: list[VerticalRule] = []
            for edge in page.edges:
                if edge.get("orientation") == "h":
                    rules.append(
                        Rule(float(edge["top"]), float(edge["x0"]), float(edge["x1"]))
                    )
                elif edge.get("orientation") == "v":
                    vertical.append(
                        VerticalRule(
                            float(edge["x0"]), float(edge["top"]), float(edge["bottom"])
                        )
                    )
            layouts.append(
                PageLayout(
                    number=number,
                    lines=tuple(chars_to_lines(page.chars)),
                    rules=tuple(rules),
                    vertical_rules=tuple(vertical),
                )
            )
    return layouts


# ---------------------------------------------------------------------------
# Tables


@dataclass(frozen=True)
class Column:
    """A value column: its stratum key, printed heading and horizontal span."""

    key: str
    label: str
    x0: float
    x1: float
    # Left edge of the whole printed heading, which can reach further left
    # than the heading line when the values are right-aligned.
    left: float | None = None


def label_boundary(columns: Sequence[Column], margin: float = 3.0) -> float:
    """Return the x position left of which words belong to the row label."""
    data = [c for c in columns if c.key != "notes"]
    return min(c.x0 if c.left is None else min(c.left, c.x0) for c in data) - margin


@dataclass
class Record:
    """One table row: its label pieces and the tokens under each column."""

    page: int
    top: float
    label_parts: list[tuple[int, float, str]] = field(default_factory=list)
    counts: dict[str, list[str]] = field(default_factory=dict)
    rates: dict[str, list[str]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Return the printed label with wrapped lines joined."""
        text = ""
        for _page, _top, part in sorted(self.label_parts):
            if not text:
                text = part
            elif text.endswith("-"):
                text += part
            else:
                text += " " + part
        return clean_label(text)


@dataclass(frozen=True)
class NoteItem:
    """One footnote or general comment printed under a table."""

    section: str  # "notes" or "general"
    key: str  # note number, footnote symbols, or "" for a dash item
    text: str


@dataclass
class Table:
    """One programme table, joined across the pages it spans."""

    programme_text: str
    table_id: str
    period_start: int
    period_end: int
    period_note: str
    columns: list[Column]
    records: list[Record] = field(default_factory=list)
    note_items: list[NoteItem] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)


def clean_label(text: str) -> str:
    """Tidy a printed label: single spaces and no spaces inside brackets."""
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text


def label_symbols(label: str) -> str:
    """Return the footnote symbols printed at the end of a label."""
    match = re.search(rf"[{re.escape(FOOTNOTE_SYMBOLS)}]+$", label)
    return match.group(0) if match else ""


def _strip_symbols(label: str) -> str:
    """Remove footnote symbols printed at the end of a label."""
    return re.sub(rf"\s*[{re.escape(FOOTNOTE_SYMBOLS)}]+$", "", label).strip()


def label_key(label: str) -> str:
    """Return a lower-case label without footnote symbols, for matching."""
    stripped = re.sub(rf"[{re.escape(FOOTNOTE_SYMBOLS)}]+", "", label)
    return clean_label(stripped).lower()


def condition_for_label(label: str) -> str | None:
    """Return the condition code for a printed defect label, if listed."""
    key = label_key(label)
    for condition, pattern in CONDITION_PATTERNS.items():
        if pattern.search(key):
            return condition
    return None


def column_key(label: str, table_id: str) -> str:
    """Map a printed column heading to a stratum code, ``all`` or ``notes``."""
    text = label_key(label)
    if text.startswith("note"):
        return "notes"
    if text.startswith("total"):
        return "all"
    if table_id == TABLE_RACE_ETHNICITY:
        if "white" in text:
            return "nh_white"
        if "black" in text:
            return "nh_black"
        if any(term in text for term in ("asian", "pacific", "islander")):
            return "nh_api"
        if any(term in text for term in ("indian", "alaska", "native")):
            return "nh_aian"
        if "hispanic" in text:
            return "hispanic"
    else:
        if "less than 35" in text or text.startswith("<35"):
            return "lt35"
        if re.search(
            r"35\s*(\+|or more|of more|and greater|(years )?(old )?or older)", text
        ):
            return "ge35"
        if text == "35":
            # The 2013 Illinois and Utah tables print "35" over the under-35
            # column, beside "35+"; the order of the columns is checked later.
            return "lt35"
    raise ValueError(f"Unknown {table_id} column heading: {label!r}")


EXPECTED_KEYS: Mapping[str, tuple[str, ...]] = {
    TABLE_RACE_ETHNICITY: (
        "nh_white",
        "nh_black",
        "hispanic",
        "nh_api",
        "nh_aian",
        "all",
    ),
    TABLE_MATERNAL_AGE: ("lt35", "ge35", "all"),
}

STRATUM_TYPE: Mapping[str, str] = {
    TABLE_RACE_ETHNICITY: "maternal_race_ethnicity",
    TABLE_MATERNAL_AGE: "maternal_age",
}


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def _nearest_column(x0: float, x1: float, columns: Sequence[Column]) -> Column:
    """Return the column that a span overlaps most, or else the closest one."""
    best = max(columns, key=lambda c: _overlap(x0, x1, c.x0, c.x1))
    if _overlap(x0, x1, best.x0, best.x1) > 0:
        return best
    middle = (x0 + x1) / 2
    return min(columns, key=lambda c: min(abs(middle - c.x0), abs(middle - c.x1)))


def build_columns(
    header: Line,
    stacked: Sequence[Line],
    table_id: str,
    *,
    gap: float = 6.0,
    edges: Sequence[float] = (),
) -> list[Column]:
    """Build value columns from the ``Defect`` heading line and lines above it.

    When the table draws cell edges, ``edges`` gives their x positions and
    each column runs from one edge to the next. Otherwise words on the
    heading line that are closer than ``gap`` form one column heading.
    Characters on the lines above join the column under which they sit, so
    the printed heading can be read in full.
    """
    words = list(header.words[1:])
    bases: list[tuple[float, float, str]] = []
    if len(edges) >= 2:
        # Columns between drawn edges. Only cells with a heading word count,
        # which leaves out the label cell.
        for left, right in itertools.pairwise(edges):
            inside = [w for w in words if left <= (w.x0 + w.x1) / 2 < right]
            if inside:
                bases.append((left, right, " ".join(w.text for w in inside)))
    else:
        spans: list[list[Word]] = []
        for word in words:
            if spans and word.x0 - spans[-1][-1].x1 < gap:
                spans[-1].append(word)
            else:
                spans.append([word])
        bases = [
            (s[0].x0, max(w.x1 for w in s), " ".join(w.text for w in s)) for s in spans
        ]
    placeholders = [Column("", text, x0, x1) for x0, x1, text in bases]
    pieces: dict[int, list[str]] = {i: [] for i in range(len(bases))}
    lefts: dict[int, float] = {i: base[0] for i, base in enumerate(bases)}
    for line in stacked:
        runs: dict[int, list[list[Glyph]]] = {}
        for word in line.words:
            glyphs = word.pieces()
            touched = {
                i
                for g in glyphs
                for i, c in enumerate(placeholders)
                if _overlap(g.x0, g.x1, c.x0 - 1.0, c.x1 + 1.0) > 0
            }
            if len(touched) < 2:
                # A word under one column, or between columns, goes whole.
                whole = placeholders.index(
                    _nearest_column(word.x0, word.x1, placeholders)
                )
                runs.setdefault(whole, []).append(list(glyphs))
                continue
            # Words merged across columns, such as "PacificIndian", are split
            # where their characters cross into the next column. Headings that
            # are split this way start at their column's left edge.
            previous: int | None = None
            for glyph in glyphs:
                starts = [
                    i for i, c in enumerate(placeholders) if c.x0 <= glyph.x0 + 0.5
                ]
                index = (
                    starts[-1]
                    if starts
                    else placeholders.index(
                        _nearest_column(glyph.x0, glyph.x1, placeholders)
                    )
                )
                if index != previous:
                    runs.setdefault(index, []).append([])
                runs[index][-1].append(glyph)
                previous = index
        for index, glyph_runs in runs.items():
            pieces[index].append(
                " ".join("".join(g.text for g in run) for run in glyph_runs)
            )
            lefts[index] = min(lefts[index], *(run[0].x0 for run in glyph_runs))
    columns: list[Column] = []
    for index, (x0, x1, text) in enumerate(bases):
        label = clean_label(" ".join([*pieces[index], text]))
        # Join a heading word split at its hyphen, as "Non-" over "Hispanic".
        label = re.sub(r"(?<=[a-z])- (?=[A-Za-z])", "-", label)
        columns.append(
            Column(column_key(label, table_id), label, x0, x1, left=lefts[index])
        )
    keys = [c.key for c in columns if c.key != "notes"]
    expected = EXPECTED_KEYS[table_id]
    # Some programmes print fewer groups (Puerto Rico prints only Hispanic),
    # but the groups that are printed keep the standard order.
    # An age table prints all its columns, or only the total (2013
    # Washington).
    in_order = [k for k in expected if k in keys]
    partial_allowed = table_id == TABLE_RACE_ETHNICITY or keys == ["all"]
    if (
        keys != in_order
        or "all" not in keys
        or (not partial_allowed and tuple(keys) != expected)
    ):
        raise ValueError(
            f"Unexpected {table_id} columns {keys}; expected some of {expected} "
            f"from headings {[c.label for c in columns]}"
        )
    return columns


def _is_rate_token(token: str) -> bool:
    return token == "." or RATE_RE.match(token) is not None and "." in token


def _line_cells(
    line: Line, columns: Sequence[Column], boundary: float
) -> tuple[list[str], dict[str, list[str]]]:
    """Split a body line into label words and tokens under each column."""
    label: list[str] = []
    cells: dict[str, list[str]] = {}
    for word in _split_at(line.words, boundary + 1.5):
        if word.x0 < boundary:
            label.append(word.text)
            continue
        column = _nearest_column(word.x0, word.x1, columns)
        cells.setdefault(column.key, []).append(word.text)
    return label, cells


def _split_at(words: Sequence[Word], x: float) -> list[Word]:
    """Split words whose characters start on both sides of ``x``.

    Without character widths, a label that ends close to the first column
    can run into its value, as in "arteriosus)6" in the 2024 report.
    """
    out: list[Word] = []
    for word in words:
        glyphs = word.pieces()
        left = [g for g in glyphs if g.x0 < x]
        right = [g for g in glyphs if g.x0 >= x]
        if not left or not right:
            out.append(word)
            continue
        for part in (left, right):
            out.append(
                Word(
                    text="".join(g.text for g in part),
                    x0=part[0].x0,
                    x1=max(g.x1 for g in part),
                    top=word.top,
                    bottom=word.bottom,
                    glyphs=tuple(part),
                )
            )
    return out


def _band_edges(page: PageLayout, x0: float, x1: float) -> list[float]:
    """Return y positions of drawn edges that cross the label column."""
    ys = sorted(r.y for r in page.rules if _overlap(r.x0, r.x1, x0, x1) > 5)
    merged: list[float] = []
    for y in ys:
        if not merged or y - merged[-1] > 2.5:
            merged.append(y)
    return merged


def group_records(
    lines: Sequence[Line],
    columns: Sequence[Column],
    page: PageLayout,
    records: list[Record],
) -> None:
    """Add the rows on one page of a table body to ``records``.

    Lines with counts start rows. When rates sit on their own line they join
    the row above, as do label lines that wrap. When counts and rates share
    a line, drawn row boxes decide which label lines belong to which row;
    without boxes a label line joins the nearest row. Label lines at the top
    of a page with no values continue the last row of the previous page.
    """
    boundary = label_boundary(columns)
    parsed: list[tuple[Line, list[str], dict[str, list[str]]]] = []
    raised: list[str] = []
    for line in lines:
        label, cells = _line_cells(line, columns, boundary)
        if not cells and label and SYMBOLS_ONLY_RE.match(" ".join(label)):
            # A raised footnote mark printed above its label, such as the
            # "§" over "Total live births" in the 2017 supplement.
            raised.extend(label)
            continue
        if raised:
            label = [*label, *raised]
            raised = []
        parsed.append((line, label, cells))
    inline = any(
        token.startswith("(")
        for _line, _label, cells in parsed
        for key, tokens in cells.items()
        if key != "notes"
        for token in tokens
    )

    def has_values(cells: Mapping[str, list[str]]) -> bool:
        return any(key != "notes" and tokens for key, tokens in cells.items())

    def new_record(line: Line, label: list[str], cells: dict[str, list[str]]) -> None:
        record = Record(page=page.number, top=line.top)
        if label:
            record.label_parts.append((page.number, line.top, " ".join(label)))
        record.counts = cells
        records.append(record)

    def add_label(record: Record, line: Line, label: list[str]) -> None:
        if label:
            record.label_parts.append((page.number, line.top, " ".join(label)))

    if not inline:
        current: Record | None = records[-1] if records else None
        for line, label, cells in parsed:
            values = {k: v for k, v in cells.items() if k != "notes"}
            if values and not all(
                _is_rate_token(t) for tokens in values.values() for t in tokens
            ):
                new_record(line, label, cells)
                current = records[-1]
            elif current is not None:
                add_label(current, line, label)
                for key, tokens in values.items():
                    current.rates.setdefault(key, []).extend(tokens)
                for token in cells.get("notes", []):
                    current.counts.setdefault("notes", []).append(token)
        return

    label_x0 = min((line.x0 for line in lines), default=0.0)
    edges = _band_edges(page, label_x0, boundary)
    bands: dict[int, list[tuple[Line, list[str], dict[str, list[str]]]]] = {}
    for item in parsed:
        middle = item[0].middle
        band = sum(1 for y in edges if y <= middle)
        bands.setdefault(band, []).append(item)
    for band in sorted(bands):
        items = bands[band]
        anchors = [item for item in items if has_values(item[2])]
        start = len(records)
        for line, label, cells in anchors:
            new_record(line, label, cells)
        created = records[start:]
        for line, label, cells in items:
            if has_values(cells) or not label:
                continue
            if not created:
                if records:
                    add_label(records[-1], line, label)
                continue
            target = min(
                zip(anchors, created, strict=True),
                key=lambda pair: abs(pair[0][0].middle - line.middle),
            )[1]
            add_label(target, line, label)


def parse_notes(lines: Sequence[Line]) -> list[NoteItem]:
    """Read the footnotes and general comments printed under a table."""
    items: list[NoteItem] = []
    section = "notes"
    for line in lines:
        text = clean_label(line.text)
        if not text or FOOTER_RE.match(text):
            continue
        if re.fullmatch(r"Notes:?", text):
            section = "notes"
            continue
        if re.fullmatch(r"General comments:?", text, flags=re.IGNORECASE):
            section = "general"
            continue
        match = NUMBERED_NOTE_RE.match(text)
        if match and section == "notes":
            items.append(NoteItem(section, match["key"], match["text"].strip()))
            continue
        match = SYMBOL_NOTE_RE.match(text)
        if match:
            items.append(NoteItem(section, match["key"], match["text"].strip()))
            continue
        match = DASH_NOTE_RE.match(text)
        if match:
            items.append(NoteItem(section, "", match["text"].strip()))
            continue
        if items:
            last = items[-1]
            joiner = "" if last.text.endswith("-") else " "
            items[-1] = NoteItem(last.section, last.key, last.text + joiner + text)
        else:
            items.append(NoteItem(section, "", text))
    return items


@dataclass(frozen=True)
class Segment:
    """Lines that follow one table or notes heading on a page."""

    kind: str  # "table" or "defect_notes"
    page: PageLayout
    programme_text: str
    heading: Line
    lines: tuple[Line, ...]


def _programme_text(lines: Sequence[Line], index: int) -> str:
    """Return the programme name printed above the heading at ``index``.

    A long name can wrap, as "Metropolitan Atlanta Congenital Defects" over
    "Program" in 2026, so two lines are joined when one is not a known area.
    """
    if index == 0:
        return ""
    single = clean_label(lines[index - 1].text)
    if index >= 2:
        try:
            geography_code(single)
        except KeyError:
            joined = clean_label(f"{lines[index - 2].text} {single}")
            try:
                geography_code(joined)
            except KeyError:
                return single
            return joined
    return single


def page_segments(page: PageLayout) -> list[Segment]:
    """Split a page at table headings and "Notes on Specific Birth Defects".

    The line above each heading names the programme. A segment runs to the
    line above the next heading or to the end of the page.
    """
    anchors: list[tuple[int, str]] = []
    for index, line in enumerate(page.lines):
        text = line.text
        if HEADING_RE.search(text):
            anchors.append((index, "table"))
        elif DEFECT_NOTES_RE.match(text):
            anchors.append((index, "defect_notes"))
    segments: list[Segment] = []
    for position, (index, kind) in enumerate(anchors):
        end = len(page.lines)
        if position + 1 < len(anchors):
            end = max(index + 1, anchors[position + 1][0] - 1)
        segments.append(
            Segment(
                kind=kind,
                page=page,
                programme_text=_programme_text(page.lines, index),
                heading=page.lines[index],
                lines=page.lines[index + 1 : end],
            )
        )
    return segments


def _report_period(pages: Sequence[PageLayout]) -> tuple[int, int] | None:
    for page in pages[:3]:
        for line in page.lines:
            match = REPORT_PERIOD_RE.search(line.text)
            if match:
                return int(match[1]), int(match[2])
    return None


def _heading_period(
    text: str, report_period: tuple[int, int] | None
) -> tuple[int, int, str]:
    """Return the period printed in a heading and any note on reading it."""
    match = HEADING_RE.search(text)
    if match is None:
        raise ValueError(f"No period in heading {text!r}")
    start = int(match["start"])
    end_text = match["end"]
    if end_text is None:
        return start, start, ""
    if len(end_text) == 4:
        return start, int(end_text), ""
    # A truncated end year, such as "2012 - 20", is read from the report
    # period only when the printed digits agree with it.
    if (
        report_period is not None
        and str(report_period[1]).startswith(end_text)
        and report_period[1] >= start
    ):
        end = report_period[1]
        note = (
            f"Heading prints the period as '{start} - {end_text}'; "
            f"end year {end} taken from the report period "
            f"{report_period[0]}-{report_period[1]}."
        )
        return start, end, note
    raise ValueError(f"Cannot read the end year in heading {text!r}")


def _table_id(heading: Line, before_header: Sequence[Line], header: Line) -> str:
    """Tell a race and ethnicity table from a maternal age table.

    The heading or the line above the column headings names the table. The
    2017 Washington table names neither and prints only a total column; a
    table without age columns is read as the race and ethnicity table.
    """
    if "by Maternal Age" in heading.text:
        return TABLE_MATERNAL_AGE
    for line in before_header:
        if re.match(r"^(Maternal\s+)?Race", line.text):
            return TABLE_RACE_ETHNICITY
        if line.text.startswith("Maternal Age"):
            return TABLE_MATERNAL_AGE
    if re.search(r"\b35\b", header.text):
        return TABLE_MATERNAL_AGE
    return TABLE_RACE_ETHNICITY


def _column_edges(
    page: PageLayout, header: Line, min_width: float = 20.0
) -> list[float]:
    """Return x positions of the cell edges drawn below a table heading.

    Some reports shade every other row and draw each cell's side edges. An
    x position counts as a column edge when at least two rows draw it. Edges
    closer than ``min_width`` mean double borders or boxes inside cells, as in
    the 2026 report; they do not mark columns, so none are returned.
    """
    xs = sorted(
        v.x
        for v in page.vertical_rules
        if v.top >= header.top - 1.0 and v.bottom - v.top < 100
    )
    groups: list[list[float]] = []
    for x in xs:
        if groups and x - groups[-1][-1] <= 1.5:
            groups[-1].append(x)
        else:
            groups.append([x])
    edges = [sum(g) / len(g) for g in groups if len(g) >= 2]
    if any(b - a < min_width for a, b in itertools.pairwise(edges)):
        return []
    return edges


def _parse_table_segment(
    segment: Segment, report_period: tuple[int, int] | None, tables: list[Table]
) -> None:
    lines = list(segment.lines)
    header_index = next(
        (i for i, line in enumerate(lines) if line.words[0].text == "Defect"), None
    )
    if header_index is None:
        raise ValueError(
            f"Page {segment.page.number}: no 'Defect' heading under "
            f"{segment.heading.text!r}"
        )
    before = lines[:header_index]
    table_id = _table_id(segment.heading, before, lines[header_index])
    stacked_start = 0
    for i, line in enumerate(before):
        if STACK_SKIP_RE.match(line.text):
            stacked_start = i + 1
    header = lines[header_index]
    stacked = before[stacked_start:]
    columns: list[Column] | None = None
    edges = _column_edges(segment.page, header)
    if edges:
        # Drawn cell edges separate headings that print too close to split
        # by spacing. Edges that do not fit the headings are not used.
        try:
            columns = build_columns(header, stacked, table_id, edges=edges)
        except ValueError:
            columns = None
    if columns is None:
        columns = build_columns(header, stacked, table_id)
    boundary = label_boundary(columns)
    body: list[Line] = []
    notes_start = len(lines)
    for i in range(header_index + 1, len(lines)):
        line = lines[i]
        text = clean_label(line.text)
        if FOOTER_RE.match(text) or (line.x0 < boundary and TERMINATOR_RE.match(text)):
            notes_start = i
            break
        body.append(line)
    start, end, period_note = _heading_period(segment.heading.text, report_period)
    previous = tables[-1] if tables else None
    if (
        previous is not None
        and previous.programme_text == segment.programme_text
        and previous.table_id == table_id
        and (previous.period_start, previous.period_end) == (start, end)
    ):
        table = previous
    else:
        table = Table(
            programme_text=segment.programme_text,
            table_id=table_id,
            period_start=start,
            period_end=end,
            period_note=period_note,
            columns=columns,
        )
        tables.append(table)
    table.pages.append(segment.page.number)
    group_records(body, columns, segment.page, table.records)
    for item in parse_notes(lines[notes_start:]):
        if item not in table.note_items:
            table.note_items.append(item)


def _parse_defect_notes_segment(
    segment: Segment, comments: dict[str, list[Record]]
) -> None:
    """Read one page of a 2026 "Notes on Specific Birth Defects" table."""
    lines = list(segment.lines)
    header_index = next(
        (i for i, line in enumerate(lines) if line.words[0].text == "Defect"), None
    )
    if header_index is None:
        return
    header = lines[header_index]
    comment_word = next((w for w in header.words if w.text == "Comment"), None)
    left = min([header.x0, *(line.x0 for line in lines[header_index + 1 :])])
    top, bottom = header.top, max(line.bottom for line in lines)
    # The column rule is the drawn vertical edge inside this table. Edges of
    # a data table higher on the same page are left out by their height.
    inside = sorted(
        v.x
        for v in segment.page.vertical_rules
        if _overlap(v.top, v.bottom, top, bottom) > 5
        and left + 20 < v.x < header.words[-1].x0
    )
    if inside:
        boundary = inside[-1]
    elif comment_word is not None:
        boundary = (header.words[0].x1 + comment_word.x0) / 2
    else:
        return
    records = comments.setdefault(segment.programme_text, [])
    columns = [Column("comment", "Comment", boundary + 1.0, boundary + 500.0)]
    # The comment column is treated as the one value column, so the row
    # grouping that serves the data tables serves this table too.
    body = lines[header_index + 1 :]
    edges = _band_edges(segment.page, left, boundary)
    bands: dict[int, list[Line]] = {}
    for line in body:
        bands.setdefault(sum(1 for y in edges if y <= line.middle), []).append(line)
    for band in sorted(bands):
        band_lines = bands[band]
        label_parts: list[tuple[int, float, str]] = []
        comment_parts: list[str] = []
        for line in band_lines:
            label, cells = _line_cells(line, columns, boundary)
            if label:
                label_parts.append((segment.page.number, line.top, " ".join(label)))
            comment_parts.extend(cells.get("comment", []))
        if not label_parts and records:
            records[-1].counts.setdefault("comment", []).extend(comment_parts)
            continue
        record = Record(page=segment.page.number, top=band_lines[0].top)
        record.label_parts = label_parts
        record.counts["comment"] = comment_parts
        records.append(record)


@dataclass
class ParsedReport:
    """Tables, programme comments and programme names read from one report."""

    tables: list[Table]
    defect_comments: dict[str, list[Record]]
    programme_names: dict[str, str]


def directory_programmes(pages: Sequence[PageLayout]) -> dict[str, str]:
    """Read programme names from the report's programme directory.

    Each directory entry prints the area, then the programme name, then a
    line starting "Purpose:". The 2022 release can put a footnote line such
    as "*Last updated 2019" before "Purpose:" and mark the area with "*".
    Areas that cannot be mapped are skipped.
    """
    names: dict[str, str] = {}
    for page in pages:
        lines = [line.text for line in page.lines]
        for index, text in enumerate(lines):
            if not text.startswith("Purpose:"):
                continue
            above = [t for t in lines[:index] if not t.startswith("*")][-2:]
            if len(above) < 2:
                continue
            area, name = _strip_symbols(above[0]), clean_label(above[1])
            try:
                code = geography_code(area)
            except KeyError:
                continue
            names.setdefault(code, name)
    return names


def extract_report(pages: Sequence[PageLayout]) -> ParsedReport:
    """Read every programme table, comment table and directory entry."""
    report_period = _report_period(pages)
    tables: list[Table] = []
    comments: dict[str, list[Record]] = {}
    for page in pages:
        for segment in page_segments(page):
            if segment.kind == "table":
                _parse_table_segment(segment, report_period, tables)
            else:
                _parse_defect_notes_segment(segment, comments)
    return ParsedReport(tables, comments, directory_programmes(pages))


# ---------------------------------------------------------------------------
# Rows


@dataclass(frozen=True)
class Cell:
    """A parsed count and rate."""

    cases: int | None
    suppressed: bool
    upper_bound: int | None
    rate: float | None
    note: str = ""


def parse_count(token: str) -> tuple[int | None, bool, int | None, str]:
    """Read a printed count; return cases, suppressed flag, bound and a note."""
    text = token.replace(" ", "")
    if text == COMPLEMENTARY_SUPPRESSION:
        return (
            None,
            True,
            None,
            "Count hidden to protect a small count in another column; "
            "no upper bound is printed.",
        )
    if text == ".":
        return None, False, None, NOT_REPORTED_NOTE
    if SYMBOLS_ONLY_RE.match(text):
        # The 2012 California table prints "*" for a suppressed count; its
        # note also allows suppression to protect confidentiality.
        return None, True, None, f"Count printed as '{text}'."
    match = COUNT_RE.match(text)
    if match is None:
        raise ValueError(f"Cannot read count {token!r}")
    number = int(match["number"].replace(",", ""))
    if match["lt"]:
        return None, True, number - 1, ""
    return number, False, None, ""


def parse_rate(token: str | None) -> float | None:
    """Read a printed rate; placeholders for suppressed rates give ``None``."""
    if token is None:
        return None
    text = token.strip().strip("()").strip()
    if text in {"", ".", "†", "-", "--"}:
        return None
    if RATE_RE.match(text) is None:
        raise ValueError(f"Cannot read rate {token!r}")
    return float(text)


def parse_cell(counts: Sequence[str], rates: Sequence[str]) -> Cell:
    """Read the tokens under one column of a row.

    ``counts`` holds the tokens on the values line, which may be a
    "count (rate)" pair. ``rates`` holds tokens from a separate rate line.
    """
    joined = " ".join(counts).strip()
    match = INLINE_CELL_RE.match(joined)
    if match is None or not match["count"].strip():
        raise ValueError(f"Cannot read cell {joined!r}")
    cases, suppressed, bound, note = parse_count(match["count"])
    inline_rate = match["rate"]
    if inline_rate is not None:
        rate = parse_rate(inline_rate)
    elif rates:
        rate = parse_rate(" ".join(rates))
    else:
        rate = None
    return Cell(cases, suppressed, bound, rate, note)


def _note_lookup(items: Sequence[NoteItem], section: str, key: str) -> str | None:
    for item in items:
        if item.section == section and item.key == key:
            return item.text
    return None


def _refs(tokens: Sequence[str]) -> list[str]:
    return re.findall(r"\d+", " ".join(tokens))


def _table_notes(
    table: Table,
    group: Sequence[Table],
    condition_record: Record,
    births: Record | None,
) -> list[str]:
    """Collect the notes that apply to one condition row of a table.

    These are the numbered notes that the row and the live-births row point
    to, notes whose symbol the column headings or cells use (such as the
    totals note), the printed suppression rule, and general comments. A table
    with no notes block uses the next table's block. Dash comments printed
    under either table apply to the whole programme. If no suppression rule
    is printed but counts are suppressed, a note says how they print.
    """
    own = table.note_items
    if not own:
        later = group[group.index(table) + 1 :]
        own = next((t.note_items for t in later if t.note_items), [])
    everything = [item for t in group for item in t.note_items]
    notes: list[str] = []

    def numbered(prefix: str, record: Record) -> None:
        for ref in _refs(record.counts.get("notes", [])):
            text = _note_lookup(own, "notes", ref) or _note_lookup(
                everything, "notes", ref
            )
            notes.append(
                f"{prefix} {ref}: {text}" if text else f"{prefix} {ref}: not printed"
            )

    def symbols(record: Record, prefix: str) -> None:
        symbol = label_symbols(record.label)
        if symbol:
            text = _note_lookup(own, "notes", symbol) or _note_lookup(
                own, "general", symbol
            )
            if text:
                notes.append(f"{prefix} {symbol}: {text}")

    numbered("Note", condition_record)
    symbols(condition_record, "Note")
    if births is not None:
        numbered("Live births note", births)
        symbols(births, "Live births note")
    # A symbol note applies here if the header or a cell uses its symbol, or
    # if it states the suppression rule. Other symbols mark notes about
    # other defects, such as "*Hypospadias prevalence per 10,000 male live
    # births" in 2017.
    used = {label_symbols(condition_record.label)}
    if births is not None:
        used.add(label_symbols(births.label))
    marked = {label_symbols(c.label) for c in table.columns}
    for record in table.records:
        for tokens in [*record.counts.values(), *record.rates.values()]:
            for token in tokens:
                marked.update(re.findall(rf"[{re.escape(FOOTNOTE_SYMBOLS)}]+", token))
    shared = [i for i in everything if i.section == "general" and not i.key]
    for item in [*own, *shared]:
        if item.key and (
            item.key.isdigit()
            or item.key in used
            or (item.key not in marked and not SUPPRESSION_RE.search(item.text))
        ):
            continue
        notes.append(f"{item.key} {item.text}".strip() if item.key else item.text)
    if not any(SUPPRESSION_RE.search(note) for note in notes):
        printed = sorted(
            {
                token.replace(" ", "")
                for record in table.records
                for tokens in record.counts.values()
                for token in tokens
                if token.replace(" ", "").startswith("<")
            }
        )
        if printed:
            shown = ", ".join(f"'{token}'" for token in printed)
            notes.append(
                f"Suppressed counts print as {shown}; this programme's table "
                "prints no suppression rule."
            )
    return notes


def programme_comments(
    report: ParsedReport, programme_text: str, condition: str
) -> list[str]:
    """Return the 2026 comments for one condition, then the universal ones.

    The 2026 report ends each programme with "Notes on Specific Birth
    Defects". A "Universal comment" row there applies to every condition.
    """
    code = geography_code(programme_text)
    specific: list[str] = []
    universal: list[str] = []
    for name, records in report.defect_comments.items():
        try:
            if geography_code(name) != code:
                continue
        except KeyError:
            continue
        for record in records:
            text = clean_label(" ".join(record.counts.get("comment", [])))
            if not text:
                continue
            if condition_for_label(record.label) == condition:
                specific.append(f"Programme comment: {text}")
            elif UNIVERSAL_COMMENT_RE.match(label_key(record.label)):
                universal.append(f"Programme comment (all conditions): {text}")
    return specific + universal


def _programme_groups(tables: Sequence[Table]) -> dict[int, list[Table]]:
    groups: dict[int, list[Table]] = {}
    current: list[Table] = []
    for table in tables:
        if current and current[-1].programme_text != table.programme_text:
            current = []
        current.append(table)
        groups[id(table)] = current
    return groups


def _stratum(table: Table, key: str, code: str, notes: str) -> tuple[str, str]:
    if key == "all":
        return "total", "all"
    if table.table_id == TABLE_RACE_ETHNICITY:
        if code == "DOD" and "military parent" in notes:
            return "sponsor_race_ethnicity", key
    return STRATUM_TYPE[table.table_id], key


def _race_footnote_note(
    cells: Sequence[tuple[Column, Cell, Cell | None]], unreported: Sequence[str]
) -> str | None:
    """Explain why groups stay exclusive when a footnote says they overlap.

    Maryland's 2012 table heads non-Hispanic groups, but a footnote says
    Hispanic mothers are counted in each race group. If that were true, the
    race and Hispanic live births would sum to more than the total. When they
    do not, the headings are kept and this note records why. When they do,
    no note is added and the stratum-sum check reports the table for review.
    """
    births = {
        column.key: birth_cell.cases
        for column, _, birth_cell in cells
        if column.label not in unreported and birth_cell is not None
    }
    total = births.pop("all", None)
    groups = [value for value in births.values() if value is not None]
    if total is None or not groups or len(groups) < len(births):
        return None
    if sum(groups) > total:
        return None
    return (
        "A footnote says Hispanic mothers are included in each race group. The "
        f"group live births sum to {sum(groups):,} against a total of {total:,}, "
        "so the groups are read as mutually exclusive, as headed."
    )


def _symbol_bound(symbol: str, tables: Sequence[Table]) -> int | None:
    definitions = {
        item.text
        for table in tables
        for item in table.note_items
        if item.key == symbol and SUPPRESSION_RE.search(item.text)
    }
    if len(definitions) == 1:
        match = BOUND_NOTE_RE.fullmatch(definitions.pop().strip())
        if match:
            return int(match[1]) - 1
    return None


def report_rows(report: ParsedReport, source_id: str) -> list[dict[str, Any]]:
    """Turn parsed tables into rows of the shared schema."""
    rows: list[dict[str, Any]] = []
    groups = _programme_groups(report.tables)
    for table in report.tables:
        code = geography_code(table.programme_text)
        programme = report.programme_names.get(code, table.programme_text)
        if code == "GA" and (
            "Metropolitan Atlanta Congenital Defects Program" in programme
            or source_id in {"nbdpn_2012_state_data_pdf", "nbdpn_2013_state_data_pdf"}
        ):
            # Both archived reports head the MACDP table "Georgia". Their
            # directory may be outside the selected pages of a partial read.
            code = "GA-MACDP"
        births = next(
            (
                r
                for r in table.records
                if LIVE_BIRTHS_PATTERN.search(label_key(r.label))
            ),
            None,
        )
        for condition in CONDITION_PATTERNS:
            matches = [
                r for r in table.records if condition_for_label(r.label) == condition
            ]
            if not matches:
                continue
            if len(matches) > 1:
                raise ValueError(
                    f"{source_id}: {len(matches)} {condition} rows in "
                    f"{table.programme_text} {table.table_id} table"
                )
            record = matches[0]
            notes = _table_notes(table, groups[id(table)], record, births)
            notes[:0] = programme_comments(report, table.programme_text, condition)
            if table.period_note:
                notes.insert(0, table.period_note)
            if births is None:
                notes.append("No total live births row printed.")
            cells: list[tuple[Column, Cell, Cell | None]] = []
            for column in table.columns:
                if column.key == "notes":
                    continue
                context = (
                    f"{source_id} page {record.page}: {table.programme_text} "
                    f"{table.table_id} {column.label}"
                )
                tokens = record.counts.get(column.key, [])
                if not tokens:
                    raise ValueError(f"{context}: no count printed")
                try:
                    cell = parse_cell(tokens, record.rates.get(column.key, []))
                    birth_cell = (
                        parse_cell(births.counts.get(column.key, []), [])
                        if births is not None and births.counts.get(column.key)
                        else None
                    )
                except ValueError as error:
                    raise ValueError(f"{context}: {error}") from error
                cells.append((column, cell, birth_cell))
            # A group with "." for both the count and the births, or with no
            # cases and no births (2013 Puerto Rico), is one the programme
            # does not report, so it gets no row.
            unreported = [
                column.label
                for column, cell, birth_cell in cells
                if (
                    cell.note == NOT_REPORTED_NOTE
                    and (birth_cell is None or birth_cell.note == NOT_REPORTED_NOTE)
                )
                or (
                    cell.cases == 0 and birth_cell is not None and birth_cell.cases == 0
                )
            ]
            if unreported:
                notes.append(
                    "Groups printed with '.' or 0 for both count and births are "
                    f"not reported and have no row: {'; '.join(unreported)}."
                )
            definition_notes = " ".join(notes).lower()
            if (
                table.table_id == TABLE_RACE_ETHNICITY
                and RACE_INCLUDES_HISPANIC in definition_notes
            ):
                footnote_note = _race_footnote_note(cells, unreported)
                if footnote_note:
                    notes.append(footnote_note)
            for column, cell, birth_cell in cells:
                if column.label in unreported:
                    continue
                row_notes = list(notes)
                symbol = "".join(record.counts[column.key]).strip()
                suppression_symbol = None
                if cell.suppressed and SYMBOLS_ONLY_RE.fullmatch(symbol):
                    suppression_symbol = symbol
                    cell = replace(
                        cell, upper_bound=_symbol_bound(symbol, groups[id(table)])
                    )
                if cell.note:
                    row_notes.insert(0, cell.note)
                elif cell.upper_bound is not None:
                    row_notes.insert(0, f"Count printed as '<{cell.upper_bound + 1}'.")
                if column.key == "lt35" and label_key(column.label) == "35":
                    row_notes.insert(
                        0,
                        "Column heading prints '35'; read as under 35 because the "
                        "next column is '35+'.",
                    )
                if column.key == "hispanic" and "non-hispanic" in column.label.lower():
                    row_notes.insert(
                        0,
                        f"Column heading prints '{column.label}'; read as Hispanic "
                        "because the other columns are the non-Hispanic groups.",
                    )
                stratum_type, stratum = _stratum(
                    table, column.key, code, definition_notes
                )
                rows.append(
                    {
                        "source_id": source_id,
                        "table_id": table.table_id,
                        "geography_level": geography_level(code),
                        "geography_code": code,
                        "geography_name": geography_name(code),
                        "programme": programme,
                        "period_start": table.period_start,
                        "period_end": table.period_end,
                        "condition": condition,
                        "condition_label": _strip_symbols(record.label),
                        "stratum_type": stratum_type,
                        "stratum": stratum,
                        "stratum_label": _strip_symbols(column.label),
                        "cases": cell.cases,
                        "cases_suppressed": cell.suppressed,
                        "cases_upper_bound": cell.upper_bound,
                        "cases_suppression_symbol": suppression_symbol,
                        "live_births": (
                            birth_cell.cases if birth_cell is not None else None
                        ),
                        "prevalence_per_10000": cell.rate,
                        "prevalence_type": "crude",
                        "source_page": record.page,
                        "notes": NOTE_SEPARATOR.join(dict.fromkeys(row_notes)) or None,
                    }
                )
    return rows


def parse_pages(pages: Sequence[PageLayout], source_id: str) -> pd.DataFrame:
    """Parse page layouts already read from a report into schema rows."""
    return rows_to_estimates(report_rows(extract_report(pages), source_id))


def parse_state_tables(
    path: Path, source_id: str, *, pages: Sequence[int] | None = None
) -> pd.DataFrame:
    """Parse the programme tables in one NBDPN PDF report.

    Returns one row per programme, table, condition and stratum in the shared
    estimates schema. ``table_id`` is ``race_ethnicity`` or ``maternal_age``.
    Both tables carry a ``total``/``all`` row; the two totals can differ, and
    ``table_total_differences`` lists where they do. ``pages`` limits reading
    to some 1-based pages, which must hold whole programme tables; programme
    names then come from the table headings unless the directory pages are
    included.
    """
    return parse_pages(read_layout(Path(path), pages), source_id)


# ---------------------------------------------------------------------------
# Consistency checks


def table_total_differences(frame: pd.DataFrame) -> pd.DataFrame:
    """List programmes whose race-table and age-table totals differ.

    Both tables print a total column. They should agree, but some programmes
    print different counts or births in the two tables.
    """
    totals = frame[frame["stratum_type"] == "total"]
    keys = ["source_id", "geography_code", "period_start", "period_end", "condition"]
    race = totals[totals["table_id"] == TABLE_RACE_ETHNICITY].set_index(keys)
    age = totals[totals["table_id"] == TABLE_MATERNAL_AGE].set_index(keys)
    values = ["cases", "live_births", "prevalence_per_10000"]
    joined = (
        race[values]
        .add_suffix("_race")
        .join(age[values].add_suffix("_age"), how="outer")
    )
    differs = pd.Series(False, index=joined.index)
    for column in values:
        left = joined[f"{column}_race"]
        right = joined[f"{column}_age"]
        differs |= (left.isna() != right.isna()) | (
            left.notna() & right.notna() & (left != right)
        ).fillna(False)
    return joined[differs.astype(bool)].reset_index()


def stratum_sum_problems(frame: pd.DataFrame) -> list[str]:
    """Check that strata do not add up to more than the total column.

    Totals include births with other or unknown race or age, so the strata
    of one classification may sum to less than the total but never to more.
    Race and separately reported ethnicity can overlap. Suppressed counts are
    taken as zero, so a problem means the printed counts alone exceed the
    total.
    """
    problems: list[str] = []
    keys = ["source_id", "table_id", "geography_code", "period_start", "condition"]
    for key, group in frame.groupby(keys, dropna=False):
        total = group[group["stratum_type"] == "total"]
        strata = group[group["stratum_type"] != "total"]
        if total.empty or strata.empty:
            continue
        total_row = total.iloc[0]
        for _, parts in strata.groupby("stratum_type"):
            lower = int(parts["cases"].sum())
            if pd.notna(total_row["cases"]) and lower > int(total_row["cases"]):
                problems.append(
                    f"{key}: strata counts sum to {lower} > total {total_row['cases']}"
                )
            births = parts["live_births"]
            if (
                births.notna().all()
                and pd.notna(total_row["live_births"])
                and int(births.sum()) > int(total_row["live_births"])
            ):
                problems.append(
                    f"{key}: strata births sum to {int(births.sum())} > total "
                    f"{total_row['live_births']}"
                )
    return problems


__all__ = [
    "CONDITION_PATTERNS",
    "TABLE_MATERNAL_AGE",
    "TABLE_RACE_ETHNICITY",
    "Cell",
    "Column",
    "Glyph",
    "Line",
    "PageLayout",
    "ParsedReport",
    "Record",
    "Rule",
    "Table",
    "VerticalRule",
    "Word",
    "build_columns",
    "chars_to_lines",
    "clean_label",
    "column_key",
    "condition_for_label",
    "directory_programmes",
    "extract_report",
    "group_records",
    "label_boundary",
    "lines_from_words",
    "page_segments",
    "parse_cell",
    "parse_count",
    "parse_notes",
    "parse_pages",
    "parse_rate",
    "parse_state_tables",
    "programme_comments",
    "read_layout",
    "report_rows",
    "stratum_sum_problems",
    "table_total_differences",
]
