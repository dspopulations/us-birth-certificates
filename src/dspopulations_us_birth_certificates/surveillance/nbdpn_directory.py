# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Programme methods from NBDPN programme directories.

AI-assisted module by Claude Code (Opus 5.5).

Birth certificates record live births only. Surveillance programmes differ in
how they find cases and in which pregnancy outcomes they count. The National
Birth Defects Prevention Network (NBDPN) prints a directory with one profile
page per programme. ``parse_directory`` turns those pages into rows with
``PROGRAMME_COLUMNS``, one row per programme per source.

Two layouts are read:

- The profile pages in the 2017, 2018 and 2019 data supplements and in the
  January 2024 data tables. Each page has two text columns. Field labels such
  as "Case ascertainment:" are set in bold italic, so the parser finds labels
  by font rather than by searching the text for colons.
- The 2026 programme directory. It lists only the programme name, start year
  and a contact, so its rows carry no method or outcome fields. Contact
  details are not read.

The October 2026 data tables (``nbdpn_2026_all_states_pdf``) have no
directory pages, so ``parse_directory`` returns no rows for that source.

Printed text is kept as printed, apart from joined lines and collapsed
spaces. ``ascertainment``, ``includes_fetal_deaths`` and
``includes_terminations`` are derived from that text. They report what the
directory says, which may differ from what a programme sent for a given data
table. ``notes`` keeps the gestational-age limits and any caution about Down
syndrome coverage; items are separated by " | ".
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber

from .schema import (
    GEOGRAPHY_CODES,
    PROGRAMME_COLUMNS,
    coerce_programmes,
    geography_code,
    geography_name,
)

STATE_DIRECTORY_SOURCE = "nbdpn_2026_state_directory_pdf"

# First and last 1-based PDF pages of the directory in each source. ``None``
# marks a source whose file has no directory pages.
DIRECTORY_PAGES: Mapping[str, tuple[int, int] | None] = {
    STATE_DIRECTORY_SOURCE: (2, 8),
    "nbdpn_2026_all_states_pdf": None,
    "nbdpn_2024_data_directory_pdf": (126, 179),
    "nbdpn_2019_supplement_pdf": (127, 180),
    "nbdpn_2018_supplement_pdf": (124, 177),
    "nbdpn_2017_supplement_pdf": (129, 182),
}

# Profile pages printed without an area heading: area, programme and a note
# saying where they came from.
HEADING_OVERRIDES: Mapping[tuple[str, int], tuple[str, str, str]] = {
    ("nbdpn_2017_supplement_pdf", 145): (
        "Iowa",
        "Iowa Registry for Congenital and Inherited Disorders",
        "Page has no heading; area and programme come from its contact block",
    ),
}

# Values printed on a page without their label: column values and a note.
UNLABELLED_VALUES: Mapping[tuple[str, int], tuple[Mapping[str, str], str]] = {
    ("nbdpn_2018_supplement_pdf", 128): (
        {"population_covered_annually": "70,000"},
        'Population label is missing on the page; "70,000" follows the '
        "organisational location",
    ),
}

NOTE_SEPARATOR = " | "

# Running headers ("STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DIRECTORY
# S141" or a bare page number) and journal footers are dropped when they sit
# above RUNNING_HEADER_TOP or below RUNNING_FOOTER_TOP, in PDF points.
RUNNING_HEADER_TOP = 40.0
RUNNING_FOOTER_TOP = 720.0
_RUNNING_HEADER = re.compile(
    r"^(STATE BIRTH DEFECTS SURVEILLANCE PROGRAM DIRECTORY\s+S\d+|S?\d+)$"
)
_RUNNING_FOOTER = re.compile(r"^Birth Defects Research \d+: S1-S\d+ \(\d{4}\)$")
# Lines whose word tops differ by no more than this belong together.
LINE_TOLERANCE = 2.0
# The right column starts at the same x position on every line. It is looked
# for in this band of x positions.
RIGHT_COLUMN_BAND = (280.0, 340.0)

# Normalised field labels: lower case with spaces and the colon removed.
LABEL_STATUS = "programstatus"
LABEL_START_YEAR = "startyear"
LABEL_POPULATION = "populationcoveredannually"
LABEL_STATEWIDE = "statewide"
LABEL_OUTCOMES_COVERED = "outcomescovered"
LABEL_PREGNANCY_OUTCOME = "pregnancyoutcome"
LABEL_AGE = "age"
LABEL_ASCERTAINMENT = "caseascertainment"

ACTIVE_STATUS = "currently collecting data"
# Printed values that mean nothing was given.
MISSING_VALUES = frozenset({"N/A", "NA"})


@dataclass(frozen=True)
class Word:
    """One word of a PDF page with its position and font name."""

    text: str
    x0: float
    top: float
    font: str


@dataclass(frozen=True)
class ProfilePage:
    """The heading and labelled fields of one directory profile page.

    ``fields`` holds ``(label, value)`` pairs in reading order. Labels are
    normalised with ``label_key``. Section headings are not fields.
    """

    page: int
    heading: str
    programme: str
    fields: tuple[tuple[str, str], ...]

    def get(self, label: str) -> str | None:
        """Return the first value for a label, or ``None`` if absent or empty."""
        key = label_key(label)
        for name, value in self.fields:
            if name == key:
                if not value or value.upper() in MISSING_VALUES:
                    return None
                return value
        return None


def label_key(label: str) -> str:
    """Normalise a printed label, so "Pregna ncy outcome:" matches."""
    return re.sub(r"\s+", "", label).rstrip(":").lower()


def clean_text(text: str) -> str:
    """Collapse spaces and remove spaces just inside brackets."""
    text = " ".join(text.replace("\u00a0", " ").split())
    text = re.sub(r"\(\s+", "(", text)
    return re.sub(r"\s+\)", ")", text)


def _style(font: str) -> str:
    """Classify a font name as bold_italic, bold, italic or regular."""
    name = font.lower()
    bold = "bold" in name
    italic = "italic" in name or "oblique" in name
    if bold and italic:
        return "bold_italic"
    if bold:
        return "bold"
    if italic:
        return "italic"
    return "regular"


def _is_label_font(word: Word) -> bool:
    return _style(word.font) == "bold_italic"


def _lines(words: Iterable[Word]) -> list[list[Word]]:
    """Group words into lines by their top position, then sort by x."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.top, w.x0)):
        if lines and abs(lines[-1][0].top - word.top) <= LINE_TOLERANCE:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda w: w.x0) for line in lines]


def _right_column_start(words: Sequence[Word], page_width: float) -> float:
    """Find where the right column starts; every right line begins there."""
    low, high = RIGHT_COLUMN_BAND
    starts = Counter(round(w.x0) for w in words if low <= w.x0 <= high)
    if not starts:
        return page_width
    return starts.most_common(1)[0][0] - 2.0


def _join_words(lines: Sequence[Sequence[str]]) -> str:
    """Join the words of wrapped lines, rejoining words hyphenated at a break."""
    out = ""
    for line in lines:
        text = " ".join(line)
        if not text:
            continue
        if not out:
            out = text
        elif out.endswith("-") and len(out) > 1 and out[-2].isalnum():
            out += text
        else:
            out += " " + text
    return clean_text(out)


def column_fields(lines: Sequence[Sequence[Word]]) -> list[tuple[str, str]]:
    """Read labelled fields from the lines of one or more text columns.

    A label is a run of bold italic words ending in a colon. A line set wholly
    in bold italic without a final colon is a section heading; it ends the
    current field. Text before the first label is ignored.
    """
    fields: list[tuple[str, str]] = []
    label: str | None = None
    value: list[list[str]] = []

    def close() -> None:
        if label is not None:
            fields.append((label, _join_words(value)))

    for line in lines:
        if not line:
            continue
        if all(_is_label_font(w) for w in line) and not line[-1].text.endswith(":"):
            close()
            label, value = None, []
            continue
        current: list[str] = []
        i = 0
        while i < len(line):
            j = i
            while (
                j < len(line)
                and _is_label_font(line[j])
                and not line[j].text.endswith(":")
            ):
                j += 1
            if (
                _is_label_font(line[i])
                and j < len(line)
                and _is_label_font(line[j])
                and line[j].text.endswith(":")
            ):
                value.append(current)
                close()
                label = label_key(" ".join(w.text for w in line[i : j + 1]))
                value, current = [], []
                i = j + 1
                continue
            current.append(line[i].text)
            i += 1
        value.append(current)
    close()
    return fields


def _drop_running_lines(words: Sequence[Word]) -> list[Word]:
    """Remove running headers, page numbers and journal footers."""
    kept: list[Word] = []
    for line in _lines(words):
        text = " ".join(w.text for w in line)
        top = line[0].top
        if top < RUNNING_HEADER_TOP and _RUNNING_HEADER.match(text):
            continue
        if top > RUNNING_FOOTER_TOP and _RUNNING_FOOTER.match(text):
            continue
        kept.extend(line)
    return kept


def profile_from_words(
    words: Sequence[Word], page: int, page_width: float = 612.0
) -> ProfilePage | None:
    """Split a profile page into heading, programme and fields.

    The heading is the bold line or lines above the first label; the
    programme is the italic line below it. Body words are split into a left
    and a right column, which are read in that order. Returns ``None`` for a
    page without labels, such as a section title page.
    """
    words = _drop_running_lines(words)
    labels = [w for w in words if _is_label_font(w)]
    if not labels:
        return None
    body_top = min(w.top for w in labels) - LINE_TOLERANCE / 2
    header = [w for w in words if w.top < body_top]
    body = [w for w in words if w.top >= body_top]
    heading = " ".join(
        w.text for line in _lines(header) for w in line if _style(w.font) == "bold"
    )
    programme = " ".join(
        w.text for line in _lines(header) for w in line if _style(w.font) == "italic"
    )
    split = _right_column_start(body, page_width)
    left = [w for w in body if w.x0 < split]
    right = [w for w in body if w.x0 >= split]
    fields = column_fields(_lines(left) + _lines(right))
    return ProfilePage(
        page=page,
        heading=clean_text(heading),
        programme=clean_text(programme),
        fields=tuple(fields),
    )


def _word_from_chars(chars: Sequence[Mapping[str, Any]]) -> Word:
    return Word(
        text="".join(str(c["text"]) for c in chars),
        x0=min(float(c["x0"]) for c in chars),
        top=min(float(c["top"]) for c in chars),
        font=str(chars[0].get("fontname", "")),
    )


def page_words(page: Any) -> list[Word]:
    """Read the words of a pdfplumber page with their font names.

    A word is split where its font style changes, so a label set against its
    value still parses. Font subset prefixes such as "XWIDDO+" are ignored:
    splitting on the raw font name would break words like "Louisiana".
    """
    words: list[Word] = []
    for item in page.extract_words(return_chars=True):
        chars = item["chars"]
        if not chars:
            continue
        run = [chars[0]]
        for char in chars[1:]:
            if _style(str(char.get("fontname", ""))) == _style(
                str(run[-1].get("fontname", ""))
            ):
                run.append(char)
            else:
                words.append(_word_from_chars(run))
                run = [char]
        words.append(_word_from_chars(run))
    return words


def read_profile_page(path: Path, page: int) -> ProfilePage | None:
    """Read one profile page (1-based) from a directory PDF."""
    with pdfplumber.open(path) as pdf:
        pdf_page = pdf.pages[page - 1]
        return profile_from_words(page_words(pdf_page), page, float(pdf_page.width))


_GEOGRAPHY_BY_KEY = {re.sub(r"\W", "", k.lower()): k for k in GEOGRAPHY_CODES}


def area_code(heading: str) -> str:
    """Map a printed area heading to a geography code.

    Headings may carry the programme in brackets, as in "Centers for Disease
    Control and Prevention (Metropolitan Atlanta Congenital Defects
    Program)", or a stray space inside a word. Unknown areas raise.
    """
    text = clean_text(heading)
    # The Atlanta programme is printed as "Centers for Disease Control and
    # Prevention (...)" or "Georgia (Metropolitan Atlanta ...)"; it is not
    # the statewide Georgia registry.
    if "metropolitanatlanta" in re.sub(r"\s", "", text).lower():
        return geography_code("Metropolitan Atlanta")
    outside = clean_text(re.sub(r"\([^)]*\)", " ", text))
    inside = re.findall(r"\(([^)]*)\)", text)
    for candidate in (text, outside, *inside):
        try:
            return geography_code(candidate)
        except KeyError:
            name = _GEOGRAPHY_BY_KEY.get(re.sub(r"\W", "", candidate.lower()))
            if name is not None:
                return GEOGRAPHY_CODES[name]
    raise KeyError(f"Unknown directory area heading: {heading!r}")


# Case-finding methods as the directory form prints them. Each part of the
# printed value is matched at its start; other parts are comments.
_ACTIVE = re.compile(r"^active\s+case[\s-]*(finding|ascertainment)", re.IGNORECASE)
_COMBINATION = re.compile(
    r"\bcombination\s+of\s+active\s+(and|&)\s+passive", re.IGNORECASE
)
_PASSIVE = re.compile(r"^passive\b", re.IGNORECASE)
_WITHOUT = re.compile(r"\bwithout\b|\bw/o\b", re.IGNORECASE)


def ascertainment_category(text: str | None) -> str | None:
    """Normalise a printed case-finding method.

    Returns ``active``, ``passive_with_confirmation``,
    ``passive_without_confirmation`` or ``mixed`` (more than one method, or
    a printed combination of active and passive finding). Returns ``None``
    when no method is printed or none is recognised. Free-text comments after
    the printed options do not change the category.
    """
    if not text:
        return None
    found: set[str] = set()
    for part in re.split(r"[,;]", text):
        part = part.strip()
        if _COMBINATION.search(part):
            found.add("mixed")
        elif _ACTIVE.match(part):
            found.add("active")
        elif _PASSIVE.match(part):
            if _WITHOUT.search(part):
                found.add("passive_without_confirmation")
            elif re.search(r"\bconfirm|\bvalidat", part, re.IGNORECASE):
                found.add("passive_with_confirmation")
            else:
                found.add("passive_without_confirmation")
    if not found:
        return None
    if len(found) > 1:
        return "mixed"
    return found.pop()


_OUTCOME_MARKERS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "live_births",
        "Live births",
        re.compile(r"(?<![-\w])live\s*-?\s*births?", re.IGNORECASE),
    ),
    (
        "fetal_deaths",
        "Fetal deaths",
        re.compile(
            r"fetal\s+deaths?(?:\s*-\s*stillbirths,\s*spontaneous\s+abortions,"
            r"\s*etc\.?)?",
            re.IGNORECASE,
        ),
    ),
    (
        "terminations",
        "Elective terminations",
        re.compile(r"elective\s+terminations?", re.IGNORECASE),
    ),
    # Some profiles list "Unspecified non-live births (elective terminations
    # at any gestational age, ...)" as a separate outcome type.
    (
        "unspecified_non_live_births",
        "Unspecified non-live births",
        re.compile(r"unspecified\s+non\s*-?\s*live\s*-?\s*births?", re.IGNORECASE),
    ),
)

_ALL_LIVE_BIRTHS = re.compile(
    r"^all gestational ages and birth weights?$", re.IGNORECASE
)


def _depths(text: str) -> list[int]:
    """Return the bracket depth before each character."""
    depth = 0
    out = []
    for char in text:
        out.append(depth)
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
    return out


def _bracketed_after(text: str, start: int) -> str | None:
    """Return the bracketed text that follows ``start``, if any."""
    i = start
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text) or text[i] != "(":
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return clean_text(text[i + 1 : j])
    return clean_text(text[i + 1 :])


def pregnancy_outcome_parts(text: str | None) -> dict[str, str | None]:
    """Find the outcome types in a printed pregnancy outcome value.

    Keys are ``live_births``, ``fetal_deaths``, ``terminations`` and
    ``unspecified_non_live_births`` for the types the text lists outside
    brackets. Values are the bracketed limits,
    such as "20 weeks gestation and greater", or ``None`` if none is printed.
    """
    if not text:
        return {}
    depths = _depths(text)
    parts: dict[str, str | None] = {}
    for key, _label, pattern in _OUTCOME_MARKERS:
        for match in pattern.finditer(text):
            if depths[match.start()] == 0:
                parts[key] = _bracketed_after(text, match.end())
                break
    return parts


def outcome_flags(text: str | None) -> tuple[bool | None, bool | None, list[str]]:
    """Return fetal-death and termination flags and notes on their limits.

    The flags are ``None`` when no pregnancy outcome is printed. Otherwise a
    flag is true when the outcome type is listed for the current pregnancy.
    Terminations also count when "Unspecified non-live births" names them.
    The notes record each printed limit, and live-birth limits other than
    "All gestational ages and birth weights".
    """
    if not text:
        return None, None, []
    parts = pregnancy_outcome_parts(text)
    notes: list[str] = []
    for key, label, _pattern in _OUTCOME_MARKERS:
        if key not in parts:
            continue
        limit = parts[key]
        if key == "live_births":
            if limit and not _ALL_LIVE_BIRTHS.match(limit):
                notes.append(f"{label}: {limit}")
        elif limit:
            notes.append(f"{label}: {limit}")
        else:
            notes.append(f"{label}: no gestational age printed")
    fetal = "fetal_deaths" in parts
    if not fetal:
        outside = "".join(c for c, d in zip(text, _depths(text), strict=True) if d == 0)
        fetal = bool(re.search(r"stillbirth", outside, re.IGNORECASE))
    # Indiana lists earlier pregnancy losses in the mother's history.
    if "not for the current child" in (parts.get("fetal_deaths") or "").lower():
        fetal = False
    terminations = "terminations" in parts or bool(
        re.search(
            r"termination",
            parts.get("unspecified_non_live_births") or "",
            re.IGNORECASE,
        )
    )
    return fetal, terminations, notes


_DOWN_SYNDROME = re.compile(
    r"down\s*syndrome|trisomy\s*21|trisomy\s*13,\s*18,?\s*(and|&)\s*21|trisomies",
    re.IGNORECASE,
)
_CHROMOSOMAL = re.compile(
    r"chromosom|genetic|congenital\s+anomal|all\s+(major\s+)?birth\s+defects"
    r"|NBDPN|National\s+Birth\s+Defects\s+Prevention\s+Network"
    r"|Q\s*90|Q\s*00\s*(\.0)?\s*[-\u2013]\s*Q\s*99|Q[- ]codes|Q\s+series"
    r"|740(\.0+)?\s*[-\u2013]\s*(759|760)",
    re.IGNORECASE,
)
_DATED_CHANGE = re.compile(
    r"\b(until|through|before|since|after|beginning|starting|prior\s+to)\b"
    r"[^.;]{0,40}?\b(19|20)\d{2}\b"
    r"|\b(19|20)\d{2}\b[^.;]{0,20}?\b(onward|and\s+later)\b",
    re.IGNORECASE,
)


def conditions_notes(text: str | None) -> list[str]:
    """Return cautions about Down syndrome in a printed "Outcomes covered".

    The checks are textual. A note says Down syndrome is not named when the
    text names neither it nor a group that contains it: chromosomal or
    genetic conditions, a whole ICD chapter, or the NBDPN condition lists. A second note marks text that dates a change in the
    conditions covered, such as "Down syndrome until 2009".
    """
    if not text:
        return []
    notes: list[str] = []
    named = _DOWN_SYNDROME.search(text)
    if not named and not _CHROMOSOMAL.search(text):
        if re.search(r"\bstructural\b", text, re.IGNORECASE):
            notes.append(
                "Outcomes covered names structural defects only; "
                "Down syndrome is not named"
            )
        elif re.search(r"\bselect(ed)?\b", text, re.IGNORECASE):
            notes.append(
                "Outcomes covered is a selected list that does not name "
                "Down syndrome or chromosomal conditions"
            )
        else:
            notes.append(
                "Outcomes covered does not name Down syndrome or chromosomal conditions"
            )
    dated = _DATED_CHANGE.search(text)
    if dated:
        start = text.rfind(" ", 0, max(0, dated.start() - 40)) + 1
        excerpt = text[start : dated.end()].strip()
        subject = "Down syndrome coverage" if named else "Conditions covered"
        notes.append(f'{subject} changed over time; check years ("...{excerpt}")')
    return notes


def _start_year(text: str | None) -> tuple[int | None, str | None]:
    """Return the earliest year in a printed start year and a note if needed."""
    if not text:
        return None, None
    years = [int(y) for y in re.findall(r"\b(1[89]\d{2}|20\d{2})\b", text)]
    year = min(years) if years else None
    if re.fullmatch(r"(1[89]|20)\d{2}", text.strip()):
        return year, None
    return year, f"Start year printed as: {text}"


def profile_row(
    source_id: str, profile: ProfilePage, extra_notes: Sequence[str] = ()
) -> dict[str, Any] | None:
    """Build one programme row from a profile page.

    Returns ``None`` for a page that names no programme, such as a state
    printed as having no surveillance programme.
    """
    heading, programme = profile.heading, profile.programme
    notes = list(extra_notes)
    override = HEADING_OVERRIDES.get((source_id, profile.page))
    if override is not None:
        heading, programme, note = override
        notes.insert(0, note)
    if not programme:
        return None
    code = area_code(heading)

    status = profile.get(LABEL_STATUS)
    if status and status.lower() != ACTIVE_STATUS:
        notes.append(f"Program status: {status}")
    statewide = profile.get(LABEL_STATEWIDE)
    if statewide and statewide.lower() != "yes":
        notes.append(f"Statewide: {statewide}")
    year, year_note = _start_year(profile.get(LABEL_START_YEAR))
    if year_note:
        notes.append(year_note)

    outcomes = profile.get(LABEL_PREGNANCY_OUTCOME)
    fetal, terminations, outcome_notes = outcome_flags(outcomes)
    notes.extend(outcome_notes)
    conditions = profile.get(LABEL_OUTCOMES_COVERED)
    notes.extend(conditions_notes(conditions))
    method = profile.get(LABEL_ASCERTAINMENT)
    if method and re.search(r"\b(19|20)\d{2}\b", method):
        notes.append("Case-finding method changed over time; check years")

    row: dict[str, Any] = {
        "source_id": source_id,
        "geography_code": code,
        "geography_name": geography_name(code),
        "programme": programme,
        "year_started": year,
        "population_covered_annually": profile.get(LABEL_POPULATION),
        "surveillance_method": method,
        "ascertainment": ascertainment_category(method),
        "pregnancy_outcomes": outcomes,
        "includes_fetal_deaths": fetal,
        "includes_terminations": terminations,
        "case_age_limit": profile.get(LABEL_AGE),
        "conditions_covered": conditions,
        "source_page": profile.page,
    }
    fix = UNLABELLED_VALUES.get((source_id, profile.page))
    if fix is not None:
        values, note = fix
        row.update(values)
        notes.append(note)
    row["notes"] = NOTE_SEPARATOR.join(notes) if notes else None
    return row


_LIST_LABEL = re.compile(
    r"^(?P<label>Program|Year Started|Year|Primary Contact|Email|Phone)\s*[:!]\s*"
    r"(?P<value>.*)$",
    re.IGNORECASE,
)


def _try_area(line: str) -> str | None:
    if ":" in line or not line.strip():
        return None
    try:
        return area_code(line)
    except KeyError:
        return None


def parse_state_directory_text(
    pages: Iterable[tuple[int, str]], source_id: str = STATE_DIRECTORY_SOURCE
) -> list[dict[str, Any]]:
    """Read the 2026 programme directory from page text.

    Each entry is an area name on its own line, then "Program:", "Year
    Started:" or "Year:", and contact lines. Only the programme name and
    start year are kept; contact details are skipped.
    """
    rows: list[dict[str, Any]] = []
    entry: dict[str, Any] | None = None
    last_label = ""
    for page, text in pages:
        for raw in text.splitlines():
            line = clean_text(raw)
            code = _try_area(line)
            if code is not None:
                entry = {
                    "source_id": source_id,
                    "geography_code": code,
                    "geography_name": geography_name(code),
                    "programme": None,
                    "year_started": None,
                    "source_page": page,
                    "notes": "Directory gives programme name and start year only",
                }
                rows.append(entry)
                last_label = ""
                continue
            if entry is None:
                continue
            match = _LIST_LABEL.match(line)
            if match is None:
                if last_label == "program" and line:
                    entry["programme"] = clean_text(f"{entry['programme']} {line}")
                continue
            last_label = match["label"].lower()
            value = clean_text(match["value"])
            if last_label == "program":
                entry["programme"] = value
            elif last_label in {"year started", "year"}:
                year, note = _start_year(value)
                entry["year_started"] = year
                if note:
                    entry["notes"] += NOTE_SEPARATOR + note
    return rows


def rows_to_programmes(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a typed programme frame from parser rows."""
    records = list(rows)
    if not records:
        return coerce_programmes(pd.DataFrame(columns=list(PROGRAMME_COLUMNS)))
    return coerce_programmes(pd.DataFrame.from_records(records))


def parse_directory(path: Path, source_id: str) -> pd.DataFrame:
    """Parse the programme directory in one source file.

    Returns ``PROGRAMME_COLUMNS`` with one row per programme named in the
    directory. Pages for areas without a named programme give no row.
    ``source_page`` is the 1-based PDF page. Raises ``KeyError`` for a source
    not in ``DIRECTORY_PAGES`` and ``ValueError`` when a page in the
    directory range has no area heading, which suggests a changed layout.
    """
    if source_id not in DIRECTORY_PAGES:
        raise KeyError(f"No directory page range for source {source_id!r}")
    page_range = DIRECTORY_PAGES[source_id]
    if page_range is None:
        return rows_to_programmes([])
    first, last = page_range
    rows: list[dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        if last > len(pdf.pages):
            raise ValueError(f"{path} has {len(pdf.pages)} pages; expected {last}")
        pages = range(first, last + 1)
        if source_id == STATE_DIRECTORY_SOURCE:
            texts = [(n, pdf.pages[n - 1].extract_text() or "") for n in pages]
            rows = parse_state_directory_text(texts, source_id)
        else:
            for n in pages:
                pdf_page = pdf.pages[n - 1]
                profile = profile_from_words(
                    page_words(pdf_page), n, float(pdf_page.width)
                )
                if profile is None or (
                    not profile.heading and (source_id, n) not in HEADING_OVERRIDES
                ):
                    raise ValueError(f"{source_id} page {n} has no area heading")
                row = profile_row(source_id, profile)
                if row is not None:
                    rows.append(row)
    frame = rows_to_programmes(rows)
    duplicated = frame.duplicated(subset=["source_id", "geography_code"], keep=False)
    if duplicated.any():
        codes = sorted(set(frame.loc[duplicated, "geography_code"]))
        raise ValueError(f"{source_id}: more than one programme for {codes}")
    return frame


__all__ = [
    "DIRECTORY_PAGES",
    "HEADING_OVERRIDES",
    "NOTE_SEPARATOR",
    "STATE_DIRECTORY_SOURCE",
    "UNLABELLED_VALUES",
    "ProfilePage",
    "Word",
    "area_code",
    "ascertainment_category",
    "clean_text",
    "column_fields",
    "conditions_notes",
    "label_key",
    "outcome_flags",
    "page_words",
    "parse_directory",
    "parse_state_directory_text",
    "pregnancy_outcome_parts",
    "profile_from_words",
    "profile_row",
    "read_profile_page",
    "rows_to_programmes",
]
