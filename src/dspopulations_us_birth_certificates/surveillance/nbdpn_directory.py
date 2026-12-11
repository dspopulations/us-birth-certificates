# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Programme methods from NBDPN programme directories.

AI-assisted module by Claude Code (Opus 5.5).

Birth certificates record live births only. Surveillance programmes differ in
how they find cases and in which pregnancy outcomes they count. The National
Birth Defects Prevention Network (NBDPN) prints a directory with one profile
page per programme. ``parse_directory`` turns those pages into rows with
``PROGRAMME_COLUMNS``, one row per programme per source.

Three layouts are read:

- One profile per page, in the 2014, 2015, 2016 and 2022 reports, the 2017,
  2018 and 2019 data supplements and the January 2024 data tables. Each page
  has two text columns. Field labels such as "Case ascertainment:" are set in
  bold italic, so the parser finds labels by font rather than by searching
  the text for colons.
- Profiles that share pages, in the 2012 and 2013 reports. Each profile
  starts with a centred bold area heading and has its own two columns. The
  colon after a label is not set in the label font.
- The 2026 programme directory. It lists only the programme name, start year
  and a contact, so its rows carry no method or outcome fields. Contact
  details are not read.

The October 2026 data tables (``nbdpn_2026_all_states_pdf``) have no
directory pages, so ``parse_directory`` returns no rows for that source.

Printed text is kept as printed, apart from joined lines and collapsed
spaces. ``ascertainment``, ``includes_fetal_deaths`` and
``includes_terminations`` are derived from that text. They report what the
directory says, which may differ from what a programme sent for a given data
table. ``live_birth_limits``, ``fetal_death_limits`` and
``termination_limits`` keep the bracketed gestational-age or weight limits
printed after each outcome type. ``notes`` keeps any other caution, such as
an outcome listed without a limit or Down syndrome missing from the
conditions covered; items are separated by " | ".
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
    "nbdpn_2022_state_data_pdf": (116, 169),
    "nbdpn_2019_supplement_pdf": (127, 180),
    "nbdpn_2018_supplement_pdf": (124, 177),
    "nbdpn_2017_supplement_pdf": (129, 182),
    "nbdpn_2016_state_data_pdf": (124, 177),
    "nbdpn_2015_state_data_pdf": (123, 176),
    "nbdpn_2014_state_data_pdf": (117, 170),
    "nbdpn_2013_state_data_pdf": (123, 172),
    "nbdpn_2012_state_data_pdf": (122, 169),
}

# Sources whose profiles share pages, each under a centred area heading.
SHARED_PAGE_SOURCES = frozenset(
    {"nbdpn_2012_state_data_pdf", "nbdpn_2013_state_data_pdf"}
)

# Profiles printed twice: the page to skip and a note for the row kept.
REPEATED_PROFILES: Mapping[tuple[str, int], str] = {
    ("nbdpn_2013_state_data_pdf", 168): (
        "Profile printed again on page 168 with the same content in another layout"
    ),
}

# Sources that mark some profiles with "*" after the area and programme, and
# what the mark means as printed in the page footnote.
STARRED_PROFILES: Mapping[str, str] = {
    "nbdpn_2022_state_data_pdf": "Profile marked * (last updated 2019)",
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
    r"^((S\d+\s+)?STATE BIRTH DEFECTS SURVEILLANCE PROGRAM (DIRECTORY|DATA)"
    r"(\s+S\d+)?|S?\d+)$"
)
_RUNNING_FOOTER = re.compile(
    r"^Birth Defects Research (\(Part A\) )?\d+: ?S1-S\d+ \(\d{4}\)$"
)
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
    """One word of a PDF page with its position and font name.

    ``x1`` is the right edge; it is zero when unknown.
    """

    text: str
    x0: float
    top: float
    font: str
    x1: float = 0.0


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


def column_fields(
    lines: Sequence[Sequence[Word]], heading_styles: Iterable[str] = ("bold_italic",)
) -> list[tuple[str, str]]:
    """Read labelled fields from the lines of one or more text columns.

    A label is a run of bold italic words ending in a colon. The colon may
    also be set in the value font, as in the 2012 and 2013 reports. A line
    set wholly in one of ``heading_styles`` without a final colon is a
    section heading; it ends the current field. Text before the first label
    is ignored.
    """
    headings = frozenset(heading_styles)
    fields: list[tuple[str, str]] = []
    label: str | None = None
    value: list[list[str]] = []

    def close() -> None:
        if label is not None:
            fields.append((label, _join_words(value)))

    for line in lines:
        if not line:
            continue
        styles = {_style(w.font) for w in line}
        if styles <= headings and not line[-1].text.endswith(":"):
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
            if (
                j > i
                and j < len(line)
                and not _is_label_font(line[j])
                and line[j].text.startswith(":")
            ):
                value.append(current)
                close()
                label = label_key(" ".join(w.text for w in line[i:j]))
                rest = line[j].text[1:]
                value, current = [], [rest] if rest else []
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
        x1=max(float(c.get("x1", c["x0"])) for c in chars),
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


# A shared-page area heading is centred: its middle lies within this many
# points of the middle of the page.
HEADING_CENTRE_TOLERANCE = 60.0


def _heading_area(line: Sequence[Word], page_width: float) -> str | None:
    """Return the area code of a centred bold heading line, if it is one."""
    if not line or any(_style(w.font) != "bold" for w in line):
        return None
    middle = (line[0].x0 + max(line[-1].x1, line[-1].x0)) / 2
    if abs(middle - page_width / 2) > HEADING_CENTRE_TOLERANCE:
        return None
    try:
        return area_code(" ".join(w.text for w in line))
    except KeyError:
        return None


def shared_page_profiles(
    pages: Iterable[tuple[int, Sequence[Word], float]],
) -> list[ProfilePage]:
    """Split pages that hold several profiles into one profile each.

    ``pages`` gives each page number, its words and its width. A profile
    starts at a centred bold line naming an area and runs to the next one,
    across pages if need be. Its italic lines before the first label give the
    programme; they are kept out of the columns, because a centred name can
    reach into the right column. On each page the profile's words are split
    into a left and a right column, which are read in that order. A wholly
    bold line, such as "Contacts", ends the current field.
    """
    blocks: list[dict[str, Any]] = []
    for page, words, width in pages:
        for line in _lines(_drop_running_lines(words)):
            if _heading_area(line, width) is not None:
                heading = " ".join(w.text for w in line)
                blocks.append(
                    {"page": page, "heading": heading, "programme": [], "segments": {}}
                )
                continue
            if not blocks:
                continue
            block = blocks[-1]
            if not block["segments"] and not any(_is_label_font(w) for w in line):
                block["programme"].extend(
                    w.text for w in line if _style(w.font) == "italic"
                )
                continue
            block["segments"].setdefault(page, (width, []))[1].extend(line)
    profiles = []
    for block in blocks:
        ordered: list[list[Word]] = []
        for _page, (width, words) in sorted(block["segments"].items()):
            split = _right_column_start(words, width)
            ordered.extend(_lines(w for w in words if w.x0 < split))
            ordered.extend(_lines(w for w in words if w.x0 >= split))
        profiles.append(
            ProfilePage(
                page=block["page"],
                heading=clean_text(block["heading"]),
                programme=clean_text(" ".join(block["programme"])),
                fields=tuple(column_fields(ordered, ("bold_italic", "bold"))),
            )
        )
    return profiles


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
    text = clean_text(heading).rstrip("*").strip()
    text = re.sub(r"^(US|United States)\s+(?=Department of Defense)", "", text)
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
            r"fetal\s+deaths?(?:\s*-\s*\(?\s*stillbirths,\s*spontaneous\s+abortions,"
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
    # at any gestational age, ...)" as a separate outcome type. The 2014
    # report prints Massachusetts' as "Other pregnancy losses (elective or
    # spontaneous, ...)".
    (
        "unspecified_non_live_births",
        "Unspecified non-live births",
        re.compile(
            r"unspecified\s+non\s*-?\s*live\s*-?\s*births?"
            r"|other\s+pregnancy\s+loss(?:es)?",
            re.IGNORECASE,
        ),
    ),
)

# Words in an unspecified non-live birth limit that show terminations count.
_TERMINATION_WORDS = re.compile(r"termination|elective", re.IGNORECASE)

# An outcome type named after a comma, which ends any limit left open before it.
_NEXT_OUTCOME = re.compile(
    r",+\s*(?=(?:fetal\s+deaths?|elective\s+terminations?|unspecified\s+non"
    r"|other\s+pregnancy\s+loss)\b)",
    re.IGNORECASE,
)


def _close_open_limits(text: str) -> str:
    """Close a bracketed limit left open before the next outcome type.

    Some profiles drop the ")" after a limit, as in "Live Births (All
    gestational ages and birth weights, Fetal deaths ...". Then every later
    outcome type would sit inside the bracket. When the text has more "("
    than ")", a bracket still open where a comma introduces another outcome
    type is closed there. Balanced text is returned unchanged.
    """
    missing = text.count("(") - text.count(")")
    if missing <= 0:
        return text
    out: list[str] = []
    depth = 0
    for i, char in enumerate(text):
        if depth > 0 and missing > 0 and _NEXT_OUTCOME.match(text, i):
            if i == 0 or text[i - 1] != ",":
                out.append(")")
                depth -= 1
                missing -= 1
        out.append(char)
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
    return "".join(out)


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
    text = _close_open_limits(text)
    depths = _depths(text)
    parts: dict[str, str | None] = {}
    for key, _label, pattern in _OUTCOME_MARKERS:
        for match in pattern.finditer(text):
            if depths[match.start()] == 0:
                parts[key] = _bracketed_after(text, match.end())
                break
    return parts


def outcome_flags(text: str | None) -> tuple[bool | None, bool | None, list[str]]:
    """Return fetal-death and termination flags and notes on the outcomes.

    The flags are ``None`` when no pregnancy outcome is printed, or when the
    printed text names no outcome type. Otherwise a flag is true when the
    outcome type is listed for the current pregnancy. Terminations also count
    when "Unspecified non-live births" names them. The notes record an
    outcome type listed without a limit and text that names no outcome type.
    ``outcome_limits`` returns the printed limits.
    """
    if not text:
        return None, None, []
    parts = pregnancy_outcome_parts(text)
    text = _close_open_limits(text)
    outside = "".join(c for c, d in zip(text, _depths(text), strict=True) if d == 0)
    if not parts and not re.search(r"stillbirth", outside, re.IGNORECASE):
        return None, None, [f"Pregnancy outcome names no outcome type: {text}"]
    notes = [
        f"{label}: no gestational age printed"
        for key, label, _pattern in _OUTCOME_MARKERS
        if key in parts and key != "live_births" and not parts[key]
    ]
    fetal = "fetal_deaths" in parts or bool(
        re.search(r"stillbirth", outside, re.IGNORECASE)
    )
    # Indiana lists earlier pregnancy losses in the mother's history.
    if "not for the current child" in (parts.get("fetal_deaths") or "").lower():
        fetal = False
        notes.append(
            "Fetal deaths are recorded for earlier pregnancies, not the current child"
        )
    terminations = "terminations" in parts or bool(
        _TERMINATION_WORDS.search(parts.get("unspecified_non_live_births") or "")
    )
    return fetal, terminations, notes


# Programme columns that hold the printed limit for each outcome type.
LIMIT_COLUMNS: Mapping[str, str] = {
    "live_births": "live_birth_limits",
    "fetal_deaths": "fetal_death_limits",
    "terminations": "termination_limits",
}


def outcome_limits(text: str | None) -> dict[str, str | None]:
    """Return the printed limit for each outcome type, keyed by column.

    A limit is the bracketed text after an outcome type, such as "20 weeks
    gestation and greater". When terminations are listed only inside
    "Unspecified non-live births", that bracket is the termination limit.
    Values are ``None`` when the type or its limit is not printed.
    """
    parts = pregnancy_outcome_parts(text)
    limits = {column: parts.get(key) for key, column in LIMIT_COLUMNS.items()}
    unspecified = parts.get("unspecified_non_live_births") or ""
    if limits["termination_limits"] is None and _TERMINATION_WORDS.search(unspecified):
        limits["termination_limits"] = f"Combined with other losses: {unspecified}"
    return limits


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
    starred = heading.rstrip().endswith("*") or programme.rstrip().endswith("*")
    heading = heading.rstrip("* ")
    programme = programme.rstrip("* ")
    if not programme:
        return None
    code = area_code(heading)
    # The 2014 and 2015 reports head the Atlanta profile "Georgia".
    if "metropolitan atlanta" in programme.lower():
        code = geography_code("Metropolitan Atlanta")
    if starred and source_id in STARRED_PROFILES:
        notes.append(STARRED_PROFILES[source_id])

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
        **outcome_limits(outcomes),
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


def shared_page_rows(
    source_id: str, profiles: Sequence[ProfilePage]
) -> list[dict[str, Any]]:
    """Build programme rows from shared-page profiles.

    A profile listed in ``REPEATED_PROFILES`` gives no row. Its note goes on
    the row kept for the same area instead.
    """
    rows: list[dict[str, Any]] = []
    repeats = []
    for profile in profiles:
        repeat = REPEATED_PROFILES.get((source_id, profile.page))
        if repeat is not None:
            repeats.append((area_code(profile.heading), repeat))
            continue
        row = profile_row(source_id, profile)
        if row is not None:
            rows.append(row)
    for code, note in repeats:
        kept = [row for row in rows if row["geography_code"] == code]
        if len(kept) != 1:
            raise ValueError(
                f"{source_id}: repeated {code} profile has no single row to keep"
            )
        notes = [kept[0]["notes"]] if kept[0]["notes"] else []
        kept[0]["notes"] = NOTE_SEPARATOR.join([*notes, note])
    return rows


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
        elif source_id in SHARED_PAGE_SOURCES:
            profiles = shared_page_profiles(
                (n, page_words(pdf.pages[n - 1]), float(pdf.pages[n - 1].width))
                for n in pages
            )
            if not profiles:
                raise ValueError(
                    f"{source_id} pages {first}-{last} have no area heading"
                )
            rows = shared_page_rows(source_id, profiles)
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
    "LIMIT_COLUMNS",
    "REPEATED_PROFILES",
    "SHARED_PAGE_SOURCES",
    "STARRED_PROFILES",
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
    "outcome_limits",
    "page_words",
    "parse_directory",
    "parse_state_directory_text",
    "pregnancy_outcome_parts",
    "profile_from_words",
    "profile_row",
    "read_profile_page",
    "rows_to_programmes",
    "shared_page_profiles",
    "shared_page_rows",
]
