# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse the NBDPN 2026 state data tables published as HTML.

AI-assisted module by Claude Code (Opus 5.5).

The NBDPN released one HTML file per programme in September 2026. Each file
holds up to three tables made with the R ``gt`` package:

1. counts and prevalence by maternal race and ethnicity, with a row of live
   births for each group;
2. counts and prevalence by maternal age (under 35, 35 or older);
3. programme comments on specific defects, including "universal" comments
   about the whole submission.

Cells read ``count (rate)``. A suppressed cell reads ``<5 (†)``; the
threshold varies by programme. Each cell's ``headers`` attribute names its
column, and the printed column heading gives the column's meaning. Header IDs
differ between files (Minnesota uses ``final_entry1`` where others use
``race1``), so the parser never relies on the IDs alone. The race column
headed "Hispanic, Non-Hispanic" is the Hispanic group; the label is a typo
in the source.

Programme comments matter for comparisons with birth certificates. Some
programmes count elective terminations and fetal deaths. California's
programme covers 10 counties, not the whole state. The parser keeps
"universal" comments and comments on trisomy 21 in ``notes``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Tag

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    geography_code,
    geography_level,
    geography_name,
    rows_to_estimates,
)

# Printed defect labels mapped to condition codes. Extend this map to add
# conditions; only trisomy 21 is extracted now.
CONDITION_LABELS: dict[str, str] = {
    "trisomy 21 (down syndrome)": CONDITION_TRISOMY_21,
}

# Printed column headings, matched by prefix after lower-casing.
RACE_HEADINGS: tuple[tuple[str, str], ...] = (
    ("white", "nh_white"),
    ("black", "nh_black"),
    ("hispanic", "hispanic"),
    ("asian", "nh_api"),
    ("american indian", "nh_aian"),
)
AGE_HEADINGS: tuple[tuple[str, str], ...] = (
    ("less than 35", "lt35"),
    ("35 of more", "ge35"),
    ("35 or more", "ge35"),
)

_TITLE = re.compile(
    r"^(?P<area>.+?)\s*Birth Defects Counts and Prevalence\s+"
    r"(?P<start>\d{4})\s*[-–]\s*(?P<end>\d{4})",
)
_CELL = re.compile(r"^(?P<count>\d[\d,]*)\s*\((?P<rate>\d+(?:\.\d+)?)\)$")
_SUPPRESSED = re.compile(r"^<\s*(?P<threshold>\d+)\s*\(\s*†\s*\)$")
_THRESHOLD = re.compile(r"Counts\s*<\s*(\d+)")

# Area names in table titles that geography_code() does not know directly.
_TITLE_AREAS = {
    "Metropolitan Atlanta Congenital Defects Program": "GA-MACDP",
}


@dataclass(frozen=True)
class Cell:
    """One parsed table cell."""

    cases: int | None
    rate: float | None
    suppressed: bool
    upper_bound: int | None


def parse_cell(text: str) -> Cell:
    """Parse ``count (rate)`` or a suppressed ``<n (†)`` cell."""
    cleaned = " ".join(text.replace(" ", " ").split())
    match = _CELL.match(cleaned)
    if match:
        return Cell(
            cases=int(match["count"].replace(",", "")),
            rate=float(match["rate"]),
            suppressed=False,
            upper_bound=None,
        )
    match = _SUPPRESSED.match(cleaned)
    if match:
        return Cell(
            cases=None,
            rate=None,
            suppressed=True,
            upper_bound=int(match["threshold"]) - 1,
        )
    raise ValueError(f"Unrecognised NBDPN table cell: {text!r}")


def parse_count(text: str) -> int:
    """Parse a live-birth count such as ``632916`` or ``632,916``."""
    cleaned = text.replace(",", "").replace(" ", "").strip()
    if not cleaned.isdigit():
        raise ValueError(f"Unrecognised live-birth count: {text!r}")
    return int(cleaned)


def _cells_by_header(row: Tag) -> dict[str, str]:
    cells: dict[str, str] = {}
    for td in row.find_all("td"):
        headers = td.get("headers")
        if not headers:
            continue
        key = headers[0] if isinstance(headers, list) else str(headers)
        cells[key] = td.get_text(" ", strip=True)
    return cells


def _title(table: Tag) -> str:
    first = table.find("tr")
    if first is None:
        raise ValueError("Table has no rows")
    return " ".join(first.get_text(" ", strip=True).split())


def _area_code(area: str) -> str:
    if area in _TITLE_AREAS:
        return _TITLE_AREAS[area]
    return geography_code(area)


def _footnotes(table: Tag) -> tuple[dict[str, str], list[str], int | None]:
    """Return numbered notes, general comments and the suppression threshold."""
    foot = table.find("tfoot")
    numbered: dict[str, str] = {}
    general: list[str] = []
    threshold = None
    if foot is None:
        return numbered, general, threshold
    for line in foot.get_text("\n", strip=True).splitlines():
        line = " ".join(line.split())
        if not line or line in {"Notes", "General comments"}:
            continue
        match = re.match(r"^(\d+)\s*-\s*(.+)$", line)
        if match:
            numbered[match[1]] = match[2]
            continue
        general.append(line)
        found = _THRESHOLD.search(line)
        if found:
            threshold = int(found[1])
    return numbered, general, threshold


def _site_comments(table: Tag) -> list[tuple[str, str]]:
    comments = []
    for row in table.find_all("tr"):
        cells = _cells_by_header(row)
        defect = cells.get("Birth.Defects")
        comment = cells.get("COMMENTS")
        if defect and comment:
            comments.append((" ".join(defect.split()), " ".join(comment.split())))
    return comments


def _relevant_comments(
    comments: Iterable[tuple[str, str]], condition_label: str
) -> list[str]:
    wanted = {"universal comment", condition_label.lower()}
    return [
        f"{defect}: {comment}"
        for defect, comment in comments
        if defect.lower() in wanted
        or defect.lower().startswith("trisomy 21")
        or "down syndrome" in defect.lower()
    ]


@dataclass(frozen=True)
class Columns:
    """Header IDs for the label, notes and stratum columns of one table."""

    label: str
    notes: str | None
    strata: dict[str, str]
    headings: dict[str, str]


def column_roles(table: Tag, stratum_headings: tuple[tuple[str, str], ...]) -> Columns:
    """Classify a table's columns from their printed headings."""
    headings = {
        str(th.get("id")): " ".join(th.get_text(" ", strip=True).split())
        for th in table.find_all("th")
        if th.get("id")
    }
    label = notes = None
    strata: dict[str, str] = {}
    for header_id, heading in headings.items():
        lowered = heading.lower()
        if lowered == "defect":
            label = header_id
        elif lowered == "notes":
            notes = header_id
        elif lowered.startswith("total"):
            strata[header_id] = "all"
        else:
            for prefix, stratum in stratum_headings:
                if lowered.startswith(prefix):
                    strata[header_id] = stratum
                    break
    if label is None:
        raise ValueError("Table has no Defect column")
    expected = {s for _, s in stratum_headings} | {"all"}
    if set(strata.values()) != expected:
        raise ValueError(f"Unexpected table columns: {headings}")
    return Columns(label=label, notes=notes, strata=strata, headings=headings)


def _table_rows(
    table: Tag, columns: Columns, *, table_id: str, labels: dict[str, str]
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Return the rows for known conditions and the live-birth row."""
    condition_rows: dict[str, dict[str, str]] = {}
    births: dict[str, str] = {}
    for row in table.find_all("tr"):
        cells = _cells_by_header(row)
        label = cells.get(columns.label)
        if not label:
            continue
        key = " ".join(label.split()).lower()
        if key in labels:
            condition_rows[labels[key]] = cells
        elif key == "total live births":
            births = cells
    missing = [c for c in columns.strata if c not in births]
    if missing:
        raise ValueError(f"{table_id}: live-birth row lacks columns {missing}")
    return condition_rows, births


def parse_state_html(path: Path, source_id: str) -> pd.DataFrame:
    """Parse one programme file into rows of the shared schema."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    tables = soup.find_all("table")
    if len(tables) < 2:
        raise ValueError(f"{path}: expected at least two tables, found {len(tables)}")
    race_table, age_table = tables[0], tables[1]
    comments = _site_comments(tables[2]) if len(tables) > 2 else []

    title = _title(race_table)
    match = _TITLE.match(title)
    if match is None:
        raise ValueError(f"{path}: unrecognised table title {title!r}")
    area = match["area"].strip()
    code = _area_code(area)
    period_start, period_end = int(match["start"]), int(match["end"])
    age_title = _title(age_table)
    age_match = _TITLE.match(age_title)
    if age_match is None or (
        int(age_match["start"]),
        int(age_match["end"]),
    ) != (period_start, period_end):
        raise ValueError(f"{path}: maternal-age table period differs: {age_title!r}")

    rows: list[dict[str, object]] = []
    specs = (
        (race_table, RACE_HEADINGS, "race_ethnicity", "maternal_race_ethnicity"),
        (age_table, AGE_HEADINGS, "maternal_age", "maternal_age"),
    )
    for table, stratum_headings, table_id, stratum_type in specs:
        columns = column_roles(table, stratum_headings)
        condition_rows, births = _table_rows(
            table, columns, table_id=table_id, labels=CONDITION_LABELS
        )
        numbered, general, threshold = _footnotes(table)
        for condition, cells in condition_rows.items():
            condition_label = " ".join(cells[columns.label].split())
            note_parts: list[str] = []
            refs = cells.get(columns.notes, "") if columns.notes else ""
            for ref in re.findall(r"\d+", refs):
                if ref in numbered:
                    note_parts.append(f"Note {ref}: {numbered[ref]}")
            note_parts.extend(general)
            note_parts.extend(_relevant_comments(comments, condition_label))
            notes = " | ".join(note_parts)
            for column, stratum in columns.strata.items():
                if column not in cells:
                    raise ValueError(f"{path}: {table_id} lacks column {column}")
                cell = parse_cell(cells[column])
                if cell.suppressed and threshold is not None:
                    if cell.upper_bound != threshold - 1:
                        raise ValueError(
                            f"{path}: cell threshold differs from the footnote"
                        )
                rows.append(
                    {
                        "source_id": source_id,
                        "table_id": table_id,
                        "geography_level": geography_level(code),
                        "geography_code": code,
                        "geography_name": geography_name(code),
                        "programme": area,
                        "period_start": period_start,
                        "period_end": period_end,
                        "condition": condition,
                        "condition_label": condition_label,
                        "stratum_type": "total" if stratum == "all" else stratum_type,
                        "stratum": stratum,
                        "stratum_label": columns.headings.get(column, column),
                        "cases": cell.cases,
                        "cases_suppressed": cell.suppressed,
                        "cases_upper_bound": cell.upper_bound,
                        "live_births": parse_count(births[column]),
                        "prevalence_per_10000": cell.rate,
                        "prevalence_type": "crude",
                        "source_page": path.name,
                        "notes": notes,
                    }
                )
    return rows_to_estimates(rows)


def parse_state_html_files(paths: Iterable[tuple[Path, str]]) -> pd.DataFrame:
    """Parse several files given as ``(path, source_id)`` pairs."""
    frames = [parse_state_html(path, source_id) for path, source_id in paths]
    if not frames:
        return rows_to_estimates([])
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "AGE_HEADINGS",
    "CONDITION_LABELS",
    "RACE_HEADINGS",
    "Cell",
    "Columns",
    "column_roles",
    "parse_cell",
    "parse_count",
    "parse_state_html",
    "parse_state_html_files",
]
