# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Export the NBDPN race and ethnicity tables to a spreadsheet.

AI-assisted module by Claude Code (Opus 5.5).

The layout follows a template requested by a collaborator. Each NBDPN
release gets one sheet with one row per programme area:

- column A names the area, with ``DOD`` for the Department of Defense;
- columns B to G give the Down syndrome counts and columns I to N the live
  births, each for five race and ethnicity groups and the total;
- column P gives the delivery years of that programme's table;
- column Q qualifies the race headings when a programme's definitions differ.

Totals are as printed in the PDF, so they include other and unknown race.
Suppressed counts are written as printed, such as ``"<5"``. A group that a
programme did not print is left blank. The 2026 HTML pages repeat the 2026
PDF, so only the PDF families are exported.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.file_io import write_atomically
from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    coerce_estimates,
)

DEFAULT_ESTIMATES = Path("data/surveillance/down-syndrome-estimates.csv")
DEFAULT_SOURCES = Path("data/surveillance/sources.csv")
DEFAULT_OUTPUT = Path("output/surveillance/nbdpn-down-syndrome-race-ethnicity.xlsx")

FAMILIES = ("nbdpn_state_pdf", "nbdpn_archive_pdf")
TABLE_ID = "race_ethnicity"
STRATA = ("nh_white", "nh_black", "hispanic", "nh_api", "nh_aian", "all")
HEADINGS = ("NHW", "NHB", "HIS", "AS/PI", "AIAN", "tot")
AREA_HEADING = "state (or DOD)"
YEARS_HEADING = "years"
# 1-based columns: counts in B to G, live births in I to N, years in P.
CASES_COLUMN, BIRTHS_COLUMN, YEARS_COLUMN = 2, 9, 16
# The template marks the counts in yellow and the live births in green.
CASES_FILL = PatternFill("solid", fgColor="FFFFFF00")
BIRTHS_FILL = PatternFill("solid", fgColor="FF92D050")
SUPPRESSED_WITHOUT_BOUND = "suppressed"

Count = int | str | None

NOTES = (
    "Down syndrome (trisomy 21) counts and live births by race and "
    "ethnicity, from the state data tables of the National Birth Defects "
    "Prevention Network (NBDPN). Each release has one sheet, named by release "
    "year and main delivery years.",
    "Columns B to G: number of Down syndrome cases counted. Columns I to N: "
    "total number of live births. NHW non-Hispanic White; NHB non-Hispanic "
    "Black; HIS Hispanic; AS/PI non-Hispanic Asian or Pacific Islander; AIAN "
    "non-Hispanic American Indian or Alaska Native.",
    "tot is the total as printed in the PDF. It includes other and unknown "
    "race and ethnicity, so the groups need not add up to it.",
    "Column P gives the delivery years of each programme's table. Most "
    "programmes cover the release's main years; some cover fewer.",
    "Suppressed counts with a known bound appear as '<5' or the printed limit. "
    "California's 2012 sheet retains the printed asterisk. The source may also "
    "hide a count to protect another cell, so the asterisk gives no upper bound. "
    "'suppressed' marks other counts hidden without a bound. A blank cell is "
    "a group the programme did not report.",
    "Where a programme used a different race definition or its footnote conflicts "
    "with its headings, column Q gives the definition for that row. The 2024 "
    "and 2026 Department of Defense tables have maternal headings and do not "
    "say whether they used the sponsor's race.",
    "Windows in consecutive releases overlap by up to four years. Do not add "
    "counts across sheets.",
    "Programmes differ in the pregnancy outcomes they count (some include "
    "fetal deaths and terminations), in case finding and in catchment. "
    "Metropolitan Atlanta covered five counties before 2012 and three from "
    "2012. California covers part of the state. Programme methods are in "
    "data/surveillance/programmes.csv. Row notes are in "
    "data/surveillance/down-syndrome-estimates.csv, and confirmed source "
    "errors are in config/surveillance/known-source-issues.csv.",
)


@dataclass(frozen=True)
class AreaRow:
    """One programme area: counts and live births in ``STRATA`` order."""

    area: str
    cases: tuple[Count, ...]
    live_births: tuple[int | None, ...]
    years: str
    race_definition: str | None = None


@dataclass(frozen=True)
class ReleaseSheet:
    """The rows of one NBDPN release and where they came from."""

    title: str
    source_id: str
    source_title: str
    url: str
    rows: tuple[AreaRow, ...]


def read_estimates(path: Path = DEFAULT_ESTIMATES) -> pd.DataFrame:
    """Read ``down-syndrome-estimates.csv`` into the shared schema types."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    flags = {"True": True, "False": False}
    unknown = set(frame["cases_suppressed"].dropna()) - set(flags)
    if unknown:
        raise ValueError(f"{path}: cases_suppressed must be True or False: {unknown}")
    frame["cases_suppressed"] = frame["cases_suppressed"].map(flags)
    return coerce_estimates(frame)


def printed_count(
    cases: Any, suppressed: Any, upper_bound: Any, symbol: Any = None
) -> Count:
    """Return a count as the source printed it.

    A known count is a number. A suppressed count is ``"<n"``, where ``n`` is
    one more than the upper bound. Without a bound it keeps the source's
    symbol, or reads ``"suppressed"``. An unreported count is ``None``.
    """
    if not pd.isna(cases):
        return int(cases)
    if not pd.isna(suppressed) and bool(suppressed):
        if pd.isna(upper_bound):
            return SUPPRESSED_WITHOUT_BOUND if pd.isna(symbol) else str(symbol)
        return f"<{int(upper_bound) + 1}"
    return None


def _area_row(group: pd.DataFrame) -> AreaRow:
    by_stratum = {}
    definition = None
    for row in iter_rows(group):
        key = row.stratum
        if row.stratum_type == "sponsor_race_ethnicity":
            definition = "Race and ethnicity refer to the military sponsor, who may be either parent."
        elif row.stratum_type == "maternal_race":
            # Align the printed race columns with the template and qualify them in Q.
            key = f"nh_{key}"
            definition = (
                "Maryland reports Hispanic origin separately. Its birth denominator "
                "notes describe overlapping groups. The non-Hispanic headings "
                "cannot be assumed for these race columns."
            )
        if key in by_stratum:
            raise ValueError(
                f"{row.source_id} {row.geography_code}: more than one "
                f"{row.stratum} row in the {TABLE_ID} table"
            )
        by_stratum[key] = row
    total = by_stratum.get("all")
    if total is None:
        raise ValueError(f"{group['source_id'].iloc[0]}: no total row")
    cases: list[Count] = []
    births: list[int | None] = []
    for stratum in STRATA:
        row = by_stratum.get(stratum)
        if row is None:
            cases.append(None)
            births.append(None)
            continue
        cases.append(
            printed_count(
                row.cases,
                row.cases_suppressed,
                row.cases_upper_bound,
                row.cases_suppression_symbol,
            )
        )
        births.append(None if pd.isna(row.live_births) else int(row.live_births))
    code = str(total.geography_code)
    return AreaRow(
        area="DOD" if code == "DOD" else str(total.geography_name),
        cases=tuple(cases),
        live_births=tuple(births),
        years=f"{total.period_start}-{total.period_end}",
        race_definition=definition,
    )


def release_sheets(
    estimates: pd.DataFrame, sources: pd.DataFrame
) -> list[ReleaseSheet]:
    """Return one sheet of trisomy 21 rows per NBDPN PDF release, newest first.

    ``sources`` is ``sources.csv``. The sheet title gives the release year and
    the delivery years that most programmes in it cover.
    """
    chosen = sources.loc[sources["family"].isin(FAMILIES)].sort_values(
        "release", ascending=False, kind="stable"
    )
    selected = estimates.loc[
        (estimates["table_id"] == TABLE_ID)
        & (estimates["condition"] == CONDITION_TRISOMY_21)
    ]
    sheets: list[ReleaseSheet] = []
    for source in iter_rows(chosen):
        rows = selected.loc[selected["source_id"] == source.source_id]
        if rows.empty:
            continue
        totals = rows.loc[rows["stratum"] == "all"]
        periods = Counter(
            zip(totals["period_start"], totals["period_end"], strict=True)
        )
        (start, end), _ = max(periods.items(), key=lambda item: (item[1], item[0]))
        title = f"{str(source.release).removeprefix('nbdpn_')} ({start}-{end})"
        if len(title) > 31:
            raise ValueError(f"Sheet title longer than Excel allows: {title!r}")
        areas = [_area_row(group) for _, group in rows.groupby("geography_code")]
        areas.sort(key=lambda a: (a.area == "DOD", a.area))
        sheets.append(
            ReleaseSheet(
                title=title,
                source_id=str(source.source_id),
                source_title=str(source.title),
                url=str(source.url),
                rows=tuple(areas),
            )
        )
    return sheets


def _write_release(workbook: Workbook, sheet: ReleaseSheet) -> None:
    ws = workbook.create_sheet(sheet.title)
    ws.cell(1, 1, AREA_HEADING)
    for offset, heading in enumerate(HEADINGS):
        ws.cell(1, CASES_COLUMN + offset, heading)
        ws.cell(1, BIRTHS_COLUMN + offset, heading)
    ws.cell(1, YEARS_COLUMN, YEARS_HEADING)
    for line, area in enumerate(sheet.rows, start=2):
        ws.cell(line, 1, area.area)
        for offset, (cases, births) in enumerate(
            zip(area.cases, area.live_births, strict=True)
        ):
            if cases is not None:
                ws.cell(line, CASES_COLUMN + offset, cases)
            if births is not None:
                ws.cell(line, BIRTHS_COLUMN + offset, births).number_format = "#,##0"
        ws.cell(line, YEARS_COLUMN, area.years)
        if area.race_definition:
            ws.cell(1, 17, "Race definition")
            ws.cell(line, 17, area.race_definition).alignment = Alignment(
                wrap_text=True
            )
            ws.column_dimensions["Q"].width = 66
    # The template's annotations go under the data.
    notes = len(sheet.rows) + 3
    ws.cell(notes, CASES_COLUMN, "number of DS counted").fill = CASES_FILL
    ws.cell(notes, BIRTHS_COLUMN, "total number of LBs").fill = BIRTHS_FILL
    ws.cell(notes + 1, CASES_COLUMN + 5, "tot as in the pdf")
    ws.cell(notes + 1, BIRTHS_COLUMN + 5, "tot as in the pdf")
    ws.cell(notes + 2, 1, f"Source: {sheet.source_title}. {sheet.url}")
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["P"].width = 11
    ws.freeze_panes = "B2"


def build_workbook(sheets: Sequence[ReleaseSheet], *, built_on: date) -> Workbook:
    """Return a workbook with a notes sheet and one sheet per release."""
    workbook = Workbook()
    notes = workbook.active
    if notes is None:
        raise RuntimeError("A new workbook has no sheet")
    notes.title = "Notes"
    notes.cell(1, 1, "NBDPN Down syndrome counts and live births by state").font = Font(
        bold=True
    )
    notes.cell(
        2,
        1,
        f"Built on {built_on:%d %B %Y} from data/surveillance/"
        "down-syndrome-estimates.csv. Notes drafted with Claude Code (Opus 5.5) and revised by Codex (GPT-6).",
    )
    for line, text in enumerate(NOTES, start=4):
        notes.cell(line, 1, text).alignment = Alignment(wrap_text=True, vertical="top")
    notes.column_dimensions["A"].width = 110
    heading = len(NOTES) + 5
    notes.cell(heading, 1, "Sheets and sources").font = Font(bold=True)
    for line, sheet in enumerate(sheets, start=heading + 1):
        notes.cell(line, 1, f"{sheet.title}: {sheet.source_title}. {sheet.url}")
        _write_release(workbook, sheet)
    return workbook


def write_workbook(
    sheets: Sequence[ReleaseSheet], path: Path, *, built_on: date
) -> Path:
    """Write the workbook to ``path``, replacing any earlier file."""
    workbook = build_workbook(sheets, built_on=built_on)
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_atomically(path, workbook.save)


__all__ = [
    "AREA_HEADING",
    "DEFAULT_ESTIMATES",
    "DEFAULT_OUTPUT",
    "DEFAULT_SOURCES",
    "HEADINGS",
    "AreaRow",
    "ReleaseSheet",
    "build_workbook",
    "printed_count",
    "read_estimates",
    "release_sheets",
    "write_workbook",
]
