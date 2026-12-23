# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse annual Down syndrome counts from the Michigan Birth Defects Registry.

AI-assisted module by Claude Code (Opus 5.5).

The Michigan Department of Health and Human Services publishes three static
pages used here:

``bdeftcausebrk.asp``
    cases by diagnostic group and birth year (group K02 is Down syndrome);
``incidencebrk.asp``
    the same table as prevalence per 10,000 resident live births;
``StateIncidence.asp``
    resident live births born in Michigan by birth year.

The registry is passive: hospitals and others report cases. The tables count
children born alive in Michigan to resident mothers and diagnosed within the
first year of life; conditions are reportable up to age two. Diagnoses were
coded in ICD-9-CM before October 2015 and ICD-10-CM after. The registry warns
that trends can reflect reporting and testing. Fetal deaths and terminations
are not counted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    rows_to_estimates,
)

RATES_FILENAME = "incidencebrk.asp.html"
BIRTHS_FILENAME = "StateIncidence.asp.html"
CONDITION_LABELS = {"K02 Down Syndrome": CONDITION_TRISOMY_21}
PROGRAMME = "Michigan Birth Defects Registry"
NOTES = (
    "Passive surveillance. Children born alive in Michigan to resident mothers, "
    "diagnosed within the first year of life (reportable to age two). "
    "ICD-9-CM before October 2015, ICD-10-CM after. The registry warns that "
    "trends can reflect reporting and testing."
)

# Table rows carry a group code, such as "K" or "K02". Rows of page links do not.
_GROUP_CODE = re.compile(r"[A-Z](\d{2}[a-z]?)?\s")


def _number(text: str) -> float | None:
    cleaned = text.replace(",", "").strip()
    if cleaned in {"", "*"}:
        return None
    return float(cleaned)


def read_group_table(path: Path) -> dict[str, dict[str, str]]:
    """Return ``{group label: {column heading: cell text}}`` from table 1.

    The first table has a heading row of periods ("2008 to 2022", then
    single years). Detail rows start with an empty cell and carry the group
    label in the second cell. A group row without one cell for each period, or
    a repeated group, is rejected.
    """
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError(f"{path}: no table")
    rows = table.find_all("tr")
    header = [
        " ".join(c.get_text(" ", strip=True).split())
        for c in rows[0].find_all(["td", "th"])
    ]
    periods = header[1:]
    if not periods or not all(re.fullmatch(r"\d{4}( to \d{4})?", p) for p in periods):
        raise ValueError(f"{path}: unexpected heading {header}")
    out: dict[str, dict[str, str]] = {}
    for number, row in enumerate(rows[1:], start=2):
        cells = [
            " ".join(c.get_text(" ", strip=True).split())
            for c in row.find_all(["td", "th"])
        ]
        if cells and cells[0] == "":
            cells = cells[1:]
        if not cells or not _GROUP_CODE.match(cells[0]):
            continue
        if len(cells) != len(periods) + 1 or cells[0] in out:
            raise ValueError(
                f"{path}: row {number} labelled {cells[0]!r} repeats a group or "
                f"does not have {len(periods)} values: {cells[1:]}"
            )
        out[cells[0]] = dict(zip(periods, cells[1:], strict=True))
    return out


def read_live_births(path: Path) -> dict[str, int]:
    """Return resident live births by birth year, plus "All Years"."""
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    table = soup.find("table")
    if table is None:
        raise ValueError(f"{path}: no table")
    rows = table.find_all("tr")
    header = [c.get_text(" ", strip=True) for c in rows[0].find_all(["td", "th"])]
    if not header[1].startswith("Resident Live Births"):
        raise ValueError(f"{path}: unexpected heading {header}")
    births: dict[str, int] = {}
    for row in rows[1:]:
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        if len(cells) >= 2 and cells[1]:
            births[cells[0]] = int(cells[1].replace(",", ""))
    return births


def parse_mbdr(path: Path, source_id: str) -> pd.DataFrame:
    """Parse the counts page and its sibling rates and births pages."""
    counts = read_group_table(path)
    rates = read_group_table(path.parent / RATES_FILENAME)
    births = read_live_births(path.parent / BIRTHS_FILENAME)
    rows = []
    for label, condition in CONDITION_LABELS.items():
        if label not in counts or label not in rates:
            raise ValueError(f"{path}: no {label!r} row")
        for period, count_text in counts[label].items():
            if " to " in period:
                start, end = (int(x) for x in period.split(" to "))
                births_key = "All Years"
            else:
                start = end = int(period)
                births_key = period
            cases = _number(count_text)
            if cases is None:
                raise ValueError(f"{path}: missing count for {period}")
            if period not in rates[label] or births_key not in births:
                raise ValueError(f"{path}: {label} {period} has no rate or live births")
            rows.append(
                {
                    "source_id": source_id,
                    "table_id": "annual" if start == end else "pooled",
                    "geography_level": "state",
                    "geography_code": "MI",
                    "geography_name": "Michigan",
                    "programme": PROGRAMME,
                    "period_start": start,
                    "period_end": end,
                    "condition": condition,
                    "condition_label": label,
                    "stratum_type": "total",
                    "stratum": "all",
                    "stratum_label": "All resident live births",
                    "cases": int(cases),
                    "cases_suppressed": False,
                    "live_births": births[births_key],
                    "prevalence_per_10000": _number(rates[label][period]),
                    "prevalence_type": "crude",
                    "pregnancy_outcomes": "live births",
                    "source_page": f"{path.name}; {RATES_FILENAME}; {BIRTHS_FILENAME}",
                    "notes": NOTES,
                }
            )
    return rows_to_estimates(rows)


__all__ = ["CONDITION_LABELS", "parse_mbdr", "read_group_table", "read_live_births"]
