# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse annual Down syndrome counts for Puerto Rico.

AI-assisted module by Claude Code (Opus 5.5).

The Puerto Rico Institute of Statistics publishes "Prevalencia de Síndrome de
Down en Puerto Rico 2001-2021", a one-sheet workbook from the Department of
Health's birth defects surveillance system (Sistema de Vigilancia y
Prevención de Defectos Congénitos, SVPDC). It answers a data request dated
17 February 2022. Each row gives a birth year, the number of cases, live
births in Puerto Rico and prevalence per 10,000 live births. The years 2020
and 2021 are marked preliminary.

The product page describes the cases as children born in Puerto Rico with a
diagnosis of Down syndrome by karyotype, suspicion or clinical findings. The
workbook does not say whether fetal deaths or terminations are counted. CDC
WONDER natality data do not cover Puerto Rico, so these rows have no
certificate comparison.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    rows_to_estimates,
)
from dspopulations_us_birth_certificates.surveillance.xlsx import read_sheet_cells

PROGRAMME = "Sistema de Vigilancia y Prevención de Defectos Congénitos (SVPDC)"
HEADINGS = ("Casos", "Nacimientos vivos PR", "Prevalencia")
PRELIMINARY_MARK = "*"
_YEAR = re.compile(r"(\d{4})\**")
NOTES = (
    "Children born in Puerto Rico with Down syndrome diagnosed by karyotype, "
    "suspicion or clinical findings (product page). Pregnancy outcomes counted "
    "are not stated in the workbook. Data request dated 17 February 2022."
)


def parse_pr_svpdc(path: Path, source_id: str) -> pd.DataFrame:
    """Return one total row per birth year, with cases and live births.

    Below the headings, a label alone on its row is a footnote unless it is a
    year. Any other row must give a year and all three values, or the file is
    rejected.
    """
    rows = read_sheet_cells(path)
    heading_row = next(
        (
            index
            for index, cells in rows.items()
            if cells.get(1) == HEADINGS[0] and cells.get(2) == HEADINGS[1]
        ),
        None,
    )
    if heading_row is None or not rows[heading_row].get(3, "").startswith(HEADINGS[2]):
        raise ValueError(f"{path}: expected headings {HEADINGS} in columns B-D")
    out = []
    for index in sorted(rows):
        if index <= heading_row:
            continue
        cells = rows[index]
        label = cells.get(0, "")
        match = _YEAR.fullmatch(label)
        if match is None and cells.keys() == {0}:
            continue
        if match is None or not {1, 2, 3} <= cells.keys():
            raise ValueError(
                f"{path}: row {index} labelled {label!r} is not a year, count, "
                f"live births and rate: {list(cells.values())}"
            )
        year = int(match[1])
        notes = NOTES
        if label.endswith(PRELIMINARY_MARK):
            notes += " Preliminary data."
        out.append(
            {
                "source_id": source_id,
                "table_id": "annual",
                "geography_level": "territory",
                "geography_code": "PR",
                "geography_name": "Puerto Rico",
                "programme": PROGRAMME,
                "period_start": year,
                "period_end": year,
                "condition": CONDITION_TRISOMY_21,
                "condition_label": "Síndrome de Down",
                "stratum_type": "total",
                "stratum": "all",
                "stratum_label": "All births",
                "cases": int(float(cells[1])),
                "cases_suppressed": False,
                "live_births": int(float(cells[2])),
                "prevalence_per_10000": round(float(cells[3]), 2),
                "prevalence_type": "crude",
                "pregnancy_outcomes": "not stated",
                "source_page": f"sheet 1, row {index}",
                "notes": notes,
            }
        )
    if not out:
        raise ValueError(f"{path}: no year rows below the headings")
    return rows_to_estimates(out)


__all__ = ["parse_pr_svpdc"]
