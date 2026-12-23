# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse annual Down syndrome counts from the Texas Birth Defects Registry.

AI-assisted module by Claude Code (Opus 5.5).

Table 2A of the Texas Birth Defects Registry annual report gives, for each
defect and delivery year, the number of cases and the prevalence per 10,000
live births. The registry finds cases by active review of medical records. Its
case definition includes live births, stillbirths and terminations at any
gestation, and only definite diagnoses (see the NBDPN 2026 Texas comments).

The table does not print live births, so ``live_births`` stays missing. The
rate is kept as printed, to two decimal places. Editions from 1999-2023 add a
95% confidence interval in columns E to G and print ``--`` for suppressed
counts. Each edition revises earlier years, so the source ID names the
edition. The workbook is read with the standard library (see ``xlsx.py``).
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

CONDITION_LABELS = {"Down syndrome (trisomy 21)": CONDITION_TRISOMY_21}
PROGRAMME = "Texas Birth Defects Registry"
NOTES = (
    "Table 2A, single delivery years. Active surveillance from medical records. "
    "Cases include live births, stillbirths and terminations at any gestation; "
    "definite diagnoses only. Live births are not printed in this table."
)


Row = tuple[int | None, float | None, float | None, float | None]


def _value(text: str | None, kind: type) -> int | float | None:
    if text is None or text.strip() in {"", "--", "\u2013", "-"}:
        return None
    number = float(text)
    return int(number) if kind is int else round(number, 2)


def read_table_2a(path: Path) -> dict[str, dict[int, Row]]:
    """Return ``{defect label: {year: (cases, rate, ci_lower, ci_upper)}}``.

    Suppressed cases and absent intervals are ``None``.

    Labels repeat when a block breaks across a printed page, so the last
    label is carried forward and repeated blocks merge. A label alone on its
    row is a title, a body-system heading or a footnote. Any other row must
    give a year, a count and a rate, or the file is rejected.
    """
    rows = read_sheet_cells(path)
    series: dict[str, dict[int, Row]] = {}
    label: str | None = None
    for index in sorted(rows):
        cells = rows[index]
        if cells.keys() == {0} or cells.get(1) == "Year":
            label = None
            continue
        if 0 in cells:
            label = " ".join(cells[0].split())
        # Four digits only: a raised footnote mark can read as a fifth.
        if (
            label is None
            or not {1, 2, 3} <= cells.keys()
            or not re.fullmatch(r"\d{4}", cells[1])
        ):
            raise ValueError(
                f"{path}: row {index} under {label!r} is not a year, count and "
                f"rate: {list(cells.values())}"
            )
        year = int(cells[1])
        if year in series.get(label, {}):
            raise ValueError(f"{path}: {label} repeats year {year}")
        cases = _value(cells.get(2), int)
        rate = _value(cells.get(3), float)
        lower = _value(cells.get(4), float)
        upper = _value(cells.get(6), float)
        series.setdefault(label, {})[year] = (
            None if cases is None else int(cases),
            rate,
            lower,
            upper,
        )
    return series


def parse_tbdr_table_2a(path: Path, source_id: str) -> pd.DataFrame:
    """Return one total-stratum row per delivery year for trisomy 21."""
    series = read_table_2a(path)
    rows = []
    for label, condition in CONDITION_LABELS.items():
        if label not in series:
            raise ValueError(f"{path}: no {label!r} block")
        for year, (cases, rate, lower, upper) in sorted(series[label].items()):
            rows.append(
                {
                    "source_id": source_id,
                    "table_id": "annual",
                    "geography_level": "state",
                    "geography_code": "TX",
                    "geography_name": "Texas",
                    "programme": PROGRAMME,
                    "period_start": year,
                    "period_end": year,
                    "condition": condition,
                    "condition_label": label,
                    "stratum_type": "total",
                    "stratum": "all",
                    "stratum_label": "All births",
                    "cases": cases,
                    "cases_suppressed": cases is None,
                    "prevalence_per_10000": rate,
                    "prevalence_ci_lower": lower,
                    "prevalence_ci_upper": upper,
                    "prevalence_type": "crude",
                    "pregnancy_outcomes": "live births, stillbirths, terminations",
                    "source_page": "Table 2A",
                    "notes": NOTES,
                }
            )
    return rows_to_estimates(rows)


__all__ = ["CONDITION_LABELS", "parse_tbdr_table_2a", "read_table_2a"]
