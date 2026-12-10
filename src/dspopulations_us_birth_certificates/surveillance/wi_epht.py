# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse Wisconsin trisomy 21 counts from the state's tracking data download.

AI-assisted module by Claude Code (Opus 5.5).

Wisconsin's Environmental Public Health Tracking programme publishes a CSV of
10 birth defects in overlapping five-year windows, from 2004-2008 onwards.
Each window has rows by infant sex, maternal race, maternal Hispanic origin
and maternal age. Each of those four groupings repeats the all-births total
as "Combined".

The data page says:

- counts come from Wisconsin vital records and hospital records, so they are
  not independent of birth certificates;
- defects are identified from ICD-10 codes with NBDPN specifications;
- the Wisconsin Birth Defects Registry collects defects found from birth to
  age 2, and was opt-in until September 2017 and opt-out after that;
- the rate is the five-year count divided by live births, times 10,000;
- rates are suppressed when the count is 3 or less.

The CSV prints counts and rates of 1 to 3 even so, and they are kept as
printed. Live births are not printed. Race and Hispanic origin are separate
columns, so each race group includes Hispanic mothers.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    rows_to_estimates,
)

PROGRAMME = "Wisconsin Birth Defects Registry (Environmental Public Health Tracking)"
TOPIC = "Trisomy 21"
FIPS = "55"
TOTAL = "Combined"
# CSV column -> (table_id and stratum_type, {printed value: stratum code}).
GROUPINGS: dict[str, tuple[str, dict[str, str]]] = {
    "Infant_Sex": (
        "infant_sex",
        {"Male": "male", "Female": "female", "Unknown": "unknown"},
    ),
    "Maternal_Race": (
        "maternal_race",
        {"White": "white", "Black": "black", "Other": "other", "Unknown": "unknown"},
    ),
    "Maternal_Ethnicity": (
        "maternal_ethnicity",
        {"Hispanic": "hispanic", "non-Hispanic": "non_hispanic", "Unknown": "unknown"},
    ),
    "AGE_CAT": (
        "maternal_age",
        {
            "<20": "lt20",
            "20-24": "20_24",
            "25-29": "25_29",
            "30-34": "30_34",
            "35-39": "35_39",
            "40+": "ge40",
            "Unknown": "unknown",
        },
    ),
}
REQUIRED = {
    "Fips",
    "Topic",
    "Year",
    "Count",
    "Crude Rate",
    "Lower Limit",
    "Upper Limit",
}
NOTES = (
    "Five-year count from Wisconsin vital records and hospital records, so not "
    "independent of birth certificates. ICD-10 with NBDPN specifications; "
    "registry collects defects found from birth to age 2; opt-in reporting "
    "until September 2017, opt-out after. Live births not printed."
)


def _number(text: str) -> float | None:
    text = text.strip()
    return None if text == "" else float(text)


def parse_wi_epht(path: Path, source_id: str) -> pd.DataFrame:
    """Return trisomy 21 rows for each five-year window and grouping."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError(f"{path}: empty file")
    missing = (REQUIRED | GROUPINGS.keys()) - records[0].keys()
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    out = []
    for record in records:
        if record["Topic"].strip() != TOPIC:
            continue
        if record["Fips"].strip() != FIPS:
            raise ValueError(f"{path}: unexpected FIPS {record['Fips']!r}")
        filled = [column for column in GROUPINGS if record[column].strip()]
        if len(filled) != 1:
            raise ValueError(f"{path}: row has groupings {filled}: {record}")
        column = filled[0]
        table_id, codes = GROUPINGS[column]
        label = record[column].strip()
        if label == TOTAL:
            stratum_type, stratum, stratum_label = "total", "all", "All births"
        elif label in codes:
            stratum_type, stratum, stratum_label = table_id, codes[label], label
        else:
            raise ValueError(f"{path}: unknown {column} value {label!r}")
        start_text, _, end_text = record["Year"].strip().partition("-")
        count = _number(record["Count"])
        out.append(
            {
                "source_id": source_id,
                "table_id": table_id,
                "geography_level": "state",
                "geography_code": "WI",
                "geography_name": "Wisconsin",
                "programme": PROGRAMME,
                "period_start": int(start_text),
                "period_end": int(end_text),
                "condition": CONDITION_TRISOMY_21,
                "condition_label": TOPIC,
                "stratum_type": stratum_type,
                "stratum": stratum,
                "stratum_label": stratum_label,
                "cases": None if count is None else int(count),
                "cases_suppressed": count is None,
                "prevalence_per_10000": _number(record["Crude Rate"]),
                "prevalence_ci_lower": _number(record["Lower Limit"]),
                "prevalence_ci_upper": _number(record["Upper Limit"]),
                "prevalence_type": "crude",
                "pregnancy_outcomes": "live births",
                "source_page": f"CSV column {column}",
                "notes": NOTES,
            }
        )
    if not out:
        raise ValueError(f"{path}: no {TOPIC!r} rows")
    return rows_to_estimates(out)


__all__ = ["GROUPINGS", "parse_wi_epht"]
