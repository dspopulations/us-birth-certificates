# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parse annual Down syndrome counts from the New York State Birth Defects Registry.

AI-assisted module by Claude Code (Opus 5.5).

The New York State Department of Health publishes "Birth Defect Prevalence"
on its open data portal (dataset ``mz8x-255x``, birth years 1992-2022). The
manifest stores one API query that selects the trisomy 21 rows as CSV.

The registry counts children born alive to New York residents and matched
with a birth certificate. Conditions are reportable to age two, so the latest
birth years can rise in later releases. The NBDPN 2026 table describes the
registry's trisomy 21 surveillance as passive and statewide. Fetal deaths and
terminations are not counted.

Each year has five rows: all births, male and female births, New York City
and the rest of the state. They become the ``total`` stratum, the
``infant_sex`` strata and two sub-state areas.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from dspopulations_us_birth_certificates.surveillance.schema import (
    CONDITION_TRISOMY_21,
    geography_level,
    geography_name,
    rows_to_estimates,
)

CONDITION_LABELS = {"Trisomy 21 (Down syndrome)": CONDITION_TRISOMY_21}
PROGRAMME = "New York State Birth Defects Registry"
RESIDENCE_CODES = {
    "All": "NY",
    "NYC": "NY-NYC",
    "NYS excluding NYC": "NY-XNYC",
}
SEX_STRATA = {"Male": "male", "Female": "female"}
NOTES = (
    "Children born alive to New York residents and matched with a birth "
    "certificate; reportable to age two, so recent years can rise in later "
    "releases. Passive surveillance (NBDPN 2026)."
)


def parse_ny_bdr(path: Path, source_id: str) -> pd.DataFrame:
    """Return annual rows by area and infant sex."""
    with path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    expected = {
        "year",
        "birth_defect_name",
        "sex",
        "residence",
        "birth_defect_count",
        "live_births",
        "prevalence",
    }
    if not records or set(records[0]) != expected:
        raise ValueError(f"{path}: unexpected columns")
    rows = []
    for record in records:
        label = record["birth_defect_name"].strip()
        if label not in CONDITION_LABELS:
            raise ValueError(f"{path}: unexpected defect {label!r}")
        residence = " ".join(record["residence"].split())
        sex = record["sex"].strip()
        if residence not in RESIDENCE_CODES:
            raise ValueError(f"{path}: unexpected residence {residence!r}")
        if sex != "All" and residence != "All":
            raise ValueError(f"{path}: unexpected sex by area row")
        code = RESIDENCE_CODES[residence]
        if sex == "All":
            stratum_type, stratum, stratum_label = "total", "all", "All births"
        elif sex in SEX_STRATA:
            stratum_type, stratum, stratum_label = "infant_sex", SEX_STRATA[sex], sex
        else:
            raise ValueError(f"{path}: unexpected sex {sex!r}")
        year = int(record["year"])
        rows.append(
            {
                "source_id": source_id,
                "table_id": "annual",
                "geography_level": geography_level(code),
                "geography_code": code,
                "geography_name": geography_name(code),
                "programme": PROGRAMME,
                "period_start": year,
                "period_end": year,
                "condition": CONDITION_LABELS[label],
                "condition_label": label,
                "stratum_type": stratum_type,
                "stratum": stratum,
                "stratum_label": stratum_label,
                "cases": int(record["birth_defect_count"]),
                "cases_suppressed": False,
                "live_births": int(record["live_births"]),
                "prevalence_per_10000": float(record["prevalence"]),
                "prevalence_type": "crude",
                "pregnancy_outcomes": "live births",
                "source_page": "health.data.ny.gov dataset mz8x-255x",
                "notes": NOTES,
            }
        )
    return rows_to_estimates(rows)


__all__ = ["CONDITION_LABELS", "parse_ny_bdr"]
