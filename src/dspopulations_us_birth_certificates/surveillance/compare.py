# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Line surveillance estimates up with birth certificate counts by state.

AI-assisted module by Claude Code (Opus 5.5).

The certificate side is the CDC WONDER state-by-year extract in
``data/us-births-wonder-state-year-2016-2024.csv``. Its Down syndrome count
is confirmed plus pending checkbox entries (``ds_cp``) among live births by
state of residence. WONDER suppresses sub-national counts from 1 to 9 and
shows zeros, so a suppressed year adds between 1 and 9 cases. A period with a
suppressed year gets lower and upper bounds rather than a point count.

The comparison reports three ratios:

``coverage_ratio``
    surveillance live births divided by certificate live births for the same
    state and years. A value far from 1 means the programme covers part of
    the state (California's programme covers 10 counties) or uses another
    birth population (military families).
``certificate_to_surveillance``
    certificate prevalence divided by surveillance prevalence. It is not
    recording sensitivity. Many programmes count fetal deaths and
    terminations, which no live-birth certificate can record, and programmes
    differ in case finding. Read it with the programme metadata.
``implied_to_certificate_births``
    for a source that prints a rate but no live births, cases divided by
    the rate gives the denominator the source used. This column divides that
    implied denominator by certificate live births. A value far from 1 means
    the printed rate and count do not fit the state's births, so the rate
    should not be used without checking the source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.surveillance.schema import GEOGRAPHY_CODES

DEFAULT_WONDER_STATE_YEAR = Path("data/us-births-wonder-state-year-2016-2024.csv")
WONDER_SUPPRESSED_RANGE = (1, 9)
# A programme whose live births are within this band of the state's
# certificate births is treated as statewide for the comparison.
STATEWIDE_COVERAGE_BAND = (0.95, 1.05)

COMPARISON_COLUMNS: tuple[str, ...] = (
    "source_id",
    "table_id",
    "geography_code",
    "geography_name",
    "period_start",
    "period_end",
    "surveillance_cases",
    "surveillance_cases_suppressed",
    "surveillance_live_births",
    "surveillance_prevalence_per_10000",
    "certificate_years_available",
    "certificate_years_suppressed",
    "certificate_live_births",
    "certificate_cases",
    "certificate_cases_lower",
    "certificate_cases_upper",
    "certificate_prevalence_per_10000",
    "certificate_prevalence_lower",
    "certificate_prevalence_upper",
    "coverage_ratio",
    "statewide",
    "implied_to_certificate_births",
    "certificate_to_surveillance",
    "certificate_to_surveillance_lower",
    "certificate_to_surveillance_upper",
)


def load_wonder_state_year(path: Path = DEFAULT_WONDER_STATE_YEAR) -> pd.DataFrame:
    """Read the WONDER extract and add geography codes and numeric counts."""
    frame = pd.read_csv(path, dtype=str)
    expected = {"state", "year", "births", "ds_cp", "ds_cp_status"}
    missing = expected - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    unknown = set(frame["state"]) - set(GEOGRAPHY_CODES)
    if unknown:
        raise ValueError(f"{path}: unknown state names {sorted(unknown)}")
    statuses = set(frame["ds_cp_status"])
    if not statuses <= {"observed", "suppressed", "zero"}:
        raise ValueError(f"{path}: unexpected statuses {sorted(statuses)}")
    out = pd.DataFrame(
        {
            "geography_code": frame["state"].map(GEOGRAPHY_CODES),
            "year": frame["year"].astype(int),
            "births": frame["births"].astype(int),
            "ds_cp_status": frame["ds_cp_status"],
        }
    )
    out["ds_cp"] = pd.to_numeric(
        frame["ds_cp"].where(frame["ds_cp_status"] != "suppressed")
    )
    out.loc[out["ds_cp_status"] == "zero", "ds_cp"] = 0
    out["ds_cp"] = out["ds_cp"].astype("Int64")
    if out.duplicated(["geography_code", "year"]).any():
        raise ValueError(f"{path}: duplicate state-year rows")
    return out


def certificate_period(
    wonder: pd.DataFrame, code: str, start: int, end: int
) -> dict[str, object]:
    """Sum certificate births and cases for one state over a year range."""
    years = set(range(start, end + 1))
    rows = wonder[(wonder["geography_code"] == code) & wonder["year"].isin(years)]
    available = len(rows)
    result: dict[str, object] = {
        "certificate_years_available": available,
        "certificate_years_suppressed": pd.NA,
        "certificate_live_births": pd.NA,
        "certificate_cases": pd.NA,
        "certificate_cases_lower": pd.NA,
        "certificate_cases_upper": pd.NA,
    }
    if available != len(years):
        return result
    suppressed = int((rows["ds_cp_status"] == "suppressed").sum())
    observed = int(rows["ds_cp"].dropna().sum())
    low, high = WONDER_SUPPRESSED_RANGE
    result.update(
        certificate_years_suppressed=suppressed,
        certificate_live_births=int(rows["births"].sum()),
        certificate_cases=observed if suppressed == 0 else pd.NA,
        certificate_cases_lower=observed + low * suppressed,
        certificate_cases_upper=observed + high * suppressed,
    )
    return result


def compare_with_certificates(
    estimates: pd.DataFrame, wonder: pd.DataFrame
) -> pd.DataFrame:
    """Compare every total-stratum surveillance row with certificate counts.

    Only rows for states and the District of Columbia can match WONDER, and
    only for the years WONDER covers. Other state rows, and rows for Puerto
    Rico and sub-state areas, are kept with empty certificate fields, so the
    output shows what could not be compared. National, multistate and military
    rows are left out.
    """
    totals = estimates[
        (estimates["stratum_type"] == "total")
        & (estimates["geography_level"].isin(["state", "substate", "territory"]))
    ]
    totals = _one_total_per_period(totals)
    records = []
    for row in iter_rows(totals, index=False):
        code = str(row.geography_code)
        # The Atlanta programme covers part of Georgia; WONDER has no county
        # detail here, so it cannot be compared.
        certificate = (
            certificate_period(wonder, code, int(row.period_start), int(row.period_end))
            if code in set(wonder["geography_code"])
            else certificate_period(wonder, "", 0, 0)
        )
        records.append(
            {
                "source_id": row.source_id,
                "table_id": row.table_id,
                "geography_code": code,
                "geography_name": row.geography_name,
                "period_start": row.period_start,
                "period_end": row.period_end,
                "surveillance_cases": row.cases,
                "surveillance_cases_suppressed": row.cases_suppressed,
                "surveillance_live_births": row.live_births,
                "surveillance_prevalence_per_10000": row.prevalence_per_10000,
                **certificate,
            }
        )
    out = pd.DataFrame.from_records(records, columns=list(COMPARISON_COLUMNS))
    return add_ratios(out)


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Add certificate prevalence, coverage and prevalence ratios."""
    out = frame.copy()
    births = pd.to_numeric(out["certificate_live_births"], errors="coerce")
    for cases_column, rate_column in (
        ("certificate_cases", "certificate_prevalence_per_10000"),
        ("certificate_cases_lower", "certificate_prevalence_lower"),
        ("certificate_cases_upper", "certificate_prevalence_upper"),
    ):
        cases = pd.to_numeric(out[cases_column], errors="coerce")
        out[rate_column] = 10_000 * cases / births
    surv_births = pd.to_numeric(out["surveillance_live_births"], errors="coerce")
    out["coverage_ratio"] = surv_births / births
    low, high = STATEWIDE_COVERAGE_BAND
    statewide = out["coverage_ratio"].between(low, high).astype("boolean")
    statewide[out["coverage_ratio"].isna()] = pd.NA
    out["statewide"] = statewide
    printed_rate = pd.to_numeric(
        out["surveillance_prevalence_per_10000"], errors="coerce"
    )
    implied = (
        10_000
        * pd.to_numeric(out["surveillance_cases"], errors="coerce")
        / printed_rate.where(printed_rate > 0)
    )
    out["implied_to_certificate_births"] = implied.where(surv_births.isna()) / births
    # Use cases over births when both are printed; otherwise the printed rate.
    surv_prev = (
        10_000 * pd.to_numeric(out["surveillance_cases"], errors="coerce") / surv_births
    ).fillna(pd.to_numeric(out["surveillance_prevalence_per_10000"], errors="coerce"))
    out["certificate_to_surveillance"] = (
        out["certificate_prevalence_per_10000"] / surv_prev
    )
    out["certificate_to_surveillance_lower"] = (
        out["certificate_prevalence_lower"] / surv_prev
    )
    out["certificate_to_surveillance_upper"] = (
        out["certificate_prevalence_upper"] / surv_prev
    )
    numeric = [
        c
        for c in out.columns
        if c.startswith(
            ("certificate_prevalence", "certificate_to", "coverage", "implied")
        )
    ]
    out[numeric] = out[numeric].replace([np.inf, -np.inf], np.nan)
    return _typed_comparison(out.loc[:, list(COMPARISON_COLUMNS)])


_COMPARISON_TEXT = ("source_id", "table_id", "geography_code", "geography_name")
_COMPARISON_BOOLEAN = ("surveillance_cases_suppressed", "statewide")
_COMPARISON_INTEGER = (
    "period_start",
    "period_end",
    "surveillance_cases",
    "surveillance_live_births",
    "certificate_years_available",
    "certificate_years_suppressed",
    "certificate_live_births",
    "certificate_cases",
    "certificate_cases_lower",
    "certificate_cases_upper",
)


def _typed_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Give every comparison column a nullable type, so empty cells stay typed."""
    out = frame.copy()
    for column in out.columns:
        if column in _COMPARISON_TEXT:
            out[column] = out[column].astype("string")
        elif column in _COMPARISON_BOOLEAN:
            out[column] = out[column].astype("boolean")
        elif column in _COMPARISON_INTEGER:
            out[column] = pd.to_numeric(out[column]).astype("Int64")
        else:
            out[column] = pd.to_numeric(out[column]).astype("Float64")
    return out


RECONCILIATION_COLUMNS: tuple[str, ...] = (
    "geography_code",
    "period_start",
    "period_end",
    "reference_source_id",
    "reference_cases",
    "other_source_id",
    "other_kind",
    "other_cases",
    "difference",
    "relative_difference",
)


def _one_total_per_period(totals: pd.DataFrame) -> pd.DataFrame:
    """Keep one total row per source, area, period and condition.

    A source can print the same total in several tables. The race-and-
    ethnicity table is preferred; otherwise the first table in parser order
    is kept. The sort is stable, so the choice does not depend on the sort
    algorithm.
    """
    ordered = totals.sort_values(
        "table_id", key=lambda s: s != "race_ethnicity", kind="stable"
    )
    return ordered.drop_duplicates(
        ["source_id", "geography_code", "period_start", "period_end", "condition"]
    )


def _pooled_totals(estimates: pd.DataFrame) -> pd.DataFrame:
    totals = estimates[
        (estimates["stratum_type"] == "total") & estimates["cases"].notna()
    ]
    return _one_total_per_period(totals[totals["period_start"] < totals["period_end"]])


def _reconciliation_row(
    reference: dict, other_source_id: str, other_kind: str, other_cases: int
) -> dict:
    reference_cases = int(reference["cases"])
    difference = other_cases - reference_cases
    return {
        "geography_code": reference["geography_code"],
        "period_start": reference["period_start"],
        "period_end": reference["period_end"],
        "reference_source_id": reference["source_id"],
        "reference_cases": reference_cases,
        "other_source_id": other_source_id,
        "other_kind": other_kind,
        "other_cases": other_cases,
        "difference": difference,
        "relative_difference": difference / reference_cases
        if reference_cases
        else np.nan,
    }


def reconcile_counts(
    estimates: pd.DataFrame, releases: dict[str, str] | None = None
) -> pd.DataFrame:
    """Compare each pooled total with other counts for the same area and years.

    Two kinds of comparison are made for every pooled (multi-year) total:

    ``annual_sum``
        the sum of an annual series, when it covers every year of the period;
    ``same_period``
        a pooled total from another source for exactly the same years.

    Counts from one programme should agree when they come from the same data
    vintage. Differences show later case additions, changed case definitions,
    different data sources within a state or extraction errors. ``releases``
    maps source IDs to releases; two sources from one release are the same
    publication in two formats, which ``build.cross_source_checks`` compares,
    so they are skipped here. In a ``same_period`` pair the NBDPN source is
    the reference.
    """
    releases = releases or {}
    totals = estimates[
        (estimates["stratum_type"] == "total") & estimates["cases"].notna()
    ]
    # Some reports print one year's total in both their tables, so keep one
    # row per year before summing a series.
    annual = _one_total_per_period(
        totals[totals["period_start"] == totals["period_end"]]
    )
    pooled = _pooled_totals(estimates)
    records = []
    for key, series in annual.groupby(
        ["geography_code", "condition", "source_id"], sort=True
    ):
        # Grouping by a list of columns gives a tuple key.
        assert isinstance(key, tuple)
        code, condition, annual_id = key
        by_year = series.set_index("period_start")["cases"]
        matches = pooled[
            (pooled["geography_code"] == code) & (pooled["condition"] == condition)
        ]
        for row in matches.to_dict("records"):
            years = range(int(row["period_start"]), int(row["period_end"]) + 1)
            if not all(year in by_year.index for year in years):
                continue
            total = int(sum(int(by_year[year]) for year in years))
            records.append(
                _reconciliation_row(row, str(annual_id), "annual_sum", total)
            )

    keys = ["geography_code", "condition", "period_start", "period_end"]
    for _, group in pooled.groupby(keys, sort=True):
        rows = sorted(
            group.to_dict("records"),
            key=lambda r: (not str(r["source_id"]).startswith("nbdpn"), r["source_id"]),
        )
        for i, reference in enumerate(rows):
            for other in rows[i + 1 :]:
                ref_release = releases.get(reference["source_id"])
                if ref_release and ref_release == releases.get(other["source_id"]):
                    continue
                records.append(
                    _reconciliation_row(
                        reference,
                        str(other["source_id"]),
                        "same_period",
                        int(other["cases"]),
                    )
                )
    out = pd.DataFrame.from_records(records, columns=list(RECONCILIATION_COLUMNS))
    return out.sort_values(
        ["geography_code", "period_start", "period_end", "other_kind"],
        ignore_index=True,
    )


__all__ = [
    "COMPARISON_COLUMNS",
    "RECONCILIATION_COLUMNS",
    "reconcile_counts",
    "DEFAULT_WONDER_STATE_YEAR",
    "STATEWIDE_COVERAGE_BAND",
    "WONDER_SUPPRESSED_RANGE",
    "add_ratios",
    "certificate_period",
    "compare_with_certificates",
    "load_wonder_state_year",
]
