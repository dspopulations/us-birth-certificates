# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared table definitions for published surveillance estimates.

AI-assisted module by Claude Code (Opus 5.5).

Every parser returns rows with ``ESTIMATE_COLUMNS``. One row holds one
published value set: a source, a reporting area, a period of delivery years,
a condition and a stratum. A suppressed count stays missing. Its printed upper
bound goes in ``cases_upper_bound``; it is never replaced by zero or a guess.

``PROGRAMME_COLUMNS`` describes a programme as one source reports it. Methods
change between reports, so the key is ``(source_id, geography_code)``.

``validate_estimates`` checks types, vocabularies and arithmetic. It checks
the printed prevalence against cases and births only within rounding error.
It does not check that a value is correct; the source comparisons do that.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

CONDITION_TRISOMY_21 = "trisomy_21"

ESTIMATE_COLUMNS: tuple[str, ...] = (
    "source_id",
    "table_id",
    "geography_level",
    "geography_code",
    "geography_name",
    "programme",
    "period_start",
    "period_end",
    "condition",
    "condition_label",
    "stratum_type",
    "stratum",
    "stratum_label",
    "cases",
    "cases_suppressed",
    "cases_upper_bound",
    "cases_suppression_symbol",
    "live_births",
    "prevalence_per_10000",
    "prevalence_ci_lower",
    "prevalence_ci_upper",
    "prevalence_type",
    "estimated_annual_cases",
    "estimated_annual_cases_ci_lower",
    "estimated_annual_cases_ci_upper",
    "pregnancy_outcomes",
    "source_page",
    "notes",
)

PROGRAMME_COLUMNS: tuple[str, ...] = (
    "source_id",
    "geography_code",
    "geography_name",
    "programme",
    "year_started",
    "population_covered_annually",
    "surveillance_method",
    "ascertainment",
    "pregnancy_outcomes",
    "includes_fetal_deaths",
    "includes_terminations",
    "live_birth_limits",
    "fetal_death_limits",
    "termination_limits",
    "case_age_limit",
    "conditions_covered",
    "source_page",
    "notes",
)

SOURCE_COLUMNS: tuple[str, ...] = (
    "source_id",
    "family",
    "release",
    "title",
    "publisher",
    "published",
    "url",
    "filename",
    "sha256",
    "bytes",
    "checked_on",
    "description",
)

GEOGRAPHY_LEVELS = frozenset(
    {"state", "territory", "substate", "military", "multistate", "national"}
)

# ``maternal_race`` and ``maternal_ethnicity`` are for sources that tabulate
# race and Hispanic origin separately, so a race group includes Hispanic
# mothers. ``maternal_race_ethnicity`` groups are mutually exclusive.
STRATUM_TYPES = frozenset(
    {
        "total",
        "maternal_race_ethnicity",
        "sponsor_race_ethnicity",
        "maternal_race",
        "maternal_ethnicity",
        "maternal_age",
        "infant_sex",
    }
)

# Stratum codes by type. Labels stay as printed in ``stratum_label``.
STRATA: Mapping[str, frozenset[str]] = {
    "total": frozenset({"all"}),
    "maternal_race_ethnicity": frozenset(
        {
            "nh_white",
            "nh_black",
            "hispanic",
            "nh_api",
            "nh_asian",
            "nh_nhopi",
            "nh_aian",
            "nh_multiple",
            "other_unknown",
        }
    ),
    "maternal_age": frozenset(
        {
            "lt35",
            "ge35",
            "lt20",
            "20_24",
            "25_29",
            "30_34",
            "35_39",
            "ge40",
            "40_44",
            "ge45",
            "unknown",
        }
    ),
    "sponsor_race_ethnicity": frozenset(
        {"nh_white", "nh_black", "hispanic", "nh_api", "nh_aian"}
    ),
    "maternal_race": frozenset({"white", "black", "other", "unknown"}),
    "maternal_ethnicity": frozenset({"hispanic", "non_hispanic", "unknown"}),
    "infant_sex": frozenset({"male", "female", "unknown"}),
}

# ``crude`` is cases divided by live births. Adjusted estimates name what they
# standardise for, such as ``adjusted_maternal_age_race_ethnicity``.
PREVALENCE_TYPES_PREFIXES = ("crude", "adjusted_")

# Two-letter postal codes, plus codes for the reporting areas that are not
# whole states. ``GA-MACDP`` is the Metropolitan Atlanta Congenital Defects
# Program. The 2024 NBDPN directory says it covers births to residents of
# three central counties of metropolitan Atlanta, not all of Georgia.
GEOGRAPHY_CODES: Mapping[str, str] = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Puerto Rico": "PR",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
    "Metropolitan Atlanta": "GA-MACDP",
    "New York City": "NY-NYC",
    "New York State excluding New York City": "NY-XNYC",
    "Department of Defense": "DOD",
    "United States": "US",
}

GEOGRAPHY_LEVEL_BY_CODE: Mapping[str, str] = {
    "PR": "territory",
    "GA-MACDP": "substate",
    "NY-NYC": "substate",
    "NY-XNYC": "substate",
    "DOD": "military",
    "US": "national",
}


def geography_level(code: str) -> str:
    """Return the level for a geography code; postal codes are states."""
    return GEOGRAPHY_LEVEL_BY_CODE.get(code, "state")


def geography_code(name: str) -> str:
    """Map a printed area name to its code, ignoring case and spacing.

    Report headings use several names for the Atlanta programme and the
    military programme. Unknown names raise, so a new area is reviewed rather
    than dropped.
    """
    cleaned = " ".join(name.replace(" ", " ").split()).strip()
    aliases = {
        "cdc/macdp": "Metropolitan Atlanta",
        "cdc": "Metropolitan Atlanta",
        "macdp": "Metropolitan Atlanta",
        "metropolitan atlanta": "Metropolitan Atlanta",
        "georgia (metropolitan atlanta)": "Metropolitan Atlanta",
        "metropolitan atlanta congenital defects program": "Metropolitan Atlanta",
        "georgia (metropolitan atlanta congenital defects program)": (
            "Metropolitan Atlanta"
        ),
        "centers for disease control and prevention": "Metropolitan Atlanta",
        "dod": "Department of Defense",
        "department of defense": "Department of Defense",
        "u.s. department of defense": "Department of Defense",
    }
    lowered = cleaned.lower()
    if lowered in aliases:
        cleaned = aliases[lowered]
    for known, code in GEOGRAPHY_CODES.items():
        if known.lower() == cleaned.lower():
            return code
    raise KeyError(f"Unknown surveillance geography: {name!r}")


def geography_name(code: str) -> str:
    """Return the canonical area name for a geography code."""
    for name, known in GEOGRAPHY_CODES.items():
        if known == code:
            return name
    raise KeyError(f"Unknown surveillance geography code: {code!r}")


INTEGER_ESTIMATE_COLUMNS: tuple[str, ...] = (
    "period_start",
    "period_end",
    "cases",
    "cases_upper_bound",
    "live_births",
    "estimated_annual_cases",
    "estimated_annual_cases_ci_lower",
    "estimated_annual_cases_ci_upper",
)


def empty_estimates() -> pd.DataFrame:
    """Return an empty estimates frame with the shared column order."""
    return coerce_estimates(pd.DataFrame(columns=list(ESTIMATE_COLUMNS)))


INTEGER_PROGRAMME_COLUMNS = ("year_started", "source_page")
BOOLEAN_PROGRAMME_COLUMNS = ("includes_fetal_deaths", "includes_terminations")


def coerce_programmes(frame: pd.DataFrame) -> pd.DataFrame:
    """Order the columns and set nullable types; add missing columns."""
    out = frame.copy()
    for column in PROGRAMME_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    extra = sorted(set(out.columns) - set(PROGRAMME_COLUMNS))
    if extra:
        raise ValueError(f"Unexpected programme columns: {extra}")
    out = out.loc[:, list(PROGRAMME_COLUMNS)]
    for column in INTEGER_PROGRAMME_COLUMNS:
        out[column] = pd.to_numeric(out[column]).astype("Int64")
    for column in BOOLEAN_PROGRAMME_COLUMNS:
        out[column] = out[column].astype("boolean")
    numeric = {*INTEGER_PROGRAMME_COLUMNS, *BOOLEAN_PROGRAMME_COLUMNS}
    for column in PROGRAMME_COLUMNS:
        if column not in numeric:
            out[column] = out[column].astype("string")
    return out.reset_index(drop=True)


def coerce_estimates(frame: pd.DataFrame) -> pd.DataFrame:
    """Order the columns and set nullable types; add missing optional columns."""
    out = frame.copy()
    for column in ESTIMATE_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    extra = sorted(set(out.columns) - set(ESTIMATE_COLUMNS))
    if extra:
        raise ValueError(f"Unexpected estimate columns: {extra}")
    out = out.loc[:, list(ESTIMATE_COLUMNS)]
    for column in INTEGER_ESTIMATE_COLUMNS:
        out[column] = pd.to_numeric(out[column]).astype("Int64")
    for column in (
        "prevalence_per_10000",
        "prevalence_ci_lower",
        "prevalence_ci_upper",
    ):
        out[column] = pd.to_numeric(out[column]).astype("Float64")
    out["cases_suppressed"] = out["cases_suppressed"].astype("boolean")
    numeric = {
        *INTEGER_ESTIMATE_COLUMNS,
        "prevalence_per_10000",
        "prevalence_ci_lower",
        "prevalence_ci_upper",
        "cases_suppressed",
    }
    text_columns = [c for c in ESTIMATE_COLUMNS if c not in numeric]
    for column in text_columns:
        out[column] = out[column].astype("string")
    return out


def read_estimates_csv(path: Path) -> pd.DataFrame:
    """Read a CSV with ``ESTIMATE_COLUMNS`` into the shared types."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if tuple(frame.columns) != ESTIMATE_COLUMNS:
        raise ValueError(f"{path} columns do not follow ESTIMATE_COLUMNS")
    flags = {"True": True, "False": False}
    unknown = set(frame["cases_suppressed"].dropna()) - set(flags)
    if unknown:
        raise ValueError(f"{path}: cases_suppressed must be True or False: {unknown}")
    frame["cases_suppressed"] = frame["cases_suppressed"].map(flags)
    return coerce_estimates(frame)


def rows_to_estimates(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a typed estimates frame from parser rows."""
    records = list(rows)
    if not records:
        return empty_estimates()
    return coerce_estimates(pd.DataFrame.from_records(records))


def prevalence_matches(
    cases: int, births: int, printed: float, *, decimals: int = 1, slack: float = 0.0
) -> bool:
    """Check a printed rate per 10,000 against cases and births.

    A value printed to ``decimals`` places may differ from the exact rate by
    half a unit in the last place. ``slack`` allows for sources that round
    the denominator or compute the rate from an unprinted denominator.
    """
    if births <= 0:
        return False
    exact = 10_000 * cases / births
    tolerance = 0.5 * 10 ** (-decimals) + slack + 1e-9
    return math.isclose(exact, printed, abs_tol=tolerance)


KEY_COLUMNS: tuple[str, ...] = (
    "source_id",
    "table_id",
    "geography_code",
    "period_start",
    "period_end",
    "condition",
    "stratum_type",
    "stratum",
)


def validate_estimates(frame: pd.DataFrame, *, rate_slack: float = 0.0) -> list[str]:
    """Return a list of problems; an empty list means the rows passed.

    The checks are structural: required fields, vocabularies, unique keys,
    suppression consistency and printed-rate arithmetic. ``rate_slack`` is
    added to the rounding tolerance for the rate check.
    """
    problems: list[str] = []
    missing = [c for c in ESTIMATE_COLUMNS if c not in frame.columns]
    if missing:
        return [f"missing columns: {missing}"]

    required = [
        "source_id",
        "table_id",
        "geography_level",
        "geography_code",
        "period_start",
        "period_end",
        "condition",
        "stratum_type",
        "stratum",
        "prevalence_type",
    ]
    for column in required:
        n_missing = int(frame[column].isna().sum())
        if n_missing:
            problems.append(f"{column}: {n_missing} missing values")

    bad_levels = set(frame["geography_level"].dropna()) - GEOGRAPHY_LEVELS
    if bad_levels:
        problems.append(f"unknown geography levels: {sorted(bad_levels)}")
    known_codes = set(GEOGRAPHY_CODES.values())
    bad_codes = set(frame["geography_code"].dropna()) - known_codes
    if bad_codes:
        problems.append(f"unknown geography codes: {sorted(bad_codes)}")
    bad_types = set(frame["stratum_type"].dropna()) - STRATUM_TYPES
    if bad_types:
        problems.append(f"unknown stratum types: {sorted(bad_types)}")
    for stratum_type, allowed in STRATA.items():
        values = set(frame.loc[frame["stratum_type"] == stratum_type, "stratum"])
        bad = {v for v in values if not pd.isna(v)} - allowed
        if bad:
            problems.append(f"unknown {stratum_type} strata: {sorted(bad)}")
    bad_prev_types = {
        v
        for v in frame["prevalence_type"].dropna()
        if not str(v).startswith(PREVALENCE_TYPES_PREFIXES)
    }
    if bad_prev_types:
        problems.append(f"unknown prevalence types: {sorted(bad_prev_types)}")

    periods = frame.dropna(subset=["period_start", "period_end"])
    reversed_periods = periods[periods["period_start"] > periods["period_end"]]
    if len(reversed_periods):
        problems.append(f"{len(reversed_periods)} rows with period_start > period_end")

    duplicated = frame.duplicated(subset=list(KEY_COLUMNS), keep=False)
    if duplicated.any():
        problems.append(f"{int(duplicated.sum())} rows share a key")

    cases = frame["cases"]
    suppressed = frame["cases_suppressed"].fillna(False).astype(bool)
    negative = cases.dropna() < 0
    if negative.any():
        problems.append(f"{int(negative.sum())} negative counts")
    both = suppressed & cases.notna()
    if both.any():
        problems.append(f"{int(both.sum())} suppressed rows also carry a count")
    bound_without = (~suppressed) & frame["cases_upper_bound"].notna()
    if bound_without.any():
        problems.append(
            f"{int(bound_without.sum())} unsuppressed rows carry an upper bound"
        )
    births = frame["live_births"]
    if (births.dropna() <= 0).any():
        problems.append("non-positive live-birth denominators")

    lower = frame["prevalence_ci_lower"]
    upper = frame["prevalence_ci_upper"]
    rate = frame["prevalence_per_10000"]
    interval = lower.notna() & upper.notna() & rate.notna()
    outside = interval & ((lower > rate + 1e-9) | (upper < rate - 1e-9))
    if outside.any():
        problems.append(f"{int(outside.sum())} rates outside their interval")

    checkable = (
        frame["prevalence_type"].eq("crude").fillna(False)
        & cases.notna()
        & births.notna()
        & rate.notna()
    )
    for index in frame.index[checkable]:
        row = frame.loc[index]
        printed = float(row["prevalence_per_10000"])
        decimals = _decimals(printed)
        if not prevalence_matches(
            int(row["cases"]),
            int(row["live_births"]),
            printed,
            decimals=decimals,
            slack=rate_slack,
        ):
            problems.append(
                "rate mismatch: "
                f"{row['source_id']} {row['geography_code']} "
                f"{row['period_start']}-{row['period_end']} "
                f"{row['stratum_type']}={row['stratum']}: "
                f"{row['cases']} / {row['live_births']} vs {printed}"
            )
    return problems


def _decimals(value: float) -> int:
    """Infer printed decimal places, assuming one place unless more are shown."""
    text = f"{value:.6f}".rstrip("0")
    places = len(text.split(".")[1]) if "." in text else 0
    return max(1, places)


__all__ = [
    "CONDITION_TRISOMY_21",
    "ESTIMATE_COLUMNS",
    "GEOGRAPHY_CODES",
    "GEOGRAPHY_LEVELS",
    "KEY_COLUMNS",
    "PROGRAMME_COLUMNS",
    "SOURCE_COLUMNS",
    "STRATA",
    "STRATUM_TYPES",
    "coerce_estimates",
    "coerce_programmes",
    "empty_estimates",
    "geography_code",
    "geography_level",
    "geography_name",
    "prevalence_matches",
    "read_estimates_csv",
    "rows_to_estimates",
    "validate_estimates",
]
