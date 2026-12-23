# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Keep small counts of births out of the published tables.

``small_cells`` applies the rule in ``docs/data-preparation.md`` to a table
built from the birth records. The rest of the module protects the counts that
CDC WONDER hides.

CDC WONDER hides state counts from 1 to 9, and its terms bar publishing them.
A hidden count can still be worked out when a total and its other parts are
visible. This module builds the tables the repository publishes from the raw
extracts, and measures what those tables reveal together.

The measure treats every published count and total as one linear system. For
each hidden count it finds the lowest and highest value that fits all of them. A
table set passes when each hidden count keeps at least ``MIN_VALUES`` values.

AI-assisted module by Claude Code (Opus 5.6).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from dspopulations_us_birth_certificates.surveillance.schema import GEOGRAPHY_CODES

HIDDEN_LOW, HIDDEN_HIGH = 1, 9
# Possible values that each hidden count must keep, out of nine.
MIN_VALUES = 5
OBSERVED, ZERO, SUPPRESSED = "observed", "zero", "suppressed"
# Hidden here, although WONDER shows it, because it would reveal a hidden count.
WITHHELD = "withheld"

# Folder in a run for tables too fine to publish. Git ignores it by name.
UNPUBLISHED = "unpublished"

# Columns that count births, or records of Down syndrome, in tracked tables.
# Names are in lower case and match a column in any case.
BIRTH_COUNT_COLUMNS: frozenset[str] = frozenset(
    {
        "births",
        "births_bc",
        "cases",
        "certificate_births",
        "certificate_cases",
        "certificate_live_births",
        "confirmed",
        "denominator",
        "ds_confirmed",
        "ds_cp",
        "foreign_resident",
        "known",
        "known_births",
        "live_births",
        "livebirths",
        "medicaid_births",
        "medicaid_confirmed",
        "medicaid_recorded",
        "missing",
        "n",
        "n_positive",
        "n_training",
        "no",
        "observed",
        "occurrence",
        "pending",
        "pm_absent",
        "pm_present",
        "r",
        "rec_absent",
        "rec_present",
        "recorded",
        "recorded_bc",
        "recorded_ds",
        "records",
        "resident",
        "unknown",
        "unrevised_yes",
        "us_births",
        "wonder_resident_births",
        "wonder_resident_recorded",
    }
)
# Columns of whole numbers in tracked tables that count no births, by reason. Add
# a name only when it can mean nothing else. If a name could be a count in some
# other table, exempt it for one table through ``small_cells(not_counts=...)``.
NOT_BIRTH_COUNTS: dict[str, frozenset[str]] = {
    "years, months and ages": frozenset(
        {
            "age_band",
            "age_from",
            "age_stratum",
            "age_to",
            "break_year",
            "end_month",
            "first_year",
            "last_year",
            "maternal_age",
            "month",
            "months",
            "n_year",
            "period_end",
            "period_start",
            "period_years",
            "shared_years",
            "state_years",
            "stratum",
            "year",
            "years",
        }
    ),
    "codes, positions and flags": frozenset(
        {
            "age_band_idx",
            "age_idx",
            "group_1_code",
            "group_2_code",
            "mracehisp_c",
            "pdf_page",
            "race_code",
            "race_idx",
            "revised",
            "scenario_order",
            "state_code",
            "state_idx",
            "year_idx",
        }
    ),
    "numbers of strata, table cells, states, programmes or their periods": frozenset(
        {
            "age_band_cells",
            "age_band_coverage_count",
            "age_year_cells",
            "age_year_coverage_count",
            "certificate_cells_hidden",
            "certificate_cells_zero",
            "fitted_windows",
            "hidden_cells",
            "main_windows",
            "programmes",
            "programmes_with_two_windows",
            "states",
            "states_with_certificate_count",
            "strata_weight_used",
            "suppressed_cells",
            "visible_cells",
            "windows",
            "windows_sharing_years",
            "with_terminations",
            "zero_case_strata",
        }
    ),
    "settings and results of tests, samplers and classifiers": frozenset(
        {
            "bin",
            "bins",
            "chain",
            "chains",
            "data_seed",
            "df",
            "divergences",
            "draws",
            "exceedances",
            "exit_code",
            "fold",
            "max_treedepth_hits",
            "min_ess_bulk",
            "multiplier",
            "params_bagging_freq",
            "params_min_data_in_leaf",
            "params_num_leaves",
            "prior_global_sigma_logit",
            "prior_seed",
            "prior_sigma_logit",
            "random_seed",
            "reduction_calibration_shift_odds_multiplier",
            "repetitions",
            "residual_df",
            "sampler_seed",
            "seconds",
            "seed",
            "selected_rounds",
            "simulation",
            "simulations",
            "tune",
            "yearly_vs_linear_df",
        }
    ),
    "file records and bytes in checks of the import": frozenset(
        {
            "baseline_rows",
            "candidate_only",
            "comparison_peak_rss_bytes",
            "database_bytes",
            "import_peak_rss_bytes",
            "source_columns_checked",
        }
    ),
    "model estimates": frozenset({"predicted_hi", "predicted_lo"}),
    "counts from other sources, which have their own terms": frozenset(
        {
            "cases_ci95_lower",
            "cases_ci95_upper",
            "estimated_us_annual_cases",
            "late_cases",
            "registry_hi95",
            "surveillance_cases",
            "surveillance_live_births",
        }
    ),
}
_NOT_COUNTS = frozenset().union(*NOT_BIRTH_COUNTS.values())
# A count and one or more parts of it. What the parts leave is a count too.
COUNT_PARTS: tuple[tuple[str, ...], ...] = (
    ("births", "known"),
    ("births", "known_births"),
    ("births", "unknown"),
    ("births", "recorded"),
    ("births", "recorded_ds"),
    ("births", "records"),
    ("births", "confirmed"),
    ("births", "pending"),
    ("births", "no"),
    ("births", "missing"),
    ("births", "unrevised_yes"),
    ("births", "denominator"),
    ("births", "ds_cp"),
    ("births", "wonder_resident_births"),
    ("births_bc", "recorded_bc"),
    ("known", "recorded"),
    ("known", "confirmed"),
    ("known", "pending"),
    ("known_births", "recorded"),
    ("denominator", "recorded"),
    ("recorded", "confirmed"),
    ("recorded", "pending"),
    ("ds_cp", "ds_confirmed"),
    ("n", "n_positive"),
    ("n", "r"),
    ("occurrence", "resident"),
    ("occurrence", "foreign_resident"),
    ("medicaid_births", "medicaid_recorded"),
    ("medicaid_births", "medicaid_confirmed"),
    ("medicaid_recorded", "medicaid_confirmed"),
    ("us_births", "certificate_births"),
    ("certificate_births", "certificate_cases"),
    ("certificate_live_births", "certificate_cases"),
    ("wonder_resident_births", "wonder_resident_recorded"),
    ("births", "known", "unknown"),
    ("births", "denominator", "unknown"),
    ("births", "recorded", "no"),
    ("births", "recorded", "unknown"),
    ("births", "recorded", "no", "unknown"),
    ("births", "confirmed", "pending"),
    ("births", "confirmed", "pending", "no"),
    ("births", "confirmed", "pending", "unknown"),
    ("births", "confirmed", "pending", "no", "unknown"),
    ("known", "confirmed", "pending"),
    ("denominator", "confirmed", "pending"),
)
# A whole number as a table may print it, such as ``1,234``, ``<10`` or ``7*``.
_NUMBER_START = r"[-<≤~]?\s*\d"
_WHOLE_NUMBER = r"[-<≤~]?\s*\d[\d,]*(?:\.0*)?\s*[*†]?(?:\s*\(.*\))?"

NATIONAL_YEAR = Path("data/us-births-wonder-national-year-2016-2024.csv")
STATE_YEAR = Path("data/us-births-wonder-state-year-2016-2024.csv")
STATE_POOLED = Path("data/us-births-wonder-state-pooled-2016-2024.csv")
STATE_RACE_GROUPS = Path("data/us-births-wonder-state-race-groups-2016-2024.csv")
# National counts by group from the public birth records, by year.
NATIONAL_GROUPS = Path(
    "notes/data/20261210-group-recorded-ds-trends/annual_by_group.csv"
)
CERTIFICATE_YEARS = (2016, 2024)

HISPANIC, NOT_HISPANIC = "Hispanic or Latino", "Not Hispanic or Latino"
# Non-Hispanic mothers of a single race. Hispanic mothers of any race form one
# group. Mothers of more than one race, or of unknown origin, are left out.
RACE_GROUPS: dict[str, str] = {
    "White": "nh_white",
    "Black or African American": "nh_black",
    "Asian": "nh_api",
    "Native Hawaiian or Other Pacific Islander": "nh_api",
    "American Indian or Alaska Native": "nh_aian",
}
GROUPS: tuple[str, ...] = ("nh_white", "nh_black", "hispanic", "nh_api", "nh_aian")
REMAINDER = "remainder"
# Groups of the national table. The last two fall outside the five groups.
NATIONAL_GROUP_NAMES: dict[str, str] = {
    "NHW": "nh_white",
    "NHB": "nh_black",
    "HIS": "hispanic",
    "AS/PI": "nh_api",
    "AI/AN": "nh_aian",
    "NH more than one race": REMAINDER,
    "Hispanic origin unknown": REMAINDER,
}
RACE_GROUP_COLUMNS: tuple[str, ...] = (
    "geography_code",
    "group",
    "births_visible",
    "births_hidden_cells",
    "ds_cp_visible",
    "ds_cp_hidden_cells",
)


def _holds_whole_numbers(values: pd.Series) -> bool:
    """Whether the numbers in a column are all whole, and not all 0."""
    if pd.api.types.is_bool_dtype(values):
        return False
    text = values.dropna().astype(str).str.strip()
    numbers = text[text.str.match(_NUMBER_START)]
    whole = numbers.str.fullmatch(_WHOLE_NUMBER)
    return bool(whole.all() and numbers.str.contains("[1-9]").any())


def small_cells(
    frame: pd.DataFrame, *, not_counts: Collection[str] = ()
) -> dict[str, int]:
    """Number of cells that break the rule in each count column of a table.

    A cell breaks it when it holds a count from 1 to 9. A column that gives a
    small count when taken from another is named by both, such as ``recorded -
    confirmed``. Text with a digit, such as ``<10``, cannot be checked, so it
    counts too, under a name such as ``births (text)``.

    A column of whole numbers must be in ``BIRTH_COUNT_COLUMNS`` or in
    ``NOT_BIRTH_COUNTS``. Any other is reported, such as ``n_births (not
    recognised)``. So are two columns whose names differ only in case or in
    outer spaces. ``not_counts`` names columns, in lower case, that count no
    births in this table.

    The result is empty when the table meets the rule by itself. The function
    does not see a column that mixes whole numbers with decimals, a count that a
    rate and its denominator give back, a total row less its parts, or what
    another table reveals.
    """
    names = [str(name).strip("\ufeff \t\r\n").lower() for name in frame.columns]
    counts: dict[str, pd.Series] = {}
    found: dict[str, int] = {}
    for position, key in enumerate(names):
        column = frame.iloc[:, position]
        if names.count(key) > 1:
            found[f"{key} (repeated name)"] = names.count(key)
        elif key in BIRTH_COUNT_COLUMNS:
            counts[key] = pd.to_numeric(column, errors="coerce")
            unread = column[counts[key].isna()].dropna().astype(str)
            found[f"{key} (text)"] = int(unread.str.contains(r"\d").sum())
        elif key not in _NOT_COUNTS and key not in not_counts:
            if _holds_whole_numbers(column):
                found[f"{key} (not recognised)"] = int(column.notna().sum())
    for whole, *parts in COUNT_PARTS:
        if counts.keys() >= {whole, *parts}:
            left = counts[whole] - sum(counts[part] for part in parts)
            counts[" - ".join((whole, *parts))] = left.abs()
    for name, values in counts.items():
        found[name] = int(values.between(HIDDEN_LOW, HIDDEN_HIGH).sum())
    return {name: number for name, number in found.items() if number}


def _numbers(frame: pd.DataFrame, measure: str) -> pd.Series:
    """The visible values of a measure, with every other cell missing."""
    status = frame[f"{measure}_status"]
    if unknown := set(status) - {OBSERVED, ZERO, SUPPRESSED, WITHHELD}:
        raise ValueError(f"{measure}: unknown status values {sorted(unknown)}")
    values = pd.to_numeric(frame[measure], errors="coerce")
    visible = status.isin([OBSERVED, ZERO])
    if values[visible].isna().any():
        raise ValueError(f"{measure}: a visible value is missing")
    if values[~visible].notna().any():
        raise ValueError(f"{measure}: a hidden value is printed")
    return values


def merge_race_groups(raw: pd.DataFrame) -> pd.DataFrame:
    """Sum a state by race and Hispanic origin extract into five groups.

    A group's count is the sum of its visible cells, beside the number of its
    cells that WONDER hides. The cells themselves are not kept.
    """
    frame = raw.assign(
        geography_code=raw["state"].map(GEOGRAPHY_CODES),
        group=np.where(
            raw["hisp"] == HISPANIC,
            "hispanic",
            raw["race6"].map(RACE_GROUPS).where(raw["hisp"] == NOT_HISPANIC),
        ),
        births_n=_numbers(raw, "births"),
        cases_n=_numbers(raw, "ds_cp"),
    )
    if frame["geography_code"].isna().any():
        raise ValueError("race extract has unknown state names")
    frame = frame.loc[frame["group"].isin(GROUPS)]
    grouped = frame.groupby(["geography_code", "group"])
    out = pd.DataFrame(
        {
            "births_visible": grouped["births_n"].sum().astype(int),
            "births_hidden_cells": grouped["births_n"].agg(lambda x: x.isna().sum()),
            "ds_cp_visible": grouped["cases_n"].sum().astype(int),
            "ds_cp_hidden_cells": grouped["cases_n"].agg(lambda x: x.isna().sum()),
        }
    ).reset_index()
    return out[list(RACE_GROUP_COLUMNS)]


def withhold_pooled_totals(
    pooled: pd.DataFrame, state_year: pd.DataFrame
) -> pd.DataFrame:
    """Withhold a state's pooled counts when any of its years is hidden."""
    hidden = state_year.loc[state_year["ds_cp_status"] == SUPPRESSED, "state"]
    out = pooled.copy()
    affected = out["state"].isin(set(hidden))
    for measure in ("ds_cp", "ds_confirmed"):
        change = affected & (out[f"{measure}_status"] != SUPPRESSED)
        out.loc[change, measure] = "Withheld"
        out.loc[change, f"{measure}_status"] = WITHHELD
    return out


@dataclass
class LinearSystem:
    """Counts that are not published, and the published sums that bind them."""

    lower: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    rows: list[dict[int, float]] = field(default_factory=list)
    totals: list[float] = field(default_factory=list)

    def unknown(self, lower: float = 0.0, upper: float = np.inf) -> int:
        self.lower.append(lower)
        self.upper.append(upper)
        return len(self.lower) - 1

    def add(self, terms: dict[int, float], total: float) -> None:
        """Require the weighted sum of some unknowns to equal ``total``."""
        if terms:
            self.rows.append(terms)
            self.totals.append(total)
        elif abs(total) > 1e-9:
            raise ValueError(f"published counts miss their total by {total:g}")

    def ranges(self, indexes: list[int]) -> list[tuple[float, float]]:
        """Lowest and highest whole value of each unknown that fits every sum."""
        cells = [(r, c, v) for r, row in enumerate(self.rows) for c, v in row.items()]
        size = (len(self.rows), len(self.lower))
        row, column, value = zip(*cells, strict=True) if cells else ((), (), ())
        matrix = coo_matrix((value, (row, column)), shape=size).tocsr()
        limits = list(zip(self.lower, self.upper, strict=True))
        out = []
        for index in indexes:
            ends = []
            for sign in (1.0, -1.0):
                cost = np.zeros(size[1])
                cost[index] = sign
                fit = linprog(
                    cost, A_eq=matrix, b_eq=self.totals, bounds=limits, method="highs"
                )
                if fit.status == 3:
                    ends.append(np.inf)
                elif fit.status != 0:
                    raise ValueError(f"the published counts disagree: {fit.message}")
                else:
                    ends.append(sign * fit.fun)
            out.append((np.ceil(ends[0] - 1e-6), np.floor(ends[1] + 1e-6)))
        return out


def published_ranges(
    national: pd.DataFrame,
    state_year: pd.DataFrame,
    pooled: pd.DataFrame,
    groups: pd.DataFrame,
    measure: str,
    national_groups: pd.Series | None = None,
) -> pd.DataFrame:
    """What the published tables reveal about each count they do not show.

    ``measure`` is ``births`` or ``ds_cp``. ``national_groups`` is optional
    and holds national counts by group from the public birth records, which
    include a few births to foreign residents. Each row gives the lowest and
    highest value that fits, and ``values``, the number of values left.

    ``state_year`` and ``state_race_group`` rows are single hidden cells. A
    ``state_pooled`` row is a state total that WONDER hides. The other rows are
    counts that no table prints, but subtraction can give. ``state_group_sum``
    is the count of a group with several hidden cells and no visible part.
    ``state_remainder`` is what a state's total leaves for mothers in none of
    the five groups.
    """
    system = LinearSystem()
    names: dict[str, str] = {
        str(state): GEOGRAPHY_CODES[str(state)] for state in state_year["state"]
    }
    rows: list[tuple[str, str, int, int]] = []

    year_terms: dict[str, dict[int, float]] = {}
    year_visible: dict[str, float] = {}
    state_terms: dict[str, dict[int, float]] = {code: {} for code in names.values()}
    state_visible: dict[str, float] = dict.fromkeys(names.values(), 0.0)
    cells = zip(
        state_year["state"].map(names),
        state_year["year"].astype(str),
        _numbers(state_year, measure),
        strict=True,
    )
    for code, year, value in cells:
        year_terms.setdefault(year, {})
        year_visible.setdefault(year, 0.0)
        if pd.isna(value):
            index = system.unknown(HIDDEN_LOW, HIDDEN_HIGH)
            year_terms[year][index] = state_terms[code][index] = 1.0
            rows.append(("state_year", f"{code} {year}", index, 1))
        else:
            year_visible[year] += value
            state_visible[code] += value
    for year, value in zip(
        national["year"].astype(str), _numbers(national, measure), strict=True
    ):
        system.add(year_terms[year], float(value) - year_visible[year])
    for code, value, status in zip(
        pooled["state"].map(names),
        _numbers(pooled, measure),
        pooled[f"{measure}_status"],
        strict=True,
    ):
        if pd.notna(value):
            system.add(state_terms[code], float(value) - state_visible[code])
            continue
        # The status still limits the total. WONDER hides 1 to 9, and shows the
        # totals that this repository withholds.
        source_hides = status == SUPPRESSED
        limits = (
            (HIDDEN_LOW, HIDDEN_HIGH) if source_hides else (HIDDEN_HIGH + 1, np.inf)
        )
        total = system.unknown(*limits)
        system.add({**state_terms[code], total: -1.0}, -state_visible[code])
        if source_hides:
            rows.append(("state_pooled", code, total, 1))

    group_terms: dict[str, dict[int, float]] = {group: {} for group in GROUPS}
    group_visible: dict[str, float] = dict.fromkeys(GROUPS, 0.0)
    remainders: dict[int, float] = {}
    for code, part in groups.groupby("geography_code"):
        code = str(code)
        terms = {index: -value for index, value in state_terms[code].items()}
        visible = -state_visible[code]
        for group, shown, hidden in zip(
            part["group"],
            part[f"{measure}_visible"].astype(float),
            part[f"{measure}_hidden_cells"].astype(int),
            strict=True,
        ):
            visible += shown
            group_visible[group] += shown
            if hidden:
                index = system.unknown(HIDDEN_LOW * hidden, HIDDEN_HIGH * hidden)
                terms[index] = group_terms[group][index] = 1.0
                rows.append(("state_race_group", f"{code} {group}", index, hidden))
                if hidden > 1 and not shown:  # Their sum is a count too.
                    rows.append(("state_group_sum", f"{code} {group}", index, 0))
        rest = system.unknown()
        terms[rest] = remainders[rest] = 1.0
        rows.append(("state_remainder", code, rest, 0))
        system.add(terms, -visible)

    if national_groups is not None:
        foreign = {}
        for group in GROUPS:
            index = system.unknown()
            foreign[index] = 1.0
            system.add(
                {**group_terms[group], index: 1.0},
                float(national_groups[group]) - group_visible[group],
            )
        index = system.unknown()
        foreign[index] = 1.0
        system.add({**remainders, index: 1.0}, float(national_groups[REMAINDER]))
        excess = float(national_groups.sum()) - float(_numbers(national, measure).sum())
        system.add(foreign, excess)

    records = []
    found = system.ranges([index for _, _, index, _ in rows])
    for (table, key, _, hidden), (low, high) in zip(rows, found, strict=True):
        if hidden > 1:  # The range of one cell when the others take any value.
            low = max(HIDDEN_LOW, low - HIDDEN_HIGH * (hidden - 1))
            high = min(HIDDEN_HIGH, high - HIDDEN_LOW * (hidden - 1))
        records.append(
            {
                "table": table,
                "key": key,
                "lowest": low,
                "highest": high,
                "values": high - low + 1,
            }
        )
    return pd.DataFrame(records)


def load_national_groups(path: Path = NATIONAL_GROUPS) -> pd.DataFrame:
    """National births and recorded counts by group, pooled over 2016-2024."""
    frame = pd.read_csv(path)
    frame = frame.loc[
        frame["year"].between(*CERTIFICATE_YEARS) & (frame["group"] != "All")
    ]
    if unknown := set(frame["group"]) - set(NATIONAL_GROUP_NAMES):
        raise ValueError(f"{path}: unknown groups {sorted(unknown)}")
    pooled = frame.groupby(frame["group"].map(NATIONAL_GROUP_NAMES))
    return pd.DataFrame(
        {"births": pooled["births"].sum(), "ds_cp": pooled["recorded"].sum()}
    )


def check_published_tables(
    national: pd.DataFrame,
    state_year: pd.DataFrame,
    pooled: pd.DataFrame,
    groups: pd.DataFrame,
    national_groups: pd.DataFrame,
) -> pd.DataFrame:
    """Measure what the tables reveal together, and fail if it is too much.

    The error gives the number of exposed counts. It names no state or value.
    A state that shows its total must show its confirmed count too, and the
    pending count between them must not be small.
    """
    codes = {GEOGRAPHY_CODES[state] for state in state_year["state"]}
    if set(groups["geography_code"]) != codes:
        raise ValueError("the race groups must cover the states of the yearly table")
    shown = pooled["ds_cp_status"].isin([OBSERVED, ZERO])
    pending = _numbers(pooled, "ds_cp") - _numbers(pooled, "ds_confirmed")
    small = pending.between(HIDDEN_LOW, HIDDEN_HIGH).sum()
    unmatched = (shown & pending.isna()).sum()
    if small or unmatched:
        raise ValueError(
            "pooled confirmed counts reveal a small or hidden count for "
            f"{small + unmatched} states"
        )
    parts = []
    for measure in ("births", "ds_cp"):
        ranges = published_ranges(
            national, state_year, pooled, groups, measure, national_groups[measure]
        )
        parts.append(ranges.assign(measure=measure))
    found = pd.concat(parts, ignore_index=True)
    # Some counts are not hidden cells, but a small one must stay unknown too.
    # One that cannot be small, or that is certainly zero, needs no protection.
    derived = found["table"].isin(["state_remainder", "state_group_sum"])
    may_be_small = found["lowest"].le(HIDDEN_HIGH) & found["highest"].ge(HIDDEN_LOW)
    exposed = (found["values"] < MIN_VALUES) & (~derived | may_be_small)
    if exposed.any():
        raise ValueError(
            f"{int(exposed.sum())} hidden counts have fewer than {MIN_VALUES} "
            "possible values"
        )
    return found.loc[~derived].reset_index(drop=True)
