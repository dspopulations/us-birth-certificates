# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Yearly registry counts of Down syndrome in three states, adjusted for maternal age.

AI-assisted by Claude Code (Opus 5.6).
Run from the repository root. Reads tracked aggregate CSVs only.

Texas, New York and Michigan publish yearly counts. Mothers grew older over the
period, so counts per birth should rise if rates at each age stay the same. The
script:

1. sets out births by maternal age for each state and year. New York and
   Michigan publish them. For Texas they come from published birth rates by age
   and Census counts of women, scaled to the registry's births;
2. tests that method on New York and Michigan, where births by age are known;
3. divides each year's cases by the cases expected at fixed rates by age;
4. estimates the yearly change in that ratio, for several periods;
5. applies the pooled change to the national path of expected live births.

A falling ratio means fewer cases found at each age. It does not say whether
fewer babies were born with Down syndrome or programmes found fewer of them.
Texas counts stillbirths and terminations as well as live births.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from dse_research_utils.environment.setup import init_script
from dse_research_utils.metadata.provenance import git_snapshot, package_versions
from scipy import stats

from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.ingest.layouts import sha256

NOTE_DATA = Path("notes/data")
DATA = NOTE_DATA / "20261223-registry-age-adjustment"
LEVEL = NOTE_DATA / "20261222-live-birth-level"
INPUTS = {
    "cases": Path("data/surveillance/down-syndrome-estimates.csv"),
    "births": DATA / "registry_state_births.csv",
    "birth_rates": DATA / "birth_rates_by_age.csv",
    "women": DATA / "women_by_age.csv",
    "texas_rates": DATA / "texas_registry_rates_1999_2023.csv",
    "live_birth_rates": LEVEL / "published_live_birth_rates_2013_2017.csv",
    "national": LEVEL / "yearly_paths.csv",
}
SERIES = {
    "TX": "tx_tbdr_table_2a_1999_2023",
    "NY": "ny_bdr_prevalence_trisomy21",
    "MI": "mi_mbdr_counts_by_year",
}
FIRST_YEAR = 2010
# Fixed rates by age. Texas counts all outcomes, so its own rates suit it best.
OWN_RATES = {"TX": "texas_rates", "NY": "live_birth_rates", "MI": "live_birth_rates"}
# Set before the adjusted results were seen: the years over which the national
# path lets rates by age change.
MAIN_PERIOD = (2015, 2022)
START_YEARS = range(FIRST_YEAR, 2018)
END_YEARS = range(2019, 2024)
# Chosen after the main result. 2015 was a low year in all three states, so these
# show how far the national total depends on the years used.
CHECK_PERIODS = ((2010, 2022), (2016, 2022), (2015, 2020))
WINDOWS = ((2014, 2018), (2018, 2022))
NATIONAL_YEARS = range(2016, 2025)


def save_csv(frame: pd.DataFrame, out: Path, name: str) -> None:
    write_atomically(out / name, lambda path: frame.to_csv(path, index=False))


def derived_births(birth_rates: pd.DataFrame, women: pd.DataFrame) -> pd.DataFrame:
    """Births by state, year and age: births per 1,000 women times women."""
    table = birth_rates.merge(
        women, on=["state", "year", "age_band"], validate="one_to_one"
    )
    table["births"] = table["births_per_1000_women"] * table["women"] / 1000
    return table[["state", "year", "age_band", "births"]]


def births_by_age(published: pd.DataFrame, derived: pd.DataFrame) -> pd.DataFrame:
    """Births by age, one row per state and year. Unknown ages are left out here."""
    ages = published[~published["age_band"].isin(["all", "Unknown"])]
    known = ages.pivot(index=["state", "year"], columns="age_band", values="births")
    texas = derived[derived["state"] == "TX"]
    built = texas.pivot(index=["state", "year"], columns="age_band", values="births")
    return pd.concat([known, built]).sort_index().astype(float)


def total_births(published: pd.DataFrame) -> pd.Series:
    """Every birth the registry's rate covers, including unknown ages."""
    return published.groupby(["state", "year"])["births"].sum()


def expected_rate(ages: pd.DataFrame, rates: pd.DataFrame) -> pd.Series:
    """Cases per birth at fixed rates by age, given each year's mothers."""
    first_age = ages.columns.str.split("-").str[0].astype(int)
    per_birth = [
        rates.loc[(rates["age_from"] <= a) & (rates["age_to"] >= a)].squeeze()[
            "prevalence_per_10000"
        ]
        / 1e4
        for a in first_age
    ]
    return ages.div(ages.sum(axis=1), axis=0).mul(per_birth, axis=1).sum(axis=1)


def derivation_check(
    published: pd.DataFrame, derived: pd.DataFrame, rates: pd.DataFrame
) -> pd.DataFrame:
    """Error in the expected rate when known births by age are rebuilt."""
    ages = published[~published["age_band"].isin(["all", "Unknown"])]
    true = ages.pivot(index=["state", "year"], columns="age_band", values="births")
    built = derived.pivot(index=["state", "year"], columns="age_band", values="births")
    both = true.index.intersection(built.index)
    table = pd.DataFrame(
        {
            "expected_per_10000": 1e4 * expected_rate(true.loc[both], rates),
            "rebuilt_per_10000": 1e4 * expected_rate(built.loc[both], rates),
        }
    )
    table["error_pct"] = 100 * (
        table["rebuilt_per_10000"] / table["expected_per_10000"] - 1
    )
    return table[table.index.get_level_values("year") >= FIRST_YEAR].reset_index()


def yearly_index(
    cases: pd.DataFrame, ages: pd.DataFrame, births: pd.Series, frames: dict
) -> pd.DataFrame:
    """Observed and expected cases for each state and year."""
    parts = []
    for state, source in SERIES.items():
        rows = cases[
            (cases["source_id"] == source)
            & (cases["geography_code"] == state)
            & (cases["table_id"] == "annual")
            & (cases["stratum_type"] == "total")
        ]
        observed = rows.set_index("period_start")["cases"].sort_index()
        observed = observed[observed.index >= FIRST_YEAR]
        table = pd.DataFrame({"state": state, "cases": observed})
        table.index.name = "year"
        table["births"] = births.loc[state].reindex(observed.index)
        table["per_10000"] = 1e4 * table["cases"] / table["births"]
        for name in ("live_birth_rates", "texas_rates"):
            rate = expected_rate(ages.loc[state], frames[name])
            table[f"expected_{name}"] = table["births"] * rate.reindex(observed.index)
        own = table[f"expected_{OWN_RATES[state]}"]
        table["observed_to_expected"] = table["cases"] / own
        parts.append(table.reset_index())
    index = pd.concat(parts, ignore_index=True)
    if index.isna().any(axis=None):
        raise ValueError("A state and year has no births or no cases")
    return index


def fit_trend(frame: pd.DataFrame, offset: pd.Series) -> dict[str, float]:
    """Yearly change from a log-linear count model, with one level per state.

    The interval widens when counts vary more than chance alone would give.
    """
    design = pd.get_dummies(frame["state"], dtype=float)
    design["year"] = frame["year"] - frame["year"].mean()
    fit = sm.GLM(
        frame["cases"], design, family=sm.families.Poisson(), offset=np.log(offset)
    ).fit()
    dispersion = float(fit.pearson_chi2 / fit.df_resid)
    half = (
        float(stats.t.ppf(0.975, fit.df_resid))
        * float(fit.bse["year"])
        * np.sqrt(max(1.0, dispersion))
    )
    slope = float(fit.params["year"])
    low, middle, high = 100 * np.expm1([slope - half, slope, slope + half])
    return {
        "annual_pct": middle,
        "lower_95": low,
        "upper_95": high,
        "dispersion": dispersion,
    }


def trend_row(index: pd.DataFrame, states: list[str], first: int, last: int) -> dict:
    """The crude change, the change that ageing implies and the adjusted change."""
    frame = index[index["state"].isin(states) & index["year"].between(first, last)]
    own = pd.Series(
        [row[f"expected_{OWN_RATES[row['state']]}"] for _, row in frame.iterrows()],
        index=frame.index,
        dtype=float,
    )
    adjusted = fit_trend(frame, own)
    return {
        "states": "+".join(states),
        "first_year": first,
        "last_year": int(frame["year"].max()),
        "cases": int(frame["cases"].sum()),
        "unadjusted_annual_pct": fit_trend(frame, frame["births"])["annual_pct"],
        **{f"adjusted_{k}": v for k, v in adjusted.items() if k != "dispersion"},
        "adjusted_annual_pct_live_birth_rates": fit_trend(
            frame, frame["expected_live_birth_rates"]
        )["annual_pct"],
        "adjusted_annual_pct_texas_rates": fit_trend(
            frame, frame["expected_texas_rates"]
        )["annual_pct"],
        "dispersion": adjusted["dispersion"],
    }


def trends(index: pd.DataFrame) -> pd.DataFrame:
    """The main period for each state, together, and leaving out one at a time."""
    states = list(SERIES)
    groups = [
        *([s] for s in states),
        states,
        *([s for s in states if s != left] for left in states),
    ]
    return pd.DataFrame([trend_row(index, g, *MAIN_PERIOD) for g in groups])


def period_sensitivity(index: pd.DataFrame) -> pd.DataFrame:
    """The adjusted change for every start and end year. Only Texas has 2023."""
    rows = []
    for states in (["TX"], ["NY"], ["MI"], list(SERIES)):
        for first in START_YEARS:
            for last in END_YEARS:
                if last == 2023 and states != ["TX"]:
                    continue
                rows.append(trend_row(index, states, first, last))
    return pd.DataFrame(rows)


def window_changes(index: pd.DataFrame) -> pd.DataFrame:
    """The adjusted change between the two windows of the programme comparison."""
    rows = []
    for states in (["TX"], ["NY"], ["MI"], list(SERIES)):
        ratios = []
        for first, last in WINDOWS:
            part = index[
                index["state"].isin(states) & index["year"].between(first, last)
            ]
            expected = sum(
                part.loc[part["state"] == s, f"expected_{OWN_RATES[s]}"].sum()
                for s in states
            )
            ratios.append(part["cases"].sum() / expected)
        rows.append(
            {
                "states": "+".join(states),
                "change_pct": 100 * (ratios[1] / ratios[0] - 1),
            }
        )
    return pd.DataFrame(rows)


def national_path(national: pd.DataFrame, annual_pct: float) -> pd.Series:
    """Fixed-rate births with a steady change over the main period, then none."""
    fixed = national.set_index("year")["fixed_rates_by_age"].loc[list(NATIONAL_YEARS)]
    first, last = MAIN_PERIOD
    years = np.minimum(fixed.index.to_numpy(), last) - first
    return fixed * (1 + annual_pct / 100) ** years


def national_totals(national: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """National totals if every state changed as these registries did."""
    rows = []
    for _, row in table.iterrows():
        entry: dict[str, object] = {
            name: row[name] for name in ("states", "first_year", "last_year")
        }
        for label, column in (
            ("estimate", "adjusted_annual_pct"),
            ("at_lower_95", "adjusted_lower_95"),
            ("at_upper_95", "adjusted_upper_95"),
        ):
            path = national_path(national, float(row[column]))
            entry[f"total_{label}"] = path.sum()
            if label == "estimate":
                entry |= {f"births_{y}": path.loc[y] for y in (2016, 2020, 2024)}
        rows.append(entry)
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    init_script()
    out = args.output_dir or Path("output/registry_age_adjustment") / datetime.now(
        UTC
    ).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {str(path): sha256(path) for path in INPUTS.values()}
    frames = {name: pd.read_csv(p, low_memory=False) for name, p in INPUTS.items()}

    derived = derived_births(frames["birth_rates"], frames["women"])
    ages = births_by_age(frames["births"], derived)
    index = yearly_index(frames["cases"], ages, total_births(frames["births"]), frames)
    table = trends(index)
    checks = pd.DataFrame(
        [trend_row(index, list(SERIES), *period) for period in CHECK_PERIODS]
    )
    totals = national_totals(
        frames["national"], pd.concat([table, checks], ignore_index=True)
    )
    outputs = {
        "derivation_check.csv": derivation_check(
            frames["births"], derived, frames["live_birth_rates"]
        ),
        "yearly_index.csv": index,
        "trends.csv": table,
        "period_sensitivity.csv": period_sensitivity(index),
        "window_changes.csv": window_changes(index),
        "national_totals.csv": totals,
    }
    for name, frame in outputs.items():
        save_csv(frame, out, name)

    snapshot = git_snapshot(Path.cwd())
    manifest = {
        "ai_assisted": "Claude Code (Opus 5.6)",
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": snapshot.commit,
        "git_dirty": snapshot.dirty,
        "python": platform.python_version(),
        "packages": package_versions(["numpy", "pandas", "scipy", "statsmodels"]),
        "code_sha256": {
            "scripts/adjust_registry_series_for_age.py": sha256(
                Path(__file__).resolve()
            )
        },
        "input_sha256": hashes,
        "main_period": {
            "years": list(MAIN_PERIOD),
            "chosen": "before the adjusted results were seen, after the unadjusted ones",
        },
        "check_periods": {
            "years": [list(period) for period in CHECK_PERIODS],
            "chosen": "after the main result",
        },
        "outcomes": "New York and Michigan count live births. Texas also counts stillbirths and terminations.",
        "texas_births_by_age": "National Vital Statistics Reports birth rates by age times Census counts of women, used only for the share of births at each age. Totals are the registry's own.",
        "fixed_rates": OWN_RATES,
        "intervals": "Log-linear Poisson models with one level per state. Standard errors are multiplied by the square root of the dispersion when it is above 1. Limits use the t distribution. They cover variation in counts, not differences between these states and others.",
        "small_cells": "Yearly state totals that each registry publishes. No case counts by age.",
        "artefact_sha256": {p.name: sha256(p) for p in sorted(out.glob("*.csv"))},
    }
    write_text_atomically(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for name, frame in outputs.items():
            if name != "period_sensitivity.csv":
                print(name, frame.round(3).to_string(), sep="\n", flush=True)
        wide = outputs["period_sensitivity.csv"].pivot(
            index=["states", "first_year"],
            columns="last_year",
            values="adjusted_annual_pct",
        )
        print(wide.round(2).to_string(), flush=True)
    print(f"Output: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
