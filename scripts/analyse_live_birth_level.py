# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""National live births with Down syndrome from surveillance rates by maternal age.

AI-assisted by Claude Code (Opus 5.6).
Run from the repository root. Reads tracked aggregate CSVs only.

The script checks the level and the yearly path of the national estimates
without the birth certificate models. It does five things:

1. applies published live-birth rates by maternal age, from 25 surveillance
   programmes in 2013-2017, to US resident births in each later year;
2. standardises the 2018-2022 rates of statewide programmes to national births
   by maternal age, and measures how much programmes differ;
3. sets both beside the DSP008 and DSP010 posterior means;
4. shows the path that follows if certificates recorded a constant share of
   expected live births instead;
5. compares each programme with itself between five-year windows, to test
   whether rates by maternal age changed, and applies that change to the path.

The rates count cases that programmes found. They are not corrected for missed
cases or wrong entries. The ratio of recorded entries to expected live births
is not recording sensitivity.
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
from dse_research_utils.environment.setup import init_script
from dse_research_utils.metadata.provenance import git_snapshot, package_versions

from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.ingest.layouts import sha256

NOTE_DATA = Path("notes/data")
REFITS = NOTE_DATA / "20261219-dsp-refits/main_fits"
INPUTS = {
    "rates": NOTE_DATA
    / "20261222-live-birth-level/published_live_birth_rates_2013_2017.csv",
    "births": NOTE_DATA / "20261208-santoro-comparison/resident_births_by_age.csv",
    "recorded": NOTE_DATA / "20261208-santoro-comparison/historical_rates.csv",
    "estimates": Path("data/surveillance/down-syndrome-estimates.csv"),
    "programmes": NOTE_DATA
    / "20261220-surveillance-cross-reference/programme_type_states.csv",
    "profiles": Path("data/surveillance/programme-profiles.csv"),
    "DSP008": REFITS / "DSP008/year_summary.csv",
    "DSP010": REFITS / "DSP010/year_summary.csv",
}
NBDPN_SOURCE = "nbdpn_2026_all_states_pdf"
YEARS = range(2016, 2025)
WINDOWS = [(2013, 2017), (2014, 2018), (2016, 2020), (2018, 2022), (2016, 2024)]
BROAD_BANDS = ["lt35", "ge35"]
# Years whose ratio of recorded entries to expected live births is held fixed
# in the path that follows the certificates.
CONSTANT_RATIO_YEARS = [(2016, 2020), (2018, 2022)]
# NBDPN releases by the years most programmes report.
WINDOW_SOURCES = {
    (2010, 2014): "nbdpn_2017_supplement_pdf",
    (2012, 2016): "nbdpn_2019_supplement_pdf",
    (2014, 2018): "nbdpn_2022_state_data_pdf",
    (2016, 2020): "nbdpn_2024_data_directory_pdf",
    (2018, 2022): NBDPN_SOURCE,
}
WINDOW_PAIRS = [
    ((2014, 2018), (2018, 2022)),
    ((2016, 2020), (2018, 2022)),
    ((2012, 2016), (2018, 2022)),
    ((2012, 2016), (2016, 2020)),
    ((2010, 2014), (2014, 2018)),
]
# A programme enters a pair with at least four delivery years in each window
# and births that changed by no more than these factors.
MIN_WINDOW_YEARS = 4
BIRTHS_CHANGE = (0.8, 1.25)
# First year of the present area. Metropolitan Atlanta covered five counties
# before 2012 and three of them from 2012. See docs/surveillance-data.md.
AREA_CHANGES = {"GA-MACDP": 2012}
# Printed births that differ from cases divided by the printed rate by more
# than this share are replaced by the implied births.
MAX_BIRTHS_MISMATCH = 0.03
# Leave out a programme if more of its cases than this have no maternal age.
MAX_UNKNOWN_AGE = 1 / 3
# Chosen after seeing the results: the largest changes, and Massachusetts.
UNUSUAL = ("CO", "ME", "OH", "MS", "MA")
# The published rates are centred on 2015. The last window ends in 2022.
RATES_MID_YEAR = 2015
LAST_SURVEILLANCE_YEAR = 2022
PATH_PAIR = WINDOW_PAIRS[0]
# Published checks of US programmes. `found` is the share of true cases that the
# programme held. `correct` is the share of its reported cases that were true.
# Sources and limits: notes/20261222-surveillance-completeness.md.
CASE_FINDING_STUDIES = (
    # Down syndrome. Salemi et al. (2012), nine counties, births 2003-2006: 478 of
    # 539 confirmed cases found. Salemi et al. (2018), births 2009-2011: 93.3% correct.
    ("Florida, missed cases and wrong entries", 478 / 539, 0.933),
    # Down syndrome. Salemi et al. (2012), assuming that every entry was correct.
    ("Florida, missed cases only", 0.886, 1.0),
    # All birth defects. Schulman and Hahn (1993), one year of an active programme.
    ("California, missed cases only", 0.97, 1.0),
    # Down syndrome. Orton et al. (2001), births 1989-1991: 198 reported, 151
    # definite, 22 inconclusive, 155 definite after allowing for missed cases.
    ("Colorado, inconclusive reports counted as cases", 151 / 155, 173 / 198),
    ("Colorado, definite cases only", 151 / 155, 151 / 198),
)
# Groups that set the range for the national total. See the level note.
RANGE_GROUPS = (
    "outcomes and case finding unchanged",
    "without five unusual states",
    "all",
)
BOOTSTRAP_DRAWS = 5_000
SEED = 47


def save_csv(frame: pd.DataFrame, out: Path, name: str) -> None:
    write_atomically(out / name, lambda path: frame.to_csv(path, index=False))


def births_by_band(births: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """National births with one row per age band and one column per year."""
    ages = births.groupby(["stratum", "year"])["births"].sum().unstack("year")
    index = ages.index.to_numpy()
    rows = [
        ages[(index >= low) & (index <= high)].sum()
        for low, high in zip(rates["age_from"], rates["age_to"], strict=True)
    ]
    table = pd.DataFrame(rows, index=rates["age_band"])
    if not np.allclose(table.sum(), ages.sum()):
        raise ValueError("The age bands do not cover every birth")
    return table


def expected_births(bands: pd.DataFrame, rates: pd.DataFrame) -> pd.Series:
    """Expected live births with Down syndrome by year, holding rates by age fixed."""
    per_birth = rates.set_index("age_band")["prevalence_per_10000"] / 1e4
    return bands.mul(per_birth, axis=0).sum()


def broad_bands(bands: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    older = rates.set_index("age_band")["age_from"] >= 35
    return pd.DataFrame({"lt35": bands[~older].sum(), "ge35": bands[older].sum()}).T


def programme_rates(
    estimates: pd.DataFrame, programmes: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cases and births under and over 35 for each statewide programme.

    Births come from cases divided by the printed rate, because New York's and
    Virginia's printed births by age do not match their rates. They are scaled
    to the programme's total births. Cases with unknown maternal age are
    shared between the two bands in proportion to the known cases.
    """
    rows = estimates[
        (estimates["source_id"] == NBDPN_SOURCE)
        & (estimates["stratum_type"] == "maternal_age")
        & estimates["geography_code"].isin(programmes.index)
    ].copy()
    rows["births"] = rows["cases"] / rows["prevalence_per_10000"] * 1e4
    tables = [
        rows.pivot(index="geography_code", columns="stratum", values=column)
        .reindex(index=programmes.index, columns=BROAD_BANDS)
        .astype(float)
        for column in ("cases", "births")
    ]
    if any(table.isna().to_numpy().any() for table in tables):
        raise ValueError("A programme has no usable counts by maternal age")
    cases, births = tables
    total_cases = programmes["surveillance_cases"]
    total_births = programmes["surveillance_live_births"]
    return (
        cases.mul(total_cases / cases.sum(axis=1), axis=0),
        births.mul(total_births / births.sum(axis=1), axis=0),
    )


def random_effects(
    log_rates: np.ndarray, variances: np.ndarray
) -> tuple[float, float, float]:
    """DerSimonian-Laird mean, its standard error and the between-programme SD."""
    weights = 1 / variances
    mean = (weights * log_rates).sum() / weights.sum()
    q = (weights * (log_rates - mean) ** 2).sum()
    scale = weights.sum() - (weights**2).sum() / weights.sum()
    between = max(0.0, (q - (len(log_rates) - 1)) / scale)
    weights = 1 / (variances + between)
    mean = (weights * log_rates).sum() / weights.sum()
    return float(mean), float(weights.sum() ** -0.5), float(between**0.5)


def programme_groups(programmes: pd.DataFrame) -> dict[str, pd.Series]:
    excludes = programmes["outcomes"] == "excludes terminations"
    outcome = programmes["outcome_group"]
    not_ma = programmes.index != "MA"
    return {
        "excludes terminations": excludes,
        "live births only": outcome == "live births only",
        "live births and fetal deaths": outcome == "live births and fetal deaths",
        "excludes terminations, cases confirmed or active": excludes
        & (programmes["case_finding"] != "passive_without_confirmation"),
        "counts terminations, without Massachusetts": ~excludes & not_ma,
        "all without Massachusetts": pd.Series(not_ma, index=programmes.index),
        "all": pd.Series(True, index=programmes.index),
        "excludes terminations, cases not confirmed": excludes
        & (programmes["case_finding"] == "passive_without_confirmation"),
    }


def programme_level(
    cases: pd.DataFrame,
    births: pd.DataFrame,
    groups: dict[str, pd.Series],
    national: pd.DataFrame,
) -> pd.DataFrame:
    """National totals from each programme group, pooled and with random effects."""
    rng = np.random.default_rng(SEED)
    target = national[list(YEARS)].sum(axis=1).reindex(BROAD_BANDS).to_numpy()
    total = target.sum()
    share = target / total
    rows = []
    for name, keep in groups.items():
        c, b = cases[keep].to_numpy(), births[keep].to_numpy()
        n = len(c)
        pick = rng.integers(0, n, (BOOTSTRAP_DRAWS, n))
        draws = (c[pick].sum(axis=1) / b[pick].sum(axis=1)) @ target
        pooled_rate = c.sum(axis=0) / b.sum(axis=0)
        rate = (c / b) @ share
        variance = (c / b**2) @ share**2 / rate**2
        mean, se, between = random_effects(np.log(rate), variance)
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "group": name,
                "programmes": n,
                "rate_lt35": pooled_rate[0] * 1e4,
                "rate_ge35": pooled_rate[1] * 1e4,
                "pooled_total": pooled_rate @ target,
                "pooled_lower_95": low,
                "pooled_upper_95": high,
                "pooled_per_10000": pooled_rate @ share * 1e4,
                "random_effects_total": np.exp(mean) * total,
                "random_effects_lower_95": np.exp(mean - 1.96 * se) * total,
                "random_effects_upper_95": np.exp(mean + 1.96 * se) * total,
                "between_programme_sd_log": between,
                "programme_rate_p25": np.percentile(rate, 25) * 1e4,
                "programme_rate_p75": np.percentile(rate, 75) * 1e4,
            }
        )
    return pd.DataFrame(rows)


def yearly_paths(
    expected: pd.Series, totals: pd.DataFrame, models: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Expected live births by year under each reading, with recorded entries.

    ``totals`` holds births and recorded entries for each year.
    """
    totals = totals.set_index("year")[["births", "recorded"]]
    table = totals.join(expected.rename("fixed_rates_by_age"), how="inner")
    table["fixed_per_10000"] = table["fixed_rates_by_age"] / table["births"] * 1e4
    table["recorded_to_fixed"] = table["recorded"] / table["fixed_rates_by_age"]
    for first, last in CONSTANT_RATIO_YEARS:
        window = table.loc[first:last]
        ratio = window["recorded"].sum() / window["fixed_rates_by_age"].sum()
        table[f"constant_ratio_{first}_{last}"] = table["recorded"] / ratio
    for name, frame in models.items():
        table[name] = frame.set_index("year")["true_count_year_mean"]
    return table.rename_axis("year").reset_index()


def window_levels(
    expected: pd.Series, births: pd.DataFrame, models: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    totals = births.groupby("year")["births"].sum()
    rows = []
    for first, last in WINDOWS:
        row = {
            "first_year": first,
            "last_year": last,
            "fixed_total": expected.loc[first:last].sum(),
            "fixed_per_10000": expected.loc[first:last].sum()
            / totals.loc[first:last].sum()
            * 1e4,
        }
        for name, frame in models.items():
            part = frame.set_index("year").loc[first:last]
            row[f"{name}_per_10000"] = (
                part["true_count_year_mean"].sum() / part["births"].sum() * 1e4
            )
        rows.append(row)
    return pd.DataFrame(rows)


def window_counts(
    estimates: pd.DataFrame, source: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cases and births under and over 35, and delivery years, for one release."""
    release = estimates[
        (estimates["source_id"] == source) & (estimates["table_id"] == "maternal_age")
    ]
    rows = release[release["stratum"].isin(BROAD_BANDS)].copy()
    implied = rows["cases"] / rows["prevalence_per_10000"] * 1e4
    mismatch = (implied / rows["live_births"] - 1).abs() > MAX_BIRTHS_MISMATCH
    rows["births"] = rows["live_births"].mask(
        rows["live_births"].isna() | mismatch, implied
    )
    cases, births = (
        rows.pivot(index="geography_code", columns="stratum", values=column)[
            BROAD_BANDS
        ].astype(float)
        for column in ("cases", "births")
    )
    totals = release[release["stratum_type"] == "total"]
    total = totals.groupby("geography_code")["cases"].first().reindex(cases.index)
    known = cases.sum(axis=1)
    total = total.fillna(known).clip(lower=known)
    # A suppressed band is not an unknown age, so both bands must be printed.
    usable = (
        (1 - known / total <= MAX_UNKNOWN_AGE)
        & cases.notna().all(axis=1)
        & births.notna().all(axis=1)
    )
    # Share cases with unknown maternal age between the bands.
    cases = cases.mul(total / known, axis=0)
    years = rows.groupby("geography_code")[["period_start", "period_end"]].first()
    return cases[usable], births[usable], years[usable]


def band_ageing(
    births: pd.DataFrame,
    rates: pd.DataFrame,
    early: tuple[int, int],
    late: tuple[int, int],
) -> np.ndarray:
    """Change in the expected rate within each broad band from age alone."""
    bands = births_by_band(births, rates)
    per_birth = rates.set_index("age_band")["prevalence_per_10000"] / 1e4
    expected = broad_bands(bands.mul(per_birth, axis=0), rates)
    exposure = broad_bands(bands, rates)
    levels = [
        expected.loc[:, first:last].sum(axis=1)
        / exposure.loc[:, first:last].sum(axis=1)
        for first, last in (early, late)
    ]
    return (levels[1] / levels[0]).loc[BROAD_BANDS].to_numpy()


def change_summary(
    observed: np.ndarray, expected: np.ndarray, rng: np.random.Generator
) -> dict[str, float]:
    """Observed over expected cases, resampling programmes for the interval."""
    n = len(observed)
    pick = rng.integers(0, n, (BOOTSTRAP_DRAWS, n))
    draws = observed[pick].sum(axis=(1, 2)) / expected[pick].sum(axis=(1, 2))
    low, high = np.percentile(draws, [2.5, 97.5])
    by_band = observed.sum(axis=0) / expected.sum(axis=0)
    ratios = observed.sum(axis=1) / expected.sum(axis=1)
    return {
        "change_pct": 100 * (observed.sum() / expected.sum() - 1),
        "lower_95": 100 * (low - 1),
        "upper_95": 100 * (high - 1),
        "median_programme_pct": 100 * (float(np.median(ratios)) - 1),
        "change_lt35_pct": 100 * (by_band[0] - 1),
        "change_ge35_pct": 100 * (by_band[1] - 1),
    }


def within_programme_changes(
    estimates: pd.DataFrame,
    profiles: pd.DataFrame,
    births: pd.DataFrame,
    rates: pd.DataFrame,
    paths: pd.DataFrame,
) -> pd.DataFrame:
    """Change in prevalence at each age within the same programmes.

    Expected cases apply a programme's earlier rates under and over 35 to its
    later births, with national ageing inside each band.
    """
    rng = np.random.default_rng(SEED)
    keyed = profiles.set_index(["source_id", "geography_code"])
    flags = ["includes_fetal_deaths", "includes_terminations"]
    share = paths.set_index("year")
    rows = []
    for early, late in WINDOW_PAIRS:
        cases_a, births_a, years_a = window_counts(estimates, WINDOW_SOURCES[early])
        cases_b, births_b, years_b = window_counts(estimates, WINDOW_SOURCES[late])
        both = cases_a.index.intersection(cases_b.index)
        spans = [
            years.loc[both, "period_end"] - years.loc[both, "period_start"] + 1
            for years in (years_a, years_b)
        ]
        growth = births_b.loc[both].sum(axis=1) / births_a.loc[both].sum(axis=1)
        same_area_from = both.map(lambda code: AREA_CHANGES.get(code, 0))
        keep = (
            (spans[0] >= MIN_WINDOW_YEARS)
            & (spans[1] >= MIN_WINDOW_YEARS)
            & (years_b.loc[both, "period_end"] > years_a.loc[both, "period_end"])
            & growth.between(*BIRTHS_CHANGE)
            & (years_a.loc[both, "period_start"] >= same_area_from)
        )
        both = both[keep.to_numpy()]
        observed = cases_b.loc[both]
        expected = (
            cases_a.loc[both]
            / births_a.loc[both]
            * births_b.loc[both]
            * band_ageing(births, rates, early, late)
        )
        # A method that either release leaves out is not known to be unchanged.
        before, after = (
            keyed.loc[WINDOW_SOURCES[window]]
            .reindex(both)[[*flags, "ascertainment"]]
            .astype(str)
            for window in (early, late)
        )
        known = before.notna() & after.notna()
        excludes = (before["includes_terminations"] == "False") & (
            after["includes_terminations"] == "False"
        )
        groups = {
            "all": np.full(len(both), True),
            "outcomes and case finding unchanged": ((before == after) & known)
            .all(axis=1)
            .to_numpy(),
            "excludes terminations in both": excludes.to_numpy(),
            "without five unusual states": ~both.isin(UNUSUAL),
        }
        levels = [
            share.loc[first:last, "recorded"].sum()
            / share.loc[first:last, "fixed_rates_by_age"].sum()
            for first, last in (early, late)
        ]
        for name, chosen in groups.items():
            rows.append(
                {
                    "early": f"{early[0]}-{early[1]}",
                    "late": f"{late[0]}-{late[1]}",
                    "group": name,
                    "programmes": int(chosen.sum()),
                    "late_cases": observed[chosen].to_numpy().sum(),
                    **change_summary(
                        observed[chosen].to_numpy(), expected[chosen].to_numpy(), rng
                    ),
                    "constant_share_pct": 100 * (levels[1] / levels[0] - 1),
                }
            )
    return pd.DataFrame(rows)


def surveillance_path(expected: pd.Series, change_pct: float, years: int) -> pd.Series:
    """Fixed-rate births with a steady change in rates to the last surveillance year."""
    slope = np.log1p(change_pct / 100) / years
    elapsed = expected.index.to_numpy().clip(max=LAST_SURVEILLANCE_YEAR)
    return expected * np.exp(slope * (elapsed - RATES_MID_YEAR))


def path_totals(expected: pd.Series, changes: pd.DataFrame) -> pd.DataFrame:
    """National totals when rates change as they did within programmes."""
    early, late = PATH_PAIR
    pair = changes[
        (changes["early"] == f"{early[0]}-{early[1]}")
        & (changes["late"] == f"{late[0]}-{late[1]}")
    ].set_index("group")
    columns = {
        "estimate": "change_pct",
        "at_lower_95": "lower_95",
        "at_upper_95": "upper_95",
    }
    rows = []
    for group in pair.index:
        row: dict[str, object] = {"group": group}
        for label, column in columns.items():
            path = surveillance_path(
                expected, float(pair.loc[group, column]), late[0] - early[0]
            )
            row[f"total_{label}"] = path.loc[list(YEARS)].sum()
            for year in (2016, 2020, 2024):
                row[f"births_{year}_{label}"] = path.loc[year]
        rows.append(row)
    return pd.DataFrame(rows)


def case_finding_scenarios(totals: pd.DataFrame) -> pd.DataFrame:
    """Totals if every programme made the errors that one study measured."""
    estimates = totals.set_index("group").loc[list(RANGE_GROUPS), "total_estimate"]
    rows = []
    for study, found, correct in CASE_FINDING_STUDIES:
        factor = correct / found
        rows.append(
            {
                "study": study,
                "share_of_cases_found": found,
                "share_of_reports_correct": correct,
                "true_cases_per_reported_case": factor,
                "total_low": estimates.min() * factor,
                "total_high": estimates.max() * factor,
            }
        )
    return pd.DataFrame(rows)


def annual_change(values: pd.Series) -> float:
    """Log-linear change a year, in percent."""
    slope = np.polyfit(values.index.to_numpy(float), np.log(values.to_numpy(float)), 1)
    return float(100 * (np.exp(slope[0]) - 1))


def rate_changes(paths: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Change a year in expected prevalence under each reading."""
    table = paths.set_index("year").loc[first:last]
    columns = ["fixed_rates_by_age", "constant_ratio_2016_2020", "DSP008", "DSP010"]
    return pd.DataFrame(
        {
            "reading": columns,
            "first_year": first,
            "last_year": last,
            "annual_pct": [annual_change(table[c] / table["births"]) for c in columns],
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    init_script()
    out = args.output_dir or Path("output/live_birth_level") / datetime.now(
        UTC
    ).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {str(path): sha256(path) for path in INPUTS.values()}
    frames = {name: pd.read_csv(p, low_memory=False) for name, p in INPUTS.items()}
    rates, births = frames["rates"], frames["births"]
    models = {name: frames[name] for name in ("DSP008", "DSP010")}
    programmes = frames["programmes"].set_index("geography_code")

    bands = births_by_band(births, rates)
    expected = expected_births(bands, rates)
    totals = frames["recorded"]
    if (
        not births.groupby("year")["births"]
        .sum()
        .equals(totals.set_index("year")["births"])
    ):
        raise ValueError("The two resident tables give different births")
    paths = yearly_paths(expected, totals, models)
    windows = window_levels(expected, births, models)
    cases, programme_births = programme_rates(frames["estimates"], programmes)
    level = programme_level(
        cases,
        programme_births,
        programme_groups(programmes),
        broad_bands(bands, rates),
    )
    changes = rate_changes(paths, 2016, 2022)
    within = within_programme_changes(
        frames["estimates"], frames["profiles"], births, rates, paths
    )
    adjusted = path_totals(expected, within)
    scenarios = case_finding_scenarios(adjusted)
    paths = paths[paths["year"] >= min(YEARS)]
    total = expected.loc[list(YEARS)].sum()

    save_csv(paths, out, "yearly_paths.csv")
    save_csv(windows, out, "window_levels.csv")
    save_csv(level, out, "programme_level.csv")
    save_csv(changes, out, "prevalence_changes.csv")
    save_csv(within, out, "within_programme_changes.csv")
    save_csv(adjusted, out, "surveillance_path_totals.csv")
    save_csv(scenarios, out, "case_finding_scenarios.csv")

    snapshot = git_snapshot(Path.cwd())
    manifest = {
        "ai_assisted": "Claude Code (Opus 5.6)",
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": snapshot.commit,
        "git_dirty": snapshot.dirty,
        "python": platform.python_version(),
        "packages": package_versions(["numpy", "pandas"]),
        "code_sha256": {
            "scripts/analyse_live_birth_level.py": sha256(Path(__file__).resolve())
        },
        "input_sha256": hashes,
        "published_rates": "Table 1, live births from all programmes: Prevalence of structural birth defects among infants with Down syndrome, 2013-2017, doi:10.1002/bdr2.1854. Read from the PubMed Central manuscript, PMC7978493.",
        "births": "US resident births by single year of maternal age. Recorded: confirmed or pending Down syndrome checkbox, by year for all ages.",
        "programmes": "Statewide programmes in the 2026 NBDPN release, mostly 2018-2022.",
        "within_programme": "Programmes with at most a third of cases of unknown maternal age, at least four delivery years in each window and births within 0.8 to 1.25 times the earlier births. Each programme's later cases divided by those its earlier rates under and over 35 imply for its later births, with national ageing inside each band. Intervals resample programmes.",
        "unusual_states": {
            "codes": list(UNUSUAL),
            "chosen": "after seeing the results",
        },
        "surveillance_path": f"Fixed-rate births times a steady change in rates from {RATES_MID_YEAR} to {LAST_SURVEILLANCE_YEAR}, then no further change. The yearly change comes from the first window pair.",
        "case_finding": {
            "method": "Each scenario multiplies the 2016-2024 totals by true cases per reported case, as if every programme made the errors that one study measured.",
            "sources": [
                "doi:10.1177/003335491212700407",
                "doi:10.1177/0033354918763168",
                "PMC1403336",
                "doi:10.1002/tera.1079",
            ],
        },
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": SEED, "unit": "programme"},
        "small_cells": "Outputs hold national totals and rates pooled over at least seven programmes. Changes within programmes are pooled over the programme groups shown. No cell is based on fewer than 10 recorded cases.",
    }
    manifest["artefact_sha256"] = {p.name: sha256(p) for p in sorted(out.glob("*.csv"))}
    write_text_atomically(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for frame in (paths, windows, level.T, changes, within, adjusted.T, scenarios):
            print(frame.round(3).to_string(), flush=True)
    print(f"Total 2016-2024 at fixed rates: {total:,.0f}", flush=True)
    print(f"Output: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
