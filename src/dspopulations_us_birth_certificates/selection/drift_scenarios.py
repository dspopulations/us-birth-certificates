# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Recording-drift scenarios for refitting DSP009.

AI-assisted by Claude Code (Opus 5.5).

DSP009 lets recording drift after its last surveillance window as a random
walk on the logit scale. The step scale decides how much of a post-window fall
in recorded births goes to recording rather than to prevalence. Certificate
counts cannot settle that split, so the refits report each scenario side by
side. Their draws must not be pooled, and their outer range is not a credible
interval.

The registry trend is the pooled annual change in the ratio of certificate to
surveillance prevalence in the Texas, New York and Michigan registries, from
the surveillance recording note. Texas carries most of its weight. It is
evidence that recording can fall, not a national recording trend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from dspopulations_us_birth_certificates.intervals import DEFAULT_ETI_PROB
from dspopulations_us_birth_certificates.selection.batch_runs import (
    argument_list,
    set_options,
)
from dspopulations_us_birth_certificates.selection.core_reduction import (
    DEFAULT_RECORDING_S_DRIFT_SIGMA,
)
from dspopulations_us_birth_certificates.selection.run_summaries import (
    first_fitted_year,
    interval,
    validation_status,
    year_draws,
)

MODEL_ID = "DSP009"
DEFAULT_YEARS = (2004, 2024)
# Years the comparison table summarises. The latest surveillance window ends
# in 2020, so drift starts in 2021.
STUDY_YEARS = (2016, 2024)
LAST_ANCHORED_YEAR = 2020
# Pooled annual change in the certificate-to-surveillance ratio across the
# three registries, 2016-2023, with its 95% interval widened for
# overdispersion: mean, lower, upper.
REGISTRY_TREND_PCT = (-3.4, -5.8, -1.0)
REGISTRY_TREND_YEARS = (2016, 2023)
REGISTRY_SOURCE = (
    "notes/data/20261211-surveillance-recording-evidence/registry_pooled_trends.csv"
)
# Recording level used to put a percentage change on the logit scale. It is
# close to the anchored-era level that earlier DSP009 fits estimated.
COMPARISON_LEVEL = 0.35


@dataclass(frozen=True)
class DriftScenario:
    """One DSP009 refit: a drift step scale and whether prevalence is held flat."""

    name: str
    drift_sigma: float
    forecast_flat: bool
    description: str


SCENARIOS = (
    DriftScenario(
        "no_drift",
        0.0,
        False,
        "No drift after the last window, so the post-window decline goes to "
        "prevalence. Reproduces the DSP008 recording structure.",
    ),
    DriftScenario(
        "default_drift",
        DEFAULT_RECORDING_S_DRIFT_SIGMA,
        False,
        "Current default step scale. A fall of the pooled registry size is "
        "about 1.7 prior standard deviations by 2024.",
    ),
    DriftScenario(
        "wide_drift",
        0.15,
        False,
        "Wider step scale. A fall of the pooled registry size is within one "
        "prior standard deviation by 2024.",
    ),
    DriftScenario(
        "flat_prevalence",
        0.20,
        True,
        "Prevalence held at its last anchored level, so the post-window decline "
        "goes to recording. Expected live births then follow births by "
        "construction.",
    ),
)
SCENARIO_NAMES = tuple(s.name for s in SCENARIOS)


def get_scenario(name: str) -> DriftScenario:
    for scenario in SCENARIOS:
        if scenario.name == name:
            return scenario
    raise ValueError(f"Unknown drift scenario {name!r}")


def prior_drift_sd(sigma: float, steps: int) -> float:
    """Prior SD of the summed random-walk drift after ``steps`` steps."""
    return sigma * math.sqrt(steps)


def logit_change(
    annual_pct: float, steps: int, level: float = COMPARISON_LEVEL
) -> float:
    """Logit-scale change from a steady annual percentage change in recording."""
    end = level * (1 + annual_pct / 100) ** steps
    return math.log(end / (1 - end)) - math.log(level / (1 - level))


def fit_arguments(
    scenario: DriftScenario,
    *,
    years: tuple[int, int] = DEFAULT_YEARS,
    profile: str = "reporting",
    random_seed: int = 47,
    overrides: Mapping[str, object] | None = None,
) -> list[str]:
    """Arguments for ``scripts/fit_core_reduction_model.py``, without output paths."""
    args = [
        MODEL_ID,
        "--profile",
        profile,
        "--years",
        f"{years[0]}-{years[1]}",
        "--random-seed",
        str(random_seed),
        "--recording-s-drift-sigma",
        f"{scenario.drift_sigma:g}",
    ]
    if scenario.forecast_flat:
        args.append("--anchor-forecast-flat")
    return args + argument_list(set_options(overrides or {}))


def summarise_run(
    run_dir: Path, scenario: DriftScenario, *, prob: float = DEFAULT_ETI_PROB
) -> pd.DataFrame:
    """One row per quantity for a fitted scenario, from its joint draws."""
    year0 = first_fitted_year(run_dir)
    posterior = xr.open_dataset(run_dir / "idata.nc", group="posterior")
    try:
        first, last = STUDY_YEARS
        start, end = REGISTRY_TREND_YEARS
        livebirths = sum(
            year_draws(posterior, "true_count_year", year, year0)
            for year in range(first, last + 1)
        )
        change = (
            year_draws(posterior, "true_count_year", last, year0)
            / year_draws(posterior, "true_count_year", LAST_ANCHORED_YEAR, year0)
            - 1
        )
        recording_start = year_draws(posterior, "recording_s_year", start, year0)
        recording_end = year_draws(posterior, "recording_s_year", end, year0)
        recording_trend = (recording_end / recording_start) ** (1 / (end - start)) - 1
        drift_ratio = (
            posterior["recording_s_drift_ratio"].values.ravel()
            if "recording_s_drift_ratio" in posterior
            else np.ones_like(recording_end)
        )
        quantities = {
            f"expected_livebirths_{first}_{last}": livebirths,
            f"expected_livebirths_change_{LAST_ANCHORED_YEAR}_{last}_pct": 100 * change,
            f"recording_{last}": year_draws(posterior, "recording_s_year", last, year0),
            "recording_drift_ratio": drift_ratio,
            f"recording_change_{start}_{end}_pct_per_year": 100 * recording_trend,
        }
    finally:
        posterior.close()
    status = validation_status(run_dir)
    rows = []
    for quantity, draws in quantities.items():
        mean, lo, hi = interval(np.asarray(draws, dtype=float), prob)
        registry = quantity.startswith("recording_change_")
        rows.append(
            dict(
                scenario=scenario.name,
                drift_sigma=scenario.drift_sigma,
                forecast_flat=scenario.forecast_flat,
                validation_status=status,
                quantity=quantity,
                mean=mean,
                lo=lo,
                hi=hi,
                interval_prob=prob,
                registry_mean=REGISTRY_TREND_PCT[0] if registry else np.nan,
                registry_lo95=REGISTRY_TREND_PCT[1] if registry else np.nan,
                registry_hi95=REGISTRY_TREND_PCT[2] if registry else np.nan,
            )
        )
    return pd.DataFrame(rows)
