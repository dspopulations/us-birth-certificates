# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One-at-a-time sensitivity grids for refitting the DSP models.

AI-assisted by Claude Code (Opus 5.5).

Each grid starts from a base fit and changes one assumption in each other
fit. The anchor grid varies the surveillance anchor of DSP008 and of DSP009
with the default drift. The panel grid varies the DSP010 control panel. The
reduction grid varies the DSP004 reduction priors and false-positive rate.

Report each fit beside its base. A grid is not a prior over assumptions: do
not pool its draws or call its outer range a credible interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from dspopulations_us_birth_certificates.intervals import DEFAULT_ETI_PROB
from dspopulations_us_birth_certificates.selection.anomaly_panel import (
    DEFAULT_PANEL_PREVALENCE_TREND_SIGMA,
)
from dspopulations_us_birth_certificates.selection.core_reduction import (
    DEFAULT_RECORDING_S_DRIFT_SIGMA,
)
from dspopulations_us_birth_certificates.selection.run_summaries import (
    first_fitted_year,
    interval,
    read_validation,
    year_draws,
)

# A fit-script option and its value; None marks a switch with no value.
Argument = tuple[str, str | None]

STUDY_YEARS = (2016, 2024)
# 2018 is the centre of the last surveillance window, so the change to 2024
# covers the years after the anchor ends.
PREVALENCE_CHANGE_YEARS = (2018, 2024)
# Scalar draws reported when a fit has them.
SCALAR_QUANTITIES = (
    "recording_s_drift_ratio",
    "recording_s_panel_ratio",
    "panel_recording_factor_ratio",
    "panel_loading_ds",
)
PINNED_PANEL_CSV = "data/us-births-anomaly-panel-conditions-pinned.csv"
PANEL_CONTROLS = {
    "ca_hypo": "hypospadias",
    "ca_clpal": "cleft palate alone",
    "ca_cleft": "cleft lip with or without cleft palate",
    "ca_limb": "limb reduction defect",
}
# The August anchored settings, which the phase 1 and phase 2 fits used.
ANCHORED_SAMPLER: tuple[Argument, ...] = (
    ("--draws", "4000"),
    ("--tune", "4000"),
    ("--target-accept", "0.99"),
)
PANEL_SAMPLER: tuple[Argument, ...] = (
    ("--draws", "4000"),
    ("--tune", "6000"),
    ("--target-accept", "0.995"),
)


@dataclass(frozen=True)
class GridBase:
    """The fit a grid varies: a model, its years and its settings."""

    name: str
    model_id: str
    years: tuple[int, int]
    arguments: tuple[Argument, ...]
    sampler: tuple[Argument, ...]
    description: str


@dataclass(frozen=True)
class Variation:
    """One changed assumption, applied to a base fit."""

    name: str
    axis: str
    arguments: tuple[Argument, ...]
    description: str


@dataclass(frozen=True)
class Grid:
    name: str
    bases: tuple[GridBase, ...]
    variations: tuple[Variation, ...]


@dataclass(frozen=True)
class SensitivityFit:
    grid: str
    base: GridBase
    variation: Variation

    @property
    def fit_id(self) -> str:
        return f"{self.base.name}/{self.variation.name}"


BASE_VARIATION = Variation("base", "base", (), "The base fit, refitted in the grid.")

ANCHOR_GRID = Grid(
    "anchor",
    (
        GridBase(
            "DSP008",
            "DSP008",
            (2004, 2024),
            (),
            ANCHORED_SAMPLER,
            "Phase 1 main fit: one recording level for each certificate revision.",
        ),
        GridBase(
            "DSP009_default_drift",
            "DSP009",
            (2004, 2024),
            (("--recording-s-drift-sigma", f"{DEFAULT_RECORDING_S_DRIFT_SIGMA:g}"),),
            ANCHORED_SAMPLER,
            "Phase 2 default drift scenario: recording drifts after 2020.",
        ),
    ),
    (
        Variation(
            "obs_sigma_0.10",
            "observation_sd",
            (("--anchor-obs-sigma-fixed", "0.10"),),
            "Surveillance observation SD 0.10 instead of 0.05.",
        ),
        Variation(
            "obs_sigma_0.20",
            "observation_sd",
            (("--anchor-obs-sigma-fixed", "0.20"),),
            "Surveillance observation SD 0.20 instead of 0.05.",
        ),
        Variation(
            "independent_errors",
            "window_error_correlation",
            (("--anchor-overlap-share", "0"),),
            "Independent window errors instead of errors shared by overlapping windows.",
        ),
        Variation(
            "non_overlapping",
            "windows",
            (("--anchor-non-overlapping", None),),
            "A non-overlapping subset of surveillance windows instead of all.",
        ),
        Variation(
            "level_prior_0.0010",
            "level_prior",
            (("--anchor-level-prior-prevalence", "0.0010"),),
            "Starting prevalence prior median 0.0010 instead of 0.0013.",
        ),
        Variation(
            "level_prior_0.0016",
            "level_prior",
            (("--anchor-level-prior-prevalence", "0.0016"),),
            "Starting prevalence prior median 0.0016 instead of 0.0013.",
        ),
        Variation(
            "equal_years",
            "window_weights",
            (("--anchor-window-weighting", "equal_years"),),
            "Equal weight for each year of a window instead of birth weights.",
        ),
        Variation(
            "confirmed_only",
            "recorded_cases",
            (("--confirmed-only", None),),
            "Confirmed certificate flags only; pending flags count as non-cases.",
        ),
    ),
)


def _without_control(condition: str) -> Variation:
    others = ",".join(name for name in PANEL_CONTROLS if name != condition)
    return Variation(
        f"without_{condition}",
        "controls",
        (("--panel-conditions", others),),
        f"Controls without {PANEL_CONTROLS[condition]}.",
    )


PANEL_GRID = Grid(
    "panel",
    (
        GridBase(
            "DSP010",
            "DSP010",
            (2004, 2024),
            (
                ("--panel-conditions-csv", PINNED_PANEL_CSV),
                ("--panel-prevalence-trend-sigma", "0"),
            ),
            PANEL_SAMPLER,
            "Phase 1 main fit: Texas trends pinned for three controls, no shared "
            "prevalence trend.",
        ),
    ),
    (
        Variation(
            "shared_trend",
            "shared_prevalence_trend",
            (
                (
                    "--panel-prevalence-trend-sigma",
                    f"{DEFAULT_PANEL_PREVALENCE_TREND_SIGMA:g}",
                ),
            ),
            "A shared control prevalence trend with prior SD "
            f"{DEFAULT_PANEL_PREVALENCE_TREND_SIGMA:g} log a year instead of none.",
        ),
        Variation(
            "loading_fixed_1",
            "loading",
            (("--panel-loading-fixed", "1"),),
            "Down syndrome loading fixed at 1 instead of estimated.",
        ),
        *(_without_control(condition) for condition in PANEL_CONTROLS),
    ),
)

REDUCTION_GRID = Grid(
    "reduction",
    (
        GridBase(
            "DSP004",
            "DSP004",
            STUDY_YEARS,
            (),
            (),
            "Phase 1 main fit at the reporting profile.",
        ),
    ),
    (
        Variation(
            "f_zero",
            "false_positive_rate",
            (("--false-positive-rate", "0"),),
            "No false-positive flags instead of a rate of 0.000078.",
        ),
        Variation(
            "f_high",
            "false_positive_rate",
            (("--false-positive-rate", "0.00012"),),
            "False-positive rate 0.00012, the August high value, instead of 0.000078.",
        ),
        Variation(
            "wide_reduction",
            "reduction_sigma",
            (
                ("--observed-reduction-sigma", "0.40"),
                ("--extrapolated-reduction-sigma", "0.90"),
            ),
            "Reduction prior widths doubled, to 0.40 and 0.90 on the logit scale.",
        ),
        Variation(
            "error_corr_0.9",
            "reduction_error_correlation",
            (("--reduction-error-correlation", "0.9"),),
            "Yearly reduction prior errors correlated at 0.9 instead of 0.",
        ),
        Variation(
            "shift_m0.4",
            "calibration_shift",
            (("--reduction-calibration-shift-logit", "-0.4"),),
            "Reduction trajectory shifted by -0.4 on the logit scale.",
        ),
        Variation(
            "shift_p0.4",
            "calibration_shift",
            (("--reduction-calibration-shift-logit", "0.4"),),
            "Reduction trajectory shifted by +0.4 on the logit scale.",
        ),
    ),
)

GRIDS = (ANCHOR_GRID, PANEL_GRID, REDUCTION_GRID)
GRID_NAMES = tuple(grid.name for grid in GRIDS)


def get_grid(name: str) -> Grid:
    for grid in GRIDS:
        if grid.name == name:
            return grid
    raise ValueError(f"Unknown sensitivity grid {name!r}")


def grid_fits(
    grid: Grid,
    *,
    bases: set[str] | None = None,
    variations: set[str] | None = None,
) -> list[SensitivityFit]:
    """The grid's fits, each base first, optionally filtered by name."""
    fits = []
    for base in grid.bases:
        if bases is not None and base.name not in bases:
            continue
        for variation in (BASE_VARIATION, *grid.variations):
            if variations is not None and variation.name not in variations:
                continue
            fits.append(SensitivityFit(grid.name, base, variation))
    return fits


def fit_arguments(
    fit: SensitivityFit,
    *,
    profile: str = "reporting",
    random_seed: int = 47,
    overrides: dict[str, object] | None = None,
) -> list[str]:
    """Arguments for ``scripts/fit_core_reduction_model.py``, without output paths.

    The variation replaces any base option of the same name. Overrides replace
    the base sampler settings when given.
    """
    base = fit.base
    options: dict[str, str | None] = {}
    options.update(base.sampler)
    options.update(base.arguments)
    options.update(fit.variation.arguments)
    for flag, value in (overrides or {}).items():
        if value is True:
            options[flag] = None
        elif value not in (None, False):
            options[flag] = str(value)
    args = [
        base.model_id,
        "--profile",
        profile,
        "--years",
        f"{base.years[0]}-{base.years[1]}",
        "--random-seed",
        str(random_seed),
    ]
    for flag, value in options.items():
        args.append(flag)
        if value is not None:
            args.append(value)
    return args


def summarise_fit(
    run_dir: Path, fit: SensitivityFit, *, prob: float = DEFAULT_ETI_PROB
) -> pd.DataFrame:
    """One row per quantity for a fitted run, from its joint draws."""
    year0 = first_fitted_year(run_dir)
    first, last = STUDY_YEARS
    start, end = PREVALENCE_CHANGE_YEARS
    posterior = xr.open_dataset(run_dir / "idata.nc", group="posterior")
    try:
        quantities: dict[str, np.ndarray] = {
            f"expected_livebirths_{first}_{last}": np.sum(
                [
                    year_draws(posterior, "true_count_year", year, year0)
                    for year in range(first, last + 1)
                ],
                axis=0,
            ),
            f"recording_{first}": year_draws(
                posterior, "recording_s_year", first, year0
            ),
            f"recording_{last}": year_draws(posterior, "recording_s_year", last, year0),
        }
        # Models without the anchor have no latent prevalence.
        if "prevalence_year" in posterior:
            quantities[f"prevalence_change_{start}_{end}_pct"] = 100 * (
                year_draws(posterior, "prevalence_year", end, year0)
                / year_draws(posterior, "prevalence_year", start, year0)
                - 1
            )
        for name in SCALAR_QUANTITIES:
            if name in posterior:
                quantities[name] = posterior[name].values.ravel()
    finally:
        posterior.close()
    status = read_validation(run_dir).get("status", "missing")
    rows = []
    for quantity, draws in quantities.items():
        mean, lo, hi = interval(np.asarray(draws, dtype=float), prob)
        rows.append(
            dict(
                grid=fit.grid,
                base=fit.base.name,
                fit=fit.variation.name,
                model_id=fit.base.model_id,
                axis=fit.variation.axis,
                validation_status=status,
                quantity=quantity,
                mean=mean,
                lo=lo,
                hi=hi,
                interval_prob=prob,
            )
        )
    return pd.DataFrame(rows)


def compare_to_base(table: pd.DataFrame) -> pd.DataFrame:
    """Add each base fit's values and the change from them to every row.

    Rows whose base fit is absent keep missing comparison values.
    """
    base = table.loc[
        table.fit == BASE_VARIATION.name, ["base", "quantity", "mean", "lo", "hi"]
    ].rename(columns={"mean": "base_mean", "lo": "base_lo", "hi": "base_hi"})
    out = table.merge(base, on=["base", "quantity"], how="left", validate="m:1")
    out["diff_from_base"] = out["mean"] - out["base_mean"]
    # A percentage change of a percentage is not meaningful.
    relative = ~out.quantity.str.endswith("_pct")
    out["pct_from_base"] = np.where(
        relative, 100 * (out["mean"] / out["base_mean"] - 1), np.nan
    )
    base_width = out["base_hi"] - out["base_lo"]
    out["width_ratio"] = (out["hi"] - out["lo"]) / base_width.where(base_width > 0)
    return out


def fit_record(
    run_dir: Path, fit: SensitivityFit, *, exit_code: int, seconds: float
) -> dict[str, Any]:
    """One row describing a fit's run and its validation record."""
    validation = read_validation(run_dir)
    convergence = validation.get("convergence") or {}
    bfmi = validation.get("bfmi") or []
    return dict(
        grid=fit.grid,
        base=fit.base.name,
        fit=fit.variation.name,
        model_id=fit.base.model_id,
        axis=fit.variation.axis,
        description=fit.variation.description,
        exit_code=exit_code,
        seconds=round(seconds, 1),
        validation_status=validation.get("status", "missing"),
        max_rhat=convergence.get("max_rhat"),
        min_ess=convergence.get("min_ess"),
        divergences=validation.get("divergences"),
        max_treedepth_hits=validation.get("max_treedepth_hits"),
        min_bfmi=min(bfmi) if bfmi else None,
    )
