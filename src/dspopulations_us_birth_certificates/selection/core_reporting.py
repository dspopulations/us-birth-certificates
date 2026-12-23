# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reporting outputs for the core reduction-recording model."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dse_research_utils.plot.styles as plot_styles
import numpy as np
import pandas as pd
import xarray as xr
from dse_research_utils.statistics.transforms import invlogit

from dspopulations_us_birth_certificates.chance import (
    get_ds_lb_nt_probability_array,
)
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_ETI_PROB,
    interval_label,
    normal_interval_z,
    posterior_mean_eti,
)
from dspopulations_us_birth_certificates.plot_utils import save_figure_strict
from dspopulations_us_birth_certificates.report_readers import read_csv_artefact
from dspopulations_us_birth_certificates.selection.data import maternal_age_band_index
from dspopulations_us_birth_certificates.selection.diagnostics import convergence_health
from dspopulations_us_birth_certificates.selection.priors import AGE_LEVELS, logit
from dspopulations_us_birth_certificates.selection.run_summaries import (
    validation_status,
)

DEFAULT_INTERVAL_PROB = DEFAULT_ETI_PROB


def _inv_logit(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(invlogit(np.asarray(x, dtype=float)))


def _summary(
    draws: np.ndarray, *, interval_prob: float = DEFAULT_INTERVAL_PROB
) -> dict[str, float]:
    """Mean and equal-tail interval for a draw array."""
    return posterior_mean_eti(draws, prob=interval_prob)


def _year_labels(cells: pd.DataFrame, year_range: tuple[int, int] | None) -> list[int]:
    n_year = int(cells["year_idx"].max()) + 1 if len(cells) else 0
    if year_range is not None:
        return list(range(int(year_range[0]), int(year_range[0]) + n_year))
    return list(range(n_year))


def _require_posterior_predictive(idata: Any):
    try:
        return idata.posterior_predictive["R_obs"]
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "Core reporting requires posterior predictive draws for R_obs."
        ) from exc


def _save_figure(fig, out_dir: Path, stem: str) -> None:
    save_figure_strict(fig, out_dir / "plots", stem)


def json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of a table as strict JSON values, with missing numbers as null."""
    text = frame.to_json(orient="records")
    assert text is not None  # to_json returns a string when no path is given.
    return json.loads(text)


def stack_draws(variable: xr.DataArray, *dims: str) -> np.ndarray:
    """Values with one row per draw, chain by chain, then ``dims`` in order."""
    stacked = variable.stack(sample=("chain", "draw")).transpose("sample", *dims)
    return np.asarray(stacked.values, dtype=float)


def cell_recording_sensitivity(
    posterior: xr.Dataset, cells: pd.DataFrame, *, recording_model: str
) -> np.ndarray:
    """Draws of the recording sensitivity that the model used for each cell.

    ``recording_s_year`` includes any post-anchor drift or anomaly-panel factor.
    In a model that splits cells by certificate version, it is the level for the
    revised certificate. The model moves births on the unrevised certificate
    from that yearly level by a constant on the logit scale, so the yearly
    changes reach both versions. ``recording_s_unrevised`` holds the unrevised
    level before drift or panel. See ``core_components.build_recording``.
    """
    s_year = stack_draws(posterior["recording_s_year"], "year")
    s_cell = s_year[:, cells["year_idx"].to_numpy(dtype=int)]
    if recording_model != "revision":
        return s_cell

    if "revised" not in cells:
        raise ValueError(
            "A revision-split fit needs cells with a 'revised' column, because "
            "recording_s_year is the level for the revised certificate only."
        )
    revised = cells["revised"].to_numpy(dtype=int)
    if not np.isin(revised, (0, 1)).all():
        raise ValueError("revised must be 0 or 1.")
    missing = [
        name
        for name in ("recording_s", "recording_s_unrevised")
        if name not in posterior
    ]
    if missing:
        raise ValueError(f"The revision-split posterior has no {missing!r}.")
    shift = logit(stack_draws(posterior["recording_s_unrevised"])) - logit(
        stack_draws(posterior["recording_s"])
    )
    unrevised = revised == 0
    s_cell[:, unrevised] = _inv_logit(
        logit(s_cell[:, unrevised]) + shift[:, np.newaxis]
    )
    return s_cell


def fit_health(run_dir: Path) -> dict[str, Any]:
    """Sampler health and validation status of one saved fit.

    ``validation.json`` covers more than the summary table can show, such as the
    energy diagnostic, so a fit that failed validation is never healthy. Fits
    before September 2026 have no such file. Their status is ``missing``, and
    R-hat, effective sample size and divergences decide alone.
    """
    summary = read_csv_artefact(run_dir / "summary.csv", index_col=0)
    health = convergence_health(summary)
    path = run_dir / "idata.nc"
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        with xr.open_dataset(path, group="sample_stats") as sample_stats:
            divergences = (
                int(sample_stats["diverging"].sum())
                if "diverging" in sample_stats
                else None
            )
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read sample_stats from {path}.") from exc
    status = validation_status(run_dir)
    return {
        "validation_status": status,
        "max_rhat": float(health["max_rhat"]),
        "min_ess": float(health["min_ess"]),
        "convergence_ok": bool(health["all_ok"]),
        "divergences": divergences,
        "fit_healthy": bool(
            health["all_ok"] and divergences == 0 and status in {"passed", "missing"}
        ),
    }


def describe_health(health: dict[str, Any]) -> str:
    """The values that decide whether ``fit_health`` calls a fit healthy."""
    return (
        f"max R-hat {health['max_rhat']:.4f}, min ESS {health['min_ess']:.0f}, "
        f"divergences {health['divergences']}, "
        f"validation {health['validation_status']}"
    )


def _interval_yerr(mean: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Matplotlib-safe asymmetric error bars from interval bounds."""
    return np.vstack((np.maximum(mean - lo, 0.0), np.maximum(hi - mean, 0.0)))


def _natural_expected_by_year(
    cells: pd.DataFrame,
    theta_lb_age: np.ndarray,
    *,
    n_year: int,
) -> np.ndarray:
    out = np.zeros(n_year, dtype=float)
    age_idx = cells["age_idx"].to_numpy()
    year_idx = cells["year_idx"].to_numpy()
    n_cell = cells["N_cell"].to_numpy(dtype=float)
    for y in range(n_year):
        mask = year_idx == y
        out[y] = float((n_cell[mask] * theta_lb_age[age_idx[mask]]).sum())
    return out


def _natural_expected_by_year_age(
    cells: pd.DataFrame,
    theta_lb_age: np.ndarray,
    *,
    n_year: int,
    n_age: int,
) -> np.ndarray:
    """Return natural-DS expected counts for every modelled year and age."""
    out = np.zeros((n_year, n_age), dtype=float)
    age_idx = cells["age_idx"].to_numpy(dtype=int)
    year_idx = cells["year_idx"].to_numpy(dtype=int)
    natural_cell = cells["N_cell"].to_numpy(dtype=float) * theta_lb_age[age_idx]
    np.add.at(out, (year_idx, age_idx), natural_cell)
    return out


def _theta_lb_age_for_report(
    idata: Any,
    cells: pd.DataFrame,
    priors_config: dict[str, Any],
    *,
    n_age: int,
) -> np.ndarray:
    """Resolve the Morris age curve actually used by the fitted model."""
    constant_data = getattr(idata, "constant_data", None)
    if constant_data is not None and "theta_lb_age" in constant_data:
        theta = np.asarray(constant_data["theta_lb_age"].values, dtype=float)
    elif "maternal_age" in cells:
        age_table = (
            cells[["age_idx", "maternal_age"]].drop_duplicates().sort_values("age_idx")
        )
        theta = np.asarray(
            get_ds_lb_nt_probability_array(
                age_table["maternal_age"].to_numpy(dtype=int)
            ),
            dtype=float,
        )
    else:
        theta = np.asarray(priors_config["theta_lb_age"], dtype=float)
    if len(theta) != n_age:
        raise ValueError(
            f"Resolved theta_lb_age has length {len(theta)}, but the cells use "
            f"{n_age} ages."
        )
    return theta


def _age_reduction_variable(idata: Any) -> str | None:
    """Return the supported age-specific reduction variable, when present."""
    for name in ("rho_year_age", "rho_age_year"):
        if name not in idata.posterior:
            continue
        dims = set(idata.posterior[name].dims)
        if not {"year", "age"}.issubset(dims):
            raise ValueError(
                f"Posterior variable {name!r} must have 'year' and 'age' dimensions."
            )
        return name
    return None


def _age_labels(
    cells: pd.DataFrame, rho_year_age: Any | None = None
) -> list[str | int]:
    """Resolve report labels for age bands or exact maternal ages."""
    if "maternal_age" in cells:
        n_age = int(cells["age_idx"].max()) + 1 if len(cells) else 0
        label_column = (
            "maternal_age_label" if "maternal_age_label" in cells else "maternal_age"
        )
        label_columns = ["age_idx", "maternal_age"]
        if label_column != "maternal_age":
            label_columns.append(label_column)
        labels = cells[label_columns].drop_duplicates().sort_values("age_idx")
        counts = labels.groupby("age_idx", observed=True)[label_column].nunique()
        if len(labels) != n_age or (counts != 1).any():
            raise ValueError(
                f"{label_column} must map one-to-one to the age_idx model dimension."
            )
        return labels[label_column].tolist()

    if rho_year_age is None:
        return list(AGE_LEVELS)
    n_age = int(rho_year_age.sizes["age"])
    coord = np.asarray(rho_year_age.coords["age"].values)
    if not np.array_equal(coord, np.arange(n_age)):
        return [value.item() if hasattr(value, "item") else value for value in coord]
    return [AGE_LEVELS[idx] if idx < len(AGE_LEVELS) else idx for idx in range(n_age)]


def _prior_rho_table(
    priors_config: dict[str, Any],
    *,
    interval_prob: float,
) -> pd.DataFrame:
    mu = np.asarray(priors_config["reduction_logit"], dtype=float)
    sigma = np.asarray(priors_config["reduction_sigma"], dtype=float)
    source_mean = np.asarray(priors_config["reduction_mean"], dtype=float)
    logit_shift = float(priors_config.get("reduction_calibration_shift_logit", 0.0))
    correlation = float(priors_config.get("reduction_error_correlation", 0.0))
    shifted_mu = mu + logit_shift
    centre = _inv_logit(shifted_mu)
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    mean = (
        _inv_logit(shifted_mu[:, None] + np.sqrt(2) * sigma[:, None] * nodes)
        @ weights
        / np.sqrt(np.pi)
    )
    z = normal_interval_z(interval_prob)
    return pd.DataFrame(
        {
            "rho_prior_mean": mean,
            "rho_prior_centre": centre,
            "rho_prior_location_logit": shifted_mu,
            "rho_prior_lo": _inv_logit(shifted_mu - z * sigma),
            "rho_prior_hi": _inv_logit(shifted_mu + z * sigma),
            "rho_prior_sigma_logit": sigma,
            "rho_surveillance_anchor_mean": source_mean,
            "reduction_calibration_shift_logit": logit_shift,
            "reduction_calibration_shift_odds_multiplier": np.exp(logit_shift),
            "reduction_error_correlation": correlation,
            "rho_prior_source": priors_config.get("reduction_source", ""),
            "extrapolated": np.arange(len(mean))
            >= int(priors_config.get("extrapolated_reduction_start", 10**9))
            - int(priors_config.get("year_start", 0)),
        }
    )


def _draw_prior_stats(idata: Any, variable: str, year: int | None, prob: float):
    """Use the fitted model's prior draws, not a reconstructed different model."""
    prior = getattr(idata, "prior", None)
    if prior is None or variable not in prior:
        return None
    draws = prior[variable]
    if year is not None:
        draws = draws.isel(year=year)
    values = np.asarray(draws.values, dtype=float)
    if not values.size or not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite or empty prior draws for {variable}")
    return {**_summary(values, interval_prob=prob), "centre": float(np.median(values))}


def _report_model(idata: Any, model_config: dict | None) -> dict:
    """Prefer the saved specification; inference is for older artefacts only."""
    if model_config is not None:
        return model_config
    return {
        "reduction_model": "anchor" if "prevalence_year" in idata.posterior else "year",
        "recording_drift": "post_anchor"
        if "recording_s_drift_logit" in idata.posterior
        else "none",
        "recording_panel": "anomaly"
        if "recording_s_panel_logit" in idata.posterior
        else "none",
    }


def _fitted_reduction_prior(idata, priors_config, years, interval_prob, model_config):
    anchored = model_config.get("reduction_model") == "anchor"
    n_year = len(years)
    if len(priors_config.get("reduction_logit", [])) == n_year:
        table = _prior_rho_table(
            {**priors_config, "year_start": years[0]}, interval_prob=interval_prob
        )
    else:
        table = pd.DataFrame(index=range(n_year))
    if anchored:
        # Preserve the old series only as an explicitly unused external reference.
        for suffix in ("mean", "centre", "lo", "hi"):
            table[f"rho_external_reference_{suffix}"] = table.get(
                f"rho_prior_{suffix}", np.nan
            )
        for column in (
            "rho_prior_mean",
            "rho_prior_centre",
            "rho_prior_location_logit",
            "rho_prior_lo",
            "rho_prior_hi",
            "rho_prior_sigma_logit",
            "rho_surveillance_anchor_mean",
            "reduction_calibration_shift_logit",
            "reduction_calibration_shift_odds_multiplier",
            "reduction_error_correlation",
        ):
            table[column] = np.nan
        table["extrapolated"] = False
    table["rho_prior_source"] = (
        "unavailable" if anchored else "analytic_reduction_prior"
    )
    # Old anchored prior-predictive draws did not include the probability barrier.
    validated_prior = (
        getattr(idata, "attrs", {}).get("dsp_prior_sampling") == "rejection_weighted"
    )
    for year in range(n_year):
        stats = (
            None
            if anchored and not validated_prior
            else _draw_prior_stats(idata, "rho_year", year, interval_prob)
        )
        if stats is not None:
            for suffix in ("mean", "centre", "lo", "hi"):
                table.loc[year, f"rho_prior_{suffix}"] = stats[suffix]
            table.loc[year, "rho_prior_source"] = "fitted_model_prior_draws"
    return table


def accounting_by_year_table(
    idata: Any,
    cells: pd.DataFrame,
    priors_config: dict[str, Any],
    *,
    year_range: tuple[int, int] | None,
    interval_prob: float = DEFAULT_INTERVAL_PROB,
    model_config: dict | None = None,
) -> pd.DataFrame:
    """Build the main by-year accounting table."""
    years = _year_labels(cells, year_range)
    n_year = len(years)
    if "maternal_age" in cells:
        n_age = int(cells["age_idx"].max()) + 1 if len(cells) else 0
    else:
        n_age = len(priors_config["theta_lb_age"])
    theta = _theta_lb_age_for_report(
        idata,
        cells,
        priors_config,
        n_age=n_age,
    )
    natural = _natural_expected_by_year(cells, theta, n_year=n_year)
    observed = cells.groupby("year_idx", observed=True)["R_cell"].sum()
    births = cells.groupby("year_idx", observed=True)["N_cell"].sum()
    prior = _fitted_reduction_prior(
        idata, priors_config, years, interval_prob, _report_model(idata, model_config)
    )

    rows = []
    for y, year in enumerate(years):
        row: dict[str, float | int | str | bool] = {
            "year": year,
            "births": int(births.get(y, 0)),
            "recorded_ds": int(observed.get(y, 0)),
            "natural_expected_ds": natural[y],
            "interval_prob": interval_prob,
        }
        for var in (
            "rho_year",
            "eta_year",
            "recording_s_year",
            "true_count_year",
            "recorded_count_year_mu",
        ):
            stats = _summary(
                idata.posterior[var].sel(year=y).values,
                interval_prob=interval_prob,
            )
            row[f"{var}_mean"] = stats["mean"]
            row[f"{var}_lo"] = stats["lo"]
            row[f"{var}_hi"] = stats["hi"]
        for suffix in ("mean", "lo", "hi"):
            row[f"expected_ds_count_year_{suffix}"] = row[f"true_count_year_{suffix}"]
        row["count_estimand"] = "expected_burden_not_realised_count"
        for col in prior.columns:
            row[col] = prior.iloc[y][col]
        rows.append(row)
    return pd.DataFrame(rows)


def headline_table(
    idata: Any,
    cells: pd.DataFrame,
    accounting: pd.DataFrame,
    priors_config: dict[str, Any],
    *,
    interval_prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """One-row-per-headline summary for the report top section."""
    total_true = _summary(
        idata.posterior["true_count_total"].values,
        interval_prob=interval_prob,
    )
    recording_s = _summary(
        idata.posterior["recording_s"].values,
        interval_prob=interval_prob,
    )
    total_births = int(cells["N_cell"].sum())
    total_recorded = int(cells["R_cell"].sum())
    # The age-expected total is a fixed input, so the interval for the reduction
    # follows from the interval for the expected total, with its ends swapped.
    natural_total = float(accounting["natural_expected_ds"].sum())
    recording_note = (
        "Recording sensitivity on the revised certificate, before any drift or "
        "panel factor"
        if "recording_s_unrevised" in idata.posterior
        else "Global certificate recording-sensitivity centre; equals overall "
        "sensitivity in constant-s models"
    )
    recording_prior_mean = _inv_logit(
        float(priors_config.get("recording_s_logit", logit(0.5)))
    ).item()
    return pd.DataFrame(
        [
            {
                "metric": "livebirths",
                "mean": total_births,
                "lo": np.nan,
                "hi": np.nan,
                "notes": "Total livebirths in modelled cells",
            },
            {
                "metric": "recorded_ds",
                "mean": total_recorded,
                "lo": np.nan,
                "hi": np.nan,
                "notes": "Births with DS recorded on certificate",
            },
            {
                "metric": "natural_expected_ds",
                "mean": natural_total,
                "lo": np.nan,
                "hi": np.nan,
                "notes": "Morris/de Graaf age-expected DS livebirths before reduction",
            },
            {
                "metric": "expected_ds_livebirths",
                **total_true,
                "notes": (
                    f"Posterior expected DS livebirth total ({interval_label(interval_prob)}"
                    " ETI)"
                ),
            },
            {
                "metric": "aggregate_reduction",
                "mean": 1.0 - total_true["mean"] / natural_total,
                "lo": 1.0 - total_true["hi"] / natural_total,
                "hi": 1.0 - total_true["lo"] / natural_total,
                "notes": (
                    "1 - expected DS livebirths / age-expected DS livebirths "
                    f"({interval_label(interval_prob)} ETI)"
                ),
            },
            {
                "metric": "recording_s",
                **recording_s,
                "notes": (
                    f"{recording_note}; prior median {recording_prior_mean:.3f}; "
                    f"{interval_label(interval_prob)} ETI"
                ),
            },
        ]
    )


def reduction_prior_posterior_table(
    accounting: pd.DataFrame,
) -> pd.DataFrame:
    """Table comparing the marginal rho prior and posterior by year.

    New accounting tables distinguish the prior mean and median. Older tables
    used rho_prior_mean as a median alias; inspect rho_prior_source before using
    a legacy file as a description of the fitted model.
    """
    cols = [
        "year",
        "rho_prior_mean",
        "rho_prior_centre",
        "rho_prior_location_logit",
        "rho_prior_lo",
        "rho_prior_hi",
        "rho_prior_sigma_logit",
        "rho_surveillance_anchor_mean",
        "reduction_calibration_shift_logit",
        "reduction_calibration_shift_odds_multiplier",
        "reduction_error_correlation",
        "rho_year_mean",
        "rho_year_lo",
        "rho_year_hi",
        "eta_year_mean",
        "extrapolated",
    ]
    out = accounting[cols].copy()
    for column in accounting:
        if column.startswith("rho_external_reference_") or column == "rho_prior_source":
            out[column] = accounting[column]
    out["rho_year_definition"] = (
        "natural-DS-weighted marginal reduction across maternal-age cells"
    )
    return out


def age_reduction_by_year_table(
    idata: Any,
    cells: pd.DataFrame,
    priors_config: dict[str, Any],
    *,
    year_range: tuple[int, int] | None,
    interval_prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Summarise DSP003 age-specific rho and its weighted yearly marginal.

    ``rho_year`` is the model's calibrated marginal. ``rho_year_recomputed``
    independently recomputes the same quantity from ``rho_year_age`` using
    natural expected DS births, ``N * theta_age``, as the weights.
    """
    variable = _age_reduction_variable(idata)
    if variable is None:
        raise ValueError(
            "InferenceData has no age-specific reduction variable; expected "
            "'rho_year_age' or 'rho_age_year'."
        )
    if "rho_year" not in idata.posterior:
        raise ValueError("InferenceData is missing the marginal 'rho_year'.")

    rho_year_age = idata.posterior[variable]
    years = _year_labels(cells, year_range)
    n_year = len(years)
    n_age = int(rho_year_age.sizes["age"])
    if int(rho_year_age.sizes["year"]) != n_year:
        raise ValueError(
            "Age-specific reduction year dimension does not match the modelled cells."
        )

    theta = _theta_lb_age_for_report(
        idata,
        cells,
        priors_config,
        n_age=n_age,
    )
    natural = _natural_expected_by_year_age(
        cells,
        theta,
        n_year=n_year,
        n_age=n_age,
    )
    natural_total = natural.sum(axis=1)
    if np.any(natural_total <= 0.0):
        bad = [years[idx] for idx in np.flatnonzero(natural_total <= 0.0)]
        raise ValueError(f"Natural expected DS total is zero for years: {bad!r}.")
    weight_share = natural / natural_total[:, None]
    age_labels = _age_labels(cells, rho_year_age)

    rows: list[dict[str, float | int | str]] = []
    for y, year in enumerate(years):
        marginal_draws = np.asarray(
            idata.posterior["rho_year"].isel(year=y).values,
            dtype=float,
        ).reshape(-1)
        age_draws = np.stack(
            [
                np.asarray(
                    rho_year_age.isel(year=y, age=a).values,
                    dtype=float,
                ).reshape(-1)
                for a in range(n_age)
            ],
            axis=1,
        )
        recomputed_draws = age_draws @ weight_share[y]
        if recomputed_draws.shape != marginal_draws.shape:
            raise ValueError(
                "rho_year and the age-specific reduction variable have "
                "incompatible sample dimensions."
            )
        marginal_stats = _summary(
            marginal_draws,
            interval_prob=interval_prob,
        )
        recomputed_stats = _summary(
            recomputed_draws,
            interval_prob=interval_prob,
        )
        difference_draws = recomputed_draws - marginal_draws
        difference_stats = _summary(
            difference_draws,
            interval_prob=interval_prob,
        )
        anchor_stats = None
        anchor_difference_stats = None
        if "rho_year_anchor" in idata.posterior:
            anchor_draws = np.asarray(
                idata.posterior["rho_year_anchor"].isel(year=y).values,
                dtype=float,
            ).reshape(-1)
            if anchor_draws.shape != marginal_draws.shape:
                raise ValueError(
                    "rho_year_anchor and rho_year have incompatible sample dimensions."
                )
            anchor_stats = _summary(anchor_draws, interval_prob=interval_prob)
            anchor_difference_stats = _summary(
                anchor_draws - marginal_draws,
                interval_prob=interval_prob,
            )

        for age in range(n_age):
            age_stats = _summary(
                age_draws[:, age],
                interval_prob=interval_prob,
            )
            row: dict[str, float | int | str] = {
                "year": year,
                "age_idx": age,
                "age": age_labels[age],
                "natural_expected_ds": natural[y, age],
                "natural_ds_weight_share": weight_share[y, age],
                "rho_year_age_mean": age_stats["mean"],
                "rho_year_age_lo": age_stats["lo"],
                "rho_year_age_hi": age_stats["hi"],
                "rho_year_marginal_mean": marginal_stats["mean"],
                "rho_year_marginal_lo": marginal_stats["lo"],
                "rho_year_marginal_hi": marginal_stats["hi"],
                "rho_year_recomputed_mean": recomputed_stats["mean"],
                "rho_year_recomputed_lo": recomputed_stats["lo"],
                "rho_year_recomputed_hi": recomputed_stats["hi"],
                "rho_year_recomputed_minus_marginal_mean": difference_stats["mean"],
                "rho_year_recomputed_minus_marginal_lo": difference_stats["lo"],
                "rho_year_recomputed_minus_marginal_hi": difference_stats["hi"],
                "rho_year_marginal_max_abs_draw_difference": float(
                    np.max(np.abs(difference_draws))
                ),
                "rho_year_definition": (
                    "natural-DS-weighted marginal reduction across maternal-age cells"
                ),
                "interval_prob": interval_prob,
            }
            if "maternal_age" in cells:
                maternal_age = int(
                    cells.loc[cells["age_idx"] == age, "maternal_age"].iloc[0]
                )
                boundary = maternal_age <= 14 or maternal_age >= 48
                row.update(
                    {
                        "maternal_age": maternal_age,
                        "sparse_boundary_age": boundary,
                        "maternal_age_endpoint_capped": maternal_age in {12, 50},
                    }
                )
            if anchor_stats is not None and anchor_difference_stats is not None:
                row.update(
                    {
                        "rho_year_anchor_mean": anchor_stats["mean"],
                        "rho_year_anchor_lo": anchor_stats["lo"],
                        "rho_year_anchor_hi": anchor_stats["hi"],
                        "rho_year_anchor_minus_marginal_mean": (
                            anchor_difference_stats["mean"]
                        ),
                        "rho_year_anchor_minus_marginal_lo": (
                            anchor_difference_stats["lo"]
                        ),
                        "rho_year_anchor_minus_marginal_hi": (
                            anchor_difference_stats["hi"]
                        ),
                    }
                )
            if "rho_age_offset" in idata.posterior:
                offset = idata.posterior["rho_age_offset"]
                if "age" not in offset.dims:
                    raise ValueError(
                        "Posterior variable 'rho_age_offset' must have an 'age' "
                        "dimension."
                    )
                offset_stats = _summary(
                    offset.isel(age=age).values,
                    interval_prob=interval_prob,
                )
                row.update(
                    {
                        "rho_age_offset_mean": offset_stats["mean"],
                        "rho_age_offset_lo": offset_stats["lo"],
                        "rho_age_offset_hi": offset_stats["hi"],
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def recording_s_table(
    idata: Any,
    priors_config: dict[str, Any],
    *,
    interval_prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Prior/posterior summary for the global recording sensitivity parameter."""
    post = _summary(
        idata.posterior["recording_s"].values,
        interval_prob=interval_prob,
    )
    mu = float(priors_config.get("recording_s_logit", logit(0.5)))
    sigma = float(priors_config.get("recording_s_sigma", 1.0))
    z = normal_interval_z(interval_prob)
    stats = _draw_prior_stats(idata, "recording_s", None, interval_prob)
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    prior_mean = float(
        np.dot(weights, _inv_logit(mu + np.sqrt(2) * sigma * nodes)) / np.sqrt(np.pi)
    )
    return pd.DataFrame(
        [
            {
                "parameter": "recording_s",
                "prior_mean": stats["mean"] if stats else prior_mean,
                "prior_centre": stats["centre"] if stats else float(_inv_logit(mu)),
                "prior_lo": stats["lo"] if stats else float(_inv_logit(mu - z * sigma)),
                "prior_hi": stats["hi"] if stats else float(_inv_logit(mu + z * sigma)),
                "prior_sigma_logit": sigma,
                "posterior_mean": post["mean"],
                "posterior_lo": post["lo"],
                "posterior_hi": post["hi"],
                "interval_prob": interval_prob,
            }
        ]
    )


def recording_s_by_year_table(
    idata: Any,
    priors_config: dict[str, Any],
    *,
    years: list[int],
    recording_model: str = "constant",
    interval_prob: float = DEFAULT_INTERVAL_PROB,
    model_config: dict | None = None,
) -> pd.DataFrame:
    """Prior/posterior summary for recording sensitivity by year."""
    if "recording_s_year" not in idata.posterior:
        raise ValueError(
            "InferenceData is missing 'recording_s_year'. Re-fit the core model."
        )

    mu = float(priors_config.get("recording_s_logit", logit(0.5)))
    global_sigma = float(priors_config.get("recording_s_sigma", 1.0))
    year_sigma = (
        float(priors_config.get("recording_s_year_sigma", 0.0))
        if recording_model == "year"
        else 0.0
    )
    centered_offset_sigma = (
        year_sigma * math.sqrt((len(years) - 1.0) / len(years)) if years else 0.0
    )
    marginal_sigma = math.sqrt(global_sigma**2 + centered_offset_sigma**2)
    z = normal_interval_z(interval_prob)

    rows = []
    certificate = "revised" if "recording_s_unrevised" in idata.posterior else "all"
    model_config = _report_model(idata, model_config)
    extended = (
        model_config.get("recording_drift", "none") != "none"
        or model_config.get("recording_panel", "none") != "none"
    )
    anchored = model_config.get("reduction_model") == "anchor"
    valid_prior = (
        not anchored
        or getattr(idata, "attrs", {}).get("dsp_prior_sampling") == "rejection_weighted"
    )
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    analytic_mean = float(
        np.dot(weights, _inv_logit(mu + np.sqrt(2) * marginal_sigma * nodes))
        / np.sqrt(np.pi)
    )
    for idx, year in enumerate(years):
        post = _summary(
            idata.posterior["recording_s_year"].sel(year=idx).values,
            interval_prob=interval_prob,
        )
        prior = (
            _draw_prior_stats(idata, "recording_s_year", idx, interval_prob)
            if valid_prior
            else None
        )
        analytic = not extended and not anchored
        rows.append(
            {
                "year": year,
                "parameter": "recording_s_year",
                "recording_model": recording_model,
                "certificate": certificate,
                "prior_mean": prior["mean"]
                if prior
                else analytic_mean
                if analytic
                else np.nan,
                "prior_centre": prior["centre"]
                if prior
                else float(_inv_logit(mu))
                if analytic
                else np.nan,
                "prior_lo": prior["lo"]
                if prior
                else float(_inv_logit(mu - z * marginal_sigma))
                if analytic
                else np.nan,
                "prior_hi": prior["hi"]
                if prior
                else float(_inv_logit(mu + z * marginal_sigma))
                if analytic
                else np.nan,
                "prior_source": "fitted_model_prior_draws"
                if prior
                else "analytic"
                if analytic
                else "unavailable",
                "prior_sigma_logit": marginal_sigma if analytic else np.nan,
                "prior_global_sigma_logit": global_sigma,
                "prior_year_offset_sigma_logit": year_sigma,
                "posterior_mean": post["mean"],
                "posterior_lo": post["lo"],
                "posterior_hi": post["hi"],
                "interval_prob": interval_prob,
            }
        )
    return pd.DataFrame(rows)


def posterior_predictive_table(
    idata: Any,
    cells: pd.DataFrame,
    *,
    group_col: str,
    labels: Sequence[str | int],
    interval_prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Aggregate posterior predictive recorded DS counts by one cell column."""
    ppc = _require_posterior_predictive(idata)
    groups = cells[group_col].to_numpy()
    observed = cells.groupby(group_col, observed=True)["R_cell"].sum()
    rows = []
    for idx, label in enumerate(labels):
        mask = groups == idx
        if not np.any(mask):
            continue
        draws = ppc.isel(cell=np.flatnonzero(mask)).sum(dim="cell").values
        stats = _summary(draws, interval_prob=interval_prob)
        rows.append(
            {
                group_col: idx,
                "label": label,
                "observed": int(observed.get(idx, 0)),
                "predicted_mean": stats["mean"],
                "predicted_lo": stats["lo"],
                "predicted_hi": stats["hi"],
                "interval_prob": interval_prob,
                "observed_in_interval": bool(
                    stats["lo"] <= observed.get(idx, 0) <= stats["hi"]
                ),
            }
        )
    return pd.DataFrame(rows)


def posterior_predictive_age_year_table(
    idata: Any,
    cells: pd.DataFrame,
    *,
    years: list[int],
    age_labels: Sequence[str | int],
    interval_prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Summarise cell-level PPC residuals across the complete age-year grid."""
    ppc = _require_posterior_predictive(idata)
    year_idx = cells["year_idx"].to_numpy(dtype=int)
    age_idx = cells["age_idx"].to_numpy(dtype=int)
    rows = []
    for y, year in enumerate(years):
        for age, age_label in enumerate(age_labels):
            mask = (year_idx == y) & (age_idx == age)
            observed = int(cells.loc[mask, "R_cell"].sum())
            births = int(cells.loc[mask, "N_cell"].sum())
            if np.any(mask):
                draws = ppc.isel(cell=np.flatnonzero(mask)).sum(dim="cell").values
            else:
                draws = np.zeros(
                    tuple(ppc.sizes[dim] for dim in ppc.dims if dim != "cell"),
                    dtype=float,
                )
            stats = _summary(draws, interval_prob=interval_prob)
            predictive_sd = float(np.std(draws, ddof=1)) if draws.size > 1 else 0.0
            residual = observed - stats["mean"]
            rows.append(
                {
                    "year_idx": y,
                    "year": year,
                    "age_idx": age,
                    "age": age_label,
                    "births": births,
                    "observed": observed,
                    "predicted_mean": stats["mean"],
                    "predicted_lo": stats["lo"],
                    "predicted_hi": stats["hi"],
                    "posterior_predictive_sd": predictive_sd,
                    "residual_observed_minus_predicted": residual,
                    "standardized_residual": (
                        residual / predictive_sd if predictive_sd > 0.0 else np.nan
                    ),
                    "relative_residual": (
                        residual / stats["mean"] if stats["mean"] > 0.0 else np.nan
                    ),
                    "interval_prob": interval_prob,
                    "observed_in_interval": bool(
                        stats["lo"] <= observed <= stats["hi"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def _errorbar_plot(
    df: pd.DataFrame,
    *,
    x: str,
    observed: str,
    mean: str,
    lo: str,
    hi: str,
    ylabel: str,
    title: str,
):
    import matplotlib.pyplot as plt

    # The 39 single ages need more width than the seven bands for legible labels.
    wide = len(df) > 25
    fig, ax = plt.subplots(
        figsize=plot_styles.FIGSIZE_XXL if wide else plot_styles.FIGSIZE_XL
    )
    xpos = np.arange(len(df))
    y = df[mean].to_numpy(dtype=float)
    yerr = _interval_yerr(
        y,
        df[lo].to_numpy(dtype=float),
        df[hi].to_numpy(dtype=float),
    )
    ax.errorbar(xpos, y, yerr=yerr, fmt="o-", capsize=4, label="posterior predictive")
    ax.scatter(
        xpos,
        df[observed].to_numpy(dtype=float),
        marker="x",
        s=70,
        color=plot_styles.TEXT_COLOUR,
        label="observed",
        zorder=3,
    )
    ax.set_xticks(xpos)
    ax.set_xticklabels(df[x].astype(str), rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def diverging_scale(values: np.ndarray, *, at_least: float) -> dict[str, Any]:
    """Heatmap colour options centred on zero, reaching ``at_least`` each way."""
    finite = np.abs(values[np.isfinite(values)])
    limit = max(at_least, float(finite.max()) if finite.size else 0.0)
    return {"cmap": plot_styles.DIVERGING_CMAP, "vmin": -limit, "vmax": limit}


def draw_age_year_heatmap(
    ax, df: pd.DataFrame, column: str, *, label: str, **scale: Any
) -> tuple[list[Any], list[Any]]:
    """Draw ``column`` by maternal age and year with a colour bar.

    ``scale`` goes to ``imshow``. Each axis labels at most 12 of its values.
    Returns the ages and years in row and column order.
    """
    years = list(df["year"].drop_duplicates())
    ages = list(df.sort_values("age_idx")["age"].drop_duplicates())
    matrix = (
        df.pivot(index="age", columns="year", values=column)
        .reindex(index=ages, columns=years)
        .to_numpy(dtype=float)
    )
    image = ax.imshow(
        matrix, aspect="auto", origin="lower", interpolation="nearest", **scale
    )
    ax.figure.colorbar(image, ax=ax, pad=0.015).set_label(label)

    def ticks(labels: list[Any]) -> tuple[np.ndarray, list[str]]:
        positions = np.unique(
            np.linspace(0, len(labels) - 1, min(len(labels), 12), dtype=int)
        )
        return positions, [str(labels[idx]) for idx in positions]

    ax.set_xticks(*ticks(years), rotation=35, ha="right")
    ax.set_yticks(*ticks(ages))
    ax.set_xlabel("year")
    ax.set_ylabel("maternal age")
    return ages, years


def _age_year_ppc_residual_plot(df: pd.DataFrame):
    """Heatmap of age-year posterior-predictive standardized residuals."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XXL, layout="constrained")
    ages, years = draw_age_year_heatmap(
        ax,
        df,
        "standardized_residual",
        label="standardized residual (observed minus posterior-predictive mean)",
        **diverging_scale(
            df["standardized_residual"].to_numpy(dtype=float), at_least=3.0
        ),
    )
    failures = df.loc[~df["observed_in_interval"]]
    if len(failures):
        ax.scatter(
            [years.index(year) for year in failures["year"]],
            [ages.index(age) for age in failures["age"]],
            marker="x",
            color=plot_styles.TEXT_COLOUR,
            s=30,
            linewidth=1.0,
            label="observed outside posterior-predictive ETI",
        )
        ax.legend(loc="upper left", fontsize="small")
    ax.set_title("Posterior-predictive residuals by maternal age and year")
    return fig


def _accounting_plot(df: pd.DataFrame, *, interval_prob: float = DEFAULT_INTERVAL_PROB):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL)
    x = np.arange(len(df))
    ax.plot(
        x, df["natural_expected_ds"], marker="o", label="age-expected before reduction"
    )
    true_mean = df["true_count_year_mean"].to_numpy(dtype=float)
    true_lo = df["true_count_year_lo"].to_numpy(dtype=float)
    true_hi = df["true_count_year_hi"].to_numpy(dtype=float)
    ax.fill_between(
        x,
        true_lo,
        true_hi,
        alpha=0.18,
        label=f"true DS {interval_label(interval_prob)} ETI",
    )
    ax.plot(x, true_mean, marker="o", label="true DS posterior mean")
    ax.bar(x, df["recorded_ds"], width=0.45, alpha=0.45, label="recorded DS")
    ax.set_xticks(x)
    ax.set_xticklabels(df["year"].astype(str), rotation=35, ha="right")
    ax.set_ylabel("DS births")
    ax.set_title("Core accounting by year")
    ax.legend()
    fig.tight_layout()
    return fig


def _reduction_plot(df: pd.DataFrame, *, interval_prob: float = DEFAULT_INTERVAL_PROB):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL)
    x = np.arange(len(df))
    prior_centre_column = (
        "rho_prior_centre" if "rho_prior_centre" in df else "rho_prior_mean"
    )
    ax.fill_between(
        x,
        df["rho_prior_lo"],
        df["rho_prior_hi"],
        alpha=0.16,
        label=f"prior {interval_label(interval_prob)} ETI",
    )
    ax.plot(x, df[prior_centre_column], "--", label="prior centre (median)")
    post = df["rho_year_mean"].to_numpy(dtype=float)
    yerr = _interval_yerr(
        post,
        df["rho_year_lo"].to_numpy(dtype=float),
        df["rho_year_hi"].to_numpy(dtype=float),
    )
    ax.errorbar(x, post, yerr=yerr, fmt="o-", capsize=4, label="posterior")
    ax.set_xticks(x)
    ax.set_xticklabels(df["year"].astype(str), rotation=35, ha="right")
    ax.set_ylim(
        min(0, float(df[["rho_prior_lo", "rho_year_lo"]].min().min()) - 0.05),
        max(0.65, float(df[["rho_prior_hi", "rho_year_hi"]].max().max()) + 0.05),
    )
    ax.set_ylabel("combined reduction before livebirth")
    ax.set_title("Reduction prior vs posterior")
    ax.legend()
    fig.tight_layout()
    return fig


def _age_reduction_plot(
    df: pd.DataFrame, *, interval_prob: float = DEFAULT_INTERVAL_PROB
):
    """Plot age-specific reduction means and the calibrated marginal."""
    import matplotlib.pyplot as plt

    fig, (ax_heatmap, ax_marginal) = plt.subplots(
        2,
        1,
        figsize=plot_styles.FIGSIZE_XXL,
        height_ratios=(3.2, 1.4),
        sharex=True,
        layout="constrained",
    )
    highest = float(df["rho_year_age_mean"].max())
    _, years = draw_age_year_heatmap(
        ax_heatmap,
        df,
        "rho_year_age_mean",
        label="posterior mean combined reduction",
        cmap=plot_styles.SEQUENTIAL_CMAP,
        vmin=0.0,
        vmax=min(1.0, max(0.65, highest + 0.05)),
    )
    ax_heatmap.set_xlabel("")
    ax_heatmap.set_title("Age-specific combined reduction")

    marginal = df.drop_duplicates("year").set_index("year").loc[years]
    x = np.arange(len(years))
    marginal_mean = marginal["rho_year_marginal_mean"].to_numpy(dtype=float)
    ax_marginal.fill_between(
        x,
        marginal["rho_year_marginal_lo"].to_numpy(dtype=float),
        marginal["rho_year_marginal_hi"].to_numpy(dtype=float),
        color=plot_styles.TEXT_COLOUR,
        alpha=0.12,
        label=f"weighted marginal {interval_label(interval_prob)} ETI",
    )
    ax_marginal.plot(
        x,
        marginal_mean,
        color=plot_styles.TEXT_COLOUR,
        linewidth=2.3,
        marker="o",
        label="natural-DS-weighted marginal",
    )
    ax_marginal.set_xticks(x)
    ax_marginal.set_xticklabels(
        [str(year) for year in years],
        rotation=35,
        ha="right",
    )
    upper = float(marginal["rho_year_marginal_hi"].max())
    ax_marginal.set_ylim(0, min(1.0, max(0.65, upper + 0.05)))
    ax_marginal.set_ylabel("marginal reduction")
    ax_marginal.set_xlabel("year")
    ax_marginal.legend(fontsize="small")
    return fig


def _recording_s_plot(idata: Any, table: pd.DataFrame, priors_config: dict[str, Any]):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(47)
    mu = float(priors_config.get("recording_s_logit", logit(0.5)))
    sigma = float(priors_config.get("recording_s_sigma", 1.0))
    prior = getattr(idata, "prior", None)
    prior_draws = (
        prior["recording_s"].values.reshape(-1)
        if prior is not None and "recording_s" in prior
        else _inv_logit(rng.normal(mu, sigma, size=10_000))
    )
    posterior_draws = idata.posterior["recording_s"].values.reshape(-1)
    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL)
    bins = np.linspace(0, 1, 50)
    # Matplotlib's stub omits arrays from the accepted ``bins`` types.
    ax.hist(prior_draws, bins=bins, density=True, alpha=0.25, label="prior")  # ty: ignore[invalid-argument-type]
    ax.hist(posterior_draws, bins=bins, density=True, alpha=0.55, label="posterior")  # ty: ignore[invalid-argument-type]
    ax.axvline(
        table["posterior_mean"].iloc[0],
        color=plot_styles.TEXT_COLOUR,
        linestyle="-",
        label="posterior mean",
    )
    ax.set_xlabel("certificate recording sensitivity")
    ax.set_ylabel("density")
    ax.set_title("Reference recording sensitivity")
    ax.legend()
    fig.tight_layout()
    return fig


def _recording_s_by_year_plot(
    table: pd.DataFrame, *, interval_prob: float = DEFAULT_INTERVAL_PROB
):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL)
    x = np.arange(len(table))
    ax.fill_between(
        x,
        table["prior_lo"],
        table["prior_hi"],
        alpha=0.16,
        label=f"prior {interval_label(interval_prob)} ETI",
    )
    ax.plot(x, table["prior_mean"], "--", label="prior mean")
    post = table["posterior_mean"].to_numpy(dtype=float)
    yerr = _interval_yerr(
        post,
        table["posterior_lo"].to_numpy(dtype=float),
        table["posterior_hi"].to_numpy(dtype=float),
    )
    ax.errorbar(x, post, yerr=yerr, fmt="o-", capsize=4, label="posterior")
    ax.set_xticks(x)
    ax.set_xticklabels(table["year"].astype(str), rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("certificate recording sensitivity")
    ax.set_title(
        "Recording sensitivity by year, revised certificate only"
        if (table["certificate"] == "revised").all()
        else "Recording sensitivity by year"
    )
    ax.legend()
    fig.tight_layout()
    return fig


def render_core_all(
    idata: Any,
    cells: pd.DataFrame,
    out_dir: Path,
    *,
    priors_config: dict[str, Any],
    year_range: tuple[int, int] | None = None,
    recording_model: str = "constant",
    interval_prob: float = DEFAULT_INTERVAL_PROB,
    model_config: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Write all prespecified core-model report figures and tables."""
    out_dir = Path(out_dir)
    model_config = _report_model(idata, model_config)
    write_json(
        {
            "model": model_config,
            "count_estimand": "expected_burden_not_realised_count",
            "prior_sampling": getattr(idata, "attrs", {}).get(
                "dsp_prior_sampling", "unverified_legacy"
            ),
        },
        out_dir / "report_metadata.json",
    )

    accounting = accounting_by_year_table(
        idata,
        cells,
        priors_config,
        year_range=year_range,
        interval_prob=interval_prob,
        model_config=model_config,
    )
    headlines = headline_table(
        idata,
        cells,
        accounting,
        priors_config,
        interval_prob=interval_prob,
    )
    reduction = reduction_prior_posterior_table(accounting)
    recording = recording_s_table(idata, priors_config, interval_prob=interval_prob)
    recording_by_year = recording_s_by_year_table(
        idata,
        priors_config,
        years=list(accounting["year"]),
        recording_model=recording_model,
        interval_prob=interval_prob,
        model_config=model_config,
    )
    ppc_year = posterior_predictive_table(
        idata,
        cells,
        group_col="year_idx",
        labels=list(accounting["year"]),
        interval_prob=interval_prob,
    )
    age_reduction_variable = _age_reduction_variable(idata)
    age_labels: Sequence[str | int] = AGE_LEVELS
    exact_age_model = "maternal_age" in cells
    if exact_age_model:
        age_labels = _age_labels(cells)
    elif age_reduction_variable is not None:
        age_labels = _age_labels(
            cells,
            idata.posterior[age_reduction_variable],
        )
    ppc_age = posterior_predictive_table(
        idata,
        cells,
        group_col="age_idx",
        labels=age_labels,
        interval_prob=interval_prob,
    )
    ppc_age_band = None
    if exact_age_model:
        age_band_cells = cells.copy()
        age_band_cells["age_band_idx"] = maternal_age_band_index(
            age_band_cells["maternal_age"].to_numpy(dtype=int)
        )
        ppc_age_band = posterior_predictive_table(
            idata,
            age_band_cells,
            group_col="age_band_idx",
            labels=AGE_LEVELS,
            interval_prob=interval_prob,
        )
    age_reduction = None
    ppc_age_year = None
    if age_reduction_variable is not None:
        age_reduction = age_reduction_by_year_table(
            idata,
            cells,
            priors_config,
            year_range=year_range,
            interval_prob=interval_prob,
        )
    if exact_age_model:
        ppc_age_year = posterior_predictive_age_year_table(
            idata,
            cells,
            years=list(accounting["year"]),
            age_labels=age_labels,
            interval_prob=interval_prob,
        )

    tables = {
        "core_headlines": headlines,
        "core_accounting_by_year": accounting,
        "core_reduction_prior_posterior": reduction,
        "core_recording_s": recording,
        "core_recording_s_by_year": recording_by_year,
        "core_ppc_by_year": ppc_year,
        "core_ppc_by_age": ppc_age,
    }
    if age_reduction is not None:
        tables["core_reduction_by_age_year"] = age_reduction
    if ppc_age_year is not None:
        tables["core_ppc_by_age_year"] = ppc_age_year
    if ppc_age_band is not None:
        tables["core_ppc_by_age_band"] = ppc_age_band
    for stem, df in tables.items():
        write_csv(df, out_dir / "tables" / f"{stem}.csv")

    _save_figure(
        _accounting_plot(accounting, interval_prob=interval_prob),
        out_dir,
        "core_accounting_by_year",
    )
    _save_figure(
        _reduction_plot(reduction, interval_prob=interval_prob),
        out_dir,
        "core_reduction_prior_posterior",
    )
    if age_reduction is not None:
        _save_figure(
            _age_reduction_plot(age_reduction, interval_prob=interval_prob),
            out_dir,
            "core_reduction_by_age_year",
        )
    if ppc_age_year is not None:
        _save_figure(
            _age_year_ppc_residual_plot(ppc_age_year),
            out_dir,
            "core_ppc_by_age_year",
        )
    if ppc_age_band is not None:
        _save_figure(
            _errorbar_plot(
                ppc_age_band,
                x="label",
                observed="observed",
                mean="predicted_mean",
                lo="predicted_lo",
                hi="predicted_hi",
                ylabel="recorded DS births",
                title="Posterior predictive check by maternal-age band",
            ),
            out_dir,
            "core_ppc_by_age_band",
        )
    _save_figure(
        _recording_s_plot(idata, recording, priors_config), out_dir, "core_recording_s"
    )
    _save_figure(
        _recording_s_by_year_plot(recording_by_year, interval_prob=interval_prob),
        out_dir,
        "core_recording_s_by_year",
    )
    _save_figure(
        _errorbar_plot(
            ppc_year,
            x="label",
            observed="observed",
            mean="predicted_mean",
            lo="predicted_lo",
            hi="predicted_hi",
            ylabel="recorded DS births",
            title="Posterior predictive check by year",
        ),
        out_dir,
        "core_ppc_by_year",
    )
    _save_figure(
        _errorbar_plot(
            ppc_age,
            x="label",
            observed="observed",
            mean="predicted_mean",
            lo="predicted_lo",
            hi="predicted_hi",
            ylabel="recorded DS births",
            title="Posterior predictive check by maternal age",
        ),
        out_dir,
        "core_ppc_by_age",
    )
    return tables


__all__ = [
    "accounting_by_year_table",
    "age_reduction_by_year_table",
    "cell_recording_sensitivity",
    "describe_health",
    "diverging_scale",
    "draw_age_year_heatmap",
    "fit_health",
    "headline_table",
    "json_records",
    "posterior_predictive_table",
    "posterior_predictive_age_year_table",
    "recording_s_by_year_table",
    "recording_s_table",
    "reduction_prior_posterior_table",
    "render_core_all",
    "stack_draws",
]
