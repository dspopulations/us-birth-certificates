"""Compare two fitted core reduction-recording model outputs."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import arviz as az
import dse_research_utils.environment.setup as setup
import dse_research_utils.plot.styles as plot_styles
import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.chance import get_ds_lb_nt_probability_array
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_ETI_PROB,
    equal_tail_interval,
    posterior_mean_eti,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_utils import save_figure_strict
from dspopulations_us_birth_certificates.report_readers import (
    read_csv_artefact,
    read_json_artefact,
)
from dspopulations_us_birth_certificates.selection.core_reduction import (
    CORE_REDUCTION_MODEL_ID,
)
from dspopulations_us_birth_certificates.selection.core_reporting import (
    cell_recording_sensitivity,
    describe_health,
    diverging_scale,
    draw_age_year_heatmap,
    fit_health,
    stack_draws,
)
from dspopulations_us_birth_certificates.selection.data import maternal_age_band_index
from dspopulations_us_birth_certificates.selection.priors import (
    AGE_LEVELS,
    FALSE_POSITIVE_RATE,
)

HEADLINE_METRICS = (
    "expected_ds_livebirths",
    "aggregate_reduction",
    "recording_s",
)
COMMON_GRID_RANDOM_SEED = 47_113
GRID_KEY_COLUMNS = ("year_idx", "age_idx", "maternal_age", "N_cell", "R_cell")


@dataclass(frozen=True)
class _CommonGridPrediction:
    """Posterior-predictive reconstruction for one model on an exact-age grid."""

    table: pd.DataFrame
    draws: np.ndarray
    revision_pooled: bool


def _run_label(run_dir: Path) -> str:
    return str(_run_config(run_dir).get("model_id", run_dir.name))


def _headlines(run_dir: Path) -> pd.DataFrame:
    table = read_csv_artefact(run_dir / "tables" / "core_headlines.csv")
    table = table.set_index("metric")
    # Fits before the September 2026 fixes name the expected count by its old
    # name. Without this, comparisons with them would drop the total silently.
    if "expected_ds_livebirths" not in table.index:
        table = table.rename(index={"true_ds_livebirths": "expected_ds_livebirths"})
    return table


def _recording_by_year(run_dir: Path) -> pd.DataFrame:
    return read_csv_artefact(run_dir / "tables" / "core_recording_s_by_year.csv")


def _reduction_by_year(run_dir: Path) -> pd.DataFrame:
    return read_csv_artefact(run_dir / "tables" / "core_reduction_prior_posterior.csv")


def _age_reduction_by_year(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "tables" / "core_reduction_by_age_year.csv"
    return read_csv_artefact(path, missing=None)


def _run_config(run_dir: Path) -> dict[str, Any]:
    return read_json_artefact(run_dir / "config.json")


def _run_cells(run_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(run_dir / "cells.parquet")


def _age_model(config: dict[str, Any]) -> str:
    return str(config.get("age_model", "band"))


def _false_positive_rate(config: dict[str, Any]) -> float:
    priors = config.get("priors", {})
    return float(priors.get("false_positive_rate", FALSE_POSITIVE_RATE))


def _recording_model(config: dict[str, Any]) -> str:
    return str(config.get("recording_model", "constant"))


def _pool_cells_over_revision(cells: pd.DataFrame) -> pd.DataFrame:
    """Sum revised and unrevised cells back into one cell per age-year.

    ``prepare_core_age_year_cells(..., split_revision=True)`` emits one cell per
    certificate version, so a revision fit's grid carries two rows per
    (year_idx, age_idx). Reporting keys on the pooled cell that the two versions
    jointly describe, matching ``posterior_predictive_age_year_table`` in the
    single-run reports. Cells without a ``revised`` column pass through.
    """
    if "revised" not in cells:
        return cells.reset_index(drop=True)
    keys = [
        column
        for column in ("year_idx", "age_idx", "maternal_age", "maternal_age_label")
        if column in cells
    ]
    return (
        cells.groupby(keys, as_index=False, observed=True)[["N_cell", "R_cell"]]
        .sum()
        .sort_values(["year_idx", "age_idx"], ignore_index=True)
    )


def _revision_pooling_matrix(
    cells: pd.DataFrame,
    pooled: pd.DataFrame,
) -> np.ndarray:
    """Return the 0/1 matrix that sums split cells into their pooled cell."""
    keys = ["year_idx", "age_idx"]
    target = pd.MultiIndex.from_arrays(
        [pooled[key].to_numpy(dtype="int64") for key in keys]
    ).get_indexer(
        pd.MultiIndex.from_arrays([cells[key].to_numpy(dtype="int64") for key in keys])
    )
    if np.any(target < 0):
        raise ValueError("Revision-split cells do not map onto the pooled grid.")
    matrix = np.zeros((len(cells), len(pooled)), dtype="int64")
    matrix[np.arange(len(cells)), target] = 1
    return matrix


def _sorted_exact_cells(run_dir: Path) -> pd.DataFrame:
    cells = _run_cells(run_dir)
    sort_columns = ["year_idx", "age_idx"]
    if "revised" in cells:
        sort_columns.append("revised")
    return cells.sort_values(sort_columns, ignore_index=True)


def _grid_signature(cells: pd.DataFrame, *, split: bool) -> pd.DataFrame:
    """Return a dtype-normalised grid identity for cross-run comparison."""
    frame = cells if split else _pool_cells_over_revision(cells)
    columns = [*GRID_KEY_COLUMNS, *(["revised"] if split else [])]
    return pd.DataFrame(
        {column: frame[column].to_numpy(dtype="int64") for column in columns}
    )


def _exact_grid_for_comparison(
    baseline_dir: Path,
    extension_dir: Path,
) -> pd.DataFrame | None:
    """Resolve and validate the shared exact-age evaluation grid."""
    baseline_config = _run_config(baseline_dir)
    extension_config = _run_config(extension_dir)
    exact_dirs = [
        run_dir
        for run_dir, config in (
            (baseline_dir, baseline_config),
            (extension_dir, extension_config),
        )
        if _age_model(config) == "single_year"
    ]
    if not exact_dirs:
        return None

    recorded_definitions = {
        str(config.get("recorded_definition", "confirmed_or_pending"))
        for config in (baseline_config, extension_config)
    }
    if len(recorded_definitions) != 1:
        raise ValueError(
            "Common-grid PPC requires the same recorded_definition in both runs."
        )
    if baseline_config.get("year_range") != extension_config.get("year_range"):
        raise ValueError("Common-grid PPC requires identical year ranges.")
    if not np.isclose(
        _false_positive_rate(baseline_config),
        _false_positive_rate(extension_config),
    ):
        raise ValueError("Common-grid PPC requires the same false-positive rate.")

    candidates = [_sorted_exact_cells(run_dir) for run_dir in exact_dirs]
    for candidate in candidates:
        missing = set(GRID_KEY_COLUMNS).difference(candidate.columns)
        if missing:
            raise ValueError(
                f"Exact-age cells are missing columns: {sorted(missing)!r}."
            )
    # Prefer a revision-split grid when one run supplies it: it is the finest
    # shared cell definition, and a fit made on pooled cells reconstructs on it
    # exactly, because both halves of a cell then share one sensitivity and
    # their predictive counts sum back to the pooled cell's.
    exact = next(
        (cells for cells in candidates if "revised" in cells),
        candidates[0],
    )

    for candidate in candidates:
        if candidate is exact:
            continue
        # Grid identity is the pooled age-year cell, so a revision-split run and
        # a pooled one over the same births count as the same grid.
        both_split = "revised" in exact and "revised" in candidate
        if not _grid_signature(exact, split=both_split).equals(
            _grid_signature(candidate, split=both_split)
        ):
            raise ValueError("Exact-age runs do not share the same evaluation grid.")

    for run_dir in (baseline_dir, extension_dir):
        run_cells = _run_cells(run_dir)
        if int(run_cells["N_cell"].sum()) != int(exact["N_cell"].sum()):
            raise ValueError("Compared runs do not use the same birth cohort.")
        if int(run_cells["R_cell"].sum()) != int(exact["R_cell"].sum()):
            raise ValueError("Compared runs do not use the same recorded-case cohort.")
    return exact


def _theta_on_exact_grid(
    idata: Any,
    config: dict[str, Any],
    exact_cells: pd.DataFrame,
) -> tuple[np.ndarray, str]:
    maternal_age = exact_cells["maternal_age"].to_numpy(dtype=int)
    if _age_model(config) == "band":
        theta_band = np.asarray(config["priors"]["theta_lb_age"], dtype=float)
        if len(theta_band) != len(AGE_LEVELS):
            raise ValueError("Band model theta_lb_age must have seven values.")
        return theta_band[maternal_age_band_index(maternal_age)], "seven_band"

    age_table = (
        exact_cells[["age_idx", "maternal_age"]]
        .drop_duplicates()
        .sort_values("age_idx")
    )
    age_values = age_table["maternal_age"].to_numpy(dtype=int)
    if hasattr(idata, "constant_data") and "theta_lb_age" in idata.constant_data:
        theta_age = np.asarray(idata.constant_data["theta_lb_age"].values, dtype=float)
    else:
        theta_age = np.asarray(get_ds_lb_nt_probability_array(age_values), dtype=float)
    if len(theta_age) != len(age_values):
        raise ValueError("Exact-age theta does not match the exact-age grid.")
    return theta_age[exact_cells["age_idx"].to_numpy(dtype=int)], "single_year"


def _recorded_probability_on_exact_grid(
    idata: Any,
    config: dict[str, Any],
    exact_cells: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, str]]:
    """Return draws of each cell's recorded probability, and how it was built.

    This repeats the model's likelihood, ``p * s + (1 - p) * f``, on a grid that
    can be finer than the cells of the fit.
    """
    posterior = idata.posterior
    theta_cell, theta_resolution = _theta_on_exact_grid(idata, config, exact_cells)
    year_idx = exact_cells["year_idx"].to_numpy(dtype=int)
    age_idx = exact_cells["age_idx"].to_numpy(dtype=int)
    rho_variable = next(
        (name for name in ("rho_year_age", "rho_age_year") if name in posterior),
        None,
    )
    if rho_variable is None:
        rho = stack_draws(posterior["rho_year"], "year")[:, year_idx]
    else:
        rho = stack_draws(posterior[rho_variable], "year", "age")[:, year_idx, age_idx]
    recording_model = _recording_model(config)
    s_cell = cell_recording_sensitivity(
        posterior, exact_cells, recording_model=recording_model
    )
    p_ds_lb = theta_cell[None, :] * (1.0 - rho)
    p_recorded = p_ds_lb * s_cell + (1.0 - p_ds_lb) * _false_positive_rate(config)
    return p_recorded, {
        "theta_resolution": theta_resolution,
        "recording_resolution": (
            "revision_split" if recording_model == "revision" else recording_model
        ),
    }


def _common_grid_prediction(
    run_dir: Path,
    exact_cells: pd.DataFrame,
    *,
    random_seed: int = COMMON_GRID_RANDOM_SEED,
    interval_prob: float = DEFAULT_ETI_PROB,
) -> _CommonGridPrediction:
    """Reconstruct one fitted model's PPC on a supplied exact-age grid.

    Draws are taken per supplied cell, then pooled over the revision dimension,
    so the returned table and draws carry one entry per (year_idx, age_idx).
    """
    config = _run_config(run_dir)
    idata = az.from_netcdf(run_dir / "idata.nc")
    p_recorded, resolution = _recorded_probability_on_exact_grid(
        idata, config, exact_cells
    )
    n_cell = exact_cells["N_cell"].to_numpy(dtype=int)
    rng = np.random.default_rng(random_seed)
    predictive = rng.binomial(n_cell[None, :], np.clip(p_recorded, 0.0, 1.0))

    # Summarise on the pooled cell: the standardised residual belongs to the
    # age-year cell that the two certificate versions jointly describe, and
    # summing the draws first keeps the pooled interval and sd exact.
    pooled_cells = _pool_cells_over_revision(exact_cells)
    revision_pooled = len(pooled_cells) != len(exact_cells)
    if revision_pooled:
        predictive = predictive @ _revision_pooling_matrix(exact_cells, pooled_cells)

    mean = predictive.mean(axis=0)
    lo, hi = equal_tail_interval(predictive, prob=interval_prob, axis=0)
    sd = predictive.std(axis=0, ddof=1) if len(predictive) > 1 else np.zeros(len(mean))
    observed = pooled_cells["R_cell"].to_numpy(dtype=int)
    residual = observed - mean
    year_start = int(config["year_range"][0])
    labels = (
        pooled_cells["maternal_age_label"].astype(str)
        if "maternal_age_label" in pooled_cells
        else pooled_cells["maternal_age"].astype(str)
    )
    table = pooled_cells[
        ["year_idx", "age_idx", "maternal_age", "N_cell", "R_cell"]
    ].copy()
    table.insert(1, "year", year_start + table["year_idx"])
    table.insert(4, "age", labels.to_numpy())
    table = table.rename(columns={"N_cell": "births", "R_cell": "observed"})
    table["predicted_mean"] = mean
    table["predicted_lo"] = lo
    table["predicted_hi"] = hi
    table["posterior_predictive_sd"] = sd
    table["residual_observed_minus_predicted"] = residual
    table["standardized_residual"] = np.divide(
        residual,
        sd,
        out=np.full_like(residual, np.nan, dtype=float),
        where=sd > 0.0,
    )
    table["observed_in_interval"] = (lo <= observed) & (observed <= hi)
    table["model_id"] = str(config.get("model_id", run_dir.name))
    table["theta_resolution"] = resolution["theta_resolution"]
    table["recording_resolution"] = resolution["recording_resolution"]
    table["interval_prob"] = interval_prob
    return _CommonGridPrediction(
        table=table,
        draws=predictive,
        revision_pooled=revision_pooled,
    )


def headline_comparison_table(
    baseline_dir: Path,
    extension_dir: Path,
    *,
    metrics: tuple[str, ...] = HEADLINE_METRICS,
) -> pd.DataFrame:
    """Return a direct headline comparison for two fitted runs."""
    baseline_id = _run_label(baseline_dir)
    extension_id = _run_label(extension_dir)
    baseline = _headlines(baseline_dir)
    extension = _headlines(extension_dir)
    rows = []
    for metric in metrics:
        if metric not in baseline.index or metric not in extension.index:
            continue
        base_row = baseline.loc[metric]
        ext_row = extension.loc[metric]
        rows.append(
            {
                "metric": metric,
                "baseline_model_id": baseline_id,
                "extension_model_id": extension_id,
                "baseline_mean": base_row["mean"],
                "baseline_lo": base_row["lo"],
                "baseline_hi": base_row["hi"],
                "extension_mean": ext_row["mean"],
                "extension_lo": ext_row["lo"],
                "extension_hi": ext_row["hi"],
                "extension_minus_baseline_mean": (ext_row["mean"] - base_row["mean"]),
                "baseline_notes": base_row.get("notes", ""),
                "extension_notes": ext_row.get("notes", ""),
            }
        )
    return pd.DataFrame(rows)


def recording_s_year_comparison_table(
    baseline_dir: Path,
    extension_dir: Path,
) -> pd.DataFrame:
    """Return a by-year comparison of recording sensitivity summaries."""
    baseline_id = _run_label(baseline_dir)
    extension_id = _run_label(extension_dir)
    baseline = _recording_by_year(baseline_dir)
    extension = _recording_by_year(extension_dir)

    keep = ["year", "posterior_mean", "posterior_lo", "posterior_hi"]
    merged = baseline[keep].merge(
        extension[keep],
        on="year",
        how="inner",
        suffixes=("_baseline", "_extension"),
    )
    merged.insert(1, "baseline_model_id", baseline_id)
    merged.insert(2, "extension_model_id", extension_id)
    merged["extension_minus_baseline_mean"] = (
        merged["posterior_mean_extension"] - merged["posterior_mean_baseline"]
    )
    return merged


def age_reduction_comparison_table(
    baseline_dir: Path,
    extension_dir: Path,
) -> pd.DataFrame:
    """Compare an age-specific extension with its baseline reduction.

    If the baseline has no age-specific table, its common ``rho_year`` is
    repeated across age cells. This is the direct DSP001-to-DSP003 comparison.
    """
    baseline_id = _run_label(baseline_dir)
    extension_id = _run_label(extension_dir)
    extension = _age_reduction_by_year(extension_dir)
    if extension is None:
        raise ValueError(
            f"{extension_dir} has no core_reduction_by_age_year.csv artifact."
        )

    required_extension = {
        "year",
        "age_idx",
        "age",
        "rho_year_age_mean",
        "rho_year_age_lo",
        "rho_year_age_hi",
        "rho_year_marginal_mean",
        "rho_year_marginal_lo",
        "rho_year_marginal_hi",
    }
    missing_extension = required_extension.difference(extension.columns)
    if missing_extension:
        raise ValueError(
            "Age-specific extension table is missing columns: "
            f"{sorted(missing_extension)!r}."
        )

    baseline_age = _age_reduction_by_year(baseline_dir)
    if baseline_age is None:
        baseline_year = _reduction_by_year(baseline_dir)
        required_baseline = {"year", "rho_year_mean", "rho_year_lo", "rho_year_hi"}
        missing_baseline = required_baseline.difference(baseline_year.columns)
        if missing_baseline:
            raise ValueError(
                "Baseline reduction table is missing columns: "
                f"{sorted(missing_baseline)!r}."
            )
        baseline = extension[["year", "age_idx", "age"]].merge(
            baseline_year[["year", "rho_year_mean", "rho_year_lo", "rho_year_hi"]],
            on="year",
            how="left",
            validate="many_to_one",
        )
        baseline = baseline.rename(
            columns={
                "rho_year_mean": "baseline_mean",
                "rho_year_lo": "baseline_lo",
                "rho_year_hi": "baseline_hi",
            }
        )
        baseline["baseline_quantity"] = "common reduction across age cells"
    else:
        required_baseline_age = {
            "year",
            "age_idx",
            "age",
            "rho_year_age_mean",
            "rho_year_age_lo",
            "rho_year_age_hi",
        }
        missing_baseline_age = required_baseline_age.difference(baseline_age.columns)
        if missing_baseline_age:
            raise ValueError(
                "Age-specific baseline table is missing columns: "
                f"{sorted(missing_baseline_age)!r}."
            )
        baseline = baseline_age[
            [
                "year",
                "age_idx",
                "age",
                "rho_year_age_mean",
                "rho_year_age_lo",
                "rho_year_age_hi",
            ]
        ].rename(
            columns={
                "rho_year_age_mean": "baseline_mean",
                "rho_year_age_lo": "baseline_lo",
                "rho_year_age_hi": "baseline_hi",
            }
        )
        baseline["baseline_quantity"] = "age-specific reduction"

    extension_columns = [
        "year",
        "age_idx",
        "age",
        "rho_year_age_mean",
        "rho_year_age_lo",
        "rho_year_age_hi",
        "rho_year_marginal_mean",
        "rho_year_marginal_lo",
        "rho_year_marginal_hi",
    ]
    for optional in (
        "maternal_age",
        "sparse_boundary_age",
        "maternal_age_endpoint_capped",
        "natural_expected_ds",
        "natural_ds_weight_share",
        "rho_year_marginal_max_abs_draw_difference",
    ):
        if optional in extension.columns:
            extension_columns.append(optional)
    merged = baseline.merge(
        extension[extension_columns],
        on=["year", "age_idx", "age"],
        how="inner",
        validate="one_to_one",
    ).rename(
        columns={
            "rho_year_age_mean": "extension_mean",
            "rho_year_age_lo": "extension_lo",
            "rho_year_age_hi": "extension_hi",
            "rho_year_marginal_mean": "extension_marginal_mean",
            "rho_year_marginal_lo": "extension_marginal_lo",
            "rho_year_marginal_hi": "extension_marginal_hi",
        }
    )
    merged.insert(3, "baseline_model_id", baseline_id)
    merged.insert(4, "extension_model_id", extension_id)
    merged["extension_quantity"] = "age-specific reduction"
    merged["extension_minus_baseline_mean"] = (
        merged["extension_mean"] - merged["baseline_mean"]
    )
    return merged.sort_values(["year", "age_idx"], ignore_index=True)


def common_grid_ppc_comparison_table(
    baseline: _CommonGridPrediction,
    extension: _CommonGridPrediction,
) -> pd.DataFrame:
    """Compare two reconstructions on the same exact age-by-year grid."""
    keys = [
        "year_idx",
        "year",
        "age_idx",
        "maternal_age",
        "age",
        "births",
        "observed",
    ]
    metrics = [
        "predicted_mean",
        "predicted_lo",
        "predicted_hi",
        "posterior_predictive_sd",
        "residual_observed_minus_predicted",
        "standardized_residual",
        "observed_in_interval",
        "model_id",
        "theta_resolution",
        "recording_resolution",
    ]
    merged = baseline.table[keys + metrics].merge(
        extension.table[keys + metrics],
        on=keys,
        how="inner",
        suffixes=("_baseline", "_extension"),
        validate="one_to_one",
    )
    if len(merged) != len(baseline.table) or len(merged) != len(extension.table):
        raise ValueError("Common-grid prediction tables do not cover the same cells.")
    merged["extension_minus_baseline_predicted_mean"] = (
        merged["predicted_mean_extension"] - merged["predicted_mean_baseline"]
    )
    merged["extension_minus_baseline_absolute_residual"] = (
        merged["residual_observed_minus_predicted_extension"].abs()
        - merged["residual_observed_minus_predicted_baseline"].abs()
    )
    merged["extension_minus_baseline_absolute_standardized_residual"] = (
        merged["standardized_residual_extension"].abs()
        - merged["standardized_residual_baseline"].abs()
    )
    merged["comparison_grid"] = "shared exact maternal-age by year cells"
    merged["revision_pooling"] = (
        "revised and unrevised cells summed"
        if baseline.revision_pooled
        else "not applicable; cells are not revision-split"
    )
    merged["evidence_scope"] = (
        "reconstructed in-sample posterior-predictive check; not held-out evidence"
    )
    return merged


def common_grid_ppc_summary_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Return compact, scale-aware summaries of common-grid PPC calibration."""
    rows = []
    for role in ("baseline", "extension"):
        residual = comparison[f"residual_observed_minus_predicted_{role}"].to_numpy(
            dtype=float
        )
        standardized = comparison[f"standardized_residual_{role}"].to_numpy(dtype=float)
        finite_standardized = standardized[np.isfinite(standardized)]
        coverage = comparison[f"observed_in_interval_{role}"].astype(bool)
        rows.append(
            {
                "comparison_role": role,
                "model_id": comparison[f"model_id_{role}"].iloc[0],
                "theta_resolution": comparison[f"theta_resolution_{role}"].iloc[0],
                "recording_resolution": (
                    comparison[f"recording_resolution_{role}"].iloc[0]
                ),
                "n_exact_age_year_cells": len(comparison),
                "coverage_count": int(coverage.sum()),
                "coverage_fraction": float(coverage.mean()),
                "mean_absolute_standardized_residual": float(
                    np.mean(np.abs(finite_standardized))
                )
                if finite_standardized.size
                else np.nan,
                "root_mean_squared_residual": float(np.sqrt(np.mean(residual**2))),
                "total_absolute_residual": float(np.abs(residual).sum()),
                "evidence_scope": (
                    "reconstructed in-sample posterior-predictive check; "
                    "not held-out evidence"
                ),
            }
        )
    return pd.DataFrame(rows)


def _band_prediction_table(
    prediction: _CommonGridPrediction,
    exact_cells: pd.DataFrame,
    *,
    interval_prob: float = DEFAULT_ETI_PROB,
) -> pd.DataFrame:
    """Reaggregate a common-grid reconstruction to the seven reporting bands.

    ``exact_cells`` must be revision-pooled, so its rows line up with the
    pooled draws that ``_common_grid_prediction`` returns.
    """
    band_idx = maternal_age_band_index(exact_cells["maternal_age"].to_numpy(dtype=int))
    if prediction.draws.shape[1] != len(exact_cells):
        raise ValueError("Band reaggregation cells do not match the prediction draws.")
    rows = []
    for idx, label in enumerate(AGE_LEVELS):
        mask = band_idx == idx
        if not np.any(mask):
            continue
        draws = prediction.draws[:, mask].sum(axis=1)
        observed = int(exact_cells.loc[mask, "R_cell"].sum())
        mean, lo, hi = posterior_mean_eti(draws, prob=interval_prob).values()
        sd = float(draws.std(ddof=1)) if len(draws) > 1 else 0.0
        residual = observed - mean
        rows.append(
            {
                "age_band_idx": idx,
                "age_band": label,
                "births": int(exact_cells.loc[mask, "N_cell"].sum()),
                "observed": observed,
                "predicted_mean": mean,
                "predicted_lo": lo,
                "predicted_hi": hi,
                "posterior_predictive_sd": sd,
                "residual_observed_minus_predicted": residual,
                "standardized_residual": residual / sd if sd > 0.0 else np.nan,
                "observed_in_interval": bool(lo <= observed <= hi),
                "model_id": prediction.table["model_id"].iloc[0],
                "theta_resolution": prediction.table["theta_resolution"].iloc[0],
                "recording_resolution": (
                    prediction.table["recording_resolution"].iloc[0]
                ),
                "interval_prob": interval_prob,
            }
        )
    return pd.DataFrame(rows)


def common_age_band_ppc_comparison_table(
    baseline: _CommonGridPrediction,
    extension: _CommonGridPrediction,
    exact_cells: pd.DataFrame,
) -> pd.DataFrame:
    """Compare reconstructed PPCs after a shared seven-band reaggregation."""
    pooled_cells = _pool_cells_over_revision(exact_cells)
    baseline_band = _band_prediction_table(baseline, pooled_cells)
    extension_band = _band_prediction_table(extension, pooled_cells)
    keys = ["age_band_idx", "age_band", "births", "observed"]
    metrics = [
        "predicted_mean",
        "predicted_lo",
        "predicted_hi",
        "posterior_predictive_sd",
        "residual_observed_minus_predicted",
        "standardized_residual",
        "observed_in_interval",
        "model_id",
        "theta_resolution",
        "recording_resolution",
    ]
    merged = baseline_band[keys + metrics].merge(
        extension_band[keys + metrics],
        on=keys,
        how="inner",
        suffixes=("_baseline", "_extension"),
        validate="one_to_one",
    )
    merged["extension_minus_baseline_absolute_residual"] = (
        merged["residual_observed_minus_predicted_extension"].abs()
        - merged["residual_observed_minus_predicted_baseline"].abs()
    )
    merged["comparison_grid"] = (
        "shared exact-age cells reaggregated to seven maternal-age bands"
    )
    return merged


def _recording_comparison_plot(df: pd.DataFrame):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL)
    x = np.arange(len(df))
    labels = (
        str(df["baseline_model_id"].iloc[0]),
        str(df["extension_model_id"].iloc[0]),
    )
    for label, suffix, marker in (
        (labels[0], "baseline", "o"),
        (labels[1], "extension", "s"),
    ):
        mean = df[f"posterior_mean_{suffix}"].to_numpy(dtype=float)
        lo = df[f"posterior_lo_{suffix}"].to_numpy(dtype=float)
        hi = df[f"posterior_hi_{suffix}"].to_numpy(dtype=float)
        ax.errorbar(
            x,
            mean,
            yerr=np.vstack((np.maximum(mean - lo, 0.0), np.maximum(hi - mean, 0.0))),
            fmt=f"{marker}-",
            capsize=4,
            label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(df["year"].astype(str), rotation=35, ha="right")
    ax.set_ylabel("certificate recording sensitivity")
    ax.set_title("Certificate recording sensitivity by year")
    ax.legend()
    fig.tight_layout()
    return fig


def _difference_heatmap(df: pd.DataFrame, column: str, *, label: str, title: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XXL, layout="constrained")
    draw_age_year_heatmap(
        ax,
        df,
        column,
        label=label,
        **diverging_scale(df[column].to_numpy(dtype=float), at_least=1e-6),
    )
    ax.set_title(title)
    return fig


def _common_age_band_ppc_comparison_plot(df: pd.DataFrame):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=plot_styles.FIGSIZE_XL, layout="constrained")
    x = np.arange(len(df))
    ax.axhline(0.0, color=plot_styles.TEXT_COLOUR, linewidth=1.0, linestyle="--")
    ax.plot(
        x,
        df["residual_observed_minus_predicted_baseline"],
        marker="o",
        label=str(df["model_id_baseline"].iloc[0]),
    )
    ax.plot(
        x,
        df["residual_observed_minus_predicted_extension"],
        marker="s",
        label=str(df["model_id_extension"].iloc[0]),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["age_band"], rotation=35, ha="right")
    ax.set_ylabel("observed minus posterior-predictive mean")
    ax.set_title("Common-grid PPC reaggregated to maternal-age bands")
    ax.legend()
    return fig


def compare_core_model_outputs(
    baseline_dir: Path,
    extension_dir: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Write direct comparison tables and plots for two fitted core models."""
    baseline_dir = Path(baseline_dir)
    extension_dir = Path(extension_dir)
    output_dir = Path(output_dir)
    health = {
        "baseline": fit_health(baseline_dir),
        "extension": fit_health(extension_dir),
    }
    paths: dict[str, Path] = {}

    def table(key: str, frame: pd.DataFrame, stem: str) -> None:
        paths[key] = write_csv(frame, output_dir / "tables" / f"{stem}.csv")

    def plot(key: str, fig: Any, stem: str) -> None:
        paths[f"{key}_png"], paths[f"{key}_svg"] = save_figure_strict(
            fig, output_dir / "plots", stem
        )

    recording = recording_s_year_comparison_table(baseline_dir, extension_dir)
    table(
        "headline",
        headline_comparison_table(baseline_dir, extension_dir),
        "core_model_headline_comparison",
    )
    table("recording", recording, "core_model_recording_s_year_comparison")
    plot(
        "recording_plot",
        _recording_comparison_plot(recording),
        "core_model_recording_s_year_comparison",
    )

    has_age_reduction = _age_reduction_by_year(extension_dir) is not None
    if has_age_reduction:
        age_comparison = age_reduction_comparison_table(baseline_dir, extension_dir)
        table("age_reduction", age_comparison, "core_model_age_reduction_comparison")
        plot(
            "age_reduction_plot",
            _difference_heatmap(
                age_comparison,
                "extension_minus_baseline_mean",
                label="extension minus baseline posterior mean",
                title="Age-specific reduction relative to the baseline",
            ),
            "core_model_age_reduction_comparison",
        )

    exact_grid = _exact_grid_for_comparison(baseline_dir, extension_dir)
    if exact_grid is not None:
        baseline_prediction = _common_grid_prediction(baseline_dir, exact_grid)
        extension_prediction = _common_grid_prediction(extension_dir, exact_grid)
        common_grid = common_grid_ppc_comparison_table(
            baseline_prediction,
            extension_prediction,
        )
        common_bands = common_age_band_ppc_comparison_table(
            baseline_prediction,
            extension_prediction,
            exact_grid,
        )
        table("common_grid_ppc", common_grid, "core_model_common_grid_ppc")
        table(
            "common_grid_ppc_summary",
            common_grid_ppc_summary_table(common_grid),
            "core_model_common_grid_ppc_summary",
        )
        table("common_age_band_ppc", common_bands, "core_model_common_age_band_ppc")
        plot(
            "common_grid_ppc_plot",
            _difference_heatmap(
                common_grid,
                "extension_minus_baseline_absolute_standardized_residual",
                label=(
                    "extension minus baseline absolute standardized residual; "
                    "negative favours extension"
                ),
                title="Common-grid posterior-predictive residual comparison",
            ),
            "core_model_common_grid_ppc",
        )
        plot(
            "common_age_band_ppc_plot",
            _common_age_band_ppc_comparison_plot(common_bands),
            "core_model_common_age_band_ppc",
        )

    config = {
        "baseline_dir": str(baseline_dir),
        "extension_dir": str(extension_dir),
        "baseline_model_id": _run_label(baseline_dir),
        "extension_model_id": _run_label(extension_dir),
        "fit_health": {
            role: {
                key: record[key]
                for key in (
                    "fit_healthy",
                    "validation_status",
                    "convergence_ok",
                    "divergences",
                )
            }
            for role, record in health.items()
        },
        "age_reduction_comparison": has_age_reduction,
        "common_grid_ppc_comparison": exact_grid is not None,
        "common_grid_revision_pooled": (
            exact_grid is not None and "revised" in exact_grid
        ),
        "raw_loo_or_waic_compared": False,
        "information_criterion_note": (
            "Raw pointwise LOO/WAIC is not compared across different cell "
            "aggregations. Common-grid posterior-predictive checks are used instead."
        ),
        "common_grid_evidence_scope": (
            "Reconstructed in-sample posterior-predictive checks; not held-out "
            "predictive evidence."
        ),
    }
    paths["config"] = write_json(config, output_dir / "comparison_config.json")
    for role, record in health.items():
        if not record["fit_healthy"]:
            cli_output.warning(
                f"The {role} fit is not healthy ({describe_health(record)}). "
                "Do not cite this comparison."
            )
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare two core reduction-recording model fit outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("baseline_dir", type=Path)
    p.add_argument("extension_dir", type=Path)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (default: selection_core_reduction/comparisons/"
            "<baseline>-vs-<extension>/<timestamp> under DSPOP_OUTPUT_ROOT, or "
            "under output/ when that is unset)."
        ),
    )
    ns = p.parse_args(argv)
    if ns.output_dir is None:
        baseline_id = _run_label(ns.baseline_dir)
        extension_id = _run_label(ns.extension_dir)
        ns.output_dir = (
            resolve_output_root()
            / CORE_REDUCTION_MODEL_ID
            / "comparisons"
            / f"{baseline_id}-vs-{extension_id}"
            / datetime.now().strftime("%Y%m%d-%H%M%S")
        )
    return ns


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()

    cli_output.banner(
        "compare_core_reduction_models",
        f"{_run_label(ns.baseline_dir)} vs {_run_label(ns.extension_dir)}",
    )
    paths = compare_core_model_outputs(
        ns.baseline_dir,
        ns.extension_dir,
        ns.output_dir,
    )
    cli_output.success(f"comparison tables and plots -> {ns.output_dir}")
    cli_output.print_kv("Outputs", paths.items())
    return 0


if __name__ == "__main__":
    sys.exit(main())
