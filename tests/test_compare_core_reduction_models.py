"""Tests for ``scripts/compare_core_reduction_models.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from dspopulations_us_birth_certificates.chance import get_ds_lb_nt_probability_array

from .core_model_draws import prior_draws
from .script_loading import load_script

compare_core_reduction_models = load_script("compare_core_reduction_models")


def _sample_stats(divergences: int = 0) -> xr.Dataset:
    diverging = np.arange(8) < divergences
    return xr.Dataset({"diverging": (("chain", "draw"), diverging[None, :])})


def _write_fake_core_run(
    run_dir: Path,
    *,
    model_id: str,
    true_total: float,
    recording_s: float,
    age_reduction: bool = False,
    total_metric: str = "expected_ds_livebirths",
) -> None:
    tables = run_dir / "tables"
    tables.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"model_id": model_id}),
        encoding="utf-8",
    )
    pd.DataFrame(
        {"r_hat": [1.001], "ess_bulk": [900.0], "ess_tail": [800.0]},
        index=["recording_s"],
    ).to_csv(run_dir / "summary.csv")
    xr.DataTree.from_dict({"/sample_stats": _sample_stats()}).to_netcdf(
        run_dir / "idata.nc"
    )
    pd.DataFrame(
        [
            {
                "metric": total_metric,
                "mean": true_total,
                "lo": true_total - 10,
                "hi": true_total + 10,
                "notes": "fake total",
            },
            {
                "metric": "aggregate_reduction",
                "mean": 0.4,
                "lo": float("nan"),
                "hi": float("nan"),
                "notes": "fake reduction",
            },
            {
                "metric": "recording_s",
                "mean": recording_s,
                "lo": recording_s - 0.01,
                "hi": recording_s + 0.01,
                "notes": "fake recording",
            },
        ]
    ).to_csv(tables / "core_headlines.csv", index=False)
    pd.DataFrame(
        [
            {
                "year": 2020,
                "posterior_mean": recording_s,
                "posterior_lo": recording_s - 0.01,
                "posterior_hi": recording_s + 0.01,
            },
            {
                "year": 2021,
                "posterior_mean": recording_s + 0.02,
                "posterior_lo": recording_s + 0.01,
                "posterior_hi": recording_s + 0.03,
            },
        ]
    ).to_csv(tables / "core_recording_s_by_year.csv", index=False)
    pd.DataFrame(
        [
            {
                "year": 2020,
                "rho_year_mean": 0.35,
                "rho_year_lo": 0.30,
                "rho_year_hi": 0.40,
            },
            {
                "year": 2021,
                "rho_year_mean": 0.40,
                "rho_year_lo": 0.35,
                "rho_year_hi": 0.45,
            },
        ]
    ).to_csv(tables / "core_reduction_prior_posterior.csv", index=False)
    if age_reduction:
        rows = []
        for year, marginal in ((2020, 0.35), (2021, 0.40)):
            for age_idx, (age, shift) in enumerate((("<20", -0.10), ("45+", 0.10))):
                mean = marginal + shift
                rows.append(
                    {
                        "year": year,
                        "age_idx": age_idx,
                        "age": age,
                        "natural_expected_ds": 50.0,
                        "natural_ds_weight_share": 0.5,
                        "rho_year_age_mean": mean,
                        "rho_year_age_lo": mean - 0.04,
                        "rho_year_age_hi": mean + 0.04,
                        "rho_year_marginal_mean": marginal,
                        "rho_year_marginal_lo": marginal - 0.03,
                        "rho_year_marginal_hi": marginal + 0.03,
                        "rho_year_marginal_max_abs_draw_difference": 1e-12,
                    }
                )
        pd.DataFrame(rows).to_csv(
            tables / "core_reduction_by_age_year.csv",
            index=False,
        )


def _exact_cells() -> pd.DataFrame:
    ages = [18, 22, 32, 50]
    labels = ["18", "22", "32", "50+"]
    rows = []
    for year_idx in range(2):
        for age_idx, (age, label) in enumerate(zip(ages, labels, strict=True)):
            rows.append(
                {
                    "year_idx": year_idx,
                    "age_idx": age_idx,
                    "maternal_age": age,
                    "maternal_age_label": label,
                    "N_cell": 10_000 - 500 * age_idx,
                    "R_cell": 2 + year_idx + age_idx,
                }
            )
    return pd.DataFrame(rows)


def _split_revision_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Split every cell into unrevised and revised halves.

    Mirrors ``prepare_core_age_year_cells(..., split_revision=True)``: two rows
    per (year_idx, age_idx) whose births and recorded cases sum to the pooled
    cell. Later years lean revised, as the 2003-revision phase-in does.
    """
    rows = []
    for row in cells.to_dict("records"):
        revised_share = 0.25 + 0.5 * int(row["year_idx"])
        revised_births = int(round(row["N_cell"] * revised_share))
        revised_recorded = int(round(row["R_cell"] * revised_share))
        for revised, births, recorded in (
            (
                0,
                int(row["N_cell"]) - revised_births,
                int(row["R_cell"]) - revised_recorded,
            ),
            (1, revised_births, revised_recorded),
        ):
            rows.append(
                {**row, "revised": revised, "N_cell": births, "R_cell": recorded}
            )
    return pd.DataFrame(rows).astype({"revised": "int8"})


def _write_common_grid_run(
    run_dir: Path,
    *,
    model_id: str,
    age_model: str,
    recording_model: str,
    age_reduction: bool = False,
) -> None:
    _write_fake_core_run(
        run_dir,
        model_id=model_id,
        true_total=100.0,
        recording_s=0.4,
        age_reduction=age_reduction,
    )
    exact = _exact_cells()
    theta_band = np.array([0.0007, 0.0008, 0.0010, 0.0015, 0.0047, 0.015, 0.03])
    config = {
        "model_id": model_id,
        "age_model": age_model,
        "recording_model": recording_model,
        "reduction_model": "year_age" if age_reduction else "year",
        "recorded_definition": "confirmed_or_pending",
        "year_range": [2020, 2021],
        "priors": {
            "theta_lb_age": theta_band.tolist(),
            "false_positive_rate": 0.0,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if age_model == "single_year":
        cells = exact
        if recording_model == "revision":
            cells = _split_revision_cells(cells)
    else:
        band_idx = np.select(
            [
                exact["maternal_age"] < 20,
                exact["maternal_age"] < 25,
                exact["maternal_age"] < 30,
                exact["maternal_age"] < 35,
                exact["maternal_age"] < 40,
                exact["maternal_age"] < 45,
            ],
            [0, 1, 2, 3, 4, 5],
            default=6,
        )
        cells = (
            exact.assign(age_idx=band_idx)
            .groupby(["year_idx", "age_idx"], as_index=False)[["N_cell", "R_cell"]]
            .sum()
        )
    cells.to_parquet(run_dir / "cells.parquet", index=False)

    draw = np.arange(12)
    rho = np.stack(
        [0.30 + 0.002 * draw, 0.38 + 0.002 * draw],
        axis=1,
    )[None, :, :]
    recording_s = (0.40 + 0.001 * draw)[None, :]
    if recording_model == "revision":
        # A fit with no drift or panel, so the revised level is the same each year.
        recording = np.repeat(recording_s[:, :, None], 2, axis=2)
    else:
        recording = np.stack(
            [0.40 + 0.001 * draw, 0.42 + 0.001 * draw],
            axis=1,
        )[None, :, :]
    posterior_variables: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "rho_year": (("chain", "draw", "year"), rho),
        "recording_s_year": (("chain", "draw", "year"), recording),
    }
    if recording_model == "revision":
        posterior_variables["recording_s"] = (("chain", "draw"), recording_s)
        posterior_variables["recording_s_unrevised"] = (
            ("chain", "draw"),
            recording_s - 0.15,
        )
    if age_reduction:
        offset = np.array([-0.08, -0.02, 0.03, 0.10])
        posterior_variables["rho_year_age"] = (
            ("chain", "draw", "year", "age"),
            np.clip(rho[..., None] + offset, 0.01, 0.99),
        )
    posterior = xr.Dataset(
        posterior_variables,
        coords={
            "chain": [0],
            "draw": draw,
            "year": [0, 1],
            **({"age": [18, 22, 32, 50]} if age_reduction else {}),
        },
    )
    if age_model == "single_year":
        theta = np.asarray(get_ds_lb_nt_probability_array(np.array([18, 22, 32, 50])))
        constant_data = xr.Dataset(
            {"theta_lb_age": (("age",), theta)},
            coords={"age": [18, 22, 32, 50]},
        )
    else:
        constant_data = xr.Dataset(
            {"theta_lb_age": (("age",), theta_band)},
            coords={"age": np.arange(7)},
        )
    xr.DataTree.from_dict(
        {
            "/posterior": posterior,
            "/constant_data": constant_data,
            "/sample_stats": _sample_stats(),
        }
    ).to_netcdf(run_dir / "idata.nc")


# August 2026 fits name the expected count by its name before the September fixes.
@pytest.mark.parametrize(
    "baseline_total_metric", ["expected_ds_livebirths", "true_ds_livebirths"]
)
def test_compare_core_model_outputs_writes_tables_and_plot(
    tmp_path: Path, baseline_total_metric: str
) -> None:
    baseline = tmp_path / "baseline"
    extension = tmp_path / "extension"
    output = tmp_path / "comparison"
    _write_fake_core_run(
        baseline,
        model_id="DSP001",
        true_total=100.0,
        recording_s=0.40,
        total_metric=baseline_total_metric,
    )
    _write_fake_core_run(
        extension,
        model_id="DSP002",
        true_total=105.0,
        recording_s=0.42,
    )

    paths = compare_core_reduction_models.compare_core_model_outputs(
        baseline,
        extension,
        output,
    )

    assert paths["headline"].is_file()
    assert paths["recording"].is_file()
    assert paths["recording_plot_png"].is_file()
    assert paths["recording_plot_svg"].is_file()
    headlines = pd.read_csv(paths["headline"])
    recording = pd.read_csv(paths["recording"])
    assert list(headlines["metric"]) == [
        "expected_ds_livebirths",
        "aggregate_reduction",
        "recording_s",
    ]
    assert headlines.loc[0, "extension_minus_baseline_mean"] == 5.0
    assert list(recording["year"]) == [2020, 2021]
    assert recording.loc[0, "extension_minus_baseline_mean"] == pytest.approx(0.02)
    assert "age_reduction" not in paths


def test_compare_core_model_outputs_adds_age_reduction_when_available(
    tmp_path: Path,
) -> None:
    baseline = tmp_path / "baseline"
    extension = tmp_path / "extension"
    output = tmp_path / "comparison"
    _write_fake_core_run(
        baseline,
        model_id="DSP001",
        true_total=100.0,
        recording_s=0.40,
    )
    _write_fake_core_run(
        extension,
        model_id="DSP003",
        true_total=102.0,
        recording_s=0.41,
        age_reduction=True,
    )

    paths = compare_core_reduction_models.compare_core_model_outputs(
        baseline,
        extension,
        output,
    )

    assert paths["age_reduction"].is_file()
    assert paths["age_reduction_plot_png"].is_file()
    assert paths["age_reduction_plot_svg"].is_file()
    comparison = pd.read_csv(paths["age_reduction"])
    assert len(comparison) == 4
    assert set(comparison["baseline_quantity"]) == {"common reduction across age cells"}
    younger_2020 = comparison.query("year == 2020 and age_idx == 0").iloc[0]
    older_2020 = comparison.query("year == 2020 and age_idx == 1").iloc[0]
    assert younger_2020["baseline_mean"] == pytest.approx(0.35)
    assert younger_2020["extension_minus_baseline_mean"] == pytest.approx(-0.10)
    assert older_2020["extension_minus_baseline_mean"] == pytest.approx(0.10)
    config = json.loads(paths["config"].read_text(encoding="utf-8"))
    assert config["age_reduction_comparison"] is True


@pytest.mark.parametrize(
    ("baseline_id", "extension_id", "recording_model"),
    [
        ("DSP001", "DSP004", "constant"),
        ("DSP002", "DSP005", "year"),
    ],
)
def test_compare_exact_age_ablation_on_reconstructed_common_grid(
    tmp_path: Path,
    baseline_id: str,
    extension_id: str,
    recording_model: str,
) -> None:
    baseline = tmp_path / "baseline"
    extension = tmp_path / "extension"
    output = tmp_path / "comparison"
    _write_common_grid_run(
        baseline,
        model_id=baseline_id,
        age_model="band",
        recording_model=recording_model,
    )
    _write_common_grid_run(
        extension,
        model_id=extension_id,
        age_model="single_year",
        recording_model=recording_model,
    )

    paths = compare_core_reduction_models.compare_core_model_outputs(
        baseline,
        extension,
        output,
    )

    for key in (
        "common_grid_ppc",
        "common_grid_ppc_summary",
        "common_grid_ppc_plot_png",
        "common_grid_ppc_plot_svg",
        "common_age_band_ppc",
        "common_age_band_ppc_plot_png",
        "common_age_band_ppc_plot_svg",
    ):
        assert paths[key].is_file()
    common_grid = pd.read_csv(paths["common_grid_ppc"])
    assert len(common_grid) == len(_exact_cells())
    assert set(common_grid["theta_resolution_baseline"]) == {"seven_band"}
    assert set(common_grid["theta_resolution_extension"]) == {"single_year"}
    assert (
        "extension_minus_baseline_absolute_standardized_residual" in common_grid.columns
    )
    summary = pd.read_csv(paths["common_grid_ppc_summary"])
    assert list(summary["comparison_role"]) == ["baseline", "extension"]
    assert (summary["n_exact_age_year_cells"] == len(_exact_cells())).all()
    assert summary["coverage_fraction"].between(0.0, 1.0).all()
    assert summary["evidence_scope"].str.contains("not held-out").all()
    comparison_config = json.loads(paths["config"].read_text(encoding="utf-8"))
    assert comparison_config["common_grid_ppc_comparison"] is True
    assert comparison_config["raw_loo_or_waic_compared"] is False


def test_compare_revision_split_runs_pools_the_revision_dimension(
    tmp_path: Path,
) -> None:
    """Two revision-split runs compare on one row per (year, age) cell.

    ``prepare_core_age_year_cells(..., split_revision=True)`` emits a revised
    and an unrevised cell per (year_idx, age_idx). The common-grid PPC pools
    them, so the CSV and its heatmap both key on the pooled cell.
    """
    baseline = tmp_path / "baseline"
    extension = tmp_path / "extension"
    output = tmp_path / "comparison"
    _write_common_grid_run(
        baseline,
        model_id="DSP008",
        age_model="single_year",
        recording_model="revision",
    )
    _write_common_grid_run(
        extension,
        model_id="DSP008b",
        age_model="single_year",
        recording_model="revision",
    )

    paths = compare_core_reduction_models.compare_core_model_outputs(
        baseline,
        extension,
        output,
    )

    assert paths["common_grid_ppc_plot_png"].is_file()
    common_grid = pd.read_csv(paths["common_grid_ppc"])
    pooled_cells = _exact_cells()
    assert len(common_grid) == len(pooled_cells)
    assert not common_grid.duplicated(["year", "age"]).any()
    # Pooling must conserve the cohort the split cells jointly describe.
    assert common_grid["births"].sum() == pooled_cells["N_cell"].sum()
    assert common_grid["observed"].sum() == pooled_cells["R_cell"].sum()
    assert set(common_grid["revision_pooling"]) == {
        "revised and unrevised cells summed"
    }
    summary = pd.read_csv(paths["common_grid_ppc_summary"])
    assert (summary["n_exact_age_year_cells"] == len(pooled_cells)).all()
    bands = pd.read_csv(paths["common_age_band_ppc"])
    assert bands["births"].sum() == pooled_cells["N_cell"].sum()
    assert bands["observed"].sum() == pooled_cells["R_cell"].sum()


def test_revision_split_prediction_uses_the_unrevised_sensitivity(
    tmp_path: Path,
) -> None:
    """``recording_s_year`` alone would overstate the unrevised half of a year."""
    run_dir = tmp_path / "dsp008"
    _write_common_grid_run(
        run_dir,
        model_id="DSP008",
        age_model="single_year",
        recording_model="revision",
    )
    grid = pd.read_parquet(run_dir / "cells.parquet")

    revision_aware = compare_core_reduction_models._common_grid_prediction(
        run_dir,
        grid,
    )
    revised_only = compare_core_reduction_models._common_grid_prediction(
        run_dir,
        grid.assign(revised=1),
    )

    assert len(revision_aware.table) == len(_exact_cells())
    # Treating every cell as revised inflates the predicted recorded counts.
    assert (
        revision_aware.table["predicted_mean"].sum()
        < revised_only.table["predicted_mean"].sum()
    )


@pytest.mark.parametrize("model_id", ["DSP005", "DSP006", "DSP008", "DSP009", "DSP010"])
def test_reconstruction_matches_the_expected_counts_of_the_model(
    tmp_path: Path, model_id: str
) -> None:
    """The comparison repeats the model's likelihood, so it must give its counts.

    The draws come from each model's own prior. They include the drift of DSP009
    and the panel factor of DSP010, which must reach both certificate versions.
    """
    cells, config, prior = prior_draws(model_id)
    cells.to_parquet(tmp_path / "cells.parquet", index=False)

    grid = compare_core_reduction_models._sorted_exact_cells(tmp_path)
    idata = xr.DataTree.from_dict({"/posterior": prior})
    probability, _ = compare_core_reduction_models._recorded_probability_on_exact_grid(
        idata, config, grid
    )

    counts = probability * grid["N_cell"].to_numpy()
    by_year = np.stack(
        [counts[:, grid["year_idx"] == year].sum(axis=1) for year in range(6)], axis=1
    )
    np.testing.assert_allclose(
        by_year, prior["recorded_count_year_mu"].values[0], rtol=1e-6
    )
    # The yearly sums could hide an error that moves cases between the versions.
    order = cells.sort_values(["year_idx", "age_idx", "revised"]).index
    np.testing.assert_allclose(
        probability, prior["p_recorded"].values[0][:, order], rtol=1e-6
    )
    recording = prior["recording_s_year"].values[0]
    changes_by_year = np.ptp(recording, axis=1).max() > 0.01
    assert changes_by_year == (model_id in {"DSP005", "DSP009", "DSP010"})


def test_comparison_records_an_unhealthy_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("baseline", "extension"):
        _write_fake_core_run(
            tmp_path / name, model_id="DSP001", true_total=100.0, recording_s=0.4
        )
    # The summary table and the divergences look sound. Only validation failed.
    (tmp_path / "extension" / "validation.json").write_text('{"status": "failed"}')

    paths = compare_core_reduction_models.compare_core_model_outputs(
        tmp_path / "baseline", tmp_path / "extension", tmp_path / "comparison"
    )

    health = json.loads(paths["config"].read_text(encoding="utf-8"))["fit_health"]
    assert health["baseline"] == {
        "fit_healthy": True,
        "validation_status": "missing",
        "convergence_ok": True,
        "divergences": 0,
    }
    assert health["extension"]["fit_healthy"] is False
    assert health["extension"]["validation_status"] == "failed"
    printed = " ".join(capsys.readouterr().out.split())
    assert "extension fit is not healthy" in printed and "validation failed" in printed
    assert "baseline fit is not healthy" not in printed


def test_default_output_follows_the_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_fake_core_run(
        tmp_path / "run", model_id="DSP001", true_total=100.0, recording_s=0.4
    )
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(tmp_path / "scratch"))
    run = str(tmp_path / "run")
    ns = compare_core_reduction_models.parse_args([run, run])
    assert ns.output_dir.parent == (
        tmp_path / "scratch/selection_core_reduction/comparisons/DSP001-vs-DSP001"
    )


def test_compare_dsp004_with_dsp003_on_native_exact_grid(tmp_path: Path) -> None:
    baseline = tmp_path / "dsp004"
    extension = tmp_path / "dsp003"
    output = tmp_path / "comparison"
    _write_common_grid_run(
        baseline,
        model_id="DSP004",
        age_model="single_year",
        recording_model="constant",
    )
    _write_common_grid_run(
        extension,
        model_id="DSP003",
        age_model="single_year",
        recording_model="constant",
        age_reduction=True,
    )

    paths = compare_core_reduction_models.compare_core_model_outputs(
        baseline,
        extension,
        output,
    )

    assert paths["age_reduction"].is_file()
    assert paths["common_grid_ppc"].is_file()
    common_grid = pd.read_csv(paths["common_grid_ppc"])
    assert set(common_grid["theta_resolution_baseline"]) == {"single_year"}
    assert set(common_grid["theta_resolution_extension"]) == {"single_year"}
    assert set(common_grid["comparison_grid"]) == {
        "shared exact maternal-age by year cells"
    }
