"""Test ``scripts/compare_selection_variants.py`` against synthetic fit dirs.

Builds three minimal ``idata.nc`` + ``cells.parquet`` + ``summary.csv`` +
``tables/*.csv`` trees (one per variant), invokes the script, and
verifies the aggregated CSV + forest plot appear with the expected
rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit

from .script_loading import load_script

matplotlib.use("Agg")


def _build_minimal_fit(
    fit_dir: Path, variant: str, seed: int, years: tuple[int, int] = (2016, 2024)
) -> None:
    """Write a minimum set of artefacts that compare_selection_variants reads."""
    fit_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Minimal DataTree with the posterior vars compare_selection_variants reads:
    # p_ds_lb + p_recorded (per cell) and theta_lb_age (per maternal-age band).
    n_chain, n_draw, n_cell, n_age = 2, 50, 12, 7
    p_ds_lb = rng.uniform(1e-4, 1e-3, size=(n_chain, n_draw, n_cell))
    p_recorded = rng.uniform(1e-5, 5e-4, size=(n_chain, n_draw, n_cell))
    # logit-scale natural rate; invlogit(-5..-4) ~ 0.007..0.018 > p_ds_lb so eta<1.
    theta_lb_age = rng.uniform(-5.0, -4.0, size=(n_chain, n_draw, n_age))
    posterior = xr.Dataset(
        {
            "p_ds_lb": (("chain", "draw", "cell"), p_ds_lb),
            "p_recorded": (("chain", "draw", "cell"), p_recorded),
            "theta_lb_age": (("chain", "draw", "age"), theta_lb_age),
        },
        coords={
            "chain": np.arange(n_chain),
            "draw": np.arange(n_draw),
            "cell": np.arange(n_cell),
            "age": np.arange(n_age),
        },
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})
    idata.to_netcdf(str(fit_dir / "idata.nc"))

    # Cells frame — enough structure to let compare_build_comparison run.
    cells = pd.DataFrame(
        {
            "N_cell": rng.integers(1000, 5000, size=n_cell),
            "R_cell": rng.integers(0, 5, size=n_cell),
            "race_idx": rng.integers(0, 7, size=n_cell),
            "age_idx": rng.integers(0, n_age, size=n_cell),
            "cchd": rng.integers(0, 2, size=n_cell),
        }
    )
    cells.to_parquet(fit_dir / "cells.parquet", index=False)

    # config.json carries the variant label and the false-positive-rate prior
    # that the age decomposition reads.
    (fit_dir / "config.json").write_text(
        json.dumps(
            {
                "model_id": "selection",
                "variant": variant,
                "spec": "full",
                "year_range": list(years),
                "priors": {"false_positive_rate": 7.8e-5},
            }
        )
    )

    (fit_dir / "run_config.json").write_text(json.dumps({"name": "reporting"}))

    # summary.csv with eta_term_race[0..6] + s_race[0..6].
    # lo/hi are derived from mean ± half-width so forest-plot xerr stays
    # non-negative (matches real az.summary output).
    index = []
    rows = []
    for prefix in ("eta_term_race", "s_race"):
        for i in range(7):
            mean = rng.normal(0, 0.3)
            half_width = rng.uniform(0.1, 0.3)
            index.append(f"{prefix}[{i}]")
            rows.append(
                {
                    "mean": mean,
                    "sd": half_width / 2,
                    "hdi89_lb": mean - half_width,
                    "hdi89_ub": mean + half_width,
                    "ess_bulk": 1500,
                    "ess_tail": 1000,
                    "r_hat": 1.00,
                }
            )
    summary = pd.DataFrame(rows, index=index)
    summary.to_csv(fit_dir / "summary.csv")

    # tables/identifiability.csv (now a ridge-correlation diagnostic).
    tables = fit_dir / "tables"
    tables.mkdir(exist_ok=True)
    pd.DataFrame(
        {
            "race_idx": range(7),
            "race": [
                "NH White",
                "NH Black",
                "NH AIAN",
                "NH Asian/Pacific Islander",
                "Hispanic",
                "Unknown",
                "NH Multi-race",
            ],
            "correlation": rng.uniform(-0.9, 0.3, size=7),
            "abs_correlation": rng.uniform(0.1, 0.9, size=7),
            "interpretation": ["low covariance; inspect s_anchor_shrinkage"] * 7,
        }
    ).to_csv(tables / "identifiability.csv", index=False)


@pytest.fixture
def three_variant_fits(tmp_path: Path) -> Path:
    """Build synthetic output/selection/{A,B,C}/full/<ts>/ trees."""
    root = tmp_path / "selection_root"
    for i, v in enumerate(("A", "B", "C")):
        fit_dir = root / v / "full" / f"20260420-0000{i}0"
        _build_minimal_fit(fit_dir, v, seed=i)
    return root


def test_compare_autodiscovers_and_aggregates(
    three_variant_fits: Path, tmp_path: Path
) -> None:
    mod = load_script("compare_selection_variants")
    out = tmp_path / "compare_out"
    exit_code = mod.main(
        [
            "--root",
            str(three_variant_fits),
            "--output-dir",
            str(out),
        ]
    )
    assert exit_code == 0
    csv = pd.read_csv(out / "comparison.csv")
    # All three variants × at least three metrics.
    assert set(csv["variant"].unique()) == {"A", "B", "C"}
    assert {"total_true", "eta_term_race", "s_race"}.issubset(csv["metric"].unique())
    fits = pd.read_csv(out / "fits.csv")
    assert fits["variant"].tolist() == ["A", "B", "C"]
    assert set(fits["years"]) == {"2016-2024"}
    assert set(fits["profile"]) == {"reporting"}
    assert set(fits["validation_status"]) == {"missing"}
    # Forest-plot image written.
    assert (out / "comparison_forest.png").is_file()
    assert (out / "comparison_forest.svg").is_file()


def test_compare_explicit_fit_dirs(three_variant_fits: Path, tmp_path: Path) -> None:
    mod = load_script("compare_selection_variants")
    fit_dirs = [
        next((three_variant_fits / v / "full").iterdir()) for v in ("A", "B", "C")
    ]
    out = tmp_path / "compare_explicit"
    exit_code = mod.main(
        [
            "--fit-dirs",
            *[str(fd) for fd in fit_dirs],
            "--output-dir",
            str(out),
        ]
    )
    assert exit_code == 0
    assert (out / "comparison.csv").is_file()


def test_compare_totals_match_the_saved_draws(three_variant_fits: Path) -> None:
    """The shortened sums give the same results as sums over cells for each draw."""
    mod = load_script("compare_selection_variants")
    fit = next((three_variant_fits / "A/full").iterdir())
    comparison, by_age = mod.build_comparison({"A": fit})
    scalars = comparison[comparison["level"] == "(all)"].set_index("metric")
    cells = pd.read_parquet(fit / "cells.parquet")
    births = cells["N_cell"].to_numpy(float)
    age = cells["age_idx"].to_numpy()
    with xr.open_dataset(fit / "idata.nc", group="posterior") as post:
        p = post["p_ds_lb"].values.reshape(-1, len(cells))
        p_recorded = post["p_recorded"].values.reshape(-1, len(cells))
        theta = expit(post["theta_lb_age"].values.reshape(len(p), -1))[:, age]
    total = (p * births).sum(axis=1)
    eta = total / (theta * births).sum(axis=1)
    recorded = cells["R_cell"].sum()
    s = (recorded - 7.8e-5 * ((1 - p) * births).sum(axis=1)) / total
    for metric, draws in (("total_true", total), ("agg_eta", eta), ("agg_s", s)):
        assert scalars.loc[metric, "mean"] == pytest.approx(draws.mean())
        assert scalars.loc[metric, "lo"] == pytest.approx(np.quantile(draws, 0.055))
    first = by_age.iloc[0]
    band = age == age.min()
    assert first["theta_lb"] == pytest.approx(theta[:, band].mean())
    assert first["pred_rate"] == pytest.approx(
        (p_recorded.mean(axis=0) * births)[band].sum() / births[band].sum()
    )


def test_compare_rejects_two_fits_of_one_variant(
    three_variant_fits: Path, tmp_path: Path
) -> None:
    mod = load_script("compare_selection_variants")
    first = next((three_variant_fits / "A/full").iterdir())
    second = tmp_path / "second"
    _build_minimal_fit(second, "A", seed=9)
    with pytest.raises(SystemExit, match="Two fits of variant A"):
        mod.main(["--fit-dirs", str(first), str(second)])


def test_compare_rejects_fits_of_different_years(
    three_variant_fits: Path, tmp_path: Path
) -> None:
    mod = load_script("compare_selection_variants")
    _build_minimal_fit(
        three_variant_fits / "D/full/20260420-000000", "D", seed=9, years=(2020, 2024)
    )
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="differ in years"):
        mod.main(["--root", str(three_variant_fits), "--output-dir", str(out)])
    assert not out.exists()


def test_compare_rejects_missing_config(tmp_path: Path) -> None:
    mod = load_script("compare_selection_variants")
    bad = tmp_path / "bad"
    bad.mkdir()
    with pytest.raises(SystemExit, match="Missing config"):
        mod.main(
            [
                "--fit-dirs",
                str(bad),
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )


def test_compare_rejects_empty_root(tmp_path: Path) -> None:
    mod = load_script("compare_selection_variants")
    with pytest.raises(SystemExit, match="No variant fits found"):
        mod.main(
            [
                "--root",
                str(tmp_path / "empty_root"),
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )
