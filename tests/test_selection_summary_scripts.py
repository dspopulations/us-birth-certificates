"""Exercise summary scripts with saved synthetic draws for all seven races."""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import expit

from dspopulations_us_birth_certificates.selection import (
    AGE_LEVELS,
    EDU_LEVELS,
    PAYER_LEVELS,
    RACE_LEVELS,
    SelectionModelConfig,
)

from .script_loading import load_script


@pytest.fixture(scope="module")
def summary_scripts():
    modules = {}
    for name in (
        "selection_yearly",
        "summary_figures",
        "year_standardised",
        "year_trends",
    ):
        modules[name] = load_script(name)
    return modules


@pytest.fixture
def saved_variants(tmp_path, monkeypatch):
    root = tmp_path / "fits"
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(root))
    n_chain, n_draw, n_year = 2, 8, 9
    cells = pd.MultiIndex.from_product(
        [range(n_year), range(len(AGE_LEVELS)), range(len(RACE_LEVELS))],
        names=["year_idx", "age_idx", "race_idx"],
    ).to_frame(index=False)
    cells["edu_idx"] = np.arange(len(cells)) % len(EDU_LEVELS)
    cells["payer_idx"] = np.arange(len(cells)) % len(PAYER_LEVELS)
    cells["N_cell"] = 20_000 + 100 * np.arange(len(cells))
    cells["R_cell"] = 1 + cells["age_idx"] + cells["race_idx"]
    coords = {
        "chain": np.arange(n_chain),
        "draw": np.arange(n_draw),
        "year": np.arange(2016, 2025),
        "age": AGE_LEVELS,
        "race": RACE_LEVELS,
        "edu": EDU_LEVELS,
        "payer": PAYER_LEVELS,
        "cell": np.arange(len(cells)),
    }
    rng = np.random.default_rng(67)
    values = {}
    for name, dimensions, centre, scale in (
        ("theta_lb_age", ("age",), -6.0, 0.25),
        ("eta_detect_int", (), 0.6, 0.1),
        ("eta_term_int", (), 0.3, 0.1),
        ("eta_detect_year_age", ("year", "age"), 0.0, 0.6),
        *[
            (f"eta_detect_{d}", (d,), 0.0, 0.15)
            for d in ("year", "age", "race", "edu", "payer")
        ],
        *[(f"eta_term_{d}", (d,), 0.0, 0.15) for d in ("year", "age", "race", "edu")],
    ):
        shape = (n_chain, n_draw, *(len(coords[d]) for d in dimensions))
        values[name] = (
            ("chain", "draw", *dimensions),
            rng.normal(centre, scale, shape),
        )
    posterior = xr.Dataset(values, coords=coords)

    def probability(x):
        return 1.0 / (1.0 + np.exp(-x))

    def cell_offsets(post, stage):
        total = post[f"eta_{stage}_int"].values[..., None].copy()
        for dimension in ("year", "age", "race", "edu"):
            total = (
                total
                + post[f"eta_{stage}_{dimension}"].values[
                    ..., cells[f"{dimension}_idx"]
                ]
            )
        if stage == "detect":
            total = total + post["eta_detect_payer"].values[..., cells["payer_idx"]]
        return total

    variants = {}
    for variant in ("A", "B", "C"):
        post = posterior.copy(deep=True)
        if variant == "B":
            post["eta_term_int"] -= 0.2
        theta = probability(post["theta_lb_age"].values[..., cells["age_idx"]])
        detect = cell_offsets(post, "detect")
        interaction = post["eta_detect_year_age"].values[
            ..., cells["year_idx"], cells["age_idx"]
        ]
        term = probability(cell_offsets(post, "term"))
        p = theta * (1.0 - probability(detect + interaction) * term)
        without_interaction = theta * (1.0 - probability(detect) * term)
        assert np.max(np.abs(p - without_interaction)) > 1e-4
        post["p_ds_lb"] = (("chain", "draw", "cell"), p)
        run = root / "selection" / variant / "full" / "20261108-120000"
        run.mkdir(parents=True)
        xr.DataTree.from_dict({"posterior": post}).to_netcdf(run / "idata.nc")
        cells.to_parquet(run / "cells.parquet", index=False)
        config = SelectionModelConfig.from_priors(
            variant=variant,
            spec="full",
            year_range=(2016, 2024),
        )
        (run / "config.json").write_text(json.dumps(config.to_dict()))
        variants[variant] = {"run": run, "post": post, "p": p, "theta": theta}
    return cells, variants


def test_year_trends_reconstructs_each_draw_with_year_age_interaction(
    summary_scripts, saved_variants
):
    cells, variants = saved_variants
    result = summary_scripts["year_trends"].load_variant("C", with_ci=True)
    assert result["recon_max_err"] < 1e-15
    for y in range(9):
        mask = cells["year_idx"].to_numpy() == y
        counts = cells.loc[mask, "N_cell"].to_numpy()
        expected = (variants["C"]["p"][..., mask] * counts).sum(axis=-1)
        natural = (variants["C"]["theta"][..., mask] * counts).sum(axis=-1)
        lo, hi = np.quantile(1.0 - expected / natural, [0.055, 0.945])
        assert result["red_lo"][y] == pytest.approx(lo)
        assert result["red_hi"][y] == pytest.approx(hi)
        assert result["df"].loc[2016 + y, "true_per10k"] == pytest.approx(
            expected.mean() / counts.sum() * 1e4
        )


@pytest.mark.parametrize("variant", ["B", "C"])
def test_year_trends_rejects_inconsistent_saved_draws(
    summary_scripts, saved_variants, monkeypatch, tmp_path, variant
):
    _, variants = saved_variants
    fit = variants[variant]
    inconsistent = fit["post"].copy(deep=True)
    inconsistent["p_ds_lb"] += 0.001
    xr.DataTree.from_dict({"posterior": inconsistent}).to_netcdf(
        fit["run"] / "idata.nc"
    )
    script = summary_scripts["year_trends"]
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    output = tmp_path / "figures"
    with pytest.raises(
        RuntimeError, match=f"Variant {variant} reconstruction mismatch"
    ):
        script.main(["--output-dir", str(output)])
    assert not output.exists()


def _captured_figures(script, monkeypatch) -> dict[str, tuple]:
    """Collect each figure's axis and table in place of saving them."""
    saved = {}

    def capture(fig, directory, stem, *, data, svg=True):
        saved[stem] = (fig.axes[0], data)

    monkeypatch.setattr(script, "save_fig", capture)
    return saved


def test_age_change_pools_births_and_labels_the_fitted_years(
    summary_scripts, monkeypatch, tmp_path
):
    script = summary_scripts["year_trends"]
    saved = _captured_figures(script, monkeypatch)
    n_age = len(AGE_LEVELS)
    # Unequal yearly births, so a mean of yearly rates differs from a pooled rate.
    births = np.tile([1_000.0, 9_000.0, 5_000.0, 5_000.0], (n_age, 1))
    recorded = np.tile([10.0, 10.0, 10.0, 20.0], (n_age, 1))
    script.fig_age_split(
        {
            "births_ay": births,
            "recorded_ay": recorded,
            "years": np.arange(2018, 2022),
        },
        tmp_path,
    )
    axis, table = saved["recorded_rate_by_age_change"]
    assert table["pct_change"].tolist() == pytest.approx([50.0] * n_age)
    assert set(table["early_period"]) == {"2018\N{EN DASH}2019"}
    assert set(table["late_period"]) == {"2020\N{EN DASH}2021"}
    assert "2018\N{EN DASH}2019 to 2020\N{EN DASH}2021" in axis.get_ylabel()


def test_default_figure_directory_is_not_the_tracked_one(
    summary_scripts, saved_variants, monkeypatch, tmp_path
):
    script = summary_scripts["year_trends"]
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    directories = []
    monkeypatch.setattr(
        script,
        "save_fig",
        lambda fig, directory, *a, **k: directories.append(directory),
    )
    assert script.main([]) == 0
    assert set(directories) == {str(tmp_path / "fits/figures")}


def test_standardised_series_average_probabilities_over_draws(
    summary_scripts, saved_variants
):
    """As-observed values match year_trends; standardised ones use all births."""
    cells, variants = saved_variants
    post = variants["C"]["post"]
    table = summary_scripts["year_standardised"].standardised_by_year(cells, post, 2016)
    trends = summary_scripts["year_trends"].load_variant("C")["df"]
    assert table["year"].tolist() == trends.index.tolist()
    for column, expected in (
        ("screen_obs", "eta_detect"),
        ("term_obs", "eta_term"),
        ("reduc_obs", "reduction"),
    ):
        np.testing.assert_allclose(table[column], trends[expected], rtol=1e-10)

    # Direct calculation for one year: every cell is moved to that year.
    year = 4
    births = cells["N_cell"].to_numpy(float)
    index = {k: cells[f"{k}_idx"].to_numpy() for k in ("age", "race", "edu", "payer")}
    detect = post["eta_detect_int"].values + post["eta_detect_year"].values[..., year]
    term = post["eta_term_int"].values + post["eta_term_year"].values[..., year]
    detect = detect[..., None] + sum(
        post[f"eta_detect_{k}"].values[..., index[k]] for k in index
    )
    detect += post["eta_detect_year_age"].values[..., year, :][..., index["age"]]
    term = term[..., None] + sum(
        post[f"eta_term_{k}"].values[..., index[k]] for k in ("age", "race", "edu")
    )
    theta = variants["C"]["theta"]
    weights = theta.mean(axis=(0, 1)) * births
    assert table.loc[year, "screen_std"] == pytest.approx(
        np.average(expit(detect).mean(axis=(0, 1)), weights=weights)
    )
    removed = (theta * expit(detect) * expit(term)).mean(axis=(0, 1)) * births
    assert table.loc[year, "reduc_std"] == pytest.approx(removed.sum() / weights.sum())


def test_yearly_figure_labels_and_table_follow_the_saved_fits(
    summary_scripts, saved_variants, monkeypatch, tmp_path
):
    cells, variants = saved_variants
    script = summary_scripts["selection_yearly"]
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    saved = _captured_figures(script, monkeypatch)
    assert script.main(["--output-dir", str(tmp_path / "figures")]) == 0
    axis, table = saved["selection_ds_by_year"]
    assert "2016\N{EN DASH}2024" in axis.get_title()
    year = cells["year_idx"].to_numpy() == 0
    births = cells.loc[year, "N_cell"].to_numpy(float)
    expected = (variants["B"]["p"][..., year] * births).sum(axis=-1)
    natural = (variants["B"]["theta"][..., year] * births).sum(axis=-1)
    assert table.loc[0, "B_true_ds"] == pytest.approx(expected.mean())
    assert table.loc[0, "B_reduction"] == pytest.approx(
        1 - expected.mean() / natural.mean()
    )

    config = variants["A"]["run"] / "config.json"
    payload = json.loads(config.read_text())
    config.write_text(json.dumps(payload | {"year_range": [2015, 2023]}))
    with pytest.raises(SystemExit, match="Variants A and C cover different years"):
        script.main(["--output-dir", str(tmp_path / "figures")])


def test_summary_figures_render_all_seven_races(
    summary_scripts, saved_variants, monkeypatch, tmp_path
):
    cells, variants = saved_variants
    script = summary_scripts["summary_figures"]
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    output = tmp_path / "figures"
    original_save = script.save_fig
    labels = {}

    def save_with_labels(fig, directory, stem, **kwargs):
        labels[stem] = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
        return original_save(fig, directory, stem, **kwargs)

    monkeypatch.setattr(script, "save_fig", save_with_labels)
    assert script.main(["--output-dir", str(output)]) == 0
    for stem in (
        "ascertainment_funnel",
        "age_termination_reduction",
        "ds_rate_by_ethnicity",
        "education_termination_gradient",
    ):
        for extension in ("png", "csv"):
            assert (output / f"{stem}.{extension}").stat().st_size > 0
    assert labels["ds_rate_by_ethnicity"] == [
        "White",
        "Black",
        "AIAN",
        "Asian/PI",
        "Hispanic",
        "Unknown",
        "Multi-race",
    ]
    table = pd.read_csv(output / "ds_rate_by_ethnicity.csv")
    assert table["ethnicity"].tolist() == RACE_LEVELS
    assert len(table) == 7
    # Unrounded recorded rates give back counts, so the table omits them.
    assert "recorded_per10k" not in table
    recorded = script.load_variant("C")["rec10k"]
    for race in range(7):
        mask = cells["race_idx"].to_numpy() == race
        n = cells.loc[mask, "N_cell"].to_numpy()
        assert recorded[race] == pytest.approx(
            cells.loc[mask, "R_cell"].sum() / n.sum() * 1e4
        )
        for variant in ("B", "C"):
            expected = (variants[variant]["p"][..., mask] * n).sum(axis=-1).mean()
            assert table.loc[race, f"true_per10k_{variant}"] == pytest.approx(
                expected / n.sum() * 1e4
            )
    result = script.load_variant("C")
    n = cells.N_cell.to_numpy()
    assert result["natural"] == pytest.approx(
        (variants["C"]["theta"] * n).sum(axis=-1).mean()
    )
    for age in range(len(AGE_LEVELS)):
        mask = cells.age_idx.to_numpy() == age
        expected = (variants["C"]["p"][..., mask] * n[mask]).sum(axis=-1)
        natural = (variants["C"]["theta"][..., mask] * n[mask]).sum(axis=-1)
        assert result["age_reduction"][age] == pytest.approx(
            (1 - expected / natural).mean()
        )


def test_previous_model_figure_labels_the_years_in_the_database(monkeypatch, tmp_path):
    script = load_script("previous_model_yearly")
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    saved = _captured_figures(script, monkeypatch)
    database = tmp_path / "births.db"
    with duckdb.connect(str(database)) as con:
        con.execute(
            "CREATE TABLE us_births AS SELECT 2017 + i % 4 AS year, i % 8 = 0 AS down_ind"
            " FROM range(4000) t(i)"
        )
        con.execute(
            "CREATE TABLE prevalence_year AS"
            " SELECT 2017 + i AS year, 0.5 AS p_ds_lb_wt FROM range(4) t(i)"
        )
        con.execute(
            "CREATE TABLE reduction_rate_year AS"
            " SELECT 2017 + i AS year, 0.3 AS reduction FROM range(4) t(i)"
        )
    assert script.main(["--duckdb-path", str(database)]) == 0
    axis, table = saved["previous_model_ds_by_year"]
    assert "2017\N{EN DASH}2020" in axis.get_title()
    assert table["est_ds_livebirths"].tolist() == [500.0] * 4


def test_fixed_benchmarks_are_not_compared_with_other_years(
    saved_variants, monkeypatch
):
    script = load_script("totals_triangulation")
    _, variants = saved_variants
    config = variants["C"]["run"] / "config.json"
    payload = json.loads(config.read_text())
    config.write_text(json.dumps(payload | {"year_range": [2016, 2023]}))
    assert script.total_true("B") > 0
    with pytest.raises(SystemExit, match="The fixed counts are for 2016-2024"):
        script.total_true("C")
