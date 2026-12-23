# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Simulation-based calibration of the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).

These tests cover the prior draws, the ranks, the summaries and the script.
They run no MCMC. Prior draws stand in for a posterior where a fit is needed.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from scipy import stats

from dspopulations_us_birth_certificates.intervals import (
    equal_tail_interval,
)
from dspopulations_us_birth_certificates.selection.config import (
    selection_run_config,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    StateRatioPriors,
    StateRatioSpecification,
    build_state_ratio_model,
    expected_counts,
    simulate_state_ratio,
    state_ratio_design,
)
from dspopulations_us_birth_certificates.selection.state_ratio_calibration import (
    DEFAULT_RANK_DRAWS,
    SCALAR_LABEL,
    CalibrationTask,
    _posterior,
    _targets,
    calibration_summaries,
    default_bins,
    draw_prior,
    rank_bins,
    rank_histogram,
    rank_table,
    run_simulation,
    simulation_seeds,
    summarise_quantities,
    summarise_variables,
    true_values,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    load_state_ratio_inputs,
)

from .script_loading import load_script
from .test_state_ratio_checks import _prior_as_posterior
from .test_state_ratio_data import STATES, synthetic_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
# Shared terms, two effects of each kind, two extra spreads, three national
# ratios, the annual change, national prevalence and three values per state.
SYNTHETIC_QUANTITIES = 8 + 2 + 2 + 2 + 3 + 1 + 1 + 3 * len(STATES)
# The tracked design has 51 states and three case-finding contrasts.
TRACKED_QUANTITIES = 8 + 2 + 3 + 2 + 3 + 1 + 1 + 3 * 51


def _config():
    return selection_run_config("reporting", random_seed=3)


# --------------------------------------------------------------------------- #
# Prior draws and true values
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module", params=["centred", "non_centred"])
def model_prior(request):
    """Prior draws from the PyMC model, in each level form, as a posterior."""
    inputs = synthetic_inputs()
    spec = StateRatioSpecification(level_form=request.param)
    with build_state_ratio_model(inputs, spec):
        prior = pm.sample_prior_predictive(draws=1000, random_seed=11)["prior"]
    return inputs, xr.DataTree.from_dict({"posterior": prior.to_dataset()})


def _prior_p_values(model_prior, priors: StateRatioPriors, draws: int) -> pd.Series:
    """Compare NumPy prior draws with the model's prior draws, by quantity.

    The model always has the default priors. The NumPy draws use ``priors``.
    Each value is the p-value of a two-sample Kolmogorov-Smirnov test.
    """
    inputs, idata = model_prior
    spec = StateRatioSpecification(priors=priors)
    design = state_ratio_design(inputs, spec)
    targets = [
        _targets(
            inputs, draw_prior(inputs, spec, seed=seed, design=design), spec, design
        )
        for seed in range(draws)
    ]
    numpy_draws = np.stack(
        [np.concatenate([target.truth for target in row]) for row in targets]
    )
    model_draws = np.concatenate(
        [
            _posterior(idata, target).reshape((-1, len(target.labels)))
            for target in targets[0]
        ],
        axis=1,
    )
    names = [
        (target.variable, label) for target in targets[0] for label in target.labels
    ]
    assert numpy_draws.shape[1] == model_draws.shape[1] == len(names)
    return pd.Series(
        [
            stats.ks_2samp(numpy_draws[:, column], model_draws[:, column]).pvalue
            for column in range(len(names))
        ],
        index=pd.MultiIndex.from_tuples(names),
    )


def test_prior_draws_follow_the_model_priors(model_prior) -> None:
    # The NumPy code and the PyMC model each draw every quantity from the
    # priors. The two sets of draws should have the same distribution.
    # Both level forms must give the same prior.
    p_values = _prior_p_values(model_prior, StateRatioPriors(), 1000)
    assert len(p_values) == SYNTHETIC_QUANTITIES
    assert p_values.min() > 1e-4, p_values.nsmallest(3)


@pytest.mark.slow
def test_prior_draws_follow_the_model_priors_on_the_tracked_design() -> None:
    # The tracked design has more states and contrasts than the synthetic
    # one, and more draws detect smaller differences.
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    with build_state_ratio_model(inputs, StateRatioSpecification()):
        prior = pm.sample_prior_predictive(draws=4000, random_seed=11)["prior"]
    idata = xr.DataTree.from_dict({"posterior": prior.to_dataset()})
    p_values = _prior_p_values((inputs, idata), StateRatioPriors(), 4000)
    assert len(p_values) == TRACKED_QUANTITIES
    assert p_values.min() > 1e-4, p_values.nsmallest(3)


def test_the_prior_comparison_detects_a_different_prior(model_prior) -> None:
    # The same comparison must fail when one prior scale differs.
    p_values = _prior_p_values(
        model_prior, StateRatioPriors(ratio_state_sigma=0.3), 400
    )
    assert p_values["ratio_log_level_state_sd", SCALAR_LABEL] < 1e-6
    assert p_values["prevalence_log_level_state_sd", SCALAR_LABEL] > 1e-4


def test_a_design_built_once_gives_the_same_simulation() -> None:
    # The calibration builds the design from the real inputs and reuses it for
    # the simulated ones. Only the hidden cells differ between the two.
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    spec = StateRatioSpecification()
    design = state_ratio_design(inputs, spec)
    draw = draw_prior(inputs, spec, seed=3)
    reused = draw_prior(inputs, spec, seed=3, design=design)
    assert draw.shared == reused.shared
    simulated = simulate_state_ratio(inputs, draw.truth, spec, seed=4)
    again = simulate_state_ratio(inputs, draw.truth, spec, seed=4, design=design)
    pd.testing.assert_frame_equal(simulated.cells, again.cells)
    pd.testing.assert_frame_equal(simulated.windows, again.windows)
    assert not simulated.cells["hidden"].equals(inputs.cells["hidden"])
    own = _targets(simulated, draw, spec)
    shared = _targets(simulated, draw, spec, design)
    assert [target.variable for target in own] == [target.variable for target in shared]
    for one, other in zip(own, shared, strict=True):
        np.testing.assert_array_equal(one.truth, other.truth)


def test_prior_draw_follows_the_specification() -> None:
    inputs = synthetic_inputs()
    default = draw_prior(inputs, seed=1)
    assert set(default.shared) == {
        "prevalence_log_level",
        "prevalence_log_level_state_sd",
        "ratio_log_level",
        "ratio_log_level_state_sd",
        "prevalence_trend",
        "prevalence_trend_state_sd",
        "ratio_trend",
        "ratio_trend_state_sd",
    }
    # One effect for each programme type in the windows, bar the reference.
    assert set(default.truth.outcome_effect) == {"live_births", "terminations"}
    assert set(default.truth.case_finding_effect) == {
        "mixed",
        "passive_with_confirmation",
    }
    assert default.truth.surveillance_extra_cv > 0
    assert default.truth.certificate_extra_cv > 0
    assert np.shape(default.truth.ratio_log_level) == (len(STATES),)
    again = draw_prior(inputs, seed=1)
    np.testing.assert_array_equal(again.truth.ratio_trend, default.truth.ratio_trend)
    assert again.shared == default.shared

    constant = StateRatioSpecification(ratio_trend=False)
    draw = draw_prior(inputs, constant, seed=1)
    assert "ratio_trend" not in draw.shared
    assert not np.any(draw.truth.ratio_trend)
    assert "ratio_state_trend" not in set(true_values(inputs, draw, constant).variable)

    poisson = StateRatioSpecification(likelihood="poisson")
    draw = draw_prior(inputs, poisson, seed=1)
    assert draw.truth.surveillance_extra_cv == 0
    assert draw.truth.certificate_extra_cv == 0
    assert "certificate_extra_cv" not in set(
        true_values(inputs, draw, poisson).variable
    )


def test_true_values_cover_shared_national_and_state_quantities() -> None:
    inputs = synthetic_inputs()
    draw = draw_prior(inputs, seed=3)
    table = true_values(inputs, draw)
    assert len(table) == SYNTHETIC_QUANTITIES
    assert not table.duplicated(["variable", "label"]).any()
    by_variable = {name: frame for name, frame in table.groupby("variable")}

    level = by_variable["ratio_log_level"].iloc[0]
    assert (level["label"], level["group"]) == (SCALAR_LABEL, "shared")
    assert level["truth"] == draw.shared["ratio_log_level"]
    effects = by_variable["outcome_effect"].set_index("label")["truth"]
    assert effects.to_dict() == dict(draw.truth.outcome_effect)

    # National ratios for the first, the reference and the last year.
    expected = expected_counts(inputs, draw.truth)
    national = by_variable["national_ratio"]
    assert list(national["label"]) == ["2016", "2020", "2024"]
    np.testing.assert_allclose(national["truth"], expected["national_ratio"][[0, 4, 8]])
    change = by_variable["national_ratio_annual_change"]["truth"].iloc[0]
    ratios = expected["national_ratio"]
    assert change == pytest.approx((ratios[-1] / ratios[0]) ** (1 / 8) - 1)
    assert list(by_variable["national_surveillance_prevalence"]["label"]) == ["2020"]

    # State quantities are for the reference year, where the trends are zero.
    ratio = by_variable["ratio"]
    assert list(ratio["label"]) == list(STATES)
    assert list(ratio["group"]) == ["programme"] * 3 + ["no programme"]
    np.testing.assert_allclose(ratio["truth"], np.exp(draw.truth.ratio_log_level))
    np.testing.assert_allclose(
        by_variable["surveillance_prevalence"]["truth"],
        np.exp(draw.truth.prevalence_log_level),
    )
    np.testing.assert_allclose(
        by_variable["ratio_state_trend"]["truth"], draw.truth.ratio_trend
    )


# --------------------------------------------------------------------------- #
# Ranks
# --------------------------------------------------------------------------- #


def test_ranks_count_the_kept_draws_below_the_true_value() -> None:
    inputs = synthetic_inputs()
    spec = StateRatioSpecification()
    draw = draw_prior(inputs, spec, seed=5)
    # Two chains of twenty draws.
    idata = _prior_as_posterior(build_state_ratio_model(inputs, spec), _config())
    table = rank_table(idata, inputs, draw, spec, rank_draws=40)
    assert len(table) == SYNTHETIC_QUANTITIES
    assert set(table["rank_draws"]) == {40}

    values = np.asarray(idata["posterior"]["ratio_log_level"].values)
    truth = draw.shared["ratio_log_level"]
    row = table.loc[table.variable == "ratio_log_level"].iloc[0]
    assert row["truth"] == truth
    assert row["rank"] == (values < truth).sum()
    assert row["posterior_mean"] == pytest.approx(values.mean())
    for prob, name in ((0.5, "50"), (0.89, "89")):
        lower, upper = equal_tail_interval(values.reshape(-1), prob=prob)
        assert row[f"lower_{name}"] == pytest.approx(lower)
        assert row[f"upper_{name}"] == pytest.approx(upper)
        assert row[f"covered_{name}"] == (lower <= truth <= upper)

    # A state quantity is read at the reference year.
    ratio = np.asarray(idata["posterior"]["ratio"].sel(certificate_year=2020).values)
    rows = table.loc[table.variable == "ratio"]
    np.testing.assert_array_equal(
        rows["rank"],
        (ratio.reshape((-1, len(STATES))) < np.exp(draw.truth.ratio_log_level)).sum(
            axis=0
        ),
    )
    # Three national ratios, in the order of the true values.
    national = np.asarray(
        idata["posterior"]["national_ratio"]
        .sel(certificate_year=[2016, 2020, 2024])
        .values
    )
    rows = table.loc[table.variable == "national_ratio"]
    np.testing.assert_array_equal(
        rows["rank"],
        (national.reshape((-1, 3)) < rows["truth"].to_numpy()).sum(axis=0),
    )

    # Ten kept draws are every fourth draw of each chain.
    thinned = rank_table(idata, inputs, draw, spec, rank_draws=10)
    row = thinned.loc[thinned.variable == "ratio_log_level"].iloc[0]
    assert row["rank_draws"] == 10
    assert row["rank"] == (values[:, 3::4] < truth).sum()
    # The intervals still use every draw.
    assert row["lower_89"] == pytest.approx(
        table.loc[table.variable == "ratio_log_level", "lower_89"].iloc[0]
    )

    for rank_draws in (1, 100):
        with pytest.raises(ValueError, match="rank_draws"):
            rank_table(idata, inputs, draw, spec, rank_draws=rank_draws)


def test_rank_bins_count_the_chance_of_each_bin() -> None:
    binned, chance = rank_bins([0, 100, 200], 200, 20)
    assert list(binned) == [0, 9, 19]
    assert chance.sum() == pytest.approx(1.0)
    # 201 possible ranks do not divide evenly into 20 bins.
    assert sorted(np.round(chance * 201).astype(int)) == [10] * 19 + [11]
    _, even = rank_bins(range(400), 399, 20)
    np.testing.assert_allclose(even, 0.05)
    for bins in (1, 7):
        with pytest.raises(ValueError, match="bins"):
            rank_bins([0], 5, bins)
    assert [default_bins(n) for n in (3, 12, 80, 200, 1000)] == [2, 2, 16, 20, 20]


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #

RANK_DRAWS = 199


def _rank_frame(variable: str, label: str, group: str, rank) -> pd.DataFrame:
    """Ranks of one quantity, with coverage that follows from each rank."""
    rank = np.asarray(rank, dtype=int)
    fraction = (rank + 0.5) / (RANK_DRAWS + 1)
    return pd.DataFrame(
        {
            "simulation": np.arange(len(rank)),
            "variable": variable,
            "label": label,
            "group": group,
            "rank": rank,
            "rank_draws": RANK_DRAWS,
            "covered_50": (fraction > 0.25) & (fraction < 0.75),
            "covered_89": (fraction > 0.055) & (fraction < 0.945),
        }
    )


def _example_ranks(simulations: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    tails = np.where(
        rng.random(simulations) < 0.5,
        rng.integers(0, 20, simulations),
        rng.integers(180, 200, simulations),
    )
    return pd.concat(
        [
            _rank_frame("even", "value", "shared", rng.integers(0, 200, simulations)),
            _rank_frame("high", "value", "shared", rng.integers(100, 200, simulations)),
            _rank_frame("tails", "value", "shared", tails),
        ],
        ignore_index=True,
    )


def test_quantity_summary_tells_even_ranks_from_uneven_ranks() -> None:
    quantities = summarise_quantities(_example_ranks()).set_index("variable")
    assert list(quantities["simulations"]) == [400] * 3
    assert list(quantities["bins"]) == [20] * 3

    even = quantities.loc["even"]
    assert even["p_value"] > 0.01
    assert abs(even["mean_rank_z"]) < 3 and abs(even["rank_spread_z"]) < 3
    assert even["coverage_89"] == pytest.approx(0.89, abs=0.05)
    assert abs(even["coverage_89_z"]) < 3
    assert even["coverage_50"] == pytest.approx(0.5, abs=0.08)

    # True values that rank high: the posterior sat too low.
    high = quantities.loc["high"]
    assert high["p_value"] < 1e-6
    assert high["mean_rank_fraction"] == pytest.approx(0.75, abs=0.02)
    assert high["mean_rank_z"] > 10

    # True values in both tails: intervals that are too narrow.
    tails = quantities.loc["tails"]
    assert tails["p_value"] < 1e-6
    assert abs(tails["mean_rank_z"]) < 3
    assert tails["rank_spread_ratio"] > 2 and tails["rank_spread_z"] > 10
    assert tails["coverage_89"] < 0.6 and tails["coverage_89_z"] < -10


def test_quantity_summary_needs_enough_simulations_for_a_test() -> None:
    few = summarise_quantities(_example_ranks(8))
    assert list(few["bins"]) == [2] * 3
    assert few["p_value"].isna().all() and few["chi_square"].isna().all()
    assert few["mean_rank_fraction"].notna().all()
    # Ten simulations allow two bins of five.
    assert summarise_quantities(_example_ranks(10))["p_value"].notna().all()

    ranks = _example_ranks(20)
    with pytest.raises(ValueError, match="more than one rank"):
        summarise_quantities(pd.concat([ranks, ranks.iloc[:1]]))
    mixed = ranks.copy()
    mixed.loc[0, "rank_draws"] = 99
    with pytest.raises(ValueError, match="same number of draws"):
        summarise_quantities(mixed)


def test_variable_summary_pools_quantities_by_simulation() -> None:
    covered = {"AA": [True, True, True, False], "BB": [True, False, True, False]}
    ranks = pd.concat(
        [
            _rank_frame("ratio", label, "programme", [10, 60, 120, 190]).assign(
                covered_89=flags
            )
            for label, flags in covered.items()
        ],
        ignore_index=True,
    )
    quantities = summarise_quantities(ranks)
    row = summarise_variables(ranks, quantities).iloc[0]
    assert (row["variable"], row["group"]) == ("ratio", "programme")
    assert (row["quantities"], row["simulations"]) == (2, 4)
    # Shares of 1, 0.5, 1 and 0 over the four simulations.
    shares = np.array([1.0, 0.5, 1.0, 0.0])
    assert row["coverage_89"] == pytest.approx(shares.mean())
    assert row["coverage_89_se"] == pytest.approx(shares.std(ddof=1) / 2)
    # Four simulations are too few for a test of even ranks.
    assert (row["tested"], row["flagged"]) == (0, 0)
    assert np.isnan(row["min_p_value"])

    example = _example_ranks()
    variables = summarise_variables(example, summarise_quantities(example)).set_index(
        "variable"
    )
    assert list(variables["tested"]) == [1, 1, 1]
    assert variables["flagged"].to_dict() == {"even": 0, "high": 1, "tails": 1}
    assert variables.loc["high", "mean_rank_fraction"] == pytest.approx(0.75, abs=0.02)
    assert variables.loc["tails", "rank_spread_ratio"] > 2


def test_rank_histogram_counts_every_rank() -> None:
    histogram = rank_histogram(_example_ranks())
    assert len(histogram) == 3 * 20
    totals = histogram.groupby("variable")[["count", "expected"]].sum()
    np.testing.assert_allclose(totals.to_numpy(), 400.0)
    high = histogram.loc[histogram.variable == "high"]
    assert high.loc[high["bin"] < 10, "count"].sum() == 0
    assert len(rank_histogram(_example_ranks(), bins=4)) == 3 * 4


def test_summaries_cover_every_fit_and_the_fits_that_passed() -> None:
    ranks = _example_ranks(40)
    simulations = pd.DataFrame(
        {"simulation": np.arange(40), "validation": ["passed", "failed"] * 20}
    )
    tables = calibration_summaries(ranks, simulations)
    assert set(tables) == {"quantities", "variables", "rank_histogram"}
    for table in tables.values():
        assert list(dict.fromkeys(table["fits"])) == ["all", "passed validation"]
    counts = tables["quantities"].groupby("fits")["simulations"].first()
    assert counts.to_dict() == {"all": 40, "passed validation": 20}
    # With no fit or every fit passing, the second set would repeat or be empty.
    for status in ("passed", "failed"):
        tables = calibration_summaries(ranks, simulations.assign(validation=status))
        assert set(tables["variables"]["fits"]) == {"all"}


# --------------------------------------------------------------------------- #
# One simulation and the script
# --------------------------------------------------------------------------- #


def test_run_simulation_is_repeatable_and_keeps_a_failed_fit() -> None:
    task = CalibrationTask(
        inputs=synthetic_inputs(),
        specification=StateRatioSpecification(),
        run_config=_config(),
        seed=47,
        simulation=2,
        sampler=_prior_as_posterior,
        rank_draws=40,
    )
    row, ranks = run_simulation(task)
    seeds = simulation_seeds(47, 2)
    assert (row["prior_seed"], row["data_seed"], row["sampler_seed"]) == seeds
    assert len(set(seeds)) == 3
    assert simulation_seeds(47, 3) != seeds != simulation_seeds(48, 2)
    # Forty prior draws cannot pass the effective sample size threshold. The
    # ranks stay in the results.
    assert row["simulation"] == 2 and row["validation"] == "failed"
    assert len(ranks) == SYNTHETIC_QUANTITIES and set(ranks["simulation"]) == {2}
    cells = 4 * 9
    assert 0 <= row["certificate_cells_hidden"] <= cells
    assert 0 <= row["certificate_cells_zero"] <= cells
    assert row["surveillance_cases"] >= 0 and row["certificate_cases"] >= 0

    _, again = run_simulation(task)
    pd.testing.assert_frame_equal(ranks, again)
    _, other = run_simulation(replace(task, simulation=3))
    assert not np.allclose(ranks["truth"], other["truth"])


def test_a_task_checks_its_settings_before_any_fit() -> None:
    task = CalibrationTask(
        inputs=synthetic_inputs(),
        specification=StateRatioSpecification(),
        run_config=_config(),
        seed=47,
        simulation=0,
        sampler=_prior_as_posterior,
    )
    # The simulator draws independent window counts, which the normal
    # surveillance likelihood does not assume.
    normal = StateRatioSpecification(surveillance_likelihood="normal")
    with pytest.raises(ValueError, match="surveillance_likelihood='count'"):
        replace(task, specification=normal)
    # Four chains of 1,500 draws keep between 4 and 6,000 draws.
    for rank_draws in (3, 6004):
        with pytest.raises(ValueError, match="rank_draws"):
            replace(task, rank_draws=rank_draws)
    assert replace(task, rank_draws=4).rank_draws == 4


def test_script_reads_its_options() -> None:
    script = load_script("check_state_ratio_calibration")
    ns = script.parse_args([])
    assert (ns.simulations, ns.first_simulation, ns.jobs) == (200, 0, 1)
    assert ns.rank_draws == DEFAULT_RANK_DRAWS
    assert ns.level_form == "non_centred"
    assert script.parse_args(["--level-form", "centred"]).level_form == "centred"
    assert script.parse_args(["--jobs", "4"]).jobs == 4
    for bad in (
        ["--simulations", "0"],
        ["--jobs", "0"],
        ["--rank-draws", "0"],
        ["--first-simulation", "-1"],
    ):
        with pytest.raises(SystemExit):
            script.parse_args(bad)


def test_script_writes_ranks_and_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("check_state_ratio_calibration")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample_posterior", _prior_as_posterior)
    out = tmp_path / "calibration"
    code = script.main(
        [
            "--simulations",
            "3",
            "--first-simulation",
            "5",
            "--rank-draws",
            "40",
            "--level-form",
            "centred",
            "--output-dir",
            str(out),
        ]
    )
    # Forty prior draws cannot pass the effective sample size threshold.
    assert code == 2
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status == {
        "status": "failed",
        "scope": "numerical validation of each fit",
        "fits": 3,
        "fits_failed_validation": [5, 6, 7],
    }
    simulations = pd.read_csv(out / "simulations.csv")
    assert list(simulations["simulation"]) == [5, 6, 7]
    assert simulations["prior_seed"].nunique() == 3
    assert set(simulations["validation"]) == {"failed"}

    ranks = pd.read_csv(out / "ranks.csv")
    assert len(ranks) == 3 * TRACKED_QUANTITIES
    assert set(ranks["rank_draws"]) == {40}
    assert ranks["rank"].between(0, 40).all()
    assert ranks["label"].notna().all()
    states = ranks.loc[ranks.variable == "ratio"]
    assert states.groupby("group")["label"].nunique().to_dict() == {
        "no programme": 15,
        "programme": 36,
    }

    quantities = pd.read_csv(out / "quantities.csv")
    assert len(quantities) == TRACKED_QUANTITIES
    assert set(quantities["fits"]) == {"all"}
    assert (quantities["simulations"] == 3).all()
    # Three simulations are too few for a test of even ranks.
    assert quantities["p_value"].isna().all()
    variables = pd.read_csv(out / "variables.csv")
    assert len(variables) == 12 + 3 + 3 * 2
    assert variables["quantities"].sum() == TRACKED_QUANTITIES
    histogram = pd.read_csv(out / "rank_histogram.csv")
    assert histogram["count"].sum() == len(ranks)

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert (config["simulations"], config["first_simulation"]) == (3, 5)
    assert config["rank_draws"] == 40
    assert config["state_quantities_year"] == 2020
    assert config["design"]["programmes"] == 36
    assert config["model_name"] == "SSR001"
    assert config["level_form"] == "centred"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert "ranks.csv" in manifest["artefact_sha256"]
    assert (
        "src/dspopulations_us_birth_certificates/selection/state_ratio_calibration.py"
        in manifest["source_sha256"]
    )
    assert not list(out.rglob("*.nc"))


def test_script_stops_before_any_fit_when_rank_draws_cannot_be_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("check_state_ratio_calibration")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)

    def no_fit(model, config):
        raise AssertionError("no fit should run")

    monkeypatch.setattr(script, "sample_posterior", no_fit)
    out = tmp_path / "calibration"
    # Two kept draws cannot cover the profile's four chains.
    with pytest.raises(ValueError, match="rank_draws"):
        script.main(["--rank-draws", "2", "--output-dir", str(out)])
    assert not out.exists()


def test_script_keeps_finished_simulations_when_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("check_state_ratio_calibration")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample_posterior", _prior_as_posterior)
    real = script.run_simulation

    def fails_on_the_last(task):
        if task.simulation == 7:
            raise RuntimeError("the sampler failed")
        return real(task)

    monkeypatch.setattr(script, "run_simulation", fails_on_the_last)
    out = tmp_path / "calibration"
    with pytest.raises(RuntimeError, match="the sampler failed"):
        script.main(
            [
                "--simulations",
                "3",
                "--first-simulation",
                "5",
                "--rank-draws",
                "40",
                "--output-dir",
                str(out),
            ]
        )
    simulations = pd.read_csv(out / "simulations.csv")
    assert list(simulations["simulation"]) == [5, 6]
    assert set(pd.read_csv(out / "ranks.csv")["simulation"]) == {5, 6}
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "unfinished"
    assert "the sampler failed" in status["error"]
    assert not (out / "manifest.json").exists()
