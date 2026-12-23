# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).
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

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.selection.fit_validation import (
    DSP_FOCAL_NAMES,
    validate_fit,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    STATE_RATIO_FOCAL_NAMES,
    StateRatioPriors,
    StateRatioSpecification,
    StateRatioTruth,
    build_state_ratio_model,
    draw_state_ratio_truth,
    expected_counts,
    hidden_range_draws,
    parameter_table,
    prior_range_table,
    simulate_shared_year_windows,
    simulate_state_ratio,
    state_ratio_point,
    state_ratio_tables,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    StateRatioRules,
    window_weights,
)

from .script_loading import load_script
from .test_state_ratio_data import (
    OTHER_RELEASE,
    STATES,
    shared_year_inputs,
    synthetic_inputs,
    synthetic_profiles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MEANS = (
    "surveillance_expected",
    "certificate_expected",
    "national_ratio",
    "national_surveillance_prevalence",
    "ratio",
    "surveillance_prevalence",
)


def _truth(inputs, **changes) -> StateRatioTruth:
    return draw_state_ratio_truth(inputs, seed=5, **changes)


def _evaluate(model, point: dict, names) -> list[np.ndarray]:
    """Evaluate named model quantities at natural-scale parameter values."""
    variables = [model[name] for name in point]
    function = model.compile_fn(
        [model[name] for name in names],
        inputs=variables,
        point_fn=False,
        on_unused_input="ignore",
    )
    return function(*[np.asarray(point[name], dtype=float) for name in point])


def _surveillance_logp(model, point: dict) -> float:
    """Log likelihood of the surveillance totals at natural-scale values."""
    transformed = model.initial_point()
    for name, value in point.items():
        key = name if name in transformed else f"{name}_log__"
        transformed[key] = np.asarray(
            np.log(value) if key.endswith("_log__") else value, dtype=float
        )
    return float(model.compile_logp(vars=[model["surveillance_cases"]])(transformed))


def _posterior_from_prior(model, draws: int = 40) -> xr.DataTree:
    """Prior draws laid out as a posterior, to exercise tables without MCMC."""
    with model:
        prior = pm.sample_prior_predictive(draws=draws, random_seed=3)
    return xr.DataTree.from_dict(
        {
            "posterior": prior["prior"].to_dataset(),
            "prior": prior["prior"].to_dataset(),
        }
    )


@pytest.mark.parametrize("keep_changed", [False, True])
def test_model_means_match_numpy_at_known_parameters(keep_changed: bool) -> None:
    profiles = synthetic_profiles()
    if keep_changed:
        # BB's two windows then have different programme types.
        profiles.loc[
            (profiles.geography_code == "BB")
            & (profiles.source_id == "nbdpn_2019_supplement_pdf"),
            "ascertainment",
        ] = "mixed"
    inputs = synthetic_inputs(
        StateRatioRules(keep_changed_definitions=keep_changed), profiles=profiles
    )
    truth = _truth(inputs)
    model = build_state_ratio_model(inputs)
    expected = expected_counts(inputs, truth)
    values = _evaluate(model, state_ratio_point(inputs, truth), MEANS)
    for name, value in zip(MEANS, values, strict=True):
        np.testing.assert_allclose(value, expected[name], rtol=1e-10, err_msg=name)
    # A window mean uses the window's own type, and the national ratio is
    # births-weighted over states.
    births = inputs.births_by_state_year
    prevalence = expected["surveillance_prevalence"][:, 4:]
    np.testing.assert_allclose(
        expected["national_ratio"],
        (births * prevalence * expected["ratio"]).sum(axis=0)
        / (births * prevalence).sum(axis=0),
    )


def test_both_level_forms_give_the_same_model() -> None:
    # The forms change the variables the sampler moves. At the same parameter
    # values they give the same means and the same likelihood.
    inputs = synthetic_inputs()
    truth = _truth(inputs, surveillance_extra_cv=0.07)
    centred = StateRatioSpecification(level_form="centred")
    non_centred = StateRatioSpecification()
    assert centred.to_dict()["level_form"] == "centred"
    assert non_centred.to_dict()["level_form"] == "non_centred"
    models = {
        spec.level_form: build_state_ratio_model(inputs, spec)
        for spec in (centred, non_centred)
    }
    points = {
        spec.level_form: state_ratio_point(inputs, truth, spec)
        for spec in (centred, non_centred)
    }
    free = {name: {v.name for v in model.free_RVs} for name, model in models.items()}
    assert {"programme_log_prevalence", "certificate_log_prevalence"} <= free["centred"]
    assert (
        not {"programme_log_prevalence", "certificate_log_prevalence"}
        & free["non_centred"]
    )
    assert "ratio_log_level_state_raw" in free["non_centred"]
    assert models["non_centred"]["prevalence_log_level_state_raw"].eval().shape == (
        len(inputs.states),
    )
    expected = expected_counts(inputs, truth)
    for form in ("centred", "non_centred"):
        values = _evaluate(models[form], points[form], MEANS)
        for name, value in zip(MEANS, values, strict=True):
            np.testing.assert_allclose(
                value, expected[name], rtol=1e-10, err_msg=f"{form} {name}"
            )
    np.testing.assert_allclose(
        _surveillance_logp(models["centred"], points["centred"]),
        _surveillance_logp(models["non_centred"], points["non_centred"]),
        rtol=1e-10,
    )
    with pytest.raises(ValueError, match="level_form"):
        StateRatioSpecification(level_form="partial")  # ty: ignore[invalid-argument-type]
        # The test passes an invalid value on purpose.


@pytest.mark.parametrize("likelihood", ["negative_binomial", "poisson"])
def test_hidden_cell_contributes_the_chance_of_one_to_nine(likelihood: str) -> None:
    inputs = synthetic_inputs()
    spec = StateRatioSpecification(likelihood=likelihood)  # ty: ignore[invalid-argument-type]
    # ``likelihood`` is one of the two valid literals; parametrize types it as str.
    truth = _truth(inputs, typical_ratio=0.05, certificate_extra_cv=0.3)
    model = build_state_ratio_model(inputs, spec)
    assert not model.potentials
    point = state_ratio_point(inputs, truth, spec)
    chance, expected = _evaluate(
        model, point, ("certificate_hidden_probability", "certificate_expected")
    )
    mean = expected[inputs.cells["hidden"].to_numpy()]
    values = np.arange(1, 10)
    if likelihood == "poisson":
        reference = stats.poisson.pmf(values, mean[:, None]).sum(axis=1)
        assert "certificate_extra_cv" not in model.named_vars
    else:
        size = 1 / (0.3**2 + 1e-10)
        reference = stats.nbinom.pmf(values, size, size / (size + mean[:, None])).sum(
            axis=1
        )
    np.testing.assert_allclose(chance, reference, rtol=1e-8)

    # The observed indicator adds exactly log(chance) to the log likelihood.
    transformed = model.initial_point()
    for name, value in point.items():
        key = name if name in transformed else f"{name}_log__"
        transformed[key] = np.asarray(
            np.log(value) if key.endswith("_log__") else value, dtype=float
        )
    logp = model.compile_logp(vars=[model["certificate_hidden"]])(transformed)
    np.testing.assert_allclose(logp, np.log(reference).sum(), rtol=1e-8)


@pytest.mark.parametrize("likelihood", ["negative_binomial", "poisson"])
def test_normal_likelihood_correlates_totals_that_share_years(likelihood: str) -> None:
    inputs = shared_year_inputs()
    spec = StateRatioSpecification(
        likelihood=likelihood,  # ty: ignore[invalid-argument-type]
        # ``likelihood`` is one of the two valid literals; parametrize types it as str.
        surveillance_likelihood="normal",
    )
    truth = _truth(inputs, surveillance_extra_cv=0.08)
    model = build_state_ratio_model(inputs, spec)
    assert not model.potentials
    mean = expected_counts(inputs, truth, spec)["surveillance_expected"]
    extra = (0.08**2 + 1e-10) * mean**2 if likelihood == "negative_binomial" else 0.0
    spread = np.sqrt(mean + extra)
    cases = inputs.windows["cases"].to_numpy(dtype=float)
    reference = stats.multivariate_normal(
        mean, np.outer(spread, spread) * inputs.window_correlation
    ).logpdf(cases)
    logp = _surveillance_logp(model, state_ratio_point(inputs, truth, spec))
    np.testing.assert_allclose(logp, reference, rtol=1e-9)
    # The correlation matters: independent totals give another value.
    independent = stats.norm(mean, spread).logpdf(cases).sum()
    assert abs(reference - independent) > 0.01


def test_normal_likelihood_without_shared_years_treats_totals_as_independent() -> None:
    inputs = synthetic_inputs()
    spec = StateRatioSpecification(surveillance_likelihood="normal")
    truth = _truth(inputs, surveillance_extra_cv=0.05)
    mean = expected_counts(inputs, truth, spec)["surveillance_expected"]
    spread = np.sqrt(mean + (0.05**2 + 1e-10) * mean**2)
    reference = stats.norm(mean, spread).logpdf(inputs.windows["cases"]).sum()
    logp = _surveillance_logp(
        build_state_ratio_model(inputs, spec), state_ratio_point(inputs, truth, spec)
    )
    np.testing.assert_allclose(logp, reference, rtol=1e-9)
    assert spec.to_dict()["surveillance_likelihood"] == "normal"
    assert StateRatioSpecification().to_dict()["surveillance_likelihood"] == "count"


def test_windows_that_share_years_need_the_normal_likelihood() -> None:
    inputs = shared_year_inputs()
    with pytest.raises(ValueError, match="share years"):
        build_state_ratio_model(inputs)
    with pytest.raises(ValueError, match="surveillance_likelihood"):
        StateRatioSpecification(surveillance_likelihood="lognormal")  # ty: ignore[invalid-argument-type]
        # The invalid value is the point of this test.

    # Three windows of which one covers the years of the other two: their
    # totals are tied exactly, so no correlation matrix describes them.
    windows = inputs.windows.loc[inputs.windows.geography_code == "AA"].copy()
    windows["period_start"] = [2012, 2012, 2015]
    windows["period_end"] = [2016, 2014, 2016]
    weights, _ = window_weights(windows, inputs.cells, inputs.years, "equal")
    tied = replace(inputs, windows=windows, window_weights=weights)
    with pytest.raises(ValueError, match="not positive definite"):
        build_state_ratio_model(
            tied, StateRatioSpecification(surveillance_likelihood="normal")
        )


def test_shared_year_simulation_sums_one_count_per_year() -> None:
    inputs = shared_year_inputs()
    spec = StateRatioSpecification(surveillance_likelihood="normal")
    truth = _truth(inputs, surveillance_extra_cv=0.05)
    simulated = simulate_shared_year_windows(inputs, truth, spec, seed=4)
    again = simulate_shared_year_windows(inputs, truth, seed=4)
    pd.testing.assert_frame_equal(simulated.windows, again.windows)
    # The certificate counts are those of the independent simulator.
    pd.testing.assert_frame_equal(
        simulated.cells, simulate_state_ratio(inputs, truth, spec, seed=4).cells
    )
    # AA's windows hold 200,000 births over five years in the source, so the
    # simulated design gives every year 40,000.
    aa = simulated.windows.loc[simulated.windows.geography_code == "AA"]
    assert list(aa["live_births"]) == [200_000, 200_000, 200_000]
    assert set(simulated.windows["weighting"]) == {"equal"}
    np.testing.assert_allclose(simulated.window_weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(simulated.window_weights[0, :5], 0.2)
    assert list(simulated.windows[["period_start", "period_end"]].iloc[1]) == [
        2014,
        2018,
    ]

    # Totals that share three of five years correlate at about 0.6. Totals
    # that share none do not.
    totals = np.array(
        [
            simulate_shared_year_windows(inputs, truth, spec, seed=seed)
            .windows["cases"]
            .to_numpy()[:3]
            for seed in range(400)
        ]
    )
    correlation = np.corrcoef(totals.T)
    assert correlation[0, 1] == pytest.approx(0.6, abs=0.12)
    assert correlation[1, 2] == pytest.approx(0.2, abs=0.15)
    assert abs(correlation[0, 2]) < 0.15
    expected = expected_counts(simulated, truth, spec)["surveillance_expected"][:3]
    np.testing.assert_allclose(totals.mean(axis=0), expected, rtol=0.02)

    mixed = shared_year_inputs(
        StateRatioRules(other_releases=(OTHER_RELEASE,), keep_changed_definitions=True)
    )
    with pytest.raises(ValueError, match="different programme types"):
        simulate_shared_year_windows(mixed, _truth(mixed), spec, seed=1)


def test_reference_type_must_be_among_the_windows() -> None:
    inputs = synthetic_inputs()
    with pytest.raises(ValueError, match="reference case_finding"):
        build_state_ratio_model(
            inputs,
            StateRatioSpecification(
                reference_case_finding="passive_without_confirmation"
            ),
        )
    with pytest.raises(ValueError, match="likelihood"):
        StateRatioSpecification(likelihood="binomial")  # ty: ignore[invalid-argument-type]
        # The invalid value is the point of this test.
    with pytest.raises(ValueError, match="reference_outcome"):
        StateRatioSpecification(reference_outcome="stillbirths")
    with pytest.raises(ValueError, match="positive"):
        StateRatioPriors(ratio_state_sigma=0.0)


def test_reference_choice_only_relabels_the_ratio() -> None:
    """A state's ratio against another type is the ratio times a type factor."""
    inputs = synthetic_inputs()
    truth = _truth(inputs)
    base = expected_counts(inputs, truth)
    # Re-express the same truth against the live-births-only reference.
    shift = truth.outcome_effect["live_births"]
    moved = StateRatioTruth(
        prevalence_log_level=truth.prevalence_log_level + shift,
        prevalence_trend=truth.prevalence_trend,
        ratio_log_level=truth.ratio_log_level - shift,
        ratio_trend=truth.ratio_trend,
        outcome_effect={
            "fetal_deaths": -shift,
            "terminations": truth.outcome_effect["terminations"] - shift,
        },
        case_finding_effect=truth.case_finding_effect,
    )
    spec = StateRatioSpecification(reference_outcome="live_births")
    other = expected_counts(inputs, moved, spec)
    for name in ("surveillance_expected", "certificate_expected"):
        np.testing.assert_allclose(other[name], base[name], rtol=1e-12)
    np.testing.assert_allclose(other["ratio"], base["ratio"] * np.exp(-shift))


def test_simulation_hides_small_counts_and_keeps_national_totals() -> None:
    inputs = synthetic_inputs()
    truth = _truth(inputs, typical_ratio=0.02)
    simulated = simulate_state_ratio(inputs, truth, seed=9)
    again = simulate_state_ratio(inputs, truth, seed=9)
    pd.testing.assert_frame_equal(simulated.cells, again.cells)
    cells = simulated.cells
    assert cells["hidden"].any() and (~cells["hidden"]).any()
    assert cells.loc[cells["hidden"], "cases"].isna().all()
    visible = cells.loc[~cells["hidden"], "cases"]
    assert ((visible == 0) | (visible >= 10)).all()
    assert simulated.national is not None
    hidden_by_year = cells.loc[cells["hidden"]].groupby("year").size()
    visible_by_year = cells.loc[~cells["hidden"]].groupby("year")["cases"].sum()
    for row in iter_rows(simulated.national, index=False):
        n_hidden = int(hidden_by_year.get(row.year, 0))
        gap = int(row.ds_cp) - int(visible_by_year.get(row.year, 0))
        assert n_hidden <= gap <= 9 * n_hidden
    with pytest.raises(ValueError, match="one value per state"):
        expected_counts(
            inputs,
            StateRatioTruth(
                prevalence_log_level=np.zeros(2),
                prevalence_trend=np.zeros(len(STATES)),
                ratio_log_level=np.zeros(len(STATES)),
                ratio_trend=np.zeros(len(STATES)),
            ),
        )


def test_hidden_range_draws_stay_in_range_and_match_the_chance() -> None:
    rng = np.random.default_rng(0)
    expected = np.array([[0.5, 4.0, 30.0]] * 2000)
    chance, counts = hidden_range_draws(rng, expected, None)
    assert counts.min() >= 1 and counts.max() <= 9
    values = np.arange(1, 10)
    np.testing.assert_allclose(
        chance[0], stats.poisson.pmf(values, expected[0][:, None]).sum(axis=1)
    )
    # The mean of the draws is the mean of a count given that it is hidden.
    mass = stats.poisson.pmf(values, 4.0)
    assert counts[:, 1].mean() == pytest.approx(
        (values * mass).sum() / mass.sum(), 0.03
    )
    spread, _ = hidden_range_draws(rng, expected, np.full(2000, 0.5))
    assert spread[0, 2] > chance[0, 2]


def test_tables_have_one_row_per_unit_and_consistent_columns() -> None:
    inputs = simulate_state_ratio(
        synthetic_inputs(), _truth(synthetic_inputs(), typical_ratio=0.05), seed=2
    )
    spec = StateRatioSpecification()
    model = build_state_ratio_model(inputs, spec)
    idata = _posterior_from_prior(model)
    tables = state_ratio_tables(idata, inputs, spec, seed=1)
    assert set(tables) == {
        "national_ratio",
        "ratio_by_programme_type",
        "state_ratios",
        "parameters",
        "certificate_fit",
        "surveillance_fit",
        "hidden_totals",
        "fit_checks",
    }
    assert list(tables["national_ratio"]["year"]) == list(inputs.certificate_years)
    types = tables["ratio_by_programme_type"]
    assert len(types) == 12
    reference = types.loc[types["reference"]].iloc[0]
    assert reference["relative_count_mean"] == 1.0
    national = tables["national_ratio"].set_index("year")
    assert reference["national_ratio_mean"] == pytest.approx(
        national.at[2020, "ratio_mean"]
    )
    states = tables["state_ratios"].set_index("geography_code")
    assert list(states.index) == list(STATES)
    assert states.at["DD", "windows"] == 0
    assert np.isnan(states.at["DD", "ratio_own_programme_mean"])
    assert states.at["AA", "ratio_own_programme_mean"] == pytest.approx(
        states.at["AA", "ratio_mean"]
    )
    assert states.at["BB", "ratio_own_programme_mean"] != pytest.approx(
        states.at["BB", "ratio_mean"]
    )
    fit = tables["certificate_fit"]
    assert len(fit) == len(inputs.cells)
    assert fit.loc[fit["hidden"], "covered"].isna().all()
    assert fit["hidden_probability"].between(0, 1).all()
    hidden = tables["hidden_totals"]
    known = hidden.loc[hidden["hidden_cells"] > 0]
    assert (known["model_lower_89"] >= known["hidden_cells"]).all()
    assert (known["model_upper_89"] <= 9 * known["hidden_cells"]).all()
    assert len(tables["surveillance_fit"]) == len(inputs.windows)
    assert "certificate_interval_coverage" in set(tables["fit_checks"]["check"])

    parameters = parameter_table(idata, inputs, group="prior")
    assert {"typical_ratio", "relative_count_terminations"} <= set(
        parameters["quantity"]
    )
    ranges = prior_range_table(idata, inputs).set_index("quantity")
    assert ranges.at["state_ratio", "prior_lower_89"] < 0.5
    assert ranges.at["state_ratio", "prior_upper_89"] > 0.5
    assert np.isnan(ranges.at["state_ratio", "observed_minimum"])


def test_hidden_totals_leave_out_a_total_the_source_hides() -> None:
    inputs = synthetic_inputs()
    cells = inputs.cells
    # The synthetic counts hide one cell, in 2017.
    assert cells.loc[cells["hidden"], "year"].tolist() == [2017]
    visible = cells.loc[~cells["hidden"]].groupby("year")["cases"].sum().astype(int)
    national = pd.DataFrame({"year": visible.index, "ds_cp": visible.to_numpy()})
    # The national count is 4 above the visible counts in 2017 and 12 in 2018.
    national.loc[national["year"] == 2017, "ds_cp"] += 4
    national.loc[national["year"] == 2018, "ds_cp"] += 12
    inputs = replace(inputs, national=national)
    idata = _posterior_from_prior(build_state_ratio_model(inputs))
    tables = state_ratio_tables(idata, inputs, seed=1)
    hidden = tables["hidden_totals"].set_index("year")
    # A difference of 4 is the hidden count itself, so the table omits it.
    assert pd.isna(hidden.at[2017, "actual_total"])
    assert pd.isna(hidden.at[2017, "covered"])
    assert hidden.at[2017, "hidden_cells"] == 1
    assert hidden.at[2016, "actual_total"] == 0
    assert hidden.at[2018, "actual_total"] == 12
    assert str(tables["hidden_totals"]["actual_total"].dtype) == "Int64"
    checks = tables["fit_checks"].set_index("check")
    known_years = len(inputs.certificate_years) - 1
    assert (
        f"Years of {known_years} " in checks.at["hidden_total_years_covered", "meaning"]
    )


def test_validation_checks_the_reported_quantities_it_is_given() -> None:
    rng = np.random.default_rng(1)
    shape = (4, 250)
    posterior = xr.Dataset(
        {
            "x": (("chain", "draw"), rng.normal(size=shape)),
            "national_ratio": (
                ("chain", "draw", "certificate_year"),
                # One chain sits apart, so R-hat fails for this quantity only.
                rng.normal(size=(*shape, 2)) + np.array([0, 0, 0, 8])[:, None, None],
            ),
        }
    )
    stats_group = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros(shape, dtype=bool)),
            "energy": (("chain", "draw"), rng.normal(size=shape)),
        }
    )
    idata = xr.DataTree.from_dict({"posterior": posterior, "sample_stats": stats_group})

    class _Variable:
        name = "x"

    class _Model:
        free_RVs = [_Variable()]

    assert "national_ratio" not in DSP_FOCAL_NAMES
    assert validate_fit(idata, _Model())[1]["status"] == "passed"
    _, result = validate_fit(idata, _Model(), focal_names=STATE_RATIO_FOCAL_NAMES)
    assert result["status"] == "failed"
    assert "national_ratio" in result["checked_variables"]


def test_fit_script_prior_only_writes_inputs_and_prior_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("fit_state_ratio_model")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    out = tmp_path / "fit"
    code = script.main(
        [
            "--prior-only",
            "--prior-predictive-samples",
            "20",
            "--exclude",
            "ma",
            "--output-dir",
            str(out),
        ]
    )
    assert code == 0
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["model_name"] == "SSR001"
    assert config["rules"]["exclude"] == ["MA"]
    assert config["inputs"]["programmes"] == 35
    validation = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "prior_only"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["input_sha256"]) == {
        "certificate_state_year",
        "certificate_national_year",
        "comparison",
        "profiles",
    }
    assert "cells.csv" in manifest["artefact_sha256"]
    windows = pd.read_csv(out / "windows.csv")
    assert "MA" not in set(windows["geography_code"])
    ranges = pd.read_csv(out / "prior_ranges.csv").set_index("quantity")
    observed = ranges.loc["state_surveillance_prevalence_per_10000"]
    assert observed["prior_minimum"] < observed["observed_minimum"]
    assert observed["prior_maximum"] > observed["observed_maximum"]
    assert not (out / "tables").exists()


def test_fit_script_leaves_no_pass_when_sampling_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("fit_state_ratio_model")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    seen = {}

    def stops(model, *, config, prior_only):
        seen["config"] = config
        seen["status"] = json.loads((out / "validation.json").read_text("utf-8"))
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "sample", stops)
    out = tmp_path / "fit"
    with pytest.raises(KeyboardInterrupt):
        script.main(["--output-dir", str(out)])
    assert seen["status"] == {"status": "running"}
    # No table reads posterior predictive draws, so the fit asks for none.
    assert not seen["config"].posterior_predictive
    validation = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert validation["status"] == "unfinished"
    assert not (out / "manifest.json").exists()
