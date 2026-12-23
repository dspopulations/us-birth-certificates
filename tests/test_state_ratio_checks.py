# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the held-out checks of the state ratio model.

AI-assisted by Claude Code (Fable 5.2).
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

from dspopulations_us_birth_certificates.selection.state_ratio import (
    StateRatioSpecification,
    StateRatioTruth,
    build_state_ratio_model,
    draw_state_ratio_truth,
    expected_counts,
    parameter_table,
    simulate_state_ratio,
    state_ratio_point,
    state_ratio_tables,
)
from dspopulations_us_birth_certificates.selection.state_ratio_checks import (
    LINKED_STUDIES,
    RELEASE_FLAGS,
    LinkedStudy,
    WithheldWindows,
    _annual_change,
    _type_effects,
    add_pooled_rate_reference,
    compare_linked_studies,
    compare_log_scores,
    forward_rules,
    predict_cells,
    predict_registry_years,
    predict_release_totals,
    predict_windows,
    predict_year_totals,
    programme_codes,
    summarise_cells,
    summarise_registry_years,
    summarise_windows,
    withhold_certificate_years,
    withhold_surveillance,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OUTCOME_GROUPS,
    load_state_ratio_inputs,
    registry_years,
    release_windows,
)

from .script_loading import load_script
from .test_state_ratio_data import (
    OTHER_RELEASE,
    REGISTRIES,
    STATES,
    synthetic_inputs,
    synthetic_other_release,
    synthetic_registries,
    synthetic_wonder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTCOME_CONTRASTS = ("live_births", "terminations")
CASE_FINDING_CONTRASTS = ("mixed", "passive_with_confirmation")


def _known_posterior(
    expected: dict[str, np.ndarray],
    truth: StateRatioTruth,
    *,
    certificate_years: int,
    trend: bool = True,
    draws: int = 3,
    outcome_contrasts: tuple[str, ...] = OUTCOME_CONTRASTS,
) -> xr.DataTree:
    """A posterior whose every draw equals the known values."""

    def tile(values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.broadcast_to(values, (2, draws, *values.shape)).copy()

    head = ("chain", "draw")
    data = {
        "surveillance_prevalence": (
            (*head, "state", "year"),
            tile(expected["surveillance_prevalence"]),
        ),
        "ratio": (
            (*head, "state", "certificate_year"),
            tile(expected["ratio"][:, :certificate_years]),
        ),
        "outcome_effect": (
            (*head, "outcome_contrast"),
            tile([truth.outcome_effect[v] for v in outcome_contrasts]),
        ),
        "case_finding_effect": (
            (*head, "case_finding_contrast"),
            tile([truth.case_finding_effect[v] for v in CASE_FINDING_CONTRASTS]),
        ),
        "surveillance_extra_cv": (head, tile(truth.surveillance_extra_cv)),
        "certificate_extra_cv": (head, tile(truth.certificate_extra_cv)),
    }
    if trend:
        data["ratio_state_trend"] = ((*head, "state"), tile(truth.ratio_trend))
    coords = {
        "outcome_contrast": list(outcome_contrasts),
        "case_finding_contrast": list(CASE_FINDING_CONTRASTS),
    }
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data, coords=coords)})


def _nbinom_logpmf(count, mean, extra_cv: float):
    size = 1 / (extra_cv**2 + 1e-10)
    return stats.nbinom.logpmf(count, size, size / (size + mean))


def test_withhold_surveillance_removes_every_window_of_a_state() -> None:
    inputs = synthetic_inputs()
    training, withheld = withhold_surveillance(inputs, ["bb"])
    assert list(training.windows["geography_code"]) == ["AA", "AA", "CC"]
    assert list(withheld.windows["geography_code"]) == ["BB", "BB"]
    np.testing.assert_allclose(withheld.weights, inputs.window_weights[2:4])
    np.testing.assert_allclose(
        training.window_weights, inputs.window_weights[[0, 1, 4]]
    )
    # The state stays in the fit through its certificate counts.
    assert training.states == inputs.states
    pd.testing.assert_frame_equal(training.cells, inputs.cells)
    with pytest.raises(ValueError, match="no fitted surveillance window"):
        withhold_surveillance(inputs, ["DD"])
    with pytest.raises(ValueError, match="must stay in the fit"):
        withhold_surveillance(inputs, ["AA", "BB", "CC"])


def test_withhold_certificate_years_splits_cells_and_windows() -> None:
    inputs = synthetic_inputs()
    training, withheld = withhold_certificate_years(inputs, 2020)
    assert training.certificate_years == (2016, 2017, 2018, 2019, 2020)
    assert sorted(withheld["year"].unique()) == [2021, 2022, 2023, 2024]
    assert len(withheld) == 4 * len(STATES)
    # Windows that run past the cut year would show the fit later cases.
    assert list(training.windows["period_end"]) == [2016, 2015]
    assert training.window_weights.shape == (2, len(inputs.years))
    assert training.years == inputs.years
    for last_year in (2015, 2024):
        with pytest.raises(ValueError, match="must split"):
            withhold_certificate_years(inputs, last_year)
    late = inputs.windows.assign(period_end=2022)
    with pytest.raises(ValueError, match="no surveillance window ends"):
        withhold_certificate_years(replace(inputs, windows=late), 2020)


def test_window_predictions_match_known_values() -> None:
    inputs = synthetic_inputs()
    truth = draw_state_ratio_truth(inputs, seed=5)
    expected = expected_counts(inputs, truth)
    _, withheld = withhold_surveillance(inputs, ["BB"])
    idata = _known_posterior(expected, truth, certificate_years=9)
    predictions = predict_windows(idata, withheld, seed=1)
    known = expected["surveillance_expected"][2:4]
    np.testing.assert_allclose(predictions["predicted_mean"], known, rtol=1e-12)
    cases = withheld.windows["cases"].to_numpy()
    np.testing.assert_allclose(
        predictions["log_score"],
        _nbinom_logpmf(cases, known, truth.surveillance_extra_cv),
        rtol=1e-10,
    )
    np.testing.assert_allclose(predictions["log_error"], np.log(known / cases))
    assert predictions["position"].between(0, 1).all()
    assert (
        predictions["predicted_lower_89"] <= predictions["predicted_upper_89"]
    ).all()
    with pytest.raises(ValueError, match="one row per window and year"):
        predict_windows(
            idata, WithheldWindows(withheld.windows, withheld.weights[:, :-1])
        )


def test_unfitted_programme_type_takes_prior_draws() -> None:
    """Leaving out the only programme of a type leaves no posterior for it."""
    inputs = synthetic_inputs()
    truth = draw_state_ratio_truth(inputs, seed=5)
    idata = _known_posterior(
        expected_counts(inputs, truth),
        truth,
        certificate_years=9,
        draws=2000,
        outcome_contrasts=("live_births",),
    )
    effects = _type_effects(
        idata,
        "outcome",
        OUTCOME_GROUPS,
        "fetal_deaths",
        0.5,
        np.random.default_rng(0),
        4000,
    )
    np.testing.assert_allclose(effects[:, OUTCOME_GROUPS.index("fetal_deaths")], 0.0)
    np.testing.assert_allclose(
        effects[:, OUTCOME_GROUPS.index("live_births")],
        truth.outcome_effect["live_births"],
    )
    unfitted = effects[:, OUTCOME_GROUPS.index("terminations")]
    assert unfitted.std() == pytest.approx(0.5, rel=0.05)
    assert abs(unfitted.mean()) < 0.05


@pytest.mark.parametrize("trend", [True, False])
def test_cell_predictions_carry_the_ratio_forward(trend: bool) -> None:
    inputs = synthetic_inputs(wonder=synthetic_wonder(hidden=(("DD", 2022),)))
    truth = draw_state_ratio_truth(inputs, seed=5)
    if not trend:
        truth = replace(truth, ratio_trend=np.zeros(len(STATES)))
    expected = expected_counts(inputs, truth)
    training, withheld = withhold_certificate_years(inputs, 2020)
    idata = _known_posterior(expected, truth, certificate_years=5, trend=trend)
    spec = StateRatioSpecification(ratio_trend=trend)
    predictions = predict_cells(idata, training, withheld, spec, seed=1)
    later = (inputs.cells["year"] > 2020).to_numpy()
    known = expected["certificate_expected"][later]
    np.testing.assert_allclose(predictions["predicted_mean"], known, rtol=1e-12)

    hidden = predictions["hidden"].to_numpy(dtype=bool)
    assert hidden.sum() == 1
    row = predictions.loc[hidden].iloc[0]
    assert (row["geography_code"], row["year"]) == ("DD", 2022)
    assert pd.isna(row["covered"]) and np.isnan(row["log_error"])
    chance = np.exp(
        _nbinom_logpmf(np.arange(1, 10), known[hidden], truth.certificate_extra_cv)
    ).sum()
    assert row["hidden_probability"] == pytest.approx(chance, rel=1e-8)
    assert row["log_score"] == pytest.approx(np.log(chance), rel=1e-8)
    cases = predictions.loc[~hidden, "cases"].to_numpy(dtype=float)
    np.testing.assert_allclose(
        predictions.loc[~hidden, "log_score"],
        _nbinom_logpmf(cases, known[~hidden], truth.certificate_extra_cv),
        rtol=1e-10,
    )
    with pytest.raises(ValueError, match="after the fitted years"):
        predict_cells(idata, training, training.cells, spec)


def test_year_totals_compare_with_the_national_count() -> None:
    design = synthetic_inputs()
    truth = draw_state_ratio_truth(design, seed=5)
    inputs = simulate_state_ratio(design, truth, seed=8)
    expected = expected_counts(inputs, truth)
    training, withheld = withhold_certificate_years(inputs, 2020)
    idata = _known_posterior(expected, truth, certificate_years=5, draws=1500)
    totals = predict_year_totals(idata, training, withheld, seed=1)
    assert list(totals["year"]) == [2021, 2022, 2023, 2024]
    assert inputs.national is not None
    national = inputs.national.set_index("year")["ds_cp"]
    assert list(totals["actual_total"]) == [int(national[y]) for y in totals["year"]]
    later = inputs.cells.loc[inputs.cells["year"] > 2020]
    known = (
        pd.Series(expected["certificate_expected"][later.index])
        .groupby(later["year"].to_numpy())
        .sum()
    )
    np.testing.assert_allclose(totals["predicted_mean"], known, rtol=0.02)
    assert (totals["predicted_lower_89"] < totals["predicted_mean"]).all()
    assert (totals["predicted_mean"] < totals["predicted_upper_89"]).all()
    without = predict_year_totals(idata, replace(training, national=None), withheld)
    assert without["actual_total"].isna().all()


def test_annual_change_fits_a_line_through_the_logs() -> None:
    years = np.array([2016, 2017, 2018, 2019])
    steady = 5.0 * 1.03 ** (years - 2016)
    np.testing.assert_allclose(_annual_change(steady, years), [0.03])
    both = _annual_change(np.vstack([steady, steady[::-1]]), years)
    np.testing.assert_allclose(both, [0.03, 1 / 1.03 - 1])
    # Three points: the line's slope is half the change in logs end to end.
    np.testing.assert_allclose(
        _annual_change(np.array([54.0, 55.0, 56.0]), years[:3]),
        [np.sqrt(56 / 54) - 1],
    )
    assert np.isnan(_annual_change(np.array([4.0, 0.0, 5.0, 6.0]), years)).all()
    assert np.isnan(_annual_change(np.array([4.0, np.inf, 5.0, 6.0]), years)).all()
    assert np.isnan(_annual_change(np.array([4.0]), years[:1])).all()


def test_registry_predictions_match_known_values() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_registries()
    registry = registry_years(inputs, comparison, profiles, REGISTRIES)
    truth = draw_state_ratio_truth(inputs, seed=5)
    expected = expected_counts(inputs, truth)
    idata = _known_posterior(expected, truth, certificate_years=9, draws=1000)
    years, trends = predict_registry_years(idata, inputs, registry, seed=1)

    assert list(years["geography_code"]) == ["AA"] * 3 + ["DD"] * 3
    state = np.array([0, 0, 0, 3, 3, 3])
    year = np.array([2016, 2017, 2018] * 2)
    # AA counts live births with active case finding. DD counts terminations
    # with mixed case finding.
    effect = np.array(
        [truth.outcome_effect["live_births"]] * 3
        + [truth.outcome_effect["terminations"] + truth.case_finding_effect["mixed"]]
        * 3
    )
    prevalence = expected["surveillance_prevalence"][state, year - 2012]
    ratio = expected["ratio"][state, year - 2016]
    known = registry["live_births"].to_numpy() * prevalence * np.exp(effect)
    np.testing.assert_allclose(years["registry_predicted_mean"], known, rtol=1e-12)
    np.testing.assert_allclose(
        years["registry_log_error"], np.log(known / registry["cases"].to_numpy())
    )
    assert list(years["registry_cases"]) == list(registry["cases"])
    assert (
        years["registry_predicted_lower_89"] < years["registry_predicted_upper_89"]
    ).all()
    assert years["registry_position"].between(0, 1).all()

    # Every draw is the same, so the fitted interval has no width.
    np.testing.assert_allclose(years["fitted_ratio"], ratio / np.exp(effect))
    np.testing.assert_allclose(years["fitted_ratio_lower_89"], years["fitted_ratio"])
    np.testing.assert_allclose(years["fitted_ratio_upper_89"], years["fitted_ratio"])
    assert (years["predicted_ratio_lower_89"] < years["fitted_ratio"]).all()
    assert (years["fitted_ratio"] < years["predicted_ratio_upper_89"]).all()
    aa = years.iloc[:3]
    observed = (20 / np.array([40_000, 40_100, 40_200])) / (
        np.array([54, 55, 56]) / 40_500
    )
    np.testing.assert_allclose(aa["observed_ratio"], observed)
    np.testing.assert_allclose(
        aa["ratio_log_error"], np.log(aa["fitted_ratio"] / observed)
    )
    assert aa["ratio_covered"].notna().all()
    # The source hides DD's certificate count for 2017.
    hidden = years.iloc[4]
    assert np.isnan(hidden["observed_ratio"]) and np.isnan(hidden["ratio_log_error"])
    assert pd.isna(hidden["ratio_covered"])
    assert years["ratio_covered"].notna().sum() == 5

    table = trends.set_index(["geography_code", "measure"])
    assert len(trends) == 6
    assert (trends["first_year"] == 2016).all() and (trends["years"] == 3).all()
    for code, index in (("AA", 0), ("DD", 3)):
        fitted = {
            "ratio": truth.ratio_trend[index],
            "registry_prevalence": truth.prevalence_trend[index],
            "certificate_prevalence": truth.prevalence_trend[index]
            + truth.ratio_trend[index],
        }
        for measure, slope in fitted.items():
            row = table.loc[(code, measure)]
            assert row["fitted_annual_change"] == pytest.approx(np.expm1(slope))
            assert row["fitted_lower_89"] == pytest.approx(np.expm1(slope))
            assert row["predicted_lower_89"] < row["predicted_upper_89"]
    assert table.at[("AA", "registry_prevalence"), "observed_annual_change"] == (
        pytest.approx(np.sqrt(56 / 54) - 1)
    )
    assert table.at[("AA", "ratio"), "observed_annual_change"] == pytest.approx(
        np.sqrt(observed[2] / observed[0]) - 1
    )
    assert table.loc["AA", "covered"].notna().all()
    assert table.loc["AA", "position"].between(0, 1).all()
    # A hidden count leaves DD's ratio and certificate series incomplete.
    for measure in ("ratio", "certificate_prevalence"):
        assert np.isnan(table.at[("DD", measure), "observed_annual_change"])
        assert pd.isna(table.at[("DD", measure), "covered"])
        assert np.isnan(table.at[("DD", measure), "position"])
    assert not pd.isna(table.at[("DD", "registry_prevalence"), "covered"])

    with pytest.raises(ValueError, match="certificate count in the fit"):
        predict_registry_years(idata, inputs, registry.assign(year=2015))


def test_registry_summary_groups_by_registry_and_by_fitted_window() -> None:
    years = pd.DataFrame(
        {
            "geography_code": ["AA", "AA", "BB", "BB"],
            "in_fitted_window": [True, False, True, True],
            "registry_covered": [True, True, False, True],
            "registry_log_error": [0.1, -0.1, 0.4, 0.0],
            "ratio_covered": pd.array([True, False, pd.NA, True], dtype="boolean"),
            "ratio_log_error": [0.2, -0.4, np.nan, 0.0],
        }
    )
    summary = summarise_registry_years(years).set_index(["grouping", "level"])
    assert list(summary.index) == [
        ("all", "all"),
        ("geography_code", "AA"),
        ("geography_code", "BB"),
        ("in_fitted_window", "False"),
        ("in_fitted_window", "True"),
    ]
    assert summary.at[("all", "all"), "years"] == 4
    assert summary.at[("all", "all"), "registry_coverage"] == 0.75
    assert summary.at[("all", "all"), "registry_mean_abs_log_error"] == (
        pytest.approx(0.15)
    )
    # The year with no observed ratio is left out of the ratio scores.
    assert summary.at[("all", "all"), "ratio_coverage"] == pytest.approx(2 / 3)
    assert summary.at[("all", "all"), "ratio_mean_log_error"] == pytest.approx(-0.2 / 3)
    assert summary.at[("geography_code", "BB"), "ratio_coverage"] == 1.0
    assert summary.at[("in_fitted_window", "False"), "years"] == 1
    assert summary.at[("in_fitted_window", "False"), "ratio_coverage"] == 0.0
    assert (summary["nominal_coverage"] == 0.89).all()


def test_release_totals_keep_their_link_to_the_fit() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_other_release()
    windows, weights, _ = release_windows(inputs, comparison, profiles, [OTHER_RELEASE])
    truth = draw_state_ratio_truth(inputs, seed=5)
    expected = expected_counts(inputs, truth)
    idata = _known_posterior(expected, truth, certificate_years=9)
    totals = predict_release_totals(idata, WithheldWindows(windows, weights), seed=1)
    assert list(totals["geography_code"]) == ["AA", "BB", "DD"]
    # AA: fetal deaths, active. BB: fetal deaths, passive with confirmation.
    # DD: live births, mixed.
    effect = np.array(
        [
            0.0,
            truth.case_finding_effect["passive_with_confirmation"],
            truth.outcome_effect["live_births"] + truth.case_finding_effect["mixed"],
        ]
    )
    window_mean = (expected["surveillance_prevalence"][[0, 1, 3]] * weights).sum(axis=1)
    known = windows["live_births"].to_numpy() * window_mean * np.exp(effect)
    np.testing.assert_allclose(totals["predicted_mean"], known, rtol=1e-12)
    for name in RELEASE_FLAGS:
        pd.testing.assert_series_equal(totals[name], windows[name])
    assert list(totals["in_fit"]) == [True, True, False]
    assert list(totals["shared_years"]) == [4, 3, 0]

    summary = summarise_windows(
        totals,
        groupings=("source_id", "in_fit", "fitted_windows", "definition_differs"),
    ).set_index(["grouping", "level"])
    assert summary.at[("all", "all"), "windows"] == 3
    assert summary.at[("source_id", OTHER_RELEASE), "windows"] == 3
    assert summary.at[("in_fit", "True"), "windows"] == 2
    assert summary.at[("in_fit", "False"), "programmes"] == 1
    assert summary.at[("fitted_windows", "2"), "windows"] == 2
    assert summary.at[("fitted_windows", "0"), "windows"] == 1
    # DD is not in the fit, so it has no definition to compare.
    assert summary.at[("definition_differs", "True"), "windows"] == 1
    assert summary.at[("definition_differs", "False"), "windows"] == 1
    assert "case_finding" not in set(summary.index.get_level_values("grouping"))


def test_linked_studies_carry_the_figures_of_the_august_note() -> None:
    """Figures of notes/20260804-salemi-boulet-study-area-transport.md."""
    boulet, salemi = LINKED_STUDIES
    assert (boulet.geography_code, boulet.first_year, boulet.last_year) == (
        "GA",
        1995,
        2005,
    )
    assert (salemi.geography_code, salemi.first_year, salemi.last_year) == (
        "FL",
        2007,
        2011,
    )
    assert (boulet.certificate_revision, salemi.certificate_revision) == (1989, 2003)
    assert round(100 * boulet.sensitivity, 1) == 18.1
    assert round(100 * boulet.positive_predictive_value, 1) == 97.4
    assert round(100 * salemi.sensitivity, 1) == 24.6
    np.testing.assert_allclose(boulet.certificate_to_cases, 116 / 625)
    np.testing.assert_allclose(salemi.certificate_to_cases, 364 / 1478 / 0.873)
    with pytest.raises(ValueError, match="recorded must lie"):
        replace(boulet, recorded=0)
    with pytest.raises(ValueError, match="recorded must lie"):
        replace(boulet, recorded=626)
    with pytest.raises(ValueError, match="positive_predictive_value"):
        replace(boulet, positive_predictive_value=1.2)
    with pytest.raises(ValueError, match="must not follow"):
        replace(boulet, first_year=2006)


def test_linked_study_comparison_matches_known_values() -> None:
    inputs = synthetic_inputs()
    truth = draw_state_ratio_truth(inputs, seed=5)
    expected = expected_counts(inputs, truth)
    idata = _known_posterior(expected, truth, certificate_years=9)
    studies = (
        LinkedStudy("first", "BB", "all of BB", 2004, 2008, 2003, 400, 100, 0.8),
        # DD has no programme in the fit, so it has no type of its own.
        LinkedStudy("second", "DD", "part of DD", 2010, 2010, 1989, 50, 10, 1.0),
    )
    out = compare_linked_studies(idata, inputs, studies=studies, seed=1)
    assert list(out["study"]) == ["first"] * 3 + ["second"] * 2
    assert list(out["basis"]) == [
        "live_births_active",
        "own_programme",
        "reference",
        "live_births_active",
        "reference",
    ]
    assert list(out["outcome_group"]) == [
        "live_births",
        "terminations",
        "fetal_deaths",
        "live_births",
        "fetal_deaths",
    ]
    assert out.loc[1, "case_finding"] == "passive_with_confirmation"

    ratio = expected["ratio"]
    state = STATES.index("BB")
    scale = np.exp(
        [
            truth.outcome_effect["live_births"],
            truth.outcome_effect["terminations"]
            + truth.case_finding_effect["passive_with_confirmation"],
            0.0,
        ]
    )
    first = out.iloc[:3]
    np.testing.assert_allclose(first["fitted_ratio_first"], ratio[state, 0] / scale)
    np.testing.assert_allclose(first["fitted_ratio_last"], ratio[state, 8] / scale)
    np.testing.assert_allclose(
        first["fitted_ratio_first_lower_89"], first["fitted_ratio_first"]
    )
    assert set(first["first_fitted_year"]) == {2016}
    assert set(first["last_fitted_year"]) == {2024}
    study_ratio = (100 / 400) / 0.8
    np.testing.assert_allclose(first["sensitivity"], 0.25)
    np.testing.assert_allclose(first["study_ratio"], study_ratio)
    interval = stats.binomtest(100, 400).proportion_ci(0.95, method="wilson")
    np.testing.assert_allclose(first["sensitivity_lower_95"], interval.low)
    np.testing.assert_allclose(first["sensitivity_upper_95"], interval.high)
    # The study's middle year is 2006, ten years before the first fitted year.
    np.testing.assert_allclose(first["years_from_study_to_fit"], 10.0)
    np.testing.assert_allclose(
        first["joining_annual_change"],
        (ratio[state, 0] / scale / study_ratio) ** 0.1 - 1,
    )
    np.testing.assert_allclose(
        first["fitted_annual_change"], np.expm1(truth.ratio_trend[state])
    )
    assert not first["study_inside_interval"].any()

    reference = first.iloc[2]
    np.testing.assert_allclose(reference["state_ratio_min"], ratio[:, 0].min())
    np.testing.assert_allclose(reference["state_ratio_max"], ratio[:, 0].max())
    np.testing.assert_allclose(reference["state_ratio_median"], np.median(ratio[:, 0]))
    np.testing.assert_allclose(
        reference["share_of_states_below_study"], (ratio[:, 0] < study_ratio).mean()
    )
    live = first.iloc[0]
    np.testing.assert_allclose(live["state_ratio_max"], ratio[:, 0].max() / scale[0])
    # Each state has its own programme type, so the spread has no meaning.
    own = first.iloc[1]
    assert np.isnan(own["state_ratio_min"])
    assert np.isnan(own["share_of_states_below_study"])

    with pytest.raises(ValueError, match="is not in the fit"):
        compare_linked_studies(
            idata, inputs, studies=[replace(studies[0], geography_code="ZZ")]
        )
    with pytest.raises(ValueError, match="overlap the fit"):
        compare_linked_studies(
            idata, inputs, studies=[replace(studies[0], last_year=2016)]
        )
    with pytest.raises(ValueError, match="at least one linked study"):
        compare_linked_studies(idata, inputs, studies=())


def test_linked_study_inside_a_wide_interval() -> None:
    """A study ratio counts as inside when the draws of the ratio span it."""
    inputs = synthetic_inputs()
    truth = draw_state_ratio_truth(inputs, seed=5)
    expected = expected_counts(inputs, truth)
    idata = _known_posterior(expected, truth, certificate_years=9, draws=200)
    state = STATES.index("AA")
    spread = np.linspace(0.5, 1.5, 400).reshape(2, 200)
    ratio = idata["posterior"]["ratio"].to_numpy().copy()
    ratio[:, :, state, :] *= spread[:, :, None]
    posterior = idata["posterior"].to_dataset()
    posterior["ratio"] = (posterior["ratio"].dims, ratio)
    wide = xr.DataTree.from_dict({"posterior": posterior})
    value = expected["ratio"][state, 0]
    study = LinkedStudy("inside", "AA", "AA", 2005, 2009, 2003, 1000, 500, 1.0)
    recorded = round(1000 * value)
    out = compare_linked_studies(
        wide, inputs, studies=[replace(study, recorded=recorded)], seed=1
    ).set_index("basis")
    # AA's programme has the reference type, so the two rows agree.
    assert bool(out.loc["reference", "study_inside_interval"])
    assert bool(out.loc["own_programme", "study_inside_interval"])
    np.testing.assert_allclose(
        out.loc["own_programme", "fitted_ratio_first"],
        out.loc["reference", "fitted_ratio_first"],
    )
    assert (
        out.loc["reference", "fitted_ratio_first_lower_89"]
        < value
        < out.loc["reference", "fitted_ratio_first_upper_89"]
    )


def test_pooled_rate_reference_uses_the_other_states() -> None:
    fitted = pd.DataFrame(
        {
            "geography_code": ["AA", "AA", "BB", "CC"],
            "cases": [10.0, 30.0, 60.0, 20.0],
            "live_births": [10_000.0, 10_000.0, 20_000.0, 20_000.0],
        }
    )
    predictions = fitted.iloc[[0, 1, 2]].assign(log_error=[0.0, 0.0, 0.0])
    out = add_pooled_rate_reference(predictions, fitted)
    # AA: BB and CC hold 80 cases in 40,000 births. BB: AA and CC hold 60.
    assert out["reference_mean"].tolist() == pytest.approx([20.0, 20.0, 30.0])
    assert out["reference_log_error"].tolist() == pytest.approx(
        [np.log(2.0), np.log(20 / 30), np.log(0.5)]
    )
    assert "reference_mean" not in predictions.columns
    with pytest.raises(ValueError, match="no window from another state"):
        add_pooled_rate_reference(predictions.iloc[:2], fitted.iloc[:2])


def test_summaries_and_score_comparison() -> None:
    windows = pd.DataFrame(
        {
            "geography_code": ["AA", "AA", "BB", "CC"],
            "case_finding": ["active", "active", "mixed", "mixed"],
            "outcome_group": ["fetal_deaths"] * 3 + ["live_births"],
            "covered": [True, True, False, True],
            "log_error": [0.1, -0.1, 0.4, 0.0],
            "log_score": [-4.0, -5.0, -9.0, -3.0],
        }
    )
    summary = summarise_windows(windows).set_index(["grouping", "level"])
    assert summary.at[("all", "all"), "coverage"] == 0.75
    assert summary.at[("all", "all"), "programmes"] == 3
    assert summary.at[("all", "all"), "mean_log_error"] == pytest.approx(0.1)
    assert summary.at[("all", "all"), "mean_abs_log_error"] == pytest.approx(0.15)
    assert summary.at[("case_finding", "mixed"), "coverage"] == 0.5
    assert summary.at[("outcome_group", "live_births"), "log_score"] == -3.0
    assert (summary["nominal_coverage"] == 0.89).all()
    assert "reference_mean_abs_log_error" not in summary.columns
    with_reference = summarise_windows(
        windows.assign(reference_log_error=[0.2, -0.2, -0.3, 0.1])
    ).set_index(["grouping", "level"])
    assert with_reference.at[
        ("all", "all"), "reference_mean_abs_log_error"
    ] == pytest.approx(0.2)
    assert with_reference.at[
        ("case_finding", "mixed"), "reference_mean_abs_log_error"
    ] == pytest.approx(0.2)

    def cells(scores: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "geography_code": ["AA", "AA", "BB", "BB"],
                "year": [2021, 2022, 2021, 2022],
                "hidden": [False, False, False, True],
                "covered": pd.array([True, False, True, pd.NA], dtype="boolean"),
                "log_error": [0.2, -0.4, 0.0, np.nan],
                "hidden_probability": [0.1, 0.2, 0.3, 0.8],
                "log_score": scores,
            }
        )

    first, second = cells([-3.0, -4.0, -2.0, -1.0]), cells([-3.5, -4.5, -1.5, -2.0])
    by_year = summarise_cells(first).set_index("year")
    assert by_year.at["all", "coverage"] == pytest.approx(2 / 3)
    assert by_year.at["all", "hidden_cells"] == 1
    assert by_year.at["all", "hidden_probability_hidden_cells"] == 0.8
    assert by_year.at["2021", "visible_cells"] == 2
    assert np.isnan(by_year.at["2021", "hidden_probability_hidden_cells"])
    comparison = compare_log_scores(first, second, labels=("a", "b")).iloc[0]
    # AA favours the first model by 1.0 and BB by 0.5.
    assert comparison["difference"] == pytest.approx(1.5)
    assert comparison["standard_error"] == pytest.approx(
        np.sqrt(2) * np.std([1.0, 0.5], ddof=1)
    )
    assert comparison["states_favouring_first"] == 2
    with pytest.raises(ValueError, match="same cells"):
        compare_log_scores(first, second.iloc[:3], labels=("a", "b"))


def test_constant_ratio_model_has_no_trend_terms() -> None:
    inputs = synthetic_inputs()
    spec = StateRatioSpecification(ratio_trend=False)
    truth = draw_state_ratio_truth(inputs, seed=5)
    with pytest.raises(ValueError, match="constant-ratio"):
        expected_counts(inputs, truth, spec)
    flat = replace(truth, ratio_trend=np.zeros(len(STATES)))
    model = build_state_ratio_model(inputs, spec)
    assert not {"ratio_trend", "ratio_state_trend"} & set(model.named_vars)
    point = state_ratio_point(inputs, flat, spec)
    assert "ratio_trend" not in point
    ratio = model.compile_fn(
        model["ratio"],
        inputs=[model[name] for name in point],
        point_fn=False,
        on_unused_input="ignore",
    )(*[np.asarray(value, dtype=float) for value in point.values()])
    np.testing.assert_allclose(ratio, expected_counts(inputs, flat, spec)["ratio"])
    np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones(ratio.shape[1]))

    with model:
        prior = pm.sample_prior_predictive(draws=30, random_seed=3)
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].to_dataset()})
    tables = state_ratio_tables(idata, inputs, spec)
    assert (tables["state_ratios"]["ratio_annual_change_pct_mean"] == 0).all()
    assert "ratio_annual_change_pct" not in set(parameter_table(idata, inputs).quantity)
    assert spec.to_dict()["ratio_trend"] is False


def test_forward_rules_give_windows_that_end_by_the_cut_year() -> None:
    """Counts on the tracked files of 17 December 2026.

    A rebuilt surveillance database can change them. Update this test and the
    model inventory together.
    """
    inputs = load_state_ratio_inputs(forward_rules(), data_dir=REPO_ROOT)
    training, withheld = withhold_certificate_years(inputs, 2020)
    assert training.years[0] == 2011
    assert (training.windows["period_end"] <= 2020).all()
    described = training.describe()
    assert described["programmes"] == 31
    assert described["programmes_with_two_windows"] == 19
    assert described["windows"] == 50
    assert len(withheld) == 4 * 51
    assert set(CASE_FINDING) >= set(training.windows["case_finding"])


def _prior_as_posterior(model, config):
    """Stand in for MCMC: 40 prior draws laid out as two short chains."""
    with model:
        prior = pm.sample_prior_predictive(draws=40, random_seed=config.random_seed)
    draws = prior["prior"].to_dataset().isel(chain=0)
    halves = [
        draws.isel(draw=slice(start, start + 20)).assign_coords(draw=np.arange(20))
        for start in (0, 20)
    ]
    rng = np.random.default_rng(0)
    stats_group = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros((2, 20), dtype=bool)),
            "energy": (("chain", "draw"), rng.normal(size=(2, 20))),
        }
    )
    return xr.DataTree.from_dict(
        {"posterior": xr.concat(halves, dim="chain"), "sample_stats": stats_group}
    )


def test_script_selects_the_named_checks() -> None:
    script = load_script("check_state_ratio_heldout")
    assert script.parse_args([]).checks == script.CHECKS
    assert script.parse_args(["--check", "all"]).checks == script.CHECKS
    assert script.parse_args(["--check", "forward"]).checks == ("forward",)
    # The order follows the script, not the command line.
    chosen = script.parse_args(["--check", "other-releases", "forward"]).checks
    assert chosen == ("forward", "other-releases")
    chosen = script.parse_args(["--check", "linked-studies", "strata"]).checks
    assert chosen == ("strata", "linked-studies")
    assert set(script.FULL_FIT_CHECKS) < set(script.CHECKS)
    with pytest.raises(SystemExit):
        script.parse_args(["--check", "unknown"])


def test_script_writes_every_check_and_reports_failed_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("check_state_ratio_heldout")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample_posterior", _prior_as_posterior)
    out = tmp_path / "heldout"
    code = script.main(["--states", "mn", "--output-dir", str(out)])
    # Forty prior draws cannot pass the effective sample size threshold.
    assert code == 2
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["fits"] == {"leave_one_state_out": 1, "forward": 2, "full_fit": 1}
    assert status["fits_failed_validation"] == {
        "leave_one_state_out": ["MN"],
        "forward": ["trend", "constant"],
        "full_fit": ["full"],
    }
    windows = pd.read_csv(out / "leave_one_state_out" / "windows.csv")
    assert set(windows["geography_code"]) == {"MN"}
    assert set(windows["fit_validation"]) == {"failed"}
    assert windows["reference_mean"].gt(0).all()
    summary = pd.read_csv(out / "leave_one_state_out" / "summary.csv")
    assert set(summary["fits"]) == {"all"}
    assert summary["reference_mean_abs_log_error"].notna().all()
    cells = pd.read_csv(out / "forward" / "cells.csv")
    assert set(cells["model"]) == {"trend", "constant"}
    assert set(cells["year"]) == {2021, 2022, 2023, 2024}
    assert len(pd.read_csv(out / "forward" / "comparison.csv")) == 1
    totals = pd.read_csv(out / "forward" / "year_totals.csv")
    assert totals["actual_total"].notna().all()
    forward_windows = pd.read_csv(out / "forward" / "windows.csv")
    assert (forward_windows["period_end"] <= 2020).all()
    registry = pd.read_csv(out / "registries" / "years.csv")
    assert set(registry["geography_code"]) == {"TX", "NY", "MI"}
    assert set(registry["fit_validation"]) == {"failed"}
    assert registry["observed_ratio"].between(0.1, 0.6).all()
    trends = pd.read_csv(out / "registries" / "trends.csv")
    assert len(trends) == 9
    assert trends["observed_annual_change"].notna().all()
    assert len(pd.read_csv(out / "registries" / "summary.csv")) == 6
    overlap = pd.read_csv(out / "registries" / "window_overlap.csv")
    assert overlap["registry_to_window"].between(0.9, 1.1).all()
    releases = pd.read_csv(out / "other_releases" / "windows.csv")
    assert set(releases["source_id"]) == {
        "nbdpn_2022_state_data_pdf",
        "nbdpn_2024_data_directory_pdf",
    }
    assert set(releases["fit_validation"]) == {"failed"}
    release_summary = pd.read_csv(out / "other_releases" / "summary.csv")
    assert set(release_summary["grouping"]) == {
        "all",
        "source_id",
        "in_fit",
        "fitted_windows",
        "definition_differs",
    }
    assert len(pd.read_csv(out / "other_releases" / "excluded_totals.csv")) == 12
    ages = pd.read_csv(out / "strata" / "age_groups.csv")
    assert len(ages) == 60
    assert int(ages["usable"].sum()) == 58
    assert set(ages["fit_validation"]) == {"failed"}
    assert ages.loc[ages["usable"], "predicted_share_ge35"].between(0.2, 0.8).all()
    age_summary = pd.read_csv(out / "strata" / "age_summary.csv")
    assert set(age_summary["grouping"]) == {
        "all",
        "source_id",
        "outcome_group",
        "case_finding",
    }
    assert age_summary.loc[0, "windows"] == 58
    assert len(pd.read_csv(out / "strata" / "age_relation.csv")) == 6
    races = pd.read_csv(out / "strata" / "race_groups.csv")
    assert len(races) == 36
    assert int(races["usable"].sum()) == 32
    race_summary = pd.read_csv(out / "strata" / "race_summary.csv")
    assert len(race_summary) == 1
    assert race_summary.loc[0, "programmes"] == 32
    assert race_summary.loc[0, "december_estimate"] == 0.81
    studies = pd.read_csv(out / "linked_studies" / "studies.csv")
    assert set(studies["geography_code"]) == {"GA", "FL"}
    assert len(studies) == 6
    assert set(studies["fit_validation"]) == {"failed"}
    # Each fit that fails numerical validation keeps the reason.
    for check, count in (("leave_one_state_out", 1), ("forward", 2), ("full_fit", 1)):
        fits = pd.read_csv(out / check / "fits.csv")
        assert len(fits) == count
        assert fits["failure"].str.contains("effective sample size").all()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert "forward/cells.csv" in manifest["artefact_sha256"]
    assert "registries/years.csv" in manifest["artefact_sha256"]
    assert "strata/race_summary.csv" in manifest["artefact_sha256"]
    assert "linked_studies/studies.csv" in manifest["artefact_sha256"]
    # The strata check reads two files that the fit does not.
    assert {"surveillance_estimates", "certificate_state_race"} < set(
        manifest["input_sha256"]
    )
    # The hashes cover all the project code that ran, sampler settings included.
    sources = {Path(name).name for name in manifest["source_sha256"]}
    assert sources >= {
        "check_state_ratio_heldout.py",
        "state_ratio_strata.py",
        "state_ratio_scenarios.py",
        "fit_validation.py",
        "config.py",
        "sampling.py",
    }
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["states"] == ["MN"]
    assert config["checks"] == list(script.CHECKS)


def test_programme_codes_accept_only_fitted_states_named_once() -> None:
    inputs = synthetic_inputs()
    fitted = sorted(inputs.windows["geography_code"].unique())
    assert programme_codes(inputs, []) == fitted
    assert programme_codes(inputs, [fitted[1].lower()]) == [fitted[1]]
    with pytest.raises(ValueError, match="no fitted surveillance window for.*ZZ"):
        programme_codes(inputs, [fitted[0], "zz"])
    with pytest.raises(ValueError, match="named twice"):
        programme_codes(inputs, [fitted[0], fitted[0].lower()])


@pytest.mark.parametrize("states", [["MN", "ZZ"], ["MN", "mn"]])
def test_script_refuses_a_wrong_state_before_any_fit(
    states: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("check_state_ratio_heldout")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)

    def no_fit(model, config):
        raise AssertionError("no fit should run")

    monkeypatch.setattr(script, "sample_posterior", no_fit)
    out = tmp_path / "heldout"
    with pytest.raises(ValueError, match="ZZ|named twice"):
        script.main(["--states", *states, "--output-dir", str(out)])
    assert not out.exists()


@pytest.mark.parametrize(
    ("check", "folder", "column", "kept"),
    [
        ("leave-one-state-out", "leave_one_state_out", "geography_code", "MN"),
        ("forward", "forward", "model", "trend"),
    ],
)
def test_script_keeps_the_first_fit_when_the_second_stops(
    check: str,
    folder: str,
    column: str,
    kept: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = load_script("check_state_ratio_heldout")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    calls = []

    def stops_on_the_second(model, config):
        calls.append(model)
        if len(calls) == 2:
            raise RuntimeError("the sampler failed")
        return _prior_as_posterior(model, config)

    monkeypatch.setattr(script, "sample_posterior", stops_on_the_second)
    out = tmp_path / "heldout"
    with pytest.raises(RuntimeError, match="the sampler failed"):
        script.main(
            ["--check", check, "--states", "MN", "TX", "--output-dir", str(out)]
        )
    table = "windows.csv" if check == "leave-one-state-out" else "cells.csv"
    assert set(pd.read_csv(out / folder / table)[column]) == {kept}
    assert list(pd.read_csv(out / folder / "fits.csv")["fit"]) == [kept]
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "unfinished"
    assert not (out / "manifest.json").exists()
