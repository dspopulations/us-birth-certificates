# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the held-out checks of the state ratio model.

AI-assisted by Claude Code (Fable 5.2).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("pymc")

import pymc as pm  # noqa: E402
import xarray as xr  # noqa: E402

from dspopulations_us_birth_certificates.selection.state_ratio import (  # noqa: E402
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
from dspopulations_us_birth_certificates.selection.state_ratio_checks import (  # noqa: E402
    WithheldWindows,
    _type_effects,
    add_pooled_rate_reference,
    compare_log_scores,
    forward_rules,
    predict_cells,
    predict_windows,
    predict_year_totals,
    summarise_cells,
    summarise_windows,
    withhold_certificate_years,
    withhold_surveillance,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (  # noqa: E402
    CASE_FINDING,
    OUTCOME_GROUPS,
    load_state_ratio_inputs,
)

from .test_state_ratio_data import (  # noqa: E402
    STATES,
    synthetic_inputs,
    synthetic_wonder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_state_ratio_heldout.py"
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


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "check_state_ratio_heldout", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_state_ratio_heldout"] = module
    spec.loader.exec_module(module)
    return module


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


def test_script_writes_both_checks_and_reports_failed_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _load_script()
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample_posterior", _prior_as_posterior)
    out = tmp_path / "heldout"
    code = script.main(["--states", "mn", "--output-dir", str(out)])
    # Forty prior draws cannot pass the effective sample size threshold.
    assert code == 2
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "failed"
    assert status["fits"] == {"leave_one_state_out": 1, "forward": 2}
    assert status["fits_failed_validation"] == {
        "leave_one_state_out": ["MN"],
        "forward": ["trend", "constant"],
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
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert "forward/cells.csv" in manifest["artefact_sha256"]
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["states"] == ["MN"]
