# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the scenario refits of the state ratio model.

AI-assisted by Claude Code (Fable 5.2).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.selection.state_ratio import (
    StateRatioSpecification,
    state_ratio_design,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    OTHER_RELEASES,
    StateRatioRules,
    load_state_ratio_inputs,
)
from dspopulations_us_birth_certificates.selection.state_ratio_scenarios import (
    HEADLINE_QUANTITIES,
    MAIN_SCENARIO,
    changed_settings,
    compare_national_ratio,
    compare_parameters,
    compare_state_ratios,
    fit_and_validate,
    headline_table,
    scenario_row,
    select_scenarios,
    stack,
    state_ratio_scenarios,
    summarise_state_shifts,
)

from .script_loading import load_script
from .test_state_ratio_checks import _prior_as_posterior
from .test_state_ratio_data import synthetic_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "main",
    "stated-outcomes",
    "without-ma",
    "without-fl",
    "without-wi",
    "without-ma-fl-wi",
    "with-california",
    "keep-changed-definitions",
    "normal-approximation",
    "overlapping-windows",
)


def test_each_scenario_changes_the_settings_it_names() -> None:
    scenarios = state_ratio_scenarios()
    assert tuple(scenarios) == NAMES
    main = scenarios[MAIN_SCENARIO]
    assert main.rules == StateRatioRules()
    assert main.specification == StateRatioSpecification()
    changed = {
        name: changed_settings(scenario, main) for name, scenario in scenarios.items()
    }
    assert changed == {
        "main": {},
        "stated-outcomes": {"stated_outcomes_only": True},
        "without-ma": {"exclude": ["MA"]},
        "without-fl": {"exclude": ["FL"]},
        "without-wi": {"exclude": ["WI"]},
        "without-ma-fl-wi": {"exclude": ["MA", "FL", "WI"]},
        "with-california": {"include_partial": ["CA"]},
        "keep-changed-definitions": {"keep_changed_definitions": True},
        "normal-approximation": {"surveillance_likelihood": "normal"},
        "overlapping-windows": {
            "other_releases": list(OTHER_RELEASES),
            "surveillance_likelihood": "normal",
        },
    }
    assert all(scenario.change.endswith(".") for scenario in scenarios.values())
    assert {scenario.origin for scenario in scenarios.values()} == {
        "main fit",
        "check 12",
        "rule on changed definitions",
        "bridge to the overlapping windows",
    }


def test_scenarios_start_from_the_rules_and_model_they_are_given() -> None:
    scenarios = state_ratio_scenarios(
        StateRatioRules(exclude=("TX",), window_weighting="equal"),
        StateRatioSpecification(likelihood="poisson"),
    )
    assert scenarios["without-ma"].rules.exclude == ("TX", "MA")
    assert scenarios["with-california"].rules.exclude == ("TX",)
    for scenario in scenarios.values():
        assert scenario.rules.window_weighting == "equal"
        assert scenario.specification.likelihood == "poisson"


def test_scenarios_load_from_the_tracked_files() -> None:
    counts = {}
    for name, scenario in state_ratio_scenarios().items():
        inputs = load_state_ratio_inputs(scenario.rules, data_dir=REPO_ROOT)
        # The reference programme type must stay among the windows.
        state_ratio_design(inputs, scenario.specification)
        described = inputs.describe()
        counts[name] = (
            described["programmes"],
            described["windows"],
            described["windows_sharing_years"],
        )
    assert counts == {
        "main": (36, 60, 0),
        "stated-outcomes": (7, 7, 0),
        "without-ma": (35, 58, 0),
        "without-fl": (35, 58, 0),
        "without-wi": (35, 58, 0),
        "without-ma-fl-wi": (33, 54, 0),
        "with-california": (37, 62, 0),
        "keep-changed-definitions": (36, 68, 0),
        "normal-approximation": (36, 60, 0),
        "overlapping-windows": (36, 109, 100),
    }


def test_select_scenarios_keeps_the_main_fit_and_the_registry_order() -> None:
    scenarios = state_ratio_scenarios()
    chosen = select_scenarios(scenarios, ["with-california", "without-fl"])
    assert [scenario.name for scenario in chosen] == [
        "main",
        "without-fl",
        "with-california",
    ]
    assert [scenario.name for scenario in select_scenarios(scenarios, [])] == ["main"]
    with pytest.raises(ValueError, match="unknown scenarios"):
        select_scenarios(scenarios, ["without-tx"])


def _parameters() -> pd.DataFrame:
    main = pd.DataFrame(
        {
            "quantity": ["typical_ratio", "surveillance_extra_cv"],
            "mean": [0.40, 0.06],
            "lower_89": [0.35, 0.02],
            "upper_89": [0.45, 0.09],
            "meaning": ["a", "b"],
        }
    )
    other = pd.DataFrame(
        {
            "quantity": ["typical_ratio", "surveillance_extra_cv", "new_term"],
            "mean": [0.44, 0.10, 1.0],
            "lower_89": [0.38, 0.08, 0.5],
            "upper_89": [0.50, 0.12, 1.5],
            "meaning": ["a", "b", "c"],
        }
    )
    return stack({"main": main, "other": other})


def test_parameters_are_compared_with_the_main_fit() -> None:
    parameters = _parameters()
    assert list(parameters.columns)[0] == "scenario"
    compared = compare_parameters(parameters).set_index(["scenario", "quantity"])
    assert compared.at[("other", "typical_ratio"), "main_mean"] == 0.40
    assert compared.at[("other", "typical_ratio"), "difference"] == pytest.approx(0.04)
    assert compared.at[("other", "typical_ratio"), "inside_main_interval"]
    assert not compared.at[("other", "surveillance_extra_cv"), "inside_main_interval"]
    assert compared.at[("main", "typical_ratio"), "difference"] == 0
    # The main fit has no such term, so there is nothing to compare with.
    assert pd.isna(compared.at[("other", "new_term"), "main_mean"])
    assert pd.isna(compared.at[("other", "new_term"), "inside_main_interval"])
    with pytest.raises(ValueError, match="needs the 'main' scenario"):
        compare_parameters(parameters.loc[parameters.scenario == "other"])
    with pytest.raises(ValueError, match="no scenario"):
        stack({})


def _states() -> pd.DataFrame:
    main = pd.DataFrame(
        {
            "geography_code": ["AA", "BB", "CC"],
            "windows": [2, 2, 0],
            "ratio_mean": [0.40, 0.20, 0.30],
            "ratio_lower_89": [0.35, 0.15, 0.20],
            "ratio_upper_89": [0.45, 0.25, 0.40],
        }
    )
    # The scenario drops BB's windows and moves its ratio.
    other = main.assign(windows=[2, 0, 0], ratio_mean=[0.42, 0.30, 0.30])
    return stack({"main": main, "other": other})


def test_state_ratios_are_compared_with_the_main_fit() -> None:
    compared = compare_state_ratios(_states())
    other = compared.loc[compared.scenario == "other"].set_index("geography_code")
    assert list(other["windows_changed"]) == [False, True, False]
    assert other.at["AA", "ratio_log_change"] == pytest.approx(np.log(0.42 / 0.40))
    assert list(other["inside_main_interval"]) == [True, False, True]

    shifts = summarise_state_shifts(compared)
    assert set(shifts["scenario"]) == {"other"}
    rows = shifts.set_index("states")
    assert list(rows.index) == ["all", "same windows as main", "windows changed"]
    assert list(rows["count"]) == [3, 2, 1]
    assert list(rows["outside_main_interval"]) == [1, 0, 1]
    assert rows.at["all", "state_of_max"] == "BB"
    assert rows.at["all", "log_change_of_max"] == pytest.approx(np.log(1.5))
    assert rows.at["same windows as main", "max_abs_log_change"] == pytest.approx(
        np.log(1.05)
    )
    assert rows.at["all", "median_abs_log_change"] == pytest.approx(np.log(1.05))
    # A comparison of the main fit with itself has no rows.
    assert summarise_state_shifts(compared.loc[compared.scenario == "main"]).empty


def test_headline_sets_the_scenarios_side_by_side() -> None:
    national = stack(
        {
            name: pd.DataFrame(
                {
                    "year": [2016, 2020, 2024],
                    "ratio_mean": np.array([0.40, 0.38, 0.36]) * scale,
                    "ratio_lower_89": np.array([0.35, 0.33, 0.31]) * scale,
                    "ratio_upper_89": np.array([0.45, 0.43, 0.41]) * scale,
                }
            )
            for name, scale in (("main", 1.0), ("other", 1.1))
        }
    )
    compared = compare_national_ratio(national)
    np.testing.assert_allclose(
        compared.loc[compared.scenario == "other", "ratio_relative_to_main"], 1.1
    )
    scenarios = pd.DataFrame(
        {
            "scenario": ["main", "other"],
            "programmes": [36, 35],
            "windows": [61, 59],
            "validation": ["passed", "failed"],
        }
    )
    headline = headline_table(
        scenarios,
        _parameters(),
        compared,
        quantities=("typical_ratio", "new_term"),
    ).set_index("scenario")
    assert list(headline.index) == ["main", "other"]
    assert headline.at["other", "windows"] == 59
    assert headline.at["other", "validation"] == "failed"
    assert headline.at["main", "national_ratio_2016_mean"] == pytest.approx(0.40)
    assert headline.at["other", "national_ratio_2024_upper_89"] == pytest.approx(0.451)
    assert "national_ratio_2020_mean" not in headline.columns
    assert headline.at["other", "typical_ratio_lower_89"] == 0.38
    assert pd.isna(headline.at["main", "new_term_mean"])
    assert headline.at["other", "new_term_mean"] == 1.0
    assert "typical_ratio" in HEADLINE_QUANTITIES


def test_fit_and_validate_keeps_a_failed_validation() -> None:
    scenarios = state_ratio_scenarios()
    inputs = synthetic_inputs()
    config = type("Config", (), {"random_seed": 3})()
    idata, validation = fit_and_validate(
        inputs,
        scenarios["normal-approximation"].specification,
        config,
        sampler=_prior_as_posterior,
    )
    assert "ratio" in idata["posterior"]
    # Forty prior draws cannot pass the effective sample size threshold.
    assert validation["validation"] == "failed"
    assert validation["failure"]
    assert validation["divergences"] == 0
    row = scenario_row(
        scenarios["normal-approximation"], scenarios["main"], inputs, validation
    )
    assert row["scenario"] == "normal-approximation"
    assert row["changed_settings"] == "surveillance_likelihood=normal"
    assert row["surveillance_likelihood"] == "normal"
    assert (row["programmes"], row["windows"], row["windows_sharing_years"]) == (
        3,
        5,
        0,
    )

    def broken(model, run_config):
        raise KeyError("posterior")

    with pytest.raises(KeyError):
        fit_and_validate(inputs, StateRatioSpecification(), config, sampler=broken)


def test_script_selects_the_named_scenarios() -> None:
    script = load_script("fit_state_ratio_scenarios")
    assert script.SCENARIO_NAMES == NAMES
    assert script.parse_args([]).scenarios == NAMES
    assert script.parse_args(["--scenario", "all"]).scenarios == NAMES
    # The main fit always runs, and the order follows the registry.
    chosen = script.parse_args(
        ["--scenario", "overlapping-windows", "without-ma"]
    ).scenarios
    assert chosen == ("main", "without-ma", "overlapping-windows")
    with pytest.raises(SystemExit):
        script.parse_args(["--scenario", "without-tx"])


def test_script_writes_the_scenarios_side_by_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("fit_state_ratio_scenarios")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample_posterior", _prior_as_posterior)
    out = tmp_path / "scenarios"
    code = script.main(
        [
            "--scenario",
            "without-ma",
            "overlapping-windows",
            "--output-dir",
            str(out),
        ]
    )
    # Forty prior draws cannot pass the effective sample size threshold.
    assert code == 2
    names = ["main", "without-ma", "overlapping-windows"]
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status == {
        "status": "failed",
        "scope": "numerical validation of each fit",
        "fits": 3,
        "fits_failed_validation": names,
    }
    scenarios = pd.read_csv(out / "scenarios.csv")
    assert list(scenarios["scenario"]) == names
    assert list(scenarios["windows"]) == [60, 58, 109]
    assert list(scenarios["windows_sharing_years"]) == [0, 0, 100]
    assert list(scenarios["surveillance_likelihood"]) == ["count", "count", "normal"]
    assert set(scenarios["validation"]) == {"failed"}
    assert scenarios["changed_settings"].fillna("").tolist()[:2] == [
        "",
        "exclude=['MA']",
    ]

    headline = pd.read_csv(out / "headline.csv")
    assert list(headline["scenario"]) == names
    assert headline["national_ratio_2016_mean"].between(0, 5).all()
    assert headline["typical_ratio_mean"].notna().all()
    parameters = pd.read_csv(out / "parameters.csv")
    assert set(parameters["scenario"]) == set(names)
    own = parameters.loc[parameters.scenario == "main"]
    np.testing.assert_allclose(own["difference"], 0.0)
    assert own["inside_main_interval"].all()
    national = pd.read_csv(out / "national_ratio.csv")
    assert len(national) == 3 * 9
    states = pd.read_csv(out / "state_ratios.csv")
    assert len(states) == 3 * 51
    massachusetts = states.loc[
        (states.scenario == "without-ma") & (states.geography_code == "MA")
    ].iloc[0]
    assert massachusetts["windows"] == 0 and massachusetts["main_windows"] == 2
    assert massachusetts["windows_changed"]
    shifts = pd.read_csv(out / "state_shifts.csv")
    assert set(shifts["scenario"]) == {"without-ma", "overlapping-windows"}
    changed = shifts.loc[
        (shifts.scenario == "without-ma") & (shifts.states == "windows changed")
    ].iloc[0]
    assert changed["count"] == 1 and changed["state_of_max"] == "MA"

    windows = pd.read_csv(out / "windows.csv")
    assert windows.groupby("scenario").size().to_dict() == {
        "main": 60,
        "without-ma": 58,
        "overlapping-windows": 109,
    }
    excluded = pd.read_csv(out / "excluded_totals.csv")
    assert "excluded by rule" in set(
        excluded.loc[excluded.scenario == "without-ma", "reason"]
    )
    surveillance = pd.read_csv(out / "surveillance_fit.csv")
    assert len(surveillance) == 60 + 58 + 109
    assert set(pd.read_csv(out / "fit_checks.csv")["scenario"]) == set(names)
    types = pd.read_csv(out / "ratio_by_programme_type.csv")
    assert len(types) == 3 * 12

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert list(config["scenarios"]) == names
    overlapping = config["scenarios"]["overlapping-windows"]
    assert overlapping["rules"]["other_releases"] == list(OTHER_RELEASES)
    assert overlapping["specification"]["surveillance_likelihood"] == "normal"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert "state_ratios.csv" in manifest["artefact_sha256"]
    assert (
        "src/dspopulations_us_birth_certificates/selection/state_ratio_scenarios.py"
        in manifest["source_sha256"]
    )
    assert not list(out.rglob("*.nc"))


def test_script_keeps_the_main_fit_when_a_scenario_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("fit_state_ratio_scenarios")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    calls = []

    def stops_on_the_second(model, config):
        calls.append(model)
        if len(calls) == 2:
            raise RuntimeError("the sampler failed")
        return _prior_as_posterior(model, config)

    monkeypatch.setattr(script, "sample_posterior", stops_on_the_second)
    out = tmp_path / "scenarios"
    with pytest.raises(RuntimeError, match="the sampler failed"):
        script.main(["--scenario", "without-ma", "--output-dir", str(out)])
    assert list(pd.read_csv(out / "scenarios.csv")["scenario"]) == ["main"]
    assert set(pd.read_csv(out / "state_ratios.csv")["scenario"]) == {"main"}
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "unfinished"
