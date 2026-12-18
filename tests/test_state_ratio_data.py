# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the inputs of the state ratio model.

AI-assisted by Claude Code (Fable 5.2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    EARLIER_RELEASE,
    LATER_RELEASE,
    TOTALS_TABLE,
    StateRatioInputs,
    StateRatioRules,
    build_state_ratio_inputs,
    load_state_ratio_inputs,
    outcome_group,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATES = ("AA", "BB", "CC", "DD")
YEARS = tuple(range(2016, 2025))


def synthetic_wonder(hidden: tuple[tuple[str, int], ...] = (("DD", 2017),)):
    """Four states and nine years, in the form ``load_wonder_state_year`` gives."""
    rows = []
    for index, code in enumerate(STATES):
        for year in YEARS:
            is_hidden = (code, year) in hidden
            rows.append(
                {
                    "geography_code": code,
                    "year": year,
                    "births": 40_000 * (index + 1) + 100 * (year - 2016),
                    "ds_cp_status": "suppressed" if is_hidden else "observed",
                    "ds_cp": pd.NA if is_hidden else 20 * (index + 1),
                }
            )
    frame = pd.DataFrame(rows)
    frame["ds_cp"] = frame["ds_cp"].astype("Int64")
    return frame


def _total(source, code, start, end, cases, births, statewide=True):
    return {
        "source_id": source,
        "table_id": TOTALS_TABLE,
        "geography_code": code,
        "period_start": start,
        "period_end": end,
        "surveillance_cases": cases,
        "surveillance_cases_suppressed": False,
        "surveillance_live_births": births,
        "statewide": statewide,
    }


def synthetic_comparison() -> pd.DataFrame:
    """AA and BB have two windows; CC has one; DD has no programme."""
    return pd.DataFrame(
        [
            _total(EARLIER_RELEASE, "AA", 2012, 2016, 280, 200_000),
            _total(LATER_RELEASE, "AA", 2018, 2022, 300, 200_000),
            _total(EARLIER_RELEASE, "BB", 2012, 2015, 430, 320_000),
            _total(LATER_RELEASE, "BB", 2018, 2022, 560, 400_000),
            _total(LATER_RELEASE, "CC", 2018, 2021, 700, 480_000),
            _total(LATER_RELEASE, "PR", 2018, 2022, 90, 100_000, statewide=None),
        ]
    )


def _profile(source, code, fetal, terminations, method, basis="directory"):
    return {
        "source_id": source,
        "geography_code": code,
        "includes_fetal_deaths": fetal,
        "includes_terminations": terminations,
        "ascertainment": method,
        "outcomes_basis": basis,
    }


def synthetic_profiles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _profile(EARLIER_RELEASE, "AA", True, False, "active"),
            _profile(LATER_RELEASE, "AA", True, False, "active", "report"),
            _profile(EARLIER_RELEASE, "BB", True, True, "passive_with_confirmation"),
            _profile(LATER_RELEASE, "BB", True, True, "passive_with_confirmation"),
            _profile(LATER_RELEASE, "CC", False, False, "mixed"),
            _profile(LATER_RELEASE, "PR", True, False, "active"),
        ]
    )


def synthetic_inputs(
    rules: StateRatioRules | None = None, **changes
) -> StateRatioInputs:
    frames = {
        "wonder": synthetic_wonder(),
        "comparison": synthetic_comparison(),
        "profiles": synthetic_profiles(),
    }
    frames.update(changes)
    return build_state_ratio_inputs(
        frames["wonder"], frames["comparison"], frames["profiles"], rules
    )


def test_main_rules_keep_statewide_state_windows() -> None:
    inputs = synthetic_inputs()
    assert inputs.states == STATES
    assert inputs.years == tuple(range(2012, 2025))
    assert inputs.certificate_years == YEARS
    windows = inputs.windows
    assert list(windows["geography_code"]) == ["AA", "AA", "BB", "BB", "CC"]
    assert list(windows["outcome_group"]) == [
        "fetal_deaths",
        "fetal_deaths",
        "terminations",
        "terminations",
        "live_births",
    ]
    assert list(inputs.excluded["reason"]) == ["not a state"]
    described = inputs.describe()
    assert described["programmes"] == 3
    assert described["programmes_with_two_windows"] == 2
    assert described["certificate_cells_hidden"] == 1


def test_hidden_cells_have_no_count_and_zero_stays_visible() -> None:
    wonder = synthetic_wonder()
    zero = (wonder.geography_code == "AA") & (wonder.year == 2016)
    wonder.loc[zero, ["ds_cp", "ds_cp_status"]] = [0, "zero"]
    cells = synthetic_inputs(wonder=wonder).cells
    hidden = cells.loc[cells["hidden"]]
    assert hidden[["geography_code", "year"]].to_numpy().tolist() == [["DD", 2017]]
    assert hidden["cases"].isna().all()
    first = cells.loc[(cells.geography_code == "AA") & (cells.year == 2016)].iloc[0]
    assert first["cases"] == 0 and not first["hidden"]


def test_window_weights_use_births_only_when_every_year_is_known() -> None:
    inputs = synthetic_inputs()
    weights = inputs.window_weights
    assert weights.shape == (5, 13)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert list(inputs.windows["weighting"]) == [
        "equal",
        "births",
        "equal",
        "births",
        "births",
    ]
    # AA 2012-2016: the extract has births for 2016 only, so years are equal.
    np.testing.assert_allclose(weights[0, :5], 0.2)
    assert weights[0, 5:].sum() == 0
    # AA 2018-2022: weights follow certificate births.
    births = np.array([40_000 + 100 * (year - 2016) for year in range(2018, 2023)])
    np.testing.assert_allclose(weights[1, 6:11], births / births.sum())
    # BB 2012-2015 covers four years.
    np.testing.assert_allclose(weights[2, :4], 0.25)

    equal = synthetic_inputs(StateRatioRules(window_weighting="equal"))
    assert set(equal.windows["weighting"]) == {"equal"}
    np.testing.assert_allclose(equal.window_weights[1, 6:11], 0.2)


def test_changed_definition_drops_the_earlier_window() -> None:
    profiles = synthetic_profiles()
    earlier_bb = (profiles.source_id == EARLIER_RELEASE) & (
        profiles.geography_code == "BB"
    )
    profiles.loc[earlier_bb, "ascertainment"] = "active"
    inputs = synthetic_inputs(profiles=profiles)
    assert list(inputs.windows["geography_code"]) == ["AA", "AA", "BB", "CC"]
    dropped = inputs.excluded.loc[inputs.excluded.geography_code == "BB"].iloc[0]
    assert dropped["reason"] == "definition changed between releases"
    assert dropped["source_id"] == EARLIER_RELEASE

    kept = synthetic_inputs(
        StateRatioRules(keep_changed_definitions=True), profiles=profiles
    )
    bb = kept.windows.loc[kept.windows.geography_code == "BB"]
    assert list(bb["case_finding"]) == ["active", "passive_with_confirmation"]


def test_scenario_rules_change_the_programmes() -> None:
    comparison = synthetic_comparison()
    cc = comparison.geography_code == "CC"
    comparison.loc[cc, "statewide"] = False
    partial = synthetic_inputs(comparison=comparison)
    assert "CC" not in set(partial.windows["geography_code"])
    assert "not statewide" in set(partial.excluded["reason"])
    included = synthetic_inputs(
        StateRatioRules(include_partial=("CC",)), comparison=comparison
    )
    assert "CC" in set(included.windows["geography_code"])

    excluded = synthetic_inputs(StateRatioRules(exclude=("BB",)))
    assert "BB" not in set(excluded.windows["geography_code"])
    reasons = excluded.excluded.loc[excluded.excluded.geography_code == "BB", "reason"]
    assert list(reasons) == ["excluded by rule", "excluded by rule"]

    single = synthetic_inputs(StateRatioRules(earlier_release=None))
    assert set(single.windows["source_id"]) == {LATER_RELEASE}

    stated = synthetic_inputs(StateRatioRules(stated_outcomes_only=True))
    assert list(stated.windows["geography_code"]) == ["AA"]
    assert "outcomes taken from the directory" in set(stated.excluded["reason"])


def test_invalid_inputs_are_rejected() -> None:
    comparison = synthetic_comparison()
    overlap = comparison.copy()
    overlap.loc[
        (overlap.source_id == EARLIER_RELEASE) & (overlap.geography_code == "AA"),
        "period_end",
    ] = 2018
    with pytest.raises(ValueError, match="share years"):
        synthetic_inputs(comparison=overlap)

    early = comparison.copy()
    early.loc[
        (early.source_id == EARLIER_RELEASE) & (early.geography_code == "AA"),
        "period_start",
    ] = 2010
    with pytest.raises(ValueError, match="cover every window"):
        synthetic_inputs(comparison=early)

    profiles = synthetic_profiles()
    with pytest.raises(ValueError, match="no programme profile"):
        synthetic_inputs(profiles=profiles.loc[profiles.geography_code != "CC"])
    missing_flag = profiles.astype({"includes_fetal_deaths": object})
    missing_flag.loc[missing_flag.geography_code == "CC", "includes_fetal_deaths"] = (
        np.nan
    )
    with pytest.raises(ValueError, match="true or false flag"):
        synthetic_inputs(profiles=missing_flag)

    wonder = synthetic_wonder()
    with pytest.raises(ValueError, match="every state in every year"):
        synthetic_inputs(wonder=wonder.iloc[1:])
    with pytest.raises(ValueError, match="no state total"):
        synthetic_inputs(StateRatioRules(exclude=("ZZ",)))
    hidden_total = comparison.copy()
    hidden_total.loc[hidden_total.geography_code == "CC", "surveillance_cases"] = np.nan
    with pytest.raises(ValueError, match="must be present"):
        synthetic_inputs(comparison=hidden_total)


def test_rules_reject_inconsistent_settings() -> None:
    with pytest.raises(ValueError, match="reference_year"):
        StateRatioRules(latent_years=(2012, 2018), reference_year=2020)
    with pytest.raises(ValueError, match="both excluded and included"):
        StateRatioRules(exclude=("AA",), include_partial=("AA",))
    with pytest.raises(ValueError, match="window_weighting"):
        StateRatioRules(window_weighting="cases")  # ty: ignore[invalid-argument-type]
        # The invalid value is the point of this test.


def test_outcome_group_names_the_widest_outcome() -> None:
    assert outcome_group(False, False) == "live_births"
    assert outcome_group(True, False) == "fetal_deaths"
    assert outcome_group(True, True) == "terminations"
    assert outcome_group("False", "True") == "terminations"
    with pytest.raises(ValueError):
        outcome_group(np.nan, False)


def test_tracked_files_give_the_counts_in_the_design_note() -> None:
    """The design note of 17 December 2026 states these counts.

    A rebuilt surveillance database or a new WONDER extract can change them.
    Update the note and this test together.
    """
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    described = inputs.describe()
    assert described["states"] == 51
    assert described["certificate_cells"] == 459
    assert described["certificate_cells_hidden"] == 86
    assert described["programmes"] == 36
    assert described["programmes_with_two_windows"] == 25
    assert described["windows"] == 61
    assert described["excluded_totals"]["definition changed between releases"] == 9
    assert set(inputs.states) - set(inputs.windows["geography_code"]) >= {"CA", "PA"}
    np.testing.assert_allclose(inputs.window_weights.sum(axis=1), 1.0)
    assert inputs.national is not None
    assert list(inputs.national["year"]) == list(range(2016, 2025))

    kept = load_state_ratio_inputs(
        StateRatioRules(keep_changed_definitions=True), data_dir=REPO_ROOT
    ).describe()
    assert kept["programmes_with_two_windows"] == 34
    assert kept["windows"] == 70
