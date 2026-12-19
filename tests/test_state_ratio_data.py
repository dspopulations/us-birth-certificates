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
    ANNUAL_TABLE,
    EARLIER_RELEASE,
    LATER_RELEASE,
    OTHER_TOTAL_BIRTHS_BAND,
    TOTALS_TABLE,
    StateRatioInputs,
    StateRatioRules,
    build_state_ratio_inputs,
    load_state_ratio_inputs,
    load_surveillance_frames,
    outcome_group,
    registry_window_overlap,
    registry_years,
    release_windows,
    window_correlation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATES = ("AA", "BB", "CC", "DD")
YEARS = tuple(range(2016, 2025))
OTHER_RELEASE = "other_release"
REGISTRIES = {"AA": "aa_registry", "DD": "dd_registry"}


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


def synthetic_other_release() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Totals of a release outside the fit, with their profiles.

    AA and BB have windows in the fit. DD has none and is statewide here. CC's
    period starts before the modelled years, and PR is not a state.
    """
    totals = pd.DataFrame(
        [
            _total(OTHER_RELEASE, "AA", 2014, 2018, 290, 200_000, statewide=None),
            _total(OTHER_RELEASE, "BB", 2016, 2020, 500, 400_000),
            _total(OTHER_RELEASE, "CC", 2010, 2014, 700, 600_000),
            _total(OTHER_RELEASE, "DD", 2016, 2019, 300, 640_000),
            _total(OTHER_RELEASE, "PR", 2016, 2020, 90, 100_000),
        ]
    )
    profiles = pd.DataFrame(
        [
            _profile(OTHER_RELEASE, "AA", True, False, "active"),
            # The fitted profile for BB counts terminations.
            _profile(OTHER_RELEASE, "BB", True, False, "passive_with_confirmation"),
            _profile(OTHER_RELEASE, "CC", False, False, "mixed"),
            _profile(OTHER_RELEASE, "DD", False, False, "mixed"),
        ]
    )
    return (
        pd.concat([synthetic_comparison(), totals], ignore_index=True),
        pd.concat([synthetic_profiles(), profiles], ignore_index=True),
    )


def _annual(source, code, year, cases, births=None):
    return {
        "source_id": source,
        "table_id": ANNUAL_TABLE,
        "geography_code": code,
        "period_start": year,
        "period_end": year,
        "surveillance_cases": cases,
        "surveillance_cases_suppressed": False,
        "surveillance_live_births": births,
        "statewide": None,
    }


def synthetic_registries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Annual series for AA, which prints live births, and DD, which does not."""
    rows = [
        _annual(REGISTRIES["AA"], "AA", year, 50 + year - 2012, 40_500)
        for year in range(2012, 2019)
    ]
    rows += [
        _annual(REGISTRIES["DD"], "DD", year, 200 + year - 2016)
        for year in range(2016, 2019)
    ]
    profiles = pd.DataFrame(
        [
            _profile(REGISTRIES["AA"], "AA", False, False, "active", "report"),
            _profile(REGISTRIES["DD"], "DD", True, True, "mixed", "report"),
        ]
    )
    return (
        pd.concat([synthetic_comparison(), pd.DataFrame(rows)], ignore_index=True),
        pd.concat([synthetic_profiles(), profiles], ignore_index=True),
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


def _earlier_total(code: str, births: int, statewide: bool | None) -> pd.DataFrame:
    """The synthetic totals with one earlier total's births and status changed."""
    comparison = synthetic_comparison()
    comparison["statewide"] = comparison["statewide"].astype(object)
    row = (comparison.source_id == EARLIER_RELEASE) & (
        comparison.geography_code == code
    )
    comparison.loc[row, "surveillance_live_births"] = births
    comparison.loc[row, "statewide"] = statewide
    return comparison


@pytest.mark.parametrize(
    ("births", "statewide", "reason"),
    [
        # AA's later window has 40,000 live births a year.
        (80_000, None, "live births per year differ from the later release"),
        (260_000, None, "live births per year differ from the later release"),
        (180_000, None, None),
        (250_000, None, None),
        # The release's own status decides when it gives one.
        (80_000, True, None),
        (200_000, False, "not statewide"),
    ],
)
def test_an_earlier_total_must_cover_the_state(
    births: int, statewide: bool | None, reason: str | None
) -> None:
    assert OTHER_TOTAL_BIRTHS_BAND == (0.9, 1.25)
    inputs = synthetic_inputs(comparison=_earlier_total("AA", births, statewide))
    aa = inputs.windows.loc[inputs.windows.geography_code == "AA"]
    dropped = inputs.excluded.loc[inputs.excluded.geography_code == "AA"]
    if reason is None:
        assert list(aa["period_start"]) == [2012, 2018]
        assert dropped.empty
    else:
        assert list(aa["period_start"]) == [2018]
        assert list(dropped["reason"]) == [reason]
        assert list(dropped["source_id"]) == [EARLIER_RELEASE]
        assert inputs.describe()["programmes_with_two_windows"] == 1


@pytest.mark.parametrize("end", [2011, 2010])
def test_a_total_that_ends_before_it_starts_is_rejected(end: int) -> None:
    # The coverage rule divides by the period's length. A reversed period must
    # stop the load, not divide by zero or drop the total as too small.
    comparison = _earlier_total("AA", 200_000, None)
    row = (comparison.source_id == EARLIER_RELEASE) & (
        comparison.geography_code == "AA"
    )
    comparison.loc[row, "period_end"] = end
    with pytest.raises(ValueError, match="ends before it starts"):
        synthetic_inputs(comparison=comparison)


def test_a_partial_programme_keeps_its_earlier_total() -> None:
    """A programme that a scenario adds is not statewide in any release."""
    earlier = _total(EARLIER_RELEASE, "CC", 2012, 2016, 300, 200_000, statewide=False)
    comparison = pd.concat(
        [synthetic_comparison(), pd.DataFrame([earlier])], ignore_index=True
    )
    comparison["statewide"] = comparison["statewide"].astype(object)
    comparison.loc[comparison.geography_code == "CC", "statewide"] = False
    profiles = pd.concat(
        [
            synthetic_profiles(),
            pd.DataFrame([_profile(EARLIER_RELEASE, "CC", False, False, "mixed")]),
        ],
        ignore_index=True,
    )
    rules = StateRatioRules(include_partial=("CC",))
    inputs = synthetic_inputs(rules, comparison=comparison, profiles=profiles)
    cc = inputs.windows.loc[inputs.windows.geography_code == "CC"]
    assert list(cc["period_start"]) == [2012, 2018]
    with_rule = synthetic_inputs(comparison=comparison, profiles=profiles)
    assert "CC" not in set(with_rule.windows["geography_code"])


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


def test_release_windows_follow_the_fit() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_other_release()
    windows, weights, excluded = release_windows(
        inputs, comparison, profiles, [OTHER_RELEASE]
    )
    assert list(windows["geography_code"]) == ["AA", "BB", "DD"]
    assert list(windows["state_idx"]) == [0, 1, 3]
    assert list(windows["in_fit"]) == [True, True, False]
    assert list(windows["fitted_windows"]) == [2, 2, 0]
    assert list(windows["period_years"]) == [5, 5, 4]
    # AA: 2014 to 2016 lie in its first window and 2018 in its second.
    assert list(windows["shared_years"]) == [4, 3, 0]
    assert list(windows["outcome_group"]) == [
        "fetal_deaths",
        "fetal_deaths",
        "live_births",
    ]
    differs = windows["definition_differs"]
    assert differs.iloc[0] is False or not differs.iloc[0]
    assert bool(differs.iloc[1]) and pd.isna(differs.iloc[2])
    # The extract has no births for 2014 and 2015, so AA weights years equally.
    assert list(windows["weighting"]) == ["equal", "births", "births"]
    assert weights.shape == (3, len(inputs.years))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    np.testing.assert_allclose(weights[0, 2:7], 0.2)
    assert set(inputs.windows.columns) <= set(windows.columns)
    assert dict(zip(excluded["geography_code"], excluded["reason"], strict=True)) == {
        "CC": "outside the modelled years",
        "PR": "not a state",
    }


@pytest.mark.parametrize(
    ("statewide", "reason"),
    [(False, "not statewide"), (None, "statewide status unknown")],
)
def test_release_windows_need_a_statewide_programme_outside_the_fit(
    statewide: bool | None, reason: str
) -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_other_release()
    comparison["statewide"] = comparison["statewide"].astype(object)
    row = (comparison["source_id"] == OTHER_RELEASE) & (
        comparison["geography_code"] == "DD"
    )
    comparison.loc[row, "statewide"] = statewide
    windows, _, excluded = release_windows(
        inputs, comparison, profiles, [OTHER_RELEASE]
    )
    assert "DD" not in set(windows["geography_code"])
    assert excluded.set_index("geography_code").at["DD", "reason"] == reason


@pytest.mark.parametrize(
    ("births", "statewide", "reason"),
    [
        (200_000, False, "not statewide"),
        (80_000, None, "live births per year differ from the later release"),
    ],
)
def test_release_windows_need_a_total_that_covers_the_state(
    births: int, statewide: bool | None, reason: str
) -> None:
    """A programme in the fit can still print a total for part of the state."""
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_other_release()
    comparison["statewide"] = comparison["statewide"].astype(object)
    row = (comparison["source_id"] == OTHER_RELEASE) & (
        comparison["geography_code"] == "AA"
    )
    comparison.loc[row, "surveillance_live_births"] = births
    comparison.loc[row, "statewide"] = statewide
    windows, weights, excluded = release_windows(
        inputs, comparison, profiles, [OTHER_RELEASE]
    )
    assert list(windows["geography_code"]) == ["BB", "DD"]
    assert weights.shape[0] == 2
    assert excluded.set_index("geography_code").at["AA", "reason"] == reason


def test_release_windows_reject_bad_requests() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_other_release()
    with pytest.raises(ValueError, match="at least one release"):
        release_windows(inputs, comparison, profiles, [])
    with pytest.raises(ValueError, match="already in the fit"):
        release_windows(inputs, comparison, profiles, [LATER_RELEASE])
    with pytest.raises(ValueError, match="no race_ethnicity totals"):
        release_windows(inputs, comparison, profiles, ["missing_release"])
    with pytest.raises(ValueError, match="no programme profile"):
        release_windows(
            inputs,
            comparison,
            profiles.loc[profiles["source_id"] != OTHER_RELEASE],
            [OTHER_RELEASE],
        )
    only_excluded = comparison.loc[
        (comparison["source_id"] != OTHER_RELEASE)
        | comparison["geography_code"].isin(["CC", "PR"])
    ]
    with pytest.raises(ValueError, match="can be predicted"):
        release_windows(inputs, only_excluded, profiles, [OTHER_RELEASE])


def test_registry_years_keep_years_with_a_certificate_count() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_registries()
    registry = registry_years(inputs, comparison, profiles, REGISTRIES)
    assert list(registry["geography_code"]) == ["AA"] * 3 + ["DD"] * 3
    assert list(registry["year"]) == [2016, 2017, 2018] * 2
    assert (registry["period_start"] == registry["year"]).all()
    assert (registry["period_end"] == registry["year"]).all()
    assert list(registry["cases"]) == [54, 55, 56, 200, 201, 202]
    # AA has fitted windows for 2012 to 2016 and 2018 to 2022. DD has none.
    assert list(registry["in_fitted_window"]) == [True, False, True] + [False] * 3
    assert list(registry["births_basis"]) == ["registry"] * 3 + ["certificate"] * 3
    assert list(registry["outcome_group"]) == ["live_births"] * 3 + ["terminations"] * 3
    assert list(registry["case_finding"]) == ["active"] * 3 + ["mixed"] * 3
    aa, dd = registry.iloc[:3], registry.iloc[3:]
    assert (aa["live_births"] == 40_500).all()
    assert list(aa["certificate_births"]) == [40_000, 40_100, 40_200]
    assert list(aa["certificate_cases"]) == [20, 20, 20]
    # DD prints no live births, and the source hides its 2017 certificate count.
    assert list(dd["live_births"]) == list(dd["certificate_births"])
    assert list(dd["certificate_hidden"]) == [False, True, False]
    assert pd.isna(dd["certificate_cases"].iloc[1])
    assert dd["certificate_cases"].iloc[0] == 80


def test_registry_years_reject_bad_series() -> None:
    inputs = synthetic_inputs()
    comparison, profiles = synthetic_registries()
    aa = {"AA": REGISTRIES["AA"]}

    def changed(**values) -> pd.DataFrame:
        frame = comparison.copy()
        row = (frame["source_id"] == REGISTRIES["AA"]) & (frame["period_start"] == 2017)
        for name, value in values.items():
            frame.loc[row, name] = value
        return frame

    with pytest.raises(ValueError, match="at least one registry"):
        registry_years(inputs, comparison, profiles, {})
    with pytest.raises(ValueError, match="not a state in the fit"):
        registry_years(inputs, comparison, profiles, {"PR": REGISTRIES["AA"]})
    with pytest.raises(ValueError, match="no annual series"):
        registry_years(inputs, comparison, profiles, {"BB": REGISTRIES["AA"]})
    with pytest.raises(ValueError, match="no programme profile"):
        registry_years(inputs, comparison, synthetic_profiles(), aa)
    with pytest.raises(ValueError, match="more than one year"):
        registry_years(inputs, changed(period_end=2018), profiles, aa)
    with pytest.raises(ValueError, match="more than once"):
        registry_years(
            inputs, changed(period_start=2016, period_end=2016), profiles, aa
        )
    with pytest.raises(ValueError, match="count is missing"):
        registry_years(inputs, changed(surveillance_cases=np.nan), profiles, aa)
    with pytest.raises(ValueError, match="statewide band"):
        registry_years(inputs, changed(surveillance_live_births=30_000), profiles, aa)
    early = comparison.loc[
        (comparison["source_id"] != REGISTRIES["AA"])
        | (comparison["period_start"] < 2016)
    ]
    with pytest.raises(ValueError, match="no year with a certificate count"):
        registry_years(inputs, early, profiles, aa)


def test_registry_window_overlap_sums_complete_windows() -> None:
    inputs = synthetic_inputs()
    comparison, _ = synthetic_registries()
    overlap = registry_window_overlap(inputs, comparison, REGISTRIES)
    # DD has no fitted window, so only AA's two windows appear.
    assert list(overlap["geography_code"]) == ["AA", "AA"]
    assert list(overlap["period_start"]) == [2012, 2018]
    first, second = overlap.iloc[0], overlap.iloc[1]
    assert first["registry_cases"] == 50 + 51 + 52 + 53 + 54
    assert first["registry_to_window"] == pytest.approx(260 / 280)
    # The registry series stops in 2018, before the second window ends.
    assert np.isnan(second["registry_cases"])
    assert np.isnan(second["registry_to_window"])


def test_tracked_files_give_the_counts_in_the_design_note() -> None:
    """Counts on the tracked files of 19 December 2026.

    The design note of 17 December 2026 states 25 programmes with two
    windows. The rule on the coverage of other totals then drops Minnesota's
    earlier window. A rebuilt surveillance database or a new WONDER extract
    can change the counts. Update the model inventory and this test together.
    """
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    described = inputs.describe()
    assert described["states"] == 51
    assert described["certificate_cells"] == 459
    assert described["certificate_cells_hidden"] == 86
    assert described["programmes"] == 36
    assert described["programmes_with_two_windows"] == 24
    assert described["windows"] == 60
    assert described["excluded_totals"]["definition changed between releases"] == 9
    # Minnesota's 2012-2016 total has 39% of the later window's births a year.
    differs = inputs.excluded.loc[
        inputs.excluded["reason"]
        == "live births per year differ from the later release"
    ]
    assert differs[["geography_code", "period_start"]].to_numpy().tolist() == [
        ["MN", 2012]
    ]
    assert list(
        inputs.windows.loc[inputs.windows.geography_code == "MN", "period_start"]
    ) == [2018]
    assert set(inputs.states) - set(inputs.windows["geography_code"]) >= {"CA", "PA"}
    np.testing.assert_allclose(inputs.window_weights.sum(axis=1), 1.0)
    assert inputs.national is not None
    assert list(inputs.national["year"]) == list(range(2016, 2025))

    kept = load_state_ratio_inputs(
        StateRatioRules(keep_changed_definitions=True), data_dir=REPO_ROOT
    ).describe()
    # Louisiana's earlier total has 89% of the later window's births a year.
    assert kept["programmes_with_two_windows"] == 32
    assert kept["windows"] == 68
    assert (
        kept["excluded_totals"]["live births per year differ from the later release"]
        == 2
    )


def test_tracked_files_give_the_counts_for_the_comparisons() -> None:
    """Counts on the tracked files of 18 December 2026.

    A rebuilt surveillance database can change them. Update this test and the
    model inventory together.
    """
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    comparison, profiles = load_surveillance_frames(REPO_ROOT)
    windows, weights, excluded = release_windows(inputs, comparison, profiles)
    assert windows.groupby("source_id").size().to_dict() == {
        "nbdpn_2022_state_data_pdf": 29,
        "nbdpn_2024_data_directory_pdf": 31,
    }
    assert set(windows.loc[~windows["in_fit"], "geography_code"]) == {"NH", "NV"}
    assert windows.groupby("fitted_windows").size().to_dict() == {0: 2, 1: 19, 2: 39}
    assert int(windows["definition_differs"].sum()) == 9
    assert len(excluded) == 12
    # The 2024 release marks South Carolina's total as not statewide.
    carolina = excluded.loc[excluded["geography_code"] == "SC"].iloc[0]
    assert carolina["reason"] == "not statewide"
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)

    registry = registry_years(inputs, comparison, profiles)
    assert registry.groupby("geography_code").size().to_dict() == {
        "MI": 7,
        "NY": 7,
        "TX": 8,
    }
    assert int((~registry["in_fitted_window"]).sum()) == 5
    by_state = registry.groupby("geography_code")["births_basis"].first().to_dict()
    assert by_state == {"MI": "registry", "NY": "registry", "TX": "certificate"}
    assert not registry["certificate_hidden"].any()

    overlap = registry_window_overlap(inputs, comparison).set_index(
        ["geography_code", "period_start"]
    )
    assert len(overlap) == 5
    assert overlap.at[("TX", 2018), "registry_cases"] == 2835
    assert overlap.at[("TX", 2018), "window_cases"] == 2824
    assert overlap.at[("MI", 2018), "registry_to_window"] == pytest.approx(727 / 794)


def _shared_year_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The other release without CC, whose period starts before the model's years."""
    comparison, profiles = synthetic_other_release()
    early = (comparison.source_id == OTHER_RELEASE) & (
        comparison.geography_code == "CC"
    )
    return comparison.loc[~early].reset_index(drop=True), profiles


def shared_year_inputs(rules: StateRatioRules | None = None) -> StateRatioInputs:
    """Synthetic inputs in which AA has three windows, two pairs sharing years."""
    comparison, profiles = _shared_year_frames()
    return build_state_ratio_inputs(
        synthetic_wonder(),
        comparison,
        profiles,
        rules or StateRatioRules(other_releases=(OTHER_RELEASE,)),
    )


def test_window_correlation_is_the_share_of_years_in_common() -> None:
    windows = pd.DataFrame(
        {
            "geography_code": ["AA", "AA", "AA", "AA", "BB"],
            "period_start": [2012, 2014, 2018, 2012, 2014],
            "period_end": [2016, 2018, 2022, 2015, 2018],
        }
    )
    correlation = window_correlation(windows)
    np.testing.assert_allclose(np.diag(correlation), 1.0)
    np.testing.assert_allclose(correlation, correlation.T)
    assert correlation[0, 1] == pytest.approx(3 / 5)
    assert correlation[1, 2] == pytest.approx(1 / 5)
    assert correlation[0, 2] == 0
    # Four years inside five: the geometric mean of the two lengths.
    assert correlation[0, 3] == pytest.approx(4 / np.sqrt(20))
    assert correlation[1, 3] == pytest.approx(2 / np.sqrt(20))
    # The same years in another programme share no cases.
    assert correlation[1, 4] == 0
    assert np.linalg.eigvalsh(correlation).min() > 0


def test_main_rules_give_independent_windows() -> None:
    inputs = synthetic_inputs()
    np.testing.assert_array_equal(inputs.window_correlation, np.eye(5))
    assert inputs.describe()["windows_sharing_years"] == 0


def test_other_releases_add_windows_that_share_years() -> None:
    inputs = shared_year_inputs()
    windows = inputs.windows
    assert list(windows["geography_code"]) == ["AA", "AA", "AA", "BB", "BB", "CC"]
    aa = windows.loc[windows.geography_code == "AA"]
    assert list(aa["period_start"]) == [2012, 2014, 2018]
    assert list(aa["source_id"]) == [EARLIER_RELEASE, OTHER_RELEASE, LATER_RELEASE]
    assert inputs.window_weights.shape == (6, 13)
    np.testing.assert_allclose(inputs.window_weights.sum(axis=1), 1.0)
    correlation = inputs.window_correlation
    assert correlation[0, 1] == pytest.approx(0.6)
    assert correlation[1, 2] == pytest.approx(0.2)
    assert np.count_nonzero(correlation) == 6 + 4
    assert inputs.describe()["windows_sharing_years"] == 3

    # BB's recorded definition differs in the other release. DD has no
    # programme in the later release, and PR is not a state.
    other = inputs.excluded.loc[inputs.excluded.source_id == OTHER_RELEASE]
    assert dict(zip(other["geography_code"], other["reason"], strict=True)) == {
        "BB": "definition changed between releases",
        "DD": "programme not in the later release",
        "PR": "not a state",
    }
    kept = shared_year_inputs(
        StateRatioRules(other_releases=(OTHER_RELEASE,), keep_changed_definitions=True)
    )
    bb = kept.windows.loc[kept.windows.geography_code == "BB"]
    assert list(bb["period_start"]) == [2012, 2016, 2018]
    assert list(bb["outcome_group"]) == ["terminations", "fetal_deaths", "terminations"]
    assert kept.describe()["windows_sharing_years"] == 5
    assert kept.rules.to_dict()["other_releases"] == [OTHER_RELEASE]


def test_other_releases_reject_bad_requests() -> None:
    with pytest.raises(ValueError, match="twice"):
        StateRatioRules(other_releases=(OTHER_RELEASE, OTHER_RELEASE))
    with pytest.raises(ValueError, match="earlier or the later"):
        StateRatioRules(other_releases=(LATER_RELEASE,))
    comparison, profiles = synthetic_other_release()
    rules = StateRatioRules(other_releases=(OTHER_RELEASE,))
    # CC's total in the other release starts before the modelled years.
    with pytest.raises(ValueError, match="cover every window"):
        build_state_ratio_inputs(synthetic_wonder(), comparison, profiles, rules)
    with pytest.raises(ValueError, match="no race_ethnicity totals"):
        synthetic_inputs(StateRatioRules(other_releases=("unknown_release",)))
    repeated, profiles = _shared_year_frames()
    same = (repeated.source_id == OTHER_RELEASE) & (repeated.geography_code == "AA")
    repeated.loc[same, ["period_start", "period_end"]] = [2018, 2022]
    with pytest.raises(ValueError, match="same period"):
        build_state_ratio_inputs(synthetic_wonder(), repeated, profiles, rules)


def test_tracked_files_give_the_overlapping_windows() -> None:
    inputs = load_state_ratio_inputs(
        StateRatioRules(
            other_releases=(
                "nbdpn_2022_state_data_pdf",
                "nbdpn_2024_data_directory_pdf",
            )
        ),
        data_dir=REPO_ROOT,
    )
    described = inputs.describe()
    assert described["programmes"] == 36
    assert described["windows"] == 109
    assert described["windows_sharing_years"] == 100
    per_programme = inputs.windows.groupby("geography_code").size()
    assert per_programme.value_counts().to_dict() == {4: 17, 2: 10, 3: 6, 1: 3}
    correlation = inputs.window_correlation
    assert np.linalg.eigvalsh(correlation).min() > 0.01
    # Two five-year windows two years apart share three years.
    new_york = inputs.windows.index[inputs.windows.geography_code == "NY"]
    np.testing.assert_allclose(
        correlation[np.ix_(new_york, new_york)],
        [[1, 0.6, 0.2, 0], [0.6, 1, 0.6, 0.2], [0.2, 0.6, 1, 0.6], [0, 0.2, 0.6, 1]],
    )
    # Texas prints four years in two releases: 2014-2017 and 2016-2019.
    texas = inputs.windows.index[inputs.windows.geography_code == "TX"]
    assert correlation[texas[1], texas[2]] == pytest.approx(2 / 4)
    assert correlation[texas[0], texas[1]] == pytest.approx(3 / np.sqrt(20))
    reasons = inputs.excluded.loc[
        inputs.excluded.source_id.isin(inputs.rules.other_releases), "reason"
    ]
    # California and Hawaii are not statewide, and the 2024 release marks
    # South Carolina's total as not statewide. New Hampshire, New Mexico,
    # Nevada and West Virginia have no total in the later release.
    assert reasons.value_counts().to_dict() == {
        "definition changed between releases": 9,
        "programme not in the later release": 6,
        "not a state": 4,
        "not statewide": 4,
    }
