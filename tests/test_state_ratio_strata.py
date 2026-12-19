# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the counts by maternal age and race beside the state ratio model.

AI-assisted by Claude Code (Fable 5.2).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from dspopulations_us_birth_certificates.selection.state_ratio import (  # noqa: E402
    StateRatioSpecification,
    draw_state_ratio_truth,
    expected_counts,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (  # noqa: E402
    EARLIER_RELEASE,
    LATER_RELEASE,
    load_state_ratio_inputs,
)
from dspopulations_us_birth_certificates.selection.state_ratio_strata import (  # noqa: E402
    AGE_STRATUM,
    AGE_TABLE,
    DECEMBER_BLACK_TO_WHITE,
    RACE_STRATUM,
    RACE_TABLE,
    age_group_windows,
    age_prevalence_relation,
    load_strata_frames,
    load_wonder_state_race,
    pooled_rate_ratio,
    predict_age_groups,
    predict_race_split,
    race_group_states,
    strata_input_paths,
    summarise_age_groups,
)

from .test_state_ratio_checks import _known_posterior  # noqa: E402
from .test_state_ratio_data import synthetic_inputs  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
# Cases and live births for mothers under 35, then for mothers 35 or over.
# The windows are those of ``synthetic_inputs``, in its order.
AGE_COUNTS = (
    (EARLIER_RELEASE, "AA", 2012, 2016, (140, 170_000), (140, 30_000)),
    (LATER_RELEASE, "AA", 2018, 2022, (150, 160_000), (150, 40_000)),
    (EARLIER_RELEASE, "BB", 2012, 2015, (258, 280_000), (172, 40_000)),
    # These live births sum to 120,000. The window has 400,000.
    (LATER_RELEASE, "BB", 2018, 2022, (300, 100_000), (200, 20_000)),
    # Twenty of this window's 700 cases have no stated age.
    (LATER_RELEASE, "CC", 2018, 2021, (400, 420_000), (280, 60_000)),
)
# Surveillance cases and live births for White, then Black, mothers.
RACE_COUNTS = (
    ("AA", 2018, 2022, (180, 120_000), (60, 40_000)),
    ("BB", 2018, 2022, (300, 220_000), (150, 100_000)),
    ("CC", 2018, 2021, (400, 300_000), (90, 60_000)),
)
# Certificate births and cases for White, then Black, mothers.
CERTIFICATE_RACE = {
    "AA": ((216_000, 100), (72_000, 25)),
    "BB": ((400_000, 120), (180_000, 40)),
    "CC": ((500_000, 150), (100_000, 30)),
    "DD": ((300_000, 90), (50_000, None)),
}


def _stratum(source, code, start, end, table, kind, stratum, cases, births):
    return {
        "source_id": source,
        "table_id": table,
        "geography_code": code,
        "period_start": start,
        "period_end": end,
        "stratum_type": kind,
        "stratum": stratum,
        "cases": cases,
        "cases_suppressed": cases is None,
        "live_births": births,
    }


def synthetic_estimates() -> pd.DataFrame:
    """Counts by maternal age and race, in the form of the estimates file."""
    rows = []
    for source, code, start, end, younger, older in AGE_COUNTS:
        key = (source, code, start, end, AGE_TABLE, AGE_STRATUM)
        rows.append(_stratum(*key, "lt35", *younger))
        rows.append(_stratum(*key, "ge35", *older))
        rows.append(_stratum(*key, "all", younger[0] + older[0], younger[1] + older[1]))
    for code, start, end, white, black in RACE_COUNTS:
        key = (LATER_RELEASE, code, start, end, RACE_TABLE, RACE_STRATUM)
        rows.append(_stratum(*key, "nh_white", *white))
        rows.append(_stratum(*key, "nh_black", *black))
        rows.append(_stratum(*key, "hispanic", 40, 30_000))
    return pd.DataFrame(rows)


def synthetic_certificate_race() -> pd.DataFrame:
    """Certificate counts by race, in the form ``load_wonder_state_race`` gives."""
    rows = []
    for code, groups in CERTIFICATE_RACE.items():
        for group, (births, cases) in zip(
            ("nh_white", "nh_black"), groups, strict=True
        ):
            rows.append(
                {
                    "geography_code": code,
                    "group": group,
                    "births": births,
                    "cases": cases,
                    "hidden": cases is None,
                }
            )
    frame = pd.DataFrame(rows)
    frame["cases"] = frame["cases"].astype("Int64")
    return frame


def _change(frame: pd.DataFrame, code: str, stratum: str, **values) -> pd.DataFrame:
    """Change the later-release row of one programme and group."""
    out = frame.copy()
    rows = (
        (out["geography_code"] == code)
        & (out["stratum"] == stratum)
        & (out["source_id"] == LATER_RELEASE)
    )
    assert rows.sum() == 1
    for name, value in values.items():
        out[name] = out[name].astype(object)
        out.loc[rows, name] = value
    return out


def _known_fit(seed: int = 5, *, draws: int = 400, prevalence=None, **truth_values):
    inputs = synthetic_inputs()
    truth = draw_state_ratio_truth(inputs, seed=seed, **truth_values)
    expected = expected_counts(inputs, truth)
    if prevalence is not None:
        expected = {**expected, "surveillance_prevalence": prevalence}
    idata = _known_posterior(expected, truth, certificate_years=9, draws=draws)
    return inputs, truth, expected, idata


def test_age_group_windows_mark_unusable_counts() -> None:
    inputs = synthetic_inputs()
    estimates = synthetic_estimates()
    windows = age_group_windows(inputs, estimates)
    assert list(windows["geography_code"]) == ["AA", "AA", "BB", "BB", "CC"]
    assert list(windows["usable"]) == [True, True, True, False, True]
    assert (
        windows.loc[3, "reason"] == "live births by age group do not sum to the total"
    )
    assert windows["reason"].isna().sum() == 4
    assert list(windows["cases_ge35"]) == [140, 150, 172, 200, 280]
    assert list(windows["live_births_lt35"]) == [
        170_000,
        160_000,
        280_000,
        100_000,
        420_000,
    ]
    # The fitted totals stay beside the counts by age.
    assert list(windows["cases"]) == list(inputs.windows["cases"])

    def reason(changed: pd.DataFrame) -> str:
        return age_group_windows(inputs, changed).loc[1, "reason"]

    older = (estimates["geography_code"] == "AA") & (estimates["stratum"] == "ge35")
    assert reason(estimates.loc[~older]) == "no counts by maternal age"
    hidden = _change(estimates, "AA", "ge35", cases=None, cases_suppressed=True)
    assert reason(hidden) == "an age group count is hidden"
    no_births = _change(estimates, "AA", "lt35", live_births=np.nan)
    assert reason(no_births) == "live births by age group are not printed"
    no_cases = _change(_change(estimates, "AA", "ge35", cases=0), "AA", "lt35", cases=0)
    assert reason(no_cases) == "no case with a stated age"

    twice = pd.concat([estimates, estimates.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="appears twice"):
        age_group_windows(inputs, twice)
    with pytest.raises(ValueError, match="missing columns"):
        age_group_windows(inputs, estimates.drop(columns="stratum_type"))
    with pytest.raises(ValueError, match="whole number"):
        age_group_windows(inputs, _change(estimates, "AA", "ge35", cases=1.5))


def test_pooled_rate_ratio_pools_before_dividing() -> None:
    windows = age_group_windows(synthetic_inputs(), synthetic_estimates())
    chosen = windows.loc[[2, 4]]
    known = ((172 + 280) / 100_000) / ((258 + 400) / 700_000)
    np.testing.assert_allclose(pooled_rate_ratio(chosen), known)
    empty = chosen.assign(cases_ge35=0)
    with pytest.raises(ValueError, match="cases in both age groups"):
        pooled_rate_ratio(empty)


def test_age_predictions_match_known_values() -> None:
    inputs, truth, expected, idata = _known_fit()
    windows = age_group_windows(inputs, synthetic_estimates())
    out = predict_age_groups(idata, inputs, windows, seed=1)
    assert list(out["stated_age_cases"].astype("Float64").fillna(-1)) == [
        280,
        300,
        430,
        -1,
        680,
    ]

    # The first window is AA's. The other states' usable windows are BB's
    # earlier window and CC's window.
    ratio = ((172 + 280) / 100_000) / ((258 + 400) / 700_000)
    relative = 1 + (ratio - 1) * np.array([30 / 200, 40 / 320, 60 / 480])
    first = out.iloc[0]
    np.testing.assert_allclose(first["pooled_rate_ratio"], ratio)
    np.testing.assert_allclose(first["live_birth_share_ge35"], 0.15)
    np.testing.assert_allclose(first["observed_share_ge35"], 0.5)
    np.testing.assert_allclose(
        first["observed_rate_ratio"], (140 / 30_000) / (140 / 170_000)
    )
    np.testing.assert_allclose(
        first["predicted_share_ge35"], ratio * 0.15 / relative[0]
    )
    average = (320_000 * relative[1] + 480_000 * relative[2]) / 800_000
    np.testing.assert_allclose(first["age_expected_relative"], relative[0] / average)
    # The reference uses every window of the other states, usable or not.
    reference = 200_000 * (430 + 560 + 700) / (320_000 + 400_000 + 480_000)
    np.testing.assert_allclose(first["reference_mean"], reference)
    np.testing.assert_allclose(first["reference_log_error"], np.log(reference / 280))
    np.testing.assert_allclose(
        first["age_reference_mean"], reference * relative[0] / average
    )

    usable = out["usable"].to_numpy()
    assert (
        out.loc[usable, "predicted_share_lower_89"]
        .lt(out.loc[usable, "predicted_share_ge35"])
        .all()
    )
    assert (
        out.loc[usable, "predicted_share_upper_89"]
        .gt(out.loc[usable, "predicted_share_ge35"])
        .all()
    )
    assert out.loc[usable, "position"].between(0, 1).all()
    assert out.loc[usable, "covered"].notna().all()
    unusable = out.iloc[3]
    assert np.isnan(unusable["predicted_share_ge35"])
    assert pd.isna(unusable["covered"])
    assert unusable["reference_mean"] > 0

    births = inputs.windows["live_births"].to_numpy(dtype=float)
    np.testing.assert_allclose(
        out["fitted_rate_per_10000"],
        1e4 * expected["surveillance_expected"] / births,
        rtol=1e-12,
    )
    type_effect = np.array(
        [0.0, 0.0]
        + [
            truth.outcome_effect["terminations"]
            + truth.case_finding_effect["passive_with_confirmation"]
        ]
        * 2
        + [truth.outcome_effect["live_births"] + truth.case_finding_effect["mixed"]]
    )
    np.testing.assert_allclose(
        out["fitted_prevalence_per_10000"],
        1e4 * expected["surveillance_expected"] / (births * np.exp(type_effect)),
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="fitted windows in their order"):
        predict_age_groups(idata, inputs, windows.iloc[::-1])
    with pytest.raises(ValueError, match="no window has usable counts"):
        predict_age_groups(idata, inputs, windows.assign(usable=False))


def test_age_interval_widens_with_the_extra_spread() -> None:
    inputs, _, _, idata = _known_fit(draws=2000, surveillance_extra_cv=0.3)
    windows = age_group_windows(inputs, synthetic_estimates())
    spread = predict_age_groups(idata, inputs, windows, seed=1)
    chance = predict_age_groups(
        idata, inputs, windows, StateRatioSpecification(likelihood="poisson"), seed=1
    )
    np.testing.assert_allclose(
        spread["predicted_share_ge35"], chance["predicted_share_ge35"]
    )
    usable = spread["usable"].to_numpy()

    def width(frame: pd.DataFrame) -> pd.Series:
        return (
            frame["predicted_share_upper_89"] - frame["predicted_share_lower_89"]
        ).loc[usable]

    assert (width(spread) > 1.2 * width(chance)).all()


def test_age_summary_counts_usable_windows() -> None:
    inputs, _, _, idata = _known_fit()
    windows = age_group_windows(inputs, synthetic_estimates())
    predictions = predict_age_groups(idata, inputs, windows, seed=1)
    summary = summarise_age_groups(predictions)
    assert list(summary["grouping"].unique()) == [
        "all",
        "source_id",
        "outcome_group",
        "case_finding",
    ]
    overall = summary.iloc[0]
    assert (overall["programmes"], overall["windows"]) == (3, 4)
    usable = predictions.loc[predictions["usable"]]
    np.testing.assert_allclose(overall["pooled_rate_ratio"], pooled_rate_ratio(usable))
    np.testing.assert_allclose(
        overall["coverage"], usable["covered"].astype(float).mean()
    )
    np.testing.assert_allclose(
        overall["reference_mean_abs_log_error"],
        usable["reference_log_error"].abs().mean(),
    )
    np.testing.assert_allclose(
        overall["age_reference_mean_abs_log_error"],
        usable["age_reference_log_error"].abs().mean(),
    )
    by_release = summary.loc[summary["grouping"] == "source_id"].set_index("level")
    assert by_release["windows"].to_dict() == {EARLIER_RELEASE: 2, LATER_RELEASE: 2}


def test_age_relation_recovers_a_known_slope() -> None:
    inputs = synthetic_inputs()
    windows = age_group_windows(inputs, synthetic_estimates())
    # Each programme's latest usable window: AA's later, BB's earlier and CC's.
    latest = windows.loc[[1, 2, 4]]
    ratio = pooled_rate_ratio(latest)
    relative = 1 + (ratio - 1) * np.array([40 / 200, 40 / 320, 60 / 480])
    level = np.append(0.0015 * relative**0.5, 0.0015)
    prevalence = np.tile(level[:, None], (1, len(inputs.years)))
    _, _, _, idata = _known_fit(prevalence=prevalence, draws=3)
    relation = age_prevalence_relation(idata, inputs, windows).set_index("measure")
    spread = np.log(relative).std(ddof=1)
    np.testing.assert_allclose(relation.loc["slope", "value"], 0.5)
    np.testing.assert_allclose(relation.loc["correlation", "value"], 1.0)
    np.testing.assert_allclose(relation.loc["sd_log_prevalence", "value"], spread / 2)
    np.testing.assert_allclose(
        relation.loc["sd_log_prevalence_age_adjusted", "value"], spread / 2
    )
    np.testing.assert_allclose(relation.loc["sd_log_age_expected", "value"], spread)
    np.testing.assert_allclose(relation.loc["slope", ["lower_89", "upper_89"]], 0.5)
    assert np.isnan(relation.loc["observed_correlation", "lower_89"])
    assert abs(relation.loc["observed_correlation", "value"]) <= 1
    assert set(relation["programmes"]) == {3}
    np.testing.assert_allclose(relation["pooled_rate_ratio"], ratio)

    fewer = windows.assign(usable=windows["geography_code"] != "CC")
    with pytest.raises(ValueError, match="three programmes"):
        age_prevalence_relation(idata, inputs, fewer)


def test_age_relation_does_not_depend_on_the_index_labels() -> None:
    inputs, _, _, idata = _known_fit(draws=50)
    windows = age_group_windows(inputs, synthetic_estimates())
    relation = age_prevalence_relation(idata, inputs, windows)
    # The same rows in the same order, with labels that are not positions.
    relabelled = windows.set_axis(windows.index[::-1])
    pd.testing.assert_frame_equal(
        age_prevalence_relation(idata, inputs, relabelled), relation
    )


def test_wonder_state_race_reads_the_two_groups(tmp_path: Path) -> None:
    def row(state, race, hisp, births, cases, status):
        return {
            "state": state,
            "race6": race,
            "hisp": hisp,
            "births": births,
            "births_status": "observed",
            "ds_cp": cases,
            "ds_cp_status": status,
        }

    no, yes = "Not Hispanic or Latino", "Hispanic or Latino"
    rows = [
        row("Alabama", "White", no, 300_000, 120, "observed"),
        row("Alabama", "Black or African American", no, 150_000, None, "suppressed"),
        row("Alabama", "White", yes, 40_000, 30, "observed"),
        row("Alabama", "Asian", no, 9_000, None, "suppressed"),
        row("Alaska", "White", no, 50_000, 20, "observed"),
        row("Alaska", "Black or African American", no, 3_000, 0, "zero"),
    ]
    path = tmp_path / "race.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    frame = load_wonder_state_race(path)
    assert list(frame["geography_code"]) == ["AL", "AL", "AK", "AK"]
    assert list(frame["group"]) == ["nh_white", "nh_black", "nh_white", "nh_black"]
    assert list(frame["births"]) == [300_000, 150_000, 50_000, 3_000]
    assert list(frame["hidden"]) == [False, True, False, False]
    assert list(frame["cases"].astype("Float64").fillna(-1)) == [120, -1, 20, 0]

    def fails(changed: list[dict], match: str) -> None:
        pd.DataFrame(changed).to_csv(path, index=False)
        with pytest.raises(ValueError, match=match):
            load_wonder_state_race(path)

    fails([*rows, row("Atlantis", "White", no, 1, 0, "zero")], "unknown state names")
    fails([*rows, rows[0]], "appears twice")
    fails([{**rows[0], "births_status": "suppressed"}, *rows[1:]], "births are hidden")
    fails([{**rows[0], "ds_cp_status": "missing"}, *rows[1:]], "count statuses")
    fails([{k: v for k, v in r.items() if k != "hisp"} for r in rows], "missing")


def test_race_group_states_mark_unusable_programmes() -> None:
    inputs = synthetic_inputs()
    estimates = synthetic_estimates()
    certificate = synthetic_certificate_race()
    states = race_group_states(inputs, estimates, certificate)
    # One row per programme with a window from the later release.
    assert list(states["geography_code"]) == ["AA", "BB", "CC"]
    assert states["usable"].all()
    assert list(states["surveillance_cases_nh_black"]) == [60, 150, 90]
    assert list(states["certificate_births_nh_white"]) == [216_000, 400_000, 500_000]
    assert list(states["certificate_cases_nh_black"]) == [25, 40, 30]
    assert list(states["period_end"]) == [2022, 2022, 2021]

    def reason(changed_estimates=estimates, changed_certificate=certificate) -> str:
        frame = race_group_states(inputs, changed_estimates, changed_certificate)
        assert list(frame["usable"]) == [False, True, True]
        return frame.loc[0, "reason"]

    black = (estimates["geography_code"] == "AA") & (estimates["stratum"] == "nh_black")
    assert reason(estimates.loc[~black]) == "no surveillance count for Black mothers"
    hidden = _change(estimates, "AA", "nh_black", cases=None, cases_suppressed=True)
    assert reason(hidden) == "the surveillance count for Black mothers is hidden"
    none = _change(estimates, "AA", "nh_white", cases=0)
    assert reason(none) == "no surveillance case for White mothers"
    no_births = _change(estimates, "AA", "nh_white", live_births=np.nan)
    assert reason(no_births) == "no surveillance live births for White mothers"

    first = (certificate["geography_code"] == "AA") & (
        certificate["group"] == "nh_black"
    )
    assert (
        reason(changed_certificate=certificate.loc[~first])
        == "no certificate count for Black mothers"
    )
    suppressed = certificate.copy()
    suppressed.loc[first, "hidden"] = True
    suppressed.loc[first, "cases"] = pd.NA
    assert (
        reason(changed_certificate=suppressed)
        == "the certificate count for Black mothers is hidden"
    )
    zero = certificate.copy()
    zero.loc[zero["geography_code"] == "AA", "cases"] = 0
    assert reason(changed_certificate=zero) == "no certificate case in either group"

    with pytest.raises(ValueError, match="missing columns"):
        race_group_states(inputs, estimates, certificate.drop(columns="hidden"))
    earlier_only = inputs.windows.loc[inputs.windows["source_id"] == EARLIER_RELEASE]
    with pytest.raises(ValueError, match="no fitted window from the later release"):
        race_group_states(replace(inputs, windows=earlier_only), estimates, certificate)


def test_race_split_matches_known_values() -> None:
    inputs, _, _, idata = _known_fit()
    states = race_group_states(
        inputs, synthetic_estimates(), synthetic_certificate_race()
    )
    out, summary = predict_race_split(idata, inputs, states, seed=1)
    # Certificate births times the surveillance rate, for Black and White mothers.
    black = np.array(
        [72_000 * 60 / 40_000, 180_000 * 150 / 100_000, 100_000 * 90 / 60_000]
    )
    white = np.array(
        [216_000 * 180 / 120_000, 400_000 * 300 / 220_000, 500_000 * 400 / 300_000]
    )
    observed_black, observed_white = np.array([25, 40, 30]), np.array([100, 120, 150])
    share = black / (black + white)
    np.testing.assert_allclose(out["predicted_share_nh_black"], share)
    np.testing.assert_allclose(
        out["observed_share_nh_black"],
        observed_black / (observed_black + observed_white),
    )
    np.testing.assert_allclose(
        out["black_to_white"], (observed_black / black) / (observed_white / white)
    )
    assert (out["predicted_share_lower_89"] < share).all()
    assert (out["predicted_share_upper_89"] > share).all()
    assert out["position"].between(0, 1).all()

    total = observed_black + observed_white
    predicted_black = (total * share).sum()
    predicted_white = (total * (1 - share)).sum()
    row = summary.iloc[0]
    assert (row["programmes"], row["programmes_not_usable"]) == (3, 0)
    np.testing.assert_allclose(row["predicted_cases_nh_black"], predicted_black)
    np.testing.assert_allclose(row["predicted_cases_nh_white"], predicted_white)
    np.testing.assert_allclose(
        row["pooled_black_to_white"],
        (observed_black.sum() / predicted_black)
        / (observed_white.sum() / predicted_white),
    )
    assert row["one_ratio_lower_89"] < 1 < row["one_ratio_upper_89"]
    np.testing.assert_allclose(row["coverage"], out["covered"].astype(float).mean())
    np.testing.assert_allclose(
        row["median_state_ratio"], out["black_to_white"].median()
    )
    assert row["states_below_one"] == 3
    assert (
        row["december_estimate"],
        row["december_lower_95"],
        row["december_upper_95"],
    ) == DECEMBER_BLACK_TO_WHITE


def test_race_split_does_not_depend_on_the_fitted_level() -> None:
    """One ratio per state cancels, so the fit enters through the spread only."""
    states = race_group_states(
        synthetic_inputs(), synthetic_estimates(), synthetic_certificate_race()
    )
    inputs, _, _, idata = _known_fit(seed=5)
    _, _, _, other = _known_fit(seed=11)
    first, _ = predict_race_split(idata, inputs, states, seed=1)
    second, _ = predict_race_split(other, inputs, states, seed=1)
    np.testing.assert_allclose(
        first["predicted_share_nh_black"], second["predicted_share_nh_black"]
    )
    np.testing.assert_allclose(first["black_to_white"], second["black_to_white"])

    # A large extra spread in the certificate counts widens the interval.
    _, _, _, spread = _known_fit(draws=2000, certificate_extra_cv=0.9)
    wide, _ = predict_race_split(spread, inputs, states, seed=1)
    chance, _ = predict_race_split(
        spread, inputs, states, StateRatioSpecification(likelihood="poisson"), seed=1
    )

    def width(frame: pd.DataFrame) -> pd.Series:
        return frame["predicted_share_upper_89"] - frame["predicted_share_lower_89"]

    assert (width(wide) > 1.2 * width(chance)).all()


def test_race_split_leaves_out_unusable_programmes() -> None:
    inputs, _, _, idata = _known_fit()
    certificate = synthetic_certificate_race()
    hidden = (certificate["geography_code"] == "BB") & (
        certificate["group"] == "nh_black"
    )
    certificate.loc[hidden, "hidden"] = True
    certificate.loc[hidden, "cases"] = pd.NA
    states = race_group_states(inputs, synthetic_estimates(), certificate)
    out, summary = predict_race_split(idata, inputs, states, seed=1)
    assert list(out["usable"]) == [True, False, True]
    assert np.isnan(out.loc[1, "predicted_share_nh_black"])
    assert pd.isna(out.loc[1, "covered"])
    assert np.isnan(out.loc[1, "black_to_white"])
    row = summary.iloc[0]
    assert (row["programmes"], row["programmes_not_usable"]) == (2, 1)
    assert row["certificate_cases_nh_black"] == 55
    assert row["certificate_cases_nh_white"] == 250
    with pytest.raises(ValueError, match="no programme has usable counts"):
        predict_race_split(idata, inputs, states.assign(usable=False))


def test_tracked_files_give_the_counts_for_the_strata_check() -> None:
    """Counts on the tracked files of 18 December 2026.

    A rebuilt surveillance database or a new WONDER extract can change them.
    Update this test and the results note together.
    """
    paths = strata_input_paths(REPO_ROOT)
    assert all(path.is_file() for path in paths.values())
    inputs = load_state_ratio_inputs(data_dir=REPO_ROOT)
    estimates, certificate = load_strata_frames(REPO_ROOT)
    assert certificate.groupby("group").size().to_dict() == {
        "nh_black": 51,
        "nh_white": 51,
    }
    assert certificate.groupby("group")["hidden"].sum().to_dict() == {
        "nh_black": 9,
        "nh_white": 3,
    }

    windows = age_group_windows(inputs, estimates)
    assert len(windows) == 60
    unusable = windows.loc[~windows["usable"]]
    assert set(unusable["geography_code"]) == {"NY", "VA"}
    assert set(unusable["period_end"]) == {2022}
    assert set(unusable["reason"]) == {
        "live births by age group do not sum to the total"
    }

    states = race_group_states(inputs, estimates, certificate)
    assert len(states) == 36
    reasons = states.loc[~states["usable"]].set_index("geography_code")["reason"]
    assert reasons.to_dict() == {
        "AK": "the surveillance count for Black mothers is hidden",
        "OR": "the certificate count for Black mothers is hidden",
        "UT": "the surveillance count for Black mothers is hidden",
        "VT": "the certificate count for White mothers is hidden",
    }
