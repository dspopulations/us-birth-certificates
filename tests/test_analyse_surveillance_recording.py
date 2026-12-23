# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the surveillance and certificate recording analysis script.

AI-assisted by Claude Code (Opus 5.5).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.small_counts import merge_race_groups

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "analyse_surveillance_recording.py"


def _load():
    spec = importlib.util.spec_from_file_location("surveillance_recording", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["surveillance_recording"] = module
    spec.loader.exec_module(module)
    return module


analysis = _load()

# Noiseless synthetic counts fit exactly, which statsmodels reports as
# perfect prediction. The tests rely on that exact fit.
exact_fit = pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.PerfectSeparationWarning"
)


@exact_fit
def test_trend_recovers_exact_annual_change():
    years = np.arange(2016, 2024)
    exposure = np.full(len(years), 100_000.0)
    counts = 500 * 0.95 ** (years - 2016)
    result = analysis.trend(counts, exposure, years)
    assert result["annual_pct"] == pytest.approx(-5.0, abs=1e-6)
    assert result["lower_95"] < -5.0 < result["upper_95"]
    assert result["pearson_dispersion"] == 1.0


def _wonder(state="Texas"):
    rows = [
        ("White", "Not Hispanic or Latino", "1000", "20", "observed"),
        ("White", "Hispanic or Latino", "800", "12", "observed"),
        (
            "Black or African American",
            "Hispanic or Latino",
            "50",
            "Suppressed",
            "suppressed",
        ),
        ("Black or African American", "Not Hispanic or Latino", "400", "8", "observed"),
        ("Asian", "Not Hispanic or Latino", "300", "0", "zero"),
        (
            "Native Hawaiian or Other Pacific Islander",
            "Not Hispanic or Latino",
            "20",
            "Suppressed",
            "suppressed",
        ),
        (
            "More than one race",
            "Not Hispanic or Latino",
            "90",
            "Suppressed",
            "suppressed",
        ),
        ("White", "Unknown or Not Stated", "30", "Suppressed", "suppressed"),
        (
            "American Indian or Alaska Native",
            "Not Hispanic or Latino",
            "Suppressed",
            "0",
            "zero",
        ),
    ]
    raw = pd.DataFrame(
        rows, columns=["race6", "hisp", "births", "ds_cp", "ds_cp_status"]
    ).assign(state=state)
    raw["births_status"] = raw.births.map(
        lambda value: "suppressed" if value == "Suppressed" else "observed"
    )
    return merge_race_groups(raw)


def test_wonder_groups_follow_hispanic_origin_and_bound_hidden_counts():
    groups = analysis.wonder_race_groups(_wonder()).set_index("group")
    # Hispanic mothers of any race form one group; multi-race and unknown
    # Hispanic origin are left out.
    assert set(groups.index) == {
        "nh_white",
        "hispanic",
        "nh_black",
        "nh_api",
        "nh_aian",
    }
    assert groups.loc["hispanic", "certificate_births"] == 850
    assert groups.loc["hispanic", "certificate_cases_lower"] == 13
    assert groups.loc["hispanic", "certificate_cases_upper"] == 21
    # Asian and Pacific Islander are combined.
    assert groups.loc["nh_api", "certificate_births"] == 320
    assert groups.loc["nh_api", "certificate_cases_lower"] == 1
    assert groups.loc["nh_api", "certificate_cases_upper"] == 9
    assert groups.loc["nh_white", "certificate_cases_lower"] == 20
    assert groups.loc["nh_white", "certificate_cases_upper"] == 20
    assert bool(groups.loc["nh_aian", "births_suppressed"])
    assert (groups.geography_code == "TX").all()


def test_wonder_groups_reject_a_changed_table():
    with pytest.raises(ValueError, match="unknown state"):
        _wonder(state="Atlantis")
    with pytest.raises(ValueError, match="lack columns"):
        analysis.wonder_race_groups(_wonder().drop(columns="ds_cp_hidden_cells"))
    with pytest.raises(ValueError, match="unknown names"):
        analysis.wonder_race_groups(_wonder().assign(group="other"))
    with pytest.raises(ValueError, match="unknown state codes"):
        analysis.wonder_race_groups(_wonder().assign(geography_code="ZZ"))
    with pytest.raises(ValueError, match="missing values"):
        analysis.wonder_race_groups(_wonder().assign(ds_cp_visible=np.nan))


def test_race_cells_drop_groups_with_wide_suppression():
    estimates = pd.DataFrame(
        {
            "source_id": analysis.RACE_RELEASE,
            "table_id": "race_ethnicity",
            "stratum_type": "maternal_race_ethnicity",
            "geography_code": "TX",
            "stratum": ["nh_white", "hispanic", "nh_api"],
            "period_start": 2018,
            "period_end": 2022,
            "cases": [20.0, 30.0, 2.0],
            "cases_suppressed": False,
            "live_births": [1000.0, 850.0, 320.0],
            "prevalence_per_10000": np.nan,
        }
    )
    comparison = pd.DataFrame(
        {
            "source_id": [analysis.RACE_RELEASE],
            "table_id": ["race_ethnicity"],
            "geography_code": ["TX"],
            "statewide": pd.array([True], dtype="boolean"),
        }
    )
    cells = analysis.race_cells(estimates, comparison, _wonder()).set_index("group")
    assert cells.loc["nh_white", "usable"]
    # One hidden cell can add 8 to a lower bound of 13: more than 20%.
    assert not cells.loc["hispanic", "usable"]
    assert not cells.loc["nh_api", "usable"]
    assert cells.loc["hispanic", "surveillance_prevalence_per_10000"] == pytest.approx(
        1e4 * 30 / 850
    )
    assert cells.loc["nh_white", "certificate_expected"] == pytest.approx(20.0)


def _race_cells(black_factor=0.8):
    rows = []
    for code, state_factor in {"TX": 0.25, "NY": 0.45, "IL": 0.5, "FL": 0.2}.items():
        for group, group_factor in {"nh_white": 1.0, "nh_black": black_factor}.items():
            expected = 400.0 if group == "nh_white" else 120.0
            count = expected * state_factor * group_factor
            rows.append(
                dict(
                    geography_code=code,
                    group=group,
                    certificate_expected=expected,
                    certificate_cases_lower=count,
                    certificate_cases_upper=count,
                    usable=True,
                )
            )
    return pd.DataFrame(rows)


@exact_fit
def test_race_model_recovers_within_state_rate_ratio():
    model, dispersion = analysis.race_model(_race_cells(0.8), "certificate_cases_lower")
    row = model.set_index("group").loc["nh_black"]
    assert row.rate_ratio == pytest.approx(0.8, rel=1e-6)
    assert row.lower_95 < 0.8 < row.upper_95
    assert row.states == 4
    assert dispersion == pytest.approx(1.0)


@exact_fit
# statsmodels divides by the zero residual degrees of freedom in its own
# fitting loop; the script's dispersion guard is what this test checks.
@pytest.mark.filterwarnings("ignore:divide by zero encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_race_model_without_residual_degrees_of_freedom():
    # One state with two groups: two rows, two parameters.
    cells = _race_cells(0.8).loc[lambda f: f.geography_code == "TX"]
    model, dispersion = analysis.race_model(cells, "certificate_cases_lower")
    assert dispersion == 1.0
    assert model.set_index("group").loc["nh_black"].rate_ratio == pytest.approx(0.8)


def test_pooled_rejects_missing_expected_counts():
    frame = pd.DataFrame(
        {"certificate_cases": [10, 20], "certificate_expected": [40.0, np.nan]}
    )
    with pytest.raises(ValueError, match="Missing"):
        analysis.pooled(frame)


@exact_fit
def test_race_summary_reports_both_bounds_and_pooled_ratios():
    summary = analysis.race_summary(_race_cells(0.8))
    assert set(summary.suppressed_cells_as) == {"lower", "upper"}
    white = summary.loc[
        (summary.group == "nh_white") & (summary.suppressed_cells_as == "lower")
    ].iloc[0]
    # Pooled ratio is certificate cases over surveillance-expected cases.
    assert white.pooled_ratio == pytest.approx((0.25 + 0.45 + 0.5 + 0.2) / 4)
    assert np.isnan(white.rate_ratio)
    # Groups with no usable rows are left out rather than reported as 0/0.
    assert set(summary.group) == {"nh_white", "nh_black"}


def test_black_white_by_state_flags_small_states():
    cells = _race_cells(0.8)
    frame = analysis.black_white_by_state(cells).set_index("geography_code")
    assert frame.black_to_white_lower.to_numpy() == pytest.approx(0.8)
    # FL has 120 * 0.2 * 0.8 = 19.2 recorded births: below the threshold.
    assert not frame.loc["FL", f"at_least_{analysis.MIN_STATE_CASES}_cases"]
    assert frame.loc["IL", f"at_least_{analysis.MIN_STATE_CASES}_cases"]


def test_spread_summary_pools_expected_counts():
    states = pd.DataFrame(
        {
            "release": "2018-2022",
            "geography_code": ["TX", "NY", "MA"],
            "certificate_cases": [100, 200, 50],
            "certificate_expected": [400.0, 400.0, 250.0],
            "certificate_to_surveillance": [0.25, 0.5, 0.2],
            "certificate_prevalence_per_10000": [4.0, 6.0, 7.0],
            "surveillance_prevalence_per_10000": [16.0, 12.0, 35.0],
        }
    )
    spread = analysis.spread_summary(states).set_index("scope")
    assert spread.loc["all", "pooled_ratio"] == pytest.approx(350 / 1050)
    assert spread.loc["without MA", "pooled_ratio"] == pytest.approx(300 / 800)
    assert spread.loc["without MA", "states"] == 2


def test_complete_run_on_tracked_data(tmp_path):
    out = tmp_path / "out"
    assert analysis.main(["--data-dir", str(REPO_ROOT), "--output-dir", str(out)]) == 0
    for name in [
        "state_ratios.csv",
        "spread_summary.csv",
        "case_finding_summary.csv",
        "annual_series.csv",
        "annual_trends.csv",
        "registry_pooled_trends.csv",
        "births_composition.csv",
        "race_cells.csv",
        "race_within_state.csv",
        "black_white_by_state.csv",
        "national_comparison.csv",
        "surveillance_recording.png",
    ]:
        assert (out / name).exists(), name
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["input_sha256"]) == {str(p) for p in analysis.INPUTS.values()}
    assert "annual_trends.csv" in manifest["artefact_sha256"]
    states = pd.read_csv(out / "state_ratios.csv")
    assert set(states.release) == set(analysis.RELEASES)
    assert not states.duplicated(["release", "geography_code"]).any()
    assert states.certificate_to_surveillance.between(0, 2).all()
    trends = pd.read_csv(out / "annual_trends.csv")
    assert set(trends.geography_code) == set(analysis.ANNUAL_SOURCES)
    registry = pd.read_csv(out / "registry_pooled_trends.csv")
    assert registry.scope.tolist() == [scope for scope, *_ in analysis.POOLED_TRENDS]
    assert (registry.widened_lower_95 <= registry.annual_pct).all()
    assert (registry.annual_pct <= registry.widened_upper_95).all()
    composition = pd.read_csv(out / "births_composition.csv")
    fixed = states.loc[states.release == analysis.COMPOSITION_RELEASE]
    assert (composition.states == len(fixed)).all()
    assert composition.share_of_us_births.between(0, 1).all()
    assert composition.change_from_first_year.iloc[0] == 0
    # The summaries must agree with the state table they are built from.
    spread = pd.read_csv(out / "spread_summary.csv")
    methods = pd.read_csv(out / "case_finding_summary.csv")
    for release, part in states.groupby("release"):
        total = spread.loc[(spread.release == release) & (spread.scope == "all")]
        assert total.states.item() == len(part)
        assert total.pooled_ratio.item() == pytest.approx(
            part.certificate_cases.sum() / part.certificate_expected.sum()
        )
        assert methods.loc[methods.release == release, "states"].sum() == len(part)
    race = pd.read_csv(out / "race_within_state.csv").pivot(
        index="group", columns="suppressed_cells_as", values="certificate_cases"
    )
    assert (race["lower"] <= race["upper"]).all()
    national = pd.read_csv(out / "national_comparison.csv")
    assert (national.ratio_lower <= national.ratio_upper).all()


def _states_for_methods():
    return pd.DataFrame(
        {
            "release": "2018-2022",
            "geography_code": ["TX", "NY", "MI", "FL"],
            "ascertainment": ["active", "mixed", "active", "passive"],
            "includes_terminations": [True, False, False, False],
            "certificate_cases": [100, 200, 50, 30],
            "certificate_expected": [400.0, 500.0, 200.0, 150.0],
            "certificate_to_surveillance": [0.25, 0.4, 0.25, 0.2],
            "surveillance_prevalence_per_10000": [15.0, 13.0, 12.0, 14.0],
            "certificate_prevalence_per_10000": [3.75, 5.2, 3.0, 2.8],
        }
    )


def test_case_finding_summary_pools_each_method():
    methods = analysis.case_finding_summary(_states_for_methods()).set_index(
        "ascertainment"
    )
    assert methods.states.sum() == 4
    assert methods.loc["active", "states"] == 2
    assert methods.loc["active", "with_terminations"] == 1
    assert methods.loc["active", "pooled_ratio"] == pytest.approx(150 / 600)
    assert methods.loc["active", "geography_codes"] == "MI TX"


def test_state_ratios_require_a_profile_for_every_state():
    comparison = pd.DataFrame(
        {
            "source_id": list(analysis.RELEASES.values()),
            "table_id": "race_ethnicity",
            "geography_code": "TX",
            "statewide": pd.array([True, True], dtype="boolean"),
            "certificate_to_surveillance": 0.25,
        }
    )
    profiles = pd.DataFrame(
        {
            "source_id": [next(iter(analysis.RELEASES.values()))],
            "geography_code": ["NY"],
            "ascertainment": ["mixed"],
            "includes_fetal_deaths": [True],
            "includes_terminations": [False],
            "outcomes_basis": ["directory"],
        }
    )
    with pytest.raises(ValueError, match="no programme profile for TX"):
        analysis.state_ratios(comparison, profiles)


def _national_inputs(strata):
    source, start, end = analysis.NATIONAL_ESTIMATES[0]
    other, other_start, other_end = analysis.NATIONAL_ESTIMATES[1]
    rows = []
    for src, s, e in [(source, start, end), (other, other_start, other_end)]:
        rows.append(
            dict(
                source_id=src,
                geography_code="US",
                prevalence_type="crude",
                period_start=s,
                period_end=e,
                table_id="pooled_crude",
                stratum_type="total",
                stratum="total",
                prevalence_per_10000=16.0,
            )
        )
        for stratum in strata:
            rows.append(
                dict(
                    source_id=src,
                    geography_code="US",
                    prevalence_type="crude",
                    period_start=s,
                    period_end=e,
                    table_id="race_ethnicity",
                    stratum_type="maternal_race_ethnicity",
                    stratum=stratum,
                    prevalence_per_10000=20.0,
                )
            )
    national = pd.DataFrame(
        {"year": range(2016, 2025), "births": 1_000_000, "ds_cp": 500}
    )
    return pd.DataFrame(rows), national


def test_national_comparison_bounds_group_ratios():
    estimates, national = _national_inputs(["nh_white", "hispanic"])
    frame = analysis.national_comparison(estimates, national, _wonder())
    first = frame.loc[frame.source_id == analysis.NATIONAL_ESTIMATES[0][0]]
    total = first.loc[first.group == "all"].iloc[0]
    assert total.ratio_lower == pytest.approx(5.0 / 16.0)
    assert total.ratio_lower == total.ratio_upper
    hispanic = first.loc[first.group == "hispanic"].iloc[0]
    # 850 Hispanic births with 12 observed cases and one hidden cell.
    assert hispanic.certificate_cases_lower == 13
    assert hispanic.certificate_cases_upper == 21
    assert hispanic.ratio_lower == pytest.approx(1e4 * 13 / 850 / 20.0)
    assert hispanic.ratio_upper == pytest.approx(1e4 * 21 / 850 / 20.0)


def test_national_comparison_rejects_unmatched_groups():
    estimates, national = _national_inputs(["nh_white", "nh_multiple"])
    with pytest.raises(ValueError, match="no certificate group for nh_multiple"):
        analysis.national_comparison(estimates, national, _wonder())


def test_surveillance_rate_prefers_cases_over_printed_births():
    frame = pd.DataFrame(
        {
            "surveillance_cases": [1174.0, 574.0],
            "surveillance_live_births": [342_000.0, np.nan],
            "surveillance_prevalence_per_10000": [34.3, 14.46],
        }
    )
    out = analysis.with_surveillance_rate(frame)
    assert out.surveillance_prevalence_per_10000.iloc[0] == pytest.approx(
        1e4 * 1174 / 342_000
    )
    # Texas prints no live births, so the printed rate is used.
    assert out.surveillance_prevalence_per_10000.iloc[1] == 14.46
    assert out.surveillance_printed_per_10000.tolist() == [34.3, 14.46]


def _annual(levels, change=0.96, years=range(2016, 2023)):
    rows = []
    for code, level in levels.items():
        for year in years:
            expected = 500.0
            rows.append(
                dict(
                    geography_code=code,
                    year=year,
                    certificate_expected=expected,
                    certificate_cases=expected * level * change ** (year - 2016),
                )
            )
    return pd.DataFrame(rows)


@exact_fit
def test_pooled_trend_recovers_a_shared_slope_with_separate_levels():
    series = _annual({"TX": 0.25, "NY": 0.4})
    result = analysis.pooled_trend(series, ("TX", "NY"))
    assert result["annual_pct"] == pytest.approx(-4.0, abs=1e-6)
    assert result["state_years"] == 14
    assert (result["first_year"], result["last_year"]) == (2016, 2022)
    assert result["pooled_ratio"] == pytest.approx(
        series.certificate_cases.sum() / series.certificate_expected.sum()
    )


def test_pooled_trend_requires_every_registry():
    with pytest.raises(ValueError, match="No annual series for MI"):
        analysis.pooled_trend(_annual({"TX": 0.25}), ("TX", "MI"))


def _composition_inputs():
    states = pd.DataFrame(
        {
            "release": analysis.COMPOSITION_RELEASE,
            "geography_code": ["TX", "NY"],
            "surveillance_prevalence_per_10000": [10.0, 20.0],
            "certificate_to_surveillance": [0.2, 0.6],
        }
    )
    state_year = pd.DataFrame(
        {
            "state": ["Texas", "New York", "Ohio"] * 2,
            "year": [2016] * 3 + [2017] * 3,
            "births": [1000, 1000, 500, 3000, 1000, 500],
            "births_status": "observed",
        }
    )
    national = pd.DataFrame({"year": [2016, 2017], "births": [2500, 4500]})
    return states, state_year, national


def test_births_composition_moves_only_with_births():
    frame = analysis.births_composition(*_composition_inputs()).set_index("year")
    # 2016: expected 1 + 2, implied 0.2 + 1.2. 2017: expected 3 + 2, implied 0.6 + 1.2.
    assert frame.loc[2016, "pooled_ratio"] == pytest.approx(1.4 / 3)
    assert frame.loc[2017, "pooled_ratio"] == pytest.approx(1.8 / 5)
    assert frame.loc[2017, "change_from_first_year"] == pytest.approx(
        (1.8 / 5) / (1.4 / 3) - 1
    )
    # Ohio has no programme ratio, so it is left out of the weights.
    assert frame.loc[2016, "certificate_births"] == 2000
    assert frame.loc[2016, "share_of_us_births"] == pytest.approx(0.8)


def test_births_composition_rejects_missing_state_years():
    states, state_year, national = _composition_inputs()
    state_year = state_year.loc[
        ~((state_year.state == "New York") & (state_year.year == 2017))
    ]
    with pytest.raises(ValueError, match="missing for some programme states"):
        analysis.births_composition(states, state_year, national)
