# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the live-birth level script.

AI-assisted by Claude Code (Opus 5.6).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "analyse_live_birth_level.py"
NOTE_DATA = REPO_ROOT / "notes" / "data" / "20261222-live-birth-level"


def _load():
    spec = importlib.util.spec_from_file_location("live_birth_level", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["live_birth_level"] = module
    spec.loader.exec_module(module)
    return module


analysis = _load()

RATES = pd.DataFrame(
    {
        "age_band": ["<35", "35+"],
        "age_from": [0, 35],
        "age_to": [34, 99],
        "prevalence_per_10000": [10.0, 50.0],
    }
)


def test_fixed_rates_follow_births_by_age():
    births = pd.DataFrame(
        {
            "year": [2016, 2016, 2017, 2017],
            "stratum": [20, 40, 20, 40],
            "births": [90_000, 10_000, 80_000, 20_000],
        }
    )
    bands = analysis.births_by_band(births, RATES)
    expected = analysis.expected_births(bands, RATES)
    assert expected.to_dict() == pytest.approx({2016: 140.0, 2017: 180.0})


def test_age_bands_must_cover_every_birth():
    births = pd.DataFrame({"year": [2016], "stratum": [34], "births": [100]})
    with pytest.raises(ValueError, match="cover"):
        analysis.births_by_band(births, RATES.assign(age_to=[30, 99]))


def test_programme_births_come_from_rates_and_unknown_ages_are_shared():
    # Printed births by age are absent here, as the script must not use them.
    estimates = pd.DataFrame(
        {
            "source_id": analysis.NBDPN_SOURCE,
            "stratum_type": "maternal_age",
            "geography_code": "ZZ",
            "stratum": ["lt35", "ge35"],
            "cases": [80, 40],
            "prevalence_per_10000": [10.0, 40.0],
        }
    )
    programmes = pd.DataFrame(
        {"surveillance_cases": [150], "surveillance_live_births": [90_000]},
        index=pd.Index(["ZZ"], name="geography_code"),
    )
    cases, births = analysis.programme_rates(estimates, programmes)
    assert cases.loc["ZZ"].tolist() == pytest.approx([100.0, 50.0])
    assert births.loc["ZZ"].tolist() == pytest.approx([80_000.0, 10_000.0])


def test_random_effects_without_heterogeneity_is_the_common_value():
    mean, se, between = analysis.random_effects(np.log([2.0, 2.0]), np.full(2, 0.01))
    assert np.exp(mean) == pytest.approx(2.0)
    assert se == pytest.approx((0.01 / 2) ** 0.5)
    assert between == 0.0


def test_random_effects_measures_spread_beyond_sampling_error():
    _, _, between = analysis.random_effects(np.array([-0.3, 0.3]), np.full(2, 1e-6))
    assert between == pytest.approx(0.18**0.5, rel=1e-3)


def _release(source, cases, births, total, code="ZZ", years=(2014, 2018)):
    rows = [
        {
            "stratum_type": "maternal_age",
            "stratum": band,
            "cases": cases[i],
            "live_births": births[i],
            "prevalence_per_10000": cases[i] / births[i] * 1e4,
        }
        for i, band in enumerate(analysis.BROAD_BANDS)
    ]
    rows.append({"stratum_type": "total", "stratum": "all", "cases": total})
    return pd.DataFrame(rows).assign(
        source_id=source,
        table_id="maternal_age",
        geography_code=code,
        period_start=years[0],
        period_end=years[1],
    )


def test_window_counts_share_unknown_ages_and_drop_programmes_with_many():
    estimates = pd.concat(
        [
            _release("r", [60, 40], [80_000, 10_000], 110),
            _release("r", [60, 40], [80_000, 10_000], 200, code="YY"),
        ]
    )
    cases, births, _ = analysis.window_counts(estimates, "r")
    assert cases.index.tolist() == ["ZZ"]
    assert cases.loc["ZZ"].tolist() == pytest.approx([66.0, 44.0])
    assert births.loc["ZZ"].tolist() == [80_000, 10_000]


def test_window_counts_replace_births_that_do_not_fit_the_rate():
    estimates = _release("r", [60, 40], [80_000, 10_000], 100)
    estimates.loc[estimates["stratum"] == "ge35", "live_births"] = 2_000
    _, births, _ = analysis.window_counts(estimates, "r")
    assert births.loc["ZZ"].tolist() == pytest.approx([80_000, 10_000])


def test_window_counts_drop_a_programme_with_a_suppressed_band():
    """Its hidden cases must not be moved to the other band as unknown ages."""
    estimates = pd.concat(
        [
            _release("r", [60, 40], [80_000, 10_000], 100),
            _release("r", [18, np.nan], [20_000, 3_000], 25, code="YY"),
        ]
    )
    estimates.loc[estimates["cases"].isna(), "prevalence_per_10000"] = np.nan
    cases, births, years = analysis.window_counts(estimates, "r")
    for frame in (cases, births, years):
        assert frame.index.tolist() == ["ZZ"]
    assert cases.notna().all(axis=None)


def _changes(monkeypatch, codes, flags):
    """Changes from 2010-2014 to 2014-2018 when every programme's cases halve."""
    windows = {(2010, 2014): "early", (2014, 2018): "late"}
    monkeypatch.setattr(analysis, "WINDOW_SOURCES", windows)
    monkeypatch.setattr(analysis, "WINDOW_PAIRS", [tuple(windows)])
    estimates = pd.concat(
        [
            _release(source, cases, [80_000, 10_000], sum(cases), code, window)
            for (window, source), cases in zip(
                windows.items(), ([60, 40], [30, 20]), strict=True
            )
            for code in codes
        ]
    )
    profiles = pd.DataFrame(
        [
            {
                "source_id": source,
                "geography_code": code,
                "includes_fetal_deaths": True,
                "includes_terminations": False,
                "ascertainment": flags.get((source, code), "active"),
            }
            for source in windows.values()
            for code in codes
        ]
    )
    births = pd.DataFrame(
        [
            {"year": year, "stratum": age, "births": 900}
            for year in range(2010, 2019)
            for age in (20, 36)
        ]
    )
    rates = pd.DataFrame(
        {
            "age_band": ["<35", "35+"],
            "age_from": [0, 35],
            "age_to": [34, 99],
            "prevalence_per_10000": [10.0, 30.0],
        }
    )
    paths = pd.DataFrame(
        {"year": range(2010, 2019), "recorded": 1.0, "fixed_rates_by_age": 1.0}
    )
    changes = analysis.within_programme_changes(
        estimates, profiles, births, rates, paths
    )
    return changes.set_index("group")


def test_a_programme_that_changed_area_is_left_out(monkeypatch):
    changes = _changes(monkeypatch, ["AA", "BB", "GA-MACDP"], {})
    assert changes["programmes"].tolist() == [2, 2, 2, 2]
    assert changes["change_pct"].to_numpy() == pytest.approx(-50.0)
    monkeypatch.setattr(analysis, "AREA_CHANGES", {"GA-MACDP": 2010})
    changes = _changes(monkeypatch, ["AA", "BB", "GA-MACDP"], {})
    assert changes.loc["all", "programmes"] == 3


def test_a_method_missing_from_a_release_is_not_called_unchanged(monkeypatch):
    flags = {("early", "BB"): np.nan, ("late", "BB"): np.nan, ("late", "CC"): "passive"}
    changes = _changes(monkeypatch, ["AA", "BB", "CC"], flags)
    assert changes.loc["all", "programmes"] == 3
    assert changes.loc["outcomes and case finding unchanged", "programmes"] == 1


def test_change_summary_recovers_a_uniform_fall():
    expected = np.array([[100.0, 50.0], [400.0, 300.0], [30.0, 20.0]])
    result = analysis.change_summary(0.9 * expected, expected, np.random.default_rng(1))
    for key in ("change_pct", "lower_95", "upper_95", "median_programme_pct"):
        assert result[key] == pytest.approx(-10.0)


def test_band_ageing_is_one_when_ages_do_not_change():
    births = pd.DataFrame(
        [
            {"year": year, "stratum": age, "births": count}
            for year in range(2014, 2023)
            for age, count in ((20, 900), (36, 80), (42, 20))
        ]
    )
    rates = pd.DataFrame(
        {
            "age_band": ["<35", "35-39", "40+"],
            "age_from": [0, 35, 40],
            "age_to": [34, 39, 99],
            "prevalence_per_10000": [10.0, 30.0, 90.0],
        }
    )
    pair = (2014, 2018), (2018, 2022)
    assert analysis.band_ageing(births, rates, *pair) == pytest.approx([1.0, 1.0])
    # Move the later births at 35 or over from 36 to 42.
    late = births["year"] > 2018
    births.loc[late & (births["stratum"] == 36), "births"] = 0
    births.loc[late & (births["stratum"] == 42), "births"] = 100
    ageing = analysis.band_ageing(births, rates, *pair)
    assert ageing[0] == pytest.approx(1.0)
    assert ageing[1] > 1.5


def test_surveillance_path_changes_steadily_then_holds():
    years = pd.Index(range(2015, 2025))
    path = analysis.surveillance_path(pd.Series(1000.0, index=years), -4.0, 4)
    assert path[2015] == pytest.approx(1000.0)
    assert path[2019] == pytest.approx(960.0)
    assert path[2022] == path[2024]


def test_case_finding_scenarios_offset_missed_cases_with_wrong_entries():
    totals = pd.DataFrame(
        {
            "group": [*analysis.RANGE_GROUPS, "excludes terminations in both"],
            "total_estimate": [1200.0, 1100.0, 1000.0, 500.0],
        }
    )
    table = analysis.case_finding_scenarios(totals).set_index("study")
    both = table.loc["Florida, missed cases and wrong entries"]
    missed = table.loc["Florida, missed cases only"]
    # Reported 615: 574 true, and 574 is 478/539 of all true cases.
    assert both["true_cases_per_reported_case"] == pytest.approx(1.052, abs=0.001)
    assert both["total_low"] == pytest.approx(1052, abs=1)
    assert both["total_high"] == pytest.approx(1262, abs=1)
    assert missed["true_cases_per_reported_case"] == pytest.approx(1 / 0.886)
    # Colorado's own total: 155 definite cases from 198 reports.
    colorado = table.loc["Colorado, definite cases only"]
    assert colorado["true_cases_per_reported_case"] == pytest.approx(155 / 198)


def test_annual_change_recovers_an_exact_trend():
    years = np.arange(2016, 2023)
    values = pd.Series(100 * 0.98 ** (years - 2016), index=years)
    assert analysis.annual_change(values) == pytest.approx(-2.0)


def test_saved_tables_match_the_manifest():
    manifest = json.loads((NOTE_DATA / "manifest.json").read_text())
    for name, digest in manifest["artefact_sha256"].items():
        assert analysis.sha256(NOTE_DATA / name) == digest
