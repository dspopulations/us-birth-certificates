# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the script that adjusts registry series for maternal age.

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

from dspopulations_us_birth_certificates.ingest.layouts import sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "adjust_registry_series_for_age.py"
NOTE_DATA = REPO_ROOT / "notes" / "data" / "20261223-registry-age-adjustment"


def _load():
    spec = importlib.util.spec_from_file_location("registry_age", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["registry_age"] = module
    spec.loader.exec_module(module)
    return module


script = _load()

# Exact counts fit perfectly, and statsmodels warns about that.
EXACT_COUNTS = pytest.mark.filterwarnings("ignore:Perfect separation")

RATES = pd.DataFrame(
    {
        "age_from": [0, 35],
        "age_to": [34, 99],
        "prevalence_per_10000": [10.0, 50.0],
    }
)


def _index(annual: float, years: range = range(2015, 2023)) -> pd.DataFrame:
    """Exact cases for two ageing states whose rates change by a set share a year."""
    parts = []
    for state, level in (("TX", 1.2), ("NY", 0.8)):
        year = np.array(years)
        births = 4e5 - 5e3 * (year - year[0])
        older = 0.15 + 0.01 * (year - year[0])
        expected = births * (10 + 40 * older) / 1e4
        parts.append(
            pd.DataFrame(
                {
                    "state": state,
                    "year": year,
                    "births": births,
                    "cases": expected * level * (1 + annual) ** (year - year[0]),
                    "expected_live_birth_rates": expected,
                    "expected_texas_rates": expected,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_expected_rate_weights_each_age_by_its_births():
    ages = pd.DataFrame({"30-34": [75.0, 50.0], "45-49": [25.0, 50.0]})
    np.testing.assert_allclose(script.expected_rate(ages, RATES), [20 / 1e4, 30 / 1e4])


@EXACT_COUNTS
def test_ageing_alone_gives_no_adjusted_change():
    row = script.trend_row(_index(0.0), ["TX", "NY"], 2015, 2022)
    assert row["adjusted_annual_pct"] == pytest.approx(0, abs=1e-6)
    assert row["unadjusted_annual_pct"] > 1.5


@EXACT_COUNTS
@pytest.mark.parametrize("annual", [-0.02, 0.01])
def test_known_change_is_recovered_despite_different_levels(annual):
    row = script.trend_row(_index(annual), ["TX", "NY"], 2015, 2022)
    assert row["adjusted_annual_pct"] == pytest.approx(100 * annual, abs=1e-6)
    assert row["adjusted_lower_95"] < 100 * annual < row["adjusted_upper_95"]


@EXACT_COUNTS
def test_interval_widens_only_when_counts_vary_more_than_chance():
    calm = _index(0.0)
    rough = calm.assign(cases=calm["cases"] * np.tile([0.8, 1.2], len(calm) // 2))
    narrow = script.trend_row(calm, ["TX", "NY"], 2015, 2022)
    wide = script.trend_row(rough, ["TX", "NY"], 2015, 2022)
    assert narrow["dispersion"] < 1 < wide["dispersion"]
    # With dispersion below 1 the interval is the plain Poisson one.
    x = calm["year"] - calm["year"].mean()
    plain = script.stats.t.ppf(0.975, len(calm) - 3) / np.sqrt(
        (calm["cases"] * x**2).sum() - _between(calm, x)
    )
    half = np.log1p(narrow["adjusted_upper_95"] / 100) - np.log1p(
        narrow["adjusted_annual_pct"] / 100
    )
    assert half == pytest.approx(plain, rel=1e-6)
    assert wide["adjusted_upper_95"] > narrow["adjusted_upper_95"]


def _between(frame: pd.DataFrame, x: pd.Series) -> float:
    """Variation in year that the state levels absorb."""
    weighted = (frame["cases"] * x).groupby(frame["state"]).sum()
    return float((weighted**2 / frame.groupby("state")["cases"].sum()).sum())


def test_national_path_holds_the_rate_after_the_last_year():
    national = pd.DataFrame(
        {"year": range(2016, 2025), "fixed_rates_by_age": [100.0] * 9}
    )
    path = script.national_path(national, -10.0)
    assert path.loc[2016] == pytest.approx(90)
    assert path.loc[2022] == pytest.approx(100 * 0.9**7)
    assert path.loc[2024] == path.loc[2022]


def test_missing_births_are_an_error():
    frames = {
        name: pd.read_csv(REPO_ROOT / p)
        for name, p in script.INPUTS.items()
        if name != "cases"
    }
    cases = pd.read_csv(REPO_ROOT / script.INPUTS["cases"], low_memory=False)
    derived = script.derived_births(frames["birth_rates"], frames["women"])
    ages = script.births_by_age(frames["births"], derived)
    births = script.total_births(frames["births"]).drop(("TX", 2020))
    with pytest.raises(ValueError, match="no births"):
        script.yearly_index(cases, ages, births, frames)


def test_rebuilt_births_match_the_states_that_publish_them():
    births, rates, women, live = (
        pd.read_csv(REPO_ROOT / script.INPUTS[name])
        for name in ("births", "birth_rates", "women", "live_birth_rates")
    )
    check = script.derivation_check(births, script.derived_births(rates, women), live)
    assert set(check["state"]) == {"NY", "MI"}
    assert check["error_pct"].abs().max() < 0.6


def test_retained_tables_match_their_manifest():
    manifest = json.loads((NOTE_DATA / "manifest.json").read_text())
    for name, digest in manifest["artefact_sha256"].items():
        assert sha256(NOTE_DATA / name) == digest
    for path, digest in manifest["input_sha256"].items():
        assert sha256(REPO_ROOT / path) == digest
