# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the recorded trends by maternal age, race and ethnicity.

AI-assisted by Claude Code (Opus 5.6).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dse_research_utils.metadata.provenance import sha256_file

from .script_loading import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def trends():
    return load_script("analyse_recorded_ds_trends")


def test_small_groups_pool_years_and_lose_no_records(trends):
    index = pd.MultiIndex.from_product(
        [trends.YEARS, range(1, 9), trends.AGES],
        names=["year", "race_code", "age_stratum"],
    )
    cells = pd.DataFrame(index=index).reset_index()
    cells["births"], cells["confirmed"], cells["pending"] = 1_000, 1, 2
    cells["no"], cells["unknown"], cells["missing"] = 997, 0, 0
    weights = np.full(len(trends.AGES), 1 / len(trends.AGES))
    direct = trends.direct_rates(cells, weights)

    for race, part in direct.groupby("race_code"):
        years = trends.YEARS_POOLED.get(race, 1)
        confirmed = part.loc[part.status == "confirmed"]
        assert (part.last_year - part.first_year + 1 == years).all()
        assert list(confirmed.first_year) == list(range(2018, 2026, years))
        assert (confirmed.records == 27 * years).all()
        assert (confirmed.births == 27_000 * years).all()
    # The rate is the same in every cell, so pooling years must not move it.
    expected = direct.status.map({"confirmed": 10.0, "pending": 20.0})
    assert direct.per_10000.to_numpy() == pytest.approx(expected.to_numpy())


def _cells(trends) -> pd.DataFrame:
    """Counts that follow the model almost exactly.

    Both statuses fall by 2% a year on the log scale below age 35 and rise by 1%
    from 35. Confirmed records of group 2 change by 3 points more each year.
    """
    index = pd.MultiIndex.from_product(
        [trends.YEARS, range(1, 9), trends.AGES],
        names=["year", "race_code", "age_stratum"],
    )
    cells = pd.DataFrame(index=index).reset_index()
    time = cells.year - 2021.5
    slope = np.where(cells.age_stratum < 35, -0.02, 0.01)
    extra = np.where(cells.race_code == 2, 0.03, 0.0)
    mean = 60 * np.exp(0.05 * (cells.age_stratum - 32))
    cells["births"] = 100_000
    cells["confirmed"] = np.round(mean * np.exp((slope + extra) * time)).astype(int)
    cells["pending"] = np.round(mean * np.exp(slope * time)).astype(int)
    cells["unknown"], cells["missing"] = 100, 0
    cells["no"] = cells.births - cells[["confirmed", "pending", "unknown"]].sum(axis=1)
    return cells


def test_a_run_recovers_the_trends_and_records_its_files(trends, tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    counts, out = tmp_path / "counts.csv", tmp_path / "run"
    _cells(trends).to_csv(counts, index=False)
    arguments = ["--counts-csv", str(counts), "--output-dir", str(out)]
    assert trends.main([*arguments, "--bootstrap-repetitions", "19"]) == 0

    slopes = pd.read_csv(out / "age_band_trends_95ci.csv").set_index(
        ["status", "race_code", "age_label"]
    )
    for status, race, band, slope in [
        ("confirmed", 1, "25–29", -0.02),
        ("confirmed", 1, "40–44", 0.01),
        ("confirmed", 2, "25–29", 0.01),
        ("pending", 2, "25–29", -0.02),
    ]:
        row = slopes.loc[(status, race, band)]
        assert row.annual_change_pct == pytest.approx(100 * np.expm1(slope), abs=0.1)
        assert row.lower_95 < row.annual_change_pct < row.upper_95

    # The observed statistic beats every draw, or none, so p is 1/20 or 1.
    tests = pd.read_csv(out / "global_tests.csv").set_index(["status", "test"])
    race = "Race differences allowing age-specific trends"
    age = "Age-specific versus constant-age trends"
    assert tests.bootstrap_p[("confirmed", race)] == pytest.approx(0.05)
    assert tests.bootstrap_p[("pending", race)] == pytest.approx(1.0)
    assert tests.bootstrap_p[("pending", age)] == pytest.approx(0.05)
    assert tests.holm_p_two_statuses[("confirmed", race)] == pytest.approx(0.1)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["source"] == "~/counts.csv"
    assert manifest["bootstrap_repetitions"] == 19
    assert list(manifest["unpublished_sha256"]) == ["aggregate_counts.csv"]
    # Every published table and figure, and no count by group and age.
    published = {p.name for p in out.iterdir() if p.suffix in (".csv", ".png", ".svg")}
    assert set(manifest["artefact_sha256"]) == published
    assert {"global_tests.csv", "race_trend_contrasts.png"} <= published
    for name, digest in manifest["artefact_sha256"].items():
        assert sha256_file(out / name) == digest
