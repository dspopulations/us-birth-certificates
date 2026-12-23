# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the comparison with Santoro et al. AI-assisted: see the script."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .script_loading import load_script

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ROOT / "notes/data/20261208-santoro-comparison"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.chdir(ROOT)
    return load_script("analyse_santoro_comparison")


def _cells(comparison) -> pd.DataFrame:
    """Made-up counts with one row for each period and age the script needs."""
    rng = np.random.default_rng(5)
    rows = [
        (year, month, age)
        for year in range(1989, 2026)
        for month in (range(1, 13) if year >= 2016 else [0])
        for age in comparison.STRATA
    ]
    cells = pd.DataFrame(rows, columns=["year", "month", "stratum"])
    rate = 2e-4 * np.exp(0.08 * (cells.stratum - 30))
    cells["births"] = np.where(cells.month == 0, 120_000, 10_000)
    cells["recorded"] = rng.poisson(cells.births * rate)
    cells["unknown"] = 30
    recent = cells.year >= 2016
    cells["confirmed"] = (cells.recorded // 2).where(recent)
    cells["pending"] = (cells.recorded - cells.recorded // 2).where(recent)
    return cells


def _run(comparison, monkeypatch, counts, output) -> None:
    arguments = ["--counts-csv", str(counts), "--output-dir", str(output)]
    monkeypatch.setattr(sys, "argv", ["compare", *arguments])
    comparison.main()


def test_replaced_counts_do_not_publish_results(comparison, tmp_path, monkeypatch):
    counts, output = tmp_path / "counts.csv", tmp_path / "results"
    _cells(comparison).to_csv(counts, index=False)

    def replace_counts(history, trends, run):
        replacement = tmp_path / "replacement.csv"
        replacement.write_bytes(counts.read_bytes().replace(b"1989", b"1990", 1))
        replacement.replace(counts)

    monkeypatch.setattr(comparison, "figures", replace_counts)
    with pytest.raises(RuntimeError, match="File changed during analysis"):
        _run(comparison, monkeypatch, counts, output)
    assert not output.exists()


def test_run_keeps_counts_by_age_out_of_its_published_tables(
    comparison, tmp_path, monkeypatch
):
    counts, output = tmp_path / "counts.csv", tmp_path / "results"
    cells = _cells(comparison)
    cells.to_csv(counts, index=False)
    monkeypatch.setattr(comparison, "figures", lambda *_: None)
    _run(comparison, monkeypatch, counts, output)

    by_month = pd.read_csv(output / "resident_counts_by_month.csv")
    assert "stratum" not in by_month
    assert by_month.recorded.sum() == cells.recorded.sum()
    assert by_month.confirmed.isna().equals(by_month.year < 2016)
    by_age = pd.read_csv(output / "resident_births_by_age.csv")
    assert list(by_age) == ["year", "stratum", "births"]
    assert by_age.births.sum() == cells.births.sum()
    trends = pd.read_csv(output / "trend_estimates.csv")
    assert (trends.recorded.isna() == trends.group.isin(comparison.BANDS)).all()
    manifest = json.loads((output / "manifest.json").read_text())
    assert list(manifest["unpublished_sha256"]) == ["resident_counts.csv"]
    assert "resident_counts.csv" not in manifest["table_sha256"]
    # These modules hold the shared trend models and the rule on small counts.
    modules = "src/dspopulations_us_birth_certificates"
    assert {
        "scripts/analyse_santoro_comparison.py",
        f"{modules}/recorded_trends.py",
        f"{modules}/small_counts.py",
    } <= set(manifest["code_sha256"])


def test_tracked_monthly_counts_give_the_tracked_crude_trends(comparison):
    counts = pd.read_csv(TRACKED / "resident_counts_by_month.csv")
    trends = pd.read_csv(TRACKED / "trend_estimates.csv").set_index(
        ["end_month", "design", "adjustment", "group"]
    )
    recent = counts.loc[counts.year >= 2016]
    for month in (5, 7, 12):
        window = recent.loc[(recent.year < 2025) | (recent.month <= month)]
        yearly = window.groupby("year", as_index=False)[["births", "recorded"]].sum()
        for frame, terms, key in (
            (yearly, "", ("Annual", "Crude")),
            (window, " + C(month)", ("Month of year", "Age-unadjusted")),
        ):
            fit = comparison.fit_trend(frame, terms)
            row = trends.loc[(month, *key, "All ages")]
            assert row.recorded == fit["recorded"]
            assert row.annual_pct == pytest.approx(fit["annual_pct"], abs=1e-9)
