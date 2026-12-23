# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the recorded Down syndrome trends by maternal group script.

AI-assisted by Claude Code (Opus 5.5).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.chance import get_ds_lb_nt_probability

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "analyse_group_recorded_ds_trends.py"
BIRTH_COLUMNS = [
    "year",
    "mhisp_c",
    "mracehisp_c",
    "mage_c",
    "ca_down_c",
    "down_ind",
    "p_ds_lb_nt",
]


def _load():
    spec = importlib.util.spec_from_file_location("group_trends", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["group_trends"] = module
    spec.loader.exec_module(module)
    return module


trend = _load()


def _cells(factors=None, births=20_000, ages=range(19, 46), seed=7, unknown=0.002):
    """Synthetic year by group by age counts.

    ``factors`` maps a group code to its annual rate multiplier; groups not
    named have no trend. Group 6 (more than one race) has births only from
    2014, as in the data.
    """
    factors = factors or {}
    rng = np.random.default_rng(seed)
    rows = []
    for year in trend.YEARS:
        for code in trend.GROUPS:
            if code == 6 and year < 2014:
                continue
            for age in ages:
                p = get_ds_lb_nt_probability(age)
                rate = 0.25 * p * factors.get(code, 1.0) ** (year - 2012)
                n_unknown = rng.poisson(births * unknown)
                known = births - n_unknown
                recorded = rng.poisson(known * rate)
                confirmed = rng.binomial(recorded, 0.45)
                rows.append(
                    dict(
                        year=year,
                        group_code=code,
                        age=age,
                        births=births,
                        known=known,
                        recorded=recorded,
                        confirmed=confirmed,
                        pending=recorded - confirmed,
                        unknown=n_unknown,
                        expected=known * p,
                    )
                )
    cells = pd.DataFrame(rows)
    cells["group"] = cells.group_code.map(trend.GROUPS)
    return cells


def _birth(year=2020, mhisp_c=0, mracehisp_c=2, mage_c=30, ca_down_c="N", **overrides):
    """One record-level birth for a test database; NH Black, age 30, status N.

    ``down_ind`` follows the status and ``p_ds_lb_nt`` the Morris formula
    unless ``overrides`` sets them.
    """
    row = dict(
        year=year,
        mhisp_c=mhisp_c,
        mracehisp_c=mracehisp_c,
        mage_c=mage_c,
        ca_down_c=ca_down_c,
        down_ind=1 if ca_down_c in ("C", "P") else 0 if ca_down_c == "N" else None,
        p_ds_lb_nt=get_ds_lb_nt_probability(mage_c),
    )
    row.update(overrides)
    return tuple(row[column] for column in BIRTH_COLUMNS)


def _database(path, births):
    with duckdb.connect(str(path)) as db:
        db.execute(
            "CREATE TABLE us_births (year INTEGER, mhisp_c INTEGER, "
            "mracehisp_c INTEGER, mage_c INTEGER, ca_down_c VARCHAR, "
            "down_ind INTEGER, p_ds_lb_nt DOUBLE)"
        )
        db.executemany("INSERT INTO us_births VALUES (?, ?, ?, ?, ?, ?, ?)", births)
    return path


def _query(path):
    with duckdb.connect(str(path), read_only=True) as db:
        return db.execute(trend.QUERY).df()


def _row(table, period, group, measure):
    match = table.loc[
        (table.period == period) & (table.group == group) & (table.measure == measure)
    ]
    assert len(match) == 1
    return match.iloc[0]


def test_trends_recover_known_annual_changes():
    cells = _cells({1: 0.97}, births=200_000)
    table = trend.period_trends(cells, trend.PERIODS)
    for measure in ("age_adjusted", "recorded_to_expected"):
        falling = _row(table, "2016-2025", "NHW", measure)
        assert falling.widened_lower_95 < -3.0 < falling.widened_upper_95
        flat = _row(table, "2016-2025", "NHB", measure)
        assert flat.widened_lower_95 < 0.0 < flat.widened_upper_95


def test_change_over_period_compounds_the_annual_change():
    table = trend.period_trends(_cells({1: 0.97}), trend.PERIODS)
    row = _row(table, "2016-2025", "NHW", "age_adjusted")
    expected = 100 * ((1 + row.annual_pct / 100) ** 9 - 1)
    assert row.change_over_period_pct == pytest.approx(expected)


def test_group_without_births_in_a_period_is_left_out():
    table = trend.period_trends(_cells(), trend.PERIODS)
    groups = set(table.loc[table.period == "2000-2013", "group"])
    assert "NH more than one race" not in groups
    assert "NH more than one race" in set(
        table.loc[table.period == "2016-2025", "group"]
    )


def test_period_endpoints_are_missing_for_a_group_absent_in_the_first_year():
    table = trend.period_trends(_cells(), {"2010-2020": (2010, 2020)})
    row = _row(table, "2010-2020", "NH more than one race", "crude")
    assert np.isnan(row.crude_first)
    assert np.isfinite(row.crude_last)


def test_group_difference_test_detects_unequal_trends():
    tests = trend.group_difference_tests(
        _cells({2: 1.05}, births=200_000), trend.PERIODS
    )
    assert (tests.p_value < 0.001).all()
    assert (tests.df == 4).all()


def test_group_difference_test_counts_only_groups_present():
    cells = _cells()
    tests = trend.group_difference_tests(
        cells.loc[cells.group != "AI/AN"], trend.PERIODS
    )
    assert (tests.df == 3).all()


def test_standardised_rate_equals_crude_rate_in_the_standard_year():
    cells = _cells(unknown=0.0)
    standard = cells.loc[cells.year == trend.STANDARD_YEAR].groupby("age").births.sum()
    annual = trend.annual_series(cells, standard / standard.sum())
    row = annual.loc[(annual.group == "All") & (annual.year == trend.STANDARD_YEAR)]
    row = row.iloc[0]
    assert row.standardised_per_10000 == pytest.approx(row.crude_per_10000)
    assert row.standardised_lower_95 < row.standardised_per_10000
    assert row.standardised_per_10000 < row.standardised_upper_95


def test_small_group_joins_the_next_smallest_for_that_year_only():
    cells = _cells(births=200_000)
    small = (cells.year == 2010) & (cells.group == "Hispanic origin unknown")
    cells.loc[small, ["recorded", "confirmed", "pending"]] = 0
    cells.loc[small & (cells.age == 30), ["recorded", "confirmed"]] = 4
    next_smallest = (cells.year == 2010) & (cells.group == "AI/AN")
    cells.loc[next_smallest & (cells.age > 40), "recorded"] = 0
    merged = trend.merge_small_groups(cells)
    joined = "AI/AN or Hispanic origin unknown"
    assert set(merged.year[merged.group == joined]) == {2010}
    in_2010 = merged.loc[merged.year == 2010]
    assert not {"AI/AN", "Hispanic origin unknown"} & set(in_2010.group)
    pair = cells.loc[small | next_smallest]
    assert in_2010.recorded[in_2010.group == joined].sum() == pair.recorded.sum()
    counts = [*trend.COUNTS, "expected"]
    assert merged[counts].sum().tolist() == pytest.approx(cells[counts].sum().tolist())
    standard = cells.loc[cells.year == trend.STANDARD_YEAR].groupby("age").births.sum()
    annual = trend.annual_series(merged, standard / standard.sum())
    assert not annual.group.isna().any()
    assert (annual.recorded >= 10).all()


def test_annual_series_requires_every_stratum_in_the_standard():
    cells = _cells()
    in_standard = (cells.year == trend.STANDARD_YEAR) & (cells.age < 45)
    standard = cells.loc[in_standard].groupby("age").births.sum()
    with pytest.raises(ValueError, match="standard lacks"):
        trend.annual_series(cells, standard / standard.sum())


@pytest.mark.parametrize(
    "counts", [(5, 6, 7), (1, 9, 9), (4, 6, 6), (0, 0, 9), (3, 40, 50)]
)
def test_joining_groups_leaves_no_small_group(counts):
    cells = _cells().loc[lambda c: c.age == 30].copy()
    cells["recorded"] = 500
    for code, count in zip((3, 6, 7), counts, strict=True):
        cells.loc[(cells.year == 2020) & (cells.group_code == code), "recorded"] = count
    merged = trend.merge_small_groups(cells)
    in_2020 = merged.loc[merged.year == 2020]
    assert not in_2020.recorded.between(1, 9).any()
    assert in_2020.recorded.sum() == 4 * 500 + sum(counts)


def test_a_small_unknown_count_stops_the_run(tmp_path, monkeypatch):
    """``births`` less ``known`` would give it back, and no group is joined for it."""
    monkeypatch.chdir(REPO_ROOT)
    cells = _cells()
    rows = (cells.year == 2020) & (cells.group_code == 3)
    cells.loc[rows, "known"] = cells.loc[rows, "births"]
    cells.loc[rows, "unknown"] = 0
    row = cells.index[rows][0]
    cells.loc[row, ["known", "unknown"]] += [-4, 4]
    path = tmp_path / "counts.csv"
    cells.drop(columns="group").to_csv(path, index=False)
    with pytest.raises(ValueError, match="counts from 1 to 9"):
        trend.main(["--counts-csv", str(path), "--output-dir", str(tmp_path / "out")])


def test_validation_accepts_a_complete_table():
    trend.validate_cells(_cells())


@pytest.mark.parametrize(
    "missing",
    [
        lambda c: (c.year == 2020) & (c.group_code == 5),
        lambda c: (c.year == 2020) & (c.group_code == 5) & (c.age == 35),
        lambda c: c.group_code == 2,
    ],
)
def test_validation_rejects_an_incomplete_table(missing):
    cells = _cells()
    with pytest.raises(ValueError, match="every maternal group and age stratum"):
        trend.validate_cells(cells.loc[~missing(cells)])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("expected", np.nan, "Expected births"),
        ("unknown", -1.0, "non-negative integers"),
        ("recorded", 0.5, "non-negative integers"),
    ],
)
def test_validation_rejects_invalid_counts(column, value, message):
    cells = _cells()
    cells[column] = cells[column].astype(float)
    cells.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        trend.validate_cells(cells)


def test_validation_rejects_births_that_do_not_match_statuses():
    cells = _cells()
    cells.loc[0, "births"] += 1
    with pytest.raises(ValueError, match="known plus unknown"):
        trend.validate_cells(cells)


def test_validation_rejects_unknown_group_codes():
    cells = _cells()
    cells.loc[0, "group_code"] = 9
    with pytest.raises(ValueError, match="group codes"):
        trend.validate_cells(cells)


def test_validation_rejects_duplicate_cells():
    cells = _cells()
    cells = pd.concat([cells, cells.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        trend.validate_cells(cells)


def test_complete_run_from_saved_counts(tmp_path):
    counts = tmp_path / "counts.csv"
    _cells({1: 0.97}).drop(columns="group").to_csv(counts, index=False)
    out = tmp_path / "out"
    assert trend.main(["--counts-csv", str(counts), "--output-dir", str(out)]) == 0
    for name in [
        "unpublished/year_group_age_counts.csv",
        "annual_by_group.csv",
        "period_trends.csv",
        "sensitivity_period_trends.csv",
        "group_difference_tests.csv",
        "group_recorded_trends.png",
        "query.sql",
    ]:
        assert (out / name).exists(), name
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["source_type"] == "aggregate_csv"
    assert manifest["source_checks"].startswith("Not run")
    assert "period_trends.csv" in manifest["artefact_sha256"]
    assert not (out / "year_group_age_counts.csv").exists()
    assert list(manifest["unpublished_sha256"]) == ["year_group_age_counts.csv"]


def test_query_codes_groups_age_strata_and_statuses(tmp_path):
    path = _database(
        tmp_path / "births.db",
        [
            _birth(mhisp_c=5, mracehisp_c=None),
            _birth(mage_c=17, ca_down_c="C"),
            _birth(mage_c=17, ca_down_c=None),
            _birth(mage_c=17, ca_down_c="U"),
            _birth(mage_c=47, ca_down_c="P"),
            _birth(year=1999),
        ],
    )
    cells = _query(path).set_index(["year", "group_code", "age"])
    assert list(cells.index) == [(2020, 2, 19), (2020, 2, 45), (2020, 7, 30)]
    young = cells.loc[(2020, 2, 19)]
    assert (young.births, young.known, young.unknown) == (3, 1, 2)
    assert (young.recorded, young.confirmed, young.pending) == (1, 1, 0)
    assert young.expected == pytest.approx(get_ds_lb_nt_probability(17))
    assert cells.loc[(2020, 2, 45)].pending == 1
    unknown_origin = cells.loc[(2020, 7, 30)]
    assert (unknown_origin.known, unknown_origin.recorded) == (1, 0)
    assert (cells.status_mismatches == 0).all()
    assert (cells.morris_mismatches == 0).all()


@pytest.mark.parametrize(
    ("changes", "column"),
    [
        (dict(ca_down_c="C", down_ind=0), "status_mismatches"),
        (dict(ca_down_c=None, down_ind=1), "status_mismatches"),
        (dict(ca_down_c="N", down_ind=None), "status_mismatches"),
        (dict(p_ds_lb_nt=None), "morris_mismatches"),
        (dict(p_ds_lb_nt=0.5), "morris_mismatches"),
    ],
)
def test_query_flags_records_that_fail_source_checks(tmp_path, changes, column):
    path = _database(tmp_path / "births.db", [_birth(), _birth(**changes)])
    assert _query(path)[column].sum() == 1


def test_main_stops_when_source_checks_fail(tmp_path):
    path = _database(tmp_path / "births.db", [_birth(ca_down_c=None, down_ind=1)])
    with pytest.raises(ValueError, match="Source status or Morris checks failed"):
        trend.main(["--duckdb-path", str(path), "--output-dir", str(tmp_path / "out")])
