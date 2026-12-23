"""Tests for prediction write-back in ``scripts/fit_model.py``."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from .script_loading import load_script

fit_model = load_script("fit_model")


class _FakeBooster:
    """Return each birth's ``f1`` value as its score."""

    best_iteration = 1

    def predict(self, X, num_iteration=None):  # noqa: ANN001
        return X["f1"].to_numpy(dtype=float)


def _births(**columns) -> pd.DataFrame:
    """Births in one month, with scores and flags from an earlier model."""
    births = pd.DataFrame({"year": 2024, "dob_mm": 1, **columns})
    births["p_test_pred"] = 0.5
    births["test_missing"] = births["down_ind"] == 0
    return births


def _create_table(path: Path, births: pd.DataFrame) -> None:
    con = duckdb.connect(str(path))
    try:
        con.register("births", births)
        con.execute("CREATE TABLE us_births AS SELECT * FROM births")
    finally:
        con.close()


def _table(path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(path), read_only=True)
    try:
        return con.execute("SELECT * FROM us_births ORDER BY id").df()
    finally:
        con.close()


def _write(path: Path, scored: pd.DataFrame, **names: str) -> None:
    columns = {
        "predictions_column": "p_test_pred",
        "missing_flag_column": "test_missing",
        **names,
    }
    fit_model.write_predictions_to_duckdb(
        scored, _FakeBooster(), ["f1"], [], path, **columns
    )


def test_births_outside_the_run_lose_their_old_values(tmp_path: Path) -> None:
    births = _births(id=[1, 2, 3, 4], down_ind=[1, 0, 0, 0], f1=[0.1, 0.9, 0.2, 0.8])
    births.loc[3, "year"] = 2023
    path = tmp_path / "births.db"
    _create_table(path, births)

    _write(path, births.loc[:2, ["id", "f1"]])

    saved = _table(path)
    np.testing.assert_array_equal(saved["p_test_pred"], [0.1, 0.9, 0.2, np.nan])
    assert saved["test_missing"].tolist() == [False, True, True, False]


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_scores_are_flagged_in_id_order(tmp_path: Path, reverse: bool) -> None:
    """Two recorded cases allow three flags for five equal scores."""
    births = _births(
        id=range(1, 8), down_ind=[1, 1, 0, 0, 0, 0, 0], f1=[0.9, 0.9] + [0.4] * 5
    )
    if reverse:
        births = births.iloc[::-1]
    path = tmp_path / "births.db"
    _create_table(path, births)

    _write(path, births[["id", "f1"]])

    saved = _table(path)
    assert saved.loc[saved["test_missing"], "id"].tolist() == [3, 4, 5]


def test_births_with_unknown_status_are_scored_but_never_flagged(
    tmp_path: Path,
) -> None:
    births = _births(id=[1, 2, 3], down_ind=[1, None, 0], f1=[0.1, 0.9, 0.2])
    path = tmp_path / "births.db"
    _create_table(path, births)

    _write(path, births[["id", "f1"]])

    saved = _table(path)
    assert saved["p_test_pred"].tolist() == [0.1, 0.9, 0.2]
    assert saved["test_missing"].tolist() == [False, False, True]


def test_failed_write_leaves_the_old_scores(tmp_path: Path) -> None:
    """The flag column cannot hold the new flags, so the last update fails."""
    births = _births(id=[1, 2, 3], down_ind=[1, 0, 0], f1=[0.1, 0.9, 0.2])
    births["wrong_type"] = pd.Timestamp("2024-01-01")
    path = tmp_path / "births.db"
    _create_table(path, births)
    before = _table(path)

    with pytest.raises(duckdb.Error):
        _write(path, births[["id", "f1"]], missing_flag_column="wrong_type")
    # New columns belong to the same transaction.
    with pytest.raises(duckdb.Error):
        _write(
            path,
            births[["id", "f1"]],
            predictions_column="p_new",
            missing_flag_column="wrong_type",
        )

    pd.testing.assert_frame_equal(_table(path), before)


@pytest.mark.parametrize("ids", [[1, 2, 2], [1, 2, 99], [1, 2, None]])
def test_scores_must_match_one_birth_each(tmp_path: Path, ids: list) -> None:
    births = _births(id=[1, 2, 3], down_ind=[1, 0, 0], f1=[0.1, 0.9, 0.2])
    path = tmp_path / "births.db"
    _create_table(path, births)
    before = _table(path)

    scored = pd.DataFrame({"id": pd.array(ids, dtype="Int64"), "f1": births["f1"]})
    with pytest.raises(ValueError, match="must match one row"):
        _write(path, scored)

    pd.testing.assert_frame_equal(_table(path), before)
