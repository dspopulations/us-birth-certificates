# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the direct rates by race and ethnicity.

AI-assisted by Claude Code (Opus 5.6).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyse_recorded_ds_trends.py"


@pytest.fixture(scope="module")
def trends():
    spec = importlib.util.spec_from_file_location("recorded_ds_trends", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
