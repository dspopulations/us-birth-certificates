"""The classifier loader: row order, the recorded label and value limits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates.data_utils import load_predictors_data
from dspopulations_us_birth_certificates.models import MODELS, RunConfig
from dspopulations_us_birth_certificates.models.lgbm_pipeline import (
    LGBMClassifierPipeline,
)

from .synthetic_natality import natality_frame, write_us_births


def _load(path: Path, **options) -> pd.DataFrame:
    return load_predictors_data(
        from_year=2023, to_year=2024, db_path=str(path), **options
    )


def test_physical_row_order_does_not_change_the_split(tmp_path: Path) -> None:
    """Most births share their date and time with others, so ``id`` must decide."""
    births = natality_frame()
    first = write_us_births(tmp_path / "first.db", births)
    second = write_us_births(
        tmp_path / "second.db", births.sample(frac=1, random_state=1)
    )

    pd.testing.assert_frame_equal(_load(first), _load(second))

    held_out = []
    for path in (first, second):
        pipeline = LGBMClassifierPipeline(
            MODELS["usbc10_m1"].to_config(), RunConfig.from_name("dev"), tmp_path
        )
        pipeline.prepare_features(_load(path))
        held_out.append(pipeline.context.valid_ids.tolist())
    assert held_out[0] == held_out[1]


@pytest.mark.parametrize("include_unknown", [True, False])
def test_confirmed_only_drops_pending_births_whatever_the_older_item_says(
    tmp_path: Path, include_unknown: bool
) -> None:
    births = natality_frame(6)
    births["ca_down"] = ["C", "P", "P", "P", "N", "U"]
    births["uca_downs"] = pd.array([None, 1, 2, None, None, None], dtype="Int64")
    path = write_us_births(tmp_path / "births.db", births)
    ids = births["id"].tolist()

    confirmed = _load(path, confirmed_only=True, include_unknown=include_unknown)
    labels = dict(zip(confirmed["id"], confirmed["ca_down_c_n"], strict=True))
    expected = {ids[0]: 1, ids[4]: 0}
    if include_unknown:
        expected[ids[5]] = 0
    assert labels == expected

    pooled = _load(path, include_unknown=include_unknown)
    labels = dict(zip(pooled["id"], pooled["ca_down_c_p_n"], strict=True))
    assert [labels[birth] for birth in ids[:4]] == [1, 1, 1, 1]


def test_bmi_keeps_both_ends_of_the_valid_range(tmp_path: Path) -> None:
    births = natality_frame(4)
    births["bmi"] = [12.9, 13.0, 69.9, 99.9]
    path = write_us_births(tmp_path / "births.db", births)

    loaded = _load(path).set_index("id").loc[births["id"], "bmi"]

    assert loaded.notna().tolist() == [False, True, True, False]
