# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Maximum tree depth counts from the PyMC and nutpie samplers."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from dspopulations_us_birth_certificates.selection import fit_validation

WARNING = "maximum tree depth reached; inspect efficiency"
SHAPE = (4, 500)
MODEL = SimpleNamespace(free_RVs=[SimpleNamespace(name="x")])


def _settings(maxdepth) -> str:
    """nutpie's settings attribute, reduced to the fields read here."""
    return json.dumps({"sampler": "nuts", "settings": {"maxdepth": maxdepth}})


def _trace(stats: dict, attrs: dict | None = None) -> xr.DataTree:
    rng = np.random.default_rng(42)
    coordinates = {"chain": np.arange(SHAPE[0]), "draw": np.arange(SHAPE[1])}
    sample_stats = xr.Dataset(
        {
            "diverging": (("chain", "draw"), np.zeros(SHAPE, dtype=bool)),
            "energy": (("chain", "draw"), rng.normal(size=SHAPE)),
            **{name: (("chain", "draw"), values) for name, values in stats.items()},
        },
        coords=coordinates,
        attrs=attrs or {},
    )
    return xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                {"x": (("chain", "draw"), rng.normal(size=SHAPE))}, coords=coordinates
            ),
            "sample_stats": sample_stats,
        }
    )


def _flags(*positions: tuple[int, int]) -> np.ndarray:
    values = np.zeros(SHAPE, dtype=bool)
    for position in positions:
        values[position] = True
    return values


def _steps(*cells: tuple[int, int, int]) -> np.ndarray:
    values = np.full(SHAPE, 7, dtype=np.uint64)
    for chain, draw, steps in cells:
        values[chain, draw] = steps
    return values


def test_pymc_flag_is_counted_as_a_warning():
    trace = _trace({"reached_max_treedepth": _flags((0, 1), (2, 3), (3, 4))})

    _, result = fit_validation.validate_fit(trace, MODEL)

    assert result["status"] == "passed"
    assert result["max_treedepth_hits"] == 3
    assert result["max_treedepth_source"] == "reached_max_treedepth"
    assert result["max_treedepth"] is None
    assert result["warnings"] == [WARNING]


def test_nutpie_flag_is_preferred_to_step_counts():
    # Three iterations used every step, but only one did not turn back.
    trace = _trace(
        {
            "maxdepth_reached": _flags((1, 2)),
            "n_steps": _steps((0, 0, 1023), (1, 2, 1023), (3, 9, 1023)),
        },
        {"inference_library": "nutpie", "inference_library_settings": _settings(10)},
    )

    _, result = fit_validation.validate_fit(trace, MODEL)

    assert result["status"] == "passed"
    assert result["max_treedepth_hits"] == 1
    assert result["max_treedepth_source"] == "maxdepth_reached"
    assert result["max_treedepth"] == 10
    assert result["warnings"] == [WARNING]


@pytest.mark.parametrize("maxdepth, hits", [(10, 2), (4, 3)])
def test_step_counts_use_the_recorded_depth(maxdepth, hits):
    # The limit is 2**maxdepth - 1 steps: 1023 at depth 10 and 15 at depth 4.
    trace = _trace(
        {"n_steps": _steps((0, 0, 15), (1, 1, 1023), (2, 2, 1100), (3, 3, 14))},
        {"inference_library_settings": _settings(maxdepth)},
    )

    _, result = fit_validation.validate_fit(trace, MODEL)

    assert result["status"] == "passed"
    assert result["max_treedepth_hits"] == hits
    assert result["max_treedepth_source"] == "n_steps"
    assert result["max_treedepth"] == maxdepth
    assert result["warnings"] == [WARNING]


def test_no_hits_gives_no_warning():
    trace = _trace(
        {"maxdepth_reached": _flags(), "n_steps": _steps()},
        {"inference_library_settings": _settings(10)},
    )

    _, result = fit_validation.validate_fit(trace, MODEL)

    assert result["max_treedepth_hits"] == 0
    assert result["max_treedepth_source"] == "maxdepth_reached"
    assert result["warnings"] == []


def test_neither_field_leaves_the_count_unknown():
    _, result = fit_validation.validate_fit(_trace({}), MODEL)

    assert result["status"] == "passed"
    assert result["max_treedepth_hits"] is None
    assert result["max_treedepth_source"] is None
    assert result["max_treedepth"] is None
    assert result["warnings"] == []


@pytest.mark.parametrize(
    "attrs",
    [
        {},
        {"inference_library_settings": "not json"},
        {"inference_library_settings": json.dumps(["nuts"])},
        {"inference_library_settings": json.dumps({"settings": {}})},
        {"inference_library_settings": _settings("10")},
        {"inference_library_settings": _settings(True)},
        {"inference_library_settings": _settings(0)},
    ],
)
def test_step_counts_need_a_recorded_depth(attrs):
    # Without a usable recorded limit, the default depth is not assumed.
    trace = _trace({"n_steps": _steps((0, 0, 1023))}, attrs)

    _, result = fit_validation.validate_fit(trace, MODEL)

    assert result["max_treedepth_hits"] is None
    assert result["max_treedepth_source"] is None
    assert result["max_treedepth"] is None
    assert result["warnings"] == []


def test_missing_sample_stats_leaves_the_count_unknown():
    assert fit_validation.max_treedepth_hits(None) == {
        "max_treedepth_hits": None,
        "max_treedepth_source": None,
        "max_treedepth": None,
    }


def test_validation_file_records_count_and_source(tmp_path):
    trace = _trace(
        {"n_steps": _steps((0, 0, 1023))},
        {"inference_library_settings": _settings(10)},
    )
    _, result = fit_validation.validate_fit(trace, MODEL)

    fit_validation.write_validation(tmp_path, result)

    written = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert written["max_treedepth_hits"] == 1
    assert written["max_treedepth_source"] == "n_steps"
    assert written["max_treedepth"] == 10
    assert written["warnings"] == [WARNING]


def test_nutpie_fit_reports_its_flag_and_depth():
    """Guard the nutpie field names that the count relies on."""
    pytest.importorskip("nutpie")
    import pymc as pm

    with pm.Model():
        scale = pm.HalfNormal("scale", 3.0)
        pm.Normal("x", 0.0, scale, shape=20)
        idata = pm.sample(
            draws=100,
            tune=100,
            chains=2,
            nuts_sampler="nutpie",
            nuts={"maxdepth": 3},
            random_seed=1,
            progressbar=False,
        )

    stats = idata.sample_stats
    result = fit_validation.max_treedepth_hits(stats)

    assert result["max_treedepth_source"] == "maxdepth_reached"
    assert result["max_treedepth"] == 3
    assert result["max_treedepth_hits"] == int(stats["maxdepth_reached"].sum())
    assert result["max_treedepth_hits"] > 0
    assert result["max_treedepth_hits"] <= int((stats["n_steps"] >= 7).sum())
