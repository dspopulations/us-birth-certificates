# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Parameter recovery for the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2).

The test keeps the real design: the tracked births, programmes, windows and
programme types. It replaces the counts with draws from known parameters,
hides certificate counts from 1 to 9 and fits the model. One simulated data
set cannot measure calibration. It can show that the model recovers values it
generated itself, which every later result depends on.

Marked ``slow`` because it runs MCMC. Run with ``uv run pytest -m slow``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymc")
pytest.importorskip("nutpie")

from dspopulations_us_birth_certificates.intervals import (  # noqa: E402
    equal_tail_interval,
)
from dspopulations_us_birth_certificates.selection.fit_validation import (  # noqa: E402
    validate_fit,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (  # noqa: E402
    STATE_RATIO_FOCAL_NAMES,
    StateRatioSpecification,
    build_state_ratio_model,
    draw_state_ratio_truth,
    expected_counts,
    simulate_state_ratio,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (  # noqa: E402
    load_state_ratio_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 20261217


@pytest.fixture(scope="module")
def recovery():
    import pymc as pm

    design = load_state_ratio_inputs(data_dir=REPO_ROOT)
    spec = StateRatioSpecification()
    truth = draw_state_ratio_truth(design, seed=SEED)
    inputs = simulate_state_ratio(design, truth, spec, seed=SEED + 1)
    model = build_state_ratio_model(inputs, spec)
    with model:
        idata = pm.sample(
            # Two weakly identified spread terms mix slowly. This many draws
            # keeps them well above the effective sample size threshold.
            draws=2000,
            tune=2000,
            chains=4,
            target_accept=0.95,
            random_seed=SEED,
            progressbar=False,
            nuts_sampler="nutpie",
        )
    return inputs, truth, expected_counts(inputs, truth, spec), model, idata


def _draws(idata, name: str) -> np.ndarray:
    values = idata.posterior[name].values
    return values.reshape((-1, *values.shape[2:]))


def _inside(draws: np.ndarray, truth, prob: float) -> np.ndarray:
    lower, upper = equal_tail_interval(draws, prob=prob, axis=0)
    return (np.asarray(truth) >= lower) & (np.asarray(truth) <= upper)


@pytest.mark.slow
def test_recovery_fit_passes_numerical_validation(recovery) -> None:
    _, _, _, model, idata = recovery
    _, result = validate_fit(idata, model, focal_names=STATE_RATIO_FOCAL_NAMES)
    assert result["status"] == "passed", (result["failures"], result["convergence"])


@pytest.mark.slow
def test_state_ratios_are_recovered(recovery) -> None:
    inputs, _, expected, _, idata = recovery
    inside = _inside(_draws(idata, "ratio"), expected["ratio"], 0.89)
    has_programme = np.isin(inputs.states, inputs.windows["geography_code"].unique())
    # 89% intervals over 36 and 15 states. The thresholds sit about three
    # standard errors below 0.89, so only a real failure trips them.
    assert inside[has_programme].mean() >= 0.75
    assert inside[~has_programme].mean() >= 0.65
    trend = _inside(_draws(idata, "ratio_state_trend"), _truth_trend(recovery), 0.89)
    assert trend.mean() >= 0.75


def _truth_trend(recovery) -> np.ndarray:
    return np.asarray(recovery[1].ratio_trend)


@pytest.mark.slow
def test_national_ratio_and_population_values_are_recovered(recovery) -> None:
    _, truth, expected, _, idata = recovery
    assert _inside(
        _draws(idata, "national_ratio"), expected["national_ratio"], 0.99
    ).all()
    change = (expected["national_ratio"][-1] / expected["national_ratio"][0]) ** (
        1 / (len(expected["national_ratio"]) - 1)
    ) - 1
    assert _inside(_draws(idata, "national_ratio_annual_change"), change, 0.99)
    # The generating values of the shared terms and the extra spread.
    for name, value in (
        ("ratio_log_level", np.log(0.4)),
        ("ratio_log_level_state_sd", 0.35),
        ("ratio_trend", -0.02),
        ("prevalence_log_level", np.log(14.0 / 10_000)),
        ("prevalence_log_level_state_sd", 0.15),
        ("certificate_extra_cv", truth.certificate_extra_cv),
    ):
        assert _inside(_draws(idata, name), value, 0.99), name
