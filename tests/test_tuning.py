"""The hyperparameter search space that every study uses."""

from __future__ import annotations

import optuna
import pytest
from optuna.distributions import FloatDistribution, IntDistribution

from dspopulations_us_birth_certificates.models import MODELS
from dspopulations_us_birth_certificates.tuning import suggest_lgbm_params


def test_search_space_is_the_one_behind_the_published_parameters() -> None:
    """A seeded sampler draws by order, name and range.

    A change to any of them gives different trials for the same seed, so the
    published searches could no longer be repeated.
    """
    expected = {
        "learning_rate": FloatDistribution(0.005, 0.75, log=True),
        "num_leaves": IntDistribution(32, 512, log=True),
        "min_data_in_leaf": IntDistribution(500, 10000, log=True),
        "min_gain_to_split": FloatDistribution(0.0, 1.0),
        "feature_fraction": FloatDistribution(0.6, 1.0),
        "bagging_fraction": FloatDistribution(0.6, 1.0),
        "bagging_freq": IntDistribution(1, 10),
        "lambda_l1": FloatDistribution(1e-8, 10.0, log=True),
        "lambda_l2": FloatDistribution(1e-8, 10.0, log=True),
    }
    values = {name: distribution.high for name, distribution in expected.items()}
    trial = optuna.trial.FixedTrial(values)

    params = suggest_lgbm_params(trial)

    assert list(trial.distributions.items()) == list(expected.items())
    assert params == {**values, "feature_pre_filter": False}


def test_seed_47_still_draws_a_published_parameter_set() -> None:
    """The USBC10 parameters were the second random draw of their search."""
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=47))

    draws = []
    for _ in range(2):
        trial = study.ask()
        suggest_lgbm_params(trial)
        draws.append(trial.params)
        study.tell(trial, 0.0)

    for model_id in ("usbc10_m0", "usbc11_m0"):
        assert draws[1] == pytest.approx(MODELS[model_id].params)
