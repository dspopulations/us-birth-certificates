"""Permutation importance on the enriched sample, and SHAP values."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from dspopulations_us_birth_certificates import ml_utils
from dspopulations_us_birth_certificates.explain import shap_analysis
from dspopulations_us_birth_certificates.models import MODELS, RunConfig
from dspopulations_us_birth_certificates.models.lgbm_pipeline import (
    LGBMClassifierPipeline,
)


class _LogisticScore:
    """A fixed model that relies on ``strong`` more than ``weak``."""

    best_iteration = 1

    def predict(self, X: pd.DataFrame, num_iteration: int | None = None) -> np.ndarray:
        logit = -8.0 + 1.5 * X["strong"] + 0.7 * X["weak"]
        return np.asarray(1 / (1 + np.exp(-logit)), dtype=float)


@pytest.fixture(scope="module")
def rare_births() -> tuple[pd.DataFrame, pd.Series]:
    """200,000 rows with rare positives, drawn from the model's own scores."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200_000, 3)), columns=["strong", "weak", "noise"])
    y = pd.Series((rng.uniform(size=len(X)) < _LogisticScore().predict(X)).astype(int))
    return X, y


def _full_importance(X: pd.DataFrame, y: pd.Series, feature: str) -> float:
    """The fall in average precision when ``feature`` is shuffled in every row."""
    rng = np.random.default_rng(2)
    model = _LogisticScore()
    falls = []
    for _ in range(10):
        shuffled = X.assign(**{feature: rng.permutation(X[feature].to_numpy())})
        falls.append(
            average_precision_score(y, model.predict(X))
            - average_precision_score(y, model.predict(shuffled))
        )
    return float(np.mean(falls))


def test_sampling_weights_add_up_to_the_validation_set(rare_births) -> None:
    X, y = rare_births
    sample = partial(
        ml_utils.build_explain_set, _LogisticScore(), X, y, [], 3_000, 2_000
    )

    X_plain, y_plain = sample()
    X_eval, y_eval, weights = sample(return_weights=True)

    pd.testing.assert_frame_equal(X_plain, X_eval)
    pd.testing.assert_series_equal(y_plain, y_eval)
    assert weights[y_eval == 1].tolist() == [1.0] * int(y.sum())
    assert weights[y_eval == 0].sum() == pytest.approx((y == 0).sum())
    # The 2,000 negatives with the highest scores are all in the sample.
    scores = pd.Series(_LogisticScore().predict(X), index=X.index)
    hardest = scores[y == 0].nlargest(2_000).index
    assert set(weights[y_eval.index.isin(hardest)]) == {1.0}


def test_importance_on_the_sample_estimates_the_full_validation_set(
    rare_births, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without weights, the sample gives ``strong`` about half its importance."""
    X, y = rare_births
    monkeypatch.setattr(
        ml_utils,
        "build_explain_set",
        partial(ml_utils.build_explain_set, n_neg_rand=3_000, n_neg_hard=3_000),
    )
    config = replace(
        MODELS["usbc10_m1"].to_config(),
        numeric_features=tuple(X.columns),
        categorical_features=(),
        train_config={"num_threads": 1},
    )
    pipeline = LGBMClassifierPipeline(config, RunConfig.from_name("dev"), tmp_path)
    ctx = pipeline.context
    ctx.X_valid, ctx.y_valid, ctx.final_model = X, y, _LogisticScore()

    pipeline.permutation_importance_analysis()

    importance = dict(
        zip(
            X.columns,
            ctx.permutation_importance["result"].importances_mean,
            strict=True,
        )
    )
    for feature in ("strong", "weak"):
        full = _full_importance(X, y, feature)
        assert importance[feature] == pytest.approx(full, rel=0.25)
    grouped = ctx.permutation_importance["group_permutation_importance"]
    assert grouped["baseline_score"].to_numpy() == pytest.approx(
        average_precision_score(y, _LogisticScore().predict(X)), rel=0.05
    )
    strong = grouped[[("strong" in group) for group in grouped["features"]]]
    assert strong["importance_mean"].iloc[0] >= 0.75 * _full_importance(X, y, "strong")


def test_shap_values_add_up_to_the_raw_score() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "age": rng.normal(size=2_000),
            "care": pd.Categorical(rng.integers(0, 4, 2_000).astype(float)),
        }
    )
    logit = -2 + X["age"] + 0.5 * X["care"].astype(float)
    y = (rng.uniform(size=len(X)) < 1 / (1 + np.exp(-logit))).astype(int)
    params = {"objective": "binary", "verbosity": -1, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(X, y), num_boost_round=10)

    explanation = shap_analysis.compute_explanation(booster, X[:200])

    total = explanation.values.sum(axis=1) + explanation.base_values
    raw = np.asarray(booster.predict(X[:200], raw_score=True))
    np.testing.assert_allclose(total, raw, atol=1e-9)
    ranked = shap_analysis.shap_importance(explanation, X.columns)
    assert ranked["mean_abs_shap"].tolist() == pytest.approx(
        np.sort(np.abs(explanation.values).mean(axis=0))[::-1]
    )
