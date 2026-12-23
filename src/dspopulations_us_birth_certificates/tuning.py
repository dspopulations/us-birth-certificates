"""Optuna hyperparameter search for the LightGBM classifiers.

``run_study`` tunes on the training/validation split that a pipeline has
already prepared, so tuning, early stopping and the reported metrics use the
same rows. ``scripts/fit_model.py --optimize`` calls it directly.
``run_optuna_study`` does the same for a registered model and saves the
result under ``output/tuning/<model_id>/``.

This module never changes a model class. The author copies tuned values into
``ModelDefinition.params`` in a reviewable commit.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import optuna

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.models.base_model import ModelDefinition
from dspopulations_us_birth_certificates.models.common import (
    ModelFitContext,
    RunConfig,
)
from dspopulations_us_birth_certificates.models.lgbm_pipeline import (
    LGBMClassifierPipeline,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_lgbm_params(trial: optuna.trial.BaseTrial) -> dict[str, Any]:
    """Draw one set of LightGBM parameters from the project's search space.

    The names, ranges and order decide what a seeded sampler draws. The
    ``feature_pre_filter`` override lets ``min_data_in_leaf`` change between
    trials without a new ``lgb.Dataset``.
    """
    return {
        "feature_pre_filter": False,
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.75, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 32, 512, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 500, 10000, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
    }


def run_study(ctx: ModelFitContext, *, timeout: int | None = None) -> optuna.Study:
    """Search for parameters that maximise average precision on ``ctx``'s split.

    ``timeout`` is an optional limit in seconds. Early stopping watches both
    metrics in ``base_params``, so a trial ends when either of them stalls.
    """
    cfg, run_config = ctx.config, ctx.run_config
    cli_output.section("Hyperparameter search (Optuna)")
    cli_output.info(
        f"Trials=[bold]{run_config.n_trials}[/bold], "
        f"num_boost_round=[bold]{run_config.num_boost_round}[/bold], "
        f"early_stopping_rounds=[bold]{run_config.early_stopping_rounds}[/bold]"
        + (f", timeout={timeout}s" if timeout else "")
    )

    categorical = list(cfg.categorical_features)
    train_data = lgb.Dataset(
        ctx.X_train,
        label=ctx.y_train,
        categorical_feature=categorical,
        free_raw_data=False,
    )
    valid_data = lgb.Dataset(
        ctx.X_valid,
        label=ctx.y_valid,
        categorical_feature=categorical,
        reference=train_data,
        free_raw_data=False,
    )

    n_cores = joblib.cpu_count(only_physical_cores=True)
    base_params = {
        **cfg.base_params,
        "seed": run_config.random_seed,
        "num_threads": cfg.train_config.get("num_threads") or max(1, n_cores - 2),
        "verbosity": -1,
    }

    def objective(trial: optuna.Trial) -> float:
        params = {**base_params, **suggest_lgbm_params(trial)}
        pruning_cb = optuna.integration.LightGBMPruningCallback(
            trial, "average_precision"
        )
        gbm = lgb.train(
            params,
            train_data,
            num_boost_round=run_config.num_boost_round,
            valid_sets=[valid_data],
            callbacks=[
                lgb.early_stopping(stopping_rounds=run_config.early_stopping_rounds),
                lgb.log_evaluation(period=0),
                pruning_cb,
            ],
        )
        return gbm.best_score["valid_0"]["average_precision"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=run_config.random_seed),
        pruner=optuna.pruners.HyperbandPruner(),
    )
    study.optimize(
        objective,
        n_trials=run_config.n_trials,
        timeout=timeout,
        show_progress_bar=True,
    )

    cli_output.section("Tuning complete")
    cli_output.print_params("Search space", study.best_trial.distributions)
    cli_output.print_optuna_summary(study)
    return study


def run_optuna_study(
    definition: type[ModelDefinition],
    run_config: RunConfig,
    *,
    n_trials: int | None = None,
    timeout: int | None = None,
    output_root: Path | None = None,
    db_path: str | None = None,
) -> optuna.Study:
    """Tune a registered model and save the study's results.

    Writes ``best_params.json``, ``trials.csv`` and ``run_config.json`` to
    ``output_root/<model_id>/``. ``output_root`` is the tuning directory
    itself. By default it is ``tuning/`` under DSPOP_OUTPUT_ROOT or ``output/``.

    ``n_trials`` replaces the value in ``run_config``. ``timeout`` is an
    optional limit in seconds.
    """
    if output_root is None:
        output_root = resolve_output_root() / "tuning"
    out_dir = output_root / definition.model_id
    if n_trials is not None:
        run_config = replace(run_config, n_trials=n_trials)

    pipeline = LGBMClassifierPipeline(definition.to_config(), run_config, out_dir)
    pipeline.prepare_features(pipeline.load_data(db_path=db_path))
    study = run_study(pipeline.context, timeout=timeout)

    write_json(study.best_params, out_dir / "best_params.json")
    write_csv(study.trials_dataframe(), out_dir / "trials.csv")
    write_json(
        {
            **asdict(run_config),
            "model_id": definition.model_id,
            "timeout": timeout,
            "output_root": str(output_root.resolve()),
            "output_dir": str(out_dir.resolve()),
        },
        out_dir / "run_config.json",
    )
    cli_output.success(f"Wrote best_params.json and trials.csv under {out_dir}")

    logger.info(
        "Tuning complete for %s: best AP=%.6f over %d trials",
        definition.model_id,
        study.best_value,
        len(study.trials),
    )
    return study
