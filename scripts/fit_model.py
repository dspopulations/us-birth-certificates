"""AI-assisted documentation revision by Codex (GPT-6).

Fit a LightGBM model for Down syndrome live-birth prediction.

``LGBMClassifierPipeline`` loads and splits the data, trains, scores and saves.
This script resolves the configuration, runs an optional Optuna search and can
write the scores to the database.

The data are loaded and split once. Tuning, early stopping and the reported
validation metrics use the same split, and the same seed selects the same
births in a later run on the same data. The metrics are tuning diagnostics. Use
``scripts/evaluate_classifier.py`` to score untouched test rows.

Hyperparameters
---------------
``--load-model`` reuses a saved model. Otherwise ``--optimize`` (the default)
searches for new parameters. With ``--no-optimize`` they come from
``--prior-best-params``, then from the registered ``--model-id``, then from
``DEFAULT_PRIOR_BEST_PARAMS``. The outputs record the choice as
``parameter_source``.

Configuration profiles
----------------------
Pick a profile with ``--profile {dev,test,reporting}``. Presets are
sourced from ``RunConfig.from_name()`` in the package so the CLI and
the library agree on what each name means.

- ``dev``: fast inner loop, 2-year slice, 10 Optuna trials, 500 boost
  rounds, SHAP off. Use while developing feature sets.
- ``test``: moderate fidelity, 5-year slice, 50 Optuna trials, 10 000
  boost rounds, SHAP on a 5 000-row subsample. Use for pre-PR
  validation.
- ``reporting``: full run, 2016–2024, 200 Optuna trials, 50 000 boost
  rounds, full permutation + SHAP. A ``--model-id`` supplies its own years.

Individual flags always override profile defaults.

Examples
--------
    python scripts/fit_model.py --profile dev
    python scripts/fit_model.py --profile reporting

    # Small smoke-test configuration
    python scripts/fit_model.py --profile dev --no-optimize \\
        --num-boost-round 200 --no-permutation --no-shap
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup
import dse_research_utils.metadata.packages as package_metadata
import lightgbm as lgb
import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates import PACKAGE_LIST, cli_output, tuning
from dspopulations_us_birth_certificates.data_utils import (
    check_identifier,
    required_row,
)
from dspopulations_us_birth_certificates.file_io import write_json
from dspopulations_us_birth_certificates.models import (
    MODELS,
    ModelConfig,
    RunConfig,
)
from dspopulations_us_birth_certificates.models.common import (
    RunConfigName,
    prune_features,
)
from dspopulations_us_birth_certificates.models.lgbm_pipeline import (
    LGBMClassifierPipeline,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.provenance import portable_path

# A fit without ``--model-id`` starts from this model's features and settings.
BASELINE_MODEL_ID = "usbc10_m0"

DEFAULT_PRIOR_BEST_PARAMS: dict = {
    "learning_rate": 0.009461164726049449,
    "num_leaves": 180,
    "min_data_in_leaf": 756,
    "min_gain_to_split": 0.9285634625013361,
    "feature_fraction": 0.9239582799934513,
    "bagging_fraction": 0.9185684081749333,
    "bagging_freq": 2,
    "lambda_l1": 0.0005836073944757167,
    "lambda_l2": 0.6142323696066677,
}


_CLI_PROFILE_YEAR_RANGES: dict[str, tuple[int, int]] = {
    "dev": (2023, 2024),
    "test": (2020, 2024),
    "reporting": (2016, 2024),
}


def _profile_defaults(name: RunConfigName) -> dict[str, object]:
    """Translate a RunConfig preset into argparse defaults for fit_model."""
    rc = RunConfig.from_name(name)
    start_year, end_year = _CLI_PROFILE_YEAR_RANGES[name]
    return {
        "start_year": start_year,
        "end_year": end_year,
        "optimize": rc.n_trials > 0,
        "optimize_trials": rc.n_trials,
        "num_boost_round": rc.num_boost_round,
        "early_stopping_rounds": rc.early_stopping_rounds,
        "plots": True,
        "permutation": rc.shap_mode != "skip",
        "shap": rc.shap_mode != "skip",
    }


@dataclass
class FitConfig:
    start_year: int = 2016
    end_year: int = 2024
    include_unknown: bool = True
    training_split: float = 0.8
    num_boost_round: int = 50_000
    early_stopping_rounds: int = 200
    optimize_trials: int = 200
    select_hyperparameters: bool = True
    random_seed: int = 47
    num_threads: int | None = None
    output_dir: Path = field(
        default_factory=lambda: resolve_output_root() / "fit_model"
    )
    drop_features: list[str] = field(default_factory=list)
    prior_best_params_path: Path | None = None
    save_plots: bool = True
    run_permutation: bool = True
    run_shap: bool = True
    write_predictions: bool = False
    duckdb_path: Path = Path("data/us_births.db")
    profile: RunConfigName | None = None
    load_model: Path | None = None
    model_id: str | None = None
    render: bool = False


def parse_args(argv: list[str] | None = None) -> FitConfig:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile", choices=list(RunConfig.preset_names()), default=None)
    pre_ns, _ = pre.parse_known_args(argv)
    profile_defaults = _profile_defaults(pre_ns.profile) if pre_ns.profile else {}

    p = argparse.ArgumentParser(
        description="Fit a LightGBM model for Down syndrome live-birth prediction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--profile",
        choices=list(RunConfig.preset_names()),
        default=None,
        help=(
            "Configuration profile preset — sourced from RunConfig.from_name() "
            "in the package. Individual flags override profile defaults."
        ),
    )

    p.add_argument(
        "--model-id",
        choices=sorted(MODELS.keys()) or None,
        default=None,
        help=(
            "Named model variant from the registry (e.g. usbc10_m0, "
            "usbc10_m1, usbc10_m2). When set, the definition supplies "
            "target_var, numeric/categorical features, base_params, "
            "year_range, include_unknown, selection_history, "
            "shap_scatter_specs, and notes; --drop-features, --start-year, "
            "--end-year, and --include-unknown are therefore ignored. Omit "
            "to use the CLI's ad-hoc feature set."
        ),
    )

    p.add_argument("--start-year", type=int, default=2016)
    p.add_argument("--end-year", type=int, default=2024)
    p.add_argument(
        "--include-unknown",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Treat records with unknown DS status as negatives.",
    )

    p.add_argument("--training-split", type=float, default=0.8)
    p.add_argument("--num-boost-round", type=int, default=50_000)
    p.add_argument("--early-stopping-rounds", type=int, default=200)
    p.add_argument("--random-seed", type=int, default=47)
    p.add_argument(
        "--num-threads",
        type=int,
        default=None,
        help="LightGBM threads (default: physical cores - 2).",
    )

    p.add_argument(
        "--optimize-trials",
        type=int,
        default=200,
        help="Number of Optuna trials (ignored with --no-optimize).",
    )
    p.add_argument(
        "--optimize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run an Optuna search. When disabled, use --prior-best-params, or "
            "the parameters registered for --model-id."
        ),
    )
    p.add_argument(
        "--prior-best-params",
        type=Path,
        default=None,
        help="JSON file with best params to use when --no-optimize is set.",
    )

    p.add_argument(
        "--drop-features",
        nargs="*",
        default=[],
        help="Feature names to drop from the initial set before training.",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Exact run directory; overrides --output-root and DSPOP_OUTPUT_ROOT.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root for timestamped runs (default: DSPOP_OUTPUT_ROOT or output/).",
    )
    p.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--permutation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute permutation importance (slow).",
    )
    p.add_argument(
        "--shap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute SHAP values and plots (slow).",
    )

    p.add_argument(
        "--write-predictions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write per-row predictions back to the DuckDB database.",
    )
    p.add_argument("--duckdb-path", type=Path, default=Path("data/us_births.db"))

    p.add_argument(
        "--load-model",
        type=Path,
        default=None,
        help=(
            "Path to a saved LightGBM model.txt. When set, skips Optuna and "
            "training; re-runs metrics / permutation / SHAP / plots against "
            "the loaded booster. Useful for regenerating diagnostics."
        ),
    )

    p.add_argument(
        "--render",
        action="store_true",
        default=False,
        help=(
            "Invoke `quarto render` on the per-run index.qmd after fitting. "
            "Without this flag the template is copied but not rendered."
        ),
    )

    if profile_defaults:
        p.set_defaults(**profile_defaults)

    ns = p.parse_args(argv)

    out_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / (f"fit_model_{ns.profile}" if ns.profile else "fit_model")
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    return FitConfig(
        start_year=ns.start_year,
        end_year=ns.end_year,
        include_unknown=ns.include_unknown,
        training_split=ns.training_split,
        num_boost_round=ns.num_boost_round,
        early_stopping_rounds=ns.early_stopping_rounds,
        optimize_trials=ns.optimize_trials,
        select_hyperparameters=ns.optimize,
        random_seed=ns.random_seed,
        num_threads=ns.num_threads,
        output_dir=out_dir,
        drop_features=list(ns.drop_features),
        prior_best_params_path=ns.prior_best_params,
        save_plots=ns.plots,
        run_permutation=ns.permutation,
        run_shap=ns.shap,
        write_predictions=ns.write_predictions,
        duckdb_path=ns.duckdb_path,
        profile=ns.profile,
        load_model=ns.load_model,
        model_id=ns.model_id,
        render=ns.render,
    )


def _build_model_config(
    config: FitConfig, params: dict, parameter_source: str
) -> ModelConfig:
    """Describe the model to fit, with the source of its hyperparameters.

    ``--model-id`` takes everything except ``params``, the split fraction and
    the thread count from the registered definition. Without it, the command
    line chooses the years, the unknown-status rule and dropped features of an
    ad-hoc variant of the baseline model.
    """
    base = MODELS[config.model_id or BASELINE_MODEL_ID].to_config()
    if config.model_id is None:
        dropped = tuple(config.drop_features)
        base = replace(
            base,
            model_id=f"fit_model_{config.profile or 'default'}",
            numeric_features=prune_features(base.numeric_features, dropped),
            categorical_features=prune_features(base.categorical_features, dropped),
            year_range=(config.start_year, config.end_year),
            include_unknown=config.include_unknown,
            selection_history=(),
            shap_scatter_specs=(),
            notes=f"Run produced by scripts/fit_model.py with profile={config.profile!r}.",
        )
    train_config = {
        **base.train_config,
        "training_split": config.training_split,
        "parameter_source": parameter_source,
        **_evaluation_split_metadata(config),
    }
    if config.num_threads is not None:
        train_config["num_threads"] = config.num_threads
    return replace(base, params=params, train_config=train_config)


def _evaluation_split_metadata(config: FitConfig) -> dict[str, object]:
    """Describe how the validation split was used.

    No run of this script has a validation set that is independent of tuning.
    Registered and saved parameters come from searches on overlapping births.
    """
    tuned_here = config.select_hyperparameters and config.load_model is None
    if config.load_model is not None:
        role = "reported_metrics"
    elif tuned_here:
        role = "optuna_tuning_early_stopping_and_reported_metrics"
    else:
        role = "early_stopping_and_reported_metrics"
    return {
        "evaluation_split_role": role,
        "hyperparameter_tuning_uses_validation_split": tuned_here,
        "validation_independent_of_hyperparameter_tuning": False,
    }


def _build_run_config(config: FitConfig) -> RunConfig:
    base = (
        RunConfig.from_name(config.profile, random_seed=config.random_seed)
        if config.profile
        else RunConfig.from_name("reporting", random_seed=config.random_seed)
    )
    shap_mode = base.shap_mode if config.run_shap else "skip"
    return replace(
        base,
        num_boost_round=config.num_boost_round,
        early_stopping_rounds=config.early_stopping_rounds,
        n_trials=config.optimize_trials,
        shap_mode=shap_mode,
    )


def _recover_loaded_params(model_path: Path) -> dict:
    """Return the hyperparameters used by a saved booster.

    Prefers a sibling ``best_params.json`` (the per-run artefact fit_model
    writes next to ``model.txt``), since that file captures tuned values
    directly. Falls back to parsing ``booster.params`` from the saved
    ``model.txt``; returns an empty dict if neither is available so the
    caller can still proceed.
    """
    sibling = model_path.parent / "best_params.json"
    if sibling.is_file():
        try:
            with sibling.open() as f:
                return json.load(f)
        except OSError, json.JSONDecodeError:
            pass

    try:
        booster = lgb.Booster(model_file=str(model_path))
    except Exception:  # noqa: BLE001 - surface any LightGBM failure as empty
        return {}
    params = getattr(booster, "params", None) or {}
    return dict(params)


def write_predictions_to_duckdb(
    df: pd.DataFrame,
    gbm: lgb.Booster,
    features: list[str],
    categorical: list[str],
    duckdb_path: Path,
    *,
    predictions_column: str,
    missing_flag_column: str,
) -> None:
    """Replace one model's scores and selection flags in ``us_births``.

    The flag marks the highest-scoring births without a recorded diagnosis. In
    each year and month it marks ``ceil(1.5 * recorded)`` births. The 1.5 is an
    assumption: that certificates record 40% of cases, so 60 are unrecorded for
    each 40 recorded. The flagged births are a selection by the classifier, not
    verified missed cases.

    Only births with ``down_ind = 0`` can be flagged. Births with unknown
    status have no ``down_ind``. Some models train on them as negatives, but
    they are never flagged.

    The scores and flags are complete before the table changes. One transaction
    then replaces the old values, so a failure leaves them as they were.
    """
    import duckdb

    check_identifier(predictions_column, "predictions column")
    check_identifier(missing_flag_column, "missing flag column")

    X_full = df[features].copy()
    X_full[categorical] = X_full[categorical].astype("category")
    scores = pd.DataFrame(
        {
            "id": df["id"],
            "score": gbm.predict(X_full, num_iteration=gbm.best_iteration),
        }
    )

    con = duckdb.connect(str(duckdb_path))
    try:
        con.register("scores_frame", scores)
        # Temporary tables are private to this connection and vanish with it.
        con.execute(
            """
            CREATE TEMP TABLE new_scores AS
            SELECT s.id, s.score, b.year, b.dob_mm, b.down_ind
            FROM scores_frame s JOIN us_births b ON b.id = s.id
            """
        )
        matched, distinct = required_row(
            con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT id) FROM new_scores"
            ).fetchone()
        )
        if not matched == distinct == len(scores):
            raise ValueError(
                "Each scored birth must match one row of us_births by id: "
                f"{len(scores):,} scored, {matched:,} matched, {distinct:,} distinct"
            )
        # ``id`` settles equal scores, so a rerun flags the same births.
        con.execute(
            """
            CREATE TEMP TABLE flagged AS
            WITH quota AS (
                SELECT year, dob_mm, CAST(CEIL(COUNT(*) * 1.5) AS BIGINT) AS n_select
                FROM new_scores
                WHERE down_ind = 1
                GROUP BY year, dob_mm
            )
            SELECT s.id
            FROM new_scores s JOIN quota q USING (year, dob_mm)
            WHERE s.down_ind = 0
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY s.year, s.dob_mm ORDER BY s.score DESC, s.id
            ) <= q.n_select
            """
        )

        con.execute("BEGIN TRANSACTION")
        try:
            con.execute(
                f"ALTER TABLE us_births ADD COLUMN IF NOT EXISTS "
                f"{predictions_column} DOUBLE"
            )
            con.execute(
                f"ALTER TABLE us_births ADD COLUMN IF NOT EXISTS "
                f"{missing_flag_column} BOOLEAN DEFAULT FALSE"
            )
            # Clear only the rows that need it. Most births are outside the
            # scored years, and each updated row adds to the transaction.
            con.execute(
                f"""
                UPDATE us_births
                SET {predictions_column} = NULL, {missing_flag_column} = FALSE
                WHERE ({predictions_column} IS NOT NULL
                       OR {missing_flag_column} IS DISTINCT FROM FALSE)
                  AND id NOT IN (SELECT id FROM new_scores)
                """
            )
            con.execute(
                f"""
                UPDATE us_births b
                SET {predictions_column} = s.score,
                    {missing_flag_column} = s.id IN (SELECT id FROM flagged)
                FROM new_scores s
                WHERE b.id = s.id
                """
            )
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    finally:
        con.close()


def _starting_params(config: FitConfig) -> tuple[dict, str]:
    """Return the hyperparameters known before the data are loaded, and their source.

    A search in this run starts from an empty dictionary.
    """
    if config.load_model is not None:
        params = _recover_loaded_params(config.load_model)
        source = (
            f"loaded model {portable_path(config.load_model)}" if params else "unknown"
        )
    elif config.select_hyperparameters:
        params, source = {}, "Optuna search in this run"
    elif config.prior_best_params_path is not None:
        params = json.loads(config.prior_best_params_path.read_text(encoding="utf-8"))
        source = f"file {portable_path(config.prior_best_params_path)}"
    elif config.model_id is not None:
        params = dict(MODELS[config.model_id].params)
        source = f"registered model {config.model_id}"
    else:
        params, source = dict(DEFAULT_PRIOR_BEST_PARAMS), "DEFAULT_PRIOR_BEST_PARAMS"
    return params, source


def _resolved_run_config(config: FitConfig, model_config: ModelConfig) -> dict:
    """The command's settings, with the values that the model really used.

    ``--model-id`` overrides the years, the unknown-status rule and
    ``--drop-features``, so the command-line values would mislead.
    """
    return {
        **config.__dict__,
        "output_dir": config.output_dir.resolve(),
        "start_year": model_config.year_range[0],
        "end_year": model_config.year_range[1],
        "include_unknown": model_config.include_unknown,
        "drop_features": [] if config.model_id else config.drop_features,
        "target_var": model_config.target_var,
        "confirmed_only": model_config.confirmed_only,
        "parameter_source": model_config.train_config["parameter_source"],
        "params": model_config.params,
    }


def _run_post_fit_steps(
    pipeline: LGBMClassifierPipeline, config: FitConfig, df: pd.DataFrame
) -> bool:
    """Score, explain, save and report the fit, then write predictions if asked.

    Returns ``False`` when a requested report did not render.
    """
    pipeline.compute_metrics()
    if config.run_permutation:
        pipeline.permutation_importance_analysis()
    pipeline.shap_analysis()
    pipeline.save_artefacts(save_plots=config.save_plots)
    pipeline.write_manifest()
    rendered = pipeline.report(render=config.render)

    if config.write_predictions:
        cli_output.section("Write predictions to DuckDB")
        model = pipeline.context.config
        write_predictions_to_duckdb(
            df,
            pipeline.context.final_model,
            [*model.categorical_features, *model.numeric_features],
            list(model.categorical_features),
            config.duckdb_path,
            predictions_column=model.predictions_column,
            missing_flag_column=model.missing_flag_column,
        )
        cli_output.success(
            f"Wrote predictions to {config.duckdb_path} "
            f"(columns {model.predictions_column}, {model.missing_flag_column})"
        )
    return rendered


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    setup.init_script()
    np.random.seed(config.random_seed)

    config.output_dir.mkdir(parents=True, exist_ok=True)

    cli_output.print_run_header(
        command="fit_model",
        profile=config.profile,
        output_dir=config.output_dir,
        model_id=config.model_id,
    )

    cli_output.section("Environment")
    package_metadata.report_package_versions(list(PACKAGE_LIST))

    cli_output.section("Fit configuration")
    cli_output.print_fit_config(config)

    params, source = _starting_params(config)
    pipeline = LGBMClassifierPipeline(
        config=_build_model_config(config, params, source),
        run_config=_build_run_config(config),
        output_dir=config.output_dir,
    )
    ctx = pipeline.context

    cli_output.section("Resolved model + run configuration")
    cli_output.print_model_config(ctx.config)
    cli_output.print_run_config(ctx.run_config)
    cli_output.info(f"Hyperparameters: {source}")

    df = pipeline.load_data(db_path=str(config.duckdb_path))
    pipeline.prepare_features(df)

    if config.load_model is not None:
        cli_output.section("Loading saved model")
        cli_output.info(f"[blue]{config.load_model}[/blue]; skipping tuning and fit")
        cli_output.warning(
            "The validation rows were held out from this model only if it was "
            "fitted with the same data, years, seed and split. Compare the ids "
            "in predictions_valid.parquet."
        )
    elif config.select_hyperparameters:
        ctx.config.params = dict(tuning.run_study(ctx).best_params)

    write_json(ctx.config.params, config.output_dir / "best_params.json")
    write_json(
        _resolved_run_config(config, ctx.config),
        config.output_dir / "run_config.json",
        default=str,
    )

    if config.load_model is not None:
        pipeline.load_final_model(config.load_model)
    else:
        pipeline.train_final()

    rendered = _run_post_fit_steps(pipeline, config, df)

    cli_output.section("Done")
    cli_output.success(f"Artefacts in {config.output_dir}")
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
