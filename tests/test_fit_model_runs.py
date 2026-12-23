"""``scripts/fit_model.py`` from the database to its artefacts, on synthetic births."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates import data_utils, tuning
from dspopulations_us_birth_certificates.models import MODELS
from dspopulations_us_birth_certificates.models.base_pipeline import EstimatorPipeline
from dspopulations_us_birth_certificates.provenance import portable_path

from .script_loading import load_script
from .synthetic_natality import natality_frame, write_us_births

fit_model = load_script("fit_model")
tune_model = load_script("tune_model")

_QUICK = [
    *("--num-boost-round", "5", "--early-stopping-rounds", "2", "--num-threads", "1"),
    *("--no-plots", "--no-permutation", "--no-shap"),
]


@pytest.fixture(scope="module")
def births_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("births") / "births.db"
    return write_us_births(path, natality_frame())


@pytest.fixture(autouse=True)
def quiet_start(monkeypatch: pytest.MonkeyPatch) -> None:
    for script in (fit_model, tune_model):
        monkeypatch.setattr(script.setup, "init_script", lambda: None)
        monkeypatch.setattr(
            script.package_metadata, "report_package_versions", lambda _: None
        )


def _fit(output_dir: Path, db: Path, *args: str) -> int:
    return fit_model.main(
        ["--output-dir", str(output_dir), "--duckdb-path", str(db), *_QUICK, *args]
    )


def _read(run: Path, name: str) -> dict:
    return json.loads((run / name).read_text())


def test_tuning_and_fitting_share_one_load_and_one_split(
    births_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tune_model.py`` with the same seed must also run the same trials."""
    loads, studies, tuned_ids = [], [], []
    real_load, real_study = data_utils.load_predictors_data, tuning.run_study

    def load(**options):
        loads.append(options)
        return real_load(**options)

    def study(ctx, **options):
        tuned_ids.append(ctx.valid_ids.tolist())
        studies.append(real_study(ctx, **options))
        return studies[-1]

    monkeypatch.setattr(data_utils, "load_predictors_data", load)
    monkeypatch.setattr(tuning, "run_study", study)

    run = tmp_path / "fit"
    assert (
        _fit(run, births_db, "--model-id", "usbc10_m1", "--optimize-trials", "2") == 0
    )

    assert len(loads) == 1
    predictions = pd.read_parquet(run / "predictions_valid.parquet")
    assert predictions["id"].tolist() == tuned_ids[0]
    labels = natality_frame().set_index("id")["down_ind"]
    assert predictions["y_true"].tolist() == labels[predictions["id"]].tolist()
    assert _read(run, "config.json")["params"] == studies[0].best_params
    metrics = _read(run, "metrics.json")
    assert (
        metrics["evaluation_split_role"]
        == "optuna_tuning_early_stopping_and_reported_metrics"
    )
    assert metrics["validation_independent_of_hyperparameter_tuning"] is False

    tune_model.main(
        ["usbc10_m1", "--n-trials", "2", "--duckdb-path", str(births_db)]
        + ["--num-boost-round", "5", "--early-stopping-rounds", "2"]
        + ["--output-root", str(tmp_path / "tuning")]
    )
    assert tuned_ids[1] == tuned_ids[0]
    assert [(trial.params, trial.value) for trial in studies[1].trials] == [
        (trial.params, trial.value) for trial in studies[0].trials
    ]


@pytest.mark.parametrize("source", ["registry", "file", "built-in"])
def test_saved_parameters_are_used_and_their_source_is_recorded(
    births_db: Path, tmp_path: Path, source: str
) -> None:
    """``--model-id`` ignores the years and dropped features given beside it."""
    saved = {"learning_rate": 0.2, "min_data_in_leaf": 25}
    params_file = tmp_path / "saved.json"
    params_file.write_text(json.dumps(saved))
    args, expected, label = {
        "registry": (
            ["--model-id", "usbc10_m1"],
            MODELS["usbc10_m1"].params,
            "registered model usbc10_m1",
        ),
        "file": (
            ["--model-id", "usbc10_m1", "--prior-best-params", str(params_file)],
            saved,
            f"file {portable_path(params_file)}",
        ),
        "built-in": (
            [],
            fit_model.DEFAULT_PRIOR_BEST_PARAMS,
            "DEFAULT_PRIOR_BEST_PARAMS",
        ),
    }[source]
    run = tmp_path / "run"

    ad_hoc = ["--start-year", "2023", "--end-year", "2024", "--drop-features", "bmi"]
    assert _fit(run, births_db, "--no-optimize", *args, *ad_hoc) == 0

    config, run_config = _read(run, "config.json"), _read(run, "run_config.json")
    assert config["params"] == run_config["params"] == expected
    assert _read(run, "best_params.json") == expected
    assert config["train_config"]["parameter_source"] == label
    assert run_config["parameter_source"] == label
    assert [run_config["start_year"], run_config["end_year"]] == config["year_range"]
    assert config["year_range"] == (
        [2023, 2024] if source == "built-in" else [2016, 2025]
    )
    dropped = ["bmi"] if source == "built-in" else []
    assert run_config["drop_features"] == dropped
    assert ("bmi" in config["numeric_features"]) is (dropped == [])
    metrics = _read(run, "metrics.json")
    assert metrics["evaluation_split_role"] == "early_stopping_and_reported_metrics"
    assert metrics["validation_independent_of_hyperparameter_tuning"] is False


def test_loaded_model_gives_the_scores_of_the_run_that_saved_it(
    births_db: Path, tmp_path: Path
) -> None:
    first, again = tmp_path / "first", tmp_path / "again"
    model = ["--model-id", "usbc10_m1"]
    assert _fit(first, births_db, "--no-optimize", *model) == 0

    assert _fit(again, births_db, *model, "--load-model", str(first / "model.txt")) == 0

    pd.testing.assert_frame_equal(
        pd.read_parquet(first / "predictions_valid.parquet"),
        pd.read_parquet(again / "predictions_valid.parquet"),
    )
    assert _read(again, "config.json")["params"] == MODELS["usbc10_m1"].params
    metrics = _read(again, "metrics.json")
    assert metrics["evaluation_split_role"] == "reported_metrics"
    assert metrics["validation_independent_of_hyperparameter_tuning"] is False


def test_parameters_that_cannot_be_recovered_are_unknown(tmp_path: Path) -> None:
    """The registry's parameters may not be those of the loaded model."""
    model = tmp_path / "model.txt"
    model.write_text("not a model")
    config = fit_model.parse_args(
        ["--model-id", "usbc10_m1", "--load-model", str(model)]
    )

    params, source = fit_model._starting_params(config)

    assert source == "unknown"
    assert fit_model._build_model_config(config, params, source).params == {}


def test_failed_render_gives_exit_status_1_and_keeps_the_scores(
    births_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(EstimatorPipeline, "report", lambda self, render: not render)
    db = write_us_births(tmp_path / "births.db", natality_frame())
    args = ["--no-optimize", "--model-id", "usbc10_m1", "--write-predictions"]

    assert _fit(tmp_path / "run", db, *args, "--render") == 1

    con = duckdb.connect(str(db), read_only=True)
    try:
        births = con.execute(
            "SELECT p_ds_lb_pred_01 AS score, ds_pred_missing AS flag, down_ind, "
            "year, dob_mm FROM us_births"
        ).df()
    finally:
        con.close()
    assert births["score"].notna().all()
    assert (births.loc[births["flag"], "down_ind"] == 0).all()
    months = births.groupby(["year", "dob_mm"])
    np.testing.assert_array_equal(
        months["flag"].sum(), np.ceil(1.5 * months["down_ind"].sum())
    )


def test_every_explanation_and_plot_is_saved(births_db: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"min_data_in_leaf": 20, "learning_rate": 0.1}))

    status = _fit(
        run,
        births_db,
        *("--no-optimize", "--model-id", "usbc10_m2"),
        *("--prior-best-params", str(params), "--num-boost-round", "20"),
        *("--early-stopping-rounds", "20"),
        *("--plots", "--permutation", "--shap"),
    )

    assert status == 0
    signals = {"ab_nicu", "ca_cchd", "mage_c"}
    for name in ("permutation_importance.csv", "shap_importance.csv"):
        assert pd.read_csv(run / name)["feature"].iloc[0] in signals
    plots = {path.name for path in (run / "plots").glob("*.png")}
    assert {
        "roc_curve.png",
        "precision_recall_curve.png",
        "permutation_importances.png",
        "dendrogram.png",
        "correlation_heatmap.png",
        "shap_bar.png",
        "shap_beeswarm.png",
        "shap_bmi_vs_mage_c.png",
    } <= plots
