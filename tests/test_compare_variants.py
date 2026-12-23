"""Tests for ``scripts/compare_variants.py``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from .script_loading import load_script

compare_variants = load_script("compare_variants")
fit_model = load_script("fit_model")


def _write_fake_run(
    run_dir: Path,
    model_id: str,
    ap: float,
    n_features: int = 30,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "average_precision": ap,
                "roc_auc": 0.9,
                "log_loss": 0.01,
                "brier_score": 0.001,
                "mean_predicted_prob": 0.002,
                "best_iteration": 123,
                "n_valid": 10_000,
                "n_positive_valid": 20,
            }
        )
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "year_range": [2016, 2024],
                "numeric_features": ["a"] * (n_features // 4),
                "categorical_features": ["b"] * (n_features - n_features // 4),
            }
        )
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "git": {"sha": "abcdef1234567890", "dirty": False},
            }
        )
    )


def test_compare_runs_produces_expected_columns(tmp_path: Path) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    _write_fake_run(run_a, "usbc10_m0", ap=0.40, n_features=48)
    _write_fake_run(run_b, "usbc10_m1", ap=0.42, n_features=30)

    df = compare_variants.compare_runs([run_a, run_b])

    assert len(df) == 2
    assert list(df["model_id"]) == ["usbc10_m0", "usbc10_m1"]
    assert list(df["n_features"]) == [48, 30]
    assert list(df["average_precision"]) == [0.40, 0.42]
    assert list(df["git_sha"]) == ["abcdef12", "abcdef12"]


def test_compare_runs_tolerates_missing_manifest(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"average_precision": 0.5}))
    (run / "config.json").write_text(json.dumps({"model_id": "bare"}))
    # No manifest.json

    df = compare_variants.compare_runs([run])
    assert df.iloc[0]["model_id"] == "bare"
    assert df.iloc[0]["average_precision"] == 0.5


def test_by_model_id_finds_the_newest_finished_run_of_fit_model(
    tmp_path: Path,
) -> None:
    """The run directories come from ``fit_model.py`` itself."""

    def run_dir(name: str, *args: str) -> Path:
        parsed = fit_model.parse_args(["--output-root", str(tmp_path), *args])
        return parsed.output_dir.with_name(name)

    older = run_dir("20260101-120000", "--profile", "reporting")
    newer = run_dir("20260101-110000", "--profile", "dev")
    other_model = run_dir("20260101-130000")
    unfinished = run_dir("20260101-140000")
    for age, run in enumerate((unfinished, other_model, newer, older)):
        _write_fake_run(run, "usbc10_m0" if run == other_model else "usbc10_m1", ap=0.3)
        os.utime(run / "metrics.json", (10_000 - age, 10_000 - age))
    (unfinished / "metrics.json").unlink()
    output = tmp_path / "comparison.csv"

    status = compare_variants.main(
        ["--by-model-id", "usbc10_m1", "--output-root", str(tmp_path)]
        + ["--output", str(output)]
    )

    assert status == 0
    assert pd.read_csv(output)["run_dir"].tolist() == [str(newer)]


def test_run_without_metrics_gives_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    _write_fake_run(run, "usbc10_m0", ap=0.3)
    (run / "metrics.json").unlink()

    assert compare_variants.main([str(run), "--output", str(tmp_path / "out.csv")]) == 0

    assert f"no metrics.json in {run}" in capsys.readouterr().err


def test_main_reads_run_dirs_and_writes_csv(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _write_fake_run(run, "usbc10_m0", ap=0.33)
    out = tmp_path / "comparison.csv"
    rc = compare_variants.main([str(run), "--output", str(out)])
    assert rc == 0
    assert out.is_file()


def test_main_errors_on_empty_input(tmp_path: Path) -> None:
    # No run dirs and no --by-model-id → usage error path.
    rc = compare_variants.main(["--output", str(tmp_path / "out.csv")])
    assert rc == 1


def test_main_with_by_model_id_missing_raises(tmp_path: Path) -> None:
    rc = compare_variants.main(
        [
            "--by-model-id",
            "nonexistent",
            "--output-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.csv"),
        ]
    )
    assert rc == 1


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test from a temp cwd so default output paths don't pollute the repo."""
    monkeypatch.chdir(tmp_path)
