"""Status, provenance and outputs of ``scripts/evaluate_classifier.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from .script_loading import load_script
from .synthetic_natality import natality_frame, write_us_births

evaluate_classifier = load_script("evaluate_classifier")


@pytest.fixture
def arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A small evaluation, started outside the repository."""
    monkeypatch.setattr(evaluate_classifier, "init_script", lambda: None)
    monkeypatch.chdir(tmp_path)
    write_us_births(tmp_path / "births.db", natality_frame())
    return [
        *("--duckdb-path", "births.db", "--output-dir", "run"),
        *("--start-year", "2023", "--end-year", "2024"),
        *("--outer-folds", "2", "--inner-folds", "2", "--n-trials", "1"),
        *("--num-boost-round", "3", "--num-threads", "1"),
    ]


def test_evaluation_runs_from_any_directory(arguments: list[str]) -> None:
    assert evaluate_classifier.main(arguments) == 0

    run = Path("run")
    assert json.loads((run / "status.json").read_text()) == {"status": "complete"}
    config = json.loads((run / "run_config.json").read_text())
    assert "scripts/evaluate_classifier.py" in config["source_sha256"]
    assert (
        "src/dspopulations_us_birth_certificates/evaluation.py"
        in config["source_sha256"]
    )
    assert len(config["lockfile_sha256"]) == 64
    folds = pd.read_csv(run / "fold_metrics.csv")
    assert folds["n"].sum() == len(natality_frame())


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_failed_evaluation_is_not_left_running(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    def fail(*args, **kwargs):
        raise error("stopped")

    monkeypatch.setattr(evaluate_classifier, "nested_cross_validate", fail)

    with pytest.raises(error):
        evaluate_classifier.main(arguments)

    status = json.loads(Path("run/status.json").read_text())
    assert status == {"status": "failed", "error": error.__name__}
