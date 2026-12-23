"""Validation status, discovery and manifests of saved selection fits."""

from __future__ import annotations

import json
import os
from pathlib import Path

import arviz as az
import duckdb
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from dspopulations_us_birth_certificates.selection import (
    FitContext,
    SelectionModelConfig,
    fit_validation,
    selection_run_config,
)
from dspopulations_us_birth_certificates.selection import io as selection_io
from dspopulations_us_birth_certificates.selection.io import latest_fit_dir

from .script_loading import load_script


def _run(root: Path, name: str, *, sampled: int, status: str | None = None) -> Path:
    """An otherwise empty run directory with a chosen sampling time and status."""
    run = root / "C/full" / name
    run.mkdir(parents=True)
    (run / "idata.nc").touch()
    os.utime(run / "idata.nc", (sampled, sampled))
    if status is not None:
        (run / "validation.json").write_text(json.dumps({"status": status}))
    return run


@pytest.mark.parametrize("status", ["prior_only", "sampling", "failed"])
def test_latest_fit_dir_skips_prior_only_failed_and_unfinished_runs(tmp_path, status):
    good = _run(tmp_path, "good", sampled=1_000, status="passed")
    _run(tmp_path, "newer", sampled=2_000, status=status)
    assert latest_fit_dir("C", root=tmp_path) == good


def test_latest_fit_dir_ignores_later_writes(tmp_path):
    """A plot or report added to an old run does not make it the latest."""
    old = _run(tmp_path, "old", sampled=1_000, status="passed")
    new = _run(tmp_path, "new", sampled=2_000, status="passed")
    (old / "index.html").touch()
    os.utime(new, (3_000, 3_000))
    os.utime(old, (4_000, 4_000))
    assert latest_fit_dir("C", root=tmp_path) == new


def test_latest_fit_dir_warns_about_a_fit_without_a_validation_record(
    tmp_path, monkeypatch
):
    messages = []
    monkeypatch.setattr(selection_io.cli_output, "warning", messages.append)
    old = _run(tmp_path, "old", sampled=1_000)
    (old / "run_config.json").write_text(json.dumps({"name": "dev"}))
    assert latest_fit_dir("C", root=tmp_path) == old
    assert len(messages) == 1
    assert "no validation record (profile: dev)" in messages[0]
    # A newer valid fit is used without a warning.
    new = _run(tmp_path, "new", sampled=2_000, status="passed")
    assert latest_fit_dir("C", root=tmp_path) == new
    assert len(messages) == 1


def test_manifest_holds_no_absolute_home_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    run = tmp_path / "fits/run"
    config = SelectionModelConfig.from_priors(
        variant="C", spec="full", year_range=(2016, 2024)
    )
    selection_io.save_artefacts(
        FitContext(
            config=config,
            run_config=selection_run_config("dev"),
            output_dir=run,
            cells=pd.DataFrame({"N_cell": [10], "R_cell": [1]}),
            metrics={"validation_status": "passed"},
        ),
        run,
    )
    text = (run / "manifest.json").read_text()
    assert str(tmp_path) not in text
    manifest = json.loads(text)
    assert manifest["output_dir"] == "~/fits/run"
    assert manifest["validation_status"] == "passed"
    assert set(manifest["artefact_sha256"]) == {
        "cells.parquet",
        "config.json",
        "run_config.json",
    }
    assert {"code_revision", "worktree_dirty", "source_sha256"} <= set(manifest)


def test_a_fault_in_the_checks_becomes_a_failed_status(monkeypatch):
    def broken(*args, **kwargs):
        raise ZeroDivisionError("no draws")

    monkeypatch.setattr(fit_validation, "validate_fit", broken)
    summary, result = fit_validation.validate_or_record_failure(None, None)
    assert summary is None
    assert result == {
        "status": "failed",
        "scope": "diagnostics_unavailable",
        "failures": ["ZeroDivisionError: no draws"],
    }


def _independent_draws(model, *, chains: int, draws: int, seed: int) -> xr.DataTree:
    """Prior draws in the shape of a fit. They are independent, so they mix well."""
    from dspopulations_us_birth_certificates.selection.sampling import (
        sample_model_prior,
    )

    prior = sample_model_prior(model, draws=chains * draws, random_seed=seed)

    def as_chains(group: xr.Dataset) -> xr.Dataset:
        stacked = group.isel(chain=0, drop=True)
        index = pd.MultiIndex.from_product(
            [range(chains), range(draws)], names=["chain", "step"]
        )
        coords = xr.Coordinates.from_pandas_multiindex(index, "draw")
        return (
            stacked.drop_vars("draw")
            .assign_coords(coords)
            .unstack("draw")
            .rename(step="draw")
            .transpose("chain", "draw", ...)
        )

    rng = np.random.default_rng(seed)
    stats = az.from_dict(
        {
            "sample_stats": {
                "diverging": np.zeros((chains, draws), dtype=bool),
                "energy": rng.normal(size=(chains, draws)),
            }
        }
    )
    return xr.DataTree.from_dict(
        {
            "posterior": as_chains(prior["prior"].to_dataset()),
            "posterior_predictive": as_chains(prior["prior_predictive"].to_dataset()),
            "sample_stats": stats["sample_stats"].to_dataset(),
        }
    )


@pytest.fixture
def fit_selection(tmp_path, monkeypatch, tiny_selection_cells):
    """The fit script on synthetic cells, with a chosen stand-in for sampling."""
    script = load_script("fit_selection_model")
    database = tmp_path / "empty.db"
    duckdb.connect(str(database)).close()
    monkeypatch.setattr(
        script, "prepare_cells", lambda *a, **k: tiny_selection_cells.copy()
    )
    monkeypatch.setattr(script.setup, "init_script", lambda: None)
    monkeypatch.setattr(
        script.package_metadata, "report_package_versions", lambda *a: None
    )
    directory = tmp_path / "selection/C/full/run"

    def run(sample, *extra: str) -> tuple[int, Path]:
        statuses = []

        def recording_sample(model, **kwargs):
            statuses.append(fit_validation_status(directory))
            return sample(model)

        monkeypatch.setattr(script, "sample", recording_sample)
        arguments = ["--variant", "C", "--duckdb-path", str(database)]
        code = script.main([*arguments, "--output-dir", str(directory), *extra])
        assert statuses == ["sampling"]
        return code, directory

    return run


def fit_validation_status(directory: Path) -> str:
    return json.loads((directory / "validation.json").read_text())["status"]


def test_selection_fit_that_converges_is_recorded_as_passed(fit_selection, tmp_path):
    code, run = fit_selection(
        lambda model: _independent_draws(model, chains=4, draws=1_000, seed=1)
    )
    assert code == 0
    validation = json.loads((run / "validation.json").read_text())
    assert validation["status"] == "passed"
    assert {"s_race", "expected_ds_count_year", "expected_ds_count_total"} <= set(
        validation["checked_variables"]
    )
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["validation_status"] == "passed"
    # The comparison script reads the race rows of this file.
    summary = pd.read_csv(run / "summary.csv", index_col=0)
    assert {"eta_term_race[0]", "s_race[0]"} <= set(summary.index)
    assert latest_fit_dir("C", root=tmp_path / "selection") == run


def test_selection_fit_writes_validation_and_fails_on_poor_convergence(
    fit_selection, tmp_path
):
    code, run = fit_selection(
        lambda model: _independent_draws(model, chains=2, draws=30, seed=1)
    )
    assert code == 2
    assert fit_validation_status(run) == "failed"
    assert json.loads((run / "manifest.json").read_text())["validation_status"] == (
        "failed"
    )
    assert (run / "idata.nc").is_file()
    assert (run / "summary.csv").is_file()
    with pytest.raises(FileNotFoundError, match="No usable fit"):
        latest_fit_dir("C", root=tmp_path / "selection")


def test_selection_fit_is_kept_when_the_checks_cannot_run(fit_selection, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no diagnostics")

    monkeypatch.setattr(fit_validation, "validate_fit", broken)
    code, run = fit_selection(
        lambda model: _independent_draws(model, chains=2, draws=30, seed=1)
    )
    assert code == 2
    validation = json.loads((run / "validation.json").read_text())
    assert validation["failures"] == ["RuntimeError: no diagnostics"]
    assert (run / "idata.nc").is_file()


def test_prior_only_selection_run_is_recorded_as_such(fit_selection):
    from dspopulations_us_birth_certificates.selection.sampling import (
        sample_model_prior,
    )

    code, run = fit_selection(
        lambda model: sample_model_prior(model, draws=20, random_seed=1),
        "--prior-only",
    )
    assert code == 0
    assert fit_validation_status(run) == "prior_only"
    assert not (run / "summary.csv").exists()


def _checks_that_fail_once(monkeypatch) -> None:
    """The first call to the checks raises; later calls run them."""
    calls = []
    original = fit_validation.validate_fit

    def sometimes(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("no diagnostics")
        return original(*args, **kwargs)

    monkeypatch.setattr(fit_validation, "validate_fit", sometimes)


def _short_fit(model, **kwargs) -> xr.DataTree:
    return _independent_draws(model, chains=2, draws=30, seed=1)


def test_sensitivity_run_continues_after_a_validation_fault(
    monkeypatch, tmp_path, tiny_selection_cells
):
    script = load_script("run_selection_sensitivity")
    database = tmp_path / "empty.db"
    duckdb.connect(str(database)).close()
    monkeypatch.setattr(
        script, "prepare_cells", lambda *a, **k: tiny_selection_cells.copy()
    )
    monkeypatch.setattr(script, "init_script", lambda: None)
    monkeypatch.setattr(script, "render_all", lambda *a, **k: None)
    monkeypatch.setattr(script, "sample", _short_fit)
    _checks_that_fail_once(monkeypatch)
    output = tmp_path / "sensitivity"
    scenarios = ["baseline", "recording_wide"]
    arguments = ["--duckdb-path", str(database), "--output-dir", str(output)]
    assert script.main([*arguments, "--scenarios", *scenarios]) == 1
    assert json.loads((output / "status.json").read_text()) == {
        "status": "failed",
        "scenarios": dict.fromkeys(scenarios, "failed"),
    }
    for scenario in scenarios:
        assert fit_validation_status(output / scenario) == "failed"
        assert (output / scenario / "idata.nc").is_file()
        assert (output / scenario / "totals.csv").is_file()
    assert not (output / "baseline/summary.csv").exists()
    assert (output / "recording_wide/summary.csv").is_file()


def test_simulation_study_continues_after_a_validation_fault(monkeypatch, tmp_path):
    script = load_script("validate_dsp_simulation")
    monkeypatch.setattr(script, "init_script", lambda: None)
    monkeypatch.setattr(script, "sample", _short_fit)
    _checks_that_fail_once(monkeypatch)
    output = tmp_path / "simulation"
    arguments = ["--models", "DSP003", "--replicates", "2", "--output-dir", str(output)]
    assert script.main(arguments) == 2
    experiment = json.loads((output / "experiment.json").read_text())
    assert [row["status"] for row in experiment["completed"]] == ["failed", "failed"]
    runs = [output / "DSP003" / str(row["seed"]) for row in experiment["completed"]]
    assert all((run / "idata.nc").is_file() for run in runs)
    assert [(run / "summary.csv").exists() for run in runs] == [False, True]
