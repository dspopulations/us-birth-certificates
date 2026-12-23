# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the DSP009 recording-drift scenarios and their runner.

AI-assisted by Claude Code (Opus 5.5).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from dspopulations_us_birth_certificates.selection import batch_runs
from dspopulations_us_birth_certificates.selection import drift_scenarios as ds

from .script_loading import load_script

runner = load_script("run_dsp009_drift_scenarios")
fit_script = load_script("fit_core_reduction_model")


def test_scenarios_span_both_allocation_corners():
    assert len(set(ds.SCENARIO_NAMES)) == len(ds.SCENARIOS)
    assert ds.get_scenario("no_drift").drift_sigma == 0
    assert ds.get_scenario("flat_prevalence").forecast_flat
    sigmas = [s.drift_sigma for s in ds.SCENARIOS if not s.forecast_flat]
    assert sigmas == sorted(sigmas)
    with pytest.raises(ValueError, match="Unknown drift scenario"):
        ds.get_scenario("pooled")


def test_registry_fall_against_each_drift_prior():
    steps = ds.DEFAULT_YEARS[1] - ds.LAST_ANCHORED_YEAR
    change = abs(ds.logit_change(ds.REGISTRY_TREND_PCT[0], steps))
    assert change == pytest.approx(0.206, abs=0.001)
    default = change / ds.prior_drift_sd(
        ds.get_scenario("default_drift").drift_sigma, steps
    )
    wide = change / ds.prior_drift_sd(ds.get_scenario("wide_drift").drift_sigma, steps)
    # The descriptions say the default puts the registry fall at about 1.7
    # prior SDs and the wide scale within one.
    assert default == pytest.approx(1.7, abs=0.05)
    assert wide < 1


@pytest.mark.parametrize("name", ds.SCENARIO_NAMES)
def test_fit_arguments_parse_in_the_fit_script(name, tmp_path):
    scenario = ds.get_scenario(name)
    argv = ds.fit_arguments(
        scenario, overrides={"--draws": 10, "--render": True, "--tune": None}
    )
    ns = fit_script.parse_args([*argv, "--output-dir", str(tmp_path)])
    assert ns.model_definition.model_id == "DSP009"
    assert ns.year_range == ds.DEFAULT_YEARS
    assert ns.profile == "reporting"
    assert ns.recording_s_drift_sigma == scenario.drift_sigma
    assert ns.anchor_forecast_flat == scenario.forecast_flat
    assert ns.overrides == {"draws": 10}
    assert ns.render


def _fake_run(run_dir: Path, *, drift: bool = True, status: str = "passed") -> None:
    years = np.arange(2004, 2025)
    chains, draws = 2, 50
    rng = np.random.default_rng(1)
    level = 0.35 * np.where(years > 2020, 0.95 ** (years - 2020), 1.0)
    recording = level * (1 + 0.01 * rng.standard_normal((chains, draws, len(years))))
    counts = 4000 + 10 * rng.standard_normal((chains, draws, len(years)))
    posterior = xr.Dataset(
        {
            "recording_s_year": (("chain", "draw", "year"), recording),
            "true_count_year": (("chain", "draw", "year"), counts),
        },
        # Fits index years from the first fitted year, as config.json records.
        coords={"chain": range(chains), "draw": range(draws), "year": years - 2004},
    )
    if drift:
        final = recording[..., -1] / recording[..., years == 2020][..., 0]
        posterior["recording_s_drift_ratio"] = (("chain", "draw"), final)
    run_dir.mkdir(parents=True, exist_ok=True)
    xr.DataTree.from_dict({"posterior": posterior}).to_netcdf(run_dir / "idata.nc")
    (run_dir / "validation.json").write_text(json.dumps({"status": status}))
    (run_dir / "config.json").write_text(json.dumps({"year_range": [2004, 2024]}))


def test_summarise_run_reports_joint_draw_quantities(tmp_path):
    _fake_run(tmp_path)
    table = ds.summarise_run(tmp_path, ds.get_scenario("wide_drift")).set_index(
        "quantity"
    )
    assert set(table.validation_status) == {"passed"}
    # Recording is flat to 2020, then falls 5% a year to 2023.
    trend = table.loc["recording_change_2016_2023_pct_per_year"]
    assert trend["mean"] == pytest.approx(100 * (0.95 ** (3 / 7) - 1), abs=0.3)
    assert trend.registry_mean == ds.REGISTRY_TREND_PCT[0]
    assert table.loc["recording_drift_ratio", "mean"] == pytest.approx(
        0.95**4, abs=0.02
    )
    assert table.loc["expected_livebirths_2016_2024", "mean"] == pytest.approx(
        9 * 4000, rel=0.01
    )
    assert np.isnan(table.loc["recording_2024", "registry_mean"])
    assert (table.lo <= table["mean"]).all() and (table["mean"] <= table.hi).all()


def test_summarise_run_without_drift_has_unit_ratio(tmp_path):
    _fake_run(tmp_path, drift=False)
    table = ds.summarise_run(tmp_path, ds.get_scenario("no_drift")).set_index(
        "quantity"
    )
    assert table.loc["recording_drift_ratio", ["mean", "lo", "hi"]].tolist() == [
        1.0,
        1.0,
        1.0,
    ]


def test_dry_run_writes_the_plan_without_fitting(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("dry run must not fit")

    monkeypatch.setattr(batch_runs.subprocess, "run", fail)
    out = tmp_path / "plan"
    assert runner.main(["--dry-run", "--output-dir", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text())
    assert [s["name"] for s in plan["scenarios"]] == list(ds.SCENARIO_NAMES)
    assert plan["drift_steps_to_final_year"] == 4
    no_drift = plan["scenarios"][0]
    assert no_drift["registry_change_in_prior_sd"] is None
    assert "--anchor-forecast-flat" in plan["scenarios"][-1]["fit_arguments"]


def test_runner_passes_the_database_to_every_fit(tmp_path):
    database = tmp_path / "births.db"
    args = runner.parse_args(
        ["--duckdb-path", str(database), "--output-dir", str(tmp_path / "plan")]
    )
    plan = runner.build_plan(args)
    for scenario in plan["scenarios"]:
        argv = scenario["fit_arguments"]
        assert argv[argv.index("--duckdb-path") + 1] == str(database)
        ns = fit_script.parse_args([*argv, "--output-dir", str(tmp_path / "fit")])
        assert ns.duckdb_path == database
    default = runner.build_plan(
        runner.parse_args(["--output-dir", str(tmp_path / "default")])
    )
    assert all("--duckdb-path" not in s["fit_arguments"] for s in default["scenarios"])


def test_runner_fits_each_scenario_and_records_status(tmp_path, monkeypatch):
    calls = []

    def fake_fit(command, check):
        calls.append(command)
        run_dir = Path(command[command.index("--output-dir") + 1])
        name = run_dir.name
        _fake_run(
            run_dir,
            drift=name != "no_drift",
            status="failed" if name == "flat_prevalence" else "passed",
        )
        # The fit script exits 2 after a fit that fails validation.
        return subprocess.CompletedProcess(
            command, 2 if name == "flat_prevalence" else 0
        )

    monkeypatch.setattr(batch_runs.subprocess, "run", fake_fit)
    out = tmp_path / "runs"
    code = runner.main(["--profile", "dev", "--draws", "20", "--output-dir", str(out)])
    # One scenario failed validation, so the run reports failure.
    assert code == 1
    assert len(calls) == len(ds.SCENARIOS)
    assert all("--draws" in call and "20" in call for call in calls)
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["scenarios"]["flat_prevalence"] == {
        "exit_code": 2,
        "validation_status": "failed",
    }
    table = pd.read_csv(out / "drift_scenarios.csv")
    assert set(table.scenario) == set(ds.SCENARIO_NAMES)


@pytest.mark.parametrize("years", ["2004-2020", "2018-2023", "2018-2024", "2004-2023"])
def test_runner_rejects_years_that_the_table_cannot_summarise(
    years, tmp_path, capsys: pytest.CaptureFixture[str]
):
    with pytest.raises(SystemExit):
        runner.parse_args(["--years", years, "--output-dir", str(tmp_path)])
    assert "2016-2024" in capsys.readouterr().err


def test_runner_accepts_the_shortest_range_with_a_table(tmp_path):
    args = runner.parse_args(["--years", "2016-2024", "--output-dir", str(tmp_path)])
    assert args.years == (2016, 2024)


def test_runner_keeps_the_table_when_a_batch_stops_early(tmp_path, monkeypatch):
    def fake_fit(command, check):
        run_dir = Path(command[command.index("--output-dir") + 1])
        if run_dir.name == "wide_drift":
            raise KeyboardInterrupt
        _fake_run(run_dir)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(batch_runs.subprocess, "run", fake_fit)
    out = tmp_path / "runs"
    with pytest.raises(KeyboardInterrupt):
        runner.main(["--output-dir", str(out)])
    table = pd.read_csv(out / "drift_scenarios.csv")
    assert set(table.scenario) == {"no_drift", "default_drift"}
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "running"
    assert set(status["scenarios"]) == {"no_drift", "default_drift"}


def test_runner_records_a_summary_failure_and_continues(tmp_path, monkeypatch):
    def fake_fit(command, check):
        run_dir = Path(command[command.index("--output-dir") + 1])
        _fake_run(run_dir)
        if run_dir.name == "no_drift":
            (run_dir / "config.json").write_text(
                json.dumps({"year_range": [2018, 2024]})
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(batch_runs.subprocess, "run", fake_fit)
    out = tmp_path / "runs"
    assert runner.main(["--output-dir", str(out)]) == 1
    status = json.loads((out / "status.json").read_text())["scenarios"]
    assert status["no_drift"]["validation_status"] == "summary_failed"
    assert "no year" in status["no_drift"]["summary_error"]
    assert status["wide_drift"]["validation_status"] == "passed"
    table = pd.read_csv(out / "drift_scenarios.csv")
    assert "no_drift" not in set(table.scenario)
