# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the DSP sensitivity grids and their runner.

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
from dspopulations_us_birth_certificates.selection import sensitivity_grids as sg

from .script_loading import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]


runner = load_script("run_dsp_sensitivities")
fit_script = load_script("fit_core_reduction_model")

ALL_FITS = [fit for grid in sg.GRIDS for fit in sg.grid_fits(grid)]
# Options whose parsed form adds a second attribute.
DERIVED = {
    "panel_conditions": {"panel_condition_names"},
    "confirmed_only": {"recorded_definition"},
}


def _parse(fit: sg.SensitivityFit, tmp_path: Path):
    argv = sg.fit_arguments(fit)
    return fit_script.parse_args([*argv, "--output-dir", str(tmp_path)])


def test_grids_hold_the_planned_fits():
    anchor = sg.get_grid("anchor")
    assert [base.model_id for base in anchor.bases] == ["DSP008", "DSP009"]
    # The plan asks for eight changed assumptions from each anchored base.
    assert len(anchor.variations) == 8
    assert len(sg.get_grid("panel").variations) == 2 + len(sg.PANEL_CONTROLS)
    names = [fit.fit_id for fit in ALL_FITS]
    assert len(names) == len(set(names))
    with pytest.raises(ValueError, match="Unknown sensitivity grid"):
        sg.get_grid("race")


def test_panel_controls_match_the_pinned_table():
    table = pd.read_csv(REPO_ROOT / sg.PINNED_PANEL_CSV)
    controls = table.loc[table.role == "control", "condition"]
    assert list(controls) == list(sg.PANEL_CONTROLS)


@pytest.mark.parametrize("fit", ALL_FITS, ids=lambda fit: fit.fit_id)
def test_each_fit_changes_only_its_own_assumption(fit, tmp_path):
    ns = _parse(fit, tmp_path)
    base = _parse(sg.SensitivityFit(fit.grid, fit.base, sg.BASE_VARIATION), tmp_path)
    assert ns.model_definition.model_id == fit.base.model_id
    assert ns.year_range == fit.base.years
    assert ns.random_seed == 47
    changed = {key for key in vars(ns) if vars(ns)[key] != vars(base)[key]}
    expected: set[str] = set()
    for flag, _ in fit.variation.arguments:
        attribute = flag.removeprefix("--").replace("-", "_")
        expected |= {attribute} | DERIVED.get(attribute, set())
    assert changed == expected
    if fit.variation.name != "base":
        assert changed


def test_variation_replaces_the_base_option():
    panel = sg.get_grid("panel")
    fit = sg.grid_fits(panel, variations={"shared_trend"})[0]
    argv = sg.fit_arguments(fit)
    assert argv.count("--panel-prevalence-trend-sigma") == 1
    flag = argv.index("--panel-prevalence-trend-sigma")
    assert argv[flag + 1] == f"{sg.DEFAULT_PANEL_PREVALENCE_TREND_SIGMA:g}"


def test_dropping_a_control_keeps_the_other_three(tmp_path):
    fit = sg.grid_fits(sg.get_grid("panel"), variations={"without_ca_limb"})[0]
    ns = _parse(fit, tmp_path)
    assert ns.panel_condition_names == ["ca_hypo", "ca_clpal", "ca_cleft"]
    assert ns.panel_conditions_csv == Path(sg.PINNED_PANEL_CSV)


def test_overrides_replace_the_base_sampler(tmp_path):
    fit = sg.grid_fits(sg.get_grid("anchor"), bases={"DSP008"})[0]
    database = tmp_path / "births.db"
    argv = sg.fit_arguments(
        fit,
        overrides={"--draws": 50, "--tune": None, "--duckdb-path": database},
    )
    ns = fit_script.parse_args([*argv, "--output-dir", str(tmp_path)])
    assert ns.overrides == {"draws": 50, "tune": 4000, "target_accept": 0.99}
    assert ns.duckdb_path == database
    # DSP004 keeps the profile's own sampler settings.
    dsp004 = sg.grid_fits(sg.get_grid("reduction"))[0]
    assert "--draws" not in sg.fit_arguments(dsp004)


def test_an_override_of_zero_reaches_the_fit():
    overrides = {"--tune": 0, "--draws": None, "--render": False}
    drift = ds.fit_arguments(ds.get_scenario("no_drift"), overrides=overrides)
    grid = sg.fit_arguments(sg.grid_fits(sg.get_grid("anchor"))[0], overrides=overrides)
    for argv in (drift, grid):
        assert argv[argv.index("--tune") + 1] == "0"
        assert "--render" not in argv
        assert "None" not in argv


def _fake_run(
    run_dir: Path,
    *,
    first_year: int = 2004,
    anchored: bool = True,
    total: float = 4000.0,
    status: str = "passed",
) -> None:
    years = np.arange(first_year, 2025)
    chains, draws = 2, 50
    rng = np.random.default_rng(2)
    shape = (chains, draws, len(years))
    counts = total + 10 * rng.standard_normal(shape)
    recording = np.full(shape, 0.35) + 0.01 * rng.standard_normal(shape)
    posterior = xr.Dataset(
        {
            "recording_s_year": (("chain", "draw", "year"), recording),
            "true_count_year": (("chain", "draw", "year"), counts),
        },
        coords={
            "chain": range(chains),
            "draw": range(draws),
            "year": years - first_year,
        },
    )
    if anchored:
        # Prevalence falls 2% a year from 2018.
        prevalence = 0.0013 * np.where(years > 2018, 0.98 ** (years - 2018), 1.0)
        posterior["prevalence_year"] = (
            ("chain", "draw", "year"),
            np.broadcast_to(prevalence, shape).copy(),
        )
        posterior["panel_loading_ds"] = (("chain", "draw"), np.ones((chains, draws)))
    run_dir.mkdir(parents=True, exist_ok=True)
    xr.DataTree.from_dict({"posterior": posterior}).to_netcdf(run_dir / "idata.nc")
    validation = {
        "status": status,
        "convergence": {"max_rhat": 1.002, "min_ess": 900.0},
        "divergences": 0,
        "max_treedepth_hits": 3,
        "bfmi": [0.9, 0.8],
    }
    (run_dir / "validation.json").write_text(json.dumps(validation))
    (run_dir / "config.json").write_text(json.dumps({"year_range": [first_year, 2024]}))


def test_summarise_fit_reports_prevalence_change(tmp_path):
    fit = sg.grid_fits(sg.get_grid("panel"))[0]
    _fake_run(tmp_path)
    table = sg.summarise_fit(tmp_path, fit).set_index("quantity")
    change = table.loc["prevalence_change_2018_2024_pct", "mean"]
    assert change == pytest.approx(100 * (0.98**6 - 1))
    assert table.loc["expected_livebirths_2016_2024", "mean"] == pytest.approx(
        9 * 4000, rel=0.01
    )
    assert table.loc["panel_loading_ds", "mean"] == 1
    assert set(table.validation_status) == {"passed"}
    # Constant draws give quantiles that differ from the mean by rounding.
    slack = 1e-9 * table["mean"].abs().max()
    assert (table.lo <= table["mean"] + slack).all()
    assert (table["mean"] <= table.hi + slack).all()


def test_summarise_fit_without_the_anchor_skips_prevalence(tmp_path):
    fit = sg.grid_fits(sg.get_grid("reduction"))[0]
    _fake_run(tmp_path, first_year=2016, anchored=False)
    table = sg.summarise_fit(tmp_path, fit)
    assert set(table.quantity) == {
        "expected_livebirths_2016_2024",
        "recording_2016",
        "recording_2024",
    }


def test_compare_to_base_gives_changes_from_the_base():
    def rows(fit: str, mean: float, half: float, quantity: str) -> dict:
        return dict(
            base="DSP008",
            fit=fit,
            quantity=quantity,
            mean=mean,
            lo=mean - half,
            hi=mean + half,
        )

    table = pd.DataFrame(
        [
            rows("base", 100.0, 10.0, "total"),
            rows("base", -5.0, 1.0, "change_pct"),
            rows("obs_sigma_0.20", 110.0, 15.0, "total"),
            rows("obs_sigma_0.20", -3.0, 2.0, "change_pct"),
        ]
    )
    out = sg.compare_to_base(table).set_index(["fit", "quantity"])
    total = out.loc[("obs_sigma_0.20", "total")]
    assert total.pct_from_base == pytest.approx(10.0)
    assert total.width_ratio == pytest.approx(1.5)
    change = out.loc[("obs_sigma_0.20", "change_pct")]
    assert change.diff_from_base == pytest.approx(2.0)
    assert np.isnan(change.pct_from_base)
    orphan = sg.compare_to_base(table.assign(base=["A", "A", "B", "B"]))
    assert orphan.loc[orphan.base == "B", "base_mean"].isna().all()
    # A rerun of one fit has no base fit at all.
    alone = sg.compare_to_base(table[table.fit != "base"])
    assert len(alone) == 2
    assert alone.base_mean.isna().all()


def test_fit_record_reads_the_validation(tmp_path):
    fit = sg.grid_fits(sg.get_grid("anchor"))[1]
    _fake_run(tmp_path)
    record = sg.fit_record(tmp_path, fit, exit_code=0, seconds=12.34)
    assert record["validation_status"] == "passed"
    assert record["max_rhat"] == 1.002
    assert record["min_bfmi"] == 0.8
    assert record["max_treedepth_hits"] == 3
    assert record["seconds"] == 12.3
    missing = sg.fit_record(tmp_path / "absent", fit, exit_code=1, seconds=0.0)
    assert missing["validation_status"] == "missing"
    assert missing["max_rhat"] is None


def test_dry_run_writes_the_plan_without_fitting(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("dry run must not fit")

    monkeypatch.setattr(batch_runs.subprocess, "run", fail)
    out = tmp_path / "plan"
    assert runner.main(["--dry-run", "--output-dir", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text())
    assert len(plan["fits"]) == len(ALL_FITS)
    assert plan["fits"][0]["fit_id"] == "DSP008/base"
    assert plan["fits"][0]["description"] == sg.ANCHOR_GRID.bases[0].description


def test_runner_filters_bases_and_fits(tmp_path):
    args = runner.parse_args(
        [
            "--grids",
            "anchor",
            "--bases",
            "DSP009_default_drift",
            "--fits",
            "base",
            "confirmed_only",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert [fit.fit_id for fit in args.selected_fits] == [
        "DSP009_default_drift/base",
        "DSP009_default_drift/confirmed_only",
    ]


@pytest.mark.parametrize(
    "argv",
    [
        ["--grids", "reduction", "--bases", "DSP008"],
        ["--fits", "shared_trends"],
        ["--grids", "anchor", "anchor"],
    ],
)
def test_runner_rejects_bad_selections(argv, tmp_path):
    with pytest.raises(SystemExit):
        runner.parse_args([*argv, "--output-dir", str(tmp_path)])


def test_runner_fits_each_fit_and_records_status(tmp_path, monkeypatch):
    calls = []

    def fake_fit(command, check):
        calls.append(command)
        run_dir = Path(command[command.index("--output-dir") + 1])
        failed = run_dir.name == "f_high"
        _fake_run(
            run_dir,
            first_year=2016,
            anchored=False,
            total=4400.0 if run_dir.name == "f_zero" else 4000.0,
            status="failed" if failed else "passed",
        )
        # The fit script exits 2 after a fit that fails validation.
        return subprocess.CompletedProcess(command, 2 if failed else 0)

    monkeypatch.setattr(batch_runs.subprocess, "run", fake_fit)
    out = tmp_path / "runs"
    code = runner.main(
        [
            "--grids",
            "reduction",
            "--fits",
            "base",
            "f_zero",
            "f_high",
            "--output-dir",
            str(out),
        ]
    )
    assert code == 1
    assert len(calls) == 3
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "failed"
    assert status["fits"]["DSP004/f_high"] == {
        "exit_code": 2,
        "validation_status": "failed",
    }
    fits = pd.read_csv(out / "sensitivity_fits.csv")
    assert list(fits.fit) == ["base", "f_zero", "f_high"]
    assert list(fits.exit_code) == [0, 0, 2]
    grid = pd.read_csv(out / "sensitivity_grid.csv").set_index(["fit", "quantity"])
    total = grid.loc[("f_zero", "expected_livebirths_2016_2024")]
    assert total.pct_from_base == pytest.approx(10.0, abs=0.1)
