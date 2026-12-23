"""Tests for ``scripts/audit_anchored_chain_health.py``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from .script_loading import load_script

audit = load_script("audit_anchored_chain_health")


def _write_fit(run_dir: Path, *, chains: int = 2, **changes: float) -> Path:
    """Write a healthy anchored fit, then change its last chain.

    A change sets one draw of that variable, or every draw for
    ``recording_level`` and ``eta_level``.
    """
    draws, years = 200, 3
    rng = np.random.default_rng(4)
    eta = 0.7 + 0.01 * rng.standard_normal((chains, draws, years))
    recording = 0.35 + 0.0001 * rng.standard_normal((chains, draws))
    if "recording_level" in changes:
        recording[-1] = changes["recording_level"]
    if "eta_level" in changes:
        eta[-1] = changes["eta_level"]
    if "eta_year" in changes:
        eta[-1, 0, 0] = changes["eta_year"]
    if "recording_s" in changes:
        recording[-1, 0] = changes["recording_s"]
    posterior = xr.Dataset(
        {
            "eta_year": (("chain", "draw", "year"), eta),
            "recording_s": (("chain", "draw"), recording),
            "anchor_obs_sigma": ((), 0.05),
        }
    )
    run_dir.mkdir(parents=True)
    xr.DataTree.from_dict({"posterior": posterior}).to_netcdf(run_dir / "idata.nc")
    config = {"model": {"model_id": "DSP008", "reduction_model": "anchor"}}
    (run_dir / "config.json").write_text(json.dumps(config))
    return run_dir


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({}, "CLEAN"),
        ({"recording_s": np.nan}, "INCOMPLETE"),
        ({"eta_year": np.nan}, "INCOMPLETE"),
        ({"chains": 1}, "INCOMPLETE"),
        ({"eta_year": 1.2}, "SUSPECT"),
        ({"recording_level": 0.36}, "SUSPECT"),
        ({"recording_level": 0.20}, "DEGENERATE"),
        ({"eta_level": 2.0}, "DEGENERATE"),
    ],
)
def test_verdict_and_strict_exit_code(tmp_path, changes, verdict):
    run_dir = _write_fit(tmp_path / "fit", **changes)
    out = tmp_path / "audit"

    code = audit.main([str(run_dir), "--strict", "--output-dir", str(out)])

    assert pd.read_csv(out / "anchored_chain_health.csv").verdict.tolist() == [verdict]
    assert code == (0 if verdict == "CLEAN" else 1)
    assert (out / "anchored_chain_detail.csv").exists() == (verdict != "CLEAN")


def test_a_degenerate_chain_is_named_even_when_another_has_failed_draws(tmp_path):
    run_dir = _write_fit(tmp_path / "fit", chains=2, eta_level=2.0, recording_s=np.nan)
    verdict, _ = audit.audit_run(run_dir)
    assert verdict["verdict"] == "DEGENERATE"


def test_strict_fails_when_nothing_was_audited(tmp_path, monkeypatch):
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(tmp_path / "empty"))
    assert audit.main([]) == 0
    assert audit.main(["--strict"]) == 1
    # A named directory without a fit fails, also beside a clean one.
    out = ["--output-dir", str(tmp_path / "audit")]
    absent = str(tmp_path / "absent")
    healthy = str(_write_fit(tmp_path / "fit"))
    assert audit.main([absent, "--strict", *out]) == 1
    assert audit.main([healthy, absent, "--strict", *out]) == 1
    assert audit.main([healthy, absent, *out]) == 0


def test_search_and_results_follow_the_output_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(tmp_path / "scratch"))
    run_dir = _write_fit(tmp_path / "scratch/selection_core_reduction/DSP008/run")
    other = _write_fit(tmp_path / "scratch/selection_core_reduction/DSP004/run")
    (other / "config.json").write_text('{"model": {"reduction_model": "year"}}')

    assert audit.main(["--strict"]) == 0

    # Each run has a dated directory, so that it cannot replace an earlier audit.
    (path,) = tmp_path.glob("scratch/anchored_chain_audit/*/anchored_chain_health.csv")
    assert pd.read_csv(path).run.tolist() == [str(run_dir)]


def test_a_clean_audit_removes_the_detail_of_an_earlier_one(tmp_path):
    out = tmp_path / "audit"
    bad = _write_fit(tmp_path / "bad", eta_level=2.0)
    good = _write_fit(tmp_path / "good")
    audit.main([str(bad), "--output-dir", str(out)])
    assert (out / "anchored_chain_detail.csv").exists()
    audit.main([str(good), "--output-dir", str(out)])
    assert not (out / "anchored_chain_detail.csv").exists()


def test_help_describes_the_audit(capsys):
    with pytest.raises(SystemExit):
        audit.parse_args(["--help"])
    assert "Audit surveillance-anchored fits" in capsys.readouterr().out
