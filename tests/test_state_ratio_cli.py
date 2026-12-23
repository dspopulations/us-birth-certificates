# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for the options and run records that the state ratio scripts share.

AI-assisted by Claude Code (Opus 5.6).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dspopulations_us_birth_certificates.selection.config import selection_run_config
from dspopulations_us_birth_certificates.selection.state_ratio_cli import (
    recorded_run,
    run_config_from_args,
)

from .script_loading import load_script

SCRIPTS = (
    "fit_state_ratio_model",
    "fit_state_ratio_scenarios",
    "check_state_ratio_heldout",
    "check_state_ratio_calibration",
)


def _settings(script, *options: str) -> tuple[int, int, float]:
    config = run_config_from_args(script.parse_args(list(options)))
    return config.draws, config.tune, config.target_accept


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_script_defaults_to_the_settings_that_pass_validation(name: str) -> None:
    script = load_script(name)
    assert _settings(script) == (4000, 2000, 0.99)
    # A given option replaces one setting and leaves the others.
    assert _settings(script, "--draws", "1500") == (1500, 2000, 0.99)
    # The other profiles keep the settings all selection models share.
    dev = selection_run_config("dev")
    assert _settings(script, "--profile", "dev") == (
        dev.draws,
        dev.tune,
        dev.target_accept,
    )


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_script_refuses_a_directory_that_holds_a_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script(name)
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    monkeypatch.setattr(script.setup, "init_script", lambda: None)

    def no_fit(*args, **kwargs):
        raise AssertionError("no fit should run")

    sampler = "sample" if name == "fit_state_ratio_model" else "sample_posterior"
    monkeypatch.setattr(script, sampler, no_fit)
    old = tmp_path / "summary.csv"
    old.write_text("an earlier run", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already holds files"):
        script.main(["--output-dir", str(tmp_path)])
    assert [path.name for path in tmp_path.iterdir()] == ["summary.csv"]
    assert old.read_text(encoding="utf-8") == "an earlier run"


def test_a_recorded_run_keeps_the_final_status(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    # An empty directory that exists is accepted.
    with recorded_run(tmp_path):
        assert json.loads(status.read_text(encoding="utf-8")) == {"status": "running"}
        status.write_text('{"status": "passed"}', encoding="utf-8")
    assert json.loads(status.read_text(encoding="utf-8")) == {"status": "passed"}


def test_an_error_after_the_final_status_replaces_a_pass(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(OSError, match="disk full"), recorded_run(out):
        (out / "status.json").write_text('{"status": "passed"}', encoding="utf-8")
        raise OSError("disk full")
    assert json.loads((out / "status.json").read_text(encoding="utf-8")) == {
        "status": "unfinished",
        "error": "OSError: disk full",
    }
