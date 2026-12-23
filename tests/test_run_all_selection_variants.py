"""Which saved fits the batch runner reuses, and what it passes to each fit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from .script_loading import load_script


def _saved_fit(
    root: Path,
    variant: str = "C",
    *,
    profile: str = "reporting",
    years: tuple[int, int] = (2016, 2024),
    status: str = "passed",
) -> Path:
    run = root / "selection" / variant / "full/20260101-120000"
    run.mkdir(parents=True)
    (run / "idata.nc").touch()
    for name, payload in (
        ("config", {"spec": "full", "year_range": list(years)}),
        ("run_config", {"name": profile}),
        ("validation", {"status": status}),
    ):
        (run / f"{name}.json").write_text(json.dumps(payload))
    return run


@pytest.fixture
def batch(monkeypatch, tmp_path):
    """Run the batch script and return the command of each fit it starts."""
    runner = load_script("run_all_selection_variants")
    monkeypatch.setattr(runner.setup, "init_script", lambda: None)
    commands = []

    def run_child(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(runner.subprocess, "run", run_child)

    def run(*arguments: str) -> list[list[str]]:
        commands.clear()
        assert runner.main(["--output-root", str(tmp_path), *arguments]) == 0
        return list(commands)

    return run


def test_skip_existing_reuses_a_matching_validated_fit(batch, tmp_path):
    _saved_fit(tmp_path)
    assert batch("--variants", "C", "--skip-existing") == []
    assert len(batch("--variants", "C")) == 1


@pytest.mark.parametrize(
    ("saved", "reason"),
    [
        ({"profile": "dev"}, "profile 'dev', not 'reporting'"),
        ({"years": (2020, 2024)}, "years [2020, 2024], not [2016, 2024]"),
        ({"status": "failed"}, "validation 'failed', not 'passed'"),
        ({"status": "prior_only"}, "validation 'prior_only', not 'passed'"),
    ],
)
def test_skip_existing_refits_when_the_saved_run_differs(
    batch, tmp_path, monkeypatch, saved, reason
):
    from dspopulations_us_birth_certificates import cli_output

    messages = []
    monkeypatch.setattr(cli_output, "info", messages.append)
    _saved_fit(tmp_path, **saved)
    assert len(batch("--variants", "C", "--skip-existing")) == 1
    assert any(reason in message for message in messages)


def test_each_fit_gets_the_years_and_extra_options(batch, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the fit script is found from any directory
    (command,) = batch(
        "--variants", "D", "--years", "2018-2020", "--extra-args=--target-accept 0.98"
    )
    assert Path(command[2]).is_file()
    assert command[command.index("--years") + 1] == "2018-2020"
    assert command[-2:] == ["--target-accept", "0.98"]
