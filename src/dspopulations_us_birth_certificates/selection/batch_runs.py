# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit a list of DSP models in turn, each in its own process and directory."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from dspopulations_us_birth_certificates.file_io import write_json
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.selection.core_reduction import (
    CORE_REDUCTION_MODEL_ID,
)


def add_batch_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that every batch runner passes on or uses itself."""
    parser.add_argument("--profile", default="reporting", choices=("dev", "reporting"))
    parser.add_argument("--random-seed", type=int, default=47)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--tune", type=int)
    parser.add_argument("--chains", type=int)
    parser.add_argument("--target-accept", type=float)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        help="Births database for every fit (default: the fit script's default).",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--dry-run", action="store_true", help="Write the plan without fitting."
    )


def batch_directory(args: argparse.Namespace, kind: str) -> Path:
    """The chosen output directory, or a new one for this ``kind`` of batch."""
    return args.output_dir or (
        resolve_output_root(args.output_root)
        / CORE_REDUCTION_MODEL_ID
        / kind
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )


def fit_overrides(args: argparse.Namespace) -> dict[str, object]:
    """The batch options that change every fit, by fit-script flag."""
    return {
        "--draws": args.draws,
        "--tune": args.tune,
        "--chains": args.chains,
        "--target-accept": args.target_accept,
        "--render": args.render,
        "--duckdb-path": args.duckdb_path,
    }


def set_options(values: Mapping[str, object]) -> dict[str, str | None]:
    """Keep the options that were given. A switch that is on maps to None.

    Zero is a value. Only None and False mean that an option was not given.
    """
    return {
        flag: None if value is True else str(value)
        for flag, value in values.items()
        if value is not None and value is not False
    }


def argument_list(options: Mapping[str, str | None]) -> list[str]:
    """Command-line arguments for ``options``. None marks a switch."""
    return [
        argument
        for flag, value in options.items()
        for argument in ((flag,) if value is None else (flag, value))
    ]


@dataclass(frozen=True)
class BatchFit:
    """One fit to run, and the function that tabulates its draws."""

    name: str
    run_dir: Path
    arguments: list[str]
    summarise: Callable[[Path], pd.DataFrame]


@dataclass(frozen=True)
class FitResult:
    """How one fit ended. ``table`` is None when there is nothing to report."""

    exit_code: int
    seconds: float
    status: dict[str, object]
    table: pd.DataFrame | None

    @property
    def passed(self) -> bool:
        return self.exit_code == 0 and self.status["validation_status"] == "passed"


def _run_fit(fit: BatchFit, script: Path) -> FitResult:
    command = [sys.executable, str(script), *fit.arguments]
    started = time.monotonic()
    result = subprocess.run([*command, "--output-dir", str(fit.run_dir)], check=False)
    seconds = time.monotonic() - started
    status: dict[str, object] = {"exit_code": result.returncode}
    table = None
    # The fit script exits 2 when a fit finishes but fails validation. Its draws
    # are still tabulated, and the table carries the validation status.
    if not (fit.run_dir / "idata.nc").exists():
        status["validation_status"] = "not_fitted"
    else:
        try:
            table = fit.summarise(fit.run_dir)
        except (KeyError, OSError, ValueError) as exc:
            # The fit is saved, so go on with the others.
            status["validation_status"] = "summary_failed"
            status["summary_error"] = str(exc)
        else:
            status["validation_status"] = table["validation_status"].iloc[0]
    return FitResult(result.returncode, seconds, status, table)


def run_fits(
    fits: Iterable[BatchFit],
    out: Path,
    *,
    script: Path,
    status_key: str,
    write_tables: Callable[[list[FitResult]], None],
) -> list[FitResult]:
    """Run each fit with ``script`` and return how each one ended.

    ``status.json`` and the tables are written after every fit, so a batch that
    stops early keeps what it finished. ``status_key`` names the fits in
    ``status.json``.
    """
    results: list[FitResult] = []
    statuses: dict[str, dict[str, object]] = {}

    def write_status(status: str) -> None:
        write_json({"status": status, status_key: statuses}, out / "status.json")

    for fit in fits:
        print(f"Fitting {fit.name}", flush=True)
        result = _run_fit(fit, script)
        results.append(result)
        statuses[fit.name] = result.status
        write_tables(results)
        write_status("running")
        print(f"Finished {fit.name}: {result.status}", flush=True)
    write_status("passed" if all(r.passed for r in results) else "failed")
    return results
