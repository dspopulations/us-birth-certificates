# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit the DSP sensitivity grids and tabulate each fit beside its base.

AI-assisted by Claude Code (Opus 5.5).

Runs ``scripts/fit_core_reduction_model.py`` once per fit in
``selection.sensitivity_grids``, each in its own process and directory, with
the same seed. Each grid refits its base and then changes one assumption per
fit. The anchor grid varies the surveillance anchor of DSP008 and DSP009, the
panel grid varies the DSP010 controls and the reduction grid varies the DSP004
priors.

Writes ``plan.json``, ``status.json``, ``sensitivity_fits.csv`` (one row per
fit, with its validation) and ``sensitivity_grid.csv`` (one row per fit and
quantity, with the change from the base). Audit anchored fits with
``scripts/audit_anchored_chain_health.py --strict``. Compare the reduction
grid's tables with ``scripts/compare_core_reduction_sensitivities.py``.

Report each fit beside its base. Do not pool draws across fits or call a
grid's outer range a credible interval. Use ``--dry-run`` to write the plan
without fitting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.selection.core_reduction import (
    CORE_REDUCTION_MODEL_ID,
)
from dspopulations_us_birth_certificates.selection.sensitivity_grids import (
    GRID_NAMES,
    SensitivityFit,
    compare_to_base,
    fit_arguments,
    fit_record,
    get_grid,
    grid_fits,
    summarise_fit,
)

FIT_SCRIPT = Path(__file__).with_name("fit_core_reduction_model.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grids", nargs="+", choices=GRID_NAMES, default=list(GRID_NAMES)
    )
    parser.add_argument(
        "--bases", nargs="+", help="Fit only these bases, e.g. DSP008 (default: all)."
    )
    parser.add_argument(
        "--fits",
        nargs="+",
        help="Fit only these variations, e.g. base obs_sigma_0.10 (default: all).",
    )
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
    args = parser.parse_args(argv)
    for option in ("grids", "bases", "fits"):
        values = getattr(args, option)
        if values is not None and len(set(values)) != len(values):
            parser.error(f"Do not repeat --{option}")
    grids = [get_grid(name) for name in args.grids]
    base_names = {base.name for grid in grids for base in grid.bases}
    variation_names = {"base"} | {
        variation.name for grid in grids for variation in grid.variations
    }
    unknown = sorted(set(args.bases or ()) - base_names) + sorted(
        set(args.fits or ()) - variation_names
    )
    if unknown:
        parser.error(f"Not in the chosen grids: {', '.join(unknown)}")
    args.selected_fits = [
        fit
        for grid in grids
        for fit in grid_fits(
            grid,
            bases=set(args.bases) if args.bases else None,
            variations=set(args.fits) if args.fits else None,
        )
    ]
    if not args.selected_fits:
        parser.error("The options select no fits")
    args.output_dir = args.output_dir or (
        resolve_output_root(args.output_root)
        / CORE_REDUCTION_MODEL_ID
        / "sensitivity_grids"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    return args


def _overrides(args: argparse.Namespace) -> dict[str, object]:
    return {
        "--draws": args.draws,
        "--tune": args.tune,
        "--chains": args.chains,
        "--target-accept": args.target_accept,
        "--render": args.render,
        "--duckdb-path": args.duckdb_path,
    }


def _arguments(fit: SensitivityFit, args: argparse.Namespace) -> list[str]:
    return fit_arguments(
        fit,
        profile=args.profile,
        random_seed=args.random_seed,
        overrides=_overrides(args),
    )


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return dict(
        ai_assisted="Claude Code (Opus 5.5)",
        grids=list(args.grids),
        profile=args.profile,
        random_seed=args.random_seed,
        interpretation=(
            "One-at-a-time sensitivities. Report each fit beside its base; do not "
            "pool draws or treat a grid's range as a credible interval."
        ),
        fits=[
            dict(
                fit_id=fit.fit_id,
                grid=fit.grid,
                base=fit.base.name,
                fit=fit.variation.name,
                model_id=fit.base.model_id,
                axis=fit.variation.axis,
                description=(
                    fit.base.description
                    if fit.variation.name == "base"
                    else fit.variation.description
                ),
                fit_arguments=_arguments(fit, args),
            )
            for fit in args.selected_fits
        ],
    )


def _write_tables(
    out: Path, records: list[dict[str, Any]], tables: list[pd.DataFrame]
) -> pd.DataFrame | None:
    fits = pd.DataFrame(records)
    write_atomically(
        out / "sensitivity_fits.csv", lambda path: fits.to_csv(path, index=False)
    )
    if not tables:
        return None
    grid = compare_to_base(pd.concat(tables, ignore_index=True))
    write_atomically(
        out / "sensitivity_grid.csv", lambda path: grid.to_csv(path, index=False)
    )
    return grid


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    init_script()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    plan = build_plan(args)
    write_text_atomically(out / "plan.json", json.dumps(plan, indent=2) + "\n")
    for fit in plan["fits"]:
        print(f"{fit['fit_id']}: {' '.join(fit['fit_arguments'])}", flush=True)
    if args.dry_run:
        print(f"Plan: {out / 'plan.json'}", flush=True)
        return 0

    statuses: dict[str, dict[str, object]] = {}
    records: list[dict[str, Any]] = []
    tables: list[pd.DataFrame] = []
    for fit in args.selected_fits:
        run_dir = out / fit.base.name / fit.variation.name
        command = [
            sys.executable,
            str(FIT_SCRIPT),
            *_arguments(fit, args),
            "--output-dir",
            str(run_dir),
        ]
        print(f"Fitting {fit.fit_id}", flush=True)
        started = time.monotonic()
        result = subprocess.run(command, check=False)
        seconds = time.monotonic() - started
        # The fit script exits 2 when a fit finishes but fails validation; its
        # draws are still summarised and marked with the validation status.
        status: dict[str, object] = {"exit_code": result.returncode}
        if (run_dir / "idata.nc").exists():
            try:
                table = summarise_fit(run_dir, fit)
            except (KeyError, OSError, ValueError) as exc:
                # Keep fitting the rest of the grid; the fit itself is saved.
                status["validation_status"] = "summary_failed"
                status["summary_error"] = str(exc)
            else:
                status["validation_status"] = table.validation_status.iloc[0]
                tables.append(table)
        else:
            status["validation_status"] = "not_fitted"
        statuses[fit.fit_id] = status
        records.append(
            fit_record(run_dir, fit, exit_code=result.returncode, seconds=seconds)
        )
        # Write the tables after every fit, so that a stopped run keeps them.
        _write_tables(out, records, tables)
        write_text_atomically(
            out / "status.json",
            json.dumps({"status": "running", "fits": statuses}, indent=2),
        )
        print(f"Finished {fit.fit_id}: {status}", flush=True)

    grid = _write_tables(out, records, tables)
    if grid is not None:
        columns = ["base", "fit", "quantity", "mean", "lo", "hi", "pct_from_base"]
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(grid[columns].round(4).to_string(index=False), flush=True)
    passed = all(
        s["exit_code"] == 0 and s["validation_status"] == "passed"
        for s in statuses.values()
    )
    write_text_atomically(
        out / "status.json",
        json.dumps(
            {"status": "passed" if passed else "failed", "fits": statuses}, indent=2
        ),
    )
    print(f"Output: {out}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
