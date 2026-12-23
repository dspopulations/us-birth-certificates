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
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.selection.batch_runs import (
    BatchFit,
    FitResult,
    add_batch_options,
    batch_directory,
    fit_overrides,
    run_fits,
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
    add_batch_options(parser)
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
    args.output_dir = batch_directory(args, "sensitivity_grids")
    return args


def _arguments(fit: SensitivityFit, args: argparse.Namespace) -> list[str]:
    return fit_arguments(
        fit,
        profile=args.profile,
        random_seed=args.random_seed,
        overrides=fit_overrides(args),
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


def _comparison(results: list[FitResult]) -> pd.DataFrame | None:
    tables = [result.table for result in results if result.table is not None]
    return compare_to_base(pd.concat(tables, ignore_index=True)) if tables else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    init_script()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    plan = build_plan(args)
    write_json(plan, out / "plan.json")
    for fit in plan["fits"]:
        print(f"{fit['fit_id']}: {' '.join(fit['fit_arguments'])}", flush=True)
    if args.dry_run:
        print(f"Plan: {out / 'plan.json'}", flush=True)
        return 0

    def run_dir(fit: SensitivityFit) -> Path:
        return out / fit.base.name / fit.variation.name

    def write_tables(results: list[FitResult]) -> None:
        # Until the batch ends there are fewer results than selected fits.
        records = [
            fit_record(
                run_dir(fit), fit, exit_code=result.exit_code, seconds=result.seconds
            )
            for fit, result in zip(args.selected_fits, results, strict=False)
        ]
        write_csv(pd.DataFrame(records), out / "sensitivity_fits.csv")
        grid = _comparison(results)
        if grid is not None:
            write_csv(grid, out / "sensitivity_grid.csv")

    results = run_fits(
        [
            BatchFit(
                name=fit.fit_id,
                run_dir=run_dir(fit),
                arguments=_arguments(fit, args),
                summarise=partial(summarise_fit, fit=fit),
            )
            for fit in args.selected_fits
        ],
        out,
        script=FIT_SCRIPT,
        status_key="fits",
        write_tables=write_tables,
    )
    grid = _comparison(results)
    if grid is not None:
        columns = ["base", "fit", "quantity", "mean", "lo", "hi", "pct_from_base"]
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(grid[columns].round(4).to_string(index=False), flush=True)
    print(f"Output: {out}", flush=True)
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
