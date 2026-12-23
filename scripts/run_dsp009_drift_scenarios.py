# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit DSP009 under each recording-drift scenario and compare them.

AI-assisted by Claude Code (Opus 5.5).

Runs ``scripts/fit_core_reduction_model.py`` once per scenario in
``selection.drift_scenarios``, each in its own process and directory, with the
same years, profile, seed and cohort. Only the drift step scale and the flat
prevalence forecast change. Then it tabulates expected live births and
recording from each fit's joint draws, beside the pooled registry trend. It
rewrites ``drift_scenarios.csv`` and ``status.json`` after every fit.

The scenarios are allocation checks, not a prior over assumptions. Report them
side by side; do not pool their draws or call their range a credible interval.
Use ``--dry-run`` to write the plan without fitting.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.selection.batch_runs import (
    BatchFit,
    FitResult,
    add_batch_options,
    batch_directory,
    fit_overrides,
    run_fits,
)
from dspopulations_us_birth_certificates.selection.drift_scenarios import (
    COMPARISON_LEVEL,
    DEFAULT_YEARS,
    LAST_ANCHORED_YEAR,
    MODEL_ID,
    REGISTRY_SOURCE,
    REGISTRY_TREND_PCT,
    REGISTRY_TREND_YEARS,
    SCENARIO_NAMES,
    STUDY_YEARS,
    DriftScenario,
    fit_arguments,
    get_scenario,
    logit_change,
    prior_drift_sd,
    summarise_run,
)

FIT_SCRIPT = Path(__file__).with_name("fit_core_reduction_model.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIO_NAMES, default=list(SCENARIO_NAMES)
    )
    parser.add_argument(
        "--years",
        type=year_range,
        default=DEFAULT_YEARS,
        help="Fitted years as YYYY-YYYY (default: %(default)s).",
    )
    add_batch_options(parser)
    args = parser.parse_args(argv)
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Do not repeat scenarios")
    start, end = args.years
    if start > STUDY_YEARS[0] or end < STUDY_YEARS[1]:
        parser.error(
            "Fit a range that covers the years of the comparison table, "
            f"{STUDY_YEARS[0]}-{STUDY_YEARS[1]}"
        )
    args.output_dir = batch_directory(args, "drift_scenarios")
    return args


def _arguments(scenario: DriftScenario, args: argparse.Namespace) -> list[str]:
    return fit_arguments(
        scenario,
        years=args.years,
        profile=args.profile,
        random_seed=args.random_seed,
        overrides=fit_overrides(args),
    )


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    steps = args.years[1] - LAST_ANCHORED_YEAR
    registry_change = logit_change(REGISTRY_TREND_PCT[0], steps)
    scenarios = []
    for name in args.scenarios:
        scenario = get_scenario(name)
        sd = prior_drift_sd(scenario.drift_sigma, steps)
        scenarios.append(
            dict(
                name=name,
                drift_sigma=scenario.drift_sigma,
                forecast_flat=scenario.forecast_flat,
                description=scenario.description,
                prior_drift_sd_final_year=sd,
                registry_change_in_prior_sd=abs(registry_change) / sd if sd else None,
                fit_arguments=_arguments(scenario, args),
            )
        )
    return dict(
        ai_assisted="Claude Code (Opus 5.5)",
        model_id=MODEL_ID,
        years=list(args.years),
        profile=args.profile,
        random_seed=args.random_seed,
        last_anchored_year=LAST_ANCHORED_YEAR,
        drift_steps_to_final_year=steps,
        registry_trend_pct_per_year=list(REGISTRY_TREND_PCT),
        registry_trend_years=list(REGISTRY_TREND_YEARS),
        registry_source=REGISTRY_SOURCE,
        registry_change_logit_final_year=registry_change,
        comparison_level=COMPARISON_LEVEL,
        interpretation=(
            "Allocation checks. Report side by side; do not pool draws or treat "
            "their range as a credible interval."
        ),
        scenarios=scenarios,
    )


def _comparison(results: list[FitResult]) -> pd.DataFrame | None:
    tables = [result.table for result in results if result.table is not None]
    return pd.concat(tables, ignore_index=True) if tables else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    init_script()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    plan = build_plan(args)
    write_json(plan, out / "plan.json")
    for scenario in plan["scenarios"]:
        print(f"{scenario['name']}: {' '.join(scenario['fit_arguments'])}", flush=True)
    if args.dry_run:
        print(f"Plan: {out / 'plan.json'}", flush=True)
        return 0

    def write_tables(results: list[FitResult]) -> None:
        comparison = _comparison(results)
        if comparison is not None:
            write_csv(comparison, out / "drift_scenarios.csv")

    results = run_fits(
        [
            BatchFit(
                name=scenario.name,
                run_dir=out / scenario.name,
                arguments=_arguments(scenario, args),
                summarise=partial(summarise_run, scenario=scenario),
            )
            for scenario in map(get_scenario, args.scenarios)
        ],
        out,
        script=FIT_SCRIPT,
        status_key="scenarios",
        write_tables=write_tables,
    )
    comparison = _comparison(results)
    if comparison is not None:
        with pd.option_context("display.width", 200):
            print(comparison.round(3).to_string(index=False), flush=True)
    print(f"Output: {out}", flush=True)
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
