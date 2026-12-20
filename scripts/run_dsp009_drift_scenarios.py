# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit DSP009 under each recording-drift scenario and compare them.

AI-assisted by Claude Code (Opus 5.5).

Runs ``scripts/fit_core_reduction_model.py`` once per scenario in
``selection.drift_scenarios``, each in its own process and directory, with the
same years, profile, seed and cohort. Only the drift step scale and the flat
prevalence forecast change. Then it tabulates expected live births and
recording from each fit's joint draws, beside the pooled registry trend.

The scenarios are allocation checks, not a prior over assumptions. Report them
side by side; do not pool their draws or call their range a credible interval.
Use ``--dry-run`` to write the plan without fitting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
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
from dspopulations_us_birth_certificates.selection.drift_scenarios import (
    COMPARISON_LEVEL,
    DEFAULT_YEARS,
    LAST_ANCHORED_YEAR,
    MODEL_ID,
    REGISTRY_SOURCE,
    REGISTRY_TREND_PCT,
    REGISTRY_TREND_YEARS,
    SCENARIO_NAMES,
    fit_arguments,
    get_scenario,
    logit_change,
    prior_drift_sd,
    summarise_run,
)

FIT_SCRIPT = Path(__file__).with_name("fit_core_reduction_model.py")


def _years(raw: str) -> tuple[int, int]:
    try:
        start, end = (int(part) for part in raw.split("-"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use YYYY-YYYY") from exc
    return start, end


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios", nargs="+", choices=SCENARIO_NAMES, default=list(SCENARIO_NAMES)
    )
    parser.add_argument(
        "--years",
        type=_years,
        default=DEFAULT_YEARS,
        help="Fitted years as YYYY-YYYY (default: %(default)s).",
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
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Do not repeat scenarios")
    start, end = args.years
    if not start <= LAST_ANCHORED_YEAR < REGISTRY_TREND_YEARS[1] <= end:
        parser.error(
            f"Fit a range that covers {LAST_ANCHORED_YEAR}-{REGISTRY_TREND_YEARS[1]}"
        )
    args.output_dir = args.output_dir or (
        resolve_output_root(args.output_root)
        / CORE_REDUCTION_MODEL_ID
        / "drift_scenarios"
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
                fit_arguments=fit_arguments(
                    scenario,
                    years=args.years,
                    profile=args.profile,
                    random_seed=args.random_seed,
                    overrides=_overrides(args),
                ),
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    init_script()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    plan = build_plan(args)
    write_text_atomically(out / "plan.json", json.dumps(plan, indent=2) + "\n")
    for scenario in plan["scenarios"]:
        print(f"{scenario['name']}: {' '.join(scenario['fit_arguments'])}", flush=True)
    if args.dry_run:
        print(f"Plan: {out / 'plan.json'}", flush=True)
        return 0

    statuses: dict[str, dict[str, object]] = {}
    tables = []
    for name in args.scenarios:
        scenario = get_scenario(name)
        run_dir = out / name
        command = [
            sys.executable,
            str(FIT_SCRIPT),
            *fit_arguments(
                scenario,
                years=args.years,
                profile=args.profile,
                random_seed=args.random_seed,
                overrides=_overrides(args),
            ),
            "--output-dir",
            str(run_dir),
        ]
        print(f"Fitting {name}", flush=True)
        result = subprocess.run(command, check=False)
        # The fit script exits 2 when a fit finishes but fails validation; its
        # draws are still summarised and marked with the validation status.
        status: dict[str, object] = {"exit_code": result.returncode}
        if (run_dir / "idata.nc").exists():
            try:
                table = summarise_run(run_dir, scenario)
            except (KeyError, OSError, ValueError) as exc:
                # Keep fitting the other scenarios; the fit itself is saved.
                status["validation_status"] = "summary_failed"
                status["summary_error"] = str(exc)
            else:
                status["validation_status"] = table.validation_status.iloc[0]
                tables.append(table)
        else:
            status["validation_status"] = "not_fitted"
        statuses[name] = status
        write_text_atomically(
            out / "status.json",
            json.dumps({"status": "running", "scenarios": statuses}, indent=2),
        )
        print(f"Finished {name}: {status}", flush=True)

    if tables:
        comparison = pd.concat(tables, ignore_index=True)
        write_atomically(
            out / "drift_scenarios.csv",
            lambda path: comparison.to_csv(path, index=False),
        )
        with pd.option_context("display.width", 200):
            print(comparison.round(3).to_string(index=False), flush=True)
    passed = all(
        s["exit_code"] == 0 and s["validation_status"] == "passed"
        for s in statuses.values()
    )
    write_text_atomically(
        out / "status.json",
        json.dumps(
            {"status": "passed" if passed else "failed", "scenarios": statuses},
            indent=2,
        ),
    )
    print(f"Output: {out}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
