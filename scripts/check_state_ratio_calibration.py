# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run simulation-based calibration for the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).
Run from the repository root. The script reads tracked aggregate CSVs only.

This is check 3 of the design note, for stage 1. Each simulation draws every
parameter from the model's priors, simulates certificate and surveillance
counts on the real design, hides certificate counts from 1 to 9 and fits the
model. The script records where each true value ranks among the posterior
draws and whether the 50% and 89% intervals hold it.

If the priors, the simulator, the model and the sampler agree, the ranks are
even and each interval holds the true value at its stated rate. The summaries
cover every fit, and separately the fits that passed numerical validation.

Each fit is validated numerically. A failed validation stays in the outputs
and gives a non-zero exit status after every simulation has run. The priors
are wide, so some simulated counts are unlike the real ones.

The check tests the code and the sampler on counts that the model generated.
It does not show that the model describes the real counts.

Design: ``notes/20261217-state-surveillance-model-design.md``.
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys
from collections.abc import Generator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dse_research_utils.environment.setup as setup
import pandas as pd

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.provenance import portable_path
from dspopulations_us_birth_certificates.selection.state_ratio import (
    STATE_RATIO_MODEL_NAME,
)
from dspopulations_us_birth_certificates.selection.state_ratio_calibration import (
    COVERAGE_PROBS,
    DEFAULT_RANK_DRAWS,
    LOW_P_VALUE,
    CalibrationTask,
    calibration_summaries,
    reference_certificate_year,
    run_simulation,
)
from dspopulations_us_birth_certificates.selection.state_ratio_checks import (
    sample_posterior,
)
from dspopulations_us_birth_certificates.selection.state_ratio_cli import (
    add_model_arguments,
    check_inputs_unchanged,
    finish_checks,
    input_hashes,
    recorded_run,
    run_config_from_args,
    run_directory,
    show,
    specification_from_args,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
)

SCOPE = (
    "Fits of counts simulated from the model's own priors on the real "
    "design. The check tests the code and the sampler. It does not "
    "show that the model describes the real counts."
)
# Simulations between saves of the partial results.
SAVE_EVERY = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run simulation-based calibration for the state ratio model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--simulations", type=int, default=200)
    p.add_argument(
        "--first-simulation",
        type=int,
        default=0,
        help="Number of the first simulation. A simulation's counts depend on "
        "the seed and its number only.",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Simulations to fit at the same time. Each fit also runs its "
        "chains in parallel.",
    )
    p.add_argument(
        "--rank-draws",
        type=int,
        default=DEFAULT_RANK_DRAWS,
        help="Posterior draws kept for the ranks, spread evenly over the chains.",
    )
    add_model_arguments(p)
    ns = p.parse_args(argv)
    if min(ns.simulations, ns.jobs, ns.rank_draws) < 1 or ns.first_simulation < 0:
        p.error("simulations, jobs and rank-draws must be positive")
    ns.output_dir = run_directory(ns, "calibration")
    return ns


def run_tasks(
    tasks: Sequence[CalibrationTask], jobs: int
) -> Generator[tuple[dict[str, Any], pd.DataFrame]]:
    """Run the simulations and yield each result as it finishes."""
    if jobs == 1:
        for task in tasks:
            yield run_simulation(task)
        return
    # A new interpreter for each worker, so that no compiled model or thread
    # pool is shared between processes.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
        futures = [pool.submit(run_simulation, t) for t in tasks]
        try:
            for future in as_completed(futures):
                yield future.result()
        except BaseException:
            # A failed simulation stops the run. Fits that have not started
            # are cancelled, so the error is not held back until they finish.
            # Fits already running end before the process exits.
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _tables(
    rows: list[dict[str, Any]], ranks: list[pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    simulations = pd.DataFrame(rows).sort_values("simulation", ignore_index=True)
    table = pd.concat(ranks, ignore_index=True).sort_values(
        "simulation", kind="stable", ignore_index=True
    )
    return simulations, table


def save_partial(
    rows: list[dict[str, Any]], ranks: list[pd.DataFrame], out: Path
) -> None:
    """Save the simulations that have finished, before the summaries."""
    if rows:
        simulations, table = _tables(rows, ranks)
        write_csv(simulations, out / "simulations.csv")
        write_csv(table, out / "ranks.csv")


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    cli_output.banner(
        "check_state_ratio_calibration",
        f"model={STATE_RATIO_MODEL_NAME}  simulations={ns.simulations}  "
        f"jobs={ns.jobs}  profile={ns.profile}",
    )

    run_config = run_config_from_args(ns)
    cli_output.print_run_config(run_config)
    specification = specification_from_args(ns)
    rules = StateRatioRules()
    paths = input_paths(ns.data_dir)
    hashes = input_hashes(paths)
    inputs = load_state_ratio_inputs(rules, data_dir=ns.data_dir)
    numbers = range(ns.first_simulation, ns.first_simulation + ns.simulations)
    # A task checks its settings when it is made, before any fit runs.
    tasks = [
        CalibrationTask(
            inputs=inputs,
            specification=specification,
            run_config=run_config,
            seed=ns.random_seed,
            simulation=number,
            sampler=sample_posterior,
            rank_draws=ns.rank_draws,
        )
        for number in numbers
    ]

    out: Path = ns.output_dir
    with recorded_run(out):
        write_json(
            {
                **specification.to_dict(),
                "rules": rules.to_dict(),
                "design": inputs.describe(),
                "simulations": ns.simulations,
                "first_simulation": ns.first_simulation,
                "rank_draws": ns.rank_draws,
                "coverage_probabilities": list(COVERAGE_PROBS),
                "low_p_value": LOW_P_VALUE,
                "state_quantities_year": reference_certificate_year(inputs),
                "jobs": ns.jobs,
                "run_config": asdict(run_config),
                "inputs_from": {
                    name: portable_path(path) for name, path in paths.items()
                },
            },
            out / "config.json",
        )

        cli_output.section(f"{len(tasks)} simulations")
        rows: list[dict[str, Any]] = []
        ranks: list[pd.DataFrame] = []
        results = run_tasks(tasks, ns.jobs)
        try:
            for row, table in results:
                rows.append(row)
                ranks.append(table)
                cli_output.info(
                    f"{len(rows)}/{len(tasks)}: simulation {row['simulation']}, "
                    f"validation {row['validation']}, {row['seconds']} s"
                )
                if len(rows) % SAVE_EVERY == 0 and len(rows) < len(tasks):
                    save_partial(rows, ranks, out)
        except BaseException:
            # Keep the simulations that finished, then stop the fits still queued.
            save_partial(rows, ranks, out)
            results.close()
            raise
        check_inputs_unchanged(paths, hashes)

        simulations, table = _tables(rows, ranks)
        write_csv(simulations, out / "simulations.csv")
        write_csv(table, out / "ranks.csv")
        summaries = calibration_summaries(table, simulations)
        for name, frame in summaries.items():
            write_csv(frame, out / f"{name}.csv")
        cli_output.section("Calibration by variable")
        show(summaries["variables"])

        failed = [
            int(number)
            for number in simulations.loc[
                simulations["validation"] != "passed", "simulation"
            ]
        ]
        code = finish_checks(
            out,
            fits=len(simulations),
            failed=failed,
            passed=not failed,
            script=__file__,
            input_sha256=hashes,
            started=started,
            scope=SCOPE,
        )
    if code == 0:
        cli_output.success(
            "Every fit passed numerical validation; the check tests the code "
            "and the sampler only."
        )
    else:
        cli_output.warning(
            f"{len(failed)} of {len(simulations)} fits failed numerical validation"
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
