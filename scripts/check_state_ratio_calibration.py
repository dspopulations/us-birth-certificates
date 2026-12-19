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
import json
import multiprocessing
import platform
import sys
from collections.abc import Generator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dse_research_utils.environment.setup as setup
import pandas as pd
from dse_research_utils.metadata.provenance import (
    git_snapshot,
    package_versions,
    sha256_file,
)

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.selection.config import (
    preset_names,
    selection_run_config,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    DEFAULT_LEVEL_FORM,
    DEFAULT_REFERENCE_CASE_FINDING,
    DEFAULT_REFERENCE_OUTCOME,
    STATE_RATIO_MODEL_ID,
    STATE_RATIO_MODEL_NAME,
    StateRatioSpecification,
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
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OUTCOME_GROUPS,
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
)

SOURCE_FILES = (
    "scripts/check_state_ratio_calibration.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_calibration.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_checks.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_data.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_scenarios.py",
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
    p.add_argument("--profile", choices=preset_names(), default="reporting")
    p.add_argument("--draws", type=int)
    p.add_argument("--tune", type=int)
    p.add_argument("--chains", type=int)
    p.add_argument("--target-accept", type=float)
    p.add_argument("--nuts-sampler", choices=("pymc", "nutpie", "numpyro", "blackjax"))
    p.add_argument("--random-seed", type=int, default=47)
    p.add_argument(
        "--likelihood",
        choices=("negative_binomial", "poisson"),
        default="negative_binomial",
    )
    p.add_argument(
        "--reference-outcome",
        choices=OUTCOME_GROUPS,
        default=DEFAULT_REFERENCE_OUTCOME,
    )
    p.add_argument(
        "--reference-case-finding",
        choices=CASE_FINDING,
        default=DEFAULT_REFERENCE_CASE_FINDING,
    )
    p.add_argument(
        "--level-form",
        choices=("centred", "non_centred"),
        default=DEFAULT_LEVEL_FORM,
        help="Variables the sampler moves for the state levels. The model and "
        "its priors are the same in both forms.",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory that holds the data/ inputs.",
    )
    p.add_argument("--output-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    ns = p.parse_args(argv)
    if min(ns.simulations, ns.jobs, ns.rank_draws) < 1 or ns.first_simulation < 0:
        p.error("simulations, jobs and rank-draws must be positive")
    ns.output_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / STATE_RATIO_MODEL_ID
        / "calibration"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    ns.overrides = {
        key: value
        for key, value in {
            "draws": ns.draws,
            "tune": ns.tune,
            "chains": ns.chains,
            "target_accept": ns.target_accept,
            "nuts_sampler": ns.nuts_sampler,
        }.items()
        if value is not None
    }
    return ns


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: frame.to_csv(temporary, index=False))


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(path, json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def show(frame: pd.DataFrame, *, digits: int = 3) -> None:
    """Print a table in full width."""
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(frame.round(digits).to_string(index=False), flush=True)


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
        save_csv(simulations, out / "simulations.csv")
        save_csv(table, out / "ranks.csv")


def _manifest(
    out: Path, hashes: dict[str, str], status: dict, started: datetime
) -> dict:
    snapshot = git_snapshot(Path.cwd())
    return {
        "schema_version": 1,
        "ai_assisted": "Claude Code (Fable 5.2)",
        "model_id": STATE_RATIO_MODEL_ID,
        "model_name": STATE_RATIO_MODEL_NAME,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "git_commit": snapshot.commit,
        "git_dirty": snapshot.dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(
            (
                "pymc",
                "pytensor",
                "nutpie",
                "arviz",
                "numpy",
                "scipy",
                "pandas",
                "dse-research-utils",
            )
        ),
        "input_sha256": hashes,
        "source_sha256": {
            name: sha256_file(name) for name in SOURCE_FILES if Path(name).is_file()
        },
        "lockfile_sha256": sha256_file("uv.lock")
        if Path("uv.lock").is_file()
        else None,
        # Forward slashes, so a manifest names files the same way on Windows.
        "artefact_sha256": {
            path.relative_to(out).as_posix(): sha256_file(path)
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
        "scope": (
            "Fits of counts simulated from the model's own priors on the real "
            "design. The check tests the code and the sampler. It does not "
            "show that the model describes the real counts."
        ),
        "status": status["status"],
    }


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    out: Path = ns.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cli_output.banner(
        "check_state_ratio_calibration",
        f"model={STATE_RATIO_MODEL_NAME}  simulations={ns.simulations}  "
        f"jobs={ns.jobs}  profile={ns.profile}",
    )

    run_config = selection_run_config(ns.profile, random_seed=ns.random_seed)
    if ns.overrides:
        run_config = replace(run_config, **ns.overrides)
    cli_output.print_run_config(run_config)
    specification = StateRatioSpecification(
        likelihood=ns.likelihood,
        reference_outcome=ns.reference_outcome,
        reference_case_finding=ns.reference_case_finding,
        level_form=ns.level_form,
    )
    rules = StateRatioRules()
    paths = input_paths(ns.data_dir)
    hashes = {name: sha256_file(path) for name, path in paths.items()}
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
    save_json(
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
            "inputs_from": {name: str(path) for name, path in paths.items()},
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
    if {name: sha256_file(path) for name, path in paths.items()} != hashes:
        raise RuntimeError("An input file changed during the simulations")

    simulations, table = _tables(rows, ranks)
    save_csv(simulations, out / "simulations.csv")
    save_csv(table, out / "ranks.csv")
    summaries = calibration_summaries(table, simulations)
    for name, frame in summaries.items():
        save_csv(frame, out / f"{name}.csv")
    cli_output.section("Calibration by variable")
    show(summaries["variables"])

    failed = [
        int(number)
        for number in simulations.loc[
            simulations["validation"] != "passed", "simulation"
        ]
    ]
    status = {
        "status": "failed" if failed else "passed",
        "scope": "numerical validation of each fit",
        "fits": len(simulations),
        "fits_failed_validation": failed,
    }
    save_json(status, out / "status.json")
    save_json(_manifest(out, hashes, status, started), out / "manifest.json")
    cli_output.success(f"Artefacts -> {out}")
    if not failed:
        cli_output.success(
            "Every fit passed numerical validation; the check tests the code "
            "and the sampler only."
        )
        return 0
    cli_output.warning(
        f"{len(failed)} of {len(simulations)} fits failed numerical validation"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
