# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Refit the stage 1 state ratio model under each scenario of the design.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).
Run from the repository root. The script reads tracked aggregate CSVs only.

Each scenario changes one rule or one part of the model and refits (check 12
of the design note). The script writes the scenarios side by side and compares
each with the main fit. It does not pool draws across scenarios.

Each fit is validated numerically. A failed validation stays in the outputs
and gives a non-zero exit status after every scenario has run. A scenario
shows how far a result depends on a choice. It does not show which choice is
right, and it does not show what the ratio means.

Design: ``notes/20261217-state-surveillance-model-design.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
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
    state_ratio_tables,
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
from dspopulations_us_birth_certificates.selection.state_ratio_scenarios import (
    MAIN_SCENARIO,
    STACKED_TABLES,
    compare_national_ratio,
    compare_parameters,
    compare_state_ratios,
    fit_and_validate,
    headline_table,
    scenario_row,
    select_scenarios,
    stack,
    state_ratio_scenarios,
    summarise_state_shifts,
)

SOURCE_FILES = (
    "scripts/fit_state_ratio_scenarios.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_checks.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_data.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_scenarios.py",
    "src/dspopulations_us_birth_certificates/surveillance/compare.py",
)
SCENARIO_NAMES = tuple(state_ratio_scenarios())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Refit the stage 1 state ratio model under each scenario.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--scenario",
        nargs="+",
        choices=(*SCENARIO_NAMES, "all"),
        default=["all"],
        help="One or more scenarios to fit. The main fit always runs.",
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
    ns.scenarios = tuple(
        name
        for name in SCENARIO_NAMES
        if "all" in ns.scenario or name in ns.scenario or name == MAIN_SCENARIO
    )
    ns.output_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / STATE_RATIO_MODEL_ID
        / "scenarios"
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
            "Separate refits of one model under changed rules. Draws are not "
            "pooled across scenarios. A scenario shows how far a result "
            "depends on a choice. It does not show which choice is right."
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
        "fit_state_ratio_scenarios",
        f"model={STATE_RATIO_MODEL_NAME}  scenarios={len(ns.scenarios)}  "
        f"profile={ns.profile}",
    )

    run_config = selection_run_config(ns.profile, random_seed=ns.random_seed)
    if ns.overrides:
        run_config = replace(run_config, **ns.overrides)
    cli_output.print_run_config(run_config)
    registry = state_ratio_scenarios(
        StateRatioRules(),
        StateRatioSpecification(
            likelihood=ns.likelihood,
            reference_outcome=ns.reference_outcome,
            reference_case_finding=ns.reference_case_finding,
            level_form=ns.level_form,
        ),
    )
    chosen = select_scenarios(registry, ns.scenarios)
    main_scenario = registry[MAIN_SCENARIO]
    paths = input_paths(ns.data_dir)
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    save_json(
        {
            "scenarios": {
                scenario.name: {
                    "origin": scenario.origin,
                    "change": scenario.change,
                    "rules": scenario.rules.to_dict(),
                    "specification": scenario.specification.to_dict(),
                }
                for scenario in chosen
            },
            "run_config": asdict(run_config),
            "inputs_from": {name: str(path) for name, path in paths.items()},
        },
        out / "config.json",
    )

    rows: list[dict[str, Any]] = []
    tables: dict[str, dict[str, pd.DataFrame]] = {}
    windows: dict[str, pd.DataFrame] = {}
    excluded: dict[str, pd.DataFrame] = {}
    for position, scenario in enumerate(chosen, start=1):
        cli_output.section(f"Scenario {position}/{len(chosen)}: {scenario.name}")
        cli_output.info(scenario.change)
        inputs = load_state_ratio_inputs(scenario.rules, data_dir=ns.data_dir)
        idata, validation = fit_and_validate(
            inputs, scenario.specification, run_config, sampler=sample_posterior
        )
        row = scenario_row(scenario, main_scenario, inputs, validation)
        rows.append(row)
        tables[scenario.name] = state_ratio_tables(
            idata, inputs, scenario.specification, seed=run_config.random_seed
        )
        windows[scenario.name] = inputs.windows
        excluded[scenario.name] = inputs.excluded
        cli_output.info(
            f"{row['programmes']} programmes, {row['windows']} windows: "
            f"validation {row['validation']}, {row['seconds']} s"
        )
    if {name: sha256_file(path) for name, path in paths.items()} != hashes:
        raise RuntimeError("An input file changed during the fits")

    cli_output.section("Side by side")
    scenarios = pd.DataFrame(rows)
    parameters = compare_parameters(
        stack({name: frames["parameters"] for name, frames in tables.items()})
    )
    national = compare_national_ratio(
        stack({name: frames["national_ratio"] for name, frames in tables.items()})
    )
    states = compare_state_ratios(
        stack({name: frames["state_ratios"] for name, frames in tables.items()})
    )
    shifts = summarise_state_shifts(states)
    headline = headline_table(scenarios, parameters, national)
    save_csv(scenarios, out / "scenarios.csv")
    save_csv(headline, out / "headline.csv")
    save_csv(parameters, out / "parameters.csv")
    save_csv(national, out / "national_ratio.csv")
    save_csv(states, out / "state_ratios.csv")
    save_csv(shifts, out / "state_shifts.csv")
    for name in STACKED_TABLES:
        save_csv(
            stack({key: frames[name] for key, frames in tables.items()}),
            out / f"{name}.csv",
        )
    save_csv(stack(windows), out / "windows.csv")
    save_csv(stack(excluded), out / "excluded_totals.csv")
    show(scenarios.drop(columns=["origin", "change", "changed_settings"]))
    show(headline.drop(columns=["programmes", "windows", "validation"]).T.reset_index())
    show(shifts)

    failed = [row["scenario"] for row in rows if row["validation"] != "passed"]
    status = {
        "status": "failed" if failed else "passed",
        "scope": "numerical validation of each fit",
        "fits": len(rows),
        "fits_failed_validation": failed,
    }
    save_json(status, out / "status.json")
    save_json(_manifest(out, hashes, status, started), out / "manifest.json")
    cli_output.success(f"Artefacts -> {out}")
    if not failed:
        cli_output.success(
            "Every fit passed numerical validation; the assumptions of each "
            "scenario remain conditional."
        )
        return 0
    cli_output.warning(f"Scenarios that failed numerical validation: {failed}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
