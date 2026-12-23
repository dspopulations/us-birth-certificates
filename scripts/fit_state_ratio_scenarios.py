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
import sys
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
    state_ratio_tables,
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

SCENARIO_NAMES = tuple(state_ratio_scenarios())
SCOPE = (
    "Separate refits of one model under changed rules. Draws are not "
    "pooled across scenarios. A scenario shows how far a result "
    "depends on a choice. It does not show which choice is right."
)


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
    add_model_arguments(p)
    ns = p.parse_args(argv)
    ns.scenarios = tuple(
        name
        for name in SCENARIO_NAMES
        if "all" in ns.scenario or name in ns.scenario or name == MAIN_SCENARIO
    )
    ns.output_dir = run_directory(ns, "scenarios")
    return ns


def save_scenarios(
    rows: list[dict[str, Any]],
    tables: dict[str, dict[str, pd.DataFrame]],
    windows: dict[str, pd.DataFrame],
    excluded: dict[str, pd.DataFrame],
    out: Path,
) -> dict[str, pd.DataFrame]:
    """Write the fitted scenarios side by side, and return each table."""

    def stacked(name: str) -> pd.DataFrame:
        return stack({key: frames[name] for key, frames in tables.items()})

    scenarios = pd.DataFrame(rows)
    parameters = compare_parameters(stacked("parameters"))
    national = compare_national_ratio(stacked("national_ratio"))
    states = compare_state_ratios(stacked("state_ratios"))
    frames = {
        "scenarios": scenarios,
        "headline": headline_table(scenarios, parameters, national),
        "parameters": parameters,
        "national_ratio": national,
        "state_ratios": states,
        "state_shifts": summarise_state_shifts(states),
        **{name: stacked(name) for name in STACKED_TABLES},
        "windows": stack(windows),
        "excluded_totals": stack(excluded),
    }
    for name, frame in frames.items():
        write_csv(frame, out / f"{name}.csv")
    return frames


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    cli_output.banner(
        "fit_state_ratio_scenarios",
        f"model={STATE_RATIO_MODEL_NAME}  scenarios={len(ns.scenarios)}  "
        f"profile={ns.profile}",
    )

    run_config = run_config_from_args(ns)
    cli_output.print_run_config(run_config)
    registry = state_ratio_scenarios(StateRatioRules(), specification_from_args(ns))
    chosen = select_scenarios(registry, ns.scenarios)
    main_scenario = registry[MAIN_SCENARIO]
    paths = input_paths(ns.data_dir)
    hashes = input_hashes(paths)

    out: Path = ns.output_dir
    with recorded_run(out):
        write_json(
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
                "inputs_from": {
                    name: portable_path(path) for name, path in paths.items()
                },
            },
            out / "config.json",
        )

        rows: list[dict[str, Any]] = []
        tables: dict[str, dict[str, pd.DataFrame]] = {}
        windows: dict[str, pd.DataFrame] = {}
        excluded: dict[str, pd.DataFrame] = {}
        frames: dict[str, pd.DataFrame] = {}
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
            # Saved after every fit, so a run that stops keeps the finished
            # fits. The main fit comes first, so each can be compared with it.
            frames = save_scenarios(rows, tables, windows, excluded, out)
            cli_output.info(
                f"{row['programmes']} programmes, {row['windows']} windows: "
                f"validation {row['validation']}, {row['seconds']} s"
            )
        check_inputs_unchanged(paths, hashes)

        cli_output.section("Side by side")
        show(frames["scenarios"].drop(columns=["origin", "change", "changed_settings"]))
        show(
            frames["headline"]
            .drop(columns=["programmes", "windows", "validation"])
            .T.reset_index()
        )
        show(frames["state_shifts"])

        failed = [row["scenario"] for row in rows if row["validation"] != "passed"]
        code = finish_checks(
            out,
            fits=len(rows),
            failed=failed,
            passed=not failed,
            script=__file__,
            input_sha256=hashes,
            started=started,
            scope=SCOPE,
        )
    if code == 0:
        cli_output.success(
            "Every fit passed numerical validation; the assumptions of each "
            "scenario remain conditional."
        )
    else:
        cli_output.warning(f"Scenarios that failed numerical validation: {failed}")
    return code


if __name__ == "__main__":
    sys.exit(main())
