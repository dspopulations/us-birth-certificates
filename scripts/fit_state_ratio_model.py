# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fit the stage 1 state ratio model of certificate and surveillance counts.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).
Run from the repository root. The script reads tracked aggregate CSVs only:
the CDC WONDER extracts and the surveillance tables written by
``build_surveillance_database.py``. It reads and writes no record-level data.

The model estimates, by state and year, the ratio of certificate prevalence
(confirmed or pending checkbox among live births) to surveillance prevalence.
The ratio is not recording sensitivity. It also reflects which pregnancy
outcomes a programme counts, how it finds cases, later diagnoses and wrong
entries. A passed ``validation.json`` is numerical validation only.

Design: ``notes/20261217-state-surveillance-model-design.md``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup
import dse_research_utils.metadata.packages as package_metadata
import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates import PACKAGE_LIST, cli_output
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.provenance import portable_path
from dspopulations_us_birth_certificates.selection.fit_validation import (
    validate_or_record_failure,
    write_validation,
)
from dspopulations_us_birth_certificates.selection.sampling import sample
from dspopulations_us_birth_certificates.selection.state_ratio import (
    STATE_RATIO_FOCAL_NAMES,
    STATE_RATIO_MODEL_NAME,
    STATE_RATIO_TITLE,
    build_state_ratio_model,
    parameter_table,
    prior_range_table,
    state_ratio_tables,
)
from dspopulations_us_birth_certificates.selection.state_ratio_cli import (
    add_model_arguments,
    check_inputs_unchanged,
    input_hashes,
    recorded_run,
    run_config_from_args,
    run_directory,
    show,
    specification_from_args,
    write_run_manifest,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    EARLIER_RELEASE,
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
)

CERTIFICATE_SCOPE = (
    "Confirmed or pending Down syndrome checkbox among live births by "
    "state of residence, CDC WONDER. Counts from 1 to 9 are hidden."
)
RATIO_SCOPE = (
    "Certificate prevalence divided by surveillance-scale prevalence "
    "for the reference programme type. Not recording sensitivity."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fit the stage 1 state ratio model of certificate and surveillance counts."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_model_arguments(p)
    p.add_argument("--prior-predictive-samples", type=int)
    p.add_argument(
        "--constant-ratio",
        action="store_true",
        help="Scenario: hold each state's ratio constant over the years.",
    )
    p.add_argument(
        "--keep-changed-definitions",
        action="store_true",
        help=(
            "Scenario: keep the earlier window of programmes whose recorded "
            "outcomes or case finding differ between the two releases."
        ),
    )
    p.add_argument(
        "--stated-outcomes-only",
        action="store_true",
        help="Scenario: use only windows whose outcomes the source states.",
    )
    p.add_argument(
        "--single-window",
        action="store_true",
        help="Scenario: use the later release only, so no state has a trend window.",
    )
    p.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        metavar="CODE",
        help="Scenario: leave out these programmes, by postal code.",
    )
    p.add_argument(
        "--include-partial",
        nargs="+",
        default=[],
        metavar="CODE",
        help="Scenario: add these programmes that cover part of a state.",
    )
    p.add_argument(
        "--window-weighting",
        choices=("births", "equal"),
        default="births",
        help=(
            "Weights for a window mean. 'births' uses certificate births when "
            "the extract holds every year of the window."
        ),
    )
    p.add_argument(
        "--prior-only",
        action="store_true",
        help="Draw from the prior only, for prior predictive checks.",
    )
    ns = p.parse_args(argv)
    ns.output_dir = run_directory(ns, STATE_RATIO_MODEL_NAME)
    return ns


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    np.random.seed(ns.random_seed)

    cli_output.banner(
        "fit_state_ratio_model",
        f"model={STATE_RATIO_MODEL_NAME}  profile={ns.profile}",
    )
    cli_output.info(STATE_RATIO_TITLE)

    cli_output.section("Environment")
    package_metadata.report_package_versions(list(PACKAGE_LIST))

    cli_output.section("Run configuration")
    run_config = run_config_from_args(ns)
    cli_output.print_run_config(run_config)

    cli_output.section("Inputs")
    rules = StateRatioRules(
        earlier_release=None if ns.single_window else EARLIER_RELEASE,
        keep_changed_definitions=ns.keep_changed_definitions,
        stated_outcomes_only=ns.stated_outcomes_only,
        exclude=tuple(code.upper() for code in ns.exclude),
        include_partial=tuple(code.upper() for code in ns.include_partial),
        window_weighting=ns.window_weighting,
    )
    paths = input_paths(ns.data_dir)
    hashes = input_hashes(paths)
    inputs = load_state_ratio_inputs(rules, data_dir=ns.data_dir)
    description = inputs.describe()
    cli_output.print_kv("Counts in the fit", list(description.items()))
    specification = specification_from_args(ns, ratio_trend=not ns.constant_ratio)
    cli_output.print_kv(
        "Specification",
        [
            ("likelihood", specification.likelihood),
            ("reference outcome", specification.reference_outcome),
            ("reference case finding", specification.reference_case_finding),
            ("ratio trend", specification.ratio_trend),
            ("level form", specification.level_form),
        ],
    )
    model = build_state_ratio_model(inputs, specification)

    out: Path = ns.output_dir
    with recorded_run(out, status_file="validation.json"):
        write_csv(inputs.cells, out / "cells.csv")
        write_csv(inputs.windows, out / "windows.csv")
        write_csv(inputs.excluded, out / "excluded_totals.csv")
        write_json(
            {
                **specification.to_dict(),
                "title": STATE_RATIO_TITLE,
                "rules": rules.to_dict(),
                "inputs": description,
                "inputs_from": {
                    name: portable_path(path) for name, path in paths.items()
                },
            },
            out / "config.json",
        )
        write_json(asdict(run_config), out / "run_config.json")

        cli_output.section("Sample")
        idata = sample(model, config=run_config, prior_only=ns.prior_only)
        check_inputs_unchanged(paths, hashes)

        write_csv(prior_range_table(idata, inputs), out / "prior_ranges.csv")
        write_csv(
            parameter_table(idata, inputs, group="prior"),
            out / "prior_parameters.csv",
        )

        validation: dict = {"status": "prior_only", "scope": "not_validated"}
        summary = None
        if not ns.prior_only:
            summary, validation = validate_or_record_failure(
                idata, model, focal_names=STATE_RATIO_FOCAL_NAMES
            )

        cli_output.section("Save artefacts")
        idata.to_netcdf(str(out / "idata.nc"))
        tables: dict[str, pd.DataFrame] = {}
        if summary is not None:
            write_csv(summary, out / "summary.csv", index=True)
            tables = state_ratio_tables(
                idata, inputs, specification, seed=run_config.random_seed
            )
            for name, frame in tables.items():
                write_csv(frame, out / "tables" / f"{name}.csv")
        # The validation is the run's status, so it follows the tables.
        write_validation(out, validation)
        write_run_manifest(
            out,
            script=__file__,
            input_sha256=hashes,
            started=started,
            actual_sampler=idata.attrs.get("dsp_actual_sampler", "unavailable"),
            prior_sampling={
                key: value
                for key, value in idata.attrs.items()
                if str(key).startswith("dsp_prior_")
            },
            certificate=CERTIFICATE_SCOPE,
            ratio=RATIO_SCOPE,
            validation_file="validation.json",
            validation_status=validation["status"],
        )
    cli_output.success(f"Artefacts -> {out}")

    if ns.prior_only:
        cli_output.info("Prior-only run. See prior_ranges.csv.")
        return 0
    if summary is None:
        cli_output.warning(
            "Diagnostic calculation failed; raw artefacts retained. See validation.json."
        )
        return 2

    cli_output.section("Posterior summary")
    for name in ("national_ratio", "parameters", "fit_checks"):
        show(tables[name], digits=4)
    if validation["status"] == "passed":
        cli_output.success(
            "Numerical validation passed; scientific assumptions remain conditional."
        )
    else:
        cli_output.warning("UNVALIDATED FIT: " + "; ".join(validation["failures"]))
    cli_output.section("Done")
    return 0 if validation["status"] == "passed" else 2


if __name__ == "__main__":
    sys.exit(main())
