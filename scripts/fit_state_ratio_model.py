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
import json
import platform
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup
import dse_research_utils.metadata.packages as package_metadata
import numpy as np
import pandas as pd
from dse_research_utils.metadata.provenance import (
    git_snapshot,
    package_versions,
    sha256_file,
)

from dspopulations_us_birth_certificates import PACKAGE_LIST, cli_output
from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.selection.config import (
    preset_names,
    selection_run_config,
)
from dspopulations_us_birth_certificates.selection.fit_validation import (
    validate_fit,
    write_validation,
)
from dspopulations_us_birth_certificates.selection.sampling import sample
from dspopulations_us_birth_certificates.selection.state_ratio import (
    DEFAULT_LEVEL_FORM,
    DEFAULT_REFERENCE_CASE_FINDING,
    DEFAULT_REFERENCE_OUTCOME,
    STATE_RATIO_FOCAL_NAMES,
    STATE_RATIO_MODEL_ID,
    STATE_RATIO_MODEL_NAME,
    STATE_RATIO_TITLE,
    StateRatioSpecification,
    build_state_ratio_model,
    parameter_table,
    prior_range_table,
    state_ratio_tables,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    EARLIER_RELEASE,
    OUTCOME_GROUPS,
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
)

SOURCE_FILES = (
    "scripts/fit_state_ratio_model.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_data.py",
    "src/dspopulations_us_birth_certificates/surveillance/compare.py",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Fit the stage 1 state ratio model of certificate and surveillance counts."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--profile", choices=preset_names(), default="reporting")
    p.add_argument("--draws", type=int)
    p.add_argument("--tune", type=int)
    p.add_argument("--chains", type=int)
    p.add_argument("--target-accept", type=float)
    p.add_argument("--prior-predictive-samples", type=int)
    p.add_argument("--nuts-sampler", choices=("pymc", "nutpie", "numpyro", "blackjax"))
    p.add_argument("--random-seed", type=int, default=47)
    p.add_argument(
        "--likelihood",
        choices=("negative_binomial", "poisson"),
        default="negative_binomial",
        help="Count model for both sources.",
    )
    p.add_argument(
        "--reference-outcome",
        choices=OUTCOME_GROUPS,
        default=DEFAULT_REFERENCE_OUTCOME,
        help="Widest outcome the reference programme type counts.",
    )
    p.add_argument(
        "--reference-case-finding",
        choices=CASE_FINDING,
        default=DEFAULT_REFERENCE_CASE_FINDING,
        help="Case finding of the reference programme type.",
    )
    p.add_argument(
        "--constant-ratio",
        action="store_true",
        help="Scenario: hold each state's ratio constant over the years.",
    )
    p.add_argument(
        "--level-form",
        choices=("centred", "non_centred"),
        default=DEFAULT_LEVEL_FORM,
        help="Variables the sampler moves for the state levels. The model and "
        "its priors are the same in both forms.",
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
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory that holds the data/ inputs.",
    )
    p.add_argument("--output-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--prior-only",
        action="store_true",
        help="Draw from the prior only, for prior predictive checks.",
    )
    ns = p.parse_args(argv)
    ns.output_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / STATE_RATIO_MODEL_ID
        / STATE_RATIO_MODEL_NAME
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    ns.overrides = {
        key: value
        for key, value in {
            "draws": ns.draws,
            "tune": ns.tune,
            "chains": ns.chains,
            "target_accept": ns.target_accept,
            "prior_predictive_samples": ns.prior_predictive_samples,
            "nuts_sampler": ns.nuts_sampler,
        }.items()
        if value is not None
    }
    return ns


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: frame.to_csv(temporary, index=False))


def save_json(payload: dict, path: Path) -> None:
    write_text_atomically(path, json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _manifest(
    out: Path, hashes: dict[str, str], idata, validation: dict, started: datetime
) -> dict:
    snapshot = git_snapshot(Path.cwd())
    attrs = getattr(idata, "attrs", {})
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
        "actual_sampler": attrs.get("dsp_actual_sampler", "unavailable"),
        "prior_sampling": {
            key: value for key, value in attrs.items() if key.startswith("dsp_prior_")
        },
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
        "certificate": (
            "Confirmed or pending Down syndrome checkbox among live births by "
            "state of residence, CDC WONDER. Counts from 1 to 9 are hidden."
        ),
        "ratio": (
            "Certificate prevalence divided by surveillance-scale prevalence "
            "for the reference programme type. Not recording sensitivity."
        ),
        "validation_file": "validation.json",
        "validation_status": validation["status"],
    }


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    np.random.seed(ns.random_seed)
    out: Path = ns.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cli_output.banner(
        "fit_state_ratio_model",
        f"model={STATE_RATIO_MODEL_NAME}  profile={ns.profile}",
    )
    cli_output.info(STATE_RATIO_TITLE)

    cli_output.section("Environment")
    package_metadata.report_package_versions(list(PACKAGE_LIST))

    cli_output.section("Run configuration")
    run_config = selection_run_config(ns.profile, random_seed=ns.random_seed)
    if ns.overrides:
        run_config = replace(run_config, **ns.overrides)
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
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    inputs = load_state_ratio_inputs(rules, data_dir=ns.data_dir)
    description = inputs.describe()
    cli_output.print_kv("Counts in the fit", list(description.items()))
    specification = StateRatioSpecification(
        likelihood=ns.likelihood,
        reference_outcome=ns.reference_outcome,
        reference_case_finding=ns.reference_case_finding,
        ratio_trend=not ns.constant_ratio,
        level_form=ns.level_form,
    )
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
    save_csv(inputs.cells, out / "cells.csv")
    save_csv(inputs.windows, out / "windows.csv")
    save_csv(inputs.excluded, out / "excluded_totals.csv")
    save_json(
        {
            **specification.to_dict(),
            "title": STATE_RATIO_TITLE,
            "rules": rules.to_dict(),
            "inputs": description,
            "inputs_from": {name: str(path) for name, path in paths.items()},
        },
        out / "config.json",
    )
    save_json(asdict(run_config), out / "run_config.json")

    model = build_state_ratio_model(inputs, specification)
    write_validation(out, {"status": "sampling", "scope": "not_validated"})
    cli_output.section("Sample")
    idata = sample(model, config=run_config, prior_only=ns.prior_only)
    if {name: sha256_file(path) for name, path in paths.items()} != hashes:
        raise RuntimeError("An input file changed during the fit")

    save_csv(prior_range_table(idata, inputs), out / "prior_ranges.csv")
    save_csv(
        parameter_table(idata, inputs, group="prior"), out / "prior_parameters.csv"
    )

    validation: dict = {"status": "prior_only", "scope": "not_validated"}
    summary = None
    if not ns.prior_only:
        try:
            summary, validation = validate_fit(
                idata, model, focal_names=STATE_RATIO_FOCAL_NAMES
            )
        except (ValueError, TypeError, KeyError) as exc:
            validation = {
                "status": "failed",
                "scope": "diagnostics_unavailable",
                "failures": [f"{type(exc).__name__}: {exc}"],
            }
    write_validation(out, validation)

    cli_output.section("Save artefacts")
    idata.to_netcdf(str(out / "idata.nc"))
    tables: dict[str, pd.DataFrame] = {}
    if summary is not None:
        write_atomically(out / "summary.csv", summary.to_csv)
        tables = state_ratio_tables(
            idata, inputs, specification, seed=run_config.random_seed
        )
        for name, frame in tables.items():
            save_csv(frame, out / "tables" / f"{name}.csv")
    save_json(_manifest(out, hashes, idata, validation, started), out / "manifest.json")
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
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name in ("national_ratio", "parameters", "fit_checks"):
            print(tables[name].round(4).to_string(index=False), flush=True)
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
