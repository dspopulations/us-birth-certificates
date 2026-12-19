# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the held-out checks for the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).
Run from the repository root. The script reads tracked aggregate CSVs only.

Leave one state out (check 7 of the design note)
    For each state with a fitted programme, withhold its surveillance windows,
    fit the rest and predict the withheld counts.

Forward in time (check 6)
    Fit certificate counts to the cut year with surveillance windows that end
    by it. Predict the later state-year counts. Fit once with a trend in each
    state's ratio and once with a constant ratio.

Annual registries (check 8) and other releases (check 9)
    Fit every count once. Predict the annual counts of the Texas, New York and
    Michigan registries, and the totals of releases whose periods overlap the
    fitted windows. These counts come from programmes in the fit and share
    years with it, so they are not independent of the fit.

Strata (check 10) and linked studies (check 11)
    Use the same fit. Predict how each window's cases divide between mothers
    under 35 and mothers 35 or over, and how each state's certificate cases
    divide between non-Hispanic Black and non-Hispanic White mothers. Set
    the fit's ratio for Georgia and Florida beside two studies
    that linked certificates to surveillance cases. Stage 1 has no term for
    maternal age or race, so check 10 runs in the form that stage 1 allows.

Each fit is validated numerically. A failed validation stays in the outputs
and gives a non-zero exit status after every fit has run. These checks test
prediction. They do not show what the ratio means.

Design: ``notes/20261217-state-surveillance-model-design.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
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
from dspopulations_us_birth_certificates.selection.fit_validation import validate_fit
from dspopulations_us_birth_certificates.selection.state_ratio import (
    DEFAULT_LEVEL_FORM,
    DEFAULT_REFERENCE_CASE_FINDING,
    DEFAULT_REFERENCE_OUTCOME,
    STATE_RATIO_FOCAL_NAMES,
    STATE_RATIO_MODEL_ID,
    STATE_RATIO_MODEL_NAME,
    StateRatioSpecification,
    build_state_ratio_model,
)
from dspopulations_us_birth_certificates.selection.state_ratio_checks import (
    FORWARD_EARLIER_RELEASE,
    FORWARD_LAST_YEAR,
    FORWARD_LATENT_START,
    FORWARD_LATER_RELEASE,
    WithheldWindows,
    add_pooled_rate_reference,
    compare_linked_studies,
    compare_log_scores,
    forward_rules,
    predict_cells,
    predict_registry_years,
    predict_release_totals,
    predict_windows,
    predict_year_totals,
    sample_posterior,
    summarise_cells,
    summarise_registry_years,
    summarise_windows,
    withhold_certificate_years,
    withhold_surveillance,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OTHER_RELEASES,
    OUTCOME_GROUPS,
    StateRatioInputs,
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
    load_surveillance_frames,
    registry_window_overlap,
    registry_years,
    release_windows,
)
from dspopulations_us_birth_certificates.selection.state_ratio_strata import (
    age_group_windows,
    age_prevalence_relation,
    load_strata_frames,
    predict_age_groups,
    predict_race_split,
    race_group_states,
    strata_input_paths,
    summarise_age_groups,
)

SOURCE_FILES = (
    "scripts/check_state_ratio_heldout.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_checks.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_data.py",
    "src/dspopulations_us_birth_certificates/selection/state_ratio_strata.py",
    "src/dspopulations_us_birth_certificates/surveillance/compare.py",
)
CHECKS = (
    "leave-one-state-out",
    "forward",
    "registries",
    "other-releases",
    "strata",
    "linked-studies",
)
# These checks share one fit of every count.
FULL_FIT_CHECKS = ("registries", "other-releases", "strata", "linked-studies")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the held-out checks for the stage 1 state ratio model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--check",
        nargs="+",
        choices=(*CHECKS, "all"),
        default=["all"],
        help="One or more checks to run.",
    )
    p.add_argument(
        "--states",
        nargs="+",
        default=[],
        metavar="CODE",
        help="Leave out only these states, by postal code. Default: every programme.",
    )
    p.add_argument(
        "--last-year",
        type=int,
        default=FORWARD_LAST_YEAR,
        help="Forward check: last certificate year in the fit.",
    )
    p.add_argument(
        "--forward-earlier-release",
        default=FORWARD_EARLIER_RELEASE,
        help="Forward check: release that gives each programme's earlier window.",
    )
    p.add_argument(
        "--forward-later-release",
        default=FORWARD_LATER_RELEASE,
        help="Forward check: release that gives each programme's later window.",
    )
    p.add_argument(
        "--forward-latent-start",
        type=int,
        default=FORWARD_LATENT_START,
        help="Forward check: first modelled year. It must cover every window.",
    )
    p.add_argument(
        "--other-releases",
        nargs="+",
        default=list(OTHER_RELEASES),
        metavar="SOURCE",
        help="Other-releases check: releases whose totals are predicted.",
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
    ns.checks = tuple(name for name in CHECKS if "all" in ns.check or name in ns.check)
    ns.output_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / STATE_RATIO_MODEL_ID
        / "heldout"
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
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(frame.round(digits).to_string(index=False), flush=True)


def fit_and_validate(
    inputs: StateRatioInputs,
    specification: StateRatioSpecification,
    run_config: Any,
    label: str,
) -> tuple[Any, dict[str, Any]]:
    """Fit one model and return its draws with a row of diagnostics."""
    started = time.monotonic()
    model = build_state_ratio_model(inputs, specification)
    idata = sample_posterior(model, run_config)
    row: dict[str, Any] = {"fit": label, "windows": len(inputs.windows)}
    try:
        _, validation = validate_fit(idata, model, focal_names=STATE_RATIO_FOCAL_NAMES)
        convergence = validation.get("convergence", {})
        row.update(
            {
                "validation": validation["status"],
                "max_rhat": convergence.get("max_rhat"),
                "min_ess": convergence.get("min_ess"),
                "divergences": validation.get("divergences"),
            }
        )
    except (ValueError, TypeError, KeyError) as exc:
        row.update(
            {
                "validation": "failed",
                "max_rhat": None,
                "min_ess": None,
                "divergences": None,
                "failure": f"{type(exc).__name__}: {exc}",
            }
        )
    row["seconds"] = round(time.monotonic() - started, 1)
    return idata, row


def _with_validated_rows(
    predictions: pd.DataFrame, summarise: Any, column: str
) -> pd.DataFrame:
    """Summarise every fit, and the validated fits alone when some failed."""
    parts = [summarise(predictions).assign(fits="all")]
    passed = predictions.loc[predictions[column] == "passed"]
    if 0 < len(passed) < len(predictions):
        parts.append(summarise(passed).assign(fits="validated"))
    return pd.concat(parts, ignore_index=True)


def run_leave_one_state_out(
    ns: argparse.Namespace,
    specification: StateRatioSpecification,
    run_config: Any,
    out: Path,
) -> list[dict[str, Any]]:
    cli_output.section("Leave one state out")
    inputs = load_state_ratio_inputs(StateRatioRules(), data_dir=ns.data_dir)
    codes = [code.upper() for code in ns.states] or sorted(
        inputs.windows["geography_code"].unique()
    )
    predictions, fits = [], []
    for position, code in enumerate(codes, start=1):
        training, withheld = withhold_surveillance(inputs, [code])
        idata, row = fit_and_validate(training, specification, run_config, code)
        frame = predict_windows(
            idata, withheld, specification, seed=run_config.random_seed
        )
        predictions.append(frame.assign(fit_validation=row["validation"]))
        fits.append(row)
        cli_output.info(
            f"{position}/{len(codes)} {code}: validation {row['validation']}, "
            f"{int(frame['covered'].sum())} of {len(frame)} windows covered, "
            f"{row['seconds']} s"
        )
    windows = add_pooled_rate_reference(
        pd.concat(predictions, ignore_index=True), inputs.windows
    )
    summary = _with_validated_rows(windows, summarise_windows, "fit_validation")
    save_csv(windows, out / "leave_one_state_out" / "windows.csv")
    save_csv(summary, out / "leave_one_state_out" / "summary.csv")
    save_csv(pd.DataFrame(fits), out / "leave_one_state_out" / "fits.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False), flush=True)
    return fits


def run_forward(
    ns: argparse.Namespace,
    specification: StateRatioSpecification,
    run_config: Any,
    out: Path,
) -> list[dict[str, Any]]:
    cli_output.section("Forward in time")
    rules = forward_rules(
        earlier_release=ns.forward_earlier_release,
        later_release=ns.forward_later_release,
        latent_start=ns.forward_latent_start,
    )
    inputs = load_state_ratio_inputs(rules, data_dir=ns.data_dir)
    training, withheld = withhold_certificate_years(inputs, ns.last_year)
    cli_output.print_kv("Counts in the fit", list(training.describe().items()))
    target = out / "forward"
    save_csv(training.windows, target / "windows.csv")
    save_csv(inputs.excluded, target / "excluded_totals.csv")
    save_json(
        {"rules": rules.to_dict(), "last_year": ns.last_year}, target / "rules.json"
    )

    cells, totals, fits = {}, [], []
    for label, trend in (("trend", True), ("constant", False)):
        variant = replace(specification, ratio_trend=trend)
        idata, row = fit_and_validate(training, variant, run_config, label)
        seed = run_config.random_seed
        cells[label] = predict_cells(idata, training, withheld, variant, seed=seed)
        totals.append(
            predict_year_totals(idata, training, withheld, variant, seed=seed).assign(
                model=label
            )
        )
        fits.append(row)
        cli_output.info(f"{label}: validation {row['validation']}, {row['seconds']} s")
    status = {row["fit"]: row["validation"] for row in fits}
    summary = pd.concat(
        [
            summarise_cells(frame).assign(model=label, fit_validation=status[label])
            for label, frame in cells.items()
        ],
        ignore_index=True,
    )
    comparison = compare_log_scores(
        cells["trend"], cells["constant"], labels=("trend", "constant")
    )
    save_csv(
        pd.concat(
            [frame.assign(model=label) for label, frame in cells.items()],
            ignore_index=True,
        ),
        target / "cells.csv",
    )
    save_csv(summary, target / "summary.csv")
    save_csv(pd.concat(totals, ignore_index=True), target / "year_totals.csv")
    save_csv(comparison, target / "comparison.csv")
    save_csv(pd.DataFrame(fits), target / "fits.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False), flush=True)
        print(pd.concat(totals).round(3).to_string(index=False), flush=True)
        print(comparison.round(2).to_string(index=False), flush=True)
    return fits


def run_full_fit_checks(
    ns: argparse.Namespace,
    specification: StateRatioSpecification,
    run_config: Any,
    out: Path,
) -> list[dict[str, Any]]:
    """Fit every count once and compare the fit with counts it did not read."""
    cli_output.section("Checks that share one fit of every count")
    inputs = load_state_ratio_inputs(StateRatioRules(), data_dir=ns.data_dir)
    comparison, profiles = load_surveillance_frames(ns.data_dir)
    idata, row = fit_and_validate(inputs, specification, run_config, "full")
    save_csv(pd.DataFrame([row]), out / "full_fit" / "fits.csv")
    cli_output.info(f"full fit: validation {row['validation']}, {row['seconds']} s")
    seed = run_config.random_seed

    if "registries" in ns.checks:
        target = out / "registries"
        years, trends = predict_registry_years(
            idata,
            inputs,
            registry_years(inputs, comparison, profiles),
            specification,
            seed=seed,
        )
        summary = summarise_registry_years(years)
        save_csv(years.assign(fit_validation=row["validation"]), target / "years.csv")
        save_csv(trends.assign(fit_validation=row["validation"]), target / "trends.csv")
        save_csv(
            summary.assign(fit_validation=row["validation"]), target / "summary.csv"
        )
        save_csv(
            registry_window_overlap(inputs, comparison),
            target / "window_overlap.csv",
        )
        show(summary)
        show(trends, digits=4)

    if "other-releases" in ns.checks:
        target = out / "other_releases"
        windows, weights, excluded = release_windows(
            inputs, comparison, profiles, ns.other_releases
        )
        totals = predict_release_totals(
            idata, WithheldWindows(windows, weights), specification, seed=seed
        )
        summary = summarise_windows(
            totals,
            groupings=("source_id", "in_fit", "fitted_windows", "definition_differs"),
        )
        save_csv(
            totals.assign(fit_validation=row["validation"]), target / "windows.csv"
        )
        save_csv(
            summary.assign(fit_validation=row["validation"]), target / "summary.csv"
        )
        save_csv(excluded, target / "excluded_totals.csv")
        show(summary)

    if "strata" in ns.checks:
        target = out / "strata"
        estimates, wonder_race = load_strata_frames(ns.data_dir)
        age_windows = age_group_windows(inputs, estimates)
        ages = predict_age_groups(idata, inputs, age_windows, specification, seed=seed)
        age_summary = summarise_age_groups(ages)
        relation = age_prevalence_relation(
            idata, inputs, age_windows, specification, seed=seed
        )
        races, race_summary = predict_race_split(
            idata,
            inputs,
            race_group_states(inputs, estimates, wonder_race),
            specification,
            seed=seed,
        )
        status = row["validation"]
        save_csv(ages.assign(fit_validation=status), target / "age_groups.csv")
        save_csv(age_summary.assign(fit_validation=status), target / "age_summary.csv")
        save_csv(relation.assign(fit_validation=status), target / "age_relation.csv")
        save_csv(races.assign(fit_validation=status), target / "race_groups.csv")
        save_csv(
            race_summary.assign(fit_validation=status), target / "race_summary.csv"
        )
        show(age_summary)
        show(relation)
        show(race_summary)

    if "linked-studies" in ns.checks:
        studies = compare_linked_studies(idata, inputs, specification, seed=seed)
        save_csv(
            studies.assign(fit_validation=row["validation"]),
            out / "linked_studies" / "studies.csv",
        )
        show(
            studies[
                [
                    "study",
                    "basis",
                    "study_ratio",
                    "fitted_ratio_first",
                    "fitted_ratio_last",
                    "study_inside_interval",
                    "joining_annual_change",
                    "fitted_annual_change",
                ]
            ]
        )
    return [row]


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
            "Tests of prediction for counts left out of a fit. A pass does not "
            "show that the ratio measures recording. Registry counts and the "
            "totals of other releases share years with the fitted windows, so "
            "they are not independent of the fit. Counts by maternal age and "
            "race come from the tables that give the fitted totals. The linked "
            "studies cover earlier years and test plausibility only."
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
        "check_state_ratio_heldout",
        f"model={STATE_RATIO_MODEL_NAME}  checks={','.join(ns.checks)}  "
        f"profile={ns.profile}",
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
    checks = ns.checks
    paths = input_paths(ns.data_dir)
    if "strata" in checks:
        paths = {**paths, **strata_input_paths(ns.data_dir)}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    save_json(
        {
            **specification.to_dict(),
            "checks": list(checks),
            "states": [code.upper() for code in ns.states],
            "other_releases": list(ns.other_releases),
            "run_config": asdict(run_config),
            "inputs_from": {name: str(path) for name, path in paths.items()},
        },
        out / "config.json",
    )

    fits: dict[str, list[dict[str, Any]]] = {}
    if "leave-one-state-out" in checks:
        fits["leave_one_state_out"] = run_leave_one_state_out(
            ns, specification, run_config, out
        )
    if "forward" in checks:
        fits["forward"] = run_forward(ns, specification, run_config, out)
    if set(checks) & set(FULL_FIT_CHECKS):
        fits["full_fit"] = run_full_fit_checks(ns, specification, run_config, out)
    if {name: sha256_file(path) for name, path in paths.items()} != hashes:
        raise RuntimeError("An input file changed during the checks")

    failed = {
        check: [row["fit"] for row in rows if row["validation"] != "passed"]
        for check, rows in fits.items()
    }
    status = {
        "status": "failed" if any(failed.values()) else "passed",
        "scope": "numerical validation of each fit",
        "fits": {check: len(rows) for check, rows in fits.items()},
        "fits_failed_validation": failed,
    }
    save_json(status, out / "status.json")
    save_json(_manifest(out, hashes, status, started), out / "manifest.json")
    cli_output.success(f"Artefacts -> {out}")
    if status["status"] == "passed":
        cli_output.success(
            "Every fit passed numerical validation; the checks test prediction only."
        )
        return 0
    cli_output.warning(f"Fits that failed numerical validation: {failed}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
