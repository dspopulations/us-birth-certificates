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
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dse_research_utils.environment.setup as setup
import pandas as pd

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.provenance import portable_path
from dspopulations_us_birth_certificates.selection.config import RunConfig
from dspopulations_us_birth_certificates.selection.state_ratio import (
    STATE_RATIO_MODEL_NAME,
    StateRatioSpecification,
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
    programme_codes,
    sample_posterior,
    summarise_cells,
    summarise_registry_years,
    summarise_windows,
    withhold_certificate_years,
    withhold_surveillance,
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
    OTHER_RELEASES,
    StateRatioInputs,
    StateRatioRules,
    input_paths,
    load_state_ratio_inputs,
    load_surveillance_frames,
    registry_window_overlap,
    registry_years,
    release_windows,
)
from dspopulations_us_birth_certificates.selection.state_ratio_scenarios import (
    fit_and_validate,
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
SCOPE = (
    "Tests of prediction for counts left out of a fit. A pass does not "
    "show that the ratio measures recording. Registry counts and the "
    "totals of other releases share years with the fitted windows, so "
    "they are not independent of the fit. Counts by maternal age and "
    "race come from the tables that give the fitted totals. The linked "
    "studies cover earlier years and test plausibility only."
)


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
    add_model_arguments(p)
    ns = p.parse_args(argv)
    ns.checks = tuple(name for name in CHECKS if "all" in ns.check or name in ns.check)
    ns.output_dir = run_directory(ns, "heldout")
    return ns


def fit(
    label: str,
    inputs: StateRatioInputs,
    specification: StateRatioSpecification,
    run_config: RunConfig,
) -> tuple[Any, dict[str, Any]]:
    """Fit one model and return its draws with its row of ``fits.csv``."""
    idata, validation = fit_and_validate(
        inputs, specification, run_config, sampler=sample_posterior
    )
    return idata, {"fit": label, "windows": len(inputs.windows), **validation}


def _with_validated_rows(
    predictions: pd.DataFrame,
    summarise: Callable[[pd.DataFrame], pd.DataFrame],
    column: str,
) -> pd.DataFrame:
    """Summarise every fit, and the validated fits alone when some failed."""
    parts = [summarise(predictions).assign(fits="all")]
    passed = predictions.loc[predictions[column] == "passed"]
    if 0 < len(passed) < len(predictions):
        parts.append(summarise(passed).assign(fits="validated"))
    return pd.concat(parts, ignore_index=True)


def run_leave_one_state_out(
    inputs: StateRatioInputs,
    codes: list[str],
    specification: StateRatioSpecification,
    run_config: RunConfig,
    target: Path,
) -> list[dict[str, Any]]:
    cli_output.section("Leave one state out")
    predictions, fits = [], []
    summary = pd.DataFrame()
    for position, code in enumerate(codes, start=1):
        training, withheld = withhold_surveillance(inputs, [code])
        idata, row = fit(code, training, specification, run_config)
        frame = predict_windows(
            idata, withheld, specification, seed=run_config.random_seed
        )
        predictions.append(frame.assign(fit_validation=row["validation"]))
        fits.append(row)
        # Saved after every fit, so a run that stops keeps the finished fits.
        windows = add_pooled_rate_reference(
            pd.concat(predictions, ignore_index=True), inputs.windows
        )
        summary = _with_validated_rows(windows, summarise_windows, "fit_validation")
        write_csv(windows, target / "windows.csv")
        write_csv(summary, target / "summary.csv")
        write_csv(pd.DataFrame(fits), target / "fits.csv")
        cli_output.info(
            f"{position}/{len(codes)} {code}: validation {row['validation']}, "
            f"{int(frame['covered'].sum())} of {len(frame)} windows covered, "
            f"{row['seconds']} s"
        )
    show(summary)
    return fits


def run_forward(
    ns: argparse.Namespace,
    specification: StateRatioSpecification,
    run_config: RunConfig,
    target: Path,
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
    write_csv(training.windows, target / "windows.csv")
    write_csv(inputs.excluded, target / "excluded_totals.csv")
    write_json(
        {"rules": rules.to_dict(), "last_year": ns.last_year}, target / "rules.json"
    )

    seed = run_config.random_seed
    cells: dict[str, pd.DataFrame] = {}
    totals, summaries, fits = [], [], []
    for label, trend in (("trend", True), ("constant", False)):
        variant = replace(specification, ratio_trend=trend)
        idata, row = fit(label, training, variant, run_config)
        cells[label] = predict_cells(idata, training, withheld, variant, seed=seed)
        totals.append(
            predict_year_totals(idata, training, withheld, variant, seed=seed).assign(
                model=label
            )
        )
        summaries.append(
            summarise_cells(cells[label]).assign(
                model=label, fit_validation=row["validation"]
            )
        )
        fits.append(row)
        # Saved after each fit, so a run that stops keeps the first model.
        write_csv(
            pd.concat(
                [frame.assign(model=name) for name, frame in cells.items()],
                ignore_index=True,
            ),
            target / "cells.csv",
        )
        write_csv(pd.concat(totals, ignore_index=True), target / "year_totals.csv")
        write_csv(pd.concat(summaries, ignore_index=True), target / "summary.csv")
        write_csv(pd.DataFrame(fits), target / "fits.csv")
        cli_output.info(f"{label}: validation {row['validation']}, {row['seconds']} s")
    comparison = compare_log_scores(
        cells["trend"], cells["constant"], labels=("trend", "constant")
    )
    write_csv(comparison, target / "comparison.csv")
    show(pd.concat(summaries))
    show(pd.concat(totals))
    show(comparison, digits=2)
    return fits


def run_full_fit_checks(
    ns: argparse.Namespace,
    inputs: StateRatioInputs,
    specification: StateRatioSpecification,
    run_config: RunConfig,
    out: Path,
) -> list[dict[str, Any]]:
    """Fit every count once and compare the fit with counts it did not read."""
    cli_output.section("Checks that share one fit of every count")
    comparison, profiles = load_surveillance_frames(ns.data_dir)
    idata, row = fit("full", inputs, specification, run_config)
    write_csv(pd.DataFrame([row]), out / "full_fit" / "fits.csv")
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
        write_csv(years.assign(fit_validation=row["validation"]), target / "years.csv")
        write_csv(
            trends.assign(fit_validation=row["validation"]), target / "trends.csv"
        )
        write_csv(
            summary.assign(fit_validation=row["validation"]), target / "summary.csv"
        )
        write_csv(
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
        write_csv(
            totals.assign(fit_validation=row["validation"]), target / "windows.csv"
        )
        write_csv(
            summary.assign(fit_validation=row["validation"]), target / "summary.csv"
        )
        write_csv(excluded, target / "excluded_totals.csv")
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
        write_csv(ages.assign(fit_validation=status), target / "age_groups.csv")
        write_csv(age_summary.assign(fit_validation=status), target / "age_summary.csv")
        write_csv(relation.assign(fit_validation=status), target / "age_relation.csv")
        write_csv(races.assign(fit_validation=status), target / "race_groups.csv")
        write_csv(
            race_summary.assign(fit_validation=status), target / "race_summary.csv"
        )
        show(age_summary)
        show(relation)
        show(race_summary)

    if "linked-studies" in ns.checks:
        studies = compare_linked_studies(idata, inputs, specification, seed=seed)
        write_csv(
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


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    started = datetime.now(UTC)
    cli_output.banner(
        "check_state_ratio_heldout",
        f"model={STATE_RATIO_MODEL_NAME}  checks={','.join(ns.checks)}  "
        f"profile={ns.profile}",
    )

    run_config = run_config_from_args(ns)
    cli_output.print_run_config(run_config)
    specification = specification_from_args(ns)
    checks = ns.checks
    paths = input_paths(ns.data_dir)
    if "strata" in checks:
        paths = {**paths, **strata_input_paths(ns.data_dir)}
    hashes = input_hashes(paths)
    inputs = load_state_ratio_inputs(StateRatioRules(), data_dir=ns.data_dir)
    # A wrong code stops the run here, before any fit.
    codes = programme_codes(inputs, ns.states)

    out: Path = ns.output_dir
    with recorded_run(out):
        write_json(
            {
                **specification.to_dict(),
                "checks": list(checks),
                "states": codes if ns.states else [],
                "other_releases": list(ns.other_releases),
                "run_config": asdict(run_config),
                "inputs_from": {
                    name: portable_path(path) for name, path in paths.items()
                },
            },
            out / "config.json",
        )
        fits: dict[str, list[dict[str, Any]]] = {}
        if "leave-one-state-out" in checks:
            fits["leave_one_state_out"] = run_leave_one_state_out(
                inputs, codes, specification, run_config, out / "leave_one_state_out"
            )
        if "forward" in checks:
            fits["forward"] = run_forward(
                ns, specification, run_config, out / "forward"
            )
        if set(checks) & set(FULL_FIT_CHECKS):
            fits["full_fit"] = run_full_fit_checks(
                ns, inputs, specification, run_config, out
            )
        check_inputs_unchanged(paths, hashes)
        failed = {
            check: [row["fit"] for row in rows if row["validation"] != "passed"]
            for check, rows in fits.items()
        }
        code = finish_checks(
            out,
            fits={check: len(rows) for check, rows in fits.items()},
            failed=failed,
            passed=not any(failed.values()),
            script=__file__,
            input_sha256=hashes,
            started=started,
            scope=SCOPE,
        )
    if code == 0:
        cli_output.success(
            "Every fit passed numerical validation; the checks test prediction only."
        )
    else:
        cli_output.warning(f"Fits that failed numerical validation: {failed}")
    return code


if __name__ == "__main__":
    sys.exit(main())
