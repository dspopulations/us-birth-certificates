# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Options, run settings and run records that the state ratio scripts share.

The fit, the held-out checks, the scenarios and the calibration all fit the
same model. They therefore take the same options and write the same kind of
record beside their tables.
"""

from __future__ import annotations

import argparse
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dse_research_utils.metadata.provenance import sha256_file

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_json
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.provenance import (
    artefact_hashes,
    code_hashes,
    run_facts,
)
from dspopulations_us_birth_certificates.selection.config import (
    RunConfig,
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
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OUTCOME_GROUPS,
)

# Who wrote the code of the model and its scripts. It does not say who ran a
# script or read its results. Add a model here when it revises that code.
AI_ASSISTED = "Claude Code (Fable 5.2, Opus 5.5, Opus 5.6)"

# Sampler settings of the ``reporting`` profile for this model. The settings
# that the other selection models use fail numerical validation here, in both
# level forms. See notes/20261218-state-ratio-heldout-checks.md.
REPORTING_DRAWS = 4000
REPORTING_TUNE = 2000
REPORTING_TARGET_ACCEPT = 0.99

_PACKAGES = (
    "pymc",
    "pytensor",
    "nutpie",
    "arviz",
    "numpy",
    "scipy",
    "pandas",
    "dse-research-utils",
)
# Options that replace a setting of the profile when they are given.
_SAMPLER_OPTIONS = (
    "draws",
    "tune",
    "chains",
    "target_accept",
    "nuts_sampler",
    "prior_predictive_samples",
)


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the sampler, model, input and output options of every script."""
    parser.add_argument(
        "--profile",
        choices=preset_names(),
        default="reporting",
        help=f"Sampler settings. 'reporting' keeps {REPORTING_DRAWS} draws per "
        f"chain after {REPORTING_TUNE} tuning steps, at a target acceptance of "
        f"{REPORTING_TARGET_ACCEPT}. The options below replace single settings.",
    )
    parser.add_argument("--draws", type=int, help="Draws kept per chain.")
    parser.add_argument("--tune", type=int, help="Tuning steps per chain.")
    parser.add_argument("--chains", type=int)
    parser.add_argument("--target-accept", type=float)
    parser.add_argument(
        "--nuts-sampler", choices=("pymc", "nutpie", "numpyro", "blackjax")
    )
    parser.add_argument("--random-seed", type=int, default=47)
    parser.add_argument(
        "--likelihood",
        choices=("negative_binomial", "poisson"),
        default="negative_binomial",
        help="Count model for both sources.",
    )
    parser.add_argument(
        "--reference-outcome",
        choices=OUTCOME_GROUPS,
        default=DEFAULT_REFERENCE_OUTCOME,
        help="Widest outcome the reference programme type counts.",
    )
    parser.add_argument(
        "--reference-case-finding",
        choices=CASE_FINDING,
        default=DEFAULT_REFERENCE_CASE_FINDING,
        help="Case finding of the reference programme type.",
    )
    parser.add_argument(
        "--level-form",
        choices=("centred", "non_centred"),
        default=DEFAULT_LEVEL_FORM,
        help="Variables the sampler moves for the state levels. The model and "
        "its priors are the same in both forms.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory that holds the data/ inputs.",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for this run alone. It must be new or empty.",
    )


def run_config_from_args(ns: argparse.Namespace) -> RunConfig:
    """Sampler settings: the profile, then any setting given as an option.

    No state ratio script reads a posterior predictive group. The tables and
    the checks draw their own replicated counts, so the fit draws none.
    """
    config = replace(
        selection_run_config(ns.profile, random_seed=ns.random_seed),
        posterior_predictive=False,
    )
    if ns.profile == "reporting":
        config = replace(
            config,
            draws=REPORTING_DRAWS,
            tune=REPORTING_TUNE,
            target_accept=REPORTING_TARGET_ACCEPT,
        )
    given = {name: getattr(ns, name, None) for name in _SAMPLER_OPTIONS}
    return replace(
        config, **{name: value for name, value in given.items() if value is not None}
    )


def specification_from_args(
    ns: argparse.Namespace, *, ratio_trend: bool = True
) -> StateRatioSpecification:
    """The model that the shared options describe."""
    return StateRatioSpecification(
        likelihood=ns.likelihood,
        reference_outcome=ns.reference_outcome,
        reference_case_finding=ns.reference_case_finding,
        ratio_trend=ratio_trend,
        level_form=ns.level_form,
    )


def run_directory(ns: argparse.Namespace, kind: str) -> Path:
    """The named output directory, or a new timestamped one for this ``kind``."""
    if ns.output_dir is not None:
        return ns.output_dir
    return (
        resolve_output_root(ns.output_root)
        / STATE_RATIO_MODEL_ID
        / kind
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )


@contextmanager
def recorded_run(out: Path, *, status_file: str = "status.json") -> Generator[None]:
    """Keep one run in ``out``, with a status that is never better than the run.

    A directory that already holds files is refused, so that two runs cannot
    mix. The status is ``running`` until the caller writes the final one. An
    error replaces it with ``unfinished`` and the reason. A process that is
    killed leaves ``running``.
    """
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(
            f"{out} already holds files, perhaps from another run. "
            "Name a new or empty directory with --output-dir."
        )
    out.mkdir(parents=True, exist_ok=True)
    write_json({"status": "running"}, out / status_file)
    try:
        yield
    except BaseException as exc:
        write_json(
            {"status": "unfinished", "error": f"{type(exc).__name__}: {exc}"},
            out / status_file,
        )
        raise


def input_hashes(paths: Mapping[str, Path]) -> dict[str, str]:
    """SHA-256 of each input file, under the name the model gives it."""
    return {name: sha256_file(path) for name, path in paths.items()}


def check_inputs_unchanged(paths: Mapping[str, Path], hashes: dict[str, str]) -> None:
    """Stop when an input file has changed since ``hashes`` was taken."""
    if input_hashes(paths) != hashes:
        raise RuntimeError("An input file changed during the run")


def write_run_manifest(
    out: Path,
    *,
    script: Path | str,
    input_sha256: Mapping[str, str],
    started: datetime,
    **own: Any,
) -> None:
    """Write ``manifest.json``: the code, inputs, packages and files of a run.

    ``own`` holds the keys that only one script writes. Call this last, because
    the manifest hashes every file the run has written.
    """
    write_json(
        {
            "schema_version": 1,
            "ai_assisted": AI_ASSISTED,
            "model_id": STATE_RATIO_MODEL_ID,
            "model_name": STATE_RATIO_MODEL_NAME,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            **run_facts(_PACKAGES),
            "input_sha256": dict(input_sha256),
            "source_sha256": code_hashes(script),
            "artefact_sha256": artefact_hashes(out),
            **own,
        },
        out / "manifest.json",
    )


def finish_checks(
    out: Path,
    *,
    fits: Any,
    failed: Any,
    passed: bool,
    script: Path | str,
    input_sha256: Mapping[str, str],
    started: datetime,
    scope: str,
) -> int:
    """Write the final status and the manifest, and return the exit status.

    ``fits`` counts the fits and ``failed`` names those that failed numerical
    validation. ``scope`` says what the run can and cannot show.
    """
    status = "passed" if passed else "failed"
    write_json(
        {
            "status": status,
            "scope": "numerical validation of each fit",
            "fits": fits,
            "fits_failed_validation": failed,
        },
        out / "status.json",
    )
    write_run_manifest(
        out,
        script=script,
        input_sha256=input_sha256,
        started=started,
        scope=scope,
        status=status,
    )
    cli_output.success(f"Artefacts -> {out}")
    return 0 if passed else 2


def show(frame: pd.DataFrame, *, digits: int = 3) -> None:
    """Print a table in full width."""
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(frame.round(digits).to_string(index=False), flush=True)


__all__ = [
    "AI_ASSISTED",
    "add_model_arguments",
    "check_inputs_unchanged",
    "finish_checks",
    "input_hashes",
    "recorded_run",
    "run_config_from_args",
    "run_directory",
    "show",
    "specification_from_args",
    "write_run_manifest",
]
