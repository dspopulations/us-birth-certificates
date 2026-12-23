"""Sequentially fit the four selection-model variants (A/B/C/D).

Wraps ``scripts/fit_selection_model.py`` as a Python subprocess runner
so each variant's stdout/stderr streams into a per-variant log file
under ``output/selection/_run_logs/`` and failures in one variant do
not kill the others. Intended for overnight batch runs at
``--profile reporting`` but works for any profile.

Examples
--------
    # Overnight reporting run, all four variants, full spec.
    python scripts/run_all_selection_variants.py --profile reporting

    # Run B and C, unless a matching validated fit exists.
    python scripts/run_all_selection_variants.py \\
        --variants B C --skip-existing

    # Pass extra flags through to each fit. The equals sign is needed,
    # because the value starts with a dash.
    python scripts/run_all_selection_variants.py \\
        --profile reporting \\
        --extra-args="--target-accept 0.98 --random-seed 7"

Resumability
------------
``--skip-existing`` skips a variant when a run directory under
``output/selection/<V>/<spec>/`` holds a fit with the same specification,
profile and years whose ``validation.json`` says "passed". Other runs are
listed with the reason that they do not count. This lets you resume an
interrupted batch without re-running completed variants. The options in
``--extra-args`` are not compared.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.selection import SPECS, VARIANTS, preset_names
from dspopulations_us_birth_certificates.selection.run_summaries import (
    read_json_object,
    validation_status,
)


@dataclass
class RunnerCliConfig:
    variants: tuple[str, ...]
    spec: str
    profile: str
    years: tuple[int, int]
    render: bool
    skip_existing: bool
    extra_args: tuple[str, ...]
    output_root: Path


def _parse_args(argv: list[str] | None) -> RunnerCliConfig:
    p = argparse.ArgumentParser(
        description=(
            "Batch-run the four selection-model variants sequentially. "
            "Intended for overnight reporting-quality runs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=sorted(VARIANTS),
        choices=sorted(VARIANTS),
        help="Variants to run, in order.",
    )
    p.add_argument(
        "--spec",
        default="full",
        choices=list(SPECS),
        help="Staged spec (same across all variants).",
    )
    p.add_argument(
        "--profile",
        default="reporting",
        choices=list(preset_names()),
        help="Run-config preset.",
    )
    p.add_argument(
        "--years",
        type=year_range,
        default="2016-2024",
        metavar="YYYY-YYYY",
        help="First and last birth year.",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="Pass --render to each fit_selection_model.py invocation.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Skip a variant when <root>/selection/<V>/<spec>/ holds a "
            "validated fit with the same profile and years. --extra-args "
            "are not compared."
        ),
    )
    p.add_argument(
        "--extra-args",
        default="",
        help=(
            "Quoted string of extra flags passed verbatim to each "
            "fit_selection_model.py invocation, e.g. "
            '--extra-args="--target-accept 0.98 --draws 2000".'
        ),
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root for fits and logs (default: DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = p.parse_args(argv)
    return RunnerCliConfig(
        variants=tuple(ns.variants),
        spec=ns.spec,
        profile=ns.profile,
        years=ns.years,
        render=ns.render,
        skip_existing=ns.skip_existing,
        extra_args=tuple(shlex.split(ns.extra_args)),
        output_root=resolve_output_root(ns.output_root),
    )


def _differences(run_dir: Path, cli: RunnerCliConfig) -> list[str]:
    """Why a saved run does not stand in for the requested fit; empty if it does."""
    config = read_json_object(run_dir / "config.json")
    run_config = read_json_object(run_dir / "run_config.json")
    return [
        f"{label} {found!r}, not {wanted!r}"
        for label, found, wanted in (
            ("validation", validation_status(run_dir), "passed"),
            ("spec", config.get("spec"), cli.spec),
            ("years", config.get("year_range"), list(cli.years)),
            ("profile", run_config.get("name"), cli.profile),
        )
        if found != wanted
    ]


def _completed_fit(variant: str, cli: RunnerCliConfig) -> Path | None:
    """The newest run that matches the request; says why the others do not."""
    parent = cli.output_root / "selection" / variant / cli.spec
    for idata in sorted(parent.glob("*/idata.nc"), reverse=True):
        differences = _differences(idata.parent, cli)
        if not differences:
            return idata.parent
        cli_output.info(
            f"variant {variant}: not reusing {idata.parent}: {'; '.join(differences)}"
        )
    return None


def _build_cmd(
    variant: str,
    cli: RunnerCliConfig,
    output_dir: Path,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("fit_selection_model.py")),
        "--variant",
        variant,
        "--spec",
        cli.spec,
        "--profile",
        cli.profile,
        "--years",
        f"{cli.years[0]}-{cli.years[1]}",
        "--output-dir",
        str(output_dir),
    ]
    if cli.render:
        cmd.append("--render")
    cmd += list(cli.extra_args)
    return cmd


def _run_one(
    variant: str,
    cli: RunnerCliConfig,
    log_path: Path,
) -> tuple[str, int, Path]:
    """Fit one variant; return the variant, exit status and run directory."""
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = cli.output_root / "selection" / variant / cli.spec / ts
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_cmd(variant, cli, output_dir)

    cli_output.info(f"variant {variant}: launching: {' '.join(cmd)}")
    cli_output.info(f"variant {variant}: log -> {log_path}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# started {started.isoformat()}\n")
        log.write(f"# cmd    {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        elapsed = datetime.now() - started
        log.write(f"\n# finished rc={proc.returncode} elapsed={elapsed}\n")
    return variant, proc.returncode, output_dir


def _iter_variants_to_run(
    cli: RunnerCliConfig,
) -> Iterable[str]:
    for v in cli.variants:
        existing = _completed_fit(v, cli) if cli.skip_existing else None
        if existing is not None:
            cli_output.info(f"variant {v}: skipping; using {existing}")
            continue
        yield v


def main(argv: list[str] | None = None) -> int:
    cli = _parse_args(argv)
    setup.init_script()

    cli_output.banner(
        "run_all_selection_variants",
        f"variants={','.join(cli.variants)}  spec={cli.spec}  profile={cli.profile}",
    )
    cli_output.info(f"Output root: {cli.output_root}")
    if cli.skip_existing and cli.extra_args:
        cli_output.warning("--skip-existing does not compare --extra-args.")

    if shutil.which("quarto") is None and cli.render:
        cli_output.warning(
            "--render requested but `quarto` not on PATH; "
            "fits will still run, rendering will emit a warning per variant."
        )

    log_root = cli.output_root / "selection" / "_run_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    batch_ts = datetime.now().strftime("%Y%m%d-%H%M%S")

    results: list[tuple[str, int, Path]] = []
    for variant in _iter_variants_to_run(cli):
        log_path = log_root / f"{batch_ts}_{variant}.log"
        result = _run_one(variant, cli, log_path)
        results.append(result)
        status = "ok" if result[1] == 0 else f"FAILED(rc={result[1]})"
        cli_output.info(f"variant {variant}: {status}  output -> {result[2]}")

    cli_output.section("Summary")
    if not results:
        cli_output.warning("No variants were run.")
        return 0
    ok = [v for v, rc, _ in results if rc == 0]
    failed = [(v, rc) for v, rc, _ in results if rc != 0]
    cli_output.print_kv(
        "Batch result",
        [
            ("batch_ts", batch_ts),
            ("profile", cli.profile),
            ("spec", cli.spec),
            ("variants ok", ", ".join(ok) or "(none)"),
            (
                "variants failed",
                ", ".join(f"{v}(rc={rc})" for v, rc in failed) or "(none)",
            ),
            ("logs", str(log_root / f"{batch_ts}_*.log")),
        ],
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
