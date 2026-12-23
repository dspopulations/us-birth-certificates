"""Generate the descriptive recorded-DS report artefacts and (optionally) render it.

Produces every figure/table for ``docs/analysis/descriptive.qmd`` from read-only
DuckDB queries against ``data/us_births.db``, into a timestamped run directory,
then copies the Quarto template alongside them and (with ``--render``) renders it.

The default range ends in 2024, the last year of the reference series for
expected counts. The script stops if a birth in the range has no expected count.

Example
-------
    uv run python scripts/analyse_descriptive.py --render
    uv run python scripts/analyse_descriptive.py --years 2003-2024 --render
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.descriptive_analyses import (
    DEFAULT_YEARS,
    build_all,
)
from dspopulations_us_birth_certificates.file_io import write_json
from dspopulations_us_birth_certificates.reporting import (
    analysis_template,
    render_report,
    stage_template,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build the descriptive report on recorded Down syndrome live "
            "births and optionally render the Quarto template."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--duckdb-path",
        type=Path,
        default=Path("data/us_births.db"),
        help="Path to the DuckDB database.",
    )
    p.add_argument(
        "--years",
        type=year_range,
        default="{}-{}".format(*DEFAULT_YEARS),
        metavar="YYYY-YYYY",
        help="First and last birth year. The last must be 2014 or later.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/analyse_descriptive/<timestamp>).",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help=(
            "Invoke `quarto render` on the per-run index.qmd after generating "
            "artefacts. Requires `quarto` on PATH."
        ),
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()

    output_dir = ns.output_dir or (
        Path("output/analyse_descriptive") / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cli_output.section("analyse_descriptive")
    cli_output.info(f"DuckDB: [blue]{ns.duckdb_path}[/blue]")
    cli_output.info("Years : {}–{}".format(*ns.years))
    cli_output.info(f"Output: [blue]{output_dir}[/blue]")

    cli_output.section("Sections A–E")
    summary = build_all(ns.duckdb_path, output_dir, ns.years)
    summary["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cli_output.info(
        f"recorded = {summary.get('total_recorded', 0):,}, "
        f"births = {summary.get('total_births', 0):,}, "
        f"recording rate = {summary.get('overall_recording_rate', float('nan')):.1%}"
    )
    write_json(summary, output_dir / "config.json")
    cli_output.success(f"Artefacts + config -> {output_dir}")

    cli_output.section("Report template")
    qmd_path = stage_template(analysis_template("descriptive"), output_dir)
    rendered = render_report(qmd_path, do_render=ns.render)

    cli_output.section("Done")
    cli_output.success(f"Artefacts in {output_dir}")
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
