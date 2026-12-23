"""Compare recorded DS births with births that a classifier selected.

For each grouping in ``predicted_analyses.CATEGORY_GROUPINGS``, the script
writes a stacked-proportion plot and a wide summary CSV. All artefacts land
in a timestamped run directory so the Quarto template at
``docs/analysis/predicted.qmd`` can render against it.

The analysis keys off two DuckDB columns: a BOOLEAN flag for the selected
births (``--flag-column``, default ``ds_pred_missing`` from usbc10) and
the matching prediction probability column used for the coverage
filter (``--predictions-column``, default ``p_ds_lb_pred_01``). Point
both at a different model's columns (e.g. ``ds_pred_missing_02`` +
``p_ds_lb_pred_02`` for usbc11) to describe that model's selection.
Both columns must already exist on ``us_births``. Populate them first with
``scripts/fit_model.py --model-id <variant> --write-predictions``.

The default years are the training years of the registered models that write
the flag column. The quota behind the flag was set over those years.

Example
-------
    uv run python scripts/analyse_predicted.py --render
    uv run python scripts/analyse_predicted.py --render \\
        --flag-column ds_pred_missing_02 \\
        --predictions-column p_ds_lb_pred_02 \\
        --output-dir output/analyse_predicted_usbc11
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import dse_research_utils.environment.setup as setup
import matplotlib.pyplot as plt

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.file_io import write_json
from dspopulations_us_birth_certificates.models import MODELS
from dspopulations_us_birth_certificates.predicted_analyses import (
    CATEGORY_GROUPINGS,
    DEFAULT_FLAG_COLUMN,
    DEFAULT_PREDICTIONS_COLUMN,
    CategoryGrouping,
    load_category_counts,
    plot_stacked_proportions,
    save_category_summary,
)
from dspopulations_us_birth_certificates.reporting import (
    analysis_template,
    render_report,
    stage_template,
)


def training_years(flag_column: str) -> tuple[int, int] | None:
    """Return the years covered by the registered models that write a flag."""
    ranges = [
        model.year_range
        for model in MODELS.values()
        if model.missing_flag_column == flag_column
    ]
    if not ranges:
        return None
    return min(first for first, _ in ranges), max(last for _, last in ranges)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Compare maternal and child characteristics across recorded DS "
            "births, births that a classifier selected, and both together."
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
        default=None,
        metavar="YYYY-YYYY",
        help=(
            "First and last birth year. By default, the training years of the "
            "registered models that write --flag-column."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output/analyse_predicted/<timestamp>).",
    )
    p.add_argument(
        "--all-years",
        action="store_true",
        help=(
            "Count every birth in --years, not only those with a prediction. "
            "By default, `recorded` and `predicted` describe the same births."
        ),
    )
    p.add_argument(
        "--flag-column",
        default=DEFAULT_FLAG_COLUMN,
        help=(
            "DuckDB BOOLEAN column marking births the classifier selected. "
            "Default is the usbc10 family column; use "
            "`ds_pred_missing_02` for usbc11."
        ),
    )
    p.add_argument(
        "--predictions-column",
        default=DEFAULT_PREDICTIONS_COLUMN,
        help=(
            "DuckDB DOUBLE column holding the model's predicted "
            "probabilities — used for the prediction-coverage filter. "
            "Default is the usbc10 family column; use "
            "`p_ds_lb_pred_02` for usbc11."
        ),
    )
    p.add_argument(
        "--render",
        action="store_true",
        help=(
            "Invoke `quarto render` on the per-run index.qmd after generating "
            "artefacts. Without this flag the template is copied but not "
            "rendered. Requires `quarto` on PATH."
        ),
    )
    ns = p.parse_args(argv)
    ns.years = ns.years or training_years(ns.flag_column)
    if ns.years is None:
        p.error(f"no registered model writes {ns.flag_column}. Pass --years.")
    return ns


def _run_grouping(
    grouping: CategoryGrouping,
    *,
    duckdb_path: Path,
    start_year: int,
    end_year: int,
    restrict: bool,
    output_dir: Path,
    flag_column: str,
    predictions_column: str,
) -> None:
    cli_output.section(f"{grouping.variable}: load + plot")
    counts = load_category_counts(
        grouping,
        db_path=duckdb_path,
        start_year=start_year,
        end_year=end_year,
        restrict_to_prediction_coverage=restrict,
        flag_column=flag_column,
        predictions_column=predictions_column,
    )
    cli_output.info(
        f"recorded = {int(counts['recorded'].sum()):,}, "
        f"predicted = {int(counts['predicted'].sum()):,}, "
        f"rprime   = {int(counts['rprime'].sum()):,}"
    )

    title = (
        f"{grouping.title}: recorded vs. classifier-selected births  "
        f"({start_year}–{end_year})"
    )
    fig = plot_stacked_proportions(
        counts,
        title=title,
        legend_title=grouping.legend_title,
        colormap=grouping.colormap,
        save=True,
        output_dir=str(output_dir),
        file_name=f"{grouping.variable}_recorded_vs_predicted",
    )
    plt.close(fig)
    save_category_summary(counts, output_dir, variable=grouping.variable)
    cli_output.success(f"{grouping.variable}: plot + summary -> {output_dir}")


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()

    start_year, end_year = ns.years
    output_dir = ns.output_dir or (
        Path("output/analyse_predicted") / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    cli_output.section("analyse_predicted")
    cli_output.info(f"DuckDB: [blue]{ns.duckdb_path}[/blue]")
    cli_output.info(f"Output: [blue]{output_dir}[/blue]")
    cli_output.info(
        f"Flag column: [bold]{ns.flag_column}[/bold]; "
        f"predictions column: [bold]{ns.predictions_column}[/bold]"
    )
    cli_output.info(f"Years : {start_year}–{end_year}")

    write_json(
        {
            "duckdb_path": str(ns.duckdb_path),
            "start_year": start_year,
            "end_year": end_year,
            "restrict_to_prediction_coverage": not ns.all_years,
            "flag_column": ns.flag_column,
            "predictions_column": ns.predictions_column,
            "groupings": list(CATEGORY_GROUPINGS.keys()),
        },
        output_dir / "config.json",
    )

    for grouping in CATEGORY_GROUPINGS.values():
        _run_grouping(
            grouping,
            duckdb_path=ns.duckdb_path,
            start_year=start_year,
            end_year=end_year,
            restrict=not ns.all_years,
            output_dir=output_dir,
            flag_column=ns.flag_column,
            predictions_column=ns.predictions_column,
        )

    cli_output.section("Report template")
    qmd_path = stage_template(analysis_template("predicted"), output_dir)
    rendered = render_report(qmd_path, do_render=ns.render)

    cli_output.section("Done")
    cli_output.success(f"Artefacts in {output_dir}")
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
