"""Fit the three-stage Bayesian selection model.

Thin CLI over ``dspopulations_us_birth_certificates.selection``. Given a
variant (A/B/C/D), spec (theta_only / theta_s / single_eta / full), and
run profile, this script:

    1. Aggregates ``us_births`` into selection cells via
       ``selection.prepare_cells``.
    2. Builds the PyMC model via ``selection.build_model``.
    3. Runs prior-predictive + NUTS + posterior-predictive sampling
       via ``selection.sample``.
    4. Checks every free parameter, the reported totals and the sampler
       diagnostics, and records the result in ``validation.json``.
    5. Writes ``idata.nc``, ``cells.parquet``, ``config.json``,
       ``run_config.json``, ``summary.csv``, diagnostic plots/tables,
       and copies the Quarto template at
       ``docs/models/selection/index.qmd`` into the run directory.

The exit status is 2 when the numerical checks fail. The fit is kept, but
``selection.latest_fit_dir`` does not select it. A pass is numerical only. It
does not validate the priors or the decomposition.

Profiles
--------
- ``dev``     , 1000 tune + 1000 draws × 2 chains, target_accept=0.9,
                 nutpie. Development settings; inspect sampling diagnostics.
- ``reporting``,  1500 tune + 1500 draws × 4 chains, target_accept=0.95,
                 nutpie. More sampling effort; diagnostics still need review.

Examples
--------
    python scripts/fit_selection_model.py --variant C --spec theta_only \\
        --profile dev

    python scripts/fit_selection_model.py --variant C --spec full \\
        --profile reporting --render

AI-assisted documentation revision by Codex (GPT-6).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import dse_research_utils.environment.setup as setup
import dse_research_utils.metadata.packages as package_metadata
import duckdb
import numpy as np

from dspopulations_us_birth_certificates import PACKAGE_LIST, cli_output
from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.models import MODELS
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.reporting import (
    model_template,
    render_report,
    stage_template,
)
from dspopulations_us_birth_certificates.selection import (
    MODEL_ID,
    SPECS,
    VARIANTS,
    FitContext,
    SelectionModelConfig,
    build_model,
    prepare_cells,
    preset_names,
    sample,
    save_artefacts,
    save_summary,
    selection_run_config,
    summarise_cells,
)
from dspopulations_us_birth_certificates.selection.config import (
    SelectionRunConfigName,
    Variant,
)
from dspopulations_us_birth_certificates.selection.fit_validation import (
    validate_or_record_failure,
    write_validation,
)
from dspopulations_us_birth_certificates.selection.model import (
    Spec,
    year_slice_for_anchor,
)
from dspopulations_us_birth_certificates.selection.render import (
    DEFAULT_STRATA,
    RenderOptions,
    render_all,
)
from dspopulations_us_birth_certificates.selection.sensitivity import (
    add_headline_quantities,
)

# Reported quantities to check beside the free parameters.
FOCAL_NAMES = ("s_race", "expected_ds_count_year", "expected_ds_count_total")

# Variant D fits a GB-bias-corrected DS total against the calibrated expected
# DS count (recorded + summed predicted probability over unrecorded) from the
# C-only, demographically-blind USBC11_M1_CN model — see
# variant_D_recording_off's docstring. Sourced from the model registry rather
# than a bare column-name literal so a rename there can't silently diverge.
VARIANT_D_PREDICTIONS_MODEL_ID = "usbc11_m1_cn"


@dataclass
class FitSelectionCliConfig:
    variant: Variant
    spec: Spec
    profile: SelectionRunConfigName
    start_year: int
    end_year: int
    random_seed: int
    duckdb_path: Path
    output_dir: Path
    prior_only: bool
    render: bool
    anchor_margin: bool = False
    degraaf_tail: bool = False
    overrides: dict[str, Any] = field(default_factory=dict)


def parse_args(argv: list[str] | None = None) -> FitSelectionCliConfig:
    p = argparse.ArgumentParser(
        description="Fit the three-stage Bayesian selection model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--variant",
        required=True,
        choices=sorted(VARIANTS),
        help=f"Prior-sensitivity variant ({'/'.join(sorted(VARIANTS))}).",
    )
    p.add_argument(
        "--spec",
        default="full",
        choices=list(SPECS),
        help="Staged spec to fit.",
    )
    p.add_argument(
        "--profile",
        default="dev",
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
    p.add_argument("--random-seed", type=int, default=47)
    p.add_argument(
        "--duckdb-path",
        type=Path,
        default=Path("data/us_births.db"),
        help="Path to the DuckDB database.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Exact run directory; overrides --output-root and DSPOP_OUTPUT_ROOT.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root containing selection/ (default: DSPOP_OUTPUT_ROOT or output/).",
    )
    p.add_argument(
        "--prior-only",
        action="store_true",
        help="Run prior-predictive only; skip NUTS + posterior predictive.",
    )
    p.add_argument("--draws", type=int, default=None)
    p.add_argument("--tune", type=int, default=None)
    p.add_argument("--chains", type=int, default=None)
    p.add_argument("--target-accept", type=float, default=None)
    p.add_argument("--prior-predictive-samples", type=int, default=None)
    p.add_argument(
        "--anchor-margin",
        action="store_true",
        help=(
            "Enable the FULL-MARGIN de Graaf anchor: tie the model's N-weighted marginal "
            "p_ds_lb per race×year to de Graaf surveillance prevalence "
            "(selection.recording_anchor.PREV_RACE_YEAR). Pins eta's race×year level so the "
            "literature termination/detection priors cannot drag the total below "
            "surveillance. Ignored for variant D."
        ),
    )
    p.add_argument(
        "--degraaf-tail",
        action="store_true",
        help=(
            "Sensitivity scenario (implies --anchor-margin): replace the 2020-2024 "
            "full-margin prevalence target for the five named de Graaf races with his "
            "column-I regression fill (selection.degraaf_tail.DEGRAAF_TAIL_PREV); "
            "2016-2019 and all sigmas keep the production anchor. Brackets the post-2020 "
            "NIPS-era imputation uncertainty. Ignored for variant D."
        ),
    )
    p.add_argument(
        "--render",
        action="store_true",
        help=(
            "After the fit, render the Quarto template at "
            "docs/models/selection/index.qmd against the run's output "
            "directory. Requires ``quarto`` on PATH."
        ),
    )

    ns = p.parse_args(argv)
    start_year, end_year = ns.years
    out_dir = ns.output_dir or (
        resolve_output_root(ns.output_root)
        / "selection"
        / ns.variant
        / ns.spec
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    overrides = {
        k: v
        for k, v in {
            "draws": ns.draws,
            "tune": ns.tune,
            "chains": ns.chains,
            "target_accept": ns.target_accept,
            "prior_predictive_samples": ns.prior_predictive_samples,
        }.items()
        if v is not None
    }
    return FitSelectionCliConfig(
        variant=ns.variant,
        spec=ns.spec,
        profile=ns.profile,
        start_year=start_year,
        end_year=end_year,
        random_seed=ns.random_seed,
        duckdb_path=ns.duckdb_path,
        output_dir=out_dir,
        prior_only=ns.prior_only,
        render=ns.render,
        anchor_margin=ns.anchor_margin or ns.degraaf_tail,
        degraaf_tail=ns.degraaf_tail,
        overrides=overrides,
    )


def _build_run_config(cli: FitSelectionCliConfig):
    base = selection_run_config(cli.profile, random_seed=cli.random_seed)
    if not cli.overrides:
        return base
    return replace(base, **cli.overrides)


def _resolve_prev_margin(
    cli: FitSelectionCliConfig, n_year: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build the full-margin de Graaf anchor when requested; ``None`` for variant D."""
    if not cli.anchor_margin or cli.variant == "D":
        return None
    from dspopulations_us_birth_certificates.selection.recording_anchor import (
        PREV_RACE_YEAR,
        PREV_RACE_YEAR_SIGMA,
    )

    target = PREV_RACE_YEAR
    if cli.degraaf_tail:
        from dspopulations_us_birth_certificates.selection.degraaf_tail import (
            apply_degraaf_tail,
        )

        target = apply_degraaf_tail(PREV_RACE_YEAR)
        cli_output.info(
            "full-margin de Graaf prevalence anchor: [bold]ON[/bold] "
            "(Gert col-I tail 2020-2024 sensitivity)"
        )
    else:
        cli_output.info("full-margin de Graaf prevalence anchor: [bold]ON[/bold]")
    year_slice = year_slice_for_anchor(cli.start_year, n_year)
    return target[:, year_slice], PREV_RACE_YEAR_SIGMA[:, year_slice]


def main(argv: list[str] | None = None) -> int:
    cli = parse_args(argv)
    setup.init_script()
    np.random.seed(cli.random_seed)
    cli.output_dir.mkdir(parents=True, exist_ok=True)

    cli_output.banner(
        "fit_selection_model",
        f"variant={cli.variant}  spec={cli.spec}  profile={cli.profile}",
    )

    cli_output.section("Environment")
    package_metadata.report_package_versions(list(PACKAGE_LIST))

    cli_output.section("Run configuration")
    run_config = _build_run_config(cli)
    cli_output.info(
        f"years=[bold]{cli.start_year}-{cli.end_year}[/bold], "
        f"draws=[bold]{run_config.draws}[/bold], "
        f"tune=[bold]{run_config.tune}[/bold], "
        f"chains=[bold]{run_config.chains}[/bold], "
        f"target_accept=[bold]{run_config.target_accept}[/bold], "
        f"sampler=[bold]{run_config.nuts_sampler}[/bold]"
    )
    cli_output.info(f"output_dir=[blue]{cli.output_dir}[/blue]")

    cli_output.section("Load cells")
    predictions_col = (
        MODELS[VARIANT_D_PREDICTIONS_MODEL_ID].predictions_column
        if cli.variant == "D"
        else None
    )
    con = duckdb.connect(str(cli.duckdb_path), read_only=True)
    try:
        cells = prepare_cells(
            con,
            year_range=(cli.start_year, cli.end_year),
            predictions_column=predictions_col,
        )
    finally:
        con.close()
    summary = summarise_cells(cells)
    cli_output.print_kv(
        "Cells",
        [
            ("n_cells", summary["n_cells"]),
            ("n_total (livebirths)", f"{summary['n_total']:,}"),
            ("r_total (recorded DS)", f"{summary['r_total']:,}"),
            ("recorded_rate", f"{summary['recorded_rate']:.2e}"),
            ("year_range", summary.get("year_range")),
        ],
    )

    cli_output.section("Build model")
    priors = VARIANTS[cli.variant]()
    n_year = cells.attrs["n_year"]
    prev_margin = _resolve_prev_margin(cli, n_year)
    model = build_model(
        cells,
        priors,
        spec=cli.spec,
        n_year=n_year,
        start_year=cli.start_year,
        prev_margin=prev_margin,
    )
    add_headline_quantities(model, cells)

    write_validation(cli.output_dir, {"status": "sampling", "scope": "not_validated"})
    cli_output.section("Sample")
    idata = sample(model, config=run_config, prior_only=cli.prior_only)
    validation: dict = {"status": "prior_only", "scope": "not_validated"}
    az_summary = None
    if not cli.prior_only:
        az_summary, validation = validate_or_record_failure(
            idata, model, focal_names=FOCAL_NAMES
        )

    cli_output.section("Save artefacts")
    model_config = SelectionModelConfig.from_priors(
        variant=cli.variant,
        spec=cli.spec,
        year_range=(cli.start_year, cli.end_year),
        priors_obj=priors,
        notes=f"profile={cli.profile}",
    )
    context = FitContext(
        config=model_config,
        run_config=run_config,
        output_dir=cli.output_dir,
        cells=cells,
        model=model,
        idata=idata,
        metrics={"validation_status": validation["status"]},
    )
    save_artefacts(context, cli.output_dir)
    write_validation(cli.output_dir, validation)
    cli_output.success(f"idata.nc, cells.parquet, config.json -> {cli.output_dir}")

    qmd_path = stage_template(model_template(MODEL_ID), cli.output_dir)

    if cli.prior_only:
        cli_output.info("Prior-only run — skipping posterior summary / diagnostics.")
        return 0

    cli_output.section("Posterior summary")
    if az_summary is None:
        cli_output.warning(
            "Diagnostic calculation failed; raw artefacts retained. See validation.json."
        )
        return 2
    save_summary(az_summary, cli.output_dir)
    health = validation["convergence"]
    cli_output.info(
        f"max Rhat=[bold]{health['max_rhat']:.4f}[/bold] "
        f"(target <{health['rhat_threshold']}), "
        f"min ESS=[bold]{health['min_ess']:.0f}[/bold] "
        f"(target >={health['ess_threshold']:.0f}), "
        f"divergences=[bold]{validation['divergences']}[/bold]"
    )
    if validation["status"] == "passed":
        cli_output.success(
            "Numerical validation passed; scientific assumptions remain conditional."
        )
    else:
        cli_output.warning("UNVALIDATED FIT: " + "; ".join(validation["failures"]))

    cli_output.section("Diagnostics")
    render_all(
        idata,
        cells,
        cli.output_dir,
        options=RenderOptions(
            strata=DEFAULT_STRATA,
            priors_config=model_config.priors,
            year_range=(cli.start_year, cli.end_year),
        ),
    )

    rendered = render_report(qmd_path, do_render=cli.render)

    cli_output.section("Done")
    if validation["status"] != "passed":
        return 2
    return 0 if rendered else 1


if __name__ == "__main__":
    sys.exit(main())
