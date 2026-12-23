"""Render posterior diagnostics for a fitted selection-model run.

Given a fit directory (containing ``idata.nc`` + ``cells.parquet``) or
explicit ``--idata`` / ``--cells`` paths, this script calls
:func:`dspopulations_us_birth_certificates.selection.render.render_all`
to produce the diagnostic figures plus their CSV companions.

The shared rendering loop lives in ``selection.render`` so the fit CLI
can call the same code path inline after NUTS.

Examples
--------
    python scripts/render_selection_diagnostics.py \\
        --fit-dir output/selection/C/full/20260420-094500

    python scripts/render_selection_diagnostics.py \\
        --idata output/selection/C/full/20260420-094500/idata.nc \\
        --cells output/selection/C/full/20260420-094500/cells.parquet \\
        --out-dir docs/figures/variantC
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import dse_research_utils.environment.setup as setup
import pandas as pd

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_ETI_PROB,
    eti_quantiles,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection import diagnostics
from dspopulations_us_birth_certificates.selection.io import save_summary
from dspopulations_us_birth_certificates.selection.render import (
    DEFAULT_STRATA,
    RenderOptions,
    render_all,
)
from dspopulations_us_birth_certificates.selection.run_summaries import (
    validation_status,
)


@dataclass
class RenderCliConfig:
    idata_path: Path
    cells_path: Path
    out_dir: Path
    config_path: Path | None
    cchd_target: float
    hdi_prob: float
    strata: tuple[str, ...]


def _load_config(config_path: Path | None) -> dict:
    """Read an optional fit config, warning and continuing if it is malformed."""
    if config_path is None:
        return {}
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        cli_output.warning(f"Could not parse {config_path}: {exc}")
        return {}
    if not isinstance(config, dict):
        cli_output.warning(f"Ignoring non-object config at {config_path}")
        return {}
    return config


def _summary_has_interval(summary: pd.DataFrame, hdi_prob: float) -> bool:
    """Whether a cached ArviZ summary appears to use the requested HPDI width."""
    pct = interval_percent(hdi_prob)
    if {f"hdi{pct}_lb", f"hdi{pct}_ub"}.issubset(summary.columns):
        return True
    lo_q, hi_q = eti_quantiles(hdi_prob)
    lo_pct = f"{lo_q * 100:g}"
    hi_pct = f"{hi_q * 100:g}"
    return {f"hdi_{lo_pct}%", f"hdi_{hi_pct}%"}.issubset(summary.columns)


def _fit_summary(cli: RenderCliConfig, idata) -> pd.DataFrame:
    """The fit's own summary, or a new one written to ``out_dir``.

    A summary in ``out_dir`` may describe other draws, so only the file beside
    ``idata.nc`` is read. A new summary leaves out the per-cell variables, which
    are slow to summarise and follow from the parameters.
    """
    saved = cli.idata_path.with_name("summary.csv")
    if saved.is_file():
        summary = pd.read_csv(saved, index_col=0)
        if _summary_has_interval(summary, cli.hdi_prob):
            cli_output.info(f"Loaded the fit's summary from {saved}")
            return summary
    cli_output.info("Computing the posterior summary...")
    names = tuple(
        str(name)
        for name, values in idata.posterior.data_vars.items()
        if "cell" not in values.dims
    )
    summary = diagnostics.summary_table(idata, var_names=names, hdi_prob=cli.hdi_prob)
    save_summary(summary, cli.out_dir)
    return summary


def _parse_args(argv: list[str] | None) -> RenderCliConfig:
    p = argparse.ArgumentParser(
        description="Render posterior diagnostics for a selection-model fit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--fit-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing idata.nc and cells.parquet. If set, "
            "--idata / --cells / --out-dir default from it."
        ),
    )
    p.add_argument("--idata", type=Path, default=None)
    p.add_argument("--cells", type=Path, default=None)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write plots/ and tables/ subdirectories into.",
    )
    p.add_argument(
        "--cchd-target",
        type=float,
        default=0.225,
        help="EUROCAT-published CCHD prevalence for the consistency plot.",
    )
    p.add_argument(
        "--hdi-prob",
        type=float,
        default=DEFAULT_ETI_PROB,
        help="Credible-interval width for HPDI summaries and ETI plot bands.",
    )
    p.add_argument(
        "--strata",
        nargs="+",
        default=list(DEFAULT_STRATA),
        help="Cell columns to use as strata for the PPC panel plots.",
    )
    ns = p.parse_args(argv)

    fit_dir = ns.fit_dir
    idata = ns.idata or (fit_dir / "idata.nc" if fit_dir else None)
    cells = ns.cells or (fit_dir / "cells.parquet" if fit_dir else None)
    out_dir = ns.out_dir or fit_dir
    config_path = fit_dir / "config.json" if fit_dir else None
    if config_path is None and idata is not None:
        sibling_config = idata.parent / "config.json"
        config_path = sibling_config if sibling_config.is_file() else None
    if config_path is not None and not config_path.is_file():
        config_path = None

    if idata is None or cells is None or out_dir is None:
        raise SystemExit(
            "Specify either --fit-dir or (--idata AND --cells AND --out-dir)."
        )
    if not idata.exists():
        raise SystemExit(f"idata not found: {idata}")
    if not cells.exists():
        raise SystemExit(f"cells not found: {cells}")

    return RenderCliConfig(
        idata_path=idata,
        cells_path=cells,
        out_dir=out_dir,
        config_path=config_path,
        cchd_target=ns.cchd_target,
        hdi_prob=ns.hdi_prob,
        strata=tuple(ns.strata),
    )


def main(argv: list[str] | None = None) -> int:
    cli = _parse_args(argv)
    setup.init_script()

    cli_output.banner(
        "render_selection_diagnostics",
        f"{cli.idata_path.name} + {cli.cells_path.name}",
    )

    cli_output.section("Inputs")
    import arviz as az

    idata = az.from_netcdf(str(cli.idata_path))
    cells = pd.read_parquet(cli.cells_path)
    config = _load_config(cli.config_path)
    year_range = config.get("year_range")
    parsed_year_range = (
        (int(year_range[0]), int(year_range[1]))
        if isinstance(year_range, (list, tuple)) and len(year_range) == 2
        else None
    )
    cli_output.print_kv(
        "Paths & settings",
        [
            ("idata", cli.idata_path),
            ("cells", cli.cells_path),
            ("out_dir", cli.out_dir),
            ("config", cli.config_path or "(none)"),
            ("validation", validation_status(cli.idata_path.parent)),
            ("n_cells", len(cells)),
            ("cchd_target", cli.cchd_target),
            ("hdi_prob", cli.hdi_prob),
            ("strata", list(cli.strata)),
        ],
    )

    cli_output.section("Diagnostics")
    render_all(
        idata,
        cells,
        cli.out_dir,
        options=RenderOptions(
            cchd_target=cli.cchd_target,
            hdi_prob=cli.hdi_prob,
            strata=cli.strata,
            priors_config=config.get("priors"),
            year_range=parsed_year_range,
        ),
    )

    cli_output.section("Convergence")
    summary = _fit_summary(cli, idata)
    health = diagnostics.convergence_health(summary)
    cli_output.info(
        f"max Rhat=[bold]{health['max_rhat']:.4f}[/bold] "
        f"(target <{health['rhat_threshold']}), "
        f"min ESS=[bold]{health['min_ess']:.0f}[/bold] "
        f"(target >={health['ess_threshold']:.0f})"
    )
    if health["all_ok"]:
        cli_output.success("Convergence checks passed.")
    else:
        cli_output.warning("Convergence flags — inspect summary.csv.")

    cli_output.section("Done")
    cli_output.info(f"plots -> [blue]{cli.out_dir / 'plots'}[/blue]")
    cli_output.info(f"tables -> [blue]{cli.out_dir / 'tables'}[/blue]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
