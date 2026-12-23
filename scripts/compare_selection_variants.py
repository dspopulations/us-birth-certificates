"""Aggregate posterior summaries across selection-model variants.

Reads the variant fit directories (A/B/C/D) produced by
``scripts/fit_selection_model.py --spec full --profile reporting`` and
builds a side-by-side comparison CSV + forest-plot figure of the
headline posterior quantities:

- Total true DS livebirths over the fitted years (posterior mean + 89% ETI)
- Per-race ``eta_term_race`` and ``s_race`` posterior means + HPDIs/ETIs
- Per-race eta/s ridge correlation ``|r|`` between ``eta_term_race``
  and ``s_race`` (from each fit's ``tables/identifiability.csv``)

A material spread across variants on any row indicates prior-driven
decomposition for that quantity. Tight agreement is useful but is not,
by itself, proof that the decomposition is data-identified.

The fits must share one specification and one range of years. ``fits.csv``
records which fits were compared, with their profile and validation status.

Examples
--------
    # Default: pick the most recent variant run from each of
    # output/selection/{A,B,C,D}/full/ that has a usable fit
    python scripts/compare_selection_variants.py \\
        --output-dir output/selection/_compare_$(date +%Y%m%d-%H%M%S)

    # Explicit fit directories (e.g. specific runs, not the latest)
    python scripts/compare_selection_variants.py \\
        --fit-dirs output/selection/A/full/20260421-020000 \\
                   output/selection/B/full/20260421-030000 \\
                   output/selection/C/full/20260421-040000 \\
        --output-dir output/selection/_compare
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import dse_research_utils.environment.setup as setup
import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_csv
from dspopulations_us_birth_certificates.intervals import (
    interval_label,
    posterior_mean_eti,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.provenance import portable_path
from dspopulations_us_birth_certificates.selection import (
    AGE_LEVELS,
    RACE_LEVELS,
    inv_logit,
    latest_fit_dir,
)
from dspopulations_us_birth_certificates.selection.run_summaries import (
    read_json_object,
    validation_status,
)

VARIANTS: tuple[str, ...] = ("A", "B", "C", "D")


@dataclass
class CompareCliConfig:
    fit_dirs: dict[str, Path]  # variant letter -> fit dir
    output_dir: Path
    root: Path


def _latest_full_run(root: Path, variant: str) -> Path | None:
    """Return the most recent usable ``<root>/<variant>/full/<ts>/`` directory."""
    try:
        return latest_fit_dir(variant, root=root)
    except FileNotFoundError:
        return None


def _parse_args(argv: list[str] | None) -> CompareCliConfig:
    p = argparse.ArgumentParser(
        description=(
            "Side-by-side comparison of selection-model variants (A/B/C/D) "
            "from their saved fit directories."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--fit-dirs",
        nargs="+",
        type=Path,
        default=None,
        help=(
            "Explicit variant fit directories (one per variant). If omitted, "
            "the most recent usable run under <root>/{A,B,C,D}/full/ is "
            "used for whichever variants have one."
        ),
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Selection directory for discovery and comparison output; overrides --output-root.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root containing selection/ (default: DSPOP_OUTPUT_ROOT or output/).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write fits.csv, comparison.csv and comparison_forest.png.",
    )
    ns = p.parse_args(argv)
    if ns.root is None:
        ns.root = resolve_output_root(ns.output_root) / "selection"

    fit_dirs: dict[str, Path] = {}
    if ns.fit_dirs:
        # Pair each explicit dir to a variant by reading config.json.
        for fd in ns.fit_dirs:
            cfg_path = fd / "config.json"
            if not cfg_path.is_file():
                raise SystemExit(f"Missing config.json in {fd}")
            variant = json.loads(cfg_path.read_text()).get("variant")
            if variant not in VARIANTS:
                raise SystemExit(f"{fd}/config.json has unexpected variant={variant!r}")
            if variant in fit_dirs:
                raise SystemExit(
                    f"Two fits of variant {variant}: {fit_dirs[variant]} and {fd}"
                )
            fit_dirs[variant] = fd
    else:
        for v in VARIANTS:
            latest = _latest_full_run(ns.root, v)
            if latest is not None:
                fit_dirs[v] = latest
    if not fit_dirs:
        raise SystemExit("No variant fits found — pass --fit-dirs explicitly.")
    output_dir = ns.output_dir or (
        ns.root / f"_compare_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d-%H%M%S')}"
    )
    return CompareCliConfig(
        fit_dirs=fit_dirs,
        output_dir=output_dir,
        root=ns.root,
    )


def describe_fits(fit_dirs: dict[str, Path]) -> pd.DataFrame:
    """One row for each compared fit; stops if specification or years differ."""
    rows = []
    for variant, fit_dir in sorted(fit_dirs.items()):
        config = read_json_object(fit_dir / "config.json")
        first, last = config["year_range"]
        rows.append(
            {
                "variant": variant,
                "fit_dir": portable_path(fit_dir),
                "spec": config["spec"],
                "years": f"{first}-{last}",
                "profile": read_json_object(fit_dir / "run_config.json").get(
                    "name", "unknown"
                ),
                "validation_status": validation_status(fit_dir),
            }
        )
    fits = pd.DataFrame(rows)
    for column in ("spec", "years"):
        if fits[column].nunique() > 1:
            found = ", ".join(f"{r.variant}: {r[column]}" for _, r in fits.iterrows())
            raise SystemExit(f"The fits differ in {column} ({found}).")
    return fits


# --------------------------------------------------------------------------- #
# Per-fit extraction                                                           #
# --------------------------------------------------------------------------- #


def _load_fit_arrays(
    fit_dir: Path,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, float]:
    """Load one fit's posterior draws + cells needed for aggregation.

    Returns ``(arrays, cells, fpr)``. ``arrays`` holds ``p`` (``p_ds_lb``,
    draws by cells), ``theta_age`` (``theta_lb`` as a probability, draws by age
    bands) and ``p_rec`` (posterior mean ``p_recorded`` of each cell). A real
    fit has thousands of cells and draws, so each per-cell array of draws takes
    gigabytes. Only one is kept.
    """
    import xarray as xr

    cells = pd.read_parquet(fit_dir / "cells.parquet")
    fpr = float(
        json.loads((fit_dir / "config.json").read_text())["priors"][
            "false_positive_rate"
        ]
    )
    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        p_rec = post["p_recorded"].mean(("chain", "draw")).values
        theta = post["theta_lb_age"].values
        p = post["p_ds_lb"].values
    arrays = {
        "p": p.reshape(-1, p.shape[-1]),
        "theta_age": inv_logit(theta.reshape(-1, theta.shape[-1])),
        "p_rec": p_rec,
    }
    return arrays, cells, fpr


def _mean_ci(a: np.ndarray) -> dict[str, float]:
    """Posterior mean + project-standard ETI as a ``{mean, lo, hi}`` dict."""
    return posterior_mean_eti(a)


def _scalar_aggregates(
    arrays: dict[str, np.ndarray], cells: pd.DataFrame, fpr: float
) -> dict[str, dict[str, float]]:
    """Total true DS, eta, reduction, and s - posterior mean + 89% ETI."""
    p, theta_age = arrays["p"], arrays["theta_age"]
    N = cells["N_cell"].to_numpy(dtype=float)
    R = cells["R_cell"].to_numpy(dtype=float)

    total = p @ N
    births_by_age = np.bincount(
        cells["age_idx"].to_numpy(), weights=N, minlength=theta_age.shape[1]
    )
    natural = theta_age @ births_by_age
    eta = total / natural
    fp = fpr * (N.sum() - total)
    agg_s = (R.sum() - fp) / total

    return {
        "total_true": _mean_ci(total),
        "agg_eta": _mean_ci(eta),
        "reduction": _mean_ci(1.0 - eta),
        "agg_s": _mean_ci(agg_s),
    }


def _age_decomposition(
    arrays: dict[str, np.ndarray], cells: pd.DataFrame, fpr: float
) -> pd.DataFrame:
    """Per-maternal-age posterior-predictive table.

    ``obs_rate`` vs ``pred_rate`` (close = the model fits that band),
    N-weighted ``eta``/``reduction``, and implied ``s``.
    """
    N = cells["N_cell"].to_numpy(dtype=float)
    R = cells["R_cell"].to_numpy(dtype=float)
    age = cells["age_idx"].to_numpy()

    p_mean = arrays["p"].mean(axis=0)
    theta_mean = arrays["theta_age"].mean(axis=0)
    p_rec_mean = arrays["p_rec"]

    rows: list[dict] = []
    for a in range(len(AGE_LEVELS)):
        m = age == a
        if not m.any():
            continue
        Na = float(N[m].sum())
        Ra = float(R[m].sum())
        true_ct = float((p_mean[m] * N[m]).sum())
        tlb = float(theta_mean[a])
        fp_a = fpr * float(((1.0 - p_mean[m]) * N[m]).sum())
        rows.append(
            {
                "age": AGE_LEVELS[a],
                "N_frac": Na / float(N.sum()),
                "R": int(Ra),
                "obs_rate": Ra / Na,
                "pred_rate": float((p_rec_mean[m] * N[m]).sum()) / Na,
                "theta_lb": tlb,
                "eta": true_ct / (tlb * Na),
                "reduction": 1.0 - true_ct / (tlb * Na),
                "s": (Ra - fp_a) / true_ct,
            }
        )
    return pd.DataFrame(rows)


def _extract_aggregates(
    fit_dir: Path,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Posterior aggregates + per-age decomposition from one idata load.

    Returns ``(aggregates, age_df)``. ``aggregates`` maps ``total_true`` /
    ``agg_eta`` / ``reduction`` / ``agg_s`` to ``{mean, lo, hi}`` (89% ETI).
    ``age_df`` is the per-maternal-age decomposition used as an age
    posterior-predictive check: ``obs_rate`` vs ``pred_rate`` (close = the
    model fits that band), N-weighted ``eta``/``reduction``, and implied ``s``.
    """
    arrays, cells, fpr = _load_fit_arrays(fit_dir)
    aggregates = _scalar_aggregates(arrays, cells, fpr)
    age_df = _age_decomposition(arrays, cells, fpr)
    return aggregates, age_df


def _hdi_columns(summary: pd.DataFrame) -> tuple[str, str] | None:
    """Return lower/upper ArviZ HDI columns, regardless of interval probability."""
    hdi_cols: list[tuple[float, str]] = []
    lower_col: str | None = None
    upper_col: str | None = None
    for col in summary.columns:
        if col.startswith("hdi") and col.endswith("_lb"):
            lower_col = col
            continue
        if col.startswith("hdi") and col.endswith("_ub"):
            upper_col = col
            continue
        if not col.startswith("hdi_") or not col.endswith("%"):
            continue
        try:
            pct = float(col.removeprefix("hdi_").removesuffix("%"))
        except ValueError:
            continue
        hdi_cols.append((pct, col))
    if lower_col is not None and upper_col is not None:
        return lower_col, upper_col
    if len(hdi_cols) < 2:
        return None
    hdi_cols = sorted(hdi_cols)
    return hdi_cols[0][1], hdi_cols[-1][1]


def _extract_summary_rows(summary: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Pull mean + HPDI columns for rows matching a name prefix."""
    rows = summary[summary.index.str.startswith(prefix)].copy()
    rows.index = rows.index.str.extract(r"\[(\d+)\]", expand=False).astype(int)
    rows = rows.sort_index()
    keep = {}
    if "mean" in rows.columns:
        keep["mean"] = rows["mean"]
    hdi_cols = _hdi_columns(rows)
    if hdi_cols is not None:
        lo_col, hi_col = hdi_cols
        keep["lo"] = rows[lo_col]
        keep["hi"] = rows[hi_col]
    return pd.DataFrame(keep)


def _load_identifiability(fit_dir: Path) -> pd.DataFrame:
    path = fit_dir / "tables" / "identifiability.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Aggregation                                                                  #
# --------------------------------------------------------------------------- #


def build_comparison(
    fit_dirs: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the variant comparison: a long-format metric frame + per-age table.

    Returns ``(comparison, age_decomposition)``.

    ``comparison`` columns: ``variant``, ``metric``, ``level``, ``mean``,
    ``lo``, ``hi``. ``metric`` ∈ {``total_true``, ``agg_eta``, ``reduction``,
    ``agg_s``, ``eta_term_race``, ``s_race``, ``eta_s_corr_abs``};
    ``level`` is the race label (where applicable) or "(all)" for scalars.

    ``age_decomposition`` is the per-maternal-age posterior-predictive table
    (one block per variant): observed vs predicted recorded-DS rate, the
    N-weighted ``eta``/``reduction``, and implied ``s``.
    """
    rows: list[dict] = []
    age_frames: list[pd.DataFrame] = []
    for variant, fit_dir in sorted(fit_dirs.items()):
        cli_output.info(f"Variant {variant}: reading {fit_dir}")

        # Aggregates: total true DS, eta, reduction, s (+89% ETI) + per-age table.
        aggregates, age_df = _extract_aggregates(fit_dir)
        for metric, vals in aggregates.items():
            rows.append(
                {"variant": variant, "metric": metric, "level": "(all)", **vals}
            )
        age_df.insert(0, "variant", variant)
        age_frames.append(age_df)

        # Per-race eta_term_race, s_race from summary.csv.
        summary_path = fit_dir / "summary.csv"
        if summary_path.is_file():
            summary = pd.read_csv(summary_path, index_col=0)
            for metric, prefix in (
                ("eta_term_race", "eta_term_race["),
                ("s_race", "s_race["),
            ):
                df = _extract_summary_rows(summary, prefix)
                for label, row in df.iterrows():
                    # pandas types index labels as Hashable; these are race indices.
                    idx = int(label)  # ty: ignore[invalid-argument-type]
                    rows.append(
                        {
                            "variant": variant,
                            "metric": metric,
                            "level": (
                                RACE_LEVELS[idx]
                                if idx < len(RACE_LEVELS)
                                else f"race_{idx}"
                            ),
                            **row.to_dict(),
                        }
                    )

        # Eta/s ridge-correlation |r| per race. Under anchored s, this is
        # not a stand-alone identification metric.
        ident = _load_identifiability(fit_dir)
        for _, r in ident.iterrows():
            rows.append(
                {
                    "variant": variant,
                    "metric": "eta_s_corr_abs",
                    "level": r.get("race", f"race_{int(r['race_idx'])}"),
                    "mean": float(r["abs_correlation"]),
                    "lo": float("nan"),
                    "hi": float("nan"),
                }
            )

    age_decomp = (
        pd.concat(age_frames, ignore_index=True) if age_frames else pd.DataFrame()
    )
    return pd.DataFrame(rows), age_decomp


# --------------------------------------------------------------------------- #
# Forest-plot figure                                                           #
# --------------------------------------------------------------------------- #


def render_forest(comparison: pd.DataFrame, output_path: Path) -> None:
    """Forest plot of the per-race eta_term_race and s_race posteriors."""
    import dse_research_utils.plot.styles as plot_styles
    import matplotlib.pyplot as plt

    from dspopulations_us_birth_certificates.plot_colours import VARIANT_COLOURS

    variants = sorted(comparison["variant"].unique())
    fig, axes = plt.subplots(1, 2, figsize=plot_styles.FIGSIZE_XL, sharey=True)
    for ax, metric, title in zip(
        axes,
        ("eta_term_race", "s_race"),
        (r"$\eta_\mathrm{term}$ race effect", "s race effect"),
        strict=True,
    ):
        sub = comparison[comparison["metric"] == metric]
        levels = list(sub["level"].unique())
        y = np.arange(len(levels))
        for i, v in enumerate(variants):
            ssub = sub[sub["variant"] == v].set_index("level").reindex(levels)
            offset = (i - (len(variants) - 1) / 2) * 0.15
            ax.errorbar(
                ssub["mean"].values,
                y + offset,
                xerr=[
                    (ssub["mean"] - ssub["lo"]).values,
                    (ssub["hi"] - ssub["mean"]).values,
                ],
                fmt="o",
                color=VARIANT_COLOURS[v],
                ecolor=plot_styles.TEXT_COLOUR,
                capsize=2,
                label=f"Variant {v}",
            )
        ax.axvline(0, color=plot_styles.TEXT_COLOUR, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(levels)
        ax.set_xlabel(title)
    axes[0].set_title("Termination race effects across variants")
    axes[1].set_title("BC sensitivity race effects across variants")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path.with_suffix(".png"),
        dpi=plot_styles.DPI_FILE,
        bbox_inches="tight",
    )
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI main                                                                     #
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    cli = _parse_args(argv)
    setup.init_script()

    cli_output.banner(
        "compare_selection_variants",
        f"root={cli.root}",
    )
    cli_output.section("Variants")
    fits = describe_fits(cli.fit_dirs)
    write_csv(fits, cli.output_dir / "fits.csv")
    cli_output.print_kv(
        "Fits",
        [
            (
                fit["variant"],
                f"{fit['fit_dir']} (years {fit['years']}, spec {fit['spec']}, "
                f"profile {fit['profile']}, validation {fit['validation_status']})",
            )
            for _, fit in fits.iterrows()
        ],
    )

    cli_output.section("Build comparison")
    comparison, age_decomp = build_comparison(cli.fit_dirs)
    csv_path = cli.output_dir / "comparison.csv"
    write_csv(comparison, csv_path)
    cli_output.success(f"comparison.csv -> {csv_path}")
    if not age_decomp.empty:
        age_path = cli.output_dir / "age_decomposition.csv"
        write_csv(age_decomp, age_path)
        cli_output.success(f"age_decomposition.csv -> {age_path}")

    cli_output.section("Render forest plot")
    try:
        render_forest(comparison, cli.output_dir / "comparison_forest")
        cli_output.success(f"comparison_forest.png/.svg -> {cli.output_dir}")
    except Exception as exc:  # noqa: BLE001
        cli_output.warning(f"Forest plot failed: {type(exc).__name__}: {exc}")

    cli_output.section("Headline")
    totals = comparison[comparison["metric"] == "total_true"].set_index("variant")
    cli_output.print_kv(
        f"Total true DS livebirths (posterior mean [{interval_label()} ETI])",
        [
            (v, f"{r['mean']:,.0f}  [{r['lo']:,.0f}, {r['hi']:,.0f}]")
            for v, r in totals.iterrows()
        ],
    )
    red = comparison[comparison["metric"] == "reduction"].set_index("variant")
    s_agg = comparison[comparison["metric"] == "agg_s"].set_index("variant")
    cli_output.print_kv(
        f"Elective-termination reduction (1 - eta) [{interval_label()} ETI]",
        [
            (v, f"{r['mean']:.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]")
            for v, r in red.iterrows()
        ],
    )
    cli_output.print_kv(
        f"Aggregate BC sensitivity s [{interval_label()} ETI]",
        [
            (v, f"{r['mean']:.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]")
            for v, r in s_agg.iterrows()
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
