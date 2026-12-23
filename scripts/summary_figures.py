"""Render the figures used in the plain-language summary.

Uses saved reporting fits (variants C and B). Inspect their validation before
using these figures. Produces a PNG, an SVG and a CSV for each figure, except
that figure 3 has no SVG:

  1. ascertainment_funnel   -- baseline -> expected (C/B range) -> recorded.
  2. age_termination_reduction -- modelled share of baseline livebirths reduced,
     by maternal-age band (C, B).
  3. ds_rate_by_ethnicity   -- recorded vs expected DS livebirth rate /10k.
  4. education_termination_gradient -- eta_term_edu posterior (mean + 89% ETI) vs prior.

The C/B range compares posterior means under two prior configurations. It is
neither a credible interval nor an exhaustive sensitivity bound.

The files go to ``figures/`` below the output root. The figures in
``notes/figures/`` are dated evidence, so copy a new one there on purpose only.

Usage:
    uv run python scripts/summary_figures.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles

from dspopulations_us_birth_certificates.intervals import equal_tail_interval
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    ESTIMATED_COLOUR,
    NATURAL_COLOUR,
    POSTERIOR_COLOUR,
    RECORDED_COLOUR,
    VARIANT_COLOURS,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import (
    AGE_LEVELS,
    EDU_LEVELS,
    RACE_LEVELS,
    inv_logit,
    latest_fit_dir,
)

# Short ethnicity labels for axis ticks.
RACE_SHORT_BY_LEVEL = {
    "NH White": "White",
    "NH Black": "Black",
    "NH AIAN": "AIAN",
    "NH Asian/Pacific Islander": "Asian/PI",
    "Hispanic": "Hispanic",
    "Unknown": "Unknown",
    "NH Multi-race": "Multi-race",
}
missing_race_labels = set(RACE_LEVELS) - set(RACE_SHORT_BY_LEVEL)
if missing_race_labels:
    raise ValueError(f"Missing short race labels: {sorted(missing_race_labels)!r}")
RACE_SHORT = [RACE_SHORT_BY_LEVEL[level] for level in RACE_LEVELS]


def load_variant(variant: str) -> dict:
    """Posterior means from saved draws, without asserting fit validation."""
    fit_dir = latest_fit_dir(variant)
    cells = pd.read_parquet(fit_dir / "cells.parquet")
    n = cells["N_cell"].to_numpy(float)
    r = cells["R_cell"].to_numpy(float)
    race = cells["race_idx"].to_numpy()
    age = cells["age_idx"].to_numpy()
    with open(fit_dir / "config.json") as fh:
        config = json.load(fh)
    fpr = float(config["priors"]["false_positive_rate"])

    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        p_draws = post["p_ds_lb"].values.reshape(-1, len(cells))
        p = p_draws.mean(0)
        theta = inv_logit(post["theta_lb_age"].values.reshape(-1, len(AGE_LEVELS)))
        ete = post["eta_term_edu"].values.reshape(-1, len(EDU_LEVELS))
        ete_lo, ete_hi = equal_tail_interval(ete, axis=0)

    theta_cell = theta[:, age]
    # Per maternal-age termination reduction (1 - eta).
    age_red = np.array(
        [
            1.0
            - (
                (p_draws[:, age == a] * n[age == a]).sum(axis=1)
                / (theta_cell[:, age == a] * n[age == a]).sum(axis=1)
            ).mean()
            for a in range(len(AGE_LEVELS))
        ]
    )
    # Per ethnicity recorded / expected rate per 10k. Keep existing CSV names.
    race_births = np.array([n[race == j].sum() for j in range(len(RACE_LEVELS))])
    race_recorded = np.array([r[race == j].sum() for j in range(len(RACE_LEVELS))])
    rec10k = race_recorded / race_births * 1e4
    true10k = np.array(
        [
            (p[race == j] * n[race == j]).sum() / n[race == j].sum() * 1e4
            for j in range(len(RACE_LEVELS))
        ]
    )
    return {
        "variant": variant,
        "fit_dir": fit_dir,
        "years": tuple(config["year_range"]),
        "natural": float((theta_cell * n).sum(axis=1).mean()),
        "total_true": float((p * n).sum()),
        "recorded_corrected": float(r.sum() - fpr * ((1.0 - p) * n).sum()),
        "recorded_raw": float(r.sum()),
        "age_reduction": age_red,
        "race_births": race_births,
        "race_recorded": race_recorded,
        "rec10k": rec10k,
        "true10k": true10k,
        "ete_mean": ete.mean(0),
        "ete_lo": ete_lo,
        "ete_hi": ete_hi,
        "ete_prior": np.asarray(config["priors"]["eta_term_edu"], float),
    }


def fig_funnel(c: dict, b: dict, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_LG)
    stages = [
        "Baseline expected\n(no prenatal reduction, C)",
        "Expected livebirths\nwith DS (C/B)",
        "Recorded, adjusted\nfor assumed false positives (C)",
    ]
    y = [2, 1, 0]
    natural = c["natural"]
    ax.barh(y[0], natural, color=NATURAL_COLOUR, height=0.6)
    lo, hi = sorted([c["total_true"], b["total_true"]])
    ax.barh(y[1], lo, color=ESTIMATED_COLOUR, height=0.6)
    ax.barh(
        y[1],
        hi - lo,
        left=lo,
        color=ESTIMATED_COLOUR,
        alpha=0.35,
        hatch="//",
        height=0.6,
    )
    ax.barh(y[2], c["recorded_corrected"], color=RECORDED_COLOUR, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(stages)
    ax.set_xlabel("DS livebirths, {}-{}".format(*c["years"]))
    ax.set_title("Expected and recorded counts under model assumptions")
    for yi, val in [(y[0], natural), (y[2], c["recorded_corrected"])]:
        ax.text(val + natural * 0.01, yi, f"{val:,.0f}", va="center", fontsize=9)
    ax.text(
        hi + natural * 0.01,
        y[1],
        f"{lo:,.0f}-{hi:,.0f}",
        va="center",
        fontsize=9,
    )
    ax.margins(x=0.18)
    data = pd.DataFrame(
        {
            "stage": [
                "natural",
                "born_C",
                "born_B",
                "recorded_corrected",
                "recorded_raw",
            ],
            "count": [
                natural,
                c["total_true"],
                b["total_true"],
                c["recorded_corrected"],
                c["recorded_raw"],
            ],
        }
    )
    save_fig(fig, output_dir, "ascertainment_funnel", data=data)
    plt.close(fig)


def fig_age_reduction(c: dict, b: dict, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_MD)
    x = np.arange(len(AGE_LEVELS))
    ax.plot(
        x,
        c["age_reduction"],
        "-o",
        color=VARIANT_COLOURS["C"],
        label="Variant C",
    )
    ax.plot(
        x,
        b["age_reduction"],
        "--s",
        color=VARIANT_COLOURS["B"],
        label="Variant B",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(AGE_LEVELS, rotation=45, ha="right")
    ax.set_xlabel("Maternal age band")
    ax.set_ylabel("Modelled share of baseline livebirths reduced")
    ax.set_title("Prior-conditional prenatal reduction by maternal age")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    data = pd.DataFrame(
        {
            "age_band": AGE_LEVELS,
            "reduction_C": c["age_reduction"],
            "reduction_B": b["age_reduction"],
        }
    )
    save_fig(fig, output_dir, "age_termination_reduction", data=data)
    plt.close(fig)


def fig_ethnicity(c: dict, b: dict, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_LG)
    x = np.arange(len(RACE_LEVELS))
    # Range of posterior means across C and B, not an uncertainty interval.
    lo = np.minimum(c["true10k"], b["true10k"])
    hi = np.maximum(c["true10k"], b["true10k"])
    ax.bar(
        x,
        hi - lo,
        bottom=lo,
        width=0.5,
        color=ESTIMATED_COLOUR,
        alpha=0.55,
        label="Expected (C/B means)",
    )
    # Exact recorded counts by group leave small differences from the national
    # ones. The table omits the recorded rates, but a reader can measure the
    # points: to about one birth in the PNG, and exactly in an SVG. So the plot
    # rounds each count to the nearest 10, and there is no SVG.
    recorded = np.round(c["race_recorded"], -1) / c["race_births"] * 1e4
    ax.plot(
        x,
        recorded,
        "o",
        color=RECORDED_COLOUR,
        label="Recorded (certificate), count to nearest 10",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(RACE_SHORT, rotation=30, ha="right")
    ax.set_ylabel("DS livebirths per 10,000")
    ax.set_title("Expected and recorded DS livebirth rates by race and origin")
    ax.legend(fontsize=8)
    data = pd.DataFrame(
        {
            "ethnicity": RACE_LEVELS,
            "true_per10k_C": c["true10k"],
            "true_per10k_B": b["true10k"],
        }
    )
    save_fig(fig, output_dir, "ds_rate_by_ethnicity", svg=False, data=data)
    plt.close(fig)


def fig_education(c: dict, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_MD)
    x = np.arange(len(EDU_LEVELS))
    err = np.vstack([c["ete_mean"] - c["ete_lo"], c["ete_hi"] - c["ete_mean"]])
    ax.errorbar(
        x,
        c["ete_mean"],
        yerr=err,
        fmt="o",
        color=POSTERIOR_COLOUR,
        capsize=3,
        label="Posterior (prior and data)",
    )
    ax.plot(x, c["ete_prior"], "x", color=styles.TEXT_COLOUR, alpha=0.6, label="Prior")
    ax.axhline(0, color=styles.TEXT_COLOUR, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(EDU_LEVELS, rotation=45, ha="right")
    ax.set_ylabel("Termination log-odds offset")
    ax.set_title("Prior and posterior education offsets for termination")
    ax.legend(fontsize=8)
    data = pd.DataFrame(
        {
            "education": EDU_LEVELS,
            "prior": c["ete_prior"],
            "post_mean": c["ete_mean"],
            "lo89": c["ete_lo"],
            "hi89": c["ete_hi"],
        }
    )
    save_fig(fig, output_dir, "education_termination_gradient", data=data)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="folder for the figures (default: figures/ below the output root)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(argv)
    setup.init_script()
    output_dir = str(ns.output_dir or resolve_output_root() / "figures")
    c = load_variant("C")
    b = load_variant("B")
    print(f"C: {c['fit_dir']}\nB: {b['fit_dir']}")
    if c["years"] != b["years"]:
        raise SystemExit("The two fits cover different years, so do not compare them.")
    print(
        f"natural={c['natural']:,.0f}  born C..B={c['total_true']:,.0f}.."
        f"{b['total_true']:,.0f}  recorded(corr)={c['recorded_corrected']:,.0f}"
    )
    fig_funnel(c, b, output_dir)
    fig_age_reduction(c, b, output_dir)
    fig_ethnicity(c, b, output_dir)
    fig_education(c, output_dir)
    print(f"wrote 4 figures to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
