"""AI-assisted documentation revision by Codex (GPT-6).

Composition-standardised screening / termination / reduction by year.

The by-year curves in ``year_trends.py`` are population-weighted: each year's average
mixes the fitted year effect with that year's demographic composition (shifting age,
ethnicity, education, payer mix). This script holds the composition FIXED at the
pooled (all-years) distribution and varies only the fitted year terms (the year main
effect and the year-by-age interaction in screening; the year main effect in
termination), so the resulting trend is the year effect *net of who is giving birth*.

For variant C it reports and plots both the standardised trend (solid) and the
as-observed population-weighted trend (dashed); the gap between them is the
compositional contribution. The probabilities are averaged over the posterior draws, so
the as-observed series are the ones that ``year_trends.py`` reports.

The screening, termination and recording decomposition remains conditional on the model
and external priors. Standardisation does not identify that split. Writes
year_standardised (png/svg/csv).

Usage:
    uv run python scripts/year_standardised.py [--variant C] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles

from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    DETECTION_COLOUR,
    REDUCTION_COLOUR,
    TERMINATION_COLOUR,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import inv_logit, latest_fit_dir

COMPOSITION = ["age_idx", "race_idx", "edu_idx", "payer_idx"]


def standardised_by_year(
    cells: pd.DataFrame, post: xr.Dataset, first_year: int
) -> pd.DataFrame:
    """Screening, termination and reduction by year, standardised and as observed.

    Each group of age, race, education and payer is weighted by its expected DS
    pregnancies without reduction (posterior mean theta times births): births in
    all years for the standardised series, births in that year for the other.
    """
    n_draw = post.sizes["chain"] * post.sizes["draw"]
    n_year = post.sizes["year"]

    def draws(name: str) -> np.ndarray:
        values = post[name].values
        return values.reshape(n_draw, *values.shape[2:])

    births = cells.pivot_table(
        index=COMPOSITION,
        columns="year_idx",
        values="N_cell",
        aggfunc="sum",
        fill_value=0,
    )
    age, race, edu, payer = (
        births.index.get_level_values(name).to_numpy() for name in COMPOSITION
    )
    theta = inv_logit(draws("theta_lb_age"))[:, age]  # (draws, groups)
    # The terms of each linear predictor that do not depend on the year.
    detect_base = (
        draws("eta_detect_int")[:, None]
        + draws("eta_detect_age")[:, age]
        + draws("eta_detect_race")[:, race]
        + draws("eta_detect_edu")[:, edu]
        + draws("eta_detect_payer")[:, payer]
    )
    term_base = (
        draws("eta_term_int")[:, None]
        + draws("eta_term_age")[:, age]
        + draws("eta_term_race")[:, race]
        + draws("eta_term_edu")[:, edu]
    )
    detect_year = draws("eta_detect_year")
    detect_year_age = draws("eta_detect_year_age")
    term_year = draws("eta_term_year")

    all_births = births.sum(axis=1).to_numpy(float)
    rows = []
    for y in range(n_year):
        detect = inv_logit(
            detect_base + detect_year[:, [y]] + detect_year_age[:, y][:, age]
        )
        term = inv_logit(term_base + term_year[:, [y]])
        row = {"year": first_year + y}
        for suffix, n in (("std", all_births), ("obs", births[y].to_numpy(float))):
            weight = theta.mean(0) * n
            row[f"screen_{suffix}"] = np.average(detect.mean(0), weights=weight)
            row[f"term_{suffix}"] = np.average(term.mean(0), weights=weight)
            removed = (theta * detect * term).mean(0) * n
            row[f"reduc_{suffix}"] = removed.sum() / weight.sum()
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="C")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure directory (default: figures/ under DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = ap.parse_args(argv)
    setup.init_script()
    output_dir = ns.output_dir or resolve_output_root() / "figures"

    fit = latest_fit_dir(ns.variant)
    cells = pd.read_parquet(fit / "cells.parquet")
    with open(fit / "config.json") as fh:
        y0 = int(json.load(fh)["year_range"][0])
    with xr.open_dataset(fit / "idata.nc", group="posterior") as post:
        df = standardised_by_year(cells, post, y0)
    yr = df["year"].to_numpy()

    fig, ax = plt.subplots(figsize=styles.FIGSIZE_LG)
    series = [
        ("screen", "Screening detection", DETECTION_COLOUR),
        ("term", "Termination if detected", TERMINATION_COLOUR),
        ("reduc", "Reduction (not born alive)", REDUCTION_COLOUR),
    ]
    for key, label, col in series:
        ax.plot(
            yr, df[f"{key}_std"], "-o", ms=3, color=col, label=f"{label} — standardised"
        )
        ax.plot(
            yr,
            df[f"{key}_obs"],
            "--",
            color=col,
            alpha=0.55,
            label=f"{label} — as observed",
        )
    ax.set_xlabel("Year")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Screening & termination by year, composition-standardised (variant {ns.variant})"
    )
    ax.legend(fontsize=6, ncol=2, loc="center left")
    save_fig(fig, str(output_dir), "year_standardised", data=df)
    plt.close(fig)

    pd.set_option("display.width", 160)
    print(f"fit: {fit}")
    print(df.round(3).to_string(index=False))
    for key, label, _ in series:
        d = (df[f"{key}_std"] - df[f"{key}_obs"]).abs().max()
        print(f"max |standardised - observed| for {label}: {d:.3f}")
    print(f"\nwrote year_standardised to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
