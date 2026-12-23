"""AI-assisted documentation revision by Codex (GPT-6).

Summarise modelled screening, termination and combined reduction by year.

Reads saved reporting fits C and B and reports birth-weighted stage probabilities,
recorded and expected DS rates, year offsets and recorded-rate age contrasts.
The combined reduction is relative to counterfactual live-birth prevalence, not
survival from conception. Detection and termination summaries depend on their
separate priors and the fitted recording surface, which varies by race and year.

The script does not test convergence or identify the mechanisms of a time trend.
Check saved diagnostics and compare restrictions before interpreting the curves.
Writes year_detection_termination and recorded_rate_by_age_change (png/svg/csv).

Usage:
    uv run python scripts/year_trends.py [--output-dir DIR]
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

from dspopulations_us_birth_certificates.intervals import (
    equal_tail_interval,
    interval_label,
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    DECREASE_COLOUR,
    DETECTION_COLOUR,
    INCREASE_COLOUR,
    REDUCTION_COLOUR,
    TERMINATION_COLOUR,
    VARIANT_COLOURS,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import (
    AGE_LEVELS,
    inv_logit,
    latest_fit_dir,
)

RECON_TOL = 1e-8


def load_variant(variant: str, with_ci: bool = False) -> dict:
    fit_dir = latest_fit_dir(variant)
    cells = pd.read_parquet(fit_dir / "cells.parquet")
    with open(fit_dir / "config.json") as fh:
        cfg = json.load(fh)
    y0 = int(cfg["year_range"][0])
    n = cells["N_cell"].to_numpy(float)
    r = cells["R_cell"].to_numpy(float)
    idx = {
        k: cells[f"{k}_idx"].to_numpy() for k in ("year", "age", "race", "edu", "payer")
    }

    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        years = post["year"].values
        n_year, n_age = len(years), post.sizes["age"]
        p_draws = post["p_ds_lb"].values.reshape(-1, len(cells))  # (draws, cells)
        n_draws = p_draws.shape[0]
        p = p_draws.mean(0)
        tla_draws = inv_logit(post["theta_lb_age"].values.reshape(n_draws, n_age))
        theta = tla_draws.mean(0)[idx["age"]]

        def draw_vector(name: str) -> np.ndarray:
            return post[name].values.reshape(n_draws, post[name].shape[-1])

        def draw_scalar(name: str) -> np.ndarray:
            return post[name].values.reshape(n_draws)

        eta_detect_year = draw_vector("eta_detect_year")
        eta_detect_age = draw_vector("eta_detect_age")
        eta_detect_year_age = post["eta_detect_year_age"].values.reshape(
            n_draws, n_year, n_age
        )
        eta_detect_race = draw_vector("eta_detect_race")
        eta_detect_edu = draw_vector("eta_detect_edu")
        eta_detect_payer = draw_vector("eta_detect_payer")
        eta_term_year = draw_vector("eta_term_year")
        eta_term_age = draw_vector("eta_term_age")
        eta_term_race = draw_vector("eta_term_race")
        eta_term_edu = draw_vector("eta_term_edu")

        det_draws = inv_logit(
            draw_scalar("eta_detect_int")[:, None]
            + eta_detect_year[:, idx["year"]]
            + eta_detect_age[:, idx["age"]]
            + eta_detect_year_age[:, idx["year"], idx["age"]]
            + eta_detect_race[:, idx["race"]]
            + eta_detect_edu[:, idx["edu"]]
            + eta_detect_payer[:, idx["payer"]]
        )
        term_draws = inv_logit(
            draw_scalar("eta_term_int")[:, None]
            + eta_term_year[:, idx["year"]]
            + eta_term_age[:, idx["age"]]
            + eta_term_race[:, idx["race"]]
            + eta_term_edu[:, idx["edu"]]
        )
        det = det_draws.mean(0)
        term = term_draws.mean(0)
        edy = eta_detect_year
        ety = eta_term_year
        recon_draws = tla_draws[:, idx["age"]] * (1.0 - det_draws * term_draws)
        recon_max_err = float(np.abs(recon_draws - p_draws).max())

    # Births and recorded DS by (age, year) -- raw data for the age-split probe.
    n_ay = np.zeros((n_age, n_year))
    r_ay = np.zeros((n_age, n_year))
    for a in range(n_age):
        for y in range(n_year):
            m = (idx["age"] == a) & (idx["year"] == y)
            n_ay[a, y] = n[m].sum()
            r_ay[a, y] = r[m].sum()

    w = theta * n
    rows = {}
    red_lo = np.full(n_year, np.nan)
    red_hi = np.full(n_year, np.nan)
    for y in range(n_year):
        m = idx["year"] == y
        wy = w[m].sum()
        rows[y0 + y] = {
            "recorded_per10k": r[m].sum() / n[m].sum() * 1e4,
            "true_per10k": (p[m] * n[m]).sum() / n[m].sum() * 1e4,
            "reduction": 1.0 - (p[m] * n[m]).sum() / (theta[m] * n[m]).sum(),
            "eta_detect": (det[m] * w[m]).sum() / wy,
            "eta_term": (term[m] * w[m]).sum() / wy,
        }
        if with_ci:
            # Per-draw reduction in year y: 1 - sum(p*N) / sum(theta*N).
            tot = (p_draws[:, m] * n[m]).sum(1)  # (draws,)
            nat = tla_draws[:, idx["age"][m]] @ n[m]  # (draws,)
            rd = 1.0 - tot / nat
            red_lo[y], red_hi[y] = equal_tail_interval(rd)
    df = pd.DataFrame(rows).T
    df.index.name = "year"

    return {
        "variant": variant,
        "fit_dir": fit_dir,
        "df": df,
        "years": (y0 + np.arange(n_year)),
        "red_lo": red_lo,
        "red_hi": red_hi,
        "births_ay": n_ay,  # (age, year)
        "recorded_ay": r_ay,  # (age, year)
        "edy": (edy.mean(0), *equal_tail_interval(edy, axis=0)),
        "ety": (ety.mean(0), *equal_tail_interval(ety, axis=0)),
        "recon_max_err": recon_max_err,
    }


def period(years: np.ndarray) -> str:
    """The first and last year, as they appear in a label."""
    return f"{years[0]}\N{EN DASH}{years[-1]}"


def fig_year(c: dict, b: dict, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_LG)
    yr = c["years"]
    ax.plot(
        yr,
        c["df"]["eta_detect"],
        "-o",
        color=DETECTION_COLOUR,
        label="Screening detection",
    )
    ax.plot(
        yr,
        c["df"]["eta_term"],
        "-^",
        color=TERMINATION_COLOUR,
        label="Termination if detected",
    )
    ax.plot(
        yr,
        c["df"]["reduction"],
        "-s",
        color=REDUCTION_COLOUR,
        label="Reduction = not born alive (variant C)",
    )
    ax.fill_between(
        yr,
        c["red_lo"],
        c["red_hi"],
        color=REDUCTION_COLOUR,
        alpha=0.2,
        label=f"Reduction {interval_label()} ETI (C)",
    )
    ax.plot(
        yr,
        b["df"]["reduction"],
        "--s",
        color=VARIANT_COLOURS["B"],
        alpha=0.8,
        label="Reduction (variant B)",
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.set_title(f"Prenatal screening and termination of DS pregnancies, {period(yr)}")
    ax.legend(fontsize=7, loc="center left")
    data = c["df"].reset_index()[["year", "eta_detect", "eta_term", "reduction"]].copy()
    data["reduction_lo89"] = c["red_lo"]
    data["reduction_hi89"] = c["red_hi"]
    data["reduction_B"] = b["df"]["reduction"].to_numpy()
    save_fig(fig, str(output_dir), "year_detection_termination", data=data)
    plt.close(fig)


def fig_age_split(c: dict, output_dir: Path) -> None:
    # Pool up to three years at each end, because one year of the oldest band is noisy.
    # The pooled rate is recorded births over all births, not a mean of yearly rates.
    births, recorded, years = c["births_ay"], c["recorded_ay"], c["years"]
    k = min(3, len(years) // 2)
    early = recorded[:, :k].sum(1) / births[:, :k].sum(1)
    late = recorded[:, -k:].sum(1) / births[:, -k:].sum(1)
    pct = (late / early - 1.0) * 100.0
    early_label, late_label = period(years[:k]), period(years[-k:])
    fig, ax = plt.subplots(figsize=styles.FIGSIZE_MD)
    x = np.arange(len(AGE_LEVELS))
    ax.bar(
        x,
        pct,
        color=[DECREASE_COLOUR if v < 0 else INCREASE_COLOUR for v in pct],
        alpha=0.85,
    )
    ax.axhline(0, color=styles.TEXT_COLOUR, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(AGE_LEVELS, rotation=45, ha="right")
    ax.set_ylabel(f"Change in recorded DS rate (%)\n{early_label} to {late_label}")
    ax.set_xlabel("Maternal age band")
    ax.set_title("Change in recorded DS rate by maternal age")
    # Unrounded recorded rates give back counts, so the table omits them.
    data = pd.DataFrame(
        {
            "age_band": AGE_LEVELS,
            "early_period": early_label,
            "late_period": late_label,
            "pct_change": pct,
        }
    )
    save_fig(fig, str(output_dir), "recorded_rate_by_age_change", data=data)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure directory (default: figures/ under DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = ap.parse_args(argv)
    setup.init_script()
    output_dir = ns.output_dir or resolve_output_root() / "figures"
    c = load_variant("C", with_ci=True)
    b = load_variant("B", with_ci=False)
    print(f"C: {c['fit_dir']}\nB: {b['fit_dir']}")
    print(f"reconstruction max |recon_p - p_ds_lb| = {c['recon_max_err']:.2e} (C)\n")
    for variant in (c, b):
        if variant["recon_max_err"] > RECON_TOL:
            raise RuntimeError(
                f"Variant {variant['variant']} reconstruction mismatch: "
                f"{variant['recon_max_err']:.2e} > {RECON_TOL:.1e}"
            )
    if not b["df"].index.equals(c["df"].index):
        raise SystemExit("Variants B and C cover different years.")
    if len(c["years"]) < 2:
        raise SystemExit("A trend needs a fit of at least two years.")

    pd.set_option("display.width", 200)
    show = c["df"].copy()
    show["red_lo89"] = c["red_lo"]
    show["red_hi89"] = c["red_hi"]
    show["reduction_B"] = b["df"]["reduction"]
    print(
        f"=== By year (variant C; reduction {interval_label()} ETI; reduction_B = variant B) ==="
    )
    print(show.to_string(float_format="{:.3f}".format))

    print("\n=== Recorded DS rate per 10k by maternal-age band x year (raw data) ===")
    rate = c["recorded_ay"] / c["births_ay"] * 1e4
    rec = pd.DataFrame(rate, index=AGE_LEVELS, columns=c["years"])
    print(rec.to_string(float_format="{:.2f}".format))
    chg = (rate[:, -1] / rate[:, 0] - 1.0) * 100
    first, last = c["years"][0], c["years"][-1]
    print(f"\n{first}->{last} change in recorded DS rate (%), by age band:")
    print(pd.Series(chg, index=AGE_LEVELS).to_string(float_format="{:+.1f}".format))

    fig_year(c, b, output_dir)
    fig_age_split(c, output_dir)
    print(
        f"\nwrote year_detection_termination, recorded_rate_by_age_change to {output_dir}/"
    )
    print(
        "\nNote: the reduction trend is conditional on the natural-rate and recording "
        "restrictions.\nThe detection/termination split depends on separate priors. "
        "The recording surface varies by race and year."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
