"""AI-assisted documentation revision by Codex (GPT-6).

Summarise the fitted screening-stage year-by-age interaction.

Reports the change in eta_detect_year_age between the first and last three fitted
years, with equal-tail intervals by age band and a linear age-gradient summary.
This is a contrast within the model. It does not establish that actual screening
expanded differently by age: recording, reduction and their priors also affect
the fit. The current recording surface has race and year dimensions.

Writes a table and figure, year_age_interaction (png/svg/csv).

Usage:
    uv run python scripts/year_age_interaction.py [FIT_DIR] [--output-dir DIR]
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
)
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    DECREASE_COLOUR,
    INCREASE_COLOUR,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import (
    AGE_LEVELS,
    latest_fit_dir,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fit_dir", nargs="?", default=None)
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure directory (default: figures/ under DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = ap.parse_args(argv)
    setup.init_script()
    output_dir = ns.output_dir or resolve_output_root() / "figures"

    fit_dir = Path(ns.fit_dir) if ns.fit_dir else latest_fit_dir("C")
    with open(fit_dir / "config.json") as fh:
        cfg = json.load(fh)
    y0 = int(cfg["year_range"][0])
    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        if "eta_detect_year_age" not in post.data_vars:
            raise SystemExit(
                f"{fit_dir} has no eta_detect_year_age (re-fit with the interaction)"
            )
        ixn = post["eta_detect_year_age"].values  # (chain, draw, year, age)
        ixn = ixn.reshape(-1, ixn.shape[-2], ixn.shape[-1])  # (draws, year, age)

    n_year, n_age = ixn.shape[1], ixn.shape[2]
    if n_year < 2:
        raise SystemExit(f"{fit_dir} covers one year; the contrast needs two or more.")
    years = y0 + np.arange(n_year)
    k = min(3, n_year // 2)
    # Extra screening rise (late minus early period), per draw, per age band.
    delta = ixn[:, -k:, :].mean(1) - ixn[:, :k, :].mean(1)  # (draws, age)

    # Age-gradient of the extra rise: slope of delta vs centred age-band index.
    a_idx = np.arange(n_age) - (n_age - 1) / 2.0
    slope = (delta * a_idx).sum(1) / (a_idx**2).sum()  # (draws,)
    delta_lo, delta_hi = equal_tail_interval(delta, axis=0)
    slope_lo, slope_hi = equal_tail_interval(slope)

    tab = pd.DataFrame(
        {
            "age_band": AGE_LEVELS,
            "extra_rise": delta.mean(0),
            "lo89": delta_lo,
            "hi89": delta_hi,
        }
    )
    pd.set_option("display.width", 160)
    print(f"fit: {fit_dir}  years {years[0]}-{years[-1]}\n")
    print(
        "=== Extra screening rise by age (late vs early period; eta_detect log-odds) ==="
    )
    print(tab.to_string(index=False, float_format="{:+.3f}".format))
    print(
        f"\nAge gradient of the extra rise: {slope.mean():+.3f} "
        f"[{slope_lo:+.3f}, {slope_hi:+.3f}] "
        "log-odds per age band"
    )
    p_pos = float((slope > 0).mean())
    print(f"P(gradient > 0 | data) = {p_pos:.3f}  (older-mothers-first hypothesis)")

    fig, ax = plt.subplots(figsize=styles.FIGSIZE_MD)
    x = np.arange(n_age)
    err = np.vstack([tab["extra_rise"] - tab["lo89"], tab["hi89"] - tab["extra_rise"]])
    colors = [INCREASE_COLOUR if v >= 0 else DECREASE_COLOUR for v in tab["extra_rise"]]
    ax.bar(x, tab["extra_rise"], color=colors, alpha=0.85)
    ax.errorbar(
        x, tab["extra_rise"], yerr=err, fmt="none", ecolor=styles.TEXT_COLOUR, capsize=3
    )
    ax.axhline(0, color=styles.TEXT_COLOUR, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(AGE_LEVELS, rotation=45, ha="right")
    ax.set_ylabel("Extra screening rise (log-odds)\nlate vs early period")
    ax.set_xlabel("Maternal age band")
    ax.set_title("Year-by-age interaction in screening detection (extra rise by age)")
    save_fig(fig, str(output_dir), "year_age_interaction", data=tab)
    plt.close(fig)
    print(f"\nwrote year_age_interaction (png/svg/csv) to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
