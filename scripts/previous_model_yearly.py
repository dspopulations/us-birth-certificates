"""DS livebirths by year from the previous prevalence/reduction model.

Longer-term context for the 2016-2024 selection model. Reads the project's earlier
``prevalence_year`` (estimated true DS livebirth rate) and ``reduction_rate_year``
tables plus per-year birth/recorded counts from ``us_births``, and plots estimated-true
vs recorded DS livebirths by year. That earlier model is prevalence-based and starts in
1989. Its prevalence is held flat from 2018 (extrapolated), so later estimated counts
move only with the birth total. Writes ``previous_model_ds_by_year`` (png/svg/csv).

Usage:
    uv run python scripts/previous_model_yearly.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles

from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    ESTIMATED_COLOUR,
    RECORDED_COLOUR,
    REDUCTION_COLOUR,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig

EXTRAP_FROM = 2018  # prevalence held flat from here in the previous model

QUERY = """
WITH t AS (
    SELECT year, COUNT(*) AS births,
           SUM(CASE WHEN down_ind = 1 THEN 1 ELSE 0 END) AS recorded
    FROM us_births WHERE year IS NOT NULL GROUP BY year
)
SELECT t.year, t.births, t.recorded, pv.p_ds_lb_wt,
       pv.p_ds_lb_wt * t.births AS est_ds_livebirths, rr.reduction
FROM t
JOIN prevalence_year pv ON pv.year = t.year
LEFT JOIN reduction_rate_year rr ON rr.year = t.year
ORDER BY t.year
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duckdb-path", type=Path, default=Path("data/us_births.db"))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Figure directory (default: figures/ under DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = ap.parse_args(argv)
    setup.init_script()
    output_dir = ns.output_dir or resolve_output_root() / "figures"
    con = duckdb.connect(str(ns.duckdb_path), read_only=True)
    df = con.execute(QUERY).fetchdf()
    con.close()

    yr = df["year"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(styles.FIGSIZE_LG[0], styles.FIGSIZE_LG[1] * 1.5), sharex=True
    )
    ax1.plot(
        yr,
        df["est_ds_livebirths"],
        "-o",
        ms=3,
        color=ESTIMATED_COLOUR,
        label="Estimated true (prevalence model)",
    )
    ax1.plot(
        yr,
        df["recorded"],
        "-s",
        ms=3,
        color=RECORDED_COLOUR,
        label="Recorded on certificate",
    )
    ax1.set_ylabel("DS livebirths")
    ax1.set_ylim(0, None)
    ax1.set_title(
        f"DS livebirths and termination by year, {yr.min()}\N{EN DASH}{yr.max()} "
        "(previous prevalence model)"
    )
    ax1.legend(fontsize=8, loc="lower right")

    ax2.plot(
        yr,
        df["reduction"],
        "-^",
        ms=3,
        color=REDUCTION_COLOUR,
        label="Termination reduction (share not born alive)",
    )
    ax2.set_ylabel("Termination reduction")
    ax2.set_ylim(0, None)
    ax2.set_xlabel("Year")
    ax2.legend(fontsize=8, loc="lower right")

    for ax in (ax1, ax2):
        ax.axvspan(
            EXTRAP_FROM + 0.5, yr.max() + 0.5, color=styles.TEXT_COLOUR, alpha=0.08
        )
    ax1.text(
        EXTRAP_FROM + 1.2,
        ax1.get_ylim()[1] * 0.08,
        "extrapolated\n(prevalence flat,\nreduction linear)",
        fontsize=7,
        color=styles.TEXT_COLOUR,
    )
    save_fig(fig, str(output_dir), "previous_model_ds_by_year", data=df)
    plt.close(fig)

    peak = df.loc[df["est_ds_livebirths"].idxmax()]
    print(
        df[["year", "recorded", "est_ds_livebirths", "reduction"]].to_string(
            index=False
        )
    )
    print(
        f"\nestimated-true peak: {peak['est_ds_livebirths']:,.0f} in {int(peak['year'])}"
    )
    sel = df[(df.year >= 2016) & (df.year <= 2024)]
    print(f"2016-2024 estimated-true total: {sel['est_ds_livebirths'].sum():,.0f}")
    print(f"wrote previous_model_ds_by_year to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
