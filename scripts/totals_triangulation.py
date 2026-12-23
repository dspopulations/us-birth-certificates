"""AI-assisted documentation revision by Codex (GPT-6).

Historical comparison of selection-model totals and fixed June benchmarks.

Reads the latest A/B/C/D fits but uses hard-coded recorded and surveillance counts
and recording-rate labels from an earlier analysis. Those constants are not current
estimates or independently validated anchors. Do not use this script as the current
total-estimation workflow. See docs/modelling-workflow.md and the saved fit manifests.

Writes totals_triangulation (PNG, SVG and CSV). The fixed counts are for 2016 to 2024,
so the script stops if a fit covers other years.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles

from dspopulations_us_birth_certificates.data_utils import required_row
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    RECORDED_COLOUR,
    VARIANT_COLOURS,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import latest_fit_dir

YEARS = (2016, 2024)  # the period of the fixed counts below
RECORDED = 17776
SURVEILLANCE = 48000  # de Graaf et al., external published estimate (approximate)

# Bars are coloured by method: the structural variants A, B and C share one
# colour; variant D and recorded births keep their colours from other figures.
STRUCTURAL_COLOUR = styles.CHART_COLOURS[0]
BENCHMARK_COLOUR = styles.CHART_COLOURS[1]  # previous model and surveillance


def total_true(variant: str) -> float:
    fit = latest_fit_dir(variant)
    years = tuple(json.loads((fit / "config.json").read_text())["year_range"])
    if years != YEARS:
        raise SystemExit(
            f"{fit} covers {years[0]}-{years[1]}. The fixed counts are for "
            f"{YEARS[0]}-{YEARS[1]}."
        )
    cells = pd.read_parquet(fit / "cells.parquet")
    n = cells["N_cell"].to_numpy(float)
    with xr.open_dataset(fit / "idata.nc", group="posterior") as post:
        p = post["p_ds_lb"].values.reshape(-1, len(cells)).mean(0)
    return float((p * n).sum())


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
    prev = required_row(
        con.execute(
            """SELECT SUM(pv.p_ds_lb_wt * c.births) FROM
           (SELECT year, COUNT(*) births FROM us_births WHERE year BETWEEN ? AND ? GROUP BY year) c
           JOIN prevalence_year pv ON pv.year = c.year""",
            YEARS,
        ).fetchone()
    )[0]
    con.close()

    tot = {v: total_true(v) for v in ("A", "B", "C", "D")}
    rows = [
        ("Recorded (certificate)", RECORDED, RECORDED_COLOUR, "s=1.00"),
        ("Variant D — GB-calibrated", tot["D"], VARIANT_COLOURS["D"], "s≈0.69"),
        ("Structural C (pin recording)", tot["C"], STRUCTURAL_COLOUR, "s≈0.40"),
        ("Structural A (pin recording)", tot["A"], STRUCTURAL_COLOUR, "s≈0.40"),
        ("Previous prevalence model", float(prev), BENCHMARK_COLOUR, ""),
        ("Structural B (free recording)", tot["B"], STRUCTURAL_COLOUR, "s≈0.32"),
        ("Surveillance (de Graaf, ~)", SURVEILLANCE, BENCHMARK_COLOUR, ""),
    ]
    rows.sort(key=lambda x: x[1])
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    notes = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=styles.FIGSIZE_LG)
    y = np.arange(len(rows))
    ax.barh(y, vals, color=cols, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    for yi, (v, nt) in enumerate(zip(vals, notes, strict=True)):
        ax.text(
            v + 600,
            yi,
            f"{v:,.0f}" + (f"  ({nt})" if nt else ""),
            va="center",
            fontsize=7,
        )
    ax.axvspan(min(tot["A"], tot["C"]), tot["B"], color=STRUCTURAL_COLOUR, alpha=0.06)
    ax.set_xlabel("Estimated true DS livebirths, 2016–2024")
    ax.set_title("Triangulating the DS livebirth total across methods")
    ax.set_xlim(0, max(vals) * 1.18)
    save_fig(
        fig,
        str(output_dir),
        "totals_triangulation",
        data=pd.DataFrame({"estimate": labels, "total": vals, "note": notes}),
    )
    plt.close(fig)

    print(
        pd.DataFrame({"estimate": labels, "total": [round(v) for v in vals]}).to_string(
            index=False
        )
    )
    print(f"wrote totals_triangulation to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
