"""DS livebirths and termination by year from the selection model.

For the latest usable fit of each variant (A, B, C) computes, per calendar year, the
expected true DS livebirth count (sum of theta*eta*N over the year's cells) and the
termination reduction (1 - eta), plus the recorded DS count (same across variants).
Writes a two-panel figure, selection_ds_by_year (png/csv).

The variants differ in their recording priors. Their range shows sensitivity to these
three settings. It is not a bound on the true count.

Usage:
    uv run python scripts/selection_yearly.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles

from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_colours import (
    RECORDED_COLOUR,
    VARIANT_COLOURS,
)
from dspopulations_us_birth_certificates.plot_utils import save_fig
from dspopulations_us_birth_certificates.selection import (
    inv_logit,
    latest_fit_dir,
)


def load_year(variant: str) -> dict:
    fit_dir = latest_fit_dir(variant)
    cells = pd.read_parquet(fit_dir / "cells.parquet")
    with open(fit_dir / "config.json") as fh:
        y0 = int(json.load(fh)["year_range"][0])
    n = cells["N_cell"].to_numpy(float)
    r = cells["R_cell"].to_numpy(float)
    age = cells["age_idx"].to_numpy()
    year = cells["year_idx"].to_numpy()
    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        p = post["p_ds_lb"].values.reshape(-1, len(cells)).mean(0)
        theta = inv_logit(
            post["theta_lb_age"].values.reshape(-1, post.sizes["age"])
        ).mean(0)[age]
    n_year = int(year.max()) + 1
    rows = {}
    for y in range(n_year):
        m = year == y
        true_ct = float((p[m] * n[m]).sum())
        natural = float((theta[m] * n[m]).sum())
        rows[y0 + y] = {
            "true_ds": true_ct,
            "recorded": float(r[m].sum()),
            "reduction": 1.0 - true_ct / natural,
        }
    return {"variant": variant, "df": pd.DataFrame(rows).T}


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
    data = {v: load_year(v) for v in ("A", "B", "C")}
    years = data["C"]["df"].index.to_numpy()
    for v in ("A", "B"):
        if not data[v]["df"].index.equals(data["C"]["df"].index):
            raise SystemExit(f"Variants {v} and C cover different years.")
    period = f"{years[0]}\N{EN DASH}{years[-1]}"

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(styles.FIGSIZE_LG[0], styles.FIGSIZE_LG[1] * 1.5), sharex=True
    )
    for v in ("A", "B", "C"):
        df = data[v]["df"]
        ax1.plot(
            years,
            df["true_ds"],
            "-o",
            ms=3,
            color=VARIANT_COLOURS[v],
            label=f"True DS, variant {v}",
        )
        ax2.plot(
            years,
            df["reduction"],
            "-o",
            ms=3,
            color=VARIANT_COLOURS[v],
            label=f"Variant {v}",
        )
    # The recorded counts leave out births with an unknown clinical field, and other
    # tables would give the few that are missing. So the table omits them, the plot
    # rounds them to the nearest 10, and there is no SVG, which holds exact positions.
    ax1.plot(
        years,
        data["C"]["df"]["recorded"].round(-1),
        "-s",
        ms=3,
        color=RECORDED_COLOUR,
        label="Recorded on certificate, to nearest 10",
    )
    ax1.set_ylabel("DS livebirths")
    ax1.set_ylim(0, None)
    ax1.set_title(
        f"DS livebirths and termination by year, {period} (selection model A/B/C)"
    )
    ax1.legend(fontsize=7, ncol=2, loc="lower left")
    ax2.set_ylabel("Termination reduction")
    ax2.set_ylim(0, None)
    ax2.set_xlabel("Year")
    ax2.legend(fontsize=7, loc="lower right")
    out = pd.concat(
        [data[v]["df"].drop(columns="recorded").add_prefix(f"{v}_") for v in data],
        axis=1,
    )
    out.index.name = "year"
    save_fig(
        fig, str(output_dir), "selection_ds_by_year", svg=False, data=out.reset_index()
    )
    plt.close(fig)

    print("=== true DS livebirths by year (counts) ===")
    tbl = pd.DataFrame({v: data[v]["df"]["true_ds"].round().astype(int) for v in data})
    tbl["recorded"] = data["C"]["df"]["recorded"].astype(int)
    print(tbl.to_string())
    print(f"\ntotals {period}:", {v: int(data[v]["df"]["true_ds"].sum()) for v in data})
    print(f"wrote selection_ds_by_year to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
