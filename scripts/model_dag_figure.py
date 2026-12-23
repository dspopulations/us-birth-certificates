"""Render the DSP004 dependency graph with its planned extension points.

Produces ``dsp004_dag_extensions`` (PNG + SVG). The upper panel is
the generative structure of the preferred accounting model in mathematical
notation; the lower panel lists the five extension points marked on it, in the
build order recommended by the companion identification note.

No data or fit artefacts are read -- this is a structural diagram only.

Usage:
    uv run python scripts/model_dag_figure.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib.pyplot as plt
from dse_research_utils.environment import setup
from dse_research_utils.plot import styles
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path

from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.plot_utils import save_fig

FILE_NAME = "dsp004_dag_extensions"

# Node roles. Fixed external inputs and observed data are not estimated. DSP004
# samples two parameter blocks: nine yearly reduction logits and one recording logit.
# Role outlines take the chart colour that matches each pale fill.
ROLE_STYLE = {
    "data": {"fc": "#e8e8e8", "ec": "#5a5a5a"},
    "fixed": {"fc": "#fdece0", "ec": styles.CHART_COLOURS[2]},
    "free": {"fc": "#e3edf8", "ec": styles.CHART_COLOURS[0]},
    "derived": {"fc": "#ffffff", "ec": "#8a8a8a"},
    "estimand": {"fc": "#e6f2e8", "ec": styles.CHART_COLOURS[1]},
}
# Numbered badges carry white text, so they take the text colour for contrast.
BADGE_COLOUR = styles.TEXT_COLOUR

# (key, x, y, width, height, role, title, detail)
NODES = [
    ("N", 3.0, 44.0, 15.0, 11.0, "data", r"$N_{y,a}$", "livebirths\n(observed)"),
    ("theta", 21.0, 82.0, 21.0, 12.0, "fixed", r"$\theta_a$", "Morris curve, fixed"),
    (
        "rho",
        46.0,
        82.0,
        26.0,
        12.0,
        "free",
        # Unicode script N keeps this label in Noto Sans Math; mathcal uses upright N.
        r"$\mathrm{logit}\,\rho_y \sim"
        r" 𝒩(\mathrm{logit}\,r_y,\ \sigma_y)$",
        "surveillance prior, 9 free",
    ),
    ("s", 76.0, 82.0, 21.0, 12.0, "free", r"$s$", "weak prior, 1 free"),
    ("eta", 46.0, 64.0, 26.0, 10.0, "derived", r"$\eta_y = 1 - \rho_y$", ""),
    (
        "pds",
        24.0,
        45.0,
        38.0,
        11.0,
        "derived",
        r"$p^{\mathrm{DS}}_{y,a} = \theta_a\,\eta_y$",
        "",
    ),
    (
        "T",
        68.0,
        45.0,
        29.0,
        11.0,
        "estimand",
        r"$T = \sum_{y,a} N_{y,a}\,\theta_a\,\eta_y$",
        "the estimand",
    ),
    ("f", 80.0, 26.0, 17.0, 10.0, "fixed", r"$f$", "fixed at $7.8\\times10^{-5}$"),
    (
        "prec",
        20.0,
        26.0,
        54.0,
        10.0,
        "derived",
        r"$p^{\mathrm{rec}}_{y,a} = p^{\mathrm{DS}}_{y,a}\,s"
        r" + (1 - p^{\mathrm{DS}}_{y,a})\,f$",
        "",
    ),
    (
        "R",
        24.0,
        6.0,
        46.0,
        11.0,
        "data",
        r"$R_{y,a} \sim \mathrm{Binomial}(N_{y,a},\ p^{\mathrm{rec}}_{y,a})$",
        "the only observation",
    ),
]

# (from, to, from_side, to_side)
EDGES = [
    ("theta", "pds", "bottom", "top"),
    ("rho", "eta", "bottom", "top"),
    ("eta", "pds", "bottom", "top"),
    ("pds", "T", "right", "left"),
    ("pds", "prec", "bottom", "top"),
    ("s", "prec", "bottom", "top"),
    ("f", "prec", "left", "right"),
    ("prec", "R", "bottom", "top"),
    ("N", "R", "bottom", "left"),
]

# (label, x, y) in axes data units. Placed in gaps rather than offset from a
# node corner, so a badge never lands on a box edge or an arrow.
BADGES = [
    ("1", 22.5, 97.0),  # theta  -- ART correction
    ("2", 26.5, 20.5),  # R      -- confirmed/pending channels
    ("3", 77.5, 97.0),  # s      -- group offsets on recording
    ("4", 55.0, 78.0),  # eta    -- group and age structure on reduction
    ("5", 75.5, 67.0),  # s -> p_rec edge -- severity
]

EXTENSIONS = [
    (
        "1",
        "Assisted reproduction on the natural rate",
        r"$\theta_a \;\rightarrow\; \theta_a\,\kappa^{\mathrm{ART}}$"
        r"$\quad$ for $\mathtt{rf\_artec}=Y$",
        "Donor oocytes and embryo screening make the Morris curve wrong for\n"
        "ART births. Appears to account for 93% of the 45+ misfit. Do first.",
    ),
    (
        "2",
        "Confirmed and pending as separate channels",
        r"$R \;\rightarrow\; (R^{C}, R^{P})$ with $(s_C, f_C)$ and $(s_P, f_P)$",
        "Doubles the constraints to 702 for three extra parameters and lets\n"
        "the data estimate $f$, which is enriched in the pending channel.",
    ),
    (
        "3",
        "Group offsets on recording",
        r"$s \;\rightarrow\; s_g = \mathrm{logit}^{-1}"
        r"(\sigma_0 + \sigma_g), \quad \sum_g \sigma_g = 0$",
        "Time-invariant by assumption. Identifies group contrasts in recording, "
        "not levels;\nthe level stays confounded with $\\rho$.",
    ),
    (
        "4",
        "Group and age structure on reduction",
        r"$\rho_y \;\rightarrow\; \rho_{g,y}"
        r" + \beta_g\,x_a \quad$ with $\sum_g w_g\,\rho_{g,y} = \rho_y$",
        "Payer-by-age bounds $\\beta_g$ from below; the recording gradient's\n"
        "sign is adverse. Margin constraint preserves the national anchor.",
    ),
    (
        "5",
        "Clinical severity on recording only",
        r"$s_g \;\rightarrow\; s_g\,h(m), \quad"
        r" m \perp \theta_a, \eta_y \mid D$",
        "Severity enters the recording channel alone, so it supplies variation "
        "in $s$ that does\nnot covary with $\\theta$. This is what pins the "
        "level extension 3 leaves free.",
    ),
]


def _anchor(node: tuple, side: str) -> tuple[float, float]:
    """Return the (x, y) edge-attachment point on one side of a node box."""
    _, x, y, w, h = node[:5]
    return {
        "top": (x + w / 2.0, y + h),
        "bottom": (x + w / 2.0, y),
        "left": (x, y + h / 2.0),
        "right": (x + w, y + h / 2.0),
    }[side]


def _badge(ax: plt.Axes, x: float, y: float, label: str, size: float = 8.0) -> None:
    """Draw a numbered extension badge.

    Rendered as a text bounding box rather than a ``Circle`` patch: the axes are
    not square, so a patch radius in data units would come out elliptical.
    """
    ax.text(
        x,
        y,
        label,
        ha="center",
        va="center",
        fontsize=size,
        color="white",
        fontweight="bold",
        zorder=5,
        clip_on=False,
        bbox={
            "boxstyle": "circle,pad=0.34",
            "facecolor": BADGE_COLOUR,
            "edgecolor": "white",
            "linewidth": 1.1,
        },
    )


def draw_dag(ax: plt.Axes) -> None:
    """Draw the DSP004 generative structure with extension badges."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 108)
    ax.axis("off")
    ax.text(
        50,
        105,
        "DSP004 accounting model: dependency structure and planned extensions",
        ha="center",
        va="center",
        fontsize=12,
    )
    by_key = {node[0]: node for node in NODES}

    for _key, x, y, w, h, role, title, detail in NODES:
        style = ROLE_STYLE[role]
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=1.4",
                linewidth=1.4,
                facecolor=style["fc"],
                edgecolor=style["ec"],
                zorder=2,
            )
        )
        title_y = y + h * 0.62 if detail else y + h / 2.0
        ax.text(
            x + w / 2.0,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=11,
            zorder=3,
        )
        if detail:
            ax.text(
                x + w / 2.0,
                y + h * 0.24,
                detail,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#4a4a4a",
                zorder=3,
            )

    for src, dst, src_side, dst_side in EDGES:
        start = _anchor(by_key[src], src_side)
        end = _anchor(by_key[dst], dst_side)
        connection = (
            "arc3,rad=0"
            if src_side in {"top", "bottom"}
            else "angle3,angleA=0,angleB=90"
        )
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.1,
                color="#6a6a6a",
                connectionstyle=connection,
                shrinkA=3,
                shrinkB=4,
                zorder=1,
            )
        )

    # N feeds the totals, not the per-cell probability. Routed below the p_DS box
    # so it does not cross it; the single crossing with p_DS -> p_rec is intended.
    ax.add_patch(
        FancyArrowPatch(
            path=Path(
                [(19.5, 46.0), (19.5, 40.5), (82.5, 40.5), (82.5, 43.5)],
                [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO],
            ),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.1,
            color="#6a6a6a",
            zorder=1,
        )
    )

    for label, x, y in BADGES:
        _badge(ax, x, y, label)

    handles = [
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0",
            facecolor=ROLE_STYLE[role]["fc"],
            edgecolor=ROLE_STYLE[role]["ec"],
            linewidth=1.3,
        )
        for role in ("data", "fixed", "free", "derived", "estimand")
    ]
    ax.legend(
        handles,
        (
            "observed / given",
            "fixed external input",
            "free parameter (2 blocks, 10 in total)",
            "deterministic",
            "estimand",
        ),
        loc="lower right",
        bbox_to_anchor=(1.0, -0.02),
        fontsize=7.5,
        frameon=False,
        ncol=1,
        handlelength=1.1,
        handleheight=1.1,
        borderpad=0.2,
        labelspacing=0.45,
    )


def draw_extensions(ax: plt.Axes) -> None:
    """List the numbered extension points beneath the graph."""
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.text(
        0,
        97,
        "Extension points, in build order",
        fontsize=9.5,
        fontweight="bold",
        va="top",
    )
    for idx, (label, title, maths, detail) in enumerate(EXTENSIONS):
        top = 89.0 - idx * 19.0
        _badge(ax, 2.2, top - 2.0, label, size=7.5)
        ax.text(6.5, top + 0.6, title, fontsize=9, fontweight="bold", va="top")
        ax.text(6.5, top - 5.4, maths, fontsize=9.5, va="top")
        ax.text(
            53.0,
            top + 0.4,
            detail,
            fontsize=8,
            color="#3f3f3f",
            va="top",
            linespacing=1.5,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Figure directory (default: figures/ under DSPOP_OUTPUT_ROOT or output/).",
    )
    ns = ap.parse_args(argv)
    setup.init_script()
    output_dir = ns.output_dir or resolve_output_root() / "figures"
    fig, (ax_dag, ax_ext) = plt.subplots(
        2,
        1,
        figsize=(12.0, 11.5),
        gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.02},
    )
    draw_dag(ax_dag)
    draw_extensions(ax_ext)
    save_fig(fig, str(output_dir), FILE_NAME, dpi=styles.DPI_FILE)
    plt.close(fig)
    print(f"wrote {FILE_NAME} (png/svg) to {output_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
