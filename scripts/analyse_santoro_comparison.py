# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare US resident certificate trends with Table 1 of Santoro et al. (2026).

AI-assisted revision by Codex (GPT-6) and Claude Code (Opus 5.6).
Run from the repository root. A run keeps its counts by month and age in the
``unpublished`` folder, because many are below 10. It publishes counts by month
for all ages together, and births alone by age. The 2025 row of the published table has conflicting
month labels. Fit it as printed and keep its estimates separate from final files.

Trend intervals span 1.96 standard errors of the Poisson fit on each side. Only
``sensitivity_trends.csv`` also gives a pair widened for dispersion.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from dse_research_utils.environment.setup import init_script
from dse_research_utils.metadata.provenance import sha256_file
from dse_research_utils.plot.styles import FIGSIZE_LG, FIGSIZE_XL, MUTED_TEXT_COLOUR
from scipy.stats import chi2

from dspopulations_us_birth_certificates import recorded_trends
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.plot_colours import RECORDED_COLOUR
from dspopulations_us_birth_certificates.provenance import (
    artefact_hashes,
    code_hashes,
    run_facts,
)
from dspopulations_us_birth_certificates.recorded_trends import (
    BANDS,
    STRATA,
    Z95_ROUNDED,
    age_adjusted_trend,
    direct_rate,
    save_figure,
    standard_weights,
)
from dspopulations_us_birth_certificates.small_counts import UNPUBLISHED

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PUBLISHED = Path("data/us-births-santoro-2026-table-1.csv")
COUNTS = ["births", "recorded", "unknown", "confirmed", "pending"]
QUERY = """SELECT year, CASE WHEN year >= 2016 THEN dob_mm ELSE 0 END AS month,
       CASE WHEN mage_c BETWEEN 10 AND 54
            THEN greatest(19, least(45, mage_c)) END AS stratum,
       count(*) AS births, count(*) FILTER (WHERE down_ind = 1) AS recorded,
       count(*) FILTER (WHERE down_ind IS NULL) AS unknown,
       CASE WHEN year >= 2016 THEN count(*) FILTER
           (WHERE coalesce(ca_down, ca_downs) = 'C') END AS confirmed,
       CASE WHEN year >= 2016 THEN count(*) FILTER
           (WHERE coalesce(ca_down, ca_downs) = 'P') END AS pending
FROM us_births WHERE year BETWEEN 1989 AND 2025 AND restatus IN (1, 2, 3)
GROUP BY 1, 2, 3 ORDER BY year, month, stratum"""


def validate(cells):
    keys = ["year", "month", "stratum"]
    expected = [
        (year, month, age)
        for year in range(1989, 2026)
        for month in (range(1, 13) if year >= 2016 else [0])
        for age in STRATA
    ]
    if (
        not pd.MultiIndex.from_frame(cells[keys])
        .sort_values()
        .equals(pd.MultiIndex.from_tuples(expected, names=keys))
    ):
        raise ValueError("Expected one row for each resident period and age stratum")
    recent = cells.loc[cells.year >= 2016]
    for frame, columns in ((cells, COUNTS[:3]), (recent, COUNTS[3:])):
        values = frame[columns].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values % 1).any():
            raise ValueError("Counts must be non-negative integers")
    if (cells.births <= 0).any() or (
        cells.recorded + cells.unknown > cells.births
    ).any():
        raise ValueError("Invalid resident birth denominator")
    if not (recent.confirmed + recent.pending == recent.recorded).all():
        raise ValueError(
            "Confirmed plus pending differs from harmonised recorded count"
        )


def published_counts(cells):
    """Counts by month without age, and births alone by year and age.

    Counts of recorded births by age are left out. Other tables give them for
    all US births, and the difference is a small count of foreign residents.
    """
    by_month = cells.groupby(["year", "month"], as_index=False)[COUNTS].sum(min_count=1)
    by_month[COUNTS] = by_month[COUNTS].astype("Int64")
    by_age = cells.groupby(["year", "stratum"], as_index=False)["births"].sum()
    return by_month, by_age


def fit_trend(frame, terms):
    fit = smf.glm(
        "recorded ~ time" + terms,
        data=frame.assign(time=frame.year - 2016),
        family=sm.families.Poisson(),
        offset=np.log(frame.births),
    ).fit()
    slope, se = fit.params["time"], fit.bse["time"]
    change, lower, upper = 100 * np.expm1(
        slope + np.array([0, -Z95_ROUNDED, Z95_ROUNDED]) * se
    )
    return dict(
        annual_pct=change,
        lower_95=lower,
        upper_95=upper,
        births=int(frame.births.sum()),
        recorded=int(frame.recorded.sum()),
        deviance=float(fit.deviance),
        residual_df=int(fit.df_resid),
    )


def resident_trends(cells):
    rows, tests = [], []
    for month in [5, 7, 12]:
        window = cells.loc[(cells.year < 2025) | (cells.month <= month)]
        annual = window.groupby(["year", "stratum"], as_index=False)[
            ["births", "recorded"]
        ].sum()
        common_age_fit = fit_trend(annual, " + C(stratum)")
        counts = ["births", "recorded"]
        yearly_totals = annual.groupby("year", as_index=False)[counts].sum()
        monthly_totals = window.groupby(["year", "month"], as_index=False)[counts].sum()
        for design, adjustment, result in [
            ("Annual", "Crude", fit_trend(yearly_totals, "")),
            ("Annual", "Age-adjusted", common_age_fit),
            (
                "Month of year",
                "Age-unadjusted",
                fit_trend(monthly_totals, " + C(month)"),
            ),
            (
                "Month of year",
                "Age-adjusted",
                fit_trend(window, " + C(stratum) + C(month)"),
            ),
        ]:
            rows.append(
                dict(
                    source="Final",
                    end_month=month,
                    design=design,
                    adjustment=adjustment,
                    group="All ages",
                    **result,
                )
            )
        separate = 0.0
        for band, (low, high) in BANDS.items():
            part = annual.loc[annual.stratum.between(low, high)]
            result = fit_trend(part, " + C(stratum)")
            separate += result["deviance"]
            rows.append(
                dict(
                    source="Final",
                    end_month=month,
                    design="Annual",
                    adjustment="Age-adjusted",
                    group=band,
                    **result | dict(recorded=None),  # See published_counts.
                )
            )
        statistic = common_age_fit["deviance"] - separate
        tests.append(
            dict(
                end_month=month,
                likelihood_ratio=statistic,
                df=len(BANDS) - 1,
                p=chi2.sf(statistic, len(BANDS) - 1),
            )
        )
    return rows, pd.DataFrame(tests)


def sensitivity_trends(recent, published):
    """Check the shared final years, certificate definition and denominator."""
    annual = recent.groupby(["year", "stratum"], as_index=False)[COUNTS].sum()
    annual["known"] = annual.births - annual.unknown
    rows = []
    for source, frame, outcome, denominator in [
        ("Final", annual.loc[annual.year <= 2022], "recorded", "births"),
        ("Final", annual, "recorded", "births"),
        ("Final", annual, "confirmed", "births"),
        ("Final", annual, "pending", "births"),
        ("Final", annual, "recorded", "known"),
        ("Published Table 1", published, "recorded", "births"),
        ("Published Table 1", published, "confirmed", "births"),
        ("Published Table 1", published, "pending", "births"),
    ]:
        meta = dict(
            source=source,
            first_year=int(frame.year.min()),
            last_year=int(frame.year.max()),
            outcome=outcome,
            denominator=denominator,
        )
        data = frame.assign(recorded=frame[outcome], births=frame[denominator])
        totals = data.groupby("year", as_index=False)[["births", "recorded"]].sum()
        rows.append(dict(**meta, adjustment="Crude", **fit_trend(totals, "")))
        if "stratum" in frame:
            fit, _ = age_adjusted_trend(data.recorded, data)
            fit["recorded"] = int(fit.pop("cases"))
            rows.append(
                meta
                | fit
                | dict(adjustment="Age-adjusted", births=int(data.births.sum()))
            )
    return pd.DataFrame(rows)


def rates(cells, weights, exposure):
    rows = []
    for year, part in cells.groupby("year"):
        denominator = int(part[exposure].sum())
        recorded = int(part.recorded.sum())
        rate, lower, upper = direct_rate(part, weights, "recorded", exposure)
        rows.append(
            dict(
                year=int(year),
                births=int(part.births.sum()),
                recorded=recorded,
                unknown=int(part.unknown.sum()),
                denominator=denominator,
                crude_per_10000=1e4 * recorded / denominator,
                standardised_per_10000=rate,
                lower_95=lower,
                upper_95=upper,
            )
        )
    return pd.DataFrame(rows)


def figures(history, trends, out):
    fig, ax = plt.subplots(figsize=FIGSIZE_XL, layout="constrained")
    for start, end, label in [
        (1989, 1995, "Many records had\nunknown status"),
        (2004, 2015, "Earlier and revised fields\navailable in public files"),
    ]:
        ax.axvspan(
            start - 0.5, end + 0.5, color=MUTED_TEXT_COLOUR, alpha=0.09, linewidth=0
        )
        ax.text(
            (start + end) / 2,
            0.97,
            label,
            transform=ax.get_xaxis_transform(),
            va="top",
            ha="center",
            fontsize=9,
            color=MUTED_TEXT_COLOUR,
        )
    ax.fill_between(
        history.year,
        history.lower_95,
        history.upper_95,
        color=RECORDED_COLOUR,
        alpha=0.15,
        linewidth=0,
    )
    ax.plot(
        history.year,
        history.standardised_per_10000,
        "o-",
        color=RECORDED_COLOUR,
        markersize=3,
        label="Standardised to 2018 maternal ages (95% CI)",
    )
    ax.plot(
        history.year,
        history.crude_per_10000,
        "--",
        color=RECORDED_COLOUR,
        label="Crude",
    )
    ax.set(
        xlabel="Year of birth",
        ylabel="Recorded per 10,000 births with known status",
        xlim=(1988.4, 2025.6),
        ylim=(0, 10),
        xticks=[1989, 1995, 2000, 2005, 2010, 2015, 2020, 2025],
    )
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    save_figure(fig, out, "annual_recorded_rates")

    fig, ax = plt.subplots(figsize=FIGSIZE_LG, layout="constrained")
    positions = np.arange(len(BANDS))
    for month, shift, marker, face, label in [
        (5, -0.13, "o", "white", "Through May 2025"),
        (12, 0.13, "s", RECORDED_COLOUR, "Through December 2025"),
    ]:
        part = (
            trends.loc[(trends.end_month == month) & trends.group.isin(BANDS)]
            .set_index("group")
            .loc[list(BANDS)]
        )
        distance = [part.annual_pct - part.lower_95, part.upper_95 - part.annual_pct]
        ax.errorbar(
            part.annual_pct,
            positions + shift,
            xerr=np.array(distance),
            fmt=marker,
            color=RECORDED_COLOUR,
            markerfacecolor=face,
            capsize=3,
            label=label,
        )
    ax.axvline(0, color=MUTED_TEXT_COLOUR, linewidth=1)
    ax.set(
        yticks=positions,
        yticklabels=list(BANDS),
        xlabel="Annual change in recorded rate (%)",
        ylabel="Maternal age (years)",
        ylim=(len(BANDS) - 0.5, -0.5),
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        frameon=False,
        ncols=2,
        fontsize=8,
    )
    save_figure(fig, out, "trends_by_age")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--counts-csv",
        type=Path,
        help="Local counts by year, month and age from an earlier run",
    )
    source.add_argument("--duckdb-path", type=Path, default=Path("data/us_births.db"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    init_script()
    input_path = args.counts_csv or args.duckdb_path
    sources = {
        "input_sha256": input_path,
        "published_csv_sha256": PUBLISHED,
        "script_sha256": Path(__file__),
        "recorded_trends_sha256": Path(recorded_trends.__file__),
        "lock_sha256": Path("uv.lock"),
    }
    source_hashes = {key: sha256_file(path) for key, path in sources.items()}
    if args.counts_csv:
        cells = pd.read_csv(args.counts_csv)
    else:
        with duckdb.connect(str(args.duckdb_path), read_only=True) as db:
            cells = db.execute(QUERY).df()
    validate(cells)
    recent = cells.loc[cells.year >= 2016].copy()
    annual = cells.groupby(["year", "stratum"], as_index=False)[COUNTS[:3]].sum()
    annual["known"] = annual.births - annual.unknown
    weights = standard_weights(annual)
    history = rates(annual, weights, "known")

    published = pd.read_csv(PUBLISHED)
    published["recorded"] = published.confirmed + published.pending
    trend_rows, tests = resident_trends(recent)
    trend_rows.append(
        dict(
            source="Published Table 1",
            end_month=None,
            design="Annual",
            adjustment="Crude",
            group="All ages",
            **fit_trend(published, ""),
        )
    )
    trends = pd.DataFrame(trend_rows).astype({"recorded": "Int64"})
    # Keep full years once, plus the two partial-year rows for 2025.
    final = []
    for months in (12, 5, 7):
        part = (
            recent
            if months == 12
            else recent.loc[(recent.year == 2025) & (recent.month <= months)]
        )
        grouped = part.groupby(["year", "stratum"], as_index=False)[COUNTS].sum()
        table = rates(grouped, weights, "births")
        status = grouped.groupby("year")[["confirmed", "pending"]].sum().astype(int)
        final.append(table.join(status, on="year").assign(months=months))
    comparison = pd.concat(final).sort_values(["year", "months"])

    out = args.output_dir or Path("output/santoro_comparison") / datetime.now(
        UTC
    ).strftime("%Y%m%dT%H%M%SZ")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    cells[["confirmed", "pending"]] = cells[["confirmed", "pending"]].astype("Int64")
    # Publish the whole run only after verifying the inputs used for the analysis.
    with TemporaryDirectory(dir=out.parent) as temporary:
        run = Path(temporary) / "run"
        write_csv(cells, run / UNPUBLISHED / "resident_counts.csv")
        by_month, by_age = published_counts(cells)
        for table, name in [
            (by_month, "resident_counts_by_month"),
            (by_age, "resident_births_by_age"),
            (history, "historical_rates"),
            (comparison, "recent_rates"),
            (trends, "trend_estimates"),
            (sensitivity_trends(recent, published), "sensitivity_trends"),
            (tests, "age_trend_tests"),
            (weights.rename("weight").reset_index(), "age_weights"),
        ]:
            write_csv(table, run / f"{name}.csv")
        figures(history, trends, run)
        for key, path in sources.items():
            if sha256_file(path) != source_hashes[key]:
                raise RuntimeError(f"File changed during analysis: {path}")
        manifest = dict(
            generated_at=datetime.now(UTC).isoformat(),
            input=input_path.name,
            published_table="https://doi.org/10.3390/children13050612",
            **source_hashes,
            table_sha256={
                path.name: sha256_file(path) for path in sorted(run.glob("*.csv"))
            },
            unpublished_sha256=artefact_hashes(run / UNPUBLISHED),
            **run_facts(
                ["numpy", "pandas", "statsmodels", "duckdb", "scipy", "matplotlib"]
            ),
            code_sha256=code_hashes(__file__),
        )
        write_json(manifest, run / "manifest.json")
        run.rename(out)
    print(out)


if __name__ == "__main__":
    main()
