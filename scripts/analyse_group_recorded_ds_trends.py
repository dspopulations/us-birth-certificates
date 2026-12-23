# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Recorded Down syndrome trends by maternal race and Hispanic origin, 2000-2025.

AI-assisted by Claude Code (Opus 5.5).
Run from the repository root. Reads the database without changing it, or uses
saved year by group by age-stratum aggregate counts.

For each maternal group and period the script fits three log-linear trends: the
crude recorded rate, the recorded rate within maternal-age strata, and recorded
births relative to Morris expected births. If the share of affected live births
that certificates record stays constant within a group, these are trends in that
group's live-birth prevalence. The script does not test that assumption.

Recorded means confirmed or pending on the revised item, or yes on the 1989
item (``ca_down_c`` in C or P). The denominator is births with a known status.
Groups follow ``mracehisp_c`` and ``mhisp_c``; Hispanic origin unknown is its
own group. 2014-2015 are left out of the trend periods because race coding and
the certificate both changed then.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from dse_research_utils.environment.setup import init_script
from dse_research_utils.metadata.provenance import git_snapshot, package_versions
from dse_research_utils.plot.io import save_styled_figure
from dse_research_utils.plot.styles import (
    DPI_FILE,
    FIGSIZE_XL,
    MUTED_TEXT_COLOUR,
    TEXT_COLOUR,
)
from scipy.stats import chi2

from dspopulations_us_birth_certificates import chance, recorded_trends, small_counts
from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.ingest.layouts import sha256
from dspopulations_us_birth_certificates.plot_colours import RACE_COLOURS
from dspopulations_us_birth_certificates.small_counts import (
    HIDDEN_HIGH,
    HIDDEN_LOW,
    UNPUBLISHED,
    small_cells,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

YEARS = range(2000, 2026)
PERIODS = {"2000-2013": (2000, 2013), "2016-2025": (2016, 2025)}
SENSITIVITY_PERIODS = {"2004-2013": (2004, 2013), "2017-2025": (2017, 2025)}
STANDARD_YEAR = 2018
GROUPS = {
    1: "NHW",
    2: "NHB",
    3: "AI/AN",
    4: "AS/PI",
    5: "HIS",
    6: "NH more than one race",
    7: "Hispanic origin unknown",
}
MAIN_GROUPS = ["NHW", "NHB", "HIS", "AS/PI", "AI/AN"]
ORDER = [*MAIN_GROUPS, "NH more than one race", "Hispanic origin unknown", "All"]
# RACE_COLOURS follows selection.RACE_LEVELS: NH White, NH Black, NH AIAN,
# NH Asian/Pacific Islander, Hispanic, Unknown, NH Multi-race.
COLOURS = {
    "NHW": RACE_COLOURS[0],
    "NHB": RACE_COLOURS[1],
    "AI/AN": RACE_COLOURS[2],
    "AS/PI": RACE_COLOURS[3],
    "HIS": RACE_COLOURS[4],
    "Hispanic origin unknown": RACE_COLOURS[5],
    "NH more than one race": RACE_COLOURS[6],
}
COUNTS = ["births", "known", "recorded", "confirmed", "pending", "unknown"]
# The records name mothers of more than one race only from this year.
MULTIRACE_CODE, MULTIRACE_FROM = 6, 2014

QUERY = f"""
-- Year by maternal group by age-stratum counts, 2000-2025.
-- group_code: 1-6 from mracehisp_c, 7 where Hispanic origin is unknown (mhisp_c = 5).
-- age: 19 means under 20, 45 means 45 and over, otherwise single years (mage_c).
SELECT year,
       CASE WHEN mhisp_c = 5 THEN 7 ELSE mracehisp_c END AS group_code,
       CASE WHEN mage_c < 20 THEN 19 WHEN mage_c > 44 THEN 45 ELSE mage_c END AS age,
       COUNT(*) AS births,
       COUNT(*) FILTER (WHERE ca_down_c IN ('C', 'P', 'N')) AS known,
       COUNT(*) FILTER (WHERE ca_down_c IN ('C', 'P')) AS recorded,
       COUNT(*) FILTER (WHERE ca_down_c = 'C') AS confirmed,
       COUNT(*) FILTER (WHERE ca_down_c = 'P') AS pending,
       COUNT(*) FILTER (WHERE ca_down_c IS NULL OR ca_down_c = 'U') AS unknown,
       COALESCE(SUM(p_ds_lb_nt) FILTER (WHERE ca_down_c IN ('C', 'P', 'N')), 0)
           AS expected,
       -- COALESCE keeps NULL status and NULL chances inside both checks.
       COUNT(*) FILTER (WHERE
           COALESCE(ca_down_c IN ('C', 'P'), FALSE) <> COALESCE(down_ind = 1, FALSE)
           OR COALESCE(ca_down_c = 'N', FALSE) <> COALESCE(down_ind = 0, FALSE))
           AS status_mismatches,
       COUNT(*) FILTER (WHERE p_ds_lb_nt IS NULL
           OR abs(p_ds_lb_nt - {chance.ds_lb_nt_probability_sql("mage_c")}) > 1e-12)
           AS morris_mismatches
FROM us_births
WHERE year BETWEEN {YEARS.start} AND {YEARS.stop - 1}
GROUP BY ALL
ORDER BY ALL
"""


def save_csv(frame, out, name):
    write_atomically(out / name, lambda path: frame.to_csv(path, index=False))


def pct(value):
    return 100 * (np.exp(value) - 1)


def validate_cells(cells):
    """Require known groups and strata, unique cells and consistent counts."""
    if cells[["group_code", "age"]].isna().to_numpy().any():
        raise ValueError("Births with no maternal group or age stratum")
    if not set(cells.group_code.astype(int)) <= set(GROUPS):
        raise ValueError("Unexpected maternal group codes")
    if not set(cells.age.astype(int)) <= set(range(19, 46)):
        raise ValueError("Unexpected maternal age strata")
    if sorted(cells.year.unique()) != list(YEARS):
        raise ValueError("Unexpected year coverage")
    if cells.duplicated(["year", "group_code", "age"]).any():
        raise ValueError("Duplicate year, group and age cells")
    values = cells[COUNTS].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("Counts must be finite non-negative integers")
    expected = cells.expected.to_numpy(dtype=float)
    if not np.isfinite(expected).all() or not np.array_equal(
        expected > 0, cells.known.to_numpy() > 0
    ):
        raise ValueError("Expected births must be finite and positive where known")
    if not (cells.recorded == cells.confirmed + cells.pending).all():
        raise ValueError("Recorded is not confirmed plus pending")
    if not (cells.births == cells.known + cells.unknown).all():
        raise ValueError("Births are not known plus unknown status")
    if (cells.recorded > cells.known).any():
        raise ValueError("Recorded births exceed known-status births")
    complete = {
        (year, code, age)
        for year in YEARS
        for code in GROUPS
        if code != MULTIRACE_CODE or year >= MULTIRACE_FROM
        for age in range(19, 46)
    }
    keys = cells[["year", "group_code", "age"]].astype(int)
    if set(keys.itertuples(index=False, name=None)) != complete:
        raise ValueError("Expected every maternal group and age stratum in each year")


def poisson(y, x, offset):
    return sm.GLM(
        np.asarray(y, dtype=float),
        x,
        family=sm.families.Poisson(),
        offset=np.log(np.asarray(offset, dtype=float)),
    ).fit()


def trend(frame, count, exposure, strata=None):
    """Annual percentage change from a log-linear Poisson model.

    ``strata`` names a column whose levels each get their own intercept, which
    adjusts the trend for that variable. Returns the change with Wald and
    Pearson-widened 95% intervals and the log slope with its widened SE.
    """
    frame = frame.loc[frame[exposure] > 0]
    centred = frame.year - (frame.year.min() + frame.year.max()) / 2
    if strata is None:
        x = sm.add_constant(pd.DataFrame({"year_centred": centred}))
    else:
        dummies = pd.get_dummies(frame[strata], prefix="s", dtype=float)
        x = pd.concat([dummies, centred.rename("year_centred")], axis=1)
    fit = poisson(frame[count], x, frame[exposure])
    slope, se = fit.params["year_centred"], fit.bse["year_centred"]
    dispersion = max(1.0, fit.pearson_chi2 / fit.df_resid) if fit.df_resid else 1.0
    wide = se * np.sqrt(dispersion)
    return dict(
        annual_pct=pct(slope),
        lower_95=pct(slope - 1.96 * se),
        upper_95=pct(slope + 1.96 * se),
        widened_lower_95=pct(slope - 1.96 * wide),
        widened_upper_95=pct(slope + 1.96 * wide),
        pearson_dispersion=dispersion,
        log_slope=slope,
        widened_se=wide,
    )


def with_all(cells):
    """Append an 'All' group that sums the seven groups."""
    total = cells.groupby(["year", "age"], as_index=False)[[*COUNTS, "expected"]].sum()
    return pd.concat([cells, total.assign(group="All")], ignore_index=True)


def merge_small_groups(cells):
    """Join groups in any year when one has 1 to 9 recorded births.

    Leaving out that group alone would not hide its count, because the other
    groups and the total give it back. So every small group joins the next
    smallest, and only their sum is shown. Trends use the groups as they were.
    """
    cells = cells.copy()
    recorded = cells.groupby(["year", "group"]).recorded.sum()
    for year in recorded.index.unique("year"):
        counts = recorded.loc[year].sort_values(kind="stable")
        if not counts.between(HIDDEN_LOW, HIDDEN_HIGH).any():
            continue
        # Take every small group, and at least two, until their sum can be shown.
        size = max(
            2,
            int((counts <= HIDDEN_HIGH).sum()),
            int((counts.cumsum() <= HIDDEN_HIGH).sum()) + 1,
        )
        joined = [group for group in ORDER if group in counts.index[:size]]
        rows = (cells.year == year) & cells.group.isin(joined)
        cells.loc[rows, "group"] = " or ".join(joined)
    counts = [*COUNTS, "expected"]
    return cells.groupby(["year", "group", "age"], as_index=False)[counts].sum()


def annual_series(cells, weights):
    """Crude, age-standardised and recorded-to-expected values by year and group."""
    if not set(cells.age) <= set(weights.index):
        raise ValueError("The standard lacks some maternal age strata")
    rows = []
    for (group, year), part in with_all(cells).groupby(["group", "year"]):
        if part.known.sum() == 0:
            continue
        part = part.set_index("age").reindex(weights.index, fill_value=0)
        used = part.known > 0
        rate, lower, upper = recorded_trends.gamma_interval(
            part.recorded[used].to_numpy(),
            part.known[used].to_numpy(),
            weights[used].to_numpy() / weights[used].sum(),
        )
        rows.append(
            dict(
                group=group,
                year=year,
                births=int(part.births.sum()),
                known=int(part.known.sum()),
                recorded=int(part.recorded.sum()),
                expected=float(part.expected.sum()),
                crude_per_10000=part.recorded.sum() / part.known.sum() * 1e4,
                expected_per_10000=part.expected.sum() / part.known.sum() * 1e4,
                standardised_per_10000=rate,
                standardised_lower_95=lower,
                standardised_upper_95=upper,
                strata_weight_used=float(weights[used].sum()),
                recorded_to_expected=part.recorded.sum() / part.expected.sum(),
            )
        )
    frame = pd.DataFrame(rows)
    merged = sorted(set(frame.group) - set(ORDER))
    frame["group"] = pd.Categorical(frame.group, [*ORDER, *merged], ordered=True)
    return frame.sort_values(["group", "year"]).reset_index(drop=True)


def period_trends(cells, periods):
    """Crude, age-adjusted and recorded-to-expected trends by group and period."""
    rows = []
    cells = with_all(cells)
    for period, (first, last) in periods.items():
        part = cells.loc[cells.year.between(first, last)]
        for group in ORDER:
            g = part.loc[part.group == group]
            if g.known.sum() == 0:
                continue
            years = g.groupby("year", as_index=False)[
                ["known", "recorded", "expected"]
            ].sum()
            # A group with no births in a first or last year gets NaN there.
            ends = years.set_index("year").reindex([first, last])
            span = last - first
            measures = {
                "crude": trend(years, "recorded", "known"),
                "expected_rate": trend(years, "expected", "known"),
                "age_adjusted": trend(g, "recorded", "known", strata="age"),
                "recorded_to_expected": trend(years, "recorded", "expected"),
            }
            for measure, result in measures.items():
                slope, se = result["log_slope"], result["widened_se"]
                rows.append(
                    dict(
                        period=period,
                        group=group,
                        measure=measure,
                        records=int(g.recorded.sum()),
                        first_year=first,
                        last_year=last,
                        **{k: v for k, v in result.items() if k != "log_slope"},
                        change_over_period_pct=pct(slope * span),
                        change_lower_95=pct((slope - 1.96 * se) * span),
                        change_upper_95=pct((slope + 1.96 * se) * span),
                        crude_first=ends.recorded[first] / ends.known[first] * 1e4,
                        crude_last=ends.recorded[last] / ends.known[last] * 1e4,
                        ratio_first=ends.recorded[first] / ends.expected[first],
                        ratio_last=ends.recorded[last] / ends.expected[last],
                        ratio_pooled=g.recorded.sum() / g.expected.sum(),
                    )
                )
    return pd.DataFrame(rows).drop(columns="widened_se")


def group_difference_tests(cells, periods):
    """Do the five main groups share one age-adjusted trend within each period?"""
    rows = []
    for period, (first, last) in periods.items():
        part = cells.loc[
            cells.year.between(first, last)
            & cells.group.isin(MAIN_GROUPS)
            & (cells.known > 0)
        ].reset_index(drop=True)
        centred = part.year - (first + last) / 2
        strata = pd.get_dummies(
            part.group.astype(str) + ":" + part.age.astype(str), dtype=float
        )
        groups = pd.get_dummies(part.group, dtype=float)
        common = poisson(
            part.recorded,
            pd.concat([strata, centred.rename("year_centred")], axis=1),
            part.known,
        )
        separate = poisson(
            part.recorded,
            pd.concat(
                [strata, groups.mul(centred, axis=0).add_prefix("slope_")], axis=1
            ),
            part.known,
        )
        statistic = 2 * (separate.llf - common.llf)
        # One fewer than the number of groups with known-status births.
        df = round(separate.df_model - common.df_model)
        dispersion = max(1.0, separate.pearson_chi2 / separate.df_resid)
        rows.append(
            dict(
                period=period,
                likelihood_ratio=statistic,
                df=df,
                p_value=chi2.sf(statistic, df),
                pearson_dispersion=dispersion,
                p_value_dispersion_scaled=chi2.sf(statistic / dispersion, df),
            )
        )
    return pd.DataFrame(rows)


def make_figure(out, annual):
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_XL, layout="none")
    fig.subplots_adjust(wspace=0.3)
    panels = [
        ("standardised_per_10000", "A. Recorded per 10,000, age-standardised"),
        ("recorded_to_expected", "B. Recorded / Morris expected"),
    ]
    for ax, (column, title) in zip(axes, panels, strict=True):
        ax.axvspan(2013.5, 2015.5, color=MUTED_TEXT_COLOUR, alpha=0.12, lw=0)
        for group in MAIN_GROUPS:
            series = annual.loc[annual.group == group]
            # AI/AN has about 20 records a year; draw it lighter so its noise
            # does not hide the larger groups.
            sparse = group == "AI/AN"
            ax.plot(
                series.year,
                series[column],
                color=COLOURS[group],
                lw=1.0 if sparse else 1.8,
                ls=":" if sparse else "-",
                alpha=0.7 if sparse else 1.0,
                label=group,
            )
        series = annual.loc[annual.group == "All"]
        ax.plot(
            series.year, series[column], color=TEXT_COLOUR, lw=2.2, ls="--", label="All"
        )
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(1999.5, 2025.5)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", ncols=3)
    # Years when a group is joined to another, so it has no rate of its own.
    shown = annual.loc[annual.group.isin(MAIN_GROUPS)]
    gaps = [
        f"{group} {', '.join(map(str, sorted(missing)))}"
        for group in MAIN_GROUPS
        if (missing := set(shown.year) - set(shown.year[shown.group == group]))
    ]
    fig.text(
        0.01,
        -0.02,
        "Births with a known status. Standard: all 2018 births over 27 maternal-age strata. "
        "Grey band: 2014-2015, left out of trend periods."
        + (
            f"\n{', '.join(gaps)}: rate not shown (small counts); the line joins the years around them."
            if gaps
            else ""
        ),
        fontsize=8,
        color=MUTED_TEXT_COLOUR,
    )
    save_styled_figure(
        out,
        "group_recorded_trends",
        fig=fig,
        dpi=DPI_FILE,
        bbox_inches="tight",
        svg=True,
        close=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--duckdb-path", type=Path, default=Path("data/us_births.db"))
    source.add_argument(
        "--counts-csv",
        type=Path,
        help="Local year by group by age-stratum counts from an earlier run",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    init_script()
    out = args.output_dir or Path("output/recorded_ds_group_trends") / datetime.now(
        UTC
    ).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    source_path = args.counts_csv or args.duckdb_path
    before = source_path.stat()
    source_hash = sha256(source_path)
    if args.counts_csv:
        cells = pd.read_csv(args.counts_csv)
    else:
        with duckdb.connect(str(args.duckdb_path), read_only=True) as db:
            # One thread adds the Morris chances in a fixed order, so the saved
            # cells and their hash repeat exactly.
            db.execute("SET threads = 1")
            cells = db.execute(QUERY).df()
        checks = cells[["status_mismatches", "morris_mismatches"]].to_numpy().sum()
        if checks != 0:
            raise ValueError("Source status or Morris checks failed")
        cells = cells.drop(columns=["status_mismatches", "morris_mismatches"])
    validate_cells(cells)
    keys = ["year", "group_code", "age"]
    cells = cells.sort_values(keys).reset_index(drop=True)
    cells[[*keys, *COUNTS]] = cells[[*keys, *COUNTS]].astype("int64")
    cells["group"] = cells.group_code.map(GROUPS)

    standard = cells.loc[cells.year == STANDARD_YEAR].groupby("age").births.sum()
    weights = standard / standard.sum()

    annual = annual_series(merge_small_groups(cells), weights)
    if broken := small_cells(annual):
        raise ValueError(f"The yearly table holds counts from 1 to 9: {broken}")
    trends = period_trends(cells, PERIODS)
    sensitivity = period_trends(cells, SENSITIVITY_PERIODS)
    tests = group_difference_tests(cells, {**PERIODS, **SENSITIVITY_PERIODS})

    # Many cells by age hold fewer than 10 births, so they stay unpublished.
    (out / UNPUBLISHED).mkdir()
    save_csv(
        cells[[*keys, *COUNTS, "expected"]],
        out / UNPUBLISHED,
        "year_group_age_counts.csv",
    )
    save_csv(annual, out, "annual_by_group.csv")
    save_csv(trends, out, "period_trends.csv")
    save_csv(sensitivity, out, "sensitivity_period_trends.csv")
    save_csv(tests, out, "group_difference_tests.csv")
    make_figure(out, annual)

    after = source_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input changed during analysis")
    snapshot = git_snapshot(Path.cwd())
    manifest = dict(
        ai_assisted="Claude Code (Opus 5.5)",
        generated_at=datetime.now(UTC).isoformat(),
        source=str(source_path.resolve()),
        source_sha256=source_hash,
        source_type="aggregate_csv" if args.counts_csv else "duckdb",
        source_stat_unchanged=True,
        git_commit=snapshot.commit,
        git_dirty=snapshot.dirty,
        python=platform.python_version(),
        packages=package_versions(
            ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "duckdb"]
        ),
        code_sha256={
            str(Path(p).relative_to(Path.cwd())): sha256(Path(p))
            for p in [
                Path(__file__).resolve(),
                Path(recorded_trends.__file__).resolve(),
                Path(chance.__file__).resolve(),
                Path(small_counts.__file__).resolve(),
            ]
        },
        recorded="ca_down_c in C or P: confirmed or pending on the revised item, or yes on the 1989 item.",
        source_checks=(
            "Not run: the input is aggregate counts."
            if args.counts_csv
            else "Passed: status classes match down_ind and stored Morris chances match the formula in every record."
        ),
        denominator="Births with a known status (ca_down_c in C, P or N), all occurrences in the 50 states and DC, including foreign residents.",
        groups=GROUPS,
        standard=f"All {STANDARD_YEAR} occurrence births over 27 maternal-age strata (mage_c): under 20, each age 20-44, 45 and over.",
        periods={k: list(v) for k, v in PERIODS.items()},
        sensitivity_periods={k: list(v) for k, v in SENSITIVITY_PERIODS.items()},
        models="Poisson GLM, log-linear in centred year. crude: offset known births. expected_rate: Morris expected births with offset known births. age_adjusted: one intercept per age stratum. recorded_to_expected: offset Morris expected births.",
        group_test="Five main groups; group-by-age intercepts; one common slope against one slope per group (4 df).",
        intervals="Pointwise 95% Wald, also widened by Pearson dispersion when above one. Standardised rates use Fay-Feuer gamma intervals over strata with births.",
        small_counts="In a year when a group has 1 to 9 recorded births, annual_by_group.csv joins it to the next smallest group. Trends and tests use the separate groups.",
        unpublished_sha256={
            p.name: sha256(p) for p in sorted((out / UNPUBLISHED).glob("*.csv"))
        },
        interpretation="Trends describe certificate recording. They equal trends in live-birth prevalence only if the share of affected live births recorded is constant within each group over the period.",
    )
    manifest["artefact_sha256"] = {
        p.name: sha256(p)
        for p in sorted(out.iterdir())
        if p.suffix in (".csv", ".png", ".svg")
    }
    write_text_atomically(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    write_text_atomically(out / "query.sql", QUERY)
    shown = trends.loc[trends.measure.isin(["age_adjusted", "recorded_to_expected"])]
    columns = ["period", "group", "measure", "records", "annual_pct"]
    columns += ["widened_lower_95", "widened_upper_95", "change_over_period_pct"]
    print(shown[columns].round(2).to_string(index=False), flush=True)
    print(tests.round(4).to_string(index=False), flush=True)
    print(f"Output: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
