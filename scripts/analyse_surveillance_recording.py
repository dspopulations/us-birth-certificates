# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""What published surveillance counts show about birth certificate recording.

AI-assisted by Claude Code (Opus 5.5).
Run from the repository root. Reads tracked aggregate CSVs only: the
surveillance tables written by ``build_surveillance_database.py`` and the CDC
WONDER extracts. It writes no record-level data.

The script compares surveillance counts of Down syndrome with certificate
counts (confirmed or pending checkbox among live births) in five ways:

1. the spread of certificate and surveillance prevalence across statewide
   NBDPN programmes, for the 2018-2022 and 2016-2020 releases;
2. the certificate-to-surveillance ratio by case-finding method;
3. annual trends in Texas, New York and Michigan, whose registries publish
   annual counts, alone and with a slope pooled across registries;
4. ratios by maternal race and Hispanic origin within states;
5. national certificate prevalence against published national estimates.

It also checks how much the pooled statewide ratio would move from 2016 to
2024 if only the spread of births between states changed.

The certificate-to-surveillance ratio is not recording sensitivity. It also
reflects which pregnancy outcomes a programme counts, how it finds cases,
diagnoses after birth, residence rules and wrong entries on both sides.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from dse_research_utils.environment.setup import init_script
from dse_research_utils.metadata.provenance import git_snapshot, package_versions
from dse_research_utils.plot.io import save_styled_figure
from dse_research_utils.plot.styles import (
    CHART_COLOURS,
    DPI_FILE,
    FIGSIZE_XL,
    MUTED_TEXT_COLOUR,
)

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.file_io import (
    write_atomically,
    write_text_atomically,
)
from dspopulations_us_birth_certificates.ingest.layouts import sha256
from dspopulations_us_birth_certificates.plot_colours import RECORDED_COLOUR
from dspopulations_us_birth_certificates.surveillance.schema import GEOGRAPHY_CODES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INPUTS = {
    "comparison": Path("data/surveillance/state-certificate-comparison.csv"),
    "profiles": Path("data/surveillance/programme-profiles.csv"),
    "estimates": Path("data/surveillance/down-syndrome-estimates.csv"),
    "wonder_race": Path("data/us-births-wonder-state-race-pooled-2016-2024.csv"),
    "wonder_national": Path("data/us-births-wonder-national-year-2016-2024.csv"),
    "wonder_state_year": Path("data/us-births-wonder-state-year-2016-2024.csv"),
}
# NBDPN releases with statewide certificate comparisons, by most programmes'
# delivery years. Each programme's own years are in the comparison file.
RELEASES = {
    "2018-2022": "nbdpn_2026_all_states_pdf",
    "2016-2020": "nbdpn_2024_data_directory_pdf",
}
# Massachusetts reports 34.3 per 10,000 in 2018-2022, 1.8 times any other
# statewide programme, so the spread is also given without it.
SPREAD_OUTLIER = "MA"
ANNUAL_SOURCES = {
    "TX": "tx_tbdr_table_2a_1999_2023",
    "NY": "ny_bdr_prevalence_trisomy21",
    "MI": "mi_mbdr_counts_by_year",
}
# Pooled ratio trends: scope, registries and last year (None for all years).
# New York and Michigan end in 2022, so one scope stops there for all three.
POOLED_TRENDS = [
    ("all three registries", ("TX", "NY", "MI"), None),
    ("all three registries, to 2022", ("TX", "NY", "MI"), 2022),
    ("New York and Michigan", ("NY", "MI"), None),
]
# State ratios held fixed in the births-composition check.
COMPOSITION_RELEASE = "2018-2022"
ANNUAL_OUTCOMES = {
    "TX": "Live births, fetal deaths and terminations; active case finding",
    "NY": "Live births to residents matched with a birth certificate; passive",
    "MI": "Live births diagnosed within one year; passive with confirmation",
}
RACE_RELEASE = "nbdpn_2026_all_states_pdf"
GROUPS = ["nh_white", "nh_black", "hispanic", "nh_api", "nh_aian"]
REFERENCE_GROUP = "nh_white"
WONDER_RACE_GROUPS = {
    "White": "nh_white",
    "Black or African American": "nh_black",
    "Asian": "nh_api",
    "Native Hawaiian or Other Pacific Islander": "nh_api",
    "American Indian or Alaska Native": "nh_aian",
}
# WONDER hides sub-national counts from 1 to 9.
WONDER_SUPPRESSED = (1, 9)
# Keep a state and group only if its hidden cells could change the
# certificate count by at most this share of its lower bound.
MAX_SUPPRESSION_RANGE = 0.2
# Black-to-White comparisons by state need this many recorded births.
MIN_STATE_CASES = 20
NATIONAL_ESTIMATES = [
    ("nbdpn_2026_national_brief_pdf", 2018, 2022),
    ("stallings_2024_pmc", 2016, 2020),
]
# Figure labels: states with ratios outside this range.
LABEL_RATIOS = (0.3, 0.6)
# Texas and Michigan sit almost on one point; put Michigan's label to the left.
LABEL_OFFSETS = {"MI": (-14, 2)}
Z95 = 1.959963984540054


def save_csv(frame: pd.DataFrame, out: Path, name: str) -> None:
    write_atomically(out / name, lambda path: frame.to_csv(path, index=False))


def pct(value):
    return 100 * (np.exp(value) - 1)


def load_inputs(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    frames = {name: pd.read_csv(path, low_memory=False) for name, path in paths.items()}
    comparison = frames["comparison"]
    comparison["statewide"] = comparison["statewide"].astype("boolean")
    return frames


def with_surveillance_rate(frame: pd.DataFrame) -> pd.DataFrame:
    """Use cases over live births when both are printed, else the printed rate.

    This is the definition the comparison file uses for its ratio. Printed
    rates are rounded to 0.1 per 10,000; the printed value is kept.
    """
    printed = frame.surveillance_live_births.gt(0) & frame.surveillance_cases.notna()
    rate = np.where(
        printed,
        1e4 * frame.surveillance_cases / frame.surveillance_live_births,
        frame.surveillance_prevalence_per_10000,
    )
    return frame.assign(
        surveillance_printed_per_10000=frame.surveillance_prevalence_per_10000,
        surveillance_prevalence_per_10000=rate,
    )


def state_ratios(comparison: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    """Statewide programme totals with a point ratio, for each release."""
    keep = [
        "geography_code",
        "ascertainment",
        "includes_fetal_deaths",
        "includes_terminations",
        "outcomes_basis",
    ]
    parts = []
    for release, source in RELEASES.items():
        rows = comparison.loc[
            (comparison.source_id == source)
            & (comparison.table_id == "race_ethnicity")
            & comparison.statewide.fillna(False)
            & comparison.certificate_to_surveillance.notna()
        ]
        if rows.geography_code.duplicated().any():
            raise ValueError(f"{source}: more than one total per state")
        profile = profiles.loc[profiles.source_id == source, keep]
        merged = rows.merge(
            profile, on="geography_code", how="left", validate="one_to_one"
        )
        if merged.ascertainment.isna().any():
            missing = " ".join(
                sorted(merged.loc[merged.ascertainment.isna()].geography_code)
            )
            raise ValueError(f"{source}: no programme profile for {missing}")
        parts.append(merged.assign(release=release))
    frame = with_surveillance_rate(pd.concat(parts, ignore_index=True))
    frame["certificate_expected"] = (
        frame.surveillance_prevalence_per_10000 * frame.certificate_live_births / 1e4
    )
    columns = [
        "release",
        "source_id",
        "geography_code",
        "period_start",
        "period_end",
        "surveillance_cases",
        "surveillance_live_births",
        "surveillance_printed_per_10000",
        "surveillance_prevalence_per_10000",
        "certificate_live_births",
        "certificate_cases",
        "certificate_prevalence_per_10000",
        "certificate_expected",
        "certificate_to_surveillance",
        *keep[1:],
    ]
    return frame[columns]


def pooled(frame: pd.DataFrame, count: str = "certificate_cases") -> float:
    """Certificate cases over surveillance-expected cases, summed over rows."""
    if frame.empty:
        raise ValueError("No rows to pool")
    if frame[count].isna().any() or frame.certificate_expected.isna().any():
        raise ValueError("Missing certificate or expected counts in pooled ratio")
    return frame[count].sum() / frame.certificate_expected.sum()


def spread_summary(states: pd.DataFrame) -> pd.DataFrame:
    """Spread of log prevalence across states, with and without the outlier."""
    rows = []
    for release, release_states in states.groupby("release", sort=False):
        scopes = {
            "all": release_states,
            f"without {SPREAD_OUTLIER}": release_states.loc[
                release_states.geography_code != SPREAD_OUTLIER
            ],
        }
        for scope, part in scopes.items():
            rows.append(_spread_row(str(release), scope, part))
    return pd.DataFrame(rows)


def _spread_row(release: str, scope: str, part: pd.DataFrame) -> dict[str, object]:
    cert = np.log(part.certificate_prevalence_per_10000)
    surv = np.log(part.surveillance_prevalence_per_10000)
    return dict(
        release=release,
        scope=scope,
        states=len(part),
        certificate_cases=int(part.certificate_cases.sum()),
        certificate_expected=part.certificate_expected.sum(),
        pooled_ratio=pooled(part),
        median_ratio=part.certificate_to_surveillance.median(),
        min_ratio=part.certificate_to_surveillance.min(),
        max_ratio=part.certificate_to_surveillance.max(),
        sd_log_certificate=cert.std(),
        sd_log_surveillance=surv.std(),
        sd_log_ratio=(cert - surv).std(),
        correlation_log=np.corrcoef(cert, surv)[0, 1],
        certificate_min=part.certificate_prevalence_per_10000.min(),
        certificate_max=part.certificate_prevalence_per_10000.max(),
        surveillance_min=part.surveillance_prevalence_per_10000.min(),
        surveillance_max=part.surveillance_prevalence_per_10000.max(),
    )


def case_finding_summary(states: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = states[["release", "ascertainment"]].drop_duplicates()
    for key in iter_rows(keys, index=False):
        part = states.loc[
            (states.release == key.release)
            & (states.ascertainment == key.ascertainment)
        ]
        rows.append(
            dict(
                release=key.release,
                ascertainment=key.ascertainment,
                states=len(part),
                with_terminations=int(part.includes_terminations.eq(True).sum()),
                pooled_ratio=pooled(part),
                median_ratio=part.certificate_to_surveillance.median(),
                median_surveillance=part.surveillance_prevalence_per_10000.median(),
                median_certificate=part.certificate_prevalence_per_10000.median(),
                geography_codes=" ".join(sorted(part.geography_code)),
            )
        )
    return pd.DataFrame(rows).sort_values(["release", "ascertainment"])


def _annual_change(fit, term: str = "year_centred") -> dict[str, float]:
    """Annual percentage change for a log-linear year term of a Poisson fit.

    Returns Wald intervals and intervals widened by the Pearson dispersion
    when it is above one.
    """
    slope, se = fit.params[term], fit.bse[term]
    dispersion = max(1.0, fit.pearson_chi2 / fit.df_resid) if fit.df_resid else 1.0
    wide = se * np.sqrt(dispersion)
    return dict(
        annual_pct=pct(slope),
        lower_95=pct(slope - Z95 * se),
        upper_95=pct(slope + Z95 * se),
        widened_lower_95=pct(slope - Z95 * wide),
        widened_upper_95=pct(slope + Z95 * wide),
        pearson_dispersion=dispersion,
    )


def trend(y, exposure, years) -> dict[str, float]:
    """Annual percentage change from a log-linear Poisson model."""
    years = np.asarray(years, dtype=float)
    x = sm.add_constant(pd.DataFrame({"year_centred": years - years.mean()}))
    fit = sm.GLM(
        np.asarray(y, dtype=float),
        x,
        family=sm.families.Poisson(),
        offset=np.log(np.asarray(exposure, dtype=float)),
    ).fit()
    return _annual_change(fit)


def annual_series(comparison: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for code, source in ANNUAL_SOURCES.items():
        rows = comparison.loc[
            (comparison.source_id == source)
            & (comparison.table_id == "annual")
            & (comparison.geography_code == code)
            & comparison.certificate_cases.notna()
        ].copy()
        if rows.empty or rows.period_start.duplicated().any():
            raise ValueError(f"{source}: no annual series or duplicate years")
        if not (rows.period_start == rows.period_end).all():
            raise ValueError(f"{source}: annual rows span more than one year")
        parts.append(rows)
    frame = with_surveillance_rate(pd.concat(parts, ignore_index=True)).rename(
        columns={"period_start": "year"}
    )
    missing = (
        frame.surveillance_cases.isna() | frame.surveillance_prevalence_per_10000.isna()
    )
    if missing.any():
        years = ", ".join(
            f"{row.geography_code} {row.year}"
            for row in iter_rows(frame.loc[missing], index=False)
        )
        raise ValueError(f"Annual series without surveillance counts: {years}")
    frame["certificate_expected"] = (
        frame.surveillance_prevalence_per_10000 * frame.certificate_live_births / 1e4
    )
    columns = [
        "source_id",
        "geography_code",
        "year",
        "surveillance_cases",
        "surveillance_live_births",
        "surveillance_printed_per_10000",
        "surveillance_prevalence_per_10000",
        "certificate_live_births",
        "certificate_cases",
        "certificate_prevalence_per_10000",
        "certificate_expected",
        "certificate_to_surveillance",
    ]
    return frame[columns].sort_values(["geography_code", "year"])


def annual_trends(series: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, part in series.groupby("geography_code", sort=False):
        first, last = part.iloc[0], part.iloc[-1]
        measures = {
            "certificate_to_surveillance": (
                part.certificate_cases,
                part.certificate_expected,
            ),
            "certificate_prevalence": (
                part.certificate_cases,
                part.certificate_live_births,
            ),
            # Texas prints no live births, so both rates use certificate births.
            "surveillance_prevalence": (
                part.surveillance_cases,
                part.certificate_live_births,
            ),
        }
        for measure, (y, exposure) in measures.items():
            rows.append(
                dict(
                    geography_code=code,
                    source_id=first.source_id,
                    counts=ANNUAL_OUTCOMES[str(code)],
                    first_year=int(first.year),
                    last_year=int(last.year),
                    measure=measure,
                    **trend(y, exposure, part.year),
                    pooled_ratio=pooled(part),
                    ratio_first=first.certificate_to_surveillance,
                    ratio_last=last.certificate_to_surveillance,
                )
            )
    return pd.DataFrame(rows)


def pooled_trend(series: pd.DataFrame, codes: Sequence[str]) -> dict[str, object]:
    """Common annual change in the ratio across registries.

    Poisson regression of certificate counts on a term for each state and one
    shared log-linear year term, with log surveillance-expected counts as the
    offset. Each state keeps its own level; the slope is pooled.
    """
    data = series.loc[series.geography_code.isin(codes)].reset_index(drop=True)
    missing = set(codes) - set(data.geography_code)
    if missing:
        raise ValueError(f"No annual series for {' '.join(sorted(missing))}")
    states = pd.get_dummies(data.geography_code, prefix="state", dtype=float)
    year = (data.year - data.year.mean()).astype(float).rename("year_centred")
    fit = sm.GLM(
        data.certificate_cases.to_numpy(dtype=float),
        pd.concat([states, year], axis=1),
        family=sm.families.Poisson(),
        offset=np.log(data.certificate_expected.to_numpy(dtype=float)),
    ).fit()
    return dict(
        geography_codes=" ".join(codes),
        first_year=int(data.year.min()),
        last_year=int(data.year.max()),
        state_years=len(data),
        **_annual_change(fit),
        pooled_ratio=pooled(data),
    )


def pooled_trends(series: pd.DataFrame) -> pd.DataFrame:
    """Pooled ratio trends for each scope in ``POOLED_TRENDS``."""
    rows = []
    for scope, codes, last_year in POOLED_TRENDS:
        part = series if last_year is None else series.loc[series.year <= last_year]
        rows.append(dict(scope=scope, **pooled_trend(part, codes)))
    return pd.DataFrame(rows)


def births_composition(
    states: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame
) -> pd.DataFrame:
    """The pooled ratio each year if only the spread of births changed.

    Holds each statewide programme's ratio and surveillance prevalence at
    their 2018-2022 values and weights them by that year's certificate
    births, so the result moves only as births shift between states.
    """
    fixed = states.loc[
        states.release == COMPOSITION_RELEASE,
        [
            "geography_code",
            "surveillance_prevalence_per_10000",
            "certificate_to_surveillance",
        ],
    ]
    births = state_year.assign(
        geography_code=state_year.state.map(GEOGRAPHY_CODES),
        births=pd.to_numeric(state_year.births, errors="coerce"),
    )
    if births.geography_code.isna().any():
        raise ValueError("WONDER state-year extract has unknown state names")
    if births.births.isna().any() or not births.births_status.eq("observed").all():
        raise ValueError("WONDER state-year extract has hidden or missing births")
    frame = fixed.merge(births, on="geography_code", how="left", validate="one_to_many")
    years = sorted(births.year.unique())
    counts = frame.groupby("year").geography_code.nunique().reindex(years)
    if counts.isna().any() or (counts != fixed.geography_code.nunique()).any():
        raise ValueError("Certificate births missing for some programme states")
    frame["expected"] = frame.surveillance_prevalence_per_10000 * frame.births / 1e4
    frame["implied"] = frame.expected * frame.certificate_to_surveillance
    out = frame.groupby("year").agg(
        states=("geography_code", "nunique"),
        certificate_births=("births", "sum"),
        expected_cases=("expected", "sum"),
        implied_certificate_cases=("implied", "sum"),
    )
    us = national.assign(births=pd.to_numeric(national.births)).set_index("year")
    if not set(out.index) <= set(us.index):
        raise ValueError("National births missing for some years")
    out["us_births"] = us.births.reindex(out.index)
    out["share_of_us_births"] = out.certificate_births / out.us_births
    out["pooled_ratio"] = out.implied_certificate_cases / out.expected_cases
    out["change_from_first_year"] = out.pooled_ratio / out.pooled_ratio.iloc[0] - 1
    return out.reset_index()


def wonder_race_groups(wonder: pd.DataFrame) -> pd.DataFrame:
    """Certificate births and counts by state and group, with bounds.

    Hispanic mothers of any race form one group. Non-Hispanic mothers are
    grouped by single race; Asian and Pacific Islander are combined. Mothers
    of more than one race and those with unknown Hispanic origin are left out.
    """
    frame = wonder.copy()
    frame["geography_code"] = frame.state.map(GEOGRAPHY_CODES)
    if frame.geography_code.isna().any():
        raise ValueError("WONDER race extract has unknown state names")
    hispanic = frame.hisp == "Hispanic or Latino"
    non_hispanic = frame.hisp == "Not Hispanic or Latino"
    frame["group"] = np.where(
        hispanic, "hispanic", frame.race6.map(WONDER_RACE_GROUPS).where(non_hispanic)
    )
    frame = frame.loc[frame.group.notna()].copy()
    if not set(frame.ds_cp_status) <= {"observed", "suppressed", "zero"}:
        raise ValueError("Unexpected WONDER status values")
    frame["suppressed"] = frame.ds_cp_status == "suppressed"
    frame["observed"] = pd.to_numeric(
        frame.ds_cp.where(~frame.suppressed), errors="coerce"
    ).fillna(0)
    frame["births_n"] = pd.to_numeric(frame.births, errors="coerce")
    frame["births_suppressed"] = frame.births_n.isna()
    out = (
        frame.groupby(["geography_code", "group"])
        .agg(
            certificate_births=("births_n", "sum"),
            births_suppressed=("births_suppressed", "any"),
            observed=("observed", "sum"),
            suppressed_cells=("suppressed", "sum"),
        )
        .reset_index()
    )
    low, high = WONDER_SUPPRESSED
    out["certificate_cases_lower"] = out.observed + low * out.suppressed_cells
    out["certificate_cases_upper"] = out.observed + high * out.suppressed_cells
    return out


def race_cells(
    estimates: pd.DataFrame, comparison: pd.DataFrame, wonder: pd.DataFrame
) -> pd.DataFrame:
    """Statewide NBDPN race groups beside pooled certificate counts."""
    statewide = comparison.loc[
        (comparison.source_id == RACE_RELEASE)
        & (comparison.table_id == "race_ethnicity")
        & comparison.statewide.fillna(False),
        "geography_code",
    ].unique()
    surveillance = estimates.loc[
        (estimates.source_id == RACE_RELEASE)
        & (estimates.table_id == "race_ethnicity")
        & (estimates.stratum_type == "maternal_race_ethnicity")
        & estimates.geography_code.isin(statewide)
        & estimates.stratum.isin(GROUPS),
        [
            "geography_code",
            "stratum",
            "period_start",
            "period_end",
            "cases",
            "cases_suppressed",
            "live_births",
            "prevalence_per_10000",
        ],
    ].rename(columns={"stratum": "group", "cases": "surveillance_cases"})
    frame = surveillance.merge(
        wonder_race_groups(wonder), on=["geography_code", "group"], how="inner"
    )
    printed = frame.live_births.notna() & (frame.live_births > 0)
    frame["surveillance_prevalence_per_10000"] = np.where(
        printed,
        1e4 * frame.surveillance_cases / frame.live_births,
        frame.prevalence_per_10000,
    )
    spread = frame.certificate_cases_upper - frame.certificate_cases_lower
    frame["usable"] = (
        ~frame.cases_suppressed.astype(bool)
        & (frame.surveillance_cases > 0)
        & frame.surveillance_prevalence_per_10000.notna()
        & ~frame.births_suppressed
        & (spread <= MAX_SUPPRESSION_RANGE * frame.certificate_cases_lower)
    )
    frame["certificate_expected"] = (
        frame.surveillance_prevalence_per_10000 * frame.certificate_births / 1e4
    )
    return frame.drop(columns=["cases_suppressed", "prevalence_per_10000"])


def race_model(cells: pd.DataFrame, count: str) -> tuple[pd.DataFrame, float]:
    """Within-state rate ratios of each group against the reference group.

    Poisson regression of certificate counts on a term for each state and
    each group, with log surveillance-expected counts as the offset.
    Intervals are widened by the Pearson dispersion when it is above one.
    """
    data = cells.reset_index(drop=True)
    states = pd.get_dummies(data.geography_code, prefix="state", dtype=float)
    groups = [g for g in GROUPS if g != REFERENCE_GROUP and (data.group == g).any()]
    x = pd.concat(
        [states, *[(data.group == g).astype(float).rename(g) for g in groups]], axis=1
    )
    fit = sm.GLM(
        data[count].to_numpy(dtype=float),
        x,
        family=sm.families.Poisson(),
        offset=np.log(data.certificate_expected.to_numpy(dtype=float)),
    ).fit()
    dispersion = max(1.0, fit.pearson_chi2 / fit.df_resid) if fit.df_resid else 1.0
    rows = []
    for g in groups:
        beta, se = fit.params[g], fit.bse[g] * np.sqrt(dispersion)
        rows.append(
            dict(
                group=g,
                states=int((data.group == g).sum()),
                rate_ratio=np.exp(beta),
                lower_95=np.exp(beta - Z95 * se),
                upper_95=np.exp(beta + Z95 * se),
            )
        )
    return pd.DataFrame(rows), dispersion


def race_summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Within-state rate ratios and plain pooled ratios at both bounds."""
    usable = cells.loc[cells.usable]
    out = []
    for bound in ("lower", "upper"):
        count = f"certificate_cases_{bound}"
        model, dispersion = race_model(usable, count)
        for g in GROUPS:
            part = usable.loc[usable.group == g]
            if part.empty:
                continue
            ratio = part[count] / part.certificate_expected
            row = dict(
                suppressed_cells_as=bound,
                group=g,
                states=len(part),
                certificate_cases=int(part[count].sum()),
                pooled_ratio=pooled(part, count),
                median_ratio=ratio.median(),
                pearson_dispersion=dispersion,
            )
            fitted = model.loc[model.group == g]
            if not fitted.empty:
                row.update(fitted.iloc[0][["rate_ratio", "lower_95", "upper_95"]])
            out.append(row)
    return pd.DataFrame(out)


def black_white_by_state(cells: pd.DataFrame) -> pd.DataFrame:
    """Black and White ratios by state, with hidden cells at their lower bound."""
    usable = cells.loc[cells.usable].assign(
        ratio=lambda f: f.certificate_cases_lower / f.certificate_expected
    )
    wide = usable.pivot(index="geography_code", columns="group", values="ratio")
    cases = usable.pivot(
        index="geography_code", columns="group", values="certificate_cases_lower"
    )
    frame = pd.DataFrame(
        {
            "nh_black_ratio_lower": wide["nh_black"],
            "nh_white_ratio_lower": wide["nh_white"],
            "nh_black_certificate_cases_lower": cases["nh_black"],
        }
    ).dropna()
    frame["black_to_white_lower"] = (
        frame.nh_black_ratio_lower / frame.nh_white_ratio_lower
    )
    frame[f"at_least_{MIN_STATE_CASES}_cases"] = (
        frame.nh_black_certificate_cases_lower >= MIN_STATE_CASES
    )
    return frame.reset_index().sort_values("black_to_white_lower")


def national_comparison(
    estimates: pd.DataFrame, national: pd.DataFrame, wonder: pd.DataFrame
) -> pd.DataFrame:
    """National certificate prevalence against published pooled estimates.

    The published estimates pool selected programmes and count all pregnancy
    outcomes those programmes include. The certificate side for groups sums
    the state extract for 2016-2024, whatever the estimate's years. Columns
    ending ``_lower`` set hidden cells to 1 and those ending ``_upper`` to 9;
    the two are equal for the national totals.
    """
    national = national.assign(
        births=pd.to_numeric(national.births), ds_cp=pd.to_numeric(national.ds_cp)
    )
    groups = wonder_race_groups(wonder).groupby("group").sum(numeric_only=True)
    rows = []
    for source, start, end in NATIONAL_ESTIMATES:
        published = estimates.loc[
            (estimates.source_id == source)
            & (estimates.geography_code == "US")
            & (estimates.prevalence_type == "crude")
            & (estimates.period_start == start)
            & (estimates.period_end == end)
        ]
        years = national.loc[national.year.between(start, end)]
        if len(years) != end - start + 1:
            raise ValueError(f"National certificate counts missing for {source}")
        total = published.loc[published.table_id == "pooled_crude"]
        if len(total) != 1:
            raise ValueError(f"{source}: expected one pooled crude total")
        cert = 1e4 * years.ds_cp.sum() / years.births.sum()
        surv = float(total.prevalence_per_10000.iloc[0])
        rows.append(
            dict(
                source_id=source,
                group="all",
                surveillance_years=f"{start}-{end}",
                certificate_years=f"{start}-{end}",
                certificate_births=int(years.births.sum()),
                certificate_cases_lower=int(years.ds_cp.sum()),
                certificate_cases_upper=int(years.ds_cp.sum()),
                certificate_per_10000_lower=cert,
                certificate_per_10000_upper=cert,
                surveillance_per_10000=surv,
                ratio_lower=cert / surv,
                ratio_upper=cert / surv,
            )
        )
        by_group = published.loc[published.stratum_type == "maternal_race_ethnicity"]
        unmatched = set(by_group.stratum) - set(groups.index)
        if unmatched:
            raise ValueError(
                f"{source}: no certificate group for {', '.join(sorted(unmatched))}"
            )
        for row in iter_rows(by_group, index=False):
            g = groups.loc[row.stratum]
            lower = 1e4 * g.certificate_cases_lower / g.certificate_births
            upper = 1e4 * g.certificate_cases_upper / g.certificate_births
            rows.append(
                dict(
                    source_id=source,
                    group=row.stratum,
                    surveillance_years=f"{start}-{end}",
                    certificate_years="2016-2024",
                    certificate_births=int(g.certificate_births),
                    certificate_cases_lower=int(g.certificate_cases_lower),
                    certificate_cases_upper=int(g.certificate_cases_upper),
                    certificate_per_10000_lower=lower,
                    certificate_per_10000_upper=upper,
                    surveillance_per_10000=row.prevalence_per_10000,
                    ratio_lower=lower / row.prevalence_per_10000,
                    ratio_upper=upper / row.prevalence_per_10000,
                )
            )
    return pd.DataFrame(rows)


def make_figure(out: Path, states: pd.DataFrame, series: pd.DataFrame) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=FIGSIZE_XL, layout="none")
    fig.subplots_adjust(wspace=0.3)
    part = states.loc[states.release == "2018-2022"]
    x_top = float(np.ceil(part.surveillance_prevalence_per_10000.max() / 5) * 5)
    y_top = float(np.ceil(part.certificate_prevalence_per_10000.max() / 5) * 5)
    for ratio in (0.25, 0.5, 1.0):
        end = min(x_top, y_top / ratio)
        left.plot([0, end], [0, ratio * end], color=MUTED_TEXT_COLOUR, lw=0.8, ls=":")
        left.annotate(
            f"{ratio:g}",
            (end, ratio * end),
            xytext=(-4, -2),
            textcoords="offset points",
            ha="right",
            va="top",
            color=MUTED_TEXT_COLOUR,
            fontsize=8,
        )
    left.scatter(
        part.surveillance_prevalence_per_10000,
        part.certificate_prevalence_per_10000,
        color=RECORDED_COLOUR,
        s=18,
        zorder=3,
    )
    # Label only the outlying states; the middle of the cloud is too dense.
    ratio = part.certificate_to_surveillance
    labelled = part.loc[(ratio < LABEL_RATIOS[0]) | (ratio > LABEL_RATIOS[1])]
    labelled = pd.concat(
        [labelled, part.loc[part.geography_code == SPREAD_OUTLIER]]
    ).drop_duplicates("geography_code")
    for row in iter_rows(labelled, index=False):
        left.annotate(
            row.geography_code,
            (
                row.surveillance_prevalence_per_10000,
                row.certificate_prevalence_per_10000,
            ),
            xytext=LABEL_OFFSETS.get(row.geography_code, (3, 2)),
            textcoords="offset points",
            fontsize=7,
        )
    left.set_xlim(0, x_top)
    left.set_ylim(0, y_top)
    left.set_xlabel("Surveillance per 10,000 live births")
    left.set_ylabel("Certificate per 10,000 live births")
    left.set_title("A. Statewide programmes, 2018-2022", loc="left", fontsize=11)
    markers = {"TX": "o", "NY": "s", "MI": "^"}
    for colour, (code, marker) in zip(CHART_COLOURS, markers.items(), strict=False):
        s = series.loc[series.geography_code == code]
        right.plot(
            s.year,
            s.certificate_to_surveillance,
            color=colour,
            marker=marker,
            lw=1.6,
            label=code,
        )
    ratio_top = series.certificate_to_surveillance.max()
    right.set_ylim(0, max(0.5, float(np.ceil(ratio_top * 10) / 10)))
    right.set_ylabel("Certificate / surveillance prevalence")
    right.set_title("B. Annual registry series", loc="left", fontsize=11)
    right.legend(frameon=False, fontsize=9, loc="lower left", ncols=3)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.01,
        -0.05,
        "Certificate: confirmed or pending checkbox, CDC WONDER. Dotted lines: "
        "ratio of certificate to surveillance prevalence. A labels states with "
        f"ratios below {LABEL_RATIOS[0]:g} or above {LABEL_RATIOS[1]:g}, and "
        f"{SPREAD_OUTLIER}.\nThe ratio is not recording sensitivity.",
        fontsize=8,
        color=MUTED_TEXT_COLOUR,
    )
    save_styled_figure(
        out,
        "surveillance_recording",
        fig=fig,
        dpi=DPI_FILE,
        bbox_inches="tight",
        svg=True,
        close=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("."),
        help="Directory that holds the data/ inputs (default: repository root)",
    )
    args = parser.parse_args(argv)
    init_script()
    out = args.output_dir or Path("output/surveillance_recording") / datetime.now(
        UTC
    ).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    paths = {name: args.data_dir / path for name, path in INPUTS.items()}
    hashes = {str(INPUTS[name]): sha256(path) for name, path in paths.items()}
    frames = load_inputs(paths)

    states = state_ratios(frames["comparison"], frames["profiles"])
    spread = spread_summary(states)
    methods = case_finding_summary(states)
    series = annual_series(frames["comparison"])
    trends = annual_trends(series)
    registry_trends = pooled_trends(series)
    composition = births_composition(
        states, frames["wonder_state_year"], frames["wonder_national"]
    )
    cells = race_cells(frames["estimates"], frames["comparison"], frames["wonder_race"])
    race = race_summary(cells)
    black_white = black_white_by_state(cells)
    national = national_comparison(
        frames["estimates"], frames["wonder_national"], frames["wonder_race"]
    )

    save_csv(states, out, "state_ratios.csv")
    save_csv(spread, out, "spread_summary.csv")
    save_csv(methods, out, "case_finding_summary.csv")
    save_csv(series, out, "annual_series.csv")
    save_csv(trends, out, "annual_trends.csv")
    save_csv(registry_trends, out, "registry_pooled_trends.csv")
    save_csv(composition, out, "births_composition.csv")
    save_csv(cells, out, "race_cells.csv")
    save_csv(race, out, "race_within_state.csv")
    save_csv(black_white, out, "black_white_by_state.csv")
    save_csv(national, out, "national_comparison.csv")
    make_figure(out, states, series)

    if {str(INPUTS[n]): sha256(p) for n, p in paths.items()} != hashes:
        raise RuntimeError("Input changed during analysis")
    snapshot = git_snapshot(Path.cwd())
    manifest = dict(
        ai_assisted="Claude Code (Opus 5.5)",
        generated_at=datetime.now(UTC).isoformat(),
        input_sha256=hashes,
        git_commit=snapshot.commit,
        git_dirty=snapshot.dirty,
        python=platform.python_version(),
        packages=package_versions(["numpy", "pandas", "statsmodels", "matplotlib"]),
        code_sha256={
            "scripts/analyse_surveillance_recording.py": sha256(
                Path(__file__).resolve()
            )
        },
        certificate="Confirmed or pending Down syndrome checkbox among live births by state of residence, CDC WONDER.",
        ratio="Certificate prevalence divided by surveillance prevalence; expected counts apply the surveillance rate to certificate births. Not recording sensitivity.",
        releases=RELEASES,
        statewide="Surveillance live births within 5% of certificate births, as in the comparison file.",
        spread_outlier=SPREAD_OUTLIER,
        annual_sources=ANNUAL_SOURCES,
        annual_trends="Poisson GLM, log-linear in centred year. Ratio: offset surveillance-expected counts. Certificate and surveillance rates: offset certificate births.",
        pooled_trends="Poisson GLM of certificate counts with one term per registry state and one shared log-linear year term, offset log surveillance-expected counts.",
        births_composition=f"Each statewide programme's {COMPOSITION_RELEASE} ratio and surveillance prevalence held fixed and weighted by each year's certificate births from CDC WONDER.",
        race_release=RACE_RELEASE,
        race_groups="Hispanic of any race; non-Hispanic White, Black, Asian or Pacific Islander and American Indian or Alaska Native by single race. Certificate counts pool 2016-2024; surveillance years are each programme's own.",
        wonder_suppressed=list(WONDER_SUPPRESSED),
        max_suppression_range=MAX_SUPPRESSION_RANGE,
        race_model="Poisson GLM with one term per state and per group, offset log surveillance-expected counts; non-Hispanic White reference. Run with hidden cells at 1 and at 9.",
        min_state_cases=MIN_STATE_CASES,
        intervals="95% Wald intervals, widened by the Pearson dispersion when above one.",
    )
    manifest["artefact_sha256"] = {
        p.name: sha256(p)
        for p in sorted(out.iterdir())
        if p.suffix in (".csv", ".png", ".svg")
    }
    write_text_atomically(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")

    with pd.option_context("display.width", 200):
        print(spread.round(3).to_string(index=False), flush=True)
        print(methods.round(3).to_string(index=False), flush=True)
        print(trends.round(3).to_string(index=False), flush=True)
        print(registry_trends.round(3).to_string(index=False), flush=True)
        print(composition.round(4).to_string(index=False), flush=True)
        print(race.round(3).to_string(index=False), flush=True)
        print(national.round(3).to_string(index=False), flush=True)
    print(f"Output: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
