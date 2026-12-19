# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Counts by maternal age and race beside the stage 1 state ratio model.

AI-assisted module by Claude Code (Fable 5.2).

Design: check 10 of ``notes/20261217-state-surveillance-model-design.md``.

The design writes check 10 for stage 2, which has a term for maternal age.
Stage 1 has one prevalence and one ratio for each state and year. It has no
term for maternal age or race. This module runs the part of the check that
stage 1 allows. It asks whether one prevalence and one ratio per state also
describe the groups within a state.

Maternal age
    The release tables print cases and live births for mothers under 35 and
    for mothers 35 or over. The check predicts how a window's cases divide
    between the two groups. It uses the window's live births in each group
    and one rate ratio between the groups, pooled over the other states. It
    also asks whether a programme's maternal ages help to predict its total,
    and whether the fit's prevalence follows them.

Race
    The later release prints cases and live births for non-Hispanic Black and
    non-Hispanic White mothers. CDC WONDER gives certificate counts for the
    same groups, pooled over the certificate years. With one ratio per
    state, the split of a state's certificate cases between the groups
    follows from their surveillance rates. The check predicts that split.
    Observed over predicted, for Black against White mothers, is the ratio
    for Black mothers over the ratio for White mothers within a state.

A state's own level cancels in both splits. So the fit enters only through
the extra spread it gives counts, and through its prevalence in the
comparison with maternal ages. The counts come from the tables that give the
fitted totals. The split between groups is the new information.

Stage 2 would predict the counts by age from Morris rates and each state's
births by single year of age. The repository holds no such births, and no
certificate counts by state and maternal age.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_INTERVAL_PROB,
    equal_tail_interval,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    StateRatioSpecification,
    _count_draws,
    _draws,
)
from dspopulations_us_birth_certificates.selection.state_ratio_checks import (
    WithheldWindows,
    _extra_cv,
    _log_error,
    _position,
    _window_draws,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    StateRatioInputs,
    _is_true,
)
from dspopulations_us_birth_certificates.surveillance.schema import GEOGRAPHY_CODES

DEFAULT_ESTIMATES = Path("data/surveillance/down-syndrome-estimates.csv")
DEFAULT_WONDER_STATE_RACE = Path(
    "data/us-births-wonder-state-race-pooled-2016-2024.csv"
)

AGE_TABLE = "maternal_age"
AGE_STRATUM = "maternal_age"
YOUNGER, OLDER = "lt35", "ge35"
AGE_GROUPS: tuple[str, ...] = (YOUNGER, OLDER)
# The live births of the two age groups must sum to the window's live births
# within this share. Two tables print age-group births that do not.
AGE_BIRTHS_TOLERANCE = 0.05

RACE_TABLE = "race_ethnicity"
RACE_STRATUM = "maternal_race_ethnicity"
WHITE, BLACK = "nh_white", "nh_black"
RACE_GROUPS: tuple[str, ...] = (WHITE, BLACK)
WONDER_RACE_GROUPS: dict[str, str] = {
    "White": WHITE,
    "Black or African American": BLACK,
}
WONDER_NOT_HISPANIC = "Not Hispanic or Latino"
RACE_LABELS: dict[str, str] = {WHITE: "White", BLACK: "Black"}
# Ratio for non-Hispanic Black against non-Hispanic White mothers within
# states, with its 95% interval. From the Poisson model of
# notes/20261211-surveillance-recording-evidence.md.
DECEMBER_BLACK_TO_WHITE: tuple[float, float, float] = (0.81, 0.72, 0.91)

_WINDOW_KEYS = ["source_id", "geography_code", "period_start", "period_end"]
_WONDER_RACE_COLUMNS = {
    "state",
    "race6",
    "hisp",
    "births",
    "births_status",
    "ds_cp",
    "ds_cp_status",
}
_STRATUM_COLUMNS = {
    *_WINDOW_KEYS,
    "table_id",
    "stratum_type",
    "stratum",
    "cases",
    "cases_suppressed",
    "live_births",
}


def strata_input_paths(data_dir: Path | str = ".") -> dict[str, Path]:
    """Tracked files the strata check reads, beside the inputs of the fit."""
    root = Path(data_dir)
    return {
        "surveillance_estimates": root / DEFAULT_ESTIMATES,
        "certificate_state_race": root / DEFAULT_WONDER_STATE_RACE,
    }


def load_wonder_state_race(path: Path = DEFAULT_WONDER_STATE_RACE) -> pd.DataFrame:
    """Certificate births and counts for the two race groups, by state.

    The extract pools the certificate years. A group is one cell of the
    extract: non-Hispanic mothers of a single race. ``cases`` is missing when
    the source hides the count, which it does for counts from 1 to 9.
    """
    frame = pd.read_csv(path, dtype=str)
    if missing := _WONDER_RACE_COLUMNS - set(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if unknown := set(frame["state"]) - set(GEOGRAPHY_CODES):
        raise ValueError(f"{path}: unknown state names {sorted(unknown)}")
    if not set(frame["ds_cp_status"]) <= {"observed", "suppressed", "zero"}:
        raise ValueError(f"{path}: unexpected count statuses")
    rows = frame.loc[
        (frame["hisp"] == WONDER_NOT_HISPANIC) & frame["race6"].isin(WONDER_RACE_GROUPS)
    ]
    if rows["births_status"].ne("observed").any():
        raise ValueError(f"{path}: births are hidden for a race group")
    hidden = rows["ds_cp_status"].eq("suppressed")
    cases = pd.to_numeric(rows["ds_cp"].where(rows["ds_cp_status"] == "observed"))
    cases = cases.mask(rows["ds_cp_status"] == "zero", 0)
    out = pd.DataFrame(
        {
            "geography_code": rows["state"].map(GEOGRAPHY_CODES),
            "group": rows["race6"].map(WONDER_RACE_GROUPS),
            "births": rows["births"].astype(int),
            "cases": cases.astype("Int64"),
            "hidden": hidden.astype(bool),
        }
    ).reset_index(drop=True)
    if out.duplicated(["geography_code", "group"]).any():
        raise ValueError(f"{path}: a state and race group appears twice")
    if out.loc[~out["hidden"], "cases"].isna().any():
        raise ValueError(f"{path}: a visible count is missing")
    return out


def load_strata_frames(data_dir: Path | str = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the surveillance estimates and the certificate counts by race."""
    paths = strata_input_paths(data_dir)
    estimates = pd.read_csv(paths["surveillance_estimates"], low_memory=False)
    return estimates, load_wonder_state_race(paths["certificate_state_race"])


def _stratum_lookup(
    estimates: pd.DataFrame, table: str, stratum_type: str, groups: Sequence[str]
) -> dict[tuple[str, str, int, int, str], Any]:
    """Rows of one stratified table, by window and group."""
    if missing := _STRATUM_COLUMNS - set(estimates.columns):
        raise ValueError(f"surveillance estimates missing columns: {sorted(missing)}")
    rows = estimates.loc[
        (estimates["table_id"] == table)
        & (estimates["stratum_type"] == stratum_type)
        & estimates["stratum"].isin(groups)
    ]
    if rows.duplicated([*_WINDOW_KEYS, "stratum"]).any():
        raise ValueError(f"{table}: a group appears twice for one programme and period")
    return {
        (
            str(row.source_id),
            str(row.geography_code),
            int(row.period_start),
            int(row.period_end),
            str(row.stratum),
        ): row
        for row in iter_rows(rows, index=False)
    }


def _printed_count(row: Any) -> int | None:
    """A group's case count, or nothing when the source hides it."""
    if _is_true(row.cases_suppressed) or pd.isna(row.cases):
        return None
    if row.cases < 0 or float(row.cases) != int(row.cases):
        raise ValueError("a case count must be a whole number")
    return int(row.cases)


def _printed_births(row: Any) -> int | None:
    """A group's live births, or nothing when the source prints none."""
    if pd.isna(row.live_births) or row.live_births <= 0:
        return None
    return int(row.live_births)


def age_group_windows(
    inputs: StateRatioInputs, estimates: pd.DataFrame
) -> pd.DataFrame:
    """Each fitted window beside its counts by maternal age group.

    One row per window of ``inputs.windows``, in the same order. The age
    counts come from the maternal age table of the release that printed the
    window. ``usable`` is false, with a ``reason``, when a count is missing
    or when the live births of the two groups do not sum to the window's
    live births. The cases of the two groups can sum to less than the
    window's cases, because some cases have no stated age.
    """
    lookup = _stratum_lookup(estimates, AGE_TABLE, AGE_STRATUM, AGE_GROUPS)
    low, high = 1.0 - AGE_BIRTHS_TOLERANCE, 1.0 + AGE_BIRTHS_TOLERANCE
    rows: list[dict[str, Any]] = []
    for window in iter_rows(inputs.windows, index=False):
        key = (
            str(window.source_id),
            str(window.geography_code),
            int(window.period_start),
            int(window.period_end),
        )
        found = {name: lookup.get((*key, name)) for name in AGE_GROUPS}
        counts: dict[str, int | None] = dict.fromkeys(AGE_GROUPS)
        births: dict[str, int | None] = dict.fromkeys(AGE_GROUPS)
        reason = None
        if any(row is None for row in found.values()):
            reason = "no counts by maternal age"
        else:
            counts = {name: _printed_count(row) for name, row in found.items()}
            births = {name: _printed_births(row) for name, row in found.items()}
            known_births = [value for value in births.values() if value is not None]
            known_counts = [value for value in counts.values() if value is not None]
            if len(known_counts) < len(AGE_GROUPS):
                reason = "an age group count is hidden"
            elif len(known_births) < len(AGE_GROUPS):
                reason = "live births by age group are not printed"
            elif not low <= sum(known_births) / float(window.live_births) <= high:
                reason = "live births by age group do not sum to the total"
            elif sum(known_counts) == 0:
                reason = "no case with a stated age"
        rows.append(
            {
                "geography_code": key[1],
                "state_idx": int(window.state_idx),
                "source_id": key[0],
                "period_start": key[2],
                "period_end": key[3],
                "outcome_group": str(window.outcome_group),
                "case_finding": str(window.case_finding),
                "cases": int(window.cases),
                "live_births": int(window.live_births),
                **{f"cases_{name}": counts[name] for name in AGE_GROUPS},
                **{f"live_births_{name}": births[name] for name in AGE_GROUPS},
                "usable": reason is None,
                "reason": reason,
            }
        )
    frame = pd.DataFrame(rows)
    for name in AGE_GROUPS:
        for column in (f"cases_{name}", f"live_births_{name}"):
            frame[column] = frame[column].astype("Int64")
    return frame


def race_group_states(
    inputs: StateRatioInputs, estimates: pd.DataFrame, wonder_race: pd.DataFrame
) -> pd.DataFrame:
    """Surveillance and certificate counts for the two race groups, by programme.

    One row per programme with a fitted window from the later release. The
    surveillance counts come from that release's table for the window. The
    certificate counts pool the certificate years. ``usable`` is false, with
    a ``reason``, when either source hides a count or gives no rate for a
    group.
    """
    release = inputs.rules.later_release
    windows = inputs.windows.loc[inputs.windows["source_id"] == release]
    if windows.empty:
        raise ValueError("no fitted window from the later release")
    required = {"geography_code", "group", "births", "cases", "hidden"}
    if missing := required - set(wonder_race.columns):
        raise ValueError(
            f"certificate counts by race missing columns: {sorted(missing)}"
        )
    lookup = _stratum_lookup(estimates, RACE_TABLE, RACE_STRATUM, RACE_GROUPS)
    certificate = {
        (str(row.geography_code), str(row.group)): row
        for row in iter_rows(wonder_race, index=False)
    }
    rows: list[dict[str, Any]] = []
    for window in iter_rows(windows, index=False):
        code = str(window.geography_code)
        start, end = int(window.period_start), int(window.period_end)
        record: dict[str, Any] = {
            "geography_code": code,
            "state_idx": int(window.state_idx),
            "source_id": release,
            "period_start": start,
            "period_end": end,
        }
        reason = None
        recorded_cases = 0
        for group in RACE_GROUPS:
            label = RACE_LABELS[group]
            printed = lookup.get((release, code, start, end, group))
            recorded = certificate.get((code, group))
            cases = None if printed is None else _printed_count(printed)
            births = None if printed is None else _printed_births(printed)
            hidden = recorded is not None and bool(recorded.hidden)
            visible = recorded is not None and not hidden
            record[f"surveillance_cases_{group}"] = cases
            record[f"surveillance_live_births_{group}"] = births
            record[f"certificate_births_{group}"] = (
                None if recorded is None else int(recorded.births)
            )
            record[f"certificate_cases_{group}"] = (
                int(recorded.cases) if visible else None
            )
            if visible:
                recorded_cases += int(recorded.cases)
            if reason is not None:
                continue
            if printed is None:
                reason = f"no surveillance count for {label} mothers"
            elif cases is None:
                reason = f"the surveillance count for {label} mothers is hidden"
            elif cases == 0:
                reason = f"no surveillance case for {label} mothers"
            elif births is None:
                reason = f"no surveillance live births for {label} mothers"
            elif recorded is None:
                reason = f"no certificate count for {label} mothers"
            elif hidden:
                reason = f"the certificate count for {label} mothers is hidden"
        if reason is None and recorded_cases == 0:
            reason = "no certificate case in either group"
        rows.append({**record, "usable": reason is None, "reason": reason})
    frame = pd.DataFrame(rows)
    for group in RACE_GROUPS:
        for name in (
            "surveillance_cases",
            "surveillance_live_births",
            "certificate_births",
            "certificate_cases",
        ):
            frame[f"{name}_{group}"] = frame[f"{name}_{group}"].astype("Int64")
    return frame


def _float(frame: pd.DataFrame, column: str) -> np.ndarray:
    return frame[column].astype("Float64").to_numpy(dtype=float, na_value=np.nan)


def pooled_rate_ratio(windows: pd.DataFrame) -> float:
    """Rate for mothers 35 or over divided by the rate for mothers under 35.

    Cases and live births are pooled over ``windows`` before dividing.
    """
    older = _float(windows, f"cases_{OLDER}").sum() / (
        _float(windows, f"live_births_{OLDER}").sum()
    )
    younger = _float(windows, f"cases_{YOUNGER}").sum() / (
        _float(windows, f"live_births_{YOUNGER}").sum()
    )
    if not (older > 0 and younger > 0):
        raise ValueError("the pooled rate ratio needs cases in both age groups")
    return float(older / younger)


def _check_age_windows(inputs: StateRatioInputs, age_windows: pd.DataFrame) -> None:
    same = len(age_windows) == len(inputs.windows) and all(
        (age_windows[column].to_numpy() == inputs.windows[column].to_numpy()).all()
        for column in _WINDOW_KEYS
    )
    if not same:
        raise ValueError("age_windows must hold the fitted windows in their order")


def _fitted_windows(
    idata: Any,
    inputs: StateRatioInputs,
    spec: StateRatioSpecification,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draws of each fitted window's expected count and programme-type effect."""
    fitted = WithheldWindows(
        inputs.windows, np.asarray(inputs.window_weights, dtype=float)
    )
    return _window_draws(idata, fitted, spec, rng)


def predict_age_groups(
    idata: Any,
    inputs: StateRatioInputs,
    age_windows: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Predict how each window's cases divide between the two age groups.

    ``age_windows`` is the frame ``age_group_windows`` returns. For a usable
    window the prediction uses the share of its live births to mothers 35 or
    over and one rate ratio between the age groups. The rate ratio pools the
    usable windows of the other states. The predicted share of cases to
    mothers 35 or over follows from the two.

    The interval is for the observed share among the cases with a stated
    age. It allows for chance in both counts, and it gives each age group
    the extra spread that the fit gives a window total.

    Two reference predictions of the window total use no model. The first is
    the pooled rate of the other states' windows, as in the leave-one-state-
    out check. The second scales it by ``age_expected_relative``: the rate
    the window's maternal ages imply, over the same for the other states.
    """
    spec = specification or StateRatioSpecification()
    _check_age_windows(inputs, age_windows)
    rng = np.random.default_rng(seed)
    usable = age_windows["usable"].to_numpy(dtype=bool)
    if not usable.any():
        raise ValueError("no window has usable counts by maternal age")
    expected, effect = _fitted_windows(idata, inputs, spec, rng)
    extra_cv = _extra_cv(idata, "surveillance_extra_cv", spec)
    n_draw = expected.shape[0]

    codes = age_windows["geography_code"].to_numpy()
    cases = age_windows["cases"].to_numpy(dtype=float)
    births = age_windows["live_births"].to_numpy(dtype=float)
    older_cases = _float(age_windows, f"cases_{OLDER}")
    younger_cases = _float(age_windows, f"cases_{YOUNGER}")
    older_births = _float(age_windows, f"live_births_{OLDER}")
    younger_births = _float(age_windows, f"live_births_{YOUNGER}")
    age_births = older_births + younger_births
    stated = older_cases + younger_cases
    birth_share = older_births / age_births

    columns = (
        "pooled_rate_ratio",
        "predicted_share_ge35",
        "predicted_lower",
        "predicted_upper",
        "position",
        "age_expected_relative",
        "reference_mean",
    )
    values = {name: np.full(len(age_windows), np.nan) for name in columns}
    for index in range(len(age_windows)):
        other_state = codes != codes[index]
        if not other_state.any():
            raise ValueError(
                f"no window from another state to compare with {codes[index]}"
            )
        values["reference_mean"][index] = (
            births[index] * cases[other_state].sum() / births[other_state].sum()
        )
        if not usable[index]:
            continue
        other = usable & other_state
        if not other.any():
            raise ValueError(
                f"no usable window from another state to compare with {codes[index]}"
            )
        ratio = pooled_rate_ratio(age_windows.loc[other])
        # The rate a programme's maternal ages imply, over the under-35 rate.
        relative = 1.0 + (ratio - 1.0) * birth_share
        average = (age_births[other] * relative[other]).sum() / age_births[other].sum()
        share = ratio * birth_share[index] / relative[index]
        means = stated[index] * np.array([share, 1.0 - share])
        if extra_cv is None:
            older_drawn = rng.poisson(means[0], size=n_draw)
            younger_drawn = rng.poisson(means[1], size=n_draw)
        else:
            older_drawn = _count_draws(rng, np.full(n_draw, means[0]), extra_cv)
            younger_drawn = _count_draws(rng, np.full(n_draw, means[1]), extra_cv)
        total = older_drawn + younger_drawn
        drawn = older_drawn[total > 0] / total[total > 0]
        lower, upper = equal_tail_interval(drawn, prob=prob)
        observed = older_cases[index] / stated[index]
        values["pooled_rate_ratio"][index] = ratio
        values["predicted_share_ge35"][index] = share
        values["predicted_lower"][index] = lower
        values["predicted_upper"][index] = upper
        values["position"][index] = _position(drawn[:, None], np.array([observed]))[0]
        values["age_expected_relative"][index] = relative[index] / average

    percent = interval_percent(prob)
    out = age_windows.copy()
    out["stated_age_cases"] = pd.array(
        np.where(usable, stated, np.nan), dtype="Float64"
    ).astype("Int64")
    out["live_birth_share_ge35"] = np.where(usable, birth_share, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        observed_ratio = (older_cases / older_births) / (younger_cases / younger_births)
        observed_share = older_cases / stated
    out["observed_rate_ratio"] = np.where(
        usable & np.isfinite(observed_ratio), observed_ratio, np.nan
    )
    out["pooled_rate_ratio"] = values["pooled_rate_ratio"]
    out["observed_share_ge35"] = np.where(usable, observed_share, np.nan)
    out["predicted_share_ge35"] = values["predicted_share_ge35"]
    out[f"predicted_share_lower_{percent}"] = values["predicted_lower"]
    out[f"predicted_share_upper_{percent}"] = values["predicted_upper"]
    inside = (out["observed_share_ge35"] >= values["predicted_lower"]) & (
        out["observed_share_ge35"] <= values["predicted_upper"]
    )
    out["covered"] = pd.array(np.where(usable, inside, np.nan), dtype="boolean")
    out["position"] = values["position"]
    out["age_expected_relative"] = values["age_expected_relative"]
    out["reference_mean"] = values["reference_mean"]
    out["reference_log_error"] = _log_error(values["reference_mean"], cases)
    out["age_reference_mean"] = (
        values["reference_mean"] * values["age_expected_relative"]
    )
    out["age_reference_log_error"] = _log_error(
        out["age_reference_mean"].to_numpy(dtype=float), cases
    )
    out["fitted_rate_per_10000"] = 1e4 * (expected / births).mean(axis=0)
    out["fitted_prevalence_per_10000"] = 1e4 * (
        expected / (births * np.exp(effect))
    ).mean(axis=0)
    return out


def _mean_abs(frame: pd.DataFrame, column: str) -> float:
    errors = frame[column].dropna()
    return float(errors.abs().mean()) if len(errors) else np.nan


def summarise_age_groups(
    predictions: pd.DataFrame,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    groupings: Sequence[str] = ("source_id", "outcome_group", "case_finding"),
) -> pd.DataFrame:
    """Coverage of the split and the two reference errors, by grouping.

    Only usable windows count. ``pooled_rate_ratio`` pools the windows of the
    row, so it shows how the ratio between the age groups differs by release
    and by programme type.
    """
    usable = predictions.loc[predictions["usable"]]
    groups: list[tuple[str, str, pd.DataFrame]] = [("all", "all", usable)]
    for column in groupings:
        groups.extend(
            (column, str(level), frame)
            for level, frame in usable.groupby(column, sort=True)
        )
    rows = []
    for grouping, level, frame in groups:
        covered = frame["covered"].dropna()
        ratios = frame["observed_rate_ratio"].dropna()
        rows.append(
            {
                "grouping": grouping,
                "level": level,
                "programmes": int(frame["geography_code"].nunique()),
                "windows": len(frame),
                "nominal_coverage": prob,
                "coverage": float(covered.astype(float).mean())
                if len(covered)
                else np.nan,
                "pooled_rate_ratio": pooled_rate_ratio(frame),
                "median_rate_ratio": float(ratios.median()) if len(ratios) else np.nan,
                "reference_mean_abs_log_error": _mean_abs(frame, "reference_log_error"),
                "age_reference_mean_abs_log_error": _mean_abs(
                    frame, "age_reference_log_error"
                ),
            }
        )
    return pd.DataFrame(rows)


def age_prevalence_relation(
    idata: Any,
    inputs: StateRatioInputs,
    age_windows: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """How far the fit's prevalence follows each programme's maternal ages.

    Each programme contributes its latest usable window. The age-expected
    rate of a window is ``1 + (ratio - 1) * share``: the rate its maternal
    ages imply, over the rate for mothers under 35. ``ratio`` is the pooled
    rate ratio of those windows and ``share`` is the share of the window's
    live births to mothers 35 or over.

    The fit's prevalence is the window mean for the reference programme
    type, so the programme-type terms are already taken out. Every measure
    is computed on each posterior draw across programmes:

    - ``correlation`` of log prevalence with the log age-expected rate;
    - ``slope`` of log prevalence on the log age-expected rate. A slope of
      one means prevalence moves in step with the maternal ages;
    - ``sd_log_prevalence``, the spread of log prevalence across programmes;
    - ``sd_log_prevalence_age_adjusted``, the same after dividing prevalence
      by the age-expected rate.

    Two more rows have no interval: the spread of the log age-expected rate,
    and the correlation of the log observed rate with it.
    """
    spec = specification or StateRatioSpecification()
    _check_age_windows(inputs, age_windows)
    rng = np.random.default_rng(seed)
    # Number the rows by position. The same numbers then pick the columns of
    # the draws, whatever index ``age_windows`` carries.
    ordered = age_windows.reset_index(drop=True)
    usable = ordered.loc[ordered["usable"]]
    latest = (
        usable.sort_values("period_end").groupby("geography_code", sort=True).tail(1)
    )
    chosen = np.sort(latest.index.to_numpy())
    if len(chosen) < 3:
        raise ValueError("the relation needs usable windows from three programmes")
    windows = ordered.iloc[chosen]
    ratio = pooled_rate_ratio(windows)
    older = _float(windows, f"live_births_{OLDER}")
    share = older / (older + _float(windows, f"live_births_{YOUNGER}"))
    log_age = np.log(1.0 + (ratio - 1.0) * share)
    centred_age = log_age - log_age.mean()
    spread_age = float(centred_age @ centred_age)
    if spread_age == 0.0:
        raise ValueError("the programmes have the same maternal ages")

    expected, effect = _fitted_windows(idata, inputs, spec, rng)
    births = inputs.windows["live_births"].to_numpy(dtype=float)
    log_prevalence = np.log(expected / (births * np.exp(effect)))[:, chosen]
    centred = log_prevalence - log_prevalence.mean(axis=1, keepdims=True)
    cross = centred @ centred_age
    spread = np.sqrt((centred**2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = cross / (np.sqrt(spread_age) * spread)
    observed = np.log(
        windows["cases"].to_numpy(dtype=float)
        / windows["live_births"].to_numpy(dtype=float)
    )
    draws = {
        "correlation": correlation,
        "slope": cross / spread_age,
        "sd_log_prevalence": log_prevalence.std(axis=1, ddof=1),
        "sd_log_prevalence_age_adjusted": (log_prevalence - log_age).std(
            axis=1, ddof=1
        ),
    }
    percent = interval_percent(prob)
    rows = []
    for measure, values in draws.items():
        lower, upper = equal_tail_interval(values, prob=prob, nan=True)
        rows.append(
            {
                "measure": measure,
                "value": float(np.nanmean(values)),
                f"lower_{percent}": float(lower),
                f"upper_{percent}": float(upper),
            }
        )
    fixed = {
        "sd_log_age_expected": float(log_age.std(ddof=1)),
        "observed_correlation": float(np.corrcoef(observed, log_age)[0, 1]),
    }
    rows.extend(
        {
            "measure": measure,
            "value": value,
            f"lower_{percent}": np.nan,
            f"upper_{percent}": np.nan,
        }
        for measure, value in fixed.items()
    )
    out = pd.DataFrame(rows)
    out["programmes"] = len(chosen)
    out["pooled_rate_ratio"] = ratio
    return out


def predict_race_split(
    idata: Any,
    inputs: StateRatioInputs,
    race_states: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict how a state's certificate cases divide between the race groups.

    ``race_states`` is the frame ``race_group_states`` returns. Stage 1 gives
    a state one ratio of certificate to surveillance prevalence. A group's
    expected certificate cases are then its certificate births, times its
    surveillance rate, times that ratio. The ratio is the same for both
    groups, so it cancels in the split. The predicted share of cases to
    Black mothers therefore needs no fitted value.

    The interval is for the observed share among the certificate cases of
    the two groups. It allows for chance in both surveillance counts, with a
    gamma distribution for each rate, and in both certificate counts. It
    also gives each group the extra spread that the fit gives certificate
    counts. That spread applies to each year, so a count pooled over the
    certificate years has less of it.

    ``black_to_white`` is observed over expected cases for Black mothers,
    divided by the same for White mothers. It is the ratio for Black mothers
    over the ratio for White mothers in that state.

    Returns the table by programme and a one-row summary. The summary pools
    the usable programmes: ``pooled_black_to_white`` divides observed over
    predicted cases for Black mothers by the same for White mothers. Its
    interval is the range of that value if one ratio per state held. The
    summary also carries the December estimate for comparison.
    """
    spec = specification or StateRatioSpecification()
    rng = np.random.default_rng(seed)
    usable = race_states["usable"].to_numpy(dtype=bool)
    if not usable.any():
        raise ValueError("no programme has usable counts for both race groups")
    prevalence = _draws(idata, "surveillance_prevalence")
    ratio = _draws(idata, "ratio")
    n_draw = len(ratio)
    extra_cv = _extra_cv(idata, "certificate_extra_cv", spec)
    pooled_cv = None
    if extra_cv is not None:
        first = inputs.certificate_years[0] - inputs.years[0]
        births = inputs.births_by_state_year
        yearly = births * prevalence[:, :, first : first + births.shape[1]] * ratio
        # Extra spread of a count pooled over years that each have ``extra_cv``.
        pooled_cv = (
            extra_cv[:, None] * np.sqrt((yearly**2).sum(axis=2)) / yearly.sum(axis=2)
        )

    def column(name: str, group: str) -> np.ndarray:
        return _float(race_states, f"{name}_{group}")

    counts = {group: column("certificate_cases", group) for group in RACE_GROUPS}
    births_by_group = {
        group: column("certificate_births", group) for group in RACE_GROUPS
    }
    surveillance = {
        group: (
            column("surveillance_cases", group),
            column("surveillance_live_births", group),
        )
        for group in RACE_GROUPS
    }
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = {
            group: births_by_group[group]
            * surveillance[group][0]
            / surveillance[group][1]
            for group in RACE_GROUPS
        }
        total = counts[BLACK] + counts[WHITE]
        observed_share = counts[BLACK] / total
        predicted_share = expected[BLACK] / (expected[BLACK] + expected[WHITE])
        black_to_white = (counts[BLACK] / expected[BLACK]) / (
            counts[WHITE] / expected[WHITE]
        )

    state_index = race_states["state_idx"].to_numpy(dtype=int)
    lower = np.full(len(race_states), np.nan)
    upper = np.full(len(race_states), np.nan)
    position = np.full(len(race_states), np.nan)
    drawn_black = np.zeros(n_draw)
    for index in np.flatnonzero(usable):
        drawn_expected = {
            group: births_by_group[group][index]
            * rng.gamma(
                surveillance[group][0][index] + 0.5,
                1.0 / surveillance[group][1][index],
                size=n_draw,
            )
            for group in RACE_GROUPS
        }
        share = drawn_expected[BLACK] / (drawn_expected[BLACK] + drawn_expected[WHITE])
        means = total[index] * np.stack([share, 1.0 - share])
        if pooled_cv is None:
            black, white = rng.poisson(means[0]), rng.poisson(means[1])
        else:
            spread = pooled_cv[:, state_index[index]]
            black = _count_draws(rng, means[0], spread)
            white = _count_draws(rng, means[1], spread)
        both = black + white
        drawn = np.where(both > 0, black / np.maximum(both, 1), share)
        lower[index], upper[index] = equal_tail_interval(drawn, prob=prob)
        position[index] = _position(drawn[:, None], np.array([observed_share[index]]))[
            0
        ]
        drawn_black += total[index] * drawn

    percent = interval_percent(prob)
    out = race_states.copy()
    out["observed_share_nh_black"] = np.where(usable, observed_share, np.nan)
    out["predicted_share_nh_black"] = np.where(usable, predicted_share, np.nan)
    out[f"predicted_share_lower_{percent}"] = lower
    out[f"predicted_share_upper_{percent}"] = upper
    inside = (observed_share >= lower) & (observed_share <= upper)
    out["covered"] = pd.array(np.where(usable, inside, np.nan), dtype="boolean")
    out["position"] = position
    out["black_to_white"] = np.where(
        usable & np.isfinite(black_to_white), black_to_white, np.nan
    )

    predicted_black = float((total * predicted_share)[usable].sum())
    predicted_white = float((total * (1.0 - predicted_share))[usable].sum())
    observed_black = float(counts[BLACK][usable].sum())
    observed_white = float(counts[WHITE][usable].sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        drawn_pooled = (drawn_black / predicted_black) / (
            (total[usable].sum() - drawn_black) / predicted_white
        )
    pooled_lower, pooled_upper = equal_tail_interval(
        drawn_pooled[np.isfinite(drawn_pooled)], prob=prob
    )
    within = out["black_to_white"].dropna()
    estimate, december_lower, december_upper = DECEMBER_BLACK_TO_WHITE
    summary = pd.DataFrame(
        [
            {
                "programmes": int(usable.sum()),
                "programmes_not_usable": int((~usable).sum()),
                "certificate_cases_nh_black": observed_black,
                "certificate_cases_nh_white": observed_white,
                "predicted_cases_nh_black": predicted_black,
                "predicted_cases_nh_white": predicted_white,
                "pooled_black_to_white": (observed_black / predicted_black)
                / (observed_white / predicted_white),
                f"one_ratio_lower_{percent}": float(pooled_lower),
                f"one_ratio_upper_{percent}": float(pooled_upper),
                "nominal_coverage": prob,
                "coverage": float(out["covered"].dropna().astype(float).mean()),
                "median_state_ratio": float(within.median()),
                "states_below_one": int((within < 1).sum()),
                "december_estimate": estimate,
                "december_lower_95": december_lower,
                "december_upper_95": december_upper,
            }
        ]
    )
    return out, summary


__all__ = [
    "AGE_BIRTHS_TOLERANCE",
    "AGE_GROUPS",
    "AGE_STRATUM",
    "AGE_TABLE",
    "DECEMBER_BLACK_TO_WHITE",
    "DEFAULT_ESTIMATES",
    "DEFAULT_WONDER_STATE_RACE",
    "RACE_GROUPS",
    "RACE_STRATUM",
    "RACE_TABLE",
    "age_group_windows",
    "age_prevalence_relation",
    "load_strata_frames",
    "load_wonder_state_race",
    "pooled_rate_ratio",
    "predict_age_groups",
    "predict_race_split",
    "race_group_states",
    "strata_input_paths",
    "summarise_age_groups",
]
