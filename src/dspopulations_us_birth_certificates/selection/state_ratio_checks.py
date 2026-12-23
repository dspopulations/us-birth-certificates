# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Held-out checks for the stage 1 state ratio model.

AI-assisted module by Claude Code (Fable 5.2).

Design: checks 6 to 9 and check 11 of
``notes/20261217-state-surveillance-model-design.md``. Check 10 is in
``state_ratio_strata.py``.

Leave one state out
    Withhold every surveillance window of one state. Fit the other windows and
    all certificate counts. Predict the withheld counts. The fit then treats
    the state as it treats a state with no programme. So this tests the step
    from states with a programme to the rest.

Forward in time
    Withhold certificate counts after a cut year, and surveillance windows
    that end after it. Predict the withheld state-year counts. Compare a model
    with a trend in each state's ratio against one with a constant ratio.

Each prediction is scored three ways. Coverage is the share of counts inside
the predictive interval. The log error is the log of predicted over observed.
The log score is the log of the predicted probability of the observed count;
a higher score is better.

A withheld surveillance window also gets a reference prediction that uses no
model: the pooled rate of the other states' windows. The model's error beside
the reference error shows what a state's certificate counts and programme
type add.

Two more checks compare a fit of every count with counts it did not read.
These counts come from programmes whose totals are in the fit, and they share
years with those totals. So they are not independent of the fit. A large
error points to revised counts, changed methods or a wrong trend. A small
error is weak evidence.

Annual registries
    Texas, New York and Michigan publish a count for each year. Predict each
    count, and the ratio of certificate prevalence to registry prevalence.
    Compare the annual change of each series with the change the fit implies.

Other releases
    Predict the totals of releases whose periods overlap the fitted windows.

Linked studies
    Two studies linked certificates to a programme's live-born cases, in
    metropolitan Atlanta and in Florida. Set the fit's ratio for the state
    beside each study's ratio of certificate entries to cases. The studies
    cover earlier years, so this tests plausibility only.

A check that passes shows that the model predicts counts it did not see. It
does not show what the ratio means.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_INTERVAL_PROB,
    equal_tail_interval,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    EXTRA_VARIANCE_FLOOR,
    StateRatioSpecification,
    extra_cv_draws,
    hidden_range_draws,
    ratio_trend_draws,
    replicate_counts,
    stacked_draws,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OUTCOME_GROUPS,
    StateRatioInputs,
    StateRatioRules,
)

# Releases whose windows end by 2020, for the forward-in-time check.
FORWARD_EARLIER_RELEASE = "nbdpn_2018_supplement_pdf"
FORWARD_LATER_RELEASE = "nbdpn_2024_data_directory_pdf"
FORWARD_LAST_YEAR = 2020
FORWARD_LATENT_START = 2011
# Columns of ``release_windows`` that describe a total's link to the fit.
RELEASE_FLAGS: tuple[str, ...] = (
    "weighting",
    "in_fit",
    "fitted_windows",
    "period_years",
    "shared_years",
    "definition_differs",
)


@dataclass(frozen=True)
class WithheldWindows:
    """Surveillance windows left out of a fit, with their year weights."""

    windows: pd.DataFrame
    weights: np.ndarray


@dataclass(frozen=True)
class LinkedStudy:
    """A study that linked birth certificates to a programme's live-born cases.

    ``cases`` is the number of live-born cases the programme held and
    ``recorded`` is how many of them the certificate recorded. The positive
    predictive value is the share of certificate entries that were cases.
    """

    study: str
    geography_code: str
    area: str
    first_year: int
    last_year: int
    certificate_revision: int
    cases: int
    recorded: int
    positive_predictive_value: float

    def __post_init__(self) -> None:
        if not 0 < self.recorded <= self.cases:
            raise ValueError("recorded must lie between 1 and cases")
        if not 0 < self.positive_predictive_value <= 1:
            raise ValueError("positive_predictive_value must lie between 0 and 1")
        if self.first_year > self.last_year:
            raise ValueError("first_year must not follow last_year")

    @property
    def sensitivity(self) -> float:
        """Share of the programme's cases that the certificate recorded."""
        return self.recorded / self.cases

    @property
    def certificate_to_cases(self) -> float:
        """Certificate entries, right or wrong, for each live-born case."""
        return self.sensitivity / self.positive_predictive_value


# Figures from notes/20260804-salemi-boulet-study-area-transport.md. That note
# records that the Florida rows come from an earlier extraction, which the
# public abstract does not confirm.
LINKED_STUDIES: tuple[LinkedStudy, ...] = (
    LinkedStudy(
        study="Boulet 2011",
        geography_code="GA",
        area="metropolitan Atlanta",
        first_year=1995,
        last_year=2005,
        certificate_revision=1989,
        cases=625,
        recorded=113,
        positive_predictive_value=113 / 116,
    ),
    LinkedStudy(
        study="Salemi 2017",
        geography_code="FL",
        area="Florida",
        first_year=2007,
        last_year=2011,
        certificate_revision=2003,
        cases=1478,
        recorded=364,
        positive_predictive_value=0.873,
    ),
)


def forward_rules(
    *,
    earlier_release: str | None = FORWARD_EARLIER_RELEASE,
    later_release: str = FORWARD_LATER_RELEASE,
    latent_start: int = FORWARD_LATENT_START,
    latent_end: int = 2024,
) -> StateRatioRules:
    """Input rules for the forward-in-time check.

    The main fit uses windows that run to 2022. This check needs windows that
    end by the cut year, so it reads two earlier releases.
    """
    return StateRatioRules(
        earlier_release=earlier_release,
        later_release=later_release,
        latent_years=(latent_start, latent_end),
    )


def programme_codes(inputs: StateRatioInputs, named: Sequence[str]) -> list[str]:
    """Postal codes of the states to leave out, one fit for each.

    With no name, every state with a fitted window. A code that has no such
    window, or that appears twice, is an error. Call this before the first
    fit, so that a wrong code does not stop a run part of the way through.
    """
    fitted = sorted(str(code) for code in inputs.windows["geography_code"].unique())
    codes = [code.upper() for code in named] or fitted
    if missing := set(codes) - set(fitted):
        raise ValueError(f"no fitted surveillance window for: {sorted(missing)}")
    if len(set(codes)) != len(codes):
        raise ValueError(f"a state is named twice: {codes}")
    return codes


def withhold_surveillance(
    inputs: StateRatioInputs, codes: Sequence[str]
) -> tuple[StateRatioInputs, WithheldWindows]:
    """Remove every surveillance window of the named states from the inputs."""
    wanted = {str(code).upper() for code in codes}
    missing = wanted - set(inputs.windows["geography_code"])
    if not wanted or missing:
        raise ValueError(f"no fitted surveillance window for: {sorted(missing)}")
    held = inputs.windows["geography_code"].isin(wanted).to_numpy()
    if held.all():
        raise ValueError("at least one surveillance window must stay in the fit")
    weights = np.asarray(inputs.window_weights, dtype=float)
    training = replace(
        inputs,
        windows=inputs.windows.loc[~held].reset_index(drop=True),
        window_weights=weights[~held],
    )
    withheld = WithheldWindows(
        windows=inputs.windows.loc[held].reset_index(drop=True), weights=weights[held]
    )
    return training, withheld


def withhold_certificate_years(
    inputs: StateRatioInputs, last_year: int
) -> tuple[StateRatioInputs, pd.DataFrame]:
    """Keep certificate counts up to ``last_year`` and windows that end by it.

    Returns the inputs to fit and the withheld certificate cells.
    """
    cells = inputs.cells
    keep = (cells["year"] <= last_year).to_numpy()
    if keep.all() or not keep.any():
        raise ValueError("last_year must split the certificate years")
    window_keep = (inputs.windows["period_end"] <= last_year).to_numpy()
    if not window_keep.any():
        raise ValueError(f"no surveillance window ends by {last_year}")
    training = replace(
        inputs,
        cells=cells.loc[keep].reset_index(drop=True),
        windows=inputs.windows.loc[window_keep].reset_index(drop=True),
        window_weights=np.asarray(inputs.window_weights, dtype=float)[window_keep],
    )
    return training, cells.loc[~keep].reset_index(drop=True)


def sample_posterior(model: Any, config: Any) -> Any:
    """Run NUTS only. These checks need no prior or replicated groups."""
    import pymc as pm

    with model:
        return pm.sample(
            draws=config.draws,
            tune=config.tune,
            chains=config.chains,
            target_accept=config.target_accept,
            random_seed=config.random_seed,
            nuts_sampler=config.nuts_sampler,
            progressbar=False,
        )


def _type_effects(
    idata: Any,
    name: str,
    levels: Sequence[str],
    reference: str,
    sigma: float,
    rng: np.random.Generator,
    n_draw: int,
) -> np.ndarray:
    """Effect draws for every level of one programme-type term.

    A level with no window in the fit has no posterior. It takes draws from
    the prior, so the prediction carries that uncertainty.
    """
    out = rng.normal(0.0, sigma, size=(n_draw, len(levels)))
    out[:, levels.index(reference)] = 0.0
    if f"{name}_effect" in idata["posterior"]:
        draws = stacked_draws(idata, f"{name}_effect")
        contrasts = idata["posterior"][f"{name}_contrast"].values
        for column, value in enumerate(contrasts):
            out[:, levels.index(str(value))] = draws[:, column]
    return out


def _programme_effects(
    idata: Any,
    spec: StateRatioSpecification,
    rng: np.random.Generator,
    n_draw: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Effect draws for every outcome group, and for every case finding."""
    sigma = spec.priors.programme_type_sigma
    outcome = _type_effects(
        idata, "outcome", OUTCOME_GROUPS, spec.reference_outcome, sigma, rng, n_draw
    )
    method = _type_effects(
        idata,
        "case_finding",
        CASE_FINDING,
        spec.reference_case_finding,
        sigma,
        rng,
        n_draw,
    )
    return outcome, method


def _log_probability(
    count: np.ndarray, expected: np.ndarray, extra_cv: np.ndarray | None
) -> np.ndarray:
    """Log probability of each count under each draw."""
    if extra_cv is None:
        return stats.poisson.logpmf(count, expected)
    size = (1.0 / (extra_cv**2 + EXTRA_VARIANCE_FLOOR))[:, None]
    return stats.nbinom.logpmf(count, size, size / (size + expected))


def _log_mean(log_values: np.ndarray) -> np.ndarray:
    """Log of the mean over draws, the first axis."""
    return special.logsumexp(log_values, axis=0) - np.log(log_values.shape[0])


def predictive_position(replicated: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Share of predicted counts below the observed count, ties counted half."""
    return (replicated < count).mean(axis=0) + 0.5 * (replicated == count).mean(axis=0)


def log_error(predicted: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Log of predicted over observed. Undefined for a count of zero."""
    safe = np.where(count > 0, count, np.nan)
    return np.log(predicted / safe)


def expected_window_draws(
    idata: Any,
    withheld: WithheldWindows,
    spec: StateRatioSpecification,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected count draws for windows, and their programme-type effects."""
    windows = withheld.windows
    prevalence = stacked_draws(idata, "surveillance_prevalence")
    n_draw = len(prevalence)
    if withheld.weights.shape != (len(windows), prevalence.shape[2]):
        raise ValueError("withheld weights must have one row per window and year")
    outcome, method = _programme_effects(idata, spec, rng, n_draw)
    state = windows["state_idx"].to_numpy(dtype=int)
    window_mean = np.einsum("dwy,wy->dw", prevalence[:, state, :], withheld.weights)
    effect = (
        outcome[:, [OUTCOME_GROUPS.index(v) for v in windows["outcome_group"]]]
        + method[:, [CASE_FINDING.index(v) for v in windows["case_finding"]]]
    )
    births = windows["live_births"].to_numpy(dtype=float)
    return births * window_mean * np.exp(effect), effect


def predict_windows(
    idata: Any,
    withheld: WithheldWindows,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Predict withheld surveillance counts from a fit that left them out."""
    spec = specification or StateRatioSpecification()
    rng = np.random.default_rng(seed)
    windows = withheld.windows
    expected, _ = expected_window_draws(idata, withheld, spec, rng)
    extra_cv = extra_cv_draws(idata, "surveillance_extra_cv", spec)
    replicated = replicate_counts(rng, expected, extra_cv)
    lower, upper = equal_tail_interval(replicated, prob=prob, axis=0)
    cases = windows["cases"].to_numpy(dtype=float)
    percent = interval_percent(prob)
    out = windows[
        [
            "geography_code",
            "source_id",
            "period_start",
            "period_end",
            "outcome_group",
            "case_finding",
            "cases",
            "live_births",
        ]
    ].copy()
    out["predicted_mean"] = expected.mean(axis=0)
    out[f"predicted_lower_{percent}"] = lower
    out[f"predicted_upper_{percent}"] = upper
    out["covered"] = (cases >= lower) & (cases <= upper)
    out["position"] = predictive_position(replicated, cases)
    out["log_error"] = log_error(expected.mean(axis=0), cases)
    out["log_score"] = _log_mean(_log_probability(cases, expected, extra_cv))
    return out


def _cell_draws(
    idata: Any,
    training: StateRatioInputs,
    cells: pd.DataFrame,
    specification: StateRatioSpecification,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Expected count draws for cells in years after the fitted years."""
    prevalence = stacked_draws(idata, "surveillance_prevalence")
    ratio = stacked_draws(idata, "ratio")
    trend = ratio_trend_draws(idata, len(training.states))
    last = training.certificate_years[-1]
    state = cells["state_idx"].to_numpy(dtype=int)
    year = cells["year"].to_numpy(dtype=int)
    if year.min() <= last or year.max() > training.years[-1]:
        raise ValueError(
            "withheld cells must lie after the fitted years and inside latent_years"
        )
    # The ratio follows each state's straight line on from the last fitted year.
    carried = ratio[:, state, -1] * np.exp(trend[:, state] * (year - last))
    expected = (
        cells["births"].to_numpy(dtype=float)
        * prevalence[:, state, year - training.years[0]]
        * carried
    )
    return expected, extra_cv_draws(idata, "certificate_extra_cv", specification)


def predict_cells(
    idata: Any,
    training: StateRatioInputs,
    withheld: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Predict withheld certificate counts for years after the fitted years.

    A visible count scores the probability of that count. A hidden count
    scores the probability of a count in the hidden range.
    """
    spec = specification or StateRatioSpecification()
    rng = np.random.default_rng(seed)
    expected, extra_cv = _cell_draws(idata, training, withheld, spec)
    replicated = replicate_counts(rng, expected, extra_cv)
    hidden_chance, _ = hidden_range_draws(rng, expected, extra_cv)
    lower, upper = equal_tail_interval(replicated, prob=prob, axis=0)
    hidden = withheld["hidden"].to_numpy(dtype=bool)
    cases = withheld["cases"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    visible_score = _log_mean(
        _log_probability(np.where(hidden, 0.0, cases), expected, extra_cv)
    )
    hidden_score = np.log(np.maximum(hidden_chance.mean(axis=0), 1e-300))
    percent = interval_percent(prob)
    out = withheld[["geography_code", "year", "births", "cases", "hidden"]].copy()
    out["predicted_mean"] = expected.mean(axis=0)
    out[f"predicted_lower_{percent}"] = lower
    out[f"predicted_upper_{percent}"] = upper
    out["covered"] = pd.array(
        np.where(hidden, np.nan, (cases >= lower) & (cases <= upper)), dtype="boolean"
    )
    out["hidden_probability"] = hidden_chance.mean(axis=0)
    out["position"] = np.where(hidden, np.nan, predictive_position(replicated, cases))
    out["log_error"] = log_error(expected.mean(axis=0), cases)
    out["log_score"] = np.where(hidden, hidden_score, visible_score)
    return out


def predict_year_totals(
    idata: Any,
    training: StateRatioInputs,
    withheld: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Predict the national certificate total for each withheld year.

    The national total is published for every year, so hidden state counts do
    not weaken this comparison.
    """
    spec = specification or StateRatioSpecification()
    rng = np.random.default_rng(seed)
    expected, extra_cv = _cell_draws(idata, training, withheld, spec)
    replicated = replicate_counts(rng, expected, extra_cv)
    actual: dict[int, int] = {}
    if training.national is not None:
        actual = {
            int(year): int(count)
            for year, count in zip(
                training.national["year"], training.national["ds_cp"], strict=True
            )
        }
    percent = interval_percent(prob)
    rows = []
    for year in sorted(int(value) for value in withheld["year"].unique()):
        totals = replicated[:, (withheld["year"] == year).to_numpy()].sum(axis=1)
        lower, upper = equal_tail_interval(totals, prob=prob)
        count = actual.get(year)
        rows.append(
            {
                "year": year,
                "actual_total": count,
                "predicted_mean": float(totals.mean()),
                f"predicted_lower_{percent}": float(lower),
                f"predicted_upper_{percent}": float(upper),
                "covered": None if count is None else bool(lower <= count <= upper),
                "log_error": None
                if count is None
                else float(np.log(totals.mean() / count)),
            }
        )
    return pd.DataFrame(rows)


def predict_release_totals(
    idata: Any,
    release: WithheldWindows,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Predict the totals of releases that a fit did not read.

    ``release`` holds the windows and weights that ``release_windows``
    returns. Most of these totals share years, and so cases, with a fitted
    window of the same programme. The flags from ``release_windows`` are kept
    so that the errors can be read by overlap, by the number of fitted windows
    and by changed definition.
    """
    out = predict_windows(idata, release, specification, prob=prob, seed=seed)
    for name in RELEASE_FLAGS:
        out[name] = release.windows[name]
    return out


def _annual_change(values: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Annual change of each series, from a straight line through its logs.

    ``values`` holds one series per row. A series needs two or more years and
    only positive, finite values. Otherwise its change is missing.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    centred = np.asarray(years, dtype=float) - np.mean(years)
    spread = float(centred @ centred)
    usable = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
    if spread == 0.0:
        return np.full(len(values), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.log(values) @ centred / spread
    return np.where(usable, np.expm1(slope), np.nan)


def predict_registry_years(
    idata: Any,
    inputs: StateRatioInputs,
    registry: pd.DataFrame,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare annual registry counts with a fit that did not read them.

    ``registry`` is the frame ``registry_years`` returns. The first table has
    one row per registry and year. It predicts the registry count for a
    programme of the registry's own type. It also gives the ratio of
    certificate prevalence to registry prevalence three ways: as observed, as
    fitted, and as an interval for the observed ratio that allows for chance
    in both counts.

    The second table gives the annual change of three series for each
    registry: the ratio, registry prevalence and certificate prevalence. The
    observed change comes from a straight line through the logs of the
    series. The predicted interval applies the same line to replicated
    counts, so the two are compared like for like.

    The certificate counts are in the fit. So are release totals from the
    same programmes for most of these years. These comparisons are therefore
    not independent of the fit.

    The fit estimates ``surveillance_extra_cv`` from totals of four or five
    years. This function applies the same value to one year. If the extra
    spread is independent between years, one year has about ``sqrt(5)`` times
    as much, as ``simulate_shared_year_windows`` assumes. The intervals here
    would then be too narrow.
    """
    spec = specification or StateRatioSpecification()
    rng = np.random.default_rng(seed)
    state = registry["state_idx"].to_numpy(dtype=int)
    year = registry["year"].to_numpy(dtype=int)
    first, last = inputs.certificate_years[0], inputs.certificate_years[-1]
    if year.min() < first or year.max() > last:
        raise ValueError("every registry year needs a certificate count in the fit")
    weights = np.zeros((len(registry), len(inputs.years)))
    weights[np.arange(len(registry)), year - inputs.years[0]] = 1.0
    registry_expected, effect = expected_window_draws(
        idata, WithheldWindows(registry, weights), spec, rng
    )
    registry_replicated = replicate_counts(
        rng, registry_expected, extra_cv_draws(idata, "surveillance_extra_cv", spec)
    )
    prevalence = stacked_draws(idata, "surveillance_prevalence")[
        :, state, year - inputs.years[0]
    ]
    ratio = stacked_draws(idata, "ratio")[:, state, year - first]
    certificate_births = registry["certificate_births"].to_numpy(dtype=float)
    certificate_expected = certificate_births * prevalence * ratio
    certificate_replicated = replicate_counts(
        rng, certificate_expected, extra_cv_draws(idata, "certificate_extra_cv", spec)
    )
    # Certificate prevalence over the prevalence this registry would count.
    fitted_ratio = ratio / np.exp(effect)
    registry_births = registry["live_births"].to_numpy(dtype=float)
    registry_cases = registry["cases"].to_numpy(dtype=float)
    certificate_cases = (
        registry["certificate_cases"]
        .astype("Float64")
        .to_numpy(dtype=float, na_value=np.nan)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        observed_ratio = (certificate_cases / certificate_births) / (
            registry_cases / registry_births
        )
        replicated_ratio = (certificate_replicated / certificate_births) / (
            registry_replicated / registry_births
        )
    observed_ratio = np.where(np.isfinite(observed_ratio), observed_ratio, np.nan)

    percent = interval_percent(prob)
    lower, upper = equal_tail_interval(registry_replicated, prob=prob, axis=0)
    fitted_lower, fitted_upper = equal_tail_interval(fitted_ratio, prob=prob, axis=0)
    ratio_lower, ratio_upper = equal_tail_interval(
        replicated_ratio, prob=prob, axis=0, nan=True
    )
    has_ratio = np.isfinite(observed_ratio)
    years = registry[
        [
            "geography_code",
            "source_id",
            "year",
            "outcome_group",
            "case_finding",
            "in_fitted_window",
            "live_births",
            "births_basis",
            "certificate_births",
            "certificate_cases",
        ]
    ].copy()
    years.insert(6, "registry_cases", registry["cases"])
    years["registry_predicted_mean"] = registry_expected.mean(axis=0)
    years[f"registry_predicted_lower_{percent}"] = lower
    years[f"registry_predicted_upper_{percent}"] = upper
    years["registry_covered"] = (registry_cases >= lower) & (registry_cases <= upper)
    years["registry_position"] = predictive_position(
        registry_replicated, registry_cases
    )
    years["registry_log_error"] = log_error(
        registry_expected.mean(axis=0), registry_cases
    )
    years["observed_ratio"] = observed_ratio
    years["fitted_ratio"] = fitted_ratio.mean(axis=0)
    years[f"fitted_ratio_lower_{percent}"] = fitted_lower
    years[f"fitted_ratio_upper_{percent}"] = fitted_upper
    years[f"predicted_ratio_lower_{percent}"] = ratio_lower
    years[f"predicted_ratio_upper_{percent}"] = ratio_upper
    years["ratio_covered"] = pd.array(
        np.where(
            has_ratio,
            (observed_ratio >= ratio_lower) & (observed_ratio <= ratio_upper),
            np.nan,
        ),
        dtype="boolean",
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        years["ratio_log_error"] = np.log(fitted_ratio.mean(axis=0) / observed_ratio)

    series = {
        "ratio": (observed_ratio, fitted_ratio, replicated_ratio),
        "registry_prevalence": (
            registry_cases / registry_births,
            registry_expected / registry_births,
            registry_replicated / registry_births,
        ),
        "certificate_prevalence": (
            certificate_cases / certificate_births,
            certificate_expected / certificate_births,
            certificate_replicated / certificate_births,
        ),
    }
    codes = registry["geography_code"].to_numpy()
    rows = []
    for code in dict.fromkeys(codes):
        index = np.flatnonzero(codes == code)
        index = index[np.argsort(year[index])]
        span = year[index]
        for measure, (observed, fitted, replicated) in series.items():
            actual = float(_annual_change(observed[index], span)[0])
            latent = _annual_change(fitted[:, index], span)
            predicted = _annual_change(replicated[:, index], span)
            predicted = predicted[np.isfinite(predicted)]
            low, high = (
                equal_tail_interval(predicted, prob=prob)
                if len(predicted)
                else (np.nan, np.nan)
            )
            latent_low, latent_high = equal_tail_interval(latent, prob=prob, nan=True)
            known = np.isfinite(actual) and len(predicted) > 0
            rows.append(
                {
                    "geography_code": code,
                    "source_id": registry["source_id"].iloc[index[0]],
                    "measure": measure,
                    "first_year": int(span[0]),
                    "last_year": int(span[-1]),
                    "years": len(span),
                    "observed_annual_change": actual,
                    "fitted_annual_change": float(np.nanmean(latent))
                    if np.isfinite(latent).any()
                    else np.nan,
                    f"fitted_lower_{percent}": float(latent_low),
                    f"fitted_upper_{percent}": float(latent_high),
                    f"predicted_lower_{percent}": float(low),
                    f"predicted_upper_{percent}": float(high),
                    "covered": bool(low <= actual <= high) if known else None,
                    "position": float(
                        predictive_position(predicted[:, None], np.array([actual]))[0]
                    )
                    if known
                    else np.nan,
                }
            )
    trends = pd.DataFrame(rows)
    trends["covered"] = trends["covered"].astype("boolean")
    return years, trends


def compare_linked_studies(
    idata: Any,
    inputs: StateRatioInputs,
    specification: StateRatioSpecification | None = None,
    studies: Sequence[LinkedStudy] = LINKED_STUDIES,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> pd.DataFrame:
    """Set the fit's ratio for a study's state beside the study's ratio.

    A linked study gives certificate entries per live-born case. The fit
    gives the ratio of certificate prevalence to the prevalence a programme
    of some type would count. Each study has one row for each of up to three
    types:

    - ``live_births_active``: a programme that counts live births only and
      finds cases actively. This is the closest type to a linked study;
    - ``own_programme``: the type of the state's latest fitted window, when
      the state has one;
    - ``reference``: the reference type of the fit.

    The studies end before the first certificate year of the fit, and one of
    them used the earlier certificate. So the comparison tests plausibility
    only. ``joining_annual_change`` is the steady change a year that would
    take the study's ratio to the fit's mean ratio in its first year.
    ``fitted_annual_change`` is the change the fit gives the state's ratio
    over the certificate years. The columns for the spread across states
    give the range and median of the fit's mean ratio in its first year,
    and the share of states below the study's ratio. They are missing for
    ``own_programme``, because each state has its own type.
    """
    spec = specification or StateRatioSpecification()
    if not studies:
        raise ValueError("name at least one linked study")
    rng = np.random.default_rng(seed)
    ratio = stacked_draws(idata, "ratio")
    n_draw = len(ratio)
    trend = ratio_trend_draws(idata, len(inputs.states))
    outcome, method = _programme_effects(idata, spec, rng, n_draw)

    def effect_of(outcome_group: str, case_finding: str) -> np.ndarray:
        return (
            outcome[:, OUTCOME_GROUPS.index(outcome_group)]
            + method[:, CASE_FINDING.index(case_finding)]
        )

    first_year, last_year = inputs.certificate_years[0], inputs.certificate_years[-1]
    latest = inputs.windows.sort_values("period_end").groupby("geography_code").tail(1)
    own = {
        str(row.geography_code): (str(row.outcome_group), str(row.case_finding))
        for row in iter_rows(latest, index=False)
    }
    percent = interval_percent(prob)
    rows: list[dict[str, Any]] = []
    for study in studies:
        if study.geography_code not in inputs.states:
            raise ValueError(f"{study.study}: {study.geography_code} is not in the fit")
        if study.last_year >= first_year:
            raise ValueError(f"{study.study}: the study years overlap the fit")
        state = inputs.states.index(study.geography_code)
        bases = {
            "live_births_active": ("live_births", "active"),
            "own_programme": own.get(study.geography_code),
            "reference": (spec.reference_outcome, spec.reference_case_finding),
        }
        interval = stats.binomtest(study.recorded, study.cases).proportion_ci(
            confidence_level=0.95, method="wilson"
        )
        gap = first_year - (study.first_year + study.last_year) / 2
        change = np.expm1(trend[:, state])
        change_lower, change_upper = equal_tail_interval(change, prob=prob)
        for basis, programme in bases.items():
            if programme is None:
                continue
            scale = np.exp(effect_of(*programme))
            first = ratio[:, state, 0] / scale
            last = ratio[:, state, -1] / scale
            first_lower, first_upper = equal_tail_interval(first, prob=prob)
            last_lower, last_upper = equal_tail_interval(last, prob=prob)
            row: dict[str, Any] = {
                "study": study.study,
                "geography_code": study.geography_code,
                "area": study.area,
                "study_first_year": study.first_year,
                "study_last_year": study.last_year,
                "certificate_revision": study.certificate_revision,
                "study_cases": study.cases,
                "study_recorded": study.recorded,
                "sensitivity": study.sensitivity,
                "sensitivity_lower_95": float(interval.low),
                "sensitivity_upper_95": float(interval.high),
                "positive_predictive_value": study.positive_predictive_value,
                "study_ratio": study.certificate_to_cases,
                "basis": basis,
                "outcome_group": programme[0],
                "case_finding": programme[1],
                "first_fitted_year": first_year,
                "fitted_ratio_first": float(first.mean()),
                f"fitted_ratio_first_lower_{percent}": float(first_lower),
                f"fitted_ratio_first_upper_{percent}": float(first_upper),
                "study_inside_interval": bool(
                    first_lower <= study.certificate_to_cases <= first_upper
                ),
                "last_fitted_year": last_year,
                "fitted_ratio_last": float(last.mean()),
                f"fitted_ratio_last_lower_{percent}": float(last_lower),
                f"fitted_ratio_last_upper_{percent}": float(last_upper),
                "fitted_annual_change": float(change.mean()),
                f"fitted_annual_change_lower_{percent}": float(change_lower),
                f"fitted_annual_change_upper_{percent}": float(change_upper),
                "years_from_study_to_fit": gap,
                "joining_annual_change": float(
                    (first.mean() / study.certificate_to_cases) ** (1 / gap) - 1
                ),
                "state_ratio_min": np.nan,
                "state_ratio_median": np.nan,
                "state_ratio_max": np.nan,
                "share_of_states_below_study": np.nan,
            }
            if basis != "own_programme":
                states = (ratio[:, :, 0] / scale[:, None]).mean(axis=0)
                row["state_ratio_min"] = float(states.min())
                row["state_ratio_median"] = float(np.median(states))
                row["state_ratio_max"] = float(states.max())
                row["share_of_states_below_study"] = float(
                    (states < study.certificate_to_cases).mean()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def add_pooled_rate_reference(
    predictions: pd.DataFrame, windows: pd.DataFrame
) -> pd.DataFrame:
    """Add a reference prediction that uses no model.

    The reference predicts each withheld window from the pooled rate of the
    other states' windows in ``windows``. It ignores the state's certificate
    counts and its programme type. Its error shows what those add to the
    model's prediction.
    """
    codes = windows["geography_code"].to_numpy()
    cases = windows["cases"].to_numpy(dtype=float)
    births = windows["live_births"].to_numpy(dtype=float)
    rate = {}
    for code in predictions["geography_code"].unique():
        other = codes != code
        if not other.any():
            raise ValueError(f"no window from another state to compare with {code}")
        rate[code] = cases[other].sum() / births[other].sum()
    out = predictions.copy()
    out["reference_mean"] = out["live_births"].to_numpy(dtype=float) * out[
        "geography_code"
    ].map(rate).to_numpy(dtype=float)
    out["reference_log_error"] = log_error(
        out["reference_mean"].to_numpy(dtype=float),
        out["cases"].to_numpy(dtype=float),
    )
    return out


def _score_row(frame: pd.DataFrame) -> dict[str, Any]:
    covered = frame["covered"].dropna()
    errors = frame["log_error"].dropna()
    row = {
        "coverage": float(covered.astype(float).mean()) if len(covered) else np.nan,
        "mean_log_error": float(errors.mean()) if len(errors) else np.nan,
        "mean_abs_log_error": float(errors.abs().mean()) if len(errors) else np.nan,
        "log_score": float(frame["log_score"].sum()),
    }
    if "reference_log_error" in frame.columns:
        reference = frame["reference_log_error"].dropna()
        row["reference_mean_abs_log_error"] = (
            float(reference.abs().mean()) if len(reference) else np.nan
        )
    return row


def summarise_windows(
    predictions: pd.DataFrame,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    groupings: Sequence[str] = ("case_finding", "outcome_group"),
) -> pd.DataFrame:
    """Coverage and errors overall and within each level of ``groupings``.

    The default groups by case finding and by outcomes counted. A row with a
    missing level is left out of that grouping. The summary also gives the
    error of the pooled-rate reference when
    :func:`add_pooled_rate_reference` has added it.
    """
    groups: list[tuple[str, str, pd.DataFrame]] = [("all", "all", predictions)]
    for column in groupings:
        groups.extend(
            (column, str(level), frame)
            for level, frame in predictions.groupby(column, sort=True)
        )
    rows = [
        {
            "grouping": grouping,
            "level": level,
            "programmes": int(frame["geography_code"].nunique()),
            "windows": len(frame),
            "nominal_coverage": prob,
            **_score_row(frame),
        }
        for grouping, level, frame in groups
    ]
    return pd.DataFrame(rows)


def summarise_registry_years(
    years: pd.DataFrame, *, prob: float = DEFAULT_INTERVAL_PROB
) -> pd.DataFrame:
    """Coverage and errors of the registry comparison.

    Rows cover every year, each registry, and years inside and outside the
    fitted windows of the registry's state.
    """
    groups: list[tuple[str, str, pd.DataFrame]] = [("all", "all", years)]
    for column in ("geography_code", "in_fitted_window"):
        groups.extend(
            (column, str(level), frame)
            for level, frame in years.groupby(column, sort=True)
        )
    rows = []
    for grouping, level, frame in groups:
        row: dict[str, Any] = {
            "grouping": grouping,
            "level": level,
            "years": len(frame),
            "nominal_coverage": prob,
        }
        for name in ("registry", "ratio"):
            covered = frame[f"{name}_covered"].dropna()
            errors = frame[f"{name}_log_error"].dropna()
            row[f"{name}_coverage"] = (
                float(covered.astype(float).mean()) if len(covered) else np.nan
            )
            row[f"{name}_mean_log_error"] = (
                float(errors.mean()) if len(errors) else np.nan
            )
            row[f"{name}_mean_abs_log_error"] = (
                float(errors.abs().mean()) if len(errors) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_cells(
    predictions: pd.DataFrame, *, prob: float = DEFAULT_INTERVAL_PROB
) -> pd.DataFrame:
    """Coverage and errors for withheld certificate counts, overall and by year."""
    groups: list[tuple[str, pd.DataFrame]] = [("all", predictions)]
    groups.extend(
        (str(year), frame) for year, frame in predictions.groupby("year", sort=True)
    )
    rows = []
    for year, frame in groups:
        hidden = frame["hidden"].astype(bool)
        rows.append(
            {
                "year": year,
                "cells": len(frame),
                "visible_cells": int((~hidden).sum()),
                "hidden_cells": int(hidden.sum()),
                "nominal_coverage": prob,
                **_score_row(frame),
                "hidden_probability_hidden_cells": float(
                    frame.loc[hidden, "hidden_probability"].mean()
                )
                if hidden.any()
                else np.nan,
                "hidden_probability_visible_cells": float(
                    frame.loc[~hidden, "hidden_probability"].mean()
                )
                if (~hidden).any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def compare_log_scores(
    first: pd.DataFrame, second: pd.DataFrame, *, labels: tuple[str, str]
) -> pd.DataFrame:
    """Difference in summed log score between two models on the same cells.

    Counts within a state share that state's errors. The standard error
    therefore treats states, not cells, as the independent units.
    """
    keys = ["geography_code", "year"]
    merged = first[[*keys, "log_score"]].merge(
        second[[*keys, "log_score"]], on=keys, suffixes=("_first", "_second")
    )
    if len(merged) != len(first) or len(merged) != len(second):
        raise ValueError("the two models must score the same cells")
    difference = merged["log_score_first"] - merged["log_score_second"]
    by_state = difference.groupby(merged["geography_code"]).sum()
    n_state = len(by_state)
    return pd.DataFrame(
        [
            {
                "first": labels[0],
                "second": labels[1],
                "cells": len(merged),
                "states": n_state,
                "log_score_first": float(merged["log_score_first"].sum()),
                "log_score_second": float(merged["log_score_second"].sum()),
                "difference": float(difference.sum()),
                "standard_error": float(np.sqrt(n_state) * by_state.std(ddof=1))
                if n_state > 1
                else np.nan,
                "states_favouring_first": int((by_state > 0).sum()),
            }
        ]
    )


__all__ = [
    "FORWARD_EARLIER_RELEASE",
    "FORWARD_LAST_YEAR",
    "FORWARD_LATENT_START",
    "FORWARD_LATER_RELEASE",
    "LINKED_STUDIES",
    "RELEASE_FLAGS",
    "LinkedStudy",
    "WithheldWindows",
    "add_pooled_rate_reference",
    "compare_linked_studies",
    "compare_log_scores",
    "expected_window_draws",
    "forward_rules",
    "log_error",
    "predict_cells",
    "predict_registry_years",
    "predict_release_totals",
    "predict_windows",
    "predict_year_totals",
    "predictive_position",
    "programme_codes",
    "sample_posterior",
    "summarise_cells",
    "summarise_registry_years",
    "summarise_windows",
    "withhold_certificate_years",
    "withhold_surveillance",
]
