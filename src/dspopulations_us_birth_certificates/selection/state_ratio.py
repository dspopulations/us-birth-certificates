# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""State-level ratio model of certificate and surveillance counts (stage 1).

AI-assisted module by Claude Code (Fable 5.2), revised with Claude Code
(Opus 5.5).

Design: ``notes/20261217-state-surveillance-model-design.md``.

For state ``s`` and year ``t``::

    log m[s,t] = a[s] + b[s] * (t - reference year)
    log r[s,t] = c[s] + d[s] * (t - reference year)

    Y[p,w] ~ NegativeBinomial(mean = B[p,w] * mbar[s,w] * exp(u[type[p,w]]))
    C[s,t] ~ NegativeBinomial(mean = N[s,t] * m[s,t] * r[s,t])

``m`` is surveillance-scale prevalence: the cases a programme of the reference
type would count per live birth. ``r`` is the ratio of certificate prevalence
to ``m``. ``mbar`` is the mean of ``m`` over a window's years. ``u`` adds one
term for the outcomes a programme counts and one for its case finding. Each
term is zero for the reference group.

Each state term comes from a shared normal distribution, so a state with few
cases borrows information from the others. A hidden certificate count
contributes the probability that the count lies between 1 and 9.

A scenario adds windows that share years with other windows of the same
programme. Their totals count some of the same cases, so they are not
independent. ``surveillance_likelihood="normal"`` then replaces the count
model for the surveillance totals with a normal distribution that has the
same mean and variance. Two totals of one programme are correlated by the
share of years they have in common.

The ratio is not recording sensitivity. It also reflects the pregnancy
outcomes a programme counts, its case finding, later diagnoses and wrong
entries. For a state with no programme, the certificate counts fix only the
product ``m * r``. The split then rests on the assumption that states without
a programme resemble those with one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_INTERVAL_PROB,
    equal_tail_interval,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    CASE_FINDING,
    OUTCOME_GROUPS,
    WONDER_SUPPRESSED_RANGE,
    StateRatioInputs,
    off_diagonal,
)

STATE_RATIO_MODEL_ID = "state_ratio"
STATE_RATIO_MODEL_NAME = "SSR001"
STATE_RATIO_TITLE = "State ratio of certificate to surveillance prevalence, stage 1"

Likelihood = Literal["negative_binomial", "poisson"]
SurveillanceLikelihood = Literal["count", "normal"]
LevelForm = Literal["centred", "non_centred"]

# The simulation-based calibration passed twice as many non-centred fits as
# centred fits over the range of the priors, and the non-centred fits never
# diverged. Both forms give the same estimates for the real counts.
DEFAULT_LEVEL_FORM: LevelForm = "non_centred"

DEFAULT_REFERENCE_OUTCOME = "fetal_deaths"
DEFAULT_REFERENCE_CASE_FINDING = "active"

# Reported quantities that numerical validation checks beside free parameters.
STATE_RATIO_FOCAL_NAMES: tuple[str, ...] = (
    "national_ratio",
    "national_ratio_annual_change",
    "national_surveillance_prevalence",
    "ratio",
    "surveillance_prevalence",
)

# Keeps the negative binomial size finite when the extra spread is near zero.
EXTRA_VARIANCE_FLOOR = 1e-10
# Smallest eigenvalue allowed for the correlation between window totals.
_CORRELATION_FLOOR = 1e-8
# Length of the window whose total has the extra spread the model estimates.
_USUAL_WINDOW_YEARS = 5


@dataclass(frozen=True)
class StateRatioPriors:
    """Prior scales, on the log scale unless a name says otherwise.

    The centres come from outside the fitted counts. Down syndrome occurs in
    about 14 per 10,000 live births. Linked studies found that certificates
    recorded about a fifth to a half of cases. The scales are wide enough for
    simulated counts to cover the observed ranges.
    """

    prevalence_level: float = 14.0 / 10_000
    prevalence_level_sigma: float = 0.5
    prevalence_state_sigma: float = 0.3
    prevalence_trend_sigma: float = 0.03
    prevalence_state_trend_sigma: float = 0.03
    ratio_level: float = 0.5
    ratio_level_sigma: float = 0.75
    ratio_state_sigma: float = 0.5
    ratio_trend_sigma: float = 0.05
    ratio_state_trend_sigma: float = 0.05
    programme_type_sigma: float = 0.5
    surveillance_extra_cv_sigma: float = 0.1
    certificate_extra_cv_sigma: float = 0.2

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class StateRatioSpecification:
    """Likelihood, reference programme type and priors for one fit.

    ``ratio_trend=False`` holds each state's ratio constant over the years.
    The forward-in-time check compares that model with the default.

    ``surveillance_likelihood="normal"`` gives the surveillance totals a
    normal distribution with the mean and variance of the count model, and
    correlates totals of one programme that share years. Windows that share
    years need it. The certificate counts keep the count model.

    ``level_form`` chooses the variables the sampler moves for the state
    levels of prevalence and the ratio. The prior and the likelihood are the
    same in both forms, so the two forms differ only in how well the sampler
    explores the posterior.

    - ``"non_centred"``, the default, moves standard normal offsets for
      every state, scaled by the spread across states. It suits spreads
      that are small beside the counts' own noise.
    - ``"centred"`` moves each programme's log prevalence and each state's
      log certificate prevalence. The counts fix these closely, so the form
      suits spreads across states that are wide beside that noise.
    """

    likelihood: Likelihood = "negative_binomial"
    surveillance_likelihood: SurveillanceLikelihood = "count"
    reference_outcome: str = DEFAULT_REFERENCE_OUTCOME
    reference_case_finding: str = DEFAULT_REFERENCE_CASE_FINDING
    ratio_trend: bool = True
    level_form: LevelForm = DEFAULT_LEVEL_FORM
    priors: StateRatioPriors = field(default_factory=StateRatioPriors)

    def __post_init__(self) -> None:
        if self.level_form not in ("centred", "non_centred"):
            raise ValueError("level_form must be 'centred' or 'non_centred'")
        if self.likelihood not in ("negative_binomial", "poisson"):
            raise ValueError("likelihood must be 'negative_binomial' or 'poisson'")
        if self.surveillance_likelihood not in ("count", "normal"):
            raise ValueError("surveillance_likelihood must be 'count' or 'normal'")
        if self.reference_outcome not in OUTCOME_GROUPS:
            raise ValueError(f"reference_outcome must be one of {OUTCOME_GROUPS}")
        if self.reference_case_finding not in CASE_FINDING:
            raise ValueError(f"reference_case_finding must be one of {CASE_FINDING}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": STATE_RATIO_MODEL_ID,
            "model_name": STATE_RATIO_MODEL_NAME,
            "likelihood": self.likelihood,
            "surveillance_likelihood": self.surveillance_likelihood,
            "reference_outcome": self.reference_outcome,
            "reference_case_finding": self.reference_case_finding,
            "ratio_trend": self.ratio_trend,
            "level_form": self.level_form,
            "priors": self.priors.to_dict(),
        }


@dataclass(frozen=True)
class StateRatioDesign:
    """Index arrays that the model, the simulator and the tables share.

    Only ``cell_hidden`` depends on the counts. The rest is the same for every
    simulated data set of one design, so the simulator can build it once.
    """

    year_centred: np.ndarray
    certificate_year_idx: np.ndarray
    cell_state: np.ndarray
    cell_certificate_year: np.ndarray
    cell_births: np.ndarray
    cell_hidden: np.ndarray
    window_state: np.ndarray
    window_births: np.ndarray
    window_outcome: np.ndarray
    window_case_finding: np.ndarray
    state_outcome: np.ndarray
    state_case_finding: np.ndarray
    programme_states: np.ndarray
    other_states: np.ndarray
    outcome_contrasts: tuple[str, ...]
    case_finding_contrasts: tuple[str, ...]
    births: np.ndarray
    window_correlation: np.ndarray


def state_ratio_design(
    inputs: StateRatioInputs, specification: StateRatioSpecification
) -> StateRatioDesign:
    """Check the inputs against the specification and index them."""
    cells, windows = inputs.cells, inputs.windows
    years = np.asarray(inputs.years)
    certificate_years = np.asarray(inputs.certificate_years)
    weights = np.asarray(inputs.window_weights, dtype=float)
    if weights.shape != (len(windows), len(years)):
        raise ValueError("window_weights must have one row per window and year")
    if not np.allclose(weights.sum(axis=1), 1.0) or np.any(weights < 0):
        raise ValueError("each row of window_weights must be a set of weights")
    visible = cells.loc[~cells["hidden"], "cases"]
    if visible.isna().any() or (visible < 0).any():
        raise ValueError("visible certificate counts must be present")
    if (cells["births"] <= 0).any() or (windows["live_births"] <= 0).any():
        raise ValueError("births must be positive")
    if (windows["cases"] < 0).any():
        raise ValueError("surveillance counts must not be negative")
    for name, known, reference in (
        ("outcome_group", OUTCOME_GROUPS, specification.reference_outcome),
        ("case_finding", CASE_FINDING, specification.reference_case_finding),
    ):
        present = set(windows[name])
        if unknown := present - set(known):
            raise ValueError(f"unknown {name} values: {sorted(unknown)}")
        if reference not in present:
            raise ValueError(
                f"no window has the reference {name} {reference!r}; "
                "choose a reference that the fitted programmes include"
            )
    correlation = inputs.window_correlation
    if specification.surveillance_likelihood == "count":
        if np.any(off_diagonal(correlation) > 0):
            raise ValueError(
                "windows of one programme share years, so their totals are not "
                "independent; use surveillance_likelihood='normal'"
            )
    elif np.linalg.eigvalsh(correlation).min() < _CORRELATION_FLOOR:
        raise ValueError(
            "the windows of one programme repeat the same years, so the "
            "correlation between their totals is not positive definite"
        )
    # Each state's own programme type is that of its latest window. A state
    # with no window takes the reference type.
    latest = windows.sort_values("period_start").groupby("state_idx").tail(1)
    state_outcome = np.full(
        len(inputs.states), OUTCOME_GROUPS.index(specification.reference_outcome)
    )
    state_case_finding = np.full(
        len(inputs.states), CASE_FINDING.index(specification.reference_case_finding)
    )
    state_outcome[latest["state_idx"].to_numpy(dtype=int)] = [
        OUTCOME_GROUPS.index(value) for value in latest["outcome_group"]
    ]
    state_case_finding[latest["state_idx"].to_numpy(dtype=int)] = [
        CASE_FINDING.index(value) for value in latest["case_finding"]
    ]
    return StateRatioDesign(
        year_centred=(years - inputs.rules.reference_year).astype(float),
        certificate_year_idx=certificate_years - years[0],
        cell_state=cells["state_idx"].to_numpy(dtype=int),
        cell_certificate_year=(cells["year"] - certificate_years[0]).to_numpy(
            dtype=int
        ),
        cell_births=cells["births"].to_numpy(dtype=float),
        cell_hidden=cells["hidden"].to_numpy(dtype=bool),
        window_state=windows["state_idx"].to_numpy(dtype=int),
        window_births=windows["live_births"].to_numpy(dtype=float),
        window_outcome=np.array(
            [OUTCOME_GROUPS.index(value) for value in windows["outcome_group"]]
        ),
        window_case_finding=np.array(
            [CASE_FINDING.index(value) for value in windows["case_finding"]]
        ),
        state_outcome=state_outcome,
        state_case_finding=state_case_finding,
        programme_states=np.sort(latest["state_idx"].to_numpy(dtype=int)),
        other_states=np.setdiff1d(
            np.arange(len(inputs.states)), latest["state_idx"].to_numpy(dtype=int)
        ),
        outcome_contrasts=tuple(
            value
            for value in OUTCOME_GROUPS
            if value != specification.reference_outcome
            and value in set(windows["outcome_group"])
        ),
        case_finding_contrasts=tuple(
            value
            for value in CASE_FINDING
            if value != specification.reference_case_finding
            and value in set(windows["case_finding"])
        ),
        births=inputs.births_by_state_year,
        window_correlation=correlation,
    )


def _cell_labels(inputs: StateRatioInputs, hidden: bool | None = None) -> list[str]:
    cells = inputs.cells
    if hidden is not None:
        cells = cells.loc[cells["hidden"] == hidden]
    return [
        f"{code} {year}"
        for code, year in zip(cells.geography_code, cells.year, strict=True)
    ]


def _window_labels(inputs: StateRatioInputs) -> list[str]:
    windows = inputs.windows
    return [
        f"{code} {start}-{end}"
        for code, start, end in zip(
            windows.geography_code,
            windows.period_start,
            windows.period_end,
            strict=True,
        )
    ]


def build_state_ratio_model(
    inputs: StateRatioInputs, specification: StateRatioSpecification | None = None
):
    """Build the stage 1 PyMC model for ``inputs``."""
    import pymc as pm
    import pytensor.tensor as pt

    spec = specification or StateRatioSpecification()
    design = state_ratio_design(inputs, spec)
    priors = spec.priors
    cells = inputs.cells
    hidden = design.cell_hidden
    low, high = WONDER_SUPPRESSED_RANGE
    coords = {
        "state": list(inputs.states),
        "year": list(inputs.years),
        "certificate_year": list(inputs.certificate_years),
        "cell": _cell_labels(inputs),
        "observed_cell": _cell_labels(inputs, hidden=False),
        "hidden_cell": _cell_labels(inputs, hidden=True),
        "window": _window_labels(inputs),
        "programme_state": [inputs.states[i] for i in design.programme_states],
        "other_state": [inputs.states[i] for i in design.other_states],
        "outcome_contrast": list(design.outcome_contrasts),
        "case_finding_contrast": list(design.case_finding_contrasts),
    }

    with pm.Model(coords=coords) as model:

        def type_effect(name: str, contrasts: Sequence[str], levels: Sequence[str]):
            full = pt.zeros(len(levels))
            if not contrasts:
                return full
            effect = pm.Normal(
                f"{name}_effect",
                mu=0.0,
                sigma=priors.programme_type_sigma,
                dims=f"{name}_contrast",
            )
            index = [levels.index(value) for value in contrasts]
            return pt.set_subtensor(full[index], effect)

        outcome = type_effect("outcome", design.outcome_contrasts, OUTCOME_GROUPS)
        method = type_effect(
            "case_finding", design.case_finding_contrasts, CASE_FINDING
        )
        own_type = outcome[design.state_outcome] + method[design.state_case_finding]

        # Levels. The joint prior is the same in both forms:
        # ``a ~ Normal(level, sd)`` and ``c ~ Normal(level, sd)`` across states.
        #
        # The centred form moves the quantities the counts fix well, so that
        # one shared term does not shift many state terms at once:
        #
        # - a programme's own log prevalence, ``a + u``, where a state has a
        #   programme, and a standard normal offset where it has none;
        # - the state's log certificate prevalence, ``a + c``.
        #
        # ``a`` and ``c`` follow from these. When a spread is small beside the
        # counts' own noise, the sampler cannot move through the narrow region
        # near a spread of zero, and it diverges. The non-centred form moves a
        # standard normal offset for each state in both levels instead.
        prevalence_level = pm.Normal(
            "prevalence_log_level",
            mu=float(np.log(priors.prevalence_level)),
            sigma=priors.prevalence_level_sigma,
        )
        prevalence_state_sd = pm.HalfNormal(
            "prevalence_log_level_state_sd", sigma=priors.prevalence_state_sigma
        )
        non_centred = spec.level_form == "non_centred"
        if non_centred:
            prevalence_raw = pm.Normal(
                "prevalence_log_level_state_raw", mu=0.0, sigma=1.0, dims="state"
            )
            a = prevalence_level + prevalence_state_sd * prevalence_raw
        else:
            with_programme = design.programme_states
            without_programme = design.other_states
            programme_log_prevalence = pm.Normal(
                "programme_log_prevalence",
                mu=prevalence_level + own_type[with_programme],
                sigma=prevalence_state_sd,
                dims="programme_state",
            )
            a = pt.set_subtensor(
                pt.zeros(len(inputs.states))[with_programme],
                programme_log_prevalence - own_type[with_programme],
            )
            if len(without_programme):
                other_raw = pm.Normal(
                    "prevalence_log_level_state_raw",
                    mu=0.0,
                    sigma=1.0,
                    dims="other_state",
                )
                a = pt.set_subtensor(
                    a[without_programme],
                    prevalence_level + prevalence_state_sd * other_raw,
                )
        ratio_level = pm.Normal(
            "ratio_log_level",
            mu=float(np.log(priors.ratio_level)),
            sigma=priors.ratio_level_sigma,
        )
        ratio_state_sd = pm.HalfNormal(
            "ratio_log_level_state_sd", sigma=priors.ratio_state_sigma
        )
        if non_centred:
            ratio_raw = pm.Normal(
                "ratio_log_level_state_raw", mu=0.0, sigma=1.0, dims="state"
            )
            c = ratio_level + ratio_state_sd * ratio_raw
        else:
            certificate_log_prevalence = pm.Normal(
                "certificate_log_prevalence",
                mu=a + ratio_level,
                sigma=ratio_state_sd,
                dims="state",
            )
            c = certificate_log_prevalence - a

        def trend_term(name: str, centre_sigma: float, spread: float):
            # Trends. Few states have enough counts to fix their own trend, so
            # the sampler moves standard normal state offsets.
            level = pm.Normal(name, mu=0.0, sigma=centre_sigma)
            state_sd = pm.HalfNormal(f"{name}_state_sd", sigma=spread)
            raw = pm.Normal(f"{name}_state_raw", mu=0.0, sigma=1.0, dims="state")
            return level + state_sd * raw

        b = trend_term(
            "prevalence_trend",
            priors.prevalence_trend_sigma,
            priors.prevalence_state_trend_sigma,
        )
        if spec.ratio_trend:
            d = trend_term(
                "ratio_trend", priors.ratio_trend_sigma, priors.ratio_state_trend_sigma
            )
            pm.Deterministic("ratio_state_trend", d, dims="state")
        else:
            d = pt.zeros(len(inputs.states))

        prevalence = pm.Deterministic(
            "surveillance_prevalence",
            pt.exp(a[:, None] + b[:, None] * design.year_centred[None, :]),
            dims=("state", "year"),
        )
        certificate_centred = design.year_centred[design.certificate_year_idx]
        ratio = pm.Deterministic(
            "ratio",
            pt.exp(c[:, None] + d[:, None] * certificate_centred[None, :]),
            dims=("state", "certificate_year"),
        )

        window_mean = (prevalence[design.window_state] * inputs.window_weights).sum(
            axis=1
        )
        surveillance_expected = pm.Deterministic(
            "surveillance_expected",
            design.window_births
            * window_mean
            * pt.exp(
                outcome[design.window_outcome] + method[design.window_case_finding]
            ),
            dims="window",
        )
        prevalence_certificate = prevalence[:, design.certificate_year_idx]
        certificate_expected = pm.Deterministic(
            "certificate_expected",
            design.cell_births
            * prevalence_certificate[design.cell_state, design.cell_certificate_year]
            * ratio[design.cell_state, design.cell_certificate_year],
            dims="cell",
        )

        expected_surveillance = (design.births * prevalence_certificate).sum(axis=0)
        national_ratio = pm.Deterministic(
            "national_ratio",
            (design.births * prevalence_certificate * ratio).sum(axis=0)
            / expected_surveillance,
            dims="certificate_year",
        )
        pm.Deterministic(
            "national_surveillance_prevalence",
            expected_surveillance / design.births.sum(axis=0),
            dims="certificate_year",
        )
        span = max(len(inputs.certificate_years) - 1, 1)
        pm.Deterministic(
            "national_ratio_annual_change",
            (national_ratio[-1] / national_ratio[0]) ** (1.0 / span) - 1.0,
        )

        observed_cases = cells.loc[~cells["hidden"], "cases"].to_numpy(dtype=int)
        surveillance_cases = inputs.windows["cases"].to_numpy(dtype=int)
        expected_hidden = certificate_expected[np.flatnonzero(hidden)]

        def normal_surveillance(variance) -> None:
            # A normal distribution with the count model's mean and variance.
            # The fixed correlation carries the cases that totals share.
            correlation_chol = np.linalg.cholesky(design.window_correlation)
            pm.MvNormal(
                "surveillance_cases",
                mu=surveillance_expected,
                chol=pt.sqrt(variance)[:, None] * correlation_chol,
                observed=surveillance_cases.astype(float),
                dims="window",
            )

        normal = spec.surveillance_likelihood == "normal"
        if spec.likelihood == "negative_binomial":
            surveillance_cv = pm.HalfNormal(
                "surveillance_extra_cv", sigma=priors.surveillance_extra_cv_sigma
            )
            certificate_cv = pm.HalfNormal(
                "certificate_extra_cv", sigma=priors.certificate_extra_cv_sigma
            )
            certificate_size = 1.0 / (certificate_cv**2 + EXTRA_VARIANCE_FLOOR)
            if normal:
                normal_surveillance(
                    surveillance_expected
                    + (surveillance_cv**2 + EXTRA_VARIANCE_FLOOR)
                    * surveillance_expected**2
                )
            else:
                pm.NegativeBinomial(
                    "surveillance_cases",
                    mu=surveillance_expected,
                    alpha=1.0 / (surveillance_cv**2 + EXTRA_VARIANCE_FLOOR),
                    observed=surveillance_cases,
                    dims="window",
                )
            pm.NegativeBinomial(
                "certificate_cases",
                mu=certificate_expected[np.flatnonzero(~hidden)],
                alpha=certificate_size,
                observed=observed_cases,
                dims="observed_cell",
            )
            hidden_count = pm.NegativeBinomial.dist(
                mu=expected_hidden[:, None], alpha=certificate_size
            )
        else:
            if normal:
                normal_surveillance(surveillance_expected)
            else:
                pm.Poisson(
                    "surveillance_cases",
                    mu=surveillance_expected,
                    observed=surveillance_cases,
                    dims="window",
                )
            pm.Poisson(
                "certificate_cases",
                mu=certificate_expected[np.flatnonzero(~hidden)],
                observed=observed_cases,
                dims="observed_cell",
            )
            hidden_count = pm.Poisson.dist(mu=expected_hidden[:, None])

        if hidden.any():
            # The source hides counts from 1 to 9. The cell then contributes
            # the probability of that range, written as an observed indicator
            # so prior and posterior predictive sampling need no special case.
            values = np.arange(low, high + 1)[None, :]
            log_probability = pt.minimum(
                pt.logsumexp(pm.logp(hidden_count, values), axis=1), -1e-12
            )
            pm.Deterministic(
                "certificate_hidden_probability",
                pt.exp(log_probability),
                dims="hidden_cell",
            )
            pm.Bernoulli(
                "certificate_hidden",
                logit_p=log_probability - pt.log1mexp(log_probability),
                observed=np.ones(int(hidden.sum()), dtype=int),
                dims="hidden_cell",
            )
    return model


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StateRatioTruth:
    """Known parameter values for a simulated data set."""

    prevalence_log_level: np.ndarray
    prevalence_trend: np.ndarray
    ratio_log_level: np.ndarray
    ratio_trend: np.ndarray
    outcome_effect: Mapping[str, float] = field(default_factory=dict)
    case_finding_effect: Mapping[str, float] = field(default_factory=dict)
    surveillance_extra_cv: float = 0.0
    certificate_extra_cv: float = 0.0


def draw_state_ratio_truth(
    inputs: StateRatioInputs,
    *,
    seed: int,
    typical_prevalence: float = 14.0 / 10_000,
    prevalence_state_sd: float = 0.15,
    prevalence_trend: float = 0.01,
    prevalence_trend_state_sd: float = 0.01,
    typical_ratio: float = 0.4,
    ratio_state_sd: float = 0.35,
    ratio_trend: float = -0.02,
    ratio_trend_state_sd: float = 0.02,
    outcome_effect: Mapping[str, float] | None = None,
    case_finding_effect: Mapping[str, float] | None = None,
    surveillance_extra_cv: float = 0.05,
    certificate_extra_cv: float = 0.1,
) -> StateRatioTruth:
    """Draw state terms around chosen population values."""
    rng = np.random.default_rng(seed)
    n_state = len(inputs.states)
    return StateRatioTruth(
        prevalence_log_level=np.log(typical_prevalence)
        + prevalence_state_sd * rng.standard_normal(n_state),
        prevalence_trend=prevalence_trend
        + prevalence_trend_state_sd * rng.standard_normal(n_state),
        ratio_log_level=np.log(typical_ratio)
        + ratio_state_sd * rng.standard_normal(n_state),
        ratio_trend=ratio_trend + ratio_trend_state_sd * rng.standard_normal(n_state),
        outcome_effect=dict(
            outcome_effect
            if outcome_effect is not None
            else {"live_births": -0.05, "terminations": 0.2}
        ),
        case_finding_effect=dict(
            case_finding_effect
            if case_finding_effect is not None
            else {
                "mixed": -0.05,
                "passive_with_confirmation": -0.1,
                "passive_without_confirmation": -0.15,
            }
        ),
        surveillance_extra_cv=surveillance_extra_cv,
        certificate_extra_cv=certificate_extra_cv,
    )


def expected_counts(
    inputs: StateRatioInputs,
    truth: StateRatioTruth,
    specification: StateRatioSpecification | None = None,
    *,
    design: StateRatioDesign | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate the model's means in NumPy for known parameter values.

    ``design`` is the result of ``state_ratio_design`` for these inputs and
    this specification. A caller that evaluates many truths passes it, so that
    it is built once.
    """
    spec = specification or StateRatioSpecification()
    design = design or state_ratio_design(inputs, spec)
    n_state = len(inputs.states)
    for name in (
        "prevalence_log_level",
        "prevalence_trend",
        "ratio_log_level",
        "ratio_trend",
    ):
        if np.shape(getattr(truth, name)) != (n_state,):
            raise ValueError(f"{name} must hold one value per state")
    for name, effects, reference in (
        ("outcome_effect", truth.outcome_effect, spec.reference_outcome),
        ("case_finding_effect", truth.case_finding_effect, spec.reference_case_finding),
    ):
        if effects.get(reference, 0.0) != 0.0:
            raise ValueError(f"{name} must be zero for the reference {reference!r}")
    if not spec.ratio_trend and np.any(np.asarray(truth.ratio_trend) != 0):
        raise ValueError("ratio_trend must be zero for a constant-ratio model")
    outcome = np.array([truth.outcome_effect.get(v, 0.0) for v in OUTCOME_GROUPS])
    method = np.array([truth.case_finding_effect.get(v, 0.0) for v in CASE_FINDING])
    prevalence = np.exp(
        np.asarray(truth.prevalence_log_level)[:, None]
        + np.asarray(truth.prevalence_trend)[:, None] * design.year_centred[None, :]
    )
    certificate_centred = design.year_centred[design.certificate_year_idx]
    ratio = np.exp(
        np.asarray(truth.ratio_log_level)[:, None]
        + np.asarray(truth.ratio_trend)[:, None] * certificate_centred[None, :]
    )
    window_mean = (prevalence[design.window_state] * inputs.window_weights).sum(axis=1)
    prevalence_certificate = prevalence[:, design.certificate_year_idx]
    expected_surveillance = (design.births * prevalence_certificate).sum(axis=0)
    return {
        "surveillance_prevalence": prevalence,
        "ratio": ratio,
        "surveillance_expected": design.window_births
        * window_mean
        * np.exp(outcome[design.window_outcome] + method[design.window_case_finding]),
        "certificate_expected": design.cell_births
        * prevalence_certificate[design.cell_state, design.cell_certificate_year]
        * ratio[design.cell_state, design.cell_certificate_year],
        "national_ratio": (design.births * prevalence_certificate * ratio).sum(axis=0)
        / expected_surveillance,
        "national_surveillance_prevalence": expected_surveillance
        / design.births.sum(axis=0),
    }


def state_ratio_point(
    inputs: StateRatioInputs,
    truth: StateRatioTruth,
    specification: StateRatioSpecification | None = None,
) -> dict[str, Any]:
    """Values of the model's free variables that reproduce ``truth``.

    The centred form samples programme and certificate levels, and the
    non-centred form samples standard normal offsets, not ``a`` and ``c``.
    This maps known state terms to the variables of the specification's form,
    on their natural scales. Shared levels and spreads are set to the mean and
    standard deviation of the state terms.
    """
    spec = specification or StateRatioSpecification()
    design = state_ratio_design(inputs, spec)
    outcome = np.array([truth.outcome_effect.get(v, 0.0) for v in OUTCOME_GROUPS])
    method = np.array([truth.case_finding_effect.get(v, 0.0) for v in CASE_FINDING])
    own_type = outcome[design.state_outcome] + method[design.state_case_finding]
    a = np.asarray(truth.prevalence_log_level, dtype=float)
    c = np.asarray(truth.ratio_log_level, dtype=float)

    def spread(values: np.ndarray) -> float:
        return float(np.std(values)) or 1.0

    point: dict[str, Any] = {
        "prevalence_log_level": float(np.mean(a)),
        "prevalence_log_level_state_sd": spread(a),
        "ratio_log_level": float(np.mean(c)),
        "ratio_log_level_state_sd": spread(c),
    }
    prevalence_raw = (a - point["prevalence_log_level"]) / point[
        "prevalence_log_level_state_sd"
    ]
    if spec.level_form == "non_centred":
        point["prevalence_log_level_state_raw"] = prevalence_raw
        point["ratio_log_level_state_raw"] = (c - point["ratio_log_level"]) / point[
            "ratio_log_level_state_sd"
        ]
    else:
        point["programme_log_prevalence"] = (a + own_type)[design.programme_states]
        point["certificate_log_prevalence"] = a + c
        if len(design.other_states):
            point["prevalence_log_level_state_raw"] = prevalence_raw[
                design.other_states
            ]
    trends = [("prevalence_trend", np.asarray(truth.prevalence_trend, dtype=float))]
    if spec.ratio_trend:
        trends.append(("ratio_trend", np.asarray(truth.ratio_trend, dtype=float)))
    for name, values in trends:
        point[name] = float(np.mean(values))
        point[f"{name}_state_sd"] = spread(values)
        point[f"{name}_state_raw"] = (values - point[name]) / point[f"{name}_state_sd"]
    if design.outcome_contrasts:
        point["outcome_effect"] = np.array(
            [truth.outcome_effect.get(v, 0.0) for v in design.outcome_contrasts]
        )
    if design.case_finding_contrasts:
        point["case_finding_effect"] = np.array(
            [
                truth.case_finding_effect.get(v, 0.0)
                for v in design.case_finding_contrasts
            ]
        )
    if spec.likelihood == "negative_binomial":
        point["surveillance_extra_cv"] = truth.surveillance_extra_cv
        point["certificate_extra_cv"] = truth.certificate_extra_cv
    return point


def count_draws(rng: np.random.Generator, mean, extra_cv) -> np.ndarray:
    """Draw counts with variance ``mean + (extra_cv * mean) ** 2``."""
    mean = np.asarray(mean, dtype=float)
    size = 1.0 / (np.asarray(extra_cv, dtype=float) ** 2 + EXTRA_VARIANCE_FLOOR)
    size = np.broadcast_to(size, mean.shape)
    return rng.negative_binomial(size, size / (size + mean))


def replicate_counts(
    rng: np.random.Generator, expected: np.ndarray, extra_cv: np.ndarray | None
) -> np.ndarray:
    """Draw one count for each posterior draw (row) of each expected count.

    ``extra_cv`` holds one value per draw. Without it the counts are Poisson.
    """
    if extra_cv is None:
        return rng.poisson(expected)
    return count_draws(rng, expected, extra_cv[:, None])


def simulate_state_ratio(
    inputs: StateRatioInputs,
    truth: StateRatioTruth,
    specification: StateRatioSpecification | None = None,
    *,
    seed: int,
    design: StateRatioDesign | None = None,
) -> StateRatioInputs:
    """Replace the counts in ``inputs`` with draws from known parameters.

    Certificate counts from 1 to 9 are hidden, as in the source. ``national``
    holds the full simulated total for each year. ``design`` is as in
    ``expected_counts``.
    """
    spec = specification or StateRatioSpecification()
    expected = expected_counts(inputs, truth, spec, design=design)
    rng = np.random.default_rng(seed)
    if spec.likelihood == "poisson":
        surveillance = rng.poisson(expected["surveillance_expected"])
        certificate = rng.poisson(expected["certificate_expected"])
    else:
        surveillance = count_draws(
            rng, expected["surveillance_expected"], truth.surveillance_extra_cv
        )
        certificate = count_draws(
            rng, expected["certificate_expected"], truth.certificate_extra_cv
        )
    low, high = WONDER_SUPPRESSED_RANGE
    hide = (certificate >= low) & (certificate <= high)
    cells = inputs.cells.assign(
        cases=pd.array(np.where(hide, 0, certificate), dtype="Int64"), hidden=hide
    )
    cells.loc[hide, "cases"] = pd.NA
    national = (
        pd.DataFrame({"year": cells["year"], "ds_cp": certificate})
        .groupby("year", as_index=False)["ds_cp"]
        .sum()
    )
    return replace(
        inputs,
        cells=cells,
        windows=inputs.windows.assign(cases=surveillance.astype(int)),
        national=national,
    )


def simulate_shared_year_windows(
    inputs: StateRatioInputs,
    truth: StateRatioTruth,
    specification: StateRatioSpecification | None = None,
    *,
    seed: int,
) -> StateRatioInputs:
    """Simulate counts for a design whose windows share years.

    Each programme gets one surveillance count per year. A window total is the
    sum over the window's years, so two totals that share years share those
    cases. The model's correlation between totals approximates this.

    The simulated design gives each programme the same surveillance births in
    every year: the mean annual births of its windows. Window births and
    weights are rebuilt to match. Every window of a programme must have the
    same programme type.

    The extra spread enters each year. ``truth.surveillance_extra_cv`` is the
    extra spread of a five-year total, so one year has ``sqrt(5)`` times as
    much. Certificate counts are drawn as in ``simulate_state_ratio``.
    """
    spec = specification or StateRatioSpecification(surveillance_likelihood="normal")
    design = state_ratio_design(inputs, spec)
    simulated = simulate_state_ratio(inputs, truth, spec, seed=seed, design=design)
    prevalence = expected_counts(inputs, truth, spec, design=design)[
        "surveillance_prevalence"
    ]
    outcome = np.array([truth.outcome_effect.get(v, 0.0) for v in OUTCOME_GROUPS])
    method = np.array([truth.case_finding_effect.get(v, 0.0) for v in CASE_FINDING])
    effect = outcome[design.window_outcome] + method[design.window_case_finding]
    windows = inputs.windows.reset_index(drop=True)
    start = windows["period_start"].to_numpy(dtype=int) - inputs.years[0]
    stop = windows["period_end"].to_numpy(dtype=int) - inputs.years[0] + 1
    live_births = windows["live_births"].to_numpy(dtype=float)
    annual_cv = truth.surveillance_extra_cv * np.sqrt(_USUAL_WINDOW_YEARS)
    # A separate stream, so the certificate counts match the other simulator.
    rng = np.random.default_rng([seed, 1])
    cases = np.zeros(len(windows), dtype=int)
    births = np.zeros(len(windows), dtype=int)
    weights = np.zeros((len(windows), len(inputs.years)))
    for state in np.unique(design.window_state):
        index = np.flatnonzero(design.window_state == state)
        types = {
            (design.window_outcome[i], design.window_case_finding[i]) for i in index
        }
        if len(types) > 1:
            raise ValueError(
                f"{inputs.states[state]}: the windows have different programme types"
            )
        annual_births = float(
            np.mean(live_births[index] / (stop[index] - start[index]))
        )
        mean = annual_births * prevalence[state] * np.exp(effect[index[0]])
        annual = (
            rng.poisson(mean)
            if spec.likelihood == "poisson"
            else count_draws(rng, mean, annual_cv)
        )
        for position in index:
            span = slice(start[position], stop[position])
            length = stop[position] - start[position]
            cases[position] = annual[span].sum()
            births[position] = round(annual_births * length)
            weights[position, span] = 1.0 / length
    return replace(
        simulated,
        windows=windows.assign(cases=cases, live_births=births, weighting="equal"),
        window_weights=weights,
    )


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #


def stacked_draws(idata: Any, name: str, group: str = "posterior") -> np.ndarray:
    """Stack chains and draws into the first axis."""
    values = np.asarray(idata[group][name].values, dtype=float)
    return values.reshape((-1, *values.shape[2:]))


def extra_cv_draws(
    idata: Any, name: str, specification: StateRatioSpecification
) -> np.ndarray | None:
    """Draws of an extra spread, or nothing for a Poisson model."""
    if specification.likelihood == "poisson":
        return None
    return stacked_draws(idata, name)


def ratio_trend_draws(idata: Any, n_state: int, group: str = "posterior") -> np.ndarray:
    """Each state's ratio trend, or zeros for a constant-ratio fit."""
    if "ratio_state_trend" in idata[group]:
        return stacked_draws(idata, "ratio_state_trend", group)
    return np.zeros((idata[group].sizes["chain"] * idata[group].sizes["draw"], n_state))


def _summary(draws: np.ndarray, prob: float, prefix: str = "") -> dict[str, Any]:
    lower, upper = equal_tail_interval(draws, prob=prob, axis=0)
    percent = interval_percent(prob)
    return {
        f"{prefix}mean": np.mean(draws, axis=0),
        f"{prefix}lower_{percent}": lower,
        f"{prefix}upper_{percent}": upper,
    }


def _type_effect_draws(
    idata: Any, group: str, name: str, levels: Sequence[str], n_draw: int
) -> np.ndarray:
    """Effect draws for every level, with zeros for levels the fit left out."""
    out = np.zeros((n_draw, len(levels)))
    if f"{name}_effect" in idata[group]:
        draws = stacked_draws(idata, f"{name}_effect", group)
        contrasts = [str(v) for v in idata[group][f"{name}_contrast"].values]
        for column, value in enumerate(contrasts):
            out[:, levels.index(value)] = draws[:, column]
    return out


def parameter_table(
    idata: Any,
    inputs: StateRatioInputs,
    *,
    group: str = "posterior",
    prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Population-level quantities on scales a reader can use."""
    rows: list[dict[str, Any]] = []

    def add(name: str, draws: np.ndarray, description: str) -> None:
        rows.append({"quantity": name, **_summary(draws, prob), "meaning": description})

    year = inputs.rules.reference_year
    add(
        "typical_ratio",
        np.exp(stacked_draws(idata, "ratio_log_level", group)),
        f"Median state ratio in {year}, against the reference programme type",
    )
    add(
        "ratio_state_sd",
        stacked_draws(idata, "ratio_log_level_state_sd", group),
        "Spread of the log ratio across states",
    )
    if "ratio_trend" in idata[group]:
        add(
            "ratio_annual_change_pct",
            100 * np.expm1(stacked_draws(idata, "ratio_trend", group)),
            "Typical state change in the ratio per year, per cent",
        )
        add(
            "ratio_trend_state_sd",
            stacked_draws(idata, "ratio_trend_state_sd", group),
            "Spread of the log ratio trend across states",
        )
    add(
        "typical_surveillance_prevalence_per_10000",
        1e4 * np.exp(stacked_draws(idata, "prevalence_log_level", group)),
        f"Median state surveillance-scale prevalence in {year}",
    )
    add(
        "prevalence_state_sd",
        stacked_draws(idata, "prevalence_log_level_state_sd", group),
        "Spread of log surveillance-scale prevalence across states",
    )
    add(
        "prevalence_annual_change_pct",
        100 * np.expm1(stacked_draws(idata, "prevalence_trend", group)),
        "Typical state change in surveillance-scale prevalence per year, per cent",
    )
    add(
        "prevalence_trend_state_sd",
        stacked_draws(idata, "prevalence_trend_state_sd", group),
        "Spread of the log prevalence trend across states",
    )
    add(
        "national_ratio_annual_change_pct",
        100 * stacked_draws(idata, "national_ratio_annual_change", group),
        "Mean change in the national ratio per year, per cent",
    )
    for name, label in (("outcome", "outcomes"), ("case_finding", "case finding")):
        if f"{name}_effect" not in idata[group]:
            continue
        draws = stacked_draws(idata, f"{name}_effect", group)
        for column, value in enumerate(idata[group][f"{name}_contrast"].values):
            add(
                f"relative_count_{value}",
                np.exp(draws[:, column]),
                f"Cases counted relative to the reference {label}",
            )
    for name in ("surveillance_extra_cv", "certificate_extra_cv"):
        if name in idata[group]:
            add(
                name,
                stacked_draws(idata, name, group),
                "Spread beyond Poisson, as a coefficient of variation",
            )
    return pd.DataFrame(rows)


def prior_range_table(
    idata: Any,
    inputs: StateRatioInputs,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Prior ranges beside the observed ranges they should cover."""
    cells, windows = inputs.cells, inputs.windows
    visible = cells.loc[~cells["hidden"]]
    year = inputs.rules.reference_year
    certificate_years = list(inputs.certificate_years)
    column = certificate_years.index(year) if year in certificate_years else -1
    rows = []
    for name, draws, observed in (
        (
            "state_ratio",
            stacked_draws(idata, "ratio", "prior")[:, :, column],
            None,
        ),
        (
            "state_surveillance_prevalence_per_10000",
            1e4 * stacked_draws(idata, "surveillance_prevalence", "prior"),
            1e4 * windows["cases"] / windows["live_births"],
        ),
        (
            "certificate_prevalence_per_10000",
            1e4
            * stacked_draws(idata, "certificate_expected", "prior")
            / cells["births"].to_numpy(dtype=float),
            1e4 * visible["cases"].astype(float) / visible["births"],
        ),
    ):
        lower, upper = equal_tail_interval(draws.ravel(), prob=prob)
        rows.append(
            {
                "quantity": name,
                "prior_median": float(np.median(draws)),
                f"prior_lower_{interval_percent(prob)}": float(lower),
                f"prior_upper_{interval_percent(prob)}": float(upper),
                "prior_minimum": float(np.min(draws)),
                "prior_maximum": float(np.max(draws)),
                "observed_minimum": None if observed is None else float(observed.min()),
                "observed_maximum": None if observed is None else float(observed.max()),
            }
        )
    return pd.DataFrame(rows)


def hidden_range_draws(
    rng: np.random.Generator, expected: np.ndarray, extra_cv: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Chance of a hidden count, and counts drawn within the hidden range."""
    low, high = WONDER_SUPPRESSED_RANGE
    values = np.arange(low, high + 1)
    mean = expected[..., None]
    if extra_cv is None:
        mass = stats.poisson.pmf(values, mean)
    else:
        size = 1.0 / (extra_cv**2 + EXTRA_VARIANCE_FLOOR)
        size = size.reshape((-1,) + (1,) * (mean.ndim - 1))
        mass = stats.nbinom.pmf(values, size, size / (size + mean))
    probability = mass.sum(axis=-1)
    cumulative = np.cumsum(mass, axis=-1) / np.maximum(probability[..., None], 1e-300)
    position = (rng.uniform(size=probability.shape)[..., None] > cumulative).sum(
        axis=-1
    )
    return probability, values[np.minimum(position, len(values) - 1)]


def state_ratio_tables(
    idata: Any,
    inputs: StateRatioInputs,
    specification: StateRatioSpecification | None = None,
    *,
    prob: float = DEFAULT_INTERVAL_PROB,
    seed: int = 47,
) -> dict[str, pd.DataFrame]:
    """Posterior tables and fit checks for one stage 1 fit.

    Replicated counts are drawn here from the posterior draws of the expected
    counts, so the tables do not depend on a stored posterior predictive group.
    """
    spec = specification or StateRatioSpecification()
    design = state_ratio_design(inputs, spec)
    rng = np.random.default_rng(seed)
    percent = interval_percent(prob)
    cells, windows = inputs.cells, inputs.windows
    certificate_years = list(inputs.certificate_years)
    year = inputs.rules.reference_year
    if year not in certificate_years:
        year = certificate_years[-1]
    column = certificate_years.index(year)

    ratio = stacked_draws(idata, "ratio")
    prevalence = stacked_draws(idata, "surveillance_prevalence")
    national_ratio = stacked_draws(idata, "national_ratio")
    n_draw = len(national_ratio)
    state_trend = ratio_trend_draws(idata, len(inputs.states))
    outcome = _type_effect_draws(idata, "posterior", "outcome", OUTCOME_GROUPS, n_draw)
    method = _type_effect_draws(
        idata, "posterior", "case_finding", CASE_FINDING, n_draw
    )

    national = pd.DataFrame(
        {
            "year": certificate_years,
            "births": design.births.sum(axis=0).astype(int),
            **_summary(national_ratio, prob, "ratio_"),
            **_summary(
                1e4 * stacked_draws(idata, "national_surveillance_prevalence"),
                prob,
                "surveillance_prevalence_per_10000_",
            ),
        }
    )

    type_rows = []
    for outcome_index, outcome_name in enumerate(OUTCOME_GROUPS):
        for method_index, method_name in enumerate(CASE_FINDING):
            match = (windows["outcome_group"] == outcome_name) & (
                windows["case_finding"] == method_name
            )
            relative = np.exp(outcome[:, outcome_index] + method[:, method_index])
            type_rows.append(
                {
                    "outcome_group": outcome_name,
                    "case_finding": method_name,
                    "reference": outcome_name == spec.reference_outcome
                    and method_name == spec.reference_case_finding,
                    "programmes": int(windows.loc[match, "geography_code"].nunique()),
                    "windows": int(match.sum()),
                    "year": year,
                    **_summary(relative, prob, "relative_count_"),
                    **_summary(
                        national_ratio[:, column] / relative, prob, "national_ratio_"
                    ),
                }
            )
    programme_types = pd.DataFrame(type_rows)

    latest = windows.sort_values("period_start").groupby("geography_code").tail(1)
    latest = latest.set_index("geography_code")
    counts = windows.groupby("geography_code").size()
    year_idx = year - inputs.years[0]
    births = dict(
        zip(
            cells.loc[cells["year"] == year, "geography_code"],
            cells.loc[cells["year"] == year, "births"],
            strict=True,
        )
    )
    state_rows = []
    for index, code in enumerate(inputs.states):
        row: dict[str, Any] = {
            "geography_code": code,
            "year": year,
            "births": int(births[code]),
            "windows": int(counts.get(code, 0)),
            "outcome_group": None,
            "case_finding": None,
        }
        own = np.full(n_draw, np.nan)
        if code in latest.index:
            row["outcome_group"] = latest.at[code, "outcome_group"]
            row["case_finding"] = latest.at[code, "case_finding"]
            own = ratio[:, index, column] / np.exp(
                outcome[:, OUTCOME_GROUPS.index(row["outcome_group"])]
                + method[:, CASE_FINDING.index(row["case_finding"])]
            )
        row.update(_summary(ratio[:, index, column], prob, "ratio_"))
        row.update(
            _summary(own, prob, "ratio_own_programme_")
            if code in latest.index
            else {
                "ratio_own_programme_mean": np.nan,
                f"ratio_own_programme_lower_{percent}": np.nan,
                f"ratio_own_programme_upper_{percent}": np.nan,
            }
        )
        row.update(
            _summary(
                100 * np.expm1(state_trend[:, index]),
                prob,
                "ratio_annual_change_pct_",
            )
        )
        row.update(
            _summary(
                1e4 * prevalence[:, index, year_idx],
                prob,
                "surveillance_prevalence_per_10000_",
            )
        )
        state_rows.append(row)
    states = pd.DataFrame(state_rows)

    certificate_cv = extra_cv_draws(idata, "certificate_extra_cv", spec)
    surveillance_cv = extra_cv_draws(idata, "surveillance_extra_cv", spec)
    certificate_expected = stacked_draws(idata, "certificate_expected")
    certificate_rep = replicate_counts(rng, certificate_expected, certificate_cv)
    low, high = WONDER_SUPPRESSED_RANGE
    hidden_chance, hidden_counts = hidden_range_draws(
        rng, certificate_expected, certificate_cv
    )
    rep_lower, rep_upper = equal_tail_interval(certificate_rep, prob=prob, axis=0)
    cases = cells["cases"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    certificate_fit = pd.DataFrame(
        {
            "geography_code": cells["geography_code"],
            "year": cells["year"],
            "births": cells["births"],
            "cases": cells["cases"],
            "hidden": cells["hidden"],
            **_summary(certificate_expected, prob, "expected_"),
            f"predicted_lower_{percent}": rep_lower,
            f"predicted_upper_{percent}": rep_upper,
            "hidden_probability": hidden_chance.mean(axis=0),
        }
    )
    certificate_fit["covered"] = pd.array(
        np.where(
            design.cell_hidden, np.nan, (cases >= rep_lower) & (cases <= rep_upper)
        ),
        dtype="boolean",
    )

    surveillance_expected = stacked_draws(idata, "surveillance_expected")
    surveillance_rep = replicate_counts(rng, surveillance_expected, surveillance_cv)
    window_lower, window_upper = equal_tail_interval(
        surveillance_rep, prob=prob, axis=0
    )
    surveillance_fit = windows.assign(
        **_summary(surveillance_expected, prob, "expected_"),
        **{
            f"predicted_lower_{percent}": window_lower,
            f"predicted_upper_{percent}": window_upper,
        },
    )
    surveillance_fit["covered"] = (windows["cases"] >= window_lower) & (
        windows["cases"] <= window_upper
    )

    hidden_rows = []
    visible_total = (
        cells.loc[~cells["hidden"]].groupby("year")["cases"].sum().astype(int)
    )
    national_counts = (
        None
        if inputs.national is None
        else dict(zip(inputs.national["year"], inputs.national["ds_cp"], strict=True))
    )
    for certificate_year in certificate_years:
        mask = design.cell_hidden & (cells["year"].to_numpy() == certificate_year)
        totals = hidden_counts[:, mask].sum(axis=1)
        actual = None
        if national_counts is not None and certificate_year in national_counts:
            actual = int(national_counts[certificate_year]) - int(
                visible_total.get(certificate_year, 0)
            )
            # The source hides counts from 1 to 9. A difference in that range
            # would print a count that it hides, so the table leaves it out.
            if low <= actual <= high:
                actual = None
        lower, upper = equal_tail_interval(totals, prob=prob)
        hidden_rows.append(
            {
                "year": certificate_year,
                "hidden_cells": int(mask.sum()),
                "actual_total": actual,
                "model_mean": float(totals.mean()),
                f"model_lower_{percent}": float(lower),
                f"model_upper_{percent}": float(upper),
                "covered": None if actual is None else bool(lower <= actual <= upper),
            }
        )
    hidden_totals = pd.DataFrame(hidden_rows)
    # Whole numbers stay whole when a year has no total to show.
    hidden_totals["actual_total"] = hidden_totals["actual_total"].astype("Int64")

    visible = ~design.cell_hidden
    checks = [
        (
            "certificate_interval_coverage",
            float(certificate_fit.loc[visible, "covered"].mean()),
            f"Share of visible state-years inside the {percent}% predictive interval",
        ),
        (
            "surveillance_interval_coverage",
            float(surveillance_fit["covered"].mean()),
            f"Share of windows inside the {percent}% predictive interval",
        ),
        (
            "hidden_probability_hidden_cells",
            float(hidden_chance[:, design.cell_hidden].mean())
            if design.cell_hidden.any()
            else np.nan,
            f"Mean predicted chance of a count from {low} to {high}, hidden cells",
        ),
        (
            "hidden_probability_visible_cells",
            float(hidden_chance[:, visible].mean()),
            f"Mean predicted chance of a count from {low} to {high}, visible cells",
        ),
        (
            "expected_hidden_cells",
            float(hidden_chance.sum(axis=1).mean()),
            f"Predicted number of hidden cells; the data hold {int(design.cell_hidden.sum())}",
        ),
    ]
    known = hidden_totals.dropna(subset=["actual_total"])
    if len(known):
        checks.append(
            (
                "hidden_total_years_covered",
                float(known["covered"].astype(bool).sum()),
                f"Years of {len(known)} whose hidden-cell total is inside the {percent}% interval",
            )
        )
    return {
        "national_ratio": national,
        "ratio_by_programme_type": programme_types,
        "state_ratios": states,
        "parameters": parameter_table(idata, inputs, prob=prob),
        "certificate_fit": certificate_fit,
        "surveillance_fit": surveillance_fit,
        "hidden_totals": hidden_totals,
        "fit_checks": pd.DataFrame(checks, columns=["check", "value", "meaning"]),
    }


__all__ = [
    "DEFAULT_LEVEL_FORM",
    "DEFAULT_REFERENCE_CASE_FINDING",
    "DEFAULT_REFERENCE_OUTCOME",
    "EXTRA_VARIANCE_FLOOR",
    "STATE_RATIO_FOCAL_NAMES",
    "STATE_RATIO_MODEL_ID",
    "STATE_RATIO_MODEL_NAME",
    "STATE_RATIO_TITLE",
    "Likelihood",
    "StateRatioDesign",
    "StateRatioPriors",
    "StateRatioSpecification",
    "StateRatioTruth",
    "SurveillanceLikelihood",
    "build_state_ratio_model",
    "count_draws",
    "draw_state_ratio_truth",
    "expected_counts",
    "extra_cv_draws",
    "hidden_range_draws",
    "parameter_table",
    "prior_range_table",
    "ratio_trend_draws",
    "replicate_counts",
    "simulate_shared_year_windows",
    "simulate_state_ratio",
    "stacked_draws",
    "state_ratio_design",
    "state_ratio_point",
    "state_ratio_tables",
]
