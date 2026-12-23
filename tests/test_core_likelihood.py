"""Compare every DSP model with a separate NumPy and SciPy calculation.

``_reference`` computes each log-probability term and each published quantity from
the model equations. It uses no code from the model builder. The test compares
them one by one at a fixed point, so a failure names the term that is wrong.

The design avoids equal values. Weights, prior scales, birth counts and age gaps
all differ, so swapping two inputs or ignoring one changes a number. Every year has
both certificate versions and two years follow the last surveillance window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import binom, halfnorm, multivariate_normal, norm

from dspopulations_us_birth_certificates.chance import get_ds_lb_nt_probability_array
from dspopulations_us_birth_certificates.selection.anomaly_panel import AnomalyPanel
from dspopulations_us_birth_certificates.selection.core_models import (
    core_model_names,
    get_core_model_definition,
)
from dspopulations_us_birth_certificates.selection.core_reduction import (
    CoreReductionPriors,
    SurveillanceAnchor,
)
from dspopulations_us_birth_certificates.selection.core_specification import (
    AnchorSettings,
    CoreFitSpecification,
    PanelSettings,
)

N_YEAR = 6
AGES = np.array([20, 31, 43])
BAND_THETA = np.array([0.0006, 0.0007, 0.0009, 0.0016, 0.0049, 0.0151, 0.0302])
PRIORS = CoreReductionPriors(
    theta_lb_age=BAND_THETA,
    reduction_logit=np.array([-0.70, -0.62, -0.57, -0.49, -0.44, -0.38]),
    reduction_sigma=np.array([0.20, 0.24, 0.29, 0.33, 0.41, 0.46]),
    recording_s_logit=-0.3,
    recording_s_sigma=0.8,
    recording_s_year_sigma=0.31,
    recording_s_drift_sigma=0.09,
    reduction_age_step_sigma=0.12,
    false_positive_rate=1.1e-4,
    reduction_calibration_shift_logit=0.1,
)
ANCHOR = SurveillanceAnchor(
    mid_year_idx=np.array([0, 1, 2]),
    log_prevalence=np.log([0.00121, 0.00128, 0.00133]),
    half_width=1,
    mid_years=(2016, 2017, 2018),
    window_births=np.array([[5.0, 6.0, 8.0], [6.0, 8.0, 7.0], [8.0, 7.0, 4.0]]),
)
ANCHOR_SETTINGS = AnchorSettings(
    level_sigma=0.03,
    trend_sigma=0.014,
    obs_sigma=0.06,
    obs_sigma_fixed=0.07,
    overlap_share=0.6,
    level_prior_prevalence=0.0011,
)
PANEL_SETTINGS = PanelSettings(
    prevalence_trend_sigma=0.006,
    loading_sigma=0.4,
    factor_sigma=0.05,
    condition_trend_sigma=0.025,
    idiosyncratic_sigma=0.07,
)


@dataclass(frozen=True)
class Case:
    """One model, with any settings that differ from the shared design."""

    model_id: str
    priors: dict[str, Any] = field(default_factory=dict)
    anchor: dict[str, Any] = field(default_factory=dict)
    panel: dict[str, Any] = field(default_factory=dict)


CASES = {name: Case(name) for name in core_model_names()} | {
    "DSP004-correlated-errors": Case(
        "DSP004", priors={"reduction_error_correlation": 0.6}
    ),
    "DSP008-estimated-observation-sd": Case("DSP008", anchor={"obs_sigma_fixed": None}),
    "DSP009-flat-forecast": Case("DSP009", anchor={"forecast_flat": True}),
    "DSP010-pinned-panel": Case(
        "DSP010", panel={"loading_fixed": 0.7, "prevalence_trend_sigma": 0.0}
    ),
}


def _design(case: Case) -> tuple[pd.DataFrame, CoreFitSpecification]:
    definition = get_core_model_definition(case.model_id)
    cells = pd.MultiIndex.from_product(
        [range(N_YEAR), range(len(AGES)), (0, 1)],
        names=["year_idx", "age_idx", "revised"],
    ).to_frame(index=False)
    order = np.arange(len(cells))
    cells["N_cell"] = 40_000 + 1_300 * order
    cells["R_cell"] = 12 + 5 * order % 17
    if definition.age_model == "single_year":
        cells["maternal_age"] = AGES[cells["age_idx"]]
    else:
        cells["age_idx"] = 2 * cells["age_idx"] + 1
    cells.attrs.update(n_year=N_YEAR, year_range=(2016, 2021))

    panel = None
    if definition.recording_panel == "anomaly":
        # The panel starts in the third modelled year. Its reference is not its
        # first year, so the walk, trends and composition all need re-centring.
        panel = AnomalyPanel(
            condition=("a", "b"),
            year_idx=np.array([2, 3, 4, 5]),
            years=(2018, 2019, 2020, 2021),
            flags=np.array([[190, 310], [205, 290], [180, 330], [170, 305]]),
            births=cells.groupby("year_idx")["N_cell"].sum().to_numpy(float)[2:],
            expected_share=np.array(
                [[5.0, 8.0], [5.1, 7.8], [5.3, 7.7], [5.6, 7.9]],
            )
            * 1e-4,
            true_trend_log_per_year=np.array([0.01, -0.02]),
            reference_year_idx=1,
        )
    return cells, CoreFitSpecification(
        definition,
        replace(PRIORS, **case.priors),
        (2016, 2021),
        anchor=ANCHOR if definition.reduction_model == "anchor" else None,
        panel=panel,
        anchor_settings=replace(ANCHOR_SETTINGS, **case.anchor),
        panel_settings=replace(PANEL_SETTINGS, **case.panel),
    )


def _fixed_point(model: Any) -> dict[str, np.ndarray]:
    """Move every parameter away from its prior centre by a repeatable amount."""
    rng = np.random.default_rng(20261223)
    small = {
        "anchor_log_level_start": 0.03,
        "anchor_log_slope_start": 0.03,
        "panel_prevalence_trend": 0.005,
    }
    return {
        name: np.asarray(value)
        + small.get(name, 0.3) * rng.uniform(0.5, 1.5, np.shape(value))
        for name, value in sorted(model.initial_point().items())
    }


def _compile(model: Any, names: list[str]) -> Callable[..., tuple[dict, dict]]:
    """Return the model's log-probability terms and named values at a point.

    The function runs once or twice, so skip the graph optimisation and machine
    code that a sampler needs.
    """
    import pytensor

    factors = [*model.basic_RVs, *model.potentials]
    terms = [term.sum() for term in model.logp(factors, sum=False)]
    values = model.replace_rvs_by_values([model[name] for name in names])
    function = pytensor.function(
        model.value_vars,
        [*terms, *values],
        mode="FAST_COMPILE",
        on_unused_input="ignore",
    )

    def evaluate(point: dict[str, np.ndarray]) -> tuple[dict, dict]:
        out = function(*[point[variable.name] for variable in model.value_vars])
        term_names = [factor.name for factor in factors]
        return (
            dict(zip(term_names, map(float, out[: len(terms)]), strict=True)),
            dict(zip(names, map(np.asarray, out[len(terms) :]), strict=True)),
        )

    return evaluate


def _half_normal_log_scale(log_value: np.ndarray, scale: float) -> float:
    """Half-normal density of a scale that is sampled on the log scale."""
    return float(halfnorm(scale=scale).logpdf(np.exp(log_value)) + log_value)


def _walk(steps: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(steps)])


def _anchored_prevalence(
    spec: CoreFitSpecification, point: dict[str, np.ndarray], terms: dict, values: dict
) -> np.ndarray:
    """Annual prevalence for the modelled years, from a local linear trend."""
    settings, anchor = spec.anchor_settings, spec.anchor
    assert anchor is not None and anchor.window_births is not None
    half, n_latent = anchor.half_width, N_YEAR + 2 * anchor.half_width
    level_sd = np.exp(point["anchor_level_sigma_log__"])
    trend_sd = np.exp(point["anchor_trend_sigma_log__"])
    slope = point["anchor_log_slope_start"] + _walk(
        trend_sd * point["anchor_trend_innovation_raw"]
    )
    steps = slope[:-1] + level_sd * point["anchor_level_innovation_raw"]
    if settings.forecast_flat:
        # Latent year j is model year j - half. Step j leads into latent year j + 1.
        last_covered = anchor.mid_year_idx.max() + half
        steps = np.where(np.arange(1, n_latent) - half > last_covered, 0.0, steps)
    latent = np.exp(point["anchor_log_level_start"] + _walk(steps))

    weights = np.zeros((len(anchor.mid_year_idx), n_latent))
    for row, middle in enumerate(anchor.mid_year_idx):
        for offset in range(-half, half + 1):
            share = anchor.window_births[row, offset + half]
            weights[row, middle + offset + half] = share
        weights[row] /= weights[row].sum()
    window_means = weights @ latent
    norms = np.linalg.norm(weights, axis=1)
    overlap = weights @ weights.T / np.outer(norms, norms)
    correlation = np.where(
        np.eye(len(norms)) == 1, 1.0, settings.overlap_share * overlap
    )
    if settings.obs_sigma_fixed is None:
        obs_sd = np.exp(point["anchor_obs_sigma_log__"])
        terms["anchor_obs_sigma"] = _half_normal_log_scale(
            point["anchor_obs_sigma_log__"], settings.obs_sigma
        )
    else:
        obs_sd = settings.obs_sigma_fixed

    terms["anchor_log_level_start"] = norm(
        np.log(settings.level_prior_prevalence), 0.25
    ).logpdf(point["anchor_log_level_start"])
    terms["anchor_log_slope_start"] = norm(0, 5 * settings.trend_sigma).logpdf(
        point["anchor_log_slope_start"]
    )
    terms["anchor_level_sigma"] = _half_normal_log_scale(
        point["anchor_level_sigma_log__"], settings.level_sigma
    )
    terms["anchor_trend_sigma"] = _half_normal_log_scale(
        point["anchor_trend_sigma_log__"], settings.trend_sigma
    )
    for name in ("anchor_level_innovation_raw", "anchor_trend_innovation_raw"):
        terms[name] = norm.logpdf(point[name]).sum()
    terms["anchor_obs"] = multivariate_normal(
        np.log(window_means), obs_sd**2 * correlation
    ).logpdf(anchor.log_prevalence)
    values["anchor_window_prevalence"] = window_means
    values["prevalence_year"] = latent[half : half + N_YEAR]
    return values["prevalence_year"]


def _panel_offset(
    spec: CoreFitSpecification, point: dict[str, np.ndarray], terms: dict, values: dict
) -> np.ndarray:
    """Change in Down syndrome recording log odds that the panel implies."""
    settings, panel = spec.panel_settings, spec.panel
    assert panel is not None
    reference = panel.reference_year_idx
    elapsed = (panel.year_idx - panel.year_idx[reference]).astype(float)
    walk = _walk(settings.factor_sigma * point["panel_common_innovation_raw"])
    common = walk - walk[reference]
    trend_sd = np.exp(point["panel_condition_trend_scale_log__"])
    year_sd = np.exp(point["panel_idiosyncratic_scale_log__"])
    condition_trend = (
        panel.true_trend_log_per_year + trend_sd * point["panel_condition_trend_raw"]
    )
    rate = expit(
        point["panel_condition_logit_level"]
        + np.log(panel.expected_share / panel.expected_share[reference])
        + np.outer(elapsed, condition_trend)
        + common[:, None]
        + year_sd * point["panel_idiosyncratic_raw"]
    )

    terms["panel_condition_logit_level"] = (
        norm(logit(panel.expected_share[reference]), 1)
        .logpdf(point["panel_condition_logit_level"])
        .sum()
    )
    terms["panel_condition_trend_scale"] = _half_normal_log_scale(
        point["panel_condition_trend_scale_log__"], settings.condition_trend_sigma
    )
    terms["panel_idiosyncratic_scale"] = _half_normal_log_scale(
        point["panel_idiosyncratic_scale_log__"], settings.idiosyncratic_sigma
    )
    for name in (
        "panel_common_innovation_raw",
        "panel_condition_trend_raw",
        "panel_idiosyncratic_raw",
    ):
        terms[name] = norm.logpdf(point[name]).sum()
    terms["panel_obs"] = binom(panel.births[:, None], rate).logpmf(panel.flags).sum()

    prevalence_trend, loading = 0.0, settings.loading_fixed
    if settings.prevalence_trend_sigma > 0:
        prevalence_trend = point["panel_prevalence_trend"]
        terms["panel_prevalence_trend"] = norm(
            0, settings.prevalence_trend_sigma
        ).logpdf(prevalence_trend)
    if loading is None:
        loading = point["panel_loading_ds"]
        terms["panel_loading_ds"] = norm(1, settings.loading_sigma).logpdf(loading)
    recording_factor = common - prevalence_trend * elapsed
    values["panel_common_change_ratio"] = np.exp(common[-1])
    values["panel_recording_factor_ratio"] = np.exp(recording_factor[-1])
    offset = np.zeros(N_YEAR)
    offset[panel.year_idx] = loading * recording_factor
    return offset


def _reference(
    cells: pd.DataFrame, spec: CoreFitSpecification, point: dict[str, np.ndarray]
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Log-probability terms and published quantities from the model equations."""
    definition, priors = spec.definition, spec.priors
    terms: dict[str, Any] = {}
    values: dict[str, Any] = {}
    year = cells["year_idx"].to_numpy()
    births = cells["N_cell"].to_numpy(float)
    theta = (
        np.asarray(get_ds_lb_nt_probability_array(cells["maternal_age"].to_numpy()))
        if definition.age_model == "single_year"
        else BAND_THETA[cells["age_idx"]]
    )

    def by_year(cell_values: np.ndarray) -> np.ndarray:
        return np.bincount(year, weights=cell_values)

    # Probability q that a birth has Down syndrome.
    if definition.reduction_model == "anchor":
        prevalence = _anchored_prevalence(spec, point, terms, values)
        eta = prevalence / (by_year(births * theta) / by_year(births))
        unclipped = theta * eta[year]
        terms["p_ds_lb_overshoot_barrier"] = (
            -1000 * np.logaddexp(0, 200 * (unclipped - 1)).sum() / 200
        )
        q = np.clip(unclipped, 1e-12, 1 - 1e-9)
    else:
        centre = priors.reduction_logit + priors.reduction_calibration_shift_logit
        if priors.reduction_error_correlation:
            share = priors.reduction_error_correlation
            correlation = np.where(np.eye(N_YEAR) == 1, 1.0, share)
            scale = np.diag(priors.reduction_sigma)
            raw = point["rho_logit_year_raw"]
            terms["rho_logit_year_raw"] = norm.logpdf(raw).sum()
            rho_logit = centre + np.linalg.cholesky(scale @ correlation @ scale) @ raw
        else:
            rho_logit = point["rho_logit_year"]
            terms["rho_logit_year"] = (
                norm(centre, priors.reduction_sigma).logpdf(rho_logit).sum()
            )
        rho_cell = expit(rho_logit)[year]
        if definition.reduction_model == "year_age":
            steps = point["rho_age_step"]
            terms["rho_age_step"] = (
                norm(0, priors.reduction_age_step_sigma * np.sqrt(np.diff(AGES)))
                .logpdf(steps)
                .sum()
            )
            curve = _walk(steps) - _walk(steps).mean()
            values["rho_age_offset"] = curve
            curve_cell = curve[cells["age_idx"]]
            # One intercept a year makes the weighted mean equal the national margin.
            for index in range(N_YEAR):
                here = year == index
                weight = births[here] * theta[here] / (births * theta)[here].sum()
                intercept = brentq(
                    lambda x, w=weight, c=curve_cell[here], margin=rho_logit[index]: (
                        w @ expit(x + c) - expit(margin)
                    ),
                    -20,
                    20,
                    xtol=1e-14,
                )
                rho_cell[here] = expit(intercept + curve_cell[here])
        eta = 1 - expit(rho_logit)
        q = theta * (1 - rho_cell)

    # Probability s that the certificate records Down syndrome when present.
    level = point["recording_s_logit"]
    terms["recording_s_logit"] = norm(
        priors.recording_s_logit, priors.recording_s_sigma
    ).logpdf(level)
    change = np.zeros(N_YEAR)
    if definition.recording_model == "year":
        raw = point["recording_s_year_offset_raw"]
        terms["recording_s_year_offset_raw"] = (
            norm(0, priors.recording_s_year_sigma).logpdf(raw).sum()
        )
        change = raw - raw.mean()
    if definition.recording_drift == "post_anchor":
        steps = point["recording_s_drift_innovation_raw"]
        terms["recording_s_drift_innovation_raw"] = norm.logpdf(steps).sum()
        # The last window ends in model year 3, so years 4 and 5 drift.
        change[4:] = np.cumsum(priors.recording_s_drift_sigma * steps)
    if definition.recording_panel == "anomaly":
        change = _panel_offset(spec, point, terms, values)
    s_logit = level + change[year]
    if definition.recording_model == "revision":
        gap = point["recording_s_unrevised_offset"]
        terms["recording_s_unrevised_offset"] = norm(
            0, priors.recording_s_sigma
        ).logpdf(gap)
        s_logit = np.where(cells["revised"] == 1, s_logit, s_logit + gap)
        values["recording_s_unrevised"] = expit(level + gap)
    s = expit(s_logit)
    values["recording_s"] = expit(level)
    values["recording_s_year"] = expit(level + change)
    if definition.recording_drift == "post_anchor":
        values["recording_s_drift_ratio"] = expit(level + change[-1]) / expit(level)
    if definition.recording_panel == "anomaly":
        values["recording_s_panel_ratio"] = expit(level + change[-1]) / expit(level)

    p = q * s + (1 - q) * priors.false_positive_rate
    terms["R_obs"] = binom(births, p).logpmf(cells["R_cell"]).sum()
    expected = by_year(births * q)
    values |= {
        "p_ds_lb": q,
        "p_recorded": p,
        "eta_year": eta,
        "rho_year": 1 - eta,
        "true_count_year": expected,
        "expected_ds_count_year": expected,
        "recorded_count_year_mu": by_year(births * p),
        "true_count_total": expected.sum(),
        "expected_ds_count_total": expected.sum(),
    }
    return {name: float(term) for name, term in terms.items()}, values


@pytest.mark.parametrize("name", CASES)
def test_model_matches_independent_likelihood(name: str) -> None:
    cells, spec = _design(CASES[name])
    model = spec.build(cells)
    point = _fixed_point(model)
    _, published = _reference(cells, spec, point)
    points = [point]
    if spec.anchor is not None:
        # Raise prevalence until the most likely cell passes probability one. Only
        # there do the clip and the barrier change the log probability.
        high = point["anchor_log_level_start"] + np.log(
            1.3 / published["p_ds_lb"].max()
        )
        points.append({**point, "anchor_log_level_start": high})

    evaluate = _compile(model, list(published))
    for current in points:
        expected_terms, expected_values = _reference(cells, spec, current)
        terms, values = evaluate(current)
        assert terms == pytest.approx(expected_terms, rel=1e-9, abs=1e-9)
        for key, expected in expected_values.items():
            assert values[key] == pytest.approx(expected, rel=1e-9), key
