# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Trend models and rates that the recorded Down syndrome scripts share.

AI-assisted revision by Codex (GPT-6).

The first part fits log-linear year trends to tables of counts with Poisson
GLMs. The caller of ``annual_change`` gives the interval rule, because the
published tables use different ones.

The second part, from ``fit_trends``, works on arrays with axes race, age
stratum, year. A leading axis batches simulations. Conditioning on each
race-age case total removes its free Poisson intercept. The fitted slopes and
their profile likelihood equal those of a Poisson GLM with log(births) offsets
and separate race-age intercepts.

All are models of recorded status, not true prevalence or recording
sensitivity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from dse_research_utils.plot.io import save_styled_figure
from dse_research_utils.plot.styles import DPI_FILE
from scipy.linalg import null_space
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import chi2, gamma

STANDARD_YEAR = 2018
# Single years of maternal age, with 19 for under 20 and 45 for 45 and over.
STRATA = np.arange(19, 46)
BANDS = {
    "Under 25": (0, 24),
    "25–29": (25, 29),
    "30–34": (30, 34),
    "35–39": (35, 39),
    "40 and over": (40, 99),
}
# Standard errors on each side of a 95% normal interval. The scripts differ in
# rounding, and the last digits of their published tables depend on it.
Z95 = 1.959963984540054
Z95_ROUNDED = 1.96


def save_figure(fig, out, stem):
    """Write one figure as PNG and SVG at file resolution, then close it."""
    save_styled_figure(
        out, stem, fig=fig, dpi=DPI_FILE, bbox_inches="tight", svg=True, close=True
    )


def percent_change(log_change):
    return 100 * (np.exp(log_change) - 1)


def poisson_fit(counts, design, exposure):
    """Poisson GLM of ``counts`` on ``design`` with log(exposure) as the offset."""
    return sm.GLM(
        np.asarray(counts, dtype=float),
        design,
        family=sm.families.Poisson(),
        offset=np.log(np.asarray(exposure, dtype=float)),
    ).fit()


def pearson_dispersion(fit):
    """Pearson chi-square per residual degree of freedom, or 1 when none is left."""
    return fit.pearson_chi2 / fit.df_resid if fit.df_resid else 1.0


def annual_change(fit, quantile):
    """Percentage change a year from the ``year_centred`` term, with 95% limits.

    ``quantile`` is the number of standard errors on each side. The plain limits
    take the counts as Poisson. The widened limits multiply the standard error
    by the square root of the Pearson dispersion when that is above one. The
    dispersion itself is returned as fitted, so it can be below one.
    """
    slope, se = fit.params["year_centred"], fit.bse["year_centred"]
    dispersion = pearson_dispersion(fit)
    widened_se = se * np.sqrt(max(1.0, dispersion))
    return dict(
        annual_pct=percent_change(slope),
        lower_95=percent_change(slope - quantile * se),
        upper_95=percent_change(slope + quantile * se),
        widened_lower_95=percent_change(slope - quantile * widened_se),
        widened_upper_95=percent_change(slope + quantile * widened_se),
        pearson_dispersion=dispersion,
        log_slope=slope,
        widened_se=widened_se,
    )


def stratum_year_design(strata, year_terms, extra=()):
    """Stratum indicators, extra terms, and a centred year or year indicators."""
    stratum = pd.get_dummies(strata.stratum, prefix="stratum", dtype=float)
    parts = [stratum, strata[list(extra)].astype(float)]
    if year_terms == "linear":
        centre = (strata.year.min() + strata.year.max()) / 2
        parts.append(pd.DataFrame({"year_centred": strata.year - centre}))
    else:
        parts.append(
            pd.get_dummies(strata.year, prefix="year", dtype=float).iloc[:, 1:]
        )
    return pd.concat(parts, axis=1)


def age_adjusted_trend(counts, strata, exposure="births", extra=()):
    """Log-linear year trend with separate maternal-age-stratum intercepts.

    Returns the annual percentage change with Wald and dispersion-scaled 95%
    intervals of 1.96 standard errors, and a likelihood-ratio check of a
    straight line against one level for each year. ``extra`` names further
    columns of ``strata`` to include as covariates in both models; their rate
    ratios are returned.
    """
    linear = poisson_fit(
        counts, stratum_year_design(strata, "linear", extra), strata[exposure]
    )
    yearly = poisson_fit(
        counts, stratum_year_design(strata, "yearly", extra), strata[exposure]
    )
    change = annual_change(linear, Z95_ROUNDED)
    years = strata.year.max() - strata.year.min()
    lr = linear.deviance - yearly.deviance
    df = int(round(linear.df_resid - yearly.df_resid))
    trend = dict(
        first_year=int(strata.year.min()),
        last_year=int(strata.year.max()),
        cases=float(np.sum(counts)),
        annual_pct=change["annual_pct"],
        lower_95=change["lower_95"],
        upper_95=change["upper_95"],
        pearson_dispersion=change["pearson_dispersion"],
        lower_95_scaled=change["widened_lower_95"],
        upper_95_scaled=change["widened_upper_95"],
        change_first_to_last_pct=percent_change(change["log_slope"] * years),
        yearly_vs_linear_lr=lr,
        yearly_vs_linear_df=df,
        yearly_vs_linear_p=float(chi2.sf(lr, df)),
    )
    for name in extra:
        value, error = linear.params[name], linear.bse[name]
        trend[f"{name}_rate_ratio"] = float(np.exp(value))
        trend[f"{name}_lower_95"] = float(np.exp(value - Z95_ROUNDED * error))
        trend[f"{name}_upper_95"] = float(np.exp(value + Z95_ROUNDED * error))
    year_ratios = {
        int(name.split("_")[1]): float(np.exp(value))
        for name, value in yearly.params.items()
        if name.startswith("year_")
    }
    return trend, year_ratios


def standard_weights(strata):
    """Share of births in each maternal-age stratum in the standard year."""
    births = strata.loc[strata.year == STANDARD_YEAR].set_index("stratum").births
    births = births.reindex(STRATA)
    if births.isna().any():
        raise ValueError(f"Missing {STANDARD_YEAR} age stratum")
    return births / births.sum()


def direct_rate(part, weights, count, exposure):
    """One direct standardised rate with a pointwise Fay-Feuer interval.

    Returns NaN values when any standard stratum has no exposure.
    """
    part = part.set_index("stratum").reindex(weights.index)
    if part[exposure].isna().any() or (part[exposure] <= 0).any():
        return np.nan, np.nan, np.nan
    return gamma_interval(
        part[count].to_numpy(), part[exposure].to_numpy(), weights.to_numpy()
    )


def gamma_interval(counts, births, weights, alpha=0.05):
    """Fay-Feuer interval, including the maximum weight over zero-count cells."""
    coefficients = np.asarray(weights) / np.asarray(births) * 10000
    rate = float(coefficients @ counts)
    variance = float(coefficients**2 @ counts)
    maximum = float(coefficients.max())
    lower = (
        0.0
        if rate == 0
        else gamma.ppf(alpha / 2, rate**2 / variance, scale=variance / rate)
    )
    upper_variance = variance + maximum**2
    upper_mean = rate + maximum
    upper = gamma.ppf(
        1 - alpha / 2, upper_mean**2 / upper_variance, scale=upper_variance / upper_mean
    )
    return rate, float(lower), float(upper)


def holm(p):
    """Holm's step-down adjustment of p-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.minimum(
        1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    result = np.empty_like(p)
    result[order] = adjusted
    return result


def fit_trends(y, n, t, z):
    """Profile Poisson MLE using race-age-specific slopes specified by z.

    alpha[r,a] is eliminated analytically. All derivatives use the first and
    second moments of year. A leading dimension permits batching simulations.
    """
    y = np.asarray(y, dtype=float)
    n, t, z = (np.asarray(value, dtype=float) for value in (n, t, z))
    if y.ndim == 3:
        y = y[None, ...]
    if (
        y.ndim != 4
        or n.shape != y.shape[1:]
        or t.shape != (y.shape[-1],)
        or z.shape[:2] != y.shape[1:3]
        or not all(np.isfinite(value).all() for value in (y, n, t, z))
        or (n <= 0).any()
        or (y < 0).any()
    ):
        raise ValueError("Require finite non-negative counts and positive birth cells")
    case_totals = y.sum(-1)
    case_times = (y * t).sum(-1)
    beta = np.zeros((len(y), z.shape[-1]))
    for _ in range(100):
        slopes = np.einsum("rap,bp->bra", z, beta)
        logits = np.log(n) + slopes[..., None] * t
        logp = logits - logsumexp(logits, axis=-1, keepdims=True)
        p = np.exp(logp)
        mean = (p * t).sum(-1)
        variance = (p * (t - mean[..., None]) ** 2).sum(-1)
        scores = case_times - case_totals * mean
        score = np.einsum("bra,rap->bp", scores, z)
        information = np.einsum("bra,rap,raq->bpq", case_totals * variance, z, z)
        step = np.linalg.solve(information, score[..., None])[..., 0]
        if np.max(np.abs(step)) < 1e-10:
            break
        step *= np.minimum(1, 0.5 / np.maximum(np.max(np.abs(step), axis=-1), 1e-30))[
            :, None
        ]
        beta += step
    else:
        raise RuntimeError("Trend fit did not converge")
    return {
        "beta": beta,
        "information": information,
        "p": p,
        "logp": logp,
        "ll": (y * logp).sum((-3, -2, -1)),
        "score_max": float(np.abs(score).max()),
    }


def simulate_conditional(rng, totals, p, batch):
    draws = np.zeros((batch, *p.shape), dtype=np.int64)
    # Draw each year but the last from a binomial, given the cases still to
    # place. The last year takes the rest, so every case total is kept.
    remaining = np.broadcast_to(totals, (batch, *totals.shape)).copy().astype(np.int64)
    survival = np.ones(p.shape[:-1])
    for j in range(p.shape[-1] - 1):
        probability = np.clip(p[..., j] / survival, 0, 1)
        draws[..., j] = rng.binomial(remaining, probability)
        remaining -= draws[..., j]
        survival -= p[..., j]
    draws[..., -1] = remaining
    assert np.array_equal(draws.sum(-1), np.broadcast_to(totals, draws.shape[:-1]))
    return draws


def bootstrap_test(y, n, t, low, high, repetitions, seed):
    """Conditional null simulation, with plus-one p-value and Monte Carlo SE."""
    if repetitions < 1:
        raise ValueError("At least one bootstrap repetition is required")
    null = fit_trends(y, n, t, low)
    alt = fit_trends(y, n, t, high)
    observed = float(2 * (alt["ll"] - null["ll"])[0])
    exceed = 0
    rng = np.random.default_rng(seed)
    for start in range(0, repetitions, 128):
        drawn = simulate_conditional(
            rng, y.sum(-1), null["p"][0], min(128, repetitions - start)
        )
        a = fit_trends(drawn, n, t, low)
        b = fit_trends(drawn, n, t, high)
        statistic = 2 * (b["ll"] - a["ll"])
        assert statistic.min() > -1e-7
        exceed += int(np.sum(statistic >= observed))
    p = (exceed + 1) / (repetitions + 1)
    return {
        "lrt": observed,
        "df": high.shape[-1] - low.shape[-1],
        "repetitions": repetitions,
        "exceedances": exceed,
        "seed": seed,
        "bootstrap_p": p,
        "mc_se": float(np.sqrt(p * (1 - p) / repetitions)),
    }


def constrained_contrast(y, n, t, z, fit, contrast):
    basis = null_space(contrast[None, :])
    null_z = z @ basis
    null = fit_trends(y, n, t, null_z)
    estimate = float(contrast @ fit["beta"][0])
    statistic = max(0, float(2 * (fit["ll"] - null["ll"])[0]))
    return {
        "log_annual_factor_ratio": estimate,
        "annual_factor_ratio": float(np.exp(estimate)),
        "lrt": statistic,
        "p_value": float(chi2.sf(statistic, 1)),
    }, null_z


def profile_contrast(y, n, t, z, fit, contrast):
    """Pointwise 95% likelihood interval for exp(contrast @ beta).

    The cutoff is asymptotic chi-square(1). These intervals are not adjusted
    for multiple comparisons, even when accompanying p-values are adjusted.
    """
    basis = null_space(contrast[None, :])
    null_z = z @ basis
    direction = contrast / (contrast @ contrast)
    multiplier = z @ direction
    estimate = float(contrast @ fit["beta"][0])
    best = fit["ll"][0]

    def objective(value):
        adjusted = n * np.exp(multiplier[..., None] * value * t)
        restricted = fit_trends(y, adjusted, t, null_z)
        return 2 * (best - restricted["ll"][0]) - chi2.ppf(0.95, 1)

    step = 0.1
    while objective(estimate - step) < 0:
        step *= 2
    lower = brentq(objective, estimate - step, estimate)
    step = 0.1
    while objective(estimate + step) < 0:
        step *= 2
    upper = brentq(objective, estimate, estimate + step)
    return float(np.exp(lower)), float(np.exp(upper))


def trend_designs(races, ages):
    """Age-only null and age-plus-race alternative with first race as reference.

    The seven bands are under 20, 20-24, 25-29, 30-34, 35-39, 40-44, 45+.
    Only bands present in ages enter the design, permitting age restrictions.
    """
    bands = np.searchsorted([20, 25, 30, 35, 40, 45], ages, side="right")
    present, codes = np.unique(bands, return_inverse=True)
    age = np.broadcast_to(
        np.eye(len(present))[codes], (len(races), len(ages), len(present))
    )
    race = np.broadcast_to(
        np.eye(len(races))[:, None, :], (len(races), len(ages), len(races))
    )
    return age, np.concatenate([age, race[..., 1:]], axis=-1), race


def fitted_proportions(y, n, t, z, fit, weights):
    """Return modelled proportions per 10,000 at fixed age weights.

    Recover intercepts from observed stratum totals and fitted slopes. A
    stratum with no cases throughout has fitted mean zero at the boundary.
    These are point estimates, not interval estimates. In particular, sums
    of age-specific exponential curves need not have one annual multiplier.
    """
    slopes = z @ fit["beta"][0]
    relative = np.exp(slopes[..., None] * t)
    denominator = (n * relative).sum(-1)
    intercept = y.sum(-1) / denominator
    return np.einsum("rat,a->rt", intercept[..., None] * relative, weights) * 10000
