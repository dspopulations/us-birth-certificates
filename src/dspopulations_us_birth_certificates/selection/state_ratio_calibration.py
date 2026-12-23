# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Simulation-based calibration of the stage 1 state ratio model.

AI-assisted by Claude Code (Fable 5.2), revised with Claude Code (Opus 5.5).

This is check 3 of the design note, for stage 1. One simulation:

1. draws every parameter from the model's priors;
2. simulates certificate and surveillance counts from those values, and hides
   certificate counts from 1 to 9 as the source does;
3. fits the model to the simulated counts;
4. records where each true value ranks among the posterior draws, and whether
   the 50% and 89% intervals hold it.

If the priors, the simulator, the model and the sampler agree, a true value
is equally likely to take any rank, and each interval holds the true value at
its stated rate. Ranks that pile up at one end show a biased posterior. Ranks
that pile up at both ends show intervals that are too narrow.

The prior draws and the counts come from NumPy code that does not use the
PyMC model. The check therefore also compares two implementations of the
model.

The check keeps the real design: the tracked births, programmes, windows and
programme types. It says nothing about whether the model describes the real
counts. Calibration on simulated counts is a property of the code and the
sampler, not of the assumptions.

Design: ``notes/20261217-state-surveillance-model-design.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from dspopulations_us_birth_certificates.intervals import (
    equal_tail_interval,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection.state_ratio import (
    StateRatioDesign,
    StateRatioSpecification,
    StateRatioTruth,
    expected_counts,
    simulate_state_ratio,
    state_ratio_design,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    StateRatioInputs,
)
from dspopulations_us_birth_certificates.selection.state_ratio_scenarios import (
    fit_and_validate,
)

# Posterior draws kept for the ranks. Draws next to each other in a chain are
# alike, and like draws push ranks toward both ends. The kept draws are spread
# evenly over each chain. Numerical validation asks for an effective sample
# size of 400, so 200 kept draws are close to independent in a fit that passes.
DEFAULT_RANK_DRAWS = 200
# Intervals whose coverage the check records.
COVERAGE_PROBS: tuple[float, ...] = (0.5, 0.89)
# A quantity counts as flagged when its test of even ranks gives a p-value
# below this.
LOW_P_VALUE = 0.01
# Label of a quantity that has one value, not one per state, year or type.
SCALAR_LABEL = "value"

_KEYS = ["variable", "label", "group"]
# Variance of a rank fraction when every rank is equally likely.
_UNIFORM_VARIANCE = 1.0 / 12.0


@dataclass(frozen=True)
class PriorDraw:
    """One draw of every parameter from the model's priors.

    ``shared`` holds the terms that states share, under the model's names.
    ``truth`` holds the state terms, the programme-type effects and the extra
    spreads, in the form the simulator takes.
    """

    truth: StateRatioTruth
    shared: Mapping[str, float]


def draw_prior(
    inputs: StateRatioInputs,
    specification: StateRatioSpecification | None = None,
    *,
    seed: int,
    design: StateRatioDesign | None = None,
) -> PriorDraw:
    """Draw every parameter of the model from its priors, in NumPy.

    The draws follow ``build_state_ratio_model``. Each state term is normal
    around a shared level, with a half-normal spread across states. A
    programme-type effect exists for each type that a window has, other than
    the reference type. ``design`` is as in ``expected_counts``.
    """
    spec = specification or StateRatioSpecification()
    design = design or state_ratio_design(inputs, spec)
    priors = spec.priors
    rng = np.random.default_rng(seed)
    n_state = len(inputs.states)
    shared: dict[str, float] = {}

    def half_normal(sigma: float) -> float:
        return float(abs(rng.normal(0.0, sigma)))

    def state_terms(
        name: str, centre: float, centre_sigma: float, spread_sigma: float
    ) -> np.ndarray:
        shared[name] = float(rng.normal(centre, centre_sigma))
        shared[f"{name}_state_sd"] = half_normal(spread_sigma)
        return shared[name] + shared[f"{name}_state_sd"] * rng.standard_normal(n_state)

    prevalence_log_level = state_terms(
        "prevalence_log_level",
        float(np.log(priors.prevalence_level)),
        priors.prevalence_level_sigma,
        priors.prevalence_state_sigma,
    )
    ratio_log_level = state_terms(
        "ratio_log_level",
        float(np.log(priors.ratio_level)),
        priors.ratio_level_sigma,
        priors.ratio_state_sigma,
    )
    prevalence_trend = state_terms(
        "prevalence_trend",
        0.0,
        priors.prevalence_trend_sigma,
        priors.prevalence_state_trend_sigma,
    )
    ratio_trend = (
        state_terms(
            "ratio_trend",
            0.0,
            priors.ratio_trend_sigma,
            priors.ratio_state_trend_sigma,
        )
        if spec.ratio_trend
        else np.zeros(n_state)
    )
    outcome_effect = {
        name: float(rng.normal(0.0, priors.programme_type_sigma))
        for name in design.outcome_contrasts
    }
    case_finding_effect = {
        name: float(rng.normal(0.0, priors.programme_type_sigma))
        for name in design.case_finding_contrasts
    }
    extra = spec.likelihood == "negative_binomial"
    return PriorDraw(
        truth=StateRatioTruth(
            prevalence_log_level=prevalence_log_level,
            prevalence_trend=prevalence_trend,
            ratio_log_level=ratio_log_level,
            ratio_trend=ratio_trend,
            outcome_effect=outcome_effect,
            case_finding_effect=case_finding_effect,
            surveillance_extra_cv=(
                half_normal(priors.surveillance_extra_cv_sigma) if extra else 0.0
            ),
            certificate_extra_cv=(
                half_normal(priors.certificate_extra_cv_sigma) if extra else 0.0
            ),
        ),
        shared=shared,
    )


def reference_certificate_year(inputs: StateRatioInputs) -> int:
    """The certificate year nearest the reference year of the rules."""
    years = np.asarray(inputs.certificate_years)
    return int(years[np.argmin(np.abs(years - inputs.rules.reference_year))])


@dataclass(frozen=True)
class _Target:
    """One reported variable: its true values and where its draws are."""

    variable: str
    labels: tuple[str, ...]
    groups: tuple[str, ...]
    truth: np.ndarray
    # Coordinates of the posterior variable to keep. A list keeps the
    # dimension and a single value drops it.
    select: Mapping[str, Any] = field(default_factory=dict)


def _scalar(variable: str, value: float, group: str) -> _Target:
    return _Target(variable, (SCALAR_LABEL,), (group,), np.array([float(value)]))


def _targets(
    inputs: StateRatioInputs,
    draw: PriorDraw,
    specification: StateRatioSpecification,
    design: StateRatioDesign | None = None,
) -> list[_Target]:
    """The quantities the check ranks, with their true values.

    State quantities are for the reference year. A state belongs to the group
    ``programme`` when the fit holds a surveillance window for it.
    """
    design = design or state_ratio_design(inputs, specification)
    truth = draw.truth
    expected = expected_counts(inputs, truth, specification, design=design)
    years = [int(year) for year in inputs.certificate_years]
    reference = reference_certificate_year(inputs)
    states = tuple(str(state) for state in inputs.states)
    state_groups = tuple(
        "programme" if index in set(design.programme_states) else "no programme"
        for index in range(len(states))
    )
    targets = [_scalar(name, value, "shared") for name, value in draw.shared.items()]
    for name, contrasts, effects in (
        ("outcome_effect", design.outcome_contrasts, truth.outcome_effect),
        (
            "case_finding_effect",
            design.case_finding_contrasts,
            truth.case_finding_effect,
        ),
    ):
        if contrasts:
            targets.append(
                _Target(
                    name,
                    tuple(contrasts),
                    ("shared",) * len(contrasts),
                    np.array([effects[value] for value in contrasts], dtype=float),
                )
            )
    if specification.likelihood == "negative_binomial":
        targets += [
            _scalar("surveillance_extra_cv", truth.surveillance_extra_cv, "shared"),
            _scalar("certificate_extra_cv", truth.certificate_extra_cv, "shared"),
        ]

    national = expected["national_ratio"]
    national_years = list(dict.fromkeys([years[0], reference, years[-1]]))
    span = max(len(years) - 1, 1)
    targets += [
        _Target(
            "national_ratio",
            tuple(str(year) for year in national_years),
            ("national",) * len(national_years),
            national[[years.index(year) for year in national_years]],
            {"certificate_year": national_years},
        ),
        _scalar(
            "national_ratio_annual_change",
            (national[-1] / national[0]) ** (1.0 / span) - 1.0,
            "national",
        ),
        _Target(
            "national_surveillance_prevalence",
            (str(reference),),
            ("national",),
            expected["national_surveillance_prevalence"][[years.index(reference)]],
            {"certificate_year": [reference]},
        ),
        _Target(
            "ratio",
            states,
            state_groups,
            expected["ratio"][:, years.index(reference)],
            {"certificate_year": reference},
        ),
        _Target(
            "surveillance_prevalence",
            states,
            state_groups,
            expected["surveillance_prevalence"][:, list(inputs.years).index(reference)],
            {"year": reference},
        ),
    ]
    if specification.ratio_trend:
        targets.append(
            _Target(
                "ratio_state_trend",
                states,
                state_groups,
                np.asarray(truth.ratio_trend, dtype=float),
            )
        )
    return targets


def true_values(
    inputs: StateRatioInputs,
    draw: PriorDraw,
    specification: StateRatioSpecification | None = None,
) -> pd.DataFrame:
    """The true value of each quantity the check ranks, for one prior draw."""
    spec = specification or StateRatioSpecification()
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "variable": target.variable,
                    "label": list(target.labels),
                    "group": list(target.groups),
                    "truth": target.truth,
                }
            )
            for target in _targets(inputs, draw, spec)
        ],
        ignore_index=True,
    )


def _posterior(idata: Any, target: _Target) -> np.ndarray:
    """Draws of one target, as chain by draw by quantity."""
    values = idata["posterior"][target.variable]
    if target.select:
        values = values.sel(dict(target.select))
    array = np.asarray(values.transpose("chain", "draw", ...).values, dtype=float)
    array = array.reshape((*array.shape[:2], -1))
    if array.shape[2] != len(target.labels):
        raise ValueError(
            f"{target.variable}: the posterior holds {array.shape[2]} values "
            f"for {len(target.labels)} true values"
        )
    return array


def check_rank_draws(rank_draws: int, chains: int, draws: int) -> None:
    """Check that ``rank_draws`` fits ``chains`` chains of ``draws`` draws.

    Each chain gives ``rank_draws // chains`` kept draws. That must be at
    least one, and no more than the draws in a chain.
    """
    per_chain = rank_draws // chains
    if per_chain < 1 or per_chain > draws:
        raise ValueError(
            f"rank_draws must lie between the number of chains ({chains}) and "
            f"the number of draws ({chains * draws})"
        )


def _thin(values: np.ndarray, rank_draws: int) -> np.ndarray:
    """Keep ``rank_draws`` draws, spread evenly over each chain."""
    n_chain, n_draw = values.shape[:2]
    check_rank_draws(rank_draws, n_chain, n_draw)
    per_chain = rank_draws // n_chain
    step = n_draw // per_chain
    kept = values[:, step - 1 :: step][:, :per_chain]
    return kept.reshape((-1, values.shape[2]))


def rank_table(
    idata: Any,
    inputs: StateRatioInputs,
    draw: PriorDraw,
    specification: StateRatioSpecification | None = None,
    *,
    rank_draws: int = DEFAULT_RANK_DRAWS,
    design: StateRatioDesign | None = None,
) -> pd.DataFrame:
    """Rank each true value among the kept draws, with interval coverage.

    ``rank`` counts the kept draws below the true value, so it runs from 0 to
    ``rank_draws``. The intervals use every draw. ``design`` is as in
    ``expected_counts``.
    """
    spec = specification or StateRatioSpecification()
    frames = []
    for target in _targets(inputs, draw, spec, design):
        values = _posterior(idata, target)
        kept = _thin(values, rank_draws)
        every = values.reshape((-1, values.shape[2]))
        frame = pd.DataFrame(
            {
                "variable": target.variable,
                "label": list(target.labels),
                "group": list(target.groups),
                "truth": target.truth,
                "rank": (kept < target.truth[None, :]).sum(axis=0),
                "rank_draws": len(kept),
                "posterior_mean": every.mean(axis=0),
            }
        )
        for prob in COVERAGE_PROBS:
            lower, upper = equal_tail_interval(every, prob=prob, axis=0)
            name = interval_percent(prob)
            frame[f"lower_{name}"] = lower
            frame[f"upper_{name}"] = upper
            frame[f"covered_{name}"] = (target.truth >= lower) & (target.truth <= upper)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def simulation_seeds(seed: int, simulation: int) -> tuple[int, int, int]:
    """Seeds for the prior draw, the counts and the sampler of one simulation.

    They depend on the run's seed and the simulation's number only, so a
    simulation gives the same counts whatever runs beside it.
    """
    state = np.random.SeedSequence([seed, simulation]).generate_state(3)
    return int(state[0]), int(state[1]), int(state[2])


@dataclass(frozen=True)
class CalibrationTask:
    """All that one simulation needs. It can pass to another process.

    The checks here run before any fit, so a bad setting stops a run before
    it spends time on fits.
    """

    inputs: StateRatioInputs
    specification: StateRatioSpecification
    run_config: Any
    seed: int
    simulation: int
    sampler: Callable[[Any, Any], Any]
    rank_draws: int = DEFAULT_RANK_DRAWS

    def __post_init__(self) -> None:
        # The simulator draws each surveillance window as an independent
        # count, as the count likelihood assumes. The normal likelihood
        # correlates windows that share years, so the simulated counts would
        # not follow the model, and the ranks would be uneven by construction.
        if self.specification.surveillance_likelihood != "count":
            raise ValueError(
                "the calibration simulates independent surveillance counts; "
                "it needs surveillance_likelihood='count'"
            )
        check_rank_draws(self.rank_draws, self.run_config.chains, self.run_config.draws)


def run_simulation(task: CalibrationTask) -> tuple[dict[str, Any], pd.DataFrame]:
    """Draw from the prior, simulate, fit and rank, for one simulation.

    Returns a row that describes the simulation and its fit, and the rank
    table. A fit that fails numerical validation keeps its ranks. Leaving such
    fits out would bias the check toward the easier simulations.
    """
    prior_seed, data_seed, sampler_seed = simulation_seeds(task.seed, task.simulation)
    # The model builds its own design, because the simulated counts change
    # which cells are hidden. Nothing here reads that part of the design.
    design = state_ratio_design(task.inputs, task.specification)
    draw = draw_prior(task.inputs, task.specification, seed=prior_seed, design=design)
    simulated = simulate_state_ratio(
        task.inputs, draw.truth, task.specification, seed=data_seed, design=design
    )
    idata, validation = fit_and_validate(
        simulated,
        task.specification,
        replace(task.run_config, random_seed=sampler_seed),
        sampler=task.sampler,
    )
    ranks = rank_table(
        idata,
        simulated,
        draw,
        task.specification,
        rank_draws=task.rank_draws,
        design=design,
    )
    ranks.insert(0, "simulation", task.simulation)
    cells = simulated.cells
    national = simulated.national
    row = {
        "simulation": task.simulation,
        "prior_seed": prior_seed,
        "data_seed": data_seed,
        "sampler_seed": sampler_seed,
        **validation,
        "certificate_cells_hidden": int(cells["hidden"].sum()),
        "certificate_cells_zero": int((cells["cases"] == 0).sum()),
        "certificate_cases": int(national["ds_cp"].sum())
        if national is not None
        else 0,
        "surveillance_cases": int(simulated.windows["cases"].sum()),
    }
    return row, ranks


def default_bins(simulations: int) -> int:
    """The most bins, up to 20, that expect five simulations in each."""
    return int(max(2, min(20, simulations // 5)))


def rank_bins(rank: Any, rank_draws: int, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """The bin of each rank, and the chance of each bin under even ranks.

    A rank runs from 0 to ``rank_draws``. The bins need not hold the same
    number of ranks, so the chances are counted, not assumed equal.
    """
    if bins < 2 or bins > rank_draws + 1:
        raise ValueError("bins must lie between 2 and the number of possible ranks")
    possible = np.arange(rank_draws + 1) * bins // (rank_draws + 1)
    chance = np.bincount(possible, minlength=bins) / (rank_draws + 1)
    return np.asarray(rank, dtype=int) * bins // (rank_draws + 1), chance


def _rank_draws(ranks: pd.DataFrame) -> int:
    values = ranks["rank_draws"].unique()
    if len(values) != 1:
        raise ValueError("every simulation must keep the same number of draws")
    return int(values[0])


def _fraction(ranks: pd.DataFrame, rank_draws: int) -> pd.Series:
    """Rank as a fraction strictly between 0 and 1."""
    return (ranks["rank"] + 0.5) / (rank_draws + 1)


def _coverage_columns() -> list[str]:
    return [f"covered_{interval_percent(prob)}" for prob in COVERAGE_PROBS]


def _groups(
    frame: pd.DataFrame, keys: list[str]
) -> Iterator[tuple[tuple[Any, ...], pd.DataFrame]]:
    """Groups of ``frame`` in first-seen order, each with its key values."""
    for _, group in frame.groupby(keys, sort=False):
        yield tuple(group[keys].iloc[0]), group


def summarise_quantities(
    ranks: pd.DataFrame, *, bins: int | None = None
) -> pd.DataFrame:
    """Calibration of each quantity over the simulations.

    One quantity has one rank per simulation, and the simulations are
    independent. Each row gives:

    - the share of simulations whose intervals held the true value, with a
      z-score against the stated rate;
    - the mean rank fraction, which is 0.5 for even ranks. A higher value
      means the posterior sat below the true value more often than above;
    - the spread of the rank fraction as a ratio to that of even ranks. A
      value above 1 means too many true values in the tails, so intervals
      that are too narrow;
    - a chi-square test of even ranks over ``bins`` bins. It is left empty
      when a bin would expect fewer than five simulations.
    """
    rank_draws = _rank_draws(ranks)
    rows = []
    for key, frame in _groups(ranks, _KEYS):
        n = len(frame)
        if frame["simulation"].nunique() != n:
            raise ValueError(f"{key}: more than one rank for a simulation")
        fraction = _fraction(frame, rank_draws).to_numpy()
        row: dict[str, Any] = dict(zip(_KEYS, key, strict=True))
        row["simulations"] = n
        for prob in COVERAGE_PROBS:
            name = interval_percent(prob)
            share = float(frame[f"covered_{name}"].mean())
            row[f"coverage_{name}"] = share
            row[f"coverage_{name}_z"] = (share - prob) / np.sqrt(prob * (1 - prob) / n)
        row["mean_rank_fraction"] = float(fraction.mean())
        row["mean_rank_z"] = (fraction.mean() - 0.5) / np.sqrt(_UNIFORM_VARIANCE / n)
        spread = float(np.mean((fraction - 0.5) ** 2) / _UNIFORM_VARIANCE)
        row["rank_spread_ratio"] = spread
        # The squared distance from 0.5 has variance 1/180 under even ranks.
        row["rank_spread_z"] = (spread - 1.0) / np.sqrt(0.8 / n)
        count = bins or default_bins(n)
        row["bins"] = count
        row["chi_square"] = np.nan
        row["p_value"] = np.nan
        if n >= 5 * count:
            binned, chance = rank_bins(frame["rank"], rank_draws, count)
            observed = np.bincount(binned, minlength=count)
            statistic = float(((observed - n * chance) ** 2 / (n * chance)).sum())
            row["chi_square"] = statistic
            row["p_value"] = float(stats.chi2.sf(statistic, count - 1))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_variables(ranks: pd.DataFrame, quantities: pd.DataFrame) -> pd.DataFrame:
    """Calibration of each variable, pooled over its quantities.

    The states of one simulation share a fit, so their ranks are not
    independent. The standard error of a pooled coverage therefore comes from
    the spread between simulations. ``flagged`` counts the quantities whose
    test of even ranks gave a p-value below ``LOW_P_VALUE``. About 1% of
    quantities are flagged when the ranks are even.
    """
    rank_draws = _rank_draws(ranks)
    rows = []
    for (variable, group), frame in _groups(ranks, ["variable", "group"]):
        covered = frame.groupby("simulation")[_coverage_columns()].mean()
        n = len(covered)
        fraction = _fraction(frame, rank_draws).to_numpy()
        own = quantities.loc[
            (quantities["variable"] == variable) & (quantities["group"] == group)
        ]
        tested = own["p_value"].dropna()
        row: dict[str, Any] = {
            "variable": variable,
            "group": group,
            "quantities": int(frame["label"].nunique()),
            "simulations": n,
        }
        for prob in COVERAGE_PROBS:
            name = interval_percent(prob)
            values = covered[f"covered_{name}"].to_numpy(dtype=float)
            row[f"coverage_{name}"] = float(values.mean())
            row[f"coverage_{name}_se"] = (
                float(values.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            )
        row["mean_rank_fraction"] = float(fraction.mean())
        row["rank_spread_ratio"] = float(
            np.mean((fraction - 0.5) ** 2) / _UNIFORM_VARIANCE
        )
        row["tested"] = len(tested)
        row["flagged"] = int((tested < LOW_P_VALUE).sum())
        row["min_p_value"] = float(tested.min()) if len(tested) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def rank_histogram(ranks: pd.DataFrame, *, bins: int | None = None) -> pd.DataFrame:
    """Counts of ranks by bin for each variable, pooled over its quantities."""
    rank_draws = _rank_draws(ranks)
    count = bins or default_bins(ranks["simulation"].nunique())
    frames = []
    for (variable, group), frame in _groups(ranks, ["variable", "group"]):
        binned, chance = rank_bins(frame["rank"], rank_draws, count)
        frames.append(
            pd.DataFrame(
                {
                    "variable": variable,
                    "group": group,
                    "bin": np.arange(count),
                    "count": np.bincount(binned, minlength=count),
                    "expected": len(frame) * chance,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def calibration_summaries(
    ranks: pd.DataFrame, simulations: pd.DataFrame, *, bins: int | None = None
) -> dict[str, pd.DataFrame]:
    """The three summaries, for every fit and for the fits that passed.

    The rows for every fit show what the sampler returns over the whole range
    of the priors. The rows for the fits that passed numerical validation
    show the fits that a report would accept.

    Both sets of ranks should be even if the fits are right. A fit passes or
    fails on the simulated counts and on the sampler's own random numbers.
    Given the counts, neither depends on the true values, so choosing fits
    this way does not by itself make the ranks uneven.
    """
    passed = simulations.loc[simulations["validation"] == "passed", "simulation"]
    subsets = {"all": ranks}
    if 0 < len(passed) < len(simulations):
        subsets["passed validation"] = ranks.loc[ranks["simulation"].isin(passed)]
    tables: dict[str, list[pd.DataFrame]] = {
        "quantities": [],
        "variables": [],
        "rank_histogram": [],
    }
    for name, subset in subsets.items():
        quantities = summarise_quantities(subset, bins=bins)
        for table, frame in (
            ("quantities", quantities),
            ("variables", summarise_variables(subset, quantities)),
            ("rank_histogram", rank_histogram(subset, bins=bins)),
        ):
            frame.insert(0, "fits", name)
            tables[table].append(frame)
    return {
        name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()
    }


__all__ = [
    "COVERAGE_PROBS",
    "DEFAULT_RANK_DRAWS",
    "LOW_P_VALUE",
    "SCALAR_LABEL",
    "CalibrationTask",
    "PriorDraw",
    "calibration_summaries",
    "check_rank_draws",
    "default_bins",
    "draw_prior",
    "rank_bins",
    "rank_histogram",
    "rank_table",
    "reference_certificate_year",
    "run_simulation",
    "simulation_seeds",
    "summarise_quantities",
    "summarise_variables",
    "true_values",
]
