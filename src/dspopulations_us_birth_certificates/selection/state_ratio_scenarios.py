# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scenario refits of the stage 1 state ratio model.

AI-assisted module by Claude Code (Fable 5.2).

Design: check 12 of ``notes/20261217-state-surveillance-model-design.md``.

A scenario changes one rule or one part of the model and refits. The tables
here set the scenarios side by side and compare each with the main fit. They
never pool draws across scenarios. Each comparison uses the summaries of two
separate fits.

The scenarios of the design:

- **Stated outcomes.** Use only windows whose source states the outcomes the
  programme counts. The directory supplies the rest.
- **Without Massachusetts, Florida or Wisconsin.** Leave out one programme at
  a time, and all three together. The state keeps its certificate counts.
- **With California.** Add the programme that covers part of the state.
- **Overlapping windows.** Add the releases whose periods share years with
  the two windows. The surveillance totals then follow a normal distribution
  with a correlation for shared years.

Two more support these:

- **Changed definitions.** Keep the earlier window of programmes whose
  recorded definition changed. The design names this scenario in its rules.
- **Normal approximation.** Fit the main windows with the normal
  distribution. Its distance from the main fit shows the effect of the
  approximation alone, apart from the effect of the added windows.

The design also lists other values of ``f``, the false-positive rate of the
certificate checkbox. Stage 1 has no such term, so that scenario waits for
stage 2.

A scenario shows how far a result depends on a choice. It does not show which
choice is right.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates.intervals import (
    DEFAULT_INTERVAL_PROB,
    interval_percent,
)
from dspopulations_us_birth_certificates.selection.fit_validation import validate_fit
from dspopulations_us_birth_certificates.selection.state_ratio import (
    STATE_RATIO_FOCAL_NAMES,
    StateRatioSpecification,
    build_state_ratio_model,
)
from dspopulations_us_birth_certificates.selection.state_ratio_data import (
    OTHER_RELEASES,
    StateRatioInputs,
    StateRatioRules,
)

MAIN_SCENARIO = "main"
# Programmes the design asks to leave out, one at a time.
LEFT_OUT_PROGRAMMES: tuple[str, ...] = ("MA", "FL", "WI")
# The programme that covers part of its state.
PARTIAL_PROGRAMME = "CA"

# Quantities of ``parameter_table`` that the headline table sets side by side.
HEADLINE_QUANTITIES: tuple[str, ...] = (
    "typical_ratio",
    "national_ratio_annual_change_pct",
    "ratio_annual_change_pct",
    "ratio_state_sd",
    "typical_surveillance_prevalence_per_10000",
    "prevalence_annual_change_pct",
    "surveillance_extra_cv",
    "certificate_extra_cv",
)
# Tables of ``state_ratio_tables`` that are stacked across scenarios.
STACKED_TABLES: tuple[str, ...] = (
    "ratio_by_programme_type",
    "surveillance_fit",
    "fit_checks",
)


@dataclass(frozen=True)
class StateRatioScenario:
    """One refit: its name, what it changes and where the design asks for it."""

    name: str
    change: str
    origin: str
    rules: StateRatioRules
    specification: StateRatioSpecification


def state_ratio_scenarios(
    rules: StateRatioRules | None = None,
    specification: StateRatioSpecification | None = None,
) -> dict[str, StateRatioScenario]:
    """The main fit and its scenarios, keyed by name.

    ``rules`` and ``specification`` are those of the main fit. Each scenario
    changes them in one respect.
    """
    rules = rules or StateRatioRules()
    spec = specification or StateRatioSpecification()
    normal = replace(spec, surveillance_likelihood="normal")
    check = "check 12"
    scenarios = [
        StateRatioScenario(MAIN_SCENARIO, "The main fit.", "main fit", rules, spec),
        StateRatioScenario(
            "stated-outcomes",
            "Uses only windows whose source states the outcomes counted.",
            check,
            replace(rules, stated_outcomes_only=True),
            spec,
        ),
        *(
            StateRatioScenario(
                f"without-{code.lower()}",
                f"Leaves out the surveillance windows of {code}.",
                check,
                replace(rules, exclude=(*rules.exclude, code)),
                spec,
            )
            for code in LEFT_OUT_PROGRAMMES
        ),
        StateRatioScenario(
            "without-" + "-".join(code.lower() for code in LEFT_OUT_PROGRAMMES),
            "Leaves out the surveillance windows of "
            + ", ".join(LEFT_OUT_PROGRAMMES[:-1])
            + f" and {LEFT_OUT_PROGRAMMES[-1]}.",
            check,
            replace(rules, exclude=(*rules.exclude, *LEFT_OUT_PROGRAMMES)),
            spec,
        ),
        StateRatioScenario(
            "with-california",
            f"Adds the programme of {PARTIAL_PROGRAMME}, which covers part of "
            "the state.",
            check,
            replace(rules, include_partial=(*rules.include_partial, PARTIAL_PROGRAMME)),
            spec,
        ),
        StateRatioScenario(
            "keep-changed-definitions",
            "Keeps the earlier window of programmes whose recorded definition changed.",
            "rule on changed definitions",
            replace(rules, keep_changed_definitions=True),
            spec,
        ),
        StateRatioScenario(
            "normal-approximation",
            "Fits the main windows with a normal distribution for the "
            "surveillance totals.",
            "bridge to the overlapping windows",
            rules,
            normal,
        ),
        StateRatioScenario(
            "overlapping-windows",
            "Adds the releases whose periods share years with the two windows, "
            "with a correlation for shared years.",
            check,
            replace(rules, other_releases=(*rules.other_releases, *OTHER_RELEASES)),
            normal,
        ),
    ]
    return {scenario.name: scenario for scenario in scenarios}


def select_scenarios(
    scenarios: Mapping[str, StateRatioScenario], names: Iterable[str]
) -> list[StateRatioScenario]:
    """The named scenarios in registry order, always with the main fit."""
    wanted = set(names)
    if unknown := wanted - set(scenarios):
        raise ValueError(f"unknown scenarios: {sorted(unknown)}")
    return [
        scenario
        for name, scenario in scenarios.items()
        if name == MAIN_SCENARIO or name in wanted
    ]


def changed_settings(
    scenario: StateRatioScenario, main: StateRatioScenario
) -> dict[str, Any]:
    """The rules and model settings in which a scenario differs from the main fit."""
    changed: dict[str, Any] = {}
    for own, base in (
        (scenario.rules.to_dict(), main.rules.to_dict()),
        (scenario.specification.to_dict(), main.specification.to_dict()),
    ):
        changed.update(
            {key: value for key, value in own.items() if value != base.get(key)}
        )
    return changed


def fit_and_validate(
    inputs: StateRatioInputs,
    specification: StateRatioSpecification,
    run_config: Any,
    *,
    sampler: Callable[[Any, Any], Any],
) -> tuple[Any, dict[str, Any]]:
    """Fit one scenario and return its draws with its numerical validation.

    ``sampler`` takes the model and the run configuration and returns the
    draws. A failed validation is returned, not raised, so that every
    scenario runs and the failure stays in the outputs.
    """
    started = time.monotonic()
    model = build_state_ratio_model(inputs, specification)
    idata = sampler(model, run_config)
    row: dict[str, Any] = {}
    try:
        _, validation = validate_fit(idata, model, focal_names=STATE_RATIO_FOCAL_NAMES)
        convergence = validation.get("convergence", {})
        row.update(
            {
                "validation": validation["status"],
                "max_rhat": convergence.get("max_rhat"),
                "min_ess": convergence.get("min_ess"),
                "divergences": validation.get("divergences"),
                "failure": "; ".join(validation.get("failures", [])),
            }
        )
    except (ValueError, TypeError, KeyError) as exc:
        row.update(
            {
                "validation": "failed",
                "max_rhat": None,
                "min_ess": None,
                "divergences": None,
                "failure": f"{type(exc).__name__}: {exc}",
            }
        )
    row["seconds"] = round(time.monotonic() - started, 1)
    return idata, row


def scenario_row(
    scenario: StateRatioScenario,
    main: StateRatioScenario,
    inputs: StateRatioInputs,
    validation: Mapping[str, Any],
) -> dict[str, Any]:
    """One row of the scenario list: the change, the counts and the validation."""
    described = inputs.describe()
    changed = changed_settings(scenario, main)
    return {
        "scenario": scenario.name,
        "origin": scenario.origin,
        "change": scenario.change,
        "changed_settings": "; ".join(
            f"{key}={value}" for key, value in changed.items()
        ),
        "surveillance_likelihood": scenario.specification.surveillance_likelihood,
        **{
            name: described[name]
            for name in (
                "programmes",
                "programmes_with_two_windows",
                "windows",
                "windows_sharing_years",
                "surveillance_cases",
            )
        },
        **validation,
    }


def stack(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack one table per scenario, with the scenario in the first column."""
    if not frames:
        raise ValueError("no scenario to stack")
    return pd.concat(
        [frame.assign(scenario=name) for name, frame in frames.items()],
        ignore_index=True,
    ).pipe(lambda frame: frame[["scenario", *frame.columns.drop("scenario")]])


def _main_rows(
    frame: pd.DataFrame, keys: Sequence[str], columns: Mapping[str, str], main: str
) -> pd.DataFrame:
    """Join the main fit's values to every scenario's rows.

    ``columns`` maps a column of ``frame`` to its name for the main fit.
    """
    if main not in set(frame["scenario"]):
        raise ValueError(f"the comparison needs the {main!r} scenario")
    base = frame.loc[frame["scenario"] == main, [*keys, *columns]].rename(
        columns=dict(columns)
    )
    if base.duplicated(list(keys)).any():
        raise ValueError(f"the {main!r} scenario repeats a row")
    return frame.merge(base, on=list(keys), how="left", validate="many_to_one")


def _inside(value: pd.Series, lower: pd.Series, upper: pd.Series) -> pd.Series:
    """Whether a value lies inside an interval; missing when the interval is."""
    inside = ((value >= lower) & (value <= upper)).astype("boolean")
    return inside.mask(lower.isna() | upper.isna() | value.isna())


def compare_parameters(
    parameters: pd.DataFrame,
    *,
    main: str = MAIN_SCENARIO,
    prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Each scenario's population values beside those of the main fit.

    ``parameters`` stacks ``parameter_table`` over scenarios. The result adds
    the main fit's mean and interval, the difference of the means, and whether
    the scenario's mean lies inside the main fit's interval. A quantity that
    the main fit lacks has no comparison.
    """
    percent = interval_percent(prob)
    lower, upper = f"lower_{percent}", f"upper_{percent}"
    out = _main_rows(
        parameters,
        ["quantity"],
        {"mean": "main_mean", lower: f"main_{lower}", upper: f"main_{upper}"},
        main,
    )
    out["difference"] = out["mean"] - out["main_mean"]
    out["inside_main_interval"] = _inside(
        out["mean"], out[f"main_{lower}"], out[f"main_{upper}"]
    )
    return out


def compare_national_ratio(
    national: pd.DataFrame, *, main: str = MAIN_SCENARIO
) -> pd.DataFrame:
    """Each scenario's national ratio by year beside that of the main fit."""
    out = _main_rows(national, ["year"], {"ratio_mean": "main_ratio_mean"}, main)
    out["ratio_relative_to_main"] = out["ratio_mean"] / out["main_ratio_mean"]
    return out


def compare_state_ratios(
    states: pd.DataFrame,
    *,
    main: str = MAIN_SCENARIO,
    prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """Each scenario's state ratios beside those of the main fit.

    ``states`` stacks the ``state_ratios`` table over scenarios. The result
    adds the main fit's windows, mean and interval, the log of the scenario's
    mean over the main fit's mean, and whether the scenario's mean lies inside
    the main fit's interval. ``windows_changed`` marks a state whose number of
    surveillance windows differs from the main fit's.
    """
    percent = interval_percent(prob)
    lower, upper = f"ratio_lower_{percent}", f"ratio_upper_{percent}"
    out = _main_rows(
        states,
        ["geography_code"],
        {
            "windows": "main_windows",
            "ratio_mean": "main_ratio_mean",
            lower: f"main_{lower}",
            upper: f"main_{upper}",
        },
        main,
    )
    out["windows_changed"] = out["windows"] != out["main_windows"]
    out["ratio_log_change"] = np.log(out["ratio_mean"] / out["main_ratio_mean"])
    out["inside_main_interval"] = _inside(
        out["ratio_mean"], out[f"main_{lower}"], out[f"main_{upper}"]
    )
    return out


def summarise_state_shifts(
    compared: pd.DataFrame, *, main: str = MAIN_SCENARIO
) -> pd.DataFrame:
    """How far each scenario moves the state ratios from the main fit.

    One row per scenario and group of states: every state, the states with
    the same number of windows as in the main fit, and the states whose
    windows changed. ``compared`` is the result of ``compare_state_ratios``.
    The main fit has no row.
    """
    rows: list[dict[str, Any]] = []
    for scenario, frame in compared.groupby("scenario", sort=False):
        if scenario == main:
            continue
        groups = (
            ("all", frame),
            ("same windows as main", frame.loc[~frame["windows_changed"]]),
            ("windows changed", frame.loc[frame["windows_changed"]]),
        )
        for label, group in groups:
            if group.empty:
                continue
            change = group["ratio_log_change"].abs()
            largest = group.loc[change.idxmax()]
            rows.append(
                {
                    "scenario": scenario,
                    "states": label,
                    "count": len(group),
                    "outside_main_interval": int(
                        (~group["inside_main_interval"].astype(bool)).sum()
                    ),
                    "median_abs_log_change": float(change.median()),
                    "max_abs_log_change": float(change.max()),
                    "state_of_max": str(largest["geography_code"]),
                    "log_change_of_max": float(largest["ratio_log_change"]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "states",
            "count",
            "outside_main_interval",
            "median_abs_log_change",
            "max_abs_log_change",
            "state_of_max",
            "log_change_of_max",
        ],
    )


def headline_table(
    scenarios: pd.DataFrame,
    parameters: pd.DataFrame,
    national: pd.DataFrame,
    *,
    quantities: Sequence[str] = HEADLINE_QUANTITIES,
    prob: float = DEFAULT_INTERVAL_PROB,
) -> pd.DataFrame:
    """One row per scenario with its main results, for a side-by-side reading.

    The columns hold the mean and interval of each quantity in ``quantities``
    and of the national ratio in the first and last certificate years. A
    quantity that a scenario's model lacks is missing in its row.
    """
    percent = interval_percent(prob)
    summary = ("mean", f"lower_{percent}", f"upper_{percent}")
    years = (int(national["year"].min()), int(national["year"].max()))
    rows = []
    for row in scenarios.to_dict("records"):
        name = row["scenario"]
        out: dict[str, Any] = {
            key: row[key] for key in ("scenario", "programmes", "windows", "validation")
        }
        own = parameters.loc[parameters["scenario"] == name].set_index("quantity")
        for year in years:
            match = national.loc[
                (national["scenario"] == name) & (national["year"] == year)
            ]
            for column in summary:
                out[f"national_ratio_{year}_{column}"] = (
                    float(match[f"ratio_{column}"].iloc[0]) if len(match) else np.nan
                )
        for quantity in quantities:
            for column in summary:
                out[f"{quantity}_{column}"] = (
                    float(own.at[quantity, column]) if quantity in own.index else np.nan
                )
        rows.append(out)
    return pd.DataFrame(rows)


__all__ = [
    "HEADLINE_QUANTITIES",
    "LEFT_OUT_PROGRAMMES",
    "MAIN_SCENARIO",
    "PARTIAL_PROGRAMME",
    "STACKED_TABLES",
    "StateRatioScenario",
    "changed_settings",
    "compare_national_ratio",
    "compare_parameters",
    "compare_state_ratios",
    "fit_and_validate",
    "headline_table",
    "scenario_row",
    "select_scenarios",
    "stack",
    "state_ratio_scenarios",
    "summarise_state_shifts",
]
