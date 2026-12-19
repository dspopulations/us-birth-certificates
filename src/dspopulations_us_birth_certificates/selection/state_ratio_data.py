# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Inputs for the state-level model of certificate and surveillance counts.

AI-assisted module by Claude Code (Fable 5.2), revised with Claude Code
(Opus 5.5).

The model reads tracked aggregate files only:

- certificate births and Down syndrome counts by state and year, from the CDC
  WONDER extract (confirmed or pending checkbox among live births by state of
  residence; counts from 1 to 9 are hidden);
- surveillance cases and live births by programme and period, from the
  certificate comparison file that ``build_surveillance_database.py`` writes;
- programme methods, from the programme profiles.

The rules follow ``notes/20261217-state-surveillance-model-design.md``:

- **Windows.** Each programme contributes its total in two NBDPN releases
  whose periods share no years, so the two counts are independent.
- **Programmes.** A programme enters when the later release marks it
  statewide: its surveillance live births are within 5% of certificate births.
- **Coverage of other totals.** An earlier or other total of such a programme
  must cover the state too. This rule is not in the design note. When the
  total's release gives a statewide status, that status decides. Otherwise
  the repository holds no certificate births for its years, and the total
  enters only when its live births per year lie within ``OTHER_TOTAL_BIRTHS_BAND``
  of the later window's.
- **Changed definitions.** If the profiles record different outcomes or case
  finding in the two releases, the earlier window is dropped. A scenario keeps
  it.
- **Window weights.** A window mean weights each year by the state's
  certificate births when the extract holds every year of the window, and
  weights years equally otherwise.
- **Other releases.** A scenario adds the totals of releases whose periods
  share years with the two windows. Those totals count some of the same
  cases, so a fit needs the correlation that ``window_correlation`` gives.

Every total that is not used is listed with its reason in ``excluded``.

Two sets of counts stay out of the fit and serve as checks. Both come from
programmes whose totals are in the fit, so neither is independent of it.

- **Annual registries.** Texas, New York and Michigan publish a count for each
  year. ``registry_years`` reads the years that have a certificate count.
- **Other releases.** ``release_windows`` reads the totals of releases whose
  periods share years with the fitted windows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from dspopulations_us_birth_certificates.data_utils import iter_rows
from dspopulations_us_birth_certificates.surveillance.compare import (
    DEFAULT_WONDER_STATE_YEAR,
    STATEWIDE_COVERAGE_BAND,
    WONDER_SUPPRESSED_RANGE,
    load_wonder_state_year,
)

DEFAULT_COMPARISON = Path("data/surveillance/state-certificate-comparison.csv")
DEFAULT_PROFILES = Path("data/surveillance/programme-profiles.csv")
DEFAULT_WONDER_NATIONAL = Path("data/us-births-wonder-national-year-2016-2024.csv")

EARLIER_RELEASE = "nbdpn_2019_supplement_pdf"
LATER_RELEASE = "nbdpn_2026_all_states_pdf"
# The comparison file takes each programme's total from this table.
TOTALS_TABLE = "race_ethnicity"
# Releases whose totals share years with the windows of the main fit.
OTHER_RELEASES: tuple[str, ...] = (
    "nbdpn_2022_state_data_pdf",
    "nbdpn_2024_data_directory_pdf",
)
# Annual series from state registries, by state. They come from the same
# programmes as the release totals, so they stay out of the fit.
REGISTRY_SOURCES: dict[str, str] = {
    "TX": "tx_tbdr_table_2a_1999_2023",
    "NY": "ny_bdr_prevalence_trisomy21",
    "MI": "mi_mbdr_counts_by_year",
}
ANNUAL_TABLE = "annual"

OUTCOME_GROUPS: tuple[str, ...] = ("live_births", "fetal_deaths", "terminations")
CASE_FINDING: tuple[str, ...] = (
    "active",
    "mixed",
    "passive_with_confirmation",
    "passive_without_confirmation",
)
DEFINITION_FIELDS: tuple[str, ...] = (
    "includes_fetal_deaths",
    "includes_terminations",
    "ascertainment",
)
LATENT_YEARS = (2012, 2024)
# Band for the live births per year of an earlier or other total, as a share
# of the later window's. It applies when the total's release gives no
# statewide status. The band is wider than the 5% band for certificate births
# and reaches further above 1, because births fell in most states over these
# years. On the tracked files of 19 December 2026 the totals that pass run
# from 0.98 to 1.17. Those that fail are Minnesota's, at 0.37 and 0.39, and
# Louisiana's, at 0.84 and 0.89.
OTHER_TOTAL_BIRTHS_BAND: tuple[float, float] = (0.9, 1.25)
REFERENCE_YEAR = 2020

WindowWeighting = Literal["births", "equal"]

_EXCLUDED_COLUMNS = [
    "geography_code",
    "source_id",
    "period_start",
    "period_end",
    "reason",
]


@dataclass(frozen=True)
class StateRatioRules:
    """Which surveillance totals enter a fit, and how windows are weighted."""

    earlier_release: str | None = EARLIER_RELEASE
    later_release: str = LATER_RELEASE
    # Releases whose totals are added and may share years with other windows.
    other_releases: tuple[str, ...] = ()
    keep_changed_definitions: bool = False
    stated_outcomes_only: bool = False
    exclude: tuple[str, ...] = ()
    include_partial: tuple[str, ...] = ()
    window_weighting: WindowWeighting = "births"
    latent_years: tuple[int, int] = LATENT_YEARS
    reference_year: int = REFERENCE_YEAR

    def __post_init__(self) -> None:
        first, last = self.latent_years
        if first > last:
            raise ValueError("latent_years must be (first, last) with first <= last")
        if not first <= self.reference_year <= last:
            raise ValueError("reference_year must lie within latent_years")
        if self.window_weighting not in ("births", "equal"):
            raise ValueError("window_weighting must be 'births' or 'equal'")
        if self.earlier_release == self.later_release:
            raise ValueError("earlier_release and later_release must differ")
        if len(set(self.other_releases)) != len(self.other_releases):
            raise ValueError("other_releases names a release twice")
        if set(self.other_releases) & {self.earlier_release, self.later_release}:
            raise ValueError(
                "other_releases must not name the earlier or the later release"
            )
        if both := set(self.exclude) & set(self.include_partial):
            raise ValueError(f"programmes both excluded and included: {sorted(both)}")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key in ("other_releases", "exclude", "include_partial", "latent_years"):
            out[key] = list(out[key])
        return out


@dataclass(frozen=True)
class StateRatioInputs:
    """Certificate cells and surveillance windows on one state and year axis.

    ``cells`` has one row per state and certificate year: ``geography_code``,
    ``year``, ``state_idx``, ``year_idx``, ``births``, ``cases`` and ``hidden``.
    ``cases`` is missing when the source hides the count.

    ``windows`` has one row per surveillance total in the fit:
    ``geography_code``, ``state_idx``, ``source_id``, ``period_start``,
    ``period_end``, ``cases``, ``live_births``, ``outcome_group``,
    ``case_finding``, ``outcomes_basis`` and ``weighting``.

    ``window_weights`` has one row per window and one column per latent year.
    Each row sums to one over the window's years.

    ``window_correlation`` is the correlation between window totals that
    share years. It is the identity matrix under the main rules.
    """

    cells: pd.DataFrame
    windows: pd.DataFrame
    window_weights: np.ndarray
    excluded: pd.DataFrame
    states: tuple[str, ...]
    years: tuple[int, ...]
    rules: StateRatioRules = field(default_factory=StateRatioRules)
    national: pd.DataFrame | None = None

    @property
    def certificate_years(self) -> tuple[int, ...]:
        return tuple(sorted(int(year) for year in self.cells["year"].unique()))

    @property
    def births_by_state_year(self) -> np.ndarray:
        """Certificate births with one row per state and one column per year."""
        table = self.cells.pivot(
            index="state_idx", columns="year", values="births"
        ).reindex(index=range(len(self.states)), columns=self.certificate_years)
        return table.to_numpy(dtype=float)

    @property
    def window_correlation(self) -> np.ndarray:
        """Correlation between the totals of windows that share years."""
        return window_correlation(self.windows)

    def describe(self) -> dict[str, Any]:
        """Counts for the run log and the manifest."""
        windows = self.windows
        per_state = windows.groupby("geography_code").size()
        return {
            "states": len(self.states),
            "latent_years": [self.years[0], self.years[-1]],
            "certificate_years": [
                self.certificate_years[0],
                self.certificate_years[-1],
            ],
            "certificate_cells": len(self.cells),
            "certificate_cells_hidden": int(self.cells["hidden"].sum()),
            "certificate_cases_visible": int(
                self.cells.loc[~self.cells["hidden"], "cases"].sum()
            ),
            "programmes": int(per_state.size),
            "programmes_with_two_windows": int(np.sum(per_state.to_numpy() >= 2)),
            "windows": len(windows),
            "windows_weighted_by_births": int((windows["weighting"] == "births").sum()),
            "windows_sharing_years": int(
                (off_diagonal(self.window_correlation) > 0).any(axis=1).sum()
            ),
            "surveillance_cases": int(windows["cases"].sum()),
            "outcome_groups": windows["outcome_group"].value_counts().to_dict(),
            "case_finding": windows["case_finding"].value_counts().to_dict(),
            "excluded_totals": self.excluded["reason"].value_counts().to_dict(),
        }


def outcome_group(includes_fetal_deaths: object, includes_terminations: object) -> str:
    """Name the widest pregnancy outcome a programme counts."""
    if _flag(includes_terminations):
        return "terminations"
    if _flag(includes_fetal_deaths):
        return "fetal_deaths"
    return "live_births"


def _flag(value: object) -> bool:
    """Read a true or false cell; a missing cell is an error."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"expected a true or false flag, got {value!r}")


def _is_true(value: object) -> bool:
    """Read a true or false cell; a missing cell counts as false."""
    try:
        return _flag(value)
    except ValueError:
        return False


def _certificate_cells(
    wonder: pd.DataFrame, rules: StateRatioRules
) -> tuple[pd.DataFrame, tuple[str, ...], tuple[int, ...]]:
    required = {"geography_code", "year", "births", "ds_cp", "ds_cp_status"}
    if missing := required - set(wonder.columns):
        raise ValueError(f"certificate counts missing columns: {sorted(missing)}")
    if wonder.empty:
        raise ValueError("certificate counts are empty")
    first, last = rules.latent_years
    years = tuple(range(first, last + 1))
    certificate_years = sorted(int(year) for year in wonder["year"].unique())
    if certificate_years[0] < first or certificate_years[-1] > last:
        raise ValueError("latent_years must cover every certificate year")
    if certificate_years != list(
        range(certificate_years[0], certificate_years[-1] + 1)
    ):
        raise ValueError("certificate years must be consecutive")
    states = tuple(sorted(str(code) for code in wonder["geography_code"].unique()))
    if wonder.duplicated(["geography_code", "year"]).any():
        raise ValueError("certificate counts repeat a state and year")
    if len(wonder) != len(states) * len(certificate_years):
        raise ValueError("certificate counts must hold every state in every year")
    if (wonder["births"] <= 0).any():
        raise ValueError("certificate births must be positive")
    hidden = wonder["ds_cp_status"].eq("suppressed")
    if wonder.loc[~hidden, "ds_cp"].isna().any():
        raise ValueError("a visible certificate count is missing")
    if (wonder.loc[~hidden, "ds_cp"] < 0).any():
        raise ValueError("certificate counts must not be negative")
    cells = pd.DataFrame(
        {
            "geography_code": wonder["geography_code"].astype(str),
            "year": wonder["year"].astype(int),
            "births": wonder["births"].astype(int),
            "cases": wonder["ds_cp"].where(~hidden).astype("Int64"),
            "hidden": hidden.astype(bool),
        }
    )
    cells["state_idx"] = cells["geography_code"].map(
        {code: index for index, code in enumerate(states)}
    )
    cells["year_idx"] = cells["year"] - first
    cells = cells.sort_values(["state_idx", "year"]).reset_index(drop=True)
    columns = [
        "geography_code",
        "year",
        "state_idx",
        "year_idx",
        "births",
        "cases",
        "hidden",
    ]
    return cells[columns], states, years


def _release_totals(comparison: pd.DataFrame, source_id: str) -> pd.DataFrame:
    rows = comparison.loc[
        (comparison["source_id"] == source_id)
        & (comparison["table_id"] == TOTALS_TABLE)
    ]
    if rows.empty:
        raise ValueError(f"no {TOTALS_TABLE} totals for release {source_id}")
    if rows["geography_code"].duplicated().any():
        raise ValueError(f"{source_id}: more than one total per programme")
    return rows


def _profile_lookup(profiles: pd.DataFrame) -> dict[tuple[str, str], Any]:
    required = {"source_id", "geography_code", "outcomes_basis", *DEFINITION_FIELDS}
    if missing := required - set(profiles.columns):
        raise ValueError(f"programme profiles missing columns: {sorted(missing)}")
    if profiles.duplicated(["source_id", "geography_code"]).any():
        raise ValueError("programme profiles repeat a release and programme")
    return {
        (str(row.source_id), str(row.geography_code)): row
        for row in iter_rows(profiles, index=False)
    }


def _programme_type(profile: Any, label: str) -> dict[str, str]:
    """The outcomes a programme counts and how it finds cases."""
    if profile is None:
        raise ValueError(f"{label}: no programme profile")
    method = profile.ascertainment
    if pd.isna(method) or str(method) not in CASE_FINDING:
        raise ValueError(f"{label}: unknown case finding {method!r}")
    try:
        outcomes = outcome_group(
            profile.includes_fetal_deaths, profile.includes_terminations
        )
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return {
        "outcome_group": outcomes,
        "case_finding": str(method),
        "outcomes_basis": str(profile.outcomes_basis),
    }


def _window_row(total: Any, profile: Any, source_id: str) -> dict[str, Any]:
    code = str(total.geography_code)
    label = f"{source_id} {code}"
    if _is_true(total.surveillance_cases_suppressed):
        raise ValueError(f"{label}: the surveillance count is hidden")
    cases, births = total.surveillance_cases, total.surveillance_live_births
    if pd.isna(cases) or pd.isna(births) or cases < 0 or births <= 0:
        raise ValueError(f"{label}: cases and live births must be present")
    if float(cases) != int(cases) or float(births) != int(births):
        raise ValueError(f"{label}: cases and live births must be whole numbers")
    # Rules that compare births per year divide by the period's length, so
    # the order is checked here, before any rule reads the period.
    if int(total.period_end) < int(total.period_start):
        raise ValueError(f"{label}: the window ends before it starts")
    return {
        "geography_code": code,
        "source_id": source_id,
        "period_start": int(total.period_start),
        "period_end": int(total.period_end),
        "cases": int(cases),
        "live_births": int(births),
        **_programme_type(profile, label),
    }


def _excluded_row(total: Any, source_id: str, reason: str) -> dict[str, Any]:
    return {
        "geography_code": str(total.geography_code),
        "source_id": source_id,
        "period_start": int(total.period_start),
        "period_end": int(total.period_end),
        "reason": reason,
    }


def _births_per_year(window: Any) -> float:
    years = int(window["period_end"]) - int(window["period_start"]) + 1
    return float(window["live_births"]) / years


def _coverage_reason(total: Any, window: Any, reference: Any) -> str | None:
    """Why a total does not cover the state, or nothing when it does.

    ``window`` is the total as a window. ``reference`` is a window of the
    same programme that is known to cover the state. The total's own
    statewide status decides when its release gives one. Otherwise its live
    births per year are compared with those of ``reference``.
    """
    if not pd.isna(total.statewide):
        return None if _is_true(total.statewide) else "not statewide"
    low, high = OTHER_TOTAL_BIRTHS_BAND
    share = _births_per_year(window) / _births_per_year(reference)
    if not low <= share <= high:
        return "live births per year differ from the later release"
    return None


def _surveillance_windows(
    comparison: pd.DataFrame,
    profiles: pd.DataFrame,
    rules: StateRatioRules,
    states: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "source_id",
        "table_id",
        "geography_code",
        "period_start",
        "period_end",
        "surveillance_cases",
        "surveillance_cases_suppressed",
        "surveillance_live_births",
        "statewide",
    }
    if missing := required - set(comparison.columns):
        raise ValueError(f"comparison file missing columns: {sorted(missing)}")
    lookup = _profile_lookup(profiles)
    later = _release_totals(comparison, rules.later_release)
    known = set(later["geography_code"]) & set(states)
    for name, codes in (
        ("exclude", rules.exclude),
        ("include_partial", rules.include_partial),
    ):
        if unknown := set(codes) - known:
            raise ValueError(
                f"{name} names programmes with no state total in "
                f"{rules.later_release}: {sorted(unknown)}"
            )

    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    # Why a programme's later total is left out. The same reason then applies
    # to its earlier total.
    left_out: dict[str, str] = {}
    for total in iter_rows(later, index=False):
        code = str(total.geography_code)
        source = rules.later_release
        if code not in states:
            left_out[code] = "not a state"
        elif code in rules.exclude:
            left_out[code] = "excluded by rule"
        elif not _is_true(total.statewide) and code not in rules.include_partial:
            left_out[code] = "not statewide"
        if code in left_out:
            excluded.append(_excluded_row(total, source, left_out[code]))
            continue
        kept.append(_window_row(total, lookup.get((source, code)), source))

    later_rows = {row["geography_code"]: row for row in kept}

    def add_release(source: str, *, may_share_years: bool) -> None:
        """Add a release's totals for the programmes of the later release."""
        for total in iter_rows(_release_totals(comparison, source), index=False):
            code = str(total.geography_code)
            if code not in later_rows:
                reason = left_out.get(code) or (
                    "programme not in the later release"
                    if code in states
                    else "not a state"
                )
                excluded.append(_excluded_row(total, source, reason))
                continue
            row = _window_row(total, lookup.get((source, code)), source)
            profile = lookup[(source, code)]
            later_profile = lookup[(rules.later_release, code)]
            changed = any(
                str(getattr(profile, name)) != str(getattr(later_profile, name))
                for name in DEFINITION_FIELDS
            )
            if changed and not rules.keep_changed_definitions:
                excluded.append(
                    _excluded_row(total, source, "definition changed between releases")
                )
                continue
            # A programme named in include_partial is accepted as it is.
            partial = code in rules.include_partial
            if not partial and (
                reason := _coverage_reason(total, row, later_rows[code])
            ):
                excluded.append(_excluded_row(total, source, reason))
                continue
            if (
                not may_share_years
                and row["period_end"] >= later_rows[code]["period_start"]
            ):
                raise ValueError(
                    f"{code}: the two windows share years; "
                    "name the release in other_releases to allow that"
                )
            kept.append(row)

    if rules.earlier_release is not None:
        add_release(rules.earlier_release, may_share_years=False)
    for source in rules.other_releases:
        add_release(source, may_share_years=True)

    if rules.stated_outcomes_only:
        stated = [row for row in kept if row["outcomes_basis"] == "report"]
        excluded.extend(
            {
                **{name: row[name] for name in _EXCLUDED_COLUMNS[:-1]},
                "reason": "outcomes taken from the directory",
            }
            for row in kept
            if row["outcomes_basis"] != "report"
        )
        kept = stated
    if not kept:
        raise ValueError("no surveillance window is left after applying the rules")

    windows = pd.DataFrame(kept)
    first, last = rules.latent_years
    outside = windows.loc[(windows.period_start < first) | (windows.period_end > last)]
    if not outside.empty:
        raise ValueError(
            "latent_years must cover every window; outside: "
            + ", ".join(sorted(set(outside["geography_code"])))
        )
    if (windows.period_end < windows.period_start).any():
        raise ValueError("a window ends before it starts")
    if windows.duplicated(["geography_code", "period_start", "period_end"]).any():
        raise ValueError("two totals of one programme cover the same period")
    windows["state_idx"] = windows["geography_code"].map(
        {code: index for index, code in enumerate(states)}
    )
    windows = windows.sort_values(["state_idx", "period_start"]).reset_index(drop=True)
    excluded_frame = pd.DataFrame(excluded, columns=_EXCLUDED_COLUMNS).sort_values(
        ["source_id", "geography_code"], ignore_index=True
    )
    return windows, excluded_frame


def window_weights(
    windows: pd.DataFrame,
    cells: pd.DataFrame,
    years: tuple[int, ...],
    weighting: WindowWeighting,
) -> tuple[np.ndarray, list[str]]:
    """Weights that turn annual prevalence into each window's mean.

    A window uses the state's certificate births as weights when ``weighting``
    is ``"births"`` and ``cells`` holds births for every year of the window.
    Otherwise each year of the window has the same weight.
    """
    births = {
        (str(row.geography_code), int(row.year)): float(row.births)
        for row in iter_rows(cells, index=False)
    }
    weights = np.zeros((len(windows), len(years)))
    used: list[str] = []
    for index, row in enumerate(iter_rows(windows, index=False)):
        span = range(int(row.period_start), int(row.period_end) + 1)
        columns = [year - years[0] for year in span]
        known = [births.get((str(row.geography_code), year)) for year in span]
        if weighting == "births" and all(value is not None for value in known):
            values = np.array(known, dtype=float)
            used.append("births")
        else:
            values = np.ones(len(columns))
            used.append("equal")
        weights[index, columns] = values / values.sum()
    return weights, used


def off_diagonal(matrix: np.ndarray) -> np.ndarray:
    """A copy of a square matrix with zeros on its diagonal."""
    out = np.array(matrix, dtype=float)
    np.fill_diagonal(out, 0.0)
    return out


def window_correlation(windows: pd.DataFrame) -> np.ndarray:
    """Correlation between window totals that share years.

    Two totals of one programme count the same cases in the years they share.
    If every year adds the same variance to a total, the correlation of two
    totals is the number of years they share, divided by the geometric mean
    of their lengths. Totals of different programmes are uncorrelated.

    This ignores revised counts. A release that revises a shared year's count
    makes the totals less alike than the correlation implies.
    """
    start = windows["period_start"].to_numpy(dtype=int)
    end = windows["period_end"].to_numpy(dtype=int)
    code = windows["geography_code"].to_numpy(dtype=str)
    length = end - start + 1
    shared = (
        np.minimum(end[:, None], end[None, :])
        - np.maximum(start[:, None], start[None, :])
        + 1
    )
    shared = np.where(code[:, None] == code[None, :], np.clip(shared, 0, None), 0)
    return shared / np.sqrt(length[:, None] * length[None, :])


def build_state_ratio_inputs(
    wonder: pd.DataFrame,
    comparison: pd.DataFrame,
    profiles: pd.DataFrame,
    rules: StateRatioRules | None = None,
    *,
    national: pd.DataFrame | None = None,
) -> StateRatioInputs:
    """Apply the fit rules to loaded frames.

    ``wonder`` is the frame ``load_wonder_state_year`` returns. ``national``
    is optional and holds ``year`` and ``ds_cp``, the national certificate
    count. It is used only to check the model's total for hidden cells.
    """
    rules = rules or StateRatioRules()
    cells, states, years = _certificate_cells(wonder, rules)
    windows, excluded = _surveillance_windows(comparison, profiles, rules, states)
    weights, used = window_weights(windows, cells, years, rules.window_weighting)
    windows = windows.assign(weighting=used)
    columns = [
        "geography_code",
        "state_idx",
        "source_id",
        "period_start",
        "period_end",
        "cases",
        "live_births",
        "outcome_group",
        "case_finding",
        "outcomes_basis",
        "weighting",
    ]
    if national is not None:
        if missing := {"year", "ds_cp"} - set(national.columns):
            raise ValueError(f"national counts missing columns: {sorted(missing)}")
        national = national[["year", "ds_cp"]].astype(int).reset_index(drop=True)
    return StateRatioInputs(
        cells=cells,
        windows=windows[columns],
        window_weights=weights,
        excluded=excluded,
        states=states,
        years=years,
        rules=rules,
        national=national,
    )


def input_paths(data_dir: Path | str = ".") -> dict[str, Path]:
    """Tracked files the model reads, under ``data_dir``."""
    root = Path(data_dir)
    return {
        "certificate_state_year": root / DEFAULT_WONDER_STATE_YEAR,
        "certificate_national_year": root / DEFAULT_WONDER_NATIONAL,
        "comparison": root / DEFAULT_COMPARISON,
        "profiles": root / DEFAULT_PROFILES,
    }


def load_surveillance_frames(
    data_dir: Path | str = ".",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the comparison file and the programme profiles under ``data_dir``."""
    paths = input_paths(data_dir)
    comparison = pd.read_csv(paths["comparison"], low_memory=False)
    comparison["statewide"] = comparison["statewide"].astype("boolean")
    return comparison, pd.read_csv(paths["profiles"], low_memory=False)


def load_state_ratio_inputs(
    rules: StateRatioRules | None = None, *, data_dir: Path | str = "."
) -> StateRatioInputs:
    """Read the tracked files under ``data_dir`` and apply the fit rules."""
    paths = input_paths(data_dir)
    comparison, profiles = load_surveillance_frames(data_dir)
    return build_state_ratio_inputs(
        load_wonder_state_year(paths["certificate_state_year"]),
        comparison,
        profiles,
        rules,
        national=pd.read_csv(paths["certificate_national_year"]),
    )


# --------------------------------------------------------------------------- #
# Counts that stay out of the fit and serve as checks
# --------------------------------------------------------------------------- #


def _fitted_years(inputs: StateRatioInputs) -> dict[str, set[int]]:
    """The years each state's fitted windows cover."""
    covered: dict[str, set[int]] = {}
    for row in iter_rows(inputs.windows, index=False):
        covered.setdefault(str(row.geography_code), set()).update(
            range(int(row.period_start), int(row.period_end) + 1)
        )
    return covered


def release_windows(
    inputs: StateRatioInputs,
    comparison: pd.DataFrame,
    profiles: pd.DataFrame,
    source_ids: Sequence[str] = OTHER_RELEASES,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Totals of other releases, as windows on the state and year axes of a fit.

    Returns the windows, their year weights and the totals left out with a
    reason. A window has the columns of ``inputs.windows`` and five more:

    - ``in_fit`` and ``fitted_windows``: whether the programme has a window in
      the fit, and how many. With one window, the fit has no surveillance
      trend of the programme's own;
    - ``period_years`` and ``shared_years``: the years in the period, and how
      many of them a fitted window of the same state covers;
    - ``definition_differs``: the profile for this release records other
      outcomes or case finding than the profile for the programme's latest
      fitted window. It is missing when the programme is not in the fit.

    A total of a programme in the fit must cover the state, by the rule for
    other totals of the fit: its own statewide status when the release gives
    one, and otherwise its live births per year beside those of the
    programme's latest fitted window. Any other programme enters only when
    this release marks it statewide.
    """
    if not source_ids:
        raise ValueError("name at least one release")
    if used := set(source_ids) & set(inputs.windows["source_id"]):
        raise ValueError(f"releases already in the fit: {sorted(used)}")
    lookup = _profile_lookup(profiles)
    fitted = _fitted_years(inputs)
    fitted_windows = inputs.windows.groupby("geography_code").size().to_dict()
    latest_windows = (
        inputs.windows.sort_values("period_end")
        .groupby("geography_code")
        .tail(1)
        .set_index("geography_code")
    )
    latest = latest_windows["source_id"].to_dict()
    first, last = inputs.years[0], inputs.years[-1]
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for source in source_ids:
        for total in iter_rows(_release_totals(comparison, source), index=False):
            code = str(total.geography_code)
            in_fit = code in fitted
            reason = None
            if code not in inputs.states:
                reason = "not a state"
            elif int(total.period_start) < first or int(total.period_end) > last:
                reason = "outside the modelled years"
            elif not in_fit and pd.isna(total.statewide):
                reason = "statewide status unknown"
            elif not in_fit and not _is_true(total.statewide):
                reason = "not statewide"
            if reason is not None:
                excluded.append(_excluded_row(total, source, reason))
                continue
            row = _window_row(total, lookup.get((source, code)), source)
            if in_fit and code not in inputs.rules.include_partial:
                reason = _coverage_reason(total, row, latest_windows.loc[code])
                if reason is not None:
                    excluded.append(_excluded_row(total, source, reason))
                    continue
            span = set(range(row["period_start"], row["period_end"] + 1))
            differs: bool | None = None
            if in_fit:
                profile, fitted_profile = (
                    lookup[(source, code)],
                    lookup[(latest[code], code)],
                )
                differs = any(
                    str(getattr(profile, name)) != str(getattr(fitted_profile, name))
                    for name in DEFINITION_FIELDS
                )
            kept.append(
                {
                    **row,
                    "in_fit": in_fit,
                    "fitted_windows": int(fitted_windows.get(code, 0)),
                    "period_years": len(span),
                    "shared_years": len(span & fitted.get(code, set())),
                    "definition_differs": differs,
                }
            )
    if not kept:
        raise ValueError("no total of the named releases can be predicted")
    windows = pd.DataFrame(kept)
    windows["definition_differs"] = windows["definition_differs"].astype("boolean")
    windows["state_idx"] = windows["geography_code"].map(
        {code: index for index, code in enumerate(inputs.states)}
    )
    windows = windows.sort_values(
        ["source_id", "state_idx"], ignore_index=True, kind="stable"
    )
    weights, used_weighting = window_weights(
        windows, inputs.cells, inputs.years, inputs.rules.window_weighting
    )
    windows["weighting"] = used_weighting
    columns = [
        "geography_code",
        "state_idx",
        "source_id",
        "period_start",
        "period_end",
        "cases",
        "live_births",
        "outcome_group",
        "case_finding",
        "outcomes_basis",
        "weighting",
        "in_fit",
        "fitted_windows",
        "period_years",
        "shared_years",
        "definition_differs",
    ]
    excluded_frame = pd.DataFrame(excluded, columns=_EXCLUDED_COLUMNS).sort_values(
        ["source_id", "geography_code"], ignore_index=True
    )
    return windows[columns], weights, excluded_frame


def _registry_rows(comparison: pd.DataFrame, code: str, source: str) -> pd.DataFrame:
    """One registry's annual rows, checked and sorted by year."""
    rows = comparison.loc[
        (comparison["source_id"] == source)
        & (comparison["table_id"] == ANNUAL_TABLE)
        & (comparison["geography_code"] == code)
    ]
    if rows.empty:
        raise ValueError(f"{source} {code}: no annual series")
    if not (rows["period_start"] == rows["period_end"]).all():
        raise ValueError(f"{source} {code}: an annual row spans more than one year")
    if rows["period_start"].duplicated().any():
        raise ValueError(f"{source} {code}: a year appears more than once")
    return rows.sort_values("period_start")


def registry_years(
    inputs: StateRatioInputs,
    comparison: pd.DataFrame,
    profiles: pd.DataFrame,
    sources: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Annual registry counts for the years that have a certificate count.

    One row per registry and year. ``cases`` is the registry count and
    ``live_births`` is its denominator. A registry that prints no live births
    takes the state's certificate births, and ``births_basis`` says so. The
    programme type comes from the registry's own profile, which can differ
    from the profile of the release totals. ``in_fitted_window`` marks a year
    that a fitted window of the same state covers.
    """
    sources = REGISTRY_SOURCES if sources is None else sources
    if not sources:
        raise ValueError("name at least one registry")
    lookup = _profile_lookup(profiles)
    fitted = _fitted_years(inputs)
    cells = inputs.cells.set_index(["geography_code", "year"])
    certificate_years = set(inputs.certificate_years)
    rows: list[dict[str, Any]] = []
    for code, source in sources.items():
        if code not in inputs.states:
            raise ValueError(f"{source} {code}: not a state in the fit")
        label = f"{source} {code}"
        series = _registry_rows(comparison, code, source)
        programme = _programme_type(lookup.get((source, code)), label)
        series = series.loc[series["period_start"].isin(certificate_years)]
        if series.empty:
            raise ValueError(f"{label}: no year with a certificate count")
        for row in iter_rows(series, index=False):
            year = int(row.period_start)
            cell = cells.loc[(code, year)]
            cases = row.surveillance_cases
            if _is_true(row.surveillance_cases_suppressed) or pd.isna(cases):
                raise ValueError(f"{label} {year}: the registry count is missing")
            if cases < 0 or float(cases) != int(cases):
                raise ValueError(f"{label} {year}: the count must be a whole number")
            births, basis = row.surveillance_live_births, "registry"
            low, high = STATEWIDE_COVERAGE_BAND
            if pd.isna(births):
                births, basis = cell["births"], "certificate"
            elif not low <= births / cell["births"] <= high:
                raise ValueError(
                    f"{label} {year}: registry live births are outside the "
                    "statewide band around certificate births"
                )
            rows.append(
                {
                    "geography_code": code,
                    "state_idx": inputs.states.index(code),
                    "source_id": source,
                    "year": year,
                    "period_start": year,
                    "period_end": year,
                    "cases": int(cases),
                    "live_births": int(births),
                    "births_basis": basis,
                    **programme,
                    "certificate_cases": cell["cases"],
                    "certificate_births": int(cell["births"]),
                    "certificate_hidden": bool(cell["hidden"]),
                    "in_fitted_window": year in fitted.get(code, set()),
                }
            )
    frame = pd.DataFrame(rows)
    frame["certificate_cases"] = frame["certificate_cases"].astype("Int64")
    return frame


def registry_window_overlap(
    inputs: StateRatioInputs,
    comparison: pd.DataFrame,
    sources: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Registry cases summed over each fitted window of the registry's state.

    The registries and the release totals come from the same programmes.
    ``registry_to_window`` shows how far their counts differ for the same
    years. It is missing when the registry lacks a year of the window.
    """
    sources = REGISTRY_SOURCES if sources is None else sources
    rows: list[dict[str, Any]] = []
    for code, source in sources.items():
        series = _registry_rows(comparison, code, source).set_index("period_start")[
            "surveillance_cases"
        ]
        windows = inputs.windows.loc[inputs.windows["geography_code"] == code]
        for window in iter_rows(windows, index=False):
            span = list(range(int(window.period_start), int(window.period_end) + 1))
            counts = series.reindex(span)
            complete = bool(counts.notna().all())
            summed = float(counts.sum()) if complete else np.nan
            rows.append(
                {
                    "geography_code": code,
                    "source_id": source,
                    "window_source_id": str(window.source_id),
                    "period_start": span[0],
                    "period_end": span[-1],
                    "window_cases": int(window.cases),
                    "registry_cases": summed,
                    "registry_to_window": summed / int(window.cases)
                    if complete and window.cases > 0
                    else np.nan,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "geography_code",
            "source_id",
            "window_source_id",
            "period_start",
            "period_end",
            "window_cases",
            "registry_cases",
            "registry_to_window",
        ],
    )


__all__ = [
    "ANNUAL_TABLE",
    "CASE_FINDING",
    "DEFINITION_FIELDS",
    "EARLIER_RELEASE",
    "LATENT_YEARS",
    "LATER_RELEASE",
    "OTHER_RELEASES",
    "OTHER_TOTAL_BIRTHS_BAND",
    "OUTCOME_GROUPS",
    "REFERENCE_YEAR",
    "REGISTRY_SOURCES",
    "TOTALS_TABLE",
    "WONDER_SUPPRESSED_RANGE",
    "StateRatioInputs",
    "StateRatioRules",
    "WindowWeighting",
    "build_state_ratio_inputs",
    "input_paths",
    "load_state_ratio_inputs",
    "load_surveillance_frames",
    "off_diagonal",
    "outcome_group",
    "registry_window_overlap",
    "registry_years",
    "release_windows",
    "window_correlation",
    "window_weights",
]
