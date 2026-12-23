# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests that published tables hold no small count of births.

AI-assisted by Claude Code (Opus 5.6).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates import small_counts as sc

STATES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ"}
# Made-up counts. ``None`` marks a hidden cell.
YEARS = {
    "Alabama": [40, 50],
    "Alaska": [None, 12],
    "Arizona": [None, None],
}


# Tables whose counts come from other sources, which have their own terms.
OTHER_SOURCES = (
    "config/",
    "data/surveillance/",
    "data/us-births-wonder-",
    "notes/data/20261218-state-ratio-heldout-checks/",
    "notes/data/20261223-registry-age-adjustment/",
)
GROUP_TRENDS = Path("notes/data/20261210-group-recorded-ds-trends")
STATUS_TRENDS = Path("notes/data/20261108-recorded-ds-trends")
DE_GRAAF = Path("data/us-births-degraaf-prevalence-recording-2000-2024.csv")
# Groups in the November tables that match one group of the December tables.
MATCHING_GROUPS = {
    1: "NHW",
    2: "NHB",
    3: "AI/AN",
    6: "NH more than one race",
    7: "HIS",
    8: "Hispanic origin unknown",
}
DE_GRAAF_GROUPS = {"nhw": 1, "nhb": 2, "ai/an": 3, "his": 7}


def _published(*patterns: str) -> set[str]:
    """Files that Git tracks or would add, without deleted ones."""

    def listed(*options: str) -> set[str]:
        command = ["git", "ls-files", "-z", *options, "--", *patterns]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return set(result.stdout.split("\0")) - {""}

    return listed("--cached", "--others", "--exclude-standard") - listed("--deleted")


def _status(values) -> list[str]:
    return [
        "suppressed" if v is None else "zero" if v == 0 else "observed" for v in values
    ]


def _table(frame: pd.DataFrame, measure: str = "ds_cp") -> pd.DataFrame:
    status = _status([None if pd.isna(v) else v for v in frame[measure]])
    shown = ["Suppressed" if pd.isna(v) else str(int(v)) for v in frame[measure]]
    return frame.assign(**{measure: shown, f"{measure}_status": status})


def _state_year() -> pd.DataFrame:
    rows = [
        (state, 2016 + i, value)
        for state, values in YEARS.items()
        for i, value in enumerate(values)
    ]
    return _table(pd.DataFrame(rows, columns=["state", "year", "ds_cp"]))


def _national() -> pd.DataFrame:
    return _table(pd.DataFrame({"year": [2016, 2017], "ds_cp": [50, 67]}))


def _pooled(**totals: int | None) -> pd.DataFrame:
    counts = {"Alabama": 90, "Alaska": 17, "Arizona": 10, **totals}
    frame = pd.DataFrame({"state": list(counts), "ds_cp": list(counts.values())})
    frame["ds_confirmed"] = frame["ds_cp"]
    return _table(_table(frame), "ds_confirmed")


def _groups(**cells: tuple[int, int]) -> pd.DataFrame:
    """Groups by state. Alabama's cells hold a visible count and hidden cells."""
    counts = {"nh_white": (60, 0), "nh_black": (15, 0), **cells}
    rows = [("AL", group, 20, 0, *counts.get(group, (0, 0))) for group in sc.GROUPS]
    rows += [(code, group, 20, 0, 0, 0) for code in ("AK", "AZ") for group in sc.GROUPS]
    return pd.DataFrame(rows, columns=list(sc.RACE_GROUP_COLUMNS))


def _values(pooled: pd.DataFrame, groups: pd.DataFrame, **kwargs) -> dict[str, float]:
    found = sc.published_ranges(
        _national(), _state_year(), pooled, groups, "ds_cp", **kwargs
    )
    return dict(zip(found["key"], found["values"], strict=True))


def test_a_state_total_reveals_its_only_hidden_year() -> None:
    values = _values(_pooled(), _groups())
    assert values["AK 2016"] == 1
    # The national total then reveals the other hidden count of that year.
    assert values["AZ 2016"] == 1


def test_withheld_totals_protect_the_hidden_years() -> None:
    pooled = sc.withhold_pooled_totals(_pooled(), _state_year())
    assert list(pooled["ds_cp_status"]) == ["observed", "withheld", "withheld"]
    assert list(pooled["ds_confirmed_status"]) == ["observed", "withheld", "withheld"]
    assert list(pooled["ds_cp"]) == ["90", "Withheld", "Withheld"]
    values = _values(pooled, _groups())
    # Two counts from 1 to 9 that sum to 10 can each take any of the nine values.
    assert values["AK 2016"] == values["AZ 2016"] == 9


def test_a_cell_that_the_source_hides_keeps_its_own_status() -> None:
    pooled = sc.withhold_pooled_totals(_pooled(Arizona=None), _state_year())
    assert pooled.set_index("state").loc["Arizona", "ds_cp_status"] == "suppressed"


def test_group_counts_are_measured_against_the_state_total() -> None:
    pooled = sc.withhold_pooled_totals(_pooled(), _state_year())
    # 90 cases less 75 leaves 15, so a single hidden cell can take any value.
    values = _values(pooled, _groups(nh_api=(0, 1)))
    assert values["AL nh_api"] == 9
    # Less 86 leaves 4 for the hidden cell and for mothers in no group.
    values = _values(pooled, _groups(nh_black=(26, 0), nh_api=(0, 1)))
    assert values["AL nh_api"] == 4
    # Two hidden cells that share 2 cases must hold 1 each.
    values = _values(pooled, _groups(nh_black=(28, 0), nh_api=(0, 2)))
    assert values["AL nh_api"] == 1


def test_national_groups_narrow_a_hidden_group() -> None:
    pooled = sc.withhold_pooled_totals(_pooled(), _state_year())
    national = pd.Series(
        {"nh_white": 60, "nh_black": 15, "hispanic": 0, "nh_api": 3, "nh_aian": 0}
    )
    national[sc.REMAINDER] = 117 - national.sum()
    values = _values(pooled, _groups(nh_api=(0, 1)), national_groups=national)
    assert values["AL nh_api"] == 1


def test_tables_that_disagree_are_rejected() -> None:
    with pytest.raises(ValueError, match="disagree|miss their total"):
        _values(_pooled(Alabama=91), _groups())


def test_check_reports_a_number_and_no_state() -> None:
    def births(frame: pd.DataFrame, value: int) -> pd.DataFrame:
        return frame.assign(births=str(value), births_status="observed")

    national, state_year = births(_national(), 300), births(_state_year(), 100)
    pooled = births(_pooled(), 200)
    by_group = pd.DataFrame(
        {"births": [60, 60, 60, 60, 60, 300], "ds_cp": [60, 15, 0, 0, 0, 42]},
        index=[*sc.GROUPS, sc.REMAINDER],
    )

    def error(pooled: pd.DataFrame, groups: pd.DataFrame) -> str:
        with pytest.raises(ValueError) as raised:
            sc.check_published_tables(national, state_year, pooled, groups, by_group)
        return str(raised.value)

    message = error(pooled, _groups())
    assert "fewer than 5 possible values" in message
    assert not any(name in message for name in (*STATES, *STATES.values()))
    small = pooled.assign(ds_confirmed=["85", "17", "10"])
    assert "confirmed counts reveal" in error(small, _groups())
    part = _groups().query("geography_code != 'AK'")
    assert "must cover the states" in error(pooled, part)


def test_merged_groups_count_hidden_cells() -> None:
    rows = [
        ("Alabama", "White", sc.NOT_HISPANIC, "900", "30"),
        ("Alabama", "Asian", sc.NOT_HISPANIC, "80", "Suppressed"),
        (
            "Alabama",
            "Native Hawaiian or Other Pacific Islander",
            sc.NOT_HISPANIC,
            "Suppressed",
            "0",
        ),
        ("Alabama", "White", sc.HISPANIC, "400", "12"),
        ("Alabama", "Asian", sc.HISPANIC, "20", "Suppressed"),
        ("Alabama", "More than one race", sc.NOT_HISPANIC, "50", "Suppressed"),
        ("Alabama", "White", "Unknown or Not Stated", "30", "11"),
    ]
    raw = pd.DataFrame(rows, columns=["state", "race6", "hisp", "births", "ds_cp"])
    for measure in ("births", "ds_cp"):
        raw[f"{measure}_status"] = [
            {"Suppressed": "suppressed", "0": "zero"}.get(v, "observed")
            for v in raw[measure]
        ]
    merged = sc.merge_race_groups(raw).set_index("group")
    assert list(merged.loc["nh_api"]) == ["AL", 80, 1, 0, 1]
    assert list(merged.loc["hispanic"]) == ["AL", 420, 0, 12, 1]
    assert set(merged.index) == {"nh_white", "nh_api", "hispanic"}
    printed = raw.assign(ds_cp="5")
    with pytest.raises(ValueError, match="hidden value is printed"):
        sc.merge_race_groups(printed)


def test_published_tables_protect_every_hidden_count() -> None:
    found = sc.check_published_tables(
        pd.read_csv(sc.NATIONAL_YEAR, dtype=str),
        pd.read_csv(sc.STATE_YEAR, dtype=str),
        pd.read_csv(sc.STATE_POOLED, dtype=str),
        pd.read_csv(sc.STATE_RACE_GROUPS),
        sc.load_national_groups(),
    )
    assert (found["values"] >= sc.MIN_VALUES).all()
    assert (found["table"] == "state_year").sum() == 86


def test_no_other_wonder_table_is_published() -> None:
    """A new table must join the check above before it is tracked."""
    wonder = {name for name in _published("data") if "wonder" in name.lower()}
    checked = {sc.NATIONAL_YEAR, sc.STATE_YEAR, sc.STATE_POOLED, sc.STATE_RACE_GROUPS}
    assert wonder == {path.as_posix() for path in checked}


def test_small_cells_finds_counts_and_differences() -> None:
    table = pd.DataFrame(
        {
            "year": [1, 2, 3],
            "births": [1000, 40, 9],
            "recorded": [30, 0, 0],
            "confirmed": [12, 0, 0],
            "pending": [18, 0, 0],
            "expected": [1.5, 2.0, 3.0],
        }
    )
    # The year and the modelled count are not counts of births.
    assert sc.small_cells(table) == {"births": 1, "births - recorded": 1}
    table = table.head(2).assign(confirmed=[25, 0])
    assert sc.small_cells(table) == {"recorded - confirmed": 1}
    assert sc.small_cells(table.assign(confirmed=[None, 0])) == {}


def test_birth_record_tables_hold_no_small_counts() -> None:
    """The rule is in docs/data-preparation.md."""
    tables = {n for n in _published("*.csv") if not n.startswith(OTHER_SOURCES)}
    assert len(tables) > 100
    failing = {n for n in tables if sc.small_cells(pd.read_csv(n, low_memory=False))}
    assert not failing


def test_linked_group_tables_leave_no_small_count_to_subtraction() -> None:
    """Three sets of tables split the same national counts by maternal group.

    Work out the range that all of them together leave for each yearly count
    that none of them shows.
    """
    names = [*MATCHING_GROUPS.values(), "AS/PI"]
    annual = pd.read_csv(GROUP_TRENDS / "annual_by_group.csv")
    shown = set(zip(annual["year"], annual["group"], strict=True))
    system = sc.LinearSystem()
    recorded = {
        (year, name): system.unknown() for year in range(2000, 2026) for name in names
    }
    for year, label, count in annual[["year", "group", "recorded"]].to_numpy():
        parts = names if label == "All" else [label]
        parts = parts if label in [*names, "All"] else label.split(" or ")
        system.add({recorded[year, name]: 1.0 for name in parts}, count)
    for file in ("period_trends.csv", "sensitivity_period_trends.csv"):
        periods = pd.read_csv(GROUP_TRENDS / file).query("measure == 'crude'")
        columns = ["group", "first_year", "last_year", "records"]
        for name, first, last, count in periods[columns].to_numpy():
            if name != "All":
                years = range(first, last + 1)
                system.add({recorded[year, name]: 1.0 for year in years}, count)
    # Before 2014, mothers of more than one race are counted in other groups.
    for year in range(2000, 2014):
        system.add({recorded[year, MATCHING_GROUPS[6]]: 1.0}, 0)
        source = pd.read_csv(DE_GRAAF).query("year == @year")
        for race, count in source[["race", "recorded_bc"]].to_numpy():
            name = MATCHING_GROUPS.get(DE_GRAAF_GROUPS.get(race, 0), "AS/PI")
            if (year, name) not in shown:
                system.add({recorded[year, name]: 1.0}, count)
    hidden = [index for key, index in recorded.items() if key not in shown]

    direct = pd.read_csv(STATUS_TRENDS / "direct_proportions_95ci.csv")
    national = pd.read_csv(
        STATUS_TRENDS / "national_counts_and_crude_proportions.csv"
    ).set_index("year")
    status = {
        (year, race, name): system.unknown()
        for year in national.index
        for race in range(1, 9)
        for name in ("confirmed", "pending")
    }
    for year in national.index:
        for name in ("confirmed", "pending"):
            terms = {status[year, race, name]: 1.0 for race in range(1, 9)}
            system.add(terms, national.loc[year, name])
        for races, group in [
            *(((race,), name) for race, name in MATCHING_GROUPS.items()),
            ((4, 5), "AS/PI"),
        ]:
            terms = {
                status[year, race, name]: 1.0
                for race in races
                for name in ("confirmed", "pending")
            }
            system.add({**terms, recorded[year, group]: -1.0}, 0)
    columns = ["first_year", "last_year", "race_code", "status", "records"]
    for first, last, race, name, count in direct[columns].to_numpy():
        years = range(first, last + 1)
        system.add({status[year, race, name]: 1.0 for year in years}, count)
        if last > first:
            hidden += [status[year, race, name] for year in years]
    for race in set(
        direct.loc[direct["last_year"] > direct["first_year"], "race_code"]
    ):
        for year in national.index:
            both = system.unknown()
            terms = {status[year, race, name]: 1.0 for name in ("confirmed", "pending")}
            system.add({**terms, both: -1.0}, 0)
            if (year, MATCHING_GROUPS.get(race)) not in shown:
                hidden.append(both)

    assert len(hidden) > 60
    for low, high in system.ranges(hidden):
        # A count known to be 0, or to be 10 or more, meets the rule. The
        # tables must leave at least five values for any other.
        settled = high == 0 or low > sc.HIDDEN_HIGH
        assert settled or high - low + 1 >= sc.MIN_VALUES


def test_resident_tables_give_no_recorded_count_by_age() -> None:
    """Other tables give those counts for all US births, foreign residents included."""
    folder = Path("notes/data/20261208-santoro-comparison")
    for path in folder.glob("*.csv"):
        table = pd.read_csv(path)
        by_age = "stratum" in table or "group" in table
        if not by_age or "recorded" not in table:
            continue
        ages = table.loc[table["group"] != "All ages"]
        assert len(ages) and ages["recorded"].isna().all(), path
