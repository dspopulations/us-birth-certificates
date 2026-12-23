# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests that published tables hold no small count of births.

AI-assisted by Claude Code (Opus 5.6).
"""

from __future__ import annotations

import csv
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd
import pytest

from dspopulations_us_birth_certificates import small_counts as sc
from dspopulations_us_birth_certificates.surveillance.schema import GEOGRAPHY_CODES

STATES = {"Alabama": "AL", "Alaska": "AK", "Arizona": "AZ"}
# Made-up counts. ``None`` marks a hidden cell.
YEARS = {
    "Alabama": [40, 50],
    "Alaska": [None, 12],
    "Arizona": [None, None],
}


HELD_OUT = "notes/data/20261218-state-ratio-heldout-checks"
SURVEILLANCE = "notes/data/20261211-surveillance-recording-evidence"
# Tables whose counts come from other sources, which have their own terms: CDC
# WONDER, surveillance programmes, registries and published studies.
OTHER_SOURCES = (
    "config/",
    "data/surveillance/",
    "data/us-births-wonder-",
    f"{HELD_OUT}/comparisons/other_releases/windows.csv",
    f"{HELD_OUT}/comparisons/registries/window_overlap.csv",
    f"{HELD_OUT}/comparisons/registries/years.csv",
    f"{HELD_OUT}/full_fit/tables/hidden_totals.csv",
    f"{HELD_OUT}/full_fit_centred/tables/hidden_totals.csv",
    f"{HELD_OUT}/heldout/forward/windows.csv",
    f"{HELD_OUT}/heldout/forward/year_totals.csv",
    f"{HELD_OUT}/strata_and_linked_studies/linked_studies/studies.csv",
    f"{HELD_OUT}/strata_and_linked_studies/strata/age_groups.csv",
    f"{HELD_OUT}/strata_and_linked_studies/strata/race_groups.csv",
    f"{HELD_OUT}/strata_and_linked_studies/strata/race_summary.csv",
    "notes/data/20261223-registry-age-adjustment/registry_state_births.csv",
    "notes/data/20261223-registry-age-adjustment/women_by_age.csv",
)
# Columns of whole numbers that count no births, in tables where the name alone
# does not say so. Each entry gives the tables, the columns and what they hold.
NOT_COUNTS_HERE = (
    (
        "notes/data/20261108-model-review/classifier-*-trials.csv",
        {"number"},
        "position of a tuning trial",
    ),
    (
        "notes/data/20261108-model-review/selection/predictive_checks.csv",
        {"level"},
        "code of a level of the grouping variable",
    ),
    (
        "notes/data/20261219-dsp-refits/*/core_ppc_by_year.csv",
        {"label"},
        "year",
    ),
    (
        f"{SURVEILLANCE}/*.csv",
        {
            "certificate_cases_lower",
            "certificate_cases_upper",
            "nh_black_certificate_cases_lower",
        },
        "bounds on CDC WONDER counts, tested with the WONDER tables",
    ),
    (
        f"{HELD_OUT}/calibration_*/quantities.csv",
        {"label"},
        "position of a parameter",
    ),
    (
        f"{HELD_OUT}/calibration_*/rank_histogram.csv",
        {"count"},
        "simulations in a bin",
    ),
    (
        f"{HELD_OUT}/calibration_*/variables.csv",
        {"quantities", "tested", "flagged"},
        "model quantities",
    ),
    (
        f"{HELD_OUT}/comparisons/*/summary.csv",
        {"level", "registry_coverage"},
        "level of a grouping, and a share that is 0 or 1 in each row",
    ),
    (
        f"{HELD_OUT}/heldout/forward/*.csv",
        {"cells", "states_favouring_first"},
        "forecast cells and states",
    ),
    (
        f"{HELD_OUT}/scenarios/state_shifts.csv",
        {"count", "outside_main_interval"},
        "states",
    ),
)
GROUP_TRENDS = Path("notes/data/20261210-group-recorded-ds-trends")
STATUS_TRENDS = Path("notes/data/20261108-recorded-ds-trends")
RESIDENTS = Path("notes/data/20261208-santoro-comparison")
# Tables with national yearly totals for US residents. The rule lets these sit
# beside the totals for all births.
RESIDENT_TOTALS = (
    f"{RESIDENTS.as_posix()}/",
    "notes/data/20261222-live-birth-level/yearly_paths.csv",
)
AGE_COLUMNS = {"age", "age_band", "age_stratum", "band", "group", "stratum"}
STATUS_COLUMNS = {
    "cases",
    "confirmed",
    "denominator",
    "known",
    "pending",
    "recorded",
    "records",
    "unknown",
}
# Groups in the November tables that match one group of the December tables.
MATCHING_GROUPS = {
    1: "NHW",
    2: "NHB",
    3: "AI/AN",
    6: "NH more than one race",
    7: "HIS",
    8: "Hispanic origin unknown",
}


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
    # The two hidden counts of 2016 sum to 10. Arizona's other year must be 5, and
    # its withheld total is 10 or more, so its 2016 count is 5 to 9.
    assert values["AK 2016"] == values["AZ 2016"] == 5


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


def _case(
    counts: dict[str, list[int]],
    cells: dict[str, dict[str, list[int]]],
    foreign: dict[str, int],
) -> tuple[pd.DataFrame, ...]:
    """Made-up tables for the full check, with counts from 1 to 9 hidden.

    ``counts`` holds yearly counts by state. ``cells`` holds the cells of each
    group by state code. ``foreign`` adds births to foreign residents.
    """

    def hide(value: int) -> int | None:
        return None if sc.HIDDEN_LOW <= value <= sc.HIDDEN_HIGH else value

    def with_births(frame: pd.DataFrame, births: int) -> pd.DataFrame:
        return frame.assign(births=str(births), births_status="observed")

    yearly = [
        (state, 2016 + i, hide(value))
        for state, values in counts.items()
        for i, value in enumerate(values)
    ]
    years = len(next(iter(counts.values())))
    state_year = _table(pd.DataFrame(yearly, columns=["state", "year", "ds_cp"]))
    sums = [sum(values[i] for values in counts.values()) for i in range(years)]
    national = _table(pd.DataFrame({"year": range(2016, 2016 + years), "ds_cp": sums}))
    totals = [hide(sum(values)) for values in counts.values()]
    pooled = pd.DataFrame({"state": list(counts), "ds_cp": totals})
    pooled["ds_confirmed"] = pooled["ds_cp"]
    pooled = sc.withhold_pooled_totals(
        _table(_table(pooled), "ds_confirmed"), state_year
    )
    rows, sizes = [], dict.fromkeys((*sc.GROUPS, sc.REMAINDER), 0)
    for state, values in counts.items():
        sizes[sc.REMAINDER] += sum(values)
        for group in sc.GROUPS:
            parts = cells[STATES[state]].get(group, [0])
            shown = [value for value in parts if hide(value) is not None]
            hidden = len(parts) - len(shown)
            rows.append((STATES[state], group, 1000, 0, sum(shown), hidden))
            sizes[group] += sum(parts)
            sizes[sc.REMAINDER] -= sum(parts)
    by_group = pd.Series(sizes).add(pd.Series(foreign), fill_value=0)
    births = pd.Series(1000 * len(counts), index=by_group.index)
    births[sc.REMAINDER] = 1000 * len(counts) * (years - len(sc.GROUPS))
    return (
        with_births(national, 1000 * len(counts)),
        with_births(state_year, 1000),
        with_births(pooled, 1000 * years),
        pd.DataFrame(rows, columns=list(sc.RACE_GROUP_COLUMNS)),
        pd.DataFrame({"births": births, "ds_cp": by_group}),
    )


@pytest.mark.parametrize(("hidden_years", "exposed"), [(5, False), (6, True)])
def test_a_suppressed_total_limits_the_hidden_years(
    hidden_years: int, exposed: bool
) -> None:
    """A hidden total is 1 to 9, so six hidden years can hold at most 4 each."""
    tables = _case(
        {
            "Alabama": [1] * hidden_years + [0] * (9 - hidden_years),
            "Alaska": [5] * 9,
            "Arizona": [6] * 9,
        },
        {
            "AL": {"nh_white": [hidden_years]},
            "AK": {"nh_white": [20]},
            "AZ": {"nh_white": [24]},
        },
        {"nh_white": 30, sc.REMAINDER: 30},
    )
    assert "suppressed" in set(tables[2]["ds_cp_status"])
    if exposed:
        with pytest.raises(ValueError, match="fewer than 5 possible values"):
            sc.check_published_tables(*tables)
    else:
        assert (sc.check_published_tables(*tables)["values"] >= 5).all()


def test_a_withheld_total_is_ten_or_more() -> None:
    state_year = _table(
        pd.DataFrame(
            [("Alabama", 2016, 0), ("Alabama", 2017, None), ("Alaska", 2017, None)],
            columns=["state", "year", "ds_cp"],
        )
    )
    pooled = _table(pd.DataFrame({"state": ["Alabama", "Alaska"], "ds_cp": [0, 0]}))
    pooled["ds_cp"], pooled["ds_cp_status"] = "Withheld", sc.WITHHELD
    national = _table(pd.DataFrame({"year": [2016, 2017], "ds_cp": [0, 11]}))
    groups = _groups().query("geography_code == 'AL'").assign(ds_cp_visible=0)
    # One hidden year cannot reach 10, so a withheld total is impossible here.
    with pytest.raises(ValueError, match="disagree"):
        sc.published_ranges(national, state_year, pooled, groups, "ds_cp")


BIG = {"Alabama": [20] * 9, "Alaska": [30] * 9}


def test_a_remainder_that_may_be_small_needs_five_values() -> None:
    """The tables leave 8, 9, 10 or 11 for Alabama's mothers in no group."""
    tables = _case(
        BIG,
        {"AL": {"nh_white": [157], "nh_api": [8, 7]}, "AK": {"nh_white": [270]}},
        {sc.REMAINDER: 3},
    )
    ranges = sc.published_ranges(*tables[:4], "ds_cp", tables[4]["ds_cp"])
    rest = ranges.query("table == 'state_remainder' and key == 'AL'").iloc[0]
    assert (rest["lowest"], rest["highest"]) == (8, 11)
    with pytest.raises(ValueError, match="fewer than 5 possible values"):
        sc.check_published_tables(*tables)


@pytest.mark.parametrize("cells", [[3, 4], [4, 5], [2, 2, 3]])
def test_the_count_of_a_merged_group_is_measured(cells: list[int]) -> None:
    """Each cell could take several values, but their sum is known exactly."""
    tables = _case(
        BIG,
        {
            "AL": {"nh_white": [180 - sum(cells)], "nh_api": cells},
            "AK": {"nh_white": [270]},
        },
        {},
    )
    ranges = sc.published_ranges(*tables[:4], "ds_cp", tables[4]["ds_cp"])
    group = ranges.query("table == 'state_group_sum'").iloc[0]
    assert group["lowest"] == group["highest"] == sum(cells)
    with pytest.raises(ValueError, match="fewer than 5 possible values"):
        sc.check_published_tables(*tables)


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
    parts = ("recorded", "confirmed", "pending", "confirmed - pending")
    expected = {"births": 1, **{f"births - {part}": 1 for part in parts}}
    assert sc.small_cells(table) == expected
    table = table.head(2).assign(confirmed=[25, 0], pending=[None, 0])
    assert sc.small_cells(table) == {"recorded - confirmed": 1}
    assert sc.small_cells(table.assign(confirmed=[None, 0])) == {}
    # A part above its whole gives the same difference.
    assert sc.small_cells(table.assign(confirmed=[35, 0])) == {
        "recorded - confirmed": 1
    }


def test_small_cells_reads_other_spellings_and_reports_text() -> None:
    capitals = pd.DataFrame({"Births": [40], "Recorded": [35]})
    assert sc.small_cells(capitals) == {"births - recorded": 1}
    for whole, *parts in sc.COUNT_PARTS:
        assert {whole, *parts} <= sc.BIRTH_COUNT_COLUMNS
        # The parts leave 5, 0 and 20 of the whole.
        size = 100 * len(parts)
        table = pd.DataFrame({name: [100] * 3 for name in parts})
        table[whole] = [size + 5, size, size + 20]
        assert sc.small_cells(table)[" - ".join((whole, *parts))] == 1
    text = pd.DataFrame({"births": ["7*", "<10", "1,234", "120", None]})
    assert sc.small_cells(text) == {"births (text)": 3}
    # A description is not a count.
    words = pd.DataFrame({"denominator": ["known status", "all births"]})
    assert sc.small_cells(words) == {}


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("n_births", [4, 1200]),
        ("n_births", [1200, 1500]),
        ("total", [4.0, None]),
        ("count", ["<10", "1,234"]),
        ("recorded_nhw", ["7*", "n/a"]),
        ("births.1", ["6 (0.2%)", "80 (3%)"]),
    ],
)
def test_a_whole_number_column_that_the_check_does_not_know_is_reported(
    name: str, values: list
) -> None:
    """Large values count too, because the check cannot take them from a total."""
    table = pd.DataFrame({"year": [2020, 2021], name: values})
    assert list(sc.small_cells(table)) == [f"{name} (not recognised)"]
    assert sc.small_cells(table, not_counts={name}) == {}


def test_columns_that_cannot_be_counts_are_not_reported() -> None:
    table = pd.DataFrame(
        {
            "year": [2020, 2021],
            "share": [0.5, 1.0],
            "significant": [True, False],
            "empty": [0, 0],
            "period": ["2016-2024", "2020"],
            "group": ["NHW", "45+"],
        }
    )
    assert sc.small_cells(table) == {}


def test_small_cells_reads_names_with_spaces_and_reports_a_repeated_name() -> None:
    padded = pd.DataFrame({"\ufeffbirths ": [40, 7]})
    assert sc.small_cells(padded) == {"births": 1}
    twice = pd.DataFrame([[40, 7]], columns=["births", "Births"])
    assert sc.small_cells(twice) == {"births (repeated name)": 2}


def test_no_name_is_both_a_count_and_not_a_count() -> None:
    assert not sc.BIRTH_COUNT_COLUMNS & set().union(*sc.NOT_BIRTH_COUNTS.values())


def test_birth_record_tables_hold_no_small_counts() -> None:
    """The rule is in docs/data-preparation.md."""
    tables = {n for n in _published("*.csv") if not n.startswith(OTHER_SOURCES)}
    assert len(tables) > 100
    failing = {}
    for name in tables:
        exempt = [cols for files, cols, _ in NOT_COUNTS_HERE if fnmatch(name, files)]
        table = pd.read_csv(name, low_memory=False)
        if found := sc.small_cells(table, not_counts=set().union(*exempt)):
            failing[name] = sorted(found)
    assert not failing
    for name in tables:
        with Path(name).open(encoding="utf-8", newline="") as file:
            header = next(csv.reader(file))
        # With two header rows, the check above would read no column.
        assert len(set(header)) == len(header), name


def test_state_tables_show_no_certificate_count_over_a_hidden_year() -> None:
    """Such a count, less the visible years, would limit the hidden one."""
    yearly = pd.read_csv(sc.STATE_YEAR, dtype=str)
    yearly = yearly[yearly["ds_cp_status"] == sc.SUPPRESSED]
    hidden = set(
        zip(
            yearly["state"].map(GEOGRAPHY_CODES),
            yearly["year"].astype(int),
            strict=True,
        )
    )
    checked = {
        path.as_posix()
        for path in (
            sc.NATIONAL_YEAR,
            sc.STATE_YEAR,
            sc.STATE_POOLED,
            sc.STATE_RACE_GROUPS,
        )
    }
    seen = set()
    for name in _published("*.csv") - checked:
        table = pd.read_csv(name, low_memory=False)
        columns = {"certificate_cases", "ds_cp", "ds_confirmed"} & {*table}
        # The forecast table names its WONDER counts "cases" and marks hidden rows.
        columns |= {"cases"} & {*table} if "hidden" in table else set()
        place = next((c for c in ("geography_code", "state") if c in table), None)
        if place is None or not columns:
            continue
        code = table[place].map(lambda value: GEOGRAPHY_CODES.get(value, value))
        years = pd.Series([sc.CERTIFICATE_YEARS] * len(table), index=table.index)
        if "year" in table:
            years = table["year"].map(lambda year: (year, year))
        elif "period_start" in table:
            bounds = table[["period_start", "period_end"]].itertuples(index=False)
            years = pd.Series([tuple(row) for row in bounds], index=table.index)
        covers = [
            any((state, year) in hidden for year in range(int(first), int(last) + 1))
            for state, (first, last) in zip(code, years, strict=True)
        ]
        shown = table.loc[covers, sorted(columns)].apply(pd.to_numeric, errors="coerce")
        assert not shown.notna().any(axis=None), name
        seen.add(name)
    assert seen >= {
        "data/surveillance/state-certificate-comparison.csv",
        f"{HELD_OUT}/comparisons/registries/years.csv",
        f"{HELD_OUT}/heldout/forward/cells.csv",
        f"{SURVEILLANCE}/annual_series.csv",
        f"{SURVEILLANCE}/state_ratios.csv",
        "notes/figures/study-area-recording-transport.csv",
    }


def test_tables_by_state_and_race_repeat_the_checked_table() -> None:
    """They must add nothing to the counts that the WONDER check measures."""
    checked = pd.read_csv(sc.STATE_RACE_GROUPS).set_index(["geography_code", "group"])
    cells = pd.read_csv(f"{SURVEILLANCE}/race_cells.csv")
    cells = cells.join(checked, on=["geography_code", "group"])
    hidden = cells["ds_cp_hidden_cells"]
    assert (cells["observed"] == cells["ds_cp_visible"]).all()
    assert (cells["suppressed_cells"] == hidden).all()
    assert (cells["certificate_births"] == cells["births_visible"]).all()
    # The bounds give each hidden cell its lowest and its highest value.
    for bound, value in (("lower", sc.HIDDEN_LOW), ("upper", sc.HIDDEN_HIGH)):
        expected = cells["ds_cp_visible"] + value * hidden
        assert (cells[f"certificate_cases_{bound}"] == expected).all()

    groups = pd.read_csv(f"{HELD_OUT}/strata_and_linked_studies/strata/race_groups.csv")
    for group in ("nh_white", "nh_black"):
        rows = groups.dropna(subset=[f"certificate_cases_{group}"]).join(
            checked.xs(group, level="group"), on="geography_code"
        )
        assert len(rows) > 30
        assert (rows["ds_cp_hidden_cells"] == 0).all()
        assert (rows[f"certificate_cases_{group}"] == rows["ds_cp_visible"]).all()


def test_yearly_tables_leave_no_small_count_against_the_national_totals() -> None:
    """A table that leaves out a few births shows how many were recorded among them."""
    annual = pd.read_csv(GROUP_TRENDS / "annual_by_group.csv")
    national = annual.query("group == 'All'").set_index("year")["recorded"]
    checked = 0
    for name in _published("*.csv"):
        if name.startswith((*OTHER_SOURCES, *RESIDENT_TOTALS)):
            continue
        table = pd.read_csv(name, low_memory=False)
        if "year" not in table:
            continue
        for column in {"observed", "recorded", "recorded_ds", "records"} & {*table}:
            counts = pd.to_numeric(table[column], errors="coerce")
            left = table["year"].map(national) - counts
            assert not left.abs().between(sc.HIDDEN_LOW, sc.HIDDEN_HIGH).any(), name
            checked += 1
    assert checked > 10


def test_linked_group_tables_leave_no_small_count_to_subtraction() -> None:
    """Two sets of tables split the same national counts by maternal group.

    Work out the range that they leave together for each yearly count that
    neither shows.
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


def _shows_status_by_age(table: pd.DataFrame) -> bool | None:
    """Whether a table prints a status count by age, or None if it has no ages.

    ``known`` and ``denominator`` count too, because births by age are published
    and the difference is the unknown count.
    """
    if not AGE_COLUMNS & {*table}:
        return None
    if "group" in table:
        table = table.loc[table["group"] != "All ages"]
    counts = [column for column in table if column in STATUS_COLUMNS]
    numbers = table[counts].apply(pd.to_numeric, errors="coerce")
    return bool(numbers.notna().any(axis=None))


def test_resident_tables_give_no_recorded_count_by_age() -> None:
    """Other tables give those counts for all US births, foreign residents included."""
    results = {
        path.name: _shows_status_by_age(pd.read_csv(path))
        for path in RESIDENTS.glob("*.csv")
    }
    assert "resident_births_by_age.csv" in results
    assert [name for name, shows in results.items() if shows is False]
    assert not [name for name, shows in results.items() if shows]


@pytest.mark.parametrize("age", sorted(AGE_COLUMNS))
@pytest.mark.parametrize("status", sorted(STATUS_COLUMNS))
def test_a_status_count_by_age_is_found(age: str, status: str) -> None:
    table = pd.DataFrame({age: ["under 35", "35 and over"], status: [40, 20]})
    assert _shows_status_by_age(table)
    assert _shows_status_by_age(table.assign(**{status: None})) is False
    assert _shows_status_by_age(table.drop(columns=age)) is None
