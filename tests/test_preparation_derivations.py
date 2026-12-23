"""The SQL rules in ``preparation.py``, checked code by code.

Each table lists every code that the layouts allow in an era and the value that
the study derives from it. All rows are synthetic.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import duckdb
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.chance import get_ds_lb_nt_probability
from dspopulations_us_birth_certificates.ingest.layouts import (
    TYPES,
    allowed_tokens,
    load_layout,
)
from dspopulations_us_birth_certificates.preparation import derive_columns
from dspopulations_us_birth_certificates.reference_data import REFERENCE_FILES

# Weights that identify the column they came from.
WEIGHTS = {"nhw": 1.1, "nhb": 1.2, "ai_an": 1.3, "as_pi": 1.4, "his": 1.5, "total": 1.6}
REFERENCES = {
    "prevalence_year": {"year": [1990, 2020], "p_ds_lb_wt": [0.001, 0.002]},
    "us_births_est_prevalence_age": {
        "year": [1990, 2020],
        "p_ds_lb_wt_lt35_sv": [0.0005, 0.0006],
        "p_ds_lb_wt_gte35_sv": [0.005, 0.006],
    },
    "reduction_rate_year": {"year": [1990, 2020], "reduction": [0.25, 0.5]},
    "ds_case_weights": {
        "year": [1990, 2020],
        **{name: [weight, weight + 1] for name, weight in WEIGHTS.items()},
    },
    "us_births_est_prevalence_ethnicity": {
        "year": [2010],
        "mracehisp_c": [1],
        "prevalence": [0.001],
    },
}


@pytest.fixture(scope="module")
def reference_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("references")
    for table, columns in REFERENCES.items():
        pd.DataFrame(columns).to_csv(folder / REFERENCE_FILES[table], index=False)
    return folder


@pytest.fixture
def derive(reference_dir):
    """Derive the study columns for rows given as ``{source column: code}``."""
    fields = load_layout(2024).fields

    def run(rows: Iterable[dict[str, Any]], column: str) -> list[Any]:
        with duckdb.connect() as con:
            con.execute("SET threads = 1")
            columns = ", ".join(f"{f['name']} {TYPES[f['type']][1]}" for f in fields)
            con.execute(f"CREATE TABLE us_births (row_number INTEGER, {columns})")
            for number, row in enumerate(rows):
                names = ["row_number", *row]
                con.execute(
                    f"INSERT INTO us_births ({', '.join(names)}) "
                    f"VALUES ({', '.join('?' * len(names))})",
                    [number, *row.values()],
                )
            derive_columns(con, reference_dir)
            return [
                value
                for (value,) in con.execute(
                    f"SELECT {column} FROM us_births ORDER BY row_number"
                ).fetchall()
            ]

    return run


def _layout_codes(name: str, first: int, last: int) -> set[int | str]:
    """Every code of a field that the reviewed layouts allow in these years."""
    codes: set[int | str] = set()
    for year in range(first, last + 1):
        field = next(f for f in load_layout(year).fields if f["name"] == name)
        if field["status"] == "present":
            tokens = [token.strip() for token in allowed_tokens(field)]
            codes.update(int(t) if t.isdigit() else t for t in tokens if t)
    return codes


def _same(codes: Iterable[int], value: int | None) -> dict[int, int | None]:
    return dict.fromkeys(codes, value)


KEPT_RACES = {1: 1, 2: 2, 3: 3}
RACE_RULES = {
    ("mrace", 1989, 1991): {**KEPT_RACES, **_same(range(4, 10), 4)},
    ("mrace", 1992, 2002): {
        **KEPT_RACES,
        **_same([4, 5, 6, 7, 18, 28, 38, 48, 58, 68, 78], 4),
    },
    ("mracerec", 2003, 2013): {**KEPT_RACES, 4: 4},
    ("mbrace", 2003, 2013): {
        **KEPT_RACES,
        **_same(range(4, 15), 4),
        **_same(range(21, 25), 5),
    },
    ("mbrace", 2014, 2019): {**KEPT_RACES, 4: 4},
    # The only code above 15 is the unlisted 99 in 2015. It counts as missing.
    ("mrace15", 2014, 2025): {**KEPT_RACES, **_same(range(4, 15), 4), 15: 5, 99: None},
}


@pytest.mark.parametrize("rule", RACE_RULES, ids=str)
def test_maternal_race_codes(derive, rule):
    expected = RACE_RULES[rule]
    assert set(expected) == _layout_codes(*rule)
    derived = derive([{rule[0]: code} for code in expected], "mrace_c")
    assert dict(zip(expected, derived, strict=True)) == expected


def test_all_other_races_in_1989_to_1991_currently_count_as_asian_or_pacific_islander(
    derive,
):
    """Record the present rule for code 09, which is open for review.

    NCHS defines 09 as "All other races", not as a part of code 08, "Other Asian
    or Pacific Islander". From 1992 it imputed a listed race for these births. A
    change here needs a rebuild of the database.
    """
    row = {"datayear": 1990, "mrace": 9, "orracem": 8, "downs": 1}
    assert derive([row], "mrace_c") == [4]
    assert derive([row], "mracehisp_c") == [4]
    assert derive([row], "ds_case_weight") == [WEIGHTS["as_pi"]]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"mrace15": 2, "mracerec": 3, "mbrace": 1, "mrace": 1}, 2),
        ({"mracerec": 3, "mbrace": 2, "mrace": 1}, 3),
        ({"mbrace": 2, "mrace": 1}, 2),
        ({"mrace": 1}, 1),
        # The unlisted code 99 gives way to the bridged race.
        ({"mrace15": 99, "mbrace": 2}, 2),
        # Any other source with a value decides, even if its code is not mapped.
        ({"mrace15": 16, "mbrace": 2}, None),
        ({"mrace15": 0, "mbrace": 2}, None),
        ({"mracerec": 0, "mbrace": 2}, None),
        ({"mracerec": 5, "mbrace": 2}, None),
        ({"mbrace": 0, "mrace": 2}, None),
        ({"mbrace": 15, "mrace": 2}, None),
        ({"mbrace": 20, "mrace": 2}, None),
        ({"mbrace": 25, "mrace": 2}, None),
        ({"mrace": 0}, None),
        ({"mrace": 79}, None),
        ({}, None),
    ],
)
def test_maternal_race_source_order(derive, row, expected):
    assert derive([row], "mrace_c") == [expected]


KEPT_ORIGINS = {0: 0, 1: 1, 2: 2, 3: 3}
ORIGIN_RULES = {
    ("orracem", 1989, 2002): {
        1: 1,
        2: 2,
        3: 3,
        **_same([4, 5], 4),
        **_same([6, 7, 8], 0),
        9: 5,
    },
    ("umhisp", 2003, 2013): {**KEPT_ORIGINS, **_same([4, 5], 4), 9: 5},
    ("mhisp_r", 2014, 2025): {**KEPT_ORIGINS, **_same([4, 5], 4), 9: 5},
    ("mhispx", 2018, 2025): {**KEPT_ORIGINS, **_same([4, 5, 6], 4), 9: 5},
}


@pytest.mark.parametrize("rule", ORIGIN_RULES, ids=str)
def test_maternal_hispanic_origin_codes(derive, rule):
    expected = ORIGIN_RULES[rule]
    assert set(expected) == _layout_codes(*rule)
    derived = derive([{rule[0]: code} for code in expected], "mhisp_c")
    assert dict(zip(expected, derived, strict=True)) == expected


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"mhisp_r": 3, "mhispx": 2, "umhisp": 1, "orracem": 9}, 3),
        ({"mhispx": 2, "umhisp": 1, "orracem": 9}, 2),
        ({"umhisp": 1, "orracem": 9}, 1),
        # A source with a value decides, even if its code is not mapped.
        ({"mhisp_r": 6, "mhispx": 1}, None),
        ({"mhispx": 7, "umhisp": 1}, None),
        ({"umhisp": 6, "orracem": 1}, None),
        ({"orracem": 0}, None),
        ({}, None),
    ],
)
def test_maternal_hispanic_origin_source_order(derive, row, expected):
    assert derive([row], "mhisp_c") == [expected]


@pytest.mark.parametrize(
    ("origin", "race", "expected"),
    [
        *((0, race, race) for race in (1, 2, 3, 4)),
        (0, 15, 6),
        (0, None, None),
        # Hispanic of any race, and of unknown race.
        *((origin, 1, 5) for origin in (1, 2, 3, 4, 5)),
        (1, 15, 5),
        (1, None, 5),
        # Unknown origin drops the race. Absent origin keeps it.
        (9, 1, None),
        (9, 15, None),
        (None, 2, 2),
        (None, 15, 6),
    ],
)
def test_combined_race_and_origin(derive, origin, race, expected):
    row = {"mhisp_r": origin, "mrace15": race}
    assert derive([row], "mracehisp_c") == [expected]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"mager": 12}, 12),
        ({"mager": 50}, 50),
        ({"dmage": 10}, 10),
        ({"dmage": 54}, 54),
        ({"mage36": 1}, 14),
        ({"mage36": 41}, 54),
        ({"mager41": 1}, 14),
        ({"mager41": 41}, 54),
        ({"mager": 30, "dmage": 31, "mage36": 19, "mager41": 20}, 30),
        ({"dmage": 31, "mage36": 19, "mager41": 20}, 31),
        ({"mage36": 19, "mager41": 20}, 32),
        ({}, None),
    ],
)
def test_maternal_age_sources(derive, row, expected):
    assert derive([row], "mage_c") == [expected]


CASE, NOT_CASE, UNKNOWN = ("C", 1), ("N", 0), ("U", None)
PENDING, ABSENT = ("P", 1), (None, None)
REVISED_STATUS = {"C": CASE, "P": PENDING, "N": NOT_CASE, "U": UNKNOWN}
STATUS_RULES = {
    ("downs", 1989, 2002): {1: CASE, 2: NOT_CASE, 8: ABSENT, 9: UNKNOWN},
    # Only 2003 uses code 8, "not on certificate".
    ("uca_downs", 2003, 2015): {1: CASE, 2: NOT_CASE, 8: ABSENT, 9: UNKNOWN},
    ("ca_down", 2004, 2025): REVISED_STATUS,
    ("ca_downs", 2004, 2025): REVISED_STATUS,
}


@pytest.mark.parametrize("rule", STATUS_RULES, ids=str)
def test_recorded_status_codes(derive, rule):
    expected = STATUS_RULES[rule]
    assert set(expected) == _layout_codes(*rule)
    rows = [{rule[0]: code} for code in expected]
    derived = zip(derive(rows, "ca_down_c"), derive(rows, "down_ind"), strict=True)
    assert dict(zip(expected, derived, strict=True)) == expected


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"ca_down": "N", "ca_downs": "C"}, NOT_CASE),
        ({"ca_down": "p"}, PENDING),
        ({"ca_downs": "N", "uca_downs": 1, "downs": 1}, NOT_CASE),
        ({"uca_downs": 2, "downs": 1}, NOT_CASE),
        # Code 8 has no status, so an older item can still supply one.
        ({"uca_downs": 8, "downs": 1}, CASE),
        # Unknown stays unknown in ca_down_c, but down_ind takes an older item.
        ({"ca_down": "U", "uca_downs": 1}, ("U", 1)),
        ({"ca_down": "U", "uca_downs": 2}, ("U", 0)),
        ({"ca_down": "U", "uca_downs": 9}, UNKNOWN),
        ({"ca_down": "U", "downs": 1, "uca_downs": 2}, ("U", 1)),
        ({"ca_down": "U", "downs": 2, "uca_downs": 1}, ("U", 0)),
        ({}, ABSENT),
    ],
)
def test_recorded_status_source_order(derive, row, expected):
    assert (derive([row], "ca_down_c")[0], derive([row], "down_ind")[0]) == expected


@pytest.mark.parametrize(
    ("origin", "race", "column"),
    [
        (0, 1, "nhw"),
        (0, 2, "nhb"),
        (0, 3, "ai_an"),
        (0, 4, "as_pi"),
        (1, 1, "his"),
        (0, 15, "total"),
        (9, 1, "total"),
    ],
)
def test_case_weight_by_maternal_group(derive, origin, race, column):
    group = {"mhisp_r": origin, "mrace15": race}
    rows = [
        {"dob_yy": year, "ca_down": status, **group}
        for year, status in ((1990, "C"), (2020, "P"), (2020, "N"), (2020, "U"))
    ]
    weight = WEIGHTS[column]
    # Births without a recorded case weigh nothing, unknown status included.
    assert derive(rows, "ds_case_weight") == [weight, weight + 1, 0, 0]


def test_year_and_probabilities(derive):
    rows = [
        {"datayear": 1990, "dmage": 34},
        {"dob_yy": 2020, "mager": 35},
        # A year without reference rows keeps the age risk and nothing else.
        {"dob_yy": 2025, "mager": 35, "ca_down": "C"},
    ]
    assert derive(rows, "year") == [1990, 2020, 2025]
    assert derive(rows, "p_ds_lb_wt") == [0.001, 0.002, None]
    assert derive(rows, "p_ds_lb_wt_mage") == [0.0005, 0.006, None]
    assert derive(rows, "ds_case_weight") == [0, 0, None]
    risks = [get_ds_lb_nt_probability(age) for age in (34, 35, 35)]
    assert derive(rows, "p_ds_lb_nt") == pytest.approx(risks)
    reduced = derive(rows, "p_ds_lb_nt_reduc")
    assert reduced[:2] == pytest.approx([risks[0] * 0.75, risks[1] * 0.5])
    assert reduced[2] is None
