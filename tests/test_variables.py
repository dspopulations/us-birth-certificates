"""The variable reference agrees with the reviewed CDC layouts."""

from __future__ import annotations

import ast
import inspect
import re

import pytest

from dspopulations_us_birth_certificates import variables
from dspopulations_us_birth_certificates.ingest.layouts import load_layout
from dspopulations_us_birth_certificates.ingest.years import FIRST_YEAR, LAST_YEAR
from dspopulations_us_birth_certificates.variables import IMPORTED_VARS


def _descriptions() -> dict[str, str]:
    """The string below each column name, which Python does not keep at run time."""
    tree = ast.parse(inspect.getsource(variables))
    members = next(node for node in tree.body if isinstance(node, ast.ClassDef)).body
    found = {}
    for member, following in zip(members, members[1:], strict=False):
        if (
            isinstance(member, ast.Assign)
            and isinstance(member.value, ast.Constant)
            and isinstance(member.value.value, str)
            and isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
        ):
            found[member.value.value] = " ".join(str(following.value.value).split())
    return found


def _ranges(years: list[int]) -> str:
    """Write 2004, 2006, 2007, 2008 as ``2004, 2006-2008``."""
    groups: list[list[int]] = []
    for year in years:
        if groups and year == groups[-1][-1] + 1:
            groups[-1].append(year)
        else:
            groups.append([year])
    return (
        ", ".join(
            str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"
            for group in groups
        )
        or "none"
    )


@pytest.fixture(scope="module")
def imported_years() -> dict[str, str]:
    years: dict[str, list[int]] = {name: [] for name in IMPORTED_VARS}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for field in load_layout(year).fields:
            if field["status"] == "present" and field["name"] in years:
                years[field["name"]].append(year)
    return {name: _ranges(present) for name, present in years.items()}


def test_described_years_match_the_layouts(imported_years):
    descriptions = _descriptions()
    described = {}
    for name in IMPORTED_VARS:
        match = re.search(r" Years: ([^.]+)\.$", descriptions[name])
        described[name] = match[1] if match else "not stated"
    assert described == imported_years
