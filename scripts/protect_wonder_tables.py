# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Build the published CDC WONDER tables so that hidden counts stay hidden.

AI-assisted by Claude Code (Opus 5.6).
Run from the repository root.

CDC WONDER hides state counts from 1 to 9. Its terms bar publishing them:
https://wonder.cdc.gov/datause.html. This script reads the raw extracts from
``data/raw/wonder/``, which Git ignores, and writes two published tables:

- state totals over 2016-2024, withheld for every state with a hidden year;
- state counts for five race groups, merged from race by Hispanic origin.

It then tests all the published tables together. It fails, and writes nothing,
if any hidden count has fewer than ``MIN_VALUES`` possible values left. The
test prints how many counts fall at each level of protection, never a value.

Usage:
    uv run python scripts/protect_wonder_tables.py
    uv run python scripts/protect_wonder_tables.py --check
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import write_atomically
from dspopulations_us_birth_certificates.small_counts import (
    MIN_VALUES,
    NATIONAL_YEAR,
    STATE_POOLED,
    STATE_RACE_GROUPS,
    STATE_YEAR,
    check_published_tables,
    load_national_groups,
    merge_race_groups,
    withhold_pooled_totals,
)

RAW_DIR = Path("data/raw/wonder")
RAW_POOLED = "us-births-wonder-state-pooled-2016-2024.csv"
RAW_RACE = "us-births-wonder-state-race-pooled-2016-2024.csv"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--check", action="store_true", help="test the published tables only"
    )
    args = parser.parse_args(argv)
    init_script()

    national = pd.read_csv(NATIONAL_YEAR, dtype=str)
    state_year = pd.read_csv(STATE_YEAR, dtype=str)
    if args.check:
        pooled = pd.read_csv(STATE_POOLED, dtype=str)
        groups = pd.read_csv(STATE_RACE_GROUPS)
    else:
        raw_pooled = pd.read_csv(args.raw_dir / RAW_POOLED, dtype=str)
        raw_race = pd.read_csv(args.raw_dir / RAW_RACE, dtype=str)
        pooled = withhold_pooled_totals(raw_pooled, state_year)
        groups = merge_race_groups(raw_race)

    ranges = check_published_tables(
        national, state_year, pooled, groups, load_national_groups()
    )
    counts = ranges.value_counts(["measure", "table", "values"], sort=False)
    print("Hidden counts by the number of values still possible")
    print(counts.reset_index().to_string(index=False))
    print(f"\nEvery hidden count has at least {MIN_VALUES} possible values")

    if not args.check:
        for frame, path in ((pooled, STATE_POOLED), (groups, STATE_RACE_GROUPS)):
            write_atomically(
                path, lambda target, frame=frame: frame.to_csv(target, index=False)
            )
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
