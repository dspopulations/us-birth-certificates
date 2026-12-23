"""Parse explicit year selections for import and optional export commands."""

import argparse
import re

# The span of config/natality/sources.json. A test compares the two.
FIRST_YEAR, LAST_YEAR = 1989, 2025


def parse_years(value: str) -> list[int]:
    years = set()
    for part in value.split(","):
        match = re.fullmatch(r"\s*(\d{4})(?:-(\d{4}))?\s*", part)
        if not match:
            raise argparse.ArgumentTypeError(
                f"Use years such as {FIRST_YEAR}-{LAST_YEAR} or 1989,2003,2025"
            )
        first, last = int(match[1]), int(match[2] or match[1])
        if not FIRST_YEAR <= first <= last <= LAST_YEAR:
            raise argparse.ArgumentTypeError(
                f"Years must be in ascending ranges within {FIRST_YEAR}-{LAST_YEAR}"
            )
        years.update(range(first, last + 1))
    return sorted(years)
