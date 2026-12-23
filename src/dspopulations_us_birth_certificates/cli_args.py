"""Argument types shared by the command-line scripts."""

from __future__ import annotations

import argparse
import re


def year_range(value: str) -> tuple[int, int]:
    """Parse ``YYYY-YYYY`` into two ascending years, both inclusive.

    Raises ``argparse.ArgumentTypeError``, so argparse prints a usage message
    and exits with status 2 instead of a traceback.
    """
    match = re.fullmatch(r"(\d{4})-(\d{4})", value.strip())
    if match is None:
        raise argparse.ArgumentTypeError(f"use YYYY-YYYY, not {value!r}")
    first, last = int(match[1]), int(match[2])
    if first > last:
        raise argparse.ArgumentTypeError(
            f"the first year must not exceed the last, in {value!r}"
        )
    return first, last
