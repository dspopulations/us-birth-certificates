# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read saved fits for scenario tables, comparisons and fit discovery.

AI-assisted by Claude Code (Opus 5.5).

The drift scenarios and the sensitivity grids summarise fitted run
directories the same way: posterior draws by calendar year, equal-tailed
intervals and the validation record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def interval(draws: np.ndarray, prob: float) -> tuple[float, float, float]:
    """Mean and equal-tailed interval of the draws."""
    tail = (1 - prob) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return float(np.mean(draws)), float(lo), float(hi)


def year_draws(
    posterior: xr.Dataset, name: str, year: int, first_year: int
) -> np.ndarray:
    """Draws for a calendar year; fits index years from their first fitted year."""
    if name not in posterior:
        raise ValueError(f"Posterior has no {name}")
    values = posterior[name]
    index = year - first_year
    if index not in values.year.values:
        raise ValueError(f"{name} has no year {year}")
    return values.sel(year=index).values.ravel()


def first_fitted_year(run_dir: Path) -> int:
    """First fitted calendar year, from the run's ``config.json``."""
    config = json.loads((run_dir / "config.json").read_text())
    return int(config["year_range"][0])


def read_json_object(path: Path) -> dict[str, Any]:
    """The JSON object in ``path``, or an empty one if it cannot be read."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


def read_validation(run_dir: Path) -> dict[str, Any]:
    """The run's ``validation.json``, or a record marked missing or unreadable."""
    path = run_dir / "validation.json"
    if not path.exists():
        return {"status": "missing"}
    return read_json_object(path) or {"status": "unreadable"}


def validation_status(run_dir: Path) -> str:
    """The validation status of a run, or ``missing`` or ``unreadable``."""
    return str(read_validation(run_dir).get("status", "unreadable"))
