# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Persisted numerical validation for DSP fits, separate from fit completion."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from dse_research_utils.statistics.diagnostics import bfmi_per_chain

from dspopulations_us_birth_certificates.file_io import write_text_atomically
from dspopulations_us_birth_certificates.selection.diagnostics import (
    convergence_health,
    summary_table,
)

# Reported quantities of the DSP models, checked beside their free parameters.
DSP_FOCAL_NAMES: tuple[str, ...] = (
    "rho_year",
    "eta_year",
    "recording_s",
    "recording_s_year",
    "expected_ds_count_year",
    "expected_ds_count_total",
    "prevalence_year",
    "panel_loading_ds",
    "recording_s_panel_ratio",
    "recording_s_drift_ratio",
)

# Per-iteration flags that mark a trajectory stopped by the maximum tree depth
# before it turned back. The PyMC sampler writes the first and nutpie the
# second. Both are false when the trajectory turned back or diverged.
TREEDEPTH_FLAGS: tuple[str, ...] = ("reached_max_treedepth", "maxdepth_reached")


def _recorded_max_treedepth(stats) -> int | None:
    """Return the maximum tree depth that nutpie stores with its statistics.

    nutpie writes its settings as JSON in the ``inference_library_settings``
    attribute. The PyMC sampler records no depth, so this returns ``None``.
    """
    raw = getattr(stats, "attrs", {}).get("inference_library_settings")
    if not isinstance(raw, str):
        return None
    try:
        depth = json.loads(raw)["settings"]["maxdepth"]
    except ValueError, KeyError, TypeError:
        return None
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        return None
    return depth


def max_treedepth_hits(stats) -> dict:
    """Count iterations that reached the sampler's maximum tree depth.

    A sampler flag is used when present. Without one, an iteration counts when
    its leapfrog steps reach ``2**max_depth - 1``, the most a tree of that depth
    holds. That count is an upper bound: it also includes trajectories that
    used every step and then turned back at the last doubling.

    Returns ``max_treedepth_hits``, ``max_treedepth_source`` (the
    ``sample_stats`` field counted) and ``max_treedepth`` (the recorded limit).
    All three are ``None`` when nothing can be counted.
    """
    depth = _recorded_max_treedepth(stats) if stats is not None else None
    hits = source = None
    if stats is not None:
        flag = next((name for name in TREEDEPTH_FLAGS if name in stats), None)
        if flag is not None:
            hits, source = int(stats[flag].sum()), flag
        elif "n_steps" in stats and depth is not None:
            hits = int((stats["n_steps"] >= 2**depth - 1).sum())
            source = "n_steps"
    return {
        "max_treedepth_hits": hits,
        "max_treedepth_source": source,
        "max_treedepth": depth,
    }


def validate_fit(
    idata,
    model,
    *,
    margin_tolerance: float = 1e-9,
    focal_names: Sequence[str] = DSP_FOCAL_NAMES,
):
    """Check every free parameter, reported quantities and sampler diagnostics.

    A pass is numerical validation only. It does not validate identification or
    external-data assumptions. Undefined diagnostics are exempted only for
    known deterministic constants, never for free parameters. Iterations that
    reach the maximum tree depth give a warning, not a failure.

    ``focal_names`` lists the reported quantities to check. It defaults to the
    DSP outputs. A model outside the DSP registry passes its own names.
    """
    free = [variable.name for variable in model.free_RVs]
    focal = [name for name in focal_names if name in idata.posterior]
    missing = set(free) - set(idata.posterior)
    if missing:
        raise ValueError(f"posterior missing free parameters: {sorted(missing)}")
    names = tuple(dict.fromkeys(free + focal))
    constants = tuple(
        name
        for name in focal
        if name not in free and np.ptp(idata.posterior[name].values) == 0
    )
    summary = summary_table(idata, var_names=names)
    health = convergence_health(summary, constant_names=constants)
    failures = []
    if not health["all_ok"]:
        failures.append(
            "R-hat, effective sample size or finite-diagnostic check failed"
        )
    posterior_finite = all(
        np.isfinite(idata.posterior[name].values).all() for name in names
    )
    if not posterior_finite:
        failures.append("posterior contains non-finite values")
    stats = getattr(idata, "sample_stats", None)
    divergences = None
    bfmi = []
    if stats is None or "diverging" not in stats:
        failures.append("divergence diagnostics unavailable")
    else:
        divergences = int(stats["diverging"].sum())
        if divergences:
            failures.append("divergent transitions after warmup")
    energy_values = bfmi_per_chain(idata)
    if energy_values:
        bfmi = energy_values
        if not np.all(np.isfinite(bfmi)) or np.any(np.asarray(bfmi) < 0.3):
            failures.append("energy diagnostic BFMI below 0.3 or undefined")
    else:
        failures.append("energy diagnostic unavailable")
    depth = max_treedepth_hits(stats)
    margin_error = 0.0
    if "rho_year_margin_error" in idata.posterior:
        margin_error = float(
            np.max(np.abs(idata.posterior["rho_year_margin_error"].values))
        )
        if not np.isfinite(margin_error) or margin_error > margin_tolerance:
            failures.append(
                "age-specific reduction does not preserve the national margin"
            )
    if "p_ds_lb_overshoot" in idata.posterior:
        overshoot = float(idata.posterior["p_ds_lb_overshoot"].max())
        if not np.isfinite(overshoot) or overshoot > 1e-9:
            failures.append("probability clipping/barrier active in posterior draws")
    return summary, {
        "status": "passed" if not failures else "failed",
        "scope": "numerical_only_not_scientific_validation",
        "failures": failures,
        "convergence": health,
        "checked_variables": list(names),
        "constant_exemptions": list(constants),
        "divergences": divergences,
        "bfmi": bfmi,
        **depth,
        "warnings": ["maximum tree depth reached; inspect efficiency"]
        if depth["max_treedepth_hits"]
        else [],
        "max_margin_error": margin_error,
    }


def validate_or_record_failure(
    idata,
    model,
    *,
    focal_names: Sequence[str] = DSP_FOCAL_NAMES,
) -> tuple[pd.DataFrame | None, dict]:
    """Run :func:`validate_fit`, or return a failed status if it raises.

    A finished fit can take hours, so no fault in the checks may lose it. The
    summary is ``None`` when the checks did not finish. Callers save the
    artefacts before the status, so an interrupted save is never marked passed.
    """
    try:
        return validate_fit(idata, model, focal_names=focal_names)
    except Exception as exc:
        return None, {
            "status": "failed",
            "scope": "diagnostics_unavailable",
            "failures": [f"{type(exc).__name__}: {exc}"],
        }


def write_validation(directory: Path, result: dict) -> None:
    """Write a stable status that remains visible when a report is regenerated."""

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    directory.mkdir(parents=True, exist_ok=True)
    write_text_atomically(
        directory / "validation.json",
        json.dumps(clean(result), indent=2, allow_nan=False),
        encoding="utf-8",
    )
