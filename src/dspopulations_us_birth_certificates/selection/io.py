"""Artefact persistence for selection-model fits."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from dse_research_utils.metadata.provenance import sha256_file

from dspopulations_us_birth_certificates import cli_output
from dspopulations_us_birth_certificates.file_io import write_csv, write_json
from dspopulations_us_birth_certificates.paths import resolve_output_root
from dspopulations_us_birth_certificates.provenance import (
    code_hashes,
    file_hashes,
    portable_path,
    run_facts,
)
from dspopulations_us_birth_certificates.selection.config import FitContext
from dspopulations_us_birth_certificates.selection.run_summaries import (
    read_json_object,
    validation_status,
)

MANIFEST_PACKAGES = (
    "pymc",
    "pytensor",
    "nutpie",
    "arviz",
    "numpy",
    "scipy",
    "dse-research-utils",
)


def save_artefacts(context: FitContext, output_dir: Path) -> None:
    """Write InferenceData, configs, and the aggregated cell frame.

    Layout::

        output_dir/
            idata.nc
            cells.parquet
            config.json
            run_config.json
            manifest.json

    The JSON files are replaced atomically, so a reader picking up a run
    directory never sees a truncated config or manifest. ``idata.nc`` and
    ``cells.parquet`` are written by their own libraries. The manifest is
    written last. It holds hashes of the cells and the two configs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if context.idata is not None:
        context.idata.to_netcdf(str(output_dir / "idata.nc"))

    if context.cells is not None:
        context.cells.to_parquet(output_dir / "cells.parquet", index=False)

    write_json(context.config.to_dict(), output_dir / "config.json")
    write_json(asdict(context.run_config), output_dir / "run_config.json")
    write_json(fit_manifest(context, output_dir), output_dir / "manifest.json")


def fit_manifest(context: FitContext, output_dir: Path) -> dict:
    """Fingerprint actual likelihood inputs and code, without publishing records."""
    config = context.config.to_dict()
    inputs = [
        source
        for source in (
            config.get("priors", {}).get("reduction_source"),
            (config.get("surveillance_anchor") or {}).get("source"),
            (config.get("anomaly_panel") or {}).get("conditions_source"),
        )
        if source and Path(source).is_file()
    ]
    facts = run_facts(MANIFEST_PACKAGES)
    attrs = getattr(context.idata, "attrs", {})
    return {
        "schema_version": 2,
        "output_dir": portable_path(output_dir),
        "code_revision": facts["git_commit"],
        "worktree_dirty": facts["git_dirty"],
        "python": facts["python"],
        "platform": facts["platform"],
        "packages": facts["packages"],
        "actual_sampler": attrs.get("dsp_actual_sampler", "unavailable"),
        "prior_sampling": {
            k: v for k, v in attrs.items() if k.startswith("dsp_prior_")
        },
        "artefact_sha256": {
            name: sha256_file(output_dir / name)
            for name in ("cells.parquet", "config.json", "run_config.json")
            if (output_dir / name).is_file()
        },
        # The running script is a loaded module, so its hash is in this list.
        "source_sha256": code_hashes(__file__),
        "input_sha256": file_hashes(inputs),
        "lockfile_sha256": facts["lockfile_sha256"],
        "validation_file": "validation.json",
        "validation_status": context.metrics.get("validation_status", "not_validated"),
    }


def save_summary(summary: Any, output_dir: Path, *, name: str = "summary.csv") -> None:
    """Write an ``az.summary`` DataFrame to CSV, index included, atomically."""
    write_csv(summary, output_dir / name, index=True)


def latest_fit_dir(
    variant: str,
    *,
    spec: str = "full",
    root: Path | str | None = None,
    require_validated: bool = False,
) -> Path:
    """Return the most recently sampled usable fit dir for ``variant``/``spec``.

    Looks under ``<root>/<variant>/<spec>/*`` for run directories written by
    ``scripts/fit_selection_model.py``. An explicit ``root`` is the selection
    directory itself; otherwise use ``selection/`` under DSPOP_OUTPUT_ROOT
    or the local ``output/`` default.

    A usable run has an ``idata.nc`` and a saved validation status of
    "passed". Prior-only, failed and unfinished runs have another status. Fits
    from before the status existed have none. They are used with a warning, or
    left out when ``require_validated`` is True.

    The age of a run is that of its ``idata.nc``. A later plot, summary or
    report changes the directory time but not the draws.

    Raises:
        FileNotFoundError: if no usable fit dir exists.
    """
    selection_root = (
        Path(root) if root is not None else resolve_output_root() / "selection"
    )
    parent = selection_root / variant / spec
    accepted = {"passed"} if require_validated else {"passed", "missing"}
    usable = [
        path
        for path in parent.glob("*/idata.nc")
        if validation_status(path.parent) in accepted
    ]
    if not usable:
        raise FileNotFoundError(
            f"No usable fit found under {parent}. A fit needs an idata.nc and, "
            "if it has a validation.json, the status 'passed'."
        )
    latest = max(usable, key=lambda path: path.stat().st_mtime).parent
    if validation_status(latest) == "missing":
        profile = read_json_object(latest / "run_config.json").get("name", "unknown")
        cli_output.warning(
            f"{latest} has no validation record (profile: {profile}). "
            "Check its convergence before you use its results."
        )
    return latest
