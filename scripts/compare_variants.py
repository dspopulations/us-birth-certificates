"""Compare validation metrics across model runs.

Reads ``metrics.json`` from each run directory, prints one row per run and
writes the table to ``comparison.csv`` in the current directory or to
``--output``. Each run scores one validation split, so a small difference
between two runs can be chance.

Examples
--------
    # Compare runs by directory
    python scripts/compare_variants.py \\
        output/fit_model_reporting/20260418-120000 \\
        output/fit_model_reporting/20260418-130000

    # Or by model id, taking each model's most recent run
    python scripts/compare_variants.py --by-model-id usbc10_m0 usbc10_m1 usbc10_m2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from dspopulations_us_birth_certificates.file_io import write_csv
from dspopulations_us_birth_certificates.paths import resolve_output_root

METRIC_COLUMNS: tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "log_loss",
    "brier_score",
    "mean_predicted_prob",
    "best_iteration",
    "n_valid",
    "n_positive_valid",
)


def _latest_run_for_model(output_root: Path, model_id: str) -> Path | None:
    """Return the finished run of ``model_id`` with the newest metrics file.

    Searches the timestamped directories that ``fit_model.py`` creates under
    ``output_root``. A run saved elsewhere with ``--output-dir`` is not found.
    """
    runs = [
        config_path.parent
        for config_path in output_root.glob("fit_model*/*/config.json")
        if (config_path.parent / "metrics.json").is_file()
        and json.loads(config_path.read_text(encoding="utf-8")).get("model_id")
        == model_id
    ]
    return max(
        runs, key=lambda run: (run / "metrics.json").stat().st_mtime, default=None
    )


def _read_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config.json"
    manifest_path = run_dir / "manifest.json"
    row: dict = {"run_dir": str(run_dir)}
    if metrics_path.is_file():
        row.update(json.loads(metrics_path.read_text()))
    else:
        print(f"Warning: no metrics.json in {run_dir}", file=sys.stderr)
    if config_path.is_file():
        cfg = json.loads(config_path.read_text())
        row["model_id"] = cfg.get("model_id")
        row["year_range"] = cfg.get("year_range")
        row["n_features"] = len(cfg.get("numeric_features", [])) + len(
            cfg.get("categorical_features", [])
        )
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        git = manifest.get("git", {}) or {}
        row["git_sha"] = git.get("sha", "")[:8] if git.get("sha") else ""
        row["git_dirty"] = git.get("dirty")
    return row


def compare_runs(run_dirs: list[Path]) -> pd.DataFrame:
    rows = [_read_run(d) for d in run_dirs]
    df = pd.DataFrame(rows)

    priority = ["run_dir", "model_id", "n_features", "year_range", "git_sha"]
    priority += [c for c in METRIC_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in priority]
    df = df[[c for c in priority if c in df.columns] + extras]
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Run directories to compare.",
    )
    p.add_argument(
        "--by-model-id",
        nargs="+",
        default=None,
        help=(
            "Instead of explicit run dirs, pick the most recent fit_model.py "
            "run for each model id under the output root."
        ),
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Root of the fit_model runs (default: DSPOP_OUTPUT_ROOT or output/).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("comparison.csv"),
        help="Destination CSV.",
    )
    ns = p.parse_args(argv)
    ns.output_root = resolve_output_root(ns.output_root)
    return ns


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)

    if ns.by_model_id:
        print(f"Discovering model runs under {ns.output_root}")
        run_dirs: list[Path] = []
        for model_id in ns.by_model_id:
            run = _latest_run_for_model(ns.output_root, model_id)
            if run is None:
                print(
                    f"No runs found for model_id={model_id!r} under {ns.output_root}",
                    file=sys.stderr,
                )
                return 1
            run_dirs.append(run)
    else:
        run_dirs = list(ns.run_dirs)

    if not run_dirs:
        print(
            "No run directories supplied. Pass paths or use --by-model-id.",
            file=sys.stderr,
        )
        return 1

    df = compare_runs(run_dirs)
    write_csv(df, ns.output)
    print(df.to_string(index=False))
    print(f"\nWritten to {ns.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
