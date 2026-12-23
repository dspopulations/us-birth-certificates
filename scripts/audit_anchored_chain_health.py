"""Audit surveillance-anchored fits separately by chain.

AI-assisted documentation revision by Codex (GPT-6).

An August DSP009 fit put one chain in a high-prevalence, low-recording region
with inflated surveillance observation uncertainty. Later fits added a feasibility
barrier and fixed the observation scale by default. Those changes do not guarantee
adequate sampling in every configuration.

This audit checks chain-level prevalence, recording, anchor scales and boundary
behaviour. It complements the fit-time validation added in September. A pass
describes numerical checks under the model; it does not establish source accuracy.

Reads saved fits and writes anchored_chain_health.csv and, when any run is not
CLEAN, anchored_chain_detail.csv. It does not change the fitted posterior files.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import write_csv
from dspopulations_us_birth_certificates.paths import resolve_output_root

# eta is prevalence over the Morris no-reduction expectation. Values slightly
# above one are a real diagnostic rather than an error -- they mean the anchored
# prevalence exceeds the natural expectation -- so the code deliberately does not
# exclude them. The degenerate mode is nothing like slight: it reached eta of 39.
ETA_SUSPECT = 1.0
ETA_DEGENERATE = 1.5
# Chains in one mode agree on the recording level to a few hundredths of a
# percent in every healthy run inspected. A percent is already far outside that.
S_SPREAD_SUSPECT_PCT = 1.0
S_SPREAD_DEGENERATE_PCT = 10.0
# Share of a chain's draws that must sit above ETA_DEGENERATE before the chain is
# called degenerate rather than merely excursive.
DEGENERATE_DRAW_SHARE = 0.01


def _model_section(config: dict[str, Any]) -> dict[str, Any]:
    """Core-model config is stored either at the top level or under 'model'."""
    section = config.get("model", config)
    return section if isinstance(section, dict) else config


def find_anchored_runs(root: Path) -> list[Path]:
    """Return the directories under ``root`` that hold an anchored fit."""
    found: list[Path] = []
    for config_path in sorted(root.rglob("config.json")):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if _model_section(config).get("reduction_model") != "anchor":
            continue
        if (config_path.parent / "idata.nc").is_file():
            found.append(config_path.parent)
    return found


def audit_run(run_dir: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return a one-row verdict for ``run_dir`` and its per-chain detail."""
    import arviz as az

    idata = az.from_netcdf(run_dir / "idata.nc")
    posterior = idata.posterior
    section = _model_section(json.loads((run_dir / "config.json").read_text()))
    hyperpriors = (section.get("surveillance_anchor") or {}).get("hyperpriors", {})

    eta = np.asarray(posterior["eta_year"].values)  # (chain, draw, year)
    recording_s = np.asarray(posterior["recording_s"].values)  # (chain, draw)
    obs_sigma = np.asarray(posterior["anchor_obs_sigma"].values)
    if obs_sigma.ndim == 0:
        obs_sigma = np.full(recording_s.shape, float(obs_sigma))

    rows = []
    for chain in range(eta.shape[0]):
        eta_chain = eta[chain]
        rows.append(
            {
                "run": str(run_dir),
                "chain": chain,
                "recording_s_mean": float(recording_s[chain].mean()),
                "anchor_obs_sigma_mean": float(np.atleast_1d(obs_sigma[chain]).mean()),
                "eta_max": float(eta_chain.max()),
                "draw_share_eta_above_1": float(
                    (eta_chain > ETA_SUSPECT).any(axis=-1).mean()
                ),
                "draw_share_eta_above_1_5": float(
                    (eta_chain > ETA_DEGENERATE).any(axis=-1).mean()
                ),
            }
        )
    detail = pd.DataFrame(rows)

    chain_means = detail["recording_s_mean"].to_numpy()
    spread_pct = float((chain_means.max() / chain_means.min() - 1.0) * 100.0)
    worst_share = float(detail["draw_share_eta_above_1_5"].max())
    any_excursion = float(detail["draw_share_eta_above_1"].max()) > 0.0
    # Comparisons with NaN are false, so a chain with failed draws would look
    # clean. One chain agrees with itself, so it cannot show a second mode.
    complete = len(detail) > 1 and all(
        np.isfinite(draws).all() for draws in (eta, recording_s, obs_sigma)
    )

    if worst_share > DEGENERATE_DRAW_SHARE or spread_pct > S_SPREAD_DEGENERATE_PCT:
        verdict = "DEGENERATE"
    elif not complete:
        verdict = "INCOMPLETE"
    elif any_excursion or spread_pct > S_SPREAD_SUSPECT_PCT:
        verdict = "SUSPECT"
    else:
        verdict = "CLEAN"

    summary_path = run_dir / "summary.csv"
    max_rhat = min_ess = float("nan")
    if summary_path.is_file():
        summary = pd.read_csv(summary_path, index_col=0)
        if "r_hat" in summary:
            max_rhat = float(summary["r_hat"].max())
        if "ess_bulk" in summary:
            min_ess = float(summary["ess_bulk"].min())

    verdict_row = {
        "run": str(run_dir),
        "model_id": section.get("model_id"),
        "recording_drift": section.get("recording_drift") or "none",
        # The panel is a separate axis from the drift, so without this column a
        # DSP010 run is indistinguishable from DSP008 in the audit table -- and
        # what varies s after the last window is exactly what the factorial in
        # notes/20260804-dsp009-post-anchor-recording-drift.md turns on.
        "recording_panel": section.get("recording_panel") or "none",
        "obs_sigma_fixed": hyperpriors.get("obs_sigma_fixed"),
        "forecast_flat": bool(hyperpriors.get("forecast_flat") or False),
        "chains": int(eta.shape[0]),
        "draws": int(eta.shape[1]),
        "recording_s_spread_pct": round(spread_pct, 4),
        "worst_chain_eta_max": round(float(detail["eta_max"].max()), 4),
        "worst_chain_draw_share_eta_above_1_5": round(worst_share, 4),
        "max_rhat": None if np.isnan(max_rhat) else round(max_rhat, 4),
        "min_ess_bulk": None if np.isnan(min_ess) else round(min_ess),
        "verdict": verdict,
    }
    return verdict_row, detail


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help=(
            "Fit directories to audit (default: every anchored fit under "
            "DSPOP_OUTPUT_ROOT, or under output/ when that is unset)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for the audit CSVs (default: a new one in "
            "anchored_chain_audit under the same root)."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit non-zero unless every run is CLEAN. Finding no runs, or a named "
            "directory without a saved fit, also fails."
        ),
    )
    ns = parser.parse_args(argv)
    # A dated directory keeps the records of earlier audits.
    ns.output_dir = ns.output_dir or (
        resolve_output_root()
        / "anchored_chain_audit"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    return ns


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    init_script()

    run_dirs = ns.run_dirs or find_anchored_runs(resolve_output_root())
    verdicts, details = [], []
    skipped = 0
    for run_dir in run_dirs:
        if not (run_dir / "idata.nc").is_file():
            print(f"[skip] {run_dir}: no idata.nc")
            skipped += 1
            continue
        verdict, detail = audit_run(run_dir)
        verdicts.append(verdict)
        details.append(detail)

    if not verdicts:
        print("No anchored fits found. Nothing was audited.")
        return 1 if ns.strict else 0

    summary = pd.DataFrame(verdicts)
    detail = pd.concat(details, ignore_index=True)

    write_csv(summary, ns.output_dir / "anchored_chain_health.csv")
    detail_path = ns.output_dir / "anchored_chain_detail.csv"

    columns = [
        "model_id",
        "recording_drift",
        "recording_panel",
        "obs_sigma_fixed",
        "chains",
        "draws",
        "recording_s_spread_pct",
        "worst_chain_eta_max",
        "max_rhat",
        "verdict",
        "run",
    ]
    print(summary[columns].to_string(index=False))

    unclean = summary[summary["verdict"] != "CLEAN"]
    if not unclean.empty:
        write_csv(detail, detail_path)
        print("\nPer-chain detail for runs that are not CLEAN:")
        affected = detail[detail["run"].isin(unclean["run"])]
        print(affected.to_string(index=False))
        print(
            f"\n{len(unclean)} of {len(summary)} runs are not CLEAN. An INCOMPLETE "
            "verdict means that the run has missing or infinite draws, or only one "
            "chain, so the audit cannot clear it. A DEGENERATE "
            "verdict means at least one chain sat in the anchor-off mode; those "
            "draws must not be pooled into any reported quantity. Re-fit without "
            "--anchor-obs-sigma-estimated: a fixed observation SD is the default "
            "and closes the escape route."
        )
    else:
        # An earlier audit may have left the detail of runs that were not clean.
        detail_path.unlink(missing_ok=True)
        print(f"\nAll {len(summary)} audited runs are CLEAN.")

    # A short run can miss the mode entirely: the DSP009 fit that exposed it read
    # max R-hat 1.0111 at 1,500 draws and only became unmistakable at 4,000. So a
    # clean verdict on a short run is weak evidence, and saying so is the point.
    short = summary[(summary["verdict"] == "CLEAN") & (summary["draws"] < 4000)]
    if not short.empty:
        print(
            f"\nNote: {len(short)} clean run(s) have fewer than 4,000 draws per "
            "chain. The mode was invisible at 1,500 draws in the fit that first "
            "exposed it, so absence here is not evidence that the run's "
            "specification excludes it."
        )

    print(f"\nWrote {ns.output_dir}/anchored_chain_health.csv")
    return 1 if ns.strict and (skipped or not unclean.empty) else 0


if __name__ == "__main__":
    raise SystemExit(main())
