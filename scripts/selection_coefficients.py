"""Report demographic coefficients from a saved selection fit.

For each available detection, termination and recording coefficient, prints its
prior centre and SD, posterior mean and 89% equal-tail interval. A moved flag means the
prior centre is outside that interval. It does not by itself establish a causal
effect, identification or which evidence source caused the shift.

Detection and termination act through a product. Recording uses an externally
derived race-by-year surface, with an education residual. ``s_race`` is the mean of
that surface over the fitted years, so it is a level on the logit scale and not an
offset. Its prior is the same mean of the saved prior surface. Inspect the saved
prior configuration and diagnostic tables before interpreting a coefficient.

Usage:
    uv run python scripts/selection_coefficients.py [FIT_DIR]
    uv run python scripts/selection_coefficients.py --variant B

AI-assisted documentation revision by Codex (GPT-6).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from dse_research_utils.environment import setup

from dspopulations_us_birth_certificates.intervals import equal_tail_interval
from dspopulations_us_birth_certificates.selection import (
    EDU_LEVELS,
    PAYER_LEVELS,
    RACE_LEVELS,
    latest_fit_dir,
)
from dspopulations_us_birth_certificates.selection.model import year_slice_for_anchor

# (heading, [(posterior var name, level labels)])
STAGES = [
    (
        "DETECTION  eta_detect_*  (screening reach under supplied priors)",
        [
            ("eta_detect_race", RACE_LEVELS),
            ("eta_detect_edu", EDU_LEVELS),
            ("eta_detect_payer", PAYER_LEVELS),
        ],
    ),
    (
        "TERMINATION  eta_term_*  (conditional termination offsets)",
        [
            ("eta_term_race", RACE_LEVELS),
            ("eta_term_edu", EDU_LEVELS),
        ],
    ),
    (
        "RECORDING  s_*  (race: mean level of the anchor surface; education: offsets)",
        [
            ("s_race", RACE_LEVELS),
            ("s_edu", EDU_LEVELS),
        ],
    ),
]


def prior_of(
    name: str, priors: dict, start_year: int, n_year: int
) -> tuple[np.ndarray, np.ndarray]:
    """Prior centre and SD of each level of a saved coefficient."""
    if name == "s_race":
        years = year_slice_for_anchor(start_year, n_year)
        mean = np.asarray(priors["s_race_year_logit"], float)[:, years]
        sigma = np.asarray(priors["s_race_year_sigma"], float)[:, years]
        return mean.mean(axis=1), np.sqrt((sigma**2).sum(axis=1)) / n_year
    mean = np.asarray(priors[name], float)
    return mean, np.full(len(mean), float(priors[f"{name}_sigma"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fit_dir", nargs="?", default=None, help="explicit fit directory")
    ap.add_argument(
        "--variant", default="C", help="variant to auto-pick latest of (default C)"
    )
    ns = ap.parse_args(argv)

    setup.init_script()

    fit_dir = Path(ns.fit_dir) if ns.fit_dir else latest_fit_dir(ns.variant)
    print(f"fit: {fit_dir}\n")
    config = json.loads((fit_dir / "config.json").read_text(encoding="utf-8"))
    start_year = int(config["year_range"][0])

    pd.set_option("display.width", 240)
    with xr.open_dataset(fit_dir / "idata.nc", group="posterior") as post:
        for heading, coeffs in STAGES:
            print(f"=== {heading} ===")
            for name, levels in coeffs:
                if name not in post:  # a reduced specification leaves out a stage
                    continue
                arr = post[name].values.reshape(-1, len(levels))
                prior, prior_sd = prior_of(
                    name, config["priors"], start_year, post.sizes["year"]
                )
                mean = arr.mean(0)
                lo, hi = equal_tail_interval(arr, axis=0)
                moved = (prior < lo) | (prior > hi)
                tab = pd.DataFrame(
                    {
                        "level": levels,
                        "prior": prior,
                        "prior_sd": prior_sd,
                        "post_mean": mean,
                        "lo89": lo,
                        "hi89": hi,
                        "moved": ["yes" if m else "" for m in moved],
                    }
                )
                print(f"\n{name}")
                print(tab.to_string(index=False, float_format="{:+.2f}".format))
            print()

    print(
        "moved = prior centre lies outside the 89% equal-tail interval.\n"
        "Positive offsets increase that stage's probability relative to its reference.\n"
        "The screening/termination and recording/prevalence splits depend on priors "
        "and external evidence; these coefficient tables do not establish identification."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
