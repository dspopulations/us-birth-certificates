"""End-to-end test for ``scripts/render_selection_diagnostics.py``.

Saves the shared tiny fit as a run directory and calls the script's ``main``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import pytest

from .script_loading import load_script

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def fit_dir(tiny_selection_fit, tmp_path_factory) -> Path:
    cells, idata = tiny_selection_fit
    out = tmp_path_factory.mktemp("selection_fit")
    idata.to_netcdf(str(out / "idata.nc"))
    cells.to_parquet(out / "cells.parquet", index=False)
    return out


def test_cli_renders_all_figures(fit_dir: Path, tmp_path: Path) -> None:
    mod = load_script("render_selection_diagnostics")
    out_dir = tmp_path / "out"
    exit_code = mod.main(
        [
            "--idata",
            str(fit_dir / "idata.nc"),
            "--cells",
            str(fit_dir / "cells.parquet"),
            "--out-dir",
            str(out_dir),
            "--strata",
            "year_idx",
            "race_idx",
        ]
    )
    assert exit_code == 0

    plots = out_dir / "plots"
    tables = out_dir / "tables"
    expected = {
        "identifiability",
        "s_anchor_shrinkage",
        "eta_term_year_trajectory",
        "cchd_consistency",
        "age_curve",
        "ppc_year_idx",
        "ppc_race_idx",
    }
    for stem in expected:
        assert (plots / f"{stem}.png").is_file(), f"missing {stem}.png"
        assert (plots / f"{stem}.svg").is_file(), f"missing {stem}.svg"

    # The non-PPC diagnostics all produce a CSV companion.
    for stem in (
        "identifiability",
        "s_anchor_shrinkage",
        "eta_term_year_trajectory",
        "cchd_consistency",
        "age_curve",
    ):
        csv = tables / f"{stem}.csv"
        assert csv.is_file(), f"missing {stem}.csv"
        assert len(pd.read_csv(csv)) >= 1

    # The fit has no summary, so the script writes one, without per-cell rows.
    summary = pd.read_csv(out_dir / "summary.csv", index_col=0)
    assert {"hdi89_lb", "hdi89_ub"}.issubset(summary.columns)
    assert "eta_term_int" in summary.index
    assert not summary.index.str.startswith("p_recorded").any()


def test_convergence_comes_from_the_rendered_fit(fit_dir: Path, tmp_path: Path) -> None:
    """A summary left in the output directory by another fit is not used."""
    mod = load_script("render_selection_diagnostics")
    out_dir = tmp_path / "shared"
    out_dir.mkdir()
    stale = pd.DataFrame(
        {
            "hdi89_lb": [0.0],
            "hdi89_ub": [1.0],
            "r_hat": [1.0],
            "ess_bulk": [9999.0],
            "ess_tail": [9999.0],
        },
        index=["another_fit"],
    )
    stale.to_csv(out_dir / "summary.csv")
    arguments = ["--fit-dir", str(fit_dir), "--out-dir", str(out_dir)]
    assert mod.main([*arguments, "--strata", "year_idx"]) == 0
    summary = pd.read_csv(out_dir / "summary.csv", index_col=0)
    assert "another_fit" not in summary.index
    assert "eta_term_int" in summary.index


def test_summary_interval_cache_check() -> None:
    mod = load_script("render_selection_diagnostics")
    assert mod._summary_has_interval(
        pd.DataFrame(columns=["mean", "hdi89_lb", "hdi89_ub"]),
        0.89,
    )
    assert not mod._summary_has_interval(
        pd.DataFrame(columns=["mean", "hdi94_lb", "hdi94_ub"]),
        0.89,
    )


def test_cli_rejects_missing_paths(tmp_path: Path) -> None:
    mod = load_script("render_selection_diagnostics")
    with pytest.raises(SystemExit):
        mod.main(
            [
                "--idata",
                str(tmp_path / "missing.nc"),
                "--cells",
                str(tmp_path / "missing.parquet"),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def test_cli_ignores_malformed_config(tmp_path: Path) -> None:
    mod = load_script("render_selection_diagnostics")
    config_path = tmp_path / "config.json"
    config_path.write_text("{not valid json", encoding="utf-8")

    assert mod._load_config(config_path) == {}


def test_cli_fit_dir_discovery(fit_dir: Path, tmp_path: Path) -> None:
    mod = load_script("render_selection_diagnostics")
    exit_code = mod.main(
        [
            "--fit-dir",
            str(fit_dir),
            "--out-dir",
            str(tmp_path / "out2"),
            "--strata",
            "year_idx",
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "out2" / "plots" / "identifiability.png").is_file()
