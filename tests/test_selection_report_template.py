"""The selection report shows its text for each kind of run."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import IPython.display
import numpy as np
import pandas as pd
import pytest
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "docs/models/selection/index.qmd"


def _chunks(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return re.findall(r"^```\{python\}\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize(
    "path",
    sorted((REPO_ROOT / "docs").rglob("*.qmd")),
    ids=lambda path: path.relative_to(REPO_ROOT).as_posix(),
)
def test_no_output_is_lost_inside_a_branch(path: Path) -> None:
    """A notebook shows a bare value only when it is the last line of the cell."""
    lost = []
    for chunk in _chunks(path):
        tree = ast.parse(chunk)
        top_level = set(map(id, tree.body))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and id(node) not in top_level
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"Markdown", "Image", "HTML"}
            ):
                lost.append(ast.unparse(node))
    assert lost == []


@pytest.fixture
def run_report(tmp_path, monkeypatch):
    """Run the report's code in a small run directory and return its Markdown."""
    monkeypatch.chdir(tmp_path)
    Path("config.json").write_text(
        json.dumps({"variant": "C", "spec": "full", "year_range": [2018, 2020]})
    )
    Path("run_config.json").write_text(
        json.dumps(
            {
                "name": "dev",
                "nuts_sampler": "nutpie",
                "chains": 2,
                "draws": 5,
                "tune": 5,
                "target_accept": 0.9,
            }
        )
    )
    pd.DataFrame({"N_cell": [1_000, 2_000], "R_cell": [10, 20]}).to_parquet(
        "cells.parquet"
    )
    draws = xr.Dataset(
        {"p_ds_lb": (("chain", "draw", "cell"), np.full((2, 5, 2), 0.001))}
    )

    def run(*, group: str = "posterior", validation: dict | None = None) -> str:
        xr.DataTree.from_dict({group: draws}).to_netcdf("idata.nc")
        if validation is not None:
            Path("validation.json").write_text(json.dumps(validation))
        shown = []
        monkeypatch.setattr(IPython.display, "display", shown.append)
        namespace: dict = {}
        for chunk in _chunks(TEMPLATE):
            # Like a notebook, show the value of an expression on the last line.
            body = ast.parse(chunk).body
            last = body[-1]
            if isinstance(last, ast.Expr):
                body[-1] = ast.Assign([ast.Name("_", ast.Store())], last.value)
            tree = ast.fix_missing_locations(ast.Module(body, []))
            exec(compile(tree, str(TEMPLATE), "exec"), namespace)
            if isinstance(last, ast.Expr) and namespace["_"] is not None:
                shown.append(namespace["_"])
        return "\n".join(
            item.data if isinstance(item, IPython.display.Markdown) else str(item)
            for item in shown
        )

    return run


def test_report_shows_convergence_and_status(run_report) -> None:
    text = run_report(
        validation={
            "status": "passed",
            "failures": [],
            "convergence": {"max_rhat": 1.0042, "min_ess": 812.4},
            "divergences": 0,
        }
    )
    assert "Numerical validation passed" in text
    assert "**max R̂**: 1.0042" in text
    assert "**min ESS**: 812" in text
    assert "**divergences**: 0" in text
    assert "Expected true DS livebirth total" in text


def test_report_shows_why_a_fit_failed(run_report) -> None:
    text = run_report(
        validation={
            "status": "failed",
            "failures": ["divergent transitions after warmup"],
            "convergence": {"max_rhat": None, "min_ess": 12.0},
            "divergences": 3,
        }
    )
    assert "UNVALIDATED FIT" in text
    assert "- divergent transitions after warmup" in text
    assert "**max R̂**: undefined" in text


def test_report_reads_an_old_summary_without_a_validation_record(run_report) -> None:
    pd.DataFrame(
        {"r_hat": [1.0, 1.02], "ess_bulk": [900.0, 500.0], "ess_tail": [450.0, 700.0]},
        index=["a", "b"],
    ).to_csv("summary.csv")
    text = run_report()
    assert "UNVALIDATED FIT" in text
    assert "**max R̂**: 1.0200" in text
    assert "**min ESS**: 450" in text


def test_report_of_a_prior_only_run_claims_no_estimates(run_report) -> None:
    text = run_report(group="prior", validation={"status": "prior_only"})
    assert "PRIOR-ONLY RUN" in text
    assert "There is no posterior to check" in text
    assert "There is no posterior total" in text
    assert "Expected true DS livebirth total" not in text
