# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Missing fits remain visible, while corrupt required files stop rendering."""

import ast
import re
from pathlib import Path

import pandas as pd
import pytest

REPORT = Path(__file__).resolve().parents[1] / "docs/models/usbc10/index.qmd"


def cells():
    return re.findall(r"```\{python\}[^\n]*\n(.*?)```", REPORT.read_text(), re.S)


def setup_cell():
    return cells()[0]


def labelled_cell(label):
    return next(cell for cell in cells() if f"#| label: {label}\n" in cell)


def test_missing_files_keep_pending_messages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(setup_cell(), namespace)
    assert namespace["config"] == {"model_id": "<not yet rendered from a run>"}
    assert namespace["metrics"] == {}
    assert namespace["load_table"](Path("missing.csv")) == "missing.csv not present."


@pytest.mark.parametrize(
    "contents", ["", "{broken", '{"r_hat": NaN}', '{"r_hat": 1e999}']
)
def test_corrupt_json_stops_the_report(tmp_path, monkeypatch, contents):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(contents)
    with pytest.raises(ValueError, match="required JSON artefact"):
        exec(setup_cell(), {})


def test_present_csv_is_parsed_and_empty_document_is_invalid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(setup_cell(), namespace)
    source = Path("table.csv")
    source.write_text("value\n1\n")
    pd.testing.assert_frame_equal(
        namespace["load_table"](source), pd.DataFrame({"value": [1]})
    )
    source.write_text("")
    with pytest.raises(ValueError, match="required CSV artefact"):
        namespace["load_table"](source)


def test_report_shows_only_the_plots_that_a_run_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    exec(labelled_cell("plots"), {"Path": Path})
    assert capsys.readouterr().out == "This run saved no plots.\n"

    (tmp_path / "plots").mkdir()
    for name in ("roc_curve.png", "shap_bar.png", "shap_bar.svg"):
        (tmp_path / "plots" / name).touch()
    exec(labelled_cell("plots"), {"Path": Path})
    shown = capsys.readouterr().out
    assert re.findall(r"!\[\]\((.*?)\)", shown) == [
        "plots/roc_curve.png",
        "plots/shap_bar.png",
    ]
    assert re.findall(r"^## (.*)$", shown, re.M) == ["ROC curve", "SHAP bar"]


@pytest.mark.parametrize("label", ["config-summary", "metrics-table", "environment"])
def test_table_cells_end_with_the_value_to_display(tmp_path, monkeypatch, label):
    """Jupyter shows the last expression of a cell, but not one inside ``if``."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "metrics.json").write_text('{"average_precision": 0.03}')
    namespace = {}
    exec(setup_cell(), namespace)
    body = ast.parse(labelled_cell(label)).body
    assert isinstance(body[-1], ast.Expr)
    exec(compile(ast.Module(body[:-1], []), label, "exec"), namespace)
    shown = eval(compile(ast.Expression(body[-1].value), label, "eval"), namespace)
    assert isinstance(shown, pd.DataFrame)


def test_required_readers_preserve_absence_and_index_policy(tmp_path):
    from dspopulations_us_birth_certificates.report_readers import (
        read_csv_artefact,
        read_json_artefact,
    )

    absent = tmp_path / "absent.json"
    with pytest.raises(FileNotFoundError):
        read_json_artefact(absent)
    assert read_json_artefact(absent, missing=None) is None
    present = tmp_path / "present.json"
    present.write_text("null")
    assert read_json_artefact(present, missing={"pending": True}) is None
    table = tmp_path / "summary.csv"
    table.write_text("variable,mean\na,1.0\n")
    assert read_csv_artefact(table, index_col=0).index.tolist() == ["a"]
