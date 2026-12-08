# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib
import sys
from pathlib import Path

import pytest


def test_replaced_counts_do_not_publish_results(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    comparison = importlib.import_module("analyse_santoro_comparison")
    monkeypatch.chdir(root)
    counts = tmp_path / "counts.csv"
    original = root / "notes/data/20261208-santoro-comparison/resident_counts.csv"
    counts.write_bytes(original.read_bytes())
    output = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare", "--counts-csv", str(counts), "--output-dir", str(output)],
    )

    def replace_counts(history, trends, run):
        replacement = tmp_path / "replacement.csv"
        replacement.write_bytes(counts.read_bytes().replace(b"1989", b"1990", 1))
        replacement.replace(counts)

    monkeypatch.setattr(comparison, "figures", replace_counts)
    with pytest.raises(RuntimeError, match="File changed during analysis"):
        comparison.main()
    assert not output.exists()
