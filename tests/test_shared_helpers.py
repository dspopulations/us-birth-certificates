"""Tests for the small helpers that scripts share."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates import file_io, provenance
from dspopulations_us_birth_certificates.cli_args import year_range
from dspopulations_us_birth_certificates.data_utils import check_identifier
from dspopulations_us_birth_certificates.selection.data import (
    AGE_BIN_EDGES,
    maternal_age_band_index,
)
from dspopulations_us_birth_certificates.selection.priors import AGE_LEVELS

from .script_loading import SCRIPTS, load_script


def test_year_range_returns_inclusive_bounds() -> None:
    assert year_range("2016-2024") == (2016, 2024)
    assert year_range(" 2020-2020 ") == (2020, 2020)


@pytest.mark.parametrize(
    "value", ["", "2016", "2024-2016", "16-24", "2016-2024-2025", "2016 to 2024"]
)
def test_year_range_rejects_other_text(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        year_range(value)


@pytest.mark.parametrize(
    "script",
    [
        "analyse_predicted",
        "audit_core_reduction_assumptions",
        "fit_core_reduction_model",
        "fit_selection_model",
        "run_dsp009_drift_scenarios",
    ],
)
def test_scripts_report_a_reversed_year_range_as_a_usage_error(
    script: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        load_script(script).parse_args(["--years", "2024-2016"])
    assert error.value.code == 2
    assert "must not exceed" in capsys.readouterr().err


def test_check_identifier_accepts_plain_names() -> None:
    assert check_identifier("p_ds_lb_pred_01") == "p_ds_lb_pred_01"


@pytest.mark.parametrize("name", ["", "1a", "a b", "a;drop", 'a"', "a\n", "a.b"])
def test_check_identifier_rejects_other_text(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid table name"):
        check_identifier(name, "table")


def test_maternal_age_bands_match_their_labels() -> None:
    ages = [12, 19, 20, 24, 25, 29, 30, 34, 35, 39, 40, 44, 45, 50]
    expected = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    np.testing.assert_array_equal(maternal_age_band_index(ages), expected)
    assert len(AGE_LEVELS) == len(AGE_BIN_EDGES) + 1


def test_maternal_age_band_rejects_a_missing_age() -> None:
    with pytest.raises(ValueError, match="finite"):
        maternal_age_band_index(np.array([30.0, np.nan]))


def test_write_csv_creates_the_parent_and_uses_newlines(tmp_path: Path) -> None:
    path = file_io.write_csv(pd.DataFrame({"a": [1, 2]}), tmp_path / "new" / "t.csv")
    assert path.read_bytes() == b"a\n1\n2\n"
    assert [p.name for p in path.parent.iterdir()] == ["t.csv"]


def test_a_failed_write_csv_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = file_io.write_csv(pd.DataFrame({"a": [1]}), tmp_path / "t.csv")

    def fail(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        file_io.write_csv(pd.DataFrame({"a": [2]}), path)
    assert path.read_text() == "a\n1\n"
    assert [p.name for p in tmp_path.iterdir()] == ["t.csv"]


def test_write_json_ends_with_a_newline_and_uses_the_default(tmp_path: Path) -> None:
    path = file_io.write_json(
        {"path": Path("a"), "name": "é"},
        tmp_path / "new" / "x.json",
        default=str,
        ensure_ascii=False,
    )
    text = path.read_text(encoding="utf-8")
    assert text.endswith("}\n")
    assert "é" in text
    assert json.loads(text) == {"path": "a", "name": "é"}


def test_portable_path_hides_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert provenance.portable_path(tmp_path / "x" / "a.csv") == "~/x/a.csv"
    script = provenance.REPO_ROOT / "scripts" / "fit_model.py"
    assert provenance.portable_path(script) == "scripts/fit_model.py"


def test_code_hashes_include_the_script_and_its_imports() -> None:
    script = SCRIPTS / "analyse_recorded_ds_trends.py"
    load_script(script.stem)
    hashes = provenance.code_hashes(script)
    assert "scripts/analyse_recorded_ds_trends.py" in hashes
    # The small-count rule decides which counts are published.
    assert "src/dspopulations_us_birth_certificates/small_counts.py" in hashes
    assert all(name.startswith(("src/", "scripts/")) for name in hashes)
    assert all(len(value) == 64 for value in hashes.values())


def test_file_hashes_use_portable_names() -> None:
    lockfile = provenance.REPO_ROOT / "uv.lock"
    assert list(provenance.file_hashes([lockfile])) == ["uv.lock"]


def test_code_hashes_ignore_modules_without_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = type(sys)("module_without_a_file")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert provenance.code_hashes(__file__)


def test_artefact_hashes_cover_nested_files_but_not_the_manifest(
    tmp_path: Path,
) -> None:
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "a.csv").write_text("a\n")
    (tmp_path / "manifest.json").write_text("{}")
    assert list(provenance.artefact_hashes(tmp_path)) == ["tables/a.csv"]


def test_run_facts_name_the_code_and_the_environment() -> None:
    facts = provenance.run_facts(["numpy", "no-such-distribution"])
    assert facts["packages"] == {
        "numpy": np.__version__,
        "no-such-distribution": None,
    }
    assert set(facts) >= {"git_commit", "git_dirty", "python", "lockfile_sha256"}
