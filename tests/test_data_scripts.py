"""File handling of the SPSS export, recording-rate and certificate-audit scripts."""

from __future__ import annotations

import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from dspopulations_us_birth_certificates.selection import recording_anchor

from .script_loading import load_script


@pytest.fixture
def spss():
    return load_script("export_spss")


@pytest.fixture
def births(tmp_path):
    source = tmp_path / "births.parquet"
    pd.DataFrame({"year": [2024, 2024], "dbwt": [3000, 3100]}).to_parquet(source)
    return source


def test_spss_archive_holds_only_the_named_file(spss, births):
    archive = spss.export_file(births, "20260101_1200")
    assert archive == births.with_name("births_20260101_1200.zip")
    with zipfile.ZipFile(archive) as stored:
        # No folder in the name, so it extracts beside the archive.
        assert stored.namelist() == ["births_20260101_1200.sav"]
        assert (
            stored.read(stored.namelist()[0])
            == archive.with_suffix(".sav").read_bytes()
        )


def test_failed_spss_archive_leaves_no_partial_file(spss, births, monkeypatch):
    def full_disk(self, *_, **__):
        self.writestr("partial", b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "write", full_disk)
    with pytest.raises(OSError, match="disk full"):
        spss.export_file(births, "stamp")
    names = {path.name for path in births.parent.iterdir()}
    assert names == {"births.parquet", "births_stamp.sav"}


def test_existing_spss_archive_is_refused_before_any_write(spss, births):
    archive = births.with_name("births_stamp.zip")
    archive.write_bytes(b"earlier export")
    with pytest.raises(FileExistsError):
        spss.export_file(births, "stamp")
    assert archive.read_bytes() == b"earlier export"
    assert not archive.with_suffix(".sav").exists()


@pytest.fixture
def rates(monkeypatch):
    module = load_script("derive_recording_rates")
    monkeypatch.setattr(module.setup, "init_script", lambda: None)
    return module


def test_anchor_writer_reproduces_the_committed_module(rates, tmp_path):
    years = list(recording_anchor.ANCHOR_YEARS)
    surface = pd.DataFrame(
        {
            "race_idx": race,
            "year": year,
            "s_logit": recording_anchor.S_RACE_YEAR_LOGIT[race, column],
            "s_logit_sigma": recording_anchor.S_RACE_YEAR_SIGMA[race, column],
            "prev_used": recording_anchor.PREV_RACE_YEAR[race, column],
            "prev_sigma": recording_anchor.PREV_RACE_YEAR_SIGMA[race, column],
        }
        for race in rates.NAMED
        for column, year in enumerate(years)
    )
    path = tmp_path / "recording_anchor.py"
    rates._write_anchor_module(surface, years, path)
    committed = Path(recording_anchor.__file__).read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == committed


def test_missing_prevalence_file_stops_before_the_database(
    rates, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(rates, "CSV", tmp_path / "missing.csv")
    monkeypatch.setattr(rates, "DB", str(tmp_path / "missing.db"))
    assert rates.main(["--output-dir", str(tmp_path / "out")]) == 2
    assert "missing.csv" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("given", [True, False], ids=["given folder", "output root"])
def test_recording_rates_write_only_to_the_output_folder(
    rates, tmp_path, monkeypatch, given
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("DSPOP_OUTPUT_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(rates, "CSV", tmp_path / "prevalence.csv")
    monkeypatch.setattr(rates, "DB", str(tmp_path / "births.db"))
    with duckdb.connect(rates.DB) as con:
        con.execute("""
            CREATE TABLE us_births AS
            SELECT year, race AS mracehisp_c, 18 + 4 * age AS mage_c,
                (n = 0)::INTEGER AS down_ind
            FROM range(2000, 2025) y(year), range(1, 6) r(race), range(7) a(age),
                range(20) n(n)
        """)
    pd.DataFrame(
        [
            {"year": year, "ethnicity": group, "prevalence": 1000.0}
            for year in [*range(2000, 2017), 2018]
            for group in rates.ETH_TO_RACE
        ]
    ).to_csv(rates.CSV, index=False)

    out = tmp_path / ("out" if given else "root/recording_rates")
    assert rates.main(["--output-dir", str(out)] if given else []) == 0

    assert list(work.iterdir()) == []
    written = {path.relative_to(out).as_posix() for path in out.rglob("*.*")}
    # Counts go below ``unpublished``, which Git ignores at any level.
    assert written == {
        "recording_anchor.py",
        "recording_rates_anchor.png",
        "recording_rates_anchor.svg",
        "unpublished/recording_rates_by_race_year.csv",
    }
    surface = pd.read_csv(out / "unpublished/recording_rates_by_race_year.csv")
    assert np.allclose(surface["prev_used"], 1000.0)


def test_certificate_audit_checks_its_anchor_before_the_database(tmp_path, monkeypatch):
    module = load_script("audit_certificate_revision_era")
    monkeypatch.setattr(module, "init_script", lambda: None)
    missing = tmp_path / "missing"
    options = {"--db-path": "a.db", "--anchor-csv": "a.csv", "--output-root": "out"}
    argv = [part for k, v in options.items() for part in (k, str(missing / v))]
    assert module.main(argv) == 2
    assert not missing.exists()
