"""An interrupted annual import can be repeated without losing an accepted build."""

from __future__ import annotations

import json
import shutil

import duckdb
import pytest

from dspopulations_us_birth_certificates.ingest import database
from dspopulations_us_birth_certificates.ingest.database import (
    accepted_build,
    import_year,
)
from dspopulations_us_birth_certificates.ingest.layouts import ROOT, sha256
from dspopulations_us_birth_certificates.ingest.stored_validation import (
    check_stored_source,
)
from dspopulations_us_birth_certificates.reference_data import REFERENCE_FILES

from .test_natality_ingest import make_local_source


@pytest.fixture
def reference_dir(tmp_path):
    folder = tmp_path / "references"
    folder.mkdir()
    for name in REFERENCE_FILES.values():
        shutil.copy(ROOT / "data" / name, folder / name)
    return folder


@pytest.fixture
def source(tmp_path, reference_dir):
    """A synthetic 2024 layout, the arguments of its import, and its output."""
    layout, cache, output = make_local_source(tmp_path, 2024)
    options = {"cache": cache, "output": output, "reference_dir": reference_dir}
    return layout, options, output


def _fail_after_first_batch(monkeypatch):
    real = database.iter_batches

    def interrupted(*args, **kwargs):
        yield next(real(*args, **kwargs))
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(database, "iter_batches", interrupted)


def _assert_accepted(layout, output, report):
    """The build of ``report`` is still in place and passes the source checks."""
    with duckdb.connect(str(output), read_only=True) as con:
        build = accepted_build(con, layout)
        checks = check_stored_source(con, layout, output, build)
    assert build["validated_at"] == report["validated_at"]
    assert checks["record_identity_valid"]
    assert all(checks["stored_fields_match_source_frequencies"].values())


def test_only_the_reference_files_that_are_read_identify_a_build(source, reference_dir):
    layout, options, _ = source
    report = import_year(layout, **options)
    assert set(report["identity"]["reference_sha256"]) == set(REFERENCE_FILES.values())
    (reference_dir / "us-births-unrelated.csv").write_text("year,value\n2024,1\n")
    assert import_year(layout, **options)["reused"]
    changed = reference_dir / REFERENCE_FILES["ds_case_weights"]
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match="changed build; use --restart"):
        import_year(layout, **options)


def test_file_left_before_the_first_write_counts_as_new(source):
    layout, options, output = source
    duckdb.connect(str(output)).close()
    assert import_year(layout, **options)["rows"] == 3


def test_import_killed_while_loading_needs_a_restart(source):
    layout, options, output = source
    # A killed process cannot mark its build as failed.
    with duckdb.connect(str(output)) as con:
        con.execute(
            "CREATE TABLE __natality_build (id INTEGER PRIMARY KEY, state VARCHAR)"
        )
        with pytest.raises(ValueError, match="has not passed source validation"):
            accepted_build(con, layout)
        state = {"identity": {"year": 2024}, "status": "loading"}
        con.execute("INSERT INTO __natality_build VALUES (1, ?)", [json.dumps(state)])
        con.execute("CREATE TABLE __incoming AS SELECT 1 AS partial")
        with pytest.raises(ValueError, match="has not passed source validation"):
            accepted_build(con, layout)
    with pytest.raises(ValueError, match="Incomplete or changed build"):
        import_year(layout, **options)
    report = import_year(layout, **options, restart=True)
    _assert_accepted(layout, output, report)


@pytest.mark.parametrize("stage", ["loading", "deriving"])
def test_failed_restart_keeps_the_accepted_build(source, monkeypatch, stage):
    layout, options, output = source
    report = import_year(layout, **options)
    sidecars = [output.with_suffix(f".{n}.json") for n in ("import", "frequencies")]
    before = [sha256(path) for path in sidecars]
    # A changed code hash makes the stored build out of date.
    with monkeypatch.context() as patch:
        patch.setattr(database, "code_digest", lambda: "changed")
        if stage == "loading":
            _fail_after_first_batch(patch)
        else:

            def fail(con, _):
                con.execute("DROP TABLE us_births")
                raise RuntimeError("simulated interruption")

            patch.setattr(database, "derive_columns", fail)
        with pytest.raises(RuntimeError, match="simulated"):
            import_year(layout, **options, batch_size=1, restart=True)
    assert [sha256(path) for path in sidecars] == before
    _assert_accepted(layout, output, report)
    assert import_year(layout, **options)["reused"]


def test_failed_first_import_is_not_accepted(source, monkeypatch):
    layout, options, output = source
    with monkeypatch.context() as patch:
        _fail_after_first_batch(patch)
        with pytest.raises(RuntimeError, match="simulated"):
            import_year(layout, **options, batch_size=1)
    report = json.loads(output.with_suffix(".import.json").read_text())
    assert (report["status"], report["error"]) == ("failed", "simulated interruption")
    with duckdb.connect(str(output), read_only=True) as con:
        with pytest.raises(ValueError, match="has not passed source validation"):
            accepted_build(con, layout)


def test_reuse_restores_a_report_lost_after_the_commit(source):
    layout, options, output = source
    report = import_year(layout, **options)
    saved = output.with_suffix(".import.json")
    saved.unlink()
    assert import_year(layout, **options)["reused"]
    assert json.loads(saved.read_text()) == report
