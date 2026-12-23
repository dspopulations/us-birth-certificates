"""Tests for the anomaly-panel surveillance trend extraction.

The numerics here decide what gets pinned into the model as *known* true prevalence,
carrying no uncertainty once it lands in ``true_trend_log_per_year``.  A silently wrong
slope, or a step change mistaken for a trend, would inject a registry artefact into
DSP010 as though it were biology, so the fit, the dispersion scaling and the breakpoint
refusal all get exercised directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from .script_loading import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS_CSV = REPO_ROOT / "data" / "us-births-anomaly-panel-conditions.csv"


EXTRACT = load_script("extract_surveillance_anomaly_trends")


def _poisson_series(
    slope: float,
    years: np.ndarray,
    births: float = 400_000.0,
    base_rate: float = 5e-4,
    seed: int = 0,
):
    """Counts drawn from a log-linear Poisson process with a known slope."""
    rng = np.random.default_rng(seed)
    centred = years - years.min()
    mu = births * base_rate * np.exp(slope * centred)
    return rng.poisson(mu).astype(float), np.full(len(years), births)


def test_trend_recovers_a_known_slope():
    years = np.arange(2010, 2023)
    for slope in (-0.03, 0.0, 0.02):
        counts, offsets = _poisson_series(slope, years, seed=abs(int(slope * 1000)))
        fit = EXTRACT.quasi_poisson_trend(years, counts, offsets)
        assert fit["slope_log_per_year"] == pytest.approx(
            slope, abs=3 * fit["se_quasi"]
        )
        assert fit["n_year"] == len(years)
        assert fit["cases"] == int(counts.sum())


def test_a_flat_series_gives_a_slope_indistinguishable_from_zero():
    years = np.arange(2010, 2023)
    counts, offsets = _poisson_series(0.0, years, seed=7)
    fit = EXTRACT.quasi_poisson_trend(years, counts, offsets)
    assert abs(fit["slope_log_per_year"]) < 2 * fit["se_quasi"]


def test_dispersion_scaling_never_shrinks_the_standard_error():
    """An under-dispersed short series is luck, not extra precision."""
    years = np.arange(2016, 2023)
    # Rates held exactly on the model line, so Pearson chi-square lands below its
    # degrees of freedom and the raw dispersion is under one.
    offsets = np.full(len(years), 400_000.0)
    counts = np.round(offsets * 5e-4).astype(float)
    fit = EXTRACT.quasi_poisson_trend(years, counts, offsets)
    assert fit["dispersion"] < 1.0
    assert fit["se_quasi"] == pytest.approx(fit["se_poisson"])


def test_overdispersion_widens_the_standard_error():
    years = np.arange(2010, 2023)
    counts, offsets = _poisson_series(0.0, years, seed=3)
    # Inject year-to-year ascertainment wobble on top of Poisson noise.
    wobble = np.array([1.25 if index % 2 else 0.75 for index in range(len(years))])
    fit = EXTRACT.quasi_poisson_trend(years, np.round(counts * wobble), offsets)
    assert fit["dispersion"] > 1.0
    assert fit["se_quasi"] > fit["se_poisson"]


def test_break_scan_finds_an_injected_step():
    """Sized on the real refusal: hypospadias, ~1,400 cases a year, a 16% step at 2019."""
    years = np.arange(2010, 2023)
    counts, offsets = _poisson_series(0.0, years, base_rate=3.5e-3, seed=11)
    counts = counts * np.where(years >= 2019, 0.85, 1.0)
    found = EXTRACT.scan_for_break(years, np.round(counts), offsets)
    assert found["break_year"] == 2019
    assert found["break_log_shift"] < 0.0
    assert abs(found["break_z"]) > EXTRACT.DEFAULT_BREAK_Z


def test_break_scan_leaves_a_clean_trend_alone():
    years = np.arange(2010, 2023)
    counts, offsets = _poisson_series(-0.02, years, seed=5)
    found = EXTRACT.scan_for_break(years, counts, offsets)
    assert abs(found["break_z"]) <= EXTRACT.DEFAULT_BREAK_Z


def test_denominators_come_from_the_median_across_whole_population_blocks():
    """A single block's implied denominator is limited by the printed rate's 2 dp."""
    births = 400_000.0
    series = {
        f"Defect {index}": {2016: (int(round(births * rate / 1e4)), rate)}
        for index, rate in enumerate((5.0, 10.0, 4.0, 6.5, 12.0))
    }
    # A rate this high implies only 140,000 male births against 400,000 live births,
    # a share of 0.35 that no real birth cohort produces. It must be reported rather
    # than quietly accepted, because a wrong denominator silently rescales the trend.
    series["Hypospadias (among males)"] = {2016: (1_400, 100.0)}
    findings = EXTRACT.Findings()
    live, male = EXTRACT.derive_denominators(series, findings)
    assert live[2016] == pytest.approx(births, rel=1e-3)
    assert male[2016] == pytest.approx(140_000.0, rel=1e-9)
    assert findings.denominator_notes
    assert "0.35" in findings.denominator_notes[0]


def test_page_broken_blocks_merge_into_one_series(tmp_path: Path):
    """Long defect blocks repeat their label when the printed table breaks a page."""
    workbook = _write_workbook(
        tmp_path / "table.xlsx",
        [
            ("Central Nervous System", None, None, None),
            ("Gastroschisis", 2016, 188, 4.74),
            (None, 2017, 176, 4.61),
            ("Gastroschisis", 2018, 182, 4.83),
            (None, 2019, 172, 4.55),
        ],
    )
    series = EXTRACT.read_single_year_sheet(workbook)
    assert set(series) == {"Gastroschisis"}
    assert sorted(series["Gastroschisis"]) == [2016, 2017, 2018, 2019]
    assert series["Gastroschisis"][2018] == (182, 4.83)


def test_a_repeated_year_is_an_error(tmp_path: Path):
    workbook = _write_workbook(
        tmp_path / "table.xlsx",
        [("Gastroschisis", 2016, 188, 4.74), ("Gastroschisis", 2016, 176, 4.61)],
    )
    with pytest.raises(ValueError, match="Gastroschisis repeats year 2016"):
        EXTRACT.read_single_year_sheet(workbook)


def test_years_without_a_count_are_left_out_and_reported(tmp_path: Path, monkeypatch):
    """A summed condition loses the year when any of its parts lacks a count."""
    palate, lip = "Cleft palate alone (without cleft lip)", "Cleft lip alone"
    workbook = _write_workbook(
        tmp_path / "table.xlsx",
        [
            (palate, 2016, 40, 1.0),
            (None, 2017, 44, 1.1),
            (lip, 2016, "--", "--"),
            (None, 2017, 24, 0.6),
        ],
    )
    series = EXTRACT.read_single_year_sheet(workbook)
    assert series[lip] == {2017: (24, 0.6)}

    findings = EXTRACT.Findings()
    births = {2016: 400_000.0, 2017: 400_000.0}
    monkeypatch.setattr(EXTRACT, "CONDITION_LABELS", {"ca_test": (palate, lip)})
    monkeypatch.setattr(EXTRACT, "REFERENCE_LABELS", {})
    frame = EXTRACT.build_series_frame(series, births, {}, findings)
    assert list(frame["year"]) == [2017]
    assert list(frame["cases"]) == [68]
    assert findings.missing_years == [{"condition": "ca_test", "year": 2016}]


def _write_workbook(path: Path, rows: list[tuple[str | None, Any, Any, Any]]) -> Path:
    """Write a minimal xlsx with the shape of TBDR Table 2A."""
    import zipfile

    strings = [value for row in rows for value in row if isinstance(value, str)]
    shared_index = {value: index for index, value in enumerate(dict.fromkeys(strings))}
    sheet_rows = []
    for number, (label, year, cases, rate) in enumerate(rows, start=1):
        cells = []
        for column, value in zip("ABCD", (label, year, cases, rate), strict=True):
            if isinstance(value, str):
                cells.append(
                    f'<c r="{column}{number}" t="s"><v>{shared_index[value]}</v></c>'
                )
            elif value is not None:
                cells.append(f'<c r="{column}{number}"><v>{value}</v></c>')
        sheet_rows.append(f'<row r="{number}">{"".join(cells)}</row>')
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{namespace}">'
            + "".join(f"<si><t>{value}</t></si>" for value in shared_index)
            + "</sst>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{namespace}"><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>',
        )
    return path


def _series_frame(condition: str, years, counts, offsets) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "condition": condition,
            "year": list(years),
            "cases": list(counts),
            "denominator": list(offsets),
        }
    )


def test_dispersion_gate_refuses_a_series_no_line_describes():
    """The gate the breakpoint scan cannot supply: is a line the right model at all?

    Built so the break scan alone would pass it -- a symmetric zig-zag has no single
    level shift -- while the straight-line fit is hopeless.
    """
    years = np.arange(2010, 2023)
    offsets = np.full(len(years), 400_000.0)
    swing = np.where(np.arange(len(years)) % 2 == 0, 0.6, 1.4)
    counts = np.round(offsets * 3.5e-3 * swing)
    frame = _series_frame("ca_hypo", years, counts, offsets)
    findings = EXTRACT.Findings()
    trends = fit_one(frame, findings)
    row = trends.iloc[0]
    assert row["dispersion"] > EXTRACT.DEFAULT_MAX_DISPERSION
    assert abs(row["break_z"]) <= EXTRACT.DEFAULT_BREAK_Z, (
        "break scan should not fire here"
    )
    assert not row["pinnable"]
    assert "dispersion" in row["pin_note"]
    assert findings.refused_pins


def test_a_clean_series_passes_both_gates():
    years = np.arange(2010, 2023)
    offsets = np.full(len(years), 400_000.0)
    counts = np.round(offsets * 3.5e-3 * np.exp(-0.01 * (years - years.min())))
    findings = EXTRACT.Findings()
    row = fit_one(_series_frame("ca_hypo", years, counts, offsets), findings).iloc[0]
    assert row["dispersion"] <= EXTRACT.DEFAULT_MAX_DISPERSION
    assert abs(row["break_z"]) <= EXTRACT.DEFAULT_BREAK_Z
    assert row["pinnable"]
    assert row["pin_note"] == ""
    assert not findings.refused_pins
    # Rounding counts to whole cases perturbs the slope slightly off the exact -0.01.
    assert row["slope_log_per_year"] == pytest.approx(-0.01, abs=1e-4)


def fit_one(frame: pd.DataFrame, findings: EXTRACT.Findings) -> pd.DataFrame:
    return EXTRACT.fit_windows(
        frame,
        {"primary": (2010, 2022)},
        EXTRACT.DEFAULT_BREAK_Z,
        EXTRACT.DEFAULT_MAX_DISPERSION,
        findings,
    )


def test_denominator_cross_check_accepts_agreement(tmp_path: Path):
    wonder = tmp_path / "wonder.csv"
    pd.DataFrame(
        {
            "state": ["Texas"] * 3,
            "year": [2016, 2017, 2018],
            "births": [398047, 382050, 378624],
        }
    ).to_csv(wonder, index=False)
    findings = EXTRACT.Findings()
    table = EXTRACT.check_denominators_against_wonder(
        {2016: 396_989.0, 2017: 381_861.0, 2018: 376_543.0}, wonder, "Texas", findings
    )
    assert len(table) == 3
    assert not findings.denominator_drift
    assert table["relative_drift"].abs().max() < 0.01


def test_denominator_cross_check_reports_a_bad_denominator(tmp_path: Path):
    """A wrong denominator would rescale every slope silently, so it must be loud."""
    wonder = tmp_path / "wonder.csv"
    pd.DataFrame({"state": ["Texas"], "year": [2016], "births": [398047]}).to_csv(
        wonder, index=False
    )
    findings = EXTRACT.Findings()
    EXTRACT.check_denominators_against_wonder(
        {2016: 200_000.0}, wonder, "Texas", findings
    )
    assert findings.denominator_drift
    assert findings.has_discrepancies
    assert findings.denominator_drift[0]["year"] == 2016


def test_denominator_cross_check_skips_a_missing_file(tmp_path: Path):
    findings = EXTRACT.Findings()
    table = EXTRACT.check_denominators_against_wonder(
        {2016: 1.0}, tmp_path / "absent.csv", "Texas", findings
    )
    assert table.empty
    assert findings.denominator_notes
    assert not findings.has_discrepancies


def test_the_shipped_denominators_agree_with_tracked_wonder_births():
    """The real check, on the real workbook, against a source already in the repo."""
    workbook = REPO_ROOT / "data" / "1999-2022-tbdr-2-prevbyyear.xlsx"
    wonder = REPO_ROOT / "data" / "us-births-wonder-state-year-2016-2024.csv"
    if not workbook.exists():
        pytest.skip("source workbook not present")
    findings = EXTRACT.Findings()
    live, male = EXTRACT.derive_denominators(
        EXTRACT.read_single_year_sheet(workbook), findings
    )
    table = EXTRACT.check_denominators_against_wonder(live, wonder, "Texas", findings)
    assert not findings.denominator_drift, table.to_string()
    assert table["relative_drift"].abs().max() < 0.01
    share = np.mean([male[year] / live[year] for year in male])
    assert EXTRACT.MALE_SHARE_BAND[0] <= share <= EXTRACT.MALE_SHARE_BAND[1]


def _trend_frame(pinnable: bool) -> pd.DataFrame:
    return pd.DataFrame.from_records(
        [
            {
                "condition": condition,
                "window": "2010-2022",
                "window_role": "primary",
                "slope_log_per_year": -0.005,
                "se_quasi": 0.004,
                "pinnable": pinnable,
                "pin_note": "" if pinnable else "level shift at 2019 (z=-6.0)",
            }
            for condition in ("ca_hypo", "ca_clpal", "ca_cleft", "ca_limb", "ca_gast")
        ]
    )


def test_pinned_table_carries_the_slope_and_its_provenance():
    table = EXTRACT.build_pinned_conditions(
        CONDITIONS_CSV, _trend_frame(True), "primary"
    )
    controls = table[table["condition"].isin(("ca_clpal", "ca_cleft", "ca_limb"))]
    assert controls["true_trend_log_per_year"].to_numpy() == pytest.approx(-0.005)
    assert controls["reason"].str.contains("Prevalence trend pinned").all()
    assert controls["source"].str.contains("TBDR 2010-2022").all()


def test_a_refused_pin_stays_zero_and_records_why():
    """The zero must become a recorded decision, not the silent default it replaces."""
    table = EXTRACT.build_pinned_conditions(
        CONDITIONS_CSV, _trend_frame(False), "primary"
    )
    fitted = table[
        table["condition"].isin(("ca_hypo", "ca_clpal", "ca_cleft", "ca_limb"))
    ]
    assert (fitted["true_trend_log_per_year"] == 0.0).all()
    assert fitted["reason"].str.contains("left at zero").all()
    assert fitted["reason"].str.contains("level shift").all()


def test_conditions_absent_from_the_fit_keep_their_curated_reason():
    table = EXTRACT.build_pinned_conditions(
        CONDITIONS_CSV, _trend_frame(True), "primary"
    )
    unfitted = table[table["condition"] == "ca_cchd"].iloc[0]
    assert unfitted["true_trend_log_per_year"] == 0.0
    assert "pulse-oximetry" in unfitted["reason"]
    assert "not pinned" in unfitted["reason"]


def test_the_shipped_pinned_table_is_loadable_and_agrees_with_the_trend_table():
    """Guard the two tracked artefacts against drifting apart."""
    from dspopulations_us_birth_certificates.selection.anomaly_panel import (
        AnomalyPanelConditions,
    )

    pinned_path = REPO_ROOT / "data" / "us-births-anomaly-panel-conditions-pinned.csv"
    trends_path = REPO_ROOT / "data" / "us-births-anomaly-surveillance-trends.csv"
    conditions = AnomalyPanelConditions.from_csv(pinned_path)
    controls = conditions.controls()["condition"].tolist()
    assert controls == ["ca_hypo", "ca_clpal", "ca_cleft", "ca_limb"]

    trends = pd.read_csv(trends_path)
    primary = trends[trends["window_role"] == "primary"].set_index("condition")
    table = conditions.table.set_index("condition")
    for condition, row in primary.iterrows():
        if condition not in table.index:
            continue
        expected = row["slope_log_per_year"] if row["pinnable"] else 0.0
        assert table.loc[condition, "true_trend_log_per_year"] == pytest.approx(
            expected, abs=1e-6
        ), condition
