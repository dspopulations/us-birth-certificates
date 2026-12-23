"""The descriptive, predicted and compare reports, from table to template.

Each script runs once on a small random ``us_births`` table, without Quarto.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text

from dspopulations_us_birth_certificates import plot_utils
from dspopulations_us_birth_certificates.descriptive_analyses import (
    COOCCUR_YN,
    build_all,
)
from dspopulations_us_birth_certificates.models import MODELS
from dspopulations_us_birth_certificates.predicted_analyses import (
    CATEGORY_GROUPINGS,
    DEFAULT_FLAG_COLUMN,
)

from .script_loading import load_script

TEMPLATES = Path(__file__).resolve().parents[1] / "docs/analysis"
BIRTHS_PER_YEAR = 200
YES_NO = {
    *("ab_nicu", "ab_aven1", "ab_aven6", "ab_anti", "ca_cchd", "rf_ghype"),
    *("rf_phype", "rf_inftr", "ld_augm", "ld_indl", *COOCCUR_YN),
}
# Codes for each other column that the reports read, with those for "not stated".
CODES = {
    "ca_down_c": ["C", "P", "N", "U"],
    "mage_c": [*range(13, 55)],
    "mracehisp": [*range(1, 9)],
    "mracehisp_c": [*range(1, 6)],
    "meduc": [*range(1, 10)],
    "meduc6": [*range(1, 7)],
    "mar": [1, 2, 3, 9],
    "pay_rec": [1, 2, 3, 4, 9],
    "dbwt": [600, 1800, 2700, 3200, 3700, 4200, 9999],
    "gestrec10": [*range(1, 11), 99],
    "wtgain": [5, 20, 30, 40, 98, 99],
    "dmeth_rec": [1, 2, 9],
    "precare": [0, 2, 5, 9, 99],
    "ca_disor": ["N", "C", "P", "U"],
    "bmi": [17.0, 22.0, 27.0, 32.0, 37.0, 45.0, 69.9, 99.9],
    "fracehisp": [*range(1, 10)],
    "me_pres": [1, 2, 3, 9],
    "feduc": [*range(1, 10)],
    "fagecomb": [17, 22, 27, 32, 37, 42, 47, 60, 99],
    "bfacil3": [1, 2, 3],
    "rf_fedrg": ["N", "Y", "U", "X"],
    "apgar5": [*range(11), 99],
    "sex": ["F", "M"],
    "dplural": [1, 2, 3],
    **{name: ["N", "Y", "U"] for name in sorted(YES_NO)},
}


@pytest.fixture(scope="module")
def births() -> pd.DataFrame:
    """Return random births for 1989 to 2025.

    As in the project database, births in 2025 lack two of the expected counts,
    and the classifier scores births from 2016.
    """
    rng = np.random.default_rng(0)
    year = np.repeat(np.arange(1989, 2026), BIRTHS_PER_YEAR)
    table = pd.DataFrame({"year": year})
    for name, codes in CODES.items():
        table[name] = rng.choice(codes, size=len(table))
    table["dmar"] = None
    table["down_ind"] = table["ca_down_c"].isin(["C", "P"]).astype(int)
    for name in ("p_ds_lb_nt", "p_ds_lb_nt_reduc", "p_ds_lb_wt"):
        table[name] = rng.uniform(0.5, 1.0, size=len(table))
    table.loc[year == 2025, ["p_ds_lb_nt_reduc", "p_ds_lb_wt"]] = np.nan
    table["p_ds_lb_pred_01"] = np.where(
        year < 2016, np.nan, rng.uniform(size=len(year))
    )
    table["ds_pred_missing"] = (table["down_ind"] == 0) & (
        table["p_ds_lb_pred_01"] > 0.7
    )
    return table


@pytest.fixture(scope="module")
def database(births: pd.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("database") / "births.db"
    with duckdb.connect(str(path)) as con:
        con.register("births", births)
        con.execute("""
            CREATE TABLE us_births AS
            SELECT * REPLACE (bmi::DECIMAL(3, 1) AS bmi, dmar::VARCHAR AS dmar)
            FROM births
        """)
    return path


@pytest.fixture(scope="module")
def drawn() -> Iterator[dict[str, dict]]:
    """Save small images, and keep the text and panel count of each figure."""
    figures = {}
    save = plot_utils.save_styled_figure

    def save_small(output_dir, stem, *, fig, **kwargs):
        text = " ".join(item.get_text() for item in fig.findobj(Text))
        figures[Path(output_dir).name, stem] = {"text": text, "panels": len(fig.axes)}
        kwargs["dpi"] = 20
        return save(output_dir, stem, fig=fig, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plot_utils, "save_styled_figure", save_small)
        yield figures
    plt.close("all")


@pytest.fixture(scope="module")
def descriptive_runs(database, drawn, tmp_path_factory) -> dict[str, Path]:
    """Run the descriptive script for its default years and for a later start."""
    script = load_script("analyse_descriptive")
    root = tmp_path_factory.mktemp("descriptive")
    runs = {"1989-2024": [], "2005-2020": ["--years", "2005-2020"]}
    for name, options in runs.items():
        where = ["--duckdb-path", str(database), "--output-dir", str(root / name)]
        assert script.main([*where, *options]) == 0
    return {name: root / name for name in runs}


@pytest.fixture(scope="module")
def predicted_run(database, drawn, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("predicted") / "run"
    script = load_script("analyse_predicted")
    where = ["--duckdb-path", str(database), "--output-dir", str(out)]
    # Leave out a year at each end that the classifier scores.
    assert script.main([*where, "--years", "2017-2024"]) == 0
    return out


def run_template(folder: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, dict]:
    """Run the Python in the staged template, as Quarto does, in its folder.

    Returns the text with each inline expression replaced by its value, and the
    names that the code defines.
    """
    text = (folder / "index.qmd").read_text(encoding="utf-8")
    monkeypatch.chdir(folder)
    names: dict = {}
    for cell in re.findall(
        r"^```\{python\}\n(.*?)^```$", text, re.DOTALL | re.MULTILINE
    ):
        exec(compile(cell, "index.qmd", "exec"), names)
    inline = re.compile(r"`\{python\} (.+?)`")
    return inline.sub(lambda match: str(eval(match[1], names)), text), names


@pytest.mark.parametrize("run", ["1989-2024", "2005-2020"])
def test_descriptive_report_counts_births_in_its_years_only(
    run, births, descriptive_runs
) -> None:
    first, last = map(int, run.split("-"))
    rows = births[births["year"].between(first, last)]
    out = descriptive_runs[run]

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert (config["year_min"], config["year_max"]) == (first, last)
    assert config["total_births"] == len(rows)
    assert config["total_recorded"] == rows["down_ind"].sum()
    rate = rows["down_ind"].sum() / rows["p_ds_lb_wt"].sum()
    assert config["overall_recording_rate"] == pytest.approx(rate, abs=1e-4)

    tables = {path.stem: pd.read_csv(path) for path in out.glob("*.csv")}
    years = {
        name: set(table["year"]) for name, table in tables.items() if "year" in table
    }
    assert len(years) > 8
    assert all(found <= set(range(first, last + 1)) for found in years.values())

    status = tables["recorded_by_status"].set_index("year")
    assert (status["confirmed"] + status["pending"] == status["recorded_ds"]).all()
    parts = ["confirmed", "pending", "no", "unknown", "not_on_cert"]
    assert (status[parts].sum(axis=1) == BIRTHS_PER_YEAR).all()
    # These tables have no year, so only their totals show the range.
    by_age = tables["recorded_ds_by_mage"]
    assert by_age["births"].sum() == len(rows)
    assert by_age["recorded"].sum() == rows["down_ind"].sum()
    assert tables["recorded_ds_plurality"]["ds_n"].sum() == rows["down_ind"].sum()


@pytest.mark.parametrize("run", ["1989-2024", "2005-2020"])
def test_descriptive_figures_and_captions_name_no_other_year(
    run, descriptive_runs, drawn, monkeypatch
) -> None:
    first, last = map(int, run.split("-"))
    text, _ = run_template(descriptive_runs[run], monkeypatch)
    captions = re.findall(r"^!\[(.*?)\]\(", text, re.MULTILINE)
    shown = {
        stem: figure["text"] for (name, stem), figure in drawn.items() if name == run
    }
    # Axis ticks can fall outside the data, so read years from spans only.
    span = re.compile(r"\b((?:19|20)\d\d)[–-]((?:19|20)\d\d)\b")
    found = [
        tuple(map(int, years))
        for part in (*captions, *shown.values())
        for years in span.findall(part)
    ]
    assert len(found) > 10
    assert all(first <= low <= high <= last for low, high in found), found


def test_descriptive_report_holds_the_values_that_it_plots(
    births, descriptive_runs
) -> None:
    rows = births[births["year"] <= 2024].groupby("year").sum(numeric_only=True)
    table = pd.read_csv(descriptive_runs["1989-2024"] / "recorded_vs_expected.csv")
    table = table.set_index("year")
    for name, source in {
        "recorded": "down_ind",
        "expected_no_term": "p_ds_lb_nt",
        "expected_after_term": "p_ds_lb_nt_reduc",
        "expected_surveillance": "p_ds_lb_wt",
    }.items():
        assert table[name].tolist() == pytest.approx(rows[source].tolist())


def test_marital_table_gives_the_share_of_births_with_a_known_status(
    births, descriptive_runs
) -> None:
    table = pd.read_csv(descriptive_runs["1989-2024"] / "recorded_ds_by_marital.csv")
    recorded = births[(births["down_ind"] == 1) & (births["year"] <= 2024)]
    stated = recorded["mar"].isin([1, 2, 3]).groupby(recorded["year"]).mean()
    assert table["recorded"].sum() == len(recorded)
    assert table["pct_stated"].tolist() == pytest.approx(stated.tolist())


def test_education_figure_drops_the_years_of_school_panel_after_2002(
    descriptive_runs, drawn
) -> None:
    figure = "recorded_ds_by_education"
    assert drawn["1989-2024", figure]["panels"] == 2
    assert drawn["2005-2020", figure]["panels"] == 1


@pytest.mark.parametrize(
    ("years", "message"),
    [
        ((1989, 2025), "2025"),
        ((1989, 2013), "2014 or later"),
        ((1985, 2024), r"No births in \[1985, 1986, 1987, 1988\]"),
        ((2016, 2030), r"No births in \[2026, 2027, 2028, 2029, 2030\]"),
    ],
)
def test_descriptive_report_refuses_years_that_it_cannot_cover(
    years, message, database, tmp_path
) -> None:
    with pytest.raises(ValueError, match=message):
        build_all(database, tmp_path / "out", years)
    assert not list((tmp_path / "out").iterdir())


def test_each_template_finds_its_files(descriptive_runs, predicted_run) -> None:
    folders = {"descriptive": descriptive_runs["1989-2024"], "predicted": predicted_run}
    for name, folder in folders.items():
        text = (TEMPLATES / f"{name}.qmd").read_text(encoding="utf-8")
        assert (folder / "index.qmd").read_text(encoding="utf-8") == text
        files = set(re.findall(r"[\w{}]+\.(?:csv|png|json)", text))
        if (summary := "{variable}_summary.csv") in files:
            files.remove(summary)
            files |= {summary.format(variable=name) for name in CATEGORY_GROUPINGS}
        assert len(files) > 15
        missing = {file for file in files if not (folder / file).is_file()}
        assert not missing, name


def test_predicted_summaries_count_each_birth_once(births, predicted_run) -> None:
    """Each grouping has a category for every code, so its counts add up."""
    rows = births[births["year"].between(2017, 2024)]
    recorded, selected = rows["down_ind"].sum(), rows["ds_pred_missing"].sum()
    totals = {
        "recorded_n": recorded,
        "predicted_n": selected,
        "rprime_n": recorded + selected,
    }
    for variable in CATEGORY_GROUPINGS:
        table = pd.read_csv(predicted_run / f"{variable}_summary.csv")
        is_total = table["label"] == "Total"
        for column, expected in totals.items():
            assert table.loc[~is_total, column].sum() == expected, variable
            assert table.loc[is_total, column].tolist() == [expected], variable

    # 69.9 is the highest BMI, and 99.9 means not stated.
    bmi = pd.read_csv(predicted_run / "bmi_summary.csv").set_index("code")
    recorded_bmi = rows.loc[rows["down_ind"] == 1, "bmi"]
    assert bmi.loc[6, "recorded_n"] == recorded_bmi.isin([45.0, 69.9]).sum()
    assert bmi.loc[7, "recorded_n"] == (recorded_bmi == 99.9).sum()


def test_predicted_years_default_to_those_of_the_models_behind_the_flag(capsys) -> None:
    script = load_script("analyse_predicted")
    for model in MODELS.values():
        flag = str(model.missing_flag_column)
        first, last = script.parse_args(["--flag-column", flag]).years
        assert first <= model.year_range[0] < model.year_range[1] <= last
    assert script.parse_args([]).years == script.training_years(DEFAULT_FLAG_COLUMN)

    with pytest.raises(SystemExit) as stop:
        script.parse_args(["--flag-column", "ds_pred_other"])
    assert stop.value.code == 2
    assert "Pass --years" in capsys.readouterr().err
    options = ["--flag-column", "ds_pred_other", "--years", "2018-2020"]
    assert script.parse_args(options).years == (2018, 2020)


def test_compare_report_keeps_the_two_runs_apart(
    predicted_run, tmp_path, monkeypatch
) -> None:
    right, out = tmp_path / "right", tmp_path / "out"
    shutil.copytree(predicted_run, right)
    changed = pd.read_csv(right / "sex_summary.csv", dtype={"code": "Int64"})
    changed["predicted_pct"] = [40.0, 60.0, 100.0]
    # An older run can word a label differently.
    changed["label"] = ["Girl", "Boy", "Total"]
    changed.to_csv(right / "sex_summary.csv", index=False)

    script = load_script("compare_predicted")
    runs = ["--left", str(predicted_run), "--right", str(right)]
    labels = ["--left-label", "one", "--right-label", "two"]
    assert script.main([*runs, *labels, "--output-dir", str(out)]) == 0
    _, names = run_template(out, monkeypatch)
    for variable in CATEGORY_GROUPINGS:
        table = names["_render_compare_table"](variable)
        source = pd.read_csv(predicted_run / f"{variable}_summary.csv")
        assert len(table) == len(source), variable
    sex = names["_render_compare_table"]("sex")
    left = pd.read_csv(predicted_run / "sex_summary.csv")["predicted_pct"]
    assert sex["two (%)"].tolist() == ["40.00", "60.00", "100.00"]
    assert sex["one (%)"].tolist() == [f"{value:.2f}" for value in left]
    change = sex["Δ (percentage points)"].astype(float)
    assert change.tolist() == pytest.approx([40 - left[0], 60 - left[1], 0], abs=0.006)


@pytest.mark.parametrize("problem", ["no run", "no summary", "other years"])
def test_compare_refuses_runs_that_do_not_match(
    problem, predicted_run, tmp_path, monkeypatch
) -> None:
    right, out = tmp_path / "right", tmp_path / "out"
    if problem == "no run":
        right.mkdir()
        error, message = FileNotFoundError, "not an analyse_predicted run"
    else:
        shutil.copytree(predicted_run, right)
        error, message = FileNotFoundError, "lacks sex_summary.csv"
    if problem == "no summary":
        (right / "sex_summary.csv").unlink()
    if problem == "other years":
        config = json.loads((right / "config.json").read_text(encoding="utf-8"))
        config["start_year"] += 1
        (right / "config.json").write_text(json.dumps(config), encoding="utf-8")
        error, message = ValueError, "different years"
    script = load_script("compare_predicted")
    runs = ["--left", str(predicted_run), "--right", str(right)]
    with pytest.raises(error, match=message):
        script.main([*runs, "--output-dir", str(out)])
    assert not out.exists()


def test_ethnicity_figure_gives_no_exact_recorded_count(tmp_path, monkeypatch) -> None:
    """The published table omits these rates, so the figure must not give them."""
    script = load_script("summary_figures")
    groups = len(script.RACE_LEVELS)
    recorded = np.array([13_412, 5_623, 187, 1_876, 94, 623, 7_231][:groups])
    births = np.full(groups, 1_000_000)
    model = {
        "true10k": np.linspace(10, 16, groups),
        "race_recorded": recorded,
        "race_births": births,
    }
    plotted = []

    def keep_points(fig, output_dir, stem, **kwargs):
        plotted.append(fig.axes[0].lines[0].get_ydata())
        plot_utils.save_fig(fig, output_dir, stem, **kwargs)

    monkeypatch.setattr(script, "save_fig", keep_points)
    script.fig_ethnicity(model, model, str(tmp_path))
    assert {path.suffix for path in tmp_path.iterdir()} == {".png", ".csv"}
    table = pd.read_csv(tmp_path / "ds_rate_by_ethnicity.csv")
    assert not [name for name in table if "recorded" in name]
    counts = plotted[0] * births / 1e4
    assert counts == pytest.approx(np.round(counts / 10) * 10)
    assert np.abs(counts - recorded).max() <= 5
