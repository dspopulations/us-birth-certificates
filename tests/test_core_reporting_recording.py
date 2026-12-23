"""Tests for how the core report describes and reuses recording sensitivity."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dspopulations_us_birth_certificates.selection.core_reporting import (
    accounting_by_year_table,
    cell_recording_sensitivity,
    headline_table,
    recording_s_by_year_table,
)

from .core_model_draws import prior_draws


@pytest.mark.parametrize(
    ("model_id", "certificate", "note"),
    [("DSP004", "all", "Global"), ("DSP009", "revised", "revised certificate")],
)
def test_report_says_which_certificate_the_recording_describes(
    model_id: str, certificate: str, note: str
) -> None:
    cells, config, draws = prior_draws(model_id)
    fit = SimpleNamespace(posterior=draws)
    accounting = accounting_by_year_table(
        fit, cells, config["priors"], year_range=(2016, 2021), model_config=config
    )
    headline = headline_table(fit, cells, accounting, config["priors"])
    headline = headline.set_index("metric")
    by_year = recording_s_by_year_table(
        fit, config["priors"], years=list(range(2016, 2022)), model_config=config
    )

    assert note in headline.loc["recording_s", "notes"]
    assert set(by_year["certificate"]) == {certificate}

    # The interval of the reduction comes from the same draws as the total.
    natural = accounting["natural_expected_ds"].sum()
    reduction = 1.0 - draws["true_count_total"].values.ravel() / natural
    row = headline.loc["aggregate_reduction"]
    assert row["mean"] == pytest.approx(reduction.mean())
    assert [row["lo"], row["hi"]] == pytest.approx(
        np.quantile(reduction, [0.055, 0.945])
    )


def test_revision_split_recording_needs_the_certificate_version() -> None:
    cells, _, draws = prior_draws("DSP006", draws=2)
    with pytest.raises(ValueError, match="'revised' column"):
        cell_recording_sensitivity(
            draws, cells.drop(columns="revised"), recording_model="revision"
        )
    with pytest.raises(ValueError, match="recording_s_unrevised"):
        cell_recording_sensitivity(
            draws.drop_vars("recording_s_unrevised"), cells, recording_model="revision"
        )
