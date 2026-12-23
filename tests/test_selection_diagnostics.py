"""Smoke tests for ``selection.diagnostics``.

Uses the shared tiny fit and verifies that each diagnostic function returns a
matplotlib Figure with at least one Axes. The fit has not converged, so these
tests guard the interface, shapes and accounting, not posterior quality.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer

matplotlib.use("Agg")  # headless-safe


from dspopulations_us_birth_certificates.selection import diagnostics
from dspopulations_us_birth_certificates.selection.sensitivity import (
    predictive_summary,
)

N_YEAR = 9


@pytest.fixture(scope="module")
def fitted(tiny_selection_fit) -> tuple[pd.DataFrame, object]:
    return tiny_selection_fit


def _assert_has_axes(fig) -> None:
    assert fig is not None
    axes = fig.get_axes()
    assert len(axes) >= 1


def test_identifiability_pairplot(fitted) -> None:
    _, idata = fitted
    fig = diagnostics.identifiability_pairplot(idata)
    _assert_has_axes(fig)

    table = diagnostics.identifiability_table(idata)
    assert {"race_idx", "correlation", "abs_correlation", "interpretation"}.issubset(
        table.columns
    )
    assert len(table) >= 1
    assert (table["abs_correlation"] >= 0).all()
    assert (table["abs_correlation"] <= 1).all()
    assert not table["interpretation"].str.contains("data-informed").any()


def test_s_anchor_shrinkage(fitted) -> None:
    _, idata = fitted
    fig = diagnostics.s_anchor_shrinkage_plot(idata)
    _assert_has_axes(fig)

    table = diagnostics.s_anchor_shrinkage_table(idata)
    assert {
        "race_idx",
        "race",
        "year_idx",
        "prior_sd_logit",
        "posterior_sd_logit",
        "sd_ratio",
        "shift_in_prior_sd",
        "interpretation",
    }.issubset(table.columns)
    assert len(table) >= N_YEAR
    assert (table["prior_sd_logit"] > 0).all()
    assert np.isfinite(table["sd_ratio"]).all()


def test_eta_term_year_trajectory_plot(fitted) -> None:
    _, idata = fitted
    fig = diagnostics.eta_term_year_trajectory_plot(idata)
    _assert_has_axes(fig)

    table = diagnostics.eta_term_year_trajectory_table(idata)
    assert len(table) == N_YEAR
    assert {"year_idx", "posterior_mean", "lo", "hi"}.issubset(table.columns)


def test_cchd_consistency_check(fitted) -> None:
    cells, idata = fitted
    fig = diagnostics.cchd_consistency_check(idata, cells)
    _assert_has_axes(fig)

    summary = diagnostics.cchd_consistency_summary(idata, cells)
    assert {
        "posterior_mean",
        "lo_89",
        "hi_89",
        "interval_prob",
        "target",
        "target_in_interval",
        "diagnostic_role",
        "interpretation",
    }.issubset(summary.columns)
    assert 0 <= summary["posterior_mean"].iloc[0] <= 1
    assert summary["diagnostic_role"].iloc[0] == "structural_stress_check"


@pytest.mark.parametrize("stratum", ["year_idx", "race_idx", "age_idx"])
def test_predictive_plot_draws_the_replicated_count_interval(fitted, stratum) -> None:
    """The bars and the sensitivity table report the same predictive interval."""
    cells, idata = fitted
    fig = diagnostics.posterior_predictive_by_stratum(idata, cells, stratum_col=stratum)
    axes = fig.axes[0]
    table = predictive_summary(idata, cells, "baseline").query("stratum == @stratum")
    (bars,) = (c for c in axes.containers if isinstance(c, BarContainer))
    assert [bar.get_height() for bar in bars] == pytest.approx(
        table["predicted_mean"].tolist()
    )
    (errorbar,) = (c for c in axes.containers if isinstance(c, ErrorbarContainer))
    whiskers = errorbar[2][0].get_segments()
    assert [segment[0][1] for segment in whiskers] == pytest.approx(
        table["predicted_lo89"].tolist()
    )
    assert [segment[1][1] for segment in whiskers] == pytest.approx(
        table["predicted_hi89"].tolist()
    )


def test_predictive_interval_includes_binomial_noise(fitted) -> None:
    cells, idata = fitted
    expected = idata.posterior["p_recorded"].values @ cells["N_cell"].to_numpy(float)
    everything = cells.assign(all_idx=0)
    ((_, recorded, replicated),) = diagnostics.replicated_counts_by_stratum(
        idata, everything, "all_idx"
    )
    assert recorded == cells["R_cell"].sum()
    # Binomial noise adds about one expected count to the variance.
    assert replicated.var() > expected.var() + 0.5 * expected.mean()


def test_predictive_plot_needs_replicated_counts(fitted) -> None:
    cells, idata = fitted
    without = idata.copy()
    del without["posterior_predictive"]
    with pytest.raises(ValueError, match="no posterior predictive draws"):
        diagnostics.posterior_predictive_by_stratum(
            without, cells, stratum_col="year_idx"
        )


def test_posterior_predictive_bad_col(fitted) -> None:
    cells, idata = fitted
    with pytest.raises(KeyError):
        diagnostics.posterior_predictive_by_stratum(
            idata, cells, stratum_col="does_not_exist"
        )


def test_age_curve_check(fitted) -> None:
    cells, idata = fitted
    fig = diagnostics.age_curve_check(idata, cells)
    _assert_has_axes(fig)

    table = diagnostics.age_curve_table(idata)
    assert {"age_band", "posterior_mean_per_1000", "morris_per_1000"}.issubset(
        table.columns
    )
    # Posterior means should land roughly near the Morris anchor given the
    # tightly pinned sigma=0.001 logit prior.
    diffs = np.log10(table["posterior_mean_per_1000"] / table["morris_per_1000"])
    assert (diffs.abs() < 0.5).all(), (
        f"theta_LB posterior diverged from Morris beyond half a log10: {diffs.tolist()!r}"
    )


def test_summary_table_and_convergence_health(fitted) -> None:
    _, idata = fitted
    summary = diagnostics.summary_table(idata, var_names=("theta_lb_age", "s_race"))
    health = diagnostics.convergence_health(summary)
    for key in (
        "max_rhat",
        "min_ess",
        "rhat_threshold",
        "ess_threshold",
        "rhat_ok",
        "ess_ok",
        "all_ok",
    ):
        assert key in health


def test_summary_table_disables_arviz_rounding(monkeypatch) -> None:
    import arviz as az

    expected = pd.DataFrame(
        {"r_hat": [1.0099996], "ess_bulk": [500.0], "ess_tail": [450.0]}
    )
    captured: dict[str, object] = {}

    def fake_summary(_idata, **kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(az, "summary", fake_summary)
    monkeypatch.setattr(
        diagnostics, "tail_ess", lambda _idata, **_kwargs: expected["ess_tail"]
    )

    # A stand-in for the DataTree, since both consumers are patched above.
    summary = diagnostics.summary_table(object())  # ty: ignore[invalid-argument-type]

    assert summary is expected
    assert captured["round_to"] == "none"
    assert diagnostics.convergence_health(summary)["all_ok"] is True


def test_summary_table_tail_ess_uses_fixed_quantiles() -> None:
    """The interval width must not move tail ESS, which gates fit validation."""
    import arviz as az

    rng = np.random.default_rng(2)
    draws = {"a": rng.normal(size=(4, 500)), "b": rng.gamma(2, size=(4, 500, 3))}
    idata = az.from_dict({"posterior": draws})

    # Tail ESS is the smaller of the ESS values at the 11% and 89% quantiles.
    low, high = (
        az.ess(idata.posterior.to_dataset(), method="quantile", prob=prob)
        for prob in (0.11, 0.89)
    )
    expected = {"a": min(float(low["a"]), float(high["a"]))} | {
        f"b[{i}]": min(float(low["b"][i]), float(high["b"][i])) for i in range(3)
    }

    for hdi_prob in (0.5, 0.89, 0.95):
        summary = diagnostics.summary_table(idata, hdi_prob=hdi_prob)
        assert summary["ess_tail"].to_dict() == pytest.approx(expected, rel=1e-12)
    subset = diagnostics.summary_table(idata, var_names=("b", "absent"))
    assert list(subset.index) == ["b[0]", "b[1]", "b[2]"]
    assert subset["ess_tail"].notna().all()
