"""The coefficient table on a saved fit of each variant."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from dspopulations_us_birth_certificates.selection import SelectionModelConfig
from dspopulations_us_birth_certificates.selection.config import Variant

from .script_loading import load_script


@pytest.fixture
def saved_fit(tmp_path, monkeypatch):
    """Save draws centred on the priors of a variant fitted from 2020 to 2022."""
    script = load_script("selection_coefficients")
    monkeypatch.setattr(script.setup, "init_script", lambda: None)

    def save(variant: Variant):
        config = SelectionModelConfig.from_priors(
            variant=variant, spec="full", year_range=(2020, 2022)
        ).to_dict()
        priors = config["priors"]
        # The anchor surface starts in 2016, so these years are columns 4 to 6.
        surface = np.asarray(priors["s_race_year_logit"])[:, 4:7]
        rng = np.random.default_rng(5)
        noise = rng.normal(0, 0.01, (2, 200, len(surface)))
        values = {
            "s_race": (("chain", "draw", "race"), surface.mean(axis=1) + noise),
            "eta_detect_year": (("chain", "draw", "year"), np.zeros((2, 200, 3))),
        }
        for _, coefficients in script.STAGES:
            for name, levels in coefficients:
                if name != "s_race":
                    centre = np.asarray(priors[name], float)
                    dims = ("chain", "draw", name.rsplit("_", 1)[1])
                    values[name] = (dims, np.tile(centre, (2, 200, 1)))
                    assert len(centre) == len(levels)
        run = tmp_path / variant
        run.mkdir()
        xr.DataTree.from_dict({"posterior": xr.Dataset(values)}).to_netcdf(
            run / "idata.nc"
        )
        (run / "config.json").write_text(json.dumps(config))
        return script, run, priors

    return save


@pytest.mark.parametrize("variant", ["A", "B", "C", "D"])
def test_coefficients_print_for_each_variant(saved_fit, variant, capsys):
    script, run, priors = saved_fit(variant)
    assert script.main([str(run)]) == 0
    printed = capsys.readouterr().out
    for _, coefficients in script.STAGES:
        for name, _ in coefficients:
            assert f"\n{name}\n" in printed
    # The draws sit on the prior centre, so no coefficient has moved.
    assert " yes" not in printed


def test_recording_prior_is_the_mean_surface_over_the_fitted_years(saved_fit):
    script, _, priors = saved_fit("C")
    mean, sd = script.prior_of("s_race", priors, start_year=2020, n_year=3)
    surface = np.asarray(priors["s_race_year_logit"])
    sigma = np.asarray(priors["s_race_year_sigma"])
    np.testing.assert_allclose(mean, surface[:, 4:7].mean(axis=1))
    # The yearly priors are independent, so the variance of a mean of three is a ninth
    # of the sum of the variances.
    np.testing.assert_allclose(sd, np.sqrt((sigma[:, 4:7] ** 2).sum(axis=1) / 9))
