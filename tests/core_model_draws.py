"""Draws from the registered core models, for tests of code that reads fits."""

from __future__ import annotations

from typing import Any

import pandas as pd

from dspopulations_us_birth_certificates.selection.core_simulation import (
    simulation_design,
)
from dspopulations_us_birth_certificates.selection.sampling import sample_model_prior


def prior_draws(
    model_id: str, *, draws: int = 20
) -> tuple[pd.DataFrame, dict[str, Any], Any]:
    """Return small cells, the saved config and prior draws of every variable.

    Half of each cell's births are on each certificate version in every year, so
    yearly recording changes occur on both. The rows are not in grid order.
    """
    design, specification = simulation_design(model_id)
    half = design.assign(N_cell=design["N_cell"] // 2)
    cells = pd.concat([half.assign(revised=value) for value in (1, 0)])
    cells = cells.reset_index(drop=True)
    drawn = sample_model_prior(specification.build(cells), draws=draws, random_seed=3)
    return cells, specification.to_config().to_dict(), drawn.prior.to_dataset()
