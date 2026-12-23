"""USBC10 model family: certificate predictors of a recorded diagnosis.

Each variant records its own ``selection_steps``. ``selection_history()``
on the base class walks the MRO to give the full decision chain.

- ``USBC10_M0``: all initial predictors.
- ``USBC10_M1``: ``M0`` without the features in ``_M1_FEATURES_REMOVED``.
- ``USBC10_M2``: the features of ``M1``, kept as a separate comparison fit.

The April 2026 feature selection in every family used permutation importance
on an enriched validation sample without sampling weights. Those scores do not
estimate the loss of average precision on the full validation set, and even
their signs can be wrong. ``build_explain_set`` explains why, and the pipeline
now weights the sample. The selected features stay as they were, so that the
published fits can be repeated. A new selection should use weighted scores.
"""

from __future__ import annotations

from datetime import date

from dspopulations_us_birth_certificates.models.base_model import ModelDefinition
from dspopulations_us_birth_certificates.models.common import (
    SelectionStep,
    ShapScatterSpec,
    prune_features,
)
from dspopulations_us_birth_certificates.variables import Variables as vars

# Shared with usbc11.py: both families are binary LightGBM classifiers with
# the same objective-level configuration; only the tuned params differ.
DEFAULT_BASE_PARAMS: dict = {
    "objective": "binary",
    "metric": ["average_precision", "binary_logloss"],
    "boosting_type": "gbdt",
    "max_bin": 255,
    "scale_pos_weight": 1,
    "force_col_wise": True,
}

# From an Optuna search on USBC10_M1 with the reporting profile (200 trials,
# 50,000 boosting rounds, nine years). To repeat it, run
# `python scripts/tune_model.py usbc10_m1 --profile reporting`.
# `_USBC11_PARAMS` holds the same values. That is not a copying error: in both
# searches the best trial was the second random start-up draw of seed 47.
_USBC10_PARAMS: dict = {
    "learning_rate": 0.01720685773741596,
    "num_leaves": 64,
    "min_data_in_leaf": 537,
    "min_gain_to_split": 0.09872595484881053,
    "feature_fraction": 0.7201745741445154,
    "bagging_fraction": 0.8563422711241703,
    "bagging_freq": 4,
    "lambda_l1": 4.6714020036883115e-07,
    "lambda_l2": 1.7978023398871819,
}


# Shared with usbc11.py.
DEFAULT_TRAIN_CONFIG: dict = {
    "training_split": 0.8,
    "verbosity": 1,
    "log_period": 10,
}


_M0_NUMERIC: tuple[str, ...] = (
    vars.YEAR,
    vars.DBWT,
    vars.WTGAIN,
    vars.BMI,
    vars.MAGE_C,
    vars.FAGECOMB,
)

_M0_CATEGORICAL: tuple[str, ...] = (
    vars.BFACIL3,
    vars.SEX,
    vars.PRECARE,
    vars.GESTREC10,
    vars.RF_PDIAB,
    vars.RF_GDIAB,
    vars.RF_PHYPE,
    vars.RF_GHYPE,
    vars.RF_EHYPE,
    vars.RF_PPTERM,
    vars.RF_INFTR,
    vars.RF_FEDRG,
    vars.RF_ARTEC,
    vars.LD_INDL,
    vars.LD_AUGM,
    vars.ME_PRES,
    vars.DMETH_REC,
    vars.APGAR5,
    vars.APGAR10,
    vars.AB_AVEN1,
    vars.AB_AVEN6,
    vars.AB_NICU,
    vars.AB_SURF,
    vars.AB_ANTI,
    vars.AB_SEIZ,
    vars.CA_ANEN,
    vars.CA_MNSB,
    vars.CA_CCHD,
    vars.CA_CDH,
    vars.CA_OMPH,
    vars.CA_GAST,
    vars.CA_LIMB,
    vars.CA_CLEFT,
    vars.CA_CLPAL,
    vars.CA_HYPO,
    vars.CA_DISOR,
    vars.MEDUC,
    vars.MRACEHISP,
    vars.FEDUC,
    vars.FRACEHISP,
    vars.PAY_REC,
    vars.WIC,
)


# Features dropped between M0 and M1 on 2026-04-23. The importance threshold was
# a loss of 1e-4 in average precision, measured without sampling weights (see
# the module docstring).
_M1_FEATURES_REMOVED: tuple[str, ...] = (
    # Unweighted importance below the threshold:
    "sex",
    "ca_mnsb",
    "ld_augm",
    "rf_ppterm",
    "wic",
    "ca_anen",
    "ld_indl",
    "rf_ehype",
    "rf_pdiab",
    "ca_gast",
    "ca_limb",
    "ab_surf",
    "ca_cleft",
    "ca_hypo",
    "ca_cdh",
    "rf_gdiab",
    "ab_seiz",
    "fracehisp",
    "ca_omph",
    "rf_artec",
    "rf_fedrg",
    "ca_clpal",
    "apgar10",
    # Distance correlation of 0.75 with mage_c, which scored far higher:
    "fagecomb",
)

_M1_CATEGORICAL: tuple[str, ...] = prune_features(_M0_CATEGORICAL, _M1_FEATURES_REMOVED)
_M1_NUMERIC: tuple[str, ...] = prune_features(_M0_NUMERIC, _M1_FEATURES_REMOVED)


class USBC10_M0(ModelDefinition):
    """All initial predictors from 2016–2024 NVSS natality data."""

    model_id = "usbc10_m0"
    variant_of = None
    target_var = "ca_down_c_p_n"
    numeric_features = _M0_NUMERIC
    categorical_features = _M0_CATEGORICAL
    base_params = DEFAULT_BASE_PARAMS
    params = _USBC10_PARAMS
    train_config = DEFAULT_TRAIN_CONFIG
    year_range = (2016, 2024)
    include_unknown = True
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 17),
            rationale=(
                "Initial baseline: all 2016+ NVSS fields considered plausible "
                "predictors of recorded DS live births."
            ),
            features_added=_M0_NUMERIC + _M0_CATEGORICAL,
        ),
    )
    shap_scatter_specs = (
        ShapScatterSpec(
            x_feature="year",
            colour_by_feature="mage_c",
            description="Year coloured by maternal age.",
        ),
    )
    notes = "All initial predictors; baseline for the USBC10 family."


class USBC10_M1(USBC10_M0):
    """``M0`` without the features dropped on 2026-04-23."""

    model_id = "usbc10_m1"
    year_range = (2016, 2025)
    variant_of = "usbc10_m0"
    numeric_features = _M1_NUMERIC
    categorical_features = _M1_CATEGORICAL
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 23),
            rationale=(
                "Selected again after the correction of the Apgar scores. Drops "
                "the features whose permutation loss of average precision was "
                "below 1e-4 in a test-profile fit of USBC10_M0. Also drops "
                "`fagecomb`, which has a distance correlation of 0.75 with "
                "`mage_c` and scored far lower. Keeps `apgar5`, which the "
                "earlier data had reduced to almost one value. The importances "
                "came from an enriched sample without sampling weights, so they "
                "do not estimate the loss on the full validation set."
            ),
            features_removed=_M1_FEATURES_REMOVED,
        ),
    )
    notes = "USBC10_M0 with 24 predictors, selected after the Apgar correction."


class USBC10_M2(USBC10_M1):
    """The features of M1, kept as a separate comparison fit."""

    model_id = "usbc10_m2"
    # Retain the historical comparison variant's original period.
    year_range = (2016, 2024)
    variant_of = "usbc10_m1"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 17),
            rationale=(
                "Keep M1's features and fit them again with the longer boosting "
                "of the reporting profile."
            ),
        ),
    )
    # A scatter plot can use only features that the variant keeps.
    shap_scatter_specs = USBC10_M1.shap_scatter_specs + (
        ShapScatterSpec(
            x_feature="bmi",
            colour_by_feature="mage_c",
            description="BMI coloured by maternal age.",
        ),
        ShapScatterSpec(
            x_feature="ab_nicu",
            colour_by_feature="ab_aven1",
            description="NICU coloured by assisted ventilation.",
        ),
        ShapScatterSpec(
            x_feature="ca_cchd",
            colour_by_feature="ab_nicu",
            description="CCHD coloured by NICU admission.",
        ),
    )
    notes = "The features of USBC10_M1, fitted with longer boosting."
