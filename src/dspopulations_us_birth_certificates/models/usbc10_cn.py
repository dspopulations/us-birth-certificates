"""USBC10 confirmed-only variants: train on ``ca_down = 'C'``.

``USBC10_M0_CN`` has the features of ``USBC10_M0`` and leaves pending (``'P'``)
births out of the training data. Wallace et al. (2024) report that about 21% of
birth-certificate Down syndrome codes fail chart review. Pending codes are a
plausible source of many of those false positives. This variant tests whether a
label without them changes which unrecorded births the model selects.

``USBC10_M1_CN`` drops features that scored low in ``USBC10_M0_CN``. It starts
from ``USBC10_M0`` rather than ``USBC10_M1``, whose features were selected
under the other label. ``usbc10.py`` describes the limits of the scores.
"""

from __future__ import annotations

from datetime import date

from dspopulations_us_birth_certificates.models.common import (
    SelectionStep,
    prune_features,
)
from dspopulations_us_birth_certificates.models.usbc10 import USBC10_M0

# From an Optuna search on USBC10_M1_CN with the reporting profile (200 trials,
# 50,000 boosting rounds, nine years). To repeat it, run
# `python scripts/tune_model.py usbc10_m1_cn --profile reporting`.
_USBC10_CN_PARAMS: dict = {
    "learning_rate": 0.017611067651380975,
    "num_leaves": 78,
    "min_data_in_leaf": 507,
    "min_gain_to_split": 0.18220994215266872,
    "feature_fraction": 0.7488234311216709,
    "bagging_fraction": 0.8570140617352552,
    "bagging_freq": 4,
    "lambda_l1": 4.3675423264507757e-07,
    "lambda_l2": 0.12848472888514878,
}


# Features dropped between M0_CN and M1_CN on 2026-04-24. The importance
# threshold was a loss of 1e-4 in average precision, measured without sampling
# weights (see ``usbc10.py``).
_M1_CN_FEATURES_REMOVED: tuple[str, ...] = (
    # Numeric, unweighted importance below the threshold:
    "bmi",
    # Numeric, distance correlation of 0.75 with mage_c:
    "fagecomb",
    # Categorical, unweighted importance below the threshold:
    "mracehisp",
    "bfacil3",
    "ab_anti",
    "ld_indl",
    "rf_ehype",
    "ca_omph",
    "rf_pdiab",
    "sex",
    "me_pres",
    "ca_clpal",
    "apgar10",
    "ab_surf",
    "ca_anen",
    "ca_gast",
    "ab_seiz",
    "ca_cdh",
    "rf_fedrg",
    "ca_cleft",
    "rf_gdiab",
    "ca_hypo",
    "rf_ppterm",
    "rf_inftr",
    "rf_artec",
    "ca_limb",
    "ca_mnsb",
    "fracehisp",
    "wic",
    "pay_rec",
    "rf_phype",
)

_M1_CN_CATEGORICAL: tuple[str, ...] = prune_features(
    USBC10_M0.categorical_features, _M1_CN_FEATURES_REMOVED
)
_M1_CN_NUMERIC: tuple[str, ...] = prune_features(
    USBC10_M0.numeric_features, _M1_CN_FEATURES_REMOVED
)


class USBC10_M0_CN(USBC10_M0):
    """USBC10_M0 trained without pending births."""

    model_id = "usbc10_m0_cn"
    variant_of = "usbc10_m0"
    target_var = "ca_down_c_n"
    confirmed_only = True
    params = _USBC10_CN_PARAMS
    # Separate prediction + flag columns so the C-only run does not
    # overwrite the C+P usbc10 predictions.
    predictions_column = "p_ds_lb_pred_11"
    missing_flag_column = "ds_pred_missing_11"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 21),
            rationale=(
                "Count only confirmed cases (ca_down = 'C') as positive and "
                "leave pending cases ('P') out of the data, rather than treat "
                "them as negative. Wallace et al. (2024) report that about 21% "
                "of birth-certificate Down syndrome codes fail chart review. "
                "Pending codes are a plausible source of many of those false "
                "positives. Keeps the features of USBC10_M0, because the M1 "
                "selection was made under the other label."
            ),
        ),
    )
    notes = (
        "USBC10_M0 trained on confirmed cases only. Comparing the two shows how "
        "far pending codes affect which unrecorded births the model selects."
    )


class USBC10_M1_CN(USBC10_M0_CN):
    """``M0_CN`` without the features dropped on 2026-04-24."""

    model_id = "usbc10_m1_cn"
    year_range = (2016, 2025)
    variant_of = "usbc10_m0_cn"
    numeric_features = _M1_CN_NUMERIC
    categorical_features = _M1_CN_CATEGORICAL
    # Separate columns, so that the database can hold both variants.
    predictions_column = "p_ds_lb_pred_13"
    missing_flag_column = "ds_pred_missing_13"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 24),
            rationale=(
                "Selected again after the correction of the Apgar scores. Drops "
                "the features whose permutation loss of average precision was "
                "below 1e-4 in a test-profile fit of USBC10_M0_CN. Also drops "
                "`fagecomb`, which has a distance correlation of 0.75 with "
                "`mage_c`. Unlike the selection for USBC10_M1, it drops `bmi`, "
                "`pay_rec` and `rf_phype`, and keeps `ld_augm`. The importances "
                "came from an enriched sample without sampling weights, so they "
                "do not estimate the loss on the full validation set. Their "
                "negative values do not show that a feature harms the model."
            ),
            features_removed=_M1_CN_FEATURES_REMOVED,
        ),
    )
    notes = (
        "USBC10_M0_CN with 17 predictors (4 numeric and 13 categorical), "
        "selected after the Apgar correction."
    )
