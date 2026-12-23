"""USBC11 confirmed-only variants: clinical features, ``ca_down = 'C'``.

``USBC11_M0_CN`` has the features of ``USBC11_M0`` and leaves pending (``'P'``)
births out of the training data. ``USBC11_M1_CN`` drops features that scored low
in ``USBC11_M0_CN``. ``usbc10.py`` describes the limits of the scores. With
USBC10, these variants compare two labels and two feature sets.
"""

from __future__ import annotations

from datetime import date

from dspopulations_us_birth_certificates.models.common import (
    SelectionStep,
    prune_features,
)
from dspopulations_us_birth_certificates.models.usbc11 import USBC11_M0

# From an Optuna search on USBC11_M0_CN with the test profile (50 trials,
# 10,000 boosting rounds, nine years).
_USBC11_CN_PARAMS: dict = {
    "learning_rate": 0.015064508020214277,
    "num_leaves": 87,
    "min_data_in_leaf": 3145,
    "min_gain_to_split": 0.0043019588557071786,
    "feature_fraction": 0.677530739501765,
    "bagging_fraction": 0.9799712169355064,
    "bagging_freq": 5,
    "lambda_l1": 1.0208063974043875e-08,
    "lambda_l2": 3.480596257324116e-06,
}

# From an Optuna search on USBC11_M1_CN with the reporting profile (200 trials,
# 50,000 boosting rounds, nine years). The learning rate is high and the final
# fit stopped at iteration 99. Its validation rows held 1,597 positives. To
# repeat the search, run
# `python scripts/tune_model.py usbc11_m1_cn --profile reporting`.
_USBC11_M1_CN_PARAMS: dict = {
    "learning_rate": 0.05025496780779066,
    "num_leaves": 205,
    "min_data_in_leaf": 3253,
    "min_gain_to_split": 0.1923723563054148,
    "feature_fraction": 0.7558455476716968,
    "bagging_fraction": 0.8752248180085902,
    "bagging_freq": 3,
    "lambda_l1": 7.582388918754272e-07,
    "lambda_l2": 0.0016822348057918435,
}


# Features dropped between USBC11_M0_CN and USBC11_M1_CN on 2026-04-24. Their
# permutation loss of average precision was below 1e-4, measured without
# sampling weights (see ``usbc10.py``).
_M1_CN_FEATURES_REMOVED: tuple[str, ...] = (
    "sex",
    "rf_gdiab",
    "rf_phype",
    "rf_ehype",
    "rf_ppterm",
    "rf_inftr",
    "rf_fedrg",
    "rf_artec",
    "ld_augm",
    "me_pres",
    "apgar10",
    "ab_surf",
    "ab_seiz",
    "ca_anen",
    "ca_mnsb",
    "ca_cdh",
    "ca_omph",
    "ca_gast",
    "ca_limb",
    "ca_cleft",
    "ca_clpal",
    "ca_hypo",
)

_M1_CN_NUMERIC: tuple[str, ...] = prune_features(
    USBC11_M0.numeric_features, _M1_CN_FEATURES_REMOVED
)
_M1_CN_CATEGORICAL: tuple[str, ...] = prune_features(
    USBC11_M0.categorical_features, _M1_CN_FEATURES_REMOVED
)


class USBC11_M0_CN(USBC11_M0):
    """USBC11_M0 trained without pending births."""

    model_id = "usbc11_m0_cn"
    variant_of = "usbc11_m0"
    target_var = "ca_down_c_n"
    confirmed_only = True
    params = _USBC11_CN_PARAMS
    # Separate prediction + flag columns so the C-only run does not
    # overwrite the C+P usbc11 predictions.
    predictions_column = "p_ds_lb_pred_12"
    missing_flag_column = "ds_pred_missing_12"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 21),
            rationale=(
                "Count only confirmed cases (ca_down = 'C') as positive and "
                "leave pending cases ('P') out of the data, for the reasons "
                "given for USBC10_M0_CN. Comparing the two shows the effect of "
                "the sociodemographic features under this label."
            ),
        ),
    )
    notes = (
        "USBC11_M0 trained on confirmed cases only. With USBC10_M0_CN it "
        "completes the comparison of two labels and two feature sets."
    )


class USBC11_M1_CN(USBC11_M0_CN):
    """``USBC11_M0_CN`` without the features dropped on 2026-04-24."""

    model_id = "usbc11_m1_cn"
    year_range = (2016, 2025)
    variant_of = "usbc11_m0_cn"
    numeric_features = _M1_CN_NUMERIC
    categorical_features = _M1_CN_CATEGORICAL
    params = _USBC11_M1_CN_PARAMS
    # Separate columns, so that the database can hold both variants.
    predictions_column = "p_ds_lb_pred_14"
    missing_flag_column = "ds_pred_missing_14"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 24),
            rationale=(
                "Drop the categorical features whose permutation loss of average "
                "precision was below 1e-4 in a test-profile fit of USBC11_M0_CN, "
                "after the correction of the Apgar scores. All numeric features "
                "stay. Unlike USBC11_M1, this keeps `rf_pdiab` and `wic`. The "
                "importances came from an enriched sample without sampling "
                "weights, so they do not estimate the loss on the full "
                "validation set. Their negative values do not show that a "
                "feature harms the model."
            ),
            features_removed=_M1_CN_FEATURES_REMOVED,
        ),
    )
    notes = (
        "USBC11_M0_CN with 20 predictors (5 numeric and 15 categorical), "
        "selected after the Apgar correction."
    )
