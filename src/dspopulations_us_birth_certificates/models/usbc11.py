"""USBC11 model family: clinical features and maternal age only.

This diagnostic variant of USBC10 removes parental sociodemographic features:
race and ethnicity, education, payer and paternal age. It tests whether the
distribution of race and payer among the births that USBC10 selects comes from
who gets a recorded diagnosis, because the training label is a recorded one.

Recording varies with some of these features:

- Boulet et al. (2011): the sensitivity of birth certificates varies with
  maternal race, education and hospital characteristics.
- Egan et al. (2004, 2011): the reported share of expected live births varies
  with maternal age, region, education and race.
- Salemi et al. (2017): sensitivity did not improve after the 2003 certificate.

Both families use the same label and the same quota for each year and month.
A distribution from USBC11 depends less on features tied to recording. It still
describes births selected by a classifier, not verified missed cases.

``USBC11_M0`` starts from ``USBC10_M0``, so it does not inherit the feature
selection of ``USBC10_M1``. ``USBC11_M1`` drops features that scored low in
``USBC11_M0``. ``usbc10.py`` describes the limits of the scores.
"""

from __future__ import annotations

from datetime import date

from dspopulations_us_birth_certificates.models.common import (
    SelectionStep,
    ShapScatterSpec,
    prune_features,
)
from dspopulations_us_birth_certificates.models.usbc10 import (
    DEFAULT_BASE_PARAMS,
    DEFAULT_TRAIN_CONFIG,
    USBC10_M0,
)

# From an Optuna search on USBC11_M0 with the test profile. They equal
# `_USBC10_PARAMS`, because in both searches the best trial was the second
# random start-up draw of seed 47.
_USBC11_PARAMS: dict = {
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

# From an Optuna search on USBC11_M1 with the reporting profile (200 trials,
# 50,000 boosting rounds, nine years). To repeat it, run
# `python scripts/tune_model.py usbc11_m1 --profile reporting`.
_USBC11_M1_PARAMS: dict = {
    "learning_rate": 0.009887010227021193,
    "num_leaves": 82,
    "min_data_in_leaf": 596,
    "min_gain_to_split": 0.28656268185372236,
    "feature_fraction": 0.7086363648514096,
    "bagging_fraction": 0.8650825279896867,
    "bagging_freq": 4,
    "lambda_l1": 0.00027479065008141645,
    "lambda_l2": 1.5712030842124038,
}

# Sociodemographic features excluded vs. USBC10_M0.
_SOCIODEMO_FEATURES_REMOVED: tuple[str, ...] = (
    "mracehisp",
    "meduc",
    "fracehisp",
    "feduc",
    "pay_rec",
    "fagecomb",
)

_M0_NUMERIC: tuple[str, ...] = prune_features(
    USBC10_M0.numeric_features, _SOCIODEMO_FEATURES_REMOVED
)
_M0_CATEGORICAL: tuple[str, ...] = prune_features(
    USBC10_M0.categorical_features, _SOCIODEMO_FEATURES_REMOVED
)


# Features dropped between USBC11_M0 and USBC11_M1 on 2026-04-24. Their
# permutation loss of average precision was below 1e-4, measured without
# sampling weights (see ``usbc10.py``).
_M1_FEATURES_REMOVED: tuple[str, ...] = (
    "rf_pdiab",
    "rf_gdiab",
    "rf_ehype",
    "rf_ppterm",
    "rf_fedrg",
    "rf_artec",
    "ld_augm",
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
    "ca_hypo",
    "wic",
)

_M1_NUMERIC: tuple[str, ...] = prune_features(_M0_NUMERIC, _M1_FEATURES_REMOVED)
_M1_CATEGORICAL: tuple[str, ...] = prune_features(_M0_CATEGORICAL, _M1_FEATURES_REMOVED)


class USBC11_M0(USBC10_M0):
    """USBC10_M0 without parental sociodemographic features."""

    model_id = "usbc11_m0"
    variant_of = "usbc10_m0"
    numeric_features = _M0_NUMERIC
    categorical_features = _M0_CATEGORICAL
    base_params = DEFAULT_BASE_PARAMS
    params = _USBC11_PARAMS
    train_config = DEFAULT_TRAIN_CONFIG
    predictions_column = "p_ds_lb_pred_02"
    missing_flag_column = "ds_pred_missing_02"
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 24),
            rationale=(
                "Remove race and ethnicity, education, payer and paternal age "
                "from the features of USBC10_M0. The training label is a "
                "recorded diagnosis, so it mixes the chance of Down syndrome "
                "with the chance that a certificate records it. Recording "
                "varies with these features (Boulet et al., 2011; Egan et al., "
                "2011), so a model that uses them can learn who gets a record. "
                "Clinical features are less closely tied to recording. The "
                "removed features then help to describe the births that the "
                "model selects."
            ),
            features_removed=_SOCIODEMO_FEATURES_REMOVED,
        ),
    )
    shap_scatter_specs = (
        ShapScatterSpec(
            x_feature="mage_c",
            colour_by_feature="year",
            description="Maternal age coloured by year.",
        ),
        ShapScatterSpec(
            x_feature="ca_cchd",
            colour_by_feature="ab_nicu",
            description="CCHD coloured by NICU admission.",
        ),
        ShapScatterSpec(
            x_feature="ab_nicu",
            colour_by_feature="ab_aven1",
            description="NICU coloured by assisted ventilation.",
        ),
        ShapScatterSpec(
            x_feature="dbwt",
            colour_by_feature="gestrec10",
            description="Birth weight coloured by gestational age.",
        ),
    )
    notes = (
        "Clinical features and maternal age only. Comparing it with USBC10 shows "
        "how far race, education and payer affect which births are selected."
    )


class USBC11_M1(USBC11_M0):
    """``USBC11_M0`` without the features dropped on 2026-04-24."""

    model_id = "usbc11_m1"
    year_range = (2016, 2025)
    variant_of = "usbc11_m0"
    numeric_features = _M1_NUMERIC
    categorical_features = _M1_CATEGORICAL
    params = _USBC11_M1_PARAMS
    selection_steps = (
        SelectionStep(
            step_date=date(2026, 4, 24),
            rationale=(
                "Drop the categorical features whose permutation loss of average "
                "precision was below 1e-4 in a test-profile fit of USBC11_M0. "
                "All numeric features stay. The importances came from an "
                "enriched sample without sampling weights, so they do not "
                "estimate the loss on the full validation set."
            ),
            features_removed=_M1_FEATURES_REMOVED,
        ),
    )
    notes = (
        "USBC11_M0 with 23 predictors (5 numeric and 18 categorical), selected "
        "after the Apgar correction."
    )
