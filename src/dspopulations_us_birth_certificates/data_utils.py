import re
from collections.abc import Iterator
from typing import Any

import duckdb
import pandas as pd


def iter_rows(frame: pd.DataFrame, *, index: bool = True) -> Iterator[Any]:
    """Yield the named tuples from ``frame.itertuples()``.

    pandas annotates each row as ``tuple[Any, ...]``, so a type checker rejects
    column attributes such as ``row.year``. This wrapper types each row as
    ``Any`` and yields the same rows.
    """
    return iter(frame.itertuples(index=index))


def required_row(row: tuple[Any, ...] | None) -> tuple[Any, ...]:
    """Return a DuckDB ``fetchone()`` result, or raise if the query found no row."""
    if row is None:
        raise LookupError("The query returned no rows")
    return row


def check_identifier(name: str, kind: str = "column") -> str:
    """Return ``name`` if it is a plain SQL identifier, otherwise raise.

    Scripts put column and table names from the command line into SQL text.
    ``fullmatch`` also rejects a trailing newline, which ``$`` accepts.
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid {kind} name: {name!r}")
    return name


def load_predictors_data(
    from_year: int = 1989,
    to_year: int = 9999,
    include_unknown: bool = False,
    confirmed_only: bool = False,
    db_path: str = "../data/us_births.db",
) -> pd.DataFrame:
    """Load the recorded label and the classifier's candidate predictors.

    Pending ('P') cases count as positive in ``ca_down_c_p_n``. With
    ``confirmed_only`` they are left out and the label is ``ca_down_c_n``.

    Rows come back in one fixed order, because the seeded training/validation
    split depends on it. Many births share the date and time keys, so ``id``
    breaks the ties.
    """
    target_col = "ca_down_c_n" if confirmed_only else "ca_down_c_p_n"
    # Without its own branch, a pending case would fall through to
    # ``uca_downs``, which some years also hold and which counts it as a case.
    pending_label = "NULL" if confirmed_only else "1::UTINYINT"
    # When confirmed_only is set, P rows must be dropped regardless of
    # include_unknown, so the NULL filter always applies.
    target_filter_sql = (
        f"AND {target_col} IS NOT NULL" if confirmed_only or not include_unknown else ""
    )

    con = duckdb.connect(db_path, read_only=True)

    df = con.execute(
        f"""
        SELECT
            id,
            -- (training label) 1 if C (or P unless confirmed_only), 0 if N;
            -- U and missing are 0 with include_unknown, otherwise NULL
            CASE
                WHEN COALESCE (ca_down, ca_downs) = 'C' THEN 1::UTINYINT
                WHEN COALESCE (ca_down, ca_downs) = 'P' THEN {pending_label}
                WHEN COALESCE (ca_down, ca_downs) = 'N' THEN 0::UTINYINT
                WHEN COALESCE (ca_down, ca_downs) = 'U' AND {include_unknown} THEN 0::UTINYINT
                WHEN uca_downs = 1 THEN 1::UTINYINT
                WHEN uca_downs = 2 THEN 0::UTINYINT
                WHEN uca_downs = 9 AND {include_unknown} THEN 0::UTINYINT
                WHEN ca_down IS NULL AND ca_downs IS NULL AND uca_downs IS NULL AND {include_unknown} THEN 0::UTINYINT
                ELSE NULL
            END AS {target_col},
            -- ==================== date of birth ====================
            year,
            -- month of birth
            dob_mm,
            -- day of week of birth (1-7)
            dob_wk,
            -- time of birth (0: AM, 1: PM, 2: not stated)
            CASE
                WHEN dob_tt >= 0 AND dob_tt <= 1159 THEN 0::UTINYINT
                WHEN dob_tt >= 1200 AND dob_tt <= 2359 THEN 1::UTINYINT
                WHEN dob_tt = 9999 THEN 2::UTINYINT
                ELSE NULL
            END AS dob_tt_pm,
            -- ==================== birth location ====================
            -- birth place (1: hospital, 2: not hospital, 3: unknown/not stated)
            bfacil3,
            -- ==================== characteristics of baby ====================
            -- sex of baby
            CASE
                WHEN sex = 'M' THEN 1::UTINYINT
                WHEN sex = 'F' THEN 0::UTINYINT
                ELSE NULL
            END AS sex,
            -- birth weight (grams)
            CASE
                WHEN dbwt >= 227 AND dbwt <= 8165 THEN dbwt
                -- we ignore "Not stated" as we treat this variable as numeric rather than categorical
                ELSE NULL
            END AS dbwt,
            -- ==================== characteristics of pregnancy ====================
            -- plurality (1: single... 4 quadpruplet or higher)
            dplural,
            -- month prenatal care began (1 to 10, 0: no prenatal care)
            CASE
                WHEN precare >= 0 AND precare <= 10 THEN precare
                WHEN precare = 99 THEN precare
                ELSE NULL
            END AS precare,
            -- combined gestation estimate
            CASE
                WHEN gestrec10 >= 1 AND gestrec10 <= 10 THEN gestrec10
                WHEN gestrec10 = 99 THEN gestrec10
                ELSE NULL
            END AS gestrec10,
            -- pre-pregnancy weight recode (in pounds)
            CASE
                WHEN pwgt_r >= 75 AND pwgt_r <= 375 THEN pwgt_r
                -- we ignore "Unknown or not stated" as we treat this variable as numeric rather than categorical
                ELSE NULL
            END AS pwgt_r,
            -- weight gain in pounds (98 = 98+)
            CASE
                WHEN wtgain >= 0 AND wtgain <= 98 THEN wtgain
                -- we ignore "Unknown or not stated" as we treat this variable as numeric rather than categorical
                ELSE NULL
            END AS wtgain,
            -- maternal body mass index
            CASE
                WHEN bmi >= 13.0 AND bmi <= 69.9 THEN bmi
                -- we ignore "Unknown or not stated" as we treat this variable as numeric rather than categorical
                ELSE NULL
            END
            AS bmi,
            -- ==================== pregnancy risk factors ====================
            -- pre-pregnancy diabetes
            CASE
                WHEN rf_pdiab = 'Y' THEN 1::UTINYINT
                WHEN rf_pdiab = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_pdiab,
            -- gestational diabetes
            CASE
                WHEN rf_gdiab = 'Y' THEN 1::UTINYINT
                WHEN rf_gdiab = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_gdiab,
            -- pre-pregnancy hypertension
            CASE
                WHEN rf_phype = 'Y' THEN 1::UTINYINT
                WHEN rf_phype = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_phype,
            -- gestational hypertension
            CASE
                WHEN rf_ghype = 'Y' THEN 1::UTINYINT
                WHEN rf_ghype = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_ghype,
            -- hypertension eclampsia
            CASE
                WHEN rf_ehype = 'Y' THEN 1::UTINYINT
                WHEN rf_ehype = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_ehype,
            -- previous preterm birth
            CASE
                WHEN rf_ppterm = 'Y' THEN 1::UTINYINT
                WHEN rf_ppterm = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_ppterm,
            -- infertility treatment used
            CASE
                WHEN rf_inftr = 'Y' THEN 1::UTINYINT
                WHEN rf_inftr = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_inftr,
            -- fertility enhancing drugs
            CASE
                WHEN rf_fedrg = 'Y' THEN 1::UTINYINT
                WHEN rf_fedrg = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_fedrg,
            -- asst. reproductive technology
            CASE
                WHEN rf_artec = 'Y' THEN 1::UTINYINT
                WHEN rf_artec = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS rf_artec,
            -- no risk factors reported
            CASE
                WHEN no_risks <= 1 THEN no_risks
                ELSE NULL
            END AS no_risks,
            -- ==================== labor and delivery ====================
            -- induction of labor
            CASE
                WHEN ld_indl = 'Y' THEN 1::UTINYINT
                WHEN ld_indl = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ld_indl,
            -- augmentation of labor
            CASE
                WHEN ld_augm = 'Y' THEN 1::UTINYINT
                WHEN ld_augm = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ld_augm,
            -- fetal presentation at delivery
            CASE
                WHEN me_pres >= 1 AND me_pres <= 3 THEN me_pres
                WHEN me_pres = 9 THEN me_pres
                ELSE NULL
            END AS me_pres,
            -- delivery method recode
            CASE
                WHEN dmeth_rec >= 1 AND dmeth_rec <= 2 THEN dmeth_rec
                WHEN dmeth_rec = 9 THEN dmeth_rec
                ELSE NULL
            END AS dmeth_rec,
            -- ==================== newborn health ====================
            -- five minute apgar score (valid range 0-10; 99 = not stated)
            CASE
                WHEN apgar5 >= 0 AND apgar5 <= 10 THEN apgar5
                WHEN apgar5 = 99 THEN apgar5
                ELSE NULL
            END AS apgar5,
            -- ten minute apgar score (valid range 0-10; 99 = not stated)
            CASE
                WHEN apgar10 >= 0 AND apgar10 <= 10 THEN apgar10
                WHEN apgar10 = 99 THEN apgar10
                ELSE NULL
            END AS apgar10,
            -- assisted ventilation (immediately)
            CASE
                WHEN ab_aven1 = 'Y' THEN 1::UTINYINT
                WHEN ab_aven1 = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_aven1,
            -- assisted ventilation > 6 hrs
            CASE
                WHEN ab_aven6 = 'Y' THEN 1::UTINYINT
                WHEN ab_aven6 = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_aven6,
            -- admitted to nicu
            CASE
                WHEN ab_nicu = 'Y' THEN 1::UTINYINT
                WHEN ab_nicu = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_nicu,
            -- surfactant
            CASE
                WHEN ab_surf = 'Y' THEN 1::UTINYINT
                WHEN ab_surf = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_surf,
            -- antibiotics for newborn
            CASE
                WHEN ab_anti = 'Y' THEN 1::UTINYINT
                WHEN ab_anti = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_anti,
            -- seizures
            CASE
                WHEN ab_seiz = 'Y' THEN 1::UTINYINT
                WHEN ab_seiz = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ab_seiz,
            -- no_abnorm
            CASE
                WHEN no_abnorm >= 0 AND no_abnorm <= 1 THEN no_abnorm
                WHEN no_abnorm = 9 THEN no_abnorm
                ELSE NULL
            END AS no_abnorm,
            -- ==================== identified disorders ====================
            -- suspected chromosomal disorder
            CASE
                WHEN ca_disor = 'C' THEN 1::UTINYINT
                WHEN ca_disor = 'P' THEN 2::UTINYINT
                WHEN ca_disor = 'N' THEN 0::UTINYINT
                ELSE NULL
            END
            AS ca_disor,
            -- anencephaly
            CASE
                WHEN ca_anen = 'Y' THEN 1::UTINYINT
                WHEN ca_anen = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_anen,
            -- meningomyelocele / spina bifida
            CASE
                WHEN ca_mnsb = 'Y' THEN 1::UTINYINT
                WHEN ca_mnsb = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_mnsb,
            -- congenital heart defect
            CASE
                WHEN ca_cchd = 'Y' THEN 1::UTINYINT
                WHEN ca_cchd = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_cchd,
            -- ca_cdh
            CASE
                WHEN ca_cdh = 'Y' THEN 1::UTINYINT
                WHEN ca_cdh = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_cdh,
            -- omphalocele
            CASE
                WHEN ca_omph = 'Y' THEN 1::UTINYINT
                WHEN ca_omph = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_omph,
            -- gastroschisis
            CASE
                WHEN ca_gast = 'Y' THEN 1::UTINYINT
                WHEN ca_gast = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_gast,
            -- limb reduction defect
            CASE
                WHEN ca_limb = 'Y' THEN 1::UTINYINT
                WHEN ca_limb = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_limb,
            -- cleft lip w/ or w/o cleft palate
            CASE
                WHEN ca_cleft = 'Y' THEN 1::UTINYINT
                WHEN ca_cleft = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_cleft,
            -- cleft palate alone
            CASE
                WHEN ca_clpal = 'Y' THEN 1::UTINYINT
                WHEN ca_clpal = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_clpal,
            -- Hypospadias
            CASE
                WHEN ca_hypo = 'Y' THEN 1::UTINYINT
                WHEN ca_hypo = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS ca_hypo,
            -- no_congen
            CASE
                WHEN no_congen >= 0 AND no_congen <= 1 THEN no_congen
                WHEN no_congen = 9 THEN no_congen
                ELSE NULL
            END AS no_congen,
            -- ==================== maternal characteristics ====================
            -- maternal age in years
            mage_c,
            -- maternal education
            CASE
                WHEN meduc >= 0 AND meduc < 10 THEN meduc
                ELSE NULL
            END AS meduc,
            -- maternal race
            CASE
                WHEN  mracehisp >= 1 AND mracehisp <= 8 THEN mracehisp
                ELSE NULL
            END AS mracehisp,
            -- ==================== paternal characteristics ====================
            -- father's combined age in years
            CASE
                WHEN fagecomb >= 9 AND fagecomb < 99 THEN fagecomb
                ELSE NULL
            END AS fagecomb,
            -- paternal education
            CASE
                WHEN  feduc < 9 THEN feduc
                ELSE NULL
            END AS feduc,
            -- paternal race
            CASE
                WHEN  fracehisp >= 1 AND fracehisp <= 10 THEN fracehisp
                ELSE NULL
            END AS fracehisp,
            -- ==================== socio-economic indicators ====================
            -- payment source recode
            CASE
                WHEN  pay_rec < 5 THEN pay_rec
                ELSE NULL
            END AS pay_rec,
            -- supplemental nutrition program for women, infants, and children
            CASE
                WHEN wic = 'Y' THEN 1::UTINYINT
                WHEN wic = 'N' THEN 0::UTINYINT
                ELSE NULL
            END AS wic
        FROM
            us_births
        WHERE year >= {from_year} AND year <= {to_year} {target_filter_sql}
        ORDER BY
            year, dob_mm, dob_wk, dob_tt, id
        """
    ).df()

    con.close()

    return df
