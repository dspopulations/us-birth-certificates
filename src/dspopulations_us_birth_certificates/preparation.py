"""Study derivations for the CDC text import."""

import pathlib

import duckdb
import pandas as pd

from dspopulations_us_birth_certificates import chance
from dspopulations_us_birth_certificates.reference_data import REFERENCE_FILES
from dspopulations_us_birth_certificates.variables import Variables as vars


def add_column(col: str, col_type: str, con: duckdb.DuckDBPyConnection) -> None:
    print(f"Adding column {col} to us_births...")
    con.execute(
        f"""
        ALTER TABLE us_births
            ADD COLUMN IF NOT EXISTS {col} {col_type};
        """
    )


def _add_derived_columns(con: duckdb.DuckDBPyConnection) -> None:
    """Add the empty derived columns that the steps below populate."""
    add_column(vars.YEAR, "USMALLINT", con)
    add_column(vars.MAGE_C, "UTINYINT", con)
    add_column(vars.MRACE_C, "UTINYINT", con)
    add_column(vars.MHISP_C, "UTINYINT", con)
    add_column(vars.MRACEHISP_C, "UTINYINT", con)
    add_column(vars.DOWN_IND, "UTINYINT", con)
    add_column(vars.CA_DOWN_C, "VARCHAR", con)
    add_column(vars.P_DS_LB_WT, "DOUBLE", con)
    add_column(vars.P_DS_LB_NT, "DOUBLE", con)
    add_column(vars.P_DS_LB_WT_MAGE, "DOUBLE", con)
    add_column(vars.P_DS_LB_NT_MAGE, "DOUBLE", con)
    add_column(vars.P_DS_LB_WT_ETHN, "DOUBLE", con)
    add_column(vars.P_DS_LB_NT_ETHN, "DOUBLE", con)
    add_column(vars.P_DS_LB_NT_REDUC, "DOUBLE", con)


def _set_year(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting year...")

    con.execute(
        f"""
        UPDATE us_births
        SET {vars.YEAR} = COALESCE({vars.DOB_YY}, {vars.DATAYEAR});
        """
    )


def _set_ca_down_c(con: duckdb.DuckDBPyConnection) -> None:
    # combine CA_DOWN and CA_DOWNS into CA_DOWN_C

    print("Setting ca_down_c...")

    con.execute(
        f"""
        UPDATE us_births
        SET {vars.CA_DOWN_C} = CASE
            WHEN (COALESCE ({vars.CA_DOWN}, {vars.CA_DOWNS})) IS NOT NULL THEN UPPER(COALESCE ({vars.CA_DOWN}, {vars.CA_DOWNS}))
            WHEN {vars.UCA_DOWNS} = 1 THEN 'C'
            WHEN {vars.UCA_DOWNS} = 2 THEN 'N'
            WHEN {vars.UCA_DOWNS} = 9 THEN 'U'
            WHEN {vars.DOWNS} = 1 THEN 'C'
            WHEN {vars.DOWNS} = 2 THEN 'N'
            WHEN {vars.DOWNS} = 9 THEN 'U' -- 8 (not on certificate) is unmatched and falls through to NULL, distinct from 9 (not classifiable) -> 'U'
            ELSE NULL
        END;
        """
    )


def _set_down_ind(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting down_ind...")

    con.execute(
        f"""
        UPDATE us_births
        SET {vars.DOWN_IND} = CASE
            WHEN UPPER({vars.CA_DOWN_C}) = 'C' OR UPPER({vars.CA_DOWN_C}) = 'P' THEN 1
            WHEN UPPER({vars.CA_DOWN_C}) = 'N' THEN 0
            WHEN {vars.DOWNS} = 1 THEN 1
            WHEN {vars.DOWNS} = 2 THEN 0
            WHEN {vars.UCA_DOWNS} = 1 THEN 1
            WHEN {vars.UCA_DOWNS} = 2 THEN 0
            ELSE NULL
        END;
        """
    )


def _set_mage_c(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting mage_c...")

    # mager (2004+) -> dmage (<=2002) -> mage36+13 (<=2002 recode) ->
    # mager41+13 (2003 only; the 2003 transition file carries none of the
    # first three, so mager41 is the sole single-year age source for 2003,
    # in the same 41-category coding as mage36).
    con.execute(
        f"""
        UPDATE us_births
        SET {vars.MAGE_C} = COALESCE({vars.MAGER}, {vars.DMAGE}, ({vars.MAGE36} + 13), ({vars.MAGER41} + 13));
        """
    )


def _set_p_ds_lb_nt(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting 'p_ds_lb_nt'")

    # Morris maternal-age DS live-birth risk; the formula/constants live in
    # chance.MORRIS_PARAMS so the SQL and Python paths cannot drift.
    con.execute(
        f"""
        UPDATE us_births
        SET {vars.P_DS_LB_NT} = {chance.ds_lb_nt_probability_sql(vars.MAGE_C)};
        """
    )


def _load_reference_csv(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path, table_name: str
) -> None:
    """Copy the reference CSV behind ``table_name`` into a table of that name.

    DuckDB's replacement scan finds ``df`` in this function's local scope.
    """
    csv_path = reference_dir / REFERENCE_FILES[table_name]
    print(f"Reading {csv_path}")
    df = pd.read_csv(csv_path).convert_dtypes()  # noqa: F841 -- read by the SQL below
    keys = (
        ["year", "mracehisp_c"]
        if table_name == "us_births_est_prevalence_ethnicity"
        else ["year"]
    )
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate reference keys in {csv_path}")
    print(f"Creating table {table_name}")
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM df")


def _set_p_ds_lb_wt(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path
) -> None:
    # Per-year surveillance prevalence of DS live births (with terminations).
    # The last 7 rows (2018-2024) are an intentional flat carry-forward of the
    # 2018 value; provenance is summarised in docs/data-preparation.md.
    _load_reference_csv(con, reference_dir, "prevalence_year")

    print("Setting 'p_ds_lb_wt'")

    con.execute(
        """
        UPDATE us_births AS b
        SET p_ds_lb_wt = e.p_ds_lb_wt FROM prevalence_year AS e
        WHERE b.year = e.year;
        """
    )


def _set_mrace_c(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting mrace_c...")

    # The first source that has a value decides, even if its code is not mapped.
    # MRACE15 serves 2014 onwards, MRACEREC 2003-2013 and MRACE 1989-2002.
    # MBRACE serves births without a listed MRACE15 code: about 132,000 blanks
    # in 2014 and the unlisted code 99 in 2015. The codes are listed in
    # previous/us-birth-certificates/data-preparation.md.
    con.execute(
        f"""
        UPDATE us_births
        SET {vars.MRACE_C} = CASE
            -- The 2015 source has 2,923 births with the unlisted code 99.
            -- Treat them as having no MRACE15 value.
            WHEN NULLIF({vars.MRACE15}, 99) IS NOT NULL THEN
                CASE
                    WHEN {vars.MRACE15} IN(1, 2, 3) THEN {vars.MRACE15}
                    WHEN {vars.MRACE15} BETWEEN 4 AND 14 THEN 4
                    WHEN {vars.MRACE15} = 15 THEN 5
                END
            WHEN {vars.MRACEREC} IS NOT NULL THEN
                CASE
                    WHEN {vars.MRACEREC} IN(1, 2, 3, 4) THEN {vars.MRACEREC}
                END
            WHEN {vars.MBRACE} IS NOT NULL THEN
                -- MBRACE has one digit in 2014-2019 (1 White, 2 Black, 3 AIAN,
                -- 4 Asian or Pacific Islander). In 2003-2013 it has two digits:
                -- 01-14 for one race and 21-24 for more than one, but MRACEREC
                -- decides first in those years.
                CASE
                    WHEN {vars.MBRACE} = 1 THEN 1
                    WHEN {vars.MBRACE} = 2 THEN 2
                    WHEN {vars.MBRACE} = 3 THEN 3
                    WHEN {vars.MBRACE} = 4 OR {vars.MBRACE} BETWEEN 5 AND 14 THEN 4
                    WHEN {vars.MBRACE} BETWEEN 21 AND 24 THEN 5
                END
            WHEN {vars.MRACE} IS NOT NULL THEN
                CASE
                    WHEN {vars.MRACE} IN(1, 2, 3) THEN {vars.MRACE}
                    -- In 1989-1991 this includes 08 "Other Asian or Pacific
                    -- Islander" and 09 "All other races". NCHS imputed a listed
                    -- race for code 09 from 1992.
                    WHEN {vars.MRACE} BETWEEN 4 AND 78 THEN 4
                END
            ELSE NULL
        END
        """
    )


def _set_mhisp_c(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting mhisp_c...")

    con.execute(
        f"""
        UPDATE us_births
        SET {vars.MHISP_C} = CASE
            WHEN {vars.MHISP_R} IS NOT NULL THEN
                CASE
                    WHEN {vars.MHISP_R} IN (0, 1, 2, 3) THEN {vars.MHISP_R}
                    WHEN {vars.MHISP_R} BETWEEN 4 AND 5 THEN 4
                    WHEN {vars.MHISP_R} = 9 THEN 5
                END
            WHEN {vars.MHISPX} IS NOT NULL THEN
                CASE
                    WHEN {vars.MHISPX} IN (0, 1, 2, 3) THEN {vars.MHISPX}
                    WHEN {vars.MHISPX} BETWEEN 4 AND 6 THEN 4
                    WHEN {vars.MHISPX} = 9 THEN 5
                END
            WHEN {vars.UMHISP} IS NOT NULL THEN
                CASE
                    WHEN {vars.UMHISP} IN (0, 1, 2, 3) THEN {vars.UMHISP}
                    WHEN {vars.UMHISP} BETWEEN 4 AND 5 THEN 4
                    WHEN {vars.UMHISP} = 9 THEN 5
                END
            WHEN {vars.ORRACEM} IS NOT NULL THEN
                CASE
                    WHEN {vars.ORRACEM} IN (1, 2, 3) THEN {vars.ORRACEM}
                    WHEN {vars.ORRACEM} BETWEEN 6 AND 8 THEN 0
                    WHEN {vars.ORRACEM} BETWEEN 4 AND 5 THEN 4
                    WHEN {vars.ORRACEM} = 9 THEN 5
                END
            ELSE NULL
        END
        """
    )


def _set_mracehisp_c(con: duckdb.DuckDBPyConnection) -> None:
    print("Setting mracehisp_c...")

    con.execute(
        """
        UPDATE us_births
        SET mracehisp_c = CASE
            WHEN mhisp_c BETWEEN 1 AND 4 THEN 5  -- Hispanic (any race)
            WHEN mhisp_c = 5 THEN NULL           -- origin unknown -> NULL
            WHEN mrace_c = 5 THEN 6              -- NH more than one race
            ELSE mrace_c                          -- NH single race 1-4 (or NULL)
        END
        """
    )


def _set_p_ds_lb_wt_mage(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path
) -> None:
    _load_reference_csv(con, reference_dir, "us_births_est_prevalence_age")

    print("Setting p_ds_lb_wt_mage...")

    con.execute(
        """
        UPDATE us_births AS b
        SET p_ds_lb_wt_mage =
                CASE
                    WHEN b.mage_c < 35 THEN e.p_ds_lb_wt_lt35_sv
                    ELSE e.p_ds_lb_wt_gte35_sv
                    END FROM us_births_est_prevalence_age AS e
        WHERE b.year = e.year;
        """
    )


def _set_p_ds_lb_nt_reduc(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path
) -> None:
    _load_reference_csv(con, reference_dir, "reduction_rate_year")

    # The last reduction rates are extrapolated along a straight line, and 2019
    # appears to lie on that line too (see docs/data-preparation.md).
    print("Setting p_ds_lb_nt_reduc")

    con.execute(
        f"""
        UPDATE us_births AS b
        SET {vars.P_DS_LB_NT_REDUC} = b.{vars.P_DS_LB_NT} * (1 - r.reduction)
        FROM reduction_rate_year AS r
        WHERE b.year = r.year;
        """
    )


def _set_ds_case_weight(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path
) -> None:
    _load_reference_csv(con, reference_dir, "ds_case_weights")

    con.execute(
        """
        ALTER TABLE us_births
            ADD COLUMN ds_case_weight DOUBLE
        """
    )

    print("Setting ds_case_weight")

    con.execute(
        """
        UPDATE us_births AS b
        SET ds_case_weight =
                CASE
                    WHEN b.down_ind = 1 AND b.mracehisp_c = 1 THEN w.nhw
                    WHEN b.down_ind = 1 AND b.mracehisp_c = 2 THEN w.nhb
                    WHEN b.down_ind = 1 AND b.mracehisp_c = 3 THEN w.ai_an
                    WHEN b.down_ind = 1 AND b.mracehisp_c = 4 THEN w.as_pi
                    WHEN b.down_ind = 1 AND b.mracehisp_c = 5 THEN w.his
                    WHEN b.down_ind = 1 THEN w.total
                    ELSE 0
                END
        FROM ds_case_weights AS w
        WHERE b.year = w.year;
        """
    )


def derive_columns(
    con: duckdb.DuckDBPyConnection, reference_dir: pathlib.Path = pathlib.Path("data")
) -> None:
    """Populate the existing study definitions without retyping or replacing files.

    The caller supplies a fresh candidate table and owns its transaction. This
    function deliberately does not assign IDs, compact or open any database.
    """
    _add_derived_columns(con)
    _set_year(con)
    _set_ca_down_c(con)
    _set_down_ind(con)
    _set_mage_c(con)
    _set_p_ds_lb_nt(con)
    _set_p_ds_lb_wt(con, reference_dir)
    _set_mrace_c(con)
    _set_mhisp_c(con)
    _set_mracehisp_c(con)
    _set_p_ds_lb_wt_mage(con, reference_dir)
    _set_p_ds_lb_nt_reduc(con, reference_dir)
    _set_ds_case_weight(con, reference_dir)
    # No derivation uses this table yet, so p_ds_lb_wt_ethn and p_ds_lb_nt_ethn
    # stay NULL.
    _load_reference_csv(con, reference_dir, "us_births_est_prevalence_ethnicity")
