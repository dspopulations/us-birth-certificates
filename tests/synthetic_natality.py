"""A small synthetic ``us_births`` table with the columns that the loader reads.

Every value is random. Column types match the project database, and the codes
stay within the ranges that ``load_predictors_data`` accepts.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

_YES_NO = (
    ("rf_pdiab", "rf_gdiab", "rf_phype", "rf_ghype", "rf_ehype", "rf_ppterm")
    + ("rf_inftr", "rf_fedrg", "rf_artec", "ld_indl", "ld_augm", "wic")
    + ("ab_aven1", "ab_aven6", "ab_nicu", "ab_surf", "ab_anti", "ab_seiz")
    + ("ca_anen", "ca_mnsb", "ca_cchd", "ca_cdh", "ca_omph", "ca_gast")
    + ("ca_limb", "ca_cleft", "ca_clpal", "ca_hypo")
)

# Column: (type, lowest code, highest code).
_CODES = {
    "dob_mm": ("UTINYINT", 1, 12),
    "dob_wk": ("UTINYINT", 1, 7),
    "bfacil3": ("UTINYINT", 1, 3),
    "dbwt": ("USMALLINT", 1500, 4800),
    "dplural": ("UTINYINT", 1, 2),
    "precare": ("UTINYINT", 0, 10),
    "gestrec10": ("UTINYINT", 1, 10),
    "pwgt_r": ("USMALLINT", 90, 300),
    "wtgain": ("UTINYINT", 0, 98),
    "no_risks": ("UTINYINT", 0, 1),
    "me_pres": ("UTINYINT", 1, 3),
    "dmeth_rec": ("UTINYINT", 1, 2),
    "apgar5": ("UTINYINT", 0, 10),
    "apgar10": ("UTINYINT", 0, 10),
    "no_abnorm": ("UTINYINT", 0, 1),
    "no_congen": ("UTINYINT", 0, 1),
    "mage_c": ("UTINYINT", 15, 49),
    "meduc": ("UTINYINT", 1, 8),
    "mracehisp": ("UTINYINT", 1, 8),
    "fagecomb": ("UTINYINT", 16, 70),
    "feduc": ("UTINYINT", 1, 8),
    "fracehisp": ("UTINYINT", 1, 8),
    "pay_rec": ("UTINYINT", 1, 4),
}


def natality_frame(n: int = 2_000, *, seed: int = 0) -> pd.DataFrame:
    """Return ``n`` births for 2023 and 2024, about 5% with a recorded diagnosis.

    The diagnosis depends on maternal age, NICU admission and heart defects.
    Few births have a distinct date and time, as in the national files.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            name: rng.integers(low, high + 1, n)
            for name, (_, low, high) in _CODES.items()
        }
    )
    for name in _YES_NO:
        frame[name] = rng.choice(["Y", "N"], n, p=[0.1, 0.9])
    frame["sex"] = rng.choice(["M", "F"], n)
    frame["ca_disor"] = "N"
    frame["bmi"] = rng.integers(180, 400, n) / 10
    frame["dob_tt"] = rng.choice([800, 1300], n)
    frame["year"] = np.repeat([2023, 2024], [n // 2, n - n // 2])
    frame.insert(0, "id", frame["year"] * 1_000_000 + np.arange(n))

    logit = (
        -5.0
        + 0.06 * (frame["mage_c"] - 25)
        + 2.0 * (frame["ab_nicu"] == "Y")
        + 2.0 * (frame["ca_cchd"] == "Y")
    )
    recorded = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
    frame["ca_down"] = np.where(recorded, rng.choice(["C", "P"], n), "N")
    frame["ca_downs"] = None
    frame["uca_downs"] = None
    frame["down_ind"] = recorded.astype(int)
    return frame


def write_us_births(path: Path, frame: pd.DataFrame) -> Path:
    """Save ``frame`` as the ``us_births`` table, with its rows in this order."""
    types = {name: code[0] for name, code in _CODES.items()}
    types |= dict.fromkeys(
        (*_YES_NO, "sex", "ca_disor", "ca_down", "ca_downs"), "VARCHAR"
    )
    types |= {
        "id": "BIGINT",
        "year": "USMALLINT",
        "dob_tt": "USMALLINT",
        "bmi": "DECIMAL(3,1)",
        "uca_downs": "UTINYINT",
        "down_ind": "UTINYINT",
    }
    columns = ", ".join(f"CAST({name} AS {types[name]}) AS {name}" for name in frame)
    con = duckdb.connect(str(path))
    try:
        con.register("frame", frame)
        con.execute(f"CREATE TABLE us_births AS SELECT {columns} FROM frame")
    finally:
        con.close()
    return path
