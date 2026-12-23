"""Exports data to SPSS format and zips SPSS files."""

import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyreadstat as stats
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import write_atomically


def read_for_spss(source):
    """Keep the CDC decimal BMI column numeric in the SPSS output."""
    df = pd.read_parquet(source)
    if "bmi" in df:
        # pandas reads DuckDB DECIMAL as Python Decimal objects. Without this
        # conversion, pyreadstat writes BMI as a string variable in SPSS.
        df["bmi"] = df["bmi"].astype("float64")
    return df


def export_file(source: Path, stamp: str) -> Path:
    """Write ``source`` as an SPSS file, and a ZIP file that holds only that file."""
    dest = source.with_name(f"{source.stem}_{stamp}.sav")
    zip_dest = dest.with_suffix(".zip")
    if zip_dest.exists():
        raise FileExistsError(zip_dest)

    print(f"Reading {source}...")
    df = read_for_spss(source)

    print(f"Exporting to {dest}...")
    write_atomically(dest, lambda path: stats.write_sav(df, str(path)))

    def compress(path: Path) -> None:
        with zipfile.ZipFile(
            path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            archive.write(dest, arcname=dest.name)

    print(f"Compressing to {zip_dest}...")
    write_atomically(zip_dest, compress)
    return zip_dest


def export_spss():
    "Exports data to SPSS format."

    now = datetime.now().strftime("%Y%m%d_%H%M")

    sources = [
        "data/us_births_2014.parquet",
        "data/us_births_2015.parquet",
        "data/us_births_2016.parquet",
        "data/us_births_2017.parquet",
        "data/us_births_2018.parquet",
        "data/us_births_2019.parquet",
        "data/us_births_2020.parquet",
        "data/us_births_2021.parquet",
        "data/us_births_2022.parquet",
        "data/us_births_all.parquet",
    ]

    for source in sources:
        export_file(Path(source), now)


def main():
    init_script()
    export_spss()


if __name__ == "__main__":
    main()
