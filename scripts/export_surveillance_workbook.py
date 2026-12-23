"""Export NBDPN Down syndrome tables to a spreadsheet.

AI-assisted script by Claude Code (Opus 5.5).

Reads the tracked CSVs that ``build_surveillance_database.py`` writes and
saves ``output/surveillance/nbdpn-down-syndrome-race-ethnicity.xlsx``, which
git ignores. The workbook has a notes sheet and one sheet per NBDPN release,
with counts and live births by maternal race and ethnicity for each
programme. Run the build first if the sources have changed.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.surveillance import export
from dspopulations_us_birth_certificates.surveillance.schema import read_estimates_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates", type=Path, default=export.DEFAULT_ESTIMATES)
    parser.add_argument("--sources", type=Path, default=export.DEFAULT_SOURCES)
    parser.add_argument("--output", type=Path, default=export.DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    init_script()

    estimates = read_estimates_csv(args.estimates)
    sources = pd.read_csv(args.sources, dtype=str, keep_default_na=False)
    sheets = export.release_sheets(estimates, sources)
    export.write_workbook(sheets, args.output, built_on=date.today())
    areas = sum(len(sheet.rows) for sheet in sheets)
    print(f"Wrote {len(sheets)} release sheets ({areas} area rows) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
