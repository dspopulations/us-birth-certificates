"""Build the Down syndrome surveillance database from published sources.

AI-assisted script by Claude Code (Opus 5.5).

Downloads every reviewed source in ``config/surveillance/sources/`` (unless
``--no-download``), checks each file's hash, parses the published tables and
writes tracked CSVs to ``data/surveillance/``. It also writes a DuckDB file,
``data/surveillance/surveillance.db``, which git ignores.

The certificate comparison uses the CDC WONDER state-by-year extract already
in ``data/``. It covers 2016-2024, so only surveillance periods inside those
years get certificate counts.

Checks are reported in ``validation-issues.csv``. Issues listed in
``config/surveillance/known-source-issues.csv`` are known source errors with
an explanation. Any other issue is new; the build then exits with status 1
unless ``--allow-new-issues`` is set. Review a new issue before adding it to
the known list.

``config/surveillance/reported-outcomes.csv`` holds reviewed readings of the
pregnancy outcomes that NBDPN table comments state for their own counts.
They take precedence over the programme directory in
``programme-profiles.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dse_research_utils.environment.setup import init_script

from dspopulations_us_birth_certificates.file_io import write_csv
from dspopulations_us_birth_certificates.surveillance import build, compare
from dspopulations_us_birth_certificates.surveillance.sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    load_sources,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=build.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--known-issues", type=Path, default=build.DEFAULT_KNOWN_ISSUES)
    parser.add_argument(
        "--reported-outcomes", type=Path, default=build.DEFAULT_REPORTED_OUTCOMES
    )
    parser.add_argument(
        "--wonder-state-year", type=Path, default=compare.DEFAULT_WONDER_STATE_YEAR
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Use cached files only; still verify their hashes",
    )
    parser.add_argument(
        "--allow-new-issues",
        action="store_true",
        help="Write outputs and exit 0 even when checks find unreviewed issues",
    )
    parser.add_argument(
        "--no-database", action="store_true", help="Skip the DuckDB file"
    )
    args = parser.parse_args(argv)
    init_script()

    sources = load_sources(args.manifest_dir)
    if args.no_download:
        missing = [s.source_id for s in sources if not s.path(args.raw_root).exists()]
        if missing:
            print(f"Missing cached sources: {missing}", file=sys.stderr)
            return 2
    build.fetch_all(sources, args.raw_root)

    parse_issues: list[dict[str, str]] = []
    estimates = build.parse_estimates(
        sources, args.raw_root, args.manifest_dir, issues=parse_issues
    )
    programmes = build.parse_programmes(sources, args.raw_root)
    source_table = build.sources_table(sources)
    reported = build.load_reported_outcomes(args.reported_outcomes)
    profiles = build.programme_profiles(estimates, programmes, source_table, reported)
    releases = dict(
        zip(source_table["source_id"], source_table["release"], strict=True)
    )
    reconciliation = compare.reconcile_counts(estimates, releases)
    wonder = compare.load_wonder_state_year(args.wonder_state_year)
    comparison = compare.compare_with_certificates(estimates, wonder)

    raw_issues = (
        parse_issues
        + build.internal_checks(estimates)
        + build.cross_source_checks(estimates, expected_sources=releases)
        + build.transcription_checks(estimates, args.raw_root, args.manifest_dir)
        + build.denominator_checks(comparison)
    )
    known = build.load_known_issues(args.known_issues)
    issues = build.classify_issues(raw_issues, known)
    stale = build.stale_known_issues(issues, known)

    out = args.output_dir
    write_csv(estimates, out / "down-syndrome-estimates.csv")
    write_csv(programmes, out / "programmes.csv")
    write_csv(profiles, out / "programme-profiles.csv")
    write_csv(source_table, out / "sources.csv")
    write_csv(comparison, out / "state-certificate-comparison.csv")
    write_csv(issues, out / "validation-issues.csv")
    write_csv(reconciliation, out / "count-reconciliation.csv")
    if not args.no_database:
        build.write_database(
            out / build.DATABASE_NAME,
            {
                "estimates": estimates,
                "programmes": programmes,
                "programme_profiles": profiles,
                "sources": source_table,
                "state_certificate_comparison": comparison,
                "validation_issues": issues,
                "count_reconciliation": reconciliation,
                "wonder_state_year": wonder,
            },
        )

    new = issues[issues["status"] == "new"]
    print(
        f"{len(sources)} sources, {len(estimates)} estimate rows, "
        f"{len(programmes)} programme rows, {len(comparison)} comparison rows"
    )
    print(f"{len(issues) - len(new)} known issues, {len(new)} new issues")
    for row in new.to_dict("records"):
        print(f"  NEW {row['source_id']} [{row['check']}] {row['detail']}")
    for row in stale.to_dict("records"):
        print(
            f"  STALE known issue no longer found: {row['source_id']} {row['detail']}"
        )
    if len(new) and not args.allow_new_issues:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
