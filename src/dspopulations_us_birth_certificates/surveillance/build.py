# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Assemble the surveillance database from reviewed sources.

AI-assisted module by Claude Code (Opus 5.5).

The build reads every manifest, parses each source family into the shared
schema, runs checks and writes:

``down-syndrome-estimates.csv``
    every published value set (one row per source, area, period, stratum);
``programmes.csv``
    programme methods as each directory reports them;
``programme-profiles.csv``
    the directory profile matched to each source and area;
``sources.csv``
    the reviewed files with their hashes;
``state-certificate-comparison.csv``
    surveillance totals beside CDC WONDER certificate counts;
``count-reconciliation.csv``
    pooled totals beside annual sums and other sources for the same years;
``validation-issues.csv``
    every check result that is not clean, marked known or new.

A check that fails is reported, never corrected. Known source errors are
listed with an explanation in ``config/surveillance/known-source-issues.csv``.
An issue missing from that list is new and stops a strict build.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from dspopulations_us_birth_certificates import data_utils
from dspopulations_us_birth_certificates.file_io import write_atomically
from dspopulations_us_birth_certificates.surveillance import compare, schema
from dspopulations_us_birth_certificates.surveillance.sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    Source,
    fetch,
)

DEFAULT_OUTPUT_DIR = Path("data/surveillance")
DEFAULT_KNOWN_ISSUES = Path("config/surveillance/known-source-issues.csv")
DATABASE_NAME = "surveillance.db"

ISSUE_COLUMNS = ("source_id", "check", "detail", "status", "explanation")

EstimateParser = Callable[[Path, str], pd.DataFrame]


@dataclass(frozen=True)
class FamilyParser:
    """Where to find the parser for one source family."""

    module: str
    function: str
    kind: str  # "estimates" or "programmes"


# Families map to parser functions taking ``(path, source_id)``. A family
# may also provide programme metadata through a second entry.
ESTIMATE_PARSERS: dict[str, FamilyParser] = {
    "nbdpn_2026_state_html": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_html",
        "parse_state_html",
        "estimates",
    ),
    "nbdpn_state_pdf": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_pdf",
        "parse_state_tables",
        "estimates",
    ),
    # Internet Archive copies of older NBDPN reports. Their directories are
    # not parsed yet, so this family has no programme parser.
    "nbdpn_archive_pdf": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_pdf",
        "parse_state_tables",
        "estimates",
    ),
}

# State programme reports differ in layout, so each source names its parser.
# ``None`` marks a file that another source's parser reads alongside its own.
STATE_PROGRAMME_PARSERS: dict[str, FamilyParser | None] = {
    "tx_tbdr_table_2a_1999_2022": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.tx_tbdr",
        "parse_tbdr_table_2a",
        "estimates",
    ),
    "tx_tbdr_table_2a_1999_2023": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.tx_tbdr",
        "parse_tbdr_table_2a",
        "estimates",
    ),
    "ny_bdr_prevalence_trisomy21": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.ny_bdr",
        "parse_ny_bdr",
        "estimates",
    ),
    "mi_mbdr_counts_by_year": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.mi_mbdr",
        "parse_mbdr",
        "estimates",
    ),
    "mi_mbdr_rates_by_year": None,
    "mi_mbdr_live_births_by_year": None,
    "pr_svpdc_down_syndrome_2001_2021": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.pr_svpdc",
        "parse_pr_svpdc",
        "estimates",
    ),
    "wi_epht_birth_defects": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.wi_epht",
        "parse_wi_epht",
        "estimates",
    ),
}

# Directory pages: these families hold programme metadata. The 2017-2019
# supplements and the 2024 report carry both data tables and a directory.
# The 2026 all-states PDF has tables only, so it yields no programme rows.
PROGRAMME_PARSERS: dict[str, FamilyParser] = {
    "nbdpn_directory": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_directory",
        "parse_directory",
        "programmes",
    ),
    "nbdpn_state_pdf": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_directory",
        "parse_directory",
        "programmes",
    ),
}

# Families whose loader reads all of their sources at once.
FAMILY_LOADERS: dict[str, FamilyParser] = {
    "national_estimates": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.national_estimates",
        "load_national_estimates",
        "estimates",
    ),
}


def _function(parser: FamilyParser) -> Callable[..., pd.DataFrame]:
    module = importlib.import_module(parser.module)
    return getattr(module, parser.function)


def fetch_all(sources: Iterable[Source], raw_root: Path = DEFAULT_RAW_ROOT) -> None:
    """Download any uncached source and verify every hash."""
    for source in sources:
        fetch(source, raw_root)


def parse_estimates(
    sources: list[Source],
    raw_root: Path = DEFAULT_RAW_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
) -> pd.DataFrame:
    """Parse every source that belongs to a known estimates family."""
    frames = []
    families = {s.family for s in sources}
    for source in sources:
        if source.family == "state_programmes":
            if source.source_id not in STATE_PROGRAMME_PARSERS:
                raise ValueError(f"No parser registered for {source.source_id}")
            parser = STATE_PROGRAMME_PARSERS[source.source_id]
        else:
            parser = ESTIMATE_PARSERS.get(source.family)
        if parser is None:
            continue
        frames.append(_function(parser)(source.path(raw_root), source.source_id))
    for family, loader in FAMILY_LOADERS.items():
        if family in families:
            frames.append(
                _function(loader)(raw_root=raw_root, manifest_dir=manifest_dir)
            )
    unknown = families - set(ESTIMATE_PARSERS) - set(PROGRAMME_PARSERS)
    unknown -= set(FAMILY_LOADERS) | {"state_programmes"}
    if unknown:
        raise ValueError(f"No parser registered for families: {sorted(unknown)}")
    frames = [f for f in frames if len(f)]
    if not frames:
        return schema.empty_estimates()
    out = pd.concat([schema.coerce_estimates(f) for f in frames], ignore_index=True)
    return out.sort_values(
        ["source_id", "geography_code", "table_id", "stratum_type", "stratum"],
        ignore_index=True,
    )


def parse_programmes(
    sources: list[Source], raw_root: Path = DEFAULT_RAW_ROOT
) -> pd.DataFrame:
    """Parse programme metadata from every directory source."""
    frames = []
    for source in sources:
        parser = PROGRAMME_PARSERS.get(source.family)
        if parser is None:
            continue
        frame = _function(parser)(source.path(raw_root), source.source_id)
        if len(frame):
            frames.append(frame)
    if not frames:
        return schema.coerce_programmes(
            pd.DataFrame(columns=list(schema.PROGRAMME_COLUMNS))
        )
    out = pd.concat(frames, ignore_index=True)
    missing = set(schema.PROGRAMME_COLUMNS) - set(out.columns)
    if missing:
        raise ValueError(f"Programme rows lack columns: {sorted(missing)}")
    return schema.coerce_programmes(
        out.sort_values(["source_id", "geography_code"], ignore_index=True)
    )


PROFILE_FIELDS = ("surveillance_method", "ascertainment", "pregnancy_outcomes")
PROFILE_COLUMNS = (
    "source_id",
    "geography_code",
    "profile_source_id",
    "profile_match",
    *(c for c in schema.PROGRAMME_COLUMNS if c not in ("source_id", "geography_code")),
)


def programme_profiles(
    estimates: pd.DataFrame, programmes: pd.DataFrame, sources: pd.DataFrame
) -> pd.DataFrame:
    """Choose the directory profile that describes each source's programme.

    A profile is a directory row that prints a method, ascertainment or
    pregnancy outcomes. The 2026 State Directory prints none of these, so a
    source is matched to a profile from its own release when one exists
    (``profile_match`` "same_release"). Otherwise it takes the latest profile
    published no later than the source (``"latest_earlier"``). A source with
    no publication date takes the latest profile. Each output row names the
    estimate source and area, and ``profile_source_id`` names the directory.
    """
    release = dict(zip(sources["source_id"], sources["release"], strict=True))
    published = dict(zip(sources["source_id"], sources["published"], strict=True))
    has_profile = programmes.loc[:, list(PROFILE_FIELDS)].notna().any(axis=1)
    profiles = programmes.loc[has_profile].copy()
    profiles["release"] = profiles["source_id"].map(release)
    profiles["published"] = profiles["source_id"].map(published).fillna("")
    profiles = profiles.sort_values("published", ignore_index=True)

    pairs = estimates.loc[:, ["source_id", "geography_code"]].drop_duplicates()
    rows = []
    for pair in data_utils.iter_rows(pairs):
        source_id = str(pair.source_id)
        options = profiles.loc[profiles["geography_code"] == pair.geography_code]
        if options.empty:
            continue
        same = options.loc[options["release"] == release.get(source_id)]
        if len(same):
            chosen, match = same.iloc[-1], "same_release"
        else:
            cutoff = published.get(source_id) or ""
            # Dates are printed to the year, month or day. Compare at the
            # source's precision, so a profile from the same year counts as
            # no later than a source dated by year only.
            earlier = (
                options.loc[options["published"].str[: len(cutoff)] <= cutoff]
                if cutoff
                else options
            )
            if earlier.empty:
                continue
            chosen, match = earlier.iloc[-1], "latest_earlier"
        row = {c: chosen[c] for c in schema.PROGRAMME_COLUMNS}
        row["profile_source_id"] = row.pop("source_id")
        row["source_id"] = source_id
        row["profile_match"] = match
        rows.append(row)
    if rows:
        typed = schema.coerce_programmes(
            pd.DataFrame(rows).drop(columns=["profile_source_id", "profile_match"])
        )
        out = pd.DataFrame(rows).loc[:, ["profile_source_id", "profile_match"]]
        out = pd.concat([typed, out.astype("string")], axis=1)
    else:
        typed = schema.coerce_programmes(
            pd.DataFrame(columns=list(schema.PROGRAMME_COLUMNS))
        )
        out = typed.assign(
            profile_source_id=pd.Series(dtype="string"),
            profile_match=pd.Series(dtype="string"),
        )
    return out.loc[:, list(PROFILE_COLUMNS)].sort_values(
        ["source_id", "geography_code"], ignore_index=True
    )


def sources_table(sources: Iterable[Source]) -> pd.DataFrame:
    """Return the reviewed source list in ``SOURCE_COLUMNS`` order."""
    rows = [
        {
            "source_id": s.source_id,
            "family": s.family,
            "release": s.release,
            "title": s.title,
            "publisher": s.publisher,
            "published": s.published,
            "url": s.url,
            "filename": s.filename,
            "sha256": s.sha256,
            "bytes": s.bytes,
            "checked_on": s.checked_on,
            "description": s.description,
        }
        for s in sources
    ]
    return pd.DataFrame(rows, columns=list(schema.SOURCE_COLUMNS))


def _issue(source_id: str, check: str, detail: str) -> dict[str, str]:
    return {"source_id": source_id, "check": check, "detail": detail}


def internal_checks(estimates: pd.DataFrame) -> list[dict[str, str]]:
    """Run per-source checks: schema, stratum sums and repeated totals."""
    issues: list[dict[str, str]] = []
    for source_id, group in estimates.groupby("source_id", sort=True):
        for problem in schema.validate_estimates(group):
            issues.append(_issue(str(source_id), "schema", problem))
    keys = ["source_id", "geography_code", "period_start", "period_end", "condition"]
    for key, group in estimates.groupby(keys, sort=True, dropna=False):
        parts_of_key = tuple(key) if isinstance(key, tuple) else (key,)
        source_id = str(parts_of_key[0])
        code, start, end, condition = parts_of_key[1:5]
        label = f"{code} {start}-{end} {condition}"
        totals = group[group["stratum_type"] == "total"]
        for column in ("cases", "live_births"):
            values = set(totals[column].dropna().astype(int))
            if len(values) > 1:
                issues.append(
                    _issue(
                        source_id,
                        f"tables_disagree_{column}",
                        f"{label}: totals differ between tables: {sorted(values)}",
                    )
                )
        for table_id, table in group.groupby("table_id", sort=True):
            total = table[table["stratum_type"] == "total"]
            parts = table[table["stratum_type"] != "total"]
            if total.empty or parts.empty:
                continue
            for column in ("cases", "live_births"):
                whole = total[column].iloc[0]
                if pd.isna(whole):
                    continue
                part_sum = parts[column].dropna().sum()
                if part_sum > whole:
                    issues.append(
                        _issue(
                            source_id,
                            f"strata_exceed_total_{column}",
                            f"{label} {table_id}: strata sum {part_sum} > total {whole}",
                        )
                    )
    return issues


def transcription_checks(
    estimates: pd.DataFrame,
    raw_root: Path = DEFAULT_RAW_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
) -> list[dict[str, str]]:
    """Confirm each typed national value appears at its cited table cell."""
    from dspopulations_us_birth_certificates.surveillance import national_estimates

    typed = estimates[
        estimates["source_id"].isin(
            set(national_estimates.read_transcribed()["source_id"])
        )
    ]
    if typed.empty:
        return []
    check = national_estimates.verify_transcribed(
        typed, raw_root=raw_root, manifest_dir=manifest_dir
    )
    issues = [_issue("transcribed", "transcription", p) for p in check.problems]
    issues += [
        _issue(s, "transcription_unchecked", "source not cached")
        for s in check.skipped_sources
    ]
    return issues


# Pairs of sources that publish the same numbers in two formats.
def denominator_checks(comparison: pd.DataFrame) -> list[dict[str, str]]:
    """Flag printed rates whose implied births do not fit certificate births.

    Uses ``implied_to_certificate_births`` from the certificate comparison,
    which exists only for sources that print a rate but no live births.
    """
    low, high = compare.STATEWIDE_COVERAGE_BAND
    ratio = pd.to_numeric(comparison["implied_to_certificate_births"], errors="coerce")
    flagged = comparison.loc[ratio.notna() & ~ratio.between(low, high)]
    return [
        _issue(
            str(row.source_id),
            "implied_births_mismatch",
            f"{row.geography_code} {row.period_start}-{row.period_end}: "
            f"{row.implied_to_certificate_births:.3f}",
        )
        for row in data_utils.iter_rows(flagged)
    ]


SAME_VALUES = (("nbdpn_2026_all_states_pdf", "nbdpn_2026_state_html_"),)


def cross_source_checks(estimates: pd.DataFrame) -> list[dict[str, str]]:
    """Check that one release printed in two formats gives identical values."""
    issues: list[dict[str, str]] = []
    keys = [
        "table_id",
        "geography_code",
        "period_start",
        "period_end",
        "condition",
        "stratum_type",
        "stratum",
    ]
    values = ["cases", "cases_suppressed", "live_births", "prevalence_per_10000"]
    for left_id, right_prefix in SAME_VALUES:
        left = estimates[estimates["source_id"] == left_id]
        right = estimates[estimates["source_id"].str.startswith(right_prefix)]
        if left.empty or right.empty:
            continue
        merged = left[keys + values].merge(
            right[keys + values],
            on=keys,
            how="outer",
            suffixes=("_a", "_b"),
            indicator=True,
        )
        for row in merged.to_dict("records"):
            label = (
                f"{row['geography_code']} {row['table_id']} "
                f"{row['stratum_type']}={row['stratum']}"
            )
            if row["_merge"] != "both":
                side = left_id if row["_merge"] == "left_only" else right_prefix
                issues.append(
                    _issue(left_id, "formats_unmatched", f"{label}: only in {side}")
                )
                continue
            for column in values:
                a, b = row[f"{column}_a"], row[f"{column}_b"]
                if pd.isna(a) and pd.isna(b):
                    continue
                if pd.isna(a) or pd.isna(b) or a != b:
                    issues.append(
                        _issue(
                            left_id, "formats_disagree", f"{label} {column}: {a} vs {b}"
                        )
                    )
    return issues


def load_known_issues(path: Path = DEFAULT_KNOWN_ISSUES) -> pd.DataFrame:
    """Read reviewed source issues; an absent file means none are known."""
    if not path.exists():
        return pd.DataFrame(columns=["source_id", "check", "detail", "explanation"])
    known = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"source_id", "check", "detail", "explanation"}
    if not required <= set(known.columns):
        raise ValueError(f"{path}: needs columns {sorted(required)}")
    if (known["explanation"].str.strip() == "").any():
        raise ValueError(f"{path}: every known issue needs an explanation")
    return known


def classify_issues(issues: list[dict[str, str]], known: pd.DataFrame) -> pd.DataFrame:
    """Mark each issue known or new and attach the reviewed explanation."""
    frame = pd.DataFrame(issues, columns=["source_id", "check", "detail"])
    lookup = {
        (r["source_id"], r["check"], r["detail"]): r["explanation"]
        for r in known.to_dict("records")
    }
    keys = _issue_keys(frame)
    frame["status"] = ["known" if key in lookup else "new" for key in keys]
    frame["explanation"] = [lookup.get(key, "") for key in keys]
    return frame.loc[:, list(ISSUE_COLUMNS)].sort_values(
        ["status", "source_id", "check", "detail"], ignore_index=True
    )


def stale_known_issues(issues: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Return known issues that this build no longer finds."""
    found = set(_issue_keys(issues.loc[issues["status"] == "known"]))
    mask = [key not in found for key in _issue_keys(known)]
    return known.loc[mask]


def _issue_keys(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Return the ``(source_id, check, detail)`` key of each issue row."""
    return list(zip(frame["source_id"], frame["check"], frame["detail"], strict=True))


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically with Unix line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(
        path,
        lambda temporary: frame.to_csv(temporary, index=False, lineterminator="\n"),
    )


def write_database(path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Replace the DuckDB file with one table per frame and helper views.

    ``tables`` must include ``estimates`` and ``programme_profiles``, which
    the ``state_totals`` view joins.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    with duckdb.connect(str(temporary)) as db:
        for name, frame in tables.items():
            db.register("frame_view", frame)
            db.execute(f'CREATE TABLE "{name}" AS SELECT * FROM frame_view')
            db.unregister("frame_view")
        db.execute(
            """
            CREATE VIEW state_totals AS
            SELECT e.*, p.profile_source_id, p.profile_match,
                   p.surveillance_method, p.ascertainment,
                   p.pregnancy_outcomes AS programme_outcomes,
                   p.includes_fetal_deaths, p.includes_terminations
            FROM estimates e
            LEFT JOIN programme_profiles p
              ON p.source_id = e.source_id AND p.geography_code = e.geography_code
            WHERE e.stratum_type = 'total'
            """
        )
    temporary.replace(path)


__all__ = [
    "DATABASE_NAME",
    "DEFAULT_KNOWN_ISSUES",
    "DEFAULT_OUTPUT_DIR",
    "ESTIMATE_PARSERS",
    "FAMILY_LOADERS",
    "PROGRAMME_PARSERS",
    "STATE_PROGRAMME_PARSERS",
    "classify_issues",
    "compare",
    "cross_source_checks",
    "denominator_checks",
    "fetch_all",
    "internal_checks",
    "load_known_issues",
    "parse_estimates",
    "parse_programmes",
    "programme_profiles",
    "sources_table",
    "stale_known_issues",
    "transcription_checks",
    "write_csv",
    "write_database",
]
