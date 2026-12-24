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
    the reporting outcomes and directory background for each source and area;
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
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd
from dse_research_utils.storage.files import atomic_write

from dspopulations_us_birth_certificates import data_utils
from dspopulations_us_birth_certificates.surveillance import compare, schema
from dspopulations_us_birth_certificates.surveillance.sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    Source,
    fetch,
)

DEFAULT_OUTPUT_DIR = Path("data/surveillance")
DEFAULT_KNOWN_ISSUES = Path("config/surveillance/known-source-issues.csv")
DEFAULT_REPORTED_OUTCOMES = Path("config/surveillance/reported-outcomes.csv")
DATABASE_NAME = "surveillance.db"

ISSUE_COLUMNS = ("source_id", "check", "detail", "status", "explanation")


@dataclass(frozen=True)
class FamilyParser:
    """Where to find the parser for one source family."""

    module: str
    function: str
    kind: str  # "estimates" or "programmes"
    # The function also takes ``issues``, a list to which it adds build issues.
    reports_issues: bool = False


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
        reports_issues=True,
    ),
    # Internet Archive copies of older NBDPN reports. Their directories are
    # read by the programme parser below.
    "nbdpn_archive_pdf": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_pdf",
        "parse_state_tables",
        "estimates",
        reports_issues=True,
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

# Directory pages: these families hold programme metadata. The 2012-2024
# reports and supplements carry both data tables and a directory. The 2026
# all-states PDF has tables only, so it yields no programme rows.
PROGRAMME_PARSERS: dict[str, FamilyParser] = {
    "nbdpn_directory": FamilyParser(
        "dspopulations_us_birth_certificates.surveillance.nbdpn_directory",
        "parse_directory",
        "programmes",
    ),
    "nbdpn_archive_pdf": FamilyParser(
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
    *,
    issues: list[dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Parse every source that belongs to a known estimates family.

    The PDF parser adds each table with no row for a condition to ``issues``,
    in the form that ``classify_issues`` takes. Without a list, it raises.
    """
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
        options = {"issues": issues} if parser.reports_issues else {}
        frames.append(
            _function(parser)(source.path(raw_root), source.source_id, **options)
        )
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
    "outcomes_basis",
    "directory_pregnancy_outcomes",
    "directory_includes_fetal_deaths",
    "directory_includes_terminations",
    "outcomes_note",
    "outcomes_comments",
    *(c for c in schema.PROGRAMME_COLUMNS if c not in ("source_id", "geography_code")),
)


# Pregnancy outcome definitions a source states for its own counts.
_LIVE = "live births"
_FETAL = "live births, stillbirths"
_ALL = "live births, stillbirths, terminations"
# Programme comments in the data tables that concern pregnancy outcomes.
_OUTCOME_COMMENT = re.compile(
    r"still ?births?|stillborn|fetal deaths?|terminat|non[- ]?live ?births?"
    r"|miscarriag|abortion|pregnancy outcomes?|prenatal diagnos|gestational ages?"
    r"|born alive|live ?births? only|only (\w+ ){0,4}live ?births?"
    r"|live ?births? and (\w+ ){1,3}only",
    re.IGNORECASE,
)


def outcome_comments(estimates: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Collect the printed comments on pregnancy outcomes for each source and area.

    Comments come from the estimate ``notes``. Each distinct comment is kept
    once, in the order first seen, joined by " | ". A frame without
    ``notes`` gives no comments.
    """
    if "notes" not in estimates.columns:
        return {}
    out: dict[tuple[str, str], list[str]] = {}
    for row in data_utils.iter_rows(
        estimates.loc[:, ["source_id", "geography_code", "notes"]].dropna()
    ):
        key = (str(row.source_id), str(row.geography_code))
        seen = out.setdefault(key, [])
        for item in str(row.notes).split(" | "):
            item = item.strip()
            if item and item not in seen and _OUTCOME_COMMENT.search(item):
                seen.append(item)
    return {key: " | ".join(items) for key, items in out.items() if items}


_REPORT_FLAGS = {
    _LIVE: (False, False),
    _FETAL: (True, False),
    _ALL: (True, True),
    "not stated": (None, None),
}
_DIRECTORY_OUTCOMES = ("pregnancy_outcomes", *schema.BOOLEAN_PROGRAMME_COLUMNS)


REPORTED_OUTCOME_COLUMNS = ("source_id", "geography_code", "pregnancy_outcomes", "note")


def load_reported_outcomes(
    path: Path = DEFAULT_REPORTED_OUTCOMES,
) -> dict[tuple[str, str], tuple[str | None, str | None]]:
    """Read reviewed outcome definitions keyed by source and area.

    Each row gives a definition the source states for its own counts, in its
    table comments or submission notes, and a reviewer's note. A blank
    definition keeps the directory outcomes and adds only the note.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != REPORTED_OUTCOME_COLUMNS:
        raise ValueError(f"{path}: columns must be {REPORTED_OUTCOME_COLUMNS}")
    keys = list(zip(frame["source_id"], frame["geography_code"], strict=True))
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"{path}: repeated source and area: {duplicates}")
    out: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    for row in data_utils.iter_rows(frame):
        definition = str(row.pregnancy_outcomes).strip() or None
        note = str(row.note).strip() or None
        key = (str(row.source_id), str(row.geography_code))
        if definition is not None and definition not in _REPORT_FLAGS:
            raise ValueError(f"{path}: unknown definition for {key}: {definition}")
        if definition is None and note is None:
            raise ValueError(f"{path}: {key} has neither a definition nor a note")
        out[key] = (definition, note)
    return out


def programme_profiles(
    estimates: pd.DataFrame,
    programmes: pd.DataFrame,
    sources: pd.DataFrame,
    reported: Mapping[tuple[str, str], tuple[str | None, str | None]] | None = None,
) -> pd.DataFrame:
    """Match directory background and reporting outcomes for each source and area.

    A profile is a directory row that prints a method, ascertainment or
    pregnancy outcomes. The 2026 State Directory prints none of these, so a
    source is matched to a profile from its own release when one exists
    (``profile_match`` "same_release"). Otherwise it takes the latest profile
    published no later than the source (``"latest_earlier"``). A source with
    no publication date takes the latest profile. ``profile_source_id`` names
    the directory when one is available.

    The report takes precedence for the outcome flags when it states a
    definition: state series give one in their estimate rows, and ``reported``
    holds reviewed readings of NBDPN table comments (see
    ``load_reported_outcomes``). The directory text and flags remain in
    separate columns. ``outcomes_comments`` collects the printed comments on
    pregnancy outcomes, so a reader can check either basis.
    """
    reported = dict(reported or {})
    release = dict(zip(sources["source_id"], sources["release"], strict=True))
    published = dict(zip(sources["source_id"], sources["published"], strict=True))
    has_profile = programmes.loc[:, list(PROFILE_FIELDS)].notna().any(axis=1)
    profiles = programmes.loc[has_profile].copy()
    profiles["release"] = profiles["source_id"].map(release)
    profiles["published"] = profiles["source_id"].map(published).fillna("")
    # Sources can print the same date; the ID then decides which is the latest.
    profiles = profiles.sort_values(
        ["published", "source_id"], kind="stable", ignore_index=True
    )

    state_rows = estimates.loc[estimates["source_id"].isin(STATE_PROGRAMME_PARSERS)]
    stated = {}
    if not state_rows.empty:
        for pair, group in state_rows.groupby(["source_id", "geography_code"]):
            definitions = group["pregnancy_outcomes"].unique()
            if len(definitions) != 1 or definitions[0] not in _REPORT_FLAGS:
                raise ValueError(f"Review pregnancy outcomes for {pair}: {definitions}")
            stated[pair] = definitions[0]

    overlap = sorted(set(stated) & set(reported))
    if overlap:
        raise ValueError(f"Outcomes stated by the source and reviewed: {overlap}")
    comments = outcome_comments(estimates)
    pairs = estimates.loc[:, ["source_id", "geography_code"]].drop_duplicates()
    unknown = sorted(
        set(reported)
        - set(zip(pairs["source_id"], pairs["geography_code"], strict=True))
    )
    if unknown:
        raise ValueError(
            f"Reviewed outcomes for sources and areas with no rows: {unknown}"
        )
    rows = []
    for pair in data_utils.iter_rows(pairs):
        source_id, code = str(pair.source_id), str(pair.geography_code)
        options = profiles.loc[profiles["geography_code"] == code]
        same = options.loc[options["release"] == release.get(source_id)]
        candidates, match = same, "same_release"
        if same.empty:
            cutoff = published.get(source_id) or ""
            candidates = (
                options.loc[options["published"].str[: len(cutoff)] <= cutoff]
                if cutoff
                else options
            )
            match = "latest_earlier"

        definition, note = reported.get((source_id, code), (None, None))
        definition = stated.get((source_id, code), definition)
        if candidates.empty and definition is None:
            continue
        if candidates.empty:
            row = dict.fromkeys(schema.PROGRAMME_COLUMNS)
            row["geography_name"] = schema.geography_name(code)
            match = None
        else:
            row = candidates.iloc[-1].loc[list(schema.PROGRAMME_COLUMNS)].to_dict()
        row["profile_source_id"] = row["source_id"]
        row.update(source_id=source_id, geography_code=code, profile_match=match)
        row["outcomes_note"] = note
        row["outcomes_comments"] = comments.get((source_id, code))
        for field in _DIRECTORY_OUTCOMES:
            row[f"directory_{field}"] = row[field]
        if definition is None:
            row["outcomes_basis"] = (
                "directory" if pd.notna(row["pregnancy_outcomes"]) else None
            )
        else:
            row["outcomes_basis"] = "report"
            row["pregnancy_outcomes"] = definition
            row["includes_fetal_deaths"], row["includes_terminations"] = _REPORT_FLAGS[
                definition
            ]
        rows.append(row)

    frame = pd.DataFrame(rows, columns=list(PROFILE_COLUMNS))
    out = schema.coerce_programmes(frame.loc[:, list(schema.PROGRAMME_COLUMNS)])
    extra_types = {
        "profile_source_id": "string",
        "profile_match": "string",
        "outcomes_basis": "string",
        "directory_pregnancy_outcomes": "string",
        "directory_includes_fetal_deaths": "boolean",
        "directory_includes_terminations": "boolean",
        "outcomes_note": "string",
        "outcomes_comments": "string",
    }
    for column, dtype in extra_types.items():
        out[column] = frame[column].astype(dtype)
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
        # Grouping by a list of columns gives a tuple key.
        assert isinstance(key, tuple)
        source_value, code, start, end, condition = key
        source_id = str(source_value)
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
                # A source can tabulate race and Hispanic origin separately.
                # Only the groups within one classification can be summed.
                part_sum = parts.groupby("stratum_type")[column].sum().max()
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

    transcribed = schema.read_estimates_csv(national_estimates.TRANSCRIBED_PATH)
    typed = estimates[estimates["source_id"].isin(set(transcribed["source_id"]))]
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


# Pairs of sources that publish the same numbers in two formats.
SAME_VALUES = (("nbdpn_2026_all_states_pdf", "nbdpn_2026_state_html_"),)


def cross_source_checks(
    estimates: pd.DataFrame, *, expected_sources: Iterable[str] | None = None
) -> list[dict[str, str]]:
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
    values = [
        "cases",
        "cases_suppressed",
        "cases_upper_bound",
        "live_births",
        "prevalence_per_10000",
    ]
    expected = set(
        estimates["source_id"] if expected_sources is None else expected_sources
    )
    for left_id, right_prefix in SAME_VALUES:
        left = estimates[estimates["source_id"] == left_id]
        right = estimates[estimates["source_id"].str.startswith(right_prefix)]
        expected_html = {name for name in expected if name.startswith(right_prefix)}
        if left_id not in expected or not expected_html:
            continue
        missing = ({left_id} | expected_html) - set(estimates["source_id"])
        for name in sorted(missing):
            issues.append(
                _issue(
                    name, "format_missing", "Expected source produced no estimate rows"
                )
            )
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


def write_database(path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Replace the DuckDB file with one table per frame and helper views.

    ``tables`` must include ``estimates`` and ``programme_profiles``, which
    the ``state_totals`` view joins.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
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
                       p.directory_pregnancy_outcomes AS programme_outcomes,
                       p.directory_includes_fetal_deaths, p.directory_includes_terminations,
                       p.pregnancy_outcomes AS reporting_outcomes, p.outcomes_basis,
                       p.includes_fetal_deaths, p.includes_terminations,
                       p.live_birth_limits, p.fetal_death_limits,
                       p.termination_limits, p.outcomes_note, p.outcomes_comments
                FROM estimates e
                LEFT JOIN programme_profiles p
                  ON p.source_id = e.source_id AND p.geography_code = e.geography_code
                WHERE e.stratum_type = 'total'
                """
            )
        # The shared writer retries briefly if Windows refuses the replacement.
        atomic_write(path, temporary.replace)


__all__ = [
    "DATABASE_NAME",
    "DEFAULT_KNOWN_ISSUES",
    "DEFAULT_REPORTED_OUTCOMES",
    "REPORTED_OUTCOME_COLUMNS",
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
    "load_reported_outcomes",
    "parse_estimates",
    "parse_programmes",
    "programme_profiles",
    "sources_table",
    "stale_known_issues",
    "transcription_checks",
    "write_database",
]
