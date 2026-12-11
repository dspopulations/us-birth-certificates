# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""National surveillance estimates of Down syndrome (trisomy 21).

AI-assisted module by Claude Code (Opus 5.5).

The National Birth Defects Prevention Network (NBDPN) has published national
estimates for five periods of delivery years:

- 1999-2001, Canfield et al. (2006); paywalled.
- 2004-2006, Parker et al. (2010); paywalled.
- 2010-2014, Mai et al. (2019); accepted manuscript in PubMed Central.
- 2016-2020, Stallings et al. (2024); accepted manuscript in PubMed Central.
- 2018-2022, CDC/NBDPN data brief (April 2026); open PDF.

``extract_brief`` reads the data brief PDF. The journal values are typed in
``config/surveillance/transcribed/national-estimates-down-syndrome.csv``.
The paywalled estimates appear only as the later articles list them.
``verify_transcribed`` re-reads the cached sources and confirms that every
transcribed number appears in the cited table row.

The measures differ. The brief and the ``pooled_crude`` rows divide pooled
cases by pooled live births in the contributing programmes. The journal
``national_adjusted_*`` rows standardise those rates to US live births by
maternal race and ethnicity or by maternal age. The denominator is live
births, but the cases in Mai et al., Stallings et al. and the brief include
at least stillbirths, and the last two include terminations. None of these
rates is a live-birth prevalence.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pdfplumber

from dspopulations_us_birth_certificates.ingest.layouts import sha256

from .schema import (
    CONDITION_TRISOMY_21,
    ESTIMATE_COLUMNS,
    coerce_estimates,
    rows_to_estimates,
)
from .sources import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_RAW_ROOT,
    Source,
    fetch,
    sources_by_family,
)

FAMILY = "national_estimates"
BRIEF_SOURCE_ID = "nbdpn_2026_national_brief_pdf"
TRANSCRIBED_PATH = Path(
    "config/surveillance/transcribed/national-estimates-down-syndrome.csv"
)

# Columns whose transcribed values must appear in the cited table row.
ROW_VALUE_COLUMNS: tuple[str, ...] = (
    "cases",
    "prevalence_per_10000",
    "prevalence_ci_lower",
    "prevalence_ci_upper",
    "estimated_annual_cases",
    "estimated_annual_cases_ci_lower",
    "estimated_annual_cases_ci_upper",
)
# Columns printed in table notes rather than in the row.
TABLE_VALUE_COLUMNS: tuple[str, ...] = ("live_births",)

_BRIEF_RACE = (
    ("nh_white", "White"),
    ("nh_black", "Black"),
    ("hispanic", "Hispanic"),
    ("nh_api", "Asian/Pacific Islander"),
    ("nh_aian", "American Indian/Alaska Native"),
)
_BRIEF_AGE = (
    ("lt20", "<20"),
    ("20_24", "20-24"),
    ("25_29", "25-29"),
    ("30_34", "30-34"),
    ("35_39", "35-39"),
    ("ge40", "40+"),
)
_NUMBER = re.compile(r"\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _integer(text: str) -> int:
    return int(text.replace(",", ""))


def _squash(text: str) -> str:
    """Collapse runs of whitespace to single spaces."""
    return " ".join(text.split())


def _brief_page(pages: list[str], number: int, heading: str) -> str:
    """Return one page of the brief after checking its heading."""
    text = pages[number - 1]
    if heading.lower() not in _squash(text).lower():
        raise ValueError(f"Brief page {number} lacks heading {heading!r}")
    return text


def _search(pattern: str, text: str, what: str) -> re.Match[str]:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not find {what} in the data brief")
    return match


def extract_brief(path: Path) -> pd.DataFrame:
    """Extract the trisomy 21 rows from the 2018-2022 CDC/NBDPN data brief.

    The brief prints pooled crude prevalence: pooled cases divided by pooled
    live births in 11 programmes. It does not print case counts. Rows cover
    the whole period (p. 13), each year (p. 14), maternal race and ethnicity
    (p. 15) and maternal age (p. 16).
    """
    with pdfplumber.open(path) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    if len(pages) < 16:
        raise ValueError(f"Expected at least 16 pages in {path}, found {len(pages)}")

    summary = _squash(_brief_page(pages, 3, "Executive summary"))
    n_programmes = int(
        _search(
            r"(\d+) birth defects programs that ascertained all pregnancy outcomes",
            summary,
            "the number of programmes",
        ).group(1)
    )
    births_match = _search(
        r"encompassed ([\d,]+) live births from (\d{4}) to (\d{4})",
        summary,
        "the live-birth denominator",
    )
    live_births = _integer(births_match.group(1))
    period_start, period_end = int(births_match.group(2)), int(births_match.group(3))

    national = _brief_page(pages, 13, "Estimated U.S. annual cases, 2018-2022")
    pooled = _search(
        r"^Trisomy 21 (\d+\.\d) \((\d+\.\d)-(\d+\.\d)\) 1 in ([\d,]+) "
        r"([\d,]+) \(([\d,]+)-([\d,]+)\)$",
        national,
        "the pooled trisomy 21 row",
    )
    national_flat = _squash(national)
    us_births = _integer(
        _search(
            r"average US live births \d{4}-\d{4} from National Center for Health "
            r"Statistics \(([\d,]+) live births\)",
            national_flat,
            "the average US live births",
        ).group(1)
    )
    programmes_listed = (
        _search(
            r"Birth defect surveillance programs included: (.+?)(?: \d+)?$",
            national_flat,
            "the programme list",
        )
        .group(1)
        .strip()
    )

    annual_page = _brief_page(
        pages, 14, "Prevalence estimates (per 10,000 live births) by year"
    )
    years = [
        int(y)
        for y in _search(
            r"^Birth defect ((?:\d{4} ?)+)$", annual_page, "the year header"
        )
        .group(1)
        .split()
    ]
    annual = (
        _search(
            r"^Trisomy 21 ((?:\d+\.\d ?)+)$", annual_page, "the annual trisomy 21 row"
        )
        .group(1)
        .split()
    )

    race_page = _brief_page(pages, 15, "by maternal race/ethnicity")
    for word in ("White Black Hispanic", "Asian/Pacific", "American Indian/"):
        if word not in race_page:
            raise ValueError(f"Race header {word!r} not found on brief page 15")
    race = (
        _search(r"^Trisomy 21 ((?:\d+\.\d ?)+)$", race_page, "the trisomy 21 race row")
        .group(1)
        .split()
    )

    age_page = _brief_page(pages, 16, "by maternal age")
    _search(
        r"^Birth defect <20 20-24 25-29 30-34 35-39 40\+$", age_page, "the age header"
    )
    age = (
        _search(r"^Trisomy 21 ((?:\d+\.\d ?)+)$", age_page, "the trisomy 21 age row")
        .group(1)
        .split()
    )

    if (
        len(years) != len(annual)
        or len(race) != len(_BRIEF_RACE)
        or len(age) != len(_BRIEF_AGE)
    ):
        raise ValueError("Trisomy 21 rows in the brief do not match their headers")

    programme = (
        f"{n_programmes} programmes that ascertain all pregnancy outcomes and "
        "abstract medical records"
    )
    base: dict[str, Any] = {
        "source_id": BRIEF_SOURCE_ID,
        "geography_level": "national",
        "geography_code": "US",
        "geography_name": "United States",
        "programme": programme,
        "period_start": period_start,
        "period_end": period_end,
        "condition": CONDITION_TRISOMY_21,
        "condition_label": "Trisomy 21",
        "cases_suppressed": False,
        "prevalence_type": "crude",
        "pregnancy_outcomes": "all pregnancy outcomes",
    }
    rows: list[dict[str, Any]] = [
        {
            **base,
            "table_id": "pooled_crude",
            "stratum_type": "total",
            "stratum": "all",
            "stratum_label": "Total",
            "live_births": live_births,
            "prevalence_per_10000": float(pooled.group(1)),
            "prevalence_ci_lower": float(pooled.group(2)),
            "prevalence_ci_upper": float(pooled.group(3)),
            "estimated_annual_cases": _integer(pooled.group(5)),
            "estimated_annual_cases_ci_lower": _integer(pooled.group(6)),
            "estimated_annual_cases_ci_upper": _integer(pooled.group(7)),
            "source_page": "p. 13",
            "notes": (
                "Pooled cases divided by pooled live births. Cases are not printed. "
                f"Programmes: {programmes_listed}. They cover {live_births:,} live "
                "births (p. 3). Exact Poisson interval. Annual cases are prevalence times "
                f"average US live births in {period_start}-{period_end} "
                f"({us_births:,}). Printed as 1 in {pooled.group(4)} births. One "
                "more programme met the criteria but was left out for low "
                "prevalence across defects."
            ),
        }
    ]
    for year, value in zip(years, annual, strict=True):
        rows.append(
            {
                **base,
                "table_id": "annual",
                "period_start": year,
                "period_end": year,
                "stratum_type": "total",
                "stratum": "all",
                "stratum_label": "Total",
                "prevalence_per_10000": float(value),
                "source_page": "p. 14",
                "notes": (
                    f"Pooled crude prevalence for deliveries in {year} in the same "
                    f"{n_programmes} programmes. No interval or count is printed."
                ),
            }
        )
    for (stratum, label), value in zip(_BRIEF_RACE, race, strict=True):
        rows.append(
            {
                **base,
                "table_id": "by_maternal_race_ethnicity",
                "stratum_type": "maternal_race_ethnicity",
                "stratum": stratum,
                "stratum_label": label,
                "prevalence_per_10000": float(value),
                "source_page": "p. 15",
                "notes": (
                    "Pooled crude prevalence by maternal race and ethnicity. No "
                    "interval or count is printed. The table heading omits "
                    "'non-Hispanic'; the key findings (p. 4) use it for the Asian/"
                    "Pacific Islander and American Indian/Alaska Native groups."
                ),
            }
        )
    for (stratum, label), value in zip(_BRIEF_AGE, age, strict=True):
        rows.append(
            {
                **base,
                "table_id": "by_maternal_age",
                "stratum_type": "maternal_age",
                "stratum": stratum,
                "stratum_label": label,
                "prevalence_per_10000": float(value),
                "source_page": "p. 16",
                "notes": (
                    "Pooled crude prevalence by maternal age at delivery in years. "
                    "No interval or count is printed."
                ),
            }
        )
    return rows_to_estimates(rows)


def read_transcribed(path: Path = TRANSCRIBED_PATH) -> pd.DataFrame:
    """Read transcribed estimates into the shared schema."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    # The journal tables have no suppressed counts. Older transcriptions omit the symbol.
    expected = tuple(c for c in ESTIMATE_COLUMNS if c != "cases_suppression_symbol")
    if tuple(frame.columns) not in (expected, ESTIMATE_COLUMNS):
        raise ValueError(f"{path} columns do not follow ESTIMATE_COLUMNS")
    flags = {"True": True, "False": False}
    unknown = set(frame["cases_suppressed"].dropna()) - set(flags)
    if unknown:
        raise ValueError(f"{path}: cases_suppressed must be True or False: {unknown}")
    frame["cases_suppressed"] = frame["cases_suppressed"].map(flags)
    return coerce_estimates(frame)


def _national_sources(manifest_dir: Path) -> dict[str, Source]:
    return {s.source_id: s for s in sources_by_family(FAMILY, manifest_dir)}


def load_national_estimates(
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
    transcribed_path: Path = TRANSCRIBED_PATH,
    fetch_missing: bool = False,
) -> pd.DataFrame:
    """Return all national trisomy 21 estimates in the shared schema.

    The brief rows come from the cached PDF; set ``fetch_missing`` to
    download it first. The journal rows come from the transcribed CSV.
    """
    sources = _national_sources(manifest_dir)
    brief = sources[BRIEF_SOURCE_ID]
    path = brief.path(raw_root)
    if fetch_missing:
        path = fetch(brief, raw_root)
    elif not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; call with fetch_missing=True to download it"
        )
    elif sha256(path) != brief.sha256:
        raise ValueError(f"Cached source hash differs: {path}")
    transcribed = read_transcribed(transcribed_path)
    unknown = set(transcribed["source_id"].dropna()) - set(sources)
    if unknown:
        raise ValueError(f"Transcribed rows cite unknown sources: {sorted(unknown)}")
    frame = pd.concat([extract_brief(path), transcribed], ignore_index=True)
    order = [
        "period_start",
        "period_end",
        "source_id",
        "table_id",
        "stratum_type",
        "stratum",
    ]
    return coerce_estimates(frame.sort_values(order, ignore_index=True))


@dataclass(frozen=True)
class TranscriptionCheck:
    """Result of re-reading cached sources for transcribed rows."""

    problems: tuple[str, ...]
    checked_rows: int
    skipped_sources: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass(frozen=True)
class _Locator:
    table: str | None
    page: int | None
    section: str | None
    columns: tuple[str, ...]


_TABLE_REF = re.compile(r"^Table (?P<label>[^,\s]+)(?P<rest>(?:, .*)?)$")
_QUALIFIER = re.compile(r', (section|column) "([^"]+)"')
_PAGE_REF = re.compile(r"^p\. (\d+)$")


def _parse_locator(text: str) -> _Locator:
    """Parse ``source_page`` such as ``Table 2, column "Total"`` or ``p. 13``."""
    page = _PAGE_REF.match(text)
    if page:
        return _Locator(None, int(page.group(1)), None, ())
    match = _TABLE_REF.match(text)
    if match is None:
        raise ValueError(f"Unrecognised source_page: {text!r}")
    rest = match.group("rest")
    qualifiers = _QUALIFIER.findall(rest)
    if _QUALIFIER.sub("", rest).strip():
        raise ValueError(f"Unrecognised source_page qualifiers: {text!r}")
    sections = [value for kind, value in qualifiers if kind == "section"]
    if len(sections) > 1:
        raise ValueError(f"More than one section in source_page: {text!r}")
    columns = tuple(value for kind, value in qualifiers if kind == "column")
    return _Locator(
        match.group("label"), None, sections[0] if sections else None, columns
    )


def _key(text: str) -> str:
    """Compare labels without case or whitespace; JATS line breaks drop spaces."""
    return "".join(text.split()).casefold()


def _cell_text(cell: ET.Element) -> str:
    return _squash("".join(cell.itertext()))


def _take_carried(
    out: list[str], carried: dict[int, tuple[str, int]], column: int
) -> int:
    """Fill columns covered by row spans from earlier rows; return the next column."""
    while column in carried:
        text, left = carried.pop(column)
        out.append(text)
        if left > 1:
            carried[column] = (text, left - 1)
        column += 1
    return column


def _expand_rows(rows: list[ET.Element]) -> list[list[str]]:
    """Lay out table rows on a grid, repeating cells across their spans."""
    grid: list[list[str]] = []
    carried: dict[int, tuple[str, int]] = {}
    for tr in rows:
        out: list[str] = []
        column = 0
        for cell in (c for c in tr if c.tag in ("td", "th")):
            column = _take_carried(out, carried, column)
            text = _cell_text(cell)
            colspan = int(cell.get("colspan") or 1)
            rowspan = int(cell.get("rowspan") or 1)
            for _ in range(colspan):
                out.append(text)
                if rowspan > 1:
                    carried[column] = (text, rowspan - 1)
                column += 1
        # A row may stop before a column that an earlier cell still spans.
        # Place those cells now, with empty gaps, so each span ends on time.
        column = _take_carried(out, carried, column)
        while any(key >= column for key in carried):
            if column in carried:
                column = _take_carried(out, carried, column)
            else:
                out.append("")
                column += 1
        grid.append(out)
    width = max((len(r) for r in grid), default=0)
    return [r + [""] * (width - len(r)) for r in grid]


def _jats_table(root: ET.Element, label: str) -> ET.Element:
    wanted = _key(f"Table {label}")
    for wrap in root.iter("table-wrap"):
        if _key(wrap.findtext("label") or "") == wanted:
            return wrap
    raise LookupError(f"Table {label} not found")


def _numbers(texts: list[str]) -> list[float]:
    return [float(m.replace(",", "")) for t in texts for m in _NUMBER.findall(t)]


def _row_cells(wrap: ET.Element, locator: _Locator) -> list[str]:
    """Return the cells of the trisomy 21 row that match the locator."""
    header = _expand_rows(list(wrap.iterfind(".//thead/tr")))
    body = _expand_rows(list(wrap.iterfind(".//tbody/tr")))
    start = 0
    if locator.section is not None:
        wanted = _key(locator.section)
        starts = [i for i, row in enumerate(body) if row and _key(row[0]) == wanted]
        if not starts:
            raise LookupError(f"section {locator.section!r} not found")
        start = starts[0] + 1
    found = next(
        (
            i
            for i in range(start, len(body))
            if body[i] and _key(body[i][0]).startswith(_key("Trisomy 21"))
        ),
        None,
    )
    if found is None:
        raise LookupError("trisomy 21 row not found")
    label = body[found][0]
    rows = [body[found]]
    for row in body[found + 1 :]:
        if row[0] != label:
            break
        rows.append(row)
    width = len(rows[0])
    keep = []
    for column in range(1, width):
        heads = [_key(h[column]) for h in header if column < len(h)]
        if all(any(h.startswith(_key(c)) for h in heads) for c in locator.columns):
            keep.append(column)
    if locator.columns and not keep:
        raise LookupError(f"no column matches {locator.columns}")
    return [row[c] for row in rows for c in keep]


def _contains(numbers: list[float], value: float) -> bool:
    return any(math.isclose(n, value, abs_tol=1e-9) for n in numbers)


def _check_row(
    row: pd.Series, row_numbers: list[float], table_numbers: list[float]
) -> list[str]:
    problems = []
    for column, numbers in (
        *((c, row_numbers) for c in ROW_VALUE_COLUMNS),
        *((c, table_numbers) for c in TABLE_VALUE_COLUMNS),
    ):
        value = row[column]
        if pd.isna(value):
            continue
        if not _contains(numbers, float(value)):
            problems.append(
                f"{row['source_id']} {row['table_id']} "
                f"{row['period_start']}-{row['period_end']} "
                f"{row['stratum_type']}={row['stratum']}: {column}={value} not found "
                f"in {row['source_page']}"
            )
    return problems


def verify_transcribed(
    frame: pd.DataFrame,
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    manifest_dir: Path = DEFAULT_MANIFEST_DIR,
) -> TranscriptionCheck:
    """Confirm each transcribed number appears where ``source_page`` says.

    For JATS XML sources the check finds the cited table, the section if
    one is named and the trisomy 21 row after it. Row values must appear in
    the cells under the named columns; live births may appear anywhere in
    the table or its notes. For PDF sources (``p. N``) row values must
    appear on that page and live births anywhere in the file. Sources not in
    the cache are skipped and listed.
    """
    sources = _national_sources(manifest_dir)
    problems: list[str] = []
    skipped: list[str] = []
    checked = 0
    xml_roots: dict[str, ET.Element] = {}
    pdf_pages: dict[str, list[str]] = {}
    for source_id, group in frame.groupby("source_id", sort=True):
        source = sources.get(str(source_id))
        if source is None:
            problems.append(f"{source_id}: not in the {FAMILY} manifest")
            continue
        path = source.path(raw_root)
        if not path.exists():
            skipped.append(source.source_id)
            continue
        if sha256(path) != source.sha256:
            problems.append(f"{source_id}: cached file hash differs: {path}")
            continue
        for _, row in group.iterrows():
            try:
                locator = _parse_locator(str(row["source_page"]))
                if locator.page is not None:
                    if source.source_id not in pdf_pages:
                        with pdfplumber.open(path) as pdf:
                            pdf_pages[source.source_id] = [
                                p.extract_text() or "" for p in pdf.pages
                            ]
                    pages = pdf_pages[source.source_id]
                    if not 1 <= locator.page <= len(pages):
                        raise ValueError(f"page {locator.page} is not in the file")
                    row_numbers = _numbers([pages[locator.page - 1]])
                    table_numbers = _numbers(pages)
                else:
                    if source.source_id not in xml_roots:
                        xml_roots[source.source_id] = ET.parse(path).getroot()
                    wrap = _jats_table(xml_roots[source.source_id], str(locator.table))
                    row_numbers = _numbers(_row_cells(wrap, locator))
                    table_numbers = _numbers([_cell_text(wrap)])
            except (IndexError, LookupError, ValueError) as error:
                problems.append(f"{source_id} {row['source_page']}: {error}")
                continue
            problems.extend(_check_row(row, row_numbers, table_numbers))
            checked += 1
    return TranscriptionCheck(tuple(problems), checked, tuple(skipped))


__all__ = [
    "BRIEF_SOURCE_ID",
    "FAMILY",
    "TRANSCRIBED_PATH",
    "TranscriptionCheck",
    "extract_brief",
    "load_national_estimates",
    "read_transcribed",
    "verify_transcribed",
]
