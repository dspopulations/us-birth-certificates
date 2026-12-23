# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reviewed source manifests and hash-checked downloads.

AI-assisted module by Claude Code (Opus 5.5).

Each JSON file in ``config/surveillance/sources/`` lists one family of
published files: its URL, local filename and SHA-256 hash. A download that
does not match the reviewed hash fails, so a revised report is reviewed
before its values enter the database. Files are cached under
``data/raw/surveillance/<family>/``, which git ignores.

Some web pages differ on every request because a content delivery network
adds a script with a request token. An entry with ``"normalise":
"strip_cdn_script"`` removes only that script before hashing and caching.
The published table content is unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from dspopulations_us_birth_certificates.ingest.sources import download

DEFAULT_MANIFEST_DIR = Path("config/surveillance/sources")
DEFAULT_RAW_ROOT = Path("data/raw/surveillance")
# Some publishers refuse urllib's default user agent. This generic name
# identifies no person or project.
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-data-client)"}
# The largest reviewed file is about 7 MB.
MAX_SOURCE_BYTES = 64 * 1024**2
# Cloudflare appends a script carrying a per-request token to HTML responses.
_CDN_SCRIPT = re.compile(
    rb"<script>(?:(?!</script>).)*?/cdn-cgi/challenge-platform/(?:(?!</script>).)*?</script>",
    re.S,
)


def strip_cdn_script(data: bytes) -> bytes:
    """Remove the per-request CDN script from an HTML response."""
    return _CDN_SCRIPT.sub(b"", data)


NORMALISERS = {"none": None, "strip_cdn_script": strip_cdn_script}


@dataclass(frozen=True)
class Source:
    """One published file in a reviewed manifest."""

    source_id: str
    family: str
    title: str
    publisher: str
    published: str
    url: str
    filename: str
    sha256: str
    bytes: int | None
    checked_on: str
    description: str
    normalise: str = "none"
    # Files from one publication share a release, such as ``nbdpn_2026``.
    release: str = ""

    def path(self, raw_root: Path = DEFAULT_RAW_ROOT) -> Path:
        """Return the cached location of this file."""
        return raw_root / self.family / self.filename


def load_manifest(path: Path) -> list[Source]:
    """Read one manifest and check its required fields."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported manifest schema in {path}")
    family = data["family"]
    checked_on = data.get("checked_on", "")
    sources = []
    for entry in data["sources"]:
        for key in ("source_id", "url", "filename", "sha256"):
            if not entry.get(key):
                raise ValueError(f"{path}: source entry lacks {key}: {entry}")
        # Reject both path separators: Windows treats a backslash as one.
        filename = entry["filename"]
        if "/" in filename or "\\" in filename or filename.startswith("."):
            raise ValueError(f"{path}: unsafe filename {filename!r}")
        normalise = entry.get("normalise", data.get("normalise", "none"))
        if normalise not in NORMALISERS:
            raise ValueError(f"{path}: unknown normaliser {normalise!r}")
        sources.append(
            Source(
                source_id=entry["source_id"],
                family=family,
                title=entry.get("title", ""),
                publisher=entry.get("publisher", data.get("publisher", "")),
                published=entry.get("published", data.get("published", "")),
                url=entry["url"],
                filename=entry["filename"],
                sha256=entry["sha256"],
                bytes=entry.get("bytes"),
                checked_on=entry.get("checked_on", checked_on),
                description=entry.get("description", ""),
                normalise=normalise,
                release=entry.get("release", data.get("release", entry["source_id"])),
            )
        )
    return sources


def load_sources(manifest_dir: Path = DEFAULT_MANIFEST_DIR) -> list[Source]:
    """Read every manifest; source IDs must be unique across families."""
    sources: list[Source] = []
    for path in sorted(manifest_dir.glob("*.json")):
        sources.extend(load_manifest(path))
    if not sources:
        raise ValueError(
            f"No surveillance sources in manifest directory: {manifest_dir}"
        )
    seen: set[str] = set()
    for source in sources:
        if source.source_id in seen:
            raise ValueError(f"Duplicate source_id: {source.source_id}")
        seen.add(source.source_id)
    return sources


def sources_by_family(
    family: str, manifest_dir: Path = DEFAULT_MANIFEST_DIR
) -> list[Source]:
    """Return the sources of one family in manifest order."""
    return [s for s in load_sources(manifest_dir) if s.family == family]


def fetch(source: Source, raw_root: Path = DEFAULT_RAW_ROOT) -> Path:
    """Download a source if it is not cached; verify its hash either way."""
    destination = source.path(raw_root)
    download(
        source.url,
        destination,
        source.sha256,
        headers=REQUEST_HEADERS,
        normalise=NORMALISERS[source.normalise],
        max_bytes=MAX_SOURCE_BYTES,
    )
    return destination


__all__ = [
    "DEFAULT_MANIFEST_DIR",
    "DEFAULT_RAW_ROOT",
    "REQUEST_HEADERS",
    "Source",
    "fetch",
    "strip_cdn_script",
    "load_manifest",
    "load_sources",
    "sources_by_family",
]
