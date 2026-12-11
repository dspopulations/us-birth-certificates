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

import hashlib
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import truststore

from dspopulations_us_birth_certificates.file_io import write_atomically
from dspopulations_us_birth_certificates.ingest.layouts import sha256
from dspopulations_us_birth_certificates.ingest.sources import download, save_json

DEFAULT_MANIFEST_DIR = Path("config/surveillance/sources")
DEFAULT_RAW_ROOT = Path("data/raw/surveillance")
# Some publishers refuse urllib's default user agent. This generic name
# identifies no person or project.
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-data-client)"}
NORMALISERS = frozenset({"none", "strip_cdn_script"})
# Cloudflare appends a script carrying a per-request token to HTML responses.
_CDN_SCRIPT = re.compile(
    rb"<script>(?:(?!</script>).)*?/cdn-cgi/challenge-platform/(?:(?!</script>).)*?</script>",
    re.S,
)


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


def strip_cdn_script(data: bytes) -> bytes:
    """Remove the per-request CDN script from an HTML response."""
    return _CDN_SCRIPT.sub(b"", data)


def fetch(source: Source, raw_root: Path = DEFAULT_RAW_ROOT) -> Path:
    """Download a source if it is not cached; verify its hash either way."""
    destination = source.path(raw_root)
    if source.normalise == "none":
        download(source.url, destination, source.sha256, headers=REQUEST_HEADERS)
    else:
        _download_normalised(source, destination)
    return destination


def _download_normalised(source: Source, destination: Path, attempts: int = 3) -> None:
    """Download, normalise and hash a page that varies between requests."""
    if not source.url.startswith("https://"):
        raise ValueError("Source downloads require HTTPS")
    if destination.exists():
        if sha256(destination) != source.sha256:
            raise ValueError(f"Cached source hash differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    request = urllib.request.Request(source.url, headers=REQUEST_HEADERS)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60, context=context) as r:
                if not r.url.startswith("https://"):
                    raise ValueError("Source redirected away from HTTPS")
                raw = r.read()
                metadata = {
                    "url": source.url,
                    "final_url": r.url,
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "etag": r.headers.get("ETag"),
                    "last_modified": r.headers.get("Last-Modified"),
                    "normalise": source.normalise,
                }
            break
        except OSError, urllib.error.URLError:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2**attempt, 8))
    else:
        raise ValueError("attempts must be positive")
    data = strip_cdn_script(raw)
    digest = hashlib.sha256(data).hexdigest()
    if digest != source.sha256:
        raise ValueError(
            f"Normalised bytes differ from the reviewed hash for {source.source_id}; "
            "review the new release"
        )
    write_atomically(destination, lambda temporary: temporary.write_bytes(data))
    metadata.update(sha256=digest, bytes=len(data), cached=False)
    save_json(destination.with_suffix(destination.suffix + ".json"), metadata)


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
