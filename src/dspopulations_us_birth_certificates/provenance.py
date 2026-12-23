"""Facts that identify the code, inputs and outputs of an analysis run.

The shared ``dse_research_utils.metadata.provenance`` module reads the raw
facts. This module applies them to this repository. Each script adds its own
scope text and keeps its own manifest keys.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from dse_research_utils.metadata.provenance import (
    git_snapshot,
    package_versions,
    sha256_file,
)

# ``<repo>/src/<package>/provenance.py`` in an editable install.
REPO_ROOT = Path(__file__).resolve().parents[2]


def portable_path(path: Path | str) -> str:
    """Name a file without the user's home directory or Windows separators.

    Files in the repository get a path relative to its root. Other files under
    the home directory start with ``~/``. Published manifests then name files
    the same way on each machine.
    """
    resolved = Path(path).expanduser().resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    home = Path.home().resolve()
    if resolved.is_relative_to(home):
        return "~/" + resolved.relative_to(home).as_posix()
    return resolved.as_posix()


def code_hashes(script: Path | str) -> dict[str, str]:
    """SHA-256 of ``script`` and every project module loaded so far.

    The list comes from ``sys.modules``, so a new import cannot be left out.
    Call this after the analysis, when lazy imports have also been loaded.
    """
    roots = (REPO_ROOT / "src", REPO_ROOT / "scripts")
    files = {Path(script).resolve()}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        path = Path(name).resolve()
        if path.suffix == ".py" and any(path.is_relative_to(root) for root in roots):
            files.add(path)
    hashes = {portable_path(path): sha256_file(path) for path in files}
    return dict(sorted(hashes.items()))


def file_hashes(paths: Iterable[Path | str]) -> dict[str, str]:
    """SHA-256 of each file, under its portable path."""
    return {portable_path(path): sha256_file(path) for path in paths}


def artefact_hashes(
    output_dir: Path, *, exclude: Iterable[str] = ("manifest.json",)
) -> dict[str, str]:
    """SHA-256 of every file below ``output_dir``, except the named files."""
    skipped = set(exclude)
    return {
        path.relative_to(output_dir).as_posix(): sha256_file(path)
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.name not in skipped
    }


def run_facts(packages: Iterable[str]) -> dict[str, Any]:
    """Git, Python, platform, package and lockfile facts for a manifest."""
    snapshot = git_snapshot(REPO_ROOT)
    lockfile = REPO_ROOT / "uv.lock"
    return {
        "git_commit": snapshot.commit,
        "git_dirty": snapshot.dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(packages),
        "lockfile_sha256": sha256_file(lockfile) if lockfile.is_file() else None,
    }
