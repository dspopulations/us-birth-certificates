"""Links, heading anchors and tables in the tracked Markdown and Quarto files."""

from __future__ import annotations

import posixpath
import re
import subprocess
from collections import Counter
from functools import cache
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"[ >]*(`{3,}|~{3,})(.*)")
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|^\[[^\]]+\]:\s*(\S+)")


def prose_lines(text: str) -> list[str]:
    """Return the lines of ``text``, with fenced code blocks and YAML blanked."""
    lines = text.splitlines()
    end = lines.index("---", 1) if lines[:1] == ["---"] and "---" in lines[1:] else -1
    prose, fence = [""] * (end + 1), ""
    for line in lines[end + 1 :]:
        match = FENCE.match(line)
        if fence:
            # Only the same character, at least as long and alone, closes a block.
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
            line = ""
        elif match and not (match[1][0] == "`" and "`" in match[2]):
            fence, line = match[1], ""
        prose.append(line)
    return prose


def anchors(text: str) -> set[str]:
    """Return the heading anchors that GitHub makes, and any explicit ids."""
    found, seen = set(), Counter()
    for line in prose_lines(text):
        found.update(re.findall(r"\{#([^\s}]+)", line))
        found.update(re.findall(r"<a (?:id|name)=\"([^\"]+)\"", line))
        if not (heading := re.match(r" {0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$", line)):
            continue
        title = re.sub(r"\s*\{#[^}]*\}$", "", heading[1])
        title = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", title).lower()
        slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        found.add(f"{slug}-{seen[slug]}" if seen[slug] else slug)
        seen[slug] += 1
    return found


def links(text: str) -> list[tuple[int, str]]:
    """Return the line number and target of each link that is not a URL."""
    return [
        (number, target)
        for number, line in enumerate(prose_lines(text), start=1)
        for match in LINK.finditer(re.sub(r"(`+)(?!`).+?(?<!`)\1(?!`)", "", line))
        if not re.match(r"[a-z][a-z0-9+.-]*:", target := match[1] or match[2])
    ]


def broken_tables(text: str) -> list[int]:
    """Return the line numbers of table rows that do not have the header's cells."""
    broken, cells = [], 0
    for number, line in enumerate(prose_lines(text), start=1):
        if not line.startswith("|"):
            cells = 0
            continue
        count = len(re.findall(r"(?<!\\)\|", line))
        cells = cells or count
        if count != cells:
            broken.append(number)
    return broken


@pytest.fixture(scope="module")
def files() -> set[str]:
    """Return the files that Git tracks, and new files that it does not ignore."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if listed.returncode:
        pytest.skip("not a Git checkout")
    return {name for name in listed.stdout.split("\0") if (ROOT / name).is_file()}


def test_anchors_follow_github():
    text = """---
title: "# Not a heading"
---
# Results
## The `f` rate, 2016–2024 (89% ETI)
```bash
# A comment
~~~
## Another comment
```
## Results
## See [the note](note.md#part) ##
## Named {#sec-named}
"""
    assert anchors(text) == {
        "results",
        "the-f-rate-20162024-89-eti",
        "results-1",
        "see-the-note",
        "named",
        "sec-named",
    }


def test_links_skip_code_and_urls():
    text = """[a](a.md) and `[b](b.md)` and [c](https://example.org) ![d](<d.png> "D")
````
[e](e.md)
```
[f](f.md)
````
[g]: g.md#part
"""
    assert links(text) == [(1, "a.md"), (1, "d.png"), (7, "g.md#part")]


def test_links_and_anchors_resolve(files):
    folders = {parent.as_posix() for name in files for parent in Path(name).parents}
    documents = sorted(name for name in files if name.endswith((".md", ".qmd")))

    @cache
    def anchors_of(name: str) -> set[str]:
        return anchors((ROOT / name).read_text(encoding="utf-8"))

    broken = []
    for name in documents:
        for line, target in links((ROOT / name).read_text(encoding="utf-8")):
            if name.endswith(".qmd") and target.endswith(".png"):
                continue  # A report template shows figures from its run directory.
            path, _, anchor = unquote(target).partition("#")
            linked = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
            linked = linked if path else name
            if linked not in files | folders:
                broken.append(f"{name}:{line} {target} is not in the repository")
            elif anchor and linked in documents and anchor not in anchors_of(linked):
                broken.append(f"{name}:{line} {target} has no such heading")
    assert broken == []


def test_table_rows_match_their_header(files):
    broken = [
        f"{name}:{line}"
        for name in sorted(files)
        if name.endswith((".md", ".qmd"))
        for line in broken_tables((ROOT / name).read_text(encoding="utf-8"))
    ]
    assert broken == []
