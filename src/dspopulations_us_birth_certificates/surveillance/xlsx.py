# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Read cell values from a simple Excel workbook with the standard library.

AI-assisted module by Claude Code (Opus 5.5).

State programmes publish small tables as ``.xlsx`` files. Reading the XML
directly avoids an extra dependency and keeps each cell's stored value. For a
formula cell this is the value Excel saved, not the formula.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def column_index(ref: str) -> int:
    """Return the zero-based column of a cell reference such as ``"C12"``."""
    letters = re.match(r"[A-Z]+", ref)
    if letters is None:
        raise ValueError(f"unparseable cell reference: {ref!r}")
    index = 0
    for char in letters.group(0):
        index = index * 26 + (ord(char) - 64)
    return index - 1


def read_sheet_cells(
    path: Path, sheet: str = "xl/worksheets/sheet1.xml"
) -> dict[int, dict[int, str]]:
    """Return ``{row number: {column index: stripped text}}`` for one sheet.

    Row numbers are as printed in Excel (from 1); columns count from 0.
    Empty cells are left out.
    """
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        shared = (
            [
                "".join(node.text or "" for node in item.iter(f"{NS}t"))
                for item in ET.fromstring(archive.read("xl/sharedStrings.xml")).iter(
                    f"{NS}si"
                )
            ]
            if "xl/sharedStrings.xml" in names
            else []
        )
        root = ET.fromstring(archive.read(sheet))
    rows: dict[int, dict[int, str]] = {}
    for row in root.iter(f"{NS}row"):
        cells: dict[int, str] = {}
        for cell in row.iter(f"{NS}c"):
            kind = cell.attrib.get("t")
            if kind == "inlineStr":
                # Inline strings keep their text in <is>, not in <v>.
                inline = cell.find(f"{NS}is")
                if inline is None:
                    continue
                text = "".join(node.text or "" for node in inline.iter(f"{NS}t"))
            else:
                value = cell.find(f"{NS}v")
                if value is None or value.text is None:
                    continue
                text = shared[int(value.text)] if kind == "s" else value.text
            cells[column_index(cell.attrib["r"])] = text.strip()
        if cells:
            rows[int(row.attrib["r"])] = cells
    return rows


__all__ = ["column_index", "read_sheet_cells"]
