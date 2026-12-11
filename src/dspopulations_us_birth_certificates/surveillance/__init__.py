# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Published birth defects surveillance data on Down syndrome.

AI-assisted module by Claude Code (Opus 5.5).

The package extracts published tables from the National Birth Defects
Prevention Network (NBDPN) and its member programmes into one long table of
counts and prevalence. ``schema`` defines that table and its checks.
``sources`` reads the reviewed source manifests and downloads files with hash
checks. Each parser module turns one family of published tables into rows of
the shared schema.

Surveillance counts are not birth certificate counts. Most programmes count
all pregnancy outcomes they ascertain, not only live births, and their case
finding methods differ. Keep the programme metadata with every comparison.
"""
