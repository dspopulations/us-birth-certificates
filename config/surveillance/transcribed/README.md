> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

# Transcribed surveillance values

Each CSV here holds values typed from published journal tables. Each value
can be reviewed in git, and loading needs no source file. The columns follow
`ESTIMATE_COLUMNS` in `src/dspopulations_us_birth_certificates/surveillance/schema.py`.

## `national-estimates-down-syndrome.csv`

This file holds national estimates of Down syndrome (trisomy 21) from two
articles in *Birth Defects Research*:

- Mai et al. (2019), deliveries in 2010-2014, source `mai_2019_pmc`.
- Stallings et al. (2024), deliveries in 2016-2020, source `stallings_2024_pmc`.

The values come from the accepted author manuscripts in PubMed Central. The
versions of record are paywalled and were not compared. The manifest
`config/surveillance/sources/national-estimates.json` lists the files and
their hashes.

Canfield et al. (2006, deliveries in 1999-2001) and Parker et al. (2010,
deliveries in 2004-2006) are paywalled. Their estimates appear here only as
the later articles list them. Their `source_id` is the later article.

The CDC/NBDPN data brief for 2018-2022 is not transcribed. The loader reads
it from the PDF.

`source_page` gives the table and, where needed, the section and column, for
example `Table 2, section "Adjusted for maternal age"`. The check
`verify_transcribed()` in `surveillance/national_estimates.py` uses it to
find the Trisomy 21 row. It confirms that every number in a row appears in
that row of the cached source. Live-birth totals are checked against the
whole table, including its notes.

`notes` gives the definition, the programmes and live births covered, and any
problem found. Values stay as printed, with any problem described in `notes`.
For example, the Stallings et al. total of 6,756 cases does not give the
printed 16.33 per 10,000 with the stated 4,141,961 live births. That row
therefore leaves `live_births` blank.
