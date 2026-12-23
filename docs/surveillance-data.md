> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

# Surveillance data on Down syndrome

This guide describes the database of published birth defects surveillance data on Down syndrome (trisomy 21). It covers the sources, the tables, the build command, the checks and the limits of comparison with birth certificates.

The database holds published aggregate tables only. It holds no record-level data.

## Build

Run from the repository root after `uv sync --locked`:

```bash
uv run python scripts/build_surveillance_database.py
```

The script downloads each reviewed source into `data/raw/surveillance/` and checks its SHA-256 hash. It then parses the tables and writes these tracked files to `data/surveillance/`:

| File | Contents |
| --- | --- |
| `down-syndrome-estimates.csv` | One row per published value set: source, area, delivery years, stratum, cases, live births and prevalence |
| `programmes.csv` | Programme methods and pregnancy outcomes as each directory reports them |
| `programme-profiles.csv` | Pregnancy outcomes for each source and area, with the matched directory entry where available |
| `sources.csv` | Every reviewed file, with its URL and hash |
| `state-certificate-comparison.csv` | Surveillance totals beside CDC WONDER certificate counts for the same state and years |
| `count-reconciliation.csv` | Pooled totals beside annual sums and other sources for the same area and years |
| `validation-issues.csv` | Check results that are not clean, marked known or new |

It also writes `data/surveillance/surveillance.db`, a DuckDB file with the same tables and the WONDER extract. Its `state_totals` view joins each total row to its programme profile. Git ignores the database and the raw files.

Use `--no-download` to work from cached files only. The build checks their hashes. An empty or missing manifest directory stops the build before it writes any outputs.

## Sources

Each JSON file in `config/surveillance/sources/` lists one family of files. A download whose hash differs from the reviewed hash fails, so a revised report must be reviewed before its values enter the database.

The National Birth Defects Prevention Network (NBDPN) web pages are served through a content delivery network that adds a script with a request token to each HTML file. Entries marked `"normalise": "strip_cdn_script"` remove only that script before hashing. The table content is not changed.

| Manifest | Sources | Delivery years | Strata |
| --- | --- | --- | --- |
| `nbdpn-2026-state-html.json` | NBDPN 2026 state tables, one HTML page for each of 41 programmes | 2018–2022, pooled | Maternal race and ethnicity; maternal age under 35 and 35 or over |
| `nbdpn-state-pdf.json` | NBDPN 2026 all-states PDF; 2024 data and directory; state data supplements to the 2017, 2018 and 2019 annual reports | 2018–2022, 2016–2020, 2012–2016, 2011–2015 and 2010–2014, pooled | As above |
| `nbdpn-archive-pdf.json` | Internet Archive copies of the NBDPN state data for the 2012–2016 annual reports and the 2022 web release | 2005–2009 to 2009–2013, and 2014–2018, pooled | As above |
| `nbdpn-directory.json` | NBDPN 2026 State Directory | None | Programme name and start year only |
| `national-estimates.json` | CDC/NBDPN 2018–2022 data brief; Mai et al. (2019); Stallings et al. (2024) | 1999–2001 to 2018–2022 | National totals, crude and adjusted |
| `state-programmes.json` | Texas Birth Defects Registry Table 2A (two editions); Michigan Birth Defects Registry; New York State Birth Defects Registry open data; Puerto Rico surveillance system workbook; Wisconsin tracking data | Annual, except Wisconsin (rolling five-year windows) | Totals; New York by area and infant sex; Wisconsin by infant sex, maternal race, Hispanic origin and age |

Programme periods within one NBDPN release can differ from the release title. Each programme's period comes from its own table heading. Windows from consecutive reports overlap by up to four years, so never sum counts across reports.

The archived reports are copies of nbdpn.org held by the Internet Archive. Some copies there are cut off at 1 MiB; the manifest lists complete copies only. The 2022 release uses font codes that the parser decodes. The programme directories in these reports are parsed with the data tables. The 2012 and 2013 reports print several profiles on a page, and the 2013 report prints Virginia's profile twice; the row keeps the first and notes the second. The 2022 release marks profiles last updated in 2019 with an asterisk, which the row notes. Reports from 2000 to 2011 are not included: most are scanned images without a text layer.

The state programme sources differ from NBDPN tables in ways that matter:

- **Texas** counts live births, stillbirths and terminations found by active review of records. Each edition revises earlier years, so the source ID names the edition. Live births are not printed.
- **Michigan** counts live births diagnosed within one year, from passive reports. The coding changed from ICD-9 to ICD-10 in October 2015.
- **New York** counts children born alive to residents and matched with a birth certificate. Conditions are reportable to age two.
- **Puerto Rico** reports children born in Puerto Rico, with diagnosis by karyotype, suspicion or clinical findings. The workbook does not say which pregnancy outcomes are counted. 2020 and 2021 are preliminary. CDC WONDER has no Puerto Rico data, so these rows have no certificate comparison.
- **Wisconsin** counts come from vital records and hospital records. They are not independent of birth certificates. Race and Hispanic origin are tabulated separately.

Transcribed national values are in `config/surveillance/transcribed/`. Its README explains how each value is checked against the cached source.

## Table definitions

`src/dspopulations_us_birth_certificates/surveillance/schema.py` defines the columns. The main points:

- One estimate row is one source, area, period of delivery years, condition and stratum.
- `table_id` names the published table, such as `race_ethnicity` or `maternal_age`. A source can print the same total in two tables; both rows are kept.
- `stratum_type` identifies a total or a grouping by race and ethnicity, maternal age or infant sex. `STRATA` lists the codes for each grouping. `maternal_race_ethnicity` uses mutually exclusive groups. `sponsor_race_ethnicity` marks Department of Defense reports that use the military sponsor's race and ethnicity. The sponsor can be either parent. `maternal_race` and `maternal_ethnicity` identify sources that tabulate race and Hispanic origin separately, so a race group there includes Hispanic mothers. The printed headings are kept in `stratum_label`.
- A footnote in Maryland's 2012 table says Hispanic mothers are included in each race group. The headings print non-Hispanic groups, and the group live births sum exactly to the total. The groups are therefore kept as `maternal_race_ethnicity`, and a row note gives the sums. If a table's groups ever sum to more than its total, the stratum-sum check reports it for review.
- A suppressed count stays missing and `cases_suppressed` is true. `cases_upper_bound` holds the largest count the source permits when it gives a bound. `cases_suppression_symbol` preserves a printed mark such as California's asterisk in 2012. The asterisk can also protect another cell, so those rows have no bound.
- `prevalence_type` is `crude` for published cases divided by live births. National estimates standardised for maternal age or race and ethnicity use an `adjusted_` prefix.
- `geography_code` uses postal codes. `GA-MACDP` is the Metropolitan Atlanta Congenital Defects Program, including the tables headed "Georgia" in the 2012 and 2013 reports. It covered five counties before 2012 and three of them from 2012, as the programme's table comments in the 2015 to 2017 reports say. `GA` marks the statewide programme. `DOD` is the Department of Defense programme for military families. `US` marks national estimates.
- `notes` keeps the programme's footnotes and comments on the whole submission or on trisomy 21.

Programme rows use `(source_id, geography_code)` as the key, because methods change between reports. Each row keeps the printed pregnancy outcome text. `includes_fetal_deaths` and `includes_terminations` are read from it, and `live_birth_limits`, `fetal_death_limits` and `termination_limits` keep the bracketed gestational-age or weight limit printed after each outcome type. A termination limit that starts "Combined with other losses:" means terminations are reported with miscarriages and cannot be separated. The flags are missing when the text names no outcome type, as in Montana's profiles from 2012 to 2015.

In `programme-profiles.csv`, `pregnancy_outcomes`, `includes_fetal_deaths` and `includes_terminations` describe the counts for the named source and area. Check `outcomes_basis` before using these fields. A value of `report` means the source states the definition for its own counts:

- Michigan's annual registry series, New York's open data and Wisconsin's tracking data count live births. Puerto Rico's workbook leaves the definition unstated, so both flags are missing.
- NBDPN programmes often state their outcomes in the comments printed with their tables. `config/surveillance/reported-outcomes.csv` records a reviewed reading of those comments for each source and area where they say which outcome types the counts include. Its `note` column records qualifications, such as terminations reported with miscarriages or a definition that covers only some years. A row with a note but no definition keeps the directory outcomes. Review the comments in `outcomes_comments` before adding or changing a row.

A value of `directory` means that applying the programme's directory definition to those counts is an assumption. The table comments sometimes contradict the directory. For example, Nevada's tables from 2012 to 2018 say live births only, while its directory lists fetal deaths and terminations. A later directory can also differ from the comments in earlier tables: Louisiana, Michigan, Minnesota, New Jersey, New York and Ohio each have tables that say live births only, but their 2024 directory entries list fetal deaths.

`outcomes_note` gives the reviewed reading and `outcomes_comments` the printed comments on pregnancy outcomes, from the estimate notes. The limit columns come from the matched directory entry.

The fields prefixed with `directory_` preserve the background outcome definition and flags. The programme name, case-finding method and age limit in the profile also describe the directory entry. `profile_source_id` names that directory. The build uses the same release when it contains a full profile (`same_release`), otherwise the latest earlier profile (`latest_earlier`). These fields are blank when there is no matching directory. The 2026 directory gives no case-finding method, pregnancy outcomes or age limit, so the 2024 directory supplies the background for that release. Indiana's directory lists fetal deaths in the mother's pregnancy history. Its flag for fetal deaths in the current pregnancy is false, and the row notes why.

## Checks

The build runs six kinds of check:

1. Schema checks: required fields, codes, unique keys, suppression flags and printed rates against cases and live births, allowing for rounding.
2. Internal consistency: totals printed in two tables of one source must agree. Counts within one classification must not sum to more than its total. The check sums race separately from Hispanic origin when groups overlap.
3. Cross-format checks: when the manifest includes the 2026 NBDPN PDF and HTML files, each must produce rows. Their counts, suppression flags and bounds, live births and prevalence must agree for each group.
4. Transcription checks: each typed national value must appear in the cited table of the cached source.
5. Denominator checks: for a source that prints a rate but no live births, cases divided by the rate give an implied denominator. It must be within 5% of certificate live births for the same state and years.
6. Missing row checks: each NBDPN PDF table must have a Down syndrome row. Six tables for Alaska, Ohio and Pennsylvania print none. `TABLES_WITHOUT_ROW` in `surveillance/nbdpn_pdf.py` lists them.

A check that fails is reported, not corrected. `config/surveillance/known-source-issues.csv` lists confirmed errors in the published tables, each with an explanation. Any other issue is new and makes the build exit with status 1. Review a new issue against the source before adding it to that list. The build also reports known issues that it no longer finds.

The Michigan, Puerto Rico and Texas parsers stop the build at a table row that they cannot read. The error names the file and the row.

## CDC WONDER tables

CDC WONDER hides state counts from 1 to 9. Its [terms](https://wonder.cdc.gov/datause.html) bar publishing them. A hidden count can also be worked out when a total and its other parts are visible. So the repository tracks only four tables, and tests them together:

| File in `data/` | Contents |
| --- | --- |
| `us-births-wonder-national-year-2016-2024.csv` | National births and counts by year |
| `us-births-wonder-state-year-2016-2024.csv` | State births and counts by year |
| `us-births-wonder-state-pooled-2016-2024.csv` | State births and counts over all years. For a state with a hidden year, the total is `withheld` if it is 10 or more and `suppressed` if it is 1 to 9 |
| `us-births-wonder-state-race-groups-2016-2024.csv` | State births and counts over all years for five maternal groups, as a visible sum and a number of hidden cells |

Keep raw extracts in `data/raw/wonder/`, which Git ignores. To rebuild the last two tables, or to test the tracked ones, run:

```bash
uv run python scripts/protect_wonder_tables.py
uv run python scripts/protect_wonder_tables.py --check
```

The check reads the tracked tables only. It fails if any hidden count has fewer than five possible values left. That includes the sum of a merged group's hidden cells, a hidden total over all years and what remains of a total. It also uses what a status tells the reader: `suppressed` means 1 to 9, and `withheld` means 10 or more. It reports how many counts fail and names no state. It covers these four tables and the national counts by maternal group. It does not read text, so do not quote a state total or rate that the tables withhold. The test suite also reads every other tracked table with certificate counts by state. It fails if one shows a count for a period that includes a hidden year, or if a table by state and race differs from the tracked one.

### Raw extracts

The rebuild needs two raw extracts, which are not published. They were taken on 3 August 2026 from [Natality, 2016–2024 (expanded)](https://wonder.cdc.gov/natality-expanded-current.html), WONDER dataset `D149`. To take them again:

1. Accept the data use terms.
2. Group by state of residence (`D149.V21-level1`). For the race extract, also group by Single Race 6 (`D149.V42`) and Hispanic origin (`D149.V43`).
3. Include all years, and show zero and suppressed values.
4. Run one query for all births. Run another for births with Down syndrome (`D149.V132`) confirmed or pending. For the state totals, run a third for confirmed alone.
5. Join the results into one CSV file for each extract, with the columns below. The repository has no script for this step.

| File in `data/raw/wonder/` | Rows | Columns |
| --- | ---: | --- |
| `us-births-wonder-state-pooled-2016-2024.csv` | 51 | `state`, `state_code`, `births`, `births_status`, `ds_cp`, `ds_cp_status`, `ds_confirmed`, `ds_confirmed_status` |
| `us-births-wonder-state-race-pooled-2016-2024.csv` | 1,377 | `state`, `race6`, `hisp`, `state_code`, `race6_code`, `hisp_code`, `births`, `births_status`, `ds_cp`, `ds_cp_status` |

`ds_cp` counts confirmed or pending entries. Each status is `observed`, `suppressed` or `zero`. A suppressed value is the word `Suppressed`.

The SHA-256 hashes of the extracts we used are below. A new extract may differ in layout and so in hash.

```text
7d40a0a0bc3ba5a6779c1c9a8325a83f746079f51384e0525e1de8a71fbcfd4d  us-births-wonder-state-pooled-2016-2024.csv
648b0c67fb6f85fedb007360137c3c2b332f7c4694a2ce531b061e17494d8b04  us-births-wonder-state-race-pooled-2016-2024.csv
```

## Comparing with birth certificates

`state-certificate-comparison.csv` joins each surveillance total with the CDC WONDER state-by-year extract, `data/us-births-wonder-state-year-2016-2024.csv`. The certificate count is the confirmed or pending Down syndrome checkbox among live births by state of residence. WONDER suppresses state counts from 1 to 9 and shows zeros. A period with a suppressed year gets lower and upper bounds instead of a point count. The 2026 NBDPN release has one row per programme for each format, HTML and PDF, with the same values; use one of them. Only periods within 2016–2024 can be compared. Public natality files have no state identifier from 2005, and WONDER has no anomaly data before 2016 (see the [WONDER feasibility note](../notes/20260803-cdc-wonder-state-level-feasibility.md)).

Three ratios are reported:

- `coverage_ratio` divides surveillance live births by certificate live births. A value far from 1 means the programme covers part of the state or a different population. California's programme covers 10 counties, so its ratio is about 0.3. Rows with a ratio between 0.95 and 1.05 are marked `statewide`.
- `implied_to_certificate_births` divides the implied denominator (cases divided by the printed rate) by certificate live births. It is computed only when the source prints no live births. A value far from 1 means the count and rate do not fit the state's births.
- `certificate_to_surveillance` divides certificate prevalence by surveillance prevalence. Surveillance prevalence is cases divided by live births when both are printed, otherwise the printed rate.

The last ratio is not recording sensitivity. Read it with these differences in mind:

- **Pregnancy outcomes.** Many programmes count fetal deaths and elective terminations. A live-birth certificate cannot record those cases. Others count live births only. In the DuckDB `state_totals` view, read `reporting_outcomes` and both inclusion flags alongside `outcomes_basis`, `outcomes_note` and `outcomes_comments`. The `programme_outcomes` column gives the directory text, and the limit columns give its gestational limits.
- **Case finding.** Active programmes review medical records. Passive programmes rely on reports, with or without confirmation. Passive systems can miss cases or include unconfirmed ones.
- **Timing.** Programmes can add diagnoses made after birth, up to an age limit. The certificate is completed around delivery.
- **Residence and denominators.** Programmes count births to residents of their catchment area. Small differences in live births can reflect residence rules or data vintage.
- **Published errors.** Some tables contain inconsistent denominators. See the known issues file.

The [aims](../plans/readme.md) also apply. A surveillance count is not a verified count of missed certificate diagnoses, and the ratio does not identify which births were missed. The [recording evidence note](../notes/20261211-surveillance-recording-evidence.md) summarises what the ratios show, and `scripts/analyse_surveillance_recording.py` reproduces its tables and figure.

## Reconciling counts

`count-reconciliation.csv` sets each pooled total beside other counts for the same area and years:

- `annual_sum`: the sum of an annual series that covers every year of the period;
- `same_period`: a pooled total from another source for exactly the same years. The NBDPN source is the reference.

Counts from one programme should agree when they come from the same data vintage. A difference can come from later case additions, a changed case definition, different data sources within a state or an extraction error. Two formats of one release are compared by the cross-format check instead.

## Exporting a spreadsheet

`scripts/export_surveillance_workbook.py` writes the NBDPN race and ethnicity tables to `output/surveillance/nbdpn-down-syndrome-race-ethnicity.xlsx`, which git ignores. It reads the tracked CSVs, so run the build first when sources change.

```bash
uv run python scripts/export_surveillance_workbook.py
```

The workbook has a notes sheet and one sheet per NBDPN PDF release, newest first. Each sheet is named by release year and the delivery years most programmes cover. Each release sheet follows a layout requested by a collaborator:

- Column A names the area. The Department of Defense programme reads `DOD`.
- Columns B to G hold Down syndrome counts and columns I to N hold live births. Each block covers non-Hispanic White (`NHW`), non-Hispanic Black (`NHB`), Hispanic (`HIS`), non-Hispanic Asian or Pacific Islander (`AS/PI`), non-Hispanic American Indian or Alaska Native (`AIAN`) and the printed total (`tot`).
- Column P gives the delivery years of the programme's table, which can be fewer than the release covers.
- Column Q gives the race definition for rows where it differs from the headings. In the 2012 to 2022 releases, the Department of Defense tables use the race and ethnicity of the military sponsor, who can be either parent.

Suppressed counts keep the printed limit, such as `<5`, or the source's symbol, such as California's `*`. Other counts hidden without a bound read `suppressed`. A blank cell is a group the programme did not print. The 2026 sheet uses the PDF. The HTML pages give the same values.

## Adding a source

1. Download the file into a scratch directory and review it.
2. Add an entry to a manifest in `config/surveillance/sources/`, with its SHA-256 hash and size.
3. Register a parser in `surveillance/build.py` that returns rows of the shared schema.
4. Run the build, review every new issue against the source and record confirmed source errors in the known issues file.
5. Add tests that do not need the downloaded file.
