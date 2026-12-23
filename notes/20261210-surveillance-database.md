> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

# Published surveillance counts of Down syndrome and birth certificates by state

**First build:** 10 December 2026. **Revised:** 11 December 2026.

This note describes the published surveillance counts and compares them with birth certificate counts. The figures come from the 11 December rebuild. The [surveillance data guide](../docs/surveillance-data.md) gives the sources and build commands.

## What was built

`scripts/build_surveillance_database.py` downloads each reviewed source, checks its hash, parses it and writes tracked CSVs to `data/surveillance/`. Every value is a published aggregate. The build stores no record-level data.

The build reads 64 files and writes 4,921 estimate rows. Of these, 4,872 cover 49 states, territories and sub-state or military programmes, and 49 are national estimates.

| Source family | Files | Estimate rows | Delivery years |
| --- | ---: | ---: | --- |
| NBDPN 2026 state HTML pages | 41 | 369 | 2018–2022 |
| NBDPN state PDFs (2017, 2018, 2019, 2024 and 2026 reports) | 5 | 1,833 | 2010–2014 to 2018–2022 |
| Archived NBDPN state PDFs (2012–2016 reports and the 2022 release) | 6 | 2,087 | 2005–2009 to 2014–2018 |
| NBDPN 2026 State Directory | 1 | 0 | Programme details only |
| State programme files, including two companion files (Texas, Michigan, New York, Puerto Rico, Wisconsin) | 8 | 583 | 1992–2024 |
| National estimates (two articles and the 2026 data brief) | 3 | 49 | 1999–2022 |

The NBDPN tables now give pooled state counts for every five-year window from 2005–2009 to 2018–2022, except 2013–2017, 2015–2019 and 2017–2021. The archive inventory found no NBDPN state tables for those windows. The 2026 release is published as HTML pages and as a PDF. The two give the same values in all 369 rows. Programme methods come from the 11 NBDPN directories published with every report from 2012 to 2026 (537 rows).

The 2012 and 2013 reports label the metropolitan Atlanta tables "Georgia". Their totals of 456 and 535 cases cover five counties. The programme's comments in the 2015 to 2017 reports say its catchment fell to three of those counties in 2012. The Department of Defense tables in the 2012 to 2022 releases take race and ethnicity from the military sponsor, who can be either parent. The workbook marks these rows. Maryland's 2012 table has a footnote saying Hispanic mothers are included in each race group. Its headings print non-Hispanic groups, and the group live births sum exactly to the total, so the rows keep the headings and a note records the conflict. The workbook also keeps California's two printed asterisks in the 2012 report because either count could have been hidden to protect another cell.

## Errors and inconsistencies in the sources

The build reports these and keeps the published values. Each is listed with an explanation in `config/surveillance/known-source-issues.csv`.

- **New York, NBDPN 2018–2022.** The maternal-age table prints live births that sum to 315,407. Its rates imply about 1.07 million births, and the race and ethnicity table prints 1,070,019. The maternal-age denominators are wrong; the rates fit the counts.
- **Virginia, NBDPN 2018–2022.** The maternal-age rates (6.4 and 27.7 per 10,000) do not fit the printed counts and births. The printed births sum to 398,583 against a total of 483,188.
- **Alaska, NBDPN 2018–2022.** The two tables give different totals, 63 and 65 cases.
- **Wisconsin tracking data, 2019–2023 and 2020–2024.** Cases divided by the printed rate give about 243,000 and 180,000 live births. CDC WONDER has 305,448 and 301,864 Wisconsin births for those years. The implied denominators are close to four and three years of births. The source does not explain this.
- **Stallings et al. (2024).** The national total of 6,756 cases does not give the printed 16.33 per 10,000 with the stated 4,141,961 live births. The transcription README records the detail.

The older NBDPN supplements have errors of the same kind:

- **Vermont, 2017 supplement (2010–2014).** The maternal-age table prints 25,442 and 12,663 live births against a total of 30,412. Births to mothers aged 35 or over would be 42% of the total, and the printed rate at 35 or over (10.3 per 10,000) is far below other states.
- **Hawaii, 2018 supplement (2012).** The race and ethnicity table prints 27 cases and the maternal-age table 29, with the same live births.
- **Alaska, 2019 supplement (2012–2015).** The two tables print 56 and 66 cases, with the same live births.
- **New Mexico, 2019 supplement (2012–2016).** Non-Hispanic Black mothers: 2 cases and 2,663 live births give 7.5 per 10,000, but the table prints 9.6.

The archived 2012–2016 reports and the 2022 release add 16 more programme tables with errors or unexplained differences. Each was checked against the page. The main ones:

- **South Carolina, 2012–2014 reports.** Down syndrome was collected from 2008, but the tables print live births for the whole window. Rates use 2008 onwards. In the 2014 report the two tables give 253 and 167 cases.
- **Louisiana, 2012 and 2016 reports.** The notes say surveillance covered only some regions and hospitals. In 2009–2013 the share of births covered fell from 92% to 18%, and the two tables give 177 and 217 cases.
- **Alaska, 2013 report.** The maternal-age table prints about nine times the live births of the race and ethnicity table.
- **Wisconsin, 2012 report.** The race and ethnicity table includes stillbirths (431 cases) and the maternal-age table does not (426).
- **Wisconsin, 2022 release (2015–2018).** The two tables give 372 and 476 cases, and the maternal-age strata cover a small part of the total.
- **California, 2014 report.** The race and ethnicity live births sum to more than the printed total.
- **Small differences in live births** between the two tables of one programme: Arizona, Maryland, Rhode Island and West Virginia (2014), Maryland (2012) and Delaware (2015). Nebraska's two tables differ by one case (2016).

Some values pass the checks but look unusual. They were not checked further:

- Nebraska's 2011–2015 total is 699 cases (53.3 per 10,000), about three times its other periods (233 to 240 cases).
- Massachusetts's 2018–2022 race and ethnicity strata sum to 416 of 1,174 cases.
- Colorado's race and ethnicity strata sum to about 70% of its total in every release.

Totals include unknown and other race, so the last two may reflect missing race rather than an error.

## Agreement between sources for the same programme

`count-reconciliation.csv` compares each pooled NBDPN total with a programme's own counts for the same years. Five programmes publish both.

| Area | Programme's own counts | NBDPN windows compared | Programme count against NBDPN |
| --- | --- | ---: | --- |
| Texas | Registry Table 2A, annual sums (2022 and 2023 editions) | 11 | −0.4% to +2.1% |
| New York | Open data, annual sums | 11 | −10% to +4%, within ±4% in nine windows |
| Puerto Rico | Surveillance system workbook, annual sums | 10 | +0.3% to +3% to 2010–2014, then +18% to +26% |
| Michigan | Registry, annual sums | 7 | 8% to 25% lower |
| Wisconsin | Tracking data, five-year windows | 9 | +20% to +41% |

Each window counts once, including 2018–2022, which NBDPN published in two formats. Texas agrees closely in every window. Each Texas edition adds a few cases to earlier years, which fits later case additions. New York's annual counts differ from NBDPN by more than 4% in two windows. They sum to 1,525 against 1,693 in 2010–2014 (9.9% lower) and 1,496 against 1,583 in 2011–2015 (5.5% lower).

The other three differ in ways that need care:

- **Puerto Rico** agrees until 2010–2014. From 2011–2015 its own workbook has 18–26% more cases than NBDPN. The workbook dates from 2022, so later case additions or a changed case definition may explain it; the sources do not say.
- **Michigan's** own counts are live births diagnosed within one year, which may explain why they are lower in every window. NBDPN's Michigan tables follow the programme's NBDPN submission, which the 2024 directory says includes fetal deaths. The comments printed with Michigan's tables in the 2016 report and 2017 supplement say live births only.
- **Wisconsin's** tracking data draw on vital records and hospital records, while the NBDPN tables come from the registry. The two should not be treated as the same measure.

## Pregnancy outcomes

Birth certificates record live births only, so a surveillance count that includes stillbirths or terminations is not like for like. `programme-profiles.csv` gives an outcome definition for each of 491 source and area pairs. For 177, the source states the definition. These are the state series and 169 reviewed readings of the comments printed with NBDPN tables, kept in `config/surveillance/reported-outcomes.csv`. For the other 314, the build applies the programme's directory entry. That is an assumption.

In the 2012 to 2022 releases, the table comments contradict the directory entry for 29 pairs in 11 programmes:

- **Nevada** (2012 to 2018) says live births only. The directory lists fetal deaths and terminations.
- **West Virginia** (2012 to 2014) says stillbirths and terminations are not collected. The directory lists both.
- **Delaware** (2012 to 2017) reports terminations with stillbirths and miscarriages. The directory lists no terminations.
- **Maine** (2014 to 2016) says termination data are not available. The directory lists terminations.
- **Louisiana** (2018, 2019 and 2022 releases), **Michigan** (2016 and 2017), **Ohio** (2014) and **Vermont** (2015) say live births only. The directory lists fetal deaths.
- **Maryland** (2013 and 2016) defines terminations, which the directory leaves out. **Arizona** (2018) excludes terminations, which the directory lists. **North Dakota** (2013) says defects are not recorded for terminations.

The 2026 submissions from Arizona and Maine also narrow their directory entries: Arizona excludes terminations, and Maine counts live births only.

Some qualifications are kept in `outcomes_note`, because the flags cannot carry them. Massachusetts reports terminations with early miscarriages as unspecified non-live births from 2011. Rhode Island's 2026 comment covers 2018 to 2021 only. Illinois counts miscarriages for which families held funerals as fetal deaths and follows live births to age 2. North Dakota's comments from 2015 to 2017 say fetal deaths and terminations are not told apart. The gestational and weight limits printed in each directory are in `live_birth_limits`, `fetal_death_limits` and `termination_limits`.

## Comparison with birth certificates

`state-certificate-comparison.csv` sets each surveillance total beside CDC WONDER certificate counts for the same state and years. The certificate count is the confirmed or pending Down syndrome checkbox among live births. The table below uses the 2026 NBDPN release (mostly 2018–2022) and adds the ratio from the 2024 release (mostly 2016–2020). "Ratio" is certificate prevalence divided by surveillance prevalence. LB means live births, FD fetal deaths and TOP terminations of pregnancy. The 2026 submission supplies the outcome group when it gives a definition. Otherwise the table uses the 2024 directory. Case-finding methods come from the same directory, with changes or condition-specific methods taken from the submission. Only New York's differs: its 2026 comment says passive, where the 2024 directory and `programme-profiles.csv` say mixed.

| Area | Years | Surveillance cases | Surveillance per 10,000 | Certificate cases | Certificate per 10,000 | Ratio | Ratio, 2016–2020 | Outcomes counted | Case finding |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| FL | 2018–2022 | 1,398 | 12.9 | 247 | 2.3 | 0.18 | 0.17 | LB | passive with confirmation |
| MA | 2018–2022 | 1,174 | 34.3 | 215 | 6.3 | 0.18 | 0.20 | LB, FD, TOP | active |
| CA (10 counties) | 2018–2022 | 1,069 | 16.9 | 807 | 3.7 | 0.22 | 0.21 | LB, FD, TOP | active |
| TN | 2018–2022 | 607 | 15.0 | 137 | 3.4 | 0.23 | 0.24 | LB, FD | mixed |
| MI | 2018–2022 | 794 | 15.1 | 202 | 3.8 | 0.25 | 0.21 | LB, FD | passive with confirmation |
| TX | 2018–2022 | 2,824 | 15.0 | 698 | 3.7 | 0.25 | 0.27 | LB, FD, TOP | active |
| GA | 2018–2022 | 1,010 | 16.2 | 283 | 4.5 | 0.28 |  | LB, FD | mixed |
| MO | 2018–2022 | 577 | 16.4 | 168 | 4.8 | 0.29 | 0.30 | LB, FD | passive without confirmation |
| NC | 2018–2022 | 794 | 13.3 | 297 | 5.0 | 0.37 | 0.35 | LB, FD, TOP | active |
| KS | 2018–2022 | 273 | 16.3 | 110 | 6.3 | 0.39 | 0.55 | LB, FD | passive with confirmation |
| LA | 2018–2022 | 388 | 13.8 | 156 | 5.4 | 0.39 | 0.39 | LB, FD | mixed |
| NY | 2018–2022 | 1,418 | 13.3 | 555 | 5.2 | 0.39 | 0.40 | LB, FD | passive |
| VA | 2018–2022 | 522 | 10.8 | 205 | 4.2 | 0.39 | 0.34 | LB | passive without confirmation |
| AZ | 2018–2022 | 625 | 15.6 | 256 | 6.5 | 0.42 | 0.40 | LB, FD | mixed |
| OK | 2018–2022 | 316 | 13.0 | 132 | 5.4 | 0.42 | 0.39 | LB, FD, TOP | active |
| SC | 2018–2022 | 381 | 13.4 | 163 | 5.7 | 0.43 | 0.46 | LB, FD, TOP | active |
| MN | 2018–2022 | 512 | 16.4 | 235 | 7.2 | 0.44 | 0.45 | LB, FD | active |
| KY | 2018–2022 | 330 | 12.5 | 153 | 5.8 | 0.46 | 0.50 | LB, FD | passive with confirmation |
| NE | 2018–2022 | 233 | 18.9 | 110 | 8.9 | 0.47 |  | LB, FD | passive without confirmation |
| WA | 2018–2022 | 527 | 12.5 | 255 | 6.1 | 0.48 | 0.54 | LB | passive without confirmation |
| IL | 2018–2022 | 1,008 | 14.8 | 501 | 7.4 | 0.50 | 0.50 | LB, FD | passive with confirmation |
| OR | 2018–2022 | 321 | 16.0 | 166 | 8.1 | 0.51 | 0.52 | LB | passive without confirmation |
| MD | 2018–2022 | 294 | 8.5 | 155 | 4.5 | 0.53 | 0.57 | LB, FD, TOP | passive with confirmation |
| OH | 2018–2022 | 908 | 13.8 | 482 | 7.3 | 0.53 |  | LB, FD | mixed |
| IN | 2018–2022 | 538 | 13.7 | 298 | 7.4 | 0.54 | 0.52 | LB | passive with confirmation |
| CO | 2018–2022 | 425 | 13.6 | 254 | 8.1 | 0.60 | 0.46 | LB, FD | passive without confirmation |
| IA | 2018–2021 | 242 | 16.3 | 152 | 10.2 | 0.63 | 0.67 | LB, FD, TOP | active |
| NJ | 2018–2022 | 559 | 11.1 | 373 | 7.4 | 0.67 | 0.79 | LB, FD | passive with confirmation |
| UT | 2018–2022 | 429 | 18.5 | 338 | 14.6 | 0.79 | 0.76 | LB, FD, TOP | mixed |
| WI | 2018–2022 | 342 | 10.8 | 288 | 9.3 | 0.86 |  | LB, FD | passive without confirmation |

California's programme covers 10 counties, so its row compares rates for different areas. Every other row covers the whole state (surveillance live births within 5% of certificate births).

Across the 29 statewide programmes with a point count, certificates record 7,584 cases where the surveillance rates imply 19,838 for the same births: a pooled ratio of 0.38. The median state ratio is 0.43. The 2016–2020 release gives 0.38 and 0.40 for 26 programmes. Most states' ratios change little between the two releases, which share three delivery years. Kansas (0.55 to 0.39), New Jersey (0.79 to 0.67) and Colorado (0.46 to 0.60) change most. Colorado moved to passive surveillance in 2021.

Of the 29 statewide programmes, Arizona, Florida, Illinois, Massachusetts and Texas specify their outcomes in the 2026 submission. For the other 24, the grouping assumes the 2024 directory describes the reporting period. Arizona explicitly excludes terminations. Indiana records fetal losses in the mother's previous pregnancies, so its group for the current birth is live births only. Each pooled ratio divides the sum of certificate cases by the sum expected if each state's surveillance rate applied to its certificate births.

| Outcomes counted | Programmes | Median ratio | Pooled ratio |
| --- | ---: | ---: | ---: |
| Live births only | 5 | 0.48 | 0.35 |
| Live births and fetal deaths | 16 | 0.43 | 0.42 |
| Live births, fetal deaths and terminations | 8 | 0.42 | 0.33 |

Kansas's trisomy 21 comment says "no other pregnancy outcomes or unknowns were available in birth defects systems". This may mean Kansas counts live births only. If so, the three groups hold 6, 15 and 8 programmes, with median ratios of 0.44, 0.44 and 0.42 and pooled ratios of 0.35, 0.43 and 0.33.

Six programmes in the live births and fetal deaths group had earlier tables whose comments say live births only: Louisiana (every release from 2012 to 2022), Michigan (2016 and 2017), Minnesota (2012 and 2013), New Jersey (2012 to 2018), New York (2012) and Ohio (2014). If they still count live births only, the three groups hold 11, 10 and 8 programmes, with median ratios of 0.44, 0.44 and 0.42 and pooled ratios of 0.40, 0.42 and 0.33. The 2026 submissions say nothing either way for these six.

Florida counts live births only and has a ratio of 0.18. It holds 42% of the expected cases among the five live-births-only programmes, so it pulls that group's pooled ratio down to 0.35. Without Florida the group pools at 0.48. Florida's 2026 submission says that fewer birth certificates could be matched to hospital records over 2018–2022, which could lower the surveillance rate. A lower surveillance rate would raise Florida's ratio, so this does not explain why the ratio is low. Massachusetts also has a ratio of 0.18. It reports 34.3 cases per 10,000 live births and includes stillbirths and terminations. These data cannot separate the effects of pregnancy outcomes, case finding and certificate recording on the ratios.

Eight states have certificate counts suppressed in at least one year, so they get bounds rather than a ratio: Alaska 0.42–0.79, Arkansas 0.22–0.25, Delaware 0.24–0.64, Hawaii 0.03–0.27, Maine 0.09–0.80, Mississippi 0.04–0.14, Rhode Island 0.18–0.51 and Vermont 0.07–0.60. The Atlanta programme, Puerto Rico and the Department of Defense programme cannot be compared with WONDER.

Three cautions apply to these ratios:

- A certificate is completed around delivery. Programmes add diagnoses made later, up to an age limit, and some count probable cases.
- The 2026 comments flag case quality problems: Tennessee has incomplete diagnosis checks for 2021–2023, New York and (from 2021) Colorado use passive surveillance, and Hawaii's 2019 data had no clinical review.
- The ratio is not recording sensitivity, and it does not identify which births were missed.

## National estimates

These are pooled estimates from groups of programmes, not counts for the whole country.

| Deliveries | Source | Adjusted for race and ethnicity | Adjusted for maternal age | Crude |
| --- | --- | --- | --- | --- |
| 1999–2001 | Canfield et al. (2006), as listed by Mai et al. | 12.78 | 13.65 | |
| 2004–2006 | Parker et al. (2010), as listed by Mai et al. | 13.56 | 14.47 | |
| 2010–2014 | Mai et al. (2019) | 14.14 | 15.74 | 14.85 |
| 2016–2020 | Stallings et al. (2024) | 15.55 | 17.19 | 16.33 |
| 2018–2022 | CDC/NBDPN data brief (2026) | | | 16.1 (15.8–16.5) |

Values are per 10,000 live births. Canfield et al. and Parker et al. are paywalled, so their values come only from the later papers' tables. The 2016–2020 estimates are 15–30% above two surveillance anchors used elsewhere in this repository:

- 13.48 per 10,000 for the 2016–2020 window of the de Graaf workbook (see the [workbook note](20260803-degraaf-surveillance-workbook-extraction.md));
- 13.24 for 2018 in `us-births-surveillance-prevalence-1989-2024.csv` (see the [preparation guide](../docs/data-preparation.md)).

Mai et al. and Stallings et al. pool programmes with active case finding. Their counts include stillbirths and, for some programmes, terminations. The anchors were built for another purpose and may differ in pregnancy outcomes and programme mix. This comparison does not show which series is right.

## Sources not yet extracted

Earlier NBDPN reports are open through Internet Archive copies of nbdpn.org. A sub-agent inventory, kept outside the repository, found state tables for every report from 2000 to 2016 and a release for 2014–2018. Only the 1997 report has no open copy. The 2012–2016 reports and the 2022 release are now parsed, with their programme directories. The rest remain:

| Reports | Delivery years | Text layer | Effort |
| --- | --- | --- | --- |
| 2003–2004 | 1996–2000; 1997–2001 | Yes, without spaces | Needs word splitting |
| 2005–2011 | 1998–2002 to 2004–2008 | No (scanned) | Needs OCR |
| 2000–2002 | 1989–1999 | Mixed | Different strata; low value |

Windows overlap by four of five years from one report to the next, so counts must not be summed across reports. Programme periods differ within a report and must be read from each table heading.

State programme sources found but not parsed:

- **Annual series that could extend the comparison:** Hawaii 1986–2005 (PDF, all outcomes, total-births denominator); Missouri MOPHIMS query (single years 2001–2016, form submission); Illinois 2002–2018 trends (chart only); Puerto Rico surveillance reports (annual values as chart labels).
- **Pooled windows:** Tennessee, Vermont, Iowa, Alaska, California, Louisiana and Florida reports or query tools.
- **Blocked or interactive:** New Jersey SHAD, Utah IBIS, Oklahoma OK2SHARE, Minnesota, Kentucky, Massachusetts and Virginia dashboards.
- **Not independent of certificates:** Arizona and Oregon publish tables from birth certificates. They are not surveillance counts.

No public Down syndrome counts were found for several programmes, including Alabama, Connecticut, Idaho, Montana, Nevada, New Hampshire, Pennsylvania, Rhode Island, South Dakota, West Virginia and Wyoming.

## Limits

- The certificate comparison covers only 2016–2024, because state-level certificate counts of Down syndrome are public only for those years.
- A directory describes a programme at one time. A programme can change method within a pooled window or submit a narrower set of cases for a particular report.
- The comments printed with a programme's tables can contradict its directory entry in the same report. See [Pregnancy outcomes](#pregnancy-outcomes).
- The ratio of certificate to surveillance prevalence is not recording sensitivity. Programmes that count fetal deaths and terminations will show lower ratios for that reason alone.
- Surveillance counts are not verified counts of missed certificate diagnoses.
