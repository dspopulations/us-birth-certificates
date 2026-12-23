> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.6).

# National live births with Down syndrome from surveillance rates by maternal age

Note dated 22 December 2026. It asks what updated national estimates of live births with Down syndrome need, and how far published data can meet that need. It estimates the total from surveillance rates and births by maternal age, without the birth certificate models. No person has reviewed the results.

## Summary

- **Published data support an estimate of about 5,000 live births a year.** For 2016–2024 the total is about 43,600 to 45,400, depending on which programmes measure the change over time. DSP008 gives 44,300 and DSP010 45,300.
- **This counts cases as programmes report them.** Programmes miss some cases and wrongly include others. If both of Florida's measured errors applied everywhere, the total would be about 45,800 to 47,800. The evidence is thin and old, and the correction could go either way. See the [completeness note](20261222-surveillance-completeness.md).
- **The level agrees with the current anchor.** Published live-birth rates by maternal age for 2013–2017, applied to 2016–2020 births, give 13.44 per 10,000. The de Graaf anchor gives 13.48 for the same window.
- **Rates by age appear to have fallen.** Between 2014–2018 and 2018–2022, the same programmes found 1.9% to 5.4% fewer cases than their earlier rates by age imply. The lower figure comes from programmes whose methods did not change, and its interval includes no fall.
- **Older mothers offset most of the fall.** If rates by age had not changed, live births would have risen from 5,140 in 2016 to 5,340 in 2024. With the fall, they stay near 5,000.
- **Unpublished counts would help but are not required.** Live births by programme, year and maternal age would narrow the range and give a firmer yearly path.

## Sources

| Source | What it gives | Limits |
| --- | --- | --- |
| [Study of 25 US programmes, 2013–2017](https://doi.org/10.1002/bdr2.1854), Table 1 | 13,376 live births with Down syndrome in seven maternal age bands. The programmes cover 10.6 million live births, 52% of the US total. | Rates pool programmes with active and passive case finding. No split by programme and age. |
| National Birth Defects Prevention Network (NBDPN) 2026 release, mostly 2018–2022 | Cases under 35 and at 35 or over for 35 statewide programmes | Outcomes differ. 25 exclude terminations, but 18 of those count fetal deaths. |
| US births to residents, by year and single year of age | The births that the rates apply to | None that matter here |
| [Texas registry, 1999–2023](https://www.dshs.texas.gov/sites/default/files/birthdefects/annualreport/1999-2023-tbdr-6-percbypregoutcome.pdf), Table 6 | 12,702 of 13,443 cases (94.5%) were live births | One state |
| [Florida registry study, births in 2003–2006](https://doi.org/10.1177/003335491212700407) | Share of Down syndrome cases found, about 89% | Nine counties, one passive registry, 20 years old. The [completeness note](20261222-surveillance-completeness.md) sets it beside other studies. |

The two articles were found through PubMed. The study's rates were read from its [PubMed Central manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC7978493/) and are kept in [`published_live_birth_rates_2013_2017.csv`](data/20261222-live-birth-level/published_live_birth_rates_2013_2017.csv). They are not yet in the surveillance database.

## The level

The first method multiplies births in each age band by the 2013–2017 live-birth rate for that band. It assumes the rates stayed fixed.

| Window | Fixed rates, per 10,000 | DSP008 | DSP010 |
| --- | ---: | ---: | ---: |
| 2013–2017 | 12.85 | 13.00 | 12.98 |
| 2016–2020 | 13.44 | 13.45 | 13.60 |
| 2018–2022 | 13.88 | 13.29 | 13.62 |
| 2016–2024 | 13.87 | 13.20 | 13.51 |

The second method applies the 2018–2022 programme rates under and over 35 to 2016–2024 births:

| Programmes | Number | Pooled total | 95% interval | Random-effects total | 95% interval |
| --- | ---: | ---: | --- | ---: | --- |
| Exclude terminations | 25 | 46,600 | 43,000 to 51,000 | 48,300 | 44,500 to 52,400 |
| The same, without unconfirmed passive programmes | 17 | 46,800 | 42,900 to 51,900 | 48,000 | 44,000 to 52,200 |
| Live births only | 7 | 42,000 | 37,600 to 48,000 | 42,700 | 37,300 to 48,900 |
| Live births and fetal deaths | 18 | 48,300 | 43,800 to 53,600 | 50,600 | 46,000 to 55,700 |

The pooled total weights programmes by births. The random-effects total weights them more evenly and allows for real differences between them. The pooled intervals come from resampling programmes. Neither interval covers missed cases, wrong entries or later change in the rates.

The agreement between the methods, and with the anchor, is not independent support. The same programmes contribute to several of these sources. The notes on the anchor do not record which programmes feed it, so its overlap with the others is unknown.

The second method uses rates from 2018–2022, after most of the fall described [below](#change-within-the-same-programmes). It might be expected to give a lower total than the first. Fetal deaths in 18 programmes and a different mix of programmes push it up.

**Programmes differ a lot.** Among the 25 that exclude terminations, the middle half of age-standardised rates runs from 11.8 to 16.4 per 10,000. The choice of programmes therefore moves the total more than sampling error does.

### Why published national estimates are higher

The [published estimates](20261210-surveillance-database.md#national-estimates) for 2016–2020 are 15.55 per 10,000 after adjustment for race and ethnicity, and 17.19 after adjustment for maternal age. They lie 15% to 30% above the anchor. They count live births, stillbirths and terminations together, so they do not estimate live births.

Outcomes explain only part of the gap. With the Texas share of live births, the two estimates would fall to about 14.7 and 16.2. The rest probably reflects which programmes were included. The published estimates use 13 programmes with active or mixed case finding. They include Massachusetts, whose reported prevalence is far above that of other programmes.

So the gap is not evidence that the anchor is 15% to 30% too low for live births. It also does not show that the anchor is right.

### Missed cases

No method here corrects for missed cases or wrong entries. The [completeness note](20261222-surveillance-completeness.md) reviews the evidence. Florida's registry found about 89% of cases, and 93.3% of its entries were correct. If both figures applied everywhere, the range of 43,600 to 45,400 would become about 45,800 to 47,800. Missed cases alone would give 49,200 to 51,300, but that assumes no wrong entries. In an old Colorado study the count was too high. Programmes that confirm cases and programmes that do not give similar totals.

## The path from 2016 to 2024

Three readings use the same births by age:

- **Fixed rates by age.** Prenatal reduction at each age did not change after 2013–2017. The fall in recorded entries is then all a fall in recording.
- **Constant certificate ratio.** Certificates recorded the same share of expected births as in 2016–2020. The fall is then all a fall in affected live births. DSP008 comes close to this simple calculation.
- **Surveillance path.** Rates by age changed as they did within the same programmes. This reading does not use certificate counts.

### Change within the same programmes

Eleven NBDPN releases give cases and births under and over 35, for windows from 2005–2009 to 2018–2022. Comparing a programme with itself removes lasting differences between programmes. For each pair of windows, the script applies a programme's earlier rates to its later births, then compares the cases found with the cases implied. National births by age adjust for ageing inside each of the two bands.

| Windows | Programmes | Number | Change | 95% interval | Median programme |
| --- | --- | ---: | ---: | --- | ---: |
| 2014–2018 to 2018–2022 | All | 29 | −5.4% | −11.6% to −0.0% | −4.2% |
| | Outcomes and case finding unchanged | 22 | −1.9% | −5.6% to +2.3% | −3.3% |
| | Exclude terminations in both | 16 | −8.2% | −16.7% to +0.9% | −4.9% |
| | Without five unusual states | 24 | −3.5% | −6.1% to −1.2% | −4.2% |
| 2016–2020 to 2018–2022 | All, before Michigan's correction | 30 | −4.3% | −7.9% to −1.2% | −3.2% |
| | Outcomes and case finding unchanged, before Michigan's correction | 28 | −4.3% | −8.1% to −1.0% | −2.9% |
| 2012–2016 to 2018–2022 | All | 34 | −6.2% | −11.5% to −1.5% | −6.2% |
| | Outcomes and case finding unchanged | 25 | −4.9% | −8.6% to −0.8% | −5.9% |

Correction, 23 December 2026: Michigan's count for 2016–2020 also held possible and probable diagnoses. This affects both pairs that use that window. For 2016–2020 to 2018–2022, the two falls without Michigan are 3.3% and 3.2%. The pair from 2012–2016 to 2016–2020 is covered below. The other pairs shown are unchanged, or fall slightly more. See the [registry note](20261223-registry-age-adjustment.md#a-correction-to-the-level-note).

Fixed rates by age imply no change. A constant certificate ratio implies −5.5%, −5.0% and −4.7% for the three pairs. Most results lie between these two readings, and some go past the second.

- **The direction is consistent.** Every group in every pair shows a fall, and so does the median programme. The two earlier pairs in the saved table also show falls, of about 2% to 5%, but their intervals include no change.
- **Michigan's high count hides part of an earlier fall.** Without Michigan, the fall from 2012–2016 to 2016–2020 is 3.7% for all programmes, and its interval includes no change. It is 8.2% (4.8% to 12.5%) where both windows exclude terminations, and 4.3% (1.0% to 7.3%) without the five unusual states. It stays at 2.2% where methods did not change, because that group does not include Michigan.
- **Atlanta is left out of one pair.** Its programme went from five counties to three in 2012. The saved comparison of 2010–2014 with 2014–2018 no longer includes it. This correction was made on 23 December 2026. The falls in that pair are now 1.9% to 3.8%, where they were 2.4% to 4.5%.
- **The size is uncertain.** It depends on the programmes chosen. Colorado, Maine, Ohio and Mississippi show very large changes. They were set aside, with Massachusetts, after seeing the results.
- **The cause is not settled.** Programmes may have found fewer of the cases that occurred. Florida reports that fewer certificates could be matched to hospital records over 2018–2022. A fall in case finding would look the same as a fall in rates.
- **The pairs are not separate tests.** They share programmes, and 2016–2020 and 2018–2022 share three years.

### Three paths

The surveillance path starts from the 2013–2017 rates. It changes them steadily from 2015 to 2022, at the yearly rate between 2014–2018 and 2018–2022, and then holds them.

| Reading | 2016 | 2020 | 2024 | 2016–2024 | 95% interval for the total |
| --- | ---: | ---: | ---: | ---: | --- |
| Fixed rates by age | 5,138 | 5,004 | 5,338 | 46,500 | |
| Surveillance path, outcomes and case finding unchanged | 5,114 | 4,884 | 5,161 | 45,400 | 43,400 to 47,700 |
| Surveillance path, without five unusual states | 5,093 | 4,789 | 5,020 | 44,600 | 43,200 to 45,800 |
| Surveillance path, all programmes | 5,067 | 4,667 | 4,843 | 43,600 | 40,300 to 46,500 |
| Constant certificate ratio | 5,358 | 4,838 | 4,663 | 44,000 | |
| DSP008 | 5,268 | 4,826 | 4,627 | 44,300 | |
| DSP010 | 5,260 | 4,953 | 4,835 | 45,300 | |

These intervals cover only the change within programmes. They leave out doubt about the starting level, missed cases and wrong entries. Programmes that exclude terminations in both windows give a lower total, 42,100, with an interval of 37,700 to 46,900.

**Certificates over the same years.** Recorded entries fell from 0.42 of the births expected at fixed rates in 2016 to 0.35 in 2022, and stayed there to 2024. That restates the age-adjusted fall in recorded entries. Between 2014–2018 and 2018–2022 the ratio fell 5.5%. If rates by age fell 1.9% to 5.4%, recording would explain between none of that and about 3.6%. The intervals allow more. The national certificates and the programmes cover different areas, so this split is rough.

**What the registries show.** Surveillance prevalence, without adjustment for age, changed by +0.3% a year in Texas (2016–2023), +0.3% in New York and −0.2% in Michigan ([recording evidence note](20261211-surveillance-recording-evidence.md)). Fixed rates by age imply a rise of 1.6% a year nationally over 2016–2022. Flat registry rates while mothers grew older would fit falling rates by age. A [later note](20261223-registry-age-adjustment.md) adjusts the three series for maternal age. From 2015 to 2022 the rate at a given age changed by −0.4% a year (−1.8% to +1.0%). That interval covers no change, and also the fall of about 1.4% a year found across all programmes. Applied to the country, it gives 45,500 (42,700 to 48,700).

## What published data can support

1. **A national estimate.** Use the 2013–2017 live-birth rates for the level and the change within programmes for the path. Report every programme group, because the choice was made after seeing the results.
2. **A yearly check.** Texas, New York and Michigan publish yearly counts. The [registry note](20261223-registry-age-adjustment.md) adjusts them for age. They fit a slow fall at each age, or none, and do not narrow the range.
3. **A live-birth share.** Texas publishes one. Successive editions of its table may show the share for recent years. Only the 1999–2023 edition was read here.
4. **A range for missed and wrong cases.** The [completeness note](20261222-surveillance-completeness.md) supports a scenario of about 5% more cases, with no change and 13% on either side. It does not support a correction to the main estimate.

What published data cannot give:

- a firm figure for each year;
- live births only, for each programme;
- the share of cases that programmes miss now;
- a separation of falling rates from falling case finding.

Live births with Down syndrome by programme, year and maternal age band would help with the first two. The programmes hold them, and a request could be made later.

**What is not needed for a national total of live births:**

- Refits of the anchored models with the anchor raised 15% to 30%.
- Stages 2 and 3 of the [state model](20261217-state-surveillance-model-design.md).
- The source of the reduction-rate file, or a model of the age pattern. Both matter only for estimates of prenatal reduction.
- The classifiers, the race and payment analyses, and the restricted files.
- The small counts that CDC WONDER hides.

Any paper must declare that an author of this study co-wrote the de Graaf estimates.

## Limits

- These comparisons were chosen after seeing the data. They are exploratory.
- The 2013–2017 rates are pooled across programmes, so this note cannot give them an interval for differences between programmes.
- The 2018–2022 tables give two age bands. Births at 40 or over are a growing share of births at 35 or over, and two bands miss that.
- New York's and Virginia's printed births by age do not match their rates. Births come from cases divided by the printed rate and are scaled to each programme's total. Cases with unknown maternal age are shared in proportion to the known cases.
- The change within programmes leaves out a programme if more than a third of its cases have no maternal age, if a window has fewer than four delivery years, or if its births changed by more than about a quarter. Maryland and Wisconsin drop out of some pairs by the first rule. The direction does not depend on it.
- For most programmes, the outcomes counted come from a directory entry and not from the programme's own account.
- The search for newer US estimates was short.

## Reproduction and outputs

```bash
uv run python scripts/analyse_live_birth_level.py
```

The script reads tracked aggregate files and writes a new run under `output/live_birth_level/`. The retained tables are in [`data/20261222-live-birth-level/`](data/20261222-live-birth-level/):

- `window_levels.csv` and `yearly_paths.csv` hold the national levels and yearly paths.
- `programme_level.csv` holds the totals from each group of programmes.
- `prevalence_changes.csv` holds the yearly change under each reading.
- `within_programme_changes.csv` holds the change within programmes for five pairs of windows and four groups.
- `surveillance_path_totals.csv` holds the totals and selected years for the surveillance path.
- `case_finding_scenarios.csv` holds the totals if every programme made the errors that one study measured.
- `manifest.json` records the hash of each input, the script and each table.

Births by year and single year of age come from the paper 1 table `resident_births_by_age.csv`. Recorded entries by year come from its table `historical_rates.csv`. The script stops if the two give different births.
