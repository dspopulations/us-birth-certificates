> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.6).

# Yearly registry counts in Texas, New York and Michigan, adjusted for maternal age

Note dated 23 December 2026. It asks whether the yearly rate of Down syndrome found at each maternal age changed in three state registries. It follows from the [level note](20261222-live-birth-level.md), which needed a yearly check of its national estimate. No person has reviewed the results.

## Summary

- **Together, the three registries show a small fall at each age, or no change.** From 2015 to 2022 the rate at a given maternal age changed by −0.4% a year (95% interval −1.8% to +1.0%).
- **The answer depends on the years used.** 2015 was a low year in all three states. From 2010 to 2022 the fall was 0.9% a year (0.3% to 1.5%). From 2016 to 2022 it was 1.6% (0.1% to 3.0%). From 2015 to 2020 there was a rise of 1.0% a year, with a wide interval.
- **Age hid part of the change.** Without adjustment, the combined rate rose 1.2% a year from 2015 to 2022. Older mothers account for more than all of that rise.
- **The national range stands.** If every state had changed as these three did, live births over 2016–2024 would total about 45,500 (42,700 to 48,700). The level note's range is 43,600 to 45,400. The yearly series do not narrow it.
- **The cause is not settled.** A fall at each age can mean fewer affected births, or fewer cases found. Texas counts terminations too, so its rate is not a live-birth rate.

## Sources

| Source | What it gives |
| --- | --- |
| Registry tables for [Texas](https://www.dshs.texas.gov/sites/default/files/birthdefects/annualreport/1999-2023-tbdr-annual-report.pdf), [New York](https://health.data.ny.gov/d/mz8x-255x) and [Michigan](https://vitalstats.michigan.gov/OSR/BirthDefects/bdeftcausebrk.asp) | Cases by year, already in the [surveillance database](20261210-surveillance-database.md) |
| [New York births by mother's age](https://health.data.ny.gov/d/i7yg-w5rg) | Births by year and age, from 2008 |
| [Michigan births by mother's age](https://vitalstats.michigan.gov/OSR/natality/Tab4.3.asp) | Births by year and age |
| National Vital Statistics Reports, "Births: Final Data", one for each year | Birth rates by mother's age for every state |
| US Census Bureau state population files | Women by age, state and year |

CDC WONDER was not needed. Every source is published, and no request or agreement was required. The addresses and file hashes are in [`sources.json`](data/20261223-registry-age-adjustment/sources.json).

## Method

**Births by age in Texas.** No published Texas table was found that gives births by both year and age. The national reports give the birth rate at each age, and the Census gives the number of women. Multiplying them gives births. The script uses only the share of births at each age, and takes the total from the registry.

The same method was tried on New York and Michigan, where births by age are known. From 2010, the expected Down syndrome rate came within 0.6% of the true one in every year tested. New York's 2014 row could not be read from the report, so that year was not tested. Texas counts vary by about 4% a year from chance alone, so this error matters little.

**Expected cases.** For each state and year, the script multiplies births at each age by a fixed rate for that age. New York and Michigan use the [2013–2017 live-birth rates](data/20261222-live-birth-level/published_live_birth_rates_2013_2017.csv). Texas uses its own registry's rates for 1999–2023, which include terminations. Using one set of rates for all three moves the combined result by less than 0.1 percentage points a year.

**Yearly change.** The script divides cases by expected cases and fits a steady yearly change. Each state keeps its own level. Counts varied about twice as much as chance would give, so the intervals are wider to match.

**The main period.** It is 2015 to 2022, the years over which the national estimate lets rates change. It was fixed before the adjusted results were seen, but after the unadjusted ones. The other periods were chosen later.

## Results

Change a year, 2015 to 2022:

| States | Cases | Without adjustment | At fixed ages | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Texas | 4,490 | +0.9% | −0.6% | −2.8% to +1.7% |
| New York | 2,318 | +1.0% | −0.7% | −3.6% to +2.3% |
| Michigan | 1,155 | +2.3% | +0.7% | −4.1% to +5.8% |
| All three | 7,963 | +1.2% | −0.4% | −1.8% to +1.0% |
| Texas and New York | 6,808 | +1.0% | −0.6% | −2.1% to +0.9% |

Cases found as a share of cases expected, all three states:

| 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.02 | 0.98 | 1.01 | 0.95 | 0.95 | 0.86 | 0.96 | 0.95 | 0.97 | 0.92 | 0.95 | 0.91 | 0.86 |

The change over other periods, and the national total if every state followed it:

| Period, all three states | Change a year | 95% interval | Live births, 2016–2024 | 95% interval |
| --- | ---: | --- | ---: | --- |
| 2015–2022, main | −0.4% | −1.8% to +1.0% | 45,500 | 42,700 to 48,700 |
| 2010–2022 | −0.9% | −1.5% to −0.3% | 44,600 | 43,400 to 45,800 |
| 2016–2022 | −1.6% | −3.0% to −0.1% | 43,200 | 40,400 to 46,200 |
| 2015–2020 | +1.0% | −1.2% to +3.2% | 48,600 | 43,900 to 53,900 |

The script also tries every start year from 2010 to 2017 with every end year from 2019 to 2022. Of 32 combined results, 24 show a fall and 27 have an interval that includes no change. They run from −1.9% to +1.3% a year.

**Low years at both ends.** 2015 and 2022 are the two lowest years. A trend that starts at one and ends at the other looks flat. We do not know why 2015 was low. Diagnosis codes changed in October 2015, which could affect registries that rely on codes, but Texas reviews medical records and was low too.

**After 2022.** Only Texas has 2023. Its share of expected cases was 0.85 in 2022 and 0.95 in 2023, so the low 2022 figure did not continue there. From 2015 to 2023 the Texas rate at fixed ages changed by −0.4% a year (−2.1% to +1.3%).

## What this means for the national estimate

The level note compares each programme with itself between 2014–2018 and 2018–2022. It finds a fall of 1.9% to 5.4%, or about 0.5% to 1.4% a year. The interval from the yearly series covers both figures. It also covers no change.

Over the same two windows, the yearly series fell 1.8%: 1.5% in Texas and 4.7% in New York, with a rise of 2.0% in Michigan.

**This is not separate evidence.** Texas and New York are among the 29 programmes in that comparison. Without them, the other 27 show a fall of 6.8% (13.9% fewer to 0.3% more). For the programmes whose methods did not change, the fall without them is 2.4% (6.9% fewer to 3.8% more).

So the yearly check supports three statements:

1. Unadjusted registry rates that look flat are consistent with a slow fall at each age.
2. The national total stays near 5,000 live births a year.
3. Published yearly data cannot fix the path from one year to the next.

## A correction to the level note

Michigan's count for 2016–2020 in the national release was 1,016. Its own yearly table gives 762 for the same years. The release says that its Michigan data include possible and probable diagnoses, and that a change in reporting from 2018 may make them differ from earlier reports. The next release, for 2018–2022, gives 794.

The release was also higher than the yearly table for the other two windows: 784 against 646 for 2012–2016, and 794 against 727 for 2018–2022. So the extra diagnoses may not explain the whole gap.

This affects two secondary comparisons in the level note.

- **2016–2020 to 2018–2022.** The note overstated the fall. Without Michigan, it is 3.3% (0.7% to 6.4%) for all programmes and not 4.3%. Where outcomes and case finding did not change it is 3.2% (0.4% to 6.6%).
- **2012–2016 to 2016–2020.** The note understated the fall. Without Michigan, it is 3.7% for all programmes and not 2.0%. The interval runs from 7.5% fewer cases to 0.7% more.

The main comparison does not include Michigan, so the national range is unaffected.

## Limits

- Three states are not the country. They hold about 19% of US births.
- Michigan changed its reporting from 2018. Its counts rose from 2017, so its trend may reflect the registry and not births.
- New York and Texas can add cases to recent years later. That would make the recent rates too low here.
- Texas counts live births, stillbirths and terminations. A rise in terminations would lower live births but could leave its rate unchanged.
- The adjustment holds the rate fixed within each five-year age band. Births at 40 or over form one band in the Texas rates.
- Maternal age is the only factor adjusted. Changes in race, ethnicity or migration are not.
- The intervals cover variation in counts. They do not cover differences between these states and others, missed cases or wrong entries.

## Reproduction and outputs

```bash
uv run python scripts/adjust_registry_series_for_age.py
```

The script reads tracked aggregate files and writes a new run under `output/registry_age_adjustment/`. The retained tables are in [`data/20261223-registry-age-adjustment/`](data/20261223-registry-age-adjustment/):

- `registry_state_births.csv`, `birth_rates_by_age.csv`, `women_by_age.csv` and `texas_registry_rates_1999_2023.csv` hold the published inputs. `sources.json` lists where each came from.
- `derivation_check.csv` holds the test of the Texas method on New York and Michigan.
- `yearly_index.csv` holds cases, births and expected cases for each state and year.
- `trends.csv` and `period_sensitivity.csv` hold the yearly changes.
- `window_changes.csv` holds the change between the two windows of the programme comparison.
- `national_totals.csv` holds the national totals.
- `manifest.json` records the hash of each input, the script and each table.

The figures without Michigan, and without Texas and New York, come from rerunning the level script's comparison with those programmes left out. They are not in a saved table.
