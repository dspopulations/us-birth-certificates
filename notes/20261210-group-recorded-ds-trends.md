> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

# Recorded Down syndrome trends by maternal race and Hispanic origin, 2000–2025

Analysis dated 10 December 2026, covering births in 2000–2025.

## Summary

We asked what certificate data can say about trends in live birth prevalence of Down syndrome in each maternal group, if recording stays constant. "Constant recording" means that, within each group, certificates record the same share of live-born babies with Down syndrome in every year. That share is unknown. Under this assumption, a percentage change in recorded births per 10,000 equals the percentage change in live birth prevalence. The levels stay unknown.

- **2016–2025.** At the same maternal age, live birth prevalence fell 3.0% a year for non-Hispanic White (NHW) mothers, 1.9% for Hispanic (HIS) mothers and 3.6% for non-Hispanic Asian or Pacific Islander (AS/PI) mothers. For non-Hispanic Black (NHB) mothers it fell 1.5% a year, with an interval that just reaches zero. The smaller groups have intervals too wide to show a trend. Crude prevalence fell less, or rose for NHB mothers, because mothers became older.
- **2000–2013.** At the same maternal age, live birth prevalence was flat for NHW and HIS mothers and for all births together. NHB mothers are the exception, with a rise of 1.6% a year. Crude prevalence still rose in HIS and AS/PI mothers, mostly because mothers became older.
- **Group differences.** The five main groups have different trends in 2000–2013 (p = 0.020), mainly because of the NHB rise. Within 2004–2013 alone, the NHB rise is smaller, with an interval that includes zero, and the groups do not clearly differ (p = 0.31). In 2016–2025 the evidence for different trends is weak (p = 0.12).

With two more assumptions, the trend in recorded births relative to Morris expected births measures the trend in the share of affected pregnancies that end in a live birth. From 2016 to 2025 that share fell by about a quarter for NHW mothers, a third for AS/PI mothers and a sixth for NHB and HIS mothers.

The assumption of constant recording is not tested here. It is weakest in 2000–2013, when states changed certificates at different times.

## Question and assumption

The certificate records whether a baby has Down syndrome. Not every affected baby is recorded. For group $g$ in year $t$, write

$$
\text{recorded}_{gt} = r_{g} \times \text{live births with Down syndrome}_{gt}.
$$

Here $r_g$ is the share recorded. Constant recording means $r_g$ does not change with $t$. It may differ between groups. Then the ratio of recorded births in two years equals the ratio of live births with Down syndrome. The same holds for rates per 10,000 births and for rates within maternal age strata.

The assumption does not allow comparison of levels between groups. That would need $r_g$ to be the same in every group, or known.

## Data and methods

The data are all births occurring in the 50 states and DC in 2000–2025, including births to foreign residents. The denominator is births with a known Down syndrome status. "Recorded" means confirmed or pending on the revised certificate item, or yes on the 1989 item. The [national note](20261125-national-recorded-ds-trend.md#births-and-status) explains why one item can be compared across the certificate revision. The script checks this coding against the project's `down_ind` column in every record.

The groups match the 2000–2025 tables of births and Morris expected births prepared for Gert de Graaf on 10 December 2026: non-Hispanic White, Black, American Indian or Alaska Native (AI/AN) and Asian or Pacific Islander mothers, Hispanic mothers of any race, non-Hispanic mothers of more than one race, and mothers whose Hispanic origin is unknown. They come from the harmonised columns `mracehisp_c` and `mhisp_c`.

### Periods

We fitted trends in two periods:

- **2000–2013.** Race is single or bridged, so mothers of more than one race are counted in a single-race group. States moved to the revised certificate from 2003.
- **2016–2025.** Every state uses the revised certificate. Race uses single-race coding for every birth.

We left out 2014 and 2015. Race coding changed in 2014, and about 200,000 births in those two years came from states still on the older certificate. We also fitted 2004–2013, which leaves out the years on the 1989 item alone, and 2017–2025, which leaves out the high national rate of 2016.

### Measures

For each group and period we fitted four Poisson models, each with one log-linear year term:

| Measure | Counts | Exposure | Adjusts for maternal age? |
| --- | --- | --- | --- |
| Crude rate | Recorded births | Known-status births | No |
| Expected rate | Morris expected births | Known-status births | Describes ageing only |
| Age-adjusted rate | Recorded births | Known-status births, by age stratum | Yes, with one baseline per stratum |
| Recorded-to-expected ratio | Recorded births | Morris expected births | Yes, through the Morris curve |

The age strata are under 20, each age from 20 to 44, and 45 and over. Morris expected births apply the [Morris maternal-age curve](https://doi.org/10.1258/096914105775220679) to each birth, giving the expected number with Down syndrome if no affected pregnancy ended early. Intervals are pointwise 95% Wald intervals, widened by the Pearson dispersion where it exceeds one. "Change over the period" applies the fitted annual change across the whole period, for example nine years for 2016–2025.

To test whether the five main groups share one age-adjusted trend, we compared a model with one slope against a model with one slope per group. Both models give every group and age stratum its own baseline. The likelihood-ratio test has 4 degrees of freedom.

![Age-standardised recorded rates and recorded-to-expected ratios by group, 2000–2025](figures/20261210-group-recorded-ds-trends/group_recorded_trends.png)

Panel A standardises to the 2018 maternal age distribution of all births. Panel B divides recorded births by Morris expected births. AI/AN mothers have about 20 records a year, so their series is dotted. It has no value for 2010 or 2012, when their count is [joined to another group](../docs/data-preparation.md#small-counts-in-published-tables). The grey band marks 2014–2015.

## Results, 2016–2025

Each cell gives the annual change with its 95% interval.

| Group | Records | Crude rate | Age-adjusted rate | Recorded-to-expected ratio | Ratio change, 2016 to 2025 |
| --- | ---: | ---: | ---: | ---: | ---: |
| NHW | 10,283 | −1.6% (−2.4 to −0.7) | −3.0% (−3.7 to −2.3) | −3.5% (−4.3 to −2.7) | −27% (−33 to −22) |
| NHB | 2,207 | +1.4% (−0.1 to +2.9) | −1.5% (−3.0 to 0.0) | −2.1% (−3.5 to −0.6) | −17% (−27 to −6) |
| HIS | 5,547 | −1.1% (−2.0 to −0.1) | −1.9% (−2.8 to −0.9) | −2.0% (−3.0 to −1.1) | −17% (−24 to −9) |
| AS/PI | 727 | −1.8% (−4.3 to +0.6) | −3.6% (−6.1 to −1.1) | −4.4% (−6.8 to −2.0) | −33% (−47 to −16) |
| AI/AN | 199 | +0.8% (−4.2 to +6.1) | −0.9% (−5.6 to +4.0) | −1.7% (−6.4 to +3.3) | −14% (−45 to +35) |
| NH more than one race | 430 | −1.3% (−4.5 to +2.0) | −2.8% (−6.1 to +0.6) | −3.3% (−6.4 to −0.1) | −26% (−45 to −1) |
| Hispanic origin unknown | 213 | +0.1% (−4.4 to +4.9) | −1.2% (−5.7 to +3.5) | −1.4% (−5.9 to +3.3) | −12% (−42 to +34) |
| All | 19,606 | −1.0% (−1.4 to −0.5) | −2.5% (−2.9 to −2.0) | −2.9% (−3.4 to −2.4) | −23% (−26 to −20) |

The all-births results match the [national note](20261125-national-recorded-ds-trend.md#trends-within-periods). Its age-adjusted trend for 2016–2025 is also −2.5% a year from 19,606 records.

Crude and age-adjusted trends differ because mothers became older. Morris expected births per 10,000 rose 2.0% a year for NHW mothers, 1.0% for HIS mothers and 3.6% for NHB mothers. For NHB mothers, ageing alone would have raised the crude rate by 37% over the period. The crude rate rose 13%, so prevalence at a given age fell.

The five main groups do not clearly differ in their age-adjusted trends (likelihood ratio 7.2, p = 0.12). Every point estimate is below zero. Lack of evidence for a difference does not show that the trends are equal. The [race and ethnicity note](20261108-recorded-ds-age-dependent-trends.md) found a less negative trend for Black than White mothers in pending records for 2018–2025, but not in confirmed records. This note combines the two statuses.

Leaving out 2016 changes little for most groups. For NHB mothers the age-adjusted fall becomes −1.0% a year (−2.7 to +0.7), because 2016 was a high year for that group.

## Results, 2000–2013

| Group | Records | Crude rate | Age-adjusted rate | Recorded-to-expected ratio |
| --- | ---: | ---: | ---: | ---: |
| NHW | 17,291 | 0.0% (−0.4 to +0.4) | −0.1% (−0.5 to +0.3) | −0.1% (−0.5 to +0.2) |
| NHB | 2,465 | +2.3% (+1.3 to +3.4) | +1.6% (+0.6 to +2.6) | +1.4% (+0.4 to +2.4) |
| HIS | 5,942 | +1.6% (+0.9 to +2.2) | 0.0% (−0.7 to +0.6) | −0.3% (−0.9 to +0.4) |
| AS/PI | 1,071 | +2.5% (+1.0 to +4.1) | +1.2% (−0.3 to +2.8) | +0.7% (−0.8 to +2.2) |
| AI/AN | 250 | +1.3% (−1.8 to +4.5) | +0.9% (−2.2 to +4.1) | +0.9% (−2.2 to +4.1) |
| Hispanic origin unknown | 212 | −3.1% (−6.5 to +0.4) | −4.6% (−7.8 to −1.4) | −5.9% (−9.3 to −2.5) |
| All | 27,231 | +0.5% (+0.2 to +0.8) | 0.0% (−0.3 to +0.3) | −0.2% (−0.5 to +0.1) |

At a given maternal age, prevalence was flat for NHW and HIS mothers. The crude HIS rate rose 22% over the period because Hispanic mothers became older. Their Morris expected rate rose 1.9% a year.

NHB mothers are the exception. Their age-adjusted rate rose 1.6% a year, and the group trends differ (likelihood ratio 11.7, p = 0.020). Within 2004–2013 alone, the NHB rise is smaller, +1.0% a year (−0.6 to +2.6), and the group trends no longer clearly differ (p = 0.31). This suggests that part of the rise came before 2004.

In the Hispanic-origin-unknown group, the age-adjusted rate fell 4.6% a year. The group also shrank, from 47,945 births in 2000 to 27,625 in 2013, and its make-up may have changed with it. Its trend says little about any population.

## The 2014 break

The race coding change in 2014 moved mothers of more than one race out of the single-race groups. NHW, NHB and AI/AN lost births, with AI/AN losing about 15%. This is why trends are not fitted across 2014–2015.

AS/PI recorded births fell from 106 in 2013 to 72 in 2014. AS/PI births with a known status did not fall: 251,553 in 2013 and 255,006 in 2014. So the fall is not a shift of births between groups. The 2014 count is close to the 75 of 2010, so 2011–2013 may have been high years. Without a state identifier, we cannot tell whether the fall reflects reporting in particular states.

## Interpretation under constant recording

### Live birth prevalence

Under constant recording, the age-adjusted trends are trends in live birth prevalence at a given maternal age. The crude trends are trends in live birth prevalence per 10,000 births, which include the effect of mothers becoming older. Both are relative changes. They do not give the prevalence itself.

From 2016 to 2025, the two effects pulled in opposite directions. Ageing raised the expected rate in every group. Something lowered prevalence at each age by more than that in NHW, HIS and AS/PI mothers, so their crude prevalence fell. In NHB mothers, ageing was faster and the age-specific fall smaller, so crude prevalence rose.

### The live-born share of affected pregnancies

Call live births with Down syndrome divided by Morris expected births the live-born share. One minus this share is what the project calls prenatal reduction. The recorded-to-expected ratio equals $r_g$ times the live-born share. The ratio follows the live-born share only if two more assumptions hold:

- The Morris curve gives the right chance of a live birth with Down syndrome at each maternal age, in every year and group, if no pregnancies were ended.
- The curve already allows for miscarriage and stillbirth at the rates in its source data. Those rates must still apply.

Under these assumptions and constant recording, the live-born share fell over 2016–2025 by 27% (22% to 33%) for NHW mothers, 33% (16% to 47%) for AS/PI mothers, 17% (6% to 27%) for NHB mothers and 17% (9% to 24%) for HIS mothers. These are relative changes in the share that is born alive, not in reduction itself. As an illustration only, if 30% of affected NHW pregnancies had ended early in 2016, a 27% fall in the live-born share would mean about 49% in 2025. The data give no starting level. In 2000–2013 the live-born share was steady for NHW and HIS mothers.

### Levels between groups

The pooled 2016–2025 ratios range from 0.10 for AS/PI mothers to 0.43 for AI/AN mothers. Each mixes recording, prenatal reduction and any group difference in age-specific risk. They cannot rank groups by reduction unless recording is the same in every group. For example, the NHB ratio (0.20) is below the NHW ratio (0.25). That would mean more reduction among NHB mothers only if recording were equal. Group-specific recording would need outside evidence, such as linked surveillance data.

## Limits

The main limit is the assumption itself. Recording may have changed within groups:

- **Certificate transition.** In 2004–2015 states used two certificate items, and the [national note](20261125-national-recorded-ds-trend.md#the-certificate-transition) found recorded rates on the two items drifting apart. Each group lives in a different mix of states. A changing mix can shift a group's rate with no change in recording within any state. This affects 2000–2013 most, including the NHB rise.
- **Recent years.** Recording could change if practice changed in testing newborns or in completing the item. A fall in recording would look the same as a fall in prevalence.
- **Rising unknown status.** Births with unknown status nearly doubled from 2018 to 2025. The national sensitivity check found that this explains little of the national fall. We did not repeat it by group.

The data have no state identifier, so we cannot check whether a few states drive any group trend. Small groups, particularly AI/AN, have wide intervals. Lack of a clear trend in them does not show that prevalence was stable.

The models assume the same relative change at every age within a group. The [race and ethnicity note](20261108-recorded-ds-age-dependent-trends.md) found that recent trends differ by age, so these group trends are averages over ages. The intervals describe count variation given fixed births. They leave out diagnostic error, status changes after registration, state clustering and imputed maternal characteristics. They are pointwise, with no adjustment for the many comparisons. We chose the periods after seeing these and earlier results, so the analysis is exploratory.

## Reproduction and outputs

Run from the repository root:

```bash
uv run python scripts/analyse_group_recorded_ds_trends.py
```

The script, [analyse_group_recorded_ds_trends.py](../scripts/analyse_group_recorded_ds_trends.py), opens the database read-only and writes a new directory under `output/recorded_ds_group_trends/`. It checks its status classes against `down_ind` and the stored Morris chances against the formula. It reuses [recorded_trends.py](../src/dspopulations_us_birth_certificates/recorded_trends.py) for Fay–Feuer intervals. Its [tests](../tests/test_analyse_group_recorded_ds_trends.py) include a complete run from saved counts.

The analysis needs the database, because its counts by group and age are [too small to publish](../docs/data-preparation.md#small-counts-in-published-tables). Each run saves them in its `unpublished` folder. `--counts-csv` accepts that file, so a later run can skip the database.

On 23 December 2026 we removed those counts from the retained results. In a year when a group has fewer than 10 recorded births, `annual_by_group.csv` now joins it to the next smallest group. This affects 2010 and 2012. The trends and tests use the separate groups, and they did not change.

The [retained outputs](data/20261210-group-recorded-ds-trends/) are:

| File | Contents |
| --- | --- |
| `annual_by_group.csv` | Births, known-status births and recorded births, with crude, expected and age-standardised rates with 95% intervals, and recorded-to-expected ratios, by year and group |
| `period_trends.csv` | Trends for 2000–2013 and 2016–2025 by group and measure |
| `sensitivity_period_trends.csv` | The same for 2004–2013 and 2017–2025 |
| `group_difference_tests.csv` | Tests of one common trend across the five main groups |
| `manifest.json`, `query.sql` | Source and code hashes, definitions and the database query |
