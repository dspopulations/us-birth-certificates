> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

# What published surveillance counts show about Down syndrome recording on birth certificates

Analysis dated 11 December 2026, covering births in 2016–2024. Updated on 12 December 2026 with a trend pooled across registries, a check on births moving between states and a section on the Bayesian models.

## Summary

We compared published surveillance counts of Down syndrome with the confirmed or pending checkbox on US birth certificates. The [surveillance database note](20261210-surveillance-database.md) built the comparison. This note asks what it shows about under-recording.

- **Certificates record about a third to a half of the cases that surveillance programmes find.** Across 29 statewide programmes in 2018–2022, certificates hold 0.38 of the cases that the surveillance rates imply. Against the CDC/NBDPN national estimate, the figure is 0.33.
- **Stillbirths and terminations do not explain most of the gap.** Registries that count live births only give 0.39 (New York) and 0.29 (Michigan).
- **States differ more in recording than in prevalence.** The ratio runs from 0.18 (Florida, Massachusetts) to 0.86 (Wisconsin). Leaving out Massachusetts, certificate prevalence varies about twice as much across states as surveillance prevalence, and the two are only weakly related.
- **Within states, births to non-Hispanic Black mothers have a lower ratio.** It is 0.81 times the non-Hispanic White ratio in the same state (95% interval 0.72 to 0.91). For Hispanic mothers there is no clear difference within states. Their lower national ratio may reflect where they live.
- **In Texas, recording probably fell from 2016 to 2023.** Registry prevalence was flat while certificate prevalence fell 4.8% a year. New York and Michigan show no clear trend. Pooled across the three registries, the ratio fell 3.4% a year, mostly because of Texas. Births moving between states change the pooled statewide ratio by less than 1% over 2016–2024.
- **The Bayesian models need a scenario in which recording falls after 2020.** Models that hold recording constant read any fall in recording as fewer live births. The default drift prior in DSP009 makes a fall of the registry size unlikely.

The ratio is not recording sensitivity, the share of affected live births that certificates record. It also reflects which pregnancy outcomes a programme counts, how it finds cases, diagnoses made after birth and wrong entries on either side. Without linked records, these data cannot show which births were missed.

## The ratio

For each state and period, the ratio is certificate prevalence divided by surveillance prevalence among the same live births:

$$
\text{ratio} = \frac{\text{certificate cases} / \text{certificate live births}}{\text{surveillance cases} / \text{surveillance live births}}.
$$

Certificate cases are live births with Down syndrome marked confirmed or pending, by state of residence, from CDC WONDER. Surveillance prevalence is cases divided by live births when the source prints both, otherwise the printed rate. A pooled ratio divides the sum of certificate cases by the sum expected if each state's surveillance rate applied to its certificate births.

If a programme counted only live births, found every case and had no false entries, and certificates had no false entries either, the ratio would equal recording sensitivity. None of these holds exactly:

- Many programmes also count stillbirths and terminations. These lower the ratio.
- Passive programmes rely on reports and can miss cases, which raises the ratio. Some add unconfirmed cases, which lowers it.
- Programmes add diagnoses made after birth, up to an age limit. The certificate is completed around delivery.
- In two linked studies, 87% (Florida) and 97% (metropolitan Atlanta) of certificate entries were confirmed cases ([study-area note](20260804-salemi-boulet-study-area-transport.md)). False entries raise the ratio above sensitivity.

## How big the gap is

| Comparison | Outcomes counted | Years | Ratio |
| --- | --- | --- | ---: |
| CDC/NBDPN data brief, national | All outcomes the pooled programmes count | 2018–2022 | 0.33 |
| Stallings et al. (2024), national | As above | 2016–2020 | 0.33 |
| 29 statewide NBDPN programmes | Mixed | Mostly 2018–2022 | 0.38 (median 0.43) |
| 26 statewide NBDPN programmes | Mixed | Mostly 2016–2020 | 0.38 (median 0.40) |
| 5 NBDPN programmes counting live births only | Live births | Mostly 2018–2022 | 0.35 (median 0.48) |
| New York registry | Live births to residents, matched with a birth certificate | 2016–2022 | 0.39 |
| Michigan registry | Live births diagnosed within one year | 2016–2022 | 0.29 |
| Texas registry | Live births, stillbirths and terminations | 2016–2023 | 0.24 |

The national certificate rate is 5.3 per 10,000 live births in 2018–2022. The data brief estimates 16.1. Stallings et al. print 16.33 for 2016–2020, although their count and live births do not give that rate (see the [database note](20261210-surveillance-database.md#errors-and-inconsistencies-in-the-sources)). Both estimates pool a subset of programmes, so they are not national counts.

If certificates recorded every affected live birth and both sources were otherwise accurate, the pooled ratio of 0.38 would need 62% of surveillance cases to be stillbirths or terminations. The live-births-only comparisons give ratios of 0.29 to 0.48, so pregnancy outcomes cannot explain most of the gap. Florida, at 0.18, pulls the live-births-only group's pooled ratio down; without Florida it is 0.48 ([database note](20261210-surveillance-database.md#comparison-with-birth-certificates)).

New York's registry is the closest of these to a validation study. It counts live births to residents that were matched with a birth certificate, and certificates tick the box for 39% of them. The registry is passive, so it may miss cases, and some certificate entries may be wrong. Both would put sensitivity below 0.39. If the registry includes unconfirmed cases, sensitivity could be higher.

These figures agree with other evidence in the repository:

- The linked studies found 18% in metropolitan Atlanta (1995–2005) and 25% in Florida (2007–2011). Both are in areas with low certificate rates.
- The selection model's adjusted recorded share is 0.40 to 0.43 across its stress tests ([model review](20261108-model-review-evidence.md)). That is at the upper end of the live-births-only comparisons. These data cannot show whether it is too high, because the national estimate includes stillbirths and terminations and the annual series come from three registries.

## States differ more in recording than in prevalence

![Certificate against surveillance prevalence by state, 2018–2022, and annual ratios in Texas, New York and Michigan](figures/20261211-surveillance-recording-evidence/surveillance_recording.png)

| Release | States | Ratio range | SD of log certificate prevalence | SD of log surveillance prevalence | Correlation |
| --- | ---: | --- | ---: | ---: | ---: |
| 2018–2022 | 29 | 0.18–0.86 | 0.38 | 0.24 | 0.23 |
| 2018–2022, without Massachusetts | 28 | 0.18–0.86 | 0.38 | 0.17 | 0.29 |
| 2016–2020 | 26 | 0.17–0.79 | 0.38 | 0.24 | 0.21 |
| 2016–2020, without Massachusetts | 25 | 0.17–0.79 | 0.39 | 0.17 | 0.24 |

SD is the standard deviation across states. Correlation is between the two log prevalences. Massachusetts reports 34.3 cases per 10,000 live births, 1.8 times any other statewide programme, so the table also leaves it out.

Certificate prevalence runs from 2.3 to 14.6 per 10,000 live births. Surveillance prevalence, without Massachusetts, runs from 8.5 to 18.9. On the log scale and without Massachusetts, certificate prevalence varies about twice as much. The two are weakly correlated, so a state with high surveillance prevalence does not tend to have high certificate prevalence. Most of the difference between states in recorded rates therefore comes from recording, or from differences between programmes, not from how many babies have Down syndrome.

Programmes differ, but their differences do not explain the spread:

| Case finding, 2018–2022 | States | Counting terminations | Pooled ratio | Median ratio | Median surveillance prevalence | Median certificate prevalence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Active | 7 | 6 | 0.30 | 0.42 | 15.0 | 5.7 |
| Mixed | 7 | 1 | 0.41 | 0.39 | 15.0 | 5.4 |
| Passive with confirmation | 8 | 1 | 0.39 | 0.48 | 13.3 | 6.0 |
| Passive without confirmation | 7 | 0 | 0.49 | 0.48 | 13.6 | 8.1 |

Case finding and outcome definitions come from the programme profiles. The [database note](20261210-surveillance-database.md#comparison-with-birth-certificates) explains when these rest on the programme's directory entry. Active programmes should find the most cases, and six of the seven count terminations, so their pooled ratio is lowest. Their median surveillance prevalence is only 10% above that of passive programmes without confirmation, but their median certificate prevalence is 30% lower (5.7 against 8.1). In the 2016–2020 release, active programmes also have the lowest pooled ratio. With seven or eight states in each group, these differences are descriptive.

Wisconsin has the highest ratio. Its own tracking data draw on vital records, so they are not independent of certificates, and they give a lower ratio, about 0.64 for the five-year windows from 2016–2020 to 2018–2022. Later windows have a known denominator error. These sources do not say whether its NBDPN registry counts also use certificates.

## Recording by maternal race and Hispanic origin within states

The NBDPN 2018–2022 tables give counts by maternal race and Hispanic origin. CDC WONDER gives certificate counts by state, race and Hispanic origin pooled over 2016–2024. We matched them for statewide programmes:

- The comparison starts from 36 statewide programmes, seven more than the state totals use. Alaska, Arkansas, Delaware, Maine, Mississippi, Rhode Island and Vermont have certificate counts hidden in some single years, so they have no total ratio. Their counts pooled over 2016–2024 are hidden less often, and all but Vermont have usable groups.
- Hispanic mothers of any race form one group. Non-Hispanic mothers are grouped by single race, with Asian and Pacific Islander combined. Mothers of more than one race and those with unknown Hispanic origin are left out.
- WONDER hides counts from 1 to 9. A state and group is used only if its hidden cells could change the certificate count by at most 20%. Every result is computed twice, with each hidden cell set to 1 and to 9.
- A Poisson model of certificate counts has a term for each state and each group, with the surveillance-expected count as the offset. The group terms compare groups within the same state. Intervals are widened for overdispersion, which is large (Pearson dispersion about 5).

| Group | States | Pooled ratio | Within-state rate ratio against NHW (95% interval) |
| --- | ---: | ---: | --- |
| Non-Hispanic White (NHW) | 35 | 0.44 | Reference |
| Non-Hispanic Black | 32 | 0.31 | 0.81 (0.72–0.91) to 0.81 (0.71–0.92) |
| Hispanic | 11 | 0.34–0.37 | 0.94 (0.83–1.06) to 1.04 (0.92–1.17) |
| Non-Hispanic Asian or Pacific Islander | 10 | 0.38–0.40 | 0.95 (0.72–1.25) to 1.01 (0.77–1.34) |
| Non-Hispanic American Indian or Alaska Native | 4 | 0.58 | 1.30 (0.74–2.28) to 1.30 (0.73–2.33) |

Where two values are given, the first sets hidden cells to 1 and the second to 9.

**Non-Hispanic Black mothers.** Their ratio is about a fifth lower than for White mothers in the same state. Of the 23 states with at least 20 recorded births to Black mothers, the Black ratio is lower in 17, with a median of 0.84 times the White ratio. Nationally, certificate rates for 2016–2024 against the data brief's 2018–2022 group rates give ratios of 0.32 to 0.33 for Black and 0.44 for White births, a relative ratio of 0.71 to 0.74. So part of the national gap reflects where Black mothers live, and part is a difference within states. The direction matches the original [de Graaf recording anchor](20260623-degraaf-recording-anchor.md), 0.33 against 0.46.

**Hispanic mothers.** Within states, their ratio is close to the White ratio. Their pooled ratio is lower because the 11 usable states include Texas and Florida, where ratios are low for every group. Only 11 states could be used, because WONDER hides many small Hispanic cells.

Three things limit this comparison:

- The certificate years (2016–2024) and surveillance years (mostly 2018–2022) differ. A group whose recording changed over 2016–2024 would be affected.
- Termination can differ by group. A programme that counts terminations will show a lower ratio for groups with more terminations. If terminations are more common among White mothers, the White ratio is pushed down more, and the within-state Black gap is understated. Stillbirths are generally more common among Black mothers, which works the other way. We have not checked either.
- NBDPN and WONDER may classify race differently. WONDER uses the mother's single race; NBDPN programmes code race and ethnicity in their own ways.

## Trends in three registries

Texas, New York and Michigan publish annual registry counts. Each trend below is a log-linear Poisson model in year. The intervals are widened by the Pearson dispersion when it is above one. They use a normal quantile. With a t quantile, two intervals would just include no change: Texas certificate prevalence (−9.4 to +0.1) and the three registries to 2022 (−5.6 to +0.1).

| State | Years | Surveillance prevalence, % a year | Certificate prevalence, % a year | Ratio, % a year | Ratio, first and last year |
| --- | --- | --- | --- | --- | --- |
| Texas | 2016–2023 | +0.3 (−1.1 to +1.8) | −4.8 (−8.5 to −0.9) | −5.1 (−8.5 to −1.6) | 0.27, 0.19 |
| New York | 2016–2022 | +0.3 (−2.6 to +3.3) | −0.4 (−4.1 to +3.3) | −0.7 (−4.6 to +3.3) | 0.41, 0.34 |
| Michigan | 2016–2022 | −0.2 (−3.6 to +3.3) | −2.3 (−8.3 to +4.1) | −2.2 (−8.6 to +4.5) | 0.36, 0.32 |

Texas certificates recorded 3.9 cases per 10,000 live births in 2016 and 3.0 in 2023. The registry found between 13.7 and 15.6 per 10,000 in every year. Two things would push the other way:

- Each Texas registry edition adds cases to earlier years. Recent years are therefore the least complete, which would make the ratio rise, not fall.
- Texas restricted abortion from September 2021. If that changed anything, it would add live births with Down syndrome, which would raise certificate counts.

The registry table gives totals only, so it cannot show whether the live-birth share of registry cases changed. More terminations or stillbirths before September 2021 would lower certificate counts with no change in recording. We have no evidence of such a rise, so the fall most likely reflects recording rather than fewer affected births. The [national trend note](20261125-national-recorded-ds-trend.md) found that the age-adjusted national recorded rate fell 2.5% a year from 2016 to 2025, and could not say why. Texas may be part of the answer. These three states hold about a fifth of US births, so they cannot settle the national question.

New York and Michigan show no clear trend in either rate. Their intervals cannot rule out falls in recording of a few per cent a year.

### Pooled across registries

A second model gives each registry its own level and one shared annual change in the ratio:

| Registries | Years | State-years | Ratio, % a year (95% interval) | Pearson dispersion |
| --- | --- | ---: | --- | ---: |
| Texas, New York and Michigan | 2016–2023 | 22 | −3.4 (−5.8 to −1.0) | 1.68 |
| Texas, New York and Michigan | 2016–2022 | 21 | −2.8 (−5.4 to −0.1) | 1.66 |
| New York and Michigan | 2016–2022 | 14 | −1.1 (−4.3 to +2.2) | 1.25 |

Texas has the most cases, so it carries most of the weight. Without it, the interval includes no change. The pooled fall is about as fast as the 2.5% a year fall in the national recorded rate. If the national fall in recording matched the pooled registries, recording could account for all of the fall in recorded births. If it matched New York and Michigan, most of the fall would be in live births. These data cannot say which is closer.

### Births moving between states

States differ in recording, so the national ratio could change if births moved towards low-recording states, even with no change within any state. To check this, we held each statewide programme's 2018–2022 ratio and surveillance prevalence fixed and weighted them by each year's certificate births. The 29 states hold 74% of US births in 2016 and 75% in 2024. Their pooled ratio moves from 0.385 to 0.381, a fall of 0.9% over eight years. So a national fall in recording would have to come from changes within states.

## What this means for the study

- **Recording.** The surveillance data support a broad external range for the share of affected live births that certificates record, roughly 0.3 to 0.45 nationally. They do not support a narrow anchor.
- **States.** Recording varies about fivefold between states. The microdata have no state identifier, so any association between recorded status and a maternal characteristic can carry state differences. The Hispanic result shows how large this can be: a national difference in recording that disappears within states.
- **Race-specific recording.** A lower ratio for Black mothers holds within states, as the recording anchor assumes. A lower ratio for Hispanic mothers may be geographic.
- **Constant recording.** The [group trends note](20261210-group-recorded-ds-trends.md) reads recorded trends as prevalence trends if recording is constant within each group. It probably does not hold in Texas from 2016 to 2023. If Texas is typical, part of each group's recent fall would be a fall in recording.
- **Missed births.** None of this validates the `ds_pred_missing*` flags. The data cannot identify which births were missed.

## What this means for the Bayesian models

Certificate counts alone cannot separate a fall in live births from a fall in recording. Each model makes that split through its structure and priors. The [model inventory](../docs/models/README.md) and the [selection model guide](../src/dspopulations_us_birth_certificates/selection/README.md) describe them. The registry trends give direct evidence on recording over time that reaches past 2020, where the de Graaf surveillance windows end. They affect the models in different ways.

- **Constant recording.** DSP001, DSP003, DSP004 and DSP007 hold recording constant. DSP006 and DSP008 hold it constant within each certificate revision, so it is constant from 2016, when every state used the revised certificate. DSP002 and DSP005 let recording vary by year around a central level. The constant-recording models read any fall in recording as fewer live births or more prenatal reduction. If national recording fell as it did in Texas, they overstate the recent fall in live births.
- **DSP009 drift.** Recording drifts after 2020 as a random walk on the logit scale. Each year's step has a standard deviation of 0.06 by default, so by 2024 the drift has a prior standard deviation of 0.12. At a recording level of 0.35, the pooled registry trend would move recording by about −0.21 on the logit scale over 2021–2024, or 1.7 prior standard deviations. The Texas trend would move it by about −0.31, or 2.6. A random walk also has no lasting direction. So the default makes a steady fall of this size unlikely, and gives most of a post-2020 decline to prevalence.
- **DSP010 anomaly panel.** It infers recording change from other conditions and uses Texas surveillance trends for three of them. The Texas Down syndrome series offers a direct check on its implied recording trend, for one state.
- **Selection model.** Its recording prior, in `selection/recording_anchor.py`, already falls over time. From 2016 to 2024 it moves from 0.46 to 0.38 for non-Hispanic White mothers (−2.3% a year), from 0.35 to 0.27 for non-Hispanic Black mothers (−3.3% a year) and from 0.37 to 0.33 for Hispanic mothers (−1.6% a year). Its logit standard deviation widens from about 0.14 in 2016 to between 0.44 and 0.51 in 2024. The fall comes from how the surface is built. It holds each group's survival ratio flat after 2018, so falling recorded counts appear as falling recording. The registry trends support that direction and are of similar size, but the prior still reuses the recorded counts it is later fitted to. The `--degraaf-tail` option instead targets the de Graaf workbook's 2020–2024 prevalence, which falls with recorded counts. The registries lean towards the default but cannot rule this option out.
- **Recording level and race.** These apply to every year rather than the trend. The selection model's adjusted recorded share of 0.40 to 0.43 sits at the upper end of the surveillance range. The prior's 2016 ratio of Black to White recording is 0.76, close to the within-state 0.81 and the national 0.71 to 0.74. Its Hispanic to White ratio is 0.81, while within states the two are about equal. For national counts the lower value is still right, because the microdata pool states. It describes where Hispanic births are, not how certificates treat Hispanic mothers.

These findings suggest three changes:

1. Make recording drift after 2020 a main scenario. Fit DSP009 with no drift, with the default 0.06 and with a wider scale, such as 0.15. [`run_dsp009_drift_scenarios.py`](../scripts/run_dsp009_drift_scenarios.py) runs these and the flat-prevalence check. Fit the selection model with and without `--degraaf-tail`. Report the scenarios side by side and do not pool their draws. The existing DSP fits predate the [September fixes](20260905-dsp-code-review-fixes.md), so these scenarios can go into the planned refits.
2. Compare each fit's implied recording trend with the pooled registry trend, and DSP010's with Texas, as a posterior check.
3. Keep the recording level and race priors. The new data support their direction but are too broad to narrow them.

## Limits

- State-level certificate counts are public only for 2016–2024. Public microdata have no state identifier from 2005.
- The ratio mixes recording with pregnancy outcomes, case finding, timing, residence rules and false entries on both sides. The outcome groupings partly rest on directory entries that the programmes' own comments sometimes contradict.
- The race comparison mixes certificate years 2016–2024 with surveillance years that are mostly 2018–2022.
- Only three states publish annual counts that can be compared, and two of them have short, noisy series. The Texas table gives totals only, so the live-birth share of its cases is unknown. The pooled trend rests mostly on Texas.
- The births-composition check holds each state's ratio and surveillance prevalence fixed. It does not allow for changes in maternal age within states.
- The trend and race models treat surveillance-expected counts as fixed. Some race cells rest on fewer than 10 surveillance cases. The widened intervals reflect this extra noise only on average.
- Intervals describe count variation and overdispersion. They leave out errors in the published tables. The [known issues file](../config/surveillance/known-source-issues.csv) lists errors found so far.
- We chose these comparisons after seeing the state ratios, so the analysis is exploratory.

## Reproduction and outputs

Run from the repository root. The inputs are tracked, so the run needs no database or download. Rerun the surveillance build first only after changing its sources:

```bash
uv run python scripts/analyse_surveillance_recording.py
```

The script, [analyse_surveillance_recording.py](../scripts/analyse_surveillance_recording.py), reads tracked aggregate CSVs only and writes a new directory under `output/surveillance_recording/`. It records the SHA-256 hash of each input and checks that no input changed during the run. Its [tests](../tests/test_analyse_surveillance_recording.py) check the group mapping, the handling of hidden WONDER counts, the recovery of known trends, pooled trends and rate ratios, the case-finding, births-composition and national summaries, and a complete run on the tracked data. Figures cited from other notes, such as the Wisconsin tracking ratio, the live-births-only comparison and the linked studies, come from those notes. The model priors quoted in the section on the Bayesian models come from the repository code named there.

The [retained outputs](data/20261211-surveillance-recording-evidence/) are:

| File | Contents |
| --- | --- |
| `state_ratios.csv` | Statewide programme totals, certificate counts, ratios, case finding and outcome flags, for both releases |
| `spread_summary.csv` | Pooled and median ratios, spreads and correlations of log prevalence, with and without Massachusetts |
| `case_finding_summary.csv` | Ratios and prevalence by case-finding method |
| `annual_series.csv`, `annual_trends.csv` | Annual Texas, New York and Michigan comparisons and their trends |
| `registry_pooled_trends.csv` | Ratio trends with a slope shared across registries |
| `births_composition.csv` | Pooled statewide ratio by year with state ratios held fixed |
| `race_cells.csv` | State and group counts, bounds and the usable flag |
| `race_within_state.csv` | Pooled ratios and within-state rate ratios by group, with hidden cells at 1 and at 9 |
| `black_white_by_state.csv` | Black and White ratios by state, with hidden cells at 1 |
| `national_comparison.csv` | National certificate prevalence, overall and by group with hidden cells at 1 and at 9, against the two published estimates |
| `manifest.json` | Input, code and output hashes, definitions and package versions |

The race table was [replaced on 23 December 2026](20260803-cdc-wonder-state-level-feasibility.md#hidden-counts) to protect hidden counts. A rerun with the new table gave the same eleven CSV files, byte for byte. The retained manifest still names the old table and its hash. It also gives the hash of the script before that change, which is the version in commit `1c5b942`.

The figure is in [figures/20261211-surveillance-recording-evidence/](figures/20261211-surveillance-recording-evidence/). It was moved there from the run directory, and the manifest's hashes still describe it. The run used the then-uncommitted script on base revision `e4c7a78`.
