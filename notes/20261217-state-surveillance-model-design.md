> [!NOTE]
> AI-assisted draft by Claude Code (Fable 5.2).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

# Design for a state-level model of certificate and surveillance counts

Design dated 17 December 2026. It proposes a model and the checks to run on it. Counts quoted here come from the tracked files on that date.

Status on 18 December 2026: stage 1 is built as `SSR001`, with steps 1 to 3 of the [outline](#implementation-outline), a parameter-recovery test, checks 6 to 9, check 11, a stage 1 form of check 10 and the stage 1 scenarios of check 12. The scenario for `f` waits for stage 2, because stage 1 has no such term. Check 10 as written also waits for stage 2. The [model inventory](../docs/models/README.md#state-ratio-model) describes the model. No fit has been reviewed. The remaining checks and stages 2 and 3 are not built. A [results note](20261218-state-ratio-heldout-checks.md) of 18 December 2026 records one run of checks 6 to 11 and of the scenarios.

Status on 19 December 2026: the built model adds one rule to those [below](#which-surveillance-counts-enter-the-fit). An earlier or other total must cover the state, as the 2026 total must. Minnesota's 2012–2016 total covers about 39% of the live births per year of its 2018–2022 total, so the main fit drops it. The main fit then has 24 programmes with two windows, not the 25 stated below. The model inventory gives the rule. The simulation-based calibration of [check 3](#numerical-and-simulation-checks) is also built for stage 1, as its own script. Its case for stage 2 waits for stage 2. The built model also offers a non-centred form of the state levels. The results note records a calibration run with each form. The non-centred form is now the default, and the results note repeats its other runs with it.

Status on 20 December 2026: a [later design note](20261220-surveillance-cross-reference-design.md) bears on stages 2 and 3. Programmes that count terminations report about the same rate as those that do not, so the termination share `kT` cannot be set to 1. It also proposes building the stage 3 level from programmes that exclude terminations.

## Summary

- **The current Bayesian models do not read the surveillance database.** DSP007–DSP010 anchor to national five-year windows from the de Graaf workbook. The last window is centred on 2018. The workbook gives no uncertainty, so by default the models fix the observation error at 0.05 on the log scale.
- **The database supports a state-level model.** It holds surveillance counts with live births by state and period. CDC WONDER gives certificate counts by state and year for 2016–2024.
- **We propose three stages.** Stage 1 models the ratio of certificate to surveillance prevalence by state and year. Stage 2 splits that ratio into recording sensitivity and programme effects. Stage 3 offers surveillance-based results to the national models.
- **Stages 1 and 2 have checks against withheld data.** The main tests withhold one state at a time and withhold recent years. The registry series and other releases share cases with the fitted windows, so they test consistency more than prediction. Stage 3 is checked only by comparing anchors.
- **The data constrain stage 1 more than stage 2.** In stage 1, data set the ratio for states with a programme. The other states rely on the assumption that states are alike. In stage 2, separating recording sensitivity from programme effects needs priors from outside these sources.

## Why a new model

The [recording evidence note](20261211-surveillance-recording-evidence.md) fitted separate regressions to the state ratios, the race groups and three registries. It found a pooled ratio of 0.38, a range across states of 0.18 to 0.86 and a probable fall in Texas. It asked for a recording-drift scenario in the national models.

Those regressions have three limits that a joint model can address:

- The pooled registry trend rests mostly on Texas. A joint model can use every state's annual certificate counts and let states share information.
- Each regression treats surveillance-expected counts as fixed. A joint model carries their uncertainty.
- The results do not yet reach the DSP models, except as a suggested prior scale.

## Inputs

| Input | File | Coverage | Caveat |
| --- | --- | --- | --- |
| Surveillance cases and live births | `data/surveillance/down-syndrome-estimates.csv` | 444 pooled totals for 47 programme areas, 2004–2008 to 2020–2024 | Consecutive releases share up to four years of cases |
| Programme methods | `data/surveillance/programme-profiles.csv` | 491 source and area pairs | The source states the outcomes for 177; the directory supplies the other 314 |
| Certificate cases and births | `data/us-births-wonder-state-year-2016-2024.csv` | 459 state-years | 86 counts from 1 to 9 are hidden, in 14 states and the District of Columbia |
| Annual registry series | Texas, New York and Michigan rows in the estimates file | To 2023, 2022 and 2022 | Definitions differ from the NBDPN tables |
| Strata | Estimates file | Maternal age under 35 and 35 or over; race and ethnicity | Some tables have known errors |

Five-year totals exist for 39 programme areas in 2018–2022, 36 in 2016–2020 and 39 in 2012–2016. Thirty-five areas have both 2012–2016 and 2018–2022. These two windows share no years. A few programmes report other periods within a release, such as Iowa's 2018–2021.

Stage 1 uses tracked aggregate files only and needs no record-level data. Stage 2 also needs a births-by-age extract and published priors that the repository does not hold.

## Stage 1: state ratio model

### Quantities

For state `s`, year `t`, programme `p` and window `w`:

- `N[s,t]` and `C[s,t]` are certificate live births and certificate cases, confirmed or pending.
- `B[p,w]` and `Y[p,w]` are surveillance live births and surveillance cases.
- `type[p,w]` is the programme's outcome group and case-finding method in the release that printed the window.
- `m[s,t]` is surveillance-scale prevalence: the cases a programme of the reference type would count per live birth.
- `r[s,t]` is the ratio of certificate prevalence to surveillance-scale prevalence.

### Equations

```text
log m[s,t] = a[s] + b[s]*(t - 2020)
log r[s,t] = c[s] + d[s]*(t - 2020)

Y[p,w] ~ NegativeBinomial(mean = B[p,w] * mbar[s,w] * exp(u[type[p,w]]))
C[s,t] ~ NegativeBinomial(mean = N[s,t] * m[s,t] * r[s,t])
```

`mbar[s,w]` is the mean of `m[s,t]` over the window's years, weighted by births. `u` has one term for the outcomes counted and one for case finding. Each term is zero for a reference group. So `m` and `r` mean the same thing in every state, including states with no programme. With few programmes in each group, these terms will be uncertain.

Each state term comes from a shared distribution, such as `c[s] ~ Normal(c0, sd_c)`. A state with few cases therefore borrows information from the others. A hidden certificate count contributes the probability that the count lies between 1 and 9.

The December regressions found more spread than a Poisson model allows, with Pearson dispersion of 1.7 for the registry trends and about 5 for the race groups. The negative binomial allows for this. Compare it with a Poisson fit.

### Which surveillance counts enter the fit

- **Windows.** The main fit uses each programme's window in the 2019 supplement (mostly 2012–2016) and in the 2026 release (mostly 2018–2022). These share no years, so their counts are independent. Two windows give a state a surveillance level and trend. Of the 36 statewide programmes in the 2026 release, 34 have a window in both releases. Georgia and Virginia have only the later one, so their trends come from the shared distribution.
- **Changed definitions.** For 9 of those 34, the profiles record different outcomes or case finding in the two releases: Arizona, Colorado, Kansas, Louisiana, Maine, Michigan, Mississippi, New Jersey and Washington. A change in what a programme counts would look like a surveillance trend and would bias the ratio trend the other way. The main fit drops the earlier window for these nine, which leaves 25 programmes with two windows. A scenario keeps it and relies on the programme-type terms. For six of the nine, the profiles in both releases come from the directory, not the programme's own statement. Review those entries first.
- **Years.** The latent series runs from 2012 to 2024. The certificate counts enter from 2016.
- **Programmes.** The main fit uses statewide programmes, those with surveillance live births within 5% of certificate births. Take that status from the comparison for the 2026 release, because the repository holds no state births for 2012–2015. California's programme covers 10 counties. Add it as a scenario.
- **Registries.** The Texas, New York and Michigan annual series stay out of the main fit. They come from the same programmes as the NBDPN windows, so using both would count cases twice. They serve as a check.

### What the data identify

For a state with a programme, surveillance counts set `m` and certificate counts then set `r`. For a state with no usable programme, the certificate counts fix only the product `m*r`. The split then comes from the spread of `m` and `r` across the other states. This assumes that states without a programme resemble those with one. The leave-one-state-out check tests that assumption.

Fifteen areas, with 22% of births in 2020, have no statewide programme in the 2026 release. They include California.

### Outputs

- The national ratio by year, `sum(N*m*r) / sum(N*m)`, and its annual change.
- The spread of the ratio's level and trend across states.
- A ratio and trend for each state, against the reference programme type. For states with no programme, these come from the shared distributions.

The ratio is not recording sensitivity. It also reflects the pregnancy outcomes a programme counts, its case finding, later diagnoses and wrong entries.

## Stage 2: structural layer

Stage 2 replaces `m` and `r` with the quantities the DSP models use.

```text
theta[s,t] = sum over ages of N[s,t,age] * Morris(age) / N[s,t]
q[s,t]     = theta[s,t] * eta[s,t]

m[p,t] = k[p] * ( q
                  + q * phi * FD[p]
                  + kT[p] * theta * (1 - eta) / (1 - lam) * TOP[p] )

C[s,t] ~ NegativeBinomial(mean = N[s,t] * (q*sigma[s,t] + (1 - q)*f))
```

- `theta` is the Morris-expected live birth prevalence for the state's maternal ages, with no terminations.
- `eta` is the share remaining after prenatal reduction, so `q` is live birth prevalence.
- `FD[p]` and `TOP[p]` are 1 when the programme counts fetal deaths or terminations.
- `phi` is the number of counted fetal deaths for each live birth.
- `lam` is the chance that a terminated pregnancy would otherwise have ended before live birth.
- `k[p]` is a case-finding factor. Each programme has its own, drawn from a distribution for its method. The mean for active programmes is set to 1 as the reference.
- `kT[p]` is the share of terminations the programme counts, relative to its live births.
- `sigma` is recording sensitivity and `f` the false-positive rate, as in the DSP models.

Two features of the tables shape these terms:

- **Active programmes differ.** Eight of the nine active statewide programmes in the 2026 release report 13.0 to 16.4 cases per 10,000. Massachusetts reports 34.3. A factor fixed at 1 for every active programme could not absorb that. Fit with and without Massachusetts.
- **Termination reporting varies.** A yes or no flag is not enough. Massachusetts reports terminations with early miscarriages. Delaware reported them with stillbirths and miscarriages in 2012 to 2017. North Dakota's comments for 2015 to 2017 say fetal deaths and terminations are not told apart. Maine's comments for 2014 to 2016 say termination data are not available.

### What each programme type shows

- **Live births only.** The count gives `k*q`. With certificates, it gives recording sensitivity up to the factor `k`.
- **Live births and fetal deaths.** The same, with a small added term.
- **All outcomes.** If terminations are fully counted, each live birth lost to termination adds `1/(1 - lam)` terminations to the count. The count then changes less with `eta` than a live-birth count does, and reflects `theta` and case finding more. How much less depends on `lam` and `kT`. The count cannot separate them from `eta`.

Of the 29 statewide programmes with a point ratio in 2018–2022, 5 count live births only, 16 add fetal deaths and 8 add terminations.

The database holds one count per row, with no split by pregnancy outcome. Texas prints totals only. Wisconsin's 2012 report is a partial exception. One table has 431 cases with stillbirths and the other has 426 without. Prenatal reduction is therefore identified only by comparing states whose programmes count different outcomes. That comparison assumes those states are alike in other ways.

### Added inputs and priors

- **Births by state, year and maternal age.** The repository holds no such extract. The [August WONDER audit](20260803-cdc-wonder-state-level-feasibility.md) ran a state by year by age-band query for Down syndrome counts, so the grouping exists. Check whether WONDER also offers single years of age, and whether birth counts are hidden in the youngest and oldest groups.
- **Morris rates for age bands.** With bands, weight the Morris rates by births at each age within the band. A plain average would overstate risk in the older bands, where risk rises and births fall with age. National births by single age can supply the weights. That assumes states have similar ages within a band.
- **Priors for `phi`, `lam`, `k` and `kT`.** These must come from published studies. The repository does not yet hold them. Record each source and its uncertainty before fitting.
- **False positives.** Keep `f` fixed at its current value at first. The linked studies found that 97.4% (Atlanta) and 87.3% (Florida) of certificate entries were confirmed cases. Use them to check the implied share of false entries.

## Stage 3: link to the national models

- **Prevalence anchor.** Fit the stage 2 surveillance channel alone, without certificate counts. Sum its state results to a national live birth prevalence series with a covariance across years. Offer this to DSP007–DSP010 as an alternative anchor scenario from 2012, not as a replacement for the workbook anchor.
- **Earlier years.** DSP008–DSP010 need a year range that crosses the 2004–2015 certificate phase-in. The state series starts in 2012, so the workbook windows must still anchor the earlier years. The other option is to extend the state model back with the 2005–2009 to 2011–2015 releases.
- **Level check.** The [database note](20261210-surveillance-database.md#national-estimates) found published national estimates for 2016–2020 that are 15–30% above the workbook anchor. Those estimates include stillbirths and some terminations, so the two may differ in what they count. Compare the state series with the workbook over the windows they share (2012–2016, 2014–2018 and 2016–2020) before any fit uses both. A gap of that size would put a step into a joined series.
- **Anchor interface.** The anchored models read window means. They build the error covariance from window overlap and one fixed scale. They cannot yet take an annual series with its own covariance. `SurveillanceAnchor` and `build_anchor_prevalence` need that option first.
- **Recording trend.** Compare the stage 1 or stage 2 trend with each DSP009 drift scenario, as a check. Do not use it to set the drift prior. The trend comes partly from certificate counts that DSP009 also fits.
- **No double use.** State certificate births sum exactly to the national births in every year. The national models fit the same certificate counts. So pass them only quantities that come from surveillance, or use the state results as a check.
- **Selection model.** Compare its race-by-year recording prior with the state results. Do not replace it on this evidence.

## Evaluation

### Numerical and simulation checks

1. **Numerical validation.** Run `validate_fit` on every fit. It checks R-hat, effective sample size, divergences and the energy diagnostic. A pass is numerical only.
2. **Prior predictive checks.** Simulated ratios and counts should cover the observed ranges without impossible values. Set prior scales this way, not from the fitted data.
3. **Simulation recovery.** Extend `scripts/validate_dsp_simulation.py` to generate both channels, including hidden cells. Save ranks and interval coverage. Include a case that shows stage 2 cannot recover `sigma` and `k` separately under wide priors, so the limit is on record.

### Checks against certificate counts

4. **State-year counts.** Compare replicated and observed counts by state and year. For hidden cells, compare the predicted chance of a count from 1 to 9 with the hidden status.
5. **National totals.** The national count is known for every year. Subtracting the visible state counts gives the total in hidden cells. Compare the model's hidden-cell total with it.
6. **Forward in time.** Fit certificates for 2016–2020 with the 2011–2015 and 2016–2020 windows. Predict state certificate counts for 2021–2024. Compare a model with a constant ratio against one with a trend. This tests whether the ratio is constant. It cannot show whether a change comes from recording or from the programmes.

### Checks against surveillance counts

7. **Leave one state out.** Withhold a state's surveillance counts. Predict them from its certificate counts and the other states. Report interval coverage and errors by case finding and outcomes counted. This tests the step from states with programmes, about three quarters of births, to the rest.
8. **Annual registries.** Compare each fitted annual ratio with the registry series. In Texas the registry ratio fell from 0.27 in 2016 to 0.19 in 2023. Most registry cases are already in the fitted windows. Only 2017, and 2023 for Texas, lie outside both windows.
9. **Other releases.** Predict the 2014–2018 and 2016–2020 totals, which share years with the fitted windows. Large errors would point to revised counts or changed methods.
10. **Strata.** For stage 2, predict counts for mothers under 35 and 35 or over from each state's maternal ages. Compare the within-state ratio for Black and White mothers with the December estimate of 0.81.

### External checks and scenarios

11. **Linked studies.** Certificates recorded 18.1% of cases in metropolitan Atlanta (1995–2005) and 24.6% in Florida (2007–2011). These cover earlier years, so they test plausibility only.
12. **Scenarios.** Refit with outcomes from stated definitions only, without Massachusetts, Florida or Wisconsin, with California, with overlapping windows and a covariance for shared years, and with other values of `f`. Report scenarios side by side. Do not pool their draws.

Checks 6, 7 and 8 matter most. If check 7 fails, report results for states with programmes and do not extend them to the country. If check 6 favours a trend in the ratio, report the DSP009 drift scenarios beside the constant-recording fits as main results. A ratio trend alone does not show that recording changed.

## Limits

- Stage 2 separates recording sensitivity from case finding through priors. Programmes that count live births only narrow the range but do not settle it.
- State certificate counts with the current checkbox are public only for 2016–2024. Public files for 1989–2004 carry state of residence. Most of those years use the earlier checkbox, which was recorded less well. The prepared extract keeps no state field. Those years overlap the New York and Texas registry series.
- Among annual series, only Texas reaches 2023. Wisconsin's tracking windows reach 2024, but they draw on vital records and hospital records. For the last two, the printed rates imply far fewer live births than the state recorded. Keep them out of the fit. In the fit, 2023 and 2024 rest on each state's trend.
- Two windows give a state a straight-line trend. They cannot show a change of direction.
- Programme methods change between releases. Colorado moved to passive surveillance in 2021.
- The published tables contain errors. `config/surveillance/known-source-issues.csv` lists those found so far.
- The model describes states, not births. It cannot identify which births were missed, and it does not validate the `ds_pred_missing*` flags.

## Implementation outline

1. Add a loader that builds model inputs from the tracked CSVs and applies the window, programme and outcome rules above.
2. Add the stage 1 builder beside `core_reduction.py`, with tests for hidden cells, window weights and invalid input.
3. Add a fit script that calls `init_script()`, writes a manifest and `validation.json` through `file_io.py`, and reports 89% intervals.
4. Add the simulation and held-out checks, with slow tests for recovery.
5. Fit stage 1, run checks 1–9 and record the results in a dated note.
6. Decide on stage 2 after reviewing stage 1 and sourcing the added priors.
7. For stage 3, add annual observations and a supplied covariance to the anchor interface. Then compare the anchors before any DSP refit.

Stage 1 is in the [inventory](../docs/models/README.md#state-ratio-model) and the [workflow](../docs/modelling-workflow.md#state-ratio-model). Add later stages there when they are built.

## Open decisions

- **Identifier.** The DSP registry assumes national age-by-year cells. This model needs its own family name.
- **Reference programme type.** The ratio needs a named reference. Live births only is closest to the certificate, but no active statewide programme in the 2026 release counts live births only. The largest outcome group counts live births and fetal deaths.
- **Registry series.** A second fit could replace the NBDPN windows for Texas, New York and Michigan with their annual series.
- **Window weights.** The repository holds state births by year from 2016 only. Use equal weights for earlier years, or add an extract.
- **Start year.** Starting at 2016 with one window would drop the state surveillance trends and lean on the certificate trend.
