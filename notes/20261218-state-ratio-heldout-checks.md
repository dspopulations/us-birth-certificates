> [!NOTE]
> AI-assisted draft by Claude Code (Fable 5.2).

# Held-out checks of the stage 1 state ratio model

Results dated 18 December 2026, from one run of each of six checks and of ten scenario fits, on the working defaults of `SSR001`. No fit of this model has been reviewed. Do not report its estimates from this note.

## Summary

The [design note](20261217-state-surveillance-model-design.md) lists twelve checks for the state-level model. This note records checks 6 to 11 and the stage 1 scenarios of check 12. Checks 6 and 7 withhold counts from the fit and compare them with the model's predictions. Checks 8 and 9 fit every count and compare the fit with counts it did not read. Those counts come from programmes in the fit, so they are not independent of it. Check 10 belongs to stage 2. It runs here in the form that stage 1 allows, and asks whether one ratio per state also describes groups within a state. Check 11 sets the fit beside two studies of earlier years. Check 12 refits the model under changed rules and sets the fits side by side. The [model inventory](../docs/models/README.md#state-ratio-model) describes the model, the checks and the scenarios.

- **Every fit used for these results passed numerical validation.** That covers 36 leave-one-state-out fits, two forward fits, the full fit, the fit for checks 8 and 9, the fit for checks 10 and 11 and the scenario fits. One scenario passed only on a rerun at a higher target acceptance. Validation tests the sampler, not the model's assumptions.
- **Withheld surveillance counts fell inside the predictive interval at the stated rate.** The 89% interval held 55 of 61 withheld counts (90%). The intervals are wide. The upper limit is about twice the lower.
- **The predictions were no closer than a pooled rate.** The model's mean absolute log error was 0.18. A pooled rate from the other states gave 0.17. A state's certificate counts and programme type did not improve the prediction of its surveillance count.
- **Four states fell outside their intervals.** Massachusetts lay far above its prediction in both periods and Wisconsin lay below in both. Maryland and Mississippi each missed in 2018–2022.
- **A trend in the ratio predicted 2021–2024 certificate counts slightly better than a constant ratio.** The summed log score differed by 7.8 with a standard error of 4.0. Five states account for almost all of the difference.
- **Both models predicted more recorded cases in 2021–2024 than certificates held.** The predicted national totals were 5% to 8% above the published totals. National certificate prevalence was 5% lower in 2021–2024 than in 2016–2020.
- **The fit agrees with the annual registries, which is weak evidence.** All 22 yearly counts from the Texas, New York and Michigan registries lay inside their intervals. So did 21 of 22 observed ratios. The fit holds a release total from the same programme for 17 of the 22 years. The observed changes in the ratio lay inside ranges too wide to test a trend closely.
- **Totals from other releases often lie outside the fit's intervals where a programme has one fitted window.** For programmes with two fitted windows, 39 of 42 totals lay inside their intervals. For programmes with one, 11 of 17 did. Colorado, Kansas, Michigan and Mississippi hold six of the nine misses. The main fit already drops the earlier window of each of the four, because its recorded definition changed.
- **Nine of the ten scenario fits put the fall in the national ratio at 1.3% to 1.6% a year.** Each of those intervals excludes zero. The tenth fit keeps the seven programmes whose sources state the outcomes counted. Its interval runs from −4.7% to +3.6%.
- **Massachusetts moves the national ratio by 5% to 7%.** Without its windows the ratio is higher, because the conversion between programme types changes. Each other state's ratio against its own programme type moves by a median of 0.7%.
- **More surveillance counts did not narrow the results.** Windows with a changed definition and totals from other releases raised the extra spread of surveillance counts from about 0.055 to about 0.10. The intervals did not narrow.
- **One shared rate ratio did not describe how cases divide by maternal age.** The rate ratio is the surveillance rate for mothers 35 or over divided by the rate for mothers under 35. The 89% interval held 41 of 59 observed splits (69%). The pooled rate ratio was 5.9 for programmes that count terminations and 4.5 to 4.9 for the others.
- **Maternal ages did not help to predict a programme's count.** A pooled rate adjusted for a programme's maternal ages was no closer than the pooled rate alone. The fit's prevalence did not follow maternal ages across programmes.
- **One ratio per state did not hold for Black and White mothers.** In 32 states, the ratio for Black mothers was 0.82 of the ratio for White mothers. One ratio per state would give 0.95 to 1.06. The December estimate from the same counts was 0.81.
- **The two linked studies gave ratios of the same size as the fit's, but not close to the fit for their own states.** The Atlanta study gives 0.19 for births in 1995–2005, against 0.31 for Georgia in 2016. The Florida study gives 0.28 for births in 2007–2011, against 0.15 for Florida in 2016. The fitted values are for a programme that counts live births only, with active case finding. The studies cover earlier years, so they test plausibility only.
- **The design note's rules point to two actions, both on weak evidence.** Check 7 did not fail, so results can extend to states without a programme, with wide intervals. Check 6 favours a trend, so the DSP009 drift scenarios belong beside the constant-recording fits. The design note set no pass marks in advance, so both readings need review.

The ratio is certificate prevalence divided by surveillance prevalence. It is not recording sensitivity, the share of affected live births that certificates record. These checks test prediction. They do not show what the ratio means, and they cannot show which births were missed.

## How the checks score a prediction

- **Predictive interval.** The range that holds the middle 89% of the counts the model predicts for a withheld count. Coverage is the share of withheld counts inside their intervals. If the model states its uncertainty correctly, coverage is close to 89%.
- **Log error.** The log of predicted over observed. A value of 0.1 means a prediction about 10% too high. The mean shows bias. The mean of the absolute values shows the typical size of an error.
- **Log score.** The log of the probability that the model gave to the observed count. A higher score is better.
- **Hidden count.** A certificate count from 1 to 9, which CDC WONDER does not show. It has no interval and no log error. Its log score is the log of the predicted chance of a count from 1 to 9.
- **Reference prediction.** A prediction that uses no model. It applies the pooled rate of the other states' fitted windows to the live births of the withheld window.
- **Annual change.** The slope of a straight line through the logs of a yearly series, given as a percentage per year.
- **Numerical validation.** A test of the sampler. It needs an R-hat below 1.01, an effective sample size of at least 400, no divergences and an energy diagnostic of at least 0.3. R-hat compares the chains with each other. The effective sample size is the number of independent draws that the chains are worth. A divergence is a sampler step that failed and can bias a fit.

## The runs

| Run | Fits | Draws kept per chain | Tuning steps | Target acceptance | Numerical validation |
| --- | --- | --- | --- | --- | --- |
| Full fit | 1 | 1,500 | 1,500 | 0.95 | Passed |
| Held-out checks | 36 leave-one-state-out fits and 2 forward fits | 4,000 | 2,000 | 0.99 | All 38 passed |
| Checks 8 and 9 | 1 fit of every count | 4,000 | 2,000 | 0.99 | Passed |
| Scenarios | 10 fits, one for each scenario | 4,000 | 2,000 | 0.99 | 9 passed. `stated-outcomes` had one divergence. |
| Rerun of `stated-outcomes` | 2 fits, the main fit and the scenario | 4,000 | 2,000 | 0.999 | Both passed |
| Checks 10 and 11 | 1 fit of every count | 4,000 | 2,000 | 0.99 | Passed |

Every fit used four chains, the nutpie sampler and seed 47. Target acceptance is a sampler setting. A higher value makes the sampler take smaller steps, which usually removes divergences.

Across the 36 leave-one-state-out fits, the largest R-hat was 1.007 and the smallest effective sample size was 1,283. The two forward fits had R-hat values of 1.004 and 1.003 and effective sample sizes of 1,592 and 1,368. The fit for checks 8 and 9 had an R-hat of 1.001 and an effective sample size of 1,686. No fit had a divergence.

The fit for checks 8 and 9 uses the same model and counts as the full fit, with more draws. It keeps posterior draws only.

The main fit of the scenario run uses the same model, counts and settings as the fit for checks 8 and 9. Its diagnostics are the same. Across the nine scenario fits that passed, the largest R-hat was 1.003 and the smallest effective sample size was 1,289. The [scenarios section](#scenarios) describes the tenth fit and its rerun.

The fit for checks 10 and 11 also uses the same model, counts and settings as the fit for checks 8 and 9, and its diagnostics are the same.

### Earlier runs with fewer draws

Three earlier runs kept 2,000 draws per chain. Two ran both checks at a target acceptance of 0.95. One ran the forward check alone at 0.99. In each run at 0.95, one or two fits failed validation. In the first, the constant-ratio fit had one divergence. In the second, that fit and the New Jersey fit each had an R-hat of 1.011 against the threshold of 1.01. The run at 0.99 passed.

The earlier runs agree with the results below. The same 55 of 61 withheld windows lay inside their intervals. Predicted means for those windows differed from the results below by under 1%. The log score difference between the two forward models ran from 7.5 to 7.9. The outputs of the earlier runs are not retained.

## The full fit for reference

The full fit uses 61 surveillance windows from 36 programmes. It uses 459 state-year certificate cells for the 50 states and the District of Columbia, 86 of them hidden. It supplies the in-sample versions of checks 1, 4 and 5:

- **Check 1.** The fit passed numerical validation. The largest R-hat was 1.005 and the smallest effective sample size was 792.
- **Check 4.** The 89% interval held 95% of the 373 visible state-year counts. The mean predicted chance of a count from 1 to 9 was 0.76 for hidden cells and 0.06 for visible cells. The model expects 88 hidden cells and the data hold 86.
- **Check 5.** The national total minus the visible counts gives the sum of the hidden counts in each year. That sum lay inside the model's interval in 8 of 9 years. In 2019 it was 43 against an interval of 45 to 64.
- **Surveillance windows.** The interval held 60 of 61 windows. The miss is Massachusetts in 2018–2022, with 1,174 cases against an interval of 860 to 1,162.

The fit saw all of these counts. Coverage above 89% is expected for counts that a fit has seen, so these figures are weak evidence.

## Leave one state out

For each of the 36 states with a fitted programme, the check withheld the state's surveillance windows and fitted the rest. The fit kept the state's certificate counts. It then treated the state as it treats the 15 without a fitted programme. The prediction uses the state's own programme type. The 36 states hold 78% of births in 2016–2024.

| Group | Programmes | Windows | Inside the 89% interval | Mean log error | Mean absolute log error, model | Mean absolute log error, reference |
| --- | --- | --- | --- | --- | --- | --- |
| All | 36 | 61 | 55 (90%) | +0.022 | 0.183 | 0.165 |
| Case finding: active | 9 | 18 | 16 (89%) | +0.017 | 0.194 | 0.174 |
| Case finding: mixed | 8 | 13 | 13 (100%) | +0.016 | 0.109 | 0.102 |
| Case finding: passive with confirmation | 11 | 18 | 17 (94%) | +0.035 | 0.181 | 0.180 |
| Case finding: passive without confirmation | 8 | 12 | 9 (75%) | +0.017 | 0.251 | 0.199 |
| Outcomes: live births only | 7 | 11 | 11 (100%) | −0.020 | 0.185 | 0.161 |
| Outcomes: fetal deaths, not terminations | 18 | 28 | 25 (89%) | +0.028 | 0.163 | 0.137 |
| Outcomes: terminations | 11 | 22 | 19 (86%) | +0.035 | 0.208 | 0.204 |

Windows from one state share that state's error, so the 36 states are the independent units. In 32 of them every window lay inside its interval.

### The intervals are honest but wide

Coverage of 90% is close to the stated 89%. The model's uncertainty about a state without a programme is about right for these 36 states. That uncertainty is large. The upper limit of an interval is a median of 2.0 times its lower limit, and the factor runs from 1.7 to 2.6. The mean log error of +0.022 shows little bias.

### The predictions are no closer than a pooled rate

The model was closer than the reference in 25 of 61 windows. Its mean absolute log error was 0.183 against 0.165 for the reference. The difference is small, and it does not show that the model predicts worse. It does show that the model predicts no better.

With a state's windows withheld, the model holds two things that the reference lacks. These are the state's programme type and its certificate counts. The model assumes that prevalence and the ratio vary independently across states. Under that assumption, a state with high certificate prevalence probably has somewhat high surveillance prevalence too. The withheld counts did not follow that pattern:

- Wisconsin's certificate prevalence in 2016–2024 was 9.1 per 10,000, against 5.3 nationally. The model predicted a surveillance prevalence of 17 to 18 per 10,000. The programme reported 11.
- Mississippi's certificate count is hidden in 8 of 9 years, so it lies below 10 in each. The model predicted a surveillance prevalence of 11 per 10,000 for 2018–2022. The programme reported 19.

The December [evidence note](20261211-surveillance-recording-evidence.md) found that certificate and surveillance prevalence are only weakly related across states. This check agrees with it.

For a state without a programme, the model's surveillance-scale prevalence therefore stays near the typical value of the programme states. Its ratio is then close to its certificate prevalence divided by that typical value. The check supports the width of the interval. It does not show that the model can tell which states are high or low.

### The misses

| State | Period | Programme type | Observed per 10,000 | Predicted per 10,000 (89% interval) |
| --- | --- | --- | --- | --- |
| Massachusetts | 2012–2016 | Active, counts terminations | 25.6 | 13.9 (10.4 to 18.0) |
| Massachusetts | 2018–2022 | Active, counts terminations | 34.3 | 14.3 (10.7 to 18.3) |
| Maryland | 2018–2022 | Passive with confirmation, counts terminations | 8.5 | 14.1 (9.4 to 20.0) |
| Mississippi | 2018–2022 | Passive without confirmation, counts fetal deaths | 18.8 | 11.1 (7.2 to 15.6) |
| Wisconsin | 2012–2016 | Passive without confirmation, counts fetal deaths | 10.7 | 17.4 (12.0 to 24.0) |
| Wisconsin | 2018–2022 | Passive without confirmation, counts fetal deaths | 10.8 | 18.0 (12.5 to 24.9) |

Massachusetts reports the highest prevalence of any programme. The full fit also misses its later window. The design note lists a refit without Massachusetts among its scenarios.

Three of the six misses come from passive programmes without confirmation, where 9 of 12 windows lay inside. Two of the three are Wisconsin's. Eight programmes are too few to show that this programme type is predicted worse than the others.

## Forward in time

The check fitted certificate counts for 2016–2020 and predicted the 204 state-year counts for 2021–2024. Of these, 163 are visible and 41 are hidden. The fit used the 2018 and 2024 NBDPN releases, whose windows end by 2020. They give 50 windows from 31 programmes, 19 of them with two windows. The main fit's later windows run to 2022 and would show the fit later cases.

The check fitted two models. One gives each state's ratio a straight-line trend on the log scale. The other holds each state's ratio constant. Both extend each state's surveillance-scale prevalence along its fitted trend, so they differ only in the ratio.

| Score | Trend in the ratio | Constant ratio |
| --- | --- | --- |
| Visible counts inside the 89% interval | 144 of 163 (88%) | 140 of 163 (86%) |
| Mean log error | +0.013 | +0.026 |
| Mean absolute log error | 0.203 | 0.205 |
| Mean predicted chance of a count from 1 to 9, hidden cells | 0.72 | 0.70 |
| Summed log score, 204 cells | −601.1 | −608.9 |

### The trend model scores slightly better

The summed log score favours the trend by 7.8, with a standard error of 4.0. That is 1.9 standard errors. The standard error treats the 51 states as the independent units, since a state's yearly counts share its error. The trend scores better in each of the four years.

The gain is not general. Only 23 of 51 states favour the trend. The five that favour it most are Texas, Washington, Florida, New Jersey and Nebraska. They add 7.75 between them. The other 46 states add 0.04.

### Both models predict too many recorded cases

| Year | Published total | Trend in the ratio (89% interval) | Constant ratio (89% interval) |
| --- | --- | --- | --- |
| 2021 | 1,901 | 1,991 (1,874 to 2,111) | 2,008 (1,903 to 2,115) |
| 2022 | 1,857 | 1,986 (1,851 to 2,126) | 2,007 (1,891 to 2,124) |
| 2023 | 1,855 | 1,952 (1,800 to 2,111) | 1,974 (1,850 to 2,100) |
| 2024 | 1,883 | 1,975 (1,799 to 2,157) | 2,000 (1,864 to 2,139) |

The trend model's totals are 5% to 7% above the published totals. The constant model's are 6% to 8% above. The trend model's interval holds all four published totals. The constant model's interval misses 2021 and 2022.

National certificate prevalence was 5.43 per 10,000 in 2016–2020 and 5.15 in 2021–2024, which is 5% lower. The yearly values ran from 5.29 to 5.55 in 2016–2020 and from 5.06 to 5.19 in 2021–2024. Neither model projected a fall of that size from the 2016–2020 counts. The yearly values suggest that most of the fall came between 2020 and 2021. Nine values cannot separate a single step from a steady trend.

This check cannot say why certificate prevalence fell. The forward fits saw no surveillance count after 2020. They cannot tell a fall in the ratio from a fall in prevalence. The full fit sees windows to 2022. In it, surveillance-scale prevalence in a typical state rises by 0.7% a year (89% interval 0.0% to 1.3%). The national ratio falls by 1.5% a year (0.7% to 2.3%). That fit is unreviewed. Its straight-line trend cannot show when a fall happened.

### State counts outside the interval

The trend model's interval missed 19 of the 163 visible counts. Nine lay above it and 10 below.

- **Texas** was below its interval in 2021, 2022 and 2023, with 109, 123 and 117 cases against 150 to 156 predicted. The design note records that the Texas registry ratio fell from 0.27 in 2016 to 0.19 in 2023.
- **Florida** was above in 2023 and 2024, with 84 and 81 cases against about 50 predicted.
- **Indiana** was below in 2023 and 2024, with 38 cases in each year against about 60 predicted.
- **New Mexico** was above in 2022 and 2023, with 19 and 13 cases against about 7 predicted. Its 2024 count is zero among 21,328 births. The model predicted about 7, with an interval of 2 to 12. Check that zero against the source before reading it as a change in recording.

## Annual registries

Texas, New York and Michigan publish a count of cases for each year. The main fit does not read these series, because they come from the same programmes as the release totals. This check fits every count once. It compares the fit with each series for the years that have a certificate count. Those are 2016 to 2023 for Texas and 2016 to 2022 for New York and Michigan, which gives 22 registry-years.

The comparison is not independent of the fit. The fit holds the certificate count for all 22 years. For 17 of them it also holds a release total from the same programme. The other five are 2017 in each state, 2023 in Texas and 2016 in Michigan. The main fit drops Michigan's earlier window.

Each prediction uses the registry's own programme type. The profiles record the Texas registry as active and as counting terminations. They record the New York and Michigan registries as counting live births only. Texas prints no live births, so its rates use certificate births.

The ratio in this section is certificate prevalence divided by the registry's prevalence. The fitted ratio is the model's ratio for a programme of the registry's type. The interval for an observed ratio allows for chance in both counts.

| Registry | Years | Counts inside the 89% interval | Mean log error of the count | Observed ratio, first and last year | Fitted ratio, first and last year | Observed ratios inside the 89% interval |
| --- | --- | --- | --- | --- | --- | --- |
| Texas | 2016–2023 | 8 of 8 | −0.019 | 0.270 and 0.194 | 0.285 and 0.220 | 8 of 8 |
| New York | 2016–2022 | 7 of 7 | −0.062 | 0.411 and 0.335 | 0.439 and 0.377 | 7 of 7 |
| Michigan | 2016–2022 | 7 of 7 | −0.006 | 0.358 and 0.324 | 0.319 and 0.295 | 6 of 7 |

### The counts agree, as expected for years the fit has largely seen

All 22 registry counts lay inside their intervals. Sixteen lay in the middle half of the predicted counts, where a calibrated prediction of independent counts would put about eleven. The observed counts are closer to the predictions than the stated uncertainty implies. That is expected when the fit holds totals for the same years.

The five years outside the fitted windows also lay inside their intervals, for the count and for the ratio. Five years are too few to carry a conclusion.

One observed ratio missed. In Michigan in 2020 it was 0.200 against an interval of 0.203 to 0.432. Michigan's certificates held 29 cases that year, against 41 to 55 in each of the other six years.

### The registries and the release totals count nearly the same cases

| Registry | Fitted window | Registry cases | Release total | Registry over release |
| --- | --- | --- | --- | --- |
| Texas | 2012–2016 | 2,796 | 2,738 | 1.021 |
| Texas | 2018–2022 | 2,835 | 2,824 | 1.004 |
| New York | 2012–2016 | 1,527 | 1,573 | 0.971 |
| New York | 2018–2022 | 1,415 | 1,418 | 0.998 |
| Michigan | 2018–2022 | 727 | 794 | 0.916 |

The predictions for New York were 6% below the registry counts on average. The profiles record the New York registry as counting live births only and its release totals as including fetal deaths. The model lowers a prediction for a programme that counts live births only. In the full fit above the factor is 0.93 (89% interval 0.80 to 1.07). Yet the New York registry holds 0.998 of the release total for 2018–2022. The recorded difference in definition has little effect on these two series. Michigan's registry holds 0.916 of the release total, close to the model's factor.

### The observed changes lie inside wide ranges

The table gives the annual change of three series for each registry, as a percentage per year. The last column is the range the model predicts for the observed change. It applies the same straight line to replicated counts.

| Registry | Series | Observed | Fitted (89% interval) | Predicted range for the observed change |
| --- | --- | --- | --- | --- |
| Texas, 2016–2023 | Ratio | −5.2 | −3.6 (−5.7 to −1.5) | −7.4 to +0.3 |
| Texas, 2016–2023 | Registry prevalence | +0.3 | +0.6 (−0.4 to +1.7) | −1.4 to +2.7 |
| Texas, 2016–2023 | Certificate prevalence | −4.9 | −3.0 (−5.0 to −1.0) | −6.3 to +0.4 |
| New York, 2016–2022 | Ratio | −0.6 | −2.5 (−4.7 to −0.3) | −7.2 to +2.5 |
| New York, 2016–2022 | Registry prevalence | +0.3 | +0.5 (−0.5 to +1.6) | −2.2 to +3.3 |
| New York, 2016–2022 | Certificate prevalence | −0.3 | −2.0 (−4.0 to +0.1) | −6.0 to +2.2 |
| Michigan, 2016–2022 | Ratio | −2.2 | −1.3 (−3.9 to +1.4) | −7.7 to +5.4 |
| Michigan, 2016–2022 | Registry prevalence | −0.1 | +0.7 (−0.7 to +2.1) | −2.8 to +4.0 |
| Michigan, 2016–2022 | Certificate prevalence | −2.3 | −0.6 (−3.2 to +2.0) | −6.1 to +5.2 |

All nine observed changes lay inside their predicted ranges. The ranges are wide, because seven or eight yearly counts fix a trend poorly. For the Texas ratio the range runs from −7.4% to +0.3% a year. The check can therefore show only a large error in a trend.

- **Registry prevalence was close to flat in all three states.** The observed changes run from −0.1% to +0.3% a year and the fitted changes from +0.5% to +0.7%. Each observed change lies inside the fitted interval.
- **The fitted ratio falls in all three states, though Michigan's interval includes no change.** The design note records that the Texas registry ratio fell from 0.27 in 2016 to 0.19 in 2023. The fitted ratio for Texas fell from 0.285 to 0.220.
- **The fit uses more years than the registry series.** The fit uses certificate counts to 2024, and the registry series end in 2022 or 2023. In each state the fitted change in certificate prevalence is closer to the observed change over 2016–2024 than to the change over the registry's years. The model also draws each state's trend toward a shared value. In New York, certificate prevalence changed by −0.3% a year over 2016–2022 and by −2.6% over 2016–2024. The fit gives −2.0%. In Texas the figures are −4.9% to 2023 and −4.0% to 2024, against a fitted −3.0%. In Michigan they are −2.3% to 2022 and −0.5% to 2024, against a fitted −0.6%.

The design note says that checks 6, 7 and 8 matter most. Check 8 found no conflict between the fit and the registries. It could not have found a small one. Three registries, with most of their years inside fitted windows, give little independent evidence on the ratio's trend.

## Other releases

The main fit reads the 2019 and 2026 NBDPN releases. This check predicts the totals of two releases between them, from the same fit as check 8. The 2022 release mostly covers 2014–2018 and the 2024 release mostly covers 2016–2020. Each prediction uses the programme type that the profiles record for that release.

The check predicted 61 totals. Of these, 59 come from 33 programmes in the fit and two come from programmes outside it. Eleven other totals were left out. Four are for areas that are not states. Four are from programmes outside the fit that are not statewide in the 2024 release. Three are from programmes outside the fit in the 2022 release, which has no statewide status. Its periods start before 2016, the first year of state births in the repository.

Most of these totals share cases with the fit. A typical total shares four of its five years with fitted windows of the same programme. If no count had been revised and no method had changed, coverage should be above 89%.

| Group | Programmes | Totals | Inside the 89% interval | Mean log error | Mean absolute log error |
| --- | --- | --- | --- | --- | --- |
| Programmes in the fit | 33 | 59 | 50 (85%) | −0.019 | 0.107 |
| Two fitted windows | 23 | 42 | 39 (93%) | −0.027 | 0.071 |
| One fitted window | 10 | 17 | 11 (65%) | +0.002 | 0.195 |
| Same recorded definition as the fitted window | 30 | 50 | 44 (88%) | −0.008 | 0.090 |
| Different recorded definition | 7 | 9 | 6 (67%) | −0.079 | 0.201 |
| 2022 release | 29 | 29 | 24 (83%) | −0.014 | 0.130 |
| 2024 release, programmes in the fit | 30 | 30 | 26 (87%) | −0.024 | 0.085 |
| Programmes outside the fit | 2 | 2 | 1 | +0.866 | 1.070 |

The two rows for the recorded definition cover programmes in the fit. A programme can appear in both, once for each release.

### Programmes with two fitted windows agree with the fit

A programme has two fitted windows when the 2019 and 2026 releases both hold a total for it and record the same definition. For these 23 programmes, 39 of 42 totals lay inside their intervals. The typical error was 7%. The totals between the two fitted windows are close to the straight line that the model draws between them.

The three misses were Ohio in 2014–2018, Wisconsin in 2015–2018 and Rhode Island in 2016–2020. Ohio reported 19.0 per 10,000 in 2014–2018, against 14.5 in 2012–2016 and 13.8 in 2018–2022. The profile for the 2022 release records a different case-finding method for Ohio.

### Programmes with one fitted window do not

Ten programmes have one fitted window. For nine of them the main fit drops the earlier window, because the profiles record a changed definition. Virginia has no total in the 2019 release. For these ten, 11 of 17 totals lay inside their intervals, and the typical error was 20%.

| State | Period | Observed per 10,000 | Predicted per 10,000 (89% interval) | Fitted window, 2018–2022 |
| --- | --- | --- | --- | --- |
| Colorado | 2014–2018 | 21.5 | 12.2 (9.7 to 15.0) | 13.6 |
| Colorado | 2016–2020 | 19.0 | 13.8 (11.6 to 16.2) | 13.6 |
| Kansas | 2014–2018 | 11.6 | 17.4 (13.6 to 21.7) | 16.3 |
| Kansas | 2016–2020 | 12.7 | 15.6 (12.8 to 18.6) | 16.3 |
| Michigan | 2016–2020 | 18.7 | 14.6 (12.5 to 16.9) | 15.1 |
| Mississippi | 2014–2018 | 8.3 | 17.1 (14.0 to 20.4) | 18.8 |

In each of these four states the reported prevalence moved by a large step between releases. Mississippi reported 8.3 per 10,000 for 2014–2018 and 18.8 for 2018–2022. Colorado reported 19.0 for 2016–2020 and 13.6 for 2018–2022, though the two periods share three years. Steps of this size over so few years are unlikely to be changes in prevalence alone. They point to revised counts or changed methods, as the design note expected.

Two readings follow, and neither has been tested.

- The rule that drops the earlier window of these programmes has support. A straight line through both windows would have read a change of method as a trend in prevalence.
- The scenario that keeps those windows relies on the programme-type terms to absorb the change. For Colorado in 2014–2018 the prediction used the type recorded for that release and was still 43% below the count. The recorded types do not capture these steps.

### Programmes outside the fit

Nevada and New Hampshire have no window in the main fit. Both are statewide in the 2024 release, by the rule of surveillance births within 5% of certificate births. Their totals are held out in full. Nevada reported 268 cases in 2016–2020, inside the interval of 147 to 308. New Hampshire reported 8 cases in 2018–2020, against an interval of 35 to 80. That is 2.2 per 10,000, far below every other total in these checks. A count that low may mean that the programme found few of its cases in those years. Two totals are too few to add to check 7.

## Scenarios

Check 12 refits the model under changed rules. A scenario changes one rule or one part of the model. The fits are set side by side and each is compared with the main fit. Their draws are never pooled. A scenario shows how far a result depends on a choice. It does not show which choice is right.

| Scenario | Change from the main fit | Programmes | Windows |
| --- | --- | --- | --- |
| `main` | None | 36 | 61 |
| `stated-outcomes` | Keeps only the windows whose source states the outcomes counted | 7 | 7 |
| `without-ma` | Leaves out the windows of Massachusetts | 35 | 59 |
| `without-fl` | Leaves out the windows of Florida | 35 | 59 |
| `without-wi` | Leaves out the windows of Wisconsin | 35 | 59 |
| `without-ma-fl-wi` | Leaves out the windows of all three | 33 | 55 |
| `with-california` | Adds California's programme, which covers part of the state | 37 | 63 |
| `keep-changed-definitions` | Keeps the earlier window of the nine programmes whose recorded definition changed | 36 | 70 |
| `normal-approximation` | Gives the surveillance totals of the main fit a normal distribution | 36 | 61 |
| `overlapping-windows` | Adds 50 totals from the 2022 and 2024 releases, with a correlation for shared years | 36 | 111 |

A state whose windows are left out keeps its certificate counts. The design note lists the three states together, so the run has each alone and all three at once. The design names `keep-changed-definitions` in its rules for windows, not in check 12. `normal-approximation` is not in the design. It separates the effect of the normal distribution from the effect of the added totals.

The design also lists other values of `f`, the false-positive rate of the certificate checkbox. Stage 1 has no such term, so that scenario waits for stage 2.

### Windows that share years

The 2022 and 2024 releases mostly cover 2014–2018 and 2016–2020. Those periods share years with the two windows of the main fit, so the totals count some of the same cases. The count model treats every total as independent. It would use the shared cases twice.

The last two scenarios therefore give each surveillance total a normal distribution with the mean and variance of the count model. Two totals of one programme are correlated by the number of years they share, divided by the geometric mean of their lengths. Two five-year totals that start two years apart correlate at 0.6. Certificate counts keep the count model. The smallest total in these fits is 27 cases, so the normal distribution is rough for the smallest programmes.

An added total enters by the rules of the main fit. Its programme must be in the fit and its recorded definition must match the 2026 release. That adds 50 totals and leaves out nine with a different recorded definition. Of the 111 totals, 102 share years with another total.

A slow test simulates one count for each programme and year and sums the counts into these 111 windows. It fits this model to them and checks that the fit recovers the known values. The test passed.

### Results side by side

| Scenario | National ratio, 2016 | National ratio, 2024 | Change in the national ratio, % a year | Typical surveillance prevalence per 10,000 | Extra spread of surveillance counts |
| --- | --- | --- | --- | --- | --- |
| `main` | 0.352 (0.299 to 0.411) | 0.311 (0.263 to 0.364) | −1.53 (−2.34 to −0.72) | 16.3 (13.8 to 19.1) | 0.055 (0.022 to 0.087) |
| `stated-outcomes` | 0.344 (0.225 to 0.491) | 0.325 (0.215 to 0.470) | −0.68 (−4.70 to +3.57) | 17.3 (11.7 to 24.2) | 0.114 (0.012 to 0.244) |
| `without-ma` | 0.370 (0.321 to 0.423) | 0.334 (0.289 to 0.382) | −1.28 (−1.98 to −0.58) | 15.3 (13.3 to 17.7) | 0.025 (0.002 to 0.054) |
| `without-fl` | 0.357 (0.302 to 0.418) | 0.313 (0.264 to 0.367) | −1.63 (−2.48 to −0.79) | 16.3 (13.7 to 19.2) | 0.055 (0.016 to 0.089) |
| `without-wi` | 0.350 (0.297 to 0.408) | 0.309 (0.262 to 0.362) | −1.52 (−2.32 to −0.69) | 16.4 (13.8 to 19.3) | 0.059 (0.027 to 0.090) |
| `without-ma-fl-wi` | 0.370 (0.322 to 0.422) | 0.333 (0.289 to 0.380) | −1.33 (−2.08 to −0.57) | 15.5 (13.4 to 17.7) | 0.028 (0.003 to 0.060) |
| `with-california` | 0.344 (0.294 to 0.399) | 0.305 (0.260 to 0.354) | −1.51 (−2.28 to −0.74) | 16.5 (13.9 to 19.2) | 0.053 (0.020 to 0.084) |
| `keep-changed-definitions` | 0.353 (0.301 to 0.410) | 0.314 (0.266 to 0.366) | −1.46 (−2.37 to −0.54) | 16.3 (13.8 to 19.1) | 0.094 (0.062 to 0.128) |
| `normal-approximation` | 0.353 (0.298 to 0.413) | 0.311 (0.262 to 0.365) | −1.55 (−2.34 to −0.74) | 16.3 (13.7 to 19.2) | 0.054 (0.020 to 0.085) |
| `overlapping-windows` | 0.356 (0.301 to 0.415) | 0.313 (0.263 to 0.368) | −1.57 (−2.57 to −0.58) | 16.2 (13.7 to 19.1) | 0.103 (0.085 to 0.123) |

Each value is a posterior mean with its 89% interval. The national ratio weights states by births. Typical surveillance prevalence is the median state's prevalence in 2020 for the reference programme type. The extra spread is the spread of surveillance counts beyond Poisson, as a coefficient of variation. The row for `stated-outcomes` comes from its rerun.

### Nine fits agree on the national ratio and its fall

Leave `stated-outcomes` aside. Across the other nine fits the national ratio runs from 0.344 to 0.370 in 2016 and from 0.305 to 0.334 in 2024. The fall runs from 1.3% to 1.6% a year. Every interval for the fall excludes zero. The upper limits run from −0.8% to −0.5%.

The fall in the ratio that check 6 favoured does not hinge on any one of these choices. The nine fits are not nine tests. They share the certificate counts and most of the surveillance counts.

### Massachusetts sets the scale of the reference programme type

Without Massachusetts the national ratio is 5% higher in 2016 and 7% higher in 2024. Typical surveillance prevalence falls from 16.3 to 15.3 per 10,000. The spread of log prevalence across states falls from 0.205 to 0.160, below the main fit's interval of 0.164 to 0.254. The extra spread of surveillance counts falls from 0.055 to 0.025.

The change reaches every state. For the 35 other states with a programme, the ratio rises by a median of 6%. Yet the ratio of each of those states against its own programme type moves by a median of 0.7% and by 3.6% at most. A state's own surveillance counts still fix that ratio. What moves is the conversion from each programme type to the reference type.

The headline ratio is stated against the reference type, an active programme that counts live births and fetal deaths. Massachusetts is an active programme that counts terminations. It reported 34.3 cases per 10,000 in 2018–2022, far above the other active programmes. With Massachusetts in the fit, the relative counts for the other kinds of case finding are 0.96 for mixed, 0.83 for passive with confirmation and 0.93 for passive without. Without it they are 1.02, 0.87 and 0.98. One programme moves the reference scale, and with it the headline ratio, by about 6%.

Florida alone moves the national ratio by 1.4% at most and Wisconsin alone by 0.7%. Leaving out all three gives nearly the same result as leaving out Massachusetts.

### A state's own ratio rests on its own windows

| State | Ratio in the main fit | Ratio without its windows | Surveillance prevalence per 10,000, with and without |
| --- | --- | --- | --- |
| Massachusetts | 0.201 (0.163 to 0.244) | 0.408 (0.301 to 0.535) | 31.7 and 15.7 |
| Florida | 0.153 (0.121 to 0.191) | 0.193 (0.132 to 0.270) | 17.2 and 14.0 |
| Wisconsin | 0.736 (0.580 to 0.916) | 0.517 (0.360 to 0.705) | 12.5 and 18.3 |

The ratios are for 2020, from the scenario that leaves out one state. Without its windows a state has only certificate counts. The model then splits the state's certificate prevalence between surveillance prevalence and the ratio, using the spreads across the other states. Most of the state's difference from a typical state goes into the ratio. The ratio for Massachusetts doubles.

For Massachusetts and Wisconsin the main fit's ratio lies outside the interval of the fit without the windows. Check 7 found the same from the other side. The surveillance counts of those two states lay outside their predictive intervals.

The 15 states with no fitted programme are always in this position. Their ratios rest on the assumption that they resemble the states with a programme. The design named these three states. They are not a sample, so they do not measure a typical error.

### Seven programmes with stated outcomes fix little

For 54 of the 61 windows, the profiles take the outcomes counted from the NBDPN directory and not from the programme's own statement. This scenario keeps the other seven: Arizona, Florida, Illinois, Maine, Massachusetts, Rhode Island and Texas, each for 2018–2022. No programme keeps two windows, so the surveillance counts hold no information on change over time.

The fit was hard to sample. At a target acceptance of 0.99 it had one divergence and failed numerical validation. A trial at 0.995 had eight divergences, and its outputs are not retained. A rerun at 0.999 had none and passed, with an R-hat of 1.005 and an effective sample size of 1,235. The results here come from the rerun. The first run gave a fall in the national ratio of 0.65% a year and the rerun gave 0.68%. Treat a fit that needs this setting as fragile.

- The national ratio is 0.344 (0.225 to 0.491) in 2016 and 0.325 (0.215 to 0.470) in 2024. The means are close to the main fit's. The intervals are about two and a half times as wide on the log scale.
- The change in the national ratio is −0.7% a year (−4.7% to +3.6%). The interval includes no change. It is five times as wide as the main fit's.
- The relative count for programmes that count terminations is 1.40 (0.95 to 1.95), against 0.95 (0.81 to 1.11) in the main fit.
- Six state ratios lie outside the main fit's intervals: Massachusetts, Michigan, Mississippi, New Jersey, Texas and Wisconsin. Massachusetts and Texas keep their 2018–2022 windows. They are the two active programmes that count terminations among the seven. Their ratios rise by 41% and 33% as that relative count rises.

Stage 1 cannot rest on stated definitions alone. Seven programmes of five programme types do not fix the programme-type terms, and they hold no information on change. The scenario does not show that the directory's records are right. It shows that the results depend on them.

### California lowers the national ratio by 2%

California's programme covers part of the state. It reported 317,824 live births for 2012–2016 and 632,916 for 2018–2022. The second figure is 29% of the state's certificate births in those years. With the programme in the fit, California's ratio in 2020 is 0.211 (0.175 to 0.251). In the main fit, where California has no programme, it is 0.252 (0.175 to 0.351). California holds 12% of births, and the national ratio falls by 2.1% to 2.3%. No other state's ratio moves by more than 1.8%.

The scenario assumes that prevalence in the covered counties equals the state's. The programme's live births doubled between the two windows, so the two totals may describe different areas. Neither point has been tested.

### Changed definitions and other releases add spread, not precision

`keep-changed-definitions` adds nine earlier windows. The national ratio stays within 1% of the main fit. The extra spread of surveillance counts rises from 0.055 to 0.094 (0.062 to 0.128), above the main fit's interval of 0.022 to 0.087. The ratios of the nine states move by a median of 7%. Colorado's falls by 21% and Kansas's rises by 23%. No state's mean leaves the main fit's interval.

`overlapping-windows` adds 50 totals. Compare it with `normal-approximation`, which has the same distribution and the main windows. The extra spread rises from 0.054 to 0.103 (0.085 to 0.123). The national ratio is 0.7% to 1.0% higher than in the main fit. The interval for its fall is wider, not narrower: −2.6% to −0.6% a year against −2.3% to −0.7%. For the 30 states with added totals, the interval for the state's ratio is 3% wider at the median on the log scale. Colorado's ratio falls by 17% and Mississippi's rises by 18%.

Both scenarios add counts, and neither narrows the results. The model reads the added counts as noisier than the main windows. Check 9 found that totals from other releases lay further from the fit than their intervals allow, most of all in Colorado, Kansas, Michigan and Mississippi. On this evidence the main fit loses little by using two releases and dropping windows with a changed definition.

Once the other releases are in a fit, check 9 no longer tests that fit.

### The normal approximation changes little

`normal-approximation` uses the main windows. All 16 shared quantities have means inside the main fit's intervals. The national ratio differs by under 0.2% and no state's ratio by more than 1.3%. The differences between `overlapping-windows` and the main fit therefore come from the added totals and their correlation, not from the normal distribution.

## Maternal age and race

Check 10 belongs to stage 2. The design asks stage 2 to predict counts for mothers under 35 and for mothers 35 or over from each state's maternal ages. It also asks for the ratio for Black mothers against White mothers within states, beside the December estimate of 0.81. Stage 1 has one prevalence and one ratio for each state and year, with no term for maternal age or race. This section records the part of the check that stage 1 allows. It asks whether one prevalence and one ratio per state also describe the groups within a state.

Nothing is withheld. The counts by group come from the tables that give the fitted totals, and the check uses a fit of every count. A state's own level cancels when its cases are split between two groups. The fit therefore enters in two places only. It supplies the extra spread of the counts, and its prevalence is compared with maternal ages.

### The counts by group

Both releases in the fit print cases and live births for mothers under 35 and for mothers 35 or over. All 61 fitted windows have these counts. The check leaves out New York and Virginia in 2018–2022, where the live births of the two age groups sum to 29% and 82% of the window's live births. Both are recorded errors in the source. That leaves 59 windows from 35 programmes.

Some cases have no stated age. In seven windows the two age groups hold under 95% of the window's cases, and for Maryland in 2018–2022 they hold 73%. Alaska's table for 2012–2015 prints 66 cases by age against a total of 56, which is a recorded disagreement in the source. The check predicts the split among the cases with a stated age.

The later release prints cases and live births for non-Hispanic Black and non-Hispanic White mothers. CDC WONDER gives certificate counts for the same two groups in each state, pooled over 2016–2024. Of the 36 programmes, 32 have all four counts. Alaska and Utah have a hidden surveillance count for Black mothers. Oregon has a hidden certificate count for Black mothers, and Vermont for White mothers.

### One shared rate ratio does not describe the split by age

The rate ratio is the surveillance rate for mothers 35 or over divided by the rate for mothers under 35. Pooled over the 59 windows it is 5.1. For each window the check takes the rate ratio pooled over the other states' windows. With the window's live births in each age group, that gives the share of its cases expected among mothers 35 or over. The interval allows for chance in both counts. It also gives each age group the extra spread that the fit gives a window total. Spread that acts on both age groups alike would cancel in the split, so the interval errs on the wide side.

The 89% interval held 41 of 59 observed shares (69%): 16 of 25 in the earlier release and 25 of 34 in the later one. Eight shares lay above their interval and ten below. Each window's own rate ratio ran from 2.4 to 7.6, with the middle half between 4.6 and 5.9.

| Programme type | Windows | Pooled rate ratio | Shares inside the interval |
| --- | --- | --- | --- |
| Counts terminations | 22 | 5.9 | 68% |
| Counts fetal deaths but not terminations | 27 | 4.5 | 70% |
| Counts live births only | 10 | 4.9 | 70% |
| Active case finding | 18 | 5.9 | 67% |
| Mixed case finding | 12 | 4.7 | 75% |
| Passive case finding with confirmation | 18 | 4.8 | 67% |
| Passive case finding without confirmation | 11 | 4.3 | 73% |

Six of the eight shares above their interval come from programmes that count terminations. Nine of the ten below come from programmes that do not. This pattern was seen after the run, so it is exploratory. It is what would follow if terminations after a prenatal diagnosis were more common among older mothers. The check does not test that.

A model of counts by age therefore needs more than one shared rate ratio. In stage 2, the difference between age groups would have to depend on the outcomes that a programme counts.

### Maternal ages do not help to predict a programme's total

If one rate ratio held everywhere, a programme with more births to older mothers would count more cases per birth. The share of live births to mothers 35 or over runs from 9% to 28% across the windows. The age-expected rate of a window is the rate that its maternal ages imply under the pooled rate ratio, relative to the other states. It runs from 0.82 to 1.27.

Two reference predictions of each window's total use no model. The first is the pooled rate of the other states' windows, as in check 7. The second multiplies that rate by the age-expected rate. The mean absolute log error was 0.165 for the first and 0.180 for the second. The second was closer for 23 of the 59 windows. For the 18 windows of programmes with active case finding it was closer on average, at 0.12 against 0.17. For each other kind of case finding it was further off. That split is also exploratory.

The fit's prevalence does not follow maternal ages either. This comparison takes the latest usable window of each of the 35 programmes. It sets the fit's prevalence for the reference programme type against the window's age-expected rate. A slope of one would mean that prevalence moves in step with maternal ages.

| Measure across the 35 programmes | Value | 89% interval |
| --- | --- | --- |
| Slope of log prevalence on the log age-expected rate | 0.13 | −0.07 to 0.33 |
| Correlation of the two | 0.06 | −0.03 to 0.16 |
| Spread of log prevalence | 0.20 | 0.18 to 0.23 |
| Spread after dividing prevalence by the age-expected rate | 0.22 | 0.19 to 0.24 |
| Spread of the log age-expected rate | 0.10 | |

Spread is the standard deviation across programmes. Counted prevalence varies about twice as much between programmes as their maternal ages imply, and the two are close to unrelated. Dividing by the age-expected rate does not reduce the spread.

Stage 2 sets a state's expected prevalence from its maternal ages and Morris rates, the published rates of Down syndrome by single year of maternal age. In these counts, differences between programmes do not follow maternal ages. Stage 2 would have to explain them through its terms for prenatal reduction and case finding, which rest on priors. This comparison uses two age groups and a pooled rate ratio, not Morris rates, so it is a rough guide.

### One ratio per state does not hold for Black and White mothers

Stage 1 gives a state one ratio of certificate prevalence to surveillance prevalence. If that ratio held for every group, a group's certificate cases would be its certificate births, times its surveillance rate, times the state's ratio. The state's ratio cancels when the cases are split between two groups. So the split of a state's certificate cases between Black and White mothers follows from their births and their surveillance rates. The check predicts that split. The interval allows for chance in the surveillance counts and in the certificate counts, and for the extra spread that the fit gives certificate counts.

In the 32 states, certificates recorded 1,728 cases for Black mothers and 7,097 for White mothers in 2016–2024. One ratio per state predicts 2,013 and 6,812. Observed over predicted is 0.86 for Black mothers and 1.04 for White mothers. The first divided by the second is 0.82. This is the ratio for Black mothers relative to the ratio for White mothers, pooled over states.

| Measure | Value |
| --- | --- |
| Ratio for Black mothers relative to White mothers, pooled | 0.82 |
| Range of that value under one ratio per state, 89% | 0.95 to 1.06 |
| Median of the 32 state values | 0.83 |
| States with a value below one | 23 of 32 |
| States whose split lay inside its 89% interval | 22 of 32 (69%) |
| December estimate, with its 95% interval | 0.81 (0.72 to 0.91) |

All ten states outside their interval had fewer cases for Black mothers than predicted. They are Florida, Georgia, Kentucky, Massachusetts, Michigan, Minnesota, Mississippi, Missouri, New York and Tennessee. The state values run from 0.36 in Mississippi to 1.39 in Iowa. Nine states have fewer than 20 certificate cases for Black mothers, so a single state's value is imprecise.

The pooled value agrees with the December estimate. That is expected, because both use the same surveillance table and the same certificate extract. The [December note](20261211-surveillance-recording-evidence.md) fitted a Poisson model with a term for each state. This check reaches the same value from the split within each state. It adds the range that one ratio per state would give.

The ratio compares certificate prevalence with surveillance prevalence. A lower ratio for Black mothers can come from the certificate, from the programmes' case finding or from the outcomes that programmes count. The check cannot tell these apart. It does show that stage 1's ratio for a state is an average over groups that differ.

## Linked studies

Check 11 sets the fit beside two studies that linked birth certificates to the cases a surveillance programme held. Each study gives the share of live-born cases that the certificate recorded. Each also gives the share of certificate entries that were cases, called the positive predictive value. The figures come from the [August note](20260804-salemi-boulet-study-area-transport.md). That note records that the Florida figures come from an earlier extraction, which the public abstract does not confirm.

The fit's ratio counts every certificate entry, right or wrong. The matching quantity from a study is the number of certificate entries for each live-born case. That is the recorded share divided by the positive predictive value. The studies counted live-born cases. This note takes a programme that counts live births only, with active case finding, as the closest programme type in the fit. The table also gives the ratio against the state's own programme type. Georgia's programme counts fetal deaths, with mixed case finding. Florida's counts live births only, with passive case finding and confirmation.

| | Boulet 2011 | Salemi 2017 |
| --- | --- | --- |
| Area and births | Metropolitan Atlanta, 1995–2005 | Florida, 2007–2011 |
| Certificate revision | 1989 | 2003 |
| Cases recorded on the certificate | 113 of 625 (18.1%) | 364 of 1,478 (24.6%) |
| Positive predictive value | 97.4% | 87.3% |
| Certificate entries for each case | 0.19 | 0.28 |
| Fitted ratio in 2016, live births with active case finding | 0.31 (0.23 to 0.40) | 0.15 (0.12 to 0.19) |
| Fitted ratio in 2016, the state's own programme type | 0.30 (0.25 to 0.34) | 0.18 (0.15 to 0.21) |
| Fitted ratio in 2024, live births with active case finding | 0.28 (0.21 to 0.36) | 0.18 (0.14 to 0.23) |
| Fitted change in the ratio, 2016 to 2024 | −1.3% a year (−3.8% to +1.2%) | +2.7% a year (−0.2% to +5.8%) |
| Years from the middle of the study to 2016 | 16 | 7 |
| Steady change that would join the study to the 2016 ratio | +3.2% a year | −8.7% a year |

The fitted values are means with 89% intervals. The last row uses the ratio for live births with active case finding.

Both study values lie within the range of the fit's state ratios for 2016. For live births with active case finding, those run from 0.13 to 0.85 across the 51 states, with a median of 0.42. Two states lie below the Atlanta value and eight below the Florida value.

Neither study value lies inside the interval for its own state. The Atlanta value is below Georgia's fitted ratio. The study covers metropolitan Atlanta under the 1989 certificate. The fit covers the whole state under the 2003 certificate, 16 years later. A rise of about 3% a year would join them. Georgia's fitted change within 2016–2024 does not point to a rise.

The Florida value is above Florida's fitted ratio. Florida's certificate prevalence was 1.9 to 2.8 per 10,000 births in each year from 2016 to 2022. It was 3.8 in 2023 and 3.6 in 2024. The August note gives 3.7 for the study's births. Surveillance prevalence differed little: the August note gives 13.2 per 10,000 for the study, and the fitted window for 2018–2022 has 12.9. So Florida's certificate prevalence was lower in 2016–2022 than in the study's years, and near the study's level again in 2023 and 2024. A straight-line trend in the log ratio cannot describe a fall followed by a rise.

The studies cover earlier years, so the comparison tests plausibility only. The study values are of the same size as the fit's ratios for states. That is the most this check can show. The studies do not confirm the fit for Georgia or Florida, and the fit does not contradict them.

## What the results mean under the design note's rules

The design note says that checks 6, 7 and 8 matter most, and it gives two rules.

- **If check 7 fails, do not extend results to the country.** Coverage was 90% against a stated 89%, so the check did not fail. Under the rule, stage 1 results can extend to states without a programme. The reference comparison limits what that means. For those states the model supplies a typical prevalence with a wide interval, not a value specific to the state. The check also cannot test whether states without a programme differ from states with one.
- **If check 6 favours a trend, report the DSP009 drift scenarios beside the constant-recording fits.** The log score favours the trend by 1.9 standard errors, on the strength of five states. The published national totals fall short of both models. Together these give modest evidence that certificate prevalence fell after 2020 by more than a constant ratio allows. Under the rule, the drift scenarios belong beside the constant-recording fits. A ratio trend alone does not show that recording changed.

The design note gives no rule for checks 8 and 9. Check 8 found no conflict between the fit and the registries, on little independent evidence. Check 9 supports the rule that drops the earlier window of a programme whose recorded definition changed.

The design note gives no rule for checks 10 and 11 either. Check 10 was written for stage 2. Its stage 1 form bears on how stage 2 is built.

- The rate ratio between age groups differs with the outcomes that a programme counts. Stage 2 cannot use one age pattern for every programme.
- Differences in counted prevalence between programmes do not follow maternal ages. In stage 2 they would fall to the terms for prenatal reduction and case finding, which rest on priors.
- The ratio is lower for Black mothers than for White mothers within states. A state's ratio is an average over groups. It can change with the mix of mothers while no group's ratio changes.

Check 11 found study values of the same size as the fit's ratios. It gives no ground to change the model.

Check 12 has one rule: report scenarios side by side and do not pool their draws. The scenarios support four readings.

- Report the national ratio with and without Massachusetts. One programme moves it by 5% to 7%.
- The scale of the ratio depends on the reference programme type, which the design note lists as an open decision. Without Massachusetts, each state's ratio against its own programme type barely moved. That ratio may be the steadier quantity to report.
- Keep the two releases of the main fit and the rule on changed definitions. The added counts raised the spread and did not narrow the results.
- Do not fit stage 1 from stated definitions alone. The results depend on the outcomes that the directory records, so those records need a check against each programme's own account.

The design note set no pass marks before the runs. Treat these readings as proposals for review.

The results also raise six points to follow up. None has been tested.

- A straight-line trend may not suit a fall that came mostly between 2020 and 2021. A scenario with a step in the ratio would test this. Florida is a second case: its certificate prevalence was low from 2016 to 2022 and rose in 2023.
- The model links a state's certificate prevalence to its surveillance prevalence by treating prevalence and the ratio as independent. The withheld counts gave that link no support. A scenario that lets the two state terms correlate would test it.
- New Mexico's zero count in 2024 needs a check against CDC WONDER.
- The steps in Colorado, Kansas, Michigan and Mississippi need a check against each programme's own account of its methods. The design note records that for six of the nine programmes with a dropped window, the profiles in both releases come from the directory.
- The profiles record the New York registry and its release totals as counting different outcomes, yet their counts nearly match. The New York profile needs review.
- The form of check 10 in the design needs births by state, year and single year of maternal age, and certificate counts by state and maternal age. The repository holds neither.

## Status of the design note's checks

| Check | Status on 18 December 2026 |
| --- | --- |
| 1. Numerical validation | Run on every fit. Every fit used for results passed. |
| 2. Prior predictive checks | The fit script writes prior ranges beside the observed ranges. This note does not review them. |
| 3. Simulation recovery | A slow test fits counts simulated from known values on the real design and recovers them. Ranks and interval coverage over many simulations are not built. |
| 4. State-year counts | In-sample result above. |
| 5. National totals | In-sample result above. |
| 6. Forward in time | Recorded here. |
| 7. Leave one state out | Recorded here. |
| 8. Annual registries | Recorded here. |
| 9. Other releases | Recorded here. |
| 10. Strata | Recorded here in the form that stage 1 allows. The form in the design waits for stage 2 and for counts that the repository does not hold. |
| 11. Linked studies | Recorded here. |
| 12. Scenarios | Recorded here for stage 1. The scenario for `f` waits for stage 2. |

## Limits

- The checks ran with one seed and one set of priors. The reference programme type and the other working defaults are open decisions in the design note.
- The leave-one-state-out check uses states with a programme to stand in for states without one. If the two groups differ, the check cannot show it.
- The 61 windows come from 36 states. With so few independent units, coverage of 90% is an imprecise estimate.
- The forward fits use five years of certificate counts. Their releases, programmes and windows differ from the main fit's. The result bears on the form of the model, not on the main fit's estimates.
- The standard error of the log score difference assumes that the sum over states is roughly normal. Five states dominate the sum, so the approximation is rough.
- A hidden count enters the scores only through the chance of a count from 1 to 9.
- The log score of a count far outside its interval is unstable between runs. For Massachusetts in 2018–2022 it was −25, −39 and −18 in three runs. This note therefore gives no summed log score for the leave-one-state-out check.
- Checks 8 and 9 are not independent of the fit. The registries and the other releases come from programmes whose totals are in the fit, and most of their years lie inside a fitted window. Agreement is weak evidence. Only a large error is informative.
- Check 8 rests on three registries. Their definitions differ from one another and from the release totals.
- The split of check 9 by number of fitted windows was chosen after seeing the misses, so it is exploratory.
- The scenarios change one rule at a time. They do not cover the reference programme type, the window weights, a Poisson model or other priors. The fit script has options for the first three.
- A scenario mean inside the main fit's interval is a description, not a test. The fits share most of their counts.
- The correlation for shared years assumes that two releases print the same cases for a year they share. A release that revises its counts breaks that assumption. The normal distribution is also rough for the smallest totals.
- Check 10 is not the check in the design. It uses two age groups and a pooled rate ratio in place of Morris rates by single year of age, and it has no certificate counts by maternal age. Its counts come from the tables that give the fitted totals, so nothing is held out.
- The intervals of check 10 rest on stated choices. The age interval gives each age group the fit's extra spread. The race interval treats chance in a group's surveillance count as the only doubt about its surveillance rate.
- Cases with no stated age or race are left out of the splits. If one group's cases are more often unstated, the split is biased. In Massachusetts the race and ethnicity groups hold 416 of the window's 1,174 cases.
- The December estimate and the race part of check 10 use the same counts. Their agreement is not independent evidence.
- Check 11 compares different places, years and certificate revisions, and the Atlanta study covers part of Georgia. The comparison also depends on which programme type stands for a linked study.
- Numerical validation does not establish the model's assumptions. The model describes states, not births, and it does not validate the `ds_pred_missing*` flags.

## Reproduction and outputs

Run from the repository root. The inputs are tracked, so the runs need no database or download:

```bash
uv run python scripts/fit_state_ratio_model.py
```

```bash
uv run python scripts/check_state_ratio_heldout.py --check leave-one-state-out forward --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/check_state_ratio_heldout.py --check registries other-releases --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/fit_state_ratio_scenarios.py --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/fit_state_ratio_scenarios.py --scenario stated-outcomes --draws 4000 --tune 2000 --target-accept 0.999
```

```bash
uv run python scripts/check_state_ratio_heldout.py --check strata linked-studies --draws 4000 --tune 2000 --target-accept 0.99
```

The fit took under a minute, the held-out checks took 19 minutes and checks 8 and 9 took under a minute. The ten scenario fits took six minutes and the rerun took two. Checks 10 and 11 took under a minute. Without `--check`, the held-out command runs all six checks. The scenario command returns a non-zero status when a fit fails numerical validation, as the first scenario run did.

The first two runs used uncommitted code on base revision `ecf3b11`. Each manifest records the hash of every input and source file. Those hashes match the files in commit `8037ad7`. A later fix changed only how the two scripts write file paths in a manifest on Windows. The run of checks 8 and 9 used uncommitted code on base revision `0172012`. That code added the two checks to the script and its two modules. It left the model and the predictions for checks 6 and 7 unchanged. The hashes in its manifest match the files in commit `b56199e`.

The two scenario runs used uncommitted code on base revision `b56199e`. That code added the scenario script and module, the rule that adds other releases and the normal distribution for surveillance totals. It left the count model unchanged: the main fit of the scenario run has the same R-hat and effective sample size as the fit for checks 8 and 9, to every digit written. The hashes in the two scenario manifests match the files in commit `39ad15d`.

The run of checks 10 and 11 used uncommitted code on base revision `39ad15d`. That code added the two checks to the script, a module for check 10 and the comparison for check 11. It left the model and the other checks unchanged: its fit has the same R-hat and effective sample size as the fit for checks 8 and 9, to every digit written. The hashes in its manifest match the files committed with this section.

Repeats of the fit and of shorter held-out runs gave identical tables while the compiled model stayed in the local compile cache. With an empty cache the model was compiled again and the draws differed, as they would with another seed. Expect small differences from the figures here on another machine.

The [retained outputs](data/20261218-state-ratio-heldout-checks/) are:

| Directory | Contents |
| --- | --- |
| `full_fit/` | Settings, numerical validation and manifest of the full fit, with `tables/fit_checks.csv`, `tables/hidden_totals.csv`, `tables/parameters.csv` and `tables/surveillance_fit.csv` |
| `heldout/` | Settings, status and manifest of the held-out run |
| `heldout/leave_one_state_out/` | `windows.csv` holds each withheld window beside its prediction, scores and reference prediction. `summary.csv` and `fits.csv` hold the scores by group and the validation of each fit. |
| `heldout/forward/` | `cells.csv` holds each withheld state-year count beside both models' predictions. `summary.csv`, `year_totals.csv`, `comparison.csv` and `fits.csv` hold the scores, the national totals, the log score difference and the validation of each fit. `windows.csv`, `excluded_totals.csv` and `rules.json` record the surveillance counts that the forward fits used. |
| `comparisons/` | Settings, status and manifest of the run of checks 8 and 9, with the validation of its fit in `full_fit/fits.csv` |
| `comparisons/registries/` | `years.csv` holds each registry count beside its prediction, and the observed ratio beside the fitted ratio. `trends.csv` holds the annual changes. `summary.csv` holds the scores by registry. `window_overlap.csv` holds the registry cases summed over each fitted window. |
| `comparisons/other_releases/` | `windows.csv` holds each total beside its prediction, with its overlap with the fit. `summary.csv` holds the scores by group. `excluded_totals.csv` lists the totals left out. |
| `scenarios/` | Settings, status and manifest of the scenario run. `scenarios.csv` holds each scenario's change, its counts and its numerical validation. `headline.csv` sets the main quantities side by side. `parameters.csv`, `national_ratio.csv` and `state_ratios.csv` hold each scenario's results beside the main fit's. `state_shifts.csv` summarises how far the state ratios move. `windows.csv` and `excluded_totals.csv` record the surveillance totals that each scenario used and left out. `ratio_by_programme_type.csv`, `surveillance_fit.csv` and `fit_checks.csv` hold each scenario's fit tables. |
| `scenarios_stated_outcomes_rerun/` | The same files for the rerun of `stated-outcomes` at a target acceptance of 0.999, with its own main fit |
| `strata_and_linked_studies/` | Settings, status and manifest of the run of checks 10 and 11, with the validation of its fit in `full_fit/fits.csv` |
| `strata_and_linked_studies/strata/` | `age_groups.csv` holds each fitted window beside its counts by age group, the predicted split and the two reference predictions. `age_summary.csv` holds the coverage, the rate ratios and the reference errors by group. `age_relation.csv` holds the comparison of the fit's prevalence with maternal ages. `race_groups.csv` holds each programme's counts for the two race groups beside the predicted split. `race_summary.csv` holds the pooled value beside the December estimate. |
| `strata_and_linked_studies/linked_studies/` | `studies.csv` holds each study beside the fit's ratio for its state, for three programme types |

The manifest of the full fit lists every file that the run wrote, including files not retained here. Figures that are not in a summary table are counts and sums over the rows of `windows.csv` and `cells.csv`. These include the list of misses, the width of the intervals and the log score difference by state. For checks 8 and 9 they include the first and last ratios, the counts in the middle half of their predictions, and the row for the 2024 release with programmes in the fit. For the scenarios they include the changes in each state's ratio against its own programme type, the widths of intervals and the percentage changes, all from `state_ratios.csv`, `national_ratio.csv` and `parameters.csv`. For check 10 they include the misses by programme type, the range of the rate ratios, the share of cases with a stated age and the states outside their interval, from `age_groups.csv` and `race_groups.csv`. The Massachusetts counts by race and ethnicity come from the tracked estimates file. National and state certificate prevalence, the certificate changes over other spans of years and California's births come from the tracked CDC WONDER files in `data/`. The prevalence of a fitted window comes from `full_fit/tables/surveillance_fit.csv`.
