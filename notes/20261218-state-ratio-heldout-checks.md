> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted draft by Claude Code (Fable 5.2).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

# Held-out checks of the stage 1 state ratio model

Results dated 19 December 2026, on the working defaults of `SSR001`. They come from one run of each of six checks, ten scenario fits and two runs of a simulation-based calibration. The checks and scenarios use the non-centred form of the state levels, which became the default after the calibration. Their results replace two earlier sets. Those of 18 December 2026 read a Minnesota total for part of the state as a state total. A repeat on 19 December used the centred form. [What changed](#what-changed-on-19-december-2026) gives both changes and their effects. No fit of this model has been reviewed. Do not report its estimates from this note.

## Summary

The [design note](20261217-state-surveillance-model-design.md) lists twelve checks for the state-level model. This note records checks 6 to 11, the stage 1 scenarios of check 12 and a simulation-based calibration for check 3. Checks 6 and 7 withhold counts from the fit and compare them with the model's predictions. Checks 8 and 9 fit every count and compare the fit with counts it did not read. Those counts come from programmes in the fit, so they are not independent of it. Check 10 belongs to stage 2. It runs here in the form that stage 1 allows, and asks whether one ratio per state also describes groups within a state. Check 11 sets the fit beside two studies of earlier years. Check 12 refits the model under changed rules and sets the fits side by side. Check 3 fits counts simulated from the priors and asks whether the fits recover the values that generated them. The [model inventory](../docs/models/README.md#state-ratio-model) describes the model, the checks and the scenarios.

- **Every fit of the real counts used for these results passed numerical validation.** That covers 36 leave-one-state-out fits, two forward fits, the full fit, the fit for checks 8 and 9, the fit for checks 10 and 11 and the scenario fits. The full fit passed only with more draws than the fit script kept by default at the time. Validation tests the sampler, not the model's assumptions.
- **Withheld surveillance counts fell inside the predictive interval at the stated rate.** The 89% interval held 54 of 60 withheld counts (90%). The intervals are wide. The upper limit is about twice the lower.
- **The predictions were no closer than a pooled rate.** The model's mean absolute log error was 0.185. A pooled rate from the other states gave 0.165. A state's certificate counts and programme type did not improve the prediction of its surveillance count.
- **Four states fell outside their intervals.** Massachusetts lay far above its prediction in both periods and Wisconsin lay below in both. Maryland and Mississippi each missed in 2018–2022.
- **A trend in the ratio predicted 2021–2024 certificate counts slightly better than a constant ratio.** The summed log score differed by 7.5 with a standard error of 3.9. Five states account for almost all of the difference.
- **Both models predicted more recorded cases in 2021–2024 than certificates held.** The predicted national totals were 5% to 8% above the published totals. National certificate prevalence was 5% lower in 2021–2024 than in 2016–2020.
- **The fit agrees with the annual registries, which is weak evidence.** All 22 yearly counts from the Texas, New York and Michigan registries lay inside their intervals. So did 21 of 22 observed ratios. The fit holds a release total from the same programme for 17 of the 22 years. The observed changes in the ratio lay inside ranges too wide to test a trend closely.
- **Totals from other releases often lie outside the fit's intervals where a programme has one fitted window.** For programmes with two fitted windows, 36 of 39 totals lay inside their intervals. For programmes with one, 13 of 19 did. Colorado, Kansas, Michigan and Mississippi hold six of the nine misses. The main fit already drops the earlier window of each of the four, because its recorded definition changed.
- **Nine of the ten scenario fits put the fall in the national ratio at 1.3% to 1.7% a year.** Each of those intervals excludes zero. The tenth fit keeps the seven programmes whose sources state the outcomes counted. Its interval runs from −4.7% to +3.5%.
- **Massachusetts moves the national ratio by 5% to 7%.** Without its windows the ratio is higher, because the conversion between programme types changes. Each other state's ratio against its own programme type moves by a median of 0.7%.
- **More surveillance counts did not narrow the results.** Windows with a changed definition and totals from other releases raised the extra spread of surveillance counts from about 0.055 to about 0.10. The intervals did not narrow.
- **One shared rate ratio did not describe how cases divide by maternal age.** The rate ratio is the surveillance rate for mothers 35 or over divided by the rate for mothers under 35. The 89% interval held 41 of 58 observed splits (71%). The pooled rate ratio was 5.9 for programmes that count terminations and 4.6 to 4.9 for the others.
- **Maternal ages did not help to predict a programme's count.** A pooled rate adjusted for a programme's maternal ages was no closer than the pooled rate alone. The fit's prevalence did not follow maternal ages across programmes.
- **One ratio per state did not hold for Black and White mothers.** In 32 states, the ratio for Black mothers was 0.82 of the ratio for White mothers. One ratio per state would give 0.95 to 1.06. The December estimate from the same counts was 0.81.
- **The two linked studies gave ratios of the same size as the fit's, but not close to the fit for their own states.** The Atlanta study gives 0.19 for births in 1995–2005, against 0.31 for Georgia in 2016. The Florida study gives 0.28 for births in 2007–2011, against 0.15 for Florida in 2016. The fitted values are for a programme that counts live births only, with active case finding. The studies cover earlier years, so they test plausibility only.
- **Where its fits pass validation, the model recovers the values that generated simulated counts.** In 200 simulations from the priors, the 89% intervals held 88% to 90% of the true state values. In the fits that passed, the ranks of the true values among the draws were as even as chance allows. Where fits failed, the ranks leaned one way.
- **The centred form of the state levels samples badly when states differ little.** Only 80 of 200 fits of simulated counts passed validation. A non-centred form passed 161 and never diverged. For the real counts the two forms give the same estimates. The non-centred form is now the default, and the checks and scenarios use it.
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

## What changed on 19 December 2026

Two changes on 19 December 2026 led to repeated runs. The first corrected the counts of the main fit. The second changed the form of the state levels, which leaves the model the same. The table sets the main results of the three sets of runs side by side. The outputs of the two earlier sets are at commits `13316aa` and `32be791` of pull request #159. These commits are not on the main branch, as the [reproduction section](#reproduction-and-outputs) explains.

| Result | 18 December 2026 | 19 December 2026, centred form | 19 December 2026, non-centred form |
| --- | --- | --- | --- |
| Windows in the main fit | 61 | 60 | 60 |
| National ratio, 2016 | 0.352 (0.299 to 0.411) | 0.357 (0.301 to 0.418) | 0.357 (0.303 to 0.417) |
| National ratio, 2024 | 0.311 (0.263 to 0.364) | 0.314 (0.265 to 0.368) | 0.314 (0.265 to 0.367) |
| Change in the national ratio, % a year | −1.53 (−2.34 to −0.72) | −1.59 (−2.38 to −0.77) | −1.59 (−2.41 to −0.76) |
| Typical surveillance prevalence per 10,000 | 16.3 (13.8 to 19.1) | 16.1 (13.5 to 19.0) | 16.1 (13.6 to 19.0) |
| Minnesota's ratio in 2020 | 0.430 (0.379 to 0.486) | 0.444 (0.384 to 0.510) | 0.444 (0.385 to 0.509) |
| Check 7, withheld counts inside the 89% interval | 55 of 61 | 54 of 60 | 54 of 60 |
| Check 6, log score difference and its standard error | 7.8 and 4.0 | 7.8 and 3.9 | 7.5 and 3.9 |
| Check 9, totals of fitted programmes inside the interval | 50 of 59 | 49 of 58 | 49 of 58 |
| Check 10, splits by maternal age inside the interval | 41 of 59 | 41 of 58 | 41 of 58 |
| Check 10, ratio for Black mothers relative to White mothers | 0.82 | 0.82 | 0.82 |

### Minnesota's earlier total

The results of 18 December 2026 came from a main fit with 61 surveillance windows. A review of the code found that one of them did not cover its state.

- **Minnesota's earlier total covers part of the state.** The 2019 NBDPN supplement gives Minnesota 210 cases among 121,372 live births for 2012–2016. That is 24,274 live births a year. The 2026 release gives 62,545 a year for 2018–2022, which is 96% of certificate births. Every Minnesota total up to the 2019 supplement has about 24,000 live births a year. From the 2022 release they have 63,000 to 66,000. The earlier fit read the 2012–2016 total as a state total, because it took a programme's statewide status from the 2026 release alone.
- **The inputs now test every total.** An earlier or other total must cover the state. Its own statewide status decides when its release gives one. Otherwise its live births per year must lie between 0.9 and 1.25 times those of the programme's 2026 window. The [model inventory](../docs/models/README.md#state-ratio-model) gives the rule.
- **Three sets of counts changed.** The main fit lost Minnesota's 2012–2016 window. It now has 60 windows, and 24 programmes have two. Check 9 and the `overlapping-windows` scenario lost South Carolina's total for 2016–2020, which the 2024 release marks as not statewide. The `keep-changed-definitions` scenario lost Louisiana's total for 2012–2016, whose live births per year are 89% of the later window's. The forward check kept its windows.

With the centred form, the summary points read as they did on 18 December, with small changes in their figures.

Every state's ratio in 2020 rose, by a median of 1.1%. Minnesota's rose most, by 3.3%. Minnesota is the only programme of the reference type in the fit, an active programme that counts live births and fetal deaths. Its earlier total had 17.3 cases per 10,000 and its later total has 16.4. Without the earlier total the fit puts typical prevalence for the reference type 1% lower, so each ratio against that type is about 1% higher.

Minnesota's earlier window lay inside its interval in check 7, so the six misses of that check are the same. In check 10 its split by maternal age lay below its interval, so that check has one miss fewer.

The forward check kept its windows, and its figures still moved a little. The trend model again missed 19 of 163 visible counts. The constant model missed 26, against 23 on 18 December. The draws differ as they would with another seed. The likely cause is that the two models were compiled again, as the [reproduction section](#reproduction-and-outputs) describes. The differences show the size of the Monte Carlo error in a count of misses.

### The non-centred form became the default

The [calibration](#simulation-based-calibration) found that the centred form of the state levels often fails to sample counts simulated from the priors. The non-centred form passed numerical validation twice as often and never diverged. Both forms have the same priors and likelihood, so they define the same model. The non-centred form is now the default. Every run of the checks and scenarios was repeated with it, on the same counts. The calibration runs were not repeated, and the centred full fits are kept for comparison.

- **Every fit passed numerical validation at the settings of the checks.** With the centred form, `stated-outcomes` had one divergence at a target acceptance of 0.99 and eight at 0.995. It passed only at 0.999. With the non-centred form it passed at 0.99. The smallest effective sample size rose in seven of the ten scenario fits and fell in three. It fell most for `without-ma`, from 2,510 to 789.
- **The non-centred form mixes the national ratio more slowly on the real counts.** In the full fit, the national ratio has an effective sample size of about 2,200, against about 3,900 with the centred form. Its Monte Carlo standard error is about 0.2% in each form.
- **The estimates moved little.** Between the forms, the national ratio of each scenario moved by under 1%, and by under 0.4% in eight of the ten. Across the scenarios, state ratios moved by a median of 0.2% and by 1.9% at most. No interval's width changed by more than 4%.
- **Counts of misses moved by one or two.** The leave-one-state-out check missed the same six windows. In the forward check the trend model missed 21 of 163 visible counts, against 19. The two new misses, Texas in 2022 and Oklahoma in 2023, lie one case outside their intervals. The constant model missed 25, against 26. The log score difference fell from 7.8 to 7.5.
- **Comparisons between two fits moved most.** They carry the Monte Carlo error of both fits. Florida alone now moves the national ratio by 1.0% at most, against 1.2%, and Wisconsin alone by 0.5%, against 0.9%.

The summary points read as they did with the centred form, with small changes in their figures.

## The runs

| Run | Fits | Draws kept per chain | Tuning steps | Target acceptance | Numerical validation |
| --- | --- | --- | --- | --- | --- |
| Full fit at the fit script's default settings | 1 | 1,500 | 1,500 | 0.95 | Failed. The largest R-hat was 1.016, above the threshold of 1.01. |
| Full fit | 1 | 4,000 | 2,000 | 0.99 | Passed |
| Held-out checks | 36 leave-one-state-out fits and 2 forward fits | 4,000 | 2,000 | 0.99 | All 38 passed |
| Checks 8 and 9 | 1 fit of every count | 4,000 | 2,000 | 0.99 | Passed |
| Scenarios | 10 fits, one for each scenario | 4,000 | 2,000 | 0.99 | All 10 passed |
| Checks 10 and 11 | 1 fit of every count | 4,000 | 2,000 | 0.99 | Passed |
| Calibration, centred form | 200 fits of simulated counts | 4,000 | 2,000 | 0.99 | 80 passed |
| Calibration, non-centred form | 200 fits of the same simulated counts | 4,000 | 2,000 | 0.99 | 161 passed |
| Full fit, centred form | 1 | 4,000 | 2,000 | 0.99 | Passed |
| Full fit, centred form, at the fit script's default settings | 1 | 1,500 | 1,500 | 0.95 | Failed. One effective sample size was 321, below 400. |

Every fit used four chains, the nutpie sampler and seed 47. The calibration derives each simulation's seeds from seed 47. Target acceptance is a sampler setting. A higher value makes the sampler take smaller steps, which usually removes divergences.

The calibration ran once with each form of the state levels. Every other run used the non-centred form, the default, except the last two full fits. Those used the centred form, for comparison.

When these fits ran, the fit script by default kept 1,500 draws per chain after 1,500 tuning steps, at a target acceptance of 0.95. This note calls those values the default settings. On 23 December 2026 the default of the four state ratio scripts became the settings of the checks. With the earlier default the full fit failed numerical validation. The shared ratio level had an R-hat of 1.016, against the threshold of 1.01. The smallest effective sample size was 664 and the fit had no divergence. The centred form also failed at those settings: the spread of the ratio trend across states had an effective sample size of 321. The centred form passed at those settings on 18 December 2026, with one more window. Those settings are not enough for this model in either form. The full fit here uses the settings of the checks.

Across the 36 leave-one-state-out fits, the largest R-hat was 1.006 and the smallest effective sample size was 1,262. Both forward fits had an R-hat of 1.002, with effective sample sizes of 2,021 and 2,015. The full fit had an R-hat of 1.003 and an effective sample size of 1,921. No fit of the real counts used for these results had a divergence.

The fit for checks 8 and 9, the main fit of the scenario run and the fit for checks 10 and 11 use the same model, counts and settings as the full fit. Their diagnostics are the same as the full fit's, to every digit written. The fits for checks 8 to 11 keep posterior draws only.

Across the ten scenario fits, the largest R-hat was 1.007 and the smallest effective sample size was 789, for `without-ma`.

### Earlier runs

The runs of 18 December 2026 used 61 windows. The centred runs of 19 December 2026 used the counts below. [What changed](#what-changed-on-19-december-2026) sets the main results of both beside the results below.

Three runs before those kept 2,000 draws per chain, also with 61 windows. Two ran checks 6 and 7 at a target acceptance of 0.95. One ran the forward check alone at 0.99. In each run at 0.95, one or two fits failed validation. In the first, the constant-ratio fit had one divergence. In the second, that fit and the New Jersey fit each had an R-hat of 1.011 against the threshold of 1.01. The run at 0.99 passed. The outputs of these three runs are not retained.

The earlier runs agree with the results below. In every run the same six withheld windows lay outside their intervals. Between the runs of 18 December and the results below, the predicted means for the 60 windows differed by under 2%. Between the centred and non-centred runs of 19 December they differed by under 1%. The log score difference between the two forward models ran from 7.5 to 7.9 across all the runs.

## The full fit for reference

The full fit uses 60 surveillance windows from 36 programmes. It uses 459 state-year certificate cells for the 50 states and the District of Columbia, 86 of them hidden. It supplies the in-sample versions of checks 1, 4 and 5:

- **Check 1.** The fit passed numerical validation with the settings of the checks. The largest R-hat was 1.003 and the smallest effective sample size was 1,921.
- **Check 4.** The 89% interval held 95% of the 373 visible state-year counts. The mean predicted chance of a count from 1 to 9 was 0.76 for hidden cells and 0.06 for visible cells. The model expects 88 hidden cells and the data hold 86.
- **Check 5.** The national total minus the visible counts gives the sum of the hidden counts in each year. That sum lay inside the model's interval in 8 of 9 years. In 2019 it was 43 against an interval of 45 to 64.
- **Surveillance windows.** The interval held 59 of 60 windows. The miss is Massachusetts in 2018–2022, with 1,174 cases against an interval of 869 to 1,162.

The fit saw all of these counts. Coverage above 89% is expected for counts that a fit has seen, so these figures are weak evidence.

## Leave one state out

For each of the 36 states with a fitted programme, the check withheld the state's surveillance windows and fitted the rest. The fit kept the state's certificate counts. It then treated the state as it treats the 15 without a fitted programme. The prediction uses the state's own programme type. The 36 states hold 78% of births in 2016–2024.

| Group | Programmes | Windows | Inside the 89% interval | Mean log error | Mean absolute log error, model | Mean absolute log error, reference |
| --- | --- | --- | --- | --- | --- | --- |
| All | 36 | 60 | 54 (90%) | +0.023 | 0.185 | 0.165 |
| Case finding: active | 9 | 17 | 15 (88%) | +0.019 | 0.201 | 0.172 |
| Case finding: mixed | 8 | 13 | 13 (100%) | +0.017 | 0.106 | 0.103 |
| Case finding: passive with confirmation | 11 | 18 | 17 (94%) | +0.034 | 0.184 | 0.179 |
| Case finding: passive without confirmation | 8 | 12 | 9 (75%) | +0.017 | 0.249 | 0.200 |
| Outcomes: live births only | 7 | 11 | 11 (100%) | −0.020 | 0.186 | 0.161 |
| Outcomes: fetal deaths, not terminations | 18 | 27 | 24 (89%) | +0.029 | 0.166 | 0.135 |
| Outcomes: terminations | 11 | 22 | 19 (86%) | +0.036 | 0.207 | 0.204 |

Windows from one state share that state's error, so the 36 states are the independent units. In 32 of them every window lay inside its interval.

### The intervals are honest but wide

Coverage of 90% is close to the stated 89%. The model's uncertainty about a state without a programme is about right for these 36 states. That uncertainty is large. The upper limit of an interval is a median of 2.0 times its lower limit, and the factor runs from 1.7 to 2.6. The mean log error of +0.023 shows little bias.

### The predictions are no closer than a pooled rate

The model was closer than the reference in 24 of 60 windows. Its mean absolute log error was 0.185 against 0.165 for the reference. The difference is small, and it does not show that the model predicts worse. It does show that the model predicts no better.

With a state's windows withheld, the model holds two things that the reference lacks. These are the state's programme type and its certificate counts. The model assumes that prevalence and the ratio vary independently across states. Under that assumption, a state with high certificate prevalence probably has somewhat high surveillance prevalence too. The withheld counts did not follow that pattern:

- Wisconsin's certificate prevalence in 2016–2024 was 9.1 per 10,000, against 5.3 nationally. The model predicted a surveillance prevalence of 17 to 18 per 10,000. The programme reported 11.
- Mississippi's certificate count is hidden in 8 of 9 years, so it lies below 10 in each. The model predicted a surveillance prevalence of 11 per 10,000 for 2018–2022. The programme reported 19.

The December [evidence note](20261211-surveillance-recording-evidence.md) found that certificate and surveillance prevalence are only weakly related across states. This check agrees with it.

For a state without a programme, the model's surveillance-scale prevalence therefore stays near the typical value of the programme states. Its ratio is then close to its certificate prevalence divided by that typical value. The check supports the width of the interval. It does not show that the model can tell which states are high or low.

### The misses

| State | Period | Programme type | Observed per 10,000 | Predicted per 10,000 (89% interval) |
| --- | --- | --- | --- | --- |
| Massachusetts | 2012–2016 | Active, counts terminations | 25.6 | 13.9 (10.3 to 17.9) |
| Massachusetts | 2018–2022 | Active, counts terminations | 34.3 | 14.2 (10.7 to 18.3) |
| Maryland | 2018–2022 | Passive with confirmation, counts terminations | 8.5 | 14.3 (9.6 to 20.2) |
| Mississippi | 2018–2022 | Passive without confirmation, counts fetal deaths | 18.8 | 11.1 (7.2 to 15.6) |
| Wisconsin | 2012–2016 | Passive without confirmation, counts fetal deaths | 10.7 | 17.3 (11.8 to 24.0) |
| Wisconsin | 2018–2022 | Passive without confirmation, counts fetal deaths | 10.8 | 18.0 (12.5 to 24.8) |

Massachusetts reports the highest prevalence of any programme. The full fit also misses its later window. The design note lists a refit without Massachusetts among its scenarios.

Three of the six misses come from passive programmes without confirmation, where 9 of 12 windows lay inside. Two of the three are Wisconsin's. Eight programmes are too few to show that this programme type is predicted worse than the others.

## Forward in time

The check fitted certificate counts for 2016–2020 and predicted the 204 state-year counts for 2021–2024. Of these, 163 are visible and 41 are hidden. The fit used the 2018 and 2024 NBDPN releases, whose windows end by 2020. They give 50 windows from 31 programmes, 19 of them with two windows. The main fit's later windows run to 2022 and would show the fit later cases.

The check fitted two models. One gives each state's ratio a straight-line trend on the log scale. The other holds each state's ratio constant. Both extend each state's surveillance-scale prevalence along its fitted trend, so they differ only in the ratio.

| Score | Trend in the ratio | Constant ratio |
| --- | --- | --- |
| Visible counts inside the 89% interval | 142 of 163 (87%) | 138 of 163 (85%) |
| Mean log error | +0.013 | +0.026 |
| Mean absolute log error | 0.203 | 0.205 |
| Mean predicted chance of a count from 1 to 9, hidden cells | 0.72 | 0.70 |
| Summed log score, 204 cells | −601.3 | −608.8 |

### The trend model scores slightly better

The summed log score favours the trend by 7.5, with a standard error of 3.9. That is 1.9 standard errors. The standard error treats the 51 states as the independent units, since a state's yearly counts share its error. The trend scores better in each of the four years.

The gain is not general. Only 23 of 51 states favour the trend. The five that favour it most are Texas, Washington, Florida, New Jersey and Nebraska. They add 7.44 between them. The other 46 states add 0.07.

### Both models predict too many recorded cases

| Year | Published total | Trend in the ratio (89% interval) | Constant ratio (89% interval) |
| --- | --- | --- | --- |
| 2021 | 1,901 | 1,991 (1,873 to 2,109) | 2,008 (1,904 to 2,116) |
| 2022 | 1,857 | 1,986 (1,848 to 2,125) | 2,007 (1,893 to 2,122) |
| 2023 | 1,855 | 1,952 (1,801 to 2,110) | 1,974 (1,849 to 2,100) |
| 2024 | 1,883 | 1,976 (1,801 to 2,158) | 2,001 (1,862 to 2,144) |

The trend model's totals are 5% to 7% above the published totals. The constant model's are 6% to 8% above. The trend model's interval holds all four published totals. The constant model's interval misses 2021 and 2022.

National certificate prevalence was 5.43 per 10,000 in 2016–2020 and 5.15 in 2021–2024, which is 5% lower. The yearly values ran from 5.29 to 5.55 in 2016–2020 and from 5.06 to 5.19 in 2021–2024. Neither model projected a fall of that size from the 2016–2020 counts. The yearly values suggest that most of the fall came between 2020 and 2021. Nine values cannot separate a single step from a steady trend.

This check cannot say why certificate prevalence fell. The forward fits saw no surveillance count after 2020. They cannot tell a fall in the ratio from a fall in prevalence. The full fit sees windows to 2022. In it, surveillance-scale prevalence in a typical state rises by 0.7% a year (89% interval 0.1% to 1.4%). The national ratio falls by 1.6% a year (0.8% to 2.4%). That fit is unreviewed. Its straight-line trend cannot show when a fall happened.

### State counts outside the interval

The trend model's interval missed 21 of the 163 visible counts. Eleven lay above it and ten below.

- **Texas** was below its interval in 2021, 2022 and 2023, with 109, 123 and 117 cases against 150, 156 and 155 predicted. In 2022 the lower limit was 124. The design note records that the Texas registry ratio fell from 0.27 in 2016 to 0.19 in 2023.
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
| Texas | 2016–2023 | 8 of 8 | −0.018 | 0.270 and 0.194 | 0.285 and 0.220 | 8 of 8 |
| New York | 2016–2022 | 7 of 7 | −0.062 | 0.411 and 0.335 | 0.439 and 0.376 | 7 of 7 |
| Michigan | 2016–2022 | 7 of 7 | −0.006 | 0.358 and 0.324 | 0.320 and 0.294 | 6 of 7 |

### The counts agree, as expected for years the fit has largely seen

All 22 registry counts lay inside their intervals. Sixteen lay in the middle half of the predicted counts, where a calibrated prediction of independent counts would put about eleven. The observed counts are closer to the predictions than the stated uncertainty implies. That is expected when the fit holds totals for the same years.

The five years outside the fitted windows also lay inside their intervals, for the count and for the ratio. Five years are too few to carry a conclusion.

One observed ratio missed. In Michigan in 2020 it was 0.200 against an interval of 0.203 to 0.430. Michigan's certificates held 29 cases that year, against 41 to 55 in each of the other six years.

**Addition of 23 December 2026.** These intervals are probably too narrow. The fit estimates the extra spread of surveillance counts from window totals: 57 of the 60 windows cover five years and three cover four. The check applies the same value to counts for one year. If the extra spread is independent between years, one year has about 2.2 times as much, the square root of five. The simulator for windows that share years assumes this. The published intervals give an approximation of the effect, without a new fit. The intervals for the counts would be about 1.7 times as wide for Texas and 1.3 times for New York and Michigan. Those for the ratios would be about 1.3, 1.2 and 1.1 times as wide. The one ratio that missed, Michigan's in 2020, would then lie just inside its interval, whose lower limit would be about 0.194. The calculation and the tables here are unchanged. The conclusion stands, because wider intervals make this check weaker evidence still.

### The registries and the release totals count nearly the same cases

| Registry | Fitted window | Registry cases | Release total | Registry over release |
| --- | --- | --- | --- | --- |
| Texas | 2012–2016 | 2,796 | 2,738 | 1.021 |
| Texas | 2018–2022 | 2,835 | 2,824 | 1.004 |
| New York | 2012–2016 | 1,527 | 1,573 | 0.971 |
| New York | 2018–2022 | 1,415 | 1,418 | 0.998 |
| Michigan | 2018–2022 | 727 | 794 | 0.916 |

The predictions for New York were 6% below the registry counts on average. The profiles record the New York registry as counting live births only and its release totals as including fetal deaths. The model lowers a prediction for a programme that counts live births only. In the full fit above the factor is 0.93 (89% interval 0.80 to 1.08). Yet the New York registry holds 0.998 of the release total for 2018–2022. The recorded difference in definition has little effect on these two series. Michigan's registry holds 0.916 of the release total, close to the model's factor.

### The observed changes lie inside wide ranges

The table gives the annual change of three series for each registry, as a percentage per year. The last column is the range the model predicts for the observed change. It applies the same straight line to replicated counts.

| Registry | Series | Observed | Fitted (89% interval) | Predicted range for the observed change |
| --- | --- | --- | --- | --- |
| Texas, 2016–2023 | Ratio | −5.2 | −3.7 (−5.8 to −1.5) | −7.4 to +0.2 |
| Texas, 2016–2023 | Registry prevalence | +0.3 | +0.7 (−0.4 to +1.7) | −1.5 to +2.8 |
| Texas, 2016–2023 | Certificate prevalence | −4.9 | −3.0 (−5.0 to −1.0) | −6.3 to +0.4 |
| New York, 2016–2022 | Ratio | −0.6 | −2.5 (−4.7 to −0.4) | −7.4 to +2.4 |
| New York, 2016–2022 | Registry prevalence | +0.3 | +0.6 (−0.5 to +1.6) | −2.2 to +3.4 |
| New York, 2016–2022 | Certificate prevalence | −0.3 | −2.0 (−4.0 to +0.1) | −6.1 to +2.2 |
| Michigan, 2016–2022 | Ratio | −2.2 | −1.4 (−3.9 to +1.3) | −7.8 to +5.2 |
| Michigan, 2016–2022 | Registry prevalence | −0.1 | +0.7 (−0.6 to +2.2) | −2.6 to +4.2 |
| Michigan, 2016–2022 | Certificate prevalence | −2.3 | −0.6 (−3.1 to +1.9) | −6.2 to +5.2 |

All nine observed changes lay inside their predicted ranges. The ranges are wide, because seven or eight yearly counts fix a trend poorly. For the Texas ratio the range runs from −7.4% to +0.2% a year. The check can therefore show only a large error in a trend.

- **Registry prevalence was close to flat in all three states.** The observed changes run from −0.1% to +0.3% a year and the fitted changes from +0.6% to +0.7%. Each observed change lies inside the fitted interval.
- **The fitted ratio falls in all three states, though Michigan's interval includes no change.** The design note records that the Texas registry ratio fell from 0.27 in 2016 to 0.19 in 2023. The fitted ratio for Texas fell from 0.285 to 0.220.
- **The fit uses more years than the registry series.** The fit uses certificate counts to 2024, and the registry series end in 2022 or 2023. In each state the fitted change in certificate prevalence is closer to the observed change over 2016–2024 than to the change over the registry's years. The model also draws each state's trend toward a shared value. In New York, certificate prevalence changed by −0.3% a year over 2016–2022 and by −2.6% over 2016–2024. The fit gives −2.0%. In Texas the figures are −4.9% to 2023 and −4.0% to 2024, against a fitted −3.0%. In Michigan they are −2.3% to 2022 and −0.5% to 2024, against a fitted −0.6%.

The design note says that checks 6, 7 and 8 matter most. Check 8 found no conflict between the fit and the registries. It could not have found a small one. Three registries, with most of their years inside fitted windows, give little independent evidence on the ratio's trend.

## Other releases

The main fit reads the 2019 and 2026 NBDPN releases. This check predicts the totals of two releases between them, from the same fit as check 8. The 2022 release mostly covers 2014–2018 and the 2024 release mostly covers 2016–2020. Each prediction uses the programme type that the profiles record for that release.

The check predicted 60 totals. Of these, 58 come from 33 programmes in the fit and two come from programmes outside it. Twelve other totals were left out. Four are for areas that are not states. Four are from programmes outside the fit that are not statewide in the 2024 release. One is South Carolina's total for 2016–2020. South Carolina is in the fit, but the 2024 release marks that total as not statewide: its live births are 93% of certificate births. Three are from programmes outside the fit in the 2022 release, which has no statewide status. Its periods start before 2016, the first year of state births in the repository.

Most of these totals share cases with the fit. A typical total shares four of its five years with fitted windows of the same programme. If no count had been revised and no method had changed, coverage should be above 89%.

| Group | Programmes | Totals | Inside the 89% interval | Mean log error | Mean absolute log error |
| --- | --- | --- | --- | --- | --- |
| Programmes in the fit | 33 | 58 | 49 (84%) | −0.019 | 0.106 |
| Two fitted windows | 22 | 39 | 36 (92%) | −0.030 | 0.072 |
| One fitted window | 11 | 19 | 13 (68%) | +0.002 | 0.176 |
| Same recorded definition as the fitted window | 30 | 49 | 43 (88%) | −0.008 | 0.089 |
| Different recorded definition | 7 | 9 | 6 (67%) | −0.077 | 0.201 |
| 2022 release | 29 | 29 | 24 (83%) | −0.016 | 0.128 |
| 2024 release, programmes in the fit | 29 | 29 | 25 (86%) | −0.023 | 0.085 |
| Programmes outside the fit | 2 | 2 | 1 | +0.875 | 1.067 |

The two rows for the recorded definition cover programmes in the fit. A programme can appear in both, once for each release.

### Programmes with two fitted windows agree with the fit

A programme has two fitted windows when the 2019 and 2026 releases both hold a total for it that covers the state, and record the same definition. The main fit has 24 such programmes. These two releases hold a total for 22 of them, all but Alaska and Nebraska. For the 22, 36 of 39 totals lay inside their intervals. The typical error was 7%. The totals between the two fitted windows are close to the straight line that the model draws between them.

The three misses were Ohio in 2014–2018, Wisconsin in 2015–2018 and Rhode Island in 2016–2020. Ohio reported 19.0 per 10,000 in 2014–2018, against 14.5 in 2012–2016 and 13.8 in 2018–2022. The profile for the 2022 release records a different case-finding method for Ohio.

### Programmes with one fitted window do not

Twelve programmes have one fitted window. These two releases hold no state total for Georgia, so the check covers the other eleven. For nine of them the main fit drops the earlier window, because the profiles record a changed definition. For Minnesota it drops the earlier total, which covers part of the state. Virginia has no total in the 2019 release. For these eleven, 13 of 19 totals lay inside their intervals, and the typical error was 18%. Both of Minnesota's totals lay inside.

| State | Period | Observed per 10,000 | Predicted per 10,000 (89% interval) | Fitted window, 2018–2022 |
| --- | --- | --- | --- | --- |
| Colorado | 2014–2018 | 21.5 | 12.2 (9.7 to 15.0) | 13.6 |
| Colorado | 2016–2020 | 19.0 | 13.8 (11.6 to 16.2) | 13.6 |
| Kansas | 2014–2018 | 11.6 | 17.4 (13.6 to 21.6) | 16.3 |
| Kansas | 2016–2020 | 12.7 | 15.6 (12.8 to 18.6) | 16.3 |
| Michigan | 2016–2020 | 18.7 | 14.6 (12.4 to 16.8) | 15.1 |
| Mississippi | 2014–2018 | 8.3 | 17.1 (13.9 to 20.4) | 18.8 |

In each of these four states the reported prevalence moved by a large step between releases. Mississippi reported 8.3 per 10,000 for 2014–2018 and 18.8 for 2018–2022. Colorado reported 19.0 for 2016–2020 and 13.6 for 2018–2022, though the two periods share three years. Steps of this size over so few years are unlikely to be changes in prevalence alone. They point to revised counts or changed methods, as the design note expected.

Two readings follow, and neither has been tested.

- The rule that drops the earlier window of these programmes has support. A straight line through both windows would have read a change of method as a trend in prevalence.
- The scenario that keeps those windows relies on the programme-type terms to absorb the change. For Colorado in 2014–2018 the prediction used the type recorded for that release and was still 43% below the count. The recorded types do not capture these steps.

### Programmes outside the fit

Nevada and New Hampshire have no window in the main fit. Both are statewide in the 2024 release, by the rule of surveillance births within 5% of certificate births. Their totals are held out in full. Nevada reported 268 cases in 2016–2020, inside the interval of 147 to 314. New Hampshire reported 8 cases in 2018–2020, against an interval of 35 to 81. That is 2.2 per 10,000, far below every other total in these checks. A count that low may mean that the programme found few of its cases in those years. Two totals are too few to add to check 7.

## Scenarios

Check 12 refits the model under changed rules. A scenario changes one rule or one part of the model. The fits are set side by side and each is compared with the main fit. Their draws are never pooled. A scenario shows how far a result depends on a choice. It does not show which choice is right.

| Scenario | Change from the main fit | Programmes | Windows |
| --- | --- | --- | --- |
| `main` | None | 36 | 60 |
| `stated-outcomes` | Keeps only the windows whose source states the outcomes counted | 7 | 7 |
| `without-ma` | Leaves out the windows of Massachusetts | 35 | 58 |
| `without-fl` | Leaves out the windows of Florida | 35 | 58 |
| `without-wi` | Leaves out the windows of Wisconsin | 35 | 58 |
| `without-ma-fl-wi` | Leaves out the windows of all three | 33 | 54 |
| `with-california` | Adds California's programme, which covers part of the state | 37 | 62 |
| `keep-changed-definitions` | Keeps the earlier window of eight programmes whose recorded definition changed | 36 | 68 |
| `normal-approximation` | Gives the surveillance totals of the main fit a normal distribution | 36 | 60 |
| `overlapping-windows` | Adds 49 totals from the 2022 and 2024 releases, with a correlation for shared years | 36 | 109 |

A state whose windows are left out keeps its certificate counts. The design note lists the three states together, so the run has each alone and all three at once. The design names `keep-changed-definitions` in its rules for windows, not in check 12. `normal-approximation` is not in the design. It separates the effect of the normal distribution from the effect of the added totals.

The design also lists other values of `f`, the false-positive rate of the certificate checkbox. Stage 1 has no such term, so that scenario waits for stage 2.

### Windows that share years

The 2022 and 2024 releases mostly cover 2014–2018 and 2016–2020. Those periods share years with the two windows of the main fit, so the totals count some of the same cases. The count model treats every total as independent. It would use the shared cases twice.

The last two scenarios therefore give each surveillance total a normal distribution with the mean and variance of the count model. Two totals of one programme are correlated by the number of years they share, divided by the geometric mean of their lengths. Two five-year totals that start two years apart correlate at 0.6. Certificate counts keep the count model. The smallest total in these fits is 27 cases, so the normal distribution is rough for the smallest programmes.

An added total enters by the rules of the main fit. Its programme must be in the fit, its recorded definition must match the 2026 release and it must cover the state. That adds 49 totals. It leaves out nine with a different recorded definition and South Carolina's total for 2016–2020, which its release marks as not statewide. Of the 109 totals, 100 share years with another total.

A slow test simulates one count for each programme and year and sums the counts into these 109 windows. It fits this model to them and checks that the fit recovers the known values. The test passed.

### Results side by side

| Scenario | National ratio, 2016 | National ratio, 2024 | Change in the national ratio, % a year | Typical surveillance prevalence per 10,000 | Extra spread of surveillance counts |
| --- | --- | --- | --- | --- | --- |
| `main` | 0.357 (0.303 to 0.417) | 0.314 (0.265 to 0.367) | −1.59 (−2.41 to −0.76) | 16.1 (13.6 to 19.0) | 0.055 (0.019 to 0.088) |
| `stated-outcomes` | 0.346 (0.226 to 0.495) | 0.327 (0.215 to 0.472) | −0.64 (−4.72 to +3.50) | 17.1 (11.6 to 24.1) | 0.117 (0.013 to 0.243) |
| `without-ma` | 0.374 (0.325 to 0.426) | 0.336 (0.292 to 0.384) | −1.33 (−2.04 to −0.62) | 15.2 (13.2 to 17.4) | 0.026 (0.003 to 0.057) |
| `without-fl` | 0.360 (0.303 to 0.423) | 0.313 (0.263 to 0.369) | −1.73 (−2.60 to −0.86) | 16.2 (13.5 to 19.2) | 0.053 (0.012 to 0.090) |
| `without-wi` | 0.355 (0.299 to 0.415) | 0.312 (0.263 to 0.366) | −1.59 (−2.42 to −0.76) | 16.2 (13.6 to 19.1) | 0.057 (0.023 to 0.090) |
| `without-ma-fl-wi` | 0.375 (0.326 to 0.428) | 0.334 (0.290 to 0.383) | −1.41 (−2.19 to −0.63) | 15.3 (13.3 to 17.5) | 0.028 (0.003 to 0.062) |
| `with-california` | 0.347 (0.296 to 0.403) | 0.306 (0.259 to 0.356) | −1.57 (−2.34 to −0.79) | 16.4 (13.8 to 19.3) | 0.052 (0.017 to 0.084) |
| `keep-changed-definitions` | 0.358 (0.304 to 0.418) | 0.316 (0.267 to 0.371) | −1.53 (−2.47 to −0.59) | 16.1 (13.5 to 18.9) | 0.096 (0.062 to 0.132) |
| `normal-approximation` | 0.355 (0.301 to 0.416) | 0.312 (0.264 to 0.366) | −1.61 (−2.42 to −0.80) | 16.2 (13.6 to 19.1) | 0.054 (0.019 to 0.086) |
| `overlapping-windows` | 0.360 (0.303 to 0.422) | 0.315 (0.264 to 0.372) | −1.67 (−2.67 to −0.67) | 16.1 (13.5 to 18.9) | 0.102 (0.083 to 0.122) |

Each value is a posterior mean with its 89% interval. The national ratio weights states by births. Typical surveillance prevalence is the median state's prevalence in 2020 for the reference programme type. The extra spread is the spread of surveillance counts beyond Poisson, as a coefficient of variation.

### Nine fits agree on the national ratio and its fall

Leave `stated-outcomes` aside. Across the other nine fits the national ratio runs from 0.347 to 0.375 in 2016 and from 0.306 to 0.336 in 2024. The fall runs from 1.3% to 1.7% a year. Every interval for the fall excludes zero. The upper limits run from −0.9% to −0.6%.

The fall in the ratio that check 6 favoured does not hinge on any one of these choices. The nine fits are not nine tests. They share the certificate counts and most of the surveillance counts.

### Massachusetts sets the scale of the reference programme type

Without Massachusetts the national ratio is 5% higher in 2016 and 7% higher in 2024. Typical surveillance prevalence falls from 16.1 to 15.2 per 10,000. The spread of log prevalence across states falls from 0.206 to 0.159, below the main fit's interval of 0.164 to 0.255. The extra spread of surveillance counts falls from 0.055 to 0.026.

The change reaches every state. For the 35 other states with a programme, the ratio rises by a median of 6%. Yet the ratio of each of those states against its own programme type moves by a median of 0.7% and by 3.4% at most. A state's own surveillance counts still fix that ratio. What moves is the conversion from each programme type to the reference type.

The headline ratio is stated against the reference type, an active programme that counts live births and fetal deaths. Massachusetts is an active programme that counts terminations. It reported 34.3 cases per 10,000 in 2018–2022, far above the other active programmes. With Massachusetts in the fit, the relative counts for the other kinds of case finding are 0.97 for mixed, 0.84 for passive with confirmation and 0.94 for passive without. Without it they are 1.03, 0.88 and 0.99. One programme moves the reference scale, and with it the headline ratio, by about 6%.

Florida alone moves the national ratio by 1.0% at most and Wisconsin alone by 0.5%. Leaving out all three gives nearly the same result as leaving out Massachusetts.

### A state's own ratio rests on its own windows

| State | Ratio in the main fit | Ratio without its windows | Surveillance prevalence per 10,000, with and without |
| --- | --- | --- | --- |
| Massachusetts | 0.202 (0.163 to 0.246) | 0.412 (0.304 to 0.538) | 31.4 and 15.5 |
| Florida | 0.155 (0.121 to 0.194) | 0.195 (0.133 to 0.274) | 17.0 and 13.9 |
| Wisconsin | 0.744 (0.588 to 0.922) | 0.525 (0.366 to 0.722) | 12.3 and 18.0 |

The ratios are for 2020, from the scenario that leaves out one state. Without its windows a state has only certificate counts. The model then splits the state's certificate prevalence between surveillance prevalence and the ratio, using the spreads across the other states. Most of the state's difference from a typical state goes into the ratio. The ratio for Massachusetts doubles.

For Massachusetts and Wisconsin the main fit's ratio lies outside the interval of the fit without the windows. Check 7 found the same from the other side. The surveillance counts of those two states lay outside their predictive intervals.

The 15 states with no fitted programme are always in this position. Their ratios rest on the assumption that they resemble the states with a programme. The design named these three states. They are not a sample, so they do not measure a typical error.

### Seven programmes with stated outcomes fix little

For 53 of the 60 windows, the profiles take the outcomes counted from the NBDPN directory and not from the programme's own statement. This scenario keeps the other seven: Arizona, Florida, Illinois, Maine, Massachusetts, Rhode Island and Texas, each for 2018–2022. No programme keeps two windows, so the surveillance counts hold no information on change over time.

The fit passed numerical validation at a target acceptance of 0.99, with an R-hat of 1.003 and an effective sample size of 1,357. With the centred form it was hard to sample. It had one divergence at 0.99 and eight at 0.995, and it passed only at 0.999. [What changed](#what-changed-on-19-december-2026) gives the details.

- The national ratio is 0.346 (0.226 to 0.495) in 2016 and 0.327 (0.215 to 0.472) in 2024. The means are close to the main fit's. The intervals are 2.4 to 2.5 times as wide on the log scale.
- The change in the national ratio is −0.6% a year (−4.7% to +3.5%). The interval includes no change. It is five times as wide as the main fit's.
- The relative count for programmes that count terminations is 1.40 (0.96 to 1.96), against 0.96 (0.81 to 1.12) in the main fit.
- Six state ratios lie outside the main fit's intervals: Massachusetts, Michigan, Mississippi, New Jersey, Texas and Wisconsin. Massachusetts and Texas keep their 2018–2022 windows. They are the two active programmes that count terminations among the seven. Their ratios rise by 42% and 32% as that relative count rises.

Stage 1 cannot rest on stated definitions alone. Seven programmes of five programme types do not fix the programme-type terms, and they hold no information on change. The scenario does not show that the directory's records are right. It shows that the results depend on them.

### California lowers the national ratio by 2.5%

California's programme covers part of the state. It reported 317,824 live births for 2012–2016 and 632,916 for 2018–2022. The second figure is 29% of the state's certificate births in those years. With the programme in the fit, California's ratio in 2020 is 0.212 (0.175 to 0.253). In the main fit, where California has no programme, it is 0.254 (0.177 to 0.353). California holds 12% of births, and the national ratio falls by about 2.5% in every year. No other state's ratio moves by more than 2.4%.

The scenario assumes that prevalence in the covered counties equals the state's. The programme's live births doubled between the two windows, so the two totals may describe different areas. The rule that drops an earlier total for part of a state does not apply to a programme that a scenario adds as partial. Neither point has been tested.

### Changed definitions and other releases add spread, not precision

`keep-changed-definitions` adds eight earlier windows. Louisiana's recorded definition also changed, but its earlier total stays out. Its live births per year are 89% of the later window's, below the band that the inputs accept. The national ratio stays within 1% of the main fit. The extra spread of surveillance counts rises from 0.055 to 0.096 (0.062 to 0.132), above the main fit's interval of 0.019 to 0.088. The ratios of the eight states move by a median of 9%. Colorado's falls by 21% and Kansas's rises by 22%. No state's mean leaves the main fit's interval.

`overlapping-windows` adds 49 totals. Compare it with `normal-approximation`, which has the same distribution and the main windows. The extra spread rises from 0.054 to 0.102 (0.083 to 0.122). The national ratio is 0.4% to 1.0% higher than in the main fit. The interval for its fall is wider, not narrower: −2.7% to −0.7% a year against −2.4% to −0.8%. For the 30 states with added totals, the interval for the state's ratio is 5% wider at the median on the log scale. Colorado's ratio falls by 17% and Mississippi's rises by 18%.

Both scenarios add counts, and neither narrows the results. The model reads the added counts as noisier than the main windows. Check 9 found that totals from other releases lay further from the fit than their intervals allow, most of all in Colorado, Kansas, Michigan and Mississippi. On this evidence the main fit loses little by using two releases and dropping windows with a changed definition.

Once the other releases are in a fit, check 9 no longer tests that fit.

### The normal approximation changes little

`normal-approximation` uses the main windows. All 16 shared quantities have means inside the main fit's intervals. The national ratio differs by under 0.6%, and the largest change in a state's ratio is 1.6%. The differences between `overlapping-windows` and the main fit therefore come from the added totals and their correlation, not from the normal distribution.

## Maternal age and race

Check 10 belongs to stage 2. The design asks stage 2 to predict counts for mothers under 35 and for mothers 35 or over from each state's maternal ages. It also asks for the ratio for Black mothers against White mothers within states, beside the December estimate of 0.81. Stage 1 has one prevalence and one ratio for each state and year, with no term for maternal age or race. This section records the part of the check that stage 1 allows. It asks whether one prevalence and one ratio per state also describe the groups within a state.

Nothing is withheld. The counts by group come from the tables that give the fitted totals, and the check uses a fit of every count. A state's own level cancels when its cases are split between two groups. The fit therefore enters in two places only. It supplies the extra spread of the counts, and its prevalence is compared with maternal ages.

### The counts by group

Both releases in the fit print cases and live births for mothers under 35 and for mothers 35 or over. All 60 fitted windows have these counts. The check leaves out New York and Virginia in 2018–2022, where the live births of the two age groups sum to 29% and 82% of the window's live births. Both are recorded errors in the source. That leaves 58 windows from 35 programmes.

Some cases have no stated age. In seven windows the two age groups hold under 95% of the window's cases, and for Maryland in 2018–2022 they hold 73%. Alaska's table for 2012–2015 prints 66 cases by age against a total of 56, which is a recorded disagreement in the source. The check predicts the split among the cases with a stated age.

The later release prints cases and live births for non-Hispanic Black and non-Hispanic White mothers. CDC WONDER gives certificate counts for the same two groups in each state, pooled over 2016–2024. Of the 36 programmes, 32 have all four counts. Alaska and Utah have a hidden surveillance count for Black mothers. Oregon has a hidden certificate count for Black mothers, and Vermont for White mothers.

### One shared rate ratio does not describe the split by age

The rate ratio is the surveillance rate for mothers 35 or over divided by the rate for mothers under 35. Pooled over the 58 windows it is 5.1. For each window the check takes the rate ratio pooled over the other states' windows. With the window's live births in each age group, that gives the share of its cases expected among mothers 35 or over. The interval allows for chance in both counts. It also gives each age group the extra spread that the fit gives a window total. Spread that acts on both age groups alike would cancel in the split, so the interval errs on the wide side.

The 89% interval held 41 of 58 observed shares (71%): 16 of 24 in the earlier release and 25 of 34 in the later one. Eight shares lay above their interval and nine below. Each window's own rate ratio ran from 2.4 to 7.6, with the middle half between 4.7 and 5.9.

| Programme type | Windows | Pooled rate ratio | Shares inside the interval |
| --- | --- | --- | --- |
| Counts terminations | 22 | 5.9 | 68% |
| Counts fetal deaths but not terminations | 26 | 4.6 | 73% |
| Counts live births only | 10 | 4.9 | 70% |
| Active case finding | 17 | 6.0 | 71% |
| Mixed case finding | 12 | 4.7 | 75% |
| Passive case finding with confirmation | 18 | 4.8 | 67% |
| Passive case finding without confirmation | 11 | 4.3 | 73% |

Six of the eight shares above their interval come from programmes that count terminations. Eight of the nine below come from programmes that do not. This pattern was seen after the run, so it is exploratory. It is what would follow if terminations after a prenatal diagnosis were more common among older mothers. The check does not test that.

A model of counts by age therefore needs more than one shared rate ratio. In stage 2, the difference between age groups would have to depend on the outcomes that a programme counts.

### Maternal ages do not help to predict a programme's total

If one rate ratio held everywhere, a programme with more births to older mothers would count more cases per birth. The share of live births to mothers 35 or over runs from 9% to 28% across the windows. The age-expected rate of a window is the rate that its maternal ages imply under the pooled rate ratio, relative to the other states. It runs from 0.82 to 1.27.

Two reference predictions of each window's total use no model. The first is the pooled rate of the other states' windows, as in check 7. The second multiplies that rate by the age-expected rate. The mean absolute log error was 0.164 for the first and 0.181 for the second. The second was closer for 22 of the 58 windows. For the 17 windows of programmes with active case finding it was closer on average, at 0.12 against 0.17. For each other kind of case finding it was further off. That split is also exploratory.

The fit's prevalence does not follow maternal ages either. This comparison takes the latest usable window of each of the 35 programmes. It sets the fit's prevalence for the reference programme type against the window's age-expected rate. A slope of one would mean that prevalence moves in step with maternal ages.

| Measure across the 35 programmes | Value | 89% interval |
| --- | --- | --- |
| Slope of log prevalence on the log age-expected rate | 0.12 | −0.08 to 0.32 |
| Correlation of the two | 0.06 | −0.04 to 0.16 |
| Spread of log prevalence | 0.20 | 0.18 to 0.23 |
| Spread after dividing prevalence by the age-expected rate | 0.22 | 0.19 to 0.25 |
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
| Fitted ratio in 2016, the state's own programme type | 0.30 (0.25 to 0.35) | 0.18 (0.15 to 0.21) |
| Fitted ratio in 2024, live births with active case finding | 0.28 (0.21 to 0.36) | 0.19 (0.14 to 0.23) |
| Fitted change in the ratio, 2016 to 2024 | −1.3% a year (−3.8% to +1.2%) | +2.6% a year (−0.4% to +5.8%) |
| Years from the middle of the study to 2016 | 16 | 7 |
| Steady change that would join the study to the 2016 ratio | +3.2% a year | −8.6% a year |

The fitted values are means with 89% intervals. The last row uses the ratio for live births with active case finding.

Both study values lie within the range of the fit's state ratios for 2016. For live births with active case finding, those run from 0.13 to 0.86 across the 51 states, with a median of 0.43. Two states lie below the Atlanta value and eight below the Florida value.

Neither study value lies inside the interval for its own state. The Atlanta value is below Georgia's fitted ratio. The study covers metropolitan Atlanta under the 1989 certificate. The fit covers the whole state under the 2003 certificate, 16 years later. A rise of about 3% a year would join them. Georgia's fitted change within 2016–2024 does not point to a rise.

The Florida value is above Florida's fitted ratio. Florida's certificate prevalence was 1.9 to 2.8 per 10,000 births in each year from 2016 to 2022. It was 3.8 in 2023 and 3.6 in 2024. The August note gives 3.7 for the study's births. Surveillance prevalence differed little: the August note gives 13.2 per 10,000 for the study, and the fitted window for 2018–2022 has 12.9. So Florida's certificate prevalence was lower in 2016–2022 than in the study's years, and near the study's level again in 2023 and 2024. A straight-line trend in the log ratio cannot describe a fall followed by a rise.

The studies cover earlier years, so the comparison tests plausibility only. The study values are of the same size as the fit's ratios for states. That is the most this check can show. The studies do not confirm the fit for Georgia or Florida, and the fit does not contradict them.

## Simulation-based calibration

Check 3 of the design asks whether the model recovers values that it generated. The calibration command draws every parameter from the priors, simulates counts on the real design and fits them. It then ranks each true value among the posterior draws. If the simulator, the model and the sampler agree, every rank is equally likely, and each interval holds the true value at its stated rate. The [model inventory](../docs/models/README.md#simulation-based-calibration) describes the method and its tables.

Two runs fitted the same 200 simulations. A simulation's counts depend only on the seed and the simulation's number, so both runs fitted the same counts. The first run used the centred form of the state levels, the default at the time. That run showed where the centred form fails, so a non-centred form was added, and the second run used it. The [model inventory](../docs/models/README.md#state-ratio-model) describes the two forms. The model and its priors are the same in both.

Both runs kept 4,000 draws per chain after 2,000 tuning steps, at a target acceptance of 0.99, with four chains. The ranks use 200 draws from each fit, spread evenly over the chains. The rank tests use 20 bins, or 16 for the 80 centred fits that passed validation.

### Most simulated counts are harder to sample than the real counts

The priors allow counts far from the real ones. Across the simulations, the certificate total for 2016–2024 ran from 4,144 to 967,443 cases, against 17,783 in the data. Between 0 and 282 of the 459 certificate cells were hidden, against 86 in the data.

Of the 200 centred fits, 80 passed numerical validation. Of the 120 that failed, 104 had divergences and 100 failed the R-hat or effective sample size test. Most failed both. Of the 200 non-centred fits, 161 passed and none had a divergence. Of its 39 failures, 34 failed the R-hat or effective sample size test and 5 failed only the energy diagnostic. That diagnostic flags a sampler that cannot move freely between levels of the posterior density. In 37 of the 39, the largest R-hat was 1.02 or less.

The spread of a level across states decides which form samples well. It is the standard deviation across states of a state's log prevalence, or of its log ratio. The table counts the fits that passed, by the smaller of the two simulated spreads:

| Smaller spread | Simulations | Centred fits that passed | Non-centred fits that passed |
| --- | --- | --- | --- |
| Below 0.1 | 83 | 5 | 66 |
| 0.1 to 0.2 | 58 | 28 | 45 |
| 0.2 or more | 59 | 47 | 50 |
| All | 200 | 80 | 161 |

The centred form samples each programme's prevalence and each state's certificate prevalence. The counts fix these closely. When a spread is small beside the counts' own noise, the sampler must pass through a narrow region near a spread of zero, and it diverges there. The non-centred form samples each state's offset from the shared level instead. Its pass rate falls as the larger of the two spreads grows: from 88% in the quarter of simulations with the smallest values to 68% in the quarter with the largest. In every quarter it passed more often than the centred form.

The main fit puts the spreads at 0.21 for prevalence and 0.43 for the ratio. In 19 simulations the prevalence spread lay between 0.15 and 0.3 and the ratio spread between 0.3 and 0.6. Of those, 16 centred fits and all 19 non-centred fits passed.

With four fits at a time, the centred run took 61 minutes and the non-centred run 49. A non-centred fit took a median of 51 seconds and a centred fit 43 seconds. Centred fits with many divergences took longest.

### The intervals hold the true values at their stated rates

Each figure is the share of true values inside the 89% interval, pooled over the states in a group. The states of one simulation share a fit, so the standard error in brackets comes from the spread between simulations.

| Quantity | States | Centred, all 200 fits | Centred, 80 that passed | Non-centred, all 200 fits | Non-centred, 161 that passed |
| --- | --- | --- | --- | --- | --- |
| Ratio in 2020 | With a programme | 0.899 (0.007) | 0.890 (0.012) | 0.898 (0.008) | 0.901 (0.007) |
| Ratio in 2020 | Without | 0.898 (0.008) | 0.887 (0.011) | 0.899 (0.007) | 0.893 (0.008) |
| Surveillance prevalence in 2020 | With a programme | 0.899 (0.010) | 0.895 (0.016) | 0.896 (0.010) | 0.902 (0.011) |
| Surveillance prevalence in 2020 | Without | 0.896 (0.009) | 0.875 (0.011) | 0.894 (0.009) | 0.891 (0.010) |
| Ratio trend | With a programme | 0.887 (0.006) | 0.880 (0.010) | 0.889 (0.006) | 0.891 (0.007) |
| Ratio trend | Without | 0.886 (0.007) | 0.879 (0.012) | 0.884 (0.007) | 0.886 (0.008) |

For the 20 shared and national quantities over all fits, 89% coverage ran from 0.850 to 0.935 in the centred run and from 0.860 to 0.935 in the non-centred run. Each has a standard error near 0.02. The 50% intervals held between 46% and 51% of the true state values in both runs.

The rank test flagged no quantity in the centred run and one in the non-centred run, South Carolina's ratio, at a p-value below 0.01. Chance alone would flag about 1.7 of the 173. Among the fits that passed, it flagged four quantities in the centred run and the same one in the non-centred run.

### The ranks lean one way where fits failed

Across all 200 fits, the ranks of a few related quantities lean one way, by the same amount in both runs. The posterior tends to sit below the true prevalence level. It tends to sit above the true ratio level, the true case-finding effects and the true ratios. For the shared prevalence level, the mean rank fraction was 0.547 in the centred run and 0.546 in the non-centred run, where even ranks give 0.5. Its z-statistic was 2.3 and 2.2. These quantities move together, so the lean amounts to about one test.

The lean comes from the fits that failed validation. In the 161 simulations whose non-centred fit passed, the mean rank fraction was 0.525 for the prevalence level and 0.490 for the ratios of states with a programme. In the 39 whose non-centred fit failed, the same figures were 0.63 and 0.40.

The two forms gave almost the same ranks on the same counts, with a correlation of 0.99. In those 39 simulations, the draws of both forms sit on the same side of the true values. Draws that explored the whole posterior would not. Both forms probably miss the same part of the posterior there, and validation of the non-centred fits flagged it. The centred form passed validation in 11 of the 39. Its 80 passing fits lean at least as much as all 200: the mean rank fraction of the prevalence level is 0.571 in the 80 and 0.547 in the 200.

A slow test compares the simulator's prior draws with the model's on the tracked design, for all 173 quantities. It finds no difference, so a mismatch between the two is an unlikely cause.

### Both forms give the same estimates for the real counts

| Level form | Draws kept per chain | Tuning steps | Target acceptance | Numerical validation | Largest R-hat | Smallest effective sample size |
| --- | --- | --- | --- | --- | --- | --- |
| Centred | 4,000 | 2,000 | 0.99 | Passed | 1.002 | 1,782 |
| Non-centred | 4,000 | 2,000 | 0.99 | Passed | 1.003 | 1,921 |
| Centred | 1,500 | 1,500 | 0.95 | Failed | 1.008 | 321 |
| Non-centred | 1,500 | 1,500 | 0.95 | Failed | 1.016 | 664 |

These are the four full fits of [the runs](#the-runs). The non-centred fit at the default settings failed on the R-hat of the shared ratio level. At the settings of the checks, the two forms agree. The largest shift in the mean of a shared quantity was 1% of the width of its interval. No interval's width changed by more than 3.5%. State ratios moved by a median of 0.07% and by at most 0.5%. The national ratio moved by under 0.1% in every year.

### What the calibration shows

Where the fits pass validation, the code and the sampler pass the calibration. Coverage matches the stated rates, and the rank tests flag no more quantities than chance would. The check covers the NumPy simulator, the PyMC model, the hidden-cell likelihood and the tables that read the draws. It does not show that the model describes the real counts.

Validation matters. Ranks lean where it failed, and the non-centred form's validation picked out those fits. Over the range of the priors, the non-centred form passed twice as often as the centred form and never diverged. For the real counts, both forms pass at the settings of the checks and give the same estimates. The non-centred form is therefore the default, and the checks and scenarios in this note use it. [What changed](#what-changed-on-19-december-2026) gives the effect of the change on their results.

## What the results mean under the design note's rules

The design note says that checks 6, 7 and 8 matter most, and it gives two rules.

- **If check 7 fails, do not extend results to the country.** Coverage was 90% against a stated 89%, so the check did not fail. Under the rule, stage 1 results can extend to states without a programme. The reference comparison limits what that means. For those states the model supplies a typical prevalence with a wide interval, not a value specific to the state. The check also cannot test whether states without a programme differ from states with one.
- **If check 6 favours a trend, report the DSP009 drift scenarios beside the constant-recording fits.** The log score favours the trend by 1.9 standard errors, on the strength of five states. The published national totals fall short of both models. Together these give modest evidence that certificate prevalence fell after 2020 by more than a constant ratio allows. Under the rule, the drift scenarios belong beside the constant-recording fits. A ratio trend alone does not show that recording changed.

The design note gives no rule for checks 8 and 9. Check 8 found no conflict between the fit and the registries, on little independent evidence. Check 9 supports the rule that drops the earlier window of a programme whose recorded definition changed.

The design note gives no rule for check 3. The calibration supports two readings. Trust a fit only when it passes numerical validation. Use the non-centred form, which is now the default.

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

The results also raise seven points to follow up. None has been tested.

- A straight-line trend may not suit a fall that came mostly between 2020 and 2021. A scenario with a step in the ratio would test this. Florida is a second case: its certificate prevalence was low from 2016 to 2022 and rose in 2023.
- The model links a state's certificate prevalence to its surveillance prevalence by treating prevalence and the ratio as independent. The withheld counts gave that link no support. A scenario that lets the two state terms correlate would test it.
- New Mexico's zero count in 2024 needs a check against CDC WONDER.
- The steps in Colorado, Kansas, Michigan and Mississippi need a check against each programme's own account of its methods. The design note records that for six of the nine programmes with a dropped window, the profiles in both releases come from the directory.
- The profiles record the New York registry and its release totals as counting different outcomes, yet their counts nearly match. The New York profile needs review.
- The form of check 10 in the design needs births by state, year and single year of maternal age, and certificate counts by state and maternal age. The repository holds neither.
- In the 39 simulations where the non-centred fit failed, both forms leaned the same way. Longer tuning, or a form that separates the prevalence level from the programme-type effects, may show what they miss.

## Status of the design note's checks

| Check | Status on 19 December 2026 |
| --- | --- |
| 1. Numerical validation | Run on every fit. Every fit of the real counts used for results passed. The calibration reports the fits of simulated counts that failed. |
| 2. Prior predictive checks | The fit script writes prior ranges beside the observed ranges. This note does not review them. |
| 3. Simulation recovery | Recorded here: ranks and interval coverage over 200 simulations, for each form of the state levels. A slow test also recovers known values on the real design. The case for `sigma` and `k` waits for stage 2. |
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
- The 60 windows come from 36 states. With so few independent units, coverage of 90% is an imprecise estimate.
- The forward fits use five years of certificate counts. Their releases, programmes and windows differ from the main fit's. The result bears on the form of the model, not on the main fit's estimates.
- The standard error of the log score difference assumes that the sum over states is roughly normal. Five states dominate the sum, so the approximation is rough.
- A hidden count enters the scores only through the chance of a count from 1 to 9.
- The log score of a count far outside its interval is unstable between runs. For Massachusetts in 2018–2022 it was −25, −39, −18, −31 and −24 in five runs. This note therefore gives no summed log score for the leave-one-state-out check.
- The band for the live births of an earlier or other total was set after seeing the totals. A total for about 85% of a state could still pass, because births fell between the windows.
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
- The calibration draws from the priors, so most simulated counts are unlike the real ones. Its results bear most on the fits near the real counts, and only 19 simulations had spreads near the main fit's.
- The calibration ran once, with 200 simulations. A lean of a few hundredths in the mean rank fraction is hard to tell from chance at that size.
- Numerical validation does not establish the model's assumptions. The model describes states, not births, and it does not validate the `ds_pred_missing*` flags.

## Reproduction and outputs

Run from the repository root. The inputs are tracked, so the runs need no database or download:

```bash
uv run python scripts/fit_state_ratio_model.py --draws 4000 --tune 2000 --target-accept 0.99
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
uv run python scripts/check_state_ratio_heldout.py --check strata linked-studies --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/check_state_ratio_calibration.py --jobs 4 --level-form centred --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/check_state_ratio_calibration.py --jobs 4 --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/fit_state_ratio_model.py --draws 1500 --tune 1500 --target-accept 0.95
```

```bash
uv run python scripts/fit_state_ratio_model.py --level-form centred --draws 4000 --tune 2000 --target-accept 0.99
```

```bash
uv run python scripts/fit_state_ratio_model.py --level-form centred --draws 1500 --tune 1500 --target-accept 0.95
```

The held-out checks ran beside the other runs, so two jobs shared the machine and each took longer than it would alone. The held-out checks took 44 minutes and the ten scenario fits 12 minutes. The full fit, checks 8 and 9, and checks 10 and 11 took about a minute each. The calibration runs took 61 and 49 minutes. Without `--check`, the held-out command runs all six checks. The two fit commands with 1,500 draws use the default settings of 19 December 2026, which failed numerical validation here in both forms. Those runs gave no sampler options. The commands now state the values, because the default changed on 23 December 2026. The fit and calibration commands return a non-zero status when a fit fails numerical validation, as the two fits at the default settings and both calibration runs did.

The table of certificate counts by race was [replaced on 23 December 2026](20260803-cdc-wonder-state-level-feasibility.md#hidden-counts) to protect hidden counts. The counts and births that check 10 reads are the same in both tables. We did not rerun the check, because its saved fit is not kept. Its settings and manifest still name the old table.

Each manifest records the hash of every input file and of the main source files. The runs come from three revisions of the code. A code review changed some files between the second and the third. The commits named below, and in the manifests, belong to pull request #159. It was merged as one commit, `43c0542`, so a clone of the main branch does not hold them.

- **The centred full fits** used uncommitted code on base revision `13316aa`, as did the centred runs of the checks and scenarios. That code added the rule on the coverage of earlier and other totals. Their hashes match the files of commit `34e99f2`. The outputs of the centred checks and scenarios are at commit `32be791`.
- **The calibration runs** used uncommitted code on base revision `34e99f2`. That code added the calibration and the option for the form of the state levels. It left the centred form unchanged: a refit of the centred full fit with the option in place reproduced the retained parameter table to every digit. The centred calibration ran before the option existed. Its settings record no level form, and its hash for the calibration script matches no committed file. The script has gained only the option since. The hashes of the non-centred calibration match the files of commit `3be9a88`.
- **Fixes after a code review**, in commit `32be791`, changed `state_ratio_data.py`, `state_ratio_calibration.py` and the calibration script. The input rules now reject a total whose period ends before it starts. No tracked total has such a period. The calibration now checks `--rank-draws` and the surveillance likelihood before any fit, and keeps the finished simulations when one fails. Neither change alters a figure of the calibration runs.
- **The runs with the non-centred default** used uncommitted code on base revision `32be791`. That code made the non-centred form the default. It also raised the draws and the target acceptance of the slow recovery test, whose fits fell just below the effective sample size threshold in the non-centred form. The hashes of these runs match the files of the merged commit `43c0542`.

Repeats of the fit and of shorter held-out runs gave identical tables while the compiled model stayed in the local compile cache. With an empty cache the model was compiled again and the draws differed, as they would with another seed. The two non-centred full fits here repeated the draws of the earlier non-centred fits to every digit. Expect small differences from the figures here on another machine.

The [retained outputs](data/20261218-state-ratio-heldout-checks/) are:

| Directory | Contents |
| --- | --- |
| `full_fit/` | Settings, numerical validation and manifest of the full fit, with `tables/fit_checks.csv`, `tables/hidden_totals.csv`, `tables/parameters.csv`, `tables/surveillance_fit.csv`, `tables/state_ratios.csv` and `tables/national_ratio.csv` |
| `full_fit_default_settings/` | Settings, numerical validation and manifest of the full fit at the fit script's default settings, which failed numerical validation |
| `full_fit_centred/` | The same files as `full_fit/` for the full fit with the centred form |
| `full_fit_centred_default_settings/` | The same for the centred form at the fit script's default settings, without tables |
| `heldout/` | Settings, status and manifest of the held-out run |
| `heldout/leave_one_state_out/` | `windows.csv` holds each withheld window beside its prediction, scores and reference prediction. `summary.csv` and `fits.csv` hold the scores by group and the validation of each fit. |
| `heldout/forward/` | `cells.csv` holds each withheld state-year count beside both models' predictions. `summary.csv`, `year_totals.csv`, `comparison.csv` and `fits.csv` hold the scores, the national totals, the log score difference and the validation of each fit. `windows.csv`, `excluded_totals.csv` and `rules.json` record the surveillance counts that the forward fits used. |
| `comparisons/` | Settings, status and manifest of the run of checks 8 and 9, with the validation of its fit in `full_fit/fits.csv` |
| `comparisons/registries/` | `years.csv` holds each registry count beside its prediction, and the observed ratio beside the fitted ratio. `trends.csv` holds the annual changes. `summary.csv` holds the scores by registry. `window_overlap.csv` holds the registry cases summed over each fitted window. |
| `comparisons/other_releases/` | `windows.csv` holds each total beside its prediction, with its overlap with the fit. `summary.csv` holds the scores by group. `excluded_totals.csv` lists the totals left out. |
| `scenarios/` | Settings, status and manifest of the scenario run. `scenarios.csv` holds each scenario's change, its counts and its numerical validation. `headline.csv` sets the main quantities side by side. `parameters.csv`, `national_ratio.csv` and `state_ratios.csv` hold each scenario's results beside the main fit's. `state_shifts.csv` summarises how far the state ratios move. `windows.csv` and `excluded_totals.csv` record the surveillance totals that each scenario used and left out. `ratio_by_programme_type.csv`, `surveillance_fit.csv` and `fit_checks.csv` hold each scenario's fit tables. |
| `strata_and_linked_studies/` | Settings, status and manifest of the run of checks 10 and 11, with the validation of its fit in `full_fit/fits.csv` |
| `strata_and_linked_studies/strata/` | `age_groups.csv` holds each fitted window beside its counts by age group, the predicted split and the two reference predictions. `age_summary.csv` holds the coverage, the rate ratios and the reference errors by group. `age_relation.csv` holds the comparison of the fit's prevalence with maternal ages. `race_groups.csv` holds each programme's counts for the two race groups beside the predicted split. `race_summary.csv` holds the pooled value beside the December estimate. |
| `strata_and_linked_studies/linked_studies/` | `studies.csv` holds each study beside the fit's ratio for its state, for three programme types |
| `calibration_centred/`, `calibration_non_centred/` | Settings, status and manifest of each calibration run. `simulations.csv` holds each simulation's seeds, its numerical validation and the size of its counts. `quantities.csv`, `variables.csv` and `rank_histogram.csv` hold the summaries for all fits and for the fits that passed. `ranks.csv` is not retained, at 6 MB for each run. |

The manifest of the full fit lists every file that the run wrote, including files not retained here. Figures that are not in a summary table are counts and sums over the rows of `windows.csv` and `cells.csv`. These include the list of misses, the width of the intervals and the log score difference by state. For checks 8 and 9 they include the first and last ratios, the counts in the middle half of their predictions, and the row for the 2024 release with programmes in the fit. For the scenarios they include the changes in each state's ratio against its own programme type, the widths of intervals and the percentage changes, all from `state_ratios.csv`, `national_ratio.csv` and `parameters.csv`. For check 10 they include the misses by programme type, the range of the rate ratios, the share of cases with a stated age and the states outside their interval, from `age_groups.csv` and `race_groups.csv`. The Massachusetts counts by race and ethnicity come from the tracked estimates file. National and state certificate prevalence, the certificate changes over other spans of years and California's births come from the tracked CDC WONDER files in `data/`. The prevalence of a fitted window comes from `full_fit/tables/surveillance_fit.csv`. For the calibration, the pass rates by spread pair `simulations.csv` with each simulation's true spreads. Those follow from the prior seed in `simulations.csv` through `draw_prior`, with no fit. The mean ranks of the fits that failed follow from the summaries for all fits and for the fits that passed. The correlation between the two runs' ranks comes from `ranks.csv`. The comparison of the two forms on the real counts uses the tables in `full_fit/` and `full_fit_centred/`.
