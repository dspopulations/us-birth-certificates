> [!NOTE]
> AI-assisted draft by Claude Code (Fable 5.2).

# Held-out checks of the stage 1 state ratio model

Results dated 18 December 2026, from one run of the two checks on the working defaults of `SSR001`. No fit of this model has been reviewed. Do not report its estimates from this note.

## Summary

The [design note](20261217-state-surveillance-model-design.md) lists twelve checks for the state-level model. This note records checks 6 and 7. Each withholds counts from the fit and compares them with the model's predictions. The [model inventory](../docs/models/README.md#state-ratio-model) describes the model and both checks.

- **Every fit used for these results passed numerical validation.** That covers 36 leave-one-state-out fits, two forward fits and the full fit. Validation tests the sampler, not the model's assumptions.
- **Withheld surveillance counts fell inside the predictive interval at the stated rate.** The 89% interval held 55 of 61 withheld counts (90%). The intervals are wide. The upper limit is about twice the lower.
- **The predictions were no closer than a pooled rate.** The model's mean absolute log error was 0.18. A pooled rate from the other states gave 0.17. A state's certificate counts and programme type did not improve the prediction of its surveillance count.
- **Four states fell outside their intervals.** Massachusetts lay far above its prediction in both periods and Wisconsin lay below in both. Maryland and Mississippi each missed in 2018–2022.
- **A trend in the ratio predicted 2021–2024 certificate counts slightly better than a constant ratio.** The summed log score differed by 7.8 with a standard error of 4.0. Five states account for almost all of the difference.
- **Both models predicted more recorded cases in 2021–2024 than certificates held.** The predicted national totals were 5% to 8% above the published totals. National certificate prevalence was 5% lower in 2021–2024 than in 2016–2020.
- **The design note's rules point to two actions, both on weak evidence.** Check 7 did not fail, so results can extend to states without a programme, with wide intervals. Check 6 favours a trend, so the DSP009 drift scenarios belong beside the constant-recording fits. The design note set no pass marks in advance, so both readings need review.

The ratio is certificate prevalence divided by surveillance prevalence. It is not recording sensitivity, the share of affected live births that certificates record. These checks test prediction. They do not show what the ratio means, and they cannot show which births were missed.

## How the checks score a prediction

- **Predictive interval.** The range that holds the middle 89% of the counts the model predicts for a withheld count. Coverage is the share of withheld counts inside their intervals. If the model states its uncertainty correctly, coverage is close to 89%.
- **Log error.** The log of predicted over observed. A value of 0.1 means a prediction about 10% too high. The mean shows bias. The mean of the absolute values shows the typical size of an error.
- **Log score.** The log of the probability that the model gave to the observed count. A higher score is better.
- **Hidden count.** A certificate count from 1 to 9, which CDC WONDER does not show. It has no interval and no log error. Its log score is the log of the predicted chance of a count from 1 to 9.
- **Reference prediction.** A prediction that uses no model. It applies the pooled rate of the other states' fitted windows to the live births of the withheld window.
- **Numerical validation.** A test of the sampler. It needs an R-hat below 1.01, an effective sample size of at least 400, no divergences and an energy diagnostic of at least 0.3. R-hat compares the chains with each other. The effective sample size is the number of independent draws that the chains are worth. A divergence is a sampler step that failed and can bias a fit.

## The runs

| Run | Fits | Draws kept per chain | Tuning steps | Target acceptance | Numerical validation |
| --- | --- | --- | --- | --- | --- |
| Full fit | 1 | 1,500 | 1,500 | 0.95 | Passed |
| Held-out checks | 36 leave-one-state-out fits and 2 forward fits | 4,000 | 2,000 | 0.99 | All 38 passed |

Every fit used four chains, the nutpie sampler and seed 47. Target acceptance is a sampler setting. A higher value makes the sampler take smaller steps, which usually removes divergences.

Across the 36 leave-one-state-out fits, the largest R-hat was 1.007 and the smallest effective sample size was 1,283. The two forward fits had R-hat values of 1.004 and 1.003 and effective sample sizes of 1,592 and 1,368. No fit had a divergence.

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

## What the results mean under the design note's rules

The design note says that checks 6, 7 and 8 matter most, and it gives two rules.

- **If check 7 fails, do not extend results to the country.** Coverage was 90% against a stated 89%, so the check did not fail. Under the rule, stage 1 results can extend to states without a programme. The reference comparison limits what that means. For those states the model supplies a typical prevalence with a wide interval, not a value specific to the state. The check also cannot test whether states without a programme differ from states with one.
- **If check 6 favours a trend, report the DSP009 drift scenarios beside the constant-recording fits.** The log score favours the trend by 1.9 standard errors, on the strength of five states. The published national totals fall short of both models. Together these give modest evidence that certificate prevalence fell after 2020 by more than a constant ratio allows. Under the rule, the drift scenarios belong beside the constant-recording fits. A ratio trend alone does not show that recording changed.

The design note set no pass marks before the runs. Treat both readings as proposals for review.

The results also raise four points to follow up. None has been tested.

- A straight-line trend may not suit a fall that came mostly between 2020 and 2021. A scenario with a step in the ratio would test this.
- The model links a state's certificate prevalence to its surveillance prevalence by treating prevalence and the ratio as independent. The withheld counts gave that link no support. A scenario that lets the two state terms correlate would test it.
- Massachusetts lies outside the shared distribution of prevalence. The design note's scenario without Massachusetts would show how much it moves the results.
- New Mexico's zero count in 2024 needs a check against CDC WONDER.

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
| 8 to 12 | Not built. |

## Limits

- The checks ran with one seed and one set of priors. The reference programme type and the other working defaults are open decisions in the design note. No scenario was refitted.
- The leave-one-state-out check uses states with a programme to stand in for states without one. If the two groups differ, the check cannot show it.
- The 61 windows come from 36 states. With so few independent units, coverage of 90% is an imprecise estimate.
- The forward fits use five years of certificate counts. Their releases, programmes and windows differ from the main fit's. The result bears on the form of the model, not on the main fit's estimates.
- The standard error of the log score difference assumes that the sum over states is roughly normal. Five states dominate the sum, so the approximation is rough.
- A hidden count enters the scores only through the chance of a count from 1 to 9.
- The log score of a count far outside its interval is unstable between runs. For Massachusetts in 2018–2022 it was −25, −39 and −18 in three runs. This note therefore gives no summed log score for the leave-one-state-out check.
- Numerical validation does not establish the model's assumptions. The model describes states, not births, and it does not validate the `ds_pred_missing*` flags.

## Reproduction and outputs

Run from the repository root. The inputs are tracked, so the runs need no database or download:

```bash
uv run python scripts/fit_state_ratio_model.py
```

```bash
uv run python scripts/check_state_ratio_heldout.py --draws 4000 --tune 2000 --target-accept 0.99
```

The fit took under a minute and the held-out checks took 19 minutes. The runs used uncommitted code on base revision `ecf3b11`. Each manifest records the hash of every input and source file. Those hashes match the files in commit `8037ad7`. A later fix changed only how the two scripts write file paths in a manifest on Windows.

Repeats of the fit and of shorter held-out runs gave identical tables while the compiled model stayed in the local compile cache. With an empty cache the model was compiled again and the draws differed, as they would with another seed. Expect small differences from the figures here on another machine.

The [retained outputs](data/20261218-state-ratio-heldout-checks/) are:

| Directory | Contents |
| --- | --- |
| `full_fit/` | Settings, numerical validation and manifest of the full fit, with `tables/fit_checks.csv`, `tables/hidden_totals.csv`, `tables/parameters.csv` and `tables/surveillance_fit.csv` |
| `heldout/` | Settings, status and manifest of the held-out run |
| `heldout/leave_one_state_out/` | `windows.csv` holds each withheld window beside its prediction, scores and reference prediction. `summary.csv` and `fits.csv` hold the scores by group and the validation of each fit. |
| `heldout/forward/` | `cells.csv` holds each withheld state-year count beside both models' predictions. `summary.csv`, `year_totals.csv`, `comparison.csv` and `fits.csv` hold the scores, the national totals, the log score difference and the validation of each fit. `windows.csv`, `excluded_totals.csv` and `rules.json` record the surveillance counts that the forward fits used. |

The manifest of the full fit lists every file that the run wrote, including files not retained here. Figures that are not in a summary table are counts and sums over the rows of `windows.csv` and `cells.csv`. These include the list of misses, the width of the intervals and the log score difference by state. National and state certificate prevalence come from the tracked CDC WONDER files in `data/`.
