> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Claude Code (Fable 5.2).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-5).

# Bayesian accounting model inventory

DSP identifiers record the order of model development. A larger number does not mean a preferred model. These aggregate models are separate from the [three-stage selection model](../../src/dspopulations_us_birth_certificates/selection/README.md). The [state ratio model](#state-ratio-model) `SSR001` is a further family with its own inputs and command.

For true Down syndrome probability `q`, recording sensitivity `s` and false-positive probability `f`, the recorded probability is `q*s + (1-q)*f`. Certificate counts constrain this recorded probability. External information and structural assumptions constrain its components.

## Model roles

| Model | Age resolution | Recording | Prevalence or reduction | Role |
| --- | --- | --- | --- | --- |
| DSP001 | Seven bands | Constant | Annual reduction priors | Original baseline and age-discretisation sensitivity |
| DSP002 | Seven bands | Centred year offsets | Annual reduction priors | Year-recording sensitivity at band resolution |
| DSP003 | NCHS single-age codes | Constant | Smooth age reduction calibrated to annual margins | Age-allocation diagnostic |
| DSP004 | NCHS single-age codes | Constant | Annual reduction priors | Simple exact-age reference structure |
| DSP005 | NCHS single-age codes | Centred year offsets | Annual reduction priors | Year-recording sensitivity to DSP004 |
| DSP006 | NCHS single-age codes | Revised and unrevised levels | Annual reduction priors | Certificate-revision control |
| DSP007 | NCHS single-age codes | Constant | Surveillance-anchored annual prevalence | Direct prevalence anchor |
| DSP008 | NCHS single-age codes | Revised and unrevised levels | Surveillance-anchored annual prevalence | Anchor with revision control |
| DSP009 | NCHS single-age codes | Revision levels and post-anchor drift | Surveillance-anchored annual prevalence | Sensitivity to post-window allocation |
| DSP010 | NCHS single-age codes | Revision levels and anomaly-panel factor | Surveillance-anchored annual prevalence | Additional recording evidence under control-condition assumptions |

"Exact age" is shorthand. Code 12 pools ages 10–12 and code 50 pools ages 50 and over. The Morris curve uses representative ages 12 and 50 at those endpoints.

DSP004 replaces the broad-band approximation with a simpler exact-age reference. It is not a claim of adequate age fit or identified prenatal reduction. The historical fits still missed broad-age margins. DSP003 can absorb that pattern into reduction while holding recording constant; a better fit does not establish that allocation as the mechanism.

## Fitting and reporting

```bash
uv run python scripts/fit_core_reduction_model.py DSP004 --profile reporting --render
uv run python scripts/fit_core_reduction_model.py DSP008 --years 2004-2024 --profile reporting --draws 4000 --tune 4000 --target-accept 0.99 --render
uv run python scripts/fit_core_reduction_model.py --help
```

Use a range that crosses the 2004–2015 certificate phase-in to study revision-specific recording. All DSP models use `docs/models/selection_core_reduction/index.qmd`. The CLI copies it into `output/selection_core_reduction/<model_id>/<timestamp>/`. See the [workflow](../modelling-workflow.md) for inputs and checks.

Each posterior draw of the expected total is `sum(N_cell*q_cell)`. Its interval describes uncertainty in expected burden. It does not include the additional uncertainty in the unknown realised count. Older `true_count_*` names are compatibility aliases.

### Sampler settings

These settings passed numerical validation for every model in the [December 2026 refits](../../notes/20261219-dsp-refits.md), with four nutpie chains:

| Models | Draws | Tuning steps | Target acceptance |
| --- | ---: | ---: | ---: |
| DSP001–DSP006 | 1,500 | 1,500 | 0.95 |
| DSP007–DSP009 | 4,000 | 4,000 | 0.99 |
| DSP010 | 4,000 | 6,000 | 0.995 |

The `reporting` profile gives the first row. Pass `--draws`, `--tune` and `--target-accept` for the others. DSP004 with doubled reduction prior widths needed the DSP010 settings. If a fit fails validation narrowly, fit it once more at the DSP010 settings. A pass shows that the sampler converged, not that the model's assumptions hold.

The refits replace the August 2026 fits, which predate the September 2026 [code-review fixes](../../notes/20260905-dsp-code-review-fixes.md) and have no `validation.json`. The refits have not been reviewed.

## Reduction-prior sensitivities

DSP001–DSP006 use the reduction-rate CSV. Its source derivation is incomplete, and its extrapolated tail remains an assumption. The working logit standard deviations are 0.20 before 2020 and 0.45 from 2020. The 2019 value also appears to be extrapolated. A line fitted to the CSV for 2008–2018 predicts 0.37237 for 2019, which is the value the CSV holds. The CSV then rises by the same slope, 0.00596 a year, to 2024. So the 2019 prior has the narrow width although its value is not from observed data. Whether the wider prior should start in 2019 is an [open decision](../../plans/2026-12-19-dsp-refits.md#decisions-before-the-runs) for the next refit.

DSP004 exposes:

- `--reduction-error-correlation`, which correlates annual logit errors while preserving their marginal variances;
- `--reduction-calibration-shift-logit`, which shifts all annual prior centres;
- the false-positive and reduction-width controls shared by the fitting CLI.

The defaults are independent errors and zero shift. These values are working assumptions. The [calibration analysis](../../notes/20260803-dsp004-coherent-surveillance-calibration.md) found material changes in total and recording under alternative scenarios. Report scenarios separately. Their outer range is not a credible interval and their draws must not be pooled without justified probabilities.

## Surveillance-anchored models

DSP007–DSP010 model annual log prevalence. The CLI weights each surveillance window by annual birth counts, including years outside the fitted range. Missing weights stop the run. The observation model uses a joint Normal likelihood on log prevalence.

The default error correlation is derived from overlapping window weights. It represents shared annual errors of equal variance; it is not a measured surveillance covariance and does not account for every common bias. Check independent errors, partial overlap and non-overlapping windows as sensitivities.

The starting prevalence prior has median 0.0013 and log-scale standard deviation 0.25. The observation standard deviation is fixed at 0.05 by default. Neither scale is a measured source uncertainty. Vary them before reporting estimates. Estimating the observation scale can weaken the anchor and permit a high-prevalence, low-recording solution.

```bash
uv run python scripts/fit_core_reduction_model.py DSP008 --years 2004-2024 --profile reporting --draws 4000 --tune 4000 --target-accept 0.99 --anchor-obs-sigma-fixed 0.10
uv run python scripts/audit_anchored_chain_health.py --strict
```

Inspect `validation.json` as well as the per-chain audit. A numerical pass does not establish source accuracy or separate prevalence from recording.

## DSP009 post-window drift

A surveillance point centred on 2018 covers 2016–2020. It supplies no direct prevalence observation for 2021–2024. DSP008 holds recording constant in those years. DSP009 allows recording to drift, so its split between prevalence and recording depends on prior scales.

| Setting | Assumption |
| --- | --- |
| `--recording-s-drift-sigma 0` | No post-window recording drift; reproduces DSP008's recording structure |
| Default drift scale 0.06 | Both prevalence and recording can change |
| `--recording-s-drift-sigma 0.15` | Wider drift; a recording fall of the pooled registry size is within one prior SD by 2024 |
| `--anchor-forecast-flat --recording-s-drift-sigma 0.20` | Prevalence stays at its last anchored level; recording can change |

Report these allocation checks with a drifted fit. `scripts/run_dsp009_drift_scenarios.py` fits all four settings with the same cohort, years and seed. It compares expected live births and recording with the pooled registry trend in the [surveillance recording note](../../notes/20261211-surveillance-recording-evidence.md#what-this-means-for-the-bayesian-models). `recording_s` is the reference revised-certificate sensitivity. `recording_s_drift_ratio` compares the final year with that anchored-era level. See the [drift note](../../notes/20260804-dsp009-post-anchor-recording-drift.md).

## DSP010 anomaly panel

DSP010 uses recorded congenital-anomaly rates from 2016 onward as an additional observation channel. Its control conditions are hypospadias, cleft palate alone, cleft lip with or without cleft palate, and limb reduction. Their changes can inform recording only under assumptions about their own prevalence, prenatal reduction and shared recording behaviour.

The controls disagree. The model allows condition-specific trends and an uncertain Down syndrome loading. The descriptive heterogeneity calculation omits some within-condition uncertainty, so its Q and I-squared values should not be treated as exact evidence about a shared factor.

The pinned condition table supplies Texas surveillance trends for three controls. It supplies no hypospadias trend. These fixed offsets do not propagate source uncertainty or establish national transport. Setting `--panel-prevalence-trend-sigma 0` imposes zero remaining shared prevalence trend; it is still an assumption.

A loading of one means equal changes in **log odds**, not equal proportional changes in sensitivity. `recording_s_panel_ratio` compares the final year with the panel reference year. It spans a different period from DSP009's drift ratio; compare annualised changes or counts on the same period.

```bash
uv run python scripts/fit_core_reduction_model.py DSP010 --years 2004-2024 --profile reporting --panel-conditions-csv data/us-births-anomaly-panel-conditions-pinned.csv --panel-prevalence-trend-sigma 0 --draws 4000 --tune 6000 --target-accept 0.995 --random-seed 20260804
```

This reproduces the historical specification's settings with the current code, not its historical results. Compare the default table, a non-zero shared prevalence trend and alternative loadings. More tuning may be needed even with no divergences. See the [panel design](../../notes/20260804-dsp010-anomaly-panel-recording-factor.md) and [trend-source check](../../notes/20260804-dsp010-control-prevalence-trend-pins.md).

## Race calibration remains unresolved

An audit in August 2026 compared race-specific surveillance windows with the DSP004 fit of 2016–2024. One window has every year in the fit. It is centred on 2018. The window centred on 2016 needs years before the fit starts. The source pools numerator and denominator counts across each window; an equal-year mean of rates is not the same quantity.

Category mapping, denominator differences, source covariance and overlap with national evidence remain unresolved. The audit marked every window as unsuitable for calibration. Its comparisons do not establish temporal replication or authorise a race-specific calibration. See the [audit note](../../notes/20260803-dsp004-race-surveillance-audit.md).

The repository no longer holds the audit script, because it accepted only the August 2026 fits. For a later fit, write a new audit that reads the fit's `validation.json`. First agree the window, case definition, race groups and birth denominators.

## State ratio model

`SSR001` is stage 1 of the [state-level design](../../notes/20261217-state-surveillance-model-design.md). It is not a DSP model. It reads state counts from tracked aggregate files and no record-level data:

- CDC WONDER certificate counts by state and year for 2016–2024. The source hides counts from 1 to 9.
- NBDPN surveillance counts by programme and multi-year window, from the 2019 and 2026 releases in the [surveillance database](../surveillance-data.md).

For state `s` and year `t`, the model estimates surveillance-scale prevalence `m` and the ratio `r` of certificate prevalence to `m`:

```text
log m[s,t] = a[s] + b[s]*(t-2020)
log r[s,t] = c[s] + d[s]*(t-2020)
surveillance cases ~ NegativeBinomial(live births * window mean of m * exp(u[programme type]))
certificate cases  ~ NegativeBinomial(births * m * r)
```

`m` is the number of cases a programme of the reference type would count per live birth. `u` adds one term for the outcomes a programme counts and one for its case finding. Both terms are zero for the reference type. The default reference counts live births and fetal deaths and uses active case finding. The state terms `a`, `b`, `c` and `d` each come from a shared normal distribution, so a state with few cases borrows from the others. A hidden certificate count contributes the probability of a count from 1 to 9.

The ratio is not recording sensitivity. It also reflects the outcomes a programme counts, its case finding, later diagnoses and wrong entries. For a state with no fitted programme, the certificate counts fix only the product `m*r`. Its ratio then rests on the assumption that it resembles the states with a programme.

```bash
uv run python scripts/fit_state_ratio_model.py
uv run python scripts/fit_state_ratio_model.py --prior-only
uv run python scripts/fit_state_ratio_model.py --keep-changed-definitions
uv run python scripts/fit_state_ratio_model.py --help
```

The four state ratio commands keep 4,000 draws per chain after 2,000 tuning steps, at a target acceptance of 0.99. Other selection models use fewer draws by default. At those lower settings a fit of either form failed numerical validation by a narrow margin. In the non-centred form the shared ratio level mixes slowly. In the centred form the spread of the ratio trend across states does. `--draws`, `--tune` and `--target-accept` replace single settings.

`--output-dir` must name a new or empty directory, so that two runs cannot mix. The status file, `validation.json` for the fit and `status.json` for the other commands, says `running` until the run ends. A run that stops on an error leaves `unfinished` and the reason. A run that is killed leaves `running`.

`--level-form` chooses the variables the sampler moves for the state levels `a` and `c`. The model and its priors are the same in both forms, so only the quality of the sampling differs.

- `non_centred`, the default, moves a standard normal offset for each state, scaled by the spread across states. It samples well when a spread is small. It can mix slowly when a spread is wide and the counts are strong.
- `centred` moves each programme's log prevalence and each state's log certificate prevalence. The counts fix these closely. The form samples badly when the spread of `a` or `c` across states is small beside the counts' own noise. The sampler then diverges near a spread of zero.

The four state ratio commands all take the option. The non-centred form is the default because it passed numerical validation more often in the calibration. The [dated note](../../notes/20261218-state-ratio-heldout-checks.md#simulation-based-calibration) compares the two forms in the calibration and on the real counts.

The default rules follow the design note, with one addition. They keep statewide programmes that appear in the 2026 release. They drop the earlier window of a programme whose recorded outcomes or case finding differ between the two releases. The addition drops an earlier or other total that does not cover the state. The total's own statewide status decides when its release gives one. The status is missing when the repository lacks certificate births for some of the total's years, as it does for the 2018, 2019 and 2022 releases. The total's live births per year must then lie between 0.9 and 1.25 times those of the programme's 2026 window. The band reaches further above 1 because births fell in most states. On the tracked files of 19 December 2026 the addition drops Minnesota's 2012–2016 total, which has 39% of the later window's live births per year. The rules give 36 programmes and 60 windows, with two windows for 24 programmes. A window mean weights years by certificate births when the extract holds every year of the window. Otherwise it weights years equally, since the repository holds state births from 2016 only.

Scenario options change one rule at a time: `--keep-changed-definitions`, `--stated-outcomes-only`, `--single-window`, `--exclude`, `--include-partial`, `--window-weighting equal`, `--likelihood poisson`, `--constant-ratio` and the two `--reference-*` options. Report scenarios side by side. Do not pool their draws. The [scenario command](#scenarios) fits the design's scenarios in one run and compares them.

Each run writes to `output/state_ratio/SSR001/<timestamp>/`:

| File | Content |
| --- | --- |
| `cells.csv`, `windows.csv`, `excluded_totals.csv` | The counts that entered the fit, and each surveillance total left out with its reason |
| `config.json`, `run_config.json`, `manifest.json` | Rules, priors, sampler settings, input hashes and the code version |
| `validation.json` | Numerical validation of free parameters and reported ratios |
| `prior_ranges.csv`, `prior_parameters.csv` | Prior ranges beside the observed ranges they should cover, and prior summaries of the shared parameters |
| `idata.nc`, `summary.csv` | Posterior draws and their diagnostics |
| `tables/national_ratio.csv` | Births-weighted national ratio and surveillance-scale prevalence by year |
| `tables/ratio_by_programme_type.csv` | Relative counts by programme type, and the national ratio against each type |
| `tables/state_ratios.csv` | Each state's ratio, its trend, its surveillance-scale prevalence and its ratio against its own programme type |
| `tables/parameters.csv` | Shared levels, spreads, trends and extra variation |
| `tables/certificate_fit.csv`, `tables/surveillance_fit.csv` | Each count beside its expected value and predictive interval |
| `tables/hidden_totals.csv` | The modelled sum of hidden counts by year beside the sum implied by the national total. The implied sum is left out when it is from 1 to 9, the range the source hides. |
| `tables/fit_checks.csv` | Interval coverage and hidden-cell checks |

Intervals are 89% equal-tailed. The command returns a non-zero status when numerical validation fails. A pass is numerical only.

### Held-out checks

`scripts/check_state_ratio_heldout.py` runs six checks from the design note. Two fit the model without some counts and then predict them. Four share one fit of every count and compare it with counts that the fit did not read.

```bash
uv run python scripts/check_state_ratio_heldout.py
uv run python scripts/check_state_ratio_heldout.py --check leave-one-state-out --states TX MN
uv run python scripts/check_state_ratio_heldout.py --check forward --last-year 2020
uv run python scripts/check_state_ratio_heldout.py --check registries other-releases
uv run python scripts/check_state_ratio_heldout.py --check strata linked-studies
```

The first command runs all six checks. `--check` takes one or more names.

An unknown or repeated code in `--states` stops the run before the first fit. The leave-one-state-out and forward tables are saved after each fit, so a run that stops keeps the fits that finished.

- **Leave one state out.** For each state with a fitted programme, the check withholds its surveillance windows and fits the rest. The fit still sees the state's certificate counts. It then treats the state as it treats a state with no programme. The check predicts the withheld surveillance counts. It tests the step from states with a programme to the rest.
- **Forward in time.** The check fits certificate counts to 2020 and predicts the state counts for 2021–2024. It uses the 2018 and 2024 NBDPN releases, whose windows end by 2020. The main fit's later windows run to 2022 and would show the fit later cases. The check fits a model with a trend in each state's ratio and one with a constant ratio.
- **Annual registries.** Texas, New York and Michigan publish a count for each year. The check fits every count once. It predicts each registry count for 2016 onwards, using the registry's own programme type. It compares the observed ratio of certificate prevalence to registry prevalence with the fitted ratio. It also compares the annual change of each series with the change the fit implies. A registry that prints no live births takes the state's certificate births. The fit estimates the extra spread of surveillance counts from totals of four or five years, and the check applies it to one year. If the extra spread is independent between years, the intervals are too narrow.
- **Other releases.** From the same fit, the check predicts the totals of the 2022 and 2024 NBDPN releases, whose periods are mostly 2014–2018 and 2016–2020. A programme outside the fit enters only when its release marks it statewide. A total of a fitted programme must cover the state, by the rule for the fit. On the tracked files this leaves out South Carolina's 2016–2020 total, which the 2024 release marks as not statewide. `--other-releases` names other releases.
- **Strata.** The design writes this check for stage 2. Stage 1 has no term for maternal age or race, so the check asks whether one prevalence and one ratio per state also describe groups within a state. For maternal age, it predicts how each window's cases divide between mothers under 35 and mothers 35 or over. It uses the window's live births in each group and the rate ratio between the groups, pooled over the other states. It also compares the fit's prevalence with each programme's maternal ages. For race, it predicts how each state's certificate cases divide between non-Hispanic Black and non-Hispanic White mothers. With one ratio per state, that split follows from the groups' births and surveillance rates. The check sets the result beside the December estimate of 0.81.
- **Linked studies.** Two studies linked certificates to the live-born cases a programme held, in metropolitan Atlanta (births 1995–2005) and in Florida (births 2007–2011). The check sets the fit's ratio for Georgia and Florida beside each study's certificate entries per case. The studies cover earlier years, so this tests plausibility only.

The registry and release checks are not independent of the fit. The registries and the other releases come from programmes whose totals are in the fit, and most of their years lie inside a fitted window. The fit also holds the certificate counts. A large error points to revised counts, changed methods or a wrong trend. A small error is weak evidence. Each row records how far it overlaps the fit.

The strata check withholds nothing. Its counts by group come from the tables that give the fitted totals. A state's own level cancels in a split between two groups, so the fit supplies only the extra spread of the counts and the prevalence that is compared with maternal ages. The check reads two more tracked files: `data/surveillance/down-syndrome-estimates.csv` and `data/us-births-wonder-state-race-groups-2016-2024.csv`. The check in the design needs births by single year of maternal age and certificate counts by maternal age. The repository holds neither.

Each prediction has three scores. Coverage is the share of counts inside the 89% predictive interval. The log error is the log of predicted over observed, so 0.1 means a prediction about 10% too high. The log score is the log of the predicted probability of the observed count. A higher log score is better. A hidden certificate count scores the predicted probability of a count from 1 to 9.

Each withheld surveillance window also has a reference prediction that uses no model. It is the pooled rate of the other states' fitted windows, applied to the window's live births. It ignores the state's certificate counts and its programme type. If the model's errors are no smaller than the reference errors, those two inputs add nothing to the prediction for a state without a programme.

The run writes to `output/state_ratio/heldout/<timestamp>/`:

| File | Content |
| --- | --- |
| `leave_one_state_out/windows.csv` | Each withheld window beside its prediction, its scores and the reference prediction |
| `leave_one_state_out/summary.csv` | Coverage and errors overall, by case finding and by outcomes counted, with the reference error |
| `forward/cells.csv` | Each withheld state-year count beside both models' predictions |
| `forward/summary.csv` | Coverage and errors by model and year |
| `forward/year_totals.csv` | Each model's national total by year beside the published total |
| `forward/comparison.csv` | Difference in summed log score between the two models, with its standard error |
| `registries/years.csv` | Each registry count beside its prediction, and the observed ratio beside the fitted ratio |
| `registries/trends.csv` | Annual change of the ratio, registry prevalence and certificate prevalence: observed, fitted and predicted |
| `registries/summary.csv` | Coverage and errors overall, by registry, and inside and outside the fitted windows |
| `registries/window_overlap.csv` | Registry cases summed over each fitted window beside that window's total |
| `other_releases/windows.csv` | Each total beside its prediction, with its overlap with the fit and whether the recorded definition differs |
| `other_releases/summary.csv` | Coverage and errors by release, by number of fitted windows and by changed definition |
| `other_releases/excluded_totals.csv` | Each total left out, with its reason |
| `strata/age_groups.csv` | Each fitted window beside its counts by age group, the predicted split, and reference predictions with and without maternal ages |
| `strata/age_summary.csv` | Coverage of the split, rate ratios and reference errors overall, by release, by outcomes counted and by case finding |
| `strata/age_relation.csv` | Slope, correlation and spread of the fit's prevalence against the rate that maternal ages imply |
| `strata/race_groups.csv` | Each programme's counts for the two race groups beside the predicted split |
| `strata/race_summary.csv` | The pooled ratio for Black mothers relative to White mothers, its range under one ratio per state, and the December estimate |
| `linked_studies/studies.csv` | Each study beside the fit's ratio for its state in the first and last years, for three programme types |
| `*/fits.csv`, `status.json`, `manifest.json` | Numerical validation of each fit with the reason for a failure, the status of the run, and provenance |

Windows from one state share that state's errors, and so do its yearly counts. The standard error in `forward/comparison.csv` therefore treats states as the independent units. A fit that fails numerical validation stays in the tables and is named in `status.json`. The command then returns a non-zero status.

These checks test prediction. A forward check that favours the trend model shows that the ratio changed. It cannot show whether recording changed or the programmes did. If the leave-one-state-out check fails, report results for states with programmes and do not extend them to the country.

### Scenarios

`scripts/fit_state_ratio_scenarios.py` refits the model under the scenarios of check 12 of the design note. A scenario changes one rule or one part of the model. The script sets the fits side by side and compares each with the main fit. It never pools draws across scenarios.

```bash
uv run python scripts/fit_state_ratio_scenarios.py
uv run python scripts/fit_state_ratio_scenarios.py --scenario without-ma overlapping-windows
```

`--scenario` takes one or more names. The main fit always runs, because every comparison needs it. The tables are saved after each fit.

| Scenario | Change from the main fit |
| --- | --- |
| `main` | None |
| `stated-outcomes` | Uses only windows whose source states the outcomes counted. The directory supplies the outcomes of the rest. |
| `without-ma`, `without-fl`, `without-wi` | Leaves out the surveillance windows of one programme. The state keeps its certificate counts. |
| `without-ma-fl-wi` | Leaves out all three programmes. |
| `with-california` | Adds California's programme, which covers part of the state. The fit then assumes that prevalence in the covered counties equals the state's. |
| `keep-changed-definitions` | Keeps the earlier window of a programme whose recorded definition changed. The design names this scenario in its rules, not in check 12. |
| `normal-approximation` | Fits the main windows with the normal distribution described below. |
| `overlapping-windows` | Adds the 2022 and 2024 releases, whose periods share years with the two windows. |

Windows that share years count some of the same cases, so their totals are not independent. The count model treats every total as independent. The last two scenarios therefore give each surveillance total a normal distribution with the mean and variance of the count model. Two totals of one programme are correlated by the number of years they share, divided by the geometric mean of their lengths. Two five-year totals that start two years apart share three years and correlate at 0.6. The certificate counts keep the count model.

`normal-approximation` shows the effect of the approximation alone. Compare `overlapping-windows` with it to see the effect of the added windows. The correlation assumes that two releases print the same cases for a year they share. A release that revises its counts breaks that assumption.

The added releases follow the rules of the main fit. A total enters when its programme is in the fit and its recorded definition matches the 2026 release.

The design also lists other values of `f`, the false-positive rate of the certificate checkbox. Stage 1 has no such term, so that scenario waits for stage 2.

The run writes to `output/state_ratio/scenarios/<timestamp>/`. Every table has a `scenario` column:

| File | Content |
| --- | --- |
| `scenarios.csv` | Each scenario's change, the counts in its fit and its numerical validation |
| `headline.csv` | One row per scenario: the national ratio in the first and last years, and the main shared quantities |
| `parameters.csv` | Shared quantities beside the main fit's, with the difference and whether the scenario's mean lies inside the main fit's interval |
| `national_ratio.csv` | National ratio by year, and relative to the main fit |
| `state_ratios.csv` | Each state's ratio beside the main fit's, with the log of the change |
| `state_shifts.csv` | How far the state ratios move: for every state, for states with the same windows as the main fit, and for states whose windows changed |
| `ratio_by_programme_type.csv`, `surveillance_fit.csv`, `fit_checks.csv` | The fit tables of each scenario |
| `windows.csv`, `excluded_totals.csv` | The surveillance totals each scenario used and left out |
| `config.json`, `status.json`, `manifest.json` | Rules and model of each scenario, validation status and provenance |

A scenario shows how far a result depends on a choice. It does not show which choice is right. A scenario that fails numerical validation stays in the tables and is named in `status.json`. The command then returns a non-zero status.

### Simulation-based calibration

`scripts/check_state_ratio_calibration.py` runs check 3 of the design note for stage 1. It tests the code and the sampler on counts that the model generated. Each simulation takes four steps.

1. Draw every parameter from the model's priors.
2. Simulate certificate and surveillance counts on the real design. Hide certificate counts from 1 to 9, as the source does.
3. Fit the model to the simulated counts.
4. Record the rank of each true value among the posterior draws, and whether the 50% and 89% intervals hold it.

If the priors, the simulator, the model and the sampler agree, a true value is equally likely to take any rank. Each interval then holds the true value at its stated rate. The prior draws and the counts come from NumPy code that does not use the PyMC model, so the check also compares two implementations of the model.

```bash
uv run python scripts/check_state_ratio_calibration.py --jobs 4
uv run python scripts/check_state_ratio_calibration.py --simulations 20 --first-simulation 200
```

`--simulations` sets the number of simulations, 200 by default. `--jobs` fits several simulations at the same time, and each fit also runs its chains in parallel. A simulation's counts depend on `--random-seed` and the simulation's number only. `--first-simulation` therefore starts a run at new simulations and repeats none.

The check ranks these quantities:

- the shared levels, trends and spreads across states;
- the programme-type effects and the two extra spreads;
- the national ratio in the first, reference and last years, its annual change, and national surveillance prevalence in the reference year;
- each state's ratio, ratio trend and surveillance prevalence in the reference year.

States are grouped by whether the fit holds a programme for them.

The run writes to `output/state_ratio/calibration/<timestamp>/`:

| File | Content |
| --- | --- |
| `simulations.csv` | One row per simulation: its seeds, its numerical validation and the size of its simulated counts |
| `ranks.csv` | One row per simulation and quantity: the true value, its rank, the posterior mean and the two intervals |
| `quantities.csv` | One row per quantity: coverage of the two intervals, the mean and spread of the ranks, and a test of even ranks |
| `variables.csv` | One row per variable and group of states, pooled over its quantities |
| `rank_histogram.csv` | Counts of ranks by bin for each variable and group |
| `config.json`, `status.json`, `manifest.json` | Model, design and run settings, validation status and provenance |

Read the summaries this way:

- **Coverage.** The share of simulations whose interval held the true value. The states of one simulation share a fit, so a pooled coverage takes its standard error from the spread between simulations.
- **Mean rank fraction.** It is 0.5 for even ranks. A higher value means the posterior sat below the true value more often than above.
- **Rank spread ratio.** It is 1 for even ranks. A higher value means too many true values in the tails of the posterior. Intervals that are too narrow cause this. So do draws that are alike.
- **Flagged quantities.** A quantity is flagged when a chi-square test of even ranks gives a p-value below 0.01. About 1% of quantities are flagged when the ranks are even.

The ranks use 200 posterior draws, spread evenly over the chains. `--rank-draws` changes the number. Draws next to each other in a chain are alike, and like draws push ranks toward both ends. The intervals use every draw. Read coverage first when a fit mixes slowly.

Each summary has a `fits` column. Rows marked `all` cover every fit. Rows marked `passed validation` cover the fits that passed numerical validation. A fit passes or fails on the simulated counts and on the sampler's random numbers. Given the counts, neither depends on the true values. Both sets of ranks should therefore be even if the fits are right.

A fit that fails numerical validation keeps its ranks and is named in `status.json`. The command then returns a non-zero status. The priors are wide, so many simulated counts are unlike the real ones, and some are hard to sample. The [dated note](../../notes/20261218-state-ratio-heldout-checks.md#simulation-based-calibration) records a run with each form of the state levels.

The check does not show that the model describes the real counts. The design also asks for a case that shows stage 2 cannot recover `sigma` and `k` separately. That case waits for stage 2.

### Status

The name `SSR001`, the reference programme type and the equal weights before 2016 are working defaults. The design note lists them as open decisions. The scenario for `f`, the form of the strata check in the design, the stage 2 case of the calibration and stages 2 and 3 are not built. No fit of this model has been reviewed, so do not report its estimates yet. A [dated note](../../notes/20261218-state-ratio-heldout-checks.md) records one run of the six checks and of the scenarios, and two runs of the calibration.

`tests/test_state_ratio_data.py`, `tests/test_state_ratio_model.py`, `tests/test_state_ratio_checks.py`, `tests/test_state_ratio_strata.py`, `tests/test_state_ratio_scenarios.py` and `tests/test_state_ratio_calibration.py` cover the input rules, the hidden-cell likelihood, the correlation for shared years, the tables, the held-out scores, the splits by group, the scenario comparisons, and the prior draws and ranks of the calibration. `uv run pytest -m slow tests/test_state_ratio_recovery.py` fits counts simulated from known values on the real design and checks that the model recovers them. It does so once for the main design and once for windows that share years, where each simulated total is a sum of yearly counts.
