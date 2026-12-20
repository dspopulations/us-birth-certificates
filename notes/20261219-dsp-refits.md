> [!NOTE]
> AI-assisted note by Claude Code (Opus 5.5).

# Refits of the DSP models

Work dated 19 and 20 December 2026, following the [refit plan](../plans/2026-12-19-dsp-refits.md). This note records phase 0, the checks before any refit; phase 1, one main fit of each model; phase 2, the DSP009 drift scenarios; phase 3, the sensitivity grids; and phase 4, the comparison with the August fits. No fit has been reviewed. Do not report these estimates.

## Summary

- **The accepted import and the live database give the same model inputs.** The live database holds classifier predictions as well, so its hash no longer matches the import's validation record. The refits read the accepted import.
- **The database change since August barely touches these models.** Across 2004–2024 the current database has 59 more live births than the one the August fits read, out of 82.2 million. Recorded cases are the same in every year, with all flags and with confirmed flags only.
- **The rebuilt surveillance anchor matches August's.** Births in each five-year window differ by 54 at most. Prevalence differs by under one part in a million. Recorded counts are the same.
- **The tests pass.** That covers the fast suite and the four slow synthetic fits of DSP003, DSP008, DSP009 and DSP010.
- **The simulation check found no lean that held up.** In 20 simulations of each of four models, 79 of 80 fits passed numerical validation. One DSP010 quantity leaned in this pilot but not in 55 further fits.
- **DSP010 needs more draws than the simulation check keeps.** Six of 80 DSP010 fits failed validation narrowly, on the scales of its control conditions. None diverged.
- **All nine models pass at the planned settings.** DSP003 passed only after a fix to its gradient. The three anchored fits passed the chain audit. DSP009 belongs to phase 2.
- **DSP001, DSP002, DSP004 and DSP005 match their August fits.** Their totals moved by 0.2% at most.
- **The anchored intervals are wider than in August.** DSP008's interval for 2016–2024 is 1.55 times as wide. A fit with independent window errors reproduced August's result, so the cause is the September likelihood, in which overlapping windows share errors.
- **DSP003 failed until its margin solver's gradient was fixed.** The solver that the September fixes added gave a wrong gradient at about a quarter of posterior draws, though its values were right. After the fix, DSP003 passed in 29 seconds, and its total is within 0.1% of August's.
- **The age pattern of recorded cases still does not fit.** Only one or two of seven age bands lie inside their intervals, as in August.
- **All four DSP009 drift scenarios passed.** How the post-2020 fall is split between prevalence and recording moves the 2016–2024 total by under 3%.
- **No drift scenario reaches the pooled registry fall in recording.** National certificate counts fell 1.0% a year over 2016–2023, against 3.4% for the pooled registry ratio. The scenarios lie closer to the state ratio model's national ratio.
- **All 32 sensitivity fits passed, one after a retry.** The DSP004 fit with wider reduction priors failed narrowly and passed at longer settings.
- **The observation SD moves the anchored intervals most.** At 0.20 instead of 0.05, the DSP008 interval for 2016–2024 is 3.4 times as wide, and the total falls 1.7%. No source gives this value. The other anchor assumptions move the totals by 1.7% at most.
- **Confirmed flags alone do not fit the anchor.** The share of revised-certificate flags marked confirmed rose from 31% to 46% over 2004–2020. Under constant recording, the models read that rise as rising prevalence and miss the last window by 20%.
- **The DSP010 controls disagree, but the totals hold.** Leaving out one control at a time puts the fall in Down syndrome recording over 2016–2024 between 2.4% and 6.0%. Every total lies within 0.9% of the base.
- **The DSP004 grid repeats August's changes.** Every fit lies within 0.3% of its August counterpart. Shifting the reduction prior by ±0.4 on the logit scale moves the total by 13% to 15%.
- **No refit's total differs from August's by more than 1%.** Of 20 refits with a matching August fit, the 11 without an anchor lie within 0.3%. The seven anchored fits whose windows share errors lie 0.6% to 0.9% lower, with intervals 1.25 to 1.71 times as wide. The two with independent errors match August.
- **The refits bear on the open decisions but settle none.** The evidence for each is set out under phase 4.

A difference between a refit and its August fit combines the September code changes, the database change and Monte Carlo error. The database change is small: 59 live births out of 82.2 million, and no change in recorded cases.

## The database

The import of 6 November 2026 wrote an accepted candidate, `data/staging/natality/us_births.db`, and copied it to the live `data/us_births.db`. On 19 December 2026:

- The candidate's SHA-256 hash, `216a4a4c…74b2`, matches `candidate_sha256` in its build record.
- The live database's hash is `76c155a9…8e01`. Its `us_births` table has eight more columns than the candidate's: the classifier probabilities and `ds_pred_missing*` flags. Otherwise it has the same tables.

For each age model, both year ranges and both definitions of a recorded case, `prepare_core_age_year_cells()` gave identical cells from the two databases. So did the annual birth totals that weight the surveillance windows and the inputs of the anomaly panel. The refits read the candidate, because its hash ties it to the validation record.

The August fits read the database from before the import, kept in `data/backups/before-cdc-20261106T164938Z/`. Against that database:

| Years | Recorded cases, all flags | Recorded cases, confirmed flags | Live births, current | Live births, before the import |
| --- | ---: | ---: | ---: | ---: |
| 2016–2024 | 17,809 | 7,984 | 33,527,758 | 33,527,704 |
| 2004–2024 | 41,685 | 21,118 | 82,232,797 | 82,232,738 |

The recorded cases are the same in both databases. The live births differ by 5 in 2005 and by 27 in each of 2018 and 2019. These are the year-labelled records that the [import guide](../docs/cdc-text-import.md) lists as missing from the old database. The anomaly panel's inputs also differ between the two databases. Their difference was not broken down.

## The surveillance anchor

`scripts/extract_degraaf_surveillance.py` rebuilt the anchor from the de Graaf workbook and the candidate database. It wrote seven files to `output/degraaf_surveillance/` in the working copy. The anchor has 17 windows, with mid-years from 2000 to 2018 and no window centred on 2015 or 2017.

Against the August files:

- **`expected_births_anchor.csv`.** Births in each window differ by 54 at most, out of about 20 million. Prevalence per 10,000 differs by at most 0.000003. The recorded counts are the same.
- **Workbook checks.** The current database now agrees with the workbook's births in more year and group cells. The list of cells that differ fell from 38 rows to 33. In 2005 the database total now equals the workbook's total for single-race groups.
- **Other files.** Two files are identical. The others differ only through the same births.

The anchor files are not tracked. Each fit records the anchor's hash in its manifest.

## Tests

- `uv run pytest`: 946 passed, 64 skipped, 18 deselected.
- `uv run pytest -m slow -k core`: 4 passed in 22 seconds. These fit synthetic counts with DSP003, DSP008, DSP009 and DSP010.

## Simulation check

`scripts/validate_dsp_simulation.py` ran with its defaults. It fitted 20 simulations of each of DSP003, DSP008, DSP009 and DSP010, with four chains of 1,000 draws after 1,000 tuning steps at a target acceptance of 0.98. Each simulation draws every parameter from the model's prior, including its probability barrier, and simulates every observation channel. The design has six years and three maternal ages, so the check tests the code, not the fits of the real counts. The run took about seven minutes.

| Model | Fits that passed validation | Largest R-hat | Smallest effective sample size | Divergences | 89% interval coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSP003 | 20 of 20 | 1.007 | 805 | 0 | 86% |
| DSP008 | 20 of 20 | 1.005 | 733 | 0 | 94% |
| DSP009 | 20 of 20 | 1.007 | 613 | 0 | 89% |
| DSP010 | 19 of 20 | 1.010 | 438 | 0 | 87% |

Coverage pools every checked quantity in the fits that passed, including yearly values that are not independent. It is a rough figure.

The rank of a true value among its posterior draws should be even between 0 and 1, so its mean rank fraction should be close to 0.5. The z-score below gives the distance from 0.5 in standard errors, across simulations.

- **One quantity leaned in the pilot.** DSP010's recording sensitivity had a mean rank fraction of 0.72 (z = 4.2, over 19 fits), so its true value tended to lie high in the posterior. Its yearly values leaned the same way (z = 3.2). Outside DSP010 the largest z was 2.0, for DSP008's recorded probability. The pilot scored 23 quantities, so one large z can arise by chance, but a z of 4.2 is rare.
- **The lean did not repeat.** A second run fitted 60 more DSP010 simulations, with seeds from 1001. In its 55 fits that passed validation, recording sensitivity had a mean rank fraction of 0.49 (z = −0.4), and no quantity had a z beyond ±1.1. Across all 74 DSP010 fits that passed, the mean was 0.55 (z = 1.4). The lean in the pilot looks like chance.
- **DSP010 fits fail narrowly on the scales of its control conditions.** Six of the 80 DSP010 fits failed validation: one in the pilot and five in the second run. Five failed on `panel_condition_trend_scale` and one on `panel_idiosyncratic_scale`. The largest R-hat was 1.013 and the smallest effective sample size 311, with no divergences. These fits kept 1,000 draws per chain. The DSP010 refits will keep 4,000 after 6,000 tuning steps.

The simulation outputs are in `output/dsp_simulation/20261219/` and `output/dsp_simulation/20261219-dsp010/` of the working copy. Only their `experiment.json` files are tracked, in [`simulation/`](data/20261219-dsp-refits/simulation/).

## Phase 1: main fits

Each model was fitted once with seed 47, reading the accepted candidate and the rebuilt anchor. Two queues ran side by side: the six models without an anchor, then the three anchored models. DSP009 belongs to phase 2. Times include reading the database.

| Model | Years | Draws, tuning steps, target acceptance | Time | Validation | 2016–2024 expected live births | Recording sensitivity | August, 2016–2024 | Change |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| DSP001 | 2016–2024 | 1,500, 1,500, 0.95 | 11 s | Passed | 43,751 (41,419 to 46,045) | 0.344 | 43,828 | −0.18% |
| DSP002 | 2016–2024 | 1,500, 1,500, 0.95 | 12 s | Passed | 44,538 (41,467 to 47,632) | 0.341 | 44,535 | +0.01% |
| DSP003 | 2016–2024 | 1,500, 1,500, 0.95 | 29 s | Passed after a fix | 41,853 (39,554 to 44,118) | 0.364 | 41,834 | +0.05% |
| DSP004 | 2016–2024 | 1,500, 1,500, 0.95 | 11 s | Passed | 44,281 (41,935 to 46,562) | 0.340 | 44,280 | 0.00% |
| DSP005 | 2016–2024 | 1,500, 1,500, 0.95 | 12 s | Passed | 45,021 (41,911 to 48,089) | 0.337 | 45,059 | −0.08% |
| DSP006 | 2004–2024 | 1,500, 1,500, 0.95 | 13 s | Passed | 44,505 (43,219 to 45,814) | 0.338 | No fit | |
| DSP007 | 2016–2024 | 4,000, 4,000, 0.99 | 26 s | Passed | 43,363 (40,300 to 46,570) | 0.348 | No fit for these years | |
| DSP008 | 2004–2024 | 4,000, 4,000, 0.99 | 121 s | Passed | 44,255 (42,322 to 46,240) | 0.339 | 44,544 | −0.65% |
| DSP010 | 2004–2024 | 4,000, 6,000, 0.995 | 157 s | Passed | 45,282 (42,998 to 47,728) | 0.340 | 45,666 | −0.84% |

Intervals are 89% equal-tailed intervals of the expected count. They do not cover the extra uncertainty of the realised count. Recording sensitivity is the posterior mean of `recording_s`, the revised-certificate level. The August column gives the closest August fit: the latest run for DSP001 and DSP002, the base reporting run for DSP003 to DSP005, the fixed observation scale of 0.05 for DSP008, and for DSP010 the run with an estimated loading, no shared prevalence trend and the same sampler settings. A later August DSP010 run fixed the loading at 1, which the current default does not.

The DSP003 row gives its fit of 20 December 2026, after the gradient fix described below. Five other fits are not in the table above:

| Fit | Why | Validation | 2016–2024 expected live births |
| --- | --- | --- | --- |
| DSP003, 1,500 draws, 1,500 tuning steps, 0.95, before the fix | The planned fit | Failed. Largest R-hat 1.024, smallest effective sample size 268. | 41,666 (39,489 to 43,768) |
| DSP003, 4,000 draws, 6,000 tuning steps, 0.995, before the fix | The planned retry | Failed. Largest R-hat 1.98, smallest effective sample size 5. | |
| DSP003, PyMC sampler, 1,500 draws, 0.95, before the fix | A test of the cause | Failed. Smallest effective sample size 367. | 41,870 (39,619 to 44,087) |
| DSP007, 2004–2024 | The years of the August fit | Passed | 45,936 (43,990 to 47,977) |
| DSP008, independent window errors | A test of the wider intervals | Passed | 44,537 (43,289 to 45,820) |

### All nine models passed

Eight of the nine models passed numerical validation at the planned settings on 19 December. Their largest R-hat was 1.005 and their smallest effective sample size 611, with no divergences. DSP003 passed on 20 December, after the fix described below, with a largest R-hat of 1.006 and a smallest effective sample size of 990. The chain audit found all three anchored fits clean: no chain settled in a high-prevalence, low-recording region.

### Models without an anchor match August

DSP001, DSP002, DSP004 and DSP005 moved by 0.2% at most from their August fits. Their intervals have the same widths, within 2%. The September changes to the surveillance likelihood and the DSP003 solver do not apply to these models, and the data change is negligible, so this is the expected result. DSP006 has no earlier fit. Its 2016–2024 total of 44,505 lies between those of DSP004 and DSP005.

### The anchored intervals are wider because windows now share errors

DSP008's 2016–2024 interval is 1.55 times as wide as in August, and its mean is 0.65% lower. DSP010's interval is 1.25 times as wide, and its mean is 0.84% lower.

A fit of DSP008 with independent window errors gave 44,537 (43,289 to 45,820). August gave 44,544 (43,295 to 45,819). So the change comes from the September likelihood, which treats overlapping surveillance windows as sharing their annual errors. Seventeen overlapping windows then carry less information than seventeen independent ones. The DSP010 change was not tested in the same way.

The correlation comes from the overlap of window years. It is a working assumption, not a measured error structure. Phase 3 reports both settings.

### DSP007 depends on its years

Fitted on 2016–2024, DSP007 gives 43,363 for those years. Fitted on 2004–2024, it gives 45,936, which is 5.9% higher. DSP007 holds recording constant. Over 2004–2024 that one level must also cover the years before every state used the revised certificate. DSP008 adds a level for each revision for this reason. The August DSP007 fit used 2004–2024 with an estimated observation scale, and gave 45,490 (44,806 to 46,245). Neither of its settings matches a current fit.

### The age pattern still does not fit

Every passing fit held all its annual totals inside their intervals. But only one or two of seven age bands lay inside, in the August fits and in these. The model inventory records this misfit. In these models reduction does not vary with maternal age, and they do not reproduce the age pattern of recorded cases. DSP003 lets reduction vary smoothly with age. Its fit held all seven age bands and 35 of 39 single-age totals inside their intervals. A better fit does not show that reduction varies with age in that way.

### DSP003 failed until its gradient was fixed

Before the fix, DSP003 failed at the planned settings, with a largest R-hat of 1.024 and a smallest effective sample size of 268. Every iteration used 1,023 leapfrog steps, the most the sampler allows at its depth limit of 10, at a step size of about 0.0025. In 94% of iterations the path was cut short at that limit. The retry at a target acceptance of 0.995 cut the step size to 0.0003. Each chain then stayed in a small region, and the chains disagreed. Their log densities were the same, so the chains were not in different modes.

The PyMC sampler did not help. It cut the path short at the depth limit in 78% of iterations, at a step size of about 0.003, and fell just short of the effective sample size threshold. Its chains agreed, and its estimates match August's: 41,870 against 41,834, with recording sensitivity of 0.363 against 0.364.

The August DSP003 fits used the PyMC sampler at a step size of about 0.18, with about 30 leapfrog steps an iteration. The September fixes replaced the DSP003 margin solver with a bracketed Newton method. The tiny steps followed that change.

A separate check found the cause, and [its note](20261219-dsp003-margin-solver-gradient.md) sets out the evidence. The solver's root sits between two neighbouring floating-point numbers that are also the ends of its bracket. When the sampler computed the gradient, rounding decided which branch each step took, and some steps mixed in slopes that have nothing to do with the root. The gradient was wrong at 271 of 1,000 posterior draws, while the values were right. The fix takes the gradient from one Newton step at the converged root. The three failed fits above used the wrong gradient.

The fix was merged into this branch on 20 December 2026, and DSP003 was fitted again at the planned settings. It passed in 29 seconds, with a step size of 0.22 and 24 leapfrog steps an iteration. No iteration was cut short at the depth limit. Its 2016–2024 total, 41,853 (39,554 to 44,118), is 0.05% above August's, and its interval is 3% wider. Recording sensitivity is 0.364, as in August. The fit reproduces the refit in the gradient note.

DSP003 is an age-allocation diagnostic. The fix shows that it samples, not that its assumptions about reduction by age hold.

### The anchored fits seldom reach the depth limit

In DSP008 and DSP010, 8% of iterations used the full 1,023 leapfrog steps. But most of those paths turned back in their last doubling, so they were not cut short. The sampler cut the path short at its depth limit in 0.5% of DSP008 iterations and 0.3% of DSP010 iterations. The August fits gave 0.6% and 0.2%. The nutpie sampler records this as `maxdepth_reached`, but the validation gate reads only the PyMC name, `reached_max_treedepth`. So the gate recorded no hits for the fits of 19 December. A change merged on 20 December makes the gate read both names and record which it counted. The new DSP003 fit's record shows no hits, counted from `maxdepth_reached`.

The fits are in `output/selection_core_reduction/<model>/20261219-*/` of the working copy, with the DSP003 refit in `DSP003/20261220-main/`, and the chain audit in `output/anchored_chain_audit/20261219-main/`. Their summary tables are in [`main_fits/`](data/20261219-dsp-refits/main_fits/) and [`other_fits/`](data/20261219-dsp-refits/other_fits/).

## Phase 2: drift scenarios

DSP009 lets recording drift after 2020, the last year its surveillance anchor covers. The drift is a random walk on the log-odds scale, and its step scale decides how much of a post-2020 fall in recorded births goes to recording rather than to prevalence. Certificate counts cannot settle that split. So the plan fits four scenarios and reports them side by side.

`scripts/run_dsp009_drift_scenarios.py` fitted the four scenarios over 2004–2024 with seed 47, at 4,000 draws, 4,000 tuning steps and a target acceptance of 0.99. A new `--duckdb-path` option passed the accepted candidate to each fit. The run took 444 s.

| Scenario | Drift step | 2016–2024 expected live births | Change, 2020 to 2024 | Recording, 2024 | Recording, 2024 against 2020 |
| --- | ---: | --- | --- | ---: | --- |
| No drift | 0 | 44,255 (42,322 to 46,240) | −4.1% (−8.2% to +0.1%) | 0.339 | 1 |
| Default drift | 0.06 | 45,070 (42,804 to 47,454) | −0.7% (−9.4% to +7.6%) | 0.326 | 0.962 (0.876 to 1.058) |
| Wide drift | 0.15 | 45,494 (42,867 to 48,207) | +1.3% (−10.4% to +12.3%) | 0.319 | 0.941 (0.828 to 1.077) |
| Flat prevalence | 0.20 | 45,430 (43,351 to 47,590) | +0.4%, set by births | 0.320 | 0.943 (0.893 to 0.994) |

Intervals are 89% equal-tailed intervals. The four rows rest on different assumptions. Do not pool their draws or read their range as a credible interval.

### All four scenarios passed

Every fit passed numerical validation. The largest R-hat was 1.002 and the smallest effective sample size 2,112, with no divergences. The chain audit found all four clean. Between 2% and 8% of iterations used the full 1,023 leapfrog steps, but 0.5% at most were cut short at the depth limit.

### No drift reproduces DSP008

With a step scale of zero, DSP009 has the structure of DSP008. Its 2016–2024 total, 44,255, is the same as the DSP008 main fit's.

### The split moves the totals by under 3%

The 2016–2024 totals run from 44,255 without drift to 45,494 with wide drift, 2.8% apart. The difference lies in 2021–2024. Without drift, expected live births fall 4.1% from 2020 to 2024. With wide drift they rise 1.3%, and with flat prevalence they follow births.

### The scenarios match their August fits

The default-drift total is 0.66% lower than in August, and the flat-prevalence total 0.80% lower. Their intervals are 1.30 and 1.42 times as wide. The recording ratios from 2020 to 2024 match August's to 0.001. These are the same changes as in DSP008, whose test traced them to the likelihood in which overlapping windows share errors. That test was not repeated for DSP009.

### No scenario reaches the pooled registry fall

The plan compares each scenario's recording change with three checks:

| Source | Years | Change a year | Interval |
| --- | --- | --- | --- |
| Pooled registry ratio, Texas, New York and Michigan | 2016–2023 | −3.4% | −5.8% to −1.0%, 95%, widened |
| Texas registry ratio | 2016–2023 | −5.1% | −8.5% to −1.6%, 95%, widened |
| State ratio model, national ratio | 2016–2024 | −1.6% | −2.4% to −0.8%, 89% |
| National recorded rate, certificates per birth | 2016–2023 | −1.0% | −1.7% to −0.3%, 95% |
| No drift, recording | 2016–2023 | 0 | |
| Default drift, recording | 2016–2023 | −0.66% | −1.75% to +0.49%, 89% |
| Wide drift, recording | 2016–2023 | −1.02% | −2.47% to +0.56%, 89% |
| Flat prevalence, recording | 2016–2023 | −0.99% | −1.75% to −0.23%, 89% |

A registry ratio divides certificate prevalence by surveillance prevalence in the same state. "Widened" means the interval allows for the scatter of the annual points about the line. The national recorded rate comes from the counts the models fit, a Poisson trend with births as the offset.

Even with prevalence held flat, recording falls 1.0% a year, a third of the pooled registry rate. Two things explain the gap.

First, DSP009 holds recording fixed through 2020. Of the seven years in the comparison, recording can move in three. The registry trend runs through all seven.

Second, national certificate counts fell less than the registry ratios. The national recorded rate changed by −0.1% a year over 2016–2020 and by −0.9% a year over 2020–2024. For national recording to fall 3.4% a year over 2016–2023, prevalence among live births would have had to rise about 2.5% a year. Texas surveillance prevalence changed by +0.3% a year over those years (−1.1% to +1.8%, 95%, widened), and it counts fetal deaths and terminations as well as live births.

Texas carries most of the pooled trend's weight, and its ratio fell 5.1% a year. So the pooled fall shows that recording can fall, but it is not a national recording trend. `selection/drift_scenarios.py` already describes it this way.

### The state ratio model's national ratio lies closer

Over 2016–2024, recording changes by −0.50% a year with default drift (89% interval −1.64% to +0.71%), −0.79% with wide drift (−2.33% to +0.93%) and −0.74% with flat prevalence (−1.40% to −0.08%). Each interval overlaps that of the state ratio model's national ratio, −1.59% a year (−2.41% to −0.76%). Each mean is about half as large.

The ratio is not recording sensitivity. Its trend matches a recording trend only if surveillance case finding stayed constant. The state ratio model has not been reviewed.

### DSP010 shows a smaller fall than Texas

DSP010 infers recording change from control conditions that share the certificate's anomaly item. Over 2016–2024 its shared item factor falls 6.5% (89% interval −13.2% to +1.0%), and Down syndrome recording falls 4.2% (−10.6% to +0.6%). August gave 6.3% and 4.1%. As an annual rate over 2016–2023, recording falls 0.65% (−1.56% to +0.02%). The Texas ratio fell 5.1% a year.

DSP010 covers the whole country, and its controls carry pinned Texas prevalence trends. So the anomaly panel does not support a national recording fall of the Texas size. It does not rule one out either: its loading on Down syndrome runs from 0.24 to 1.67.

The drift fits are in `output/selection_core_reduction/drift_scenarios/20261219-main/` of the working copy, and the chain audit in `output/anchored_chain_audit/20261219-drift/`. Their summary tables are in [`drift_scenarios/`](data/20261219-dsp-refits/drift_scenarios/).

## Phase 3: sensitivities

A new script, `scripts/run_dsp_sensitivities.py`, fitted three grids on 20 December 2026. Each grid refits a base model and then changes one assumption in each other fit. Every fit used seed 47, the accepted candidate and the rebuilt anchor.

| Grid | Base | Other fits | Years | Draws, tuning steps, target acceptance |
| --- | --- | ---: | --- | --- |
| Anchor | DSP008 | 8 | 2004–2024 | 4,000, 4,000, 0.99 |
| Anchor | DSP009, default drift | 8 | 2004–2024 | 4,000, 4,000, 0.99 |
| Panel | DSP010, pinned Texas trends | 6 | 2004–2024 | 4,000, 6,000, 0.995 |
| Reduction | DSP004 | 6 | 2016–2024 | 1,500, 1,500, 0.95 |

Four queues ran side by side, one for each base. The longest took about 21 minutes.

Each grid's fits rest on different assumptions. Report each beside its base. Do not pool their draws or read a grid's range as a credible interval.

### All fits passed, one after a retry

Of the 32 planned fits, 31 passed numerical validation. The DSP004 fit with wider reduction priors failed narrowly, with a largest R-hat of 1.019 and a smallest effective sample size of 328. Under the plan's rule, it was fitted once more at 4,000 draws, 6,000 tuning steps and 0.995, and it passed. August's fits with these priors also needed longer runs than the base. Across the passing fits, the largest R-hat was 1.009 and the smallest effective sample size 638, with no divergences. The sampler cut 0.8% of iterations short at its depth limit at most, in the DSP008 fit with an observation SD of 0.20.

The chain audit found 22 of the 25 anchored fits clean. It marked three as suspect: both fits with an observation SD of 0.20, and DSP009 with confirmed flags only. In each, one to three of a chain's 4,000 draws put prevalence in some year above the expectation from maternal age with no reduction, by 4% at most. The chains agree on recording to within 0.7%. None was in the degenerate mode, which reached 39 times that expectation.

The DSP008 and DSP004 bases reproduced their phase 1 fits exactly, and the DSP008 fit with independent errors reproduced the phase 1 test. The DSP009 base gave 45,060 against 45,070 in phase 2, and the DSP010 base 45,295 against 45,282 in phase 1. Those differences lie well within Monte Carlo error. Their cause was not traced.

### Anchor grid

DSP008:

| Change | 2016–2024 expected live births | Against base | Interval width against base | Recording | Prevalence, 2018 to 2024 |
| --- | --- | ---: | ---: | ---: | ---: |
| None (base) | 44,255 (42,322 to 46,240) | | | 0.339 | −6.2% |
| Observation SD 0.10 | 44,001 (40,468 to 47,746) | −0.6% | 1.86 | 0.341 | −6.4% |
| Observation SD 0.20 | 43,484 (37,184 to 50,486) | −1.7% | 3.40 | 0.348 | −6.4% |
| Independent window errors | 44,537 (43,289 to 45,820) | +0.6% | 0.65 | 0.336 | −6.2% |
| Non-overlapping windows | 44,552 (42,331 to 46,839) | +0.7% | 1.15 | 0.337 | −6.4% |
| Prevalence prior median 0.0010 | 44,175 (42,240 to 46,165) | −0.2% | 1.00 | 0.339 | −6.2% |
| Prevalence prior median 0.0016 | 44,327 (42,389 to 46,338) | +0.2% | 1.01 | 0.338 | −6.2% |
| Equal weight for each year | 44,261 (42,291 to 46,297) | 0.0% | 1.02 | 0.339 | −6.2% |
| Confirmed flags only | 54,362 (51,674 to 57,123) | +22.8% | 1.39 | 0.104 | −0.7% |

DSP009 with the default drift:

| Change | 2016–2024 expected live births | Against base | Interval width against base | Recording, 2024 | Prevalence, 2018 to 2024 |
| --- | --- | ---: | ---: | ---: | ---: |
| None (base) | 45,060 (42,736 to 47,488) | | | 0.326 | −1.6% |
| Observation SD 0.10 | 44,782 (41,004 to 48,839) | −0.6% | 1.65 | 0.329 | −1.9% |
| Observation SD 0.20 | 43,963 (37,315 to 51,224) | −2.4% | 2.93 | 0.338 | −2.1% |
| Independent window errors | 45,373 (43,640 to 47,170) | +0.7% | 0.74 | 0.324 | −1.6% |
| Non-overlapping windows | 45,826 (41,742 to 50,302) | +1.7% | 1.80 | 0.319 | +0.4% |
| Prevalence prior median 0.0010 | 44,952 (42,658 to 47,358) | −0.2% | 0.99 | 0.327 | −1.6% |
| Prevalence prior median 0.0016 | 45,122 (42,836 to 47,510) | +0.1% | 0.98 | 0.326 | −1.6% |
| Equal weight for each year | 45,044 (42,697 to 47,465) | 0.0% | 1.00 | 0.326 | −1.6% |
| Confirmed flags only | 55,625 (52,021 to 59,357) | +23.4% | 1.54 | 0.098 | +5.8% |

Totals have 89% intervals. The interval width is the ratio of each fit's 2016–2024 interval width to the base's. Recording is the posterior mean of revised-certificate recording sensitivity. In DSP008 it does not change with year. The prevalence change compares 2024 with 2018, the centre of the last window. Its 89% interval in the DSP008 base runs from −10.3% to −2.1%, and in the DSP009 base from −11.4% to +8.0%.

#### The observation SD moves the intervals most

With an observation SD of 0.10, the DSP008 interval is 1.9 times as wide as the base's, and with 0.20 it is 3.4 times as wide. The means fall 0.6% and 1.7%. DSP009 shows the same pattern. The SD says how far each window may lie from the smooth prevalence path. The default 0.05 is a working value, not a measured uncertainty of the surveillance estimates. So the width of every anchored interval depends on a value that no source gives.

#### Independent window errors narrow the intervals

With independent errors, the DSP008 interval is 0.65 times as wide and the DSP009 interval 0.74 times. The means rise under 1%. This repeats the phase 1 test: windows that share errors carry less information.

#### The non-overlapping windows end the anchor in 2016

The subset keeps the windows centred on 2004, 2009 and 2014. So the anchor ends in 2016, not 2020, and DSP009's drift starts in 2017 instead of 2021. This fit therefore changes two things at once. In DSP008 it moves the total 0.7%. In DSP009 it moves the total 1.7%, widens the interval 1.8 times and turns the prevalence change from −1.6% to +0.4%.

#### The prevalence prior and window weights barely matter

A starting prevalence prior median of 0.0010 or 0.0016 moves the totals by 0.2% at most. Equal weights for each year of a window change nothing visible. The windows outweigh the starting prior.

#### Confirmed flags alone do not fit the anchor

Counting only confirmed flags raises the totals by 23% and lowers recording from 0.34 to 0.10. The models fit these counts by breaking with the anchor. In DSP008, the early windows lie 6% to 10% below the anchor, and the windows centred on 2016 and 2018 lie 14% and 20% above. With all flags, every window lies within 5% of the anchor. An observation SD of 0.05 does not allow gaps of 20%, but 21 years of certificate counts outweigh 13 windows.

The cause is a change in how flags are marked. On the revised certificate, the share of Down syndrome flags marked confirmed rose from 31% in 2004 to 46% in 2020. Over 2006–2020, confirmed flags per 10,000 births rose from 1.6 to 2.5, while all flags rose from 5.0 to 5.4. The models hold revised-certificate recording constant through 2020. So they read the rising share as rising prevalence, which the flat anchor contradicts. The older certificate has no pending option, so all its flags count as confirmed. Each revision has its own recording level, which absorbs that difference.

So under constant recording, only the count of all flags is consistent with the anchor. The confirmed-only totals are not an alternative estimate. This bears on the plan's open decision about which recorded cases count.

### Panel grid

| Change | 2016–2024 expected live births | Against base | Down syndrome recording, 2024 against 2016 | Item factor, 2024 against 2016 | Loading |
| --- | --- | ---: | --- | --- | --- |
| None (base) | 45,295 (42,979 to 47,825) | | 0.958 (0.893 to 1.008) | 0.935 (0.867 to 1.014) | 0.96 (0.24 to 1.68) |
| Shared prevalence trend, prior SD 0.004 | 45,302 (42,915 to 47,860) | 0.0% | 0.957 | 0.933 | 0.95 |
| Loading fixed at 1 | 45,331 (43,114 to 47,631) | +0.1% | 0.955 | 0.934 | 1 |
| Without hypospadias | 44,890 (42,663 to 47,241) | −0.9% | 0.976 | 0.962 | 0.93 |
| Without cleft palate | 45,256 (42,880 to 47,811) | −0.1% | 0.964 | 0.942 | 0.90 |
| Without cleft lip | 45,609 (43,145 to 48,256) | +0.7% | 0.940 | 0.912 | 1.01 |
| Without limb reduction | 45,155 (42,823 to 47,637) | −0.3% | 0.962 | 0.944 | 0.98 |

The item factor is the change in recording shared by the control conditions, which use the same certificate item. The loading scales that change for Down syndrome. The ratios and loadings are posterior means, with 89% intervals for the base.

#### The controls disagree, but the totals hold

Without hypospadias, Down syndrome recording falls 2.4% over 2016–2024. Without cleft lip, it falls 6.0%. Each set of three controls tells a different story, as the plan's known limits expect. But every total lies within 0.9% of the base, and each upper limit of the recording ratio reaches 1.00 or above. So no set of controls shows a clear fall in Down syndrome recording.

#### The shared trend and the loading change little

A shared prevalence trend with a prior SD of 0.004 a year changes nothing visible. Fixing the loading at 1 moves the total 0.1%. The loading's interval in the base runs from 0.24 to 1.68, so the counts say little about it.

### Reduction grid

| Change | 2016–2024 expected live births | Against base | Recording | August | August recording |
| --- | --- | ---: | ---: | ---: | ---: |
| None (base) | 44,281 (41,935 to 46,562) | | 0.340 | 44,280 | 0.340 |
| False-positive rate 0 | 44,507 (42,172 to 46,862) | +0.5% | 0.401 | 44,507 | 0.401 |
| False-positive rate 0.00012 | 44,190 (41,882 to 46,422) | −0.2% | 0.314 | 44,228 | 0.313 |
| Reduction prior widths doubled | 45,687 (40,942 to 50,062) | +3.2% | 0.331 | 45,802 | 0.330 |
| Yearly reduction errors correlated at 0.9 | 40,894 (38,923 to 43,016) | −7.6% | 0.368 | 40,883 | 0.368 |
| Reduction shifted by −0.4 on the logit scale | 50,200 (48,209 to 52,207) | +13.4% | 0.300 | 50,190 | 0.300 |
| Reduction shifted by +0.4 on the logit scale | 37,652 (35,040 to 40,176) | −15.0% | 0.400 | 37,610 | 0.401 |

The base false-positive rate is 0.000078, and the base prior widths are 0.20 for observed years and 0.45 for extrapolated years. The wider-prior row gives the retry. The August column gives the matching run from the August grid.

#### The grid repeats August's changes

Every fit lies within 0.3% of its August counterpart. So the changes that August found still hold. A shift of ±0.4 in the reduction trajectory moves the total by 13% to 15%. A correlation of 0.9 between yearly errors lowers it 7.6%. The false-positive rate moves recording from 0.31 to 0.40 but the total by 0.5% at most. `compare_core_reduction_sensitivities.py` marks the correlated errors and both shifts as material changes in the total, and the wider priors as a material change in its interval width. It also marks the false-positive rate of 0 and the shift of +0.4 as material changes in recording. Its thresholds are a 5% change in the total's mean, 25% in its interval width and 0.05 in recording.

The comparison script failed at first. The September fixes renamed the expected count in each fit's headline table, from `true_ds_livebirths` to `expected_ds_livebirths`. This script and `compare_core_reduction_models.py` still read the old name. The second dropped the total from its table without an error. Both now read either name, so they compare current fits with August's.

The age pattern still does not fit. Only one of seven age bands lies inside its interval in every fit but one: the higher false-positive rate holds two.

### Phase 3 outputs

The fits are in `output/selection_core_reduction/sensitivity_grids/20261220-*/` of the working copy: one directory for each queue and one for the retry. Each holds `plan.json`, `status.json`, `sensitivity_fits.csv` and `sensitivity_grid.csv`. The chain audit is in `output/anchored_chain_audit/20261220-sensitivity/`, and the DSP004 comparison in `output/selection_core_reduction/sensitivities/DSP004/20261220-phase3/`. Their summary tables are in [`sensitivity_grids/`](data/20261219-dsp-refits/sensitivity_grids/), [`chain_audit/`](data/20261219-dsp-refits/chain_audit/) and [`dsp004_comparison/`](data/20261219-dsp-refits/dsp004_comparison/).

## Phase 4: comparison with August

This section sets 20 refits beside the August fits with the same settings. A difference between the two combines the September code changes, the database change and Monte Carlo error. The section describes the differences. It names a source only where a refit tested it.

| Fit | Model | 2016–2024 expected live births | August | Change | Interval width against August | Recording | August recording |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Main fit | DSP001 | 43,751 (41,419 to 46,045) | 43,828 (41,444 to 46,130) | −0.18% | 0.99 | 0.344 | 0.344 |
| Main fit | DSP002 | 44,538 (41,467 to 47,632) | 44,535 (41,376 to 47,617) | +0.01% | 0.99 | 0.341 | 0.341 |
| Main fit | DSP003 | 41,853 (39,554 to 44,118) | 41,834 (39,585 to 44,007) | +0.05% | 1.03 | 0.364 | 0.364 |
| Main fit | DSP004 | 44,281 (41,935 to 46,562) | 44,280 (41,934 to 46,562) | 0.00% | 1.00 | 0.340 | 0.340 |
| Main fit | DSP005 | 45,021 (41,911 to 48,089) | 45,059 (41,839 to 48,169) | −0.08% | 0.98 | 0.337 | 0.337 |
| False-positive rate 0 | DSP004 | 44,507 (42,172 to 46,862) | 44,507 (42,172 to 46,862) | 0.00% | 1.00 | 0.401 | 0.401 |
| False-positive rate 0.00012 | DSP004 | 44,190 (41,882 to 46,422) | 44,228 (42,020 to 46,507) | −0.08% | 1.01 | 0.314 | 0.313 |
| Reduction prior widths doubled | DSP004 | 45,687 (40,942 to 50,062) | 45,802 (40,897 to 50,161) | −0.25% | 0.98 | 0.331 | 0.330 |
| Yearly reduction errors correlated at 0.9 | DSP004 | 40,894 (38,923 to 43,016) | 40,883 (38,859 to 42,921) | +0.03% | 1.01 | 0.368 | 0.368 |
| Reduction shifted by −0.4 | DSP004 | 50,200 (48,209 to 52,207) | 50,190 (48,178 to 52,177) | +0.02% | 1.00 | 0.300 | 0.300 |
| Reduction shifted by +0.4 | DSP004 | 37,652 (35,040 to 40,176) | 37,610 (35,023 to 40,262) | +0.11% | 0.98 | 0.400 | 0.401 |
| Main fit | DSP008 | 44,255 (42,322 to 46,240) | 44,544 (43,295 to 45,819) | −0.65% | 1.55 | 0.339 | 0.336 |
| Main fit | DSP010 | 45,282 (42,998 to 47,728) | 45,666 (43,879 to 47,665) | −0.84% | 1.25 | 0.340 | 0.337 |
| Loading fixed at 1 | DSP010 | 45,331 (43,114 to 47,631) | 45,742 (44,047 to 47,483) | −0.90% | 1.31 | 0.340 | 0.337 |
| Default drift | DSP009 | 45,070 (42,804 to 47,454) | 45,370 (43,612 to 47,201) | −0.66% | 1.30 | 0.339 | 0.336 |
| Flat prevalence | DSP009 | 45,430 (43,351 to 47,590) | 45,795 (44,316 to 47,303) | −0.80% | 1.42 | 0.339 | 0.336 |
| Observation SD 0.10 | DSP008 | 44,001 (40,468 to 47,746) | 44,405 (42,318 to 46,582) | −0.91% | 1.71 | 0.341 | 0.338 |
| Observation SD 0.10 | DSP009 | 44,782 (41,004 to 48,839) | 45,184 (42,744 to 47,763) | −0.89% | 1.56 | 0.341 | 0.338 |
| Independent window errors | DSP008 | 44,537 (43,289 to 45,820) | 44,544 (43,295 to 45,819) | −0.02% | 1.00 | 0.336 | 0.336 |
| Independent window errors | DSP009 | 45,373 (43,640 to 47,170) | 45,370 (43,612 to 47,201) | +0.01% | 0.98 | 0.336 | 0.336 |

Each total sums a fit's annual expected live births over 2016–2024 from its saved draws, with an 89% equal-tailed interval. Recording is the posterior mean of `recording_s`, the revised-certificate level. In DSP009 it is the level before any drift. The [comparison table](data/20261219-dsp-refits/august_comparison.csv) names each August run. August ran three of these settings twice on the same day. The table uses the first run, and the second lies within 0.05% of it.

### Fits without an anchor change little

The 11 fits of DSP001 to DSP005 lie within 0.25% of their August totals. Their interval widths lie within 3% of August's, and their recording within 0.001. The DSP004 base and its fit without false positives give August's totals to within one birth.

### Anchored fits whose windows share errors lie lower, with wider intervals

Seven anchored fits treat overlapping windows as sharing errors. Their totals lie 0.65% to 0.91% below August's. Their intervals are 1.25 to 1.71 times as wide, and their recording is 0.002 to 0.004 higher. The two fits with an observation SD of 0.10 show the largest changes in both.

### Anchored fits with independent errors match August

August's likelihood treated the surveillance windows as independent. The DSP008 and DSP009 fits with independent errors lie within 0.02% of August, with the same interval widths, within 2%, and the same recording. These two fits differ from their phase 1 and phase 2 counterparts only in the shared errors. So they are the only refits that test one source of difference. The other anchored fits were not tested in the same way.

### Fits without a match

DSP006 has no August fit. DSP007 has none for 2016–2024, and its August fit for 2004–2024 estimated the observation scale. DSP009 without drift and with wide drift have none. Nor do the other fits of the anchor and panel grids.

### Evidence for the open decisions

The plan leaves four decisions open. The refits bear on each, but settle none.

- **Which drift scenario is the main one.** The four scenarios' 2016–2024 totals lie within 2.8% of each other. None reaches the pooled registry fall in recording, and each lies closer to the state ratio model's national ratio, which has not been reviewed. Across the DSP010 control sets, Down syndrome recording falls 2.4% to 6.0% over 2016–2024. Each interval reaches no fall.
- **Which observation scale to report.** The SD sets the width of every anchored interval. At 0.20 the DSP008 interval is 3.4 times as wide as at 0.05, and the totals move 2.4% at most. The chain audit marked both fits at 0.20 as suspect, for a few draws. No source gives the value. The plan's known limits record a larger gap to published national estimates.
- **Which recorded cases count.** With confirmed flags only, the totals rise by 23%, and DSP008 misses the last window by 20%. The share of revised-certificate flags marked confirmed rose from 31% to 46% over 2004–2020. Under constant recording, only the count of all flags fits the anchor. No fit let the confirmed share change with time.
- **Whether to calibrate on the real design.** The simulation check used a small synthetic design and found no lean that held up. DSP010 needed more draws than it kept. All refits on the real design passed numerical validation, but that does not test calibration.

### Tracked outputs

[`notes/data/20261219-dsp-refits/`](data/20261219-dsp-refits/) keeps the small files from phases 1 to 4:

| Path | Contents |
| --- | --- |
| `main_fits/` | The nine main fits of phase 1: configuration, run settings, validation, manifest, annual summary and tables |
| `other_fits/` | The other five fits of phase 1: configuration, run settings, validation, manifest and headline table |
| `drift_scenarios/` | The phase 2 plan, status and summary, and the four fits, kept as in `main_fits/` |
| `sensitivity_grids/` | Each phase 3 queue's plan, status and summary tables, and each fit, kept as in `other_fits/` |
| `chain_audit/` | The chain audit tables of each phase |
| `dsp004_comparison/` | The tables from `compare_core_reduction_sensitivities.py` for the DSP004 grid |
| `simulation/` | The settings and cautions of the two simulation runs |
| `august_comparison.csv` | The phase 4 table, with the run paths |

The folder leaves out the draws (`idata.nc`), the cell tables (`cells.parquet`), plots and rendered reports. It also leaves out every table in which a cell holds fewer than 10 recorded cases. That drops the predictive checks by single year of age (`core_ppc_by_age.csv`) and by single year of age and year (`core_ppc_by_age_year.csv`) for every model with single ages, and the DSP004 comparison by single year of age and year. The tables kept hold at least 403 recorded cases a cell. Paths in the JSON files are relative to the working copy.
