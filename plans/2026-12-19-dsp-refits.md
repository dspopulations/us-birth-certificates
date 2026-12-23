> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted draft by Claude Code (Opus 5.5).

# Plan for refitting the DSP models

Drafted on 19 December 2026. Phases 0 to 2 ran on 19 December 2026. DSP003 was fitted again on 20 December after a gradient fix, and phases 3 and 4 ran the same day. The [refit note](../notes/20261219-dsp-refits.md) records the results. The plan below is kept as written before the runs. Only its [decisions](#decisions-before-the-runs) remain open.

## Why refit

- **The code changed after the last fits.** The [September fixes](../notes/20260905-dsp-code-review-fixes.md) revised the DSP003 solver, the surveillance likelihood, prior sampling and validation. Every saved DSP fit dates from 2 to 4 August 2026. None has a `validation.json`, so none passes the current gate.
- **The database changed.** The validated CDC text import became the live database on 6 November 2026. The August fits and the surveillance anchor read the earlier SAS-derived database. Phase 0 found that the change to the counts these models read is negligible.
- **Two new notes ask for drift scenarios.** The [surveillance recording note](../notes/20261211-surveillance-recording-evidence.md#what-this-means-for-the-bayesian-models) asks for post-2020 recording drift as a main scenario. Under the design note's rule, check 6 of the [state ratio model](../notes/20261218-state-ratio-heldout-checks.md#what-the-results-mean-under-the-design-notes-rules) puts the DSP009 drift scenarios beside the constant-recording fits.

## What the refits can and cannot show

The fits estimate expected live births with Down syndrome, conditional on the surveillance anchor, the reduction priors and the recording structure. Certificate counts alone cannot separate prevalence, prenatal reduction, recording and false positives. After the last surveillance window ends in 2020, the split between prevalence and recording comes from the priors. The drift scenarios show how far the split moves under each assumption. They do not show which assumption is right.

Numerical validation tests the sampler, not the assumptions. The expected counts are not counts of verified missed cases. None of these fits uses or validates the `ds_pred_missing*` flags.

## Scope

In scope:

- DSP001 to DSP010 on births to 2024, with the current code and database.
- The DSP009 drift scenarios and the anchor sensitivities that the September note lists.
- A dated results note with retained aggregate outputs.

Out of scope:

- **2025.** Its surveillance, reduction and recording references are missing, as the [workflow](../docs/modelling-workflow.md) records.
- **The state ratio model's stages 2 and 3.** No state model result enters a DSP fit. State certificate counts sum to the national counts that the DSP models already fit, so feeding them in would use the same counts twice. The state model's trend serves only as a check.
- **Race calibration.** It remains unresolved, as the [model inventory](../docs/models/README.md#race-calibration-remains-unresolved) records.
- **The selection model.** The recording note suggests fitting it with and without `--degraaf-tail`. That is a separate family and a separate decision.

## Phase 0: preconditions

1. Work from `main` at `43c0542` or later. Read the births from the accepted import candidate, `data/staging/natality/us_births.db`, and pass it to every fit with `--duckdb-path`. Its hash matches the validation record. The live `data/us_births.db` also holds classifier predictions, so its hash no longer matches. Check that the two give the same model inputs.
2. Re-extract the surveillance anchor against the accepted candidate with `scripts/extract_degraaf_surveillance.py`, into `output/degraaf_surveillance/` of the working copy that runs the fits. Compare it with the August `expected_births_anchor.csv` window by window. Use the new anchor for every fit. The anchor is a small aggregate file. Consider tracking it with the results, after checking the workbook's terms of use.
3. Run `uv run pytest` and `uv run pytest -m slow -k core` to confirm that the DSP code passes on this machine. The slow selection holds the four synthetic fits of DSP003, DSP008, DSP009 and DSP010.
4. Run `scripts/validate_dsp_simulation.py` with its defaults: 20 replicates each for DSP003, DSP008, DSP009 and DSP010. Its design has six years and three ages, so it is a regression check of the code. It does not calibrate the models on the real design.

## Phase 1: main fits

Fit each model once with seed 47, reading the accepted candidate. DSP001 to DSP005 and DSP007 have no separate recording level for the older certificate. They use 2016–2024, when every state used the revised certificate. DSP006 and DSP008 to DSP010 have a level for each revision. They use 2004–2024, which crosses the 2004–2015 phase-in of the revised certificate.

| Model | Years | Settings |
| --- | --- | --- |
| DSP001 to DSP005 | 2016–2024 | Defaults |
| DSP006 | 2004–2024 | Defaults. No earlier fit exists. |
| DSP007 | 2016–2024 | Defaults, new anchor |
| DSP008 | 2004–2024 | Defaults, new anchor |
| DSP009 | 2004–2024 | Covered by the drift scenarios in phase 2 |
| DSP010 | 2004–2024 | `--panel-conditions-csv data/us-births-anomaly-panel-conditions-pinned.csv --panel-prevalence-trend-sigma 0`, new anchor |

Sampler settings:

- **Do not rely on `--profile reporting` alone.** It keeps 1,500 draws per chain at a target acceptance of 0.95. The August anchored fits used 4,000 draws and 4,000 tuning steps at 0.99, and DSP010 used 6,000 tuning steps at 0.995. The state ratio model failed validation at the shorter settings.
- **Start the anchored models at the August settings.** Start DSP001 to DSP006 at the reporting profile.
- **Raise the settings once if a fit fails.** Use 6,000 tuning steps at 0.995. If it still fails, record the failure and find the cause. Do not raise the settings again and again.

A fit passes when `validation.json` passes. An anchored fit must also pass `scripts/audit_anchored_chain_health.py --strict`. The audit catches a chain that settles in a high-prevalence, low-recording region. An August DSP009 fit with a free observation scale did this. The observation scale stays fixed in every fit here.

Each fit takes minutes. The August DSP010 run took about four minutes.

## Phase 2: drift scenarios

Run `scripts/run_dsp009_drift_scenarios.py` for 2004–2024, with the sampler settings of phase 1. It fits four scenarios with the same counts and seed:

| Scenario | Assumption |
| --- | --- |
| No drift | Recording is constant after 2020, as in DSP008 |
| Default drift, 0.06 a year | Prevalence and recording can both change |
| Wide drift, 0.15 a year | A recording fall of the pooled registry size lies within one prior standard deviation by 2024 |
| Flat prevalence, drift 0.20 | Prevalence holds at its last anchored level, so recording takes the whole post-2020 change |

Report the four side by side and do not pool their draws. Compare each scenario's recording change with three checks:

- **The pooled registry trend.** The script already writes this comparison for 2016–2023.
- **The state ratio model's national ratio.** It changes by −1.59% a year (89% interval −2.41% to −0.76%) over 2016–2024. The ratio is not recording sensitivity. Its trend matches a recording trend only if surveillance case finding stayed constant. Treat it as a check, not a prior.
- **The Texas registry, for DSP010.** DSP010 infers recording change from its control conditions. Set its implied recording trend beside the Texas Down syndrome series.

## Phase 3: sensitivities

The September note lists the anchor assumptions to vary. Change one at a time from the DSP008 main fit and from the DSP009 default-drift fit:

| Axis | Values |
| --- | --- |
| Observation standard deviation | 0.05 (default), 0.10 and 0.20, through `--anchor-obs-sigma-fixed` |
| Error correlation between windows | Overlap (default), and independent errors through `--anchor-overlap-share 0` |
| Windows | All, and a non-overlapping subset through `--anchor-non-overlapping` |
| Starting prevalence prior | Median 0.0013 (default), and for example 0.0010 and 0.0016, through `--anchor-level-prior-prevalence` |
| Window weights | Births (default), and equal years through `--anchor-window-weighting equal_years` |
| Recorded cases | All flags (default), and confirmed flags only through `--confirmed-only` |

That is 8 fits for each model, 16 in all. `scripts/run_dsp_sensitivities.py` runs this grid and the two below. It writes the same table for each fit: the 2016–2024 expected total, its interval, recording, and the change in prevalence from 2018 to 2024.

Two smaller grids use existing options:

- **DSP004 reduction priors.** Refit the grid that `scripts/compare_core_reduction_sensitivities.py` reads: the false-positive rate, the reduction-prior widths, the correlation of yearly errors and the calibration shift. A smaller grid than August's is enough to show whether the changes in total and recording still hold.
- **DSP010 panel.** Fit a non-zero shared prevalence trend, a fixed loading of one, and one fit without each control condition in turn.

Report every scenario separately. The outer range of a grid is not a credible interval.

## Phase 4: comparison and write-up

1. **Compare with the August fits.** Set each model's totals beside its August totals. A difference combines the code changes, the database change and Monte Carlo error. Describe it without assigning a cause.
2. **Write a dated results note.** Record the runs, their validation, the main fits, the drift scenarios and the sensitivities. Keep the summary tables, `validation.json`, configurations and manifests in `notes/data/`. Do not keep `idata.nc` or `cells.parquet`. Check cell sizes before keeping any table by year and single year of age.
3. **Update the documentation.** Once the refits pass, remove the September warning from the [model inventory](../docs/models/README.md) and the [workflow](../docs/modelling-workflow.md), and give the sampler settings that worked. Update the [notes index](../notes/readme.md) and the [study plan](readme.md).

## Decisions before the runs

- **Which drift scenario is the main one.** The recording note asks for drift as a main scenario. Reporting the four side by side avoids choosing one, but a headline figure needs one.
- **Which observation scale to report.** The fit command asks for the chosen value to be stated. The default 0.05 is not a measured source uncertainty.
- **Which recorded cases count.** Use all recorded flags, or confirmed flags only.
- **Whether to calibrate on the real design.** The DSP simulation check uses a small synthetic design. The state ratio model's calibration on its real design found that one form of the model often failed to sample. A similar check for DSP008 and DSP009 would need a change to `simulation_design()`.
- **Which year starts the wider reduction prior (added on 23 December 2026).** DSP001 to DSP006 use the wider prior from 2020. The reduction-rate CSV's 2019 value also lies on its extrapolated line. The next refit should state whether the wider prior starts in 2019.

## Known limits

- The anchor ends with the window centred on 2018. From 2021 the split between prevalence and recording rests on the drift prior.
- The [surveillance database note](../notes/20261210-surveillance-database.md#national-estimates) found published national estimates for 2016–2020 that are 15–30% above the workbook anchor. The observation scale does not cover a gap of that size. The state model's stage 3 would compare the two levels. Until then the anchor level is an assumption.
- The reduction-rate CSV has an incomplete source derivation and an extrapolated tail. DSP001 to DSP006 depend on it.
- The DSP010 controls disagree, and its fixed trend offsets come from Texas alone.
