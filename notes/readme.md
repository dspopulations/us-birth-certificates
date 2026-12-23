> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

> [!NOTE]
> Drafted by Codex (GPT-6).

> [!NOTE]
> AI-assisted revision by Claude Code (Fable 5.2).

# Research notes

These dated notes record analysis decisions, source audits and historical fits. Use the [model inventory](../docs/models/README.md), [preparation guide](../docs/data-preparation.md) and [workflow guide](../docs/modelling-workflow.md) for current definitions and commands.

The October documentation review removed completed task lists, duplicate instructions and superseded interpretations. It retained useful audit evidence and labelled numerical results by their original date. Those results were not regenerated during the review.

## Sources and preparation

- [2025 reference review and classifier extension](20261106-2025-reference-review-and-classifiers.md).
- [CDC historical layout review and complete 1989–2025 import](20261106-cdc-historical-import-audit.md).
- [CDC source audit and 2024 import pilot](20261106-cdc-2024-import-audit.md).
- [CDC 2025 layout, reference coverage and validated import](20261106-cdc-2025-import-audit.md).
- [Race and Hispanic-origin audit](202604201112-mracehisp-error.md) and [multi-race grouping](20260628-multi-race-selection-group-scoping.md).
- [June 2026 checks of the prepared data](20260627-data-prep-adjustments-validation.md).
- [Apgar correction and retuning](20260422-1132-retune-afterapgar-fix.md).
- [Corrected prevalence extraction](20260628-degraaf-corrected-prevalence-extraction.md) and [five-year workbook windows](20260803-degraaf-surveillance-workbook-extraction.md).
- [State-level WONDER feasibility](20260803-cdc-wonder-state-level-feasibility.md).
- [Published surveillance counts of Down syndrome and birth certificates by state](20261210-surveillance-database.md). It records the first build of the surveillance database, the errors found in sources, a state comparison for 2016–2022 and the sources not yet extracted.
- [What published surveillance counts show about Down syndrome recording on birth certificates](20261211-surveillance-recording-evidence.md). It compares certificate and surveillance prevalence across states, by maternal race within states and over time in three registries, and sets out what this means for the Bayesian models.
- [Local recording validation and transport](20260804-salemi-boulet-study-area-transport.md).

## Interpretation and model checks

- [Maternal age and trends in Down syndrome recorded on US birth certificates](20261208-santoro-comparison.md). The manuscript compares the 2016–2025 trend with Santoro et al. and examines what certificate counts can establish about live birth prevalence. The [referee assessment](20261208-santoro-referee-review.md) records the checks, revisions and remaining submission decisions.
- [Recorded Down syndrome trends by maternal race and Hispanic origin, 2000–2025](20261210-group-recorded-ds-trends.md). It reads the group trends as trends in live birth prevalence under the assumption of constant recording within each group.
- [National trends in recorded Down syndrome births](20261125-national-recorded-ds-trend.md), with age-adjusted trends for 1989–2025, certificate-transition checks and a detailed 2018–2025 analysis.
- [Recorded Down syndrome trends by maternal age and race and ethnicity](20261108-recorded-ds-age-dependent-trends.md), with separate confirmed and pending analyses for 2018–2025.
- [Nested classifier evaluation and isolated selection-model sensitivities](20261108-model-review-evidence.md).
- [Classifier scores and prevalence estimation](20260622-predictors-bayesian-model.md).
- [Recording-anchor dependence and diagnostic limits](20260707-s-anchor-and-identifiability-diagnostic.md).
- [Core model review](20260803-dsp-core-model-family-review.md), [false-positive channels](20260803-false-positive-channel-identification.md) and [subgroup ratios](20260803-group-reduction-recording-identification.md).
- [Post-anchor recording drift](20260804-dsp009-post-anchor-recording-drift.md).
- [Anomaly panel](20260804-dsp010-anomaly-panel-recording-factor.md) and [Texas trend inputs](20260804-dsp010-control-prevalence-trend-pins.md).
- [September implementation fixes](20260905-dsp-code-review-fixes.md). The December refits below use them.
- [Refits of the DSP models](20261219-dsp-refits.md). It records the [refit plan](../plans/2026-12-19-dsp-refits.md): the database and anchor checks, a simulation check, one unreviewed main fit of each model, the DSP009 drift scenarios, the sensitivity grids and a comparison with the August fits. DSP003 passed only after a fix to its gradient. No total moved more than 1% from August's, but anchored intervals are wider. Confirmed flags alone do not fit the surveillance anchor. Its summary tables are in `data/20261219-dsp-refits/`.
- [DSP003 sampling failure and the margin solver's gradient](20261219-dsp003-margin-solver-gradient.md). It traces the December 2026 DSP003 validation failures to a wrong gradient in the bracketed margin solver. It also records the fix and a passing reporting refit.
- [Design for a state-level model of certificate and surveillance counts](20261217-state-surveillance-model-design.md). It proposes a model and its checks. Stage 1 is built as `SSR001`; no fit has been reviewed, and the later stages are not built.
- [Held-out checks of the stage 1 state ratio model](20261218-state-ratio-heldout-checks.md). It records one unreviewed run of six checks of `SSR001`, repeated on 19 December 2026 after a correction to the fitted windows: leave one state out, forward in time, annual registries, other releases, counts by maternal age and race, and two linked studies. It also records ten scenario fits set side by side, a simulation-based calibration of the model, and what the results imply under the design note's rules.
- [Design for using surveillance counts to sharpen the national estimates and to study race and economic status](20261220-surveillance-cross-reference-design.md). It finds that the level of the national estimates is their main uncertainty and that programmes counting terminations seem to count few of them. It ranks five ways to narrow the uncertainty and sets out analyses of race and payment source. Nothing in it is built. Its aggregate tables are in `data/20261220-surveillance-cross-reference/`.
- [National live births with Down syndrome from surveillance rates by maternal age](20261222-live-birth-level.md). It finds that published data support an estimate of about 5,000 live births a year, that rates at each maternal age appear to have fallen within the same programmes, and that missed and wrong cases remain uncertain. The estimate does not use the DSP models. No person has reviewed it.
- [Missed cases and wrong entries in US birth defects surveillance](20261222-surveillance-completeness.md). It reviews studies of registry completeness and accuracy. Florida's figures imply about 5% more true cases than reported ones. No study covers recent years. No person has reviewed it.
- [Yearly registry counts in Texas, New York and Michigan, adjusted for maternal age](20261223-registry-age-adjustment.md). It finds a small fall at each age, or no change, and shows that the answer depends on the years used. It leaves the national range as it was and corrects two secondary comparisons in the live-birth note. No person has reviewed it.

## Superseded and historical notes

Later work replaced the estimates in these notes. Use them to trace decisions, not as sources for current figures.

- [Initial monthly outcome models](202604192100-initial-stats-model-months.md), April 2026.
- [Early development check of the full selection model](202604201706-selection-full-spec-dev-validation.md), April 2026.
- [April selection-model reporting sweep](202604202200-selection-reporting-sweep-findings.md).
- [Confirmed-only and confirmed-or-pending classifier labels](20260422-compare-confirmed-only.md), before the Apgar correction.
- [May review of study scope and unresolved assumptions](20260514-status-review.md).
- [Screening and termination priors](20260621-screening-cascade-eta-reanchoring.md) of the selection model, June 2026.
- [Natural-rate prior conflict and the maternal-age gradient](20260621-theta-lb-escape-age-gradient.md) in the selection model, June 2026.
- [First surveillance-derived recording anchor](20260623-degraaf-recording-anchor.md), June 2026.
- [Evidence needed for study claims](20260707-modelling-review-and-writeup-options.md), July 2026.
- [The initial core reduction and recording model, DSP001](20260802-core-reduction-recording-model.md).
- [Annual recording sensitivity in DSP002](20260802-dsp002-s-year-extension.md).
- [Age-dependent reduction in DSP003](20260802-dsp003-age-reduction-extension.md).
- [Exact-age comparisons in DSP004 and DSP005](20260802-dsp004-dsp005-exact-age-ablations.md).
- [False-positive and reduction-prior sensitivity in DSP004](20260802-dsp004-false-positive-surveillance-sensitivity.md).
- [Coherent surveillance scenarios for DSP004](20260803-dsp004-coherent-surveillance-calibration.md).
- [Race-specific surveillance comparisons](20260803-dsp004-race-surveillance-audit.md) for DSP004.

The filenames preserve links from code and past reviews. They do not designate the preferred current model.
