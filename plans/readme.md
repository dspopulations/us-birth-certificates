> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

# Study aims and limits

> [!WARNING]
> This exploratory study is in progress. Estimates remain conditional on the data sources and model assumptions.

The study has five aims:

1. Describe the numbers and characteristics of births recorded with Down syndrome from 1989 to 2025. Compare recorded counts with surveillance-based estimates, whose reference data stop at 2024.
2. Model the recorded Down syndrome checkbox for 2016–2025. Compare feature sets and label definitions, and describe associations with recorded status.
3. Estimate expected Down syndrome livebirth counts and expected missed counts for 2016–2024 with Bayesian population models. Report uncertainty and sensitivity to external calibration, false positives and recording assumptions.
4. Describe co-occurring conditions among recorded cases. Explore population estimates only where assumptions about recording within each condition stratum can be stated and tested through sensitivity analyses.
5. Explore age, year and demographic patterns in recorded births and modelled expected counts. Report associations and distinguish them from causal claims.

## What the data can establish

A classifier trained on the recorded checkbox estimates `P(recorded DS | characteristics)`. It does not directly estimate either `P(true DS | characteristics)` or recording sensitivity, `P(recorded DS | true DS, characteristics)`. The recorded probability reflects true prevalence, sensitivity and false positives.

The unrecorded population contains both non-cases and missed cases. Treating every unrecorded birth as a negative cannot resolve that mixture. The quota-based `ds_pred_missing*` flags select high-scoring births; their counts are set by a multiplier, not by validation against diagnoses. A chromosomal-disorder checkbox without a Down syndrome checkbox does not establish a missed Down syndrome diagnosis.

Aggregate estimation also needs assumptions. Birth-certificate counts alone cannot separate true prevalence, prenatal reduction, recording sensitivity and false positives. The Bayesian models use external information to constrain that separation. A posterior interval describes uncertainty conditional on the chosen model; it does not include every possible source bias.

The microdata used here has no state identifier. Demographic associations may therefore reflect geographic differences in access or recording. State-level aggregate comparisons can inform checks but cannot add a state effect to individual birth records.

## Current work

The [CDC text import migration](2026-11-06-cdc-text-import-migration.md) records the replacement of the SAS import with reviewed CDC layouts for 1989–2025. The [historical audit](../notes/20261106-cdc-historical-import-audit.md), [2024 pilot audit](../notes/20261106-cdc-2024-import-audit.md) and [2025 audit](../notes/20261106-cdc-2025-import-audit.md) record validation before publication. The validated import is now the live database, with the SAS baseline preserved separately. The [2025 reference review and classifier extension](../notes/20261106-2025-reference-review-and-classifiers.md) extends the recorded-status models while retaining missing external inputs for population estimates.

Use the [model inventory](../docs/models/README.md) for model roles and the [workflow](../docs/modelling-workflow.md) for commands. The [DSP refit plan](2026-12-19-dsp-refits.md) refitted every DSP model after the [September code-review fixes](../notes/20260905-dsp-code-review-fixes.md). The [refit note](../notes/20261219-dsp-refits.md) records the fits, the post-2020 recording drift scenarios and the sensitivity grids. Every fit passed numerical validation, and none has been reviewed. Four decisions in the plan stay open before any estimate is reported: the main drift scenario, the observation scale, which recorded cases count and whether to calibrate on the real design.

The [surveillance database](../notes/20261210-surveillance-database.md) and the [recording evidence note](../notes/20261211-surveillance-recording-evidence.md) compare certificate and surveillance counts by state. The stage 1 [state ratio model](../notes/20261218-state-ratio-heldout-checks.md) fits those counts. Its results are unreviewed.

The [paper plan](2026-12-20-papers.md) takes stock of these results and proposes two papers. The first covers recorded trends and has a drafted manuscript that needs an independent review. The second estimates live births with Down syndrome from surveillance and compares birth certificate entries with them. The [live-birth level note](../notes/20261222-live-birth-level.md) shows that published data support this estimate without the DSP models. A [review of studies](../notes/20261222-surveillance-completeness.md) finds thin and old evidence on how many cases surveillance programmes miss or wrongly include. A [yearly check in three states](../notes/20261223-registry-age-adjustment.md) fits the estimate but does not narrow it. The plan puts a check of data terms and small counts before any release.

The [research-note index](../notes/readme.md) identifies the supporting source checks and historical fits. Earlier proposed aims and completed implementation tasks are not the current work plan.
