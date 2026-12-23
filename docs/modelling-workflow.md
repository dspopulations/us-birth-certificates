> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Claude Code (Fable 5.2).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

# Modelling and report workflow

Run commands from the repository root after `uv sync --locked`. Prepare `data/us_births.db` as described in [data preparation](data-preparation.md). These commands can require large amounts of memory and time; profiles set defaults, not guarantees of convergence.

Fitting commands read `data/us_births.db` by default. The [import guide](cdc-text-import.md#optional-exports-and-analysis) explains how it differs from the import candidate. To read the candidate, pass `--duckdb-path data/staging/natality/us_births.db` to `fit_model.py` without `--write-predictions`. A write would change the hash that the import accepted.

Expected-count analyses stop at 2024, because the [lookup tables](data-preparation.md#lookup-tables) have no 2025 rows. The recorded-status classifiers do not use those tables, so they can include 2025.

## Output locations

Set `DSPOP_OUTPUT_ROOT` to move model outputs to a scratch disk:

```bash
export DSPOP_OUTPUT_ROOT=/mnt/scratch/usbc-output
uv run python scripts/fit_selection_model.py --variant C --spec full --profile reporting
```

This writes the run to `/mnt/scratch/usbc-output/selection/C/full/<timestamp>/`. An unset or empty variable keeps the existing `output/` default. Relative roots are relative to the working directory. The resolver expands `~` in the environment variable and in the new root options.

The fitting commands (`fit_model.py`, `fit_selection_model.py`, `fit_core_reduction_model.py` and `fit_state_ratio_model.py`) accept `--output-root` to override the environment variable. Their `--output-dir` option still selects an exact run directory and takes precedence over both. Subdirectories remain the same:

| Command | Path below the resolved root |
| --- | --- |
| `fit_model.py` | `fit_model/<timestamp>/`, or `fit_model_<profile>/<timestamp>/` with a profile |
| `tune_model.py` | `tuning/<model_id>/` |
| `fit_selection_model.py` | `selection/<variant>/<spec>/<timestamp>/` |
| `fit_core_reduction_model.py` | `selection_core_reduction/<model_id>/<timestamp>/` |
| `fit_state_ratio_model.py` | `state_ratio/SSR001/<timestamp>/` |
| `check_state_ratio_heldout.py` | `state_ratio/heldout/<timestamp>/` |
| `fit_state_ratio_scenarios.py` | `state_ratio/scenarios/<timestamp>/` |
| `check_state_ratio_calibration.py` | `state_ratio/calibration/<timestamp>/` |
| `evaluate_classifier.py` | `nested_classifier/<label>/<timestamp>/` |
| `run_selection_sensitivity.py` | `selection_sensitivity/<timestamp>/` |
| `derive_recording_rates.py` | `recording_rates/` |
| `compare_study_area_recording.py` | `study_area_recording/<timestamp>/` |
| `run_all_selection_variants.py` | Selection runs as above, with logs in `selection/_run_logs/` |
| `run_dsp009_drift_scenarios.py` | `selection_core_reduction/drift_scenarios/<timestamp>/` |
| `run_dsp_sensitivities.py` | `selection_core_reduction/sensitivity_grids/<timestamp>/` |
| `compare_core_reduction_models.py` | `selection_core_reduction/comparisons/<baseline>-vs-<extension>/<timestamp>/` |
| `compare_core_reduction_sensitivities.py` | `selection_core_reduction/sensitivities/<model_id>/<timestamp>/` |
| `audit_core_race_surveillance.py` | `selection_core_reduction/audits/DSP004-race-surveillance/<timestamp>/` |
| `audit_core_reduction_assumptions.py` | `core_reduction_assumption_audit/<timestamp>/` |
| `audit_anchored_chain_health.py` | `anchored_chain_audit/<timestamp>/` |
| `selection_yearly.py`, `year_trends.py`, `year_standardised.py`, `year_age_interaction.py`, `previous_model_yearly.py`, `totals_triangulation.py`, `summary_figures.py`, `cooccurring_class_prior.py`, `model_dag_figure.py` | `figures/` |

The batch command accepts `--output-root` and checks that same root when using `--skip-existing`. It reuses a fit only when the specification, years and profile match and `validation.json` says `passed`. It does not compare `--extra-args`.

Selection analysis scripts that call `latest_fit_dir()` also discover runs under the environment root. An explicit `latest_fit_dir(root=...)` still names the selection directory itself. The function returns the most recently sampled fit. It skips prior-only, failed and unfinished runs, and warns when a fit has no `validation.json`.

Existing command-specific options retain their meanings. For `tune_model.py`, `--output-root` is the tuning directory itself, so the command appends only `<model_id>/`. For `compare_selection_variants.py`, `--root` is the selection directory itself; otherwise `--output-root` or the environment root supplies its `selection/` directory. Comparison results go alongside those fits unless `--output-dir` selects an exact directory. `compare_variants.py --by-model-id` searches the `fit_model*/` directories under the resolved root for the newest finished run of each model. It does not find runs saved elsewhere with `--output-dir`. `--output` continues to select the comparison CSV, with `comparison.csv` in the working directory as its default.

Commands print the selected locations. Selection and core fit manifests record the run directory relative to the repository or the home folder. Other run configurations record the absolute run directory; tuning also records its absolute root. Copied Quarto reports read their artefacts relative to the run directory, so they can be rendered outside the repository's `output/` tree.

## Recorded-status classifiers

LightGBM model definitions live in `src/dspopulations_us_birth_certificates/models/`. The `usbc10` family includes demographic and clinical features; `usbc11` uses clinical features and maternal age. Variants with `_cn` train on confirmed cases and omit pending cases. Other variants count confirmed and pending as positive.

The four current variants (`usbc10_m1`, `usbc11_m1` and their `_cn` counterparts) use 2016–2025. Historical variants retain 2016–2024. Named models take their year range from the definition; `--start-year` and `--end-year` apply only to fits without `--model-id`.

```bash
uv run python scripts/fit_model.py --model-id usbc10_m1 --profile reporting --render
uv run python scripts/tune_model.py --help
uv run python scripts/compare_variants.py --help
```

The fit script loads the data once and makes one stratified training/validation split. Rows are ordered by date, time and `id`, so the same seed and data select the same births. Runs made before 23 December 2026 had no fixed order among births with the same date and time, so their splits cannot be recreated from the seed. `predictions_valid.parquet` records the `id` of each validation birth. Treat it as record-level data.

Tuning, early stopping and the reported metrics use the same validation births. Saved parameters come from searches on overlapping births. The metrics are therefore tuning diagnostics in every case, not performance on an untouched test set.

Use the separate nested evaluation command for a fresh training procedure. It starts with all original USBC10 candidate features and ignores saved tuned parameters and historical feature pruning. Each outer test fold stays out of parameter tuning, early stopping and category learning. Inner folds choose the parameters and number of boosting rounds. The final model in each outer fold uses all its training rows and that fixed number of rounds.

```bash
uv run python scripts/evaluate_classifier.py --start-year 2025 --end-year 2025
uv run python scripts/evaluate_classifier.py --label confirmed --start-year 2025 --end-year 2025
```

The defaults use five outer folds, three inner folds and 20 fresh trials per outer fold. Outputs go to `nested_classifier/<label>/<timestamp>/` under the resolved output root. `--output-dir` selects an exact new directory. The command saves settings, trial histories and aggregate metrics without writing predictions to the database. Random folds estimate performance within the selected period. They do not assess transport to future years or validate past M1 fits. See the [November evaluation and sensitivity evidence](../notes/20261108-model-review-evidence.md) for the completed, smaller search on 2025 records.

The CLI writes to `output/fit_model_<profile>/<timestamp>/` by default when a profile is supplied, or `output/fit_model/<timestamp>/` otherwise. `--output-dir` overrides the location. Outputs include configuration, a manifest, metrics, the fitted model, diagnostic tables and plots, and a copied Quarto template. `parameter_source` in `config.json` and `run_config.json` states where the hyperparameters came from. With `--render`, the command exits with status 1 if the report does not render.

Permutation importances are weighted to represent all validation births. Do not compare them with tables made before 23 December 2026, which had no weights.

To refit with saved parameters, pass `--no-optimize` and the intended `--model-id`. The command then uses the parameters registered for that model. `--prior-best-params <params.json>` replaces them; the file must match the model. The 2025 refit retains the existing features and parameters while expanding the fitted cohort; it does not reuse the earlier fitted trees.

`--write-predictions` changes the DuckDB database. It writes scores and quota-based `ds_pred_missing*` flags for the selected model. A flag identifies a selected high-scoring birth, not a validated missed diagnosis. The quota makes the selected count depend on the recorded count. In each year and month, the quota is 1.5 times the recorded count, rounded up. The multiplier is an assumption. Births with unknown recorded status can receive a score but are never flagged. Equal scores are settled by `id`. The new scores and flags replace the old ones in one transaction, so a failed write leaves the old values in place.

## Aggregate Bayesian models

The [model inventory](models/README.md) describes DSP001–DSP010 and their assumptions.

```bash
uv run python scripts/fit_core_reduction_model.py DSP004 --profile reporting --render
uv run python scripts/fit_core_reduction_model.py DSP008 --years 2004-2024 --profile reporting --draws 4000 --tune 4000 --target-accept 0.99 --render
uv run python scripts/fit_core_reduction_model.py --help
```

The [model inventory](models/README.md#sampler-settings) gives the sampler settings that passed for each model. DSP007–DSP010 require the extracted surveillance anchor. DSP010 also requires the anomaly panel and its condition table. See the [source extraction note](../notes/20260803-degraaf-surveillance-workbook-extraction.md) and [panel note](../notes/20260804-dsp010-anomaly-panel-recording-factor.md) for source requirements.

Three scripts prepare or check these inputs:

- `extract_degraaf_surveillance.py` writes the surveillance anchor to `output/degraaf_surveillance/`. It needs a workbook that this repository does not hold.
- `extract_surveillance_anomaly_trends.py` fits the Texas trends for the DSP010 condition table. It needs the registry workbook named in the script. It also replaces two tracked CSV files in `data/`, unless you pass `--no-install`.
- `audit_certificate_revision_era.py` compares the recorded Down syndrome item across certificate versions for 1989–2024. It needs the anchor, and it writes four tables to `output/certificate_revision_audit/`.

`DSPOP_OUTPUT_ROOT` does not move these three folders. Use `--output-root` instead.

Core runs write to `output/selection_core_reduction/<model_id>/<timestamp>/`. Inspect `validation.json`, `manifest.json`, the saved configuration and predictive checks before using estimates. An 89% interval on an expected count does not describe all uncertainty in the unknown realised count. Old fits without the current provenance and validation remain unvalidated.

`validation.json` also counts the iterations that reached the sampler's maximum tree depth. The sampler ends each trajectory when it starts to turn back. A trajectory that reaches the depth limit ends before that, so sampling is less efficient. The count gives a warning, not a failure. `max_treedepth_source` names the sample statistic counted: `reached_max_treedepth` from the PyMC sampler or `maxdepth_reached` from nutpie. Without either flag, the count uses `n_steps` and the limit nutpie records in `max_treedepth`. An iteration counts when its steps reach `2**max_treedepth - 1`. That count is an upper bound, because it also includes trajectories that turned back in their last doubling.

```bash
uv run python scripts/audit_anchored_chain_health.py --strict
uv run python scripts/compare_core_reduction_models.py --help
uv run python scripts/compare_core_reduction_sensitivities.py --help
```

With `--strict`, the chain audit exits 1 unless every run is CLEAN. It also fails when it finds no fits, or when a named directory holds no fit. INCOMPLETE means that a run has missing or infinite draws, or only one chain. Both comparison scripts read `validation.json` and warn about an unhealthy fit. The sensitivity envelope leaves such a fit out and names it.

The DSP009 recording-drift scenarios refit that model with no drift, the default drift, a wider drift and a flat prevalence forecast:

```bash
uv run python scripts/run_dsp009_drift_scenarios.py --dry-run
uv run python scripts/run_dsp009_drift_scenarios.py
```

Each scenario runs the fit command in its own process with the same cohort, years (2004–2024 by default), profile and seed. `--duckdb-path` passes another births database, such as the accepted import candidate, to every fit. Runs write to `output/selection_core_reduction/drift_scenarios/<timestamp>/`: `plan.json`, one fit directory per scenario, `drift_scenarios.csv` and `status.json`. The table compares each fit's recording change over 2016–2023 with the pooled registry trend, and the command rewrites it after every fit. `--years` must cover 2016–2024. A failed fit or validation gives a non-zero exit status. The scenarios are allocation checks; report them side by side.

The sensitivity grids refit a base model and change one assumption in each other fit:

```bash
uv run python scripts/run_dsp_sensitivities.py --dry-run
uv run python scripts/run_dsp_sensitivities.py --grids anchor --bases DSP008
```

The `anchor` grid varies the observation SD, the error correlation between windows, the windows used, the starting prevalence prior, the window weights and the recorded cases, from DSP008 and from DSP009 with the default drift. The `panel` grid gives DSP010 a shared prevalence trend, a fixed loading of one and each set of three controls. The `reduction` grid varies the DSP004 false-positive rate and reduction priors. `--bases` and `--fits` choose a subset, and `--duckdb-path` passes a births database to every fit. Runs write to `output/selection_core_reduction/sensitivity_grids/<timestamp>/`: `plan.json`, one directory per fit under its base, `sensitivity_fits.csv` with each fit's validation, `sensitivity_grid.csv` with each quantity's change from the base, and `status.json`. Audit the anchored fits with `audit_anchored_chain_health.py --strict`. Pass the DSP004 base and its fits to `compare_core_reduction_sensitivities.py` for the fuller table. Report each fit beside its base.

Model comparisons must use compatible cohorts, likelihoods and external-data assumptions. Do not pool draws from calibration scenarios or label their outer range as a credible interval. Do not compare August 2026 fits with current fits as if the code were unchanged. The [December 2026 refits](../notes/20261219-dsp-refits.md) replace them and set the two side by side.

## Three-stage selection model

This is a separate model family in the same package, not a DSP identifier. It splits the recorded probability into baseline livebirth risk, screening/termination pass-through and recording sensitivity. The [package README](../src/dspopulations_us_birth_certificates/selection/README.md) documents its API and priors.

```bash
uv run python scripts/fit_selection_model.py --variant C --spec full --profile reporting --render
uv run python scripts/compare_selection_variants.py --help
uv run python scripts/run_selection_sensitivity.py
```

The fit command writes `validation.json` and exits with status 2 when the numerical checks fail. The fit is kept.

Three scripts read a saved fit. The first two print tables and use the latest variant C fit unless you name another:

```bash
uv run python scripts/selection_coefficients.py
uv run python scripts/demographics_by_ethnicity.py
uv run python scripts/render_selection_diagnostics.py --fit-dir output/selection/C/full/<timestamp>
```

`selection_coefficients.py` sets each demographic coefficient beside its prior. `demographics_by_ethnicity.py` gives rates, reduction and recording by maternal race and Hispanic origin. It gives the reduction before and after adjustment for maternal age. `render_selection_diagnostics.py` draws the diagnostic figures and tables again. All three depend on the fit's priors.

The sensitivity command fits the full three-stage model against the same recorded counts in every scenario. It changes baseline prevalence, recording, termination or false positives one family at a time. These stress tests are specified in `selection/sensitivity.py`; they are not confidence ranges from external studies. Defaults use four chains with 1,500 tuning and 1,500 retained draws per chain. Results go to `selection_sensitivity/<timestamp>/` under the resolved output root. `--scenarios` selects named cases and `--output-dir` selects an exact new directory.

Each case saves numerical validation, annual and total estimates, replicated-count checks and recording-anchor diagnostics. The command combines cells with identical model probabilities, which leaves the posterior unchanged. Clinical-stratum checks need the original cells and are not part of this study. A failed numerical check remains visible and gives a non-zero exit status after all cases finish. Read the [evidence note](../notes/20261108-model-review-evidence.md) before interpreting the estimates.

## State ratio model

`SSR001` models certificate and surveillance counts by state. It estimates the ratio of certificate prevalence to surveillance prevalence by state and year. The ratio is not recording sensitivity. The [model inventory](models/README.md#state-ratio-model) gives the equations, rules, outputs and limits.

```bash
uv run python scripts/fit_state_ratio_model.py --prior-only
uv run python scripts/fit_state_ratio_model.py
uv run python scripts/fit_state_ratio_model.py --help
```

The command reads the tracked CDC WONDER extracts and the [surveillance tables](surveillance-data.md) under `data/`. It does not need `data/us_births.db`. Rebuild the surveillance tables first if their sources changed.

Run the prior-only command first and read `prior_ranges.csv`. The prior ranges should cover the observed ranges. Then read `validation.json`, `manifest.json` and `tables/fit_checks.csv` before any estimate.

Three more commands check the model:

```bash
uv run python scripts/check_state_ratio_heldout.py
uv run python scripts/fit_state_ratio_scenarios.py
uv run python scripts/check_state_ratio_calibration.py --jobs 4
```

By default, the state ratio commands keep 4,000 draws per chain after 2,000 tuning steps, because this model can fail numerical validation with fewer. `--output-dir` must name a new or empty directory.

Read `status.json` first in each run. The inventory explains the [held-out checks](models/README.md#held-out-checks), the [scenarios](models/README.md#scenarios) and the [calibration](models/README.md#simulation-based-calibration). Report scenario fits side by side and do not pool draws across scenarios.

## Descriptive and classifier comparisons

For the reviewed 2018–2025 trends in confirmed and pending Down syndrome
records by maternal age and race and ethnicity, run:

```bash
uv run python scripts/analyse_recorded_ds_trends.py
```

The command reads the database without changing it and writes a new run under
`output/recorded_ds_age_dependent/`. It fits separate age-dependent models for
the two statuses, simulates the group-difference tests, and saves aggregate
tables and PNG/SVG figures. The run keeps its counts by age and group in an
`unpublished` folder, because many are
[too small to publish](data-preparation.md#small-counts-in-published-tables).
`--counts-csv` accepts that file from an earlier run instead of querying the
database. `--output-dir` selects an exact new directory.
Read the [research note](../notes/20261108-recorded-ds-age-dependent-trends.md)
for the exploratory findings and limits. These models describe recorded
status, not true prevalence or recording sensitivity.

For national age-adjusted trends in recorded Down syndrome births, run:

```bash
uv run python scripts/analyse_national_recorded_ds_trend.py
```

The command reads the database without changing it and writes a new run under
`output/recorded_ds_national_trend/`. For 2018–2025 it combines confirmed and
pending records, standardises to 2018 maternal ages, fits age-adjusted Poisson
trends overall and by maternal-age band, tests the effect of unknown status and
lines up CDC WONDER and NBDPN figures. For 1989–2025 it uses the item that is
comparable across certificate revisions, with births of known status as the
denominator. It fits trends within periods set by certificate changes and
unknown-status shares, and tests the gap between certificate types in
2004–2015.
`--counts-csv` accepts `unpublished/year_age_certificate_counts.csv` from an
earlier run.
Read the [research note](../notes/20261125-national-recorded-ds-trend.md) for
the findings and limits.

To compare certificate counts with published surveillance counts, run:

```bash
uv run python scripts/analyse_surveillance_recording.py
```

The command reads tracked aggregate CSVs, so it needs no database or download.
Rerun the surveillance build first only after changing its sources. The command
writes a new run under `output/surveillance_recording/`. It summarises certificate-to-surveillance
ratios across statewide programmes, fits annual trends for the Texas, New York
and Michigan registries and compares maternal race and Hispanic-origin groups
within states. Read the
[research note](../notes/20261211-surveillance-recording-evidence.md) for the
findings and limits. The ratio is not recording sensitivity.

To estimate national live births from surveillance rates by maternal age, run:

```bash
uv run python scripts/analyse_live_birth_level.py
```

The command reads tracked aggregate CSVs and writes a new run under
`output/live_birth_level/`. It also compares each programme with itself over
time, and sets the results beside DSP008 and DSP010. Read
the [level note](../notes/20261222-live-birth-level.md) for the findings and
limits.

To adjust the yearly Texas, New York and Michigan registry counts for maternal
age, run:

```bash
uv run python scripts/adjust_registry_series_for_age.py
```

The command reads tracked aggregate CSVs and writes a new run under
`output/registry_age_adjustment/`. Read the
[registry note](../notes/20261223-registry-age-adjustment.md) for the findings
and limits.

```bash
uv run python scripts/analyse_descriptive.py --render
uv run python scripts/analyse_predicted.py --render
uv run python scripts/compare_predicted.py --help
```

The descriptive report queries recorded births. It covers 1989 to 2024 by default, because the reference series for expected counts end in 2024. Use `--years` for another range that ends in 2014 or later.

The predicted and comparison reports describe births that a classifier selected. Their distributions cannot be treated as the characteristics of all missed Down syndrome births. By default, `analyse_predicted.py` covers the training years of the registered models that write the flag column. `compare_predicted.py` needs two complete runs for the same years.

All three reports are local working files. Their tables and figures can show counts from 1 to 9, so do not publish them. See the rule on [small counts](data-preparation.md#small-counts-in-published-tables).

## Report rendering

Install the Quarto CLI separately. `--render` copies the appropriate template into the run directory and renders it with the run's tables and configuration. To render a copied template again:

```bash
uv run quarto render output/<run-directory>/index.qmd --to html
```

Replace the example path with the actual run directory. Templates in `docs/` do not contain study results by themselves. `docs/report/` currently contains only an overview scaffold; it does not assemble the run reports into a complete book.

The data queries and calculations are in the Python analysis modules. Preserve saved run configurations, manifests and source hashes when reviewing historical reports.
