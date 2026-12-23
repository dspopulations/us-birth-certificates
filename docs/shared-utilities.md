> [!NOTE]
> AI-assisted update by Claude Code (Opus 5.6).

> [!NOTE]
> AI-assisted revision by Claude Code (Opus 5.5).

> [!NOTE]
> AI-assisted revision by Codex (GPT-6).

# Shared utility contracts

`pyproject.toml` resolves `dse-research-utils` from public tag `v0.19.8` in the [research repository](https://github.com/dseinternational/research). `uv.lock` records the release commit and transitive versions. Install with `uv sync --locked`.

This package supplies the scientific stack through its core dependencies and the `boosting`, `columnar`, `dependence`, `graphs`, `jax`, `notebook` and `tuning` extras. Keep repository-only dependencies and development tools in this repository's metadata. The commented local source override points to `../../dseinternational/research/src/python`.

## Local adapters

Shared functions perform generic calculations. Local adapters retain the study's decisions and output formats.

| Local helper | Shared function or module | Local contract |
| --- | --- | --- |
| `intervals.equal_tail_interval` | `statistics.array_intervals.equal_tail_interval` | `0 < prob < 1`, explicit NaN policy, scalar full reduction; `posterior_mean_eti` uses the mean |
| `feature_groups.feature_groups_from_linkage` | `ml.feature_groups.feature_groups_from_linkage` | `cluster_NN` identifiers, ordering by first feature, default cut 0.30, empty and singleton handling |
| `stats_utils` and pipeline linkage | `ml.feature_groups.linkage_from_dissimilarity` | Distance-correlation dissimilarity, average linkage and singleton shape `(0, 4)` |
| `ml_utils.group_permutation_importance` | `ml.permutation.heldout_permutation_deltas` | Donor-plan order, absent-feature handling, positive-class column, sample weights, scorer direction, table schema and ranking |
| `manifest` and `selection.io` | `metadata.provenance` | Selected git fields, package list, source and input hashes, manifest keys; selection also retains raw working-tree status |
| `file_io` | `storage.files.atomic_write` and mode probe | Atomic JSON/CSV replacement, encoding and umask-derived permissions |
| `plot_utils.save_fig` and SHAP figure helper | `plot.io.save_styled_figure` | PNG/SVG/CSV names, DPI, tight bounds, unindexed CSV and caller-owned figure closing |
| Selection validation | Public energy diagnostic and diagnostic-table reductions | Strict R-hat cutoff, inclusive effective-sample-size and energy cutoffs, tail effective sample size at the 11% and 89% quantiles, constant exemptions and failure for missing diagnostics |

Change study behaviour in the adapter rather than duplicating a shared implementation. For new generic operations, import the shared function directly. The `repl_utils.py` module remains a notebook compatibility shim.

## Current behaviour

### Numerical adapters

- Interval inputs become 64-bit floats. An empty array gives NaN bounds. Omitting NaN values also hides the reduction warnings.
- Group permutation keeps nullable column types.
- A manifest written from a detached checkout has `branch: null`.

### Figures

- Series take `CHART_COLOURS`, which is also the default property cycle. Images take the sequential scale, or the diverging scale for signed values.
- `plot_colours.py` names colours by role, so a quantity keeps one colour in every figure. Recorded births are pink. Estimated births and external references are green.
- `categorical_palette()` raises an error for more than six categories. The predicted-analysis groupings with seven to eleven categories therefore name the `tab10` or `viridis` colour map.
- If the SVG backend fails, the figure helper warns and still writes the other files.
- A saved figure changes only when its script runs again. Check the legend when you compare a new figure with one made before November 2026, because the colour order changed.

### Sampling and diagnostics

- The project's validation thresholds are local. The shared package supplies the calculations.
- Use `selection.diagnostics.summary_table` rather than `az.summary` for validation. It calculates the tail effective sample size at the 11% and 89% quantiles, and the race surveillance audit uses the same function. From version 1.4, ArviZ uses the ends of the interval, which are the 5.5% and 94.5% quantiles for an 89% interval. The same draws then give a different value.
- The cutoff of 400 therefore does not check the outer tails. A change to ArviZ's quantiles is a separate study decision. It would need a check of stored fits against the cutoff.

### Tuning

A tuned parameter set stays usable after an Optuna upgrade, but it is not the result of a new search. Record the sampler version and settings when you compare or resume studies.

### Files

- DuckDB 1.x cannot read the database files that DuckDB 2 writes.
- The import writes typed Arrow batches to DuckDB, and DuckDB writes the optional Parquet exports. `truststore` supplies trusted certificates for CDC downloads. `pyreadstat`, from the `columnar` extra, supports the SPSS exports.
- Do not rewrite old manifests to look current. A trace that opens is not a fit that meets the current model or validation rules. See the [September code review](../notes/20260905-dsp-code-review-fixes.md).

## Upgrade evidence

Each check applies to the versions and inputs tested at that upgrade. None of them checked every stored fit.

| Release | Date | Recorded work |
| --- | --- | --- |
| v0.13.0 | 6 September 2026 | Import, environment, plot and report compatibility audit; [issue 111](https://github.com/dspopulations/us-birth-certificates/issues/111) |
| v0.14.0 | 7 September 2026 | Local adapter adoption and differential-output checks; [issue 113](https://github.com/dspopulations/us-birth-certificates/issues/113) |
| v0.15.0 | 9 September 2026 | Numerical-stack upgrade and fast/slow tests; new Optuna search defaults; [issue 115](https://github.com/dspopulations/us-birth-certificates/issues/115) |
| v0.17.0 | 4 October 2026 | Public diagnostic and permission helpers; [PR 130](https://github.com/dspopulations/us-birth-certificates/pull/130) |
| v0.18.0 | 7 October 2026 | Design-token plot colours and role colours; [PR 133](https://github.com/dspopulations/us-birth-certificates/pull/133) |
| v0.19.3 | 4 November 2026 | Higher pandas and Polars minimums; new PyMC, PyTensor and JAX; orange before green in the palette; [PR 138](https://github.com/dspopulations/us-birth-certificates/pull/138) |
| v0.19.4 | 8 November 2026 | pandas 3.1.1. A synthetic comparison kept source codes, missing values, schemas, annual counts and 98 grouped selection counts. A PyMC 6.0.1 trace still opened. The project uses no LKJ distribution, so the PyMC 6.4 correction does not affect its fits; [issue 139](https://github.com/dspopulations/us-birth-certificates/issues/139) |
| v0.19.5 | 12 December 2026 | PyMC 6.5.0, PyTensor 3.4.1 and scikit-learn 1.10.0. The variant C model gave the same log probability at four points on 216 simulated cells and kept 64-bit precision. Precision and recall metrics matched on 5,000 synthetic labels; [PR 158](https://github.com/dspopulations/us-birth-certificates/pull/158) |
| v0.19.6 | 22 December 2026 | PyMC 6.5.1, h5netcdf 1.9.0, ArviZ 1.4.0 and PyArrow 27.0.0. The variant C model gave the same log probability and gradient at four points. `summary_table` gave the same summary for fixed draws. Each environment read the other's trace and Parquet files; [PR 162](https://github.com/dspopulations/us-birth-certificates/pull/162) |
| v0.19.7 | 22 December 2026 | Higher minimums, already met by the lock; [PR 163](https://github.com/dspopulations/us-birth-certificates/pull/163) |
| v0.19.8 | 23 December 2026 | The `io` extra is no longer used, so `orjson` and `tabulate` leave the lock. No other locked package changes; [PR 165](https://github.com/dspopulations/us-birth-certificates/pull/165) |

For future upgrades, read the tagged [migration guide](https://github.com/dseinternational/research/tree/v0.19.8/docs), check the code that uses the changed parts and run the tests for those paths. Compatible dependencies do not validate saved fits or show that new outputs match old ones.
