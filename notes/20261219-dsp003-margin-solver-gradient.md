> [!NOTE]
> Drafted by Claude Code (Opus 5.5).

# DSP003 sampling failure and the margin solver's gradient

## Summary

DSP003 stopped sampling well after the September 2026 code-review fixes. The cause was the gradient of its margin solver, not the model. At about a quarter of posterior draws, the gradient of the log density was wrong. NUTS then needed very small steps and long trajectories.

The fix keeps the solver's value and changes only how its gradient is computed. The model's equations, priors and data are unchanged. No other DSP model uses this solver.

## What failed

DSP003 lets prenatal reduction vary smoothly with maternal age. For each year, an intercept is chosen so that the age curve, weighted by expected Down syndrome births, matches that year's national reduction. This is the "margin". Commit `78e5d31` (September 2026) replaced 12 plain Newton steps with 64 bracketed Newton steps. A bracketed step falls back to bisection when a Newton step would leave the interval known to hold the root.

The refits of 19 December 2026 (seed 47, four chains, years 2016–2024) all failed numerical validation:

| Run | Sampler | Draws / tuning | Target acceptance | Max R-hat | Min ESS |
| --- | --- | --- | --- | --- | --- |
| `20261219-main` | nutpie | 1,500 / 1,500 | 0.95 | 1.024 | 268 |
| `20261219-retry` | nutpie | 4,000 / 6,000 | 0.995 | 1.98 | 5 |
| `20261219-pymc` | PyMC | 1,500 / 1,500 | 0.95 | 1.006 | 367 |

ESS is effective sample size. The values come from each run's `validation.json` in the refit session's output folder. In `20261219-main`, every iteration used 1,023 leapfrog steps, the maximum for a tree depth of 10. The mean step size was 0.0026. The August reporting fit (`20260802-base-reporting`, made before `78e5d31`, PyMC sampler) had a mean step size of 0.17 and a mean of 31 leapfrog steps.

The December estimates matched August (see the refit table below). This fits a gradient fault. NUTS still targets the right distribution when its gradient is wrong but fixed for each position, because the accept step uses the log density itself. It must take tiny steps to do so.

## Cause

### The log density was smooth but its gradient was wrong

DSP003 was rebuilt from the saved aggregate cells of `20261219-main`. At random posterior draws, the automatic gradient was compared with a central finite difference along a random direction. Finite differences with steps of 1e-4 and 1e-6 agreed, so the log density was smooth there. At 73 of 300 draws, the automatic gradient differed from the finite difference by more than 1e-4 times one plus the finite difference's size. Some errors changed the gradient's sign.

The solver alone was then checked against its implicit derivative. If $r(x, \theta) = 0$ defines the intercept $x$, the implicit derivative is $-\partial_\theta r / \partial_x r$. At 271 of 1,000 draws, the gradient of a random weighted sum of the nine yearly intercepts differed from it by more than 1e-8. The largest error was 2.6. When years were checked one at a time, one or two years were usually wrong, and the error in an offset's gradient was usually close to 0.5 or 0.25.

### Why the gradient was wrong

Near the root, the residual is at rounding level. In one traced case it was ±5.6e-17. The iterates then alternate between two adjacent floating-point numbers, which are also the bracket ends. Whether a Newton step is "inside" the bracket, and whether the residual is positive, are decided by rounding error.

In one compiled graph, the forward pass took the Newton branch at every step for a failing draw. The gradient from that same graph still had an error of 0.5. A copy of the solver without the bisection branch, which followed the same forward path, had an exact gradient. So the reverse pass, which re-evaluates the branch tests, took bisection or bracket-update branches that the forward pass did not take. A bisection step averages the derivatives of the two bracket ends. Some bracket ends still held their starting values, such as `target - max(offset)`, whose derivatives are unrelated to the root. The error grew with each extra step: 0.25 after five steps, 0.375 after six, and 0.5 by 16.

The old solver had no branches. The derivative of its last Newton step at the root equals the implicit derivative, so its gradient was right.

## Fix

`calibrated_age_intercept` in `core_math.py` still finds the root with the bracketed iterations. Their result is now cut from the gradient with PyTensor's `disconnected_grad`. One Newton step from that root gives the returned value. Its derivative is the implicit derivative plus terms proportional to the residual, which is about 1e-16.

At the same 1,000 posterior draws:

- the intercept changed by at most 1e-15;
- the largest gradient error fell from 2.6 to 1.8e-15;
- one evaluation of the value and gradient fell from about 209 to 83 microseconds, because the reverse pass no longer runs through 64 steps.

The bracketing still protects the value at wide offsets, which was the reason for `78e5d31`. The existing test at wide offsets still passes.

`test_margin_solver_gradient_is_implicit_derivative_at_converged_roots` in `tests/test_core_review_regressions.py` checks the gradient for the target, offsets and weights against the implicit derivative. It uses 50 seeded synthetic cases. On this machine, 23 of 100 such cases failed with the old solver, and the test failed on it. Rounding differs across platforms, so the test may not catch the old fault everywhere. The fixed gradient does not depend on that rounding.

## Refit

DSP003 was refitted at commit `44c66f5` with the command below. The births database was read in read-only mode from the main checkout.

```bash
uv run python scripts/fit_core_reduction_model.py DSP003 --profile reporting --years 2016-2024 --duckdb-path <main checkout>/data/staging/natality/us_births.db --output-dir output/selection_core_reduction/DSP003/20261219-gradient-fix
```

The aggregate cells had the same hash as those of `20261219-main`. The run passed numerical validation. The largest R-hat was 1.006, and the smallest effective sample size was 990. There were no divergences, and the largest margin error was 3.3e-16. The whole script took 31 seconds on this machine. The refit session reported 684 seconds for `20261219-main`.

| Run | Sampler | Mean step size | Mean leapfrog steps | Expected count, 2016–2024 (95% interval) | Recording sensitivity `recording_s` (95% interval) |
| --- | --- | --- | --- | --- | --- |
| `20260802-base-reporting` | PyMC | 0.17 | 31 | 41,834 (39,052 to 44,512) | 0.364 (0.341 to 0.390) |
| `20261219-main` | nutpie | 0.0026 | 1,023 | 41,666 (38,999 to 44,180) | 0.365 (0.343 to 0.391) |
| `20261219-pymc` | PyMC | 0.0028 | 1,023 | 41,870 (39,183 to 44,473) | 0.363 (0.341 to 0.389) |
| `20261219-gradient-fix` | nutpie | 0.21 | 24 | 41,853 (39,021 to 44,606) | 0.364 (0.340 to 0.390) |

The expected count is the model's expected number of live births with Down syndrome. It is not a count of verified cases. The intervals are equal-tailed. The August run used 3,000 draws and 3,000 tuning steps per chain; the others used 1,500 of each. The August, `20261219-pymc` and `20261219-gradient-fix` runs agree closely. `20261219-main` gives an expected count about 190 lower. It did not converge, so its Monte Carlo error is larger. Together with the unchanged solver values, this supports the view that `78e5d31` changed the gradient, not the posterior. In `20261219-pymc`, PyMC flagged 78% of iterations as reaching the maximum tree depth. Every iteration still used 1,023 leapfrog steps.

The slow synthetic-data test for DSP003, `test_joint_simulation_fit_numerical_health`, also passed.

## What this does not show

This fixes a numerical fault. It does not test DSP003's assumptions, such as the Morris age curve, the reduction prior or the smoothness of the age effect. DSP003 remains a diagnostic for how the national reduction might be shared across maternal ages. Numerical validation passing does not make it a preferred estimate.
