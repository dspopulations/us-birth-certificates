# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: dspop-us-birth-certificates
#     language: python
#     name: python3
# ---

# %% [markdown]
# > [!NOTE]
# > AI-assisted documentation revision by Codex (GPT-6).
#
# # Predictors 11 - Predictors of recorded DS live births
#
# Runs experiment `exp_0011` via the shared training/evaluation pipeline.
# This notebook cannot run: `experiment_runner` and `experiments/exp_0011.py` are no longer in the repository.
# It is kept as a record. Use `scripts/fit_model.py` for current fits.

# %%
from experiment_runner import run_experiment
from experiments.exp_0011 import config

# %%
results = run_experiment(config)

# %% [markdown]
# ## Results summary

# %%
for r in results:
    print(f"\nModel {r.variant.index}: {r.variant.label}")
    print(f"  Features: {len(r.features)}")
    print(f"  Best iteration: {r.best_iteration}")
    for metric, value in r.metrics.items():
        print(f"  {metric}: {value:.6f}")
