"""Console output for the project's commands.

The primitives come from :mod:`dse_research_utils.console`. This module adds
the tables that are specific to this project: run and model configuration,
feature importance, Optuna studies and artefact lists.

All helpers write to the shared console. A test can capture their output with
``dse_research_utils.console.console.set_console``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from dse_research_utils.console.console import get_console, print_panel, print_table
from dse_research_utils.console.format import format_value as _format_value
from dse_research_utils.console.sections import (
    banner as _banner,
)
from dse_research_utils.console.sections import (
    section_header as _section_header,
)
from dse_research_utils.console.sections import (
    subsection as _subsection,
)
from dse_research_utils.console.tables import key_value_table as _key_value_table
from rich.box import SIMPLE_HEAVY
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

# The style tags that messages may use. Add a tag here before using it.
_STYLE_TAG = re.compile(r"(\[/?(?:bold|blue|cyan)\])")


# ---------------------------------------------------------------------------
# Section scaffolding
# ---------------------------------------------------------------------------


def banner(title: str, subtitle: str | None = None) -> None:
    """Print a large, framed banner — one per command invocation."""
    _banner(title, subtitle)


def section(title: str) -> None:
    """Print a section rule. Use once per logical pipeline step."""
    _section_header(title)


def subsection(title: str) -> None:
    """Print a minor section marker (e.g. sub-step within a pipeline stage)."""
    _subsection(title)


def _styled(message: str) -> str:
    """Keep the known style tags in ``message`` and escape other brackets.

    Rich reads ``[usbc10]`` in a label or a path as a style tag and drops it,
    and it raises an error for ``[/x]``.
    """
    parts = _STYLE_TAG.split(message)
    parts[::2] = [escape(text) for text in parts[::2]]
    return "".join(parts)


def success(message: str) -> None:
    get_console().print(f"[bold green][OK][/bold green] {_styled(message)}")


def warning(message: str) -> None:
    get_console().print(f"[bold yellow][!][/bold yellow] {_styled(message)}")


def info(message: str) -> None:
    get_console().print(f"[dim]*[/dim] {_styled(message)}")


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------


def kv_table(
    title: str,
    items: Iterable[tuple[str, Any]],
    *,
    key_header: str = "Setting",
    value_header: str = "Value",
) -> Table:
    """Build a two-column key/value table. Keys, values and title are plain text."""
    return _key_value_table(
        [(escape(str(key)), escape(_format_value(value))) for key, value in items],
        title=escape(title),
        key_header=key_header,
        value_header=value_header,
    )


def print_kv(title: str, items: Iterable[tuple[str, Any]]) -> None:
    print_table(kv_table(title, items))


# ---------------------------------------------------------------------------
# Config / run setup
# ---------------------------------------------------------------------------


def print_run_header(
    *,
    command: str,
    profile: str | None,
    output_dir: Path,
    model_id: str | None = None,
) -> None:
    """Top-of-run banner + short parameter summary."""
    title = f"{command}"
    subtitle = f"profile = {profile or 'default'}"
    if model_id:
        subtitle += f" • model = {model_id}"
    subtitle += f" • started {datetime.now(UTC).isoformat(timespec='seconds')}"
    banner(title, subtitle)
    info(f"Output directory: [blue]{output_dir}[/blue]")


def print_fit_config(config: Any) -> None:
    """Render a ``FitConfig``-ish dataclass as a table (best-effort, by dict())."""
    data = vars(config) if hasattr(config, "__dict__") else dict(config)
    print_kv("Fit configuration", data.items())


def print_model_config(model_config: Any) -> None:
    """Summarise a ``ModelConfig`` instance in a single table + feature lists."""
    rows: list[tuple[str, Any]] = [
        ("model_id", getattr(model_config, "model_id", None)),
        ("variant_of", getattr(model_config, "variant_of", None)),
        ("target_var", getattr(model_config, "target_var", None)),
        ("year_range", getattr(model_config, "year_range", None)),
        ("include_unknown", getattr(model_config, "include_unknown", None)),
        ("numeric features", f"{len(model_config.numeric_features)}"),
        ("categorical features", f"{len(model_config.categorical_features)}"),
    ]
    print_table(kv_table("Model configuration", rows))

    if model_config.numeric_features:
        print_panel(
            Panel(
                ", ".join(model_config.numeric_features),
                title="Numeric features",
                title_align="left",
                border_style="green",
                padding=(0, 1),
            )
        )
    if model_config.categorical_features:
        print_panel(
            Panel(
                ", ".join(model_config.categorical_features),
                title="Categorical features",
                title_align="left",
                border_style="green",
                padding=(0, 1),
            )
        )


def print_run_config(run_config: Any) -> None:
    """Render a ``RunConfig`` as a single-row table."""
    rows: list[tuple[str, Any]] = [
        ("preset", getattr(run_config, "name", None)),
        ("n_trials", getattr(run_config, "n_trials", None)),
        ("num_boost_round", getattr(run_config, "num_boost_round", None)),
        ("early_stopping_rounds", getattr(run_config, "early_stopping_rounds", None)),
        ("shap_mode", getattr(run_config, "shap_mode", None)),
        ("shap_subsample_size", getattr(run_config, "shap_subsample_size", None)),
        ("random_seed", getattr(run_config, "random_seed", None)),
    ]
    print_table(kv_table("Run configuration", rows))


def print_params(title: str, params: Mapping[str, Any]) -> None:
    """Pretty-print a parameter dict (e.g. best Optuna params)."""
    if not params:
        get_console().print(f"[dim]{escape(title)}: (none)[/dim]")
        return
    print_table(kv_table(title, sorted(params.items())))


# ---------------------------------------------------------------------------
# Data / split summaries
# ---------------------------------------------------------------------------


def print_data_summary(
    df_rows: int,
    target_var: str,
    positives: int,
    *,
    year_range: tuple[int, int] | None = None,
    include_unknown: bool | None = None,
) -> None:
    base_rate = positives / df_rows if df_rows else 0.0
    rows: list[tuple[str, Any]] = [
        ("rows", df_rows),
        ("target", target_var),
        ("positives", positives),
        ("base rate", f"{base_rate:.6f}  ({base_rate * 100:.3f}%)"),
    ]
    if year_range is not None:
        rows.append(("year range", f"{year_range[0]}-{year_range[1]}"))
    if include_unknown is not None:
        rows.append(("include unknown", include_unknown))
    print_table(kv_table("Predictors frame", rows))


def print_split_summary(
    X_train,
    X_valid,
    y_train,
    y_valid,
) -> None:
    """Single table showing train/valid row counts, positives, and rates."""
    table = Table(
        title="Train / valid split",
        title_style="bold",
        box=SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    table.add_column("Split", style="cyan", no_wrap=True)
    table.add_column("Rows", justify="right")
    table.add_column("Positives", justify="right")
    table.add_column("Rate", justify="right")
    for label, X, y in (("train", X_train, y_train), ("valid", X_valid, y_valid)):
        positives = int(np.asarray(y).sum())
        rate = positives / len(y) if len(y) else 0.0
        table.add_row(label, f"{len(X):,}", f"{positives:,}", f"{rate * 100:.3f}%")
    print_table(table)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def print_metrics_table(metrics: Mapping[str, Any]) -> None:
    """Render the ``compute_metrics`` output as a two-column table."""
    # Order metrics from most informative downward; stragglers follow.
    preferred = (
        "average_precision",
        "roc_auc",
        "log_loss",
        "brier_score",
        "mean_predicted_prob",
        "best_iteration",
        "n_valid",
        "n_positive_valid",
    )
    items: list[tuple[str, Any]] = []
    for key in preferred:
        if key in metrics:
            items.append((key, metrics[key]))
    for key, value in metrics.items():
        if key not in preferred:
            items.append((key, value))
    print_table(kv_table("Validation metrics", items, key_header="Metric"))


# ---------------------------------------------------------------------------
# Feature importances
# ---------------------------------------------------------------------------


def _importance_table(
    title: str, df, feature_col: str, value_col: str, *, n: int = 15
) -> Table:
    if df is None or len(df) == 0:
        raise ValueError(f"{title}: importance frame is empty.")
    ordered = df.sort_values(value_col, ascending=False).head(n)
    table = Table(
        title=f"{title} (top {len(ordered)} of {len(df)})",
        title_style="bold",
        box=SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Feature", style="cyan")
    table.add_column(value_col, justify="right")
    for rank, (_idx, row) in enumerate(ordered.iterrows(), start=1):
        value = row[value_col]
        table.add_row(str(rank), str(row[feature_col]), f"{value:,.4g}")
    return table


def print_gain_importance(df, *, n: int = 15) -> None:
    if df is None or len(df) == 0:
        warning("No gain-importance frame available.")
        return
    print_table(
        _importance_table("Gain importance", df, "feature", "importance_gain", n=n)
    )


def print_permutation_importance(df, *, n: int = 15) -> None:
    if df is None or len(df) == 0:
        warning("No permutation-importance frame available.")
        return
    print_table(
        _importance_table(
            "Permutation importance (mean drop in AP)",
            df,
            "feature",
            "importance_mean",
            n=n,
        )
    )


def print_grouped_permutation_importance(df, *, n: int = 15) -> None:
    if df is None or len(df) == 0:
        warning("No grouped permutation-importance frame available.")
        return
    ordered = df.sort_values("importance_mean", ascending=False).head(n)
    table = Table(
        title=f"Grouped permutation importance (top {len(ordered)} of {len(df)})",
        title_style="bold",
        box=SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Group", style="cyan")
    table.add_column("Dimension")
    table.add_column("Features", overflow="fold")
    table.add_column("Mean AP drop", justify="right")
    for rank, (_idx, row) in enumerate(ordered.iterrows(), start=1):
        features = row.get("features", [])
        if isinstance(features, (list, tuple)):
            feature_text = ", ".join(str(f) for f in features)
        else:
            feature_text = str(features)
        table.add_row(
            str(rank),
            str(row["group"]),
            str(row.get("dimension_hint", "")),
            feature_text,
            f"{row['importance_mean']:,.4g}",
        )
    print_table(table)


def print_shap_importance(df, *, n: int = 15) -> None:
    if df is None or len(df) == 0:
        warning("No SHAP-importance frame available.")
        return
    print_table(
        _importance_table(
            "SHAP importance (mean |value|)", df, "feature", "mean_abs_shap", n=n
        )
    )


# ---------------------------------------------------------------------------
# Optuna
# ---------------------------------------------------------------------------


def print_optuna_summary(study: Any, *, n_top: int = 10) -> None:
    """Summarise a completed Optuna study: best value, best params, top trials."""
    try:
        best_value = float(study.best_value)
        best_params = dict(study.best_params)
        trials = list(study.trials)
    except Exception as exc:  # noqa: BLE001 - diagnostics should never abort a run
        warning(f"Could not summarise study: {exc}")
        return

    from optuna.trial import TrialState

    completed = [t for t in trials if t.state == TrialState.COMPLETE]
    pruned = [t for t in trials if t.state == TrialState.PRUNED]
    failed = [t for t in trials if t.state == TrialState.FAIL]

    overview_rows: list[tuple[str, Any]] = [
        ("best AP", f"{best_value:.6f}"),
        ("trials (total)", len(trials)),
        ("trials (completed)", len(completed)),
        ("trials (pruned)", len(pruned)),
        ("trials (failed)", len(failed)),
    ]
    print_table(kv_table("Optuna study", overview_rows, key_header="Summary"))

    print_params("Best params", best_params)

    if completed:
        table = Table(
            title=f"Top {min(n_top, len(completed))} trials by AP",
            title_style="bold",
            box=SIMPLE_HEAVY,
            header_style="bold magenta",
        )
        table.add_column("Trial", justify="right", style="dim")
        table.add_column("AP", justify="right")
        table.add_column("learning_rate", justify="right")
        table.add_column("num_leaves", justify="right")
        table.add_column("min_data", justify="right")
        table.add_column("feat_frac", justify="right")
        table.add_column("bag_frac", justify="right")
        ranked = sorted(completed, key=lambda t: (t.value is None, -(t.value or 0.0)))[
            :n_top
        ]
        for t in ranked:
            p = t.params
            table.add_row(
                str(t.number),
                f"{t.value:.6f}" if t.value is not None else "-",
                _format_value(p.get("learning_rate")),
                _format_value(p.get("num_leaves")),
                _format_value(p.get("min_data_in_leaf")),
                _format_value(p.get("feature_fraction")),
                _format_value(p.get("bagging_fraction")),
            )
        print_table(table)


# ---------------------------------------------------------------------------
# Artefact listing
# ---------------------------------------------------------------------------


def print_artefact_summary(output_dir: Path) -> None:
    """Walk ``output_dir`` and group artefacts by type for a tidy final report."""
    if not output_dir.exists():
        warning(f"Output directory {output_dir} does not exist.")
        return

    entries = sorted(p for p in output_dir.rglob("*") if p.is_file())
    if not entries:
        warning(f"No artefacts under {output_dir}.")
        return

    by_suffix: dict[str, list[Path]] = {}
    for path in entries:
        suffix = path.suffix.lower() or "(no-ext)"
        by_suffix.setdefault(suffix, []).append(path)

    table = Table(
        title=escape(f"Artefacts in {output_dir}"),
        title_style="bold",
        box=SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Count", justify="right")
    table.add_column("Files", overflow="fold")
    for suffix in sorted(by_suffix):
        paths = by_suffix[suffix]
        rels = [str(p.relative_to(output_dir)) for p in paths]
        table.add_row(suffix, str(len(paths)), escape(", ".join(rels)))
    print_table(table)


__all__ = [
    "banner",
    "info",
    "kv_table",
    "print_artefact_summary",
    "print_data_summary",
    "print_fit_config",
    "print_gain_importance",
    "print_kv",
    "print_metrics_table",
    "print_model_config",
    "print_optuna_summary",
    "print_params",
    "print_grouped_permutation_importance",
    "print_permutation_importance",
    "print_run_config",
    "print_run_header",
    "print_shap_importance",
    "print_split_summary",
    "section",
    "subsection",
    "success",
    "warning",
]
