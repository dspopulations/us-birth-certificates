"""AI-assisted revision by Claude Code (Opus 5.6).
AI-assisted documentation revision by Codex (GPT-6).

Copy and render Quarto templates in run directories.

See ``docs/modelling-workflow.md`` for report inputs and rendering commands.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from dspopulations_us_birth_certificates import cli_output

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATE = Path("docs/models/usbc10/index.qmd")


def model_template(model_id: str) -> Path:
    """Template for a registered model, relative to the repository root."""
    return Path("docs/models") / model_id / "index.qmd"


def analysis_template(name: str) -> Path:
    """Template for a named analysis, relative to the repository root."""
    return Path("docs/analysis") / f"{name}.qmd"


def copy_template(template_path: Path, output_dir: Path) -> Path:
    """Copy a Quarto template to ``output_dir/index.qmd`` and return that path.

    The copy is verbatim. The document loads artefacts from the run directory
    when it is rendered.
    """
    src = Path(template_path)
    if not src.is_file():
        raise FileNotFoundError(f"Quarto template not found: {src}")
    dst = Path(output_dir) / "index.qmd"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def stage_template(template_path: Path, output_dir: Path) -> Path | None:
    """Copy a template and report the outcome, or warn and return ``None``.

    A missing template usually means that the command did not run from the
    repository root. The run's other artefacts are still valid.
    """
    try:
        qmd_path = copy_template(template_path, output_dir)
    except FileNotFoundError as exc:
        cli_output.warning(f"Skipping report: {exc}")
        logger.warning("Skipping report: %s", exc)
        return None
    cli_output.success(f"index.qmd -> {qmd_path}")
    return qmd_path


def render_quarto_report(qmd_path: Path, output_format: str = "html") -> Path | None:
    """Run ``quarto render`` on ``qmd_path``.

    Returns the rendered file's path on success. Returns ``None`` when the
    render finished but the expected output file could not be located, because
    some formats use a sibling directory or another suffix. Raises
    ``subprocess.CalledProcessError`` on a non-zero exit and
    ``FileNotFoundError`` if the ``quarto`` binary is not on PATH.
    """
    qmd_path = Path(qmd_path)
    if not qmd_path.is_file():
        raise FileNotFoundError(f"Quarto source not found: {qmd_path}")

    try:
        subprocess.run(
            ["quarto", "render", str(qmd_path), "--to", output_format],
            check=True,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "`quarto` binary not found on PATH. Install Quarto CLI or "
            "omit --render to skip the render step."
        ) from exc

    rendered = qmd_path.with_suffix(f".{output_format}")
    if rendered.is_file():
        return rendered
    logger.warning(
        "Could not locate rendered file for %s (format=%s); "
        "render completed but output path is unknown.",
        qmd_path,
        output_format,
    )
    return None


def render_report(qmd_path: Path | None, *, do_render: bool) -> bool:
    """Render a staged report when asked. Return ``False`` if that failed.

    A failed render keeps the run's artefacts, so this function warns and does
    not raise. Callers use the return value to set a non-zero exit status.
    """
    if not do_render:
        return True
    cli_output.section("Render")
    if qmd_path is None:
        cli_output.warning("Cannot render: no template was copied.")
        return False
    try:
        rendered = render_quarto_report(qmd_path)
    except (OSError, subprocess.CalledProcessError) as exc:
        cli_output.warning(
            f"Quarto render failed: {exc}. Render it by hand: quarto render {qmd_path}"
        )
        logger.warning("Quarto render failed: %s", exc)
        return False
    cli_output.success(f"Rendered {rendered or qmd_path}")
    return True
