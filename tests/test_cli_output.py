"""Console messages keep their text and their intended styles."""

from __future__ import annotations

import io
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from dse_research_utils.console.console import get_console, set_console
from rich.console import Console
from rich.text import Text

from dspopulations_us_birth_certificates import cli_output


@pytest.fixture
def screen() -> Iterator[io.StringIO]:
    """A wide terminal that keeps colour codes."""
    previous = get_console()
    output = io.StringIO()
    set_console(
        Console(file=output, width=300, color_system="standard", highlight=False)
    )
    try:
        yield output
    finally:
        set_console(previous)


def _plain(screen: io.StringIO) -> str:
    return Text.from_ansi(screen.getvalue()).plain


@pytest.mark.parametrize("show", ["info", "success", "warning"])
@pytest.mark.parametrize(
    "text", ["[variant A] done", "runs/[a]/x [/tmp]", "[red]7[/red]", "a\\[b]"]
)
def test_messages_show_square_brackets(
    screen: io.StringIO, show: str, text: str
) -> None:
    getattr(cli_output, show)(text)

    assert text in _plain(screen)


def test_messages_keep_their_own_styles(screen: io.StringIO) -> None:
    cli_output.info("rows=[bold]5[/bold] in [blue]runs/[a][/blue]")

    assert "rows=5 in runs/[a]" in _plain(screen)
    assert "\x1b[1m5" in screen.getvalue()
    assert "\x1b[34mruns/" in screen.getvalue()


def test_tables_show_square_brackets(screen: io.StringIO) -> None:
    cli_output.print_kv("Fits [94% ETI]", [("[a]", "0.5  [0.1, 0.9]"), ("b", "[/x]")])
    cli_output.print_params("Best [b]", {"metric": ["auc"]})
    cli_output.print_params("None [c]", {})

    text = _plain(screen)
    for expected in ("Fits [94% ETI]", "[a]", "[0.1, 0.9]", "[/x]", "Best [b]", "[c]"):
        assert expected in text


def test_split_summary_counts_positives(screen: io.StringIO) -> None:
    X = pd.DataFrame({"x": np.zeros(400)})
    y = pd.Series([1] * 10 + [0] * 390, dtype="int32")

    cli_output.print_split_summary(X, X[:0], y, y[:0])

    text = " ".join(_plain(screen).split())
    assert "400" in text and "10" in text and "2.500%" in text and "0.000%" in text
