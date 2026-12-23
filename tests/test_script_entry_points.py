"""Every script imports without side effects and describes its options."""

from __future__ import annotations

import inspect
import os

import matplotlib
import pytest

from .script_loading import SCRIPTS, load_script

NAMES = sorted(path.stem for path in SCRIPTS.glob("*.py"))


@pytest.fixture(autouse=True)
def _restore_process_state(monkeypatch):
    """Undo the environment and backend settings that some scripts make."""
    environment = dict(os.environ)
    backend = matplotlib.get_backend()
    yield
    for key in os.environ.keys() - environment.keys():
        monkeypatch.delenv(key)
    matplotlib.use(backend)


@pytest.mark.parametrize("name", NAMES)
def test_script_imports_quietly_and_prints_help(name, capsys, monkeypatch, tmp_path):
    # Work in an empty directory: importing must not read or write files there.
    monkeypatch.chdir(tmp_path)
    module = load_script(name)
    assert capsys.readouterr().out == ""
    assert callable(getattr(module, "main", None))
    assert list(tmp_path.iterdir()) == []

    if "argparse" not in inspect.getsource(module):
        return
    monkeypatch.setattr("sys.argv", [f"{name}.py", "--help"])
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 0
    assert "usage:" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
