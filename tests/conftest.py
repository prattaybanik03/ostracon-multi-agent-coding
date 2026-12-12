"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _ui_runs_in_a_temporary_folder(tmp_path, monkeypatch):
    """The console saves every run; tests must not write into the real results/ui_runs."""
    monkeypatch.setenv("OSTRACON_UI_RUNS", str(tmp_path / "ui_runs"))
