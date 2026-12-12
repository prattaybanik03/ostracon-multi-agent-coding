"""Regression tests: skipped and xfail suites are not green, saved runs do not collide, the export
keeps the entry shim, result rows keep routing decisions, and an exposed console refuses real runs.
"""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from eval.harness import run_one
from ostracon.artifacts import emit
from ostracon.executor.parser import parse
from ostracon.guardrails.budget import Budget
from ostracon.state import FailureReport
from ui.events import RunSummary, save_run


def test_a_suite_that_only_skips_is_not_green():
    report = parse("s                                                [100%]\n1 skipped in 0.06s\n",
                   exit_code=0)
    assert (report.passed, report.total) == (0, 1) and not report.green


def test_a_suite_with_one_skipped_test_among_passes_is_not_green():
    assert not parse(".s   [100%]\n1 passed, 1 skipped in 0.1s\n", exit_code=0).green
    assert parse("..   [100%]\n2 passed in 0.1s\n", exit_code=0).green
    assert not FailureReport(passed=0, failed=0, total=1).green


def test_xfail_and_xpass_are_not_passes_either():
    assert not parse(".x  [100%]\n1 passed, 1 xfailed in 0.1s\n", exit_code=0).green


def test_two_runs_saved_in_the_same_second_both_survive(tmp_path):
    a = save_run(RunSummary(system="ostracon", label="a", request="first", status="shipped", reason="r"), tmp_path)
    b = save_run(RunSummary(system="ostracon", label="b", request="second", status="shipped", reason="r"), tmp_path)
    assert a != b and len(list(tmp_path.glob("*.json"))) == 2
    assert json.loads(a.read_text(encoding="utf-8"))["request"] == "first"


def test_the_export_contains_the_entry_shim_the_sandbox_added(tmp_path):
    entry = "import sys\nif __name__ == '__main__':\n    print(sys.argv)\n"
    # The sandbox writes only files under tool/, so the shim it adds can point only there.
    # A file outside tool/ was never run, so it is not exported either.
    final = {"files": {"tool/cli.py": entry, "cli.py": entry}, "verdict": "shipped"}
    paths = emit(final, "ok", tmp_path / "out")
    names = {p.relative_to(tmp_path / "out").as_posix() for p in paths}
    assert "tool/__main__.py" in names                      # what the tests ran is what is exported
    assert "cli.py" not in names
    assert "tool/cli.py" in (tmp_path / "out" / "tool" / "__main__.py").read_text(encoding="utf-8")


def test_result_rows_keep_the_routing_decisions():
    task = {"id": "t", "tier": "simple", "prompt": "count words",
            "reference_tests": "def test_x():\n    assert True\n"}
    row = run_one(task, "b3", "mock", Budget(max_repair=1, max_replan=0), local_sandbox=True)
    assert row["decisions"] and {"src", "to", "rule", "why"} <= set(row["decisions"][0])


def test_a_console_published_without_a_password_refuses_real_runs(monkeypatch):
    monkeypatch.setenv("OSTRACON_BIND", "0.0.0.0")
    monkeypatch.delenv("OSTRACON_UI_PASSWORD", raising=False)
    monkeypatch.setattr("ui.capabilities.ollama_up", lambda *a, **k: True)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not at.toggle(key="ost_real").value
    assert at.toggle(key="ost_real").disabled
