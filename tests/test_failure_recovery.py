"""An interrupted graph retains completed artifacts and cannot retain success."""
import pytest

from eval.harness import run_one
from ostracon import graph
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.recovery import rejected_snapshot
from ostracon.llm import MockLLM
from ostracon.nodes import Context
from ostracon.run import main
from ostracon.telemetry import Trace
from ui.systems.ostracon_system import run_ostracon

SOURCE = "print(42)\n"


@pytest.fixture
def crashing_executor(monkeypatch):
    original = graph.build_nodes

    def nodes(ctx):
        result = original(ctx)

        def developer(state):
            return {"files": {"tool/__main__.py": SOURCE}, "attempt": 0,
                    "nodes": state.get("nodes", 0) + 1}

        def executor(state):
            # A failed node must not be able to corrupt the retained snapshot.
            state["files"]["tool/__main__.py"] = "partial, unusable edit"
            raise RuntimeError("executor unavailable")

        result.update(developer=developer, executor=executor)
        return result

    monkeypatch.setattr(graph, "build_nodes", nodes)


def test_cli_keeps_code_and_tests_but_returns_failure(crashing_executor, tmp_path):
    code = main(["print a number", "--quiet", "--emit", str(tmp_path)])
    assert code == 1
    assert (tmp_path / "tool/__main__.py").read_text() == SOURCE
    assert (tmp_path / "tests/test_acceptance.py").exists()
    note = (tmp_path / "OSTRACON_RESULT.md").read_text()
    assert "NOT SHIPPED" in note and "executor unavailable" in note


def test_ui_keeps_completed_work_and_shows_error(crashing_executor):
    result = run_ostracon("print a number", mode="mock")
    assert result.status == "error"
    assert result.files == {"tool/__main__.py": SOURCE}
    assert result.tests and "executor unavailable" in result.reason


def test_evaluator_scores_recovered_code_without_claiming_success(crashing_executor):
    task = {"id": "recovery", "tier": "simple", "prompt": "print 42",
            "reference_tests": """import subprocess, sys
def test_answer():
    r = subprocess.run([sys.executable, '-m', 'tool'], text=True, capture_output=True)
    assert r.returncode == 0 and r.stdout == '42\\n'
"""}
    row = run_one(task, "b3", "mock", Budget(), local_sandbox=True)
    assert row["solved"] is True
    assert row["error"] and row["self_reported_verdict"] == "rejected"
    assert row["generated_files"] == {"tool/__main__.py": SOURCE}
    assert row["frozen_suite"] and "executor unavailable" in row["halt_reason"]


def test_failure_after_acceptance_cannot_leave_a_shipped_verdict():
    snapshot = {"verdict": "shipped", "files": {"tool/__main__.py": SOURCE},
                "tests_hash": "frozen", "tests_frozen": True}
    recovered = rejected_snapshot(snapshot, {}, "packaging interrupted")
    assert recovered["verdict"] == "rejected" and recovered["status"] == "failed"
    assert recovered["tests_hash"] == "frozen"
    recovered["files"]["tool/__main__.py"] = "changed"
    assert snapshot["files"]["tool/__main__.py"] == SOURCE


def test_new_graph_cannot_recover_a_previous_runs_state():
    ctx = Context(llm=MockLLM(), trace=Trace())
    ctx.last_completed_state = {"files": {"tool/private.py": "previous run"}}
    graph.build("b3", ctx)
    assert ctx.last_completed_state is None
