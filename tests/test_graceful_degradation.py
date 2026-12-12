"""When no test suite can be validated, the run degrades to unverified code instead of ending empty.

When the Test Author gate rejected every suite, the run used to end before any code was written, so
the full system could fail tasks a single model call solved. A pipeline should never do worse than the fallback it could have used, and it
must say when it did not test: the result is `unverified`, never `shipped`.
"""
import json

import pytest

from ostracon.graph import build
from ostracon.guardrails.budget import Budget
from ostracon.llm import LLM, Completion
from ostracon.nodes import Context
from ostracon.routing import decide_after_developer, decide_after_testauthor
from ostracon.telemetry import Trace

PLAN = json.dumps({
    "spec": {"name": "t", "ambiguity": 0.1, "examples": [], "behaviours": []},
    "plan": {"files": {"tool/__main__.py": "entry"}, "notes": ""},
})
# a suite that passes on an empty tool: the gate rejects it every time
VACUOUS = "```python\ndef test_nothing():\n    assert True\n```"
TOOL = "<<<FILE tool/__main__.py>>>\nprint('hello')\n<<<END>>>"


class Scripted(LLM):
    name = "scripted"

    def __init__(self):
        self.calls = []

    def complete(self, system, user, **kw):
        role = kw.get("role")
        self.calls.append(role)
        text = {"planner": PLAN, "testauthor": VACUOUS, "developer": TOOL}.get(role, "{}")
        return Completion(text=text, tokens_in=1, tokens_out=1)


def run(rung, **budget):
    llm = Scripted()
    trace = Trace(task_id="t", rung=rung)
    ctx = Context(llm=llm, trace=trace, budget=Budget(**budget), mode="ollama", force_local_sandbox=True)
    final = build(rung, ctx).invoke({"request": "print hello", "nodes": 0})
    return final, llm, trace


# --- the routing rules ------------------------------------------------------------------------

def test_a_frozen_suite_goes_to_the_developer_as_before():
    to, rule, _, _ = decide_after_testauthor({"tests_frozen": True, "tests_hash": "abc"})
    assert (to, rule) == ("developer", "suite-frozen")


def test_no_suite_and_the_fallback_goes_to_the_developer_and_says_why():
    to, rule, why, _ = decide_after_testauthor({"tests_frozen": False, "unverified": True})
    assert (to, rule) == ("developer", "oracle-unavailable") and "unverified" in why


def test_no_suite_and_no_fallback_still_ends_the_run():
    assert decide_after_testauthor({"tests_frozen": False, "unverified": True}, fallback=False)[:2] == (
        "end", "suite-not-validated")
    assert decide_after_testauthor({"tests_frozen": False})[:2] == ("end", "suite-not-validated")


def test_after_the_developer_an_unverified_run_skips_the_executor():
    assert decide_after_developer({"unverified": True})[:2] == ("exit", "no-suite-to-run")
    assert decide_after_developer({"tests_frozen": True})[:2] == ("executor", "run-the-suite")
    assert decide_after_developer({})[0] == "executor"


def test_the_fallback_is_on_by_default_and_recorded_in_the_budget():
    assert Budget().unverified_fallback is True and Budget().as_dict()["unverified_fallback"] is True


# --- through the real graph -------------------------------------------------------------------

@pytest.mark.parametrize("rung", ["b2", "b3"])
def test_a_failed_gate_ends_in_unverified_code_with_no_executor_or_reviewer(rung):
    final, llm, trace = run(rung)
    assert final["verdict"] == "unverified" and final["unverified"] is True
    assert final["halt_reason"].startswith("unverified:")
    assert final["files"]["tool/__main__.py"].strip() == "print('hello')"
    assert llm.calls.count("testauthor") == 3 and llm.calls.count("developer") == 1
    assert not final.get("tests_frozen") and not final.get("tests")
    nodes = [row.node for row in trace.rows]
    assert "executor" not in nodes and "reviewer" not in nodes and nodes[-1] == "exit"
    assert [d.rule for d in trace.decisions] == ["spec-ready", "oracle-unavailable", "no-suite-to-run"]
    assert "UNVERIFIED" in trace.rows[-1].event


def test_with_the_fallback_off_the_run_ends_empty_exactly_as_before():
    final, llm, trace = run("b3", unverified_fallback=False)
    assert final["verdict"] == "rejected" and not final.get("unverified")
    assert final["halt_reason"] == "halted: test validation exhausted candidate budget"
    assert not final.get("files") and "developer" not in llm.calls
    assert [d.rule for d in trace.decisions] == ["spec-ready", "suite-not-validated"]


def test_a_valid_suite_is_untouched_by_all_this():
    """A suite that fails on an empty tool is frozen, the Developer's code is run against it, and the
    unverified path is never taken."""
    class WithGoodSuite(Scripted):
        def complete(self, system, user, **kw):
            if kw.get("role") == "testauthor":
                self.calls.append("testauthor")
                suite = ("import subprocess, sys\n\ndef test_prints_hello():\n"
                         "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
                         "    assert r.stdout.strip() == 'hello'\n\n"
                         "def test_exit_zero():\n"
                         "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
                         "    assert r.stdout and r.returncode == 0\n\n"
                         "def test_ends_with_newline():\n"
                         "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
                         "    assert r.stdout == 'hello' + chr(10)\n")
                return Completion(text="```python\n" + suite + "```", tokens_in=1, tokens_out=1)
            return super().complete(system, user, **kw)

    llm = WithGoodSuite()
    trace = Trace(task_id="t", rung="b3")
    ctx = Context(llm=llm, trace=trace, budget=Budget(), mode="ollama", force_local_sandbox=True)
    final = build("b3", ctx).invoke({"request": "print hello", "nodes": 0})
    assert final.get("tests_frozen") is True and not final.get("unverified")
    assert final["verdict"] != "unverified"
    assert "executor" in [row.node for row in trace.rows]
    assert "oracle-unavailable" not in [d.rule for d in trace.decisions]


def test_the_fallback_graph_driver_behaves_the_same_without_langgraph(monkeypatch):
    from ostracon import graph
    monkeypatch.setattr(graph, "HAVE_LANGGRAPH", False)
    final, llm, trace = run("b3")
    assert final["verdict"] == "unverified" and "executor" not in [row.node for row in trace.rows]
    assert [d.rule for d in trace.decisions] == ["spec-ready", "oracle-unavailable", "no-suite-to-run"]


def test_the_console_reports_an_unverified_run_as_unverified_not_failed_or_shipped(monkeypatch):
    from ui.systems import ostracon_system
    monkeypatch.setattr(ostracon_system, "OllamaLLM", lambda model="": Scripted())
    summary = ostracon_system.run_ostracon("print hello", rung="b3", mode="ollama", model="m",
                                           local_sandbox=True)
    assert summary.status == "unverified"
    assert "unverified" in summary.reason
    assert summary.files["tool/__main__.py"].strip() == "print('hello')"
