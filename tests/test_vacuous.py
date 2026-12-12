"""Test-author validation, independent of a model and Docker."""
import json
from types import SimpleNamespace

import pytest

import ostracon.graph as graph
from ostracon.executor.parser import parse
from ostracon.guardrails import sandbox
from ostracon.guardrails.budget import Budget
from ostracon.llm import Completion
from ostracon.nodes import Context
from ostracon.nodes import testauthor as make_testauthor
from ostracon.state import suite_hash
from ostracon.telemetry import Trace

GOOD = "FAILED tests/test_acceptance.py::test_output - AssertionError: missing output\n1 failed in 0.01s"
BAD = "1 passed in 0.01s"


class Model:
    def __init__(self):
        self.prompts = []

    def complete(self, system, user, **kw):
        if kw["role"] == "planner":
            return Completion(json.dumps({"spec": {"ambiguity": 0}, "plan": {"files": {}}}))
        self.prompts.append(json.loads(user))
        return Completion(f"# candidate {len(self.prompts)}")


def setup_check(monkeypatch, reports):
    calls = []
    def run_tests(**kw):
        calls.append(kw)
        return SimpleNamespace(report=reports.pop(0), contained=True)
    monkeypatch.setattr(sandbox, "run_tests", run_tests)
    ctx = Context(llm=Model(), trace=Trace(), mode="ollama",
                  budget=Budget(max_test_candidates=2, test_timeout_s=7))
    return ctx, calls


def test_regenerates_before_freezing_without_implementation_feedback(monkeypatch):
    ctx, calls = setup_check(monkeypatch, [parse(BAD, 0), parse(GOOD)])
    final = make_testauthor(ctx)({"spec": {"summary": "print hello"},
                                 "files": {"secret": "implementation"}, "attempt": 2})
    assert len(calls) == 2
    assert calls[0]["files"] == {"tool/__init__.py": "", "tool/__main__.py": ""}
    assert calls[0]["timeout_s"] == 7
    assert final["tests_frozen"]
    assert final["tests_hash"] == suite_hash(final["tests"])
    assert final["tests"]["tests/test_acceptance.py"] == "# candidate 2"
    assert "validation_feedback" in ctx.llm.prompts[1]
    assert "secret" not in json.dumps(ctx.llm.prompts)
    assert "attempt" not in final and "fingerprints" not in final and "result" not in final


@pytest.mark.parametrize("raw,code", [
    (BAD, 0), (GOOD.replace("1 failed", "1 failed, 1 passed"), 1),
    ("1 skipped in 0.01s", 0),
    (GOOD.replace("1 failed", "1 failed, 1 xfailed"), 1),
    (GOOD.replace("1 failed", "1 failed, 1 xpassed"), 1),
    ("ERROR tests/test_acceptance.py::test_output - AssertionError: fixture failed\n1 error in 0.01s", 1),
    ("", 5), ("", 2),
    ("FAILED tests/test_acceptance.py::test_output - NameError: missing\n1 failed in 0.01s", 1),
])
def test_invalid_outcomes_exhaust_budget_without_freezing(monkeypatch, raw, code):
    ctx, calls = setup_check(monkeypatch, [parse(raw, code), parse(raw, code)])
    final = make_testauthor(ctx)({"spec": {}})
    assert len(calls) == 2
    assert not final["tests_frozen"]
    assert final["tests_hash"] == ""
    assert "test validation" in final["halt_reason"]


def test_timeout_does_not_qualify(monkeypatch):
    ctx, _ = setup_check(monkeypatch, [parse("", timed_out=True)] * 2)
    assert not make_testauthor(ctx)({"spec": {}})["tests_frozen"]


@pytest.mark.parametrize("rung", ["b2", "b3"])
@pytest.mark.parametrize("backend", ["fallback", "langgraph"])
def test_exhaustion_stops_graph(monkeypatch, rung, backend):
    if backend == "langgraph" and not graph.HAVE_LANGGRAPH:
        pytest.skip("LangGraph is not installed")
    if backend == "fallback":
        monkeypatch.setattr(graph, "HAVE_LANGGRAPH", False)
    ctx, calls = setup_check(monkeypatch, [parse(BAD, 0)] * 2)
    ctx.budget.unverified_fallback = False        # with the fallback on, see test_graceful_degradation.py
    final = graph.build(rung, ctx).invoke({"request": "print hello"})
    assert final["verdict"] == "rejected"
    assert "test validation" in final["halt_reason"]
    assert final["nodes"] == 2
    assert len(calls) == 2
    assert not final.get("files")


def test_frozen_and_mock_suites_do_not_run_sandbox(monkeypatch):
    ctx, calls = setup_check(monkeypatch, [])
    assert make_testauthor(ctx)({"tests_frozen": True}) == {"nodes": 1}
    ctx.mode = "mock"
    assert make_testauthor(ctx)({"spec": {}})["tests_frozen"]
    assert calls == []
