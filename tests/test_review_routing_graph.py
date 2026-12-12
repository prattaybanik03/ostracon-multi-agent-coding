"""The real graph engines preserve review classifications and bounded routes."""
import pytest

from ostracon import graph
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context
from ostracon.state import suite_hash
from ostracon.telemetry import Trace


@pytest.mark.parametrize("engine", ["fallback", "langgraph"])
@pytest.mark.parametrize("rung,case,verdict,plans", [
    ("b3", "verification", "unverified", 1),
    ("b2", "verification", "unverified", 1),
    ("b3", "integrity", "reject", 1),
    ("b2", "integrity", "rejected", 1),
    ("b3", "implementation", "shipped", 2),
    ("b2", "implementation", "rejected", 1),
    ("b3", "infrastructure", "reject", 1),
    ("b2", "infrastructure", "rejected", 1),
])
def test_review_routes_preserve_frozen_suite_and_avoid_impossible_replans(
        monkeypatch, engine, rung, case, verdict, plans):
    if engine == "langgraph" and not graph.HAVE_LANGGRAPH:
        pytest.skip("LangGraph not installed")
    monkeypatch.setattr(graph, "HAVE_LANGGRAPH", engine == "langgraph")
    original = graph.build_nodes
    calls = {"planner": 0, "executor": 0, "testauthor_generated": 0}
    tests = {"tests/t.py": "def test_value():\n    assert run().stdout\n"}

    def scripted(ctx):
        nodes = original(ctx)

        def planner(state):
            calls["planner"] += 1
            request = "Print a value."
            if case == "verification":
                request += " Invalid input exits with status 2."
            return {"spec": {"request": request, "examples": []},
                    "plan": {"files": {"tool/__main__.py": "entry"}},
                    "attempt": 0, "nodes": state.get("nodes", 0) + 1}

        def testauthor(state):
            if not state.get("tests_frozen"):
                calls["testauthor_generated"] += 1
            return {"tests": tests, "tests_frozen": True,
                    "tests_hash": "mismatch" if case == "integrity" else suite_hash(tests),
                    "nodes": state.get("nodes", 0) + 1}

        def developer(state):
            return {"files": {"tool/__main__.py": "pass\n"}, "nodes": state.get("nodes", 0) + 1}

        def executor(state):
            calls["executor"] += 1
            green = case != "implementation" or calls["executor"] > 1
            return {"result": {"green": green, "passed": int(green), "failed": int(not green),
                               "total": 1, "contained": case != "infrastructure",
                               "local_execution_requested": False},
                    "nodes": state.get("nodes", 0) + 1}

        nodes.update(planner=planner, testauthor=testauthor, developer=developer, executor=executor)
        return nodes

    monkeypatch.setattr(graph, "build_nodes", scripted)
    ctx = Context(llm=MockLLM(), trace=Trace(rung=rung), mode="ollama",
                  budget=Budget(max_repair=0, max_replan=2))
    final = graph.build(rung, ctx).invoke({"request": "scripted graph regression", "nodes": 0,
                                         "replans": 0}, config={"recursion_limit": 50})
    assert final["verdict"] == verdict
    assert calls["planner"] == plans
    assert calls["testauthor_generated"] == 1
    assert final["replans"] == plans - 1
    assert final["tests"] == tests
    if case != "integrity":
        assert final["tests_hash"] == suite_hash(tests)
    if case in ("verification", "integrity", "infrastructure"):
        assert final["review_failure_kind"] == case
        assert not final["replan_granted"]
        assert case in final["halt_reason"] or (case == "verification" and "unverified" in final["halt_reason"])
