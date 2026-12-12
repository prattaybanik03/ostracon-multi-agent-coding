import pytest

from eval.harness import run_one
from ostracon.graph import _metered
from ostracon.guardrails.budget import Budget, GenerationBudgetExhausted, generation_refused
from ostracon.nodes import Context
from ostracon.telemetry import Trace


def test_exhausted_budget_blocks_generation_but_allows_deterministic_nodes(monkeypatch):
    trace = Trace()
    ctx = Context(llm=None, trace=trace, budget=Budget(wall_clock_s=10, max_tokens=100))
    calls = []
    node = lambda state: calls.append("called") or {"nodes": 1}  # noqa: E731
    monkeypatch.setattr("ostracon.graph.time.monotonic", lambda: 11)
    with pytest.raises(GenerationBudgetExhausted, match="wall-clock"):
        _metered(node, ctx, 0, "developer")({})
    assert calls == []
    _metered(node, ctx, 0, "reviewer")({})
    assert calls == ["called"]


def test_token_budget_checks_actual_trace_before_starting_node(monkeypatch):
    trace = Trace()
    trace.add("planner", "completion", tokens_in=60, tokens_out=40)
    ctx = Context(llm=None, trace=trace, budget=Budget(wall_clock_s=10, max_tokens=100))
    monkeypatch.setattr("ostracon.graph.time.monotonic", lambda: 0)
    with pytest.raises(GenerationBudgetExhausted, match="token"):
        _metered(lambda state: pytest.fail("generation called"), ctx, 0, "testauthor")({})


def test_harness_records_budget_stop_as_normal_unsolved_run():
    task = {"id": "budget-test", "tier": "simple", "prompt": "build a tool",
            "reference_tests": "def test_one(): assert True"}
    row = run_one(task, "b3", "mock", Budget(max_tokens=0), local_sandbox=True)
    assert not row["solved"]
    assert row["error"] == ""
    assert row["halt_reason"] == "halted: token budget exhausted"


def test_generation_refused_names_the_spent_budget_and_checks_wall_clock_first():
    b = Budget(wall_clock_s=10, max_tokens=100)
    assert generation_refused(9.99, 99, b) == ""
    assert generation_refused(10, 0, b) == "halted: wall-clock budget exhausted"
    assert generation_refused(0, 100, b) == "halted: token budget exhausted"
    assert generation_refused(10, 100, b) == "halted: wall-clock budget exhausted"


def test_generation_budget_exhausted_is_one_class_shared_by_graph_run_and_harness():
    import eval.harness
    import ostracon.graph
    import ostracon.run
    assert ostracon.graph.GenerationBudgetExhausted is GenerationBudgetExhausted
    assert ostracon.run.GenerationBudgetExhausted is GenerationBudgetExhausted
    assert eval.harness.GenerationBudgetExhausted is GenerationBudgetExhausted
