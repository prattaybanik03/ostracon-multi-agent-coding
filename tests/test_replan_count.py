"""--max-replan N allows N replans: not N-1, which is what an off-by-one used to give."""
import pytest

from ostracon.graph import build
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, FakeWorld
from ostracon.routing import after_review, halt_reason
from ostracon.telemetry import Trace


def run_gaming_world(max_replan):
    """Every review rejects (the mock implementation tampers with the suite)."""
    budget = Budget(max_replan=max_replan)
    trace = Trace(task_id="t", rung="b3")
    ctx = Context(llm=MockLLM(), trace=trace, budget=budget, mode="mock",
                  world=FakeWorld(bugs=3, gaming=True))
    final = build("b3", ctx).invoke(
        {"request": "a tool", "rung": "b3", "task_id": "t", "files": {}, "tests": {},
         "fingerprints": [], "review_notes": [], "attempt": 0, "replans": 0, "nodes": 0},
        config={"recursion_limit": budget.max_nodes + 10})
    return final, trace, final.get("halt_reason") or halt_reason(final, budget)


def run_code_failure_world(max_replan):
    """Every plan has failing code and no inner repairs; outer budget remains testable."""
    class PersistentFailure(FakeWorld):
        def replan(self):
            pass  # A new design does not happen to fix this fixture's implementation.

    budget = Budget(max_repair=0, max_replan=max_replan)
    trace = Trace(task_id="t", rung="b3")
    ctx = Context(llm=MockLLM(), trace=trace, budget=budget, mode="mock",
                  world=PersistentFailure(bugs=3, fault=True))
    final = build("b3", ctx).invoke(
        {"request": "a tool", "rung": "b3", "task_id": "t", "files": {}, "tests": {},
         "fingerprints": [], "review_notes": [], "attempt": 0, "replans": 0, "nodes": 0},
        config={"recursion_limit": budget.max_nodes + 10})
    return final, trace, final.get("halt_reason") or halt_reason(final, budget)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_max_replan_n_gives_exactly_n_replans(n):
    final, trace, _ = run_code_failure_world(n)
    replans_run = sum(1 for r in trace.rows if r.node == "planner" and r.event == "replan")
    assert replans_run == n
    assert final["replans"] == n                 # the counter now means replans granted
    assert sum(1 for r in trace.rows if r.node == "reviewer") == n + 1   # one review per pass


def test_the_run_still_ends_with_a_reason_once_the_replans_are_used():
    _, trace, reason = run_code_failure_world(2)
    assert reason == "halted: repair budget exhausted"
    assert trace.decisions[-1].rule == "replans-used"


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_integrity_veto_does_not_consume_available_replan_budget(n):
    final, trace, reason = run_gaming_world(n)
    assert final["replans"] == 0
    assert not any(r.event == "replan" for r in trace.rows)
    assert reason.startswith("halted: integrity veto")
    assert trace.decisions[-1].rule == "integrity-failure"


def test_the_router_trusts_the_reviewers_grant_over_the_counter():
    b = Budget(max_replan=2)
    # counter already equals the limit, but the Reviewer granted this replan
    assert after_review({"verdict": "reject", "replans": 2, "replan_granted": True}, b) == "planner"
    # counter is below the limit, but the Reviewer refused
    assert after_review({"verdict": "reject", "replans": 1, "replan_granted": False}, b) == "end"


def test_states_that_never_met_the_reviewer_keep_the_counter_rule():
    b = Budget(max_replan=2)
    assert after_review({"verdict": "reject", "replans": 1}, b) == "planner"
    assert after_review({"verdict": "reject", "replans": 2}, b) == "end"
