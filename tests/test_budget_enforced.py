"""The wall-clock and token budgets are enforced, not just declared."""


from ostracon.graph import build
from ostracon.guardrails.budget import Budget, budget_exhausted
from ostracon.llm import MockLLM
from ostracon.nodes import Context, FakeWorld
from ostracon.routing import after_execute, after_review, halt_reason
from ostracon.telemetry import Trace

FAILING = {"result": {"green": False}, "attempt": 0, "nodes": 4}


# --- routing ------------------------------------------------------------------

def test_nothing_is_exhausted_by_default():
    assert budget_exhausted({"elapsed_s": 5, "tokens_used": 100}, Budget()) == ""


def test_wall_clock_and_token_budgets_are_reported_by_name():
    b = Budget(wall_clock_s=100, max_tokens=1000)
    assert budget_exhausted({"elapsed_s": 100}, b) == "wall-clock"
    assert budget_exhausted({"tokens_used": 1000}, b) == "token"


def test_a_failing_run_with_repairs_left_goes_to_the_reviewer_once_the_budget_is_spent():
    b = Budget(wall_clock_s=100)
    assert after_execute({**FAILING, "elapsed_s": 10}, b) == "developer"
    assert after_execute({**FAILING, "elapsed_s": 100}, b) == "reviewer"


def test_a_spent_budget_ends_the_run_instead_of_replanning():
    b = Budget(wall_clock_s=100)
    rejected = {"verdict": "reject", "replans": 0}
    assert after_review({**rejected, "elapsed_s": 10}, b) == "planner"
    assert after_review({**rejected, "elapsed_s": 100}, b) == "end"


def test_halt_reason_names_the_budget_that_stopped_the_run():
    b = Budget(wall_clock_s=100, max_tokens=1000)
    assert halt_reason({"verdict": "reject", "elapsed_s": 100}, b) == \
        "halted: wall-clock budget exhausted"
    assert halt_reason({"verdict": "reject", "tokens_used": 1000}, b) == \
        "halted: token budget exhausted"


def test_a_budget_stop_is_reported_ahead_of_oscillation():
    state = {"verdict": "reject", "elapsed_s": 100, "fingerprints": ["a", "a"]}
    assert halt_reason(state, Budget(wall_clock_s=100)) == "halted: wall-clock budget exhausted"


def test_a_shipped_run_is_still_reported_as_shipped():
    assert halt_reason({"verdict": "accept", "elapsed_s": 999}, Budget(wall_clock_s=1)) == "shipped"


# --- through the real graph ---------------------------------------------------

def _run(rung, budget, monkeypatch=None, step_s=0, pre_tokens=0):
    """Run a rung on the mock world.

    step_s     every clock reading advances this many seconds, so elapsed time is
               deterministic and a non-zero budget can be exceeded
    pre_tokens tokens already on the trace before the run starts
    A budget of 0 would be "spent" even if nothing were ever recorded, so the
    graph-level tests below use non-zero budgets and these hooks.
    """
    from ostracon import graph as graph_mod
    if step_s:
        clock = iter(range(0, 10**6, step_s))
        monkeypatch.setattr(graph_mod.time, "monotonic", lambda: next(clock))
    trace = Trace(task_id="t", rung=rung)
    if pre_tokens:
        trace.add("setup", "pre-existing usage", tokens_in=pre_tokens)
    ctx = Context(llm=MockLLM(), trace=trace, budget=budget, mode="mock",
                  world=FakeWorld(bugs=3))
    app = build(rung, ctx)
    final = app.invoke({"request": "a tool", "rung": rung, "task_id": "t", "files": {},
                        "tests": {}, "fingerprints": [], "review_notes": [], "attempt": 0,
                        "replans": 0, "nodes": 0},
                       config={"recursion_limit": budget.max_nodes + 10})
    return final, trace, final.get("halt_reason") or halt_reason(final, budget)


def count(trace, node):
    return sum(1 for r in trace.rows if r.node == node)


def test_b3_stops_on_the_wall_clock_budget_without_repairing_or_replanning(monkeypatch):
    # A clock reading advances 100 s; the guard stops before the next generation node.
    final, trace, reason = _run("b3", Budget(wall_clock_s=150), monkeypatch, step_s=100)
    assert reason == "halted: wall-clock budget exhausted"
    assert final.get("verdict") != "accept"
    assert count(trace, "developer") == 0
    assert count(trace, "planner") == 1              # no replan


def test_b3_stops_on_the_token_budget_without_repairing_or_replanning():
    final, trace, reason = _run("b3", Budget(max_tokens=500), pre_tokens=1000)
    assert reason == "halted: token budget exhausted"
    assert count(trace, "developer") == 0
    assert count(trace, "planner") == 0


def test_the_same_runs_do_repair_when_the_budget_is_not_spent(monkeypatch):
    # control: identical setup with a generous budget repairs more than once
    _, trace, reason = _run("b3", Budget(wall_clock_s=10**6), monkeypatch, step_s=100)
    assert count(trace, "developer") > 1 and reason == "shipped"


def test_the_default_budget_does_not_change_a_normal_run():
    final, _, reason = _run("b3", Budget())
    assert reason == "shipped"
