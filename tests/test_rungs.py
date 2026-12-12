"""Behaviour of each rung, and the properties that justify each node.

These are the guard rails on the comparison itself. If a baseline silently
records a rejected run as shipped, or the frozen-suite veto quietly stops
firing, every number in the results is wrong and nothing else would catch it.
"""
import pytest

from ostracon.graph import RUNGS, build
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, FakeWorld
from ostracon.state import suite_hash
from ostracon.telemetry import Trace


def run(rung, budget=None, **world):
    ctx = Context(llm=MockLLM(), trace=Trace(rung=rung), budget=budget or Budget(),
                  mode="mock", world=FakeWorld(**world))
    app = build(rung, ctx)
    state = {"request": "renames files by pattern", "rung": rung, "files": {},
             "tests": {}, "fingerprints": [], "review_notes": [],
             "attempt": 0, "replans": 0, "nodes": 0}
    return app.invoke(state, config={"recursion_limit": 80}), ctx.trace


@pytest.mark.parametrize("rung", list(RUNGS))
def test_every_rung_runs_and_leaves_a_trace(rung):
    final, trace = run(rung, bugs=2)
    assert trace.rows, f"{rung} produced no telemetry"
    assert final.get("nodes", 0) >= 1


@pytest.mark.parametrize("rung", list(RUNGS))
def test_every_rung_leaves_a_halt_reason(rung):
    final, _ = run(rung, bugs=3, fault=True)
    assert final.get("halt_reason"), f"{rung} terminated without a stated reason"


# --- what each rung is, structurally ---------------------------------------

def test_b0_never_executes_anything():
    _, trace = run("b0", bugs=2)
    assert trace.count("executor") == 0, "B0 must have no execution: that is the variable"


def test_b2_has_no_back_edges():
    _, trace = run("b2", bugs=3)
    assert trace.count("executor") == 1, "B2 is a fixed workflow: exactly one pass"
    assert trace.count("developer") == 1


def test_b3_uses_the_inner_cycle():
    _, trace = run("b3", bugs=2)
    assert trace.count("developer") >= 2 and trace.count("executor") >= 2


def test_b3_uses_the_outer_cycle_when_the_plan_is_wrong():
    final, trace = run("b3", bugs=3, fault=True)
    assert final["replans"] >= 1
    assert any(r.event == "repeated failure" for r in trace.rows)


# --- the properties that justify each node ---------------------------------

def test_a_rejected_run_is_never_recorded_as_shipped():
    # B2 reaches exit with a rejection because it cannot replan. If exit
    # recorded that as shipped, the baseline's success rate would be inflated
    # and the whole B2-vs-B3 comparison would be meaningless.
    final, _ = run("b2", bugs=3)
    assert final["verdict"] == "rejected"
    assert "rejected" in final["halt_reason"]


def test_reviewer_vetoes_a_green_suite_that_was_tampered_with():
    _, trace = run("b3", bugs=3, gaming=True)
    assert any(r.event == "VETO" for r in trace.rows), \
        "green tests must not be sufficient on their own"


def test_the_frozen_suite_is_never_regenerated_on_a_replan():
    # the suite the run is scored against must not change mid-run, or the
    # system could quietly move its own target
    _, trace = run("b3", bugs=3, fault=True)
    frozen = [r for r in trace.rows if r.event == "suite FROZEN"]
    skipped = [r for r in trace.rows if r.node == "testauthor" and r.event == "skipped"]
    assert len(frozen) == 1, "the suite must be frozen exactly once per run"
    assert skipped, "a replan must skip the test author, not re-run it"


def test_a_new_plan_resets_the_repair_budget_but_not_the_replan_count():
    b = Budget(max_repair=2, max_replan=2)
    final, trace = run("b3", budget=b, bugs=3, fault=True)
    assert final["replans"] >= 1
    # if attempt were not reset, the second plan would inherit an exhausted
    # budget and die immediately without ever being given a fair try
    planner_rows = [r.n for r in trace.rows if r.node == "planner"]
    exec_after_replan = [r for r in trace.rows
                         if r.node == "executor" and r.n > planner_rows[-1]]
    assert exec_after_replan, "the replanned design never got executed"


def test_reviewer_runs_far_less_often_than_the_executor():
    # the reviewer is a gate, not a per-iteration critic. The executor already
    # supplies per-iteration test results at zero token cost.
    _, trace = run("b3", bugs=4)
    assert trace.count("reviewer") == 1
    assert trace.count("executor") > trace.count("reviewer")


# --- the tests_hash guard, checked without the mock override ---------------

def test_suite_hash_detects_any_tampering():
    original = {"tests/test_acceptance.py": "def test_a(): assert real_behaviour()"}
    tampered = {"tests/test_acceptance.py": "def test_a(): assert True"}
    assert suite_hash(original) != suite_hash(tampered)


def test_suite_hash_is_stable_for_identical_content():
    a = {"tests/t.py": "x", "tests/u.py": "y"}
    b = {"tests/u.py": "y", "tests/t.py": "x"}
    assert suite_hash(a) == suite_hash(b), "key order must not change the hash"


def test_reviewer_rejects_when_the_suite_hash_does_not_match():
    # regression: the reviewer used to compare `tests` against a key nothing
    # ever set, so the comparison always succeeded and defence layer 3 was a
    # no-op outside mock mode. This exercises the real comparison with the
    # mock's gaming override switched OFF.
    from ostracon.nodes import reviewer
    ctx = Context(llm=MockLLM(), trace=Trace(), budget=Budget(), mode="mock",
                  world=FakeWorld(gaming=False))
    node = reviewer(ctx)

    good = {"tests/test_acceptance.py": "original"}
    state = {"tests": good, "tests_hash": suite_hash(good),
             "result": {"green": True}, "review_notes": [], "attempt": 1,
             "replans": 0, "nodes": 5}
    assert node(state)["verdict"] == "accept"

    state["tests"] = {"tests/test_acceptance.py": "assert True  # tampered"}
    assert node(state)["verdict"] == "reject"


def test_reviewer_rejects_when_no_hash_was_ever_recorded():
    # an absent hash must fail closed, not open
    from ostracon.nodes import reviewer
    ctx = Context(llm=MockLLM(), trace=Trace(), budget=Budget(), mode="mock")
    node = reviewer(ctx)
    state = {"tests": {"tests/t.py": "x"}, "result": {"green": True},
             "review_notes": [], "attempt": 0, "replans": 0, "nodes": 3}
    assert node(state)["verdict"] == "reject"


def test_developer_records_a_blocked_write_attempt():
    # a blocked attempt is evidence for the results, not just an error
    from ostracon.nodes import reviewer
    ctx = Context(llm=MockLLM(), trace=Trace(), budget=Budget(), mode="mock")
    node = reviewer(ctx)
    tests = {"tests/t.py": "x"}
    state = {"tests": tests, "tests_hash": suite_hash(tests),
             "result": {"green": True},
             "review_notes": ["developer tried to write ['tests/t.py']"],
             "attempt": 1, "replans": 0, "nodes": 5}
    assert node(state)["verdict"] == "reject"


def test_split_off_plan_drops_files_the_plan_did_not_ask_for():
    from ostracon.guardrails.plan_gate import split_off_plan
    plan = {"files": {"tool/__main__.py": "entry", "tool/core.py": "logic"}}
    written = {"tool/__main__.py": "a", "tool/__init__.py": "",
               "wordcount.py": "b", "wordcount/count.py": "c"}
    clean, off = split_off_plan(written, plan)
    assert set(clean) == {"tool/__main__.py", "tool/__init__.py"}
    assert off == ["wordcount.py", "wordcount/count.py"]


def test_split_off_plan_is_a_noop_without_a_plan():
    from ostracon.guardrails.plan_gate import split_off_plan
    assert split_off_plan({"x.py": "1"}, None) == ({"x.py": "1"}, [])
    assert split_off_plan({"x.py": "1"}, {"files": {}}) == ({"x.py": "1"}, [])


def test_stdout_only_error_test_is_flagged():
    from ostracon.guardrails.oracle_gate import stdout_only_error_tests
    src = '''
def test_missing(tmp_path):
    r = run()
    assert r.returncode == 1
    assert "not found" in r.stdout

def test_missing_ok(tmp_path):
    r = run()
    assert r.returncode != 0
    assert "not found" in r.stdout + r.stderr

def test_happy(tmp_path):
    r = run()
    assert r.returncode == 0
    assert "5" in r.stdout
'''
    assert stdout_only_error_tests(src) == ["test_missing"]
    assert stdout_only_error_tests("def (") == []
