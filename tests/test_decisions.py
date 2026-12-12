"""Decision records: every routing choice says which rule fired and why, and the
Reviewer's checks say what each one looked at."""
import json

import pytest

from ostracon.graph import build
from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import MODEL_OUTPUT_CHARS, Context, FakeWorld, developer, planner, reviewer
from ostracon.routing import (
    after_execute,
    after_planner,
    after_review,
    after_testauthor,
    decide_after_execute,
    decide_after_planner,
    decide_after_review,
    decide_after_testauthor,
)
from ostracon.state import suite_hash
from ostracon.telemetry import Trace

B = Budget(max_repair=4, max_replan=2, max_nodes=40, wall_clock_s=100, max_tokens=1000,
           max_stalls=1)


def st(**kw):
    base = {"attempt": 0, "replans": 0, "nodes": 4, "fingerprints": [],
            "result": {"green": False, "passed": 6, "failed": 3, "total": 9}}
    base.update(kw)
    return base


def rule(route):
    return route[0], route[1]


# --- the rules ----------------------------------------------------------------

def test_execute_decisions_name_the_rule_and_the_evidence():
    assert rule(decide_after_execute(st(), B)) == ("developer", "repair")
    green = st(result={"green": True, "passed": 9, "failed": 0, "total": 9})
    to, r, why, ev = decide_after_execute(green, B)
    assert (to, r) == ("reviewer", "green") and "9/9" in why and ev["passed"] == 9
    assert rule(decide_after_execute(st(nodes=40), B)) == ("reviewer", "node-ceiling")
    assert rule(decide_after_execute(st(elapsed_s=100), B)) == ("reviewer", "budget-exhausted")
    assert rule(decide_after_execute(st(attempt=4), B)) == ("reviewer", "repair-budget")
    osc = decide_after_execute(st(fingerprints=["abc", "abc"]), B)
    assert rule(osc) == ("reviewer", "oscillation")
    assert "abc" in osc[2] and osc[3]["fingerprint"] == "abc"


def test_review_decisions_name_the_rule_and_quote_the_rejection():
    assert rule(decide_after_review({"verdict": "accept"}, B)) == ("exit", "accepted")
    replan = decide_after_review({"verdict": "reject", "replans": 1, "replan_granted": True,
                                  "review_notes": ["suite green"]}, B)
    assert rule(replan) == ("planner", "replan")
    assert "suite green" in replan[2] and "replan 1 of 2" in replan[2]
    used = decide_after_review({"verdict": "reject", "replans": 2, "replan_granted": False,
                                "review_notes": ["x"]}, B)
    assert rule(used) == ("end", "replans-used")
    off = decide_after_review({"verdict": "reject", "replans": 0, "replan_granted": False},
                              Budget(max_replan=0))
    assert rule(off) == ("end", "replanning-off")
    spent = decide_after_review({"verdict": "reject", "replan_granted": True, "elapsed_s": 100}, B)
    assert rule(spent) == ("end", "budget-exhausted")
    assert rule(decide_after_review({"verdict": ""}, B)) == ("end", "no-verdict")


def test_planner_and_testauthor_decisions():
    assert rule(decide_after_planner({"clarification_needed": True,
                                      "clarification_questions": ["q"]})) == ("end", "clarification-needed")
    assert rule(decide_after_planner({"spec": {"ambiguity": 0.2}})) == ("testauthor", "spec-ready")
    frozen = {"tests_frozen": True, "tests_hash": "abc123"}
    assert rule(decide_after_testauthor(frozen)) == ("developer", "suite-frozen")
    assert rule(decide_after_testauthor({})) == ("end", "suite-not-validated")


@pytest.mark.parametrize("state", [
    st(), st(nodes=40), st(attempt=4), st(elapsed_s=100), st(fingerprints=["a", "a"]),
    st(result={"green": True, "passed": 9, "failed": 0, "total": 9}), {},
])
def test_the_after_wrappers_always_agree_with_the_decisions(state):
    assert after_execute(state, B) == decide_after_execute(state, B)[0]
    assert after_review(state, B) == decide_after_review(state, B)[0]
    assert after_planner(state) == decide_after_planner(state)[0]
    assert after_testauthor(state) == decide_after_testauthor(state)[0]


# --- through the real graph -----------------------------------------------------

def run(rung, budget=None, world_factory=FakeWorld, **world):
    trace = Trace(task_id="t", rung=rung)
    ctx = Context(llm=MockLLM(), trace=trace, budget=budget or Budget(), mode="mock",
                  world=world_factory(**world))
    build(rung, ctx).invoke(
        {"request": "a tool", "rung": rung, "task_id": "t", "files": {}, "tests": {},
         "fingerprints": [], "review_notes": [], "attempt": 0, "replans": 0, "nodes": 0},
        config={"recursion_limit": 60})
    return trace


def path(trace):
    return [(d.src, d.to, d.rule) for d in trace.decisions]


def test_a_clean_run_records_every_routing_choice_in_order():
    trace = run("b3", bugs=2)
    assert path(trace) == [
        ("planner", "testauthor", "spec-ready"),
        ("testauthor", "developer", "suite-frozen"),
        ("executor", "developer", "repair"),
        ("executor", "developer", "repair"),
        ("executor", "reviewer", "green"),
        ("reviewer", "exit", "accepted"),
    ]
    assert len(trace.rows) == 10            # decisions never inflate the node count


def test_a_wrong_plan_shows_oscillation_then_a_replan_then_acceptance():
    rules = [r for _, _, r in path(run("b3", bugs=3, fault=True))]
    assert "oscillation" in rules and "replan" in rules
    assert rules[-2:] == ["green", "accepted"]


def test_a_run_that_runs_out_of_replans_ends_with_the_reason():
    class PersistentFailure(FakeWorld):
        def replan(self):
            pass

    last = path(run("b3", budget=Budget(max_repair=0, max_replan=2),
                    world_factory=PersistentFailure, bugs=3, fault=True))[-1]
    assert last == ("reviewer", "end", "replans-used")


def test_each_decision_points_at_the_step_it_followed():
    trace = run("b3", bugs=3, fault=True)
    for d in trace.decisions:
        assert trace.rows[d.after - 1].node in (d.src, "router")


# --- the trace itself --------------------------------------------------------------

def test_decisions_are_saved_and_rendered_only_on_request(tmp_path):
    trace = run("b3", bugs=2)
    saved = json.loads(trace.save(tmp_path / "t.json").read_text())
    assert len(saved["decisions"]) == 6 and saved["decisions"][0]["rule"] == "spec-ready"
    assert "=>" not in trace.render()
    explained = trace.render(explain=True)
    assert "[green]" in explained and "executor -> reviewer" in explained


def test_a_broken_display_callback_cannot_stop_a_run():
    trace = Trace(on_decision=lambda d: 1 / 0)
    trace.decide("a", "b", "r", "why")
    assert len(trace.decisions) == 1


# --- the Reviewer's checks ------------------------------------------------------------

TESTS = {"tests/test_acceptance.py": "def test_a():\n    assert True\n"}


def review(**overrides):
    trace = Trace()
    ctx = Context(llm=MockLLM(), trace=trace, budget=Budget(), mode="ollama")
    state = {"spec": {"examples": [{"exit_code": 0}]}, "tests": TESTS,
             "tests_hash": suite_hash(TESTS), "files": {"tool/__main__.py": "print(1)\n"},
             "result": {"green": True, "passed": 1, "total": 1}, "review_notes": [],
             "attempt": 1, "replans": 0, "nodes": 6}
    state.update(overrides)
    reviewer(ctx)(state)
    return trace.rows[-1]


def test_an_accept_records_what_every_check_looked_at():
    row = review()
    checks = {c["name"]: c for c in row.extra["checks"]}
    assert list(checks) == ["suite green", "frozen suite untouched", "no restricted writes",
                            "stated error-path assertion", "no hardcoded fixtures"]
    assert all(c["passed"] for c in checks.values())
    assert checks["suite green"]["evidence"] == "1/1 tests passed"
    assert suite_hash(TESTS) in checks["frozen suite untouched"]["evidence"]


def test_a_rejection_records_which_check_failed_and_why():
    row = review(result={"green": False, "passed": 0, "total": 3})
    failed = [c for c in row.extra["checks"] if not c["passed"]]
    assert [c["name"] for c in failed] == ["suite green"]
    assert failed[0]["evidence"] == "0/3 tests passed"


def test_a_veto_for_tampering_records_both_hashes():
    row = review(tests_hash="deadbeef0000")
    assert row.event == "VETO"
    failed = next(c for c in row.extra["checks"] if c["name"] == "frozen suite untouched")
    assert not failed["passed"] and "deadbeef0000" in failed["evidence"]


# --- the model's own words -----------------------------------------------------------------

def test_the_planner_row_keeps_what_the_model_said():
    reply = json.dumps({"spec": {"ambiguity": 0.1}, "plan": {"files": {"tool/__main__.py": "x"}}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"planner": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    planner(ctx)({"request": "a tool", "nodes": 0})
    assert trace.rows[-1].extra["model_output"] == reply


def test_the_developer_row_keeps_what_the_model_said_and_cuts_long_replies():
    reply = json.dumps({"files": {"tool/__main__.py": "x" * (MODEL_OUTPUT_CHARS + 500)}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "x"}}, "files": {},
                    "result": {}, "nodes": 0})
    kept = trace.rows[-1].extra["model_output"]
    assert kept == reply[:MODEL_OUTPUT_CHARS] and len(kept) == MODEL_OUTPUT_CHARS
