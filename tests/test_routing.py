"""The two cycles, tested as pure functions.

No LangGraph, no model, no Docker. These run in under a second and they are the
regression net for the only logic in the system that decides what happens next.
"""
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.oscillation import oscillating
from ostracon.routing import after_execute, after_planner, after_review, halt_reason

# max_stalls=1 is the original rule (give up when a failure repeats once). The longer-patience
# default is tested in test_repair_stall.py.
B = Budget(max_repair=4, max_replan=2, max_nodes=40, max_stalls=1)


def st(**kw):
    base = {"attempt": 0, "replans": 0, "nodes": 1, "fingerprints": [], "result": {}}
    base.update(kw)
    return base


# --- inner cycle -----------------------------------------------------------

def test_green_goes_to_review_not_straight_to_exit():
    # even a passing run is reviewed: green is necessary, not sufficient
    assert after_execute(st(result={"green": True}), B) == "reviewer"


def test_failing_run_with_budget_left_goes_back_to_developer():
    assert after_execute(st(result={"green": False}), B) == "developer"


def test_reviewer_is_a_gate_not_a_per_iteration_critic():
    # an ordinary failing iteration must NOT consult the reviewer; that is what
    # keeps the reviewer to 1-3 calls per run instead of one per repair
    for attempt in range(B.max_repair):
        s = st(result={"green": False}, attempt=attempt,
               fingerprints=[f"fp{attempt}", f"fp{attempt + 1}"])
        assert after_execute(s, B) == "developer"


def test_repair_budget_exhausted_routes_to_review_not_end():
    assert after_execute(st(result={"green": False}, attempt=4), B) == "reviewer"


def test_repair_budget_boundary_is_inclusive():
    assert after_execute(st(result={"green": False}, attempt=3), B) == "developer"
    assert after_execute(st(result={"green": False}, attempt=4), B) == "reviewer"


def test_node_ceiling_routes_to_review():
    assert after_execute(st(result={"green": False}, nodes=40), B) == "reviewer"


def test_oscillation_routes_to_review():
    s = st(result={"green": False}, fingerprints=["aaa", "aaa"])
    assert after_execute(s, B) == "reviewer"


def test_two_different_failures_are_not_oscillation():
    assert not oscillating(st(fingerprints=["aaa", "bbb"]))
    assert after_execute(st(result={"green": False},
                            fingerprints=["aaa", "bbb"]), B) == "developer"


def test_single_failure_is_not_oscillation():
    assert not oscillating(st(fingerprints=["aaa"]))


def test_oscillation_only_looks_at_the_last_two():
    # a repeat earlier in the run is not evidence of being stuck now
    assert not oscillating(st(fingerprints=["aaa", "aaa", "bbb"]))


# --- outer cycle -----------------------------------------------------------

def test_accept_exits():
    assert after_review(st(verdict="accept"), B) == "exit"


def test_reject_with_replan_budget_returns_to_planner():
    assert after_review(st(verdict="reject", replans=1), B) == "planner"


def test_reject_without_replan_budget_ends():
    assert after_review(st(verdict="reject", replans=2), B) == "end"


def test_replan_budget_zero_means_no_outer_cycle_at_all():
    b0 = Budget(max_replan=0)
    assert after_review(st(verdict="reject", replans=0), b0) == "end"


# --- halt reasons ----------------------------------------------------------

def test_every_terminal_state_has_a_stated_reason():
    for s in (st(verdict="accept"),
              st(replans=2),
              st(attempt=4),
              st(fingerprints=["a", "a"]),
              st(nodes=40),
              st(verdict="reject")):
        assert halt_reason(s, B), "a terminated run must always leave a reason"


def test_oscillation_reason_is_reported_ahead_of_repair_budget():
    # both conditions can be true at once; the oscillation is the useful fact
    s = st(fingerprints=["a", "a"], attempt=4)
    assert "oscillation" in halt_reason(s, B)


def test_zero_replan_budget_does_not_mask_the_real_cause():
    # regression: `replans >= max_replan` is true from node 1 when max_replan
    # is 0, which used to report every halt as a replan-budget exhaustion and
    # would have corrupted the results' failure taxonomy
    b = Budget(max_repair=2, max_replan=0)
    s = st(attempt=2, replans=0)
    assert halt_reason(s, b) == "halted: repair budget exhausted"


def test_replan_exhaustion_is_still_reported_when_it_is_real():
    b = Budget(max_repair=4, max_replan=2)
    s = st(attempt=1, replans=2, fingerprints=["a"])
    assert halt_reason(s, b) == "halted: replan budget exhausted"

#--------------------------------Clarification Tests--------------------------------------------
def test_high_ambiguity_ends_for_clarification():
    assert after_planner({"clarification_needed": True}) == "end"

def test_low_ambiguity_goes_to_testauthor():
    assert after_planner({"clarification_needed": False}) == "testauthor"