"""Pure routing functions: the two cycles, with no framework and no I/O.

Dependency-free on purpose, so they can be unit-tested without LangGraph,
without a model and without Docker. graph.py is only an adapter that wires
these into a StateGraph, and the fallback driver calls the same functions, so
there is one source of truth for the cycles.

Every route is decided by a ``decide_*`` function that returns not just the next
node but the rule that fired, a human-readable reason and the evidence behind
it. graph.py logs that as a decision record, so a run can explain how each
routing choice was reached. The ``after_*`` functions are thin wrappers that
return only the next node.
"""
from __future__ import annotations

from .budget import Budget
from .state import OstraconState, repeat_count

# (next node, rule name, human-readable reason, evidence)
Route = tuple[str, str, str, dict]


def oscillating(state: OstraconState, max_stalls: int = 1) -> bool:
    """True when the same failure has come back `max_stalls` times running.

    A failure that keeps coming back means the Developer is not making progress on this
    plan. The inner loop can only ever change code, so the correct response is to escalate
    to the Reviewer rather than spend the rest of the repair budget patching symptoms.

    One repeat is not yet proof: at temperature 0 an unchanged prompt can give an unchanged
    reply, so the Developer is re-prompted differently after a repeat (see nodes.developer)
    and given `max_stalls` chances to change its approach. An earlier version gave up when a
    failure repeated once, which left most of the repair budget unused: in that development
    run B3 averaged 0.48 completed repairs of 4.
    """
    return repeat_count(state.get("fingerprints") or []) >= max_stalls


def budget_exhausted(state: OstraconState, budget: Budget) -> str:
    """Which run-level budget is spent: "wall-clock", "token", or "" if neither.

    Both are checked between graph steps, so a single model call is never cut
    short (that is what the per-call timeout is for). ``elapsed_s`` and
    ``tokens_used`` are written to the state after every node by graph.build.
    """
    if state.get("elapsed_s", 0) >= budget.wall_clock_s:
        return "wall-clock"
    if state.get("tokens_used", 0) >= budget.max_tokens:
        return "token"
    return ""


def decide_after_execute(state: OstraconState, budget: Budget) -> Route:
    """executor -> developer | reviewer

    This is what makes the Reviewer a GATE rather than a per-iteration critic.
    An ordinary failing iteration goes straight back to the Developer without a
    model call; the Reviewer is consulted only at a decision point.

        result             next
        -----------------  -----------------------------------------
        green              reviewer  (green is necessary, not sufficient)
        node ceiling       reviewer
        budget spent       reviewer
        oscillating        reviewer  (stuck: the inner loop cannot fix it)
        repair budget out  reviewer
        otherwise          developer

    Note what is absent: a route to END. A run that dies silently produces no
    data about why it failed, and failure analysis needs that data. Every
    terminated run passes through the Reviewer so it leaves a stated reason
    behind.
    """
    result = state.get("result") or {}
    passed, failed, total = result.get("passed", 0), result.get("failed", 0), result.get("total", 0)
    attempt, nodes = state.get("attempt", 0), state.get("nodes", 0)
    ev = {"passed": passed, "failed": failed, "total": total, "attempt": attempt,
          "max_repair": budget.max_repair}
    if result.get("contained") is False and not result.get("local_execution_requested", False):
        return ("reviewer", "unexpected-uncontained-execution",
                "execution unexpectedly ran outside Docker; do not spend code-repair calls", ev)
    if result.get("green"):
        return ("reviewer", "green",
                f"suite green ({passed}/{total} passed); green is necessary but not sufficient, "
                "so the Reviewer checks it", ev)
    if nodes >= budget.max_nodes:
        return ("reviewer", "node-ceiling",
                f"node ceiling reached ({nodes} of {budget.max_nodes} steps)", ev)
    spent = budget_exhausted(state, budget)
    if spent:
        return ("reviewer", "budget-exhausted", f"the {spent} budget is spent", ev)
    if oscillating(state, budget.max_stalls):
        fp = (state.get("fingerprints") or [""])[-1]
        times = repeat_count(state.get("fingerprints") or []) + 1
        return ("reviewer", "oscillation",
                f"the same failure (fingerprint {fp}) appeared {times} times running, so "
                "patching is not making progress on this plan", {**ev, "fingerprint": fp})
    if attempt >= budget.max_repair:
        return ("reviewer", "repair-budget",
                f"repair budget used ({attempt} of {budget.max_repair}) with {failed} test(s) "
                "still failing", ev)
    stalls = repeat_count(state.get("fingerprints") or [])
    note = (f"; the same failure came back {stalls + 1} times running, so this patch is "
            "re-prompted with that fact and sampled at a different temperature") if stalls else ""
    return ("developer", "repair",
            f"{failed} of {total} tests failing; patch {attempt + 1} of {budget.max_repair}" + note,
            {**ev, "stalls": stalls})


def decide_after_review(state: OstraconState, budget: Budget) -> Route:
    """reviewer -> exit | planner | end"""
    verdict = state.get("verdict", "")
    replans = state.get("replans", 0)
    ev = {"verdict": verdict, "replans": replans, "max_replan": budget.max_replan}
    kind = state.get("review_failure_kind", "none")
    ev["review_failure_kind"] = kind
    reason = state.get("review_failure_reason", "")
    if kind in ("integrity", "infrastructure"):
        return ("end", f"{kind}-failure", f"terminal {kind} failure ({reason}); no replan", ev)
    if kind == "verification":
        return ("exit", "verification-incomplete",
                f"the frozen suite cannot be repaired by rewriting code ({reason}); package as unverified", ev)
    if verdict == "accept":
        return "exit", "accepted", "every review check passed", ev
    granted = state.get("replan_granted")
    if granted is None:          # a state that never went through the Reviewer
        granted = replans < budget.max_replan
    spent = budget_exhausted(state, budget)
    notes = state.get("review_notes") or []
    why_rejected = notes[-1] if notes else "no reason recorded"
    if verdict == "reject" and granted and not spent:
        return ("planner", "replan",
                f"review rejected ({why_rejected}); discarding the design and replanning "
                f"(replan {replans} of {budget.max_replan})", ev)
    if verdict == "reject" and spent:
        return "end", "budget-exhausted", f"review rejected ({why_rejected}) and the {spent} budget is spent", ev
    if verdict == "reject" and state.get("nodes", 0) >= budget.max_nodes:
        return "end", "node-ceiling", "the node ceiling prevents another plan", ev
    if verdict == "reject" and budget.max_replan == 0:
        return "end", "replanning-off", f"review rejected ({why_rejected}) and replanning is turned off", ev
    if verdict == "reject":
        return ("end", "replans-used",
                f"review rejected ({why_rejected}) and all {budget.max_replan} replan(s) are used", ev)
    return "end", "no-verdict", f"the Reviewer gave no accept or reject verdict (got {verdict!r})", ev


def decide_after_planner(state: OstraconState) -> Route:
    """planner -> testauthor | end"""
    spec = state.get("spec") or {}
    ev = {"ambiguity": spec.get("ambiguity")}
    if state.get("clarification_needed"):
        n = len(state.get("clarification_questions") or [])
        return ("end", "clarification-needed",
                f"the request is too ambiguous to build from ({n} question(s) for the user)", ev)
    return "testauthor", "spec-ready", "a spec and a plan exist and the request is clear enough to build", ev


def decide_after_testauthor(state: OstraconState, next_node: str = "developer",
                            fallback: bool = True) -> Route:
    """A validated, frozen suite reaches implementation. With no such suite the run does not end
    with nothing: it implements without one and says so (`unverified`), unless that fallback is off."""
    if state.get("tests_frozen"):
        h = state.get("tests_hash", "")
        return (next_node, "suite-frozen",
                f"the acceptance suite failed an empty tool as it must and is now frozen ({h})",
                {"tests_hash": h})
    if fallback and state.get("unverified"):
        return (next_node, "oracle-unavailable",
                "no candidate suite survived validation, so the code is written without one and "
                "will be packaged as unverified", {})
    return ("end", "suite-not-validated",
            "no candidate suite survived validation against an empty tool, so nothing may be "
            "implemented", {})


def decide_after_developer(state: OstraconState) -> Route:
    """developer -> executor | exit. With no suite there is nothing to run the code against."""
    if state.get("unverified"):
        return ("exit", "no-suite-to-run",
                "there is no validated suite to run, so the code goes to packaging as unverified", {})
    return "executor", "run-the-suite", "the frozen suite is run against the new code", {}


def after_execute(state: OstraconState, budget: Budget) -> str:
    return decide_after_execute(state, budget)[0]


def after_review(state: OstraconState, budget: Budget) -> str:
    return decide_after_review(state, budget)[0]


def after_planner(state: OstraconState) -> str:
    return decide_after_planner(state)[0]


def after_testauthor(state: OstraconState, next_node: str = "developer") -> str:
    return decide_after_testauthor(state, next_node)[0]


def halt_reason(state: OstraconState, budget: Budget) -> str:
    """Human-readable reason a run stopped. Goes straight into the results.

    Ordered most specific first. Getting this order wrong is not cosmetic: the
    halt reason is what the results' failure taxonomy is built from, so a
    misattributed reason is a wrong finding. In particular the replan check
    must come last and must require that a replan was actually spent — with
    ``--max-replan 0`` the condition ``replans >= max_replan`` is true from the
    first node onward and would mask every other cause.
    """
    if state.get("clarification_needed"):
        return "halted: clarification needed"
    kind = state.get("review_failure_kind", "none")
    if kind in ("integrity", "infrastructure", "verification"):
        return state.get("halt_reason") or (
            f"unverified: {state.get('review_failure_reason', '')}" if kind == "verification"
            else f"halted: {kind} failure ({state.get('review_failure_reason', '')})")
    if state.get("verdict") in ("accept", "shipped"):
        return "shipped"
    spent = budget_exhausted(state, budget)
    if spent:
        return f"halted: {spent} budget exhausted"
    if oscillating(state, budget.max_stalls):
        return "halted: oscillation, identical failure fingerprint repeated"
    if state.get("attempt", 0) >= budget.max_repair:
        return "halted: repair budget exhausted"
    if state.get("nodes", 0) >= budget.max_nodes:
        return "halted: node ceiling"
    if budget.max_replan > 0 and state.get("replans", 0) >= budget.max_replan:
        return "halted: replan budget exhausted"
    return "halted: reviewer rejected, no replan budget"
