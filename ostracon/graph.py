"""Wiring. One builder per rung.

Three comparison rungs. B3 adds the two loops to B2 and the extra compute they use (in the
fresh 48-task run, about 1.9 times B2's tokens: eval/results/analysis_output.txt); the
B2 -> B3 gap measures both together.

    B0  one model call, no tools, no execution
    B2  the five nodes, independent frozen tests, NO back-edges
    B3  B2 plus the two cycles                      <- the system

LangGraph is used when installed. A small fallback driver with identical
semantics runs the same edge table when it is not, so CI and a fresh clone
work with no orchestration framework. Both paths call the routing functions in
routing.py, so the cycles have one source of truth.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from .budget import Budget
from .nodes import Context, build_nodes
from .recovery import rejected_snapshot
from .routing import (
    decide_after_developer,
    decide_after_execute,
    decide_after_planner,
    decide_after_review,
    decide_after_testauthor,
    halt_reason,
)
from .state import OstraconState

try:  # pragma: no cover - import guard
    from langgraph.graph import END, StateGraph
    HAVE_LANGGRAPH = True
except Exception:  # pragma: no cover
    HAVE_LANGGRAPH = False
    END = "__end__"


# ---------------------------------------------------------------------------
# Fallback driver: an explicit edge table, walked. Same routing functions.
# ---------------------------------------------------------------------------


class MiniGraph:
    def __init__(self, nodes: dict[str, Callable], entry: str,
                 edges: dict[str, Any], budget: Budget):
        self.nodes, self.entry, self.edges, self.budget = nodes, entry, edges, budget

    def invoke(self, state: OstraconState, config: dict | None = None) -> OstraconState:
        current = self.entry
        state = dict(state)
        while current != END:
            state.update(self.nodes[current](state))
            if state.get("nodes", 0) > self.budget.max_nodes:
                if not (state.get("review_failure_kind") in ("verification", "integrity", "infrastructure")
                        and state.get("halt_reason")):
                    state["halt_reason"] = "halted: node ceiling"
                break
            nxt = self.edges[current]
            current = nxt(state) if callable(nxt) else nxt
            if current == "end":
                current = END
        if not state.get("halt_reason"):
            state["halt_reason"] = halt_reason(state, self.budget)
        return state


def _assemble(nodes: dict[str, Callable], entry: str, edges: dict[str, Any],
              budget: Budget, used: list[str], targets: dict[str, list[str]]):
    """Build with LangGraph when available, otherwise the fallback driver."""
    if not HAVE_LANGGRAPH:
        return MiniGraph({k: nodes[k] for k in used}, entry, edges, budget)

    g = StateGraph(OstraconState)
    for name in used:
        g.add_node(name, nodes[name])
    g.set_entry_point(entry)
    for src, dst in edges.items():
        if callable(dst):
            mapping = {t: (END if t == "end" else t) for t in targets[src]}
            g.add_conditional_edges(src, dst, mapping)
        elif dst == "end":
            g.add_edge(src, END)
        else:
            g.add_edge(src, dst)
    return g.compile()


# ---------------------------------------------------------------------------
# The rungs
# ---------------------------------------------------------------------------


GENERATION_NODES = frozenset({"oneshot", "planner", "testauthor", "developer"})


class GenerationBudgetExhausted(RuntimeError):
    """A new generation node was refused after its run budget was exhausted."""


def _metered(node: Callable, ctx: Context, started: float, name: str = "") -> Callable:
    """Record elapsed time and tokens in the state after every node, so routing
    can enforce the wall-clock and token budgets (routing has no clock of its own).

    Also keeps a snapshot of the code each time a node changes it, on the trace and outside
    its rows (so it never counts as a node). The harness scores every snapshot against the
    sealed reference suite afterwards, which shows whether repair made the code better or
    worse. No agent ever sees those scores.
    """
    def run(state: OstraconState) -> dict:
        if name in GENERATION_NODES:
            if time.monotonic() - started >= ctx.budget.wall_clock_s:
                raise GenerationBudgetExhausted("halted: wall-clock budget exhausted")
            if getattr(ctx.trace, "tokens", 0) >= ctx.budget.max_tokens:
                raise GenerationBudgetExhausted("halted: token budget exhausted")
        out = node(state)
        files = out.get("files")
        snapshots = getattr(ctx.trace, "snapshots", None)
        if snapshots is not None and files and files != state.get("files"):
            snapshots.append({"node": name, "files": dict(files)})
        update = {**out, "elapsed_s": round(time.monotonic() - started, 2),
                  "tokens_used": getattr(ctx.trace, "tokens", 0)}
        ctx.last_completed_state = deepcopy({**state, **update})
        return update
    return run


def _routed(src: str, decide: Callable, ctx: Context, silent: str | None = None) -> Callable:
    """Turn a routing decision into a graph edge that also records HOW it was reached.

    ``decide(state)`` returns (next node, rule, reason, evidence). The choice is
    logged on the trace as a decision record, then the next node is returned. A route to
    ``silent`` is taken without a record: it is the ordinary path, and logging it after every
    step would only bury the decisions that were real choices.
    """
    def edge(state: OstraconState) -> str:
        to, rule, why, evidence = decide(state)
        record = getattr(ctx.trace, "decide", None)
        if record and to != silent:
            record(src, to, rule, why, **evidence)
        return to
    return edge


def _build(rung: str, ctx: Context):
    ctx.last_completed_state = None
    ctx.replan_enabled = rung == "b3"
    started = time.monotonic()
    nodes = {k: _metered(v, ctx, started, k) for k, v in build_nodes(ctx).items()}
    b = ctx.budget

    if rung == "b0":
        return _assemble(nodes, "oneshot", {"oneshot": "end"}, b, ["oneshot"], {})

    five = ["planner", "testauthor", "developer", "executor", "reviewer", "exit"]

    if rung == "b2":
        # the same five nodes, the same specialisation, NO back-edges. One pass through.
        # B3 adds the loops and the extra compute they use; the B2->B3 gap measures both together.
        return _assemble(
            nodes, "planner",
            {"planner": _routed("planner", decide_after_planner, ctx),
             "testauthor": _routed("testauthor", decide_after_testauthor, ctx),
             "developer": _routed("developer", decide_after_developer, ctx, silent="executor"),
             "executor": "reviewer",
             "reviewer": "exit", "exit": "end"},
            b, five, {"planner": ["testauthor", "end"],
                      "testauthor": ["developer", "end"],
                      "developer": ["executor", "exit"]},
        )

    # b3: the system
    return _assemble(
        nodes, "planner",
        {"planner": _routed("planner", decide_after_planner, ctx),
         "testauthor": _routed("testauthor", decide_after_testauthor, ctx),
         "developer": _routed("developer", decide_after_developer, ctx, silent="executor"),
         "executor": _routed("executor", lambda s: decide_after_execute(s, b), ctx),   # inner cycle
         "reviewer": _routed("reviewer", lambda s: decide_after_review(s, b), ctx),    # outer cycle
         "exit": "end"},
        b, five,
        {"planner": ["testauthor", "end"],
         "testauthor": ["developer", "end"],
         "developer": ["executor", "exit"],
         "executor": ["developer", "reviewer"],
         "reviewer": ["exit", "planner", "end"]},
    )


class _BudgetAwareGraph:
    def __init__(self, graph, ctx: Context):
        self.graph, self.ctx = graph, ctx

    def invoke(self, state, config=None):
        try:
            return self.graph.invoke(state, config=config)
        except GenerationBudgetExhausted as exc:
            return rejected_snapshot(self.ctx.last_completed_state, state, str(exc))

    def __getattr__(self, name):
        return getattr(self.graph, name)


def build(rung: str, ctx: Context):
    return _BudgetAwareGraph(_build(rung, ctx), ctx)


RUNGS = {
    "b0": "single model call, no tools, no execution",
    "b2": "five nodes, independent frozen tests, no back-edges",
    "b3": "the system: inner repair cycle and outer replan edge",
}
