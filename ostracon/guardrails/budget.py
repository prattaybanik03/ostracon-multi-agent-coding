"""Every stopping condition in one place.

Every run needs explicit stopping and failure conditions. Keeping them in a
single dataclass means they can be reviewed as a set, and the evaluation harness
can sweep them without touching agent code.

This module also decides when a run-level budget is spent, and when a new
generation node must be refused. It holds no clock: callers pass the elapsed
time and token count in.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..state import OstraconState


@dataclass
class Budget:
    max_repair: int = 4        # inner-cycle patches per plan
    max_replan: int = 2        # outer-cycle redesigns per run
    max_nodes: int = 40        # hard ceiling on graph steps
    wall_clock_s: int = 1800   # whole run, checked between graph steps (not mid model call)
    test_timeout_s: int = 60   # single pytest invocation kill
    max_test_candidates: int = 3  # candidate suites before test validation halts
    max_tokens: int = 120_000  # per run, across all agents, checked between graph steps
    max_stalls: int = 2        # times in a row the same failure may repeat before the loop gives up
    stall_temperature: float = 0.5  # sampling temperature for a repair retry after a stall
    # When no test suite survives validation, write the code and label it unverified,
    # instead of ending the run with nothing. A system should never do worse than its own fallback.
    unverified_fallback: bool = True

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


DEFAULT = Budget()

# The nodes that call a model. Only these are refused once a run budget is spent.
GENERATION_NODES = frozenset({"oneshot", "planner", "testauthor", "developer"})


class GenerationBudgetExhausted(RuntimeError):
    """A new generation node was refused after its run budget was exhausted."""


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


def generation_refused(elapsed_s: float, tokens: int, budget: Budget) -> str:
    """The halt reason for refusing a new generation node, or "" to let it run.

    The wall-clock budget is checked first, then the token budget.
    """
    if elapsed_s >= budget.wall_clock_s:
        return "halted: wall-clock budget exhausted"
    if tokens >= budget.max_tokens:
        return "halted: token budget exhausted"
    return ""
