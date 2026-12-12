"""Every stopping condition in one place.

Every run needs explicit stopping and failure conditions. Keeping them in a
single dataclass means they can be reviewed as a set, and the evaluation harness
can sweep them without touching agent code.
"""
from __future__ import annotations

from dataclasses import dataclass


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

    def as_dict(self) -> dict:
        return dict(self.__dict__)


DEFAULT = Budget()
