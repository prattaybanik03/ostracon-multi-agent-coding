"""Recover completed graph work without retaining a success verdict on failure."""
from __future__ import annotations

from copy import deepcopy


def rejected_snapshot(latest: dict | None, initial: dict, reason: str) -> dict:
    """Keep completed artifacts for inspection; an interrupted run is rejected."""
    recovered = deepcopy(latest if latest is not None else initial)
    recovered.update(verdict="rejected", status="failed", halt_reason=reason)
    return recovered
