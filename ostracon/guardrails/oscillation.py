"""The oscillation stop, and how a repair is sampled after a repeated failure.

A failure fingerprint that keeps coming back means the Developer is not making
progress on this plan. This module decides when the inner repair loop must stop
and hand the run to the Reviewer, and how the next repair call is sampled when a
failure has repeated but the loop may still go on.

    oscillating     the same failure has come back max_stalls times running
    stall_sampling  the temperature and derived seed for a repair after a repeat

routing calls oscillating. nodes.developer calls stall_sampling and adds the stall
note to the prompt.

Pure functions, no I/O.
"""
from __future__ import annotations

from ..state import OstraconState, repeat_count
from .budget import Budget


def oscillating(state: OstraconState, max_stalls: int = 1) -> bool:
    """True when the same failure has come back `max_stalls` times running.

    A failure that keeps coming back means the Developer is not making progress on this
    plan. The inner loop can only ever change code, so the correct response is to escalate
    to the Reviewer rather than spend the rest of the repair budget patching symptoms.

    One repeat is not yet proof: at temperature 0 an unchanged prompt can give an unchanged
    reply, so the Developer is re-prompted differently after a repeat (see stall_sampling)
    and given `max_stalls` chances to change its approach. An earlier version gave up when a
    failure repeated once, which left most of the repair budget unused: in that development
    run B3 averaged 0.48 completed repairs of 4.
    """
    return repeat_count(state.get("fingerprints") or []) >= max_stalls


def stall_sampling(stalls: int, attempt: int, seed: int, budget: Budget) -> dict[str, float | int]:
    """Sampling settings for a repair call after the same failure repeated `stalls` times.

    With no repeat, the result is empty and the model's own settings apply. After a
    repeat, an unchanged prompt at temperature 0 can give an unchanged reply. So the
    call is sampled warmer, at budget.stall_temperature, with a seed derived from the
    model's base seed, the number of repeats and the repair attempt. Each retry then
    gets a different seed.
    """
    if not stalls:
        return {}
    return {"temperature": budget.stall_temperature,
            "seed": seed + 1000 * stalls + attempt}
