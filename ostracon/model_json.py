"""Ask a model for JSON, retry once if it cannot be parsed, then fail with a name.

Small models wrap JSON in prose and put raw newlines, stray quotes or trailing
commas inside it. ``llm.extract_json`` already tolerates the common cases; what
is left (for example "Expecting ',' delimiter") used to crash the whole run with
a bare JSONDecodeError and lose the data. Now:

    1. the call is retried once, telling the model what was wrong;
    2. if the retry also fails, ``ModelOutputError`` is raised. It is a named
       failure kind (``model_output_invalid``) that the harness and CLI record as a
       result instead of an unexplained crash.

Both attempts appear in the trace, so token counts and the retry stay visible.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .llm import LLM, Completion, extract_json

RETRY_NOTE = (
    "\n\nYour previous reply could not be parsed as JSON ({error}). Reply again with "
    "ONLY the JSON object: valid JSON, no prose, no code fences, every string "
    "correctly escaped."
)


class ModelOutputError(ValueError):
    """The model's reply was not valid JSON, even after one retry."""

    kind = "model_output_invalid"

    def __init__(self, role: str, detail: str, raw: str = "", what: str = "JSON"):
        super().__init__(f"{role} returned invalid {what} twice: {detail}")
        self.role = role
        self.raw = raw[:300]


def complete_json(llm: LLM, trace: Any, system: str, user: str, role: str,
                  validate: Callable[[dict], None] | None = None) -> tuple[dict, Completion]:
    """Return (parsed JSON, the completion it came from)."""
    first = llm.complete(system, user, role=role)
    try:
        parsed = extract_json(first.text)
        if validate is not None:
            validate(parsed)
        return parsed, first
    except ValueError as err:
        trace.add(role, "invalid JSON, retrying", str(err)[:120],
                  latency_ms=first.latency_ms, tokens_in=first.tokens_in,
                  tokens_out=first.tokens_out,
                  extra={"finish_reason": first.finish or "unknown"})
        second = llm.complete(system, user + RETRY_NOTE.format(error=str(err)[:120]), role=role)
        try:
            parsed = extract_json(second.text)
            if validate is not None:
                validate(parsed)
            return parsed, second
        except ValueError as err2:
            trace.add(role, "invalid JSON, retry failed", str(err2)[:120],
                      latency_ms=second.latency_ms, tokens_in=second.tokens_in,
                      tokens_out=second.tokens_out,
                      extra={"finish_reason": second.finish or "unknown"})
            raise ModelOutputError(role, str(err2)[:160], raw=second.text) from err2
