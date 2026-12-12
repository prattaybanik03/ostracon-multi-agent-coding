"""The plan gate: what the Planner's output must look like, and what the Developer may write.

The Planner is a model, so its reply is untrusted. This module checks the shape of the
reply before graph logic reads it, attaches the user's exact words to the spec, stops a
run whose request is too ambiguous, and keeps the Developer's files to the plan.
nodes.planner and nodes.developer call these functions and write the trace.

    validate_planner_response  reject a malformed spec or plan before graph logic sees it
    source_request             the user's exact words, plus any clarification answers
    with_source_request        the spec with those words attached by code, not the model
    clarification_update       stop the run when the spec's ambiguity is too high
    AMBIGUITY_THRESHOLD        the ambiguity above which the run stops for clarification
    normalise_plan_files       plan paths moved under the tool package, entry point added
    split_off_plan             separate the files the plan asked for from the rest

Off-plan files are dropped, not vetoed. They are a model mistake, not an attempt to
cheat. Blocked paths (tests/, pytest control files) are a separate check in paths.

Pure functions, no I/O.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..state import OstraconState

# A spec whose ambiguity is above this stops the run and asks the user to clarify.
AMBIGUITY_THRESHOLD = 0.6


def validate_planner_response(out: dict[str, Any]) -> None:
    """Reject malformed model structures before they reach graph logic."""
    spec, plan = out.get("spec"), out.get("plan")
    if not isinstance(spec, dict) or not isinstance(plan, dict):
        raise ValueError("spec and plan must be objects")
    files = plan.get("files", {})
    if not isinstance(files, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                              for k, v in files.items()):
        raise ValueError("plan.files must map paths to descriptions")
    ambiguity = spec.get("ambiguity", 0)
    if (isinstance(ambiguity, bool) or not isinstance(ambiguity, (int, float))
            or not 0 <= ambiguity <= 1):
        raise ValueError("spec.ambiguity must be a number between 0 and 1")
    for key in ("args", "behaviours", "examples", "clarifications"):
        if key == "clarifications" and spec.get(key) is None:
            continue  # clarification_update supplies the existing fallback question
        if key in spec and not isinstance(spec[key], list):
            raise ValueError(f"spec.{key} must be a list")
    for example in spec.get("examples", []):
        if not isinstance(example, dict):
            raise ValueError("spec.examples entries must be objects")
        files_before = example.get("files_before")
        if files_before is not None and not isinstance(files_before, dict):
            raise ValueError("example.files_before must be an object")
        exit_code = example.get("exit_code")
        if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
            raise ValueError("example.exit_code must be an integer or null")


def source_request(state: OstraconState) -> str:
    """The user's words exactly, plus any clarification answers they gave.

    The Planner's structured spec is a summary written by a model. It drops worked examples and
    exact formats, and a small model invents examples to meet a quota. Code, not a model, therefore
    attaches the original text to the spec, so the Test Author and the Developer can both read what
    the user actually asked for.
    """
    text = state["request"]
    answers = [a for a in (state.get("clarification_answers") or []) if a]
    if answers:
        text += chr(10) * 2 + "Clarifications from the user:" + chr(10) + chr(10).join(
            f"- {a}" for a in answers)
    return text


def with_source_request(spec: object, state: OstraconState) -> dict[str, Any]:
    """`spec` with the verbatim request attached. A model-written `request` key is overwritten."""
    return {**(spec if isinstance(spec, dict) else {}), "request": source_request(state)}


def clarification_update(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The Planner's clarification gate: too ambiguous a request stops the run."""
    needed = spec.get("ambiguity", 0.0) > AMBIGUITY_THRESHOLD
    questions = (spec.get("clarifications") or [
        "Please provide more detail about the expected behaviour."
    ]) if needed else []
    return {"clarification_needed": needed, "clarification_questions": questions,
            "status": "needs_clarification" if needed else "running",
            "halt_reason": "halted: clarification needed" if needed else ""}


def normalise_plan_files(files: Mapping[str, str] | None) -> dict[str, str]:
    """Plan paths put inside the `tool` package, with the entry point always present.

    The Planner is told the package is `tool`, but a small model often plans `charcount.py` or
    `__main__.py`. Those names are moved under `tool/`, and `tool/__main__.py` is added if the
    plan forgot it, so the Developer's correct files are not thrown away as off-plan.
    """
    out = {}
    for path, note in (files or {}).items():
        path = str(path).strip().lstrip("./")
        if not path or path.startswith("tests/"):
            continue
        if not path.startswith("tool/"):
            path = "tool/" + path.split("/")[-1]
        out[path] = note
    out.setdefault("tool/__main__.py", "entry point: argument parsing and the main logic")
    return out


def split_off_plan(written: Mapping[str, str],
                   plan: Mapping[str, Any] | None) -> tuple[dict[str, str], list[str]]:
    """Separate files the plan asked for from files it did not.

    Small models routinely ignore the plan and invent their own package (e.g.
    ``wordcount/`` instead of ``tool/``). The suite only ever runs ``python -m
    tool``, so such files can never be exercised: keeping them just produces an
    identical failure on every repair. ``tool/__init__.py`` is always allowed.
    With no planned files there is nothing to enforce against.
    """
    raw = (plan or {}).get("files") or {}
    if not raw:
        return dict(written), []
    planned = set(normalise_plan_files(raw))
    # The entry point is always allowed: the suite runs `python -m tool`, so dropping
    # tool/__main__.py makes every test fail. Before this fix, a plan that named files without
    # the tool/ prefix made the Developer's entry point be discarded.
    allowed = planned | {"tool/__init__.py", "tool/__main__.py"}
    clean = {k: v for k, v in written.items() if k in allowed}
    return clean, [k for k in written if k not in allowed]
