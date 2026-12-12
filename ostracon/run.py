"""Command-line entry point.

    python -m ostracon.run "a tool that renames files by pattern"
    python -m ostracon.run "..." --bugs 3 --fault        # exercise the outer cycle
    python -m ostracon.run "..." --bugs 3 --gaming       # exercise the veto
    python -m ostracon.run "..." --rung b2               # fixed-workflow baseline
    python -m ostracon.run "..." --mode ollama           # for real
    python -m ostracon.run "..." --mode ollama --emit out/   # and keep the tool it wrote

Mock mode is the default: scripted replies with injected bugs; no model is called.
It shows the graph and its routing with no model server, no Docker and no keys.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from .artifacts import check_destination, emit
from .graph import RUNGS, build
from .guardrails.budget import Budget, GenerationBudgetExhausted
from .guardrails.recovery import rejected_snapshot
from .llm import get_llm
from .logging_setup import setup_logging
from .nodes import Context, FakeWorld
from .routing import halt_reason
from .telemetry import Trace

log = logging.getLogger("ostracon.run")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ostracon")
    ap.add_argument("request", help="what the tool should do, in plain English")
    ap.add_argument("--rung", default="b3", choices=list(RUNGS),
                    help="which system to run: " + "; ".join(f"{k}={v}" for k, v in RUNGS.items()))
    ap.add_argument("--mode", default="mock", choices=["mock", "ollama", "api"],
                    help="mock: scripted replies with injected bugs, no model is called; "
                         "ollama: a local model; api: a hosted OpenAI-compatible endpoint")
    ap.add_argument("--clarification", action="append", default=[],
                    help="additional requirements or answers; repeat for multiple answers")
    ap.add_argument("--task-id", default="adhoc")
    ap.add_argument("--out", default="", help="write the trace JSON here")
    ap.add_argument("--emit", default="", metavar="DIR",
                    help="write the generated tool, its frozen tests and a result note into DIR")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--explain", action="store_true",
                    help="print each routing decision under the step it followed")
    ap.add_argument("--local-sandbox", action="store_true",
                    help="skip Docker; runs generated code on this machine")
    # mock-world switches
    ap.add_argument("--bugs", type=int, default=2)
    ap.add_argument("--fault", action="store_true", help="the plan is wrong, not the code")
    ap.add_argument("--gaming", action="store_true", help="implementation edits the tests")
    # budget switches
    ap.add_argument("--max-repair", type=int, default=Budget.max_repair)
    ap.add_argument("--max-replan", type=int, default=Budget.max_replan)
    a = ap.parse_args(argv)
    if a.emit:
        try:
            check_destination(a.emit)
        except OSError as error:
            print(f"artifact export unavailable: {error}", file=sys.stderr)
            return 1
    setup_logging()

    budget = Budget(max_repair=a.max_repair, max_replan=a.max_replan)
    trace = Trace(task_id=a.task_id, rung=a.rung)
    log.info("run start task=%s rung=%s mode=%s request=%r budget=%s",
             a.task_id, a.rung, a.mode, a.request, budget.as_dict())
    ctx = Context(
        llm=get_llm(a.mode),
        trace=trace,
        budget=budget,
        mode=a.mode,
        world=FakeWorld(bugs=a.bugs, fault=a.fault, gaming=a.gaming),
        force_local_sandbox=a.local_sandbox,
    )

    app = build(a.rung, ctx)
    state = {
        "request": a.request, "clarification_answers": a.clarification, "rung": a.rung, "task_id": a.task_id,
        "files": {}, "tests": {}, "fingerprints": [], "review_notes": [],
        "attempt": 0, "replans": 0, "nodes": 0, "started_at": time.time(),
    }
    try:
        final = app.invoke(state, config={"recursion_limit": budget.max_nodes + 10})
        reason = final.get("halt_reason") or halt_reason(final, budget)
    except Exception as e:                        # a crash is a result, not a stop
        log.exception("run crashed task=%s rung=%s", a.task_id, a.rung)
        reason = (str(e) if isinstance(e, GenerationBudgetExhausted)
                  else f"halted: model output invalid ({e.role})"
                  if getattr(e, "kind", "") == "model_output_invalid"
                  else f"halted: {e}"
                  if getattr(e, "kind", "") == "sandbox_unavailable"
                  else f"crashed: {type(e).__name__}: {e}")
        final = rejected_snapshot(ctx.last_completed_state, state, reason)
    log.info("run end task=%s verdict=%s reason=%s nodes=%d tokens=%d wall=%.1fs",
             a.task_id, final.get("verdict", "-"), reason, len(trace.rows), trace.tokens,
             trace.wall_s)

    if not a.quiet:
        print(f"$ ostracon --rung {a.rung} --mode {a.mode}  {a.request!r}\n")
        print(trace.render(explain=a.explain))
        print(f"\n-- {reason} | {len(trace.rows)} nodes | "
              f"repairs {final.get('attempt', 0)} | replans {final.get('replans', 0)} | "
              f"{trace.wall_s}s | {trace.tokens} tokens")

    if final.get("clarification_needed"):
        for question in final["clarification_questions"]:
            print(f"Clarification: {question}")
        print("Run again with the same request and --clarification for each answer.")

    if a.out:
        p = trace.save(a.out)
        print(f"trace -> {p}")

    if a.emit:
        if final.get("files"):
            try:
                written = emit(final, reason, a.emit,
                               metadata={"task_id": a.task_id, "rung": a.rung,
                                         "model": ctx.llm.describe(), "budget": budget.as_dict()})
            except (OSError, ValueError, TypeError) as error:
                log.error("artifact export failed: %s", error)
                print(f"artifact export failed: {error}", file=sys.stderr)
                return 1
            print(f"tool -> {a.emit} ({len(written)} files, {final.get('verdict') or 'no verdict'})")
        else:
            print("nothing to write: this run produced no code")

    # Callers must be able to distinguish usable but unverified code from a failed run.
    return {"accept": 0, "shipped": 0, "unverified": 3}.get(final.get("verdict"), 1)


if __name__ == "__main__":
    sys.exit(main())
