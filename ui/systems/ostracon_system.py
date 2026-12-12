"""Run Ostracon in-process and translate its trace into UI events.

Ostracon already records everything the UI needs: one trace row per node (with what the model
said), and one decision record per routing choice (which rule fired, why, and the evidence). This
module maps those onto the shared Event format and captures the Python log lines of the run.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ostracon.graph import RUNGS, build
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.recovery import rejected_snapshot
from ostracon.llm import OllamaLLM, get_llm
from ostracon.nodes import Context, FakeWorld
from ostracon.routing import halt_reason
from ostracon.telemetry import Trace
from ui.events import Event, RunSummary

OnEvent = Callable[[Event], None]


class _Capture(logging.Handler):
    """Collect the run's own log lines (the ostracon logger) for the Logs view."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append({"ts": time.strftime("%H:%M:%S", time.localtime(record.created)),
                           "level": record.levelname, "logger": record.name,
                           "message": record.getMessage()})


def row_events(row) -> list[Event]:
    """One trace row as events: what the node did, and what its model said if it called one."""
    extra = row.extra or {}
    t = round(row.t or 0.0, 2)                   # already seconds since the run started
    kind = "observation" if row.node in ("executor", "router") else "action"
    data = {k: v for k, v in extra.items() if k not in ("model_output", "checks")}
    if row.tokens_in or row.tokens_out:
        data.update(tokens_in=row.tokens_in, tokens_out=row.tokens_out, latency_ms=row.latency_ms)
    events = [Event(step=row.n, actor=row.node, kind=kind, title=row.event,
                    detail=row.detail or "", data=data, t=t)]
    if extra.get("model_output"):
        events.append(Event(step=row.n, actor=row.node, kind="thinking",
                            title=f"What the {row.node} model said",
                            detail=extra["model_output"], t=t))
    if extra.get("checks"):
        failed = [c["name"] for c in extra["checks"] if not c["passed"]]
        events.append(Event(step=row.n, actor="reviewer", kind="decision",
                            title=f"Reviewer verdict: {row.event}",
                            detail=("failed: " + ", ".join(failed)) if failed else "every check passed",
                            data={"rule": "review", "checks": extra["checks"]}, t=t))
    return events


def decision_event(d, t: float = 0.0) -> Event:
    return Event(step=d.after, actor=d.src, kind="decision", title=f"{d.src} -> {d.to}",
                 detail=d.why, data={"rule": d.rule, "to": d.to, "evidence": d.evidence or {}}, t=t)


def run_ostracon(request: str, *, rung: str = "b3", mode: str = "mock",
                 budget: Budget | None = None, world: FakeWorld | None = None,
                 local_sandbox: bool = False, clarification: str = "",
                 on_event: OnEvent | None = None, model: str = "") -> RunSummary:
    budget = budget or Budget()
    events: list[Event] = []
    t0 = time.time()

    def push(new: list[Event]) -> None:
        for e in new:
            events.append(e)
            if on_event:
                on_event(e)

    trace = Trace(task_id="ui", rung=rung, on_row=lambda r: push(row_events(r)),
                  on_decision=lambda d: push([decision_event(d, events[-1].t if events else 0.0)]))
    llm = OllamaLLM(model=model) if (mode == "ollama" and model) else get_llm(mode)
    ctx = Context(llm=llm, trace=trace, budget=budget, mode=mode,
                  world=world or FakeWorld(bugs=2), force_local_sandbox=local_sandbox)
    state = {"request": request,
             "clarification_answers": [clarification] if clarification.strip() else [],
             "rung": rung, "task_id": "ui", "files": {}, "tests": {}, "fingerprints": [],
             "review_notes": [], "attempt": 0, "replans": 0, "nodes": 0, "started_at": t0}

    capture = _Capture()
    logger = logging.getLogger("ostracon")
    logger.addHandler(capture)
    old_level = logger.level
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    ui_log = logging.getLogger("ostracon.ui")
    ui_log.info("run start rung=%s mode=%s request=%r", rung, mode, request)
    try:
        final = build(rung, ctx).invoke(state, config={"recursion_limit": budget.max_nodes + 10})
        crashed = ""
    except Exception as e:                       # a crash is a result, not a stop
        crashed = f"{type(e).__name__}: {e}"
        final = rejected_snapshot(ctx.last_completed_state, state, crashed)
        ui_log.exception("run crashed rung=%s", rung)
    reason = crashed or final.get("halt_reason") or halt_reason(final, budget)
    ui_log.info("run end rung=%s verdict=%s reason=%s nodes=%d tokens=%d wall=%.2fs", rung,
                final.get("verdict", "-"), reason, len(trace.rows), trace.tokens, trace.wall_s)
    logger.removeHandler(capture)
    logger.setLevel(old_level)
    if final.get("clarification_needed") and not crashed:
        status = "clarify"
    elif final.get("verdict") == "shipped" and not crashed:
        status = "shipped"
    elif final.get("verdict") == "unverified" and not crashed:
        status = "unverified"
    else:
        status = "error" if crashed else "failed"
    contained = (final.get("result") or {}).get("contained")
    return RunSummary(
        system="ostracon", label=f"Ostracon {rung} ({RUNGS[rung]})", request=request,
        status=status, reason=reason,
        metrics={"Nodes": len(trace.rows), "Repairs": final.get("attempt", 0),
                 "Replans": final.get("replans", 0), "Wall time": f"{trace.wall_s}s",
                 "Tokens": trace.tokens},
        files=final.get("files") or {}, tests=final.get("tests") or {},
        events=events, logs=capture.lines,
        clarification_questions=list(final.get("clarification_questions") or []),
        settings={"rung": rung, "mode": mode, "budget": budget.as_dict(),
                  "local_sandbox": local_sandbox},
        raw={"rows": trace.to_list(), "decisions": trace.decisions_list(),
             "contained": contained})
