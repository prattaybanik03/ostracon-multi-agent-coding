"""Run every rung over every task and score them all the same way.

The design decision that makes the comparison valid: **the system's own tests
never score it.** Each task in the task set carries a reference acceptance
suite that no agent ever sees. Ostracon's blind Test Author suite is the system's
internal oracle; the sealed reference suite is the evaluation's. Without that
separation B0 could not be scored on the same footing as B2 and B3, because it
does not produce a suite of its own.

    python -m eval.harness --tasks eval/tasks/fresh48.json --rungs b3 --mode mock --allow-mock \
        --local-sandbox                                   # smoke test: no model, no Docker
    python -m eval.harness --tasks eval/tasks/fresh48.json --rungs b0 b2 b3 --order balanced \
        --mode ollama --out results/fresh48_$(date +%F)   # a real run: Ollama and Docker

Reproducibility: the results file records the git commit, the model name, the
budget and the task-set hash. Temperature 0 with a fixed seed does not guarantee identical
replies, so a re-run may not give the same table.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import ostracon
from eval.journal_lock import JournalBusy, journal_lock
from ostracon.graph import HAVE_LANGGRAPH, RUNGS, build
from ostracon.guardrails.budget import Budget, GenerationBudgetExhausted
from ostracon.guardrails.containment import RUNNER_PROTOCOL
from ostracon.guardrails.recovery import rejected_snapshot
from ostracon.guardrails.sandbox import (
    IMAGE,
    SandboxUnavailable,
    docker_available,
    run_tests,
)
from ostracon.llm import ModelServerUnreachable, QuotaExhausted, get_llm
from ostracon.logging_setup import setup_logging
from ostracon.model_audit import AuditedLLM
from ostracon.nodes import Context, FakeWorld
from ostracon.routing import halt_reason
from ostracon.telemetry import Decision, Trace, TraceRow

log = logging.getLogger("ostracon.harness")

# The stop rule, fixed before a run: abort if more than this many of the
# first STOP_RULE_WINDOW runs end in an error that is not a model failure.
STOP_RULE_WINDOW = 12
STOP_RULE_MAX_ERRORS = 2
POLL_S = 15                 # seconds between checks while waiting for the machine to come back
FAULTS_PER_RUN = 3          # the same run hitting a machine fault this often stops the evaluation


class InfrastructureFault(Exception):
    """The machine, not the model, is what failed: the evaluation stops and can be resumed."""


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def load_tasks(path: str) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) else data
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("task set must contain a nonempty list of tasks")
    ids = set()
    for t in tasks:
        if not isinstance(t, dict):
            raise ValueError("each task must be an object")
        for key in ("id", "tier", "prompt", "reference_tests"):
            if key not in t:
                raise ValueError(f"task {t.get('id', '?')} is missing '{key}'")
        if not isinstance(t["id"], str) or not t["id"] or t["id"] in ids:
            raise ValueError("task ids must be nonempty unique strings")
        ids.add(t["id"])
    return tasks


def schedule(tasks: list[dict], rungs: list[str], order: str) -> list[tuple[dict, str]]:
    """Counterbalance each rung's position without changing the scored pairs."""
    if order == "rung":
        return [(task, rung) for rung in rungs for task in tasks]
    if order == "balanced":
        return [(task, rung) for index, task in enumerate(tasks)
                for rung in rungs[index % len(rungs):] + rungs[:index % len(rungs)]]
    return [(task, rung) for task in tasks for rung in rungs]


def run_one(task: dict, rung: str, mode: str, budget: Budget,
            local_sandbox: bool, oracle_suite: bool = False,
            record_unreachable: bool = False, audit_directory: str = "",
            scoring_checkpoint: dict | None = None, save_checkpoint=None) -> dict:
    trace = Trace(task_id=task["id"], rung=rung)
    llm = get_llm(mode)
    if audit_directory and scoring_checkpoint is None:
        llm = AuditedLLM(llm, audit_directory, task["id"], rung, git_commit())
    ctx = Context(llm=llm, trace=trace, budget=budget, mode=mode,
                  world=FakeWorld(bugs=2), force_local_sandbox=local_sandbox,
                  oracle_tests=({"tests/test_acceptance.py": task["reference_tests"]}
                                if oracle_suite else None))
    app = build(rung, ctx)
    state = {"request": task["prompt"], "rung": rung, "task_id": task["id"],
             "files": {}, "tests": {}, "fingerprints": [], "review_notes": [],
             "attempt": 0, "replans": 0, "nodes": 0}

    log.info("task start id=%s rung=%s mode=%s", task["id"], rung, mode)
    t0 = time.time()
    failure_kind = failure_reason = ""
    if scoring_checkpoint is not None:
        final = scoring_checkpoint["final"]
        error = scoring_checkpoint["error"]
        failure_kind = scoring_checkpoint["failure_kind"]
        failure_reason = scoring_checkpoint["failure_reason"]
        wall = scoring_checkpoint["wall"]
        trace.rows = [TraceRow(**row) for row in scoring_checkpoint["trace"]]
        trace.decisions = [Decision(**d) for d in scoring_checkpoint.get("decisions", [])]
        trace.snapshots = scoring_checkpoint["snapshots"]
        audit_path = scoring_checkpoint["audit_path"]
    else:
        final, error, failure_kind, failure_reason = _generate(
            app, state, ctx, task, rung, budget, record_unreachable)
        wall = round(time.time() - t0, 2)
        audit_path = str(llm.path) if isinstance(llm, AuditedLLM) else ""
        if save_checkpoint is not None:
            save_checkpoint({"final": final, "error": error, "failure_kind": failure_kind,
                             "failure_reason": failure_reason, "wall": wall,
                             "trace": trace.to_list(), "decisions": trace.decisions_list(),
                             "snapshots": trace.snapshots,
                             "audit_path": audit_path})

    # --- scoring: the sealed reference suite, which no agent has seen --------
    files = final.get("files") or {}
    if files:
        outcome = run_tests(files, {"tests/test_reference.py": task["reference_tests"]},
                            timeout_s=budget.test_timeout_s, force_local=local_sandbox)
        ref, contained = outcome.report, outcome.contained
    else:
        ref, contained = None, False
    # --- every version of the code the run produced, scored the same way ----------
    # Shows whether repair improved the code or broke it. Identical snapshots are scored once.
    attempts, seen = [], {}
    for snap in getattr(trace, "snapshots", []):
        key = json.dumps(snap["files"], sort_keys=True)
        if key not in seen:
            out = run_tests(snap["files"], {"tests/test_reference.py": task["reference_tests"]},
                            timeout_s=budget.test_timeout_s, force_local=local_sandbox).report
            seen[key] = (out.passed, out.total)
        attempts.append({"node": snap["node"], "ref_passed": seen[key][0],
                         "ref_total": seen[key][1]})
    log.info("task end id=%s rung=%s solved=%s verdict=%s wall=%.1fs tokens=%d",
             task["id"], rung, bool(ref and ref.green), final.get("verdict", "-"),
             wall, trace.tokens)

    return {
        "task_id": task["id"],
        "tier": task["tier"],
        "rung": rung,
        "solved": bool(ref and ref.green),
        "ref_passed": ref.passed if ref else 0,
        "ref_total": ref.total if ref else 0,
        "self_reported_verdict": final.get("verdict", ""),
        "review_failure_kind": final.get("review_failure_kind", "none"),
        "review_failure_reason": final.get("review_failure_reason", ""),
        "halt_reason": (final.get("halt_reason") or failure_reason or error
                        or halt_reason(final, budget)),
        "iterations": count_completed_repairs(trace.to_list()),
        "current_plan_iterations": final.get("attempt", 0),
        "replans": final.get("replans", 0),
        "nodes": final.get("nodes", 0),
        "wall_s": wall,
        "tokens": trace.tokens,
        "frozen_suite": next(iter((final.get("tests") or {}).values()), ""),
        "generated_files": final.get("files") or {},
        "attempts": attempts,
        "contained": contained,
        "error": error,
        "failure_kinds": sorted({c.kind for c in (ref.cases if ref else [])}
                                | ({failure_kind} if failure_kind else set())),
        "trace": trace.to_list(),
        "decisions": trace.decisions_list(),
        "model_call_audit": audit_path,
    }


def _generate(app, state, ctx, task, rung, budget, record_unreachable):
    failure_kind = failure_reason = ""
    try:
        final = app.invoke(state, config={"recursion_limit": budget.max_nodes + 10})
        error = ""
    except Exception as e:                       # a crash is a result, not a stop
        if isinstance(e, SandboxUnavailable) or (isinstance(e, ModelServerUnreachable) and not record_unreachable):
            raise                                # a fault of the machine, not a result
        if isinstance(e, GenerationBudgetExhausted):
            error, failure_reason = "", str(e)
        else:
            log.exception("task crashed id=%s rung=%s", task["id"], rung)
            error = f"{type(e).__name__}: {e}"
            # A named model failure is a finding rather than an unexplained crash.
            failure_kind = getattr(e, "kind", "")
            if failure_kind:
                failure_reason = f"halted: {failure_kind.replace('_', ' ')} ({getattr(e, 'role', '?')})"
        final = rejected_snapshot(ctx.last_completed_state, state, failure_reason or error)
    return final, error, failure_kind, failure_reason


def count_completed_repairs(trace: list[dict]) -> int:
    """Count completed patch events across replans, not per-plan numbering."""
    return sum(1 for row in trace if row.get("node") == "developer"
               and str(row.get("event", "")).startswith("patch #"))




def trace_stats(trace: list[dict]) -> dict:
    """Per-run counts derived from the trace, so old and new results can be re-summarised.

    A tool call is one Executor step. It succeeded if the sandbox finished and returned
    a structured result (``usable``); failing tests are a successful call, a timeout or a
    crash is not. Rows from before ``usable`` was recorded count as successful.
    """
    executor = [t for t in trace if t.get("node") == "executor"]
    usable = [t for t in executor if (t.get("extra") or {}).get("usable", True)]
    model_calls = [t for t in trace if t.get("latency_ms", 0) > 0]
    return {
        "tool_calls": len(executor),
        "tool_ok": len(usable),
        "tokens_in": sum(t.get("tokens_in", 0) for t in trace),
        "tokens_out": sum(t.get("tokens_out", 0) for t in trace),
        "model_calls": len(model_calls),
        "model_latency_ms": sum(t.get("latency_ms", 0) for t in model_calls),
    }


def quality(row: dict) -> float:
    """Output quality: the share of the sealed reference tests that pass, so a run
    that gets 2 of 3 right earns partial credit instead of the same zero as a crash."""
    return row["ref_passed"] / row["ref_total"] if row.get("ref_total") else 0.0


def summarise(rows: list[dict], price_in: float | None = None,
              price_out: float | None = None) -> dict:
    """price_in / price_out: USD per million tokens, for an API-equivalent cost. Local
    models cost nothing in API fees, so this is only filled in when prices are given."""
    out: dict[str, dict] = {}
    for rung in sorted({r["rung"] for r in rows}):
        rs = [r for r in rows if r["rung"] == rung]
        solved = [r for r in rs if r["solved"]]
        # recovery rate: of the runs that failed at least once and still solved
        recovered = [r for r in solved if r["iterations"] > 0 or r["replans"] > 0]
        needed_recovery = [r for r in rs if r["iterations"] > 0 or r["replans"] > 0]
        stats = [trace_stats(r.get("trace") or []) for r in rs]
        calls, ok = sum(s["tool_calls"] for s in stats), sum(s["tool_ok"] for s in stats)
        model_calls = sum(s["model_calls"] for s in stats)
        tok_in, tok_out = sum(s["tokens_in"] for s in stats), sum(s["tokens_out"] for s in stats)
        out[rung] = {
            "n": len(rs),
            "success_rate": round(len(solved) / len(rs), 3) if rs else 0.0,
            "output_quality": round(statistics.fmean(quality(r) for r in rs), 3) if rs else 0.0,
            "failure_rate": round(1 - len(solved) / len(rs), 3) if rs else 0.0,
            "tool_use_success_rate": round(ok / calls, 3) if calls else None,
            "by_tier": {
                tier: round(
                    sum(1 for r in rs if r["tier"] == tier and r["solved"])
                    / max(1, sum(1 for r in rs if r["tier"] == tier)), 3)
                for tier in sorted({r["tier"] for r in rs})
            },
            "by_tier_detail": {
                tier: {
                    "n": len(ts),
                    "success_rate": round(sum(1 for r in ts if r["solved"]) / len(ts), 3),
                    "output_quality": round(statistics.fmean(quality(r) for r in ts), 3),
                }
                for tier in sorted({r["tier"] for r in rs})
                for ts in [[r for r in rs if r["tier"] == tier]]
            },
            "mean_iterations": round(statistics.fmean(r["iterations"] for r in rs), 2) if rs else 0,
            "mean_wall_s": round(statistics.fmean(r["wall_s"] for r in rs), 2) if rs else 0,
            "mean_tokens": round(statistics.fmean(r["tokens"] for r in rs), 1) if rs else 0,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "tokens_per_solved": round(
                sum(r["tokens"] for r in rs) / len(solved), 1) if solved else None,
            "mean_model_latency_ms": round(
                sum(s["model_latency_ms"] for s in stats) / model_calls, 1) if model_calls else None,
            "cpu_hours": round(sum(r["wall_s"] for r in rs) / 3600, 2),
            "cost_usd": (round(tok_in / 1e6 * (price_in or 0) + tok_out / 1e6 * (price_out or 0), 4)
                         if price_in is not None or price_out is not None else None),
            "recovery_rate": round(len(recovered) / len(needed_recovery), 3) if needed_recovery else None,
            # overclaim check: runs the system called shipped that the sealed
            # suite says are not solved. A non-zero number here is a finding,
            # not a bug to hide.
            "overclaimed": sum(1 for r in rs
                               if r["self_reported_verdict"] in ("shipped", "accept")
                               and not r["solved"]),
            "unverified_runs": sum(1 for r in rs
                                   if r["self_reported_verdict"] == "unverified"),
            # runs whose code was scored outside Docker; a run that produced no code has nothing
            # to contain and is not counted
            "uncontained_runs": sum(1 for r in rs if r.get("generated_files") and not r["contained"]),
            "halt_reasons": dict(sorted(
                Counter(r["halt_reason"] or "unknown" for r in rs).items(),
                key=lambda kv: (-kv[1], kv[0]))),
        }
    return out


def markdown_table(summary: dict) -> str:
    cols = ["success_rate", "mean_iterations", "mean_wall_s", "mean_tokens",
            "tokens_per_solved", "recovery_rate", "overclaimed", "unverified_runs"]
    head = "| rung | " + " | ".join(c.replace("_", " ") for c in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    body = "\n".join(
        "| " + rung + " | " + " | ".join(str(summary[rung][c]) for c in cols) + " |"
        for rung in sorted(summary)
    )
    return "\n".join([head, sep, body])


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join("n/a" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def markdown_detail(summary: dict) -> str:
    """The tables the results need beyond the headline: outcome, cost, tier, failure reasons."""
    rungs = sorted(summary)
    outcome = _table(
        ["rung", "runs", "success rate", "output quality", "failure rate",
         "tool-use success", "recovery rate", "overclaimed", "unverified"],
        [[g, summary[g]["n"], summary[g]["success_rate"], summary[g]["output_quality"],
          summary[g]["failure_rate"], summary[g]["tool_use_success_rate"],
          summary[g]["recovery_rate"], summary[g]["overclaimed"],
          summary[g]["unverified_runs"]] for g in rungs])
    cost = _table(
        ["rung", "mean tokens", "tokens per solved", "tokens in", "tokens out",
         "mean model latency (ms)", "mean wall (s)", "CPU hours", "API-equivalent cost (USD)"],
        [[g, summary[g]["mean_tokens"], summary[g]["tokens_per_solved"], summary[g]["tokens_in"],
          summary[g]["tokens_out"], summary[g]["mean_model_latency_ms"], summary[g]["mean_wall_s"],
          summary[g]["cpu_hours"], summary[g]["cost_usd"]] for g in rungs])
    tiers = _table(
        ["rung", "tier", "runs", "success rate", "output quality"],
        [[g, t, d["n"], d["success_rate"], d["output_quality"]]
         for g in rungs for t, d in summary[g]["by_tier_detail"].items()])
    stops = "\n".join(
        f"- **{g}**: " + "; ".join(f"{n} x {why}" for why, n in summary[g]["halt_reasons"].items())
        for g in rungs)
    return "\n\n".join([
        "### Outcome", outcome, "### Cost and latency", cost,
        "### By difficulty tier", tiers, "### Why runs stopped", stops])


def dependency_manifest() -> list[dict[str, str]]:
    """Record actual installed distributions; preserve duplicates rather than masking them."""
    packages = [{"name": dist.metadata.get("Name", ""), "version": dist.version}
                for dist in importlib.metadata.distributions()]
    return sorted(packages, key=lambda package: (package["name"].lower(), package["version"]))


def run_identity(a, budget, task_hash: str, model_info: dict, facts: dict | None = None) -> dict:
    """What must be identical for two partial runs to count as one run."""
    return {"task_set_sha1": task_hash, "rungs": sorted(a.rungs), "mode": a.mode,
            "budget": budget.as_dict(), "model_info": model_info,
            "prices_usd_per_mtok": {"in": a.price_in, "out": a.price_out},
            "oracle_suite": a.oracle_suite,
            "code_commit": git_commit(), "source_sha256": source_fingerprint(),
            "sandbox_image_id": (facts or {}).get("sandbox_image_id", ""),
            "sandbox_image": IMAGE,
            "executor_protocol": RUNNER_PROTOCOL, "local_sandbox": a.local_sandbox,
            "python": platform.python_version(), "platform": platform.platform(),
            "installed_distributions": dependency_manifest(),
            "engine": "langgraph" if HAVE_LANGGRAPH else "fallback-driver",
            "langgraph_version": langgraph_version(),
            "order": a.order, "rung_order": list(a.rungs),
            "task_set_sha256": hashlib.sha256(Path(a.tasks).read_bytes()).hexdigest(),
            "audit_model_calls": bool(getattr(a, "audit_model_calls", "")),
            "cache_enabled": bool(os.getenv("OSTRACON_LLM_CACHE")),
            "allow_mock": bool(getattr(a, "allow_mock", False)),
            "git_dirty": (facts or {}).get("git_dirty")}


def source_fingerprint() -> str:
    """Hash executed source and the dependency lock, including local edits."""
    root = Path(__file__).resolve().parents[1]
    paths = (sorted((root / "ostracon").rglob("*.py"))
             + sorted((root / "eval").rglob("*.py")) + [root / "requirements.lock"])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def read_journal(path: Path) -> tuple[dict | None, list[dict]]:
    """(identity, rows) from an append-only journal. A crash can leave a torn final
    line; it is skipped, and the run it belonged to is simply done again."""
    identity, rows = None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("type") == "identity":
            identity = item["identity"]
        elif item.get("type") == "row":
            rows.append(item["row"])
    return identity, rows


def read_scoring_checkpoints(path: Path) -> dict[tuple[str, str], dict]:
    """Find completed generations not yet followed by a scored row."""
    pending = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if item.get("type") == "scoring_pending":
            pending[(item["task_id"], item["rung"])] = item["checkpoint"]
        elif item.get("type") == "row":
            row = item["row"]
            pending.pop((row["task_id"], row["rung"]), None)
    return pending


def append_journal(handle, item: dict) -> None:
    """One line, flushed to disk before the next run starts."""
    handle.write(json.dumps(item) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def eta(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h{rem // 60:02d}m"


def ran_uncontained(row: dict) -> bool:
    """True if any code of this run was executed outside Docker (a run with no code has none)."""
    if row.get("generated_files") and not row.get("contained"):
        return True
    return any((t.get("extra") or {}).get("contained") is False for t in row.get("trace") or [])


def non_model_error(row: dict) -> bool:
    """An error that is a fault of the system or the machine rather than a result of the model.

    A named model failure (unreadable output twice) and a model call that ran past its time limit
    are results; any other exception is not."""
    error = row.get("error") or ""
    return bool(error) and "model_output_invalid" not in (row.get("failure_kinds") or []) \
        and "model call timed out" not in error


def stop_rule_tripped(rows: list[dict]) -> bool:
    """The planned stop rule: more than two of the first twelve runs failed for a non-model reason."""
    first = rows[:STOP_RULE_WINDOW]
    return len(first) >= STOP_RULE_WINDOW and sum(non_model_error(r) for r in first) > STOP_RULE_MAX_ERRORS


def sandbox_image_id() -> str:
    try:
        out = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def langgraph_version() -> str:
    if not HAVE_LANGGRAPH:
        return ""
    try:
        from importlib.metadata import version
        return version("langgraph")
    except Exception:
        return "unknown"


def preflight(a, llm, model_info: dict) -> tuple[str, dict]:
    """(problem, facts). A problem stops the evaluation before it starts; the facts go in the
    results file. Checks what an overnight run silently depends on."""
    facts: dict = {"sandbox_image_id": "", "git_dirty": git_dirty()}
    if a.require_clean_tree and facts["git_dirty"] is not False:
        return "the working tree has uncommitted changes to tracked files (--require-clean-tree)", facts
    if a.mode == "ollama":
        if model_info.get("digest") in (None, "", "unknown"):
            return (f"the model server does not answer, or does not have {model_info.get('model')}: "
                    "start Ollama and pull the model", facts)
        if a.expect_digest and not model_info["digest"].startswith(a.expect_digest):
            return (f"model digest is {model_info['digest']}, not the registered "
                    f"{a.expect_digest}", facts)
        if a.expect_ollama_version and model_info.get("ollama_version") != a.expect_ollama_version:
            return (f"Ollama is version {model_info.get('ollama_version')}, not the registered "
                    f"{a.expect_ollama_version}", facts)
    if a.mode != "mock" and not a.local_sandbox:
        if not docker_available():
            return "Docker is not running; generated code would run outside the sandbox", facts
        facts["sandbox_image_id"] = sandbox_image_id()
        if not facts["sandbox_image_id"]:
            return f"the sandbox image {IMAGE} is not built (make sandbox)", facts
    return "", facts


def machine_problem(a, llm) -> str:
    """What is missing for a run to be meaningful right now, or "" if nothing is."""
    probe = getattr(llm, "_get_json", None)
    if a.mode == "ollama" and probe is not None and probe("/api/tags") is None:
        return "the model server does not answer"
    if a.mode != "mock" and not a.local_sandbox and not docker_available():
        return "Docker does not answer"
    return ""


def run_guarded(task: dict, rung: str, a, budget: Budget, llm, sleep=time.sleep,
                scoring_checkpoint: dict | None = None, save_checkpoint=None) -> dict:
    """run_one, but a fault of the machine is waited out and the run done again, not recorded.

    Without this, an Ollama restart or a Docker hiccup at 3 a.m. turns every remaining task into a
    "failed" row in seconds, and --resume would then skip those rows as done."""
    pending = scoring_checkpoint

    def save(value):
        nonlocal pending
        pending = value
        if save_checkpoint is not None:
            save_checkpoint(value)

    for fault_n in range(1, FAULTS_PER_RUN + 1):
        problem = ""
        # On the last attempt, a server that still answers (no outage) but keeps failing this one
        # run is a result (a crash is a failed run): it is recorded.
        # Stopping would block every --resume on the same task. An outage still waits and stops.
        last_and_machine_ok = fault_n == FAULTS_PER_RUN and not machine_problem(a, llm)
        try:
            row = run_one(task, rung, a.mode, budget, a.local_sandbox, a.oracle_suite,
                          record_unreachable=last_and_machine_ok,
                          audit_directory=getattr(a, "audit_model_calls", ""),
                          scoring_checkpoint=pending, save_checkpoint=save)
        except ModelServerUnreachable as e:
            problem = f"model server unreachable ({str(e)[:100]})"
        except SandboxUnavailable as e:
            problem = f"Docker sandbox unavailable ({str(e)[:100]})"
        else:
            if a.mode != "mock" and not a.local_sandbox and ran_uncontained(row):
                problem = "code ran outside Docker"
            else:
                return row
        print(chr(10) + f"  ! {problem}; waiting up to {a.infra_wait}s for the machine "
              f"(fault {fault_n} of {FAULTS_PER_RUN} on this run)", file=sys.stderr, flush=True)
        waited = 0
        while machine_problem(a, llm) and waited < a.infra_wait:
            sleep(POLL_S)
            waited += POLL_S
        if machine_problem(a, llm):
            raise InfrastructureFault(f"{task['id']} {rung}: {problem}, and "
                                      f"{machine_problem(a, llm)} for {a.infra_wait}s")
    raise InfrastructureFault(f"{task['id']} {rung}: {problem}, {FAULTS_PER_RUN} times running")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eval.harness")
    ap.add_argument("--tasks", default="eval/tasks/fresh48.json")
    ap.add_argument("--audit-model-calls", default="", metavar="DIR",
                    help="opt in to exact request/response journals; may contain private task data")
    ap.add_argument("--rungs", nargs="+", default=["b3"], choices=list(RUNGS))
    ap.add_argument("--mode", default="mock", choices=["mock", "ollama", "api"])
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--local-sandbox", action="store_true")
    ap.add_argument("--allow-mock", action="store_true",
                    help="write a results file even though the model is a mock")
    ap.add_argument("--max-repair", type=int, default=Budget.max_repair)
    ap.add_argument("--max-replan", type=int, default=Budget.max_replan)
    ap.add_argument("--price-in", type=float, default=None,
                    help="USD per million input tokens, for an API-equivalent cost")
    ap.add_argument("--price-out", type=float, default=None,
                    help="USD per million output tokens, for an API-equivalent cost")
    ap.add_argument("--order", choices=["task", "rung", "balanced"], default="task",
                    help="task: every rung on task 1, then task 2... so drift, thermal throttling "
                         "and background load hit all rungs equally (default); rung: all of one "
                         "rung first")
    ap.add_argument("--oracle-suite", action="store_true",
                    help="DIAGNOSTIC: freeze the sealed reference suite instead of letting the Test "
                         "Author write one. Leaks the judge by design; never a reported rung")
    ap.add_argument("--resume", action="store_true",
                    help="continue a crashed or stopped run from its journal (OUT.jsonl)")
    ap.add_argument("--infra-wait", type=int, default=900,
                    help="seconds to wait for the model server or Docker to come back before a run "
                         "that hit a machine fault is done again; after that the evaluation stops "
                         "(exit 3) and --resume continues it. The faulty run is never recorded")
    ap.add_argument("--expect-digest", default="",
                    help="refuse to start unless the model's digest starts with this")
    ap.add_argument("--expect-ollama-version", default="",
                    help="refuse to start unless Ollama reports exactly this version")
    ap.add_argument("--require-clean-tree", action="store_true",
                    help="refuse to start if tracked files have uncommitted changes")
    a = ap.parse_args(argv)
    try:
        with journal_lock(Path(f"{a.out}.lock")):
            return _run_main(a)
    except JournalBusy as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return 2


def _run_main(a) -> int:
    setup_logging()
    if len(set(a.rungs)) != len(a.rungs):
        print("refusing to run duplicate rungs", file=sys.stderr)
        return 2

    # The package is installed in editable mode from one checkout, so a run started from another
    # checkout (a git worktree) can silently import the wrong code. Refuse instead.
    here, package = Path.cwd().resolve(), Path(ostracon.__file__).resolve().parent
    if here not in package.parents:
        print(f"refusing to run: ostracon was imported from {package}, not from this checkout "
              f"({here}). Start the harness from the repository root with python -m.",
              file=sys.stderr)
        return 2

    if a.mode == "mock" and not a.allow_mock:
        print("refusing to write results from mock mode. Mock numbers are not "
              "evidence of anything. Use --mode ollama, or --allow-mock to "
              "smoke-test the harness itself.", file=sys.stderr)
        return 2

    budget = Budget(max_repair=a.max_repair, max_replan=a.max_replan)
    try:
        tasks = load_tasks(a.tasks)
    except (ValueError, OSError) as error:
        print(f"refusing to run invalid task data: {error}", file=sys.stderr)
        return 2
    task_hash = hashlib.sha1(Path(a.tasks).read_bytes()).hexdigest()[:12]
    llm = get_llm(a.mode)
    model_info = llm.describe()
    problem, facts = preflight(a, llm, model_info)
    if problem:
        print(f"refusing to start: {problem}", file=sys.stderr)
        return 2

    identity = run_identity(a, budget, task_hash, model_info, facts)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    journal = Path(f"{out}.jsonl")

    rows: list[dict] = []
    resumed = False
    if journal.exists():
        if not a.resume:
            print(f"{journal} already exists. Use --resume to continue that run, or choose "
                  "another --out. It is never overwritten.", file=sys.stderr)
            return 2
        old_identity, rows = read_journal(journal)
        if old_identity != identity:
            print("refusing to resume: the journal was written by a different run (the task "
                  "set, rungs, mode, model build, budget, prices, source or execution environment differ).", file=sys.stderr)
            return 2
        resumed = True
        print(f"resuming: {len(rows)} runs already in {journal}")
    done = {(r["task_id"], r["rung"]) for r in rows}
    pending = read_scoring_checkpoints(journal) if journal.exists() else {}

    plan = schedule(tasks, a.rungs, a.order)
    todo = [(t, g) for t, g in plan if (t["id"], g) not in done]
    total = len(plan)

    if journal.exists() and journal.stat().st_size and not journal.read_bytes().endswith(b"\n"):
        with journal.open("ab") as fix:                     # a torn last line: start a fresh one
            fix.write(b"\n")

    started, session_wall = time.time(), 0.0
    with journal.open("a", encoding="utf-8") as handle:
        if not resumed:
            append_journal(handle, {"type": "identity", "identity": identity})
        for n, (task, rung) in enumerate(todo, len(done) + 1):
            print(f"  [{n}/{total}] {task['id']:<24} {rung:<3}", end="", flush=True)
            try:
                def save_checkpoint(value, task_id=task["id"], current_rung=rung):
                    append_journal(handle, {"type": "scoring_pending", "task_id": task_id,
                                            "rung": current_rung, "checkpoint": value})

                row = run_guarded(task, rung, a, budget, llm,
                                  scoring_checkpoint=pending.get((task["id"], rung)),
                                  save_checkpoint=save_checkpoint)
            except InfrastructureFault as e:
                print(chr(10) + f"stopped: {e}" + chr(10)
                      + f"{len(rows)} of {total} runs are saved in {journal}; this run was not "
                      "recorded. Fix the machine, then continue with the same command plus --resume.",
                      file=sys.stderr)
                return 3
            except QuotaExhausted as e:
                print(chr(10) + f"stopped: {e}" + chr(10)
                      + f"{len(rows)} of {total} runs are saved in {journal}. "
                      "This task was not recorded. Continue later with the same command plus --resume.",
                      file=sys.stderr)
                return 3
            row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            rows.append(row)
            append_journal(handle, {"type": "row", "row": row})
            session_wall += row["wall_s"]
            left = len(todo) - (n - len(done))
            remaining = left * session_wall / max(1, n - len(done))
            print(f"{'solved' if row['solved'] else 'failed':>7}  {row['iterations']} iters  "
                  f"{row['wall_s']}s   eta {eta(remaining)}")
            if len(rows) == STOP_RULE_WINDOW and stop_rule_tripped(rows):
                print(chr(10) + f"stopped by the planned stop rule: more than {STOP_RULE_MAX_ERRORS} of "
                      f"the first {STOP_RULE_WINDOW} runs ended in an error that is not a model "
                      f"failure. Read the errors in {journal}; fix; then --resume or start again.",
                      file=sys.stderr)
                return 3

    summary = summarise(rows, a.price_in, a.price_out)
    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": git_commit(),
        "task_set": a.tasks,
        "task_set_sha1": task_hash,
        "task_set_sha256": identity["task_set_sha256"],
        "n_tasks": len(tasks),
        "mode": a.mode,
        "model": llm.name,
        "model_info": model_info,
        "budget": budget.as_dict(),
        "prices_usd_per_mtok": {"in": a.price_in, "out": a.price_out},
        "order": a.order,
        "resumed": resumed,
        "oracle_suite": a.oracle_suite,
        "journal": str(journal),
        "session_wall_s": round(time.time() - started, 1),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "ostracon_path": str(Path(ostracon.__file__).resolve().parent),
        # which orchestration ran the graph (a failed LangGraph import silently falls back to a
        # small driver with the same routing), and what the code and sandbox were
        "engine": "langgraph" if HAVE_LANGGRAPH else "fallback-driver",
        "langgraph_version": langgraph_version(),
        "git_dirty": facts["git_dirty"],
        "sandbox_image_id": facts["sandbox_image_id"],
        "executor_protocol": RUNNER_PROTOCOL,
        "source_sha256": identity["source_sha256"],
        "installed_distributions": identity["installed_distributions"],
        "audit_model_calls": bool(a.audit_model_calls),
        "run_identity": identity,
    }

    Path(f"{out}.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    Path(f"{out}.md").write_text(
        "# Evaluation results\n\n"
        + "\n".join(f"- **{k}**: {v}" for k, v in meta.items())
        + "\n\n" + markdown_table(summary) + "\n\n" + markdown_detail(summary) + "\n", encoding="utf-8")
    print("\n" + markdown_table(summary) + "\n\n" + markdown_detail(summary))
    print(f"\nwrote {out}.json and {out}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
