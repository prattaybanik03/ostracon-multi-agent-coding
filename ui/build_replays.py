"""Turn runs saved by the evaluation harness into console records (ui/examples/*.json).

When no model server is reachable, the console offers recorded runs. This script
builds them from the final run (14B, 48 fresh tasks) with no model call: each harness row
already holds the trace rows and routing decisions the console draws, plus the sealed-suite result.

    python -m ui.build_replays --results eval/results/final_fresh48.json \
        --tasks eval/tasks/fresh48.json --out ui/examples

The records say they are recorded (settings.mode == "recorded"), name the model and the run
they came from, and show the sealed-suite result next to the run's own verdict, so a visitor sees
both what the system claimed and what was true.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from ui.events import RunSummary
from ui.systems.ostracon_system import decision_event, row_events

# (task, rung, a note shown with the result). The notes say what the run is an example of.
SELECTION = [
    ("min-coins", "b0", "One model call. It shipped code that fails the sealed tests."),
    ("min-coins", "b2", "Five nodes, no loops. Its own tests failed (6 of 8 passed), so the "
                    "Reviewer rejected it."),
    ("min-coins", "b3", "Passes all eight sealed tests after one repair. A later review found it also "
                        "accepts input such as \"+6\", which the task forbids; the sealed tests do "
                        "not check that, so \"solved\" here means \"passed the sealed tests\"."),
    ("cut-fields", "b3", "Two replans, none helped: the run halted on a repeated failure."),
    ("free-slots", "b3", "Shipped after one replan, but 2 of its 10 sealed tests fail: here the "
                         "system's \"shipped\" label was wrong."),
    ("schedule-conflicts", "b2", "No usable test suite could be frozen, so the code is labelled "
                                 "unverified."),
    ("repeat-text", "b3", "A simple task, solved."),
    ("range-expand", "b0", "One model call solved this task. B2 and B3 shipped code that fails one "
                           "sealed test, so here the single call did better."),
]
STATUS = {"shipped": "shipped", "unverified": "unverified", "rejected": "failed"}


def build(row: dict, task: dict, note: str, meta: dict, source: str) -> RunSummary:
    events = []
    last_t = 0.0
    for raw in row["trace"]:
        events += row_events(SimpleNamespace(
            n=raw["n"], node=raw["node"], event=raw["event"], detail=raw.get("detail", ""),
            t=raw.get("t", 0.0), latency_ms=raw.get("latency_ms"), tokens_in=raw.get("tokens_in"),
            tokens_out=raw.get("tokens_out"), extra=raw.get("extra") or {}))
        last_t = raw.get("t", last_t)
    for d in row["decisions"]:
        events.append(decision_event(SimpleNamespace(**{"evidence": None, **d}), last_t))
    events.sort(key=lambda e: (e.step, e.t))
    verdict = row["self_reported_verdict"]
    truth = f"{row['ref_passed']}/{row['ref_total']}"
    solved = "solved" if row["solved"] else "not solved"
    model = meta["model_info"]["model"] if "model_info" in meta else meta.get("model", "")
    return RunSummary(
        system="ostracon", label=f"Ostracon {row['rung']} · recorded final run ({model})",
        request=task["prompt"], status=STATUS.get(verdict, "failed"),
        reason=row.get("halt_reason") or verdict,
        metrics={"Nodes": row["nodes"], "Repairs": row["iterations"], "Replans": row["replans"],
                 "Wall time": f"{row['wall_s']}s", "Tokens": row["tokens"],
                 "Sealed tests passed": f"{truth} ({solved})"},
        files={p: c for p, c in (row.get("generated_files") or {}).items()},
        tests={"tests/test_frozen.py": row["frozen_suite"]} if row.get("frozen_suite") else {},
        answer=f"**Task:** `{row['task_id']}` ({row['tier']}). **System verdict:** {verdict}. "
               f"**Sealed reference tests:** {truth}, {solved}.\n\n{note}",
        events=events, logs=[],
        settings={"rung": row["rung"], "mode": "recorded", "model": model, "source": source,
                  "task": row["task_id"], "seed": 42},
        raw={"rows": row["trace"], "decisions": row["decisions"], "contained": row.get("contained")},
        started=str(row.get("finished_at", "")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", default="ui/examples")
    args = ap.parse_args()
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in (tasks["tasks"] if isinstance(tasks, dict) else tasks)}
    rows = {(r["task_id"], r["rung"]): r for r in results["rows"]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = f"fresh48 final run, commit {str(results['meta'].get('commit', ''))[:7]}"
    for i, (task, rung, note) in enumerate(SELECTION):
        run = build(rows[(task, rung)], tasks[task], note, results["meta"], source)
        target = out / f"final14b-{i + 1:02d}-{task}-{rung}.json"
        target.write_text(json.dumps(run.to_dict(), indent=2, default=str), encoding="utf-8")
        print("wrote", target.name, run.status, run.metrics["Sealed tests passed"])


if __name__ == "__main__":
    main()
