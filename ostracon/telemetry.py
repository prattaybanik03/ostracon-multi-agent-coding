"""One trace row per node: the record the evaluation is computed from.

If a decision is not written here it did not happen, as far as the evaluation
is concerned. Latency, tokens and the routing choice land in the same row so the
evaluation harness never has to reconstruct a run.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceRow:
    n: int
    node: str
    event: str
    detail: str = ""
    t: float = 0.0
    latency_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    """One routing choice: where the run went next, and how that was decided.

    Kept apart from the rows so a decision never inflates the node count; ``after``
    is the number of the row it followed.
    """
    after: int
    src: str
    to: str
    rule: str
    why: str
    evidence: dict[str, Any] = field(default_factory=dict)


class Trace:
    def __init__(self, task_id: str = "adhoc", rung: str = "b3",
                 on_row: Callable[..., Any] | None = None,
                 on_decision: Callable[..., Any] | None = None) -> None:
        self.task_id = task_id
        self.rung = rung
        self.rows: list[TraceRow] = []
        self.decisions: list[Decision] = []
        # the code after each node that changed it; read by the harness, never by an agent
        self.snapshots: list[dict] = []
        self.t0 = time.time()
        # the UI passes callbacks here so progress is visible while a run is
        # still going. Nothing else in the system knows the UI exists.
        self.on_row = on_row
        self.on_decision = on_decision

    def add(self, node: str, event: str, detail: str = "", **kw: Any) -> TraceRow:
        row = TraceRow(
            n=len(self.rows) + 1,
            node=node,
            event=event,
            detail=detail,
            t=round(time.time() - self.t0, 3),
            **kw,
        )
        self.rows.append(row)
        if self.on_row:
            try:
                self.on_row(row)
            except Exception:
                pass  # a broken display must never kill a run
        return row

    def decide(self, src: str, to: str, rule: str, why: str, **evidence: Any) -> Decision:
        d = Decision(after=len(self.rows), src=src, to=to, rule=rule, why=why, evidence=evidence)
        self.decisions.append(d)
        if self.on_decision:
            try:
                self.on_decision(d)
            except Exception:
                pass  # a broken display must never kill a run
        return d

    @property
    def tokens(self) -> int:
        return sum(r.tokens_in + r.tokens_out for r in self.rows)

    @property
    def wall_s(self) -> float:
        return round(time.time() - self.t0, 2)

    def count(self, node: str) -> int:
        return sum(1 for r in self.rows if r.node == node)

    def to_list(self) -> list[dict]:
        return [asdict(r) for r in self.rows]

    def decisions_list(self) -> list[dict]:
        return [asdict(d) for d in self.decisions]

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "task_id": self.task_id,
            "rung": self.rung,
            "wall_s": self.wall_s,
            "tokens": self.tokens,
            "rows": self.to_list(),
            "decisions": self.decisions_list(),
        }, indent=2))
        return p

    def render(self, explain: bool = False) -> str:
        """One line per row. With explain=True, each routing decision is printed
        under the step it followed, with the rule that fired and why."""
        lines = []
        for r in self.rows:
            lines.append(f"[{r.n:02d}] {r.node:<11} {r.event:<24} {r.detail}")
            if explain:
                for d in self.decisions:
                    if d.after == r.n:
                        lines.append(f"     => {d.src} -> {d.to}  [{d.rule}]  {d.why}")
        return "\n".join(lines)
