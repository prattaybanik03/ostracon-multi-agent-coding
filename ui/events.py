"""One record format for every run the UI shows.

The UI shows a log of the system's thinking and of how each decision was reached. Every run, live
or recorded, is adapted to the same two records:

    Event       one thing that happened: what a model said or reasoned (thinking), what it did
                (action), what it saw back (observation), why the run went where it went
                (decision), or a line of the system's own log (log)
    RunSummary  the outcome of one run: status, the stated reason, metrics, the code it
                produced, every event and every log line

so the same Timeline, Thinking, Decisions, Result and Logs views work for every run, and a saved run
can be reopened later exactly as it was shown.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KINDS = ("thinking", "action", "observation", "decision", "log")


@dataclass
class Event:
    step: int
    actor: str          # a node name (planner, developer, ...)
    kind: str           # one of KINDS
    title: str
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    t: float = 0.0      # seconds since the run started


@dataclass
class RunSummary:
    system: str                     # "ostracon"
    label: str                      # e.g. "Ostracon b3 (full system)"
    request: str
    status: str                     # shipped | unverified | failed | clarify | error
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    tests: dict[str, str] = field(default_factory=dict)
    answer: str = ""
    events: list[Event] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    clarification_questions: list[str] = field(default_factory=list)
    settings: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    started: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSummary:
        data = dict(data)
        data["events"] = [Event(**e) for e in data.get("events", [])]
        return cls(**data)

    def by_kind(self, kind: str) -> list[Event]:
        return [e for e in self.events if e.kind == kind]


def save_run(summary: RunSummary, folder: Path) -> Path:
    """Write the run as one JSON file; the name sorts by time and says which system ran."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = folder / f"{stamp}_{summary.system}.json"
    for n in range(2, 1000):            # two runs in the same second must not share a file
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(summary.to_dict(), indent=2, default=str))
            return path
        except FileExistsError:
            path = folder / f"{stamp}_{summary.system}-{n}.json"
    raise FileExistsError(f"no free file name for {stamp}_{summary.system}")


def load_run(path: Path) -> RunSummary:
    return RunSummary.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def list_runs(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.json"), reverse=True) if folder.exists() else []
