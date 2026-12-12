"""Opt-in exact model-call journals, so an evaluation can be audited."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .llm import LLM, Completion


class AuditedLLM(LLM):
    """Retain full requests and responses when evaluation explicitly opts in.

    These logs can contain private task data. Client transport headers and API
    credentials are not recorded. Errors use the client's sanitized messages.
    """

    def __init__(self, inner: LLM, directory: str | Path, task_id: str, rung: str,
                 source_commit: str):
        self.inner = inner
        self.name = inner.name
        self.seed = int(getattr(inner, "seed", 42))
        self.count = 0
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"calls-{uuid.uuid4().hex}.jsonl"
        with self.path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "run", "schema_version": 1,
                                     "task_id": task_id, "rung": rung,
                                     "source_commit": source_commit,
                                     "model": inner.describe()}) + "\n")

    def describe(self) -> dict:
        return self.inner.describe()

    def _append(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**row, "time_utc": datetime.now(UTC).isoformat()},
                                     ensure_ascii=False) + "\n")

    def complete(self, system: str, user: str, **kwargs: Any) -> Completion:
        self.count += 1
        self._append({"event": "request", "call": self.count,
                      "system": system, "user": user, "options": kwargs})
        try:
            completion = self.inner.complete(system, user, **kwargs)
        except Exception as error:
            self._append({"event": "error", "call": self.count,
                          "type": type(error).__name__, "message": str(error)})
            raise
        self._append({"event": "completion", "call": self.count,
                      "completion": asdict(completion)})
        return completion
