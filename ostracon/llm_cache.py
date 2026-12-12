"""A content-addressed cache for model calls, for development runs.

Off unless `OSTRACON_LLM_CACHE` names a directory. Temperature 0 with a fixed seed does not guarantee
identical replies, but a repeated prompt often gets the same reply, so during development a repeated call can be answered from
disk: changing the Developer's prompt then re-runs only the Developer onwards, not the Planner and
the Test Author in front of it.

The key covers everything that can change a reply: the model's own description (name, digest,
sampling settings, context window), both prompts and every keyword the caller passes (seed, role).
Only a reply the model finished is stored; one cut off at the output cap is not.

A cached call costs no time, so latency and wall-clock figures from a run that used the cache are not
measurements. The model description records that the cache was on, so such a results file says so.
Never use it for a reported run.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .llm import LLM, Completion

log = logging.getLogger("ostracon.llm_cache")


class CachingLLM(LLM):
    def __init__(self, inner: LLM, directory: str | Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._model_id: str | None = None

    def describe(self) -> dict[str, Any]:
        return {**self.inner.describe(), "cache": {"enabled": True, "directory": str(self.directory)}}

    def key(self, system: str, user: str, **kw: Any) -> str:
        if self._model_id is None:                       # described once: it may ask the server
            self._model_id = json.dumps(self.inner.describe(), sort_keys=True, default=repr)
        payload = json.dumps({"model": self._model_id, "system": system, "user": user, "params": kw},
                             sort_keys=True, default=repr)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(self, system: str, user: str, **kw: Any) -> Completion:
        path = self.directory / f"{self.key(system, user, **kw)}.json"
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            reply = Completion(**{**stored, "latency_ms": 0})
            self.hits += 1
            log.info("llm cache hit %s role=%s", path.stem[:12], kw.get("role", "-"))
            return reply
        except (OSError, ValueError, TypeError):
            pass                                          # missing, unreadable or malformed: ask the model
        reply = self.inner.complete(system, user, **kw)
        self.misses += 1
        if reply.finish in ("", "stop"):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(reply)), encoding="utf-8")
            os.replace(tmp, path)
        return reply

