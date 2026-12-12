"""Exact opt-in records preserve failed/truncated calls without altering sampling."""
import json

import pytest

from ostracon.llm import LLM, Completion
from ostracon.model_audit import AuditedLLM


class Provider(LLM):
    name = "test-provider"
    seed = 142
    secret_key = "private-transport-value"

    def __init__(self):
        self.seen = []

    def describe(self):
        return {"model": self.name, "seed": self.seed}

    def complete(self, system, user, **kwargs):
        self.seen.append((system, user, kwargs))
        return Completion("é" * 5000, tokens_in=10, tokens_out=100, finish="length")


def test_full_inputs_outputs_and_sampling_are_preserved(tmp_path):
    provider = Provider()
    model = AuditedLLM(provider, tmp_path, "task", "b3", "revision")
    result = model.complete("original system", "original request", role="testauthor", seed=1144, temperature=0.5)
    assert model.seed == 142 and result.finish == "length"
    assert provider.seen == [("original system", "original request", {
        "role": "testauthor", "seed": 1144, "temperature": 0.5})]
    rows = [json.loads(line) for line in model.path.read_text(encoding="utf-8").splitlines()]
    assert [row["event"] for row in rows] == ["run", "request", "completion"]
    assert rows[-1]["completion"]["text"] == "é" * 5000
    assert rows[-1]["completion"]["finish"] == "length"
    assert provider.secret_key not in model.path.read_text(encoding="utf-8")


def test_request_survives_provider_failure(tmp_path):
    class Broken(Provider):
        def complete(self, system, user, **kwargs):
            raise RuntimeError("server unavailable")

    model = AuditedLLM(Broken(), tmp_path, "task", "b2", "revision")
    with pytest.raises(RuntimeError, match="server unavailable"):
        model.complete("s", "u")
    rows = [json.loads(line) for line in model.path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["run", "request", "error"]
    assert rows[-1]["call"] == 1


def test_new_attempts_create_separate_files_and_task_ids_cannot_escape(tmp_path):
    first = AuditedLLM(Provider(), tmp_path, "../untrusted/id", "b3", "revision")
    second = AuditedLLM(Provider(), tmp_path, "../untrusted/id", "b3", "revision")
    assert first.path != second.path
    assert first.path.parent == second.path.parent == tmp_path


def test_audit_write_failure_stops_before_generation(tmp_path, monkeypatch):
    from pathlib import Path
    provider = Provider()
    model = AuditedLLM(provider, tmp_path, "task", "b3", "revision")
    original = Path.open

    def fail_append(path, mode="r", **kwargs):
        if path == model.path and mode == "a":
            raise OSError("audit disk unavailable")
        return original(path, mode, **kwargs)

    monkeypatch.setattr(Path, "open", fail_append)
    with pytest.raises(OSError, match="audit disk"):
        model.complete("s", "u")
    assert provider.seen == []
