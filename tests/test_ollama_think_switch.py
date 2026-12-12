"""OSTRACON_THINK=false asks Ollama for the non-thinking mode; unset, the request is unchanged."""
from __future__ import annotations

import io
import json

import ostracon.llm as llm_module


def _capture(monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout=None):
        if isinstance(req, str):            # the tags/version look-ups made by describe()
            return io.BytesIO(b"{}")
        sent["payload"] = json.loads(req.data)
        return io.BytesIO(json.dumps({"message": {"content": "ok"}, "done_reason": "stop"}).encode())

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    return sent


def test_unset_leaves_the_request_unchanged(monkeypatch):
    monkeypatch.delenv("OSTRACON_THINK", raising=False)
    sent = _capture(monkeypatch)
    model = llm_module.OllamaLLM(model="m")
    model.complete("s", "u")
    assert "think" not in sent["payload"]
    assert "think" not in model.describe() or model.describe().get("think") is None


def test_false_turns_thinking_off_and_is_recorded(monkeypatch):
    monkeypatch.setenv("OSTRACON_THINK", "false")
    sent = _capture(monkeypatch)
    model = llm_module.OllamaLLM(model="m")
    model.complete("s", "u")
    assert sent["payload"]["think"] is False
    assert model.describe()["think"] is False
