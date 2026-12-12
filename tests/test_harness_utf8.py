"""Evaluation contracts must not depend on Windows' legacy default code page."""
import json
from pathlib import Path

from eval.harness import load_tasks


def test_utf8_task_contract_survives_a_non_utf8_default_locale(tmp_path, monkeypatch):
    contract = {"id": "unicode", "tier": "edge", "prompt": "Count café and e\u0301 exactly.",
                "reference_tests": "def test_unicode():\n    assert '你好'\n"}
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps({"tasks": [contract]}, ensure_ascii=False), encoding="utf-8")
    original = Path.read_text

    def legacy_default(path, encoding=None, errors=None):
        return original(path, encoding=encoding or "cp1252", errors=errors)

    monkeypatch.setattr(Path, "read_text", legacy_default)
    assert load_tasks(str(path)) == [contract]
