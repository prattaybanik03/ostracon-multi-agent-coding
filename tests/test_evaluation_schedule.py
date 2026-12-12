"""A final comparison executes each pair once with balanced order."""
import json
from collections import Counter

import pytest

from eval.harness import load_tasks, main, schedule


def test_balanced_order_rotates_rungs_and_preserves_every_pair():
    tasks = [{"id": str(i)} for i in range(24)]
    rungs = ["b0", "b2", "b3"]
    plan = schedule(tasks, rungs, "balanced")
    assert len(plan) == len({(task["id"], rung) for task, rung in plan}) == 72
    for position in range(3):
        assert Counter(rung for index, (_, rung) in enumerate(plan) if index % 3 == position) == {
            "b0": 8, "b2": 8, "b3": 8}
    assert [rung for _, rung in plan[:6]] == ["b0", "b2", "b3", "b2", "b3", "b0"]


def test_historical_orders_stay_available():
    tasks = [{"id": "a"}, {"id": "b"}]
    assert [(t["id"], r) for t, r in schedule(tasks, ["b0", "b3"], "task")] == [
        ("a", "b0"), ("a", "b3"), ("b", "b0"), ("b", "b3")]
    assert [(t["id"], r) for t, r in schedule(tasks, ["b0", "b3"], "rung")] == [
        ("a", "b0"), ("b", "b0"), ("a", "b3"), ("b", "b3")]


def test_duplicate_task_ids_are_not_silently_double_counted(tmp_path):
    path = tmp_path / "tasks.json"
    row = {"id": "same", "tier": "simple", "prompt": "x", "reference_tests": "x"}
    path.write_text(json.dumps({"tasks": [row, row]}))
    with pytest.raises(ValueError, match="unique"):
        load_tasks(str(path))
    path.write_text('{"tasks": []}')
    with pytest.raises(ValueError, match="nonempty"):
        load_tasks(str(path))


def test_duplicate_rungs_stop_before_starting_a_model(monkeypatch, capsys):
    import eval.harness as harness
    monkeypatch.setattr(harness, "get_llm", lambda *args: pytest.fail("model should not start"))
    assert main(["--rungs", "b0", "b0", "--mode", "mock", "--allow-mock"]) == 2
    assert "duplicate rungs" in capsys.readouterr().err
