"""A long evaluation survives a crash: results are journalled, resumable and interleaved."""
import json

import pytest

import eval.harness as harness
from eval.harness import main, read_journal

TASKS = {"tasks": [
    {"id": f"t{i}", "tier": "simple", "prompt": "a tool",
     "reference_tests": "def test_ok():\n    assert True\n"} for i in (1, 2, 3)]}


@pytest.fixture
def paths(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(TASKS))
    return tasks, tmp_path / "res"


def go(tasks, out, *extra):
    return main(["--tasks", str(tasks), "--rungs", "b2", "b3", "--mode", "mock", "--allow-mock",
                 "--local-sandbox", "--out", str(out), *extra])


def journal_rows(out):
    return read_journal(out.with_name(out.name + ".jsonl"))[1]


def test_every_run_is_journalled_as_it_finishes(paths):
    tasks, out = paths
    assert go(tasks, out) == 0
    identity, rows = read_journal(out.with_name("res.jsonl"))
    assert identity["rungs"] == ["b2", "b3"] and len(rows) == 6
    assert all("finished_at" in r for r in rows)


def test_runs_are_interleaved_task_by_task_by_default(paths):
    tasks, out = paths
    go(tasks, out)
    assert [(r["task_id"], r["rung"]) for r in journal_rows(out)] == [
        ("t1", "b2"), ("t1", "b3"), ("t2", "b2"), ("t2", "b3"), ("t3", "b2"), ("t3", "b3")]


def test_rung_order_is_still_available(paths):
    tasks, out = paths
    go(tasks, out, "--order", "rung")
    assert [(r["task_id"], r["rung"]) for r in journal_rows(out)][:3] == [
        ("t1", "b2"), ("t2", "b2"), ("t3", "b2")]


def test_a_crash_loses_only_the_run_in_progress_and_resume_finishes_the_rest(paths, monkeypatch):
    tasks, out = paths
    real, calls = harness.run_one, []

    def dies_on_the_fourth(task, rung, *a, **k):
        calls.append((task["id"], rung))
        if len(calls) == 4:
            raise KeyboardInterrupt            # the machine goes to sleep, power fails, ctrl-c
        return real(task, rung, *a, **k)

    monkeypatch.setattr(harness, "run_one", dies_on_the_fourth)
    with pytest.raises(KeyboardInterrupt):
        go(tasks, out)
    assert len(journal_rows(out)) == 3         # three finished runs survived on disk
    assert not out.with_name("res.json").exists()   # no final summary yet

    resumed_calls = []

    def counting(task, rung, *a, **k):
        resumed_calls.append((task["id"], rung))
        return real(task, rung, *a, **k)

    monkeypatch.setattr(harness, "run_one", counting)
    assert go(tasks, out, "--resume") == 0
    assert resumed_calls == [("t2", "b3"), ("t3", "b2"), ("t3", "b3")]   # never redoes finished work
    final = json.loads(out.with_name("res.json").read_text())
    assert len(final["rows"]) == 6 and final["meta"]["resumed"] is True
    assert {(r["task_id"], r["rung"]) for r in final["rows"]} == {
        (t, g) for t in ("t1", "t2", "t3") for g in ("b2", "b3")}


def test_an_existing_journal_is_never_overwritten_without_resume(paths, capsys):
    tasks, out = paths
    go(tasks, out)
    before = out.with_name("res.jsonl").read_text()
    assert go(tasks, out) == 2
    assert "already exists" in capsys.readouterr().err
    assert out.with_name("res.jsonl").read_text() == before


def test_resume_is_refused_for_a_different_run(paths, capsys, tmp_path):
    tasks, out = paths
    go(tasks, out)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"tasks": TASKS["tasks"][:2]}))      # a different task set
    assert go(other, out, "--resume") == 2
    assert "different run" in capsys.readouterr().err
    assert main(["--tasks", str(tasks), "--rungs", "b3", "--mode", "mock", "--allow-mock",
                 "--local-sandbox", "--out", str(out), "--resume"]) == 2     # different rungs


@pytest.mark.parametrize("field", ["git_commit", "source_fingerprint", "langgraph_version"])
def test_resume_refuses_changed_source_or_engine(paths, capsys, monkeypatch, field):
    tasks, out = paths
    assert go(tasks, out) == 0
    monkeypatch.setattr(harness, field, lambda: "different-version")
    assert go(tasks, out, "--resume") == 2
    assert "different run" in capsys.readouterr().err


def test_resume_refuses_changed_sandbox_image(paths, capsys, monkeypatch):
    tasks, out = paths
    original = harness.preflight

    def preflight(*args):
        problem, facts = original(*args)
        return problem, {**facts, "sandbox_image_id": "first-image"}

    monkeypatch.setattr(harness, "preflight", preflight)
    assert go(tasks, out) == 0
    monkeypatch.setattr(harness, "preflight", lambda *args: ("", {
        "git_dirty": False, "sandbox_image_id": "changed-image"}))
    assert go(tasks, out, "--resume") == 2
    assert "different run" in capsys.readouterr().err


def test_resume_cannot_silently_enable_or_disable_exact_call_auditing(paths, capsys, tmp_path):
    tasks, out = paths
    assert go(tasks, out) == 0
    assert go(tasks, out, "--resume", "--audit-model-calls", str(tmp_path / "calls")) == 2
    assert "different run" in capsys.readouterr().err


def test_a_torn_last_line_is_skipped_and_that_run_is_redone(paths):
    tasks, out = paths
    go(tasks, out)
    journal = out.with_name("res.jsonl")
    lines = journal.read_text().splitlines()
    journal.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:40])    # last row torn mid-write
    assert len(read_journal(journal)[1]) == 5
    assert go(tasks, out, "--resume") == 0
    assert len(json.loads(out.with_name("res.json").read_text())["rows"]) == 6


def test_running_out_of_provider_quota_stops_cleanly_and_resume_continues(paths, monkeypatch):
    from ostracon.llm import QuotaExhausted
    tasks, out = paths
    real, calls = harness.run_one, []

    def quota_after_two(task, rung, *a, **k):
        calls.append((task["id"], rung))
        if len(calls) == 3:
            raise QuotaExhausted("hosted model refused further calls (HTTP 402)")
        return real(task, rung, *a, **k)

    monkeypatch.setattr(harness, "run_one", quota_after_two)
    assert go(tasks, out) == 3
    assert len(journal_rows(out)) == 2                    # the refused run is not a failed run
    assert not out.with_name("res.json").exists()         # no half results file
    monkeypatch.setattr(harness, "run_one", real)
    assert go(tasks, out, "--resume") == 0
    assert len(journal_rows(out)) == 6
