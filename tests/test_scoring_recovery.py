import json
from types import SimpleNamespace

from eval import harness
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.sandbox import RunOutcome, SandboxUnavailable
from ostracon.state import FailureReport


def test_scoring_outage_reuses_completed_generation(monkeypatch):
    calls = {"generation": 0, "score": 0}

    class App:
        def invoke(self, state, config):
            calls["generation"] += 1
            return {**state, "files": {"tool/__main__.py": "print(1)"}, "verdict": "accept"}

    def score(*args, **kwargs):
        calls["score"] += 1
        if calls["score"] == 1:
            raise SandboxUnavailable("transient outage")
        return RunOutcome(FailureReport(passed=1, total=1), True, "")

    monkeypatch.setattr(harness, "build", lambda *args: App())
    monkeypatch.setattr(harness, "run_tests", score)
    monkeypatch.setattr(harness, "machine_problem", lambda *args: "")
    args = SimpleNamespace(mode="mock", local_sandbox=False, oracle_suite=False,
                           infra_wait=0, audit_model_calls="")
    task = {"id": "t", "tier": "simple", "prompt": "x", "reference_tests": "x"}
    checkpoints = []
    row = harness.run_guarded(task, "b0", args, Budget(), None,
                              save_checkpoint=checkpoints.append)
    assert calls == {"generation": 1, "score": 2}
    assert row["solved"] and len(checkpoints) == 1


def test_scoring_checkpoint_survives_journal_reload_and_clears_after_row(tmp_path):
    path = tmp_path / "run.jsonl"
    events = [{"type": "identity", "identity": {}},
              {"type": "scoring_pending", "task_id": "t", "rung": "b3",
               "checkpoint": {"final": {"files": {"tool/__main__.py": "x"}}}}]
    path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    pending = harness.read_scoring_checkpoints(path)
    assert pending[("t", "b3")]["final"]["files"]["tool/__main__.py"] == "x"
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n" + json.dumps({"type": "row", "row": {"task_id": "t", "rung": "b3"}}))
    assert harness.read_scoring_checkpoints(path) == {}


def test_reloaded_scoring_checkpoint_does_not_invoke_graph(monkeypatch):
    class App:
        def invoke(self, *args, **kwargs):
            raise AssertionError("generation must not run after a scoring checkpoint")

    monkeypatch.setattr(harness, "build", lambda *args: App())
    monkeypatch.setattr(harness, "run_tests", lambda *args, **kwargs:
                        RunOutcome(FailureReport(passed=1, total=1), True, ""))
    checkpoint = {"final": {"files": {"tool/__main__.py": "print(1)"}, "verdict": "accept"},
                  "error": "", "failure_kind": "", "failure_reason": "", "wall": 1.0,
                  "trace": [], "snapshots": [], "audit_path": "old-call-log"}
    task = {"id": "t", "tier": "simple", "prompt": "x", "reference_tests": "x"}
    row = harness.run_one(task, "b0", "mock", Budget(), False, scoring_checkpoint=checkpoint)
    assert row["solved"] and row["model_call_audit"] == "old-call-log"


def test_harness_resume_scores_saved_generation_without_reinvoking_graph(tmp_path, monkeypatch):
    calls = {"generation": 0, "outage": True}

    class App:
        def invoke(self, state, config):
            calls["generation"] += 1
            return {**state, "files": {"tool/__main__.py": "print(1)"}, "verdict": "accept"}

    def score(*args, **kwargs):
        if calls["outage"]:
            raise SandboxUnavailable("Docker down")
        return RunOutcome(FailureReport(passed=1, total=1), True, "")

    monkeypatch.setattr(harness, "build", lambda *args: App())
    monkeypatch.setattr(harness, "run_tests", score)
    monkeypatch.setattr(harness, "machine_problem", lambda *args: "")
    monkeypatch.setattr(harness, "FAULTS_PER_RUN", 1)
    taskfile = tmp_path / "tasks.json"
    taskfile.write_text(json.dumps({"tasks": [{"id": "t", "tier": "simple", "prompt": "x",
                                              "reference_tests": "def test_x(): assert True"}]}),
                        encoding="utf-8")
    out = tmp_path / "run"
    args = ["--tasks", str(taskfile), "--rungs", "b0", "--mode", "mock", "--allow-mock",
            "--infra-wait", "0", "--out", str(out)]
    assert harness.main(args) == 3
    assert calls["generation"] == 1
    assert ("t", "b0") in harness.read_scoring_checkpoints(out.with_suffix(".jsonl"))
    calls["outage"] = False
    assert harness.main([*args, "--resume"]) == 0
    assert calls["generation"] == 1
    assert harness.read_scoring_checkpoints(out.with_suffix(".jsonl")) == {}
