"""An unattended evaluation must stop, wait or refuse when the machine fails, never record it as a result."""
import json

import pytest

import eval.harness as harness
from eval.harness import (
    main,
    non_model_error,
    ran_uncontained,
    read_journal,
    stop_rule_tripped,
    summarise,
)
from ostracon.llm import Completion, ModelServerUnreachable

TASKS = {"tasks": [{"id": "t1", "tier": "simple", "prompt": "a tool",
                    "reference_tests": "def test_ok():\n    assert True\n"}]}
REPLY = "<<<FILE tool/__main__.py>>>\nprint(1)\n<<<END>>>"


class FakeServer:
    """Stands in for Ollama: fails its first `down_for` calls the way a dead server does."""
    name = "fake"

    def __init__(self, down_for=0, digest="abc123", version="0.40.4", up=True):
        self.down_for, self.calls, self.digest, self.version, self.up = down_for, 0, digest, version, up

    def describe(self):
        return {"model": "fake", "digest": self.digest, "ollama_version": self.version}

    def _get_json(self, path, timeout=5.0):
        return {} if self.up else None

    def complete(self, system, user, **kw):
        self.calls += 1
        if self.calls <= self.down_for:
            raise ModelServerUnreachable("Ollama unreachable at http://localhost:11434")
        return Completion(text=REPLY, tokens_in=1, tokens_out=1, latency_ms=1, model="fake")


@pytest.fixture
def run(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(TASKS))
    out = tmp_path / "res"

    def go(server, *extra, mode="ollama"):
        monkeypatch.setattr(harness, "get_llm", lambda m: server)
        code = main(["--tasks", str(tasks), "--rungs", "b0", "--mode", mode, "--local-sandbox",
                     "--out", str(out), *extra])
        journal = out.with_name("res.jsonl")
        return code, (read_journal(journal)[1] if journal.exists() else [])
    return go


def test_a_dead_model_server_stops_the_evaluation_and_records_nothing(run):
    code, rows = run(FakeServer(down_for=99, up=False), "--infra-wait", "0")
    assert code == 3 and rows == []


def test_a_server_that_comes_back_gets_the_run_done_again_not_recorded_as_failed(run):
    server = FakeServer(down_for=1)
    code, rows = run(server, "--infra-wait", "0")
    assert code == 0 and len(rows) == 1 and rows[0]["solved"] and not rows[0]["error"]
    assert server.calls == 2


def test_a_server_that_answers_but_keeps_failing_one_run_records_it_as_a_failed_run(run):
    """Not an outage: stopping would make every --resume hit the same task again. Retried twice, then
    recorded as a failed run with its error, because a crash is a failed run."""
    server = FakeServer(down_for=99, up=True)
    code, rows = run(server, "--infra-wait", "0")
    assert code == 0 and len(rows) == 1 and not rows[0]["solved"]
    assert rows[0]["error"].startswith("ModelServerUnreachable") and server.calls == 3


def test_it_refuses_to_start_without_the_model(run):
    code, rows = run(FakeServer(digest="unknown"))
    assert code == 2 and rows == []


def test_it_refuses_to_start_on_an_unregistered_model_build(run):
    assert run(FakeServer(digest="abc123"), "--expect-digest", "ffff")[0] == 2
    assert run(FakeServer(version="0.41.0"), "--expect-ollama-version", "0.40.4")[0] == 2
    assert run(FakeServer(), "--expect-digest", "abc", "--expect-ollama-version", "0.40.4")[0] == 0


def test_it_refuses_to_start_when_docker_is_down_and_the_local_sandbox_was_not_asked_for(
        tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(TASKS))
    monkeypatch.setattr(harness, "get_llm", lambda m: FakeServer())
    monkeypatch.setattr(harness, "docker_available", lambda: False)
    code = main(["--tasks", str(tasks), "--rungs", "b0", "--mode", "ollama",
                 "--out", str(tmp_path / "res")])
    assert code == 2 and not (tmp_path / "res.jsonl").exists()


def test_a_run_whose_code_left_docker_is_not_recorded(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(TASKS))
    monkeypatch.setattr(harness, "get_llm", lambda m: FakeServer())
    state = {"docker": True}
    monkeypatch.setattr(harness, "docker_available", lambda: state["docker"])
    monkeypatch.setattr(harness, "sandbox_image_id", lambda: "sha256:x")

    def run_one(*a, **k):
        state["docker"] = False                  # Docker dies during the run
        return {"task_id": "t1", "rung": "b0", "tier": "simple", "solved": False,
                "generated_files": {"tool/__main__.py": "x"}, "contained": False, "trace": []}
    monkeypatch.setattr(harness, "run_one", run_one)
    out = tmp_path / "res"
    code = main(["--tasks", str(tasks), "--rungs", "b0", "--mode", "ollama", "--out", str(out),
                 "--infra-wait", "0"])
    assert code == 3 and read_journal(out.with_name("res.jsonl"))[1] == []


def test_the_results_say_which_engine_ran_and_on_what(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps(TASKS))
    out = tmp_path / "res"
    assert main(["--tasks", str(tasks), "--rungs", "b3", "--mode", "mock", "--allow-mock",
                 "--local-sandbox", "--out", str(out)]) == 0
    meta = json.loads(out.with_name("res.json").read_text())["meta"]
    assert meta["engine"] in ("langgraph", "fallback-driver")
    assert "langgraph_version" in meta and "git_dirty" in meta and "sandbox_image_id" in meta


def test_ran_uncontained_ignores_a_run_that_wrote_no_code_and_catches_any_uncontained_step():
    assert not ran_uncontained({"generated_files": {}, "contained": False, "trace": []})
    assert ran_uncontained({"generated_files": {"a": "b"}, "contained": False, "trace": []})
    assert not ran_uncontained({"generated_files": {"a": "b"}, "contained": True, "trace": []})
    assert ran_uncontained({"generated_files": {}, "contained": False,
                            "trace": [{"extra": {"contained": False}}]})
    assert not ran_uncontained({"generated_files": {"a": "b"}, "contained": True,
                                "trace": [{"extra": {"contained": None}}, {"extra": None}]})


def test_the_uncontained_count_no_longer_counts_runs_with_no_code():
    base = {"tier": "simple", "solved": False, "ref_passed": 0, "ref_total": 0, "iterations": 0,
            "replans": 0, "wall_s": 1, "tokens": 0, "self_reported_verdict": "", "halt_reason": "x",
            "trace": []}
    rows = [{**base, "rung": "b3", "contained": False, "generated_files": {}},
            {**base, "rung": "b3", "contained": False, "generated_files": {"a": "b"}},
            {**base, "rung": "b3", "contained": True, "generated_files": {"a": "b"}}]
    assert summarise(rows)["b3"]["uncontained_runs"] == 1


def test_the_stop_rule_counts_only_errors_that_are_not_model_failures():
    crash = {"error": "KeyError: 'x'", "failure_kinds": []}
    named = {"error": "ModelOutputError: ...", "failure_kinds": ["model_output_invalid"]}
    slow = {"error": "RuntimeError: model call timed out after 600s (role developer)",
            "failure_kinds": []}
    clean = {"error": "", "failure_kinds": []}
    assert non_model_error(crash) and not non_model_error(named)
    assert not non_model_error(slow) and not non_model_error(clean)
    assert stop_rule_tripped([crash] * 3 + [clean] * 9)
    assert not stop_rule_tripped([crash] * 2 + [clean] * 10)
    assert not stop_rule_tripped([named, slow] * 6)
    assert not stop_rule_tripped([crash] * 11)               # fewer than twelve runs so far
    assert not stop_rule_tripped([clean] * 12 + [crash] * 5)  # only the first twelve count


def test_the_stop_rule_ends_the_evaluation(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [
        {"id": f"t{i}", "tier": "simple", "prompt": "p", "reference_tests": "def test_a():\n    pass\n"}
        for i in range(14)]}))
    row = {"rung": "b0", "tier": "simple", "solved": False, "ref_passed": 0, "ref_total": 0,
           "iterations": 0, "replans": 0, "wall_s": 0.1, "tokens": 0, "self_reported_verdict": "",
           "halt_reason": "x", "generated_files": {}, "contained": False, "trace": [],
           "error": "KeyError: 'boom'", "failure_kinds": []}
    monkeypatch.setattr(harness, "run_one", lambda t, g, *a, **k: {**row, "task_id": t["id"]})
    out = tmp_path / "res"
    code = main(["--tasks", str(tasks), "--rungs", "b0", "--mode", "mock", "--allow-mock",
                 "--local-sandbox", "--out", str(out)])
    assert code == 3 and len(read_journal(out.with_name("res.jsonl"))[1]) == 12   # judged at the 12th
    # after the cause is fixed, --resume is not stopped again by the same twelve rows
    assert main(["--tasks", str(tasks), "--rungs", "b0", "--mode", "mock", "--allow-mock",
                 "--local-sandbox", "--out", str(out), "--resume"]) == 0
