import json
from argparse import Namespace

from eval import harness
from eval.harness import run_identity
from ostracon.guardrails.budget import Budget
from ostracon.llm import OllamaLLM


def test_model_timeout_changes_recorded_resume_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(OllamaLLM, "_get_json", lambda *args, **kwargs: None)
    taskfile = tmp_path / "tasks.json"
    taskfile.write_text("{}", encoding="utf-8")
    args = Namespace(rungs=["b3"], mode="ollama", price_in=None, price_out=None,
                     oracle_suite=False, local_sandbox=False, order="task", tasks=str(taskfile),
                     audit_model_calls="")
    short = OllamaLLM(timeout=5).describe()
    long = OllamaLLM(timeout=600).describe()
    assert short["timeout_s"] == 5 and long["timeout_s"] == 600
    assert run_identity(args, Budget(), "task", short) != run_identity(args, Budget(), "task", long)


def test_resume_refuses_changed_model_timeout(tmp_path, monkeypatch):
    timeout = {"seconds": 5}

    class FakeLLM:
        name = "mock"

        def describe(self):
            return {"model": "mock", "timeout_s": timeout["seconds"]}

    class App:
        def invoke(self, state, config):
            return {**state, "verdict": "rejected"}

    monkeypatch.setattr(harness, "get_llm", lambda mode: FakeLLM())
    monkeypatch.setattr(harness, "build", lambda *args: App())
    taskfile = tmp_path / "tasks.json"
    taskfile.write_text(json.dumps({"tasks": [{"id": "t", "tier": "simple", "prompt": "x",
                                               "reference_tests": "def test_x(): assert True"}]}),
                        encoding="utf-8")
    args = ["--tasks", str(taskfile), "--rungs", "b0", "--mode", "mock", "--allow-mock",
            "--local-sandbox", "--out", str(tmp_path / "run")]
    assert harness.main(args) == 0
    timeout["seconds"] = 600
    assert harness.main([*args, "--resume"]) == 2
