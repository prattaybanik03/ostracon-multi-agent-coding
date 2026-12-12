"""Reproducible model runs: greedy decoding, a fixed seed, and the model's exact build recorded."""
import json

import pytest

from eval.harness import main as harness_main
from ostracon import llm as llm_mod
from ostracon.llm import MockLLM, OllamaLLM


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def sent(monkeypatch):
    """Capture the JSON body of every request OllamaLLM makes."""
    bodies = []

    def fake_urlopen(req, timeout=None):
        bodies.append(json.loads(req.data))
        return FakeResponse({"message": {"content": "{}"}, "prompt_eval_count": 1, "eval_count": 1})

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    for var in ("OSTRACON_TEMPERATURE", "OSTRACON_SEED"):
        monkeypatch.delenv(var, raising=False)
    return bodies


def test_default_is_greedy_decoding_with_a_fixed_seed(sent):
    OllamaLLM().complete("sys", "user")
    assert sent[0]["options"] == {"temperature": 0.0, "seed": 42,
                                 "num_ctx": 8192, "num_predict": 3072}


def test_environment_overrides_temperature_and_seed(sent, monkeypatch):
    monkeypatch.setenv("OSTRACON_TEMPERATURE", "0.3")
    monkeypatch.setenv("OSTRACON_SEED", "7")
    OllamaLLM().complete("sys", "user")
    assert sent[0]["options"] == {"temperature": 0.3, "seed": 7,
                                 "num_ctx": 8192, "num_predict": 3072}


def test_explicit_arguments_beat_the_environment(sent, monkeypatch):
    monkeypatch.setenv("OSTRACON_SEED", "7")
    OllamaLLM(temperature=0.5, seed=1).complete("sys", "user")
    assert sent[0]["options"] == {"temperature": 0.5, "seed": 1,
                                 "num_ctx": 8192, "num_predict": 3072}


def test_a_per_call_temperature_still_wins(sent):
    OllamaLLM().complete("sys", "user", temperature=0.9)
    assert sent[0]["options"]["temperature"] == 0.9
    assert sent[0]["options"]["seed"] == 42


def test_describe_reports_the_exact_model_build(monkeypatch):
    def fake_urlopen(url, timeout=None):
        if url.endswith("/api/tags"):
            return FakeResponse({"models": [
                {"name": "llama3.2:1b", "digest": "baf6a787fdff"},
                {"name": "qwen2.5-coder:7b", "digest": "dae161e27b0e"}]})
        return FakeResponse({"version": "0.34.4"})

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    info = OllamaLLM(model="qwen2.5-coder:7b", temperature=0, seed=42).describe()
    assert info == {"model": "qwen2.5-coder:7b", "digest": "dae161e27b0e",
                    "ollama_version": "0.34.4", "temperature": 0, "seed": 42,
                    "num_ctx": 8192, "max_output_tokens": 3072, "timeout_s": 600}


def test_describe_never_raises_when_the_server_is_down():
    info = OllamaLLM(host="http://127.0.0.1:1").describe()
    assert info["digest"] == "unknown" and info["ollama_version"] == "unknown"
    assert info["model"] == "qwen2.5-coder:7b"


def test_mock_model_describes_itself():
    assert MockLLM().describe() == {"model": "mock"}


def test_results_file_records_the_model_info(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps({"tasks": [
        {"id": "t", "tier": "simple", "prompt": "a tool",
         "reference_tests": "def test_ok():\n    assert True\n"}]}))
    out = tmp_path / "res"
    rc = harness_main(["--tasks", str(tasks), "--rungs", "b3", "--mode", "mock",
                       "--allow-mock", "--local-sandbox", "--out", str(out)])
    assert rc == 0
    meta = json.loads((tmp_path / "res.json").read_text())["meta"]
    assert meta["model_info"] == {"model": "mock"}


def test_the_context_window_and_output_cap_are_set_and_overridable(sent, monkeypatch):
    monkeypatch.setenv("OSTRACON_NUM_CTX", "16384")
    monkeypatch.setenv("OSTRACON_MAX_OUTPUT_TOKENS", "1000")
    OllamaLLM().complete("sys", "user")
    assert sent[0]["options"]["num_ctx"] == 16384 and sent[0]["options"]["num_predict"] == 1000


def test_a_timed_out_call_is_labelled_as_a_timeout_not_as_an_unreachable_server(monkeypatch):
    import pytest

    def slow(req, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", slow)
    with pytest.raises(RuntimeError, match="timed out after"):
        OllamaLLM(timeout=5).complete("sys", "user", role="developer")


def test_a_reply_cut_off_at_the_cap_is_marked(monkeypatch):
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(
        {"message": {"content": "x"}, "done_reason": "length", "eval_count": 3072}))
    assert OllamaLLM().complete("sys", "user").finish == "length"
