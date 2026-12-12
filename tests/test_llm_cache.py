"""The development cache answers a repeated call from disk and never changes what a call returns."""
import pytest

from ostracon import llm as llm_module
from ostracon.llm import LLM, Completion, MockLLM
from ostracon.llm_cache import CachingLLM


class Counting(LLM):
    name = "counting"

    def __init__(self, model="m1", finish="stop"):
        self.model, self.finish, self.calls = model, finish, 0

    def describe(self):
        return {"model": self.model, "temperature": 0.0, "seed": 42}

    def complete(self, system, user, **kw):
        self.calls += 1
        return Completion(text=f"{system}|{user}|{kw.get('seed')}", tokens_in=3, tokens_out=5,
                          latency_ms=900, model=self.model, finish=self.finish)


def test_a_repeated_call_is_answered_from_disk_and_is_free(tmp_path):
    inner = Counting()
    llm = CachingLLM(inner, tmp_path)
    first = llm.complete("sys", "user", role="planner", seed=42)
    second = llm.complete("sys", "user", role="planner", seed=42)
    assert inner.calls == 1 and (llm.hits, llm.misses) == (1, 1)
    assert second.text == first.text and second.tokens_out == first.tokens_out
    assert first.latency_ms == 900 and second.latency_ms == 0          # a hit costs no time


@pytest.mark.parametrize("change", [
    dict(system="other", user="user", kw={"role": "planner", "seed": 42}),
    dict(system="sys", user="other", kw={"role": "planner", "seed": 42}),
    dict(system="sys", user="user", kw={"role": "developer", "seed": 42}),
    dict(system="sys", user="user", kw={"role": "planner", "seed": 43}),
])
def test_anything_that_can_change_a_reply_changes_the_key(tmp_path, change):
    inner = Counting()
    llm = CachingLLM(inner, tmp_path)
    llm.complete("sys", "user", role="planner", seed=42)
    llm.complete(change["system"], change["user"], **change["kw"])
    assert inner.calls == 2


def test_a_different_model_or_setting_never_reads_another_models_reply(tmp_path):
    CachingLLM(Counting(model="m1"), tmp_path).complete("s", "u")
    other = Counting(model="m2")
    CachingLLM(other, tmp_path).complete("s", "u")
    assert other.calls == 1


def test_the_cache_survives_a_new_process(tmp_path):
    CachingLLM(Counting(), tmp_path).complete("s", "u")
    again = Counting()
    reply = CachingLLM(again, tmp_path).complete("s", "u")
    assert again.calls == 0 and reply.text.startswith("s|u")


def test_a_reply_cut_off_at_the_output_cap_is_not_stored(tmp_path):
    inner = Counting(finish="length")
    llm = CachingLLM(inner, tmp_path)
    llm.complete("s", "u")
    llm.complete("s", "u")
    assert inner.calls == 2 and not list(tmp_path.glob("*.json"))


def test_a_corrupt_cache_file_is_ignored_not_fatal(tmp_path):
    inner = Counting()
    llm = CachingLLM(inner, tmp_path)
    llm.complete("s", "u")
    (path,) = tmp_path.glob("*.json")
    path.write_text("{not json", encoding="utf-8")
    llm.complete("s", "u")
    assert inner.calls == 2
    path.write_text('{"unexpected": 1}', encoding="utf-8")
    llm.complete("s", "u")
    assert inner.calls == 3


def test_a_cached_run_says_so_in_its_model_description(tmp_path):
    described = CachingLLM(Counting(), tmp_path).describe()
    assert described["cache"]["enabled"] is True and described["model"] == "m1"


def test_get_llm_caches_only_when_asked(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_module, "OllamaLLM", Counting)
    monkeypatch.delenv("OSTRACON_LLM_CACHE", raising=False)
    assert isinstance(llm_module.get_llm("ollama"), Counting)
    monkeypatch.setenv("OSTRACON_LLM_CACHE", str(tmp_path / "c"))
    assert isinstance(llm_module.get_llm("ollama"), CachingLLM)
    assert isinstance(llm_module.get_llm("mock"), MockLLM)             # the mock is never cached
