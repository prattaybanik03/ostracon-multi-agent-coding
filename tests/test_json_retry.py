"""A model reply that is not valid JSON gets one retry, then a named failure, not a crash."""
import json

import pytest

from eval.harness import run_one
from ostracon import run as run_cli
from ostracon.guardrails.budget import Budget
from ostracon.llm import LLM, Completion
from ostracon.model_json import RETRY_NOTE, ModelOutputError, complete_json
from ostracon.nodes import Context, planner
from ostracon.telemetry import Trace

VALID_PLAN = json.dumps({
    "spec": {"name": "t", "ambiguity": 0.1, "examples": [], "behaviours": []},
    "plan": {"files": {"tool/__main__.py": "entry"}, "notes": ""},
})
# the kind of reply that used to crash a run: a missing comma
BROKEN = '{"files": {"a.py": "x"} "b": 1}'


class ScriptedLLM(LLM):
    """Returns the given replies in order, repeating the last one; records the calls."""
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, system, user, **kw):
        self.calls.append({"system": system, "user": user, "role": kw.get("role")})
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return Completion(text=text, tokens_in=10, tokens_out=5, latency_ms=7, model="scripted")


def test_a_valid_first_reply_makes_one_call():
    llm = ScriptedLLM('{"files": {}}')
    parsed, _ = complete_json(llm, Trace(), "sys", "user", "developer")
    assert parsed == {"files": {}} and len(llm.calls) == 1


def test_an_invalid_reply_is_retried_once_and_the_retry_names_the_problem():
    llm, trace = ScriptedLLM(BROKEN, '{"files": {"a.py": "x"}}'), Trace()
    parsed, completion = complete_json(llm, trace, "sys", "original request", "developer")
    assert parsed == {"files": {"a.py": "x"}}
    assert len(llm.calls) == 2
    retry_user = llm.calls[1]["user"]
    assert retry_user.startswith("original request")
    assert RETRY_NOTE.split("{error}")[0].strip() in retry_user
    assert completion.text == '{"files": {"a.py": "x"}}'
    assert [r.event for r in trace.rows] == ["invalid JSON, retrying"]
    assert trace.rows[0].tokens_in == 10                    # the failed attempt is still counted


def test_two_invalid_replies_raise_a_named_error_not_a_bare_json_error():
    llm, trace = ScriptedLLM(BROKEN), Trace()
    with pytest.raises(ModelOutputError) as exc:
        complete_json(llm, trace, "sys", "user", "planner")
    assert exc.value.kind == "model_output_invalid"
    assert exc.value.role == "planner"
    assert "planner returned invalid JSON twice" in str(exc.value)
    assert exc.value.raw.startswith('{"files"')
    assert len(llm.calls) == 2                              # exactly one retry, never a loop
    assert trace.tokens == 30
    assert len(trace.rows) == 2


def test_the_real_planner_node_recovers_from_one_bad_reply():
    llm, trace = ScriptedLLM(BROKEN, VALID_PLAN), Trace()
    ctx = Context(llm=llm, trace=trace, budget=Budget(), mode="ollama")
    out = planner(ctx)({"request": "a tool", "nodes": 0})
    assert out["plan"]["files"] == {"tool/__main__.py": "entry"}
    assert any(r.event == "invalid JSON, retrying" for r in trace.rows)


def test_harness_records_the_named_failure_instead_of_an_unexplained_crash(monkeypatch):
    monkeypatch.setattr("eval.harness.get_llm", lambda mode: ScriptedLLM("not json at all"))
    task = {"id": "t", "tier": "simple", "prompt": "a tool",
            "reference_tests": "def test_ok():\n    assert True\n"}
    row = run_one(task, "b3", "ollama", Budget(), local_sandbox=True)
    assert row["halt_reason"] == "halted: model output invalid (planner)"
    assert "model_output_invalid" in row["failure_kinds"]
    assert row["error"].startswith("ModelOutputError")
    assert row["solved"] is False


def test_cli_reports_the_named_failure(monkeypatch, capsys):
    monkeypatch.setattr(run_cli, "get_llm", lambda mode: ScriptedLLM("not json at all"))
    rc = run_cli.main(["a tool", "--mode", "ollama"])
    assert rc == 1
    assert "halted: model output invalid (planner)" in capsys.readouterr().out
