"""Clarification gates using canned model replies: no model or sandbox needed."""
import json

import pytest

import ostracon.graph as graph
from ostracon.guardrails.budget import Budget
from ostracon.llm import Completion, MockLLM
from ostracon.nodes import Context, planner
from ostracon.routing import after_planner, halt_reason
from ostracon.telemetry import Trace


def context(score, questions=None):
    reply = json.dumps({"spec": {"ambiguity": score, "clarifications": questions},
                        "plan": {"files": {}}})
    return Context(llm=MockLLM({"planner": reply}),
                   trace=Trace(), mode="ollama")


@pytest.mark.parametrize("score,needed", [(0.59, False), (0.6, False), (0.61, True)])
def test_threshold(score, needed):
    final = planner(context(score, ["Which files?"]))({"request": "rename files"})
    assert final["clarification_needed"] is needed
    assert final["clarification_questions"] == (["Which files?"] if needed else [])
    assert after_planner(final) == ("end" if needed else "testauthor")


def test_fallback_question():
    final = planner(context(0.9))({"request": "build something"})
    assert final["clarification_questions"] == [
        "Please provide more detail about the expected behaviour."]


@pytest.mark.parametrize("rung", ["b2", "b3"])
@pytest.mark.parametrize("backend", ["fallback", "langgraph"])
def test_graph_stops_before_downstream_nodes(monkeypatch, rung, backend):
    if backend == "langgraph" and not graph.HAVE_LANGGRAPH:
        pytest.skip("LangGraph is not installed")
    if backend == "fallback":
        monkeypatch.setattr(graph, "HAVE_LANGGRAPH", False)
    ctx = context(0.9, ["Which files?"])
    final = graph.build(rung, ctx).invoke({"request": "rename files", "nodes": 0})
    assert final["nodes"] == 1
    assert final["halt_reason"] == "halted: clarification needed"
    assert not final.get("files")
    assert not final.get("tests")
    assert ctx.llm.calls == 1


def test_answers_reach_model_and_clear_previous_halt():
    state = {"request": "rename files"}
    state.update(planner(context(0.9))(state))
    state["clarification_answers"] = ["Only .txt files in the current directory"]

    class AnsweredLLM:
        def complete(self, system, user, **kwargs):
            assert json.loads(user)["clarification_answers"] == state["clarification_answers"]
            return Completion(json.dumps({"spec": {"ambiguity": 0.2},
                                          "plan": {"files": {}}}))

    ctx = Context(llm=AnsweredLLM(), trace=Trace(), mode="ollama")
    state.update(planner(ctx)(state))
    assert after_planner(state) == "testauthor"
    assert state["status"] == "running"
    assert state["clarification_questions"] == []
    assert state["halt_reason"] == ""


def test_clarification_reason_takes_precedence_over_previous_failures():
    state = {"clarification_needed": True, "attempt": 4,
             "fingerprints": ["same", "same"]}
    assert halt_reason(state, Budget()) == "halted: clarification needed"


def test_cli_prints_questions_and_passes_answers(monkeypatch, capsys):
    from ostracon import run

    class App:
        def invoke(self, state, config):
            assert state["clarification_answers"] == ["Only txt files"]
            return {"clarification_needed": True,
                    "clarification_questions": ["Which directory?"]}

    monkeypatch.setattr(run, "build", lambda *args: App())
    assert run.main(["rename files", "--quiet", "--clarification", "Only txt files"]) == 1
    assert "Which directory?" in capsys.readouterr().out
