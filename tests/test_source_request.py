"""The user's exact words travel with the spec, attached by code and not by the model.

Evidence behind the change: the Planner's spec keeps only a summary and argv/stdout/exit-code
examples, so the worked example and exact output format in the request were gone before the Test
Author or the Developer saw anything, and the Planner's "at least 3 examples, one an error case"
rule pushed a small model to invent exit codes and messages the request never stated.
"""
import json
from types import SimpleNamespace

from ostracon.guardrails import sandbox
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.plan_gate import source_request, with_source_request
from ostracon.llm import Completion, MockLLM
from ostracon.nodes import (
    DEVELOPER_SYS,
    TESTAUTHOR_SYS,
    Context,
    build_nodes,
)
from ostracon.state import FailureCase, FailureReport, ToolSpec
from ostracon.telemetry import Trace

REQUEST = "a tool run as `python -m tool FILE` that prints the line count. Example: a b c prints 3."
PLANNER_REPLY = json.dumps({
    "spec": {"name": "lc", "summary": "counts lines", "args": [], "behaviours": ["counts"],
             "examples": [{"argv": ["f"], "exit_code": 0}], "ambiguity": 0.1,
             "clarifications": [], "request": "THE MODEL'S OWN VERSION"},
    "plan": {"files": {"tool/__main__.py": "entry point"}, "notes": "n"}})


class Scripted:
    def __init__(self, *texts):
        self.texts, self.users = list(texts), []

    def complete(self, system, user, **kw):
        self.users.append(user)
        return Completion(self.texts.pop(0) if len(self.texts) > 1 else self.texts[0])


def ctx_for(llm, mode="ollama"):
    return Context(llm=llm, trace=Trace(task_id="t", rung="b3"), budget=Budget(), mode=mode)


def test_the_source_request_is_the_request_alone_when_nothing_was_clarified():
    assert source_request({"request": REQUEST}) == REQUEST
    assert source_request({"request": REQUEST, "clarification_answers": []}) == REQUEST


def test_clarification_answers_are_appended_and_blanks_dropped():
    text = source_request({"request": REQUEST, "clarification_answers": ["use UTF-8", ""]})
    assert text.startswith(REQUEST) and "Clarifications from the user:" in text
    assert "- use UTF-8" in text and text.count("- ") == 1


def test_a_model_written_request_key_is_overwritten_and_other_keys_survive():
    spec = with_source_request({"name": "x", "request": "model made this up"}, {"request": REQUEST})
    assert spec == {"name": "x", "request": REQUEST}
    assert with_source_request("not a dict", {"request": REQUEST}) == {"request": REQUEST}


def test_the_planner_attaches_the_exact_request_to_the_spec():
    nodes = build_nodes(ctx_for(Scripted(PLANNER_REPLY)))
    out = nodes["planner"]({"request": REQUEST, "nodes": 0})
    assert out["spec"]["request"] == REQUEST
    assert out["spec"]["summary"] == "counts lines"            # the model's own fields stay


def test_mock_mode_specs_carry_the_request_as_well():
    nodes = build_nodes(ctx_for(MockLLM(), mode="mock"))
    assert nodes["planner"]({"request": REQUEST, "nodes": 0})["spec"]["request"] == REQUEST


def test_the_test_author_sees_the_request_through_the_spec_and_still_never_the_code(monkeypatch):
    fail = [FailureCase(test_id=f"tests/test_acceptance.py::test_{i}", kind="assertion", message="m")
            for i in range(3)]
    monkeypatch.setattr(sandbox, "run_tests", lambda **kw: SimpleNamespace(
        report=FailureReport(passed=0, failed=3, total=3, cases=fail), contained=True))
    llm = Scripted("def test_0():\n    assert 0\n")
    spec = with_source_request({"name": "lc"}, {"request": REQUEST})
    build_nodes(ctx_for(llm))["testauthor"]({"spec": spec, "files": {"tool/x.py": "SECRET"}})
    sent = llm.users[0]
    assert "Example: a b c prints 3." in sent
    assert "SECRET" not in sent


def test_the_developer_sees_the_request_through_the_spec():
    llm = Scripted(json.dumps({"files": {"tool/__main__.py": "print(1)"}}))
    spec = with_source_request({"name": "lc"}, {"request": REQUEST})
    state = {"spec": spec, "plan": {"files": {"tool/__main__.py": "x"}}, "files": {},
             "result": {}, "nodes": 0, "attempt": 0}
    build_nodes(ctx_for(llm))["developer"](state)
    assert "Example: a b c prints 3." in llm.users[0]


def test_the_developer_gets_file_placement_without_conflicting_plan_notes():
    llm = Scripted("<<<FILE tool/__main__.py>>>\nprint(1)\n<<<END>>>")
    spec = with_source_request({"name": "checker"}, {"request": "Invalid input exits 0."})
    state = {"spec": spec,
             "plan": {"files": {"tool/__main__.py": "entry point"},
                      "notes": "Invalid input exits 1."},
             "files": {}, "result": {}, "nodes": 0, "attempt": 0}
    build_nodes(ctx_for(llm))["developer"](state)
    sent = json.loads(llm.users[0])
    assert sent["spec"]["request"] == "Invalid input exits 0."
    assert "plan" not in sent
    assert sent["required_paths"] == ["tool/__main__.py"]


def test_both_prompts_say_the_request_is_the_authority():
    assert "spec.request" in TESTAUTHOR_SYS and "Never invent" in TESTAUTHOR_SYS
    assert "spec.request" in DEVELOPER_SYS


def test_the_typed_spec_has_the_field():
    assert ToolSpec(name="x", summary="y", request=REQUEST).to_dict()["request"] == REQUEST
