"""The oracle-suite diagnostic: a supplied suite replaces the Test Author, and nothing else changes.

This is the leaky upper-bound experiment (eval.harness --oracle-suite). The tests pin the two
properties it relies on: the supplied suite is frozen exactly as given with no model call, and
without the option the Test Author behaves as before.
"""
import json

from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, build_nodes
from ostracon.state import suite_hash
from ostracon.telemetry import Trace

SUITE = {"tests/test_acceptance.py": "def test_it():\n    assert 1 + 1 == 2\n"}


class NoModel(MockLLM):
    def complete(self, *a, **k):
        raise AssertionError("the model must not be called when the suite is supplied")


def make(oracle, llm=None, mode="ollama"):
    return Context(llm=llm or NoModel(), trace=Trace(task_id="t", rung="b3"), budget=Budget(),
                   mode=mode, oracle_tests=oracle)


def test_the_supplied_suite_is_frozen_exactly_as_given_without_calling_the_model():
    ctx = make(SUITE)
    out = build_nodes(ctx)["testauthor"]({"spec": {"name": "x"}, "nodes": 3})
    assert out["tests"] == SUITE
    assert out["tests_frozen"] is True
    assert out["tests_hash"] == suite_hash(SUITE)
    assert out["nodes"] == 4


def test_the_freeze_is_recorded_as_an_oracle_suite_in_the_trace():
    ctx = make(SUITE)
    build_nodes(ctx)["testauthor"]({"spec": {"name": "x"}, "nodes": 0})
    frozen = [r for r in ctx.trace.rows if r.event == "suite FROZEN"]
    assert frozen and frozen[0].extra.get("oracle_suite") is True


def test_the_supplied_suite_is_copied_so_the_caller_cannot_change_it_later():
    ctx = make(dict(SUITE))
    out = build_nodes(ctx)["testauthor"]({"spec": {}, "nodes": 0})
    out["tests"]["tests/other.py"] = "x"
    assert "tests/other.py" not in ctx.oracle_tests


def test_an_already_frozen_suite_is_left_alone():
    ctx = make(SUITE)
    out = build_nodes(ctx)["testauthor"]({"tests_frozen": True, "nodes": 2})
    assert "tests" not in out and out["nodes"] == 3


def test_without_the_option_the_test_author_still_writes_its_own_suite():
    ctx = make(None, llm=MockLLM(), mode="mock")
    out = build_nodes(ctx)["testauthor"]({"spec": {"name": "x"}, "nodes": 0})
    assert out["tests_frozen"] is True
    assert out["tests"] != SUITE


def test_the_harness_flag_reaches_the_context():
    from eval.harness import run_one
    task = {"id": "t", "tier": "simple", "prompt": "p", "reference_tests": "def test_x():\n    pass\n"}
    row = run_one(task, "b3", "mock", Budget(), True, oracle_suite=True)
    assert row["frozen_suite"] == task["reference_tests"]
    assert json.dumps(row)           # the row stays serialisable
