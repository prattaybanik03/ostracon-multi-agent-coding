"""Real-mode node behaviour, exercised with MockLLM standing in for the model.

`ctx.mode` picks which code branch a node runs; `ctx.llm` picks what answers a
model call. Setting mode away from "mock" while still using MockLLM lets us
test the REAL (non-mock) branch's logic deterministically, with no model and
no network — the same trick test_rungs.py uses for mock mode, aimed at the
other branch instead.
"""
import json

from ostracon.guardrails.budget import Budget
from ostracon.llm import MockLLM
from ostracon.nodes import Context, planner
from ostracon.telemetry import Trace

PLAN_RESPONSE = json.dumps({
    "spec": {"name": "wordcount", "summary": "counts words", "args": [],
             "behaviours": [], "examples": [], "ambiguity": 0.0, "clarifications": []},
    "plan": {"files": {"tool/__main__.py": "entry point"}, "notes": "fresh design"},
})


def test_replan_clears_stale_files_and_result():
    """A replan must discard the previous attempt's files and failing result.

    Regression test for a real bug found running against qwen2.5-coder:7b: the
    Developer decides "first write vs. patch" by checking whether `result` is
    empty. Before this fix, a replan reset the repair budget but left the OLD
    plan's files and failing result sitting in state, so the Developer
    "patched" a file set that belonged to a design the Planner had just
    discarded — and could never produce the new plan's files (e.g. it added
    tool/wordcount.py but never tool/__main__.py, because __main__.py already
    "existed" from the abandoned plan and no failure pointed back at it).
    """
    ctx = Context(llm=MockLLM(responses={"planner": PLAN_RESPONSE}),
                  trace=Trace(), budget=Budget(), mode="ollama")
    node = planner(ctx)
    state = {
        "request": "count words", "replans": 1, "review_notes": ["suite green"],
        "files": {"wordcount.py": "# stale, from the discarded plan"},
        "result": {"green": False, "cases": [{"test_id": "t1"}]},
        "nodes": 3,
    }
    out = node(state)
    assert out["files"] == {}
    assert out["result"] == {}
    assert out["plan"]["files"] == {"tool/__main__.py": "entry point"}
