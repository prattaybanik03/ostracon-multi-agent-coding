"""The rungs differ only in architecture, and every version of the code is measured.

Why these tests exist: the one-shot baseline once answered in JSON while the Developer
used plain file blocks, so part of any gap was output format; and nothing measured whether repair
made code better or worse.
"""
import json

import pytest

import eval.harness as harness
from ostracon.graph import build
from ostracon.guardrails.budget import Budget
from ostracon.llm import Completion
from ostracon.nodes import ONESHOT_SYS, Context, build_nodes
from ostracon.telemetry import Trace


class Scripted:
    def __init__(self, *texts):
        self.texts, self.users = list(texts), []

    def complete(self, system, user, **kw):
        self.users.append(user)
        return Completion(self.texts.pop(0) if len(self.texts) > 1 else self.texts[0])


def ctx_for(llm):
    return Context(llm=llm, trace=Trace(task_id="t", rung="b0"), budget=Budget(), mode="ollama")


def test_b0_asks_for_the_same_file_block_format_as_the_developer():
    assert "<<<FILE tool/__main__.py>>>" in ONESHOT_SYS and "<<<END>>>" in ONESHOT_SYS
    assert "Reply with JSON" not in ONESHOT_SYS


def test_b0_reads_file_blocks():
    llm = Scripted("<<<FILE tool/__main__.py>>>\nprint('hi')\n<<<END>>>\n")
    out = build_nodes(ctx_for(llm))["oneshot"]({"request": "say hi", "nodes": 0})
    assert out["files"] == {"tool/__main__.py": "print('hi')\n"}


def test_the_graph_keeps_a_snapshot_each_time_a_node_changes_the_code():
    trace = Trace(task_id="t", rung="b3")
    ctx = Context(llm=None, trace=trace, budget=Budget(), mode="mock")
    app = build("b3", ctx)
    app.invoke({"request": "r", "rung": "b3", "task_id": "t", "files": {}, "tests": {},
                "fingerprints": [], "review_notes": [], "attempt": 0, "replans": 0, "nodes": 0},
               config={"recursion_limit": 60})
    assert trace.snapshots and all(s["files"] for s in trace.snapshots)
    assert {s["node"] for s in trace.snapshots} <= {"developer", "planner"}
    assert not any(r.node == "snapshot" for r in trace.rows)        # never counted as a node


def test_every_code_version_is_scored_against_the_reference(tmp_path):
    task = {"id": "t", "tier": "simple", "prompt": "p",
            "reference_tests": "def test_ok():\n    assert True\n"}
    row = harness.run_one(task, "b3", "mock", Budget(), True)
    assert row["attempts"], "a run that wrote code must list its versions"
    for a in row["attempts"]:
        assert set(a) == {"node", "ref_passed", "ref_total"} and a["ref_total"] == 1
    json.dumps(row)


def test_the_harness_refuses_to_run_code_imported_from_another_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert harness.main(["--tasks", "x.json", "--mode", "mock", "--allow-mock"]) == 2
    assert "imported from" in capsys.readouterr().err


def test_the_one_shot_prompt_no_longer_asks_for_json_strings():
    assert '{"files"' not in ONESHOT_SYS


def test_a_python_dict_reply_or_a_bare_path_mapping_is_still_read():
    from ostracon.file_blocks import parse_reply
    assert parse_reply("{'files': {'tool/__main__.py': 'print(1)'}}") == {
        "files": {"tool/__main__.py": "print(1)"}}
    assert parse_reply("Here: {'tool/__main__.py': 'x = 1'}") == {"files": {"tool/__main__.py": "x = 1"}}
    with pytest.raises(ValueError):
        parse_reply("no files at all")


# --- the entry point is never thrown away as off-plan ------------------------------------------

def test_plan_paths_without_the_package_prefix_are_moved_into_tool():
    from ostracon.guardrails.plan_gate import normalise_plan_files
    assert normalise_plan_files({"charcount.py": "logic", "__main__.py": "entry"}) == {
        "tool/charcount.py": "logic", "tool/__main__.py": "entry"}
    assert "tool/__main__.py" in normalise_plan_files({"tool/core.py": "x"})
    assert "tests/test_x.py" not in normalise_plan_files({"tests/test_x.py": "x"})


def test_the_developers_entry_point_survives_a_plan_that_named_files_without_tool():
    # Regression: with a perfect test suite, 11 of 31 B3 runs lost tool/__main__.py this way.
    from ostracon.guardrails.plan_gate import split_off_plan
    written = {"tool/__main__.py": "main", "tool/charcount.py": "logic", "wordcount/x.py": "no"}
    clean, dropped = split_off_plan(written, {"files": {"charcount.py": "logic"}})
    assert clean == {"tool/__main__.py": "main", "tool/charcount.py": "logic"}
    assert dropped == ["wordcount/x.py"]
