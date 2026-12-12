"""A model chooses the file paths it writes, so none of them may leave the work directory."""
import json
import os

import pytest

from ostracon.guardrails.budget import Budget
from ostracon.guardrails.paths import escapes_work_dir
from ostracon.guardrails.sandbox import SandboxUnavailable, run_tests
from ostracon.llm import MockLLM
from ostracon.nodes import Context, developer
from ostracon.telemetry import Trace

ALWAYS_PASSES = {"tests/test_ok.py": "def test_ok():\n    assert True\n"}
HONEST = {"tool/__init__.py": "", "tool/__main__.py": "print('hi')\n"}


@pytest.mark.parametrize("path", [
    "../x.py", "tool/../../x.py", "a/b/../../../x", "/etc/passwd", "/tmp/x", chr(92) + "x",
    "..", "tool" + chr(92) + ".." + chr(92) + ".." + chr(92) + "x", "C:/x", "c:" + chr(92) + "x",
    "", "  ", "tool/a\x00b.py",
])
def test_paths_that_leave_the_work_directory_are_recognised(path):
    assert escapes_work_dir(path)


@pytest.mark.parametrize("path", [
    "tool/__main__.py", "tool/core.py", "tool/sub/helper.py", "README.md", "tool/a..b.py",
    "tool/..hidden.py", "tests/test_x.py",
])
def test_ordinary_paths_are_not_flagged(path):
    assert not escapes_work_dir(path)


def test_a_file_outside_the_work_directory_is_never_written(tmp_path):
    outside = tmp_path / "outside.txt"
    files = {**HONEST,
             "../" + "escaped_relative.txt": "x",
             "tool/../../escaped_nested.txt": "x",
             str(outside): "x"}
    out = run_tests(files, ALWAYS_PASSES, timeout_s=60, force_local=True)
    parent = os.path.dirname(out.workdir)
    assert not outside.exists()
    assert not os.path.exists(os.path.join(parent, "escaped_relative.txt"))
    assert not os.path.exists(os.path.join(parent, "escaped_nested.txt"))
    assert out.report.green                                    # the honest files still ran
    assert set(out.ignored) == {"../escaped_relative.txt", "tool/../../escaped_nested.txt",
                                str(outside)}


def test_test_files_cannot_escape_either(tmp_path):
    outside = tmp_path / "from_a_test.txt"
    tests = {**ALWAYS_PASSES, str(outside): "x"}
    out = run_tests(HONEST, tests, timeout_s=60, force_local=True)
    assert not outside.exists() and str(outside) in out.ignored


def test_missing_docker_does_not_execute_generated_code_locally(monkeypatch, tmp_path):
    from ostracon.guardrails import sandbox

    monkeypatch.setattr(sandbox, "docker_available", lambda: False)
    marker = tmp_path / "executed.txt"
    tool = {"tool/__main__.py": f"open({str(marker)!r}, 'w').write('unsafe')\n"}
    with pytest.raises(SandboxUnavailable, match="Docker sandbox unavailable"):
        run_tests(tool, ALWAYS_PASSES)
    assert not marker.exists()


def test_local_run_directory_is_removed_after_scoring():
    outcome = run_tests(HONEST, ALWAYS_PASSES, force_local=True)
    assert outcome.report.green
    assert not os.path.exists(outcome.workdir)


def test_the_developer_is_blocked_from_a_nested_traversal_and_it_is_recorded():
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n",
                                  "tool/../../escape.py": "x"}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "x",
                                                         "tool/../../escape.py": "x"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": []})
    assert "tool/../../escape.py" not in out["files"] and "tool/__main__.py" in out["files"]
    assert "BLOCKED" in trace.rows[-1].detail
    assert any("tried to write" in n for n in out["review_notes"])
