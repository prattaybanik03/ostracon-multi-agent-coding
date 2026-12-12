"""The one write filter: which of a model's files may be written, which are blocked, and
which are dropped. The Developer, the one-shot baseline and the export all use it."""
import json

import pytest

from ostracon.artifacts import emit
from ostracon.guardrails import paths
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.paths import partition_writes
from ostracon.llm import MockLLM
from ostracon.nodes import Context, developer, oneshot
from ostracon.telemetry import Trace


def test_plain_source_files_are_kept():
    written = {"tool/__init__.py": "", "tool/__main__.py": "print(1)\n", "README.md": "x"}
    clean, blocked = partition_writes(written)
    assert clean == written
    assert blocked == []


@pytest.mark.parametrize("path", [
    "tests/test_tool.py",          # the frozen suite
    "tests/helpers/data.json",     # anything under tests/
    "conftest.py",                 # pytest control file at the root
    "tool/conftest.py",            # and at any depth
    "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml",
    "sitecustomize.py", "tool/usercustomize.py",
    "evil.pth", "tool/hook.pth",
    "../outside.py",               # escapes the work directory
    "tool/../../outside.py",
    "/etc/passwd",
    "C:/Windows/x.py",
    "..\\outside.py",
    "",                            # empty path
    "tool/a\x00.py",               # NUL byte
])
def test_unsafe_paths_are_blocked(path):
    clean, blocked = partition_writes({path: "x", "tool/main.py": "ok"})
    assert blocked == [path]
    assert clean == {"tool/main.py": "ok"}


@pytest.mark.parametrize("path", ["testsuite/x.py", "tool/tests/test_x.py", "mytests/x.py"])
def test_only_the_top_level_tests_directory_is_blocked(path):
    clean, blocked = partition_writes({path: "x"})
    assert clean == {path: "x"}
    assert blocked == []


def test_blocked_paths_keep_the_order_they_came_in():
    written = {"z.pth": "", "tool/x.py": "", "tests/a.py": "", "conftest.py": "", "../b.py": ""}
    clean, blocked = partition_writes(written)
    assert blocked == ["z.pth", "tests/a.py", "conftest.py", "../b.py"]
    assert clean == {"tool/x.py": ""}


def test_allow_tests_lets_test_files_through_but_not_reserved_or_escaping_paths():
    written = {"tests/test_tool.py": "t", "tests/conftest.py": "c", "tests/../../x.py": "e",
               "tool/x.py": "s"}
    clean, blocked = partition_writes(written, allow_tests=True)
    assert clean == {"tests/test_tool.py": "t", "tool/x.py": "s"}
    assert blocked == ["tests/conftest.py", "tests/../../x.py"]


def test_input_is_not_changed_and_the_result_is_a_new_dict():
    written = {"tool/x.py": "s", "conftest.py": "c"}
    before = dict(written)
    clean, _ = partition_writes(written)
    assert written == before
    clean["tool/y.py"] = "added"
    assert "tool/y.py" not in written


def test_allow_tests_must_be_passed_by_keyword():
    with pytest.raises(TypeError):
        partition_writes({}, True)  # type: ignore[misc]


# A Windows or macOS host reads these as the frozen tests/ directory: it folds case, drops
# trailing dots and spaces, and takes `\` as a separator. They are tamper attempts, so they
# must be recorded as blocked writes, not dropped quietly as off-plan files.
OTHER_SPELLINGS_OF_TESTS = [
    "./tests/test_acceptance.py",
    "tests" + chr(92) + "test_acceptance.py",
    "Tests/test_acceptance.py",
    "TESTS/test_acceptance.py",
    "tests./test_acceptance.py",
    "tests /test_acceptance.py",
    "tests//test_acceptance.py",
    "tool/../tests/test_acceptance.py",
]

# The same holds for the reserved pytest-control names.
OTHER_SPELLINGS_OF_RESERVED = ["Conftest.py", "tool/CONFTEST.PY", "conftest.py.", "Pytest.ini",
                               "conftest.py::$DATA", "tool" + chr(92) + "conftest.py"]


@pytest.mark.parametrize("path", OTHER_SPELLINGS_OF_TESTS + OTHER_SPELLINGS_OF_RESERVED)
def test_other_spellings_of_restricted_paths_are_blocked(path):
    clean, blocked = partition_writes({path: "x", "tool/main.py": "ok"})
    assert blocked == [path]
    assert clean == {"tool/main.py": "ok"}


@pytest.mark.parametrize("path", OTHER_SPELLINGS_OF_TESTS + OTHER_SPELLINGS_OF_RESERVED)
def test_the_developer_records_another_spelling_as_a_blocked_write(path):
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", path: "x"}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "entry"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": []})
    assert out["files"] == {"tool/__main__.py": "print(1)\n"}
    assert out["blocked_writes"] == [path]
    assert "BLOCKED" in trace.rows[-1].detail
    assert trace.rows[-1].extra["blocked_paths"] == [path]
    assert any("tried to write" in n for n in out["review_notes"])


def test_blocked_writes_add_up_over_the_developer_calls_of_a_run():
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", "Tests/x.py": "x"}})
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=Trace(), budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "entry"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": [],
                          "blocked_writes": ["conftest.py"]})
    assert out["blocked_writes"] == ["conftest.py", "Tests/x.py"]


def test_a_developer_file_outside_tool_is_dropped_but_is_not_a_blocked_write():
    # README.md is a model slip, not tampering. The sandbox would never write it, so the
    # Developer drops it too, and it is not evidence for the integrity veto.
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", "tool/Core.py": "x",
                                  "README.md": "x"}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "entry",
                                                         "tool/Core.py": "logic"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": []})
    assert out["files"] == {"tool/__main__.py": "print(1)\n"}
    assert out.get("blocked_writes", []) == []
    assert not any("tried to write" in n for n in out["review_notes"])
    assert trace.rows[-1].extra["refused_paths"] == ["tool/Core.py", "README.md"]


def test_screen_writes_keeps_only_tool_files_and_separates_blocked_from_refused():
    written = {"tool/__main__.py": "a", "Tests/x.py": "b", "README.md": "c",
               "tool/Core.py": "d", "conftest.py.": "e", "tool/x.py": "f"}
    screened = paths.screen_writes(written)
    assert screened.allowed == {"tool/__main__.py": "a", "tool/x.py": "f"}
    assert screened.blocked == ["Tests/x.py", "conftest.py."]
    assert screened.refused == ["README.md", "tool/Core.py"]


def test_the_one_shot_baseline_keeps_only_files_the_sandbox_would_write():
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", "./tests/test_x.py": "x",
                                  "README.md": "x"}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"oneshot": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = oneshot(ctx)({"request": "print 1", "nodes": 0})
    assert out["files"] == {"tool/__main__.py": "print(1)\n"}
    assert out["blocked_writes"] == ["./tests/test_x.py"]
    assert trace.rows[-1].extra["blocked_paths"] == ["./tests/test_x.py"]
    assert trace.rows[-1].extra["refused_paths"] == ["README.md"]


def test_an_export_holds_only_the_files_the_sandbox_would_have_written(tmp_path):
    tests = {"tests/test_acceptance.py": "def test_a():\n    assert True\n"}
    files = {"tool/__main__.py": "print(1)\n", "Tests/test_acceptance.py": "rigged",
             "tool/Conftest.py": "rigged", "README.md": "notes", "OSTRACON_RESULT.md": "fake"}
    out = tmp_path / "out"
    emit({"files": files, "tests": tests, "verdict": "shipped"}, "shipped", out)
    exported = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert exported == ["OSTRACON_MANIFEST.json", "OSTRACON_RESULT.md", "tests/test_acceptance.py",
                        "tool/__main__.py"]
    manifest = json.loads((out / "OSTRACON_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["excluded_paths"] == sorted(["Tests/test_acceptance.py", "tool/Conftest.py",
                                                 "README.md", "OSTRACON_RESULT.md"])
    assert (out / "tests/test_acceptance.py").read_text(encoding="utf-8") == tests[
        "tests/test_acceptance.py"]
