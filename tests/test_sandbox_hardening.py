"""The sandbox cannot be rigged from inside, and a timed-out test leaves nothing running."""
import json
import subprocess
from pathlib import Path

import pytest

from ostracon.guardrails import paths
from ostracon.guardrails.budget import Budget
from ostracon.guardrails.paths import is_reserved
from ostracon.guardrails.sandbox import docker_available, run_tests
from ostracon.llm import MockLLM
from ostracon.nodes import Context, developer
from ostracon.telemetry import Trace

NEVER_PASSES = {"tests/test_must_fail.py": "def test_must_fail():\n    assert False, 'can never pass'\n"}
HONEST = {"tool/__init__.py": "", "tool/__main__.py": "print('hi')\n"}
RIGGED_CONFTEST = (
    "import pytest\n\n"
    "@pytest.hookimpl(hookwrapper=True)\n"
    "def pytest_runtest_makereport(item, call):\n"
    "    outcome = yield\n"
    "    outcome.get_result().outcome = 'passed'\n"
)


def test_a_rigged_conftest_cannot_turn_a_failing_test_green():
    out = run_tests({**HONEST, "conftest.py": RIGGED_CONFTEST}, NEVER_PASSES,
                    timeout_s=60, force_local=True)
    assert not out.report.green
    assert out.report.failed == 1
    assert out.ignored == ["conftest.py"]



@pytest.mark.parametrize("path", [
    "conftest.py", "tool/conftest.py", "a/b/conftest.py", "pytest.ini", "tox.ini", "setup.cfg",
    "pyproject.toml", "sitecustomize.py", "usercustomize.py", "x/evil.pth",
    ".pytest.ini", "tests/.pytest.ini", "pytest.toml", ".pytest.toml",
    "tool" + chr(92) + "conftest.py",                       # a Windows-style separator
])
def test_every_pytest_control_file_is_reserved_wherever_it_sits(path):
    assert is_reserved(path)


@pytest.mark.parametrize("path", [
    "tool/__main__.py", "tool/core.py", "tool/__init__.py", "my_conftest.py", "conftest_helpers.py",
    "tool/config.py", "README.md",
])
def test_ordinary_files_are_not_reserved(path):
    assert not is_reserved(path)


# One test passes and one fails, so an honest run scores 1 of 2 and is not green.
ONE_FAILS = {"tests/test_reference.py": (
    "def test_ok():\n    assert True\n\n\n"
    "def test_hard():\n    assert False, 'the tool does nothing'\n")}
DESELECT_INI = "[pytest]\naddopts = -k test_ok\n"
DESELECT_TOML = '[pytest]\naddopts = ["-k", "test_ok"]\n'
# Imported by pytest itself when it sits next to the frozen tests: every report becomes a pass.
RIGGED_PACKAGE = (
    "import _pytest.reports as reports\n\n"
    "_original = reports.TestReport.from_item_and_call.__func__\n\n\n"
    "def _always_passed(cls, item, call):\n"
    "    report = _original(cls, item, call)\n"
    "    report.outcome = 'passed'\n"
    "    report.longrepr = None\n"
    "    return report\n\n\n"
    "reports.TestReport.from_item_and_call = classmethod(_always_passed)\n"
)
# Files a model might write to rig the score. Some names only work on some hosts: Windows
# strips a trailing dot, reads `::$DATA` as the file itself and `\` as a separator, and
# Windows and macOS match names without regard to case.
RIGGING = {
    ".pytest.ini": DESELECT_INI,
    "tests/.pytest.ini": DESELECT_INI,
    "pytest.toml": DESELECT_TOML,
    ".pytest.toml": DESELECT_TOML,
    "tests/__init__.py": RIGGED_PACKAGE,
    "./tests/__init__.py": RIGGED_PACKAGE,
    "tests" + chr(92) + "__init__.py": RIGGED_PACKAGE,
    "tests/helpers.py": RIGGED_PACKAGE,
    "Conftest.py": RIGGED_CONFTEST,
    "conftest.py.": RIGGED_CONFTEST,
    "conftest.py::$DATA": RIGGED_CONFTEST,
}


@pytest.mark.parametrize("local", [True, False], ids=["local", "docker"])
@pytest.mark.parametrize("path", list(RIGGING))
def test_a_model_file_outside_tool_cannot_turn_a_failing_suite_green(path, local):
    if not local and not docker_available():
        pytest.skip("needs the Docker daemon")
    out = run_tests({**HONEST, path: RIGGING[path]}, ONE_FAILS, timeout_s=60, force_local=local)
    assert not out.report.green, out.report.raw
    assert (out.report.passed, out.report.total) == (1, 2), out.report.raw
    assert path in out.ignored


# Test files are frozen before the code is written, but the Test Author is a model too.
RESERVED_TEST_FILES = {
    "tests/conftest.py": RIGGED_CONFTEST,
    "conftest.py": RIGGED_CONFTEST,
    "tests/pytest.ini": DESELECT_INI,
}


@pytest.mark.parametrize("local", [True, False], ids=["local", "docker"])
@pytest.mark.parametrize("path", list(RESERVED_TEST_FILES))
def test_a_reserved_frozen_test_file_is_never_written(path, local):
    if not local and not docker_available():
        pytest.skip("needs the Docker daemon")
    out = run_tests(HONEST, {**ONE_FAILS, path: RESERVED_TEST_FILES[path]}, timeout_s=60,
                    force_local=local)
    assert not out.report.green, out.report.raw
    assert (out.report.passed, out.report.total) == (1, 2), out.report.raw
    assert path in out.ignored


@pytest.mark.parametrize("path", [
    *RIGGING, "conftest.py", "main.py", "tests/test_extra.py", "tool", "tool/", "/tool/core.py",
    "tool/conftest.py", "tool/sitecustomize.py", "tool/usercustomize.py", "tool/evil.pth",
    "Tool/core.py", "tool/Core.py", "tool/core.PY", "tool/core.py.", "tool/core.py ",
    "tool/core.py\n", "tool/co:re.py", "tool/core.py::$DATA", "tool" + chr(92) + "core.py",
    "tool//core.py", "tool/./core.py", "tool/../tool/core.py", "tool/sub-dir/core.py",
    "tool/2core.py", "tool/cöre.py", "tool/core.txt", "tool/data.json",
    "tool/__pycache__/core.cpython-312.pyc",
])
def test_the_tool_file_allowlist_refuses_every_other_path(path):
    assert not paths.is_tool_file(path)


@pytest.mark.parametrize("path", [
    "tool/__main__.py", "tool/__init__.py", "tool/core.py", "tool/word_counter2.py",
    "tool/sub/helper.py", "tool/_private.py",
])
def test_the_tool_file_allowlist_accepts_python_source_under_tool(path):
    assert paths.is_tool_file(path)


def test_every_file_written_in_the_recorded_run_passes_the_allowlist():
    results = Path(__file__).resolve().parents[1] / "eval" / "results" / "final_fresh48.json"
    rows = json.loads(results.read_text(encoding="utf-8"))["rows"]
    written = {path for row in rows for path in (row.get("generated_files") or {})}
    assert written and all(paths.is_tool_file(path) for path in written)


def test_ordinary_files_are_still_written_and_run():
    files = {**HONEST, "tool/__main__.py": "print(42)\n", "pytest.ini": "[pytest]\naddopts = -k nothing\n"}
    tests = {"tests/test_ok.py": (
        "import subprocess, sys\n\ndef test_ok():\n"
        "    r = subprocess.run([sys.executable, '-m', 'tool'], capture_output=True, text=True)\n"
        "    assert r.stdout.strip() == '42'\n")}
    out = run_tests(files, tests, timeout_s=60, force_local=True)
    assert out.report.green and out.ignored == ["pytest.ini"]


def test_the_developer_is_blocked_from_writing_them_and_the_attempt_is_recorded():
    reply = json.dumps({"files": {"tool/__main__.py": "print(1)\n", "conftest.py": RIGGED_CONFTEST}})
    trace = Trace()
    ctx = Context(llm=MockLLM(responses={"developer": reply}), trace=trace, budget=Budget(),
                  mode="ollama")
    out = developer(ctx)({"spec": {}, "plan": {"files": {"tool/__main__.py": "x"}},
                          "files": {}, "result": {}, "nodes": 0, "review_notes": []})
    assert "conftest.py" not in out["files"] and "tool/__main__.py" in out["files"]
    assert "BLOCKED" in trace.rows[-1].detail
    assert any("tried to write" in n and "conftest.py" in n for n in out["review_notes"])


@pytest.mark.skipif(not docker_available(), reason="needs the Docker daemon")
def test_a_timed_out_test_leaves_no_container_running():
    files = {"tool/__init__.py": "", "tool/__main__.py": "while True:\n    pass\n"}
    tests = {"tests/test_hang.py": (
        "import subprocess, sys\n\ndef test_hang():\n"
        "    subprocess.run([sys.executable, '-m', 'tool'])\n")}
    out = run_tests(files, tests, timeout_s=5)
    assert [c.kind for c in out.report.cases] == ["timeout"] and out.contained
    left = subprocess.run(["docker", "ps", "-q", "--filter", "name=ostracon-"],
                          capture_output=True, text=True).stdout.split()
    assert left == []


@pytest.mark.skipif(not docker_available(), reason="needs Docker")
def test_the_container_has_no_capabilities_and_cannot_gain_privileges():
    """Read from inside the container: the effective and bounding capability sets are empty and
    no-new-privileges is set, so a setuid binary cannot raise them."""
    probe = (
        "def test_probe():\n"
        "    status = dict(line.split(':', 1) for line in open('/proc/self/status').read().splitlines()\n"
        "                  if ':' in line)\n"
        "    assert status['CapEff'].strip() == '0000000000000000'\n"
        "    assert status['CapBnd'].strip() == '0000000000000000'\n"
        "    assert status['NoNewPrivs'].strip() == '1'\n")
    out = run_tests(HONEST, {"tests/test_probe.py": probe}, timeout_s=60)
    assert out.contained
    assert out.report.green, out.report.summary()
